from dataclasses import replace

import joblib
import numpy as np
import pytest

from beamz import ModeMonitor, ModeSpec
from beamz.analysis import sparameters as sp
from beamz.analysis.data import AnalysisData
from beamz.analysis.mode_projection import _monitor_ports
from beamz.lattice import component_shape_3d
from beamz.simulation.results import FieldMetadata, MaterialRegion, SimulationMetadata


def _two_mode_monitor():
    h = 0.1e-6
    shape = (24, 32, 12)
    eps = np.full((24, 32, 5), 1.444**2, dtype=np.float32)
    eps[10:14, 10:22] = 3.42**2
    region = MaterialRegion(eps, np.ones_like(eps), (0, 0, 4), shape)
    f = 193e12
    freqs = np.array([0.98 * f, f, 1.01 * f, 1.02 * f])
    mode = ModeSpec(polarization="te", num_modes=2, target_neff=2.8)
    monitor = ModeMonitor(
        center=(6 * h, 16 * h, 12 * h),
        size=(0, 22 * h, 16 * h),
        freqs=freqs,
        mode_spec=mode,
        name="probe",
    )
    ports = _monitor_ports(monitor, "probe", mode)
    fields = FieldMetadata(
        shape,
        {n: component_shape_3d(n, shape) for n in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")},
    )
    meta = SimulationMetadata(
        dt=1e-16,
        resolution=h,
        is_3d=True,
        plane_2d="xy",
        coordinate_offset=(0.0, 0.0, 0.0),
        time=np.arange(5) * 1e-16,
        width=12 * h,
        height=32 * h,
        depth=24 * h,
        fields=fields,
    )
    rng = np.random.default_rng(42)
    payload = {
        n: rng.normal(size=(4, 22 * 16)) + 1j * rng.normal(size=(4, 22 * 16))
        for n in ("Ey", "Ez", "Hz", "Hy")
    }
    return AnalysisData(meta, payload, region, freqs, monitor), ports


def test_parallel_bins_preserve_coupled_modes_order_and_diagnostics(monkeypatch):
    data, ports = _two_mode_monitor()
    frequencies = data.frequencies[[2, 1, 1, 3, 0]]
    monkeypatch.setattr(joblib, "cpu_count", lambda **kwargs: 2)
    monkeypatch.setenv("BEAMZ_MODE_WORKERS", "1")
    serial = sp._extract_port_waves_dft(data, ports, frequencies)
    monkeypatch.setenv("BEAMZ_MODE_WORKERS", "2")
    assert sp._projection_workers(data, 5, 352, 2) == 2
    parallel = sp._extract_port_waves_dft(data, ports, frequencies)
    assert parallel.keys() == serial.keys()
    for name in serial:
        assert parallel[name].keys() == serial[name].keys()
        for key, values in serial[name].items():
            np.testing.assert_allclose(
                parallel[name][key], values, rtol=1e-10, atol=1e-13
            )
        assert parallel[name]["a_plus"][1] == pytest.approx(parallel[name]["a_plus"][2])


def test_mode_worker_limits(monkeypatch):
    data, _ = _two_mode_monitor()
    monkeypatch.delenv("BEAMZ_MODE_WORKERS", raising=False)
    monkeypatch.setattr(joblib, "cpu_count", lambda **kwargs: 4)
    assert sp._projection_workers(data, 17, 3285, 3) == 4
    assert sp._projection_workers(data, 17, 128, 1) == 1
    assert sp._projection_workers(data, 1, 4000, 3) == 1
    monkeypatch.setenv("BEAMZ_MODE_WORKERS", "12")
    assert sp._projection_workers(data, 3, 352, 2) == 2
    assert sp._projection_workers(data, 400, 20000, 2) == 1
    assert sp._projection_workers(replace(data, materials=None), 400, 352, 2) == 1
    full = np.ones(data.materials.full_shape)
    volume = MaterialRegion(full, full, (0, 0, 0), full.shape)
    assert sp._projection_workers(replace(data, materials=volume), 400, 352, 2) == 1
    monkeypatch.setenv("BEAMZ_MODE_WORKERS", "0")
    with pytest.raises(ValueError, match="BEAMZ_MODE_WORKERS"):
        sp._projection_workers(data, 17, 3285, 3)


def test_shared_workers_split_batches_and_retain_parent_state(monkeypatch):
    import gc
    import os

    from beamz.analysis import _projection_pool as pool

    if not pool.sys.platform.startswith("linux"):
        pytest.skip("shared CPU helper requires Linux")
    monkeypatch.setattr(joblib, "cpu_count", lambda **kwargs: 3)
    data, ports = _two_mode_monitor()
    frequencies = data.frequencies[[3, 2, 0, 1, 1, 0, 2, 3]]
    monkeypatch.setenv("BEAMZ_MODE_WORKERS", "1")
    serial = sp._extract_port_waves_dft(data, ports, frequencies)
    monkeypatch.setenv("BEAMZ_MODE_WORKERS", "3")
    monkeypatch.setattr(pool, "_MAX_SHARED_BYTES", 3 * 4 * 352 * 16)
    state = gc.get_freeze_count(), os.environ.get("CUDA_VISIBLE_DEVICES")
    assert sp._projection_workers(data, len(frequencies), 352, 2) == 3
    shared = sp._extract_port_waves_dft(data, ports, frequencies)
    assert state == (gc.get_freeze_count(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    for name, values in serial.items():
        for key, expected in values.items():
            np.testing.assert_allclose(
                shared[name][key], expected, rtol=1e-10, atol=1e-13
            )


def test_multithreaded_helper_declines_before_fork(monkeypatch):
    from beamz.analysis import _projection_pool as pool

    monkeypatch.setattr(pool, "_single_threaded", lambda: False)
    assert pool._share_in_helper(None, None, None, None, None, 4) is None
