"""Independent checks of the shared result views and modal reduction."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pytest

import beamz as bz
from beamz.analysis import data, mode_projection, sparameters
from beamz.analysis.mode_projection import (
    _modal_coefficient_rows_3d,
    _project_modal_coefficients_3d_group,
)
from beamz.devices.modes.fields import _modal_overlap
from beamz.simulation.results import FieldMetadata, MaterialRegion, SimulationMetadata


@pytest.mark.parametrize("order", ["C", "F"])
def test_repeated_snapshots_keep_independent_storage_and_order(order):
    from beamz.devices._immutable import readonly_array

    values = np.arange(60, dtype=">i4").reshape((3, 4, 5), order=order)
    writable = values.view()
    values.flags.writeable = False
    frozen = readonly_array(values)
    writable[0, 0, 0] = 123
    assert frozen[0, 0, 0] == 0
    assert not np.shares_memory(frozen, writable)

    second = readonly_array(frozen)
    assert not np.shares_memory(second, frozen)
    assert second.strides == frozen.strides
    with pytest.raises(ValueError):
        second.setflags(write=True)
    for partial in (frozen[1:], frozen[:, :, 1:], frozen[::-1]):
        snapshot = readonly_array(partial)
        np.testing.assert_array_equal(snapshot, partial)
        assert not np.shares_memory(snapshot, frozen)


def _result(**recorders):
    metadata = SimulationMetadata(
        dt=1e-15,
        resolution=1e-6,
        is_3d=False,
        plane_2d="xy",
        coordinate_offset=(1e-6, 1e-6, 0),
        time=np.array([0.0, 1e-15]),
        width=2e-6,
        height=2e-6,
        depth=0,
        fields=FieldMetadata((2, 2), {}),
    )
    spectrum = bz.MonitorResults(
        monitor=bz.FieldMonitor(
            name="sweep", center=(0, 0, 0), size=(0, 2e-6, 0), freqs=np.array([2.5e14])
        ),
        fields={},
        power_history=np.empty(0),
        power_timestamps=np.empty(0),
        power_spectrum=np.array([36.0]),
        dft_fields={"Ez": np.array([[6 + 3j, 2 - 4j]])},
        dft_weight_sum=np.ones(1),
    )
    source = bz.GaussianSource(position=(0, 0), width=0.5e-6, signal=[2.0, 0.0])
    return bz.SimulationResults(metadata, {"sweep": spectrum, **recorders}, (source,))


def test_analysis_respects_custom_flux_calibration():
    class Calibrated(bz.MonitorResults):
        def get_dft_flux(self):
            return np.array([4.25])

    raw = _result()["sweep"]
    calibrated = Calibrated(
        monitor=raw.monitor,
        fields={},
        power_history=raw.power_history,
        power_timestamps=raw.power_timestamps,
        power_spectrum=raw.power_spectrum,
        dft_fields=raw.dft_fields,
        dft_weight_sum=raw.dft_weight_sum,
    )
    sample = data.analysis_data(_result(reference=calibrated), "reference")
    np.testing.assert_array_equal(sample.field("flux"), [4.25])


def test_normalized_run_snapshots_each_waveform_once(monkeypatch):
    from beamz.simulation.results import result as results

    original = _result()
    sim = bz.Simulation(
        size=(2e-6, 2e-6),
        resolution=1e-6,
        time=original.metadata.time,
        sources=original.sources,
        normalize_source=0,
    )
    grid = sim.compile(backend="jax").grid
    snapshots = []
    snapshot = results._snapshot_source

    def track(source):
        snapshots.append(source)
        return snapshot(source)

    monkeypatch.setattr(results, "_snapshot_source", track)
    normalized = bz.SimulationResults.from_run(
        sim, runtime_fields=grid, monitor_results=original.monitors
    )
    assert snapshots == list(sim.sources)
    assert normalized.normalization_source == 0
    signal = normalized.sources[0].signal
    np.testing.assert_array_equal(signal, sim.sources[0].signal)
    assert not signal.flags.writeable
    assert not np.shares_memory(signal, sim.sources[0].signal)
    restored = normalized.renormalize(None)
    assert not np.shares_memory(signal, restored.sources[0].signal)
    np.testing.assert_array_equal(
        restored["sweep"].dft_fields["Ez"], original["sweep"].dft_fields["Ez"]
    )


def test_analysis_detaches_material_grids_and_dispersion_arrays():
    @dataclass(frozen=True)
    class Law:
        poles: np.ndarray

    grid = np.arange(60.0).reshape(3, 4, 5)
    region = MaterialRegion(
        grid,
        grid[::-1],
        (0, 0, 0),
        grid.shape,
        yee_materials={"eps_x": grid},
        dispersion_folding=Law(grid[0]),
    )
    sample = data.AnalysisData(_result().metadata, {}, region, np.empty(0), None)
    copy = sample.materials
    for original, stored in (
        (region.permittivity, copy.permittivity),
        (region.permeability, copy.permeability),
        (region.yee_materials["eps_x"], copy.yee_materials["eps_x"]),
        (region.dispersion_folding.poles, copy.dispersion_folding.poles),
    ):
        np.testing.assert_array_equal(original, stored)
        assert not stored.flags.writeable
        assert not np.shares_memory(original, stored)


@pytest.mark.parametrize("source", [None, 0])
def test_archived_spectra_retain_raw_values_and_share_unscaled_payloads(
    tmp_path, source
):
    raw = _result()
    result = raw.renormalize(source)
    path = tmp_path / "sweep.beamz"
    result.save(path)
    restored = bz.SimulationResults.load(path)
    spectrum = restored["sweep"]
    assert (spectrum._raw_dft_fields is spectrum.dft_fields) == (source is None)
    assert (spectrum._raw_power_spectrum is spectrum.power_spectrum) == (source is None)
    for expected, actual in ((result, restored), (raw, restored.renormalize(None))):
        np.testing.assert_array_equal(
            actual["sweep"].power_spectrum, expected["sweep"].power_spectrum
        )
        np.testing.assert_array_equal(
            actual["sweep"].dft_fields["Ez"], expected["sweep"].dft_fields["Ez"]
        )
        assert not actual["sweep"].dft_fields["Ez"].flags.writeable


def test_archived_recorders_keep_domain_and_slice_geometry(tmp_path):
    domain = bz.FieldRecorder(("Ez",), interval=2, name="domain")
    # A point at the origin has the same stored center and size as the domain.
    point = domain.updated_copy(name="point", center=(0, 0), size=(0, 0))
    frames = np.arange(8.0).reshape(2, 2, 2)
    records = {
        monitor.name: bz.MonitorResults(
            monitor=monitor,
            fields={"Ez": frames if monitor is domain else frames[:, 0, 0]},
            field_steps=np.array([2, 4]),
            field_times=np.array([2e-15, 4e-15]),
            power_history=np.empty(0),
            power_timestamps=np.empty(0),
            power_spectrum=np.empty(0),
        )
        for monitor in (domain, point)
    }
    path = tmp_path / "recorders.beamz"
    _result(**records).save(path)
    loaded = bz.SimulationResults.load(path)
    for name, result in records.items():
        restored = loaded[name]
        assert restored.monitor == result.monitor
        np.testing.assert_array_equal(restored.field_steps, result.field_steps)
        np.testing.assert_array_equal(restored.field_times, result.field_times)
        np.testing.assert_array_equal(restored.fields["Ez"], result.fields["Ez"])
        assert not restored.fields["Ez"].flags.writeable


def test_domain_export_only_materializes_the_selected_recorder(monkeypatch):
    frames = np.arange(18, dtype=float).reshape(2, 3, 3)
    recorder = bz.MonitorResults(
        monitor=bz.FieldRecorder(("Ez",), name="frames"),
        fields={"Ez": frames},
        field_times=np.array([1e-15, 2e-15]),
        field_steps=np.array([1, 2]),
        power_history=np.empty(0),
        power_timestamps=np.empty(0),
        power_spectrum=np.empty(0),
    )

    def fail(*args):
        pytest.fail("a domain export should not normalize an unrelated DFT sweep")

    monkeypatch.setattr(bz.MonitorResults, "get_dft_component", fail)
    results = _result(frames=recorder)
    with pytest.raises(ValueError, match="name is required"):
        data.analysis_data(results)
    dataset = results.to_xarray()
    np.testing.assert_array_equal(dataset.Ez, frames)
    np.testing.assert_array_equal(dataset.step, [1, 2])
    np.testing.assert_allclose(dataset.x, [-1e-6, 0, 1e-6], atol=1e-20)


def test_field_exports_skip_material_snapshots(monkeypatch):
    results = _result()
    region = MaterialRegion(np.ones((2, 2)), np.ones((2, 2)), (0, 0), (2, 2))
    fields = replace(results.metadata.fields, materials=region)
    metadata = replace(results.metadata, fields=fields)
    results = replace(results, metadata=metadata)
    sample = data.analysis_data(results)
    assert sample.materials is not None
    assert not np.shares_memory(sample.materials.permittivity, region.permittivity)

    def reject_region(materials):
        assert materials is None

    monkeypatch.setattr(data, "_snapshot_region", reject_region)
    dataset = bz.analysis.monitor_to_xarray(results)
    np.testing.assert_array_equal(dataset.Ez, sample.fields["Ez"])
    np.testing.assert_array_equal(results.to_xarray().Ez, sample.fields["Ez"])
    assert not replace(results, monitors={}).to_xarray().data_vars


def test_s_parameters_lower_only_referenced_acquisitions(monkeypatch):
    sweep = _result()["sweep"]
    recorder = bz.MonitorResults(
        monitor=bz.FieldRecorder(("Ez",), name="frames"),
        fields={"Ez": np.zeros((2, 3, 3))},
        power_history=np.empty(0),
        power_timestamps=np.empty(0),
        power_spectrum=np.empty(0),
    )
    diagnostic = replace(sweep, monitor=sweep.monitor.updated_copy(name="reference"))
    results = _result(frames=recorder, reference=diagnostic)
    seen = []
    lower = data._lower_monitor

    def trace(meta, result):
        seen.append(result.monitor.name)
        return lower(meta, result)

    def waves(inputs, ports, frequencies, **kwargs):
        return {p.name: {"a_plus": np.ones(1), "a_minus": np.zeros(1)} for p in ports}

    monkeypatch.setattr(data, "_lower_monitor", trace)
    monkeypatch.setattr(sparameters, "_extract_port_waves_dft", waves)
    ports = [
        bz.Port((0, 0, 0), (0, 1, 1), name, "+", monitor_name=monitor)
        for name, monitor in [("in", "sweep"), ("other", "sweep"), ("ref", "reference")]
    ]
    result = sparameters.s_parameters(results, "in", ports, output_ports=["in"])
    assert seen == ["sweep", "reference"]
    checks = result.diagnostics["monitor_flux_checks"]
    assert isinstance(checks, Mapping) and set(checks) == {"in", "other", "ref"}


def test_dispersive_projection_shares_samples_and_folds_only_on_misses(monkeypatch):
    folds = []
    shape = (4, 4, 4)

    @dataclass(frozen=True)
    class Law:
        def fold(self, frequency):
            folds.append(frequency)
            return dict(
                permittivity=np.full(shape, frequency), yee_materials={}, yee_tensors={}
            )

    metadata = replace(_result().metadata, is_3d=True, fields=FieldMetadata(shape, {}))
    region = MaterialRegion(
        np.ones(shape), np.ones(shape), (0, 0, 0), shape, dispersion_folding=Law()
    )
    monitor = bz.ModeMonitor(
        center=(2e-6, 2e-6, 2e-6),
        size=(0, 2e-6, 2e-6),
        name="mode",
        freqs=np.array([1e14, 2e14]),
        mode_spec=bz.ModeSpec(num_modes=2),
    )
    inputs = data.AnalysisData(
        metadata, {"Ey": np.ones((2, 4))}, region, monitor.freqs, monitor
    )
    ports = mode_projection._monitor_ports(monitor, "mode", monitor.mode_spec)

    def capture(sim, *, spec, frequency, **kwargs):
        assert sim.fields is inputs.fields
        np.testing.assert_array_equal(sim.materials.permittivity, frequency)
        return spec.mode_index

    monkeypatch.setattr(mode_projection, "_build_discrete_port_projection_3d", capture)
    cache = {}
    for frequency in [1e14, 2e14, 1e14]:
        assert sparameters._projection_group(inputs, ports, frequency, cache) == [0, 1]
    assert folds == [1e14, 2e14]
    del cache[next(iter(cache))]
    assert sparameters._projection_group(inputs, ports, 1e14, cache) == [0, 1]
    assert folds == [1e14, 2e14, 1e14]
    assert inputs.materials is not None
    np.testing.assert_array_equal(inputs.materials.permittivity, 1)


@pytest.mark.parametrize("extra_node", [0, 1])
def test_weighted_modal_rows_match_pairwise_complex_overlaps(extra_node):
    rng = np.random.default_rng(42)
    names = ("Hz", "Ey", "Hy", "Ez")
    weights = {"Ey": np.linspace(0.1, 0.4, 6), "Ez": np.linspace(0.7, 0.2, 6)}

    def fields():
        result = {}
        for name in names:
            count = 6 + extra_node if name in ("Ey", "Hy") else 6
            result[name] = rng.normal(size=count) + 1j * rng.normal(size=count)
        return result

    basis = [fields() for _ in range(4)]
    projections = [
        dict(
            axis="x",
            components=names,
            direction_sign=-1,
            integration_weights=weights,
            mode_components=forward,
            mode_components_bwd=backward,
        )
        for forward, backward in zip(basis[::2], basis[1::2], strict=True)
    ]
    measured = fields()
    system = np.array(
        [
            [_modal_overlap(mode, test, "x", weights, -1) for mode in basis]
            for test in basis
        ]
    )
    rhs = np.array([_modal_overlap(measured, test, "x", weights, -1) for test in basis])
    expected = np.linalg.solve(system, rhs)
    rows = _modal_coefficient_rows_3d(projections)
    actual, _, _, diagnostics = _project_modal_coefficients_3d_group(
        measured, projections
    )
    np.testing.assert_allclose(rows @ np.concatenate(list(measured.values())), expected)
    np.testing.assert_allclose(np.ravel(actual), expected)
    assert diagnostics["projected_signed_power"] == pytest.approx(
        np.vdot(expected, rhs).real
    )
