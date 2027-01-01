"""Parity of the ordinary rectilinear kernels with the full CUDA program."""

from dataclasses import replace

import numpy as np
import pytest

import beamz as bz
from beamz.design import MaterialGrid
from beamz.design.raster import Grid
from beamz.lattice import component_shape_3d
from beamz.simulation.backend import _CudaOptions, _load_extension, cuda_backend_status
from beamz.simulation.cuda.engine._runtime import _Session

pytestmark = pytest.mark.skipif(
    not cuda_backend_status().available, reason="CUDA unavailable"
)


@pytest.mark.parametrize(
    "pml,lossy,broadband",
    [
        (0, False, False),
        (9, False, False),
        (12, False, False),
        (12, True, False),
        (12, False, True),
    ],
)
def test_rectilinear_fields_history_and_dft(pml, lossy, broadband):
    module = _load_extension()
    if not getattr(module, "compiled_affine_dft", False):
        pytest.skip("requires native plane interpolation")
    dx = 40e-9
    # Exercise a partial final strip for both PEC and variable-width CPML.
    shape = (51, 259, 505) if pml in (0, 9) else (51, 65, 67)
    z, y, x = [np.arange(n + 1) * dx for n in shape]
    z[20:30] += dx * 0.1

    def coating(extent):
        sigma = np.zeros(extent, np.float32)
        sigma[17, 5:-5, 6:-6] = 100
        return sigma

    material = MaterialGrid(
        permittivity=np.float32(2),
        conductivity=coating(shape) if lossy else np.float32(0),
        yee_materials={
            f"sig_{a}": coating(component_shape_3d(f"E{a}", shape)) for a in "xyz"
        }
        if lossy
        else {},
        permeability=np.float32(1),
        resolution=dx,
        shape=shape,
        grid=Grid(x, y, z),
    )
    fields = ("Ez", "Hx") if pml else ("Ex", "Ey", "Ez", "Hx", "Hy")
    sim = bz.Simulation(
        material_grid=material,
        time=np.arange(48) * 5e-17,
        boundaries=[
            bz.PML(thickness=pml * dx, formulation="cpml")
            if pml
            else bz.PEC(edges="all")
        ],
        sources=[
            bz.CustomSource(
                "Ez",
                "e",
                (25, 32, 33),
                np.float32(a),
                np.linspace(0, 1, 48, dtype=np.float32),
                component_shape_3d("Ez", shape),
            )
            for a in (1, -0.3)
        ],
        monitors=[
            bz.FieldMonitor(
                center=(33 * dx, 32 * dx, z[25]),
                size=(40 * dx, 38 * dx, 0),
                freqs=np.linspace(1e14, 3e14, 11),
                fields=fields,
                name="plane",
            )
        ],
    )
    if broadband:
        if not getattr(module, "compiled_affine_dft_window", None):
            pytest.skip("requires native broadband observation windows")
        plane = sim.monitors[0]
        # Two wide monitors straddling a narrow one. Test a partial frequency
        # batch, inactive samples, and two graph lengths not divisible by eight.
        wide = plane.updated_copy(name="wide", freqs=np.linspace(1e14, 3e14, 129))
        sparse = wide.updated_copy(
            name="gated",
            fields=("Hx",),
            interval=3,
            window="hann",
            t_start=3e-16,
            t_end=2.2e-15,
        )
        sim = sim.updated_copy(
            monitors=(wide, plane.updated_copy(freqs=[2e14]), sparse)
        )
    session = _Session(sim, module, requested="ordinary", compact_monitors=True)
    try:
        assert session._observation_report()["dft_gather_layout"] == "affine"
        assert session.plan.payload_bytes == session.native.metadata()["resident_bytes"]
        assert bool(session.plan.layered_savings_bytes) == lossy
        scratch = session._observation_report()["dft_window_bytes"]
        assert bool(scratch) == broadband
        budget = session.plan.payload_bytes + session.plan.reserve_bytes - scratch
        packet = session.packet
        # Seed the wall, interior and CPML history independently of the source.
        seed = tuple(
            np.zeros(packet._buffer(name).shape, np.float32)
            for name in packet._layout.outputs
        )
        for value in seed[:-3]:
            value.flat[0] = 0.125
            value.flat[-1] = -0.25
            value.flat[value.size // 2] = -0.5
        session.native.restore_state(seed, 0.0, 0, 0)
        session.native.run_schedule([17, 31])
        result = session.native.download()
    finally:
        session._close()
    reference = module.NativeSession(
        packet.arguments,
        dict(packet.attributes),
        preserve_inputs=False,
        kind="program",
        initialize_scratch=False,
    )
    try:
        reference.restore_state(seed, 0.0, 0, 0)
        reference.run_schedule([17, 31])
        expected = reference.download()
        for name, i in packet._layout.outputs.items():
            assert result[i].tobytes() == expected[i].tobytes(), name
        assert np.any(result[packet._layout.outputs["dft_vec_re"]])
    finally:
        reference.close()
    policy = replace(_CudaOptions.from_env(), budget=budget)
    exact = _Session(sim, module, cuda=policy, compact_monitors=True)
    try:
        assert exact._observation_report()["dft_window_bytes"] == 0
    finally:
        exact._close()
    with pytest.raises(MemoryError):
        _Session(
            sim, module, cuda=replace(policy, budget=budget - 1), compact_monitors=True
        )
