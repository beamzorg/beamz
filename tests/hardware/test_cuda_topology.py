"""The public inverse-design entry point lowers to the native CUDA VJP."""

import jax
import numpy as np
import pytest

import beamz as bz
from beamz.simulation.backend import cuda_backend_status
from tests.topology_3d_case import make_3d_design


@pytest.mark.hardware
def test_public_3d_inverse_design_cuda_gradient():
    status = cuda_backend_status()
    if not status.available:
        pytest.skip(status.reason or "CUDA unavailable")

    design = make_3d_design(run_time=120e-15)
    simulation = design.simulation.updated_copy(
        resolution=40e-9, boundaries=(bz.PML(formulation="cpml"),)
    )
    jax_design = design.updated_copy(simulation=simulation)
    cuda_design = jax_design.updated_copy(backend="cuda")
    density = design.design_region.initial_parameters

    def objective(data):
        amplitude = data["output"].amps.sel(direction="+", mode_index=0).values[0]
        return (amplitude.conj() * amplitude).real

    run_jax = jax.jit(jax.value_and_grad(jax_design.make_objective_fn(objective)))
    run_cuda = jax.jit(jax.value_and_grad(cuda_design.make_objective_fn(objective)))
    expected_value, expected_gradient = run_jax(density)
    executable = run_cuda.lower(density).compile()
    assert "beamz_cuda_material_adjoint" in executable.as_text()
    value, gradient = executable(density)
    assert float(value) > 0 and np.linalg.norm(gradient) > 1e-7
    np.testing.assert_allclose(value, expected_value, rtol=2e-5, atol=1e-7)
    assert (
        np.linalg.norm(gradient - expected_gradient) / np.linalg.norm(expected_gradient)
        < 3e-4
    )


@pytest.mark.hardware
def test_cuda_graded_subpixel_gradient_with_mixed_boundaries():
    status = cuda_backend_status()
    if not status.available:
        pytest.skip(status.reason or "CUDA unavailable")
    from tests.topology_3d_case import mode_power

    base = make_3d_design(run_time=70e-15)
    sim = base.simulation.updated_copy(
        grid_spec=bz.GridSpec.auto(
            wavelength=2e-6,
            dl_max=0.13e-6,
            courant=0.75,
            snapping_points=((None, None, 0.77e-6),),
        ),
        boundaries=[
            bz.PML(
                edges=("left", "right", "bottom", "top", "back"),
                thickness=0.3e-6,
                formulation="cpml",
            ),
            bz.PEC(edges="front"),
        ],
    )
    region = base.design_region.updated_copy(
        center=(1.513e-6, 1e-6, 0.797e-6), size=(0.6e-6, 0.8e-6, 0.043e-6)
    )
    design = base.updated_copy(
        simulation=sim, design_region=region, material_mapping="subpixel"
    )
    params = region.initial_parameters
    assert sim.grid.metric_kind == "rectilinear"
    expected, reference = jax.jit(
        jax.value_and_grad(design.make_objective_fn(mode_power))
    )(params)
    native = design.updated_copy(backend="cuda")
    run = (
        jax.jit(jax.value_and_grad(native.make_objective_fn(mode_power)))
        .lower(params)
        .compile()
    )
    assert "beamz_cuda_material_adjoint" in run.as_text()
    value, gradient = run(params)
    assert np.linalg.norm(reference) > 1e-7
    np.testing.assert_allclose(value, expected, rtol=5e-5)
    assert np.linalg.norm(gradient - reference) / np.linalg.norm(reference) < 5e-4


@pytest.mark.hardware
def test_polygon_etch_optimization_survives_contour_export_and_refinement(tmp_path):
    status = cuda_backend_status()
    if not status.available:
        pytest.skip(status.reason or "CUDA unavailable")
    pytest.importorskip("klayout.db")
    from beamz.optimization import AdamOptimizer
    from tests.topology_3d_case import make_polygon_design, mode_power

    base = make_polygon_design()
    design = base.updated_copy(
        simulation=base.simulation.updated_copy(resolution=50e-9, run_time=140e-15),
        backend="cuda",
    )
    optimizer = AdamOptimizer(design, learning_rate=0.035, store_full_results=True)
    path = tmp_path / "taper.npz"
    result = optimizer.run(mode_power, steps=4, checkpoint=path)
    restored = optimizer.load_result(path, mode_power)
    np.testing.assert_array_equal(restored.final_params, result.final_params)

    def worst(params):
        return min(float(v) for v in design.etch_scores(params, mode_power).values())

    assert worst(result.final_params) > worst(result.params[0])
    layouts = [result.export_design(i, check_features="layout") for i in (0, -1)]
    for dx in (50e-9, 100e-9 / 3, 25e-9):
        powers = []
        for layout in layouts:
            sim = design.simulation.updated_copy(design=layout, resolution=dx)
            out = sim.run(backend="cuda", performance=False).mode("output")
            powers.append(
                float(abs(out.amps.sel(direction="+", mode_index=0).values[0]) ** 2)
            )
        assert powers[1] > powers[0]
