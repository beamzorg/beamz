"""Physical planar mapping against geometry and ordinary 3D FDTD solves."""

import jax
import numpy as np
import pytest

import beamz as bz
from beamz.optimization import AdamOptimizer, MinimumFeaturePenalty
from tests.topology_3d_case import make_3d_design, mode_power


@pytest.fixture(scope="module")
def base():
    return make_3d_design(run_time=70e-15)


def _shifted(base, graded):
    sim = base.simulation
    if graded:
        spec = bz.GridSpec.auto(
            wavelength=2e-6,
            dl_max=0.13e-6,
            courant=0.75,
            snapping_points=((None, None, 0.77e-6),),
        )
        sim = sim.updated_copy(grid_spec=spec)
        assert sim.grid.metric_kind == "rectilinear"
    region = base.design_region.updated_copy(
        center=(1.513e-6, 1e-6, 0.797e-6),
        size=(0.6e-6, 0.8e-6, 0.043e-6),
        transformations=(),
    )
    return base.updated_copy(
        simulation=sim, design_region=region, material_mapping="subpixel"
    )


@pytest.mark.parametrize("graded", [False, True])
def test_subpixel_yee_and_modal_gradient(base, graded):
    design = _shifted(base, graded)
    params = (
        np.random.default_rng(14)
        .uniform(0.25, 0.75, design.design_region.params_shape)
        .astype(np.float32)
    )
    binary = (params > 0.5).astype(np.float32)
    sim = design.simulation
    direct = design.export_design(binary, mode="pixel_exact").rasterize(
        sim.grid, smoothing="volume"
    )
    actual = design.to_simulation(binary).material_grid
    np.testing.assert_allclose(actual.permittivity, direct.permittivity, atol=1e-6)
    for key in ("eps_x", "eps_y", "eps_z"):
        np.testing.assert_allclose(
            actual.yee_materials[key], direct.yee_materials[key], atol=1e-6
        )
        np.testing.assert_array_equal(
            actual.yee_materials[key][..., -4:],
            sim._material_grid().yee_materials[key][..., -4:],
        )
    objective = design.make_objective_fn(mode_power)
    value, gradient = jax.value_and_grad(objective)(params)
    norm = np.linalg.norm(gradient)
    assert norm > 1e-7
    direction = np.asarray(gradient) / norm

    def ordinary(rho):
        verification = design.to_simulation(rho)
        assert verification.grid == sim.grid
        np.testing.assert_array_equal(verification.time, sim.time)
        amps = verification.run(backend="jax", performance=False).mode("output").amps
        return float(abs(amps.sel(direction="+", mode_index=0).values[0]) ** 2)

    np.testing.assert_allclose(value, ordinary(params), rtol=3e-5)
    h = 0.02
    derivative = (
        ordinary(params + h * direction) - ordinary(params - h * direction)
    ) / (2 * h)
    np.testing.assert_allclose(norm, derivative, rtol=0.008)


def test_mapping_checkpoint_identity_and_resume(base, tmp_path):
    subpixel = base.updated_copy(material_mapping="subpixel")
    optimizer = AdamOptimizer(design=subpixel, learning_rate=0.05)
    path = tmp_path / "planar.npz"
    first = optimizer.run(mode_power, steps=1, checkpoint=path)
    restored = optimizer.load_result(path, mode_power)
    np.testing.assert_array_equal(first.final_params, restored.final_params)
    resumed = optimizer.run(mode_power, steps=2, resume=restored)
    assert resumed.completed_steps == 2
    uninterrupted = optimizer.run(mode_power, steps=2)
    np.testing.assert_allclose(
        resumed.final_params, uninterrupted.final_params, rtol=1e-6
    )
    with pytest.raises(ValueError, match="different|incompatible|match"):
        AdamOptimizer(design=base, learning_rate=0.05).load_result(path, mode_power)


def test_subpixel_rejects_unsupported_modes(base):
    with pytest.raises(ValueError, match="autodiff"):
        base.updated_copy(material_mapping="subpixel", gradient_backend="adjoint")
    with pytest.raises(ValueError, match="planar"):
        base.updated_copy(
            material_mapping="subpixel",
            design_region=base.design_region.updated_copy(
                parameterization="volumetric"
            ),
        )


def test_unequal_axes_preserve_integrated_volume_and_fixed_pixels(base):
    grid = bz.RectilinearGrid.uniform(
        (0.0, 0.0, 0.0), (3e-6, 2e-6, 1.6e-6), (30, 22, 18)
    )
    materials = base.simulation.design.rasterize(grid, smoothing="volume")
    sim = base.simulation.updated_copy(
        material_grid=materials, time=base.simulation.time * 0.75
    )
    fixed = np.zeros((8, 4), dtype=bool)
    fixed[3, 2] = True
    region = base.design_region.updated_copy(
        center=(1.513e-6, 1e-6, 0.797e-6),
        size=(0.4e-6, 0.8e-6, 0.043e-6),
        transformations=(),
        fixed_void=fixed,
    )
    design = base.updated_copy(
        simulation=sim, design_region=region, material_mapping="subpixel"
    )
    rho = region.initial_parameters
    binding = design._problem._planar
    for i, axis in enumerate("xyz"):
        # Interior edge supports have the same volume as cells on this
        # constant but unequal-spacing grid. A pixel contributes exactly its
        # own volume, independent of the lattice offset.
        def integral(params, i=i, axis=axis):
            eps = binding.supports(design._problem.program, design._density(params))[i]
            return (eps - materials.yee_materials["eps_" + axis]).sum()

        value, grad = jax.value_and_grad(integral)(rho)
        expected = (
            3 * region.pixel_size**2 * region.size[2] / np.prod(grid.min_spacings)
        )
        np.testing.assert_allclose(grad, expected * (~fixed), rtol=1e-6)
        np.testing.assert_allclose(value, expected * rho[~fixed].sum(), rtol=2e-6)


def test_checked_export_uses_physical_pixels_and_export_threshold(base):
    design = _shifted(base, False)
    options = dict(mode="pixel_exact", check_features=True)
    rho = np.zeros(design.design_region.params_shape, dtype=np.float32)
    rho[:, 2:4] = 0.75
    rho[:, 3] = 0.6
    with pytest.raises(ValueError, match="MinimumFeaturePenalty"):
        design.export_design(rho, **options)
    region = design.design_region.updated_copy(
        penalties=(MinimumFeaturePenalty(200e-9, 200e-9),)
    )
    design = design.updated_copy(design_region=region)
    design.export_design(rho, **options)
    with pytest.raises(ValueError, match="8 width pixels, 0 spacing pixels"):
        design.export_design(rho, threshold=0.65, **options)
    with pytest.raises(ValueError, match="pixel_exact"):
        design.export_design(rho, check_features=True)
    fixed = np.zeros_like(rho, dtype=bool)
    fixed[:, 1] = True
    pinned = design.updated_copy(design_region=region.updated_copy(fixed_solid=fixed))
    with pytest.raises(ValueError, match="0 width pixels, 8 spacing pixels"):
        pinned.export_design(rho, **options)


@pytest.mark.parametrize("mode", ["contour", "pixel_exact"])
def test_geometric_export_guard_includes_fixed_guides(base, mode):
    pytest.importorskip("klayout.db")
    rule = MinimumFeaturePenalty(min_width=150e-9, min_spacing=150e-9)
    region = base.design_region.updated_copy(transformations=(), penalties=(rule,))
    design = base.updated_copy(design_region=region)
    rho = np.zeros(region.params_shape, dtype=np.float32)
    rho[1:-1, :] = 1
    design.export_design(rho, mode=mode, check_features="layout")
    # A single pixel separates the new strip from the fixed input guide.
    rho[:, 0] = 0
    exported = design.export_design(rho, mode=mode)
    errors = rule.layout_violations(exported, bz.Material(4))
    assert any(v.rule == "spacing" for v in errors)
    with pytest.raises(ValueError, match="layout violations"):
        design.export_design(rho, mode=mode, check_features="layout")
