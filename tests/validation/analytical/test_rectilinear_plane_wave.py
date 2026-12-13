"""Physical power, directionality and aperture checks on graded Yee grids."""

import numpy as np
import pytest

import beamz as bz
from beamz.const import EPS_0, MU_0
from beamz.design import MaterialGrid


def test_plane_wave_coefficients_keep_primal_and_dual_scaling_before_rounding():
    shape = (8, 8, 8)
    edges = [np.arange(9) * spacing for spacing in (20e-9, 23e-9, 26e-9)]
    grid = bz.RectilinearGrid(*edges)
    materials = MaterialGrid(
        np.full(shape, 2.25), np.zeros(shape), np.ones(shape), 20e-9, shape, grid=grid
    )
    source = bz.PlaneWaveSource(
        center=tuple(axis[4] for axis in edges),
        size=(0, edges[1][-1], edges[2][-1]),
        direction="+x",
        background_index=1.5,
        source_time=bz.GaussianPulse(5e14, 2e14),
    )
    simulation = bz.Simulation(
        material_grid=materials,
        sources=[source],
        boundaries=[bz.PEC()],
        time=np.arange(4) * grid.cfl_time_step(0.6),
    )
    specs = simulation.compile(backend="jax").sources
    coefficients = {spec.component: spec.coeff for spec in specs}
    impedance = np.sqrt(MU_0 / EPS_0) / source.background_index
    area = edges[1][-1] * edges[2][-1]
    amplitude = np.sqrt(2 * source.power * impedance / area)
    primal = edges[0][4] - edges[0][3]
    dual = (edges[0][5] - edges[0][3]) / 2
    magnetic = amplitude * simulation.dt / (MU_0 * primal)
    electric = amplitude * simulation.dt / (impedance * EPS_0 * 2.25 * dual)
    np.testing.assert_array_equal(coefficients["Hz"], np.float32(magnetic))
    np.testing.assert_array_equal(coefficients["Ey"], np.float32(electric))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_graded_plane_wave_power_and_backward_leakage(axis, sign):
    normal = "xyz".index(axis)
    size = np.full(3, 160e-9)
    size[normal] = 2.4e-6
    source_center = np.zeros(3)
    source_center[normal] = -sign * 0.7e-6
    aperture = size.copy()
    aperture[normal] = 0
    override_size = size.copy()
    override_size[normal] = 0.5e-6
    spacing = [None] * 3
    spacing[normal] = 8e-9
    back = np.zeros(3)
    back[normal] = -sign * 0.85e-6
    edges = {"x": ("left", "right"), "y": ("bottom", "top"), "z": ("front", "back")}[
        axis
    ]
    sim = bz.Simulation(
        size=tuple(size),
        sources=[
            bz.PlaneWaveSource(
                center=tuple(source_center),
                size=tuple(aperture),
                direction=("+" if sign > 0 else "-") + axis,
                source_time=bz.GaussianPulse(5.75e14, 2e14),
            )
        ],
        monitors=[
            bz.FluxMonitor(
                center=tuple(center),
                size=tuple(aperture),
                freqs=[4.5e14, 5.5e14, 7e14],
                name=name,
            )
            for center, name in [(np.zeros(3), "forward"), (back, "backward")]
        ],
        boundaries=[
            bz.Periodic(axes=tuple(a for a in "xyz" if a != axis)),
            bz.PML(edges=edges, thickness=0.3e-6),
        ],
        grid_spec=bz.GridSpec.auto(
            wavelength=500e-9,
            courant=0.7,
            dl_max=20e-9,
            overrides=(
                bz.MeshOverride(
                    center=(0, 0, 0), size=tuple(override_size), dl=tuple(spacing)
                ),
            ),
        ),
        run_time=100e-15,
    )
    assert sim.grid.metric_kind == "rectilinear"
    result = sim.run(backend="jax", progress=False)
    np.testing.assert_allclose(sign * result["forward"].flux, 1, atol=0.02)
    assert np.max(abs(result["backward"].flux)) < 1e-4


def test_partial_cell_monitor_aperture_area():
    # Uniform irradiance must integrate over the requested aperture, including
    # fractional edge cells, rather than the enclosing rectangle of grid cells.
    from types import SimpleNamespace

    from beamz.lattice import compile_yee_plane_quadrature_3d, component_shape_3d

    grid = bz.RectilinearGrid.from_spacing((8, 8, 8), 20e-9)
    region = SimpleNamespace(axis_interval=lambda axis: slice(1, 7))
    q = compile_yee_plane_quadrature_3d(
        center=(80e-9, 80e-9, 80e-9),
        size=(103e-9, 97e-9, 0),
        normal_axis="z",
        region=region,
        resolution=20e-9,
        grid_shape=(8, 8, 8),
        component_shapes={
            c: component_shape_3d(c, (8, 8, 8))
            for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        },
        grid=grid,
    )
    np.testing.assert_allclose(q.integration_weights.sum(), 103e-9 * 97e-9, rtol=1e-14)


def test_centered_mesh_override_tracks_structure_coordinates():
    sim = bz.Simulation(
        size=(0.4e-6, 0.4e-6, 2e-6),
        grid_spec=bz.GridSpec.auto(
            wavelength=500e-9,
            dl_max=50e-9,
            overrides=(
                bz.MeshOverride(
                    center=(0, 0, 0.35e-6),
                    size=(0.4e-6, 0.4e-6, 0.2e-6),
                    dl=(None, None, 8e-9),
                    enforced=True,
                ),
            ),
        ),
        run_time=1e-15,
    )
    centers = sim.grid.centers("z") - 1e-6
    widths = sim.grid.cell_widths("z")
    assert widths[(centers > 0.25e-6) & (centers < 0.45e-6)].max() <= 8e-9 * 1.001
    assert widths[centers < -0.4e-6].max() > 20e-9


def test_periodic_dispersive_seam_uses_physical_support_volumes():
    from beamz.simulation.dispersion import periodic_support_average

    grid = bz.RectilinearGrid(
        np.array([0, 1, 3]) * 1e-9,
        np.array([0, 1, 2]) * 1e-9,
        np.array([0, 1, 2]) * 1e-9,
    )
    values = np.zeros((2, 2, 3))
    values[:, :, -1] = 1
    joined = periodic_support_average(values, (2, 2, 2), frozenset({2}), grid)
    np.testing.assert_allclose(joined[:, :, 0], 2 / 3)
    np.testing.assert_allclose(joined[:, :, -1], 2 / 3)


@pytest.mark.parametrize("uniform", [False, True])
def test_plane_wave_rejects_dispersive_injection_sheet(uniform):
    medium = bz.PoleResidue.lorentz(
        1.0, strength=0.5, resonance=6e15, damping=1e14, frequency_range=(4e14, 8e14)
    )
    sim = bz.Simulation(
        size=(0.2e-6, 0.2e-6, 1e-6),
        background=medium,
        sources=[
            bz.PlaneWaveSource(
                center=(0, 0, 0.2e-6),
                size=(0.2e-6, 0.2e-6, 0),
                source_time=bz.GaussianPulse(6e14, 2e14),
                direction="-z",
            )
        ],
        grid_spec=bz.GridSpec.uniform(25e-9)
        if uniform
        else bz.GridSpec.auto(
            wavelength=500e-9,
            dl_max=30e-9,
            overrides=(
                bz.MeshOverride(
                    center=(0, 0, 0),
                    size=(0.2e-6, 0.2e-6, 0.2e-6),
                    dl=(None, None, 10e-9),
                ),
            ),
        ),
        run_time=1e-15,
    )
    with pytest.raises(ValueError, match="lossless nondispersive"):
        sim.compile(backend="jax")


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("kind", ["conductive", "wrong_index"])
def test_plane_wave_rejects_invalid_background(uniform, kind):
    medium = (
        bz.Material(conductivity=10)
        if kind == "conductive"
        else bz.Material(permittivity=2)
    )
    sim = bz.Simulation(
        size=(0.2e-6, 0.2e-6, 1e-6),
        background=medium,
        sources=[
            bz.PlaneWaveSource(
                center=(0, 0, 0.2e-6),
                size=(0.2e-6, 0.2e-6, 0),
                source_time=bz.GaussianPulse(6e14, 2e14),
                direction="-z",
            )
        ],
        grid_spec=bz.GridSpec.uniform(25e-9)
        if uniform
        else bz.GridSpec.auto(
            wavelength=500e-9,
            dl_max=30e-9,
            overrides=(
                bz.MeshOverride(
                    center=(0, 0, 0),
                    size=(0.2e-6, 0.2e-6, 0.2e-6),
                    dl=(None, None, 10e-9),
                ),
            ),
        ),
        run_time=1e-15,
    )
    message = (
        "lossless nondispersive" if kind == "conductive" else "homogeneous background"
    )
    with pytest.raises(ValueError, match=message):
        sim.compile(backend="jax")


@pytest.mark.parametrize("kind", ["conductive", "dispersive", "matching_index"])
def test_uniform_plane_wave_accepts_valid_sheet_with_material_elsewhere(kind):
    background_index = 1.4 if kind == "matching_index" else 1.0
    background = bz.Material(permittivity=background_index**2)
    medium = (
        bz.PoleResidue.lorentz(
            1.0,
            strength=0.5,
            resonance=6e15,
            damping=1e14,
            frequency_range=(4e14, 8e14),
        )
        if kind == "dispersive"
        else bz.Material(conductivity=10)
    )
    design = bz.Design(background=background).with_structure(
        bz.Box(
            center=(0, 0, -0.3e-6),
            size=(bz.inf, bz.inf, 0.1e-6),
            material=medium,
        )
    )
    sim = bz.Simulation(
        size=(0.2e-6, 0.2e-6, 1e-6),
        design=design,
        sources=[
            bz.PlaneWaveSource(
                center=(0, 0, 0.2e-6),
                size=(0.1e-6, 0.1e-6, 0),
                source_time=bz.GaussianPulse(6e14, 2e14),
                direction="-z",
                background_index=background_index,
            )
        ],
        resolution=25e-9,
        run_time=1e-15,
    )
    assert sim.compile(backend="jax").sources


def test_uniform_cell_center_quadrature_has_exact_aperture_area():
    from types import SimpleNamespace

    from beamz.lattice import compile_yee_plane_quadrature_3d, component_shape_3d

    region = SimpleNamespace(axis_interval=lambda axis: slice(1, 7))
    q = compile_yee_plane_quadrature_3d(
        center=(80e-9, 80e-9, 80e-9),
        size=(103e-9, 97e-9, 0),
        normal_axis="z",
        region=region,
        resolution=20e-9,
        grid_shape=(8, 8, 8),
        component_shapes={
            c: component_shape_3d(c, (8, 8, 8))
            for c in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        },
    )
    np.testing.assert_allclose(
        q.sample_area * q.point_count, 103e-9 * 97e-9, rtol=1e-14
    )
