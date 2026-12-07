"""3D mode solves rasterize only a slab around the plane, with unchanged results."""

import numpy as np
import pytest

import beamz as bz

UM = 1e-6
WAVELENGTH = 1.55 * UM
FREQUENCY = bz.LIGHT_SPEED / WAVELENGTH


def taper_design(length=6 * UM, height=4 * UM, depth=3 * UM):
    """A 220 nm SOI taper from 0.2 to 0.5 um in oxide, varying along x."""
    design = bz.Design(
        width=length, height=height, depth=depth, material=bz.Material(1.444**2)
    )
    y = height / 2
    design += bz.Polygon(
        vertices=(
            (0, y - 0.1 * UM),
            (length - 2 * UM, y - 0.25 * UM),
            (length, y - 0.25 * UM),
            (length, y + 0.25 * UM),
            (length - 2 * UM, y + 0.25 * UM),
            (0, y + 0.1 * UM),
        ),
        z=depth / 2 - 0.11 * UM,
        depth=0.22 * UM,
        material=bz.Material(3.476**2),
    )
    return design


def rectilinear_simulation():
    design = taper_design()
    return bz.Simulation(
        design=design,
        boundaries=[bz.PML(edges="all", thickness=0.5 * UM)],
        grid_spec=bz.GridSpec.auto(
            min_steps_per_wvl=10,
            wavelength=WAVELENGTH,
            overrides=(
                bz.MeshOverride(
                    center=(design.width / 2, design.height / 2, design.depth / 2),
                    size=(design.width, 1.0 * UM, 0.5 * UM),
                    dl=40e-9,
                ),
            ),
        ),
        run_time=1e-15,
    )


def uniform_simulation():
    return bz.Simulation(design=taper_design(), resolution=50e-9, run_time=1e-15)


def solve(simulation, center, size):
    probe = bz.ModeSource(
        center=center,
        size=size,
        source_time=bz.GaussianPulse(freq0=FREQUENCY, fwidth=FREQUENCY / 10),
        direction="+",
        mode_spec=bz.ModeSpec(num_modes=2),
    )
    return probe.solve_modes(simulation, freqs=np.array([FREQUENCY]))


PLANES = {
    "x": ((5 * UM, 2 * UM, 1.5 * UM), (0, 2 * UM, 2 * UM)),
    "x_near_boundary": ((0.03 * UM, 2 * UM, 1.5 * UM), (0, 2 * UM, 2 * UM)),
    "y": ((3 * UM, 2 * UM, 1.5 * UM), (2 * UM, 0, 2 * UM)),
    "z": ((3 * UM, 2 * UM, 1.5 * UM), (2 * UM, 2 * UM, 0)),
}


@pytest.mark.parametrize("make", [rectilinear_simulation, uniform_simulation])
@pytest.mark.parametrize("plane", sorted(PLANES))
def test_window_raster_mode_solve_matches_full_raster(monkeypatch, make, plane):
    center, size = PLANES[plane]
    simulation = make()

    def no_full_raster(*args, **kwargs):
        raise AssertionError("the slab path must not rasterize the whole domain")

    with monkeypatch.context() as patch:
        patch.setattr(bz.Simulation, "_material_grid", no_full_raster)
        window = solve(simulation, center, size)

    with monkeypatch.context() as patch:
        patch.setattr(bz.Simulation, "_window_raster_grid", lambda self: None)
        full = solve(simulation, center, size)

    for name in ("neffs", "e_fields", "h_fields", "eps_profiles", "eps_profile_fulls"):
        np.testing.assert_array_equal(
            getattr(window, name), getattr(full, name), err_msg=name
        )
    for window_edges, full_edges in zip(
        window.grid_edges, full.grid_edges, strict=True
    ):
        np.testing.assert_array_equal(window_edges, full_edges)
    assert window.crop_slices == full.crop_slices


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_material_window_equals_the_same_cells_of_the_full_raster(axis):
    simulation = rectilinear_simulation()
    grid = simulation._window_raster_grid()
    position = {"z": 0, "y": 1, "x": 2}[axis]
    count = grid.shape_zyx[position]
    start, stop = count // 3, count // 3 + 7
    window, origin = simulation._material_window(grid, axis, start, stop)
    full = simulation._material_grid()
    assert origin[position] == start
    assert window.shape[position] == stop - start

    def interior(values, reference=None):
        # Smoothing in the window's first and last cells cannot see the cells
        # beyond them; the mode solve's pad keeps those cells out of the plane.
        values = np.asarray(values)
        length = (
            values.shape[position]
            if reference is None
            else np.shape(reference)[position]
        )
        first = 0 if reference is None else start
        index = [slice(None)] * values.ndim
        index[position] = slice(first + 1, first + length - 1)
        return values[tuple(index)]

    for name in ("permittivity", "permeability", "conductivity"):
        np.testing.assert_array_equal(
            interior(getattr(window, name)),
            interior(getattr(full, name), getattr(window, name)),
            err_msg=name,
        )
    assert set(window.yee_materials) == set(full.yee_materials)
    for name, values in window.yee_materials.items():
        np.testing.assert_array_equal(
            interior(values), interior(full.yee_materials[name], values), err_msg=name
        )


def test_simulations_with_material_grids_keep_the_full_path():
    simulation = rectilinear_simulation()
    supplied = bz.Simulation(material_grid=simulation._material_grid(), run_time=1e-15)
    assert supplied._window_raster_grid() is None
