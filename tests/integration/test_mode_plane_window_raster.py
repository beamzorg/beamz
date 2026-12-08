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
        patch.setattr(bz.Simulation, "_material_window", lambda *args: None)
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
    grid = simulation.grid
    position = {"z": 0, "y": 1, "x": 2}[axis]
    count = grid.shape_zyx[position]
    start, stop = count // 3, count // 3 + 7
    window = simulation._material_window(axis, start, stop)
    full = simulation._material_grid()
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


def test_simulations_with_material_grids_keep_the_full_path(monkeypatch):
    simulation = rectilinear_simulation()
    supplied = bz.Simulation(material_grid=simulation._material_grid(), run_time=1e-15)

    def no_window(*args):
        pytest.fail("A supplied material grid must not be rasterized again")

    monkeypatch.setattr(bz.Simulation, "_material_window", no_window)
    solve(supplied, *PLANES["x"])


@pytest.mark.parametrize(
    "boundary", [bz.Periodic(axes="x"), bz.Bloch(axes="x", wavevector=(1, 0, 0))]
)
@pytest.mark.parametrize("x", [0.025 * UM, 5.975 * UM, 3 * UM])
def test_periodic_mode_plane_matches_full_raster(monkeypatch, boundary, x):
    design = taper_design()
    design += bz.Box(
        center=(5.8 * UM, 2 * UM, 1.5 * UM),
        size=(0.4 * UM, UM, 0.5 * UM),
        material=bz.Material(9),
    )
    sim = bz.Simulation(
        design=design, resolution=50e-9, run_time=1e-15, boundaries=[boundary]
    )
    center, size = (x, 2 * UM, 1.5 * UM), PLANES["x"][1]
    reference = bz.Simulation(material_grid=sim._material_grid(), time=sim.time)
    full = solve(reference, center, size)
    if x == 3 * UM:

        def no_full(*args):
            pytest.fail("Interior periodic ports should keep the slab optimization")

        monkeypatch.setattr(bz.Simulation, "_material_grid", no_full)
    actual = solve(sim, center, size)
    for name in ("neffs", "e_fields", "h_fields"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(full, name))


@pytest.mark.parametrize("covered", [False, True])
def test_remote_conductivity_uses_painted_materials(covered):
    design = taper_design()
    box = dict(center=(5.8 * UM, 2 * UM, 1.5 * UM), size=(0.4 * UM, UM, 0.5 * UM))
    design += bz.Box(**box, material=bz.Material(9, conductivity=1))
    if covered:
        design += bz.Box(**box, material=bz.Material(9))
    sim = bz.Simulation(design=design, resolution=50e-9, run_time=1e-15)
    supplied = bz.Simulation(material_grid=sim._material_grid(), time=sim.time)
    if covered:
        actual = solve(sim, *PLANES["x_near_boundary"])
        full = solve(supplied, *PLANES["x_near_boundary"])
        np.testing.assert_array_equal(actual.neffs, full.neffs)
    else:
        for inputs in (sim, supplied):
            with pytest.raises(
                ValueError, match="3D mode previews require lossless materials"
            ):
                solve(inputs, *PLANES["x_near_boundary"])


def test_design_with_custom_rasterizer_uses_its_material_grid():
    class ConductiveDesign(bz.Design):
        def rasterize(self, resolution, **kwargs):
            conductive = self.updated_copy(background=bz.Material(4, conductivity=1))
            return bz.Design.rasterize(conductive, resolution, **kwargs)

    design = ConductiveDesign(width=6 * UM, height=4 * UM, depth=3 * UM)
    sim = bz.Simulation(design=design, resolution=100e-9, run_time=1e-15)
    with pytest.raises(ValueError, match="3D mode previews require lossless materials"):
        solve(sim, *PLANES["x"])


def test_remote_tensor_preserves_full_raster_validation():
    from beamz.design.raster import RasterOptions

    design = taper_design()
    design += bz.Box(
        center=(5.8 * UM, 2 * UM, 1.5 * UM),
        size=(0.4 * UM, UM, 0.5 * UM),
        material=bz.Material((9, 9, 9, 0.5, 0, 0)),
    )
    sim = bz.Simulation(
        design=design,
        resolution=100e-9,
        run_time=1e-15,
        raster_options=RasterOptions(smoothing="volume"),
    )
    with pytest.raises(ValueError, match="node-centered off-diagonal raster tensor"):
        solve(sim, *PLANES["x_near_boundary"])


def test_volume_smoothed_preview_matches_compiled_launch(monkeypatch):
    from beamz.design.raster import RasterOptions
    from beamz.devices.sources import mode_launch

    center, size = PLANES["x"]
    source = bz.ModeSource(
        center=center,
        size=size,
        direction="+",
        source_time=bz.GaussianPulse(freq0=FREQUENCY, fwidth=FREQUENCY / 10),
    )
    sim = bz.Simulation(
        design=taper_design(),
        resolution=100e-9,
        run_time=1e-15,
        raster_options=RasterOptions(smoothing="volume"),
        sources=[source],
    )
    preview = source.solve_modes(sim, field_representation="launch")
    solve_launch = mode_launch.solve_mode_plane_3d
    launched = []

    def record(*args, **kwargs):
        mode = solve_launch(*args, **kwargs)
        launched.append(mode.neff)
        return mode

    monkeypatch.setattr(mode_launch, "solve_mode_plane_3d", record)
    sim.compile(backend="jax", num_steps=1)
    np.testing.assert_allclose(preview.neffs[0], launched, rtol=1e-9)


def test_remote_tensor_keeps_full_launch_diagnostics():
    from beamz.design.raster import RasterOptions

    design = bz.Design(width=6 * UM, height=4 * UM, depth=3 * UM)
    design += bz.Polygon(
        vertices=((5 * UM, UM), (5.8 * UM, 2 * UM), (5 * UM, 3 * UM)),
        z=UM,
        depth=0.5 * UM,
        material=bz.Material(9),
    )
    sim = bz.Simulation(
        design=design,
        resolution=100e-9,
        run_time=1e-15,
        raster_options=RasterOptions(smoothing="farjadpour_full"),
    )
    center, size = PLANES["x_near_boundary"]
    source = bz.ModeSource(
        center=center,
        size=size,
        direction="+",
        source_time=bz.GaussianPulse(freq0=FREQUENCY, fwidth=FREQUENCY / 10),
    )
    actual = source.solve_modes(sim, field_representation="launch")
    assert actual.diagnostics[0]["contract"] == "discrete_tensor_preview"


def test_graded_y_launch_preview_matches_compiled_fields(monkeypatch):
    from beamz.devices.sources import compiler
    from beamz.lattice import component_axis_offsets_3d

    sim = rectilinear_simulation().updated_copy(boundaries=[])
    center, size = PLANES["y"]
    source = bz.ModeSource(
        center=center,
        size=size,
        direction="+",
        power=4.0,
        source_time=bz.GaussianPulse(freq0=FREQUENCY, fwidth=FREQUENCY / 10),
    )
    plan_launch = compiler.plan_mode_source_launch
    profiles = {}

    def record(src, *args, **kwargs):
        plan = plan_launch(src, *args, **kwargs)
        profiles[src.direction] = plan.field_profile.components
        return plan

    monkeypatch.setattr(compiler, "plan_mode_source_launch", record)
    for direction in ("+", "-"):
        src = source.updated_copy(direction=direction)
        sim.updated_copy(sources=[src]).compile(backend="jax", num_steps=1)
        preview = src.solve_modes(sim, field_representation="launch")
        assert (
            preview.solver_direction
            == preview.diagnostics[0]["solver_direction"]
            == "+y"
        )
        assert src.solve_modes(sim).solver_direction == direction + "y"
        for family, fields in (("E", preview.e_fields), ("H", preview.h_fields)):
            for i, axis in enumerate("xyz"):
                component = family + axis
                # Compilation scales its Yee profiles by sqrt(power); the preview
                # displays the unit-power profile at transverse cell centres.
                expected = profiles[direction][component] / np.sqrt(src.power)
                for dim, transverse in enumerate(("z", "x")):
                    if component_axis_offsets_3d(component)[transverse] == 0:
                        v = np.moveaxis(expected, dim, 0)
                        expected = np.moveaxis((v[1:] + v[:-1]) / 2, 0, dim)
                np.testing.assert_allclose(
                    fields[0, 0, i],
                    expected,
                    rtol=1e-8,
                    atol=1e-9,
                    err_msg=f"{direction}y {component}",
                )


@pytest.mark.parametrize(
    ("translated", "padded"), [(False, False), (True, False), (False, True)]
)
def test_tensor_pole_preview_matches_compiled_modes_at_each_frequency(
    monkeypatch, translated, padded
):
    from dataclasses import replace

    from beamz.design.material_views import static_material_grid
    from beamz.devices.sources import mode_launch

    design = bz.Design(
        width=3.6 * UM, height=2.4 * UM, depth=2.2 * UM, material=bz.Material(1.444**2)
    )
    core = bz.AnisotropicMedium(
        4.0,
        electric_poles=[
            bz.TensorPole.lorentz(2.0, resonance=3 * 2 * np.pi * FREQUENCY, damping=0.0)
        ],
    )
    design += bz.Box(
        center=(1.8 * UM, 1.22 * UM, 1.14 * UM),
        size=(3.6 * UM, 0.59 * UM, 0.32 * UM),
        material=core,
    )
    sim = bz.Simulation(design=design, resolution=80e-9, run_time=1e-15)
    center = (1.39 * UM, (0.6 if padded else 1.2) * UM, 1.1 * UM)
    if translated:
        shift = (5 * UM, -3 * UM, 2 * UM)
        materials = sim._material_grid()
        sim = bz.Simulation(
            material_grid=replace(
                materials, grid=materials.grid.translated(shift), tensors={}
            ),
            time=sim.time,
        )
        center = tuple(a + b for a, b in zip(center, shift, strict=True))
    src = bz.ModeSource(
        center=center,
        size=(0, (0.4 if padded else 1.6) * UM, 1.4 * UM),
        mode_spec=bz.ModeSpec(solver_padding_cells=(9, 0) if padded else 0),
        direction="+",
        source_time=bz.GaussianPulse(freq0=FREQUENCY, fwidth=FREQUENCY / 10),
    )
    frequencies = [FREQUENCY, 1.1 * FREQUENCY]
    compiled = []
    solve_launch = mode_launch.solve_mode_plane_3d

    def record(*args, **kwargs):
        mode = solve_launch(*args, **kwargs)
        compiled.append(mode.neff)
        return mode

    with monkeypatch.context() as patch:
        patch.setattr(mode_launch, "solve_mode_plane_3d", record)
        for freq in frequencies:
            src_f = src.updated_copy(source_time=replace(src.source_time, freq0=freq))
            sim.updated_copy(sources=[src_f]).compile(backend="jax", num_steps=1)
    assert len(compiled) == len(frequencies)
    sim = sim.updated_copy(sources=[src])
    expected = [core.permittivity_tensor(f)[0, 0].real for f in frequencies]
    for representation in ("solver", "launch"):
        external = src.solve_modes(
            sim, freqs=frequencies, field_representation=representation
        )
        stored = sim.sources[0].solve_modes(
            sim, freqs=frequencies, field_representation=representation
        )
        for preview in (external, stored):
            np.testing.assert_allclose(preview.neffs[:, 0], compiled, rtol=1e-7)
            np.testing.assert_allclose(preview.center, center, atol=1e-16)
            if not padded:
                np.testing.assert_allclose(
                    preview.eps_profiles.max(axis=(1, 2)), expected, rtol=1e-6
                )
            np.testing.assert_array_equal(
                preview.eps_profiles,
                preview.eps_profile_fulls[(slice(None), *preview.crop_slices)],
            )
            np.testing.assert_allclose(
                preview.eps_profile_fulls.max(axis=(1, 2)), expected, rtol=1e-6
            )
        for a, b in zip(external.grid_edges, stored.grid_edges, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-16)
    if padded:
        # Force full, unconditional material folding as an independent reference.
        for i, freq in enumerate(frequencies):
            frozen = bz.Simulation(
                material_grid=static_material_grid(sim._material_grid(), freq),
                time=sim.time,
            )
            oracle = src.solve_modes(frozen, freqs=[freq])
            assert compiled[i] == pytest.approx(oracle.neffs[0, 0], rel=1e-7)
        bare = src.solve_modes(sim, mode_spec=bz.ModeSpec())
        assert bare.eps_profile_fulls.max() == pytest.approx(expected[0])
        assert bare.eps_profiles.max() < expected[0]


def test_longitudinal_tensor_pole_inside_companion_halo():
    core = bz.AnisotropicMedium(
        2.5**2,
        electric_poles=[
            bz.TensorPole.lorentz(
                (2, 2, 2, 0.4, 0, 0), resonance=6 * np.pi * FREQUENCY, damping=0.0
            )
        ],
    )
    design = bz.Design(
        width=3 * UM, height=3 * UM, depth=2 * UM, material=bz.Material(1.44**2)
    )
    design += bz.Box(
        center=(1.5 * UM, 1.5 * UM, UM),
        size=(3 * UM, 0.4 * UM, 0.4 * UM),
        material=bz.Material(2.5**2),
    )
    design += bz.Box(
        center=(1.8 * UM, 1.5 * UM, UM),
        size=(0.4 * UM, 0.4 * UM, 0.4 * UM),
        material=core,
    )
    src = bz.ModeSource(
        center=(1.525 * UM, 1.5 * UM, UM),
        size=(0, UM, 0.8 * UM),
        direction="+",
        source_time=bz.GaussianPulse(freq0=FREQUENCY, fwidth=0.1 * FREQUENCY),
    )
    sim = bz.Simulation(design=design, sources=[src], resolution=50e-9, run_time=1e-15)
    for rep in ("launch", "solver"):
        with pytest.raises(ValueError, match="longitudinally invariant"):
            src.solve_modes(sim, field_representation=rep)
    with pytest.raises(ValueError, match="longitudinally invariant"):
        sim.compile(backend="jax", num_steps=1)
