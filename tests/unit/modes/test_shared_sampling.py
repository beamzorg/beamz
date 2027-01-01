"""Frames shared by modal previews, launch sampling, and TF/SF injection."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from beamz.design.grid import RectilinearGrid
from beamz.devices.modes import discrete, plane
from beamz.devices.modes._sampling import launch_samples
from beamz.devices.modes.specs import ModeSpec
from beamz.devices.sources.mode_launch import snap_source_plane, source_plane_solver
from beamz.devices.sources.planar_tfsf import (
    build_incident_3d_phasor_state,
    deembed_3d_phasor_profiles,
)
from beamz.devices.sources.specs import FieldProfile3D
from beamz.lattice import component_axis_offsets_3d, component_shapes, plane_axes_3d


@pytest.fixture
def grid():
    return RectilinearGrid(
        *(np.arange(count, dtype=float) ** 1.3 for count in (7, 8, 9))
    )


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("sign", [-1, 1])
def test_carrier_uses_physical_yee_space_and_time_gauge(grid, axis, sign):
    shapes = component_shapes(grid.shape_zyx)
    fields = SimpleNamespace(
        geometry=grid, **{name: np.empty(shape) for name, shape in shapes.items()}
    )
    depth, row, column = (3 if name == axis else slice(1, 4) for name in "zyx")
    support = depth, row, column
    samples = np.arange(9).reshape(3, 3) + 2j
    profile = FieldProfile3D(
        components=dict.fromkeys(shapes, samples),
        indices=dict.fromkeys(shapes, support),
        axis=axis,
        direction_sign=sign,
        omega=2.3,
        k_axis=sign * 0.41,
        phase_ref_coord=2.5,
        phase_plane_coord=2.3,
        grid=grid,
    )
    electric_time, magnetic_time = 0.25, 0.125
    state = build_incident_3d_phasor_state(
        profile,
        fields,
        resolution=1.0,
        t_e=electric_time,
        t_h=magnetic_time,
        masked=False,
        max_shift=1,
    )
    recovered = deembed_3d_phasor_profiles(
        profile, state, fields, resolution=1.0, t_e=electric_time, t_h=magnetic_time
    )
    for name in shapes:
        time = electric_time if name.startswith("E") else magnetic_time
        staggered = (name[1] == axis) == name.startswith("E")
        position = grid.axis_edges(axis)[4] if staggered else grid.centers(axis)[3]
        phase = profile.omega * time - sign * 0.41 * (position - 2.5)
        np.testing.assert_allclose(state[name][support], samples * np.exp(1j * phase))
        np.testing.assert_allclose(recovered[name], samples)


@pytest.mark.parametrize("axis", "xyz")
@pytest.mark.parametrize("interior", [(False, False), (True, False), (True, True)])
def test_launch_sampling_matches_complex_line_interpolation_on_graded_grid(
    grid, axis, interior
):
    transverse = plane_axes_3d(axis)
    shape = tuple(len(grid.centers(name)) for name in transverse)
    spec = SimpleNamespace(grid=grid, transverse_axes=transverse)
    generator = np.random.default_rng(42)
    values = generator.normal(size=shape) + 1j * generator.normal(size=shape)
    for name in component_shapes(grid.shape_zyx):
        reference = values
        for dimension, tangent in enumerate(transverse):
            centers = grid.centers(tangent)
            target = (
                centers
                if component_axis_offsets_3d(name)[tangent]
                else grid.axis_edges(tangent)
            )
            points = target if interior[dimension] else target[:-1]
            reference = np.apply_along_axis(
                lambda row, points=points, samples=centers: np.interp(
                    points, samples, row, left=0, right=0
                ),
                dimension,
                reference,
            )
        np.testing.assert_allclose(
            launch_samples(values, name, spec, interior_high=interior),
            reference,
            atol=1e-14,
        )


def test_centered_port_preserves_both_edges_of_an_interior_aperture():
    step = 0.04 * 1e-6
    grid = RectilinearGrid(*(np.arange(n + 1) * step for n in (128, 72, 64)))

    def aperture(offset):
        snapped = snap_source_plane(
            (24 * step, (36 + offset) * step, (32 + offset) * step),
            (48 * step, 40 * step),
            "+x",
            grid.shape_zyx,
            step,
            grid,
        )
        return [
            (snapped.intervals[axis].start, snapped.intervals[axis].stop)
            for axis in "yz"
        ]

    assert aperture(0) == [(12, 60), (12, 52)]
    assert aperture(-1e-6) == [(11, 60), (11, 52)]
    assert aperture(1e-6) == [(12, 61), (12, 53)]


@pytest.mark.parametrize("padding", [2, 4, 12])
def test_padded_solve_preserves_launch_span_and_staggering(padding):
    step = 0.04 * 1e-6
    nz, ny = 40 + 2 * padding, 48 + 2 * padding
    spec = discrete.ModePlaneSpec(
        scalar_permittivity=np.ones((nz, ny)),
        frequency=2e14,
        resolution=step,
        dt=4e-17,
        axis="x",
        direction="+x",
        transverse_axes=("z", "y"),
        grid_shape=(nz, ny, 8),
        center=(4 * step, ny / 2 * step, nz / 2 * step),
        width=48 * step,
        height=40 * step,
        plane_index=3,
        offset_index=2,
        interior_high=(True, True),
    )
    fields = {
        name: np.full((nz, ny), float(name in ("Ey", "Hz")), dtype=complex)
        for name in component_shapes(spec.grid_shape)
    }
    profiles, indices, _, _ = discrete._build_profiles(fields, spec)
    assert profiles["Ey"].shape == (45, 52)
    assert profiles["Ez"].shape == (44, 53)
    assert indices["Ey"][0].start == indices["Ey"][1].start == padding - 2


def test_multimode_preview_extracts_material_window_once():
    shape = (7, 8, 9)
    center = (4.5e-7, 4e-7, 3.5e-7)
    spans = (6e-7, 5e-7)
    fields = SimpleNamespace(
        permittivity=np.full(shape, 4.0),
        permeability=np.ones(shape),
        uses_direct_yee_materials=False,
    )
    snapped = snap_source_plane(center, spans, "+x", shape, 1e-7, None)
    with (
        patch.object(
            plane, "_local_component_materials", wraps=plane._local_component_materials
        ) as sample,
        patch.object(
            discrete, "_shared_mode_basis", wraps=discrete._shared_mode_basis
        ) as basis,
    ):
        solve = source_plane_solver(
            fields,
            spec=ModeSpec(num_modes=2, polarization=None),
            snapped=snapped,
            direction="+x",
            grid=None,
            solver_only=True,
            basis_cache={},
            frequency=2e14,
            dt=1e-16,
            resolution=1e-7,
            grid_shape=shape,
            center=center,
            width=spans[0],
            height=spans[1],
            num_modes=2,
        )
        modes = [solve(mode_index=index) for index in (1, 0)]
    assert sample.call_count == 1
    first, second = (call.args[0] for call in basis.call_args_list)
    assert first.scalar_permittivity is second.scalar_permittivity
    assert first.component_permittivity is second.component_permittivity
    assert not first.scalar_permittivity.flags.writeable
    assert (first.mode_index, second.mode_index) == (1, 0)
    assert [mode.diagnostics["mode_index"] for mode in modes] == [1, 0]
