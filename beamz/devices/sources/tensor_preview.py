"""Solver and prepared-launch views of the shared 3D mode family."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from beamz._region_array import any_nonzero
from beamz.design.material_views import (
    mode_port_folding,
    static_material_grid,
)
from beamz.devices.modes.discrete import _SolverMode
from beamz.devices.modes.plane import TENSOR_MODE_NORMAL_HALO, mode_plane_normal_bounds
from beamz.devices.modes.specs import ModeData
from beamz.lattice import component_axis_offsets_3d


def solve_tensor_mode_plane(
    *,
    simulation,
    materials,
    grid,
    plane,
    spec,
    frequencies,
    direction,
    field_representation="solver",
):
    from .mode_launch import (
        snap_source_plane,
        source_plane_solver,
        unit_launch_profiles,
    )
    from .solve import _resolve_solver_direction
    from .specs import plane_axis_and_spans

    offset = getattr(simulation, "coordinate_offset", (0.0, 0.0, 0.0))
    if any(offset) and any(plane is src for src in getattr(simulation, "sources", ())):
        # Simulation-owned sources have already been translated to solver coordinates.
        plane = plane.shifted(tuple(-o for o in offset))
    axis, center, spans = plane_axis_and_spans(plane)
    center = tuple(c + o for c, o in zip(center, offset, strict=True))
    if grid is None:
        # Match compilation's solver-local frame for imported, translated grids.
        grid = materials.grid.translated(tuple(-v for v in materials.grid.origin))
    signed = _resolve_solver_direction(axis, direction)
    transverse = tuple(a for a in ("z", "y", "x") if a != axis)
    snapped = snap_source_plane(
        center, spans, signed, grid.shape_zyx, simulation.resolution, grid
    )
    material_origin = (0, 0, 0)
    normal_dim = "zyx".index(axis)
    if materials is None:
        count = grid.shape_zyx[normal_dim]
        # Include one smoothing neighbour outside the solver halo on each face.
        start, stop = mode_plane_normal_bounds(
            snapped.plane_index,
            snapped.companion_index,
            count,
            TENSOR_MODE_NORMAL_HALO + 1,
        )
        materials = simulation._material_window(axis, start, stop)
        if materials is None:
            materials = simulation._material_grid()
        else:
            material_origin = tuple(start if a == axis else 0 for a in "zyx")
    if any_nonzero(materials.conductivity):
        raise ValueError("3D mode previews require lossless materials")
    port = SimpleNamespace(
        center=center, size=plane.size, mode_spec=spec, direction=signed[0]
    )
    if materials.tensor_dispersion:
        from beamz.simulation.anisotropic import validate_mode_ports

        validate_mode_ports(materials, [port], [])
    folding = mode_port_folding(materials, port)
    solved = []
    eps_planes = []
    contracts = []
    for frequency in frequencies:
        view = (
            static_material_grid(materials, frequency, folding=folding)
            if folding is not None
            else materials
        )
        solve_plane = source_plane_solver(
            view,
            spec=spec,
            snapped=snapped,
            direction=signed,
            grid=grid,
            solver_only=field_representation == "solver",
            basis_cache={},
            frequency=frequency,
            resolution=simulation.resolution,
            dt=simulation.dt,
            grid_shape=grid.shape_zyx,
            material_origin_zyx=material_origin,
            center=center,
            width=spans[0],
            height=spans[1],
            num_modes=spec.num_modes,
        )
        solved.append(
            [solve_plane(mode_index=index) for index in range(spec.num_modes)]
        )
        index = snapped.plane_index - material_origin[normal_dim]
        profile = np.moveaxis(materials.permittivity, normal_dim, 0)[index].copy()
        if materials.tensor_dispersion:
            # The displayed plane also includes dispersive cells outside the solve.
            base = materials.tensors.get(
                "epsilon", np.asarray(materials.permittivity)[None]
            )
            profile = np.moveaxis(base[:3], normal_dim + 1, 0)[index].mean(
                axis=0, dtype=float
            )
            for medium, fraction in materials.tensor_dispersion:
                weight = np.moveaxis(fraction, normal_dim, 0)[index]
                active = weight > 0
                if medium.electric_poles and np.any(active):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        chi = (
                            medium.permittivity_tensor(frequency)
                            - medium.permittivity_matrix
                        )
                    profile[active] += weight[active] * np.trace(chi).real / 3
        eps_planes.append(profile)
        contracts.append(
            "solver_preview"
            if field_representation == "solver"
            else "discrete_tensor_preview"
            if view.uses_full_permittivity
            else "discrete_preview"
        )
        del solve_plane, view  # Release folded volume arrays before the next frequency.

    def collocated(mode):
        if isinstance(mode, _SolverMode):
            return np.stack([mode.fields[prefix + a] for prefix in "EH" for a in "xyz"])
        profiles = unit_launch_profiles(mode)
        fields = []
        for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
            values = profiles[component]
            for dimension, a in enumerate(transverse):
                if component_axis_offsets_3d(component)[a] == 0:
                    edges = np.moveaxis(values, dimension, 0)
                    values = np.moveaxis(0.5 * (edges[:-1] + edges[1:]), 0, dimension)
            fields.append(values)
        return np.stack(fields)

    first = solved[0][0]
    if isinstance(first, _SolverMode):
        crop = tuple(
            slice(
                int(np.argmin(abs(grid.axis_edges(a) - edges[0]))),
                int(np.argmin(abs(grid.axis_edges(a) - edges[-1]))),
            )
            for a, edges in zip(transverse, first.grid_edges, strict=True)
        )
    else:
        index = first.component_indices["E" + axis]
        crop = tuple(slice(s.start, s.stop - 1) for s in index if isinstance(s, slice))
    edges = tuple(
        np.asarray(grid.axis_edges(a))[s.start : s.stop + 1] - offset["xyz".index(a)]
        for a, s in zip(transverse, crop, strict=True)
    )

    fields = np.array([[collocated(m) for m in modes] for modes in solved])
    return ModeData(
        frequencies=np.asarray(frequencies),
        neffs=np.array([[m.neff for m in modes] for modes in solved]),
        e_fields=fields[:, :, :3],
        h_fields=fields[:, :, 3:],
        eps_profiles=np.array([profile[crop] for profile in eps_planes]),
        eps_profile_fulls=np.array(eps_planes),
        resolution=simulation.resolution,
        solver_direction=str(first.diagnostics.get("solver_direction", signed)),
        axis=axis,
        center=tuple(plane.center),
        plane=plane,
        crop_slices=crop,
        grid_edges=edges,
        transverse_axes=transverse,
        diagnostics=tuple(
            {
                **modes[0].diagnostics,
                "contract": contract,
                "modes": tuple(m.diagnostics for m in modes),
            }
            for modes, contract in zip(solved, contracts, strict=True)
        ),
    )
