"""Solver and prepared-launch views of the shared 3D mode family."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from beamz._region_array import any_nonzero
from beamz.design.material_views import mode_port_folding, static_material_grid
from beamz.devices.modes._sampling import _center_nodes
from beamz.devices.modes.discrete import DiscreteMode, _SolverMode
from beamz.devices.modes.plane import TENSOR_MODE_NORMAL_HALO, mode_plane_normal_bounds
from beamz.devices.modes.specs import ModeData
from beamz.lattice import _FIELD_COMPONENTS, component_axis_offsets_3d, plane_axes_3d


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
    transverse = plane_axes_3d(axis)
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
    # The display also covers dispersive materials outside the solve aperture.
    index = snapped.plane_index - material_origin[normal_dim]
    plane_slice = (slice(None),) * normal_dim + (index,)
    eps = np.asarray(materials.permittivity)
    background = eps[plane_slice]
    corrections = []
    if materials.tensor_dispersion:
        from beamz.simulation.anisotropic import validate_mode_ports

        validate_mode_ports(materials, [port], [])
        base = materials.tensors.get("epsilon", eps[None])
        background = base[(slice(3), *plane_slice)].mean(axis=0, dtype=float)
        for medium, fraction in materials.tensor_dispersion:
            weight = fraction[plane_slice]
            active = weight > 0
            if medium.electric_poles and np.any(active):
                corrections.append((medium, active, weight[active]))

    def bounds(mode: _SolverMode | DiscreteMode) -> tuple[slice, ...]:
        if not isinstance(mode, _SolverMode):
            index = mode.component_indices["E" + axis]
            return tuple(
                slice(s.start, s.stop - 1) for s in index if isinstance(s, slice)
            )
        limits = []
        for name, edges in zip(transverse, mode.grid_edges, strict=True):
            values = grid.axis_edges(name)
            lo, hi = (int(np.argmin(abs(values - v))) for v in (edges[0], edges[-1]))
            limits.append(slice(lo, hi))
        return tuple(limits)

    def sample(mode: _SolverMode | DiscreteMode, out: np.ndarray) -> None:
        if isinstance(mode, _SolverMode):
            fields = mode.fields
        else:
            fields = unit_launch_profiles(mode)
            for name in _FIELD_COMPONENTS:
                offsets = component_axis_offsets_3d(name)
                for dimension, a in enumerate(transverse):
                    if offsets[a] == 0:
                        fields[name] = _center_nodes(fields[name], dimension)
        np.stack([fields[name] for name in _FIELD_COMPONENTS], out=out)

    solver_only = field_representation == "solver"
    folding = mode_port_folding(materials, port)
    frequencies = np.asarray(frequencies)
    # Static planes share their immutable backing across frequencies.
    eps = np.broadcast_to(background, (len(frequencies), *background.shape))
    if corrections:
        eps = eps.copy()
    neffs = np.empty((len(frequencies), spec.num_modes), complex)
    diagnostics = []
    samples = None
    crop: tuple[slice, ...] = ()
    for i, (frequency, profile) in enumerate(zip(frequencies, eps, strict=True)):
        view = materials
        if folding is not None:
            view = static_material_grid(materials, frequency, folding=folding)
        solve_plane = source_plane_solver(
            view,
            spec=spec,
            snapped=snapped,
            direction=signed,
            grid=grid,
            solver_only=solver_only,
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
        info = []
        for j in range(spec.num_modes):
            mode = solve_plane(mode_index=j)
            if samples is None:
                crop = bounds(mode)
                shape = tuple(s.stop - s.start for s in crop)
                samples = np.empty((*neffs.shape, 6, *shape), complex)
            sample(mode, samples[i, j])
            neffs[i, j] = mode.neff
            info.append(mode.diagnostics)
            del mode
        contract = "solver"
        if not solver_only:
            contract = "discrete_tensor" if view.uses_full_permittivity else "discrete"
        diagnostics.append(
            {**info[0], "contract": contract + "_preview", "modes": tuple(info)}
        )
        # Release the per-frequency basis and folded volume.
        del solve_plane, view

        for medium, active, weight in corrections:
            with np.errstate(divide="ignore", invalid="ignore"):
                chi = medium.permittivity_tensor(frequency) - medium.permittivity_matrix
            profile[active] += weight * np.trace(chi).real / 3
    if samples is None:
        raise IndexError("No mode frequencies to preview")
    edges = tuple(
        np.asarray(grid.axis_edges(a))[s.start : s.stop + 1] - offset["xyz".index(a)]
        for a, s in zip(transverse, crop, strict=True)
    )

    return ModeData(
        frequencies=frequencies,
        neffs=neffs,
        e_fields=samples[:, :, :3],
        h_fields=samples[:, :, 3:],
        eps_profiles=eps[(slice(None), *crop)],
        eps_profile_fulls=eps,
        resolution=simulation.resolution,
        solver_direction=str(diagnostics[0].get("solver_direction", signed)),
        axis=axis,
        center=tuple(plane.center),
        plane=plane,
        crop_slices=crop,
        grid_edges=edges,
        transverse_axes=transverse,
        diagnostics=tuple(diagnostics),
    )
