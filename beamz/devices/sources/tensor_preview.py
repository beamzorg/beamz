"""Solver and prepared-launch views of the shared 3D mode family."""

from __future__ import annotations

import numpy as np

from beamz._region_array import any_nonzero
from beamz.design.material_views import mode_port_folding, static_material_grid
from beamz.devices.modes.spatial._sampling import _center_component
from beamz.devices.modes.spatial.discrete import DiscreteMode, _SolverMode
from beamz.devices.modes.spatial.plane import (
    TENSOR_MODE_NORMAL_HALO,
    mode_plane_normal_bounds,
)
from beamz.devices.modes.specs import ModeData
from beamz.lattice import _FIELD_COMPONENTS, plane_axes_3d
from beamz.lattice import component_axis_offsets_3d as component_axis_offsets_3d


def _preview_bounds(mode: _SolverMode | DiscreteMode, grid, axis):
    if not isinstance(mode, _SolverMode):
        index = mode.component_indices["E" + axis]
        spans = (part for part in index if isinstance(part, slice))
        return tuple(slice(span.start, span.stop - 1) for span in spans)
    limits = []
    for name, edges in zip(plane_axes_3d(axis), mode.grid_edges, strict=True):
        values = grid.axis_edges(name)
        lo, hi = (int(np.argmin(abs(values - edge))) for edge in (edges[0], edges[-1]))
        limits.append(slice(lo, hi))
    return tuple(limits)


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
    from .mode_launch import _source_plane_request, unit_launch_profiles
    from .solve import _preview_port, _public_edges

    offset = getattr(simulation, "coordinate_offset", (0.0, 0.0, 0.0))
    if any(offset) and any(plane is src for src in getattr(simulation, "sources", ())):
        # Simulation-owned sources have already been translated to solver coordinates.
        plane = plane.shifted(tuple(-o for o in offset))
    port = _preview_port(plane, spec, direction, offset)
    axis = port.axis
    if grid is None:
        # Match compilation's solver-local frame for imported, translated grids.
        grid = materials.grid.translated(tuple(-v for v in materials.grid.origin))
    transverse = plane_axes_3d(axis)
    snapped, request = _source_plane_request(
        port, grid.shape_zyx, simulation.resolution, grid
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
    # The display also covers dispersive materials outside the solve aperture.
    index = snapped.plane_index - material_origin[normal_dim]
    plane_slice = (slice(None),) * normal_dim + (index,)
    eps = np.asarray(materials.permittivity)
    background = eps[plane_slice]
    corrections = []
    if materials.tensor_dispersion:
        from beamz.simulation.compile.physics.anisotropic import validate_mode_ports

        validate_mode_ports(materials, [port], [])
        base = materials.tensors.get("epsilon", eps[None])
        background = base[(slice(3), *plane_slice)].mean(axis=0, dtype=float)
        for medium, fraction in materials.tensor_dispersion:
            weight = fraction[plane_slice]
            active = weight > 0
            if medium.electric_poles and np.any(active):
                corrections.append((medium, active, weight[active]))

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
        solve_plane = request(
            view,
            solver_only=solver_only,
            basis_cache={},
            frequency=frequency,
            dt=simulation.dt,
            material_origin_zyx=material_origin,
            num_modes=spec.num_modes,
        )
        info = []
        for j in range(spec.num_modes):
            mode = solve_plane(mode_index=j)
            if samples is None:
                crop = _preview_bounds(mode, grid, axis)
                shape = tuple(s.stop - s.start for s in crop)
                samples = np.empty((*neffs.shape, 6, *shape), complex)
            if isinstance(mode, _SolverMode):
                fields = mode.fields
            else:
                fields = unit_launch_profiles(mode)
                for name in _FIELD_COMPONENTS:
                    fields[name] = _center_component(fields[name], name, transverse)
            np.stack([fields[name] for name in _FIELD_COMPONENTS], out=samples[i, j])
            neffs[i, j] = mode.neff
            info.append(mode.diagnostics)
            del mode, fields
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
        grid.axis_edges(a)[s.start : s.stop + 1]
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
        solver_direction=str(
            diagnostics[0].get("solver_direction", port.signed_direction)
        ),
        axis=axis,
        center=tuple(plane.center),
        plane=plane,
        crop_slices=crop,
        grid_edges=_public_edges(transverse, edges, offset),
        transverse_axes=transverse,
        diagnostics=tuple(diagnostics),
    )
