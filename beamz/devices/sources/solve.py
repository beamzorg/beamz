from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal, cast

import numpy as np

from beamz._region_array import any_nonzero
from beamz.devices.modes.line import (
    cell_permeability,
    prepare_mode_line,
    solve_mode_line,
)
from beamz.devices.modes.plane import SignedAxis, solve_modes
from beamz.devices.modes.specs import ModeData, ModeSpec

from .specs import plane_axis_and_spans


def _require_cell_mode_materials(material_grid, *, operation: str, port=None) -> None:
    """Reject material grids whose propagation coefficients cannot be reproduced.

    With ``port`` (an object with ``center`` and ``size``) only cells near the
    port plane matter: off-diagonal media elsewhere do not enter the mode solve.
    """

    if material_grid is None or not material_grid.uses_full_permittivity:
        return
    if port is not None and "epsilon" in material_grid.tensors:
        from scipy.ndimage import binary_dilation

        from beamz.design.material_views import port_cells

        cell = np.asarray(material_grid.tensors["epsilon"])
        if cell.shape[0] != 6:
            return
        # One extra cell covers Yee supports shared with neighbouring cells.
        coupled = binary_dilation(
            np.any(np.abs(cell[3:]) > 1e-10, axis=0), iterations=1
        )
        if not np.any(coupled & port_cells(material_grid, port.center, port.size)):
            return
    raise ValueError(
        f"{operation} cannot yet reproduce full off-diagonal permittivity. "
        "Use farjadpour_diagonal or solve the mode with a full-tensor path."
    )


def _profile_crop_slices(eps_profile, *, profile_axes, center, size, resolution):
    grid_axis_to_coord_index = {0: 2, 1: 1, 2: 0}
    slices = []
    for dim, grid_axis in enumerate(profile_axes):
        coord_index = grid_axis_to_coord_index[int(grid_axis)]
        span = float(size[coord_index])
        if span <= 0.0 or not np.isfinite(span):
            slices.append(slice(None))
            continue
        midpoint = float(center[coord_index])
        start = int(np.floor((midpoint - 0.5 * span) / resolution))
        stop = int(np.ceil((midpoint + 0.5 * span) / resolution))
        start = int(np.clip(start, 0, eps_profile.shape[dim] - 1))
        stop = int(np.clip(stop, start + 1, eps_profile.shape[dim]))
        slices.append(slice(start, stop))
    return tuple(slices)


def _profile_crop_slices_grid(eps_profile, *, profile_axes, center, size, grid):
    storage_axis = {0: "z", 1: "y", 2: "x"}
    public_coord = {"x": 0, "y": 1, "z": 2}
    slices = []
    for dim, grid_axis in enumerate(profile_axes):
        axis = storage_axis[int(grid_axis)]
        span = float(size[public_coord[axis]])
        if span <= 0.0 or not np.isfinite(span):
            slices.append(slice(None))
            continue
        midpoint = float(center[public_coord[axis]])
        edges = np.asarray(grid.axis_edges(axis), dtype=float)
        start = int(np.searchsorted(edges, midpoint - 0.5 * span, side="right") - 1)
        stop = int(np.searchsorted(edges, midpoint + 0.5 * span, side="left"))
        start = int(np.clip(start, 0, eps_profile.shape[dim] - 1))
        stop = int(np.clip(stop, start + 1, eps_profile.shape[dim]))
        slices.append(slice(start, stop))
    return tuple(slices)


def _simulation_grid_view(simulation):
    fields = getattr(simulation, "fields", None)
    if fields is None or not hasattr(fields, "permittivity"):
        material_grid = simulation._material_grid()
        grid = material_grid
        _require_cell_mode_materials(grid, operation="ModeSource.solve_modes()")
        return grid
    material_grid = getattr(fields, "material_grid", None)
    _require_cell_mode_materials(
        material_grid,
        operation="ModeSource.solve_modes()",
    )
    return SimpleNamespace(
        permittivity=fields.permittivity,
        conductivity=getattr(fields, "conductivity", None),
        permeability=getattr(fields, "permeability", None),
        resolution=float(simulation.resolution),
        design=simulation.design,
        shape=tuple(int(v) for v in fields.permittivity.shape),
        width=float(getattr(simulation.design, "width", 0.0) or 0.0),
        height=float(getattr(simulation.design, "height", 0.0) or 0.0),
        depth=float(getattr(simulation.design, "depth", 0.0) or 0.0),
        tensors=getattr(material_grid, "tensors", {}),
        grid=getattr(fields, "geometry", getattr(simulation, "grid", None)),
    )


def _resolve_solver_direction(axis: str, direction=None) -> str:
    axis = str(axis).lower()
    if direction is None:
        return f"-{axis}"
    direction_str = str(direction).lower()
    if direction_str in {"+", "-"}:
        return f"{direction_str}{axis}"
    if direction_str not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
        raise ValueError(
            "mode solve direction must be one of '+', '-', '+x', '-x', '+y', "
            f"'-y', '+z', or '-z', got {direction!r}."
        )
    if direction_str[-1] != axis:
        raise ValueError(
            f"mode solve direction {direction_str!r} does not match {axis!r}-normal plane."
        )
    return direction_str


@dataclass(frozen=True)
class ModePlaneContext:
    eps: np.ndarray
    axis: str
    center: tuple[float, float, float]
    axis_index: int
    grid_index: int
    eps_profile_full: np.ndarray
    crop_slices: tuple[slice, ...]
    diagonal_permittivity: dict[str, np.ndarray]
    diagonal_permeability: dict[str, np.ndarray]
    profile_edges: tuple[np.ndarray, ...] | None
    transverse_axes: tuple[str, ...]


def mode_plane_context(*, simulation, plane) -> ModePlaneContext:
    grid = _simulation_grid_view(simulation)
    conductivity = getattr(grid, "conductivity", None)
    if conductivity is not None and any_nonzero(conductivity):
        raise ValueError(
            "Mode solving does not yet support conductive material profiles; "
            "the solved mode would not match lossy FDTD propagation."
        )
    eps = np.asarray(grid.permittivity)
    axis, center, _spans = plane_axis_and_spans(plane)
    offset = getattr(simulation, "coordinate_offset", (0.0, 0.0, 0.0))
    center = tuple(c + o for c, o in zip(center, offset, strict=True))
    axis_index = {"z": 0, "y": 1, "x": 2}[axis]
    geometry = getattr(grid, "grid", None)
    if geometry is None:
        grid_index = int(
            np.clip(
                round(center[{"z": 2, "y": 1, "x": 0}[axis]] / simulation.resolution),
                0,
                eps.shape[axis_index] - 1,
            )
        )
    else:
        grid_index = int(
            np.argmin(
                np.abs(
                    np.asarray(geometry.centers(axis))
                    - center[{"z": 2, "y": 1, "x": 0}[axis]]
                )
            )
        )
    eps_profile_full = np.moveaxis(eps, axis_index, 0)[grid_index]
    profile_axes = tuple(index for index in range(eps.ndim) if index != axis_index)
    storage_axis = {0: "z", 1: "y", 2: "x"}
    transverse_axes = tuple(storage_axis[int(index)] for index in profile_axes)
    crop_kwargs = dict(
        eps_profile=eps_profile_full,
        profile_axes=profile_axes,
        center=center,
        size=tuple(float(value) for value in plane.size),
    )
    crop_slices = (
        _profile_crop_slices_grid(**crop_kwargs, grid=geometry)
        if geometry is not None
        else _profile_crop_slices(
            **crop_kwargs, resolution=float(simulation.resolution)
        )
    )
    if geometry is None:
        profile_edges = None
    else:
        profile_edges = []
        for profile_axis, selector in zip(profile_axes, crop_slices, strict=True):
            edges = np.asarray(geometry.axis_edges(storage_axis[int(profile_axis)]))
            start = 0 if selector.start is None else int(selector.start)
            stop = edges.size - 1 if selector.stop is None else int(selector.stop)
            profile_edges.append(edges[start : stop + 1])
        profile_edges = tuple(profile_edges)
    if len(center) != 3:
        raise ValueError(f"Mode-plane centers require three coordinates: {center!r}")
    tensors = dict(getattr(grid, "tensors", {}))

    def diagonal_profiles(name):
        if name not in tensors:
            return {}
        tensor = np.asarray(tensors[name])
        if (
            tensor.ndim != eps.ndim + 1
            or tensor.shape[0] not in (1, 3, 6)
            or tensor.shape[1:] != eps.shape
        ):
            raise ValueError(f"{name} tensor has invalid compact shape {tensor.shape}")
        return {
            component: np.moveaxis(
                tensor[0 if tensor.shape[0] == 1 else index], axis_index, 0
            )[grid_index]
            for index, component in enumerate(("xx", "yy", "zz"))
        }

    return ModePlaneContext(
        eps=eps,
        axis=axis,
        center=(center[0], center[1], center[2]),
        axis_index=axis_index,
        grid_index=grid_index,
        eps_profile_full=eps_profile_full,
        crop_slices=crop_slices,
        diagonal_permittivity=diagonal_profiles("epsilon"),
        diagonal_permeability=diagonal_profiles("mu"),
        profile_edges=profile_edges,
        transverse_axes=transverse_axes,
    )


def solve_mode_plane(
    *,
    simulation,
    plane,
    mode_spec: ModeSpec | None,
    freqs,
    direction=None,
    field_representation: Literal["solver", "launch"] = "solver",
) -> ModeData:
    """Solve modal fields on a finite simulation plane."""
    if field_representation not in {"solver", "launch"}:
        raise ValueError("field_representation must be 'solver' or 'launch'")
    spec = mode_spec or ModeSpec()
    frequencies = np.asarray(freqs, dtype=float).reshape(-1)
    if frequencies.size == 0:
        raise ValueError("Mode solving requires at least one frequency.")

    fields = getattr(simulation, "fields", None)
    materials = getattr(fields, "material_grid", None)
    if (
        materials is None
        and getattr(simulation, "is_3d", False)
        and hasattr(simulation, "_window_raster_grid")
    ):
        # Rasterize only a slab around the plane instead of the whole domain.
        from .tensor_preview import solve_tensor_mode_plane

        solved = solve_tensor_mode_plane(
            simulation=simulation,
            materials=None,
            plane=plane,
            spec=spec,
            frequencies=frequencies,
            direction=direction,
            field_representation=field_representation,
        )
        if solved is not None:
            return solved
    if materials is None and hasattr(simulation, "_material_grid"):
        materials = simulation._material_grid()
    if materials is not None and len(materials.shape) == 3:
        from .tensor_preview import solve_tensor_mode_plane

        return cast(
            ModeData,
            solve_tensor_mode_plane(
                simulation=simulation,
                materials=materials,
                plane=plane,
                spec=spec,
                frequencies=frequencies,
                direction=direction,
                field_representation=field_representation,
            ),
        )
    if field_representation == "launch":
        raise ValueError("Prepared launch previews require a 3D simulation")
    if (materials is not None and len(materials.shape) == 2) or (
        fields is not None and np.ndim(fields.permittivity) == 2
    ):
        grid_view = _simulation_grid_view(simulation)
        axis, center, _ = plane_axis_and_spans(plane)
        offset = getattr(simulation, "coordinate_offset", (0.0, 0.0, 0.0))
        center = tuple(c + o for c, o in zip(center, offset, strict=True))
        geometry = getattr(grid_view, "grid", None)
        if geometry is not None:
            geometry = geometry.translated(tuple(-v for v in geometry.origin))
        if any_nonzero(grid_view.conductivity):
            raise ValueError("2D mode previews require lossless materials")
        polarization = spec.polarization or getattr(grid_view, "polarization", None)
        if polarization is None:
            polarization = getattr(fields, "polarization_2d", "tm")
        context = prepare_mode_line(
            permittivity=grid_view.permittivity,
            center=center,
            size=plane.size,
            axis=axis,
            spec=spec,
            resolution=simulation.resolution,
            grid=geometry,
            permeability=cell_permeability(
                getattr(fields, "material_grid", None) or grid_view
            ),
        )
        signed = _resolve_solver_direction(axis, direction)
        diagnostics = [{} for _ in frequencies]
        solved = [
            solve_mode_line(
                context,
                spec=spec,
                frequency=f,
                resolution=simulation.resolution,
                direction=signed,
                polarization=polarization,
                solver=solve_modes,
                diagnostics=diagnostics[i],
                use_grid_edges=geometry is not None
                and geometry.metric_kind_for(("x", "y")) != "isotropic_uniform",
            )
            for i, f in enumerate(frequencies)
        ]
        return ModeData(
            frequencies=frequencies,
            neffs=np.asarray([v[0] for v in solved]),
            e_fields=np.asarray([v[1] for v in solved]),
            h_fields=np.asarray([v[2] for v in solved]),
            eps_profiles=np.repeat(context.eps[None], len(frequencies), axis=0),
            resolution=float(simulation.resolution),
            solver_direction=signed,
            axis=axis,
            center=tuple(plane.center),
            plane=plane,
            crop_slices=(context.crop,),
            grid_edges=(context.edges - offset[1 if axis == "x" else 0],),
            transverse_axes=(context.transverse_axis,),
            diagnostics=tuple(diagnostics),
        )
    context = mode_plane_context(simulation=simulation, plane=plane)
    coordinate_offset = tuple(
        float(value)
        for value in getattr(simulation, "coordinate_offset", (0.0, 0.0, 0.0))
    )
    eps_profile_full = context.diagonal_permittivity.get("xx", context.eps_profile_full)
    eps_profile = eps_profile_full[context.crop_slices]
    solver_direction = _resolve_solver_direction(context.axis, direction)

    def cropped(mapping, component):
        values = mapping.get(component)
        return None if values is None else values[context.crop_slices]

    solve_diagnostics = [{"field_representation": "solver"} for _ in frequencies]
    solved = [
        solve_modes(
            eps=eps_profile,
            omega=2.0 * np.pi * float(frequency),
            dL=simulation.resolution,
            m=int(spec.num_modes),
            direction=cast(SignedAxis, solver_direction),
            filter_pol=cast(Literal["te", "tm"] | None, spec.polarization),
            target_neff=spec.target_neff,
            return_fields=True,
            eps_yy=cropped(context.diagonal_permittivity, "yy"),
            eps_zz=cropped(context.diagonal_permittivity, "zz"),
            mu_xx=cropped(context.diagonal_permeability, "xx"),
            mu_yy=cropped(context.diagonal_permeability, "yy"),
            mu_zz=cropped(context.diagonal_permeability, "zz"),
            grid_edges=context.profile_edges,
            force_symmetry=spec.force_symmetry,
            mirror_center=tuple(
                context.center[{"x": 0, "y": 1, "z": 2}[a]]
                for a in context.transverse_axes
            ),
            diagnostics=solve_diagnostics[index],
        )
        for index, frequency in enumerate(frequencies)
    ]
    return ModeData(
        diagnostics=tuple(solve_diagnostics),
        frequencies=frequencies,
        neffs=np.asarray([item[0] for item in solved]),
        e_fields=np.asarray([item[1] for item in solved]),
        h_fields=np.asarray([item[2] for item in solved]),
        eps_profiles=np.repeat(eps_profile[None, ...], len(frequencies), axis=0),
        eps_profile_fulls=np.repeat(
            eps_profile_full[None, ...], len(frequencies), axis=0
        ),
        resolution=float(simulation.resolution),
        solver_direction=solver_direction,
        axis=context.axis,
        center=(
            context.center[0] - coordinate_offset[0],
            context.center[1] - coordinate_offset[1],
            context.center[2] - coordinate_offset[2],
        ),
        plane=plane,
        crop_slices=context.crop_slices,
        grid_edges=(
            None
            if context.profile_edges is None
            else tuple(
                np.asarray(edges, dtype=float)
                - coordinate_offset[{"x": 0, "y": 1, "z": 2}[axis]]
                for axis, edges in zip(
                    context.transverse_axes, context.profile_edges, strict=True
                )
            )
        ),
        transverse_axes=context.transverse_axes,
    )
