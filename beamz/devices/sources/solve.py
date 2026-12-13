from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np

from beamz._region_array import any_nonzero
from beamz.devices.modes.line import (
    cell_permeability,
    prepare_mode_line,
    solve_mode_line,
)
from beamz.devices.modes.plane import SignedAxis, _local_diagonal_materials, solve_modes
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


def _simulation_grid_view(simulation: Any, materials: Any = None) -> Any:
    fields = getattr(simulation, "fields", None)
    if fields is None or not hasattr(fields, "permittivity"):
        if materials is None:
            materials = simulation._material_grid()
        _require_cell_mode_materials(materials, operation="ModeSource.solve_modes()")
        return materials
    materials = getattr(fields, "material_grid", None)
    _require_cell_mode_materials(materials, operation="ModeSource.solve_modes()")
    return SimpleNamespace(
        permittivity=fields.permittivity,
        conductivity=getattr(fields, "conductivity", None),
        tensors=getattr(materials, "tensors", {}),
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
    if len(center) != 3:
        raise ValueError(f"Mode-plane centers require three coordinates: {center!r}")
    axis_index = "zyx".index(axis)
    normal = center["xyz".index(axis)]
    geometry = getattr(grid, "grid", None)
    if geometry is None:
        nearest = round(normal / simulation.resolution)
        grid_index = int(np.clip(nearest, 0, eps.shape[axis_index] - 1))
    else:
        grid_index = int(np.argmin(np.abs(np.asarray(geometry.centers(axis)) - normal)))
    eps_profile_full = np.moveaxis(eps, axis_index, 0)[grid_index]
    transverse = tuple(a for a in "zyx"[: eps.ndim] if a != axis)

    # Clip each aperture once, preserving the original edge array for a full span.
    crops = []
    edges = []
    for name, count in zip(transverse, eps_profile_full.shape, strict=True):
        i = "xyz".index(name)
        span = float(plane.size[i])
        values = None if geometry is None else np.asarray(geometry.axis_edges(name))
        if span <= 0 or not np.isfinite(span):
            crops.append(slice(None))
            if values is not None:
                edges.append(values)
            continue
        lo, hi = center[i] - span * 0.5, center[i] + span * 0.5
        if values is None:
            start = int(np.floor(lo / float(simulation.resolution)))
            stop = int(np.ceil(hi / float(simulation.resolution)))
        else:
            start = int(np.searchsorted(values, lo, side="right")) - 1
            stop = int(np.searchsorted(values, hi))
        start = int(np.clip(start, 0, count - 1))
        stop = int(np.clip(stop, start + 1, count))
        crops.append(slice(start, stop))
        if values is not None:
            edges.append(values[start : stop + 1])

    epsilon, mu = _local_diagonal_materials(
        getattr(grid, "tensors", {}), axis_index, grid_index, (), shape=eps.shape
    )
    return ModePlaneContext(
        eps=eps,
        axis=axis,
        center=(center[0], center[1], center[2]),
        axis_index=axis_index,
        grid_index=grid_index,
        eps_profile_full=eps_profile_full,
        crop_slices=tuple(crops),
        diagonal_permittivity=epsilon,
        diagonal_permeability=mu,
        profile_edges=tuple(edges) if geometry is not None else None,
        transverse_axes=transverse,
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
    window_grid = (
        getattr(simulation, "_mode_window_grid", None) if materials is None else None
    )
    if (
        materials is None
        and window_grid is None
        and hasattr(simulation, "_material_grid")
    ):
        materials = simulation._material_grid()
    if window_grid is not None or (materials is not None and len(materials.shape) == 3):
        from .tensor_preview import solve_tensor_mode_plane

        return solve_tensor_mode_plane(
            simulation=simulation,
            materials=materials,
            grid=window_grid,
            plane=plane,
            spec=spec,
            frequencies=frequencies,
            direction=direction,
            field_representation=field_representation,
        )
    if field_representation == "launch":
        raise ValueError("Prepared launch previews require a 3D simulation")
    offset = getattr(simulation, "coordinate_offset", (0.0, 0.0, 0.0))
    resolution = float(simulation.resolution)
    diagnostics = tuple({} for _ in frequencies)
    if (materials is not None and len(materials.shape) == 2) or (
        fields is not None and np.ndim(fields.permittivity) == 2
    ):
        grid_view = _simulation_grid_view(simulation, materials)
        axis, center, _ = plane_axis_and_spans(plane)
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
            permeability=cell_permeability(materials or grid_view),
        )
        signed = _resolve_solver_direction(axis, direction)
        graded = (
            geometry is not None
            and geometry.metric_kind_for(("x", "y")) != "isotropic_uniform"
        )
        solved = [
            solve_mode_line(
                context,
                spec=spec,
                frequency=f,
                resolution=simulation.resolution,
                direction=signed,
                polarization=polarization,
                solver=solve_modes,
                diagnostics=info,
                use_grid_edges=graded,
            )
            for f, info in zip(frequencies, diagnostics, strict=True)
        ]
        profile, full = context.eps, None
        axes, crop = (context.transverse_axis,), (context.crop,)
        edges = (context.edges - offset[1 if axis == "x" else 0],)
        public_center = tuple(plane.center)
    else:
        region = mode_plane_context(simulation=simulation, plane=plane)
        axis, axes, crop = region.axis, region.transverse_axes, region.crop_slices
        signed = _resolve_solver_direction(axis, direction)
        full = region.diagonal_permittivity.get("xx", region.eps_profile_full)
        profile = full[crop]
        x, y, z = (c - float(v) for c, v in zip(region.center, offset, strict=True))
        public_center = (x, y, z)
        edges = (
            None
            if region.profile_edges is None
            else tuple(
                np.asarray(edge, dtype=float) - float(offset["xyz".index(a)])
                for a, edge in zip(axes, region.profile_edges, strict=True)
            )
        )
        mirror = tuple(region.center["xyz".index(a)] for a in axes)
        # Diagonal component profiles are frequency independent.
        eps = {k: v[crop] for k, v in region.diagonal_permittivity.items()}
        mu = {k: v[crop] for k, v in region.diagonal_permeability.items()}
        solved = []
        for frequency, info in zip(frequencies, diagnostics, strict=True):
            info["field_representation"] = "solver"
            fields_at_frequency = solve_modes(
                eps=profile,
                omega=2.0 * np.pi * float(frequency),
                dL=simulation.resolution,
                m=int(spec.num_modes),
                direction=cast(SignedAxis, signed),
                filter_pol=cast(Literal["te", "tm"] | None, spec.polarization),
                target_neff=spec.target_neff,
                return_fields=True,
                grid_edges=region.profile_edges,
                force_symmetry=spec.force_symmetry,
                mirror_center=mirror,
                diagnostics=info,
                eps_yy=eps.get("yy"),
                eps_zz=eps.get("zz"),
                mu_xx=mu.get("xx"),
                mu_yy=mu.get("yy"),
                mu_zz=mu.get("zz"),
            )
            solved.append(fields_at_frequency[:3])

    def profiles(values: np.ndarray) -> np.ndarray:
        # ModeData snapshots each array once, including broadcast profiles.
        return np.broadcast_to(values, (len(frequencies), *values.shape))

    neffs, electric, magnetic = zip(*solved, strict=True)
    return ModeData(
        diagnostics=diagnostics,
        frequencies=frequencies,
        neffs=np.asarray(neffs),
        e_fields=np.asarray(electric),
        h_fields=np.asarray(magnetic),
        eps_profiles=profiles(profile),
        eps_profile_fulls=None if full is None else profiles(full),
        resolution=resolution,
        solver_direction=signed,
        axis=axis,
        center=public_center,
        plane=plane,
        crop_slices=crop,
        grid_edges=edges,
        transverse_axes=axes,
    )
