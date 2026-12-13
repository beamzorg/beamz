from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

_AXES = ("x", "y", "z")


@dataclass(frozen=True)
class SnappedInterval:
    start: int
    stop: int
    step: float
    edges: tuple[float, ...] | None = None
    physical_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", int(self.start))
        object.__setattr__(self, "stop", int(self.stop))
        object.__setattr__(self, "step", float(self.step))
        if self.edges is not None:
            object.__setattr__(
                self, "edges", tuple(float(value) for value in self.edges)
            )
        if self.physical_bounds is not None:
            raw_bounds = tuple(float(value) for value in self.physical_bounds)
            if len(raw_bounds) != 2 or not np.all(np.isfinite(raw_bounds)):
                raise ValueError(
                    "SnappedInterval physical_bounds must contain two finite values."
                )
            bounds = (raw_bounds[0], raw_bounds[1])
            if bounds[1] < bounds[0]:
                raise ValueError(
                    "SnappedInterval physical_bounds must be nondecreasing."
                )
            object.__setattr__(self, "physical_bounds", bounds)

    @property
    def lower(self) -> float:
        if self.edges is not None:
            return float(self.edges[int(self.start)])
        if self.physical_bounds is not None:
            return self.physical_bounds[0]
        return float(self.start) * float(self.step)

    @property
    def upper(self) -> float:
        if self.edges is not None:
            return float(self.edges[int(self.stop)])
        if self.physical_bounds is not None:
            return self.physical_bounds[1]
        return float(self.stop) * float(self.step)

    @property
    def center(self) -> float:
        return 0.5 * (self.lower + self.upper)

    @property
    def size(self) -> float:
        return max(0.0, self.upper - self.lower)

    def as_slice(self) -> slice:
        return slice(int(self.start), int(self.stop))


@dataclass(frozen=True)
class SnappedRegion:
    ndim: int
    normal_axis: str
    plane_index: int
    plane_coord: float
    intervals: Mapping[str, SnappedInterval] = field(default_factory=dict)
    companion_index: int | None = None
    companion_coord: float | None = None

    def __post_init__(self) -> None:
        normal_axis = str(self.normal_axis).lower()
        if normal_axis not in _AXES:
            raise ValueError(
                f"Snapped region normal axis must be one of {_AXES}; "
                f"got {self.normal_axis!r}."
            )
        intervals = {}
        for axis, interval in self.intervals.items():
            normalized_axis = str(axis).lower()
            if normalized_axis not in _AXES:
                raise ValueError(
                    f"Snapped interval axis must be one of {_AXES}; got {axis!r}."
                )
            if not isinstance(interval, SnappedInterval):
                raise TypeError(
                    "SnappedRegion intervals must be SnappedInterval values."
                )
            intervals[normalized_axis] = interval
        object.__setattr__(self, "ndim", int(self.ndim))
        object.__setattr__(self, "normal_axis", normal_axis)
        object.__setattr__(self, "plane_index", int(self.plane_index))
        object.__setattr__(self, "plane_coord", float(self.plane_coord))
        object.__setattr__(self, "intervals", MappingProxyType(intervals))
        if self.companion_index is not None:
            object.__setattr__(self, "companion_index", int(self.companion_index))
        if self.companion_coord is not None:
            object.__setattr__(self, "companion_coord", float(self.companion_coord))

    def axis_interval(self, axis: str) -> SnappedInterval | None:
        return self.intervals.get(str(axis).lower())

    def axis_coord(self, axis: str) -> float:
        axis = str(axis).lower()
        if axis == self.normal_axis:
            return float(self.plane_coord)
        interval = self.axis_interval(axis)
        if interval is None:
            return 0.0
        return float(interval.center)

    def axis_bounds(self, axis: str) -> tuple[float, float]:
        axis = str(axis).lower()
        if axis == self.normal_axis:
            coord = float(self.plane_coord)
            return coord, coord
        interval = self.axis_interval(axis)
        if interval is None:
            return 0.0, 0.0
        return float(interval.lower), float(interval.upper)

    @property
    def start(self) -> tuple[float, ...]:
        return tuple(self.axis_bounds(axis)[0] for axis in _AXES[: self.ndim])

    @property
    def end(self) -> tuple[float, ...]:
        return tuple(self.axis_bounds(axis)[1] for axis in _AXES[: self.ndim])

    @property
    def center(self) -> tuple[float, ...]:
        return tuple(self.axis_coord(axis) for axis in _AXES[: self.ndim])

    @property
    def size(self) -> tuple[float, ...]:
        return tuple(
            self.axis_bounds(axis)[1] - self.axis_bounds(axis)[0]
            for axis in _AXES[: self.ndim]
        )


def snap_cell_center(coord: float, step: float, count: int) -> tuple[int, float]:
    if count <= 0:
        return 0, 0.0
    idx = int(np_round_half_even((float(coord) / float(step)) - 0.5))
    idx = max(0, min(idx, count - 1))
    return idx, (float(idx) + 0.5) * float(step)


def snap_edge_interval(
    lower: float,
    upper: float,
    step: float,
    count: int,
    *,
    min_cells: int = 1,
) -> SnappedInterval:
    if count <= 0:
        return SnappedInterval(0, 0, float(step))

    lo = min(float(lower), float(upper))
    hi = max(float(lower), float(upper))
    eps = 1e-12 * max(abs(lo), abs(hi), abs(float(step)), 1.0)

    start = int(math.floor((lo + eps) / float(step)))
    stop = int(math.ceil((hi - eps) / float(step)))

    start = max(0, min(start, count))
    stop = max(0, min(stop, count))

    need = max(1, int(min_cells))
    if stop - start < need:
        center = 0.5 * (lo + hi)
        cell = int(math.floor(center / float(step)))
        cell = max(0, min(cell, count - 1))
        start = cell
        stop = min(count, cell + need)
        start = max(0, stop - need)

    return SnappedInterval(start=int(start), stop=int(stop), step=float(step))


def snap_rectilinear_cell_center(coord: float, edges) -> tuple[int, float]:
    """Snap a coordinate to the nearest physical cell center."""
    edge_array = np.asarray(edges, dtype=np.float64)
    centers = 0.5 * (edge_array[:-1] + edge_array[1:])
    if centers.size == 0:
        return 0, 0.0
    index = int(np.argmin(np.abs(centers - float(coord))))
    return index, float(centers[index])


def snap_rectilinear_edge_interval(
    lower: float,
    upper: float,
    edges,
    *,
    min_cells: int = 1,
) -> SnappedInterval:
    """Snap physical bounds to the overlapping rectilinear cells."""
    edge_array = np.asarray(edges, dtype=np.float64)
    count = max(0, edge_array.size - 1)
    if count == 0:
        return SnappedInterval(0, 0, 0.0, tuple(edge_array))
    lo, hi = sorted((float(lower), float(upper)))
    start = int(np.searchsorted(edge_array, lo, side="right") - 1)
    stop = int(np.searchsorted(edge_array, hi, side="left"))
    start = max(0, min(start, count))
    stop = max(0, min(stop, count))
    need = max(1, int(min_cells))
    if stop - start < need:
        cell, _ = snap_rectilinear_cell_center(0.5 * (lo + hi), edge_array)
        start = max(0, min(cell, count - need))
        stop = min(count, start + need)
    representative = float(np.min(np.diff(edge_array)))
    return SnappedInterval(
        int(start),
        int(stop),
        representative,
        tuple(float(value) for value in edge_array),
    )


def snap_axis_aligned_line_region_grid(
    start: tuple[float, ...],
    end: tuple[float, ...],
    grid,
) -> SnappedRegion | None:
    """Snap a 2D line using realized x/y cell edges."""
    edges = grid.x_edges, grid.y_edges
    a, b = tuple(map(float, start[:2])), tuple(map(float, end[:2]))
    tol = 1e-12 * max(*map(abs, (*a, *b)), grid.minimum_spacing, 1.0)
    for i, normal in enumerate("xy"):
        if abs(a[i] - b[i]) <= tol:
            j = 1 - i
            point = snap_rectilinear_cell_center(0.5 * (a[i] + b[i]), edges[i])
            span = snap_rectilinear_edge_interval(a[j], b[j], edges[j])
            return SnappedRegion(2, normal, *point, {"xy"[j]: span})
    return None


def snap_plane_region_grid(*, center, size, plane_normal: str, grid) -> SnappedRegion:
    """Snap a center/size plane using realized rectilinear edges."""
    axis = str(plane_normal).lower()
    edges = {"x": grid.x_edges, "y": grid.y_edges, "z": grid.z_edges}
    point = snap_rectilinear_cell_center(float(center[_axis_pos(axis)]), edges[axis])
    intervals = {}
    for i, a in enumerate(_AXES):
        if a != axis:
            value, half = float(center[i]), float(size[i]) * 0.5
            intervals[a] = snap_rectilinear_edge_interval(
                value - half, value + half, edges[a]
            )
    return SnappedRegion(3, axis, *point, intervals)


def snap_centered_extent(
    center: float,
    extent: float,
    step: float,
    count: int,
    *,
    min_cells: int = 1,
) -> SnappedInterval:
    half = 0.5 * float(extent)
    return snap_edge_interval(
        float(center) - half,
        float(center) + half,
        step,
        count,
        min_cells=min_cells,
    )


def snap_mode_source_region(
    *,
    center: tuple[float, ...],
    width: float,
    height: float | None,
    axis: str,
    direction_sign: float,
    grid_shape: tuple[int, ...],
    resolution: float,
    is_3d: bool,
) -> SnappedRegion:
    axis = str(axis).lower()
    counts = _counts_by_axis(grid_shape, is_3d)
    n = counts[axis]
    plane, coord = snap_cell_center(center[_axis_pos(axis)], resolution, n)
    companion = max(0, plane - 1 if direction_sign > 0 else min(n - 2, plane + 1))
    extents = (width, width if height is None else height)
    intervals = {}
    for a, extent in zip("xyz".replace(axis, ""), extents, strict=True):
        if a == "z" and not is_3d:
            continue
        i = _axis_pos(a)
        pos = center[i] if i < len(center) else 0.5 * counts[a] * float(resolution)
        intervals[a] = snap_centered_extent(pos, extent, resolution, counts[a])
    return SnappedRegion(
        3 if is_3d else 2,
        axis,
        plane,
        coord,
        intervals,
        companion,
        (companion + 1) * float(resolution),
    )


def snap_mode_source_region_grid(
    *,
    center: tuple[float, ...],
    width: float,
    height: float | None,
    axis: str,
    direction_sign: float,
    grid,
    is_3d: bool,
) -> SnappedRegion:
    """Snap a mode launch to the realized rectilinear Yee grid."""
    axis = str(axis).lower()
    edges = np.asarray(grid.axis_edges(axis))
    plane, coord = snap_rectilinear_cell_center(center[_axis_pos(axis)], edges)
    companion = max(
        0, plane - 1 if direction_sign > 0 else min(edges.size - 3, plane + 1)
    )
    extents = (width, width if height is None else height)
    intervals = {}
    for a, extent in zip("xyz".replace(axis, ""), extents, strict=True):
        if a == "z" and not is_3d:
            continue
        pos, half = float(center[_axis_pos(a)]), 0.5 * float(extent)
        intervals[a] = snap_rectilinear_edge_interval(
            pos - half, pos + half, grid.axis_edges(a)
        )
    return SnappedRegion(
        3 if is_3d else 2,
        axis,
        plane,
        coord,
        intervals,
        companion,
        float(edges[companion + 1]),
    )


def snap_axis_aligned_line_region(
    start: tuple[float, ...],
    end: tuple[float, ...],
    dx: float,
    dy: float,
    shape: tuple[int, ...],
) -> SnappedRegion | None:
    if len(start) < 2 or len(end) < 2 or len(shape) != 2:
        raise ValueError(
            "A 2D line region requires two coordinates and a rank-2 shape."
        )
    dxdy = (dx, dy)
    a, b = tuple(map(float, start[:2])), tuple(map(float, end[:2]))
    tol = 1e-9 * max(abs(dx), abs(dy), 1.0)
    for i, normal in enumerate("xy"):
        if abs(a[i] - b[i]) <= tol:
            j = 1 - i
            point = snap_cell_center(0.5 * (a[i] + b[i]), dxdy[i], shape[j])
            span = snap_edge_interval(a[j], b[j], dxdy[j], shape[i])
            return SnappedRegion(2, normal, *point, {"xy"[j]: span})
    return None


def snap_plane_region(
    *,
    start: tuple[float, ...],
    end: tuple[float, ...] | None,
    plane_normal: str,
    size: tuple[float, ...] | None,
    dx: float,
    dy: float,
    dz: float,
    shape: tuple[int, ...],
) -> SnappedRegion:
    if len(start) != 3 or (end is not None and len(end) != 3) or len(shape) != 3:
        raise ValueError("A 3D plane region requires rank-3 coordinates and shape.")
    if size is not None and len(size) != 2:
        raise ValueError("A 3D plane size requires two tangential extents.")
    axis = str(plane_normal).lower()
    i = _axis_pos(axis)
    steps = tuple(map(float, (dx, dy, dz)))
    lower = tuple(map(float, start))
    spans = iter((0.0, 0.0) if size is None else size)
    pos = lower[i] if end is None else 0.5 * (lower[i] + float(end[i]))
    point = snap_cell_center(pos, steps[i], shape[2 - i])
    intervals = {}
    for j, a in enumerate(_AXES):
        if j == i:
            continue
        hi = lower[j] + float(next(spans)) if end is None else float(end[j])
        intervals[a] = snap_edge_interval(lower[j], hi, steps[j], shape[2 - j])
    return SnappedRegion(3, axis, *point, intervals)


def line_region_points(region: SnappedRegion) -> list[tuple[int, int]]:
    vertical = region.normal_axis == "x"
    span = region.axis_interval("y" if vertical else "x")
    if span is None:
        return []
    k = region.plane_index
    return [(k, i) if vertical else (i, k) for i in range(span.start, span.stop)]


def _monitor_plane(
    monitor, grid, step: float | None, shape: tuple | None, axis: str | None = None
) -> SnappedRegion:
    """Resolve the same monitor support in the compiler and detached analysis."""
    if grid is not None:
        normal = monitor.plane_normal if axis is None else axis
        return snap_plane_region_grid(
            center=monitor.center, size=monitor.size, plane_normal=normal, grid=grid
        )
    region = monitor.get_snapped_region(dx=step, dy=step, dz=step, field_shape=shape)
    if region is None:
        raise ValueError("3D analysis plane requires a snapped monitor region.")
    return region


def plane_region_slices(
    region: SnappedRegion,
) -> tuple[int | slice, int | slice, int | slice]:
    indices: dict[str, int | slice] = {
        a: interval.as_slice() for a, interval in region.intervals.items()
    }
    indices[region.normal_axis] = region.plane_index
    return (
        indices.get("z", slice(0, 0)),
        indices.get("y", slice(0, 0)),
        indices.get("x", slice(0, 0)),
    )


def np_round_half_even(value: float) -> int:
    return int(round(float(value)))


def _axis_pos(axis: str) -> int:
    return {"x": 0, "y": 1, "z": 2}[str(axis).lower()]


def _counts_by_axis(grid_shape: tuple[int, ...], is_3d: bool) -> dict[str, int]:
    if is_3d:
        nz, ny, nx = (int(v) for v in grid_shape)
        return {"x": nx, "y": ny, "z": nz}
    ny, nx = (int(v) for v in grid_shape)
    return {"x": nx, "y": ny, "z": 1}
