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
            object.__setattr__(self, "edges", tuple(map(float, self.edges)))
        if self.physical_bounds is not None:
            raw_bounds = tuple(map(float, self.physical_bounds))
            if len(raw_bounds) != 2 or not np.all(np.isfinite(raw_bounds)):
                raise ValueError(
                    "SnappedInterval physical_bounds must contain two finite values."
                )
            if raw_bounds[1] < raw_bounds[0]:
                raise ValueError(
                    "SnappedInterval physical_bounds must be nondecreasing."
                )
            object.__setattr__(self, "physical_bounds", raw_bounds)

    def _bound(self, side: int) -> float:
        index = (self.start, self.stop)[side]
        if self.edges is not None:
            return self.edges[index]
        return (
            index * self.step
            if self.physical_bounds is None
            else self.physical_bounds[side]
        )

    @property
    def lower(self) -> float:
        return self._bound(0)

    @property
    def upper(self) -> float:
        return self._bound(1)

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
        lower, upper = self.axis_bounds(axis)
        return lower if lower == upper else 0.5 * (lower + upper)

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
        bounds = map(self.axis_bounds, _AXES[: self.ndim])
        return tuple(upper - lower for lower, upper in bounds)


def _aperture_slice(
    center: float, extent: float, count: int, step: float, edges: np.ndarray | None
) -> slice:
    """Clip a source aperture to the intersected cells, retaining at least one."""
    if extent <= 0 or not np.isfinite(extent):
        return slice(None)
    lo, hi = center - 0.5 * extent, center + 0.5 * extent
    if edges is None:
        start, stop = math.floor(lo / step), math.ceil(hi / step)
    else:
        start = int(np.searchsorted(edges, lo, side="right")) - 1
        stop = int(np.searchsorted(edges, hi))
    start = max(0, min(start, count - 1))
    return slice(start, max(start + 1, min(stop, count)))


def snap_cell_center(coord: float, step: float, count: int) -> tuple[int, float]:
    if count <= 0:
        return 0, 0.0
    idx = int(np_round_half_even((float(coord) / float(step)) - 0.5))
    idx = max(0, min(idx, count - 1))
    return idx, (float(idx) + 0.5) * float(step)


def snap_edge_interval(
    lower: float, upper: float, step: float, count: int, *, min_cells: int = 1
) -> SnappedInterval:
    return _interval(lower, upper, float(step), count, min_cells)


def _interval(lower, upper, step, count, min_cells, edges=None):
    if count <= 0:
        return SnappedInterval(0, 0, step, edges)
    lo, hi = sorted((float(lower), float(upper)))
    if edges is None:
        eps = 1e-12 * max(abs(lo), abs(hi), abs(step), 1.0)
        start, stop = math.floor((lo + eps) / step), math.ceil((hi - eps) / step)
    else:
        # Computing an edge as center +/- width/2 may differ by a few ULPs
        # from multiplying a cell index by dl. Ignore only arithmetic noise.
        tol = min(0.25 * step, 8 * math.ulp(max(abs(lo), abs(hi), step)))
        start = int(np.searchsorted(edges, lo + tol, side="right")) - 1
        stop = int(np.searchsorted(edges, hi - tol))
    start, stop = max(0, start), min(count, stop)
    need = max(1, int(min_cells))
    if stop - start < need:
        mid = 0.5 * (lo + hi)
        cell = (
            math.floor(mid / step)
            if edges is None
            else snap_rectilinear_cell_center(mid, edges)[0]
        )
        start = max(0, min(cell, count - need))
        stop = min(count, start + need)
    return SnappedInterval(start, stop, step, edges)


def snap_rectilinear_cell_center(coord: float, edges) -> tuple[int, float]:
    """Snap a coordinate to the nearest physical cell center."""
    edge_array = np.asarray(edges, dtype=np.float64)
    centers = 0.5 * (edge_array[:-1] + edge_array[1:])
    if centers.size == 0:
        return 0, 0.0
    index = int(np.argmin(np.abs(centers - float(coord))))
    return index, float(centers[index])


def snap_rectilinear_edge_interval(
    lower: float, upper: float, edges, *, min_cells: int = 1
) -> SnappedInterval:
    """Snap physical bounds to the overlapping rectilinear cells."""
    edge_array = np.asarray(edges, dtype=np.float64)
    count = max(0, edge_array.size - 1)
    step = float(np.min(np.diff(edge_array))) if count else 0.0
    return _interval(lower, upper, step, count, min_cells, edge_array)


def snap_axis_aligned_line_region_grid(
    start: tuple[float, ...],
    end: tuple[float, ...],
    grid,
) -> SnappedRegion | None:
    """Snap a 2D line using realized x/y cell edges."""
    return _snap_line(start, end, grid=grid)


def _snap_line(start, end, *, grid=None, steps=(), shape=()):
    begin, finish = tuple(map(float, start[:2])), tuple(map(float, end[:2]))
    if grid is None:
        tol = 1e-9 * max(*map(abs, steps), 1.0)
    else:
        tol = 1e-12 * max(*map(abs, (*begin, *finish)), grid.minimum_spacing, 1.0)
    for axis, name in enumerate("xy"):
        if abs(begin[axis] - finish[axis]) <= tol:
            other = 1 - axis
            coord = 0.5 * (begin[axis] + finish[axis])
            bounds = begin[other], finish[other]
            if grid is None:
                point = snap_cell_center(coord, steps[axis], shape[other])
                span = snap_edge_interval(*bounds, steps[other], shape[axis])
            else:
                edges = grid.x_edges, grid.y_edges
                point = snap_rectilinear_cell_center(coord, edges[axis])
                span = snap_rectilinear_edge_interval(*bounds, edges[other])
            return SnappedRegion(2, name, *point, {"xy"[other]: span})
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
    center: float, extent: float, step: float, count: int, *, min_cells: int = 1
) -> SnappedInterval:
    mid, half = float(center), 0.5 * float(extent)
    return snap_edge_interval(mid - half, mid + half, step, count, min_cells=min_cells)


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
    return _snap_launch(**locals())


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
    return _snap_launch(**locals())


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
    return _snap_line(start, end, steps=(dx, dy), shape=shape)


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


def _snap_launch(
    *,
    center,
    width,
    height,
    axis,
    direction_sign,
    is_3d,
    grid=None,
    grid_shape=(),
    resolution=0.0,
) -> SnappedRegion:
    axis = str(axis).lower()
    location = center[_axis_pos(axis)]
    if grid is None:
        shape = grid_shape if is_3d else (1, *grid_shape)
        counts = dict(zip("zyx", map(int, shape), strict=True))
        n = counts[axis]
        plane, coord = snap_cell_center(location, resolution, n)
    else:
        edges = np.asarray(grid.axis_edges(axis))
        n = edges.size - 1
        plane, coord = snap_rectilinear_cell_center(location, edges)

    companion = max(0, plane - 1 if direction_sign > 0 else min(n - 2, plane + 1))
    edge = (
        (companion + 1) * float(resolution)
        if grid is None
        else float(edges[companion + 1])
    )
    extents = (width, width if height is None else height)
    intervals = {}
    for a, extent in zip("xyz".replace(axis, ""), extents, strict=True):
        if a == "z" and not is_3d:
            continue
        i = _axis_pos(a)
        if grid is None:
            pos = center[i] if i < len(center) else 0.5 * counts[a] * float(resolution)
            intervals[a] = snap_centered_extent(pos, extent, resolution, counts[a])
        else:
            pos, half = float(center[i]), 0.5 * float(extent)
            intervals[a] = snap_rectilinear_edge_interval(
                pos - half, pos + half, grid.axis_edges(a)
            )
    return SnappedRegion(
        3 if is_3d else 2, axis, plane, coord, intervals, companion, edge
    )
