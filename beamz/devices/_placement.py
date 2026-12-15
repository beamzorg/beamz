from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

_AXES = ("x", "y", "z")
_AXIS_INDEX = {name: i for i, name in enumerate(_AXES)}


def _region_axis(axis, label):
    name = str(axis).lower()
    if name not in _AXES:
        raise ValueError(f"Snapped {label} axis must be one of {_AXES}; got {axis!r}.")
    return name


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
            label = "SnappedInterval physical_bounds"
            if len(raw_bounds) != 2 or not all(map(math.isfinite, raw_bounds)):
                raise ValueError(f"{label} must contain two finite values.")
            if raw_bounds[1] < raw_bounds[0]:
                raise ValueError(f"{label} must be nondecreasing.")
            object.__setattr__(self, "physical_bounds", raw_bounds)

    def _bound(self, side: int) -> float:
        index = (self.start, self.stop)[side]
        if self.edges is not None:
            return self.edges[index]
        if self.physical_bounds is not None:
            return self.physical_bounds[side]
        return index * self.step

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
        return slice(self.start, self.stop)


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
        normal_axis = _region_axis(self.normal_axis, "region normal")
        intervals = {}
        for axis, interval in self.intervals.items():
            normalized_axis = _region_axis(axis, "interval")
            if not isinstance(interval, SnappedInterval):
                raise TypeError(
                    "SnappedRegion intervals must be SnappedInterval values."
                )
            intervals[normalized_axis] = interval
        object.__setattr__(self, "ndim", int(self.ndim))
        object.__setattr__(self, "plane_index", int(self.plane_index))
        object.__setattr__(self, "plane_coord", float(self.plane_coord))
        object.__setattr__(self, "normal_axis", normal_axis)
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
            return self.plane_coord, self.plane_coord
        interval = self.intervals.get(axis)
        return (interval.lower, interval.upper) if interval else (0.0, 0.0)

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


def _cell_range(lo, hi, step, edges):
    if edges is None:
        return math.floor(lo / step), math.ceil(hi / step)
    edges = np.asarray(edges)
    start = int(edges.searchsorted(lo, side="right")) - 1
    return start, int(edges.searchsorted(hi))


def _aperture_slice(
    center: float, extent: float, count: int, step: float, edges: np.ndarray | None
) -> slice:
    """Clip a source aperture to the intersected cells, retaining at least one."""
    if extent <= 0 or not np.isfinite(extent):
        return slice(None)
    start, stop = _cell_range(center - 0.5 * extent, center + 0.5 * extent, step, edges)
    start = max(0, min(start, count - 1))
    return slice(start, max(start + 1, min(stop, count)))


def snap_cell_center(coord: float, step: float, count: int) -> tuple[int, float]:
    if count <= 0:
        return 0, 0.0
    step = float(step)
    idx = max(0, min(np_round_half_even(float(coord) / step - 0.5), count - 1))
    return idx, (float(idx) + 0.5) * step


def snap_edge_interval(
    lower: float, upper: float, step: float, count: int, *, min_cells: int = 1
) -> SnappedInterval:
    return _interval(lower, upper, step, count, min_cells)


def _interval(lower, upper, step, count, min_cells, edges=None):
    step = float(step)
    if count <= 0:
        return SnappedInterval(0, 0, step, edges)
    lo, hi = float(lower), float(upper)
    if hi < lo:
        lo, hi = hi, lo
    eps = 1e-12 * max(abs(lo), abs(hi), abs(step), 1.0) if edges is None else 0.0
    start, stop = _cell_range(lo + eps, hi - eps, step, edges)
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
    step = np.diff(edge_array).min() if count else 0.0
    return _interval(lower, upper, step, count, min_cells, edge_array)


def _centered_bounds(center, extent):
    mid, half = float(center), 0.5 * float(extent)
    return mid - half, mid + half


def _snap_centered(i: int, center, size, *, steps=(), shape=(), edges=(), launch=None):
    """Snap a centered monitor or launch, including its optional companion plane."""
    location = center[i]
    if edges:
        count = len(edges[i]) - 1
        plane, coord = snap_rectilinear_cell_center(location, edges[i])
    else:
        uniform = tuple(zip(steps, reversed(shape), strict=True))
        spacing, count = uniform[i]
        plane, coord = snap_cell_center(location, spacing, count)
    ndim = 3
    companion = edge = None
    if launch is not None:
        ndim, direction = launch
        companion = max(0, plane - 1 if direction > 0 else min(count - 2, plane + 1))
        edge = edges[i][companion + 1] if edges else (companion + 1) * float(spacing)
    intervals = {}
    for j in range(ndim):
        if j == i:
            continue
        if edges:
            bounds = _centered_bounds(center[j], size[j])
            span = snap_rectilinear_edge_interval(*bounds, edges[j])
        else:
            step, n = uniform[j]
            pos = center[j] if j < len(center) else 0.5 * n * float(step)
            span = snap_centered_extent(pos, size[j], step, n)
        intervals[_AXES[j]] = span
    return SnappedRegion(ndim, _AXES[i], plane, coord, intervals, companion, edge)


def snap_axis_aligned_line_region_grid(
    start: tuple[float, ...],
    end: tuple[float, ...],
    grid,
) -> SnappedRegion | None:
    """Snap a 2D line using realized x/y cell edges."""
    return _snap_line(start, end, grid=grid)


def _snap_line(start, end, *, grid=None, steps=(), shape=()):
    begin = float(start[0]), float(start[1])
    finish = float(end[0]), float(end[1])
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
            return SnappedRegion(2, name, *point, {_AXES[other]: span})
    return None


def snap_plane_region_grid(*, center, size, plane_normal: str, grid) -> SnappedRegion:
    """Snap a center/size plane using realized rectilinear edges."""
    edges = grid.x_edges, grid.y_edges, grid.z_edges
    return _snap_centered(_axis_pos(plane_normal), center, size, edges=edges)


def snap_centered_extent(
    center: float, extent: float, step: float, count: int, *, min_cells: int = 1
) -> SnappedInterval:
    return _interval(*_centered_bounds(center, extent), step, count, min_cells)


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
    i = _axis_pos(plane_normal)
    steps = tuple(map(float, (dx, dy, dz)))
    lower = tuple(map(float, start))
    spans = iter((0.0, 0.0) if size is None else size)
    pos = lower[i] if end is None else 0.5 * (lower[i] + float(end[i]))
    point = snap_cell_center(pos, steps[i], shape[-1 - i])
    intervals = {}
    for j, lo in enumerate(lower):
        if j != i:
            hi = lo + float(next(spans)) if end is None else float(end[j])
            intervals[_AXES[j]] = snap_edge_interval(lo, hi, steps[j], shape[-1 - j])
    return SnappedRegion(3, _AXES[i], *point, intervals)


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
    indices: list[int | slice] = [slice(0, 0)] * 3
    for axis, interval in region.intervals.items():
        indices[_AXIS_INDEX[axis]] = interval.as_slice()
    indices[_AXIS_INDEX[region.normal_axis]] = region.plane_index
    return indices[2], indices[1], indices[0]


def np_round_half_even(value: float) -> int:
    return round(float(value))


def _axis_pos(axis: str) -> int:
    return _AXIS_INDEX[str(axis).lower()]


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
    i = _axis_pos(axis)
    ndim = 3 if is_3d else 2
    launch = ndim, direction_sign
    size = [width, width if height is None else height]
    size.insert(i, 0.0)
    if grid is not None:
        edges = tuple(map(grid.axis_edges, _AXES[: max(i + 1, ndim)]))
        return _snap_centered(i, center, size, edges=edges, launch=launch)
    shape = tuple(map(int, grid_shape if is_3d else (1, *grid_shape)))
    return _snap_centered(
        i, center, size, steps=(resolution,) * 3, shape=shape, launch=launch
    )
