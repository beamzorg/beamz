"""Physics- and geometry-aware solver grid-spacing policies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, cast

import numpy as np

from beamz.const import LIGHT_SPEED
from beamz.design.grid import _AXES, RectilinearGrid
from beamz.design.mesher import _cell_count, _GradedMesher, _unique_coordinates
from beamz.design.structures import Polygon, Structure, _outline, _positive

_AXIS_NORMAL_THRESHOLD = 0.2
_EQUIVALENT_ENVELOPE_RATIO = 1.05


def _xyz(values: Any, name: str, *, fill: float | None = None) -> tuple:
    """Extend planar overrides and snapping points to three physical axes."""
    axes = (
        tuple(map(float, values))
        if fill is not None
        else tuple(None if v is None else float(v) for v in values)
    )
    if len(axes) == 2:
        return (*axes, fill)
    if len(axes) != 3:
        raise ValueError(f"{name} must contain two or three values.")
    return axes


@dataclass(frozen=True, slots=True)
class MeshOverride:
    """Specify a meshing-only rectangular region with explicit axis spacings.

    ``None`` disables the override along an axis. An enforced override replaces
    material-derived spacing constraints in its region; a normal override can
    only refine them. With ``exact=True``, the override is enforced and must
    contain an integer number of cells at the requested spacing.
    """

    center: tuple[float, ...]
    size: tuple[float, ...]
    dl: float | tuple[float | None, ...]
    enforced: bool = False
    exact: bool = False

    def __post_init__(self) -> None:
        center = _xyz(self.center, "MeshOverride center", fill=0.0)
        size = _xyz(self.size, "MeshOverride size", fill=np.inf)
        if not np.all(np.isfinite(center)):
            raise ValueError("MeshOverride center must be finite.")
        if any(np.isnan(value) or value <= 0.0 for value in size):
            raise ValueError("MeshOverride size must contain positive values.")
        spacing = (
            (float(cast(float, self.dl)),) * 3
            if np.isscalar(self.dl)
            else _xyz(self.dl, "MeshOverride dl")
        )
        if all(value is None for value in spacing) or any(
            value is not None and (not 0.0 < value < np.inf) for value in spacing
        ):
            raise ValueError("MeshOverride dl must contain a positive spacing.")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "dl", spacing)
        exact = bool(self.exact)
        object.__setattr__(self, "enforced", bool(self.enforced) or exact)
        object.__setattr__(self, "exact", exact)

    @property
    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            tuple(c - 0.5 * s for c, s in zip(self.center, self.size, strict=True)),
            tuple(c + 0.5 * s for c, s in zip(self.center, self.size, strict=True)),
        )  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class GridSpec:
    """Configure automatic or explicit FDTD spatial discretization.

    Parameters
    ----------
    min_steps_per_wvl : float, default=10.0
        Minimum cells per wavelength inside the highest-index material.
    wavelength : float, optional
        Vacuum wavelength in metres used to derive automatic resolution.
    resolution : float, optional
        Explicit uniform cell size in metres. When present, it takes precedence
        over ``wavelength`` and ``min_steps_per_wvl``.
    courant : float, default=0.99
        Fraction of the dimensional Courant stability limit used for time steps.
    max_scale : float, default=1.3
        Hard maximum ratio between neighboring cell widths on a graded axis.
    min_steps_per_sim_size : float, default=10.0
        Minimum number of cells across each active simulation dimension.
    min_feature_cells : float, default=1.0
        Minimum target cells across detected structure thicknesses and gaps.
        Values above one opt into additional geometry-driven refinement beyond
        the material-wavelength target.
    dl_min, dl_max : float, optional
        Global lower and upper bounds for local automatic cell-width targets.
    overrides : tuple[MeshOverride, ...]
        Rectangular regions that refine or replace automatic spacing targets.
    snapping_points : tuple[tuple[float | None, ...], ...]
        User coordinates that must be grid edges along the selected axes.
    max_cells_per_axis : int, optional
        Safety limit for realized cells along any active axis. ``None`` disables it.
    max_total_cells : int, optional
        Safety limit for the active Cartesian cell product. ``None`` disables it.
    """

    min_steps_per_wvl: float = 10.0
    wavelength: float | None = None
    resolution: float | None = None
    courant: float = 0.99
    max_scale: float = 1.3
    min_steps_per_sim_size: float = 10.0
    min_feature_cells: float = 1.0
    dl_min: float | None = None
    dl_max: float | None = None
    overrides: tuple[MeshOverride, ...] = ()
    snapping_points: tuple[tuple[float | None, ...], ...] = ()
    max_cells_per_axis: int | None = 200_000
    max_total_cells: int | None = 20_000_000

    @property
    def is_automatic(self) -> bool:
        """Return whether this policy realizes a geometry-aware grid.

        Returns
        -------
        bool
            ``True`` when no explicit uniform resolution was supplied.
        """
        return self.resolution is None

    def __post_init__(self) -> None:
        for name in (
            "min_steps_per_wvl",
            "courant",
            "max_scale",
            "min_steps_per_sim_size",
            "min_feature_cells",
        ):
            _positive(f"GridSpec {name}", getattr(self, name))
        if float(self.courant) > 1.0:
            raise ValueError("GridSpec courant cannot exceed one.")
        if not 1.0 < float(self.max_scale) < 2.0:
            raise ValueError("GridSpec max_scale must be strictly between 1 and 2.")
        for name in ("wavelength", "resolution", "dl_min", "dl_max"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or float(value) <= 0.0):
                raise ValueError(f"GridSpec {name} must be positive and finite.")
        for name in ("max_cells_per_axis", "max_total_cells"):
            value = getattr(self, name)
            if value is None:
                continue
            integer = int(value)
            if isinstance(value, (bool, np.bool_)) or integer != value or integer <= 0:
                raise ValueError(f"GridSpec {name} must be a positive integer or None.")
            object.__setattr__(self, name, integer)
        if (
            self.dl_min is not None
            and self.dl_max is not None
            and self.dl_min > self.dl_max
        ):
            raise ValueError("GridSpec dl_min cannot exceed dl_max.")
        overrides = tuple(self.overrides)
        if any(not isinstance(value, MeshOverride) for value in overrides):
            raise TypeError("GridSpec overrides must contain MeshOverride values.")
        points = tuple(
            _xyz(p, "GridSpec snapping points") for p in self.snapping_points
        )
        if any(v is not None and not np.isfinite(v) for point in points for v in point):
            raise ValueError("GridSpec snapping points must be finite.")
        object.__setattr__(self, "overrides", overrides)
        object.__setattr__(self, "snapping_points", points)

    @classmethod
    def auto(
        cls,
        *,
        min_steps_per_wvl: float = 10.0,
        wavelength: float | None = None,
        courant: float = 0.99,
        max_scale: float = 1.3,
        min_steps_per_sim_size: float = 10.0,
        min_feature_cells: float = 1.0,
        dl_min: float | None = None,
        dl_max: float | None = None,
        overrides: tuple[MeshOverride, ...] = (),
        snapping_points: tuple[tuple[float | None, ...], ...] = (),
        max_cells_per_axis: int | None = 200_000,
        max_total_cells: int | None = 20_000_000,
    ) -> GridSpec:
        """Create a wavelength- and geometry-aware nonuniform grid policy.

        Returns
        -------
        GridSpec
            Immutable wavelength-driven grid policy.
        """
        return cls(
            min_steps_per_wvl=float(min_steps_per_wvl),
            wavelength=wavelength,
            courant=float(courant),
            max_scale=float(max_scale),
            min_steps_per_sim_size=float(min_steps_per_sim_size),
            min_feature_cells=float(min_feature_cells),
            dl_min=dl_min,
            dl_max=dl_max,
            overrides=overrides,
            snapping_points=snapping_points,
            max_cells_per_axis=max_cells_per_axis,
            max_total_cells=max_total_cells,
        )

    @classmethod
    def uniform(
        cls,
        resolution: float,
        *,
        courant: float = 0.99,
        max_cells_per_axis: int | None = 200_000,
        max_total_cells: int | None = 20_000_000,
    ) -> GridSpec:
        """Create a grid specification with an explicit uniform cell size.

        Returns
        -------
        GridSpec
            Immutable uniform-grid policy.
        """
        return cls(
            resolution=float(resolution),
            courant=float(courant),
            max_cells_per_axis=max_cells_per_axis,
            max_total_cells=max_total_cells,
        )

    def _target_spacing(self, *, max_index: float = 1.0) -> float:
        """Return the explicit or wavelength-derived target spacing."""
        if self.resolution is not None:
            return float(self.resolution)
        if self.wavelength is None:
            raise ValueError(
                "GridSpec.auto requires wavelength when resolution is absent."
            )
        return float(self.wavelength) / (
            max(float(max_index), 1.0) * float(self.min_steps_per_wvl)
        )

    def realize(self, design: Any) -> RectilinearGrid:
        """Realize this policy for a concrete design domain and material stack.

        Returns
        -------
        RectilinearGrid
            Physical grid edges satisfying this policy for ``design``.
        """
        # Both builders check the grid budget as they realize the axes.
        if self.is_automatic:
            return _realize_graded_grid(design, self)
        return _realize_uniform_grid(design, self._target_spacing(), spec=self)

    def resolve_time_step(
        self, resolution: float | RectilinearGrid, *, dims: int
    ) -> float:
        """Return a Courant-limited time step in seconds.

        Returns
        -------
        float
            Courant-limited time step in seconds.
        """
        if isinstance(resolution, RectilinearGrid):
            active_axes = _AXES if int(dims) == 3 else _AXES[:2]
            return resolution.cfl_time_step(self.courant, active_axes=active_axes)
        speed = LIGHT_SPEED * np.sqrt(float(max(1, int(dims))))
        return float(self.courant) * float(resolution) / speed


def _validate_grid_shape_budget(
    shape: tuple[int, int, int],
    spec: GridSpec,
    *,
    dimensions: int,
    context: str,
    minimum_spacing: float | None = None,
) -> None:
    """Reject predicted cell counts before allocating edge or material arrays."""
    dims = 3 if int(dimensions) == 3 else 2
    active_shape = shape[:dims]
    total_cells = math.prod(active_shape)
    axis_limit, total_limit = spec.max_cells_per_axis, spec.max_total_cells
    oversized = [
        f"{axis}={count:,}"
        for axis, count in zip(_AXES, active_shape, strict=False)
        if axis_limit is not None and count > axis_limit
    ]
    violations = []
    if oversized:
        violations.append(
            f"axis limit {axis_limit:,} exceeded by {', '.join(oversized)}"
        )
    if total_limit is not None and total_cells > total_limit:
        violations.append(
            f"total limit {total_limit:,} exceeded by {total_cells:,} cells"
        )
    if not violations:
        return
    bytes_per_cell = 128 if dims == 3 else 64
    estimated_gib = total_cells * bytes_per_cell / 1024**3
    spacing_detail = ""
    if minimum_spacing is not None:
        spacing_detail = f" The smallest requested spacing is {minimum_spacing:.6g}."
    raise ValueError(
        f"Grid budget exceeded before allocation for predicted active shape "
        f"{active_shape} ({context}; estimated setup storage {estimated_gib:.2f} "
        f"GiB): {'; '.join(violations)}.{spacing_detail} Increase the matching "
        "GridSpec budget explicitly, raise dl_min, or relax local refinement."
    )


def _material_index(material: Any) -> float:
    maximum = getattr(material, "max_permittivity", None)
    if maximum is None:
        raise ValueError("Automatic meshing requires finite material permittivity.")
    value = float(np.real(maximum))
    if not 0.0 < value < np.inf:
        raise ValueError("Automatic meshing requires positive material permittivity.")
    return float(np.sqrt(max(value, 1.0)))


def _realize_uniform_grid(
    design: Any,
    resolution: float,
    *,
    spec: GridSpec | None = None,
    dimensions: int | None = None,
    resolution_z: float | None = None,
) -> RectilinearGrid:
    """Use one edge construction for design rasterization and simulation setup."""
    spacing = float(resolution)
    if not 0.0 < spacing < np.inf:
        raise ValueError("Uniform grid resolution must be positive and finite.")
    dz = spacing if resolution_z is None else _positive("resolution_z", resolution_z)
    if dimensions is None:
        dimensions = 3 if float(design.depth) > 0 else 2
    if dimensions == 3 and not math.isclose(
        dz, spacing, rel_tol=32 * np.finfo(float).eps
    ):
        raise ValueError(
            "Scalar design rasterization requires the same x, y, and z spacing."
        )

    nx = _cell_count(float(design.width) / spacing, ulps=16)
    ny = _cell_count(float(design.height) / spacing, ulps=16)
    nz = _cell_count(float(design.depth) / dz, ulps=16) if dimensions == 3 else 1
    if spec is not None:
        _validate_grid_shape_budget(
            (nx, ny, nz),
            spec,
            dimensions=dimensions,
            context="uniform spacing preflight",
            minimum_spacing=spacing,
        )
    upper = nx * spacing, ny * spacing, nz * dz if dimensions == 3 else 1.0
    return RectilinearGrid.uniform((0.0, 0.0, 0.0), upper, (nx, ny, nz))


def _structure_bounds(structure):
    if hasattr(structure, "lower") and hasattr(structure, "upper"):
        return structure.lower, structure.upper
    if hasattr(structure, "radius") and not getattr(structure, "vertices", ()):
        center = np.asarray(structure.center, dtype=float)
        return center - structure.radius, center + structure.radius
    vertices = np.asarray(getattr(structure, "vertices", ()), dtype=float)
    if vertices.ndim != 2 or len(vertices) < 3:
        raise TypeError(f"Cannot derive meshing bounds for {type(structure).__name__}.")
    xy = vertices[:, :2]
    base = getattr(structure, "z", None)
    if base is None:
        base = vertices[:, 2].min() if vertices.shape[1] > 2 else 0.0
    return (*xy.min(axis=0), base), (
        *xy.max(axis=0),
        base + getattr(structure, "depth", 0.0),
    )


def _polygon_opposing_features(structure: Polygon):
    """Return reliable local distances between opposing material faces.

    Boundary vertex spacing is deliberately excluded: refining a curved polygon's
    tessellation must not change its physical mesh target.
    """
    from shapely.geometry import LineString
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.geometry.polygon import orient

    geometry = orient(ShapelyPolygon(*_outline(structure)), sign=1.0)
    if geometry.is_empty or not geometry.is_valid:
        return

    def normals(vectors):
        unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        return np.column_stack((-unit[:, 1], unit[:, 0]))

    if not geometry.interiors and geometry.equals(geometry.convex_hull):
        coordinates = np.asarray(geometry.exterior.coords[:-1])
        directions = normals(np.roll(coordinates, -1, axis=0) - coordinates)
        widths = [np.ptp(coordinates @ normal) for normal in directions]
        index = int(np.argmin(widths))
        width = float(widths[index])
        if 0.0 < width < np.inf:
            bounds = geometry.bounds
            yield bounds[:2], bounds[2:], width, directions[index]
        return

    rings = [ring.coords for ring in (geometry.exterior, *geometry.interiors)]
    segments = sorted(
        (start, end, ring_id, local_id)
        for ring_id, ring in enumerate(rings)
        for local_id, (start, end) in enumerate(pairwise(ring))
        if np.linalg.norm(np.subtract(end, start)) > np.finfo(float).tiny
    )
    if len(segments) < 2:
        return
    start_array, end_array, ring_ids, local_ids = map(
        np.asarray, zip(*segments, strict=True)
    )
    vectors = end_array - start_array
    # Oriented exterior and interior rings both keep material on their left.
    inward_normals = normals(vectors)
    midpoints = 0.5 * (start_array + end_array)
    tolerance = 128.0 * np.finfo(float).eps * max(1.0, *geometry.bounds)
    geometry_with_tolerance = geometry.buffer(tolerance)

    def cross(left, right):
        return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]

    for index, normal in enumerate(inward_normals):
        offsets = start_array - midpoints[index]
        denominators = cross(normal, vectors)
        with np.errstate(divide="ignore", invalid="ignore"):
            ray_distances = cross(offsets, vectors) / denominators
            segment_positions = cross(offsets, normal) / denominators
        same_ring = ring_ids == ring_ids[index]
        local_delta = np.abs(local_ids - local_ids[index])
        ring_size = len(rings[ring_ids[index]]) - 1
        adjacent = same_ring & ((local_delta <= 1) | (local_delta >= ring_size - 1))
        valid = ~adjacent
        valid &= np.einsum("ij,j->i", inward_normals, normal) < -0.95
        valid &= np.abs(denominators) > tolerance
        valid &= np.abs(ray_distances) > tolerance
        valid &= segment_positions >= -1e-12
        valid &= segment_positions <= 1.0 + 1e-12
        candidates = np.flatnonzero(valid)
        order = np.argsort(np.abs(ray_distances[candidates]), kind="stable")
        first_point = midpoints[index]
        for other in candidates[order]:
            signed_distance = float(ray_distances[other])
            distance = abs(signed_distance)
            second_point = first_point + signed_distance * normal
            connector = LineString((first_point, second_point))
            if (
                not geometry_with_tolerance.covers(connector)
                and connector.intersection(geometry).length > tolerance
            ):
                continue
            points = np.vstack(
                (start_array[index], end_array[index], first_point, second_point)
            )
            lower = points.min(axis=0) - 0.5 * distance
            upper = points.max(axis=0) + 0.5 * distance
            yield lower, upper, distance, (second_point - first_point) / distance
            # The nearest full connector defines the local thickness. Farther
            # crossings are bulk polygon dimensions and should not add constraints.
            break


_Interval = tuple[float, float, float]  # lower, upper, spacing


def _spacing_envelope(intervals: list[_Interval]) -> list[_Interval]:
    """Merge overlapping corridors into one axis's local spacing limits."""
    if not intervals:
        return []
    smallest = min(h for _, _, h in intervals)
    clusters: list[list[float]] = []
    for point in sorted({p for a, b, _ in intervals for p in (a, b)}):
        if not clusters or point - clusters[-1][0] >= smallest:
            clusters.append([])
        clusters[-1].append(point)

    envelope = []
    for lo, hi in pairwise(float(np.mean(c)) for c in clusters):
        mid = 0.5 * (lo + hi)
        step = min((h for a, b, h in intervals if a <= mid <= b), default=None)
        if step is None or hi <= lo:
            continue
        if envelope:
            a, b, h = envelope[-1]
            if b == lo and max(h, step) / min(h, step) <= 1.25:
                envelope[-1] = (a, hi, min(h, step))
                continue
        envelope.append((lo, hi, step))
    return envelope


def _polygon_spans(structure: Polygon, material_spacing: float, spec: GridSpec):
    projections: list[list[_Interval]] = [[], []]
    lower = np.full(2, np.inf)
    upper = np.full(2, -np.inf)
    for start, stop, width, normal in _polygon_opposing_features(structure):
        target = _clamp_spacing(width / spec.min_feature_cells, spec)
        if target >= material_spacing * (1.0 - 64.0 * np.finfo(float).eps):
            continue
        lower = np.minimum(lower, start)
        upper = np.maximum(upper, stop)
        direction = np.abs(normal)
        active = np.flatnonzero(direction >= _AXIS_NORMAL_THRESHOLD)
        for axis in active if active.size else (np.argmax(direction),):
            projections[axis].append((start[axis], stop[axis], target))

    x, y = map(_spacing_envelope, projections)
    # Symmetric structures get identical constraints on both axes despite
    # sub-cell differences in tessellated boundary positions.
    if len(x) == len(y) and all(
        max(h, k) / min(h, k) <= _EQUIVALENT_ENVELOPE_RATIO
        and max(abs(a - c), abs(b - d)) <= max(h, k)
        for (a, b, h), (c, d, k) in zip(x, y, strict=True)
    ):
        x = y = [
            (0.5 * (a + c), 0.5 * (b + d), min(h, k))
            for (a, b, h), (c, d, k) in zip(x, y, strict=True)
        ]
    for axis, spans in enumerate((x, y)):
        for start, stop, spacing in spans:
            lo, hi = lower.copy(), upper.copy()
            lo[axis], hi[axis] = start, stop
            yield axis, lo, hi, spacing


def _clamp_spacing(value: float, spec: GridSpec) -> float:
    return min(max(value, spec.dl_min or 0.0), spec.dl_max or np.inf)


def _geometry_spans(design, spec: GridSpec, extents, offset):
    dimensions = len(extents)
    axes = range(dimensions)
    spans = [[] for _ in axes]

    def clip(bounds):
        start, stop = bounds
        count = min(dimensions, len(start))
        lower = np.maximum(0.0, start[:count] + offset[:count])
        upper = np.minimum(extents[:count], stop[:count] + offset[:count])
        return lower, upper

    materials = []
    for structure in getattr(design, "structures", ()):
        lower, upper = clip(_structure_bounds(structure))
        if np.any(upper <= lower):
            continue
        materials.append((lower, upper))
        target = spec._target_spacing(max_index=_material_index(structure.material))
        step = _clamp_spacing(target, spec)
        sizes = structure._mesh_feature_sizes()
        if sizes is None:
            sizes = Structure._mesh_feature_sizes(structure)
        for axis in axes:
            size = sizes[axis]
            spacing = step
            if size is not None and 0 < size < np.inf:
                spacing = _clamp_spacing(min(step, size / spec.min_feature_cells), spec)
            spans[axis].append((lower[axis], upper[axis], spacing, False, False))
        if isinstance(structure, Polygon) and spec.min_feature_cells > 1.0:
            for axis, start, stop, spacing in _polygon_spans(structure, step, spec):
                local, end = clip((start, stop))
                if abs(local[axis] - lower[axis]) < spacing:
                    local[axis] = lower[axis]
                if abs(end[axis] - upper[axis]) < spacing:
                    end[axis] = upper[axis]
                if np.all(end > local):
                    spans[axis].append((local[axis], end[axis], spacing, False, False))

    # A gap is local to one axis only when the transverse spans overlap.
    boxes = np.asarray(materials)
    for index, (lower, upper) in enumerate(materials[:-1], start=1):
        starts = np.minimum(upper, boxes[index:, 1])
        stops = np.maximum(lower, boxes[index:, 0])
        separated = starts <= stops
        for row in np.flatnonzero(separated.sum(axis=1) == 1):
            axis = separated[row].argmax()
            start, stop = starts[row, axis], stops[row, axis]
            gap = (stop - start) / spec.min_feature_cells
            spans[axis].append((start, stop, _clamp_spacing(gap, spec), False, False))

    # Stable ordering keeps the last enforced override in overlapping cells.
    for override in sorted(spec.overrides, key=lambda rule: rule.enforced):
        lower, upper = clip(override.bounds)
        if np.all(upper > lower):
            for axis, value in enumerate(cast(tuple, override.dl)[:dimensions]):
                if value is not None:
                    step = _clamp_spacing(value, spec)
                    if override.exact and step != value:
                        raise ValueError(
                            "Exact mesh spacing must lie within dl_min and dl_max."
                        )
                    spans[axis].append(
                        (
                            lower[axis],
                            upper[axis],
                            step,
                            override.enforced,
                            override.exact,
                        )
                    )
    return spans


def _realize_graded_grid(design: Any, spec: GridSpec) -> RectilinearGrid:
    dimensions = 2 if float(design.depth) == 0.0 else 3
    size = (design.width, design.height, design.depth)
    extents = np.asarray(size[:dimensions], dtype=float)
    centered = getattr(design, "_centered_coordinates", False)
    coordinate_offset = 0.5 * extents if centered else np.zeros(dimensions)
    target = spec._target_spacing(max_index=_material_index(design.background))
    background_spacing = _clamp_spacing(target, spec)
    constraints = []
    predicted_counts = [1, 1, 1]
    minimum_spacing = np.inf
    regions = _geometry_spans(design, spec, extents, coordinate_offset)
    for axis, spans in enumerate(regions):
        extent = extents[axis]
        points = [
            value + coordinate_offset[axis]
            for point in spec.snapping_points
            if (value := point[axis]) is not None
        ]
        points.extend(edge for start, stop, _, _, _ in spans for edge in (start, stop))
        coords = _unique_coordinates(points, extent)
        midpoints = 0.5 * (coords[:-1] + coords[1:])
        limit = min(background_spacing, extent / spec.min_steps_per_sim_size)
        limits = np.full(midpoints.shape, limit, dtype=np.float64)
        exact = np.zeros(midpoints.shape, dtype=bool)
        for lo, hi, spacing, enforced, fixed in spans:
            # Search only the covered interval, including both endpoints.
            start = midpoints.searchsorted(lo)
            stop = midpoints.searchsorted(hi, side="right")
            cells = limits[start:stop]
            exact[start:stop] = fixed
            cells[:] = spacing if enforced else np.minimum(cells, spacing)
        np.clip(limits, spec.dl_min or 0.0, spec.dl_max or np.inf, out=limits)
        constraints.append((coords, limits, exact))
        minimum_spacing = min(minimum_spacing, float(np.min(limits)))
        predicted_counts[axis] = sum(
            max(1, math.ceil(float(length) / float(limit) - 1e-12))
            for length, limit in zip(np.diff(coords), limits, strict=True)
        )

    def check_budget(context: str) -> None:
        _validate_grid_shape_budget(
            cast(tuple[int, int, int], tuple(predicted_counts)),
            spec,
            dimensions=dimensions,
            context=context,
            minimum_spacing=float(minimum_spacing),
        )

    check_budget("graded-spacing lower-bound preflight")
    mesher = _GradedMesher(max_scale=spec.max_scale)
    edges = []
    for axis, (coords, limits, exact) in enumerate(constraints):
        name = _AXES[axis]
        axis_edges = mesher.make_axis_edges(
            coords,
            limits,
            exact_intervals=exact,
            max_cells=spec.max_cells_per_axis,
            axis_name=name,
        )
        edges.append(axis_edges)
        predicted_counts[axis] = int(axis_edges.size - 1)
        check_budget(f"after realizing {name} axis")
    if dimensions == 2:
        edges.append(np.asarray([0.0, 1.0]))
    return RectilinearGrid(*edges)


__all__ = ["GridSpec", "MeshOverride"]
