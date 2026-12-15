"""Canonical realized rectilinear grid geometry for rasterization and simulation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite as _isfinite
from typing import Literal

import numpy as np

from beamz.const import LIGHT_SPEED

Axis = Literal["x", "y", "z"]

_AXES: tuple[Axis, Axis, Axis] = ("x", "y", "z")


@dataclass(frozen=True, slots=True)
class AxisGridQuality:
    """Cell-size and grading diagnostics for one rectilinear axis."""

    cell_count: int
    minimum_spacing: float
    maximum_spacing: float
    mean_spacing: float
    max_adjacent_ratio: float
    worst_pair_index: int | None


@dataclass(frozen=True, slots=True)
class GridQualityReport:
    """Per-axis quality diagnostics for a realized rectilinear grid."""

    x: AxisGridQuality
    y: AxisGridQuality
    z: AxisGridQuality

    @property
    def max_adjacent_ratio(self) -> float:
        """Return the worst neighboring-cell ratio over all three axes."""
        return max(axis.max_adjacent_ratio for axis in (self.x, self.y, self.z))

    def axis(self, axis: Axis | int) -> AxisGridQuality:
        return getattr(self, _axis_name(axis))

    def satisfies_max_scale(
        self, max_scale: float, *, active_axes: tuple[Axis, ...] = _AXES
    ) -> bool:
        limit = float(max_scale)
        return all(q.max_adjacent_ratio <= limit for q in map(self.axis, active_axes))


def _axis_name(axis: Axis | int) -> Axis:
    if isinstance(axis, (int, np.integer)):
        if int(axis) not in range(3):
            raise ValueError(f"Grid axis index must be 0, 1, or 2; got {axis!r}.")
        return _AXES[int(axis)]
    normalized = str(axis).lower()
    if normalized not in _AXES:
        raise ValueError(f"Grid axis must be 'x', 'y', or 'z'; got {axis!r}.")
    return normalized  # type: ignore[return-value]


def _positive_counts(shape) -> tuple[int, int, int]:
    if len(shape) == 3:
        nx, ny, nz = map(int, shape)
        if min(nx, ny, nz) > 0 and tuple(shape) == (nx, ny, nz):
            return nx, ny, nz
    raise ValueError("Grid shape must contain three positive integer counts.")


def _validate_edges(edges: np.ndarray, name: str) -> None:
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError(f"{name} must be a one-dimensional edge array.")
    if not np.isfinite(edges).all() or (edges[1:] <= edges[:-1]).any():
        raise ValueError(f"{name} must be finite and strictly increasing.")


def _adjacent_ratios(widths):
    left, right = widths[:-1], widths[1:]
    return np.maximum(left / right, right / left)


def _coordinates(values, name):
    result = tuple(map(float, values))
    if len(result) != 3 or not all(map(_isfinite, result)):
        raise ValueError(f"Grid {name} must contain three finite coordinates.")
    return result


def _uniform_edges(edges: np.ndarray, reference: float | None = None) -> bool:
    # Absolute tolerances classify photonic-scale stretched meshes as uniform. Scale
    # the roundoff floor with the coordinate magnitude instead.
    magnitude = max(abs(edges[0]), abs(edges[-1]))  # edges are increasing
    roundoff = 8.0 * np.finfo(edges.dtype).eps * magnitude
    widths = edges[1:] - edges[:-1]
    step = float(widths[0]) if reference is None else reference
    deviation = max(widths.max() - step, step - widths.min())
    return bool(deviation <= 1e-12 * abs(step) + roundoff)


@dataclass(frozen=True, slots=True, eq=False)
class RectilinearGrid:
    """Realized Cartesian grid described by physical XYZ cell edges in metres.

    Uniform and nonuniform simulations share this representation. Grid-generation
    policies may decide where the edges belong, but numerical consumers derive all
    coordinates, distances, integration weights, and CFL limits from these arrays.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray

    def __post_init__(self) -> None:
        for name in ("x_edges", "y_edges", "z_edges"):
            edges = np.array(getattr(self, name), dtype=np.float64, copy=True)
            _validate_edges(edges, name)
            edges.setflags(write=False)
            object.__setattr__(self, name, edges)

    @classmethod
    def uniform(
        cls,
        minimum: tuple[float, float, float],
        maximum: tuple[float, float, float],
        shape: tuple[int, int, int],
    ) -> RectilinearGrid:
        """Realize equal-width cells between explicit lower and upper corners."""
        if len(minimum) != 3 or len(maximum) != 3 or len(shape) != 3:
            raise ValueError("Uniform-grid bounds and shape must have length 3.")
        counts = _positive_counts(shape)
        if any(
            not np.isfinite((lower, upper)).all() or float(upper) <= float(lower)
            for lower, upper in zip(minimum, maximum, strict=True)
        ):
            raise ValueError("Uniform-grid bounds must be finite and increasing.")
        limits = zip(minimum, maximum, counts, strict=True)
        return cls(*(np.linspace(float(lo), float(hi), n + 1) for lo, hi, n in limits))

    @classmethod
    def from_spacing(
        cls,
        shape: tuple[int, int, int],
        spacing: float | tuple[float, float, float],
        *,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> RectilinearGrid:
        """Realize constant per-axis spacings from a physical lower corner."""
        counts = _positive_counts(shape)
        spacings = (
            tuple(map(float, spacing))
            if isinstance(spacing, tuple)
            else (float(spacing),) * 3
        )
        if len(spacings) != 3 or not all(0.0 < value < np.inf for value in spacings):
            raise ValueError("Grid spacing must contain three positive finite values.")
        lower = _coordinates(origin, "origin")
        intervals = zip(lower, spacings, counts, strict=True)
        return cls(
            *(lo + step * np.arange(n + 1, dtype=float) for lo, step, n in intervals)
        )

    @property
    def edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.x_edges, self.y_edges, self.z_edges

    def axis_edges(self, axis: Axis | int) -> np.ndarray:
        return getattr(self, f"{_axis_name(axis)}_edges")

    def cell_widths(self, axis: Axis | int) -> np.ndarray:
        edges = self.axis_edges(axis)
        return edges[1:] - edges[:-1]

    def axis_quality(self, axis: Axis | int) -> AxisGridQuality:
        """Return spacing and adjacent-cell grading diagnostics for one axis."""
        widths = self.cell_widths(axis)
        ratios = _adjacent_ratios(widths)
        worst = int(np.argmax(ratios)) if ratios.size else None
        return AxisGridQuality(
            cell_count=int(widths.size),
            minimum_spacing=float(widths.min()),
            maximum_spacing=float(widths.max()),
            mean_spacing=float(widths.mean()),
            max_adjacent_ratio=float(ratios[worst]) if worst is not None else 1.0,
            worst_pair_index=worst,
        )

    def quality_report(self) -> GridQualityReport:
        """Return immutable quality diagnostics for all three grid axes."""
        return GridQualityReport(*map(self.axis_quality, _AXES))

    def centers(self, axis: Axis | int) -> np.ndarray:
        edges = self.axis_edges(axis)
        return 0.5 * (edges[:-1] + edges[1:])

    @property
    def shape(self) -> tuple[int, int, int]:
        """Cell counts in public ``(x, y, z)`` order."""
        return self.x_edges.size - 1, self.y_edges.size - 1, self.z_edges.size - 1

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        nx, ny, nz = self.shape
        return nz, ny, nx

    @property
    def is_axis_uniform(self) -> bool:
        return all(map(_uniform_edges, self.edges))

    @property
    def is_uniform(self) -> bool:
        return self.metric_kind == "isotropic_uniform"

    @property
    def metric_kind(
        self,
    ) -> Literal["isotropic_uniform", "axis_uniform", "rectilinear"]:
        return self.metric_kind_for(_AXES)

    def metric_kind_for(
        self, active_axes: tuple[Axis, ...]
    ) -> Literal["isotropic_uniform", "axis_uniform", "rectilinear"]:
        """Classify derivative metrics over the axes active in a solver."""
        edges = tuple(map(self.axis_edges, active_axes))
        if not edges:
            raise ValueError("Metric classification requires at least one active axis.")
        reference = float(edges[0][1] - edges[0][0])
        if all(_uniform_edges(e, reference) for e in edges):
            return "isotropic_uniform"
        return "axis_uniform" if all(map(_uniform_edges, edges)) else "rectilinear"

    @property
    def uniform_spacing(self) -> float:
        if not self.is_uniform:
            raise ValueError("This operation requires one uniform grid spacing.")
        return float(self.x_edges[1] - self.x_edges[0])

    @property
    def min_spacings(self) -> tuple[float, float, float]:
        return tuple(float(self.cell_widths(axis).min()) for axis in _AXES)  # type: ignore[return-value]

    @property
    def minimum_spacing(self) -> float:
        return min(self.min_spacings)

    @property
    def origin(self) -> tuple[float, float, float]:
        return tuple(float(edges[0]) for edges in self.edges)  # type: ignore[return-value]

    @property
    def maximum(self) -> tuple[float, float, float]:
        return tuple(float(edges[-1]) for edges in self.edges)  # type: ignore[return-value]

    @property
    def extent(self) -> tuple[float, float, float]:
        return tuple(float(edges[-1] - edges[0]) for edges in self.edges)  # type: ignore[return-value]

    def translated(self, offset: tuple[float, float, float]) -> RectilinearGrid:
        """Return the same cell widths in a translated coordinate frame."""
        shift = _coordinates(offset, "translation")
        return type(self)(*map(np.add, self.edges, shift))

    def axis_extent(
        self, axis: Axis | int, bounds: tuple[int, int] | None = None
    ) -> float:
        edges = self.axis_edges(axis)
        lower, upper = (0, -1) if bounds is None else bounds
        return float(edges[int(upper)] - edges[int(lower)])

    def coord_to_edge_index(
        self,
        axis: Axis | int,
        coordinate: float,
        *,
        snap: Literal["nearest", "lower", "upper"] = "nearest",
    ) -> int:
        edges = self.axis_edges(axis)
        coordinate = float(coordinate)
        if snap == "lower":
            return max(0, int(edges.searchsorted(coordinate, side="right")) - 1)
        upper = min(int(edges.searchsorted(coordinate)), edges.size - 1)
        if snap == "upper":
            return upper
        if snap != "nearest":
            raise ValueError(f"Unknown grid snapping rule {snap!r}.")
        lower = max(0, upper - 1)
        return (
            lower
            if abs(coordinate - edges[lower]) <= abs(edges[upper] - coordinate)
            else upper
        )

    def cell_volume(self) -> np.ndarray:
        dx, dy, dz = map(self.cell_widths, _AXES)
        return dz[:, None, None] * dy[None, :, None] * dx[None, None, :]

    def face_area(self, normal_axis: Axis | int) -> np.ndarray:
        normal = _axis_name(normal_axis)
        a, b = (self.cell_widths(axis) for axis in _AXES if axis != normal)
        return np.outer(a, b)

    def cfl_time_step(
        self, courant: float = 1.0, *, active_axes: tuple[Axis, ...] = _AXES
    ) -> float:
        spacings = tuple(float(self.cell_widths(a).min()) for a in active_axes)
        if not spacings:
            raise ValueError("CFL calculation requires at least one active axis.")
        inverse_metric = sum(1.0 / step**2 for step in spacings)
        return float(courant) / (LIGHT_SPEED * float(np.sqrt(inverse_metric)))

    def canonical_spec(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.edges

    def __eq__(self, other) -> bool:
        if not isinstance(other, RectilinearGrid):
            return NotImplemented
        return all(map(np.array_equal, self.edges, other.edges))

    def __hash__(self) -> int:
        return hash(tuple(array.tobytes() for array in self.edges))


# The raster API historically exposed this shorter name. It remains an alias so
# rasterization and simulation cannot drift into competing grid representations.
Grid = RectilinearGrid


__all__ = [
    "Axis",
    "AxisGridQuality",
    "Grid",
    "GridQualityReport",
    "RectilinearGrid",
]
