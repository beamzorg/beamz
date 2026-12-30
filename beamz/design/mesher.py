"""Deterministic one-dimensional grading for rectilinear FDTD grids."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from beamz.design.grid import _adjacent_ratios, _validate_edges

_FLAT_SLOPE = 32.0 * np.finfo(float).eps


def _unique_coordinates(
    values: list[float], upper: float, lower: float = 0.0
) -> np.ndarray:
    """Clip and coalesce nearly coincident points, preserving both endpoints."""
    tol = 64.0 * np.finfo(float).eps * max(1.0, abs(lower), abs(upper))
    points = [lower]
    for point in sorted(values):
        if point < upper and point - points[-1] > tol:
            points.append(point)
    if upper - points[-1] <= tol:
        points[-1] = upper
    else:
        points.append(upper)
    return np.asarray(points, dtype=np.float64)


def _cell_count(value: float, *, ulps: int = 64) -> int:
    tolerance = ulps * np.finfo(float).eps * max(1.0, abs(value))
    return max(1, int(np.ceil(value - tolerance)))


@dataclass(frozen=True, slots=True)
class _SpacingProfile:
    """Piecewise-linear spacing profile and its integrated cell density."""

    coordinates: np.ndarray
    spacings: np.ndarray
    cumulative_density: np.ndarray

    @classmethod
    def from_interval(
        cls,
        lower: float,
        upper: float,
        cap: float,
        left: float,
        right: float,
        slope: float,
    ) -> _SpacingProfile:
        candidates = []
        if slope > 0.0:
            candidates = [
                lower + (cap - left) / slope,
                upper - (cap - right) / slope,
                0.5 * (lower + upper + (right - left) / slope),
            ]
        x = _unique_coordinates(candidates, upper, lower)
        h = np.minimum(
            cap,
            np.minimum(left + slope * (x - lower), right + slope * (upper - x)),
        )
        h = np.maximum(h, np.finfo(float).tiny)
        # Integrate 1/h over each linear segment, with the same flat limit
        # as the inverse mapping in coordinate_at_density.
        widths = np.diff(x)
        gradient = np.diff(h) / widths
        areas = np.divide(
            np.log(h[1:] / h[:-1]),
            gradient,
            out=widths / h[:-1],
            where=np.abs(gradient) > _FLAT_SLOPE,
        )
        return cls(x, h, np.r_[0.0, np.cumsum(areas)])

    @property
    def total_density(self) -> float:
        return float(self.cumulative_density[-1])

    def coordinate_at_density(self, density: np.ndarray) -> np.ndarray:
        values = np.asarray(density, dtype=np.float64)
        x, h, levels = self.coordinates, self.spacings, self.cumulative_density
        if levels.size == 1:
            return np.full_like(values, x[0])
        i = np.clip(
            np.searchsorted(levels, values, side="right") - 1, 0, levels.size - 2
        )
        local = values - levels[i]
        gradient = (np.diff(h) / np.diff(x))[i]
        # Integral of reciprocal linear spacing, with the flat-segment limit at zero.
        offset = np.divide(
            h[i] * np.expm1(gradient * local),
            gradient,
            out=np.asarray(local * h[i]),
            where=np.abs(gradient) > _FLAT_SLOPE,
        )
        return np.where(
            values <= 0, x[0], np.where(values >= levels[-1], x[-1], x[i] + offset)
        )


@dataclass(frozen=True, slots=True)
class _GradedMesher:
    """Generate smoothly graded cell edges across constrained 1D intervals.

    Parameters
    ----------
    max_scale : float, default=1.3
        Maximum permitted ratio between the widths of adjacent cells.
    transition_safety : float, default=0.85
        Fraction of the theoretical spacing-profile slope used before the exact
        cell-ratio verification pass. Values below one leave room for cell-count
        quantization at snapped interval boundaries.
    max_refinement_passes : int, default=64
        Maximum number of local cell-count corrections for one slope attempt.
    max_slope_passes : int, default=12
        Maximum number of progressively gentler spacing-envelope attempts.

    Notes
    -----
    ``interval_coords`` passed to :meth:`make_axis_edges` are mandatory grid
    boundaries. ``max_spacings[i]`` is an upper bound on cell width within the
    corresponding interval. The result preserves every boundary, never exceeds
    an interval limit, and verifies the adjacent-cell ratio before returning.
    """

    max_scale: float = 1.3
    transition_safety: float = 0.85
    max_refinement_passes: int = 64
    max_slope_passes: int = 12

    def __post_init__(self) -> None:
        max_scale = float(self.max_scale)
        transition_safety = float(self.transition_safety)
        if not 1.0 < max_scale < 2.0:
            raise ValueError("max_scale must be finite and strictly between 1 and 2.")
        if not 0.0 < transition_safety <= 1.0:
            raise ValueError("transition_safety must be in the interval (0, 1].")
        for name in ("max_refinement_passes", "max_slope_passes"):
            limit = int(getattr(self, name))
            if limit <= 0:
                raise ValueError("Mesher pass limits must be positive integers.")
            object.__setattr__(self, name, limit)
        object.__setattr__(self, "max_scale", max_scale)
        object.__setattr__(self, "transition_safety", transition_safety)

    @staticmethod
    def _boundary_spacings(
        lengths: np.ndarray, caps: np.ndarray, slope: float
    ) -> np.ndarray:
        # Each joint starts at the tighter cap, then inherits both neighbouring ramps.
        joints = np.r_[caps[0], np.minimum(caps[:-1], caps[1:]), caps[-1]]
        growth = slope * lengths
        for edges, steps in ((joints, growth), (joints[::-1], growth[::-1])):
            for i, step in enumerate(steps):
                edges[i + 1] = min(edges[i + 1], edges[i] + step)
        return joints

    @staticmethod
    def _profiles(
        coords: np.ndarray,
        caps: np.ndarray,
        slope: float,
    ) -> list[_SpacingProfile]:
        lengths = np.diff(coords)
        # An exact snapped interval always contains at least one cell. Treat its
        # length as an additional local spacing constraint so a tiny interval
        # grades smoothly into its neighbors instead of creating a sliver cell.
        effective_caps = np.minimum(caps, lengths)
        spacing = _GradedMesher._boundary_spacings(lengths, effective_caps, slope)
        intervals = zip(
            pairwise(coords), effective_caps, pairwise(spacing), strict=True
        )
        return [
            _SpacingProfile.from_interval(lo, hi, cap, left, right, slope)
            for (lo, hi), cap, (left, right) in intervals
        ]

    @staticmethod
    def _realize(
        profiles: list[_SpacingProfile], counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Cell ownership is contiguous. One start offset per interval suffices.
        stops = np.cumsum(counts)
        edges = np.empty(stops[-1] + 1, dtype=np.float64)
        start = 0
        for profile, stop in zip(profiles, stops, strict=True):
            density = np.linspace(0.0, profile.total_density, stop - start + 1)
            # Bound inverse-profile temporaries independently of cell count.
            for lo in range(0, density.size, 65536):
                hi = min(lo + 65536, density.size)
                edges[start + lo : start + hi] = profile.coordinate_at_density(
                    density[lo:hi]
                )
            edges[[start, stop]] = profile.coordinates[[0, -1]]
            start = stop
        return edges, np.r_[0, stops[:-1]]

    def make_axis_edges(
        self,
        interval_coords,
        max_spacings,
        *,
        exact_intervals=None,
        max_cells: int | None = None,
        axis_name: str | None = None,
    ) -> np.ndarray:
        """Return graded edges satisfying interval and neighbor constraints."""
        coords = np.asarray(interval_coords, dtype=np.float64)
        _validate_edges(coords, "interval_coords")
        caps = np.asarray(max_spacings, dtype=np.float64)
        if caps.ndim != 1 or not caps.size:
            raise ValueError("max_spacings must be a nonempty one-dimensional array.")
        if not np.all(np.isfinite(caps)) or np.any(caps <= 0):
            raise ValueError("max_spacings must contain finite positive values.")
        if caps.size != coords.size - 1:
            raise ValueError(
                "max_spacings must contain one value per coordinate interval."
            )

        def check_budget(counts, reason: str) -> None:
            if max_cells is None:
                return
            estimated = sum(map(int, counts))
            if estimated <= int(max_cells):
                return
            limiting = int(np.argmin(caps))
            estimated_mib = estimated * 16 / 1024**2
            label = "axis" if axis_name is None else f"{axis_name} axis"
            raise ValueError(
                f"Grid budget exceeded on {label} before allocation: estimated "
                f"{estimated:,} cells exceeds the {int(max_cells):,}-cell axis limit "
                f"({estimated_mib:.2f} MiB for temporary edge/owner arrays). The "
                f"smallest requested spacing is {caps[limiting]:.6g} in interval "
                f"[{coords[limiting]:.6g}, {coords[limiting + 1]:.6g}] ({reason}). "
                "Increase max_cells_per_axis explicitly, raise dl_min, or relax "
                "local refinement."
            )

        exact = (
            np.zeros(caps.size, dtype=bool)
            if exact_intervals is None
            else np.asarray(exact_intervals, dtype=bool)
        )
        if exact.shape != caps.shape:
            raise ValueError(
                "exact_intervals must contain one flag per coordinate interval."
            )
        lengths = np.diff(coords)
        exact_counts = np.rint(lengths[exact] / caps[exact]).astype(np.int64)
        if exact_counts.size and (
            np.any(exact_counts < 1)
            or not np.allclose(
                lengths[exact] / exact_counts,
                caps[exact],
                rtol=1e-10,
                atol=0,
            )
        ):
            raise ValueError(
                "Exact mesh override bounds must contain an integer number of requested cells."
            )
        exact_count_by_interval = np.zeros(caps.size, dtype=np.int64)
        exact_count_by_interval[exact] = exact_counts

        scale = self.max_scale
        slope = 2.0 * (scale - 1.0) / (scale + 1.0) * self.transition_safety
        fixed = np.flatnonzero(exact)
        tolerance = 1.0 + 128.0 * np.finfo(float).eps
        width_limits = caps * tolerance
        width_limits[exact] = caps[exact] * (1.0 + 1e-10)
        ratio_limit = scale * tolerance

        for _slope_pass in range(self.max_slope_passes):
            profiles = self._profiles(coords, caps, slope)
            initial_counts = [
                _cell_count(profile.total_density) for profile in profiles
            ]
            for index in fixed:
                initial_counts[index] = int(exact_count_by_interval[index])
            check_budget(initial_counts, "initial graded-spacing envelope")
            counts = np.asarray(initial_counts, dtype=np.int64)
            # Keep a mandatory interval as one cell when it already satisfies its
            # hard cap. Its profile density can be just above one because the
            # envelope also grades neighboring cells; blindly taking ceil would
            # split it into the new sliver that this propagation is meant to avoid.
            counts[lengths <= width_limits] = 1
            for _refinement_pass in range(self.max_refinement_passes):
                edges, starts = self._realize(profiles, counts)
                for index in fixed:
                    start, count = starts[index], counts[index]
                    edges[start : start + count + 1] = np.linspace(
                        coords[index], coords[index + 1], count + 1
                    )
                widths = np.diff(edges)
                widest = np.maximum.reduceat(widths, starts)
                if np.any(widest > width_limits):
                    factors = widest / caps
                    refine = np.flatnonzero(widest > width_limits)
                    reason = "hard-spacing refinement"
                else:
                    pairs = np.flatnonzero(_adjacent_ratios(widths) > ratio_limit)
                    if not pairs.size:
                        return edges

                    # A violation inside one interval requires a gentler slope.
                    joint = np.searchsorted(starts, pairs + 1, side="right") - 1
                    if np.any(starts[joint] != pairs + 1):
                        break
                    a, b = widths[pairs], widths[pairs + 1]
                    owners = np.where(a > b, joint - 1, joint)
                    required = np.maximum(a, b) / (self.max_scale * np.minimum(a, b))
                    # An interval can have a limiting neighbour on either end.
                    factors = np.ones_like(caps)
                    np.maximum.at(factors, owners, required)
                    refine = np.unique(owners)
                    reason = "neighbor-ratio refinement"
                if np.any(exact[refine]):
                    break
                # Bound growth at both ends so a correction doesn't over-refine
                # the neighbouring interval and reverse the violation.
                growth = np.clip(factors[refine] - 1.0, 0.0, 0.05)
                counts[refine] += np.maximum(
                    1, np.ceil(counts[refine] * growth).astype(np.int64)
                )
                check_budget(counts, reason)
            slope *= 0.65

        raise RuntimeError(
            "Could not construct a graded axis within the configured pass limits. "
            "Relax max_scale, remove near-coincident snapped boundaries, or increase "
            "the mesher pass limits."
        )


__all__: list[str] = []
