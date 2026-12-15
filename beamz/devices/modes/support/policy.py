"""Dimension-independent port bounds and candidate ordering policy."""

from __future__ import annotations

import numpy as np


def validate_selection(spec):
    fraction = spec.min_aperture_fraction
    if fraction is not None and not 0 <= fraction <= 1:
        raise ValueError("min_aperture_fraction must be between zero and one or None")
    if not isinstance(spec.force_symmetry, bool):
        raise TypeError("force_symmetry must be a bool")


def _normalize_polarization(spec, message):
    if spec.polarization is not None:
        pol = str(spec.polarization).lower()
        if pol not in {"te", "tm"}:
            raise ValueError(message.format(pol=pol))
        object.__setattr__(spec, "polarization", pol)


def requested_modes(spec):
    return max(spec.num_modes or 1, spec.mode_index + 1)


def candidate_counts(initial, size, expand):
    """Double a confined search up to the available transverse eigenspace."""
    limit = min(64, max(1, 2 * size - 3)) if expand else initial
    yield initial
    while initial < limit:
        initial = min(2 * initial, limit)
        yield initial


def ranked_candidates(candidates, polarization, measure, aperture, minimum):
    """Rank tangential electric fields without retaining a second field stack.

    The aperture fraction is weighted electric intensity, not modal power.
    Line modes resolve exact polarization ties as TE; a plane tests the
    preferred fraction independently for each family.
    """
    ranks, fractions = [], []
    for neff, first, second in candidates:
        first, second = np.abs(first) ** 2, np.abs(second) ** 2
        intensity = first + second
        density = intensity * measure
        inside = density[aperture] if density.ndim == 1 else density * aperture
        fraction = float(inside.sum() / max(density.sum(), np.finfo(float).tiny))
        matches = True
        if polarization is not None:
            if density.ndim == 1:
                left, right = first.sum(), second.sum()
                matches = left >= right if polarization == "te" else right > left
            else:
                preferred = first if polarization == "te" else second
                matches = preferred.sum() / (intensity.sum() + 1e-18) >= 0.5
        ranks.append(
            candidate_rank(
                neff,
                polarization_matches=matches,
                aperture_fraction=fraction,
                minimum=minimum,
            )
        )
        fractions.append(fraction)
    order = sorted(range(len(ranks)), key=ranks.__getitem__, reverse=True)
    qualifying = sum(bool(matches and confined) for matches, confined, _ in ranks)
    return order, tuple(fractions[index] for index in order), qualifying


def solve_interval(start, stop, limit, padding=0, min_cells=2):
    """Pad outward-snapped cell bounds, clip, and retain minimum solver support."""
    limit, padding = max(0, int(limit)), int(padding)
    start = max(0, min(int(start) - padding, limit))
    stop = max(start, min(int(stop) + padding, limit))
    need = min(limit, max(1, int(min_cells)))
    if stop - start < need:
        # Center the expanded interval, giving an odd extra cell to the low side.
        start = min(max(0, (start + stop - need) // 2), limit - need)
        return start, start + need
    return start, stop


def candidate_rank(
    neff, *, polarization_matches=True, aperture_fraction=1.0, minimum=None
):
    """Prefer polarization, then optional confinement, then decreasing real neff."""
    return (
        bool(polarization_matches),
        minimum is None or aperture_fraction >= minimum,
        float(complex(neff).real),
    )
