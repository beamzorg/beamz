"""Represent evanescent tails on a finite, homogeneous Yee aperture."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.special import j0

TailFit = Literal["angular", "minimum"] | None


@dataclass(frozen=True)
class Cladding:
    decay: float
    phase: float
    width: int
    margin: int = 0

    def correction(self, samples, *, flux: bool, penalty: float, match: TailFit = None):
        """Return the contribution from outside the four edges, in-plane."""
        extra = np.zeros_like(samples, dtype=np.complex128)
        for axis in (-2, -1):
            source = np.moveaxis(samples, axis, -2)
            target = np.moveaxis(extra, axis, -2)
            weights = _weights(self, source.shape[-1], flux, penalty, match)
            # Start from the unmodified samples on both axes. Applying the
            # second map to the first would re-inject corner corrections.
            for step in (1, -1):
                edge = source[..., ::step, :][..., :1, :]
                strip = target[..., ::step, :][..., : self.width, :]
                strip += np.fft.ifft(np.fft.fft(edge) * weights)
        return extra


def cladding_for(mode, spacing):
    """Derive the cladding light cone from the validated Yee dispersion."""
    checks = mode.diagnostics.get("yee_refinement_validation", {})
    decay = checks.get("cladding_decay_per_cell")
    margin = checks.get("cladding_margin_cells", 0)
    if not margin or decay is None or not 0 < decay < np.inf:
        return None
    beta = mode.k_num_axis * spacing
    sine2 = np.sin(0.5 * beta) ** 2 - np.sinh(0.5 * decay) ** 2
    if not 0 < sine2 < 1:
        return None
    # Three decay lengths contain over 99% of the tail energy. Restrict
    # the fit to homogeneous samples and bound its cost on fine grids.
    margin = min(margin, 16)
    width = min(int(np.ceil(3 / decay)), margin)
    return Cladding(float(decay), float(2 * np.arcsin(np.sqrt(sine2))), width, margin)


def _match_tail(matrix, coefficients, alpha, constant):
    """Constrain the angular fit or make the shortest correction to it.

    At distance i inward, a guided test field grows as exp(alpha*i).
    Its overlap with the missing tail is the sum of exp(-2*alpha*j)
    for j >= 1. A field constant in the normal direction instead needs
    the sum of exp(-alpha*j). Only the zero tangential harmonic contributes
    to total sheet current, while flux samples can vary along the edge.
    """
    i = np.arange(len(coefficients))
    rows = [np.exp(alpha * i)]
    targets = [1 / np.expm1(2 * alpha)]
    if constant:
        rows.insert(0, np.ones_like(coefficients))
        targets.insert(0, 1 / np.expm1(alpha))
    constraints = np.asarray(rows)
    directions = (
        constraints.T if matrix is None else np.linalg.solve(matrix, constraints.T)
    )
    error = targets - constraints @ coefficients
    return coefficients + directions @ np.linalg.solve(constraints @ directions, error)


@lru_cache(maxsize=32)
def _weights(
    cladding: Cladding, length: int, flux: bool, penalty: float, match: TailFit = None
):
    """Fit the missing overlap with propagating cladding waves.

    Fourier transform along the edge. For each tangential wavenumber the
    exterior mode decays as exp(-alpha*j), and the admitted normal phases
    range from -k to k. The mean of exp(i*k*d*cos(theta)) over propagation
    directions is J0(k*d). For flux through the monitor, weighting directions
    by the axial direction cosine makes the normal phase uniform on [-k,k],
    giving sin(k*d)/(k*d). The Gram matrix uses separations i-i' within the
    aperture, and the exterior right hand side uses i+j.
    """
    a, n = cladding.decay, cladding.width
    parallel = np.sin(np.pi * np.fft.rfftfreq(length)) ** 2
    normal = np.sin(cladding.phase / 2) ** 2 - parallel
    i = np.arange(n)
    # Bound the remainder of the geometric sum and the temporary array.
    j = np.arange(1, min(512, int(np.ceil(32 / a))))[:, None]
    weights = np.zeros((n, length))
    regularizer = penalty * np.eye(n)
    correlation = np.sinc if flux else j0
    for index in np.flatnonzero(normal > 0):
        k = 2 * np.arcsin(np.sqrt(normal[index]))
        alpha = 2 * np.arcsinh(np.sqrt(np.sinh(a / 2) ** 2 + parallel[index]))
        scale = k / np.pi if flux else k
        gram = correlation(scale * (i[:, None] - i))
        rhs = np.sum(correlation(scale * (i + j)) * np.exp(-alpha * j), axis=0)
        matrix = gram + regularizer
        fit = np.linalg.solve(matrix, rhs)
        if match is not None and n >= 2:
            metric = matrix if match == "angular" else None
            fit = _match_tail(metric, fit, alpha, flux or index == 0)
        weights[:, index] = weights[:, -index] = fit
    weights.setflags(write=False)
    return weights
