"""Experimental matrix-pencil extrapolation for sampled monitor traces."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PencilFit:
    poles: np.ndarray
    amplitudes: np.ndarray
    training_samples: int
    holdout_error: float

    def dft_tail(self, starting_index, frequencies, dt):
        """Sum the unobserved discrete samples with a positive DFT phase."""
        if starting_index < self.training_samples:
            raise ValueError("Start the correction after the fitted interval.")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("A positive finite sampling interval is required.")
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.ndim != 1 or not np.isfinite(frequencies).all():
            raise ValueError("Frequencies must be a finite vector.")
        phase = np.exp(2j * np.pi * frequencies * dt)
        ratio = phase[:, None] * self.poles[None, :]
        return (ratio**starting_index / (1 - ratio)) @ self.amplitudes


def fit_pencil_tail(samples, *, rank, holdout_samples, delays=32):
    """Fit shared damped poles on a prefix and score a withheld suffix.

    Rows are uniformly spaced times and columns are monitored field channels.
    The function rejects growing modes instead of silently reflecting their
    poles into the stable disk. A small prediction error is a diagnostic, not
    a bound on the error in the extrapolated Fourier integral.
    """
    samples = np.asarray(samples, dtype=np.complex128)
    if samples.ndim != 2 or not samples.shape[1] or not np.isfinite(samples).all():
        raise ValueError("Provide finite samples with shape (time, channels).")
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1
        for v in (rank, holdout_samples, delays)
    ):
        raise ValueError(
            "Rank, holdout length, and delay count must be positive integers."
        )
    train = samples[:-holdout_samples]
    if len(train) <= delays + rank or rank > delays * samples.shape[1]:
        raise ValueError(
            "Insufficient training samples or pencil dimensions for this rank."
        )
    rows = np.lib.stride_tricks.sliding_window_view(train, delays, axis=0)
    embedded = rows.reshape(len(rows), -1).T
    left, singular, right = np.linalg.svd(embedded[:, :-1], full_matrices=False)
    if singular[rank - 1] <= singular[0] * np.finfo(float).eps:
        raise ValueError("The requested pencil rank is numerically deficient.")
    reduced = (
        left[:, :rank].conj().T @ embedded[:, 1:] @ right[:rank].conj().T
    ) / singular[:rank]
    poles = np.linalg.eigvals(reduced)
    if not np.all(np.isfinite(poles) & (np.abs(poles) < 1)):
        raise ValueError("The pencil contains nondecaying or growing modes.")
    vandermonde = poles[None, :] ** np.arange(len(train))[:, None]
    amplitudes = np.linalg.lstsq(vandermonde, train, rcond=None)[0]
    prediction = (
        poles[None, :] ** np.arange(len(train), len(samples))[:, None]
    ) @ amplitudes
    heldout = samples[len(train) :]
    scale = np.linalg.norm(heldout)
    error = np.linalg.norm(heldout - prediction)
    return PencilFit(
        poles, amplitudes, len(train), float(error / scale if scale else np.inf)
    )
