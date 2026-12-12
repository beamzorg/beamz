"""Damped-mode analysis of uniformly sampled field ringdowns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beamz._helpers import positive_integer


@dataclass(frozen=True, slots=True)
class Resonance:
    """One fitted field mode, using exp(-i 2π f t) and seconds.

    The complex amplitude is referenced to the first fitted sample.
    Decay rate describes the field envelope, not the stored energy.
    Standard errors assume independent, equal-variance residuals.
    """

    frequency: float
    decay_rate: float
    amplitude: complex
    frequency_std: float
    decay_rate_std: float

    @property
    def complex_frequency(self) -> complex:
        """Complex frequency in Hz, with negative imaginary part for decay."""
        return complex(self.frequency, -self.decay_rate / (2 * np.pi))

    @property
    def q_factor(self) -> float:
        return float(np.pi * self.frequency / self.decay_rate)

    @property
    def phase_rad(self) -> float:
        return float(np.angle(self.amplitude))


@dataclass(frozen=True, slots=True)
class RingdownFit:
    """Frequency-sorted modes, actual fit window and relative L2 residual."""

    modes: tuple[Resonance, ...]
    start_time: float
    stop_time: float
    relative_error: float


def _initial_poles(signal, count, real):
    """Reduced matrix pencil of two sample-shifted Hankel matrices."""
    rank = count * (2 if real else 1)
    # Subsample rows of both pencils identically. Keep the shift at one
    # sample to preserve the full Nyquist interval even for long recordings.
    rows = min(len(signal) // 2, max(96, 2 * rank))
    starts = np.linspace(
        0, len(signal) - rows - 1, min(384, len(signal) - rows), dtype=int
    )
    windows = np.lib.stride_tricks.sliding_window_view(signal, rows + 1)[starts]
    u, s, vh = np.linalg.svd(windows[:, :-1], full_matrices=False)
    if rank > len(s) or s[rank - 1] <= s[0] * max(windows.shape) * np.finfo(float).eps:
        raise ValueError(
            "Ringdown lacks independent modes for the requested num_modes."
        )
    reduced = u[:, :rank].conj().T @ windows[:, 1:] @ vh[:rank].conj().T
    poles = np.linalg.eigvals(reduced / s[:rank])
    poles = poles[poles.imag < 0]
    if len(poles) != count:
        raise ValueError(
            "Cannot resolve positive-frequency modes. Check sampling, window and num_modes."
        )
    return poles


def _columns(t, params, real, *, derivative=False):
    # Each row of params holds angular frequency, decay, Re(A), Im(A).
    w, g, a, b = params.T
    basis = np.exp(-t[:, None] * (g + 1j * w))
    if derivative:
        slope = -t[:, None] * basis * (a + 1j * b)
        cols = np.stack((1j * slope, slope, basis, 1j * basis), axis=-1)
    else:
        cols = np.stack((basis, 1j * basis), axis=-1)
    cols = cols.reshape(len(t), -1)
    return np.real(cols) if real else np.vstack((np.real(cols), np.imag(cols)))


def fit_resonances(
    times, signal, *, num_modes=1, start_time=None, stop_time=None
) -> RingdownFit:
    """Fit a real or complex 1D field trace after the drive has ended.

    Pass a recorder's field_times in seconds and one spatial trace. Choose
    num_modes explicitly. A real trace is the real part of the summed complex
    modes. Complex traces use positive frequencies with exp(-i omega t).
    The inclusive window must be covered by the recording. No extrapolation
    or automatic removal of the driven transient is performed.
    """
    from scipy.optimize import least_squares

    count = positive_integer(num_modes, name="num_modes")
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal)
    if times.ndim != 1 or signal.shape != times.shape or not times.size:
        raise ValueError("Expected matching nonempty 1D times and field signal.")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Sample times must be finite and strictly increasing.")
    start = times[0] if start_time is None else float(start_time)
    stop = times[-1] if stop_time is None else float(stop_time)
    if not times[0] <= start < stop <= times[-1]:
        raise ValueError("Requested ringdown window is not covered by the recording.")
    mask = (times >= start) & (times <= stop)
    times = times[mask]
    real = np.isrealobj(signal)
    signal = signal[mask].astype(float if real else complex)
    if len(times) < max(12, 8 * count):
        raise ValueError("Insufficient ringdown samples for the requested modes.")
    duration = times[-1] - times[0]
    steps = len(times) - 1
    t = np.linspace(0.0, 1.0, len(times))
    # Compiled recorder timestamps may have been rounded to float32.
    tolerance = 4 * np.finfo(np.float32).eps * max(abs(times[0]), abs(times[-1]))
    if np.max(abs(times - times[0] - duration * t)) > min(
        tolerance, 0.05 * duration / steps
    ):
        raise ValueError("Resonance fitting requires uniformly sampled times.")
    scale = np.max(abs(signal))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Expected a finite, nonzero ringdown signal.")
    signal /= scale
    poles = _initial_poles(signal, count, real)
    params = np.zeros((count, 4))
    params[:, 0] = -np.angle(poles) * steps
    params[:, 1] = np.maximum(0.0, -np.log(abs(poles)) * steps)
    target = signal if real else np.r_[np.real(signal), np.imag(signal)]
    params[:, 2:] = np.linalg.lstsq(_columns(t, params, real), target, rcond=None)[
        0
    ].reshape(count, 2)

    def residual(x):
        values = x.reshape(count, 4)
        return _columns(t, values, real) @ values[:, 2:].ravel() - target

    def jacobian(x):
        return _columns(t, x.reshape(count, 4), real, derivative=True)

    fit = least_squares(
        residual,
        params.ravel(),
        jac=jacobian,  # pyright: ignore[reportArgumentType]  SciPy also accepts callables.
        bounds=(
            np.tile([0, 0, -np.inf, -np.inf], count),
            np.tile([np.pi * steps, np.inf, np.inf, np.inf], count),
        ),
    )
    if not fit.success:
        raise ValueError("Ringdown refinement did not converge.")
    _, singular, vh = np.linalg.svd(fit.jac, full_matrices=False)
    if singular[-1] <= singular[0] * np.sqrt(np.finfo(float).eps):
        raise ValueError("Resonance parameters are not independently resolved.")
    noise = np.linalg.norm(fit.fun) / np.sqrt(fit.fun.size - fit.x.size)
    errors = noise * np.linalg.norm(vh / singular[:, None], axis=0)
    modes = []
    for (w, g, a, b), (dw, dg, _, _) in zip(
        fit.x.reshape(count, 4), errors.reshape(count, 4), strict=True
    ):
        if g <= max(3 * dg, 1e-9) or w <= 3 * dw:
            raise ValueError(
                "Unresolved frequency or decay. Check the mode count and record a longer ringdown."
            )
        modes.append(
            Resonance(
                float(w / (2 * np.pi * duration)),
                float(g / duration),
                complex(a, b) * float(scale),
                float(dw / (2 * np.pi * duration)),
                float(dg / duration),
            )
        )
    return RingdownFit(
        tuple(sorted(modes, key=lambda m: m.frequency)),
        float(times[0]),
        float(times[-1]),
        float(np.linalg.norm(fit.fun) / np.linalg.norm(target)),
    )
