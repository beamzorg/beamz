"""Matrix-pencil fits against known damped modes and direct DFT sums."""

import numpy as np
import pytest

from beamz.simulation.experimental_tail import fit_pencil_tail


def test_two_mode_tail_matches_direct_dft():
    poles = np.array([0.89 * np.exp(0.4j), 0.97 * np.exp(-0.2j)])
    channels = np.array([[1.0, 0.3j], [0.2, 1.2]])
    steps = np.arange(1800)
    signal = poles ** steps[:, None] @ channels
    model = fit_pencil_tail(signal[:90], rank=2, holdout_samples=10, delays=12)
    assert model.training_samples == 80
    assert model.holdout_error < 1e-10
    frequencies, dt = np.array([0.0, 0.1, 0.2]), 0.3
    dft = np.exp(2j * np.pi * frequencies[:, None] * dt * steps[90:]) @ signal[90:]
    np.testing.assert_allclose(model.dft_tail(90, frequencies, dt), dft, atol=1e-10)
    with pytest.raises(ValueError, match="fitted interval"):
        model.dft_tail(79, frequencies, dt)
    with pytest.raises(ValueError, match="positive finite sampling interval"):
        model.dft_tail(90, frequencies, 0)


def test_pencil_rejects_growing_or_underspecified_modes():
    growing = 1.02 ** np.arange(64)[:, None]
    with pytest.raises(ValueError, match="nondecaying"):
        fit_pencil_tail(growing, rank=1, holdout_samples=8)
    with pytest.raises(ValueError, match="deficient"):
        fit_pencil_tail(growing, rank=2, holdout_samples=8)
    with pytest.raises(ValueError, match="Insufficient"):
        fit_pencil_tail(growing[:10], rank=1, holdout_samples=8)
