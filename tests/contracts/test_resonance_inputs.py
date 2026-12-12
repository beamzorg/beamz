"""Ringdown diagnostics for unavailable or unidentifiable data."""

import numpy as np
import pytest

from beamz.analysis import fit_resonances


def test_requires_a_complete_uniform_ringdown():
    times = np.arange(200) * 1e-16
    wave = np.cos(2 * np.pi * 2e14 * times)
    with pytest.raises(ValueError, match="not covered"):
        fit_resonances(times, wave, stop_time=2 * times[-1])
    with pytest.raises(ValueError, match="Insufficient"):
        fit_resonances(times, wave, start_time=times[-5])
    with pytest.raises(ValueError, match="uniformly"):
        fit_resonances(np.delete(times, 50), np.delete(wave, 50))
    with pytest.raises(ValueError, match="nonzero"):
        fit_resonances(times, wave * 0)
    with pytest.raises(ValueError, match="independent"):
        fit_resonances(times, wave, num_modes=2)
    with pytest.raises(ValueError, match="decay"):
        fit_resonances(times, wave)
