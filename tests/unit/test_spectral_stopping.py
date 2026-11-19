"""Convergence checks use cumulative phasors and reject an isolated plateau."""

from types import SimpleNamespace

import numpy as np
import pytest

from beamz.simulation.spectral_stopping import run_until_spectra_converge


class _Simulation:
    time = np.arange(9, dtype=float)
    normalize_source = None

    def __init__(self, fields):
        self.fields = fields
        self.continuations = []

    def advance(self, *, state, num_steps, backend, performance):
        self.continuations.append(state)
        end = (state or 0) + num_steps
        amplitude = self.fields[end]
        mon = SimpleNamespace(
            name="output",
            dft_frequencies=np.array([1.0]),
            dft_weight_sum=np.array([end]),
            flux=np.array([abs(amplitude) ** 2 / end**2]),
            get_dft_component=lambda name: np.array([[amplitude / end]]),
        )
        return SimpleNamespace(state=end, results={"output": mon})


@pytest.mark.parametrize("cap,converged,steps", [(7, False, 7), (8, True, 8)])
def test_complex_phasor_reset_and_consecutive_stop(cap, converged, steps):
    # Equal-magnitude phasors have the same flux. A phase jump still resets
    # the streak, and the changing DFT average must not prevent convergence.
    phases = {2: 1, 3: 1, 4: 1j, 5: 1j, 6: 1j, 7: 1j, 8: 1j}
    device = _Simulation(phases)
    incident = _Simulation(dict.fromkeys(phases, 1))
    result = run_until_spectra_converge(
        device,
        incident,
        detector_names=("output",),
        incident_name="output",
        source_end_step=2,
        block_steps=1,
        max_steps=cap,
        consecutive_blocks=4,
    )
    assert result.converged is converged
    assert result.steps == steps
    np.testing.assert_allclose(result.efficiency, [[1.0]])
    assert device.continuations == incident.continuations == [None, *range(2, steps)]
    assert result.checks[1].flux_change == pytest.approx(0)
    assert result.checks[1].phasor_change == pytest.approx(np.sqrt(2))
    assert result.checks[1].consecutive_passes == 0
