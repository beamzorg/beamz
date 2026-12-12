"""Damped-mode fits against known poles and a conducting Fabry–Pérot cavity."""

import jax.numpy as jnp
import numpy as np
import pytest

import beamz as bz
from beamz.analysis import fit_resonances
from beamz.design import MaterialGrid


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("stride", [1, 3])
def test_two_noisy_modes_within_one_fourier_bin(real, stride):
    t = np.arange(0, 1000, stride) * 1e-16
    frequencies = np.array([2e14, 2.06e14])
    rates = np.array([1e13, 2e13])
    amplitudes = np.array([1, 0.45 + 0.2j])
    signal = np.exp(-t[:, None] * (rates + 2j * np.pi * frequencies)) @ amplitudes
    rng = np.random.default_rng(3)
    signal += 1e-3 * (rng.normal(size=t.size) + 1j * rng.normal(size=t.size))
    result = fit_resonances(t, signal.real if real else signal, num_modes=2)
    assert 0 < result.relative_error < 0.005
    for mode, frequency, rate, amplitude in zip(
        result.modes, frequencies, rates, amplitudes, strict=True
    ):
        assert abs(mode.frequency - frequency) < 5 * mode.frequency_std
        assert abs(mode.decay_rate - rate) < 5 * mode.decay_rate_std
        np.testing.assert_allclose(mode.amplitude, amplitude, atol=0.005)
        np.testing.assert_allclose(mode.q_factor, np.pi * frequency / rate, rtol=0.015)


def test_fit_window_excludes_drive_and_sets_phase_reference():
    t = np.arange(500) * 2e-16
    pole = 2e14 - 1j * 1e12
    trace = (0.2 - 0.7j) * np.exp(-2j * np.pi * pole * (t - t[100]))
    trace[:100] = 1e6
    fit = fit_resonances(t, trace, start_time=t[100], stop_time=t[450])
    (mode,) = fit.modes
    np.testing.assert_allclose(mode.complex_frequency, pole, rtol=1e-10)
    np.testing.assert_allclose(mode.phase_rad, np.angle(0.2 - 0.7j), atol=1e-10)
    assert fit.relative_error < 1e-10


def test_lossy_fabry_perot_frequency_and_q_converge():
    # The fundamental standing wave between PEC mirrors has k = pi/L.
    length = 1e-6
    sigma = 200.0
    decay = sigma / (2 * bz.EPS_0)
    omega = np.sqrt((np.pi * bz.LIGHT_SPEED / length) ** 2 - decay**2)
    exact = np.array([omega / (2 * np.pi), omega / (2 * decay)])
    errors = []
    for cells in (24, 48):
        dx = length / cells
        shape = (4, cells)
        sim = bz.Simulation(
            material_grid=MaterialGrid(
                np.ones(shape, dtype=np.float32),
                np.float32(sigma),
                np.float32(1),
                dx,
                shape,
                polarization="tm",
            ),
            time=np.arange(40 * cells) * 0.5 * dx / bz.LIGHT_SPEED,
            boundaries=[bz.PEC(edges=("left", "right")), bz.Periodic(axes="y")],
            monitors=[bz.FieldRecorder(("Ez",), interval=2)],
        )
        state = sim.initial_state()
        profile = np.sin(np.pi * np.arange(state.ez.shape[1]) / cells)
        state = state._replace(
            ez=jnp.asarray(
                np.broadcast_to(profile, state.ez.shape), dtype=state.ez.dtype
            )
        )
        recorder = sim.advance(state=state, backend="jax", progress=False).results[
            "fields"
        ]
        fit = fit_resonances(
            recorder.field_times, recorder.fields["Ez"][:, 2, cells // 2]
        )
        (mode,) = fit.modes
        errors.append(abs(np.array([mode.frequency, mode.q_factor]) / exact - 1))
    assert np.all(errors[1] < 0.35 * errors[0])
    assert np.all(errors[1] < 2e-4)
