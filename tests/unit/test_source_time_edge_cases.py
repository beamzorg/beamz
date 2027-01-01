"""Fast numerical contracts for temporal source utilities and spectra."""

from __future__ import annotations

import numpy as np
import pytest

from beamz import GaussianPulse, SampledSignal, ramped_cosine
from beamz.devices.sources.time import (
    analytic_signal_quadrature,
    analytic_subband_waveforms,
    band_taper_weights,
    chebyshev_frequency_nodes,
    gaussian_band_pulse,
    interpolate_time_signal,
    partition_weights_by_frequency,
    sample_source_waveforms,
)


def test_interpolation_and_hilbert_edge_cases_have_explicit_zero_behavior():
    assert interpolate_time_signal([], 0.0, 1.0) == 0.0
    assert interpolate_time_signal([2.0], 0.0, 1.0) == 2.0
    assert interpolate_time_signal([2.0, 4.0], 0.5, 1.0) == 3.0
    assert interpolate_time_signal([2.0, 4.0], -1.0, 1.0) == 0.0
    assert interpolate_time_signal([2.0, 4.0], 2.0, 1.0) == 0.0

    assert analytic_signal_quadrature([]).shape == (0,)
    np.testing.assert_array_equal(analytic_signal_quadrature([2.0]), [0.0])
    for count in (5, 6):
        signal = np.cos(2.0 * np.pi * np.arange(count) / count)
        quadrature = analytic_signal_quadrature(signal)
        assert quadrature.shape == signal.shape
        assert abs(float(np.mean(quadrature))) < 1e-12


def test_array_interpolation_holds_the_final_sample_for_one_tick():
    times = np.arange(-0.5, 3.5, 0.5)
    sampled = interpolate_time_signal([2.0, 4.0, -2.0], times, 1.0)
    np.testing.assert_array_equal(sampled, [0.0, 2.0, 3.0, 4.0, 1.0, -2.0, -2.0, 0.0])
    np.testing.assert_array_equal(
        interpolate_time_signal([], times, 1.0), np.zeros_like(times)
    )


def test_half_steps_preserve_subnormals_and_signed_zero_for_source_tail_clamping():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    samples = np.array([4 * tiny, 0, -0.0, -0.0, -0.0], np.float32)
    times = np.arange(samples.size + 1) + 0.5
    result = interpolate_time_signal(samples, times, 1.0).astype(np.float32)
    expected = np.array([2 * tiny, 0, -0.0, -0.0, -0.0, 0], np.float32)
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


def test_source_waveform_sampling_supports_protocol_callable_and_arrays():
    sampled = SampledSignal(
        values=np.array([0.0, 1.0, 0.0]),
        quadrature=np.array([1.0, 0.0, -1.0]),
        dt=1.0,
        freq0=1.0,
    )
    signal, quadrature = sample_source_waveforms(sampled, t0=0.0, dt=1.0, num_steps=3)
    np.testing.assert_array_equal(signal, [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(quadrature, [1.0, 0.0, -1.0])

    signal, quadrature = sample_source_waveforms(
        lambda time: 2.0 * time,
        t0=0.0,
        dt=0.5,
        num_steps=3,
        signal_quadrature=lambda time: -time,
    )
    np.testing.assert_array_equal(signal, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(quadrature, [0.0, -0.5, -1.0])

    signal, quadrature = sample_source_waveforms(
        [0.0, 1.0, 0.0, -1.0],
        t0=0.0,
        dt=1.0,
        num_steps=3,
        signal_quadrature=[1.0, 0.0, -1.0, 0.0],
    )
    np.testing.assert_array_equal(signal, [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(quadrature, [1.0, 0.0, -1.0])


def test_frequency_partition_is_normalized_exact_at_nodes_and_clamped():
    with pytest.raises(ValueError, match="at least one"):
        partition_weights_by_frequency(np.array([1.0]), np.array([]))
    with pytest.raises(ValueError, match="strictly positive"):
        partition_weights_by_frequency(np.array([1.0]), np.array([0.0, 1.0]))

    single = partition_weights_by_frequency(np.array([-2.0, 0.0, 2.0]), np.array([1.0]))
    np.testing.assert_array_equal(single, np.ones((1, 3)))

    nodes = np.array([1.0, 2.0, 3.0])
    frequencies = np.array([-4.0, 1.0, 1.5, 2.0, 4.0])
    weights = partition_weights_by_frequency(frequencies, nodes)
    np.testing.assert_allclose(weights.sum(axis=0), 1.0, atol=1e-12)
    np.testing.assert_array_equal(weights[:, 1], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(weights[:, 3], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(weights[:, 0], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(weights[:, -1], [0.0, 0.0, 1.0])


def test_analytic_subbands_preserve_shape_and_reconstruct_waveform():
    empty_nodes, empty = analytic_subband_waveforms(
        np.array([], dtype=complex), dt=0.1, profile_frequencies=np.array([1.0, 2.0])
    )
    np.testing.assert_array_equal(empty_nodes, [1.0, 2.0])
    assert empty.shape == (0, 0)

    time = np.arange(32) * 0.01
    waveform = np.exp(2j * np.pi * 3.0 * time) + 0.5 * np.exp(2j * np.pi * 6.0 * time)
    nodes, subbands = analytic_subband_waveforms(
        waveform, dt=0.01, profile_frequencies=np.array([3.0, 6.0])
    )
    np.testing.assert_array_equal(nodes, [3.0, 6.0])
    assert subbands.shape == (2, waveform.size)
    np.testing.assert_allclose(subbands.sum(axis=0), waveform, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("length", [4095, 4096])
def test_finite_subbands_do_not_reinject_a_pulse_at_the_opposite_end(length):
    dt = 1 / 256
    time = np.arange(length) * dt
    frequencies = np.array([43.0, 45.0, 48.0, 51.0, 53.0])
    for center in (1.0, time[-1] - 1.0):
        pulse = np.exp(-0.5 * ((time - center) / 0.04) ** 2 + 2j * np.pi * 48 * time)
        nodes, bands = analytic_subband_waveforms(
            pulse, dt=dt, profile_frequencies=frequencies, finite_pulse=True
        )
        quiet = np.abs(time - center) > 14
        assert np.max(np.abs(bands[:, quiet])) < 1e-6 * np.max(np.abs(bands))
        np.testing.assert_allclose(bands.sum(axis=0), pulse, atol=1e-12)
        phase = np.exp(-2j * np.pi * nodes[:, None] * time)
        response = (phase @ bands.T) / (phase @ pulse)[:, None]
        np.testing.assert_allclose(response, np.eye(nodes.size), atol=1e-12)


def test_smooth_extension_preserves_in_band_interpolation():
    nodes = np.array([3.0, 4.0, 7.0])
    frequencies = np.linspace(3.0, 7.0, 101)
    np.testing.assert_array_equal(
        partition_weights_by_frequency(frequencies, nodes, smooth_edges=True),
        partition_weights_by_frequency(frequencies, nodes),
    )


def test_broadband_taper_recalibrates_profile_nodes_and_ends_exactly():
    dt = 1 / 256
    time = np.arange(2048) * dt
    waveform = np.exp(-(((time - 2) / 0.12) ** 2) + 2j * np.pi * 48 * time)
    taper = band_taper_weights(time, (4.0, 4.5))
    nodes, subbands = analytic_subband_waveforms(
        waveform,
        dt=dt,
        profile_frequencies=np.array([44, 48, 52]),
        taper=taper,
    )
    np.testing.assert_array_equal(subbands[:, time >= 4.5], 0)
    np.testing.assert_allclose(
        subbands.sum(axis=0), waveform * taper, rtol=1e-11, atol=1e-12
    )
    phase = np.exp(-2j * np.pi * nodes[:, None] * time)
    response = (phase @ subbands.T) / (phase @ (waveform * taper))[:, None]
    np.testing.assert_allclose(response, np.eye(nodes.size), rtol=1e-10, atol=1e-10)


def test_ramped_cosine_requires_a_complete_envelope_specification():
    time = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match="t_max"):
        ramped_cosine(time, amplitude=1.0, frequency=1.0)
    with pytest.raises(ValueError, match="t_max"):
        ramped_cosine(time, amplitude=1.0, frequency=1.0, ramp_duration=0.1)

    implicit = ramped_cosine(time, amplitude=1.0, frequency=1.0, phase=None, t_max=1.0)
    explicit = ramped_cosine(
        time,
        amplitude=1.0,
        frequency=1.0,
        phase=0.0,
        ramp_duration=0.1,
        t_max=1.0,
    )
    np.testing.assert_allclose(implicit, explicit)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"values": [], "dt": 1.0}, "cannot be empty"),
        ({"values": [1.0], "dt": 0.0}, "positive and finite"),
        ({"values": [1.0], "dt": np.inf}, "positive and finite"),
        (
            {"values": [1.0, 2.0], "quadrature": [1.0], "dt": 1.0},
            "must match",
        ),
    ],
)
def test_sampled_signal_rejects_invalid_grids(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SampledSignal(**kwargs)


def test_sampled_signal_infers_carrier_interpolates_and_normalizes_spectrum():
    singleton = SampledSignal([1.0], dt=0.5)
    assert singleton.freq0 == 0.0

    signal = SampledSignal([0.0, 1.0, 0.0, -1.0], dt=0.25)
    assert signal.freq0 == pytest.approx(1.0)
    values, quadrature = signal.sample([-1.0, 0.25, 2.0])
    np.testing.assert_array_equal(values, [0.0, 1.0, 0.0])
    assert quadrature.shape == values.shape

    spectrum = signal.spectrum(np.array([[0.0, 1.0]]), normalize=True)
    assert spectrum.shape == (1, 2)
    assert np.max(np.abs(spectrum)) == pytest.approx(1.0)
    np.testing.assert_allclose(
        signal.dft_normalization_spectrum([1.0]),
        signal.spectrum([1.0], normalize=True) / (2.0 * np.pi),
    )


def test_gaussian_pulse_dc_policy_and_frequency_nodes_are_deterministic():
    assert chebyshev_frequency_nodes(10.0, 2.0, 1).tolist() == [10.0]
    nodes = chebyshev_frequency_nodes(10.0, 2.0, 4)
    assert np.all(np.diff(nodes) > 0)
    assert np.mean(nodes) == pytest.approx(10.0)

    times = np.linspace(0.0, 80e-15, 8001)
    with_dc = GaussianPulse(2e14, 1e14, remove_dc_component=False).sample(times)[0]
    without_dc = GaussianPulse(2e14, 1e14, remove_dc_component=True).sample(times)[0]
    assert float(np.mean(without_dc)) == pytest.approx(0.0, abs=1e-7)
    assert not np.array_equal(with_dc, without_dc)

    normalized = GaussianPulse(2e14, 2e13).spectrum([2e14], normalize=True)
    np.testing.assert_allclose(np.abs(normalized), [1.0])


def test_gaussian_band_pulse_owns_readonly_arrays_without_running_a_simulation():
    pulse = gaussian_band_pulse(
        [1e14, 2e14],
        carrier_frequency=1.5e14,
        dt=1e-15,
        run_after_sources_uoc=20.0,
        max_output_distance_um=5.0,
    )

    assert pulse.sigma > 0.0
    assert pulse.source_end_time > pulse.peak_time
    assert pulse.tail_cap_time >= pulse.tail_time
    assert pulse.time.shape == pulse.signal.shape == pulse.signal_quadrature.shape
    for array in (
        pulse.frequencies,
        pulse.time,
        pulse.signal,
        pulse.signal_quadrature,
    ):
        assert not array.flags.writeable


@pytest.mark.parametrize("remove_dc", [False, True])
def test_gaussian_pulse_samples_do_not_depend_on_window_or_chunk(remove_dc):
    pulse = GaussianPulse(5.9e14, 2.9e14, offset=3.7, remove_dc_component=remove_dc)
    times = np.arange(24000) * 1e-17
    whole = pulse.sample(times)
    short = pulse.sample(times[:12000])
    chunk = pulse.sample(times[4000:9000])
    for component, prefix, middle in zip(whole, short, chunk, strict=True):
        np.testing.assert_array_equal(component[:12000], prefix)
        np.testing.assert_array_equal(component[4000:9000], middle)


@pytest.mark.parametrize("remove_dc", [False, True])
def test_gaussian_pulse_spectrum_matches_integrated_quadratures(remove_dc):
    # A broad carrier makes the DC correction significant. Integrate both
    # quadratures independently of the analytic spectrum implementation.
    pulse = GaussianPulse(2e14, 1.5e14, offset=3.73, remove_dc_component=remove_dc)
    times = np.arange(10000) * 1e-17
    signal, quadrature = pulse.sample(times)
    frequencies = np.array([0, 1e14, 2e14, 3e14, 4e14])
    measured = np.sum(
        (signal.astype(float) - 1j * quadrature.astype(float))[None, :]
        * np.exp(2j * np.pi * frequencies[:, None] * times),
        axis=1,
    ) * (times[1] - times[0])
    expected = pulse.spectrum(frequencies)
    np.testing.assert_allclose(measured, expected, rtol=2e-7, atol=2e-23)
    if remove_dc:
        assert abs(measured[0]) < 2e-23
        assert abs(pulse.spectrum([0])[0]) < 2e-30
    np.testing.assert_allclose(
        pulse.spectrum([pulse.freq0], normalize=True), [1.0], atol=1e-14
    )


@pytest.mark.parametrize("complex_signal", [False, True])
def test_discrete_spectrum_matches_direct_sum_without_a_frequency_matrix(
    monkeypatch, complex_signal
):
    from beamz.devices.sources.time import _discrete_spectrum

    rng = np.random.default_rng(721)
    times = np.arange(1307) * 4.7e-17 + 3e-15
    values = rng.normal(size=times.size)
    if complex_signal:
        values = values + 1j * rng.normal(size=times.size)
    freqs = np.linspace(-2e14, 3e14, 19)
    expected = np.sum(
        values[:, None] * np.exp(1j * 2 * np.pi * times[:, None] * freqs[None, :]),
        axis=0,
    )
    original_exp = np.exp

    def bounded_exp(phase, *args, **kwargs):
        assert phase.size <= times.size, "DFT temporary grew with frequency count"
        return original_exp(phase, *args, **kwargs)

    monkeypatch.setattr(np, "exp", bounded_exp)
    np.testing.assert_allclose(
        _discrete_spectrum(values, times, freqs), expected, rtol=2e-13, atol=2e-12
    )


def test_discrete_spectrum_trims_only_exact_zero_padding(monkeypatch):
    from beamz.devices.sources.time import _discrete_spectrum
    from beamz.simulation.observe import _signal_dft_spectrum

    times = np.arange(10000) * 1e-16
    values = np.zeros(times.size)
    values[400:460] = np.cos(np.arange(60))
    values[470] = np.nextafter(0.0, 1.0)
    freqs = np.array([1.7e14, 1.9e14])
    expected = np.sum(
        values[:, None] * np.exp(1j * 2 * np.pi * times[:, None] * freqs[None, :]),
        axis=0,
    )
    exp = np.exp
    sizes = []

    def bounded(phase):
        sizes.append(phase.size)
        return exp(phase)

    monkeypatch.setattr(np, "exp", bounded)
    np.testing.assert_allclose(
        _discrete_spectrum(values, times, freqs), expected, rtol=2e-13, atol=2e-12
    )
    np.testing.assert_allclose(
        _signal_dft_spectrum(values, times, freqs),
        2 * expected / times.size,
        rtol=2e-13,
        atol=2e-12,
    )
    assert max(sizes) == 71, "Subnormal samples must be retained; only exact zeros trim"
