"""Analytical checks for the optics notebooks without running FDTD in CI."""

from types import SimpleNamespace

import numpy as np
import pytest

import beamz as bz
from examples.notebooks import _metagrating as grating
from examples.notebooks import _metalens as lens
from examples.notebooks import _visible_optics as optics


def test_grating_order_direction_and_cutoff():
    # A positive phase ramp contains only the +1 spatial harmonic.
    field = np.exp(2j * np.pi * np.arange(32) / 32)
    wl = np.array([0.75, 1, 1.25]) * grating.PERIOD
    power = grating.efficiencies(np.tile(field, (3, 1)), np.ones(3), wl, 1.0)
    expected = np.zeros_like(power)
    expected[0, 2] = np.sqrt(1 - 0.75**2) / grating.SILICA
    np.testing.assert_allclose(power, expected, atol=1e-14)
    with pytest.raises(ValueError, match="Higher diffraction orders"):
        grating.efficiencies(field[None], [1], [0.4 * grating.PERIOD], 1.0)


def test_fourier_orders_recover_bare_interface():
    orders = grating.fourier_orders([1500, 1550, 1600], [], harmonics=3)
    reflection = ((grating.SILICA - 1) / (grating.SILICA + 1)) ** 2
    expected = np.tile([0, 1 - reflection, 0, 0, reflection, 0], (3, 1))
    np.testing.assert_allclose(orders, expected, atol=1e-14)


def test_mirrored_grating_reverses_orders_and_conserves_power():
    ridges = [(-930, 80), (-320, 220)]
    mirrored = [(-x, width) for x, width in ridges]
    orders = grating.fourier_orders([1550], ridges, harmonics=20)
    reverse = grating.fourier_orders([1550], mirrored, harmonics=20)
    np.testing.assert_allclose(orders.sum(axis=1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(orders, reverse[:, [2, 1, 0, 5, 4, 3]], atol=1e-12)
    assert orders[0, 2] > 0.7


def test_metalens_tilted_wave_on_centered_samples():
    # One period across the monitor. With no padding the Fourier sum is exact.
    wavelength = 1.55 * bz.um
    n = 32
    dx = wavelength / 8
    x = (np.arange(n) - (n - 1) / 2) * dx
    kx = 2 * np.pi / (n * dx)
    monitor = SimpleNamespace(
        dft_fields={"Ez": np.exp(1j * kx * x)},
        dft_frequencies=[bz.LIGHT_SPEED / wavelength],
        dft_weight_sum=[2.0],
    )
    wave = lens.angular_spectrum(monitor, 0, wavelength, dx, padding=1)
    k = 2 * np.pi / wavelength
    ky = np.sqrt(k**2 - kx**2)
    z0 = np.sqrt(bz.MU_0 / bz.EPS_0)
    for distance in (0, 2 * wavelength):
        field, flux = wave(distance, x)
        np.testing.assert_allclose(field, np.exp(1j * (kx * x + ky * distance)))
        np.testing.assert_allclose(flux, ky / (2 * k * z0))
        x += dx / 2


@pytest.mark.parametrize("n,pad", [(5, 2), (6, 3)])
def test_scalar_propagation_preserves_window_and_phase(n, pad):
    wavelengths = np.array([450, 635]) * bz.nm
    pitch = 200 * bz.nm
    field = np.ones((2, n, n), dtype=complex)
    unity = np.ones((2, n * pad, n * pad))
    np.testing.assert_allclose(optics.propagate(field, unity), field)

    # A uniform periodic pupil propagates as a plane wave at each wavelength.
    distance = 1.1 * bz.um
    kernel = optics.propagator(n, pitch, wavelengths, distance, pad=1)
    expected = field * np.exp(2j * np.pi * distance / wavelengths[:, None, None])
    np.testing.assert_allclose(optics.propagate(field, kernel), expected)
