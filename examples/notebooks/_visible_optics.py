"""Broadband periodic-cell calibration and scalar propagation for visible optics."""

import numpy as np

import beamz as bz


def post_library(wavelengths, heights, pitch, width, dx=25e-9, run_time=90e-15):
    """Measure co-polarized complex field relative to an air cell at a fixed plane."""
    freqs = bz.LIGHT_SPEED / np.asarray(wavelengths)
    f0 = np.mean(freqs)
    aperture = (pitch, pitch, 0)
    top = max(heights) / 2

    def measure(height):
        design = bz.Design(background=bz.Material(1.0))
        if height > 0:
            design += bz.Box(
                center=(0, 0, height / 2 - top),
                size=(width, width, height),
                material=bz.Material(2.0**2),
            )
        sim = bz.Simulation(
            design=design,
            size=(pitch, pitch, 2 * top + 2.0e-6),
            grid_spec=bz.GridSpec.uniform(dx, courant=0.85),
            run_time=run_time,
            sources=[
                bz.PlaneWaveSource(
                    center=(0, 0, -top - 0.45e-6),
                    size=aperture,
                    direction="+z",
                    # Launch early enough to collect delayed light from the tallest posts.
                    source_time=bz.GaussianPulse(f0, 0.18 * f0, offset=1.0),
                )
            ],
            boundaries=[
                bz.Periodic(axes=("x", "y")),
                bz.PML(edges=("front", "back"), thickness=0.35e-6, formulation="cpml"),
            ],
            monitors=[
                bz.FluxMonitor(
                    center=(0, 0, top + 0.45e-6),
                    size=aperture,
                    freqs=freqs,
                    name="exit",
                )
            ],
        )
        result = sim.run(backend="jax", progress=False, performance=False).renormalize(
            None
        )
        return result["exit"].dft_fields["Ex"].reshape(len(freqs), -1).mean(axis=1)

    reference = measure(0)
    return (
        np.array([measure(h) if h else reference for h in heights]).T
        / reference[:, None]
    )


def propagator(n, pitch, wavelengths, distance, pad=3):
    """Band-limited angular spectrum on a padded square, in unshifted FFT order.

    Suppress evanescent waves and limit the lateral ray walk to half the
    padded window so the propagation phase is sampled at least twice per cycle.
    """
    freq = np.fft.fftfreq(pad * n, d=pitch)
    radial_sq = freq[:, None] ** 2 + freq[None, :] ** 2
    k = 1 / np.asarray(wavelengths)[:, None, None]
    cutoff = k / np.sqrt(1 + (2 * distance / (pad * n * pitch)) ** 2)
    kz = np.sqrt(np.maximum(k**2 - radial_sq, 0.0))
    return np.where(radial_sq <= cutoff**2, np.exp(2j * np.pi * distance * kz), 0.0)


def propagate(field, transfer, xp=np):
    """Pad, propagate and return the original window, one plane per wavelength."""
    n = field.shape[-1]
    extra = transfer.shape[-1] - n
    margin = extra // 2
    padding = (margin, extra - margin)
    padded = xp.pad(field, ((0, 0), padding, padding))
    out = xp.fft.ifft2(xp.fft.fft2(padded) * transfer)
    return out[:, margin : margin + n, margin : margin + n]
