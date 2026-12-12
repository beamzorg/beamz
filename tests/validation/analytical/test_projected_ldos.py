"""Electric and magnetic dipole work against bulk and PEC image solutions."""

import numpy as np
import pytest

import beamz as bz
from beamz.analysis import dipole_simulation, projected_ldos

DX = 50e-9
FREQS = bz.LIGHT_SPEED / np.array([1.4e-6, 1.2e-6, 1e-6])


def _run(component, mirror, scale=1.0, index=1.0):
    length = 48 * DX
    time = np.arange(360) * 0.45 * DX / bz.LIGHT_SPEED
    edges = ("left", "right", "bottom", "top", "back") if mirror else "all"
    boundaries = [bz.PML(edges=edges, thickness=8 * DX, formulation="cpml")]
    if mirror:
        boundaries.append(bz.PEC(edges="front"))
    sim = bz.Simulation(
        size=(length,) * 3,
        resolution=DX,
        time=time,
        boundaries=boundaries,
        design=bz.Design(background=bz.Material(index**2)),
    )
    pulse = np.diff(np.exp(-(((np.arange(time.size) - 32) / 7) ** 2)), prepend=0.0)
    z = -length / 2 + 6.2 * DX if mirror else 0.0
    probe = dipole_simulation(
        sim, position=(0, 0, z), component=component, signal=scale * pulse
    )
    return probe.run(backend="jax", performance=False)


@pytest.mark.parametrize("component,sign", [("Ex", -1), ("Hx", 1)])
def test_parallel_dipole_above_pec(component, sign):
    reference = _run(component, False)
    bulk = projected_ldos(reference, FREQS)
    np.testing.assert_allclose(
        bulk.density, 8 * np.pi * FREQS**2 / (3 * bz.LIGHT_SPEED**3), rtol=0.015
    )
    result = _run(component, True, scale=-3.5)
    spectrum = projected_ldos(result, FREQS, reference=reference)
    distance = (6 if component == "Ex" else 6.5) * DX
    np.testing.assert_allclose(spectrum.position[2], distance - 24 * DX, atol=1e-15)
    q = 4 * np.pi * FREQS * distance / bz.LIGHT_SPEED
    image = 1 + sign * 1.5 * (np.sin(q) / q + np.cos(q) / q**2 - np.sin(q) / q**3)
    np.testing.assert_allclose(spectrum.purcell_factor, image, atol=0.003)


def test_bulk_dielectric_projected_density():
    n = 1.5
    f = FREQS / n
    bulk = projected_ldos(_run("Ez", False, index=n), f, background_index=n)
    np.testing.assert_allclose(bulk.purcell_factor, 1.0, atol=0.02)
