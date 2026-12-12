"""Closed surface integration against exact electric dipole and plane wave fields."""

from dataclasses import replace

import numpy as np
import pytest

import beamz as bz
from beamz.analysis import RadiationBox
from beamz.const import LIGHT_SPEED, MU_0

FREQS = np.array([2e14, 3e14])
CENTER = np.full(3, 1e-6)
DX = 0.05e-6


@pytest.fixture(scope="module", params=["uniform", "graded"])
def acquisition(request):
    boxes = [
        RadiationBox(
            center=CENTER,
            size=np.array([20, 24, 16]) * DX * scale,
            freqs=FREQS,
            name=name,
        )
        for scale, name in [(1, "inner"), (1.5, "outer")]
    ]
    time = np.arange(40) * DX * 0.5 / LIGHT_SPEED
    design = bz.Design(width=2e-6, height=2e-6, depth=2e-6, material=bz.Material(1))
    if request.param == "graded":
        edges = np.arange(41) * DX
        edges[1::2] += 0.08 * DX
        grid = bz.RectilinearGrid(edges, edges, edges)
        domain = dict(material_grid=design.rasterize(grid, smoothing="volume"))
    else:
        domain = dict(design=design, resolution=DX)
    sim = bz.Simulation(
        **domain,
        time=time,
        sources=[
            bz.GaussianSource(
                position=tuple(CENTER),
                width=DX,
                signal=np.exp(-(((np.arange(len(time)) - 5) / 2) ** 2)),
            )
        ],
        monitors=[m for box in boxes for m in box.monitors],
        normalize_source=None,
    )
    return boxes, sim.run(backend="jax", performance=False)


def _sample(run, box, fields):
    """Encode analytic phasors in the acquisition's raw, staggered DFT convention."""
    monitors = {}
    for spec in box.monitors:
        data = run[spec.name]
        coords = []
        for axis, c, size in zip("xyz", spec.center, spec.size, strict=True):
            if not size:
                coords.append([c])
            else:
                centers = run.metadata.grid.centers(axis)
                interval = data.sample_region.axis_interval(axis)
                coords.append(centers[interval.start : interval.stop])
        z, y, x = np.meshgrid(*coords[::-1], indexing="ij")
        points = np.stack([x, y, z], axis=-1).reshape(-1, 3) - CENTER
        e, h = fields(points)
        values = {}
        for key in spec.dft_components:
            component = (e if key[0] == "E" else h)[..., "xyz".index(key[1])]
            if key[0] == "H":
                component = component * np.exp(
                    1j * np.pi * FREQS[:, None] * data.dft_base_dt
                )
            values[key] = (
                component * data.dft_weight_sum[:, None] / data.dft_amplitude_scale
            )
        monitors[spec.name] = replace(data, dft_fields=values)
    return replace(run, monitors=monitors)


def test_plane_wave_net_absorption(acquisition):
    (box, _), run = acquisition
    alpha = np.array([0.0, 1e5])[:, None, None]
    impedance = MU_0 * LIGHT_SPEED

    def wave(points):
        k0 = 2 * np.pi * FREQS[:, None, None] / LIGHT_SPEED
        index = 1 + 1j * alpha / k0
        amplitude = np.exp(1j * k0 * index * points[None, :, 0:1])
        return amplitude * [0, 1, 0], amplitude * [0, 0, 1] * index / impedance

    data = _sample(run, box, wave)
    area = 24 * 16 * DX**2
    incoming = area / (2 * impedance) * np.exp(alpha.ravel() * 20 * DX)
    outgoing = area / (2 * impedance) * np.exp(-alpha.ravel() * 20 * DX)
    np.testing.assert_allclose(box.flux(data, faces="-x"), -incoming, rtol=1e-6)
    np.testing.assert_allclose(
        box.flux(data), outgoing - incoming, rtol=1e-6, atol=1e-28
    )


def test_hertzian_dipole_complex_far_field_and_power(acquisition):
    boxes, run = acquisition
    n = 1.25
    k = 2 * np.pi * FREQS[:, None, None] * n / LIGHT_SPEED
    impedance = MU_0 * LIGHT_SPEED / n
    p = np.array([0.0, 0.0, 1.0])

    def dipole(points):
        r = np.linalg.norm(points, axis=-1, keepdims=True)
        u = points / r
        radial = u * (u @ p)[:, None]
        kr = k * r
        wave = np.exp(1j * kr) / r
        e = wave * (p - radial + (3 * radial - p) * (1 / kr**2 - 1j / kr))
        h = wave * np.cross(u, p) * (1 + 1j / kr) / impedance
        return e, h

    rays = np.array([[1.0, 0, 0], [0, 0, -1], [0.6, 0, 0.8], [0, -0.8, 0.6]])
    transverse = p - rays * (rays @ p)[:, None]
    shift = np.array([0.2e-6, -0.1e-6, 0.05e-6])
    expected = transverse * np.exp(1j * k * (rays @ shift)[:, None])
    for box in boxes:
        data = _sample(run, box, dipole)
        far = box.far_field(data, rays, refractive_index=n, origin=CENTER + shift)
        np.testing.assert_allclose(far.electric, expected, atol=0.003)
        np.testing.assert_allclose(far.intensity[:, 0], 1 / (2 * impedance), rtol=0.005)
        np.testing.assert_allclose(
            box.flux(data), 4 * np.pi / (3 * impedance), rtol=0.002
        )


def test_compiled_pulse_radiates_outward(acquisition):
    (box, _), run = acquisition
    assert np.all(box.flux(run) > 0)
    assert np.all(box.far_field(run, [1, 0, 0]).intensity > 0)
