"""Continue a confined Yee mode into homogeneous transverse cladding.

The finite-section eigensolve selects the branch. A volume integral equation
then removes the artificial boundary at the aperture. Only the polarization
inside the dielectric contrast is unknown. The FFT workspace separates periodic
images of that contrast and never enlarges the injected or measured plane.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, gmres

from beamz.const import LIGHT_SPEED, MU_0
from beamz.lattice import _FIELD_COMPONENTS

from . import _yee


def _solve_contrast(shape, indices, root, seed, q, k2, background):
    """Solve (I - sqrt(chi) G(q) sqrt(chi)) v = 0 with seed.T v = 1."""
    # With Ex in quadrature, the forward difference symbol is p = (q, py, pz).
    # Inverting |p|² I - p p* - k² eps_bg I gives the dyadic Green operator
    # G = (k² I - p p* / eps_bg) / (|p|² - k² eps_bg).
    py = np.expm1(2j * np.pi * fft.rfftfreq(shape[1]))
    pz = np.expm1(2j * np.pi * fft.fftfreq(shape[0]))[:, None]
    transverse = abs(py) ** 2 + abs(pz) ** 2
    source = np.zeros((3, *shape))
    v = seed.copy()
    initial_q = q

    def apply(x, derivative=False):
        source[indices] = root * x
        a = np.asarray(fft.rfft2(source))
        div = (q * a[0] + py.conj() * a[1] + pz.conj() * a[2]) / background
        div_prime = a[0] / background if derivative else None
        a *= k2
        for row, p in zip(a, (q, py, pz), strict=True):
            row -= p * div
            row *= inverse
            if div_prime is not None:
                row[:] = -(2 * q * row + p * div_prime) * inverse
        if derivative:
            a[0] -= div * inverse
        return np.asarray(fft.irfft2(a, s=shape))

    def product(x):
        # Border the Jacobian with the wavenumber derivative and gauge row.
        return np.r_[
            x[:-1] - root * apply(x[:-1])[indices] + x[-1] * slope, seed @ x[:-1]
        ]

    # SciPy dispatches this factory to a callable-backed operator subclass.
    operator = cast(Callable[..., LinearOperator], LinearOperator)
    jacobian = operator((v.size + 1,) * 2, matvec=product, dtype=float)
    for _ in range(5):
        if not (k2 * background < q * q < 4 and abs(q - initial_q) < 0.01 * initial_q):
            return None
        inverse = 1 / (transverse + q * q - k2 * background)
        field = apply(v)
        residual = v - root * field[indices]
        if np.linalg.norm(residual) < 1e-12:
            return field, q
        slope = -root * apply(v, derivative=True)[indices]
        delta, info = gmres(
            jacobian, np.r_[-residual, 0.0], atol=1e-14, restart=32, maxiter=3
        )
        if info or not np.isfinite(delta).all():
            return None
        v += delta[:-1]
        q += delta[-1]
    return None


def _fields(seed, u, delta, spacing, omega_d):
    """Crop E/H and supply just the exterior H terms in the boundary curl."""
    ex, ey, ez = u
    nz, ny = seed["Ex"].shape

    def dy(a):
        return np.roll(a, -1, axis=1) - a

    def dz(a):
        return np.roll(a, -1, axis=0) - a

    scale = 1j / (spacing * MU_0 * omega_d)
    hx = scale * (dy(ez) - dz(ey))
    hy = scale * (dz(ex) - delta * ez)
    hz = scale * (delta * ey - dy(ex))
    fields = {}
    for name, a in zip(_FIELD_COMPONENTS, (*u, hx, hy, hz), strict=True):
        rows, cols = seed[name].shape
        fields[name] = a[:rows, :cols].copy()
    # The finite backward differences normally assume zero magnetic field
    # beyond each edge. Add exactly those samples from the continued solution.
    x, y, z = (np.zeros_like(fields[name]) for name in _yee._E_COMPONENTS)
    x[:, 0] -= hz[:nz, -1]
    x[:, -1] += hz[:nz, ny - 1]
    x[0] += hy[-1, :ny]
    x[-1] -= hy[nz - 1, :ny]
    y[0] -= hx[-1, : ny - 1]
    y[-1] += hx[nz - 1, : ny - 1]
    z[:, 0] += hx[: nz - 1, -1]
    z[:, -1] -= hx[: nz - 1, ny - 1]
    return fields, np.concatenate([a.ravel() for a in (x, y, z)]) / spacing


def continue_mode(
    seed,
    indices,
    *,
    component_permittivity,
    component_permeability,
    omega,
    dt,
    resolution,
    k_num,
    direction_sign,
    transverse_metrics=None,
):
    """Return None if the finite branch cannot safely be continued."""
    nz, ny = seed["Ex"].shape
    if transverse_metrics is not None or min(nz, ny) < 5 or nz * ny > 16384:
        return None
    eps, mu = _yee._component_material_vectors(
        seed, indices, component_permittivity, component_permeability
    )
    background = eps[0].real
    if (
        np.any(mu != 1)
        or np.any(eps.imag)
        or not np.isfinite(eps).all()
        or background <= 0
        or np.any(eps.real < background)
    ):
        return None
    omega_d = _yee._discrete_frequency(omega, dt)
    k2 = (omega_d * resolution / LIGHT_SPEED) ** 2
    q = 2 * np.sin(0.5 * k_num * resolution)
    if not 0 < k2 * background < q * q < 4 or q <= 0:
        return None
    # Separate cyclic images by at least 26 transverse decay lengths. Bound
    # workspace and Krylov history even for weak confinement or large cores.
    decay = 2 * np.arcsinh(np.sqrt(q * q - k2 * background) / 2)
    guard = int(np.ceil(26 / decay))
    if (nz + guard) * (ny + guard) > 65536:
        return None
    shape = tuple(fft.next_fast_len(n + guard) for n in (nz, ny))
    chi = np.zeros((3, nz, ny))
    start = 0
    margin = min(nz, ny)
    for plane, name in zip(chi, _yee._E_COMPONENTS, strict=True):
        a = seed[name]
        contrast = eps.real[start : start + a.size].reshape(a.shape) - background
        # All three staggered supports must have a clear cladding strip.
        # Measure the actual strip, including asymmetric and off-centre cores.
        for dim in (0, 1):
            occupied = np.flatnonzero(np.any(contrast, axis=1 - dim))
            if occupied.size:
                margin = min(
                    margin, int(occupied[0]), a.shape[dim] - 1 - int(occupied[-1])
                )
        if margin < 2:
            return None
        plane[: a.shape[0], : a.shape[1]] = contrast
        start += a.size
    active = np.nonzero(chi)
    root = np.sqrt(chi[active])
    if not 0 < root.size <= 8192:
        return None

    electric = _yee._component_vector(seed, _yee._E_COMPONENTS)
    rotation = -1j * direction_sign
    v = electric.copy()
    v[: nz * ny] /= rotation
    v = v[eps.real > background] * root
    v *= np.exp(-1j * np.angle(v[np.argmax(abs(v))]))
    norm = np.linalg.norm(v.real)
    if not norm > 0 or np.linalg.norm(v.imag) > 1e-9 * norm:
        return None
    result = _solve_contrast(shape, active, root, v.real / norm, q, k2, background)
    if result is None:
        return None
    u, q = result
    # A shift toward cutoff lengthens the evanescent tail. The local
    # Maxwell residual alone cannot detect interaction with a cyclic image.
    decay = 2 * np.arcsinh(np.sqrt(q * q - k2 * background) / 2)
    if guard * decay < 24:
        return None
    u = u.astype(complex)
    u[0] *= rotation
    fields, exterior = _fields(seed, u, rotation * q, resolution, omega_d)
    e = _yee._component_vector(fields, _yee._E_COMPONENTS)
    # Match the gauge of the selected branch before the usual unit-power
    # normalization. The caller checks both overlaps and both Maxwell curls.
    norm = np.vdot(e, e).real
    if not norm > 0:
        return None
    scale = np.vdot(e, electric) / norm
    for field in fields.values():
        field *= scale
    return (
        fields,
        2 * np.arcsin(q / 2) / resolution,
        exterior * scale,
        float(decay),
        margin,
    )
