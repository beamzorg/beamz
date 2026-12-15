"""Timestep stability of tensor-pole media: a von Neumann analysis of the scheme.

The Yee leapfrog coupled to the pole recurrences of
:mod:`beamz.simulation.anisotropic` (Lorentz and Drude), their CCPR ``E'``
extension (:mod:`beamz.simulation.ccpr`) and gyrotropic poles is a linear
recurrence. In the bulk medium each plane wave evolves independently, so the
scheme is stable exactly when the per-step amplification matrix of every
sampled wave vector has spectral radius at most one. The matrix models the
implemented update, not its continuous limit:

* static operators act through the shared-support collocation, which gives the
  off-diagonal entries the factors ``cos(k_j h_j / 2)``;
* the field update applies the pointwise inverse of ``eps_inf`` (``eps'`` with
  CCPR poles), collocated the same way;
* in 2D only the simulated polarization is kept.

The analytic bound ``S^2 + (Omega dt / 2)^2 < 1`` (in-medium Courant number
``S``, fastest coupled pole frequency ``Omega``) neither holds for every
multi-pole anisotropic medium nor applies once ``B != 0``, so it is not used.
The analysis depends on the medium and ``dt`` only, not on the grid size, and
is cached.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from beamz.const import LIGHT_SPEED
from beamz.design import anisotropic as media_types
from beamz.design.anisotropic import packed_to_matrix

_STABLE = 1.0 + 1e-6  # neutral (static and Drude) modes sit on the unit circle


def _collocated(tensor, c):
    """Bulk symbol of a shared-support operator: cross terms scale by c_r c_c.

    ``tensor`` (3, 3) or (samples, 3, 3); ``c`` (samples, 3) of ``cos(k h / 2)``.
    """
    out = tensor * (c[..., :, None] * c[..., None, :])
    index = np.arange(3)
    out[..., index, index] = tensor[..., index, index]
    return out


def _samples(active: int, count: int = 9) -> np.ndarray:
    grid = np.linspace(-1.0, 1.0, count)
    axes = [grid] * active + [np.zeros(1)] * (3 - active)
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _statics(medium, family):
    """(own static tensor, other family's static tensor, poles) as packed tuples."""
    eps = tuple(map(float, medium.epsilon_r))
    mu = tuple(map(float, medium.mu_r))
    if family == "E":
        return eps, mu, tuple(medium.electric_poles)
    return mu, eps, tuple(medium.magnetic_poles)


def _implicit_static(static, poles, step) -> np.ndarray:
    """``eps' = eps_inf + sum_p (dt / (2 d_p)) B_p`` over the tensor poles."""
    out = packed_to_matrix(static)
    for pole in poles:
        if isinstance(pole, media_types.TensorPole) and pole.has_edot:
            d = 1.0 + 0.5 * pole.damping / LIGHT_SPEED * step
            out = out + pole.edot_matrix * step / (2.0 * LIGHT_SPEED * d)
    return out


@lru_cache(maxsize=512)
def _radius(static, other, poles, family, dt, spacings, polarization) -> float:
    c = LIGHT_SPEED
    step = c * dt  # time in metres
    phase = 0.5 * np.pi * _samples(len(spacings))
    distances = np.ones(3)
    distances[: len(spacings)] = spacings
    kappa = 2.0 / distances * np.sin(phase)
    cos = np.cos(phase)
    eye = np.eye(3)
    curl = 1j * np.cross(eye, kappa[:, None, :])

    def inverse(tensor):
        return _collocated(np.linalg.inv(tensor), cos)

    # Tensor poles solve with eps' (eps_inf with CCPR poles); gyrotropic
    # regions apply their increment afterwards through eps_inf alone.
    edot = any(getattr(p, "has_edot", False) for p in poles)
    plain = inverse(packed_to_matrix(static))
    solve = inverse(_implicit_static(static, poles, step)) if edot else plain
    other_m = inverse(packed_to_matrix(other))
    count = len(poles)
    # The previous field change r, the centred B term's explicit half.
    stop = 6 + 6 * count
    size = stop + 3 * edot
    r = slice(stop, size)
    slots = tuple(slice(start, start + 3) for start in range(6, stop, 3))
    # Write explicit pole increments into their final matrix rows. Only the
    # aggregate tensor increment and the implicit half-steps need scratch space.
    matrix = np.zeros((len(phase), size, size), dtype=complex)
    tensor_delta = np.zeros((len(phase), 3, size), dtype=complex)
    for pole, p, q in zip(poles, slots[:count], slots[count:], strict=True):
        matrix[:, q, p] = eye
        row = matrix[:, p]
        half = 0.5 * pole.damping / c * step
        resonance = (pole.resonance / c * step) ** 2
        weight = _collocated(pole.weight_matrix, cos) * step**2 / c**2
        if isinstance(pole, media_types.GyrotropicPole):
            precession = media_types._cross_matrix(pole.gyration)
            rotation = _collocated(precession, cos) * (step / c)
            implicit = np.linalg.inv((1 + half) * eye - 0.5 * rotation)
            explicit = (1 - half) * eye + 0.5 * rotation
            row[:, :, :3] = implicit @ weight
            row[:, :, p] = (eye + implicit @ (explicit - resonance * eye)) - eye
            row[:, :, q] = -implicit @ explicit
        else:
            d = 1.0 + half
            row[:, :, :3] = weight / d
            row[:, :, p] = (2.0 - resonance) / d * eye - eye
            row[:, :, q] = -(1.0 - half) / d * eye
            if edot:
                row[:, :, r] = _collocated(pole.edot_matrix, cos) * (step / (2 * c * d))
            tensor_delta += row
    # E^{n+1} - E^n before the gyrotropic correction: the change every CCPR
    # pole's implicit B term sees.
    change = np.zeros_like(tensor_delta)
    change[:, :, 0:3] = -(step**2) * solve @ curl @ other_m @ curl
    change[:, :, 3:6] = step * solve @ curl
    change -= solve @ tensor_delta
    matrix[:, :3] = change
    matrix[:, :3, :3] += eye
    matrix[:, 3:6, :3] = -step * other_m @ curl
    matrix[:, 3:6, 3:6] = eye
    for pole, p in zip(poles, slots[:count], strict=True):
        if isinstance(pole, media_types.GyrotropicPole):
            matrix[:, :3] -= plain @ matrix[:, p]
        elif edot:
            matrix[:, p] += matrix[:, p, r] @ change
        matrix[:, p, p] += eye
    if edot:
        matrix[:, r, :] = change
    if polarization is not None:
        # In 2D the TE and TM systems decouple; keep the simulated one. The
        # family's own components are in-plane for E/TE and H/TM.
        in_plane = (polarization == "te") == (family == "E")
        own = (0, 1) if in_plane else (2,)
        other_axes = (2,) if in_plane else (0, 1)
        keep = [*own, *(3 + a for a in other_axes)]
        keep.extend(start + axis for start in range(6, size, 3) for axis in own)
        matrix = matrix[:, *np.ix_(keep, keep)]
    return float(np.abs(np.linalg.eigvals(matrix)).max())


def amplification_radius(medium, family, dt, spacings, polarization=None) -> float:
    """Largest amplification factor per step of the scheme in the bulk medium.

    Wave vectors sample the Brillouin zone of the active axes (``spacings`` in
    m). With two axes, ``polarization`` (``"te"`` or ``"tm"``) keeps only the
    simulated field components (both when None). Material losses are omitted,
    which only removes damping. Neutral modes (static fields, Drude) sit at 1.
    """
    spacing = tuple(map(float, spacings))
    return _radius(*_statics(medium, family), family, float(dt), spacing, polarization)


def _courant_rate(medium, spacings) -> float:
    """(S / dt)^2 for the in-medium Courant number S (CFL at S = 1)."""
    tensors = packed_to_matrix((medium.epsilon_r, medium.mu_r))
    eps_floor, mu_floor = np.linalg.eigvalsh(tensors)[:, 0]
    vacuum = LIGHT_SPEED**2 * sum(1.0 / spacing**2 for spacing in spacings)
    return float(vacuum / (eps_floor * mu_floor))


def max_stable_timestep(medium, family, spacings, polarization=None) -> float:
    """Largest stable dt (bisection on :func:`amplification_radius`).

    Bounded above by the in-medium CFL limit of the static tensors.
    """

    def stable(dt):
        radius = amplification_radius(medium, family, dt, spacings, polarization)
        return radius <= _STABLE

    upper = float(1.0 / np.sqrt(_courant_rate(medium, spacings))) * (1.0 - 1e-9)
    if stable(upper):
        return upper
    lower = 0.0
    for _ in range(40):
        middle = 0.5 * (lower + upper)
        if stable(middle):
            lower = middle
        else:
            upper = middle
        if upper - lower < 1e-4 * upper:
            break
    return lower


def check_stability(medium, family, dt, grid) -> None:
    """Reject a timestep at which a medium's pole scheme grows in the bulk."""
    static, _, poles = _statics(medium, family)
    step = LIGHT_SPEED * dt
    if np.linalg.eigvalsh(_implicit_static(static, poles, step))[0] <= 0.0:
        raise ValueError(
            "The implicit CCPR update divides by eps_inf + sum_p dt/(2 + gamma_p "
            f"dt) B_p, which is not positive definite at dt={dt:.3e} s. "
            "Reduce the timestep or refit the medium."
        )
    material_grid = grid.material_grid
    active = len(material_grid.shape)
    spacings = tuple(grid.geometry.min_spacings[:active])
    polarization = material_grid.polarization if active == 2 else None
    radius = amplification_radius(medium, family, dt, spacings, polarization)
    if radius <= _STABLE:
        return
    limit = max_stable_timestep(medium, family, spacings, polarization)
    hint = ""
    # Pole frequency that would leave a margin at this dt, if the in-medium
    # Courant number alone is still stable; folding slows Lorentz/Drude poles.
    headroom = 1.0 - _courant_rate(medium, spacings) * dt**2
    if headroom > 0.0 and any(
        isinstance(pole, media_types.TensorPole) and pole.edot is None for pole in poles
    ):
        hint = (
            " For poles far above the band of interest, medium.fold_fast_poles("
            f"{1.8 * np.sqrt(headroom) / dt:.3e}) slows them enough for this dt."
        )
    raise ValueError(
        f"Tensor poles are unstable at dt={dt:.3e} s (amplification "
        f"{radius:.6f} per step); this medium needs dt < {limit:.3e} s." + hint
    )
