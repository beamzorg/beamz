"""Fixed-beta refinement on BeamZ's x-normal Yee cross section."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

_C0 = 299_792_458.0
_EPS0 = 8.854_187_812_8e-12
_MU0 = 1.256_637_062_12e-6

_E_COMPONENTS = ("Ex", "Ey", "Ez")
_H_COMPONENTS = ("Hx", "Hy", "Hz")


def transverse_grid_metrics(indices, grid):
    """Primal/dual curl distances and volume averages on the actual node indices.

    A mode's Ex samples are transverse nodes, not cell centers. In particular,
    averaging their dual widths does not recover the derivative's primal width.
    Neighboring cells outside the aperture still contribute to the dual metric.
    """
    distances, averages = [], []
    for dimension, axis in enumerate(("z", "y")):
        selector = indices["Ex"][dimension]
        widths = np.asarray(grid.cell_widths(axis), dtype=float)
        nodes = np.arange(widths.size + 1)[selector]
        left_width = widths[np.maximum(nodes - 1, 0)]
        right_width = widths[np.minimum(nodes, widths.size - 1)]
        dual = 0.5 * (left_width + right_width)
        left = left_width / (left_width + right_width)
        right = 1.0 - left
        left = np.where(nodes == widths.size, 1.0, left)
        right = np.where(nodes == 0, 1.0, right)
        distances.append((widths[nodes[:-1]], dual))
        averages.append((left, right))
    return tuple(distances), tuple(averages)


def refine_x_mode_at_fixed_beta(
    profiles,
    indices,
    *,
    component_permittivity,
    component_permeability,
    omega,
    dt,
    resolution,
    k_num,
    direction_sign,
    transverse_cell_widths=None,
    transverse_metrics=None,
    _correct_beta=True,
    _remaining_corrections=10,
    _prior_factor=None,
):
    """Refine E at the selected beta, then reconstruct H from Faraday's law."""
    from scipy import sparse
    from scipy.sparse import linalg as spla

    out = _complex_profiles(profiles)
    nz, ny = out["Ex"].shape
    d = float(resolution)
    sign = 1.0 if float(direction_sign) >= 0.0 else -1.0
    # The transverse stencil and the material sampling are independent of beta.
    base_e, base_h, e_beta, h_beta = _yee_curl_operators(
        sparse,
        out,
        resolution=d,
        delta=0.0,
        transverse_cell_widths=transverse_cell_widths,
        transverse_metrics=transverse_metrics,
    )
    eps, mu = _component_material_vectors(
        out,
        indices,
        component_permittivity=component_permittivity,
        component_permeability=component_permeability,
    )
    omega_d = _discrete_frequency(omega, dt)
    target = (omega_d / _C0) ** 2
    seed = _component_vector(out, _E_COMPONENTS)
    magnetic_seed = _component_vector(out, _H_COMPONENTS)
    if _prior_factor is None:
        _prior_factor = {}
    initial = None
    while True:
        q = 2.0 * np.sin(0.5 * float(k_num) * d) / d
        delta = -1j * sign * q
        curl_e, curl_h = base_e + delta * e_beta, base_h + delta * h_beta
        eig = None
        # The reduced transverse system must reach the factorization reuse threshold.
        if seed.size - nz * ny >= 16384:
            eig = _transverse_eigenpairs(
                sparse,
                spla,
                curl_h,
                curl_e,
                eps,
                mu,
                delta,
                seed,
                target,
                (nz, ny),
                _prior_factor,
            )
        if eig is None:
            operator = curl_h @ sparse.diags(1.0 / mu) @ curl_e
            eig = _converged_shift_invert_eigenpairs(
                spla,
                operator,
                sparse.diags(eps),
                target=target,
                seed=seed,
                count=min(4, seed.size - 2),
                longitudinal_size=nz * ny,
                transverse_shape=(nz, ny),
                prior_factor=_prior_factor,
            )
        values, vectors = eig
        # Both field families distinguish nearby branches with similar E profiles.
        candidates = 1j * (curl_e @ vectors) / (_MU0 * omega_d * mu[:, None])
        selected = int(
            np.argmax(_overlaps(seed, vectors) * _overlaps(magnetic_seed, candidates))
        )
        value = values[selected]
        if _prior_factor:
            gaps = np.abs(np.delete(values, selected) - value)
            if not gaps.size or gaps.min() <= max(
                1e-6 * target, 16 * abs(value - target)
            ):
                _prior_factor.clear()
        electric = np.asarray(vectors[:, selected], dtype=np.complex128)
        phase = np.vdot(seed, electric)
        if abs(phase) > 1e-30:
            electric *= np.exp(-1j * np.angle(phase))
        curl = curl_e @ electric
        magnetic = 1j * curl / (_MU0 * omega_d * mu)
        eigenvalue = float(np.real(value))
        ratio = float(np.sqrt(max(eigenvalue / target, 0.0)))
        if initial is None:
            initial = ratio
        if not (_correct_beta and abs(ratio - 1.0) > 1e-8):
            break
        # Probe the same branch at a nearby longitudinal wavenumber.
        probe = 0.98 * q
        change = -1j * sign * probe - delta
        probe_h = (curl + change * (e_beta @ electric)) / mu
        probe_e = curl_h @ probe_h + change * (h_beta @ probe_h)
        estimate = float(
            np.real(np.vdot(electric, probe_e) / np.vdot(electric, eps * electric))
        )
        slope = (estimate - eigenvalue) / (probe**2 - q**2)
        if not np.isfinite(slope) or abs(slope) <= np.finfo(float).eps:
            slope = 0.5
        corrected = np.sqrt(max(q**2 - (eigenvalue - target) / slope, 0.0))
        beta = 2.0 * np.arcsin(np.clip(0.5 * corrected * d, -1.0, 1.0)) / d
        if not np.isfinite(beta) or beta <= 0:
            break
        seed, magnetic_seed = electric.copy(), magnetic
        k_num = beta
        _remaining_corrections -= 1
        _correct_beta = _remaining_corrections > 0
    rhs = value * (eps * electric)
    residual = np.linalg.norm(curl_h @ (curl / mu) - rhs) / max(
        np.linalg.norm(rhs), np.finfo(float).eps
    )
    out.update(_mode_fields(out, electric, magnetic))
    return out, float(residual), ratio, float(k_num), initial


def _overlaps(seed: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    return np.abs(np.conjugate(seed) @ vectors) / np.maximum(
        np.linalg.norm(vectors, axis=0), np.finfo(float).tiny
    )


def _mode_fields(profiles: dict, electric: np.ndarray, magnetic: np.ndarray) -> dict:
    result = {}
    for names, vector in ((_E_COMPONENTS, electric), (_H_COMPONENTS, magnetic)):
        start = 0
        for name in names:
            shape = profiles[name].shape
            end = start + profiles[name].size
            result[name] = vector[start:end].reshape(shape)
            start = end
    return result


def _discrete_frequency(omega: float, dt: float | None) -> float:
    return (
        float(omega)
        if dt is None
        else 2.0 * np.sin(0.5 * float(omega) * float(dt)) / float(dt)
    )


def _transverse_eigenpairs(
    sparse,
    spla,
    curl_h,
    curl_e,
    eps,
    mu,
    delta,
    seed,
    target,
    shape,
    prior_factor,
):
    """Eliminate longitudinal E using the exact Yee divergence of epsilon E."""
    nz, ny = shape
    ex, hx, hy = nz * ny, (nz - 1) * (ny - 1), (nz - 1) * ny
    if (
        np.any(eps.imag)
        or np.any(mu.imag)
        or np.any(eps.real <= 0)
        or np.any(mu.real <= 0)
    ):
        return None
    transverse = seed[ex:]
    phase = np.exp(-1j * np.angle(transverse[np.argmax(np.abs(transverse))]))
    transverse = transverse * phase
    imaginary = np.hypot(
        np.linalg.norm(transverse.imag), np.linalg.norm((seed[:ex] * phase).real)
    )
    if imaginary > 1e-12 * np.linalg.norm(seed):
        return None
    # The x row of curl(H) contains [-Dz, Dy]. Divergence of this curl
    # vanishes, giving delta*eps_x*Ex = -Dy(eps_y*Ey) - Dz(eps_z*Ez).
    divergence = sparse.hstack(
        (curl_h[:ex, hx + hy :], -curl_h[:ex, hx : hx + hy]), format="csc"
    )
    if abs(delta) <= np.sqrt(np.finfo(float).eps) * np.max(
        np.abs(divergence.data), initial=1
    ):
        return None
    lift = (
        divergence.multiply(eps[ex:])
        .multiply((-1 / (delta * eps[:ex]))[:, None])
        .tocsc()
    )
    ampere = curl_h[ex:, :].multiply(1 / mu).tocsc()
    operator = ampere @ curl_e[:, ex:] + (ampere @ curl_e[:, :ex]) @ lift
    if np.any(operator.data.imag):
        return None
    operator = operator.real.tocsc()
    operator.eliminate_zeros()
    mass = sparse.diags(eps[ex:].real, format="csc")
    try:
        values, vectors = _converged_shift_invert_eigenpairs(
            spla,
            operator,
            mass,
            target=target,
            seed=transverse.real,
            count=min(4, operator.shape[0] - 2),
            transverse_shape=shape,
            prior_factor=prior_factor,
        )
    except RuntimeError:
        prior_factor.clear()
        return None
    full = np.vstack((lift @ vectors, vectors))
    full /= np.linalg.norm(full, axis=0)
    rhs = eps[:, None] * full * values
    residual = np.linalg.norm(curl_h @ ((curl_e @ full) / mu[:, None]) - rhs, axis=0)
    # A tracked vector has already met the strict reduced residual. Check its
    # reconstructed Maxwell residual separately before accepting that shortcut.
    tolerance = 1e-10 if len(values) == 1 else 1e-6
    if np.any(~np.isfinite(residual)) or np.any(
        residual > tolerance * np.linalg.norm(rhs, axis=0)
    ):
        prior_factor.clear()
        return None
    return values, full


def _track_corrected_mode(operator, mass, target, seed, factor):
    """Refine the same polarization after a small change of propagation constant."""
    seed_norm = np.linalg.norm(seed)
    if not np.isfinite(seed_norm) or not seed_norm:
        return None
    reference = seed / seed_norm
    vector = reference
    for _ in range(5):
        applied = operator @ vector
        weighted = mass @ vector
        value = np.vdot(vector, applied) / np.vdot(vector, weighted)
        residual = applied - value * weighted
        relative = np.linalg.norm(residual) / np.linalg.norm(value * weighted)
        if (
            not np.isfinite(relative)
            or relative > 1e-3
            or abs(np.vdot(reference, vector)) < 0.99999
        ):
            break
        if relative < 2e-12 and abs(value / target - 1) < 1e-6:
            return value, vector
        # Project out the resonant component of the preceding shift-invert
        # factor. Only the small transverse change in polarization remains.
        direction = factor @ residual
        vector = vector - (direction - vector * np.vdot(vector, direction))
        vector /= np.linalg.norm(vector)
    return None


def _converged_shift_invert_eigenpairs(
    spla,
    operator,
    mass,
    *,
    target,
    seed,
    count,
    longitudinal_size=0,
    transverse_shape=None,
    prior_factor=None,
):
    """Return numerically valid eigenpairs near ``target``.

    Some ARPACK/SciPy combinations can report converged null-space vectors for
    this singular curl-curl operator even though their generalized eigenpair
    residuals are large. Retrying with a wider search reliably exposes the
    physical modes; independently checking the residual prevents a false mode
    from reaching the refinement validator.
    """
    # At real beta the lossless Yee operator couples Ex to Ey/Ez through an
    # imaginary derivative. Rotating Ex by i makes this sparse problem real,
    # even on a nonuniform grid. Keep complex arithmetic for lossy material
    # or a seed whose polarization requires independent real and imaginary parts.
    phases = None
    if longitudinal_size and not np.any(mass.data.imag):
        phase = np.ones(seed.size, dtype=complex)
        phase[:longitudinal_size] = 1j
        seed_in_basis = phase.conj() * seed
        peak = seed_in_basis[np.argmax(np.abs(seed_in_basis))]
        seed_in_basis *= np.exp(-1j * np.angle(peak))
        if np.linalg.norm(seed_in_basis.imag) <= 1e-12 * np.linalg.norm(seed_in_basis):
            rotated = operator.tocoo(copy=True)
            rotated.data *= phase[rotated.row].conj() * phase[rotated.col]
            if not np.any(rotated.data.imag):
                operator = rotated.real.tocsc()
                mass = mass.real
                seed = seed_in_basis.real
                phases = phase
    real = np.isrealobj(operator.data) and np.isrealobj(seed)
    if prior_factor and prior_factor["OPinv"].shape != operator.shape:
        prior_factor.clear()
    if prior_factor and real:
        tracked = _track_corrected_mode(
            operator, mass, target, seed, prior_factor["OPinv"]
        )
        if tracked is not None:
            value, vector = tracked
            return np.array([value]), (
                phases * vector if phases is not None else vector
            )[:, None]
    if prior_factor:
        prior_factor.clear()
    inverse = {}
    if real and transverse_shape:
        from ._ordering import shift_inverse

        nz, ny = transverse_shape
        components = ((nz, ny - 1), (nz - 1, ny))
        if longitudinal_size:
            components = ((nz, ny), *components)
        inverse = shift_inverse(spla, operator, target, components, mass)
    if prior_factor is not None:
        prior_factor.update(inverse)
    attempts = (count, min(8, operator.shape[0] - 2))
    for candidate_count in dict.fromkeys(attempts):
        eigenpairs = spla.eigs(
            operator,
            M=mass,
            k=candidate_count,
            sigma=target,
            v0=seed,
            **inverse,
            tol=1e-9,  # pyright: ignore[reportArgumentType] -- SciPy infers int from its untyped default.
        )
        values, vectors = cast(tuple[np.ndarray, np.ndarray], eigenpairs)
        valid = []
        for index, value in enumerate(values):
            vector = vectors[:, index]
            right = value * (mass @ vector)
            relative_residual = np.linalg.norm(operator @ vector - right) / max(
                np.linalg.norm(right), np.finfo(float).eps
            )
            if np.isfinite(relative_residual) and relative_residual <= 1e-6:
                valid.append(index)
        if valid:
            selected = vectors[:, valid]
            if phases is not None:
                selected = phases[:, None] * selected
            return values[valid], selected
    raise RuntimeError(
        "fixed-beta mode refinement did not produce a converged eigenpair"
    )


def validate_x_mode_refinement(
    seed_profiles,
    candidate_profiles,
    indices,
    *,
    component_permittivity,
    component_permeability,
    omega,
    dt,
    resolution,
    k_num,
    direction_sign,
    transverse_cell_widths=None,
    transverse_metrics=None,
    integration_weights=None,
    minimum_electric_overlap=None,
    minimum_magnetic_overlap=0.5,
    maximum_impedance_change=4.0,
    maximum_energy_change=4.0,
    maximum_energy_imbalance=4.0,
    maximum_maxwell_residual=5e-3,
):
    """Validate that a refined x-normal profile remains the same physical mode.

    The refinement eigen-residual alone only establishes that the selected
    electric vector solves the assembled curl-curl problem.  These checks also
    require mode identity, a consistent E/H balance, forward signed power, and
    both first-order discrete Maxwell equations. Electric overlap remains a
    diagnostic by default because Yee refinement can legitimately redistribute
    longitudinal electric components; callers may opt into a hard threshold.
    """
    from scipy import sparse

    candidate_profiles = _complex_profiles(candidate_profiles)
    eps, mu = _component_material_vectors(
        candidate_profiles,
        indices,
        component_permittivity=component_permittivity,
        component_permeability=component_permeability,
    )
    eps_weight, mu_weight = eps, mu
    if integration_weights is not None:
        eps_weight = _component_vector(integration_weights, _E_COMPONENTS, float) * eps
        mu_weight = _component_vector(integration_weights, _H_COMPONENTS, float) * mu
    diagnostics: dict[str, Any] = {}

    def measure(label: str, profiles: dict) -> tuple[np.ndarray, np.ndarray]:
        electric = _component_vector(profiles, _E_COMPONENTS)
        magnetic = _component_vector(profiles, _H_COMPONENTS)
        diagnostics[label + "_rms_impedance"] = _ratio(
            np.linalg.norm(electric), np.linalg.norm(magnetic)
        )
        diagnostics[label + "_energy_ratio"] = _ratio(
            _EPS0 * float(np.vdot(electric, eps_weight * electric).real),
            _MU0 * float(np.vdot(magnetic, mu_weight * magnetic).real),
        )
        diagnostics[label + "_signed_power"] = _signed_x_power(
            profiles, resolution, direction_sign, integration_weights
        )
        return electric, magnetic

    seed_e, seed_h = measure("seed", _complex_profiles(seed_profiles))
    electric, magnetic = measure("candidate", candidate_profiles)
    diagnostics["electric_overlap"] = _overlap(seed_e, electric)
    diagnostics["magnetic_overlap"] = _overlap(seed_h, magnetic)
    diagnostics["impedance_change"] = _ratio_change(
        diagnostics["candidate_rms_impedance"], diagnostics["seed_rms_impedance"]
    )
    ratio = diagnostics["candidate_energy_ratio"]
    diagnostics["energy_ratio_change"] = _ratio_change(
        ratio, diagnostics["seed_energy_ratio"]
    )
    diagnostics["candidate_energy_imbalance"] = _ratio_change(ratio, 1.0)
    candidate_power = diagnostics["candidate_signed_power"]

    sign = 1.0 if float(direction_sign) >= 0.0 else -1.0
    delta = (
        -2j * sign * np.sin(0.5 * float(k_num) * float(resolution)) / float(resolution)
    )
    curl_e, curl_h, *_ = _yee_curl_operators(
        sparse,
        candidate_profiles,
        resolution=float(resolution),
        delta=delta,
        transverse_cell_widths=transverse_cell_widths,
        transverse_metrics=transverse_metrics,
    )
    omega_d = _discrete_frequency(omega, dt)
    diagnostics["faraday_residual"] = _relative_pair_residual(
        curl_e @ electric, -1j * _MU0 * omega_d * mu * magnetic
    )
    diagnostics["ampere_residual"] = _relative_pair_residual(
        curl_h @ magnetic, 1j * _EPS0 * omega_d * eps * electric
    )

    rejection_reasons = []
    if minimum_electric_overlap is not None and diagnostics["electric_overlap"] < float(
        minimum_electric_overlap
    ):
        rejection_reasons.append("electric overlap")
    if diagnostics["magnetic_overlap"] < float(minimum_magnetic_overlap):
        rejection_reasons.append("magnetic overlap")
    if diagnostics["impedance_change"] > float(maximum_impedance_change):
        rejection_reasons.append("E/H impedance change")
    if diagnostics["energy_ratio_change"] > float(maximum_energy_change):
        rejection_reasons.append("electric/magnetic energy change")
    if diagnostics["candidate_energy_imbalance"] > float(maximum_energy_imbalance):
        rejection_reasons.append("electric/magnetic energy imbalance")
    if not np.isfinite(candidate_power) or candidate_power <= np.finfo(float).tiny:
        rejection_reasons.append("non-forward signed power")
    if diagnostics["faraday_residual"] > float(maximum_maxwell_residual):
        rejection_reasons.append("Faraday residual")
    if diagnostics["ampere_residual"] > float(maximum_maxwell_residual):
        rejection_reasons.append("Ampere residual")
    diagnostics["accepted"] = not rejection_reasons
    diagnostics["rejection_reason"] = ", ".join(rejection_reasons)
    return not rejection_reasons, diagnostics


def _yee_curl_operators(
    sparse,
    profiles,
    *,
    resolution,
    delta,
    transverse_cell_widths=None,
    transverse_metrics=None,
):
    nz, ny = profiles["Ex"].shape
    # Each forward/backward pair shares the same signed incidence matrix.
    metrics = transverse_metrics if transverse_metrics is not None else (None, None)
    widths = transverse_cell_widths if transverse_metrics is None else None
    if widths is None:
        widths = (None, None)
    (dz, bz), (dy, by) = (
        _transverse_differences(sparse, count, resolution, cells, distances)
        for count, cells, distances in zip((nz, ny), widths, metrics, strict=True)
    )

    def family(names, targets, z, y):
        # The x component supplies both tangential sizes. The other family
        # interchanges node and cell counts, and uses the dual differences.
        src, dst = profiles[names[0]], profiles[targets[0]]
        iz, iy = map(sparse.eye, src.shape)
        oz, oy = map(sparse.eye, dst.shape)
        longitudinal = sparse.csc_matrix((dst.size, src.size))
        y_step = sparse.eye(profiles[names[1]].size)
        z_step = sparse.eye(profiles[names[2]].size)
        beta = sparse.bmat(
            [[longitudinal, None, None], [None, None, -z_step], [None, y_step, None]],
            format="csc",
        )
        curl = sparse.bmat(
            [
                [
                    None,
                    -sparse.kron(z, oy, format="csc"),
                    sparse.kron(oz, y, format="csc"),
                ],
                [sparse.kron(z, iy, format="csc"), None, -delta * z_step],
                [-sparse.kron(iz, y, format="csc"), delta * y_step, None],
            ],
            format="csc",
        )
        return curl, beta

    ce, be = family(_E_COMPONENTS, _H_COMPONENTS, dz, dy)
    ch, bh = family(_H_COMPONENTS, _E_COMPONENTS, bz, by)
    return ce, ch, be, bh


def _component_material_vectors(
    profiles,
    indices,
    *,
    component_permittivity,
    component_permeability,
):
    def vector(names, materials):
        return np.concatenate(
            [
                _material(materials[name], indices[name], profiles[name].shape)
                for name in names
            ]
        )

    return vector(_E_COMPONENTS, component_permittivity), vector(
        _H_COMPONENTS, component_permeability
    )


def _complex_profiles(profiles: dict) -> dict[str, np.ndarray]:
    return {name: np.asarray(value, complex) for name, value in profiles.items()}


def _component_vector(
    profiles: dict, names: tuple, dtype: type = np.complex128
) -> np.ndarray:
    return np.concatenate(
        [np.asarray(profiles[name], dtype=dtype).ravel() for name in names]
    )


def _overlap(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if not np.isfinite(denominator) or denominator <= np.finfo(float).tiny:
        return 0.0
    return float(abs(np.vdot(left, right)) / denominator)


def _ratio(electric: float | np.floating, magnetic: float | np.floating) -> float:
    if np.isfinite(electric) and np.finfo(float).tiny < magnetic < np.inf:
        return float(electric / magnetic)
    return np.inf


def _ratio_change(candidate, seed):
    if (
        not np.isfinite(candidate)
        or not np.isfinite(seed)
        or min(candidate, seed) <= np.finfo(float).tiny
    ):
        return np.inf
    return float(max(candidate / seed, seed / candidate))


def _signed_x_power(
    profiles: dict, resolution: float, direction_sign: float, weights: dict | None
) -> float:
    def flux(e: str, h: str) -> complex:
        area = (
            float(resolution) ** 2
            if weights is None
            else np.asarray(weights[e], dtype=float).ravel()
        )
        return cast(complex, np.vdot(profiles[h].ravel(), area * profiles[e].ravel()))

    return float(
        0.5 * float(direction_sign) * (flux("Ey", "Hz") - flux("Ez", "Hy")).real
    )


def _relative_pair_residual(left, right):
    denominator = max(np.linalg.norm(left), np.linalg.norm(right), np.finfo(float).eps)
    return float(np.linalg.norm(left - right) / denominator)


def _material(values, index, shape):
    arr = np.asarray(values)
    profile = arr[index] if arr.ndim == 3 else arr
    profile = np.asarray(profile, dtype=np.complex128).squeeze()
    if profile.shape != shape:
        raise ValueError(f"Material shape {profile.shape} does not match {shape}")
    return profile.reshape(-1)


def _transverse_differences(
    sparse: Any,
    count: int,
    spacing: float,
    widths: np.ndarray | None = None,
    metrics: tuple | None = None,
) -> tuple[Any, Any]:
    """Scale one incidence matrix by the distances on each staggered grid."""
    incidence = sparse.diags(
        (-1.0, 1.0), (0, 1), shape=(count - 1, count), format="csc"
    )
    if metrics is not None:
        primal, dual = map(np.asarray, metrics)
        if primal.shape != (count - 1,) or dual.shape != (count,):
            raise ValueError("Tensor curl metrics must match the native Yee supports")
    elif widths is not None:
        dual = np.asarray(widths, dtype=float).ravel()
        if dual.size != count:
            raise ValueError(
                "Rectilinear transverse widths must match the x-normal mode plane"
            )
        primal = 0.5 * (dual[:-1] + dual[1:])
    else:
        forward = incidence / spacing
        return forward, -forward.T
    return sparse.diags(1.0 / primal) @ incidence, -sparse.diags(
        1.0 / dual
    ) @ incidence.T
