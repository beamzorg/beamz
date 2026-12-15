"""Readable SciPy implementation for the mode solver.

This module assembles the sparse mode-solver paths in plain Python/SciPy. It
keeps the numerical contract inspectable by users who want to audit the
finite-difference operators against SciPy/ARPACK.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any

import numpy as np

if _TYPE_CHECKING:
    from scipy.sparse import csc_matrix

ETA0 = 376.730_313_666_853_5
MU0 = 1.256_637_062_12e-12
C0 = 2.997_924_58e14
EPSILON0 = 1.0 / (MU0 * C0 * C0)


SparseSolveResult = tuple[np.ndarray, list[np.ndarray], dict[str, object]]


# The SciPy reference layer stays deliberately explicit so finite-difference
# assembly can be audited against the physics model.
@dataclass
class _ModeFields:
    """Mutable six-component field container used during normalization."""

    ex: np.ndarray
    ey: np.ndarray
    ez: np.ndarray
    hx: np.ndarray
    hy: np.ndarray
    hz: np.ndarray

    def components(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return field components in electric-then-magnetic order."""
        return self.ex, self.ey, self.ez, self.hx, self.hy, self.hz

    def add_scaled(self, other: _ModeFields, scale: complex) -> None:
        """Add another mode into this mode with a complex scale factor."""
        # Orthogonalization operates in-place to avoid repeatedly allocating six
        # large component arrays per mode.
        for left, right in zip(self.components(), other.components(), strict=True):
            left += scale * right


def solve_diagonal_scipy_reference(
    *,
    eps_tensor: np.ndarray,
    mu_tensor: np.ndarray,
    dlf: tuple[np.ndarray, np.ndarray],
    dlb: tuple[np.ndarray, np.ndarray],
    num_modes: int,
    neff_guess: float,
    direction: str,
    derivative_scale: float,
    omega: float | None = None,
    num_pml: tuple[int, int] = (0, 0),
    pml_profile: dict[str, float | int] | None = None,
    dmin_pml: tuple[bool, bool] = (True, True),
    dmin_pmc: tuple[bool, bool] = (False, False),
    krylov_dim: int = 32,
    initial_vector: np.ndarray | None = None,
) -> SparseSolveResult:
    """Solve the diagonal sparse eigenproblem with SciPy/ARPACK.

    This is the reduced ``[Ex, Ey]`` transverse eigenproblem for diagonal
    material tensors.
    """

    return _solve_reference(diagonal=True, **locals())


def solve_tensorial_scipy_reference(
    *,
    eps_tensor: np.ndarray,
    mu_tensor: np.ndarray,
    dlf: tuple[np.ndarray, np.ndarray],
    dlb: tuple[np.ndarray, np.ndarray],
    num_modes: int,
    neff_guess: float,
    direction: str,
    derivative_scale: float,
    omega: float | None = None,
    num_pml: tuple[int, int] = (0, 0),
    pml_profile: dict[str, float | int] | None = None,
    dmin_pml: tuple[bool, bool] = (True, True),
    dmin_pmc: tuple[bool, bool] = (False, False),
    krylov_dim: int = 32,
    initial_vector: np.ndarray | None = None,
) -> SparseSolveResult:
    """Solve the first-order tensorial sparse eigenproblem with SciPy/ARPACK."""

    return _solve_reference(diagonal=False, **locals())


def _solve_reference(
    eps_tensor: np.ndarray,
    mu_tensor: np.ndarray,
    dlf: tuple[np.ndarray, np.ndarray],
    *,
    diagonal: bool,
    num_modes: int,
    neff_guess: float,
    direction: str,
    derivative_scale: float,
    krylov_dim: int,
    initial_vector: np.ndarray | None,
    **stencil: Any,
) -> SparseSolveResult:
    sparse, spla, scipy_linalg = _import_scipy()
    shape = len(dlf[0]), len(dlf[1])
    n = shape[0] * shape[1]
    if (
        eps_tensor.shape != mu_tensor.shape
        or eps_tensor.shape[:2] != (3, 3)
        or eps_tensor.shape[-1] != n
    ):
        raise ValueError(
            "eps_tensor and mu_tensor must both have shape (3, 3, len(dlf[0]) * len(dlf[1]))"
        )
    if num_modes <= 0:
        raise ValueError("num_modes must be positive")

    dxf, dxb, dyf, dyb = _create_derivative_matrices(
        sparse,
        eps_tensor=eps_tensor,
        mu_tensor=mu_tensor,
        shape=shape,
        dlf=dlf,
        **stencil,
        scale=float(derivative_scale),
    )
    # Elimination and reconstruction use the same longitudinal inverses.
    inv_eps = sparse.diags(1.0 / eps_tensor[2, 2], format="csc")
    inv_mu = sparse.diags(1.0 / mu_tensor[2, 2], format="csc")
    forward, backward = (dxf, dyf), (dxb, dyb)
    # Only the reduced Ex/Ey operator has eigenvalue -n_eff². The tensor
    # operator keeps transverse H as two additional unknowns per cell.
    if diagonal:
        operator, qmat, q_ep = _assemble_diagonal_operators(
            sparse, eps_tensor, mu_tensor, forward, backward, inv_eps, inv_mu
        )
        operator, initial_vector, shift = _real_arpack_problem_if_close(
            operator, initial_vector, complex(-(neff_guess * neff_guess), 0.0)
        )
    else:
        operator = _assemble_tensorial_operator(
            sparse, eps_tensor, mu_tensor, forward, backward, inv_eps, inv_mu
        )
        shift = complex(neff_guess, 0.0)
    values, vectors = _selected_eigenpairs(
        operator,
        num_modes=num_modes,
        sigma=shift,
        krylov_dim=krylov_dim,
        initial_vector=initial_vector,
        component_shapes=(shape, shape) if diagonal else (),
        spla=spla,
        scipy_linalg=scipy_linalg,
    )
    residuals = np.empty(len(values), float)
    neff = np.asarray(np.sqrt(-values + 0j) if diagonal else values, np.complex128)
    order = np.argsort(-neff.real, kind="stable")

    # Normalize row views of the six output arrays, avoiding a second field stack.
    fields = [np.empty((len(order), n), np.complex128) for _ in range(6)]
    modes = [_ModeFields(*rows) for rows in zip(*fields, strict=True)]
    for i, mode in zip(order, modes, strict=True):
        v = vectors[:, i]
        residuals[i] = np.linalg.norm(operator @ v - values[i] * v)
        ex, ey, ez, hx, hy, hz = mode.components()
        vector = np.asarray(v, dtype=np.complex128)
        ex[:], ey[:] = vector[: 2 * n].reshape(2, n)
        hz_source = dxf @ ey - dyf @ ex
        if diagonal:
            denom = complex(-neff[i].imag, neff[i].real)
            hx[:], hy[:] = ((qmat @ vector) / denom).reshape(2, n)
            # Only the electric block contributes to the longitudinal E curl.
            hx_e, hy_e = ((q_ep @ vector) / denom).reshape(2, n)
            ez_source = dxb @ hy_e - dyb @ hx_e
        else:
            hx[:], hy[:] = vector[2 * n :].reshape(2, n)
            hz_source = hz_source - mu_tensor[2, 0] * hx - mu_tensor[2, 1] * hy
            ez_source = dxb @ hy - dyb @ hx
            ez_source = ez_source - eps_tensor[2, 0] * ex - eps_tensor[2, 1] * ey
        hz[:] = inv_mu @ hz_source
        ez[:] = inv_eps @ ez_source
        for h in (hx, hy, hz):
            h *= -1j / ETA0
        if direction == "-":
            for value in (hx, hy, ez):
                value *= -1.0

    residuals /= np.maximum(np.linalg.norm(vectors, axis=0), np.finfo(float).eps)
    areas = np.outer(*[np.asarray(d, float) for d in dlf]).ravel()
    info = {
        "backend": "scipy_arpack_reference",
        "operator_size": int(vectors.shape[0]),
        "operator_nnz": int(operator.nnz),
        "residuals": residuals[order],
        **_lorentz_orthogonalize_and_normalize(modes, areas),
    }
    return neff[order], fields, info


def _import_scipy():
    """Import SciPy modules lazily so package import stays lightweight."""
    try:
        import scipy.linalg as scipy_linalg
        import scipy.sparse as sparse
        import scipy.sparse.linalg as spla
    except ImportError as exc:  # pragma: no cover - depends on optional extra.
        raise ImportError(
            "the native mode solver requires BeamZ's SciPy runtime dependency"
        ) from exc
    return sparse, spla, scipy_linalg


def _create_derivative_matrices(
    sparse,
    *,
    eps_tensor: np.ndarray,
    mu_tensor: np.ndarray,
    shape: tuple[int, int],
    dlf: tuple[np.ndarray, np.ndarray],
    dlb: tuple[np.ndarray, np.ndarray],
    omega: float | None,
    num_pml: tuple[int, int],
    pml_profile: dict[str, float | int] | None,
    dmin_pml: tuple[bool, bool],
    dmin_pmc: tuple[bool, bool],
    scale: float,
):
    """Assemble scaled Yee derivative matrices with optional PML stretching."""
    speeds = None
    if max(num_pml) > 0:
        if omega is None:
            raise ValueError("omega is required when num_pml is nonzero")
        frequency = float(omega)
        # Estimate relative speed in each side slab once for both stencils.
        eps = _pml_average_all_sides(shape, num_pml, eps_tensor)
        mu = _pml_average_all_sides(shape, num_pml, mu_tensor)
        speeds = (1.0 / np.sqrt(eps * mu)).reshape(2, 2)

    matrices = []
    for axis, size in enumerate(shape):
        for direction, steps in (("f", dlf[axis]), ("b", dlb[axis])):
            matrix = _plane_difference(
                sparse,
                steps,
                shape,
                dmin_pmc[axis],
                axis=axis,
                forward=direction == "f",
            )
            if speeds is not None:
                stretch = _create_sfactor(
                    direction,
                    frequency,
                    np.asarray(steps, dtype=float),
                    size,
                    num_pml[axis],
                    dmin_pml[axis],
                    speeds[axis],
                    pml_profile,
                )
                # C-order flattening runs y fastest. Scale each stencil as built.
                factors = np.asarray([1.0 / value for value in stretch], np.complex128)
                line = factors[:, None] if axis == 0 else factors[None, :]
                values = np.broadcast_to(line, shape).ravel()
                matrix = sparse.diags(values, format="csc") @ matrix
            matrices.append(matrix * complex(scale, 0.0))
    return tuple(matrices)


def _plane_difference(sparse, dls, shape, pmc, *, axis, forward):
    """Lift one staggered 1D stencil onto the C-order transverse plane."""
    count = shape[axis]
    if count == 1:
        total = shape[0] * shape[1]
        return sparse.csc_matrix((total, total), dtype=np.complex128)
    inverse = 1.0 / np.asarray(dls, dtype=float)
    if forward:
        diagonal = -inverse
        diagonal[0] = -inverse[0] if pmc else 0.0
        neighbor, offset = inverse[:-1], 1
    else:
        diagonal = inverse.copy()
        diagonal[0] = 2.0 * inverse[0] if pmc else 0.0
        neighbor, offset = -inverse[1:], -1
    difference = sparse.diags(
        (diagonal, neighbor),
        (0, offset),
        shape=(count, count),
        dtype=np.complex128,
        format="csr",
    )
    identity = sparse.eye(shape[1 - axis], format="csr")
    factors = (difference, identity) if axis == 0 else (identity, difference)
    return sparse.kron(*factors, format="csc")


def _longitudinal_coupling(inverse: csc_matrix, steps: tuple, dual: tuple) -> list:
    """Eliminate the normal field to get the transverse derivative block."""
    dx, dy = dual
    return [[-(row @ dy), row @ dx] for row in (d @ inverse for d in steps)]


def _assemble_diagonal_operators(
    sparse, eps: np.ndarray, mu: np.ndarray, forward, backward, inv_eps, inv_mu
) -> tuple[csc_matrix, csc_matrix, csc_matrix]:
    """Assemble the reduced diagonal-material eigen-operator blocks."""

    # Q = Q_epsilon + Q_partial. The reduced operator acts on [Ex, Ey].
    def material_block(tensor: np.ndarray):
        xx, yy = (sparse.diags(tensor[i, i], format="csc") for i in range(2))
        return sparse.bmat([[None, yy], [-xx, None]], format="csc", dtype=np.complex128)

    p_mu, q_ep = material_block(mu), material_block(eps)
    p_partial = sparse.bmat(
        _longitudinal_coupling(inv_eps, forward, backward), format="csc"
    )
    qmat = q_ep + sparse.bmat(
        _longitudinal_coupling(inv_mu, backward, forward), format="csc"
    )
    mat = p_mu @ qmat + p_partial @ q_ep
    return _canonical_sparse(mat), _canonical_sparse(qmat), _canonical_sparse(q_ep)


def _assemble_tensorial_operator(
    sparse, eps: np.ndarray, mu: np.ndarray, forward, backward, inv_eps, inv_mu
):
    """Assemble the full tensorial first-order eigen-operator."""

    def diag(values: np.ndarray):
        return sparse.diags(values, format="csc")

    def blocks(
        material: np.ndarray, dual: np.ndarray, steps: tuple, opposite: tuple, inverse
    ):
        # Eliminating Ez or Hz contributes a Schur complement of the dual tensor.
        ratio = dual[2, :2] / dual[2, 2]
        schur = dual[:2, :2] - dual[:2, 2, None] * ratio
        (xx, xy), (yx, yy) = _longitudinal_coupling(inverse, steps, opposite)
        coupled = [
            [xx + diag(schur[1, 0]), xy + diag(schur[1, 1])],
            [yx - diag(schur[0, 0]), yy - diag(schur[0, 1])],
        ]
        dx, dy = steps
        zx, zy = map(diag, material[2, :2] / material[2, 2])
        xz, yz = map(diag, dual[:2, 2] / dual[2, 2])
        direct = [
            [-(dx @ zx) - yz @ dy, -(dx @ zy) + yz @ dx],
            [-(dy @ zx) + xz @ dy, -(dy @ zy) - xz @ dx],
        ]
        return direct, coupled

    # The magnetic rows exchange the materials and reverse the Yee derivatives.
    ee, eh = blocks(eps, mu, forward, backward, inv_eps)
    hh, he = blocks(mu, eps, backward, forward, inv_mu)
    rows = [a + b for a, b in zip(ee + he, eh + hh, strict=True)]
    return _canonical_sparse(-1j * sparse.bmat(rows, format="csc"))


def _canonical_sparse(matrix):
    """Return a cleaned CSC sparse matrix."""
    # CSC is the format used by ARPACK and sparse block algebra here.
    matrix = matrix.tocsc()
    matrix.eliminate_zeros()
    return matrix


def _real_arpack_problem_if_close(
    matrix, initial_vector: np.ndarray | None, guess: complex
):
    """Use a real ARPACK problem when the operator and shift are effectively real."""
    # Empty operators cannot be inspected for imaginary scale.
    if matrix.nnz == 0:
        return matrix, initial_vector, guess
    scale = max(float(np.max(np.abs(matrix.data))), 1.0)
    guess_is_real = abs(guess.imag) <= 1e-14 * max(abs(guess), 1.0)

    # If the complex part is numerical noise, cast to real to avoid SciPy's
    # ComplexWarning path and improve reproducibility.
    if guess_is_real and np.max(np.abs(matrix.data.imag)) <= 1e-14 * scale:
        if initial_vector is not None:
            initial_vector = np.asarray(np.real(initial_vector), dtype=float)
        return matrix.real.astype(float), initial_vector, float(guess.real)
    return matrix, initial_vector, guess


def _selected_eigenpairs(
    mat,
    *,
    num_modes: int,
    sigma: complex,
    krylov_dim: int,
    initial_vector: np.ndarray | None,
    spla,
    scipy_linalg,
    component_shapes=(),
) -> tuple[np.ndarray, np.ndarray]:
    """Select eigenpairs nearest the requested shift."""
    from ._ordering import shift_inverse

    size = mat.shape[0]

    # Very small operators cannot use sparse eigs with k >= N - 1, so fall back
    # to dense eig and select the nearest modes manually.
    if num_modes >= size - 1:
        values, vectors = scipy_linalg.eig(mat.toarray())
        order = np.argsort(np.abs(values - sigma))[:num_modes]
        return values[order], vectors[:, order]

    # Keep ARPACK's Krylov subspace large enough for the requested number of
    # modes but bounded by the matrix size.
    ncv = min(size, max(int(krylov_dim), num_modes + 2))

    # Shift-invert mode returns eigenvalues closest to sigma.
    complex_warning = getattr(
        getattr(np, "exceptions", np), "ComplexWarning", RuntimeWarning
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=complex_warning, module="scipy")
        values, vectors = spla.eigs(
            mat,
            k=num_modes,
            sigma=sigma,
            which="LM",
            v0=None if initial_vector is None else np.asarray(initial_vector),
            ncv=ncv,
            **shift_inverse(spla, mat, sigma, component_shapes),
            tol=1e-10,
        )
    return np.asarray(values, dtype=np.complex128), np.asarray(vectors, np.complex128)


def _pml_average_all_sides(
    shape: tuple[int, int], num_pml: tuple[int, int], tensor: np.ndarray
) -> np.ndarray:
    """Average diagonal material components on each boundary side."""
    diagonal = tensor.diagonal(axis1=0, axis2=1).T.reshape(3, *shape)
    out = np.ones(4, dtype=np.complex128)
    for axis, count in enumerate(num_pml):
        if count <= 0:
            continue
        for side, span in enumerate((slice(None, count), slice(-count, None))):
            slab = diagonal[:, span, :] if axis == 0 else diagonal[:, :, span]
            if slab.size:
                out[2 * axis + side] = sum(map(complex, slab.flat)) / slab.size
    return out


def _create_sfactor(
    direction: str,
    omega: float,
    dls: np.ndarray,
    n: int,
    n_pml: int,
    dmin_pml: bool,
    avg_speed: np.ndarray,
    profile: dict[str, float | int] | None,
) -> np.ndarray:
    """Dispatch PML stretch-factor construction for a derivative direction."""
    # No PML means identity stretching along this axis.
    factors = np.ones(n, dtype=np.complex128)
    if n_pml == 0:
        return factors
    if direction not in ("f", "b"):
        raise ValueError(f"direction value {direction} not recognized")
    offset = 0.5 if direction == "f" else 0.0
    # Only the two slabs stretch. The low side wins if the slabs overlap.
    low_stop = min(n, n_pml) if dmin_pml else 0
    for i in range(low_stop):
        depth = n_pml - i - offset
        factors[i] = _s_value(dls[0], depth / n_pml, omega, avg_speed[0], profile)
    for i in range(max(low_stop, n - n_pml + (direction == "b")), n):
        depth = i - (n - n_pml) + offset
        factors[i] = _s_value(dls[-1], depth / n_pml, omega, avg_speed[1], profile)
    return factors


def _s_value(
    dl: float,
    step: float,
    omega: float,
    avg_speed: complex,
    profile: dict[str, float | int] | None,
) -> complex:
    """Evaluate one polynomial PML stretch factor."""
    # Defaults match PmlSpec and are overridden by a validated profile dict.
    values = {} if profile is None else profile
    # Polynomial depth controls both attenuation sigma and coordinate kappa.
    step_power = step ** int(values.get("order", 3))
    lower, upper = float(values.get("kappa_min", 1)), float(values.get("kappa_max", 3))
    kappa = lower + (upper - lower) * step_power
    sigma = avg_speed * (float(values.get("sigma_max", 2)) / (ETA0 * dl) * step_power)
    return complex(kappa, 0.0) + 1j * sigma / (omega * EPSILON0)


def _lorentz_orthogonalize_and_normalize(
    modes: list[_ModeFields], cell_areas: np.ndarray
) -> dict[str, object]:
    """Normalize modes and enforce Lorentz orthogonality."""
    # Modified Gram-Schmidt using the unconjugated Lorentz overlap.
    lorentz_norms = np.empty(len(modes), np.complex128)
    power_norms = np.empty(len(modes), float)
    error = 0.0
    for i, mode in enumerate(modes):
        # Begin with unit power so projection coefficients are stable.
        _normalize_to_unit_power(mode, cell_areas)
        for j in range(i):
            denom = complex(lorentz_norms[j])
            if abs(denom) <= np.finfo(float).eps:
                continue
            coeff = _lorentz_overlap(modes[j], mode, cell_areas) / denom
            mode.add_scaled(modes[j], -coeff)

        # Earlier modes are final, so measure residual coupling as we go.
        _normalize_to_unit_power(mode, cell_areas)
        _apply_dominant_e_phase_convention(mode)
        lorentz_norms[i] = _lorentz_overlap(mode, mode, cell_areas)
        power_norms[i] = abs(_transverse_power(mode, cell_areas))
        for j in range(i):
            denom = float(np.sqrt(abs(lorentz_norms[i]) * abs(lorentz_norms[j])))
            if denom <= np.finfo(float).eps:
                continue
            error = max(
                error, abs(_lorentz_overlap(mode, modes[j], cell_areas)) / denom
            )
    return {
        "power_norms": power_norms,
        "lorentz_norms": lorentz_norms,
        "lorentz_orthogonality_error": float(error),
    }


def _normalize_to_unit_power(mode: _ModeFields, cell_areas: np.ndarray) -> float:
    """Scale a mode to unit transverse power."""
    # Use magnitude so forward/backward sign conventions do not prevent scaling.
    norm = abs(_transverse_power(mode, cell_areas))
    if norm <= np.finfo(float).eps:
        return 0.0
    scale = 1.0 / np.sqrt(norm)

    # Apply one scalar to all six components to preserve field ratios.
    for component in mode.components():
        component *= scale
    return abs(_transverse_power(mode, cell_areas))


def _transverse_power(mode: _ModeFields, cell_areas: np.ndarray) -> complex:
    """Compute conjugated transverse power flux."""
    # For local z propagation, transverse flux is (E x H*) . z.
    return complex(
        np.sum((mode.ex * np.conj(mode.hy) - mode.ey * np.conj(mode.hx)) * cell_areas)
    )


def _lorentz_overlap(
    left: _ModeFields, right: _ModeFields, cell_areas: np.ndarray
) -> complex:
    """Compute the unconjugated reciprocal-product overlap."""
    # Symmetrize the unconjugated cross product to match reciprocal-mode theory.
    left_cross_right = np.sum((left.ex * right.hy - left.ey * right.hx) * cell_areas)
    right_cross_left = np.sum((right.ex * left.hy - right.ey * left.hx) * cell_areas)
    return complex(0.5 * (left_cross_right + right_cross_left))


def _apply_dominant_e_phase_convention(mode: _ModeFields) -> None:
    """Rotate a mode so its largest electric component is real-positive."""
    # Choose a robust phase anchor from the largest electric-field entry.
    electric = np.concatenate((mode.ex, mode.ey, mode.ez))
    if electric.size == 0:
        return
    anchor = electric[int(np.argmax(np.abs(electric) ** 2))]
    if abs(anchor) <= np.finfo(float).eps:
        return

    # Multiplying by conj(anchor)/|anchor| rotates the anchor onto the positive
    # real axis without changing norms.
    phase = np.conj(anchor) / abs(anchor)
    for component in mode.components():
        component *= phase
