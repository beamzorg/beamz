"""Fourier reduction of the lossless full-tensor Yee updates.

The normal-axis symbol of node/edge averaging is cos(beta dx/2), while
that of a centered derivative is -2i sin(beta dx/2)/dx. Keeping both is
necessary: replacing the constitutive operator by a cell tensor loses the
normal averaging even in a spatially homogeneous anisotropic dielectric.
Permeability mirrors permittivity: inverse diagonals on each H site and
cross terms on cell centers, the shared magnetic support of the time step.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from beamz.const import EPS_0, LIGHT_SPEED, MU_0
from beamz.constitutive import (
    electric_tensor_coefficients,
    magnetic_tensor_coefficients,
)

from ._yee import _E_COMPONENTS, _H_COMPONENTS, _mode_fields, _yee_curl_operators
from ._yee import transverse_grid_metrics as transverse_metrics


def _average(count):
    columns = np.arange(count - 1)
    return sparse.csc_matrix(
        (
            np.full(2 * columns.size, 0.5),
            (np.tile(columns, 2), np.concatenate((columns, columns + 1))),
        ),
        shape=(count - 1, count),
    )


def _extend(count, weights=None):
    """Cell-to-node averaging with the same edge extension as the timestep."""
    if weights is not None:
        left, right = weights
        columns = np.arange(count - 1)
        return sparse.csc_matrix(
            (
                np.concatenate((right[:-1], left[1:])),
                (np.concatenate((columns, columns + 1)), np.tile(columns, 2)),
            ),
            shape=(count, count - 1),
        )
    avg = _average(count).T.tolil()
    avg[0, 0] = 1.0
    avg[-1, -1] = 1.0
    return avg.tocsc()


def _inverse_family(profiles, indices, tensors, grid, *, magnetic: bool):
    """Factor out the material and transverse sampling shared by all beta probes."""
    names = _H_COMPONENTS if magnetic else _E_COMPONENTS
    nz, ny = profiles[names[0]].shape
    site = indices[names[0]]
    if magnetic:
        diagonal, cross = magnetic_tensor_coefficients(tensors)
        if profiles["Hy"].shape != (nz, ny + 1) or profiles["Hz"].shape != (nz + 1, ny):
            raise ValueError("Tensor magnetic profiles do not share one cell aperture")
        if grid is not None and profiles["Ex"].shape != (nz + 1, ny + 1):
            raise ValueError("Tensor magnetic profiles do not match the node aperture")
        z, y, x = site
        site = z, y, min(int(x), np.asarray(cross).shape[2] - 1)
    else:
        diagonal, cross = electric_tensor_coefficients(tensors)
    weights = (None, None) if grid is None else transverse_metrics(indices, grid)[1]
    values = np.asarray(cross[site])
    if values.shape != (nz, ny, 3):
        kind = "cell" if magnetic else "node"
        raise ValueError(f"Tensor {kind} context does not cover the mode aperture")
    direct = []
    for row, name in enumerate(names):
        axis = np.asarray(diagonal[row][indices[name]])
        if axis.shape != profiles[name].shape:
            kind = "magnetic" if magnetic else "electric"
            raise ValueError(f"Tensor {kind} support does not cover the mode aperture")
        direct.append(sparse.diags(axis.ravel()))

    # Nodes and cells reverse the roles of the two interpolation operators.
    ey, ez = ny + int(magnetic), nz + int(magnetic)
    expand = (
        sparse.kron(sparse.eye(nz), _extend(ey, weights[1])),
        sparse.kron(_extend(ez, weights[0]), sparse.eye(ny)),
    )
    shrink = (
        sparse.kron(sparse.eye(nz), _average(ey)),
        sparse.kron(_average(ez), sparse.eye(ny)),
    )
    to_site, from_site = (shrink, expand) if magnetic else (expand, shrink)
    xy, xz, yz = (sparse.diags(v.ravel()) for v in np.moveaxis(values, -1, 0))
    y_from_z = from_site[0] @ yz @ to_site[1]
    z_from_y = from_site[1] @ yz @ to_site[0]

    def at_beta(beta: float, spacing: float):
        normal = np.cos(0.5 * beta * spacing) * sparse.eye(nz * ny)
        return sparse.bmat(
            [
                [direct[0], normal @ xy @ to_site[0], normal @ xz @ to_site[1]],
                [from_site[0] @ xy @ normal, direct[1], y_from_z],
                [from_site[1] @ xz @ normal, z_from_y, direct[2]],
            ],
            format="csc",
        )

    return at_beta


def inverse_operator(profiles, indices, tensors, *, beta, spacing, grid=None):
    """Assemble E <- inverse-epsilon curl(H) on an x-normal cross section."""
    return _inverse_family(profiles, indices, tensors, grid, magnetic=False)(
        beta, spacing
    )


def inverse_magnetic_operator(profiles, indices, tensors, *, beta, spacing, grid=None):
    """Assemble H <- inverse-mu B on an x-normal cross section.

    Hx sits on the normal nodes and averages onto cell centers with the same
    cos(beta dx/2) symbol as Ex onto primal nodes; Hy and Hz reach cell
    centers by transverse node-to-cell averaging, and return with the
    cell-to-node extension used by the propagation.
    """
    return _inverse_family(profiles, indices, tensors, grid, magnetic=True)(
        beta, spacing
    )


def refine_tensor_mode(
    profiles,
    indices,
    tensors,
    *,
    omega,
    dt,
    spacing,
    beta,
    direction_sign,
    grid=None,
    magnetic_tensors=None,
):
    """Match the prescribed discrete frequency, tracking the seed by overlap.

    Failure is explicit; a failed coupled solve must never return its continuum
    seed as an allegedly propagation-consistent port mode. ``magnetic_tensors``
    (packed ``mu_hx``, ``mu_hy``, ``mu_hz`` and ``mu_cell``) adds the inverse
    permeability of the propagation; without it the medium is nonmagnetic.
    """
    seed = np.concatenate([profiles[k].reshape(-1) for k in _E_COMPONENTS])
    omega_d = 2 * np.sin(0.5 * omega * dt) / dt
    target = (omega_d / LIGHT_SPEED) ** 2
    sign = float(direction_sign)
    metrics = None if grid is None else transverse_metrics(indices, grid)[0]

    base_e, base_h, e_beta, h_beta = _yee_curl_operators(
        sparse, profiles, resolution=spacing, delta=0.0, transverse_metrics=metrics
    )
    epsilon = _inverse_family(profiles, indices, tensors, grid, magnetic=False)
    mu = (
        _inverse_family(profiles, indices, magnetic_tensors, grid, magnetic=True)
        if magnetic_tensors
        else None
    )
    vacuum = (
        None
        if mu
        else sparse.eye(sum(np.size(profiles[n]) for n in _H_COMPONENTS), format="csc")
    )

    def solve(k, initial):
        delta = -2j * sign * np.sin(0.5 * k * spacing) / spacing
        ce, ch = base_e + delta * e_beta, base_h + delta * h_beta
        inv = epsilon(k, spacing)
        inv_mu = mu(k, spacing) if mu else vacuum
        op = inv @ ch @ inv_mu @ ce
        count = min(6, op.shape[0] - 2)
        values, vectors = cast(
            tuple[np.ndarray, np.ndarray],
            spla.eigs(
                op / target,
                k=count,
                sigma=1.00001,
                v0=initial,
                tol=1e-10,  # pyright: ignore[reportArgumentType] -- SciPy's untyped default.
                return_eigenvectors=True,
            ),
        )
        overlaps = np.abs(initial.conj() @ vectors) / np.linalg.norm(vectors, axis=0)
        # The curl-curl operator has a large static nullspace. Its longitudinal
        # vectors may overlap a continuum seed but cannot represent a mode at
        # the requested nonzero frequency. Never track one as a port branch.
        physical = (np.real(values) > 1e-6) & (np.abs(np.imag(values)) < 1e-7)
        if not np.any(physical):
            raise ValueError(
                "Tensor mode search found no finite-frequency propagating eigenpair"
            )
        selected = int(np.argmax(np.where(physical, overlaps, -np.inf)))
        value, electric = values[selected], vectors[:, selected]
        residual = np.linalg.norm(op @ electric - value * target * electric) / (
            target * np.linalg.norm(electric)
        )
        if residual > 1e-7 or abs(value.imag) > 1e-7:
            raise ValueError(
                f"Tensor mode eigenpair failed residual check: {residual:.3g}"
            )
        return float(value.real - 1), electric, ce, ch, inv, inv_mu

    k = abs(float(beta))
    previous = None
    for _iteration in range(15):
        error, electric, ce, ch, inv, inv_mu = solve(k, seed)
        if abs(error) < 2e-8:
            break
        if previous is None:
            probe = k * 1.001
            probe_error, *_ = solve(probe, electric)
            slope = (probe_error - error) / (probe - k)
        else:
            slope = (error - previous[1]) / (k - previous[0])
        if not np.isfinite(slope) or abs(slope * k) < 1e-9:
            raise ValueError(
                "Tensor mode propagation-constant solve has a singular slope"
            )
        previous = (k, error)
        k -= np.clip(error / slope, -0.1 * k, 0.1 * k)
        if not 0 < k * spacing < np.pi:
            raise ValueError(
                "Tensor mode lies outside the supported propagating branch"
            )
        seed = electric
    else:
        raise ValueError(
            f"Tensor mode frequency mismatch did not converge: {error:.3g}"
        )
    magnetic = 1j * (inv_mu @ (ce @ electric)) / (MU_0 * omega_d)
    phase = np.angle(magnetic[np.argmax(np.abs(magnetic))])
    electric *= np.exp(-1j * phase)
    magnetic *= np.exp(-1j * phase)
    out = _mode_fields(profiles, electric, magnetic)
    # Both first-order equations, rather than only a second-order eigen-residual.
    faraday = inv_mu @ (ce @ electric) + 1j * MU_0 * omega_d * magnetic
    ampere = inv @ (ch @ magnetic) - 1j * EPS_0 * omega_d * electric
    diagnostics = {
        "tensor_frequency_error": abs(error),
        "tensor_iterations": _iteration + 1,
        "tensor_faraday_residual": float(
            np.linalg.norm(faraday) / np.linalg.norm(inv_mu @ (ce @ electric))
        ),
        "tensor_ampere_residual": float(
            np.linalg.norm(ampere) / (EPS_0 * omega_d * np.linalg.norm(electric))
        ),
    }
    if (
        max(
            diagnostics["tensor_faraday_residual"],
            diagnostics["tensor_ampere_residual"],
        )
        > 1e-7
    ):
        raise ValueError(
            f"Tensor mode failed first-order Maxwell validation: {diagnostics}"
        )
    return out, k, diagnostics
