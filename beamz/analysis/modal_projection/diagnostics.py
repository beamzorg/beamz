"""Diagnostics for modal projection coefficient solves."""

from __future__ import annotations

import numpy as np

_RECONSTRUCTION_DEFAULTS = {
    "residual": np.nan,
    "residual_e": np.nan,
    "residual_h": np.nan,
    "residual_balanced": np.nan,
    "e_scale": np.nan + 0j,
    "h_scale": np.nan + 0j,
}


def _relative_residual(target, reconstruction):
    denom = float(np.linalg.norm(target))
    if denom <= 1e-30 or not np.isfinite(denom):
        return np.nan
    return float(np.linalg.norm(target - reconstruction) / denom)


def _modal_projection_reconstruction_residual(field_vec, projection, coeff):
    matrix = np.asarray(projection.get("mode_matrix", ()), dtype=np.complex128)
    if matrix.ndim != 2 or not matrix.size or matrix.shape[1] < 2:
        return np.nan
    field = np.asarray(field_vec, dtype=np.complex128).ravel()[: len(matrix)]
    pair = np.asarray(coeff, dtype=np.complex128).ravel()[:2]
    if not field.size or pair.size < 2:
        return np.nan
    return _relative_residual(field, matrix[: field.size, :2] @ pair)


def _modal_projection_reconstruction_diagnostics_from_matrix(
    field_vec,
    mode_matrix,
    coeff,
    component_slices=(),
):
    matrix = np.asarray(mode_matrix, dtype=np.complex128)
    result = _RECONSTRUCTION_DEFAULTS.copy()
    if matrix.ndim != 2 or not matrix.size:
        return result
    target = np.asarray(field_vec, dtype=np.complex128).ravel()[: len(matrix)]
    amplitudes = np.asarray(coeff, dtype=np.complex128).ravel()[: matrix.shape[1]]
    if not target.size or not amplitudes.size:
        return result
    recon = matrix[: target.size, : amplitudes.size] @ amplitudes
    result["residual"] = _relative_residual(target, recon)
    parts: dict[str, list[slice]] = {"E": [], "H": []}
    for name, start, stop in component_slices:
        family = str(name)[:1]
        lo, hi = max(0, int(start)), min(int(stop), target.size)
        if family in parts and lo < hi:
            # The usual E/E/H/H layout needs just two views, even on large planes.
            spans = parts[family]
            if spans and spans[-1].stop == lo:
                lo = spans.pop().start
            spans.append(slice(lo, hi))

    # Fit both gains before updating the reconstruction, even for overlapping spans.
    gains = []
    for family, indices in parts.items():
        label = family.lower()
        result[f"residual_{label}_scaled"] = np.nan
        if not indices:
            continue
        mask = indices[0] if len(indices) == 1 else np.r_[tuple(indices)]
        measured, predicted = target[mask], recon[mask]
        result[f"residual_{label}"] = _relative_residual(measured, predicted)
        power = np.vdot(predicted, predicted)
        if 1e-30 < abs(power) < np.inf:
            scale = np.vdot(predicted, measured) / power
            result[f"{label}_scale"] = scale
            result[f"residual_{label}_scaled"] = _relative_residual(
                measured, scale * predicted
            )
            if np.isfinite(abs(scale)):
                gains.append((mask, scale))
    for mask, scale in gains:
        recon[mask] *= scale
    result["residual_balanced"] = _relative_residual(target, recon)
    return result
