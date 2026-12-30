"""Field colocation helpers for modal projection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from beamz import lattice
from beamz.devices.modes.fields import _modal_power, _normalize_profiles

from . import geometry


def _interpolate_columns(
    values: np.ndarray, source, target, *, fill=None
) -> np.ndarray:
    result = np.empty((len(target), values.shape[1]), dtype=np.complex128)
    for column, samples in zip(result.T, values.T, strict=True):
        column[:] = np.interp(target, source, samples, left=fill, right=fill)
    return result


def _interpolate_plane_matrix_2d(
    values: np.ndarray,
    src0: np.ndarray,
    src1: np.ndarray,
    dst0: np.ndarray,
    dst1: np.ndarray,
) -> np.ndarray:
    src0, src1, dst0, dst1 = (
        np.asarray(axis, dtype=float).ravel() for axis in (src0, src1, dst0, dst1)
    )
    arr = np.asarray(values, dtype=np.complex128)
    if arr.shape != (src0.size, src1.size):
        raise ValueError(
            "Plane interpolation shape mismatch: "
            f"values={arr.shape}, src0={src0.size}, src1={src1.size}"
        )
    if np.array_equal(src0, dst0) and np.array_equal(src1, dst1):
        return arr.copy()
    intermediate = _interpolate_columns(arr.T, src1, dst1).T
    return _interpolate_columns(intermediate, src0, dst0)


def _colocate_monitor_component_matrix_3d(
    sim,
    monitor,
    component: str,
    values: np.ndarray,
    *,
    axis: str,
    target0: np.ndarray,
    target1: np.ndarray,
) -> np.ndarray:
    src0, src1 = geometry._monitor_component_plane_coords_3d(
        sim, monitor, component, axis
    )
    data = np.asarray(values, dtype=np.complex128)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2:
        raise ValueError(
            f"Expected DFT matrix with shape (nfreq, npoints) for component '{component}', got {data.shape}."
        )
    n_src = int(src0.size * src1.size)
    if data.shape[1] != n_src:
        raise ValueError(
            f"Component '{component}' has {data.shape[1]} samples but expected {n_src} from monitor geometry."
        )
    if np.array_equal(src0, target0) and np.array_equal(src1, target1):
        return data
    out = np.empty((len(data), len(target0) * len(target1)), dtype=np.complex128)
    for result, samples in zip(out, data, strict=True):
        plane = samples.reshape(src0.size, src1.size)
        result[:] = _interpolate_plane_matrix_2d(
            plane, src0, src1, target0, target1
        ).ravel()
    return out


def _colocate_field_components_to_projection_3d(
    sim,
    monitor,
    field_components: Mapping[str, np.ndarray],
    projection: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    targets = (projection.get("analysis_coords0"), projection.get("analysis_coords1"))
    axis = projection.get("axis")
    if axis is None or any(target is None for target in targets):
        return {
            name: np.asarray(value, dtype=np.complex128)
            for name, value in field_components.items()
        }
    target0, target1 = (np.asarray(target, dtype=float) for target in targets)
    colocated = {}
    for name, value in field_components.items():
        interp = _colocate_monitor_component_matrix_3d(
            sim, monitor, name, value, axis=str(axis), target0=target0, target1=target1
        )
        colocated[name] = interp[0] if np.ndim(value) == 1 else interp
    return colocated


def _discrete_mode_samples(
    sim: Any, mode: Any, profiles: Mapping, axis: str, components: tuple, targets: tuple
) -> dict[str, np.ndarray]:
    grid = geometry._analysis_grid(sim)
    if grid is not None and grid.metric_kind == "isotropic_uniform":
        grid = None
    samples = {}
    for name in components:
        index = mode.component_indices.get(name)
        if name not in profiles or index is None:
            continue
        arr = np.asarray(profiles[name], dtype=np.complex128)
        if arr.ndim == 1:
            arr = arr[:, None]
        first, second = geometry._indexed_coordinates(sim, name, index, axis, grid)
        rows, cols = min(len(arr), len(first)), min(arr.shape[1], len(second))
        if rows and cols:
            samples[name] = _interpolate_plane_matrix_2d(
                arr[:rows, :cols], first[:rows], second[:cols], *targets
            ).ravel()
    missing = [name for name in components if name not in samples]
    if missing:
        raise RuntimeError(
            "Discrete mode is missing projection components: " + ", ".join(missing)
        )
    return samples


def _sample_modal_basis_normal_3d(
    profiles,
    *,
    axis,
    plane_position,
    wave_number,
    direction,
    grid_shape,
    resolution,
    grid=None,
    measure,
    direction_sign=1.0,
):
    """Return a unit sampled-flux basis and its normal power response.

    Opposite directions retain their distinct complex Yee interpolation factors.
    Scaling the entire measured E/H basis by a real scalar preserves that phase
    relationship and hence forward/backward discrimination. Its self-overlap
    then matches the Poynting quadrature used by flux monitors and sources.
    """
    sampled = {}
    for name, values in profiles.items():
        transfer = lattice.normal_plane_wave_transfer(
            name,
            axis=axis,
            plane_position=plane_position,
            wave_number=direction * wave_number,
            grid_shape=grid_shape,
            resolution=resolution,
            grid=grid,
        )
        sampled[name] = np.asarray(values, dtype=np.complex128) * transfer
    # Compare signed self-overlaps on the same transverse quadrature. This
    # includes both tangential pairs and their complex E/H phase relationship.
    reference = _modal_power(profiles, axis, measure, direction_sign)
    measured = _normalize_profiles(
        sampled, axis=axis, measure=measure, direction_sign=direction_sign
    )
    response = measured / reference if reference else np.nan
    return sampled, response
