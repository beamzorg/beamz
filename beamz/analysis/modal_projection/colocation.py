"""Field colocation helpers for modal projection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from beamz import lattice
from beamz.devices.modes.spatial.fields import _normalize_profiles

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
    on_plane=False,
) -> np.ndarray:
    src0, src1 = (
        (target0, target1)
        if on_plane
        else geometry._monitor_component_plane_coords_3d(sim, monitor, component, axis)
    )
    n_src = src0.size * src1.size
    data = np.asarray(values, dtype=np.complex128)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2:
        raise ValueError(
            f"Expected DFT matrix with shape (nfreq, npoints) for component '{component}', got {data.shape}."
        )
    if data.shape[1] != n_src:
        raise ValueError(
            f"Component '{component}' has {data.shape[1]} samples but expected {n_src} from monitor geometry."
        )
    if on_plane or (np.array_equal(src0, target0) and np.array_equal(src1, target1)):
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
    *,
    on_plane=False,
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
            sim,
            monitor,
            name,
            value,
            axis=str(axis),
            target0=target0,
            target1=target1,
            on_plane=on_plane,
        )
        colocated[name] = interp[0] if np.ndim(value) == 1 else interp
    return colocated


def _discrete_mode_samples(sim, mode, components, targets, metric_grid, **plane):
    """Sample both directions on the same staggered supports, one mode at a time."""
    axis = plane["axis"]
    coordinates = {
        name: geometry._indexed_coordinates(sim, name, index, axis, metric_grid)
        for name in components
        if (index := mode.component_indices.get(name)) is not None
    }
    for direction, profiles in ((-1, mode.backward_profiles), (1, mode.profiles)):
        samples = {}
        for name, (first, second) in coordinates.items():
            if name not in profiles:
                continue
            arr = np.asarray(profiles[name], dtype=np.complex128)
            if arr.ndim == 1:
                arr = arr[:, None]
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
        if mode.diagnostics.get("full_tensor_operator", False):
            # Launch and DFT both use exp(+i omega t), so the measured phasor
            # is the conjugate of the launch phasor.
            for values in samples.values():
                np.conjugate(values, out=values)
        _normalize_profiles(
            samples, axis, plane["measure"], plane["direction_sign"], max_scale=1e6
        )
        yield _sample_modal_basis_normal_3d(
            samples,
            direction=direction,
            wave_number=mode.k_num_axis,
            _owned=True,
            **plane,
        )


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
    _owned=False,
):
    """Measure a directional mode, then normalize to one discrete flux watt.

    Opposite directions retain their distinct complex Yee interpolation factors.
    Scaling the entire measured E/H basis by a real scalar preserves that phase
    relationship and hence forward/backward discrimination. Its self-overlap
    then matches the Poynting quadrature used by flux monitors and sources.
    """
    # Components with the same normal Yee offset sample identical neighbors.
    transfers = {}
    sampled = profiles if _owned else {}
    for name, values in profiles.items():
        offset = lattice.component_axis_offsets_3d(name)[axis]
        if offset not in transfers:
            transfers[offset] = lattice.normal_plane_wave_transfer(
                name,
                axis=axis,
                plane_position=plane_position,
                wave_number=direction * wave_number,
                grid_shape=grid_shape,
                resolution=resolution,
                grid=grid,
            )
        sampled[name] = np.asarray(values, dtype=np.complex128) * transfers[offset]
    _normalize_profiles(
        sampled, axis=axis, measure=measure, direction_sign=direction_sign
    )
    return sampled
