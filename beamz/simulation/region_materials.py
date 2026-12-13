"""Region-wise Yee material preparation for partitioned three-dimensional grids."""

from collections.abc import Callable
from typing import Any

import numpy as np

from beamz._region_array import TILE_BYTES, RegionArray, broadcast_base
from beamz.const import EPS_0, MU_0
from beamz.lattice import (
    _assemble_materials,
    _sample_yee_axes,
    component_axis_offsets_3d,
)


def sample_material(grid, component, shape):
    """Match lattice.py's axis-ordered interpolation using only local input cells."""
    if grid.ndim == 0 or (isinstance(grid, np.ndarray) and not any(grid.strides)):
        return np.asarray(grid[(0,) * grid.ndim], dtype=np.float32)
    offsets = component_axis_offsets_3d(component)

    def read(region):
        # Read the bounding cells and one lower neighbor on averaged E axes.
        bounds, indices = [], []
        for axis, key, n in zip("zyx", region, grid.shape, strict=True):
            if key.start == key.stop:
                return np.empty(tuple(s.stop - s.start for s in region), np.float32)
            halo = int(component.startswith("E") and offsets[axis] == 0)
            start = min(n - 1, max(0, key.start - halo))
            bounds.append(slice(start, min(n, key.stop)))
            indices.append(np.arange(key.start - start, key.stop - start))
        local = np.asarray(grid[tuple(bounds)], dtype=np.float32)
        return _sample_yee_axes(local, component, indices, np)

    if isinstance(grid, np.ndarray) and 0 in grid.strides:
        # Translation along a repeated axis does not change Yee interpolation.
        # Compute the distinct positions once when the compact result fits a tile.
        base_shape = tuple(
            1 if stride == 0 else n
            for n, stride in zip(shape, grid.strides, strict=True)
        )
        if (
            np.prod(base_shape, dtype=np.int64) * np.dtype(np.float32).itemsize
            <= TILE_BYTES
        ):
            values = read(tuple(slice(0, n) for n in base_shape))
            return np.broadcast_to(values, shape)
    return RegionArray(tuple(shape), np.dtype(np.float32), read)


def mapped_material(shape, function, *values):
    if all(value.ndim == 0 for value in values):
        return np.asarray(function(*values), dtype=np.float32)
    if all(
        value.ndim == 0 or isinstance(value, np.ndarray) and 0 in value.strides
        for value in values
    ):
        bases = tuple(broadcast_base(np.asarray(value)) for value in values)
        physical = np.broadcast_shapes(*(base.shape for base in bases))
        if (
            np.prod(physical, dtype=np.int64) * np.dtype(np.float32).itemsize
            <= TILE_BYTES
        ):
            return np.broadcast_to(
                np.asarray(function(*bases), dtype=np.float32), shape
            )
    return RegionArray(
        tuple(shape),
        np.dtype(np.float32),
        lambda region: function(*(v if v.ndim == 0 else v[region] for v in values)),
    )


def build_region_materials(fields):
    def sample(grid: Any, component: str, _name: str) -> Any:
        return sample_material(grid, component, getattr(fields, component).shape)

    return _assemble_materials(
        fields, fields.conductivity, np.asarray(0, np.float32), sample
    )


def lossless_electric_source(epsilon, dt, eps0=EPS_0):
    """Apply the CPU Yee coefficient's two FP32 roundings to one material tile."""
    denominator = np.asarray(np.float32(eps0) * epsilon)
    return np.divide(np.float32(dt), denominator, out=denominator)


def electric_coefficients(shape, sigma, epsilon, dt):
    # Match the eager FP32 coefficient algebra, including its rounding order.
    if sigma.ndim == 0 and float(sigma) == 0:
        return np.asarray(1, np.float32), mapped_material(
            shape, lambda e: lossless_electric_source(e, dt), epsilon
        )

    def alpha(s, e):
        return s * np.float32(dt) / (np.float32(2 * EPS_0) * e)

    def source(s, e):
        return lossless_electric_source(e, dt) / (np.float32(1) + alpha(s, e))

    return _lossy_pair(shape, alpha, source, sigma, epsilon)


def magnetic_coefficients(sigma, dt):
    def alpha(s):
        return s * np.float32(dt) / np.float32(2 * MU_0)

    def source(s):
        return np.float32(dt / MU_0) / (np.float32(1) + alpha(s))

    return _lossy_pair(sigma.shape, alpha, source, sigma)


def _lossy_pair(
    shape: tuple, alpha: Callable, source: Callable, *values: Any
) -> tuple[Any, Any]:
    def decay(*args: Any) -> Any:
        loss = alpha(*args)
        return (np.float32(1) - loss) / (np.float32(1) + loss)

    return mapped_material(shape, decay, *values), mapped_material(
        shape, source, *values
    )
