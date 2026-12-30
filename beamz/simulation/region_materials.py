"""Region-wise Yee material preparation for partitioned three-dimensional grids."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import prod
from typing import Any

import numpy as np

from beamz import lattice
from beamz._plane_array import plane_dictionary
from beamz._region_array import TILE_BYTES, RegionArray, broadcast_base, tiles
from beamz.const import EPS_0, MU_0

_DTYPE = np.dtype(np.float32)


def _fits_tile(shape):
    return prod(shape) * _DTYPE.itemsize <= TILE_BYTES


@dataclass(frozen=True, eq=False)
class _LayeredMaterial(RegionArray):
    """Reuse identical XY planes when materializing a complete volume."""

    changes: Callable[[dict], np.ndarray]

    def mapped_planes(self, cache):
        from beamz._plane_array import mapped_planes

        changes = self.changes(cache)
        starts = np.flatnonzero(changes)
        if len(starts) * 2 > self.shape[0]:
            return None
        bank = np.empty((len(starts), *self.shape[1:]), dtype=self.dtype)
        # Interpolation can produce the same electric plane even at
        # distinct material boundaries. Compare only a bounded set.
        used = 0
        lookup = []
        bits = bank.view(np.uint32)
        for z in starts:
            for tile in tiles(self.shape[1:], self.dtype):
                bank[(used, *tile)] = self[(z, *tile)]
            for prior in range(used) if used < 8 else (used - 1,):
                if np.array_equal(bits[prior], bits[used]):
                    lookup.append(prior)
                    break
            else:
                lookup.append(used)
                used += 1
        bank = bank[:used]
        ids = np.asarray(lookup, np.int32)[np.cumsum(changes, dtype=np.int32) - 1]
        try:
            return mapped_planes(bank, ids[None, :])[0]
        except (ImportError, AttributeError):
            return None


def _layer_changes(grid, planes, average_z, cache):
    # Both coefficients of all three components share the input grids.
    # Limit reuse to a single packet so the next capture sees any edits.
    key = id(grid)
    if key not in cache:
        dictionary = plane_dictionary(grid)
        if dictionary is not None:
            ids = dictionary[1]
            cache[key] = ids[1:] != ids[:-1]
        else:
            raw = grid.view(np.uint32)
            cache[key] = [
                not np.array_equal(raw[z], raw[z - 1]) for z in range(1, len(grid))
            ]
    changes = np.zeros(planes, dtype=bool)
    changes[0] = True
    changes[1 : len(grid)] = cache[key]
    if average_z:
        # The lower sample crosses the same interface one plane later.
        changes[2:] |= changes[1:-1]
    return changes


def _layer_reader(grid, read, average_z):
    """Sample laterally uniform layers on one column with the same Yee averages."""
    dictionary = plane_dictionary(grid)
    if dictionary is None:
        return read
    bank, ids = dictionary

    # Only immutable mapped planes qualify, with at most 128 logical layers.
    @cache
    def uniform(index):
        bits = bank[index].view(np.uint32)
        return np.all(bits == bits[0, 0])

    def sample(region):
        z = region[0]
        # Include the lower Yee neighbor and clamp the high edge to the last cell.
        start = min(len(ids) - 1, max(0, z.start - int(average_z)))
        if all(uniform(i) for i in ids[start : z.stop]):
            column = read((z, slice(0, 1), slice(0, 1)))
            return np.broadcast_to(column, lattice._YeeWindow(region).shape)
        return read(region)

    return sample


def sample_material(grid, component, shape):
    """Match lattice.py's axis-ordered interpolation using only local input cells."""
    if grid.ndim == 0 or (isinstance(grid, np.ndarray) and not any(grid.strides)):
        return np.asarray(grid[(0,) * grid.ndim], dtype=np.float32)
    offsets = lattice.component_axis_offsets_3d(component)

    def read(region):
        # Read the bounding cells and one lower neighbor on averaged E axes.
        bounds, padding, averaged = [], [], []
        for axis, key, n in zip("zyx", region, grid.shape, strict=True):
            if key.start == key.stop:
                return np.empty(lattice._YeeWindow(region).shape, np.float32)
            halo = int(component.startswith("E") and offsets[axis] == 0)
            start = min(n - 1, max(0, key.start - halo))
            stop = min(n, key.stop)
            bounds.append(slice(start, stop))
            # Include exactly one additional sample along each averaged
            # axis. A tile entirely above the grid repeats its last cell.
            left = max(0, halo - key.start)
            right = key.stop - key.start + halo - left - (stop - start)
            padding.append((left, right))
            if halo:
                averaged.append(len(bounds) - 1)
        local = np.asarray(grid[tuple(bounds)], dtype=np.float32)
        if any(left or right for left, right in padding):
            local = np.pad(local, padding, mode="edge")
        elif not averaged:
            # Even an unpadded magnetic sample must not alias the input raster.
            return local.copy()
        # Adjacent views replace full-volume index gathers. Keep the same
        # axis and FP32 operation order as lattice._sample_yee_axes.
        for axis in averaged:
            prefix = (slice(None),) * axis
            local = (
                local[prefix + (slice(None, -1),)] + local[prefix + (slice(1, None),)]
            )
            local *= np.float32(0.5)
        return local

    if isinstance(grid, np.ndarray) and 0 in grid.strides:
        # Translation along a repeated axis does not change Yee interpolation.
        # Compute the distinct positions once when the compact result fits a tile.
        base_shape = tuple(
            1 if stride == 0 else n
            for n, stride in zip(shape, grid.strides, strict=True)
        )
        if _fits_tile(base_shape):
            values = read(tuple(slice(0, n) for n in base_shape))
            return np.broadcast_to(values, shape)
    if (
        isinstance(grid, np.ndarray)
        and grid.dtype == _DTYPE
        and (grid.flags.c_contiguous or plane_dictionary(grid) is not None)
        and not grid.flags.writeable
        and grid.ndim == 3
        and 4 <= len(grid) <= 128
        and grid.nbytes >= TILE_BYTES
        and grid[0].size <= TILE_BYTES  # Limit the boolean comparison mask.
        and shape[0] in (len(grid), len(grid) + 1)
    ):
        average_z = component.startswith("E") and offsets["z"] == 0
        return _LayeredMaterial(
            shape,
            _DTYPE,
            _layer_reader(grid, read, average_z),
            lambda cache: _layer_changes(grid, shape[0], average_z, cache),
        )
    return RegionArray(shape, _DTYPE, read)


def _broadcast_bases(values):
    if all(
        value.ndim == 0 or isinstance(value, np.ndarray) and 0 in value.strides
        for value in values
    ):
        return tuple(broadcast_base(np.asarray(value)) for value in values)
    return None


def mapped_material(shape, function, *values):
    if all(value.ndim == 0 for value in values):
        return np.asarray(function(*values), dtype=np.float32)
    bases = _broadcast_bases(values)
    if bases is not None:
        physical = np.broadcast_shapes(*(base.shape for base in bases))
        if _fits_tile(physical):
            return np.broadcast_to(np.asarray(function(*bases), np.float32), shape)

    def read(region):
        local = [value[region] if value.ndim else value for value in values]
        # Keep broadcast columns compact through the pointwise coefficient math.
        columns = _broadcast_bases(local)
        if columns is not None:
            return np.broadcast_to(function(*columns), lattice._YeeWindow(region).shape)
        return function(*local)

    layers = [value for value in values if value.ndim]
    if layers and all(
        isinstance(v, _LayeredMaterial) and v.shape == shape for v in layers
    ):

        def changes(cache):
            return np.logical_or.reduce([v.changes(cache) for v in layers])

        return _LayeredMaterial(shape, _DTYPE, read, changes)
    return RegionArray(shape, _DTYPE, read)


def build_region_materials(fields):
    return lattice._assemble_materials(fields, {}, regional=sample_material)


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
