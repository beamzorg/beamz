"""Lossless constant-block storage for native electric coefficients.

Blocks contain 32 consecutive samples on each component's own Yee support.
Negative headers name one constant; nonnegative headers point at 32 literal
values. Classification is bit-exact, so mixed interfaces and anisotropy are
never approximated. The three components share a coefficient pool.
"""

from typing import Any, Sequence

import jax.numpy as jnp
import numpy as np

from beamz._plane_array import physical_crop, plane_dictionary
from beamz._region_array import (
    TILE_BYTES,
    RegionArray,
    broadcast_base,
    flat_tiles,
    tiles,
)

BLOCK_SIZE = 32


def _with_electric(coeffs: Any, decays: Sequence, sources: Sequence) -> Any:
    return coeffs._replace(
        **{
            f"e_{kind}_{axis}": value
            for kind, values in (("decay", decays), ("source", sources))
            for axis, value in zip("xyz", values, strict=True)
        }
    )


def _pack_epsilon(epsilon: tuple, dt: float, coefficient_table: Any, max_bytes: int):
    """Lower the single shared permittivity pool once, even for multiple supports."""
    from beamz.const import EPS_0

    packed = pack_material_blocks(epsilon, max_bytes=max_bytes, host=True)
    if packed is None:
        return None
    pools, headers = packed
    table = coefficient_table(
        np.ascontiguousarray(pools[0], dtype=np.float32),
        np.float32(dt),
        np.float32(EPS_0),
    )
    return table, headers


def _pool_indices(codes: Any, size: int):
    """Expand headers or unpack little-endian IDs in the original flat cell order."""
    if codes.ndim == 1:
        return jnp.asarray(codes).view(jnp.uint8)[:size]
    linear = jnp.arange(size, dtype=jnp.int32)
    header = codes.reshape(-1)[linear // BLOCK_SIZE]
    return jnp.where(header < 0, ~header, header + linear % BLOCK_SIZE)


def differentiable_coefficients(coeffs, state):
    """Expand native lossless encodings before the existing material adjoint.

    Keep this gather outside the native custom VJP: JAX then accumulates shared
    pool gradients correctly. Ordinary trainable Yee arrays pass through.
    """
    changes = {}
    for c in "xyz":
        codes = getattr(coeffs, "e_source_" + c)
        if codes.dtype != jnp.int32 or codes.ndim not in (1, 2):
            continue
        field = getattr(state, "e" + c)
        index = _pool_indices(codes, field.size)
        pool = getattr(coeffs, "e_decay_" + c)
        changes["e_source_" + c] = pool[index].reshape(field.shape)
        changes["e_decay_" + c] = jnp.float32(1)
    return coeffs._replace(**changes) if changes else coeffs


def unpack_material_blocks(pool, headers, shape):
    """Restore exact coefficients at setup if layout tuning selects a rotation."""
    values = np.asarray(pool)
    headers = np.asarray(headers).ravel()
    result = np.empty(headers.size * BLOCK_SIZE, np.float32)
    lanes = np.arange(BLOCK_SIZE, dtype=np.int32)
    for start in range(0, headers.size, 1 << 15):
        h = headers[start : start + (1 << 15), None]
        addresses = np.where(h < 0, ~h, h + lanes)
        result[start * BLOCK_SIZE : (start + h.size) * BLOCK_SIZE] = values[
            addresses
        ].ravel()
    return result[: np.prod(shape)].reshape(shape)


def _layer_runs(array):
    """Flatten repeated trailing axes into bit-exact homogeneous material runs."""
    if not isinstance(array, np.ndarray) or array.strides[-1] != 0:
        return None
    axis = array.ndim
    while axis and array.strides[axis - 1] == 0:
        axis -= 1
    length = int(np.prod(array.shape[axis:], dtype=np.int64))
    # Every run must contain a complete constant block even when unaligned.
    if length < 2 * BLOCK_SIZE or array.size // length * 4 > TILE_BYTES:
        return None
    prefix = array[(slice(None),) * axis + (0,) * (array.ndim - axis)]
    bits = np.asarray(prefix, np.float32).reshape(-1).view(np.uint32)
    starts = np.r_[0, np.flatnonzero(bits[1:] != bits[:-1]) + 1]
    return starts * length, bits[starts]


def _layer_pages(run, size):
    """Represent complete runs by one page and each unaligned transition by one literal."""
    starts, bits = run
    first, offset = np.divmod(starts, BLOCK_SIZE)
    pages = (size + BLOCK_SIZE - 1) // BLOCK_SIZE
    lengths = np.diff(first, append=pages) - (offset != 0)
    for begin in range(0, len(bits), 32768):
        span = slice(begin, begin + 32768)
        mixed = np.flatnonzero(offset[span])
        rows = np.arange(bits[span].size) + np.cumsum(offset[span] != 0)
        data = np.empty((len(rows) + len(mixed), BLOCK_SIZE), np.uint32)
        repeats = np.ones(len(data), np.int64)
        repeats[rows] = lengths[span]
        data[rows] = bits[span, None]
        changes = mixed + begin
        data[rows[mixed] - 1] = np.where(
            np.arange(BLOCK_SIZE) < offset[changes, None],
            bits[changes - 1, None],
            bits[changes, None],
        )
        yield None, data, repeats


def _material_planes(array):
    """Reuse page templates when flattening strided layers would require copies."""
    mapped = plane_dictionary(array)
    if (
        mapped is not None
        or not isinstance(array, np.ndarray)
        or array.flags.c_contiguous
    ):
        return mapped
    nz, ny, nx = array.shape
    if array.dtype != np.float32 or 0 in array.strides or nz < 2:
        return None
    # Bound the contiguous plane cache as well as comparison scratch. Compare
    # bits so even a change between signed zeros starts a new plane.
    limit = min(nz // 2, TILE_BYTES // (ny * nx * array.itemsize))
    if not limit:
        return None
    bits = array.view(np.uint32)
    changed = np.zeros(nz - 1, dtype=bool)
    for tile in tiles(bits[1:].shape, np.bool_):
        changed[tile[0]] |= np.any(bits[1:][tile] != bits[:-1][tile], axis=(1, 2))
        if np.count_nonzero(changed) >= limit:
            return None
    return array, np.maximum.accumulate(np.arange(nz) * np.r_[True, changed])


def _material_rows(array, dictionary, cache):
    """Replay only compact uniform tiles and distinct physical planes."""
    if dictionary is not None:
        bank, ids = dictionary
        for index in ids:
            if index not in cache:
                cache[index] = np.ascontiguousarray(bank[index]).ravel().view(np.uint32)
            yield index, cache[index]
        return
    for number, region in enumerate(flat_tiles(array.shape, array.dtype)):
        if number in cache:
            yield None, cache[number]
            continue
        raw = np.asarray(physical_crop(array[region]))
        base = np.asarray(broadcast_base(raw), np.float32).view(np.uint32)
        word = base.flat[0]
        if base.flat[-1] == word and np.all(base == word):
            cache[number] = np.broadcast_to(word, (raw.size,))
            yield None, cache[number]
        else:
            yield None, np.asarray(raw, np.float32).ravel().view(np.uint32)


def _block_pages(array, dictionary, run, cache):
    """Join partial blocks across tile boundaries without pooling their literals twice."""
    if run is not None:
        yield from _layer_pages(run, array.size)
        return
    carry = np.empty(0, np.uint32)
    for plane, row in _material_rows(array, dictionary, cache):
        start = 0
        if carry.size:
            start = min(BLOCK_SIZE - carry.size, row.size)
            carry = np.concatenate((carry, row[:start]))
            if carry.size < BLOCK_SIZE:
                continue
            yield None, carry[None, :], None
        count, tail = divmod(row.size - start, BLOCK_SIZE)
        if count:
            key = None if plane is None else (plane, start)
            pages = row[start : row.size - tail].reshape(count, BLOCK_SIZE)
            if not row.strides[0]:
                yield key, pages[:1], count
            else:
                yield key, pages, None
        carry = row[row.size - tail :].copy()
    if carry.size:
        last = np.pad(carry, (0, BLOCK_SIZE - carry.size), mode="edge")
        yield None, last[None, :], None


def pack_material_blocks(
    values: Sequence[Any], *, max_bytes: float, host: bool = False
) -> tuple[tuple[Any, ...], tuple[Any, ...]] | None:
    """Return one shared pool reference and header array per input component.

    Rank-two int32 headers distinguish this encoding from the existing rank-one
    byte IDs. Native sessions upload directly from immutable host storage.
    """
    asarray = np.asarray if host else jnp.asarray
    arrays = [
        value if isinstance(value, RegionArray) else np.asarray(value)
        for value in values
    ]
    if not arrays or any(array.ndim != 3 or not array.size for array in arrays):
        return None
    counts = [(array.size + BLOCK_SIZE - 1) // BLOCK_SIZE for array in arrays]
    limit = min(max_bytes / 4 - sum(counts), np.iinfo(np.int32).max - 1)
    if limit < 0:
        return None
    sources = [
        (array, _material_planes(array), _layer_runs(array), {}) for array in arrays
    ]
    constants = np.empty(0, np.uint32)
    words = 0
    for source in sources:
        seen = set()
        for key, pages, _ in _block_pages(*source):
            if key in seen:
                continue
            if key is not None:
                seen.add(key)
            if not np.isfinite(pages.view(np.float32)).all():
                return None
            uniform = np.all(pages == pages[:, :1], axis=1)
            constants = np.union1d(constants, np.unique(pages[uniform, 0]))
            words += BLOCK_SIZE * np.count_nonzero(~uniform)
            if words + constants.size > limit:
                return None
    if host and words == 0 and constants.size == 1:
        # The pool contains a single bit pattern. Reuse an immutable prefix
        # of its constant header stream on each staggered Yee support.
        codes = np.full((1, max(counts)), -1, np.int32)
        codes.setflags(write=False)
        constants.setflags(write=False)
        return (constants.view(np.float32),) * len(arrays), tuple(
            codes[:, :count] for count in counts
        )
    pool = np.empty(words + constants.size, np.uint32)
    pool[: constants.size] = constants
    offset = constants.size
    headers = []
    for source, count in zip(sources, counts, strict=True):
        header = np.empty(count, np.int32)
        position = 0
        templates = {}
        for key, pages, repeat in _block_pages(*source):
            if key not in templates:
                mixed = np.any(pages != pages[:, :1], axis=1)
                literals = pages[mixed].ravel()
                values32 = ~np.searchsorted(constants, pages[:, 0]).astype(np.int32)
                values32[mixed] = offset + np.arange(0, literals.size, BLOCK_SIZE)
                pool[offset : offset + literals.size] = literals
                offset += literals.size
                if key is not None:
                    templates[key] = values32
            else:
                values32 = templates[key]
            size = len(values32) if repeat is None else int(np.sum(repeat))
            if isinstance(repeat, np.ndarray) and len(values32) > 1:
                if size * values32.itemsize > TILE_BYTES:
                    for value, length in zip(values32, repeat, strict=True):
                        header[position : position + length] = value
                        position += length
                    continue
                values32 = np.repeat(values32, repeat)
            header[position : position + size] = values32
            position += size
        header.setflags(write=False)
        headers.append(asarray(header[None, :]))
    pool.setflags(write=False)
    return (asarray(pool.view(np.float32)),) * len(arrays), tuple(headers)
