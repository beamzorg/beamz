"""Exact, differentiable constant-block material storage for JAX propagation."""

from dataclasses import dataclass, replace
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from beamz._region_array import _material_tiles
from beamz._region_array import flat_tiles as flat_tiles

BLOCK_SIZE = 32


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class MaterialBlocks:
    """A value pool and fixed block map on one logical Yee support.

    Uint8 headers are per-sample IDs into a 256-entry pool. Otherwise negative
    int32 headers reference one constant via ``~header`` and other headers
    address 32 literal values. Values are differentiable; integer topology is
    fixed. Recompile or supply dense arrays to untie shared coefficients.
    """

    values: jax.Array | np.ndarray
    headers: jax.Array | np.ndarray
    shape: tuple[int, ...]

    @property
    def size(self):
        return prod(self.shape)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def nbytes(self):
        return self.values.nbytes + self.headers.nbytes

    def tree_flatten(self):
        return (self.values, self.headers), self.shape

    @classmethod
    def tree_unflatten(cls, shape, leaves):
        values, headers = leaves
        return cls(values, headers, shape)

    def dense(self):
        """Gather at use sites so XLA can fuse reads into the field update."""
        index = jnp.asarray(self.headers)
        if index.dtype != np.uint8:
            linear = jnp.arange(self.size, dtype=jnp.int32)
            header = index[linear >> 5]
            index = jnp.where(header < 0, ~header, header + (linear & 31))
        return jnp.asarray(self.values)[index].reshape(self.shape)


def material_values(value):
    return value.dense() if isinstance(value, MaterialBlocks) else value


def reciprocal_material(value):
    if isinstance(value, MaterialBlocks):
        return replace(value, values=jnp.reciprocal(value.values))
    return jnp.reciprocal(value)


def _byte_ids(array, table, *, alignment=1):
    """Emit C-order byte IDs, padding only the final word."""
    ids = np.empty(array.size + (-array.size % alignment), dtype=np.uint8)
    ids[array.size :] = 0
    target = ids[: array.size].reshape(array.shape)
    for values, codes in np.nditer(
        [array, target],
        flags=["external_loop", "buffered"],
        op_flags=[["readonly"], ["writeonly"]],
        order="C",
        buffersize=1 << 15,
    ):
        codes[:] = np.searchsorted(table, values)
    return ids


def compact_material(value):
    """Keep exact scalars/blocks only when they save at least 25% of storage."""
    array = np.asarray(value)
    valid_dtype = array.dtype.kind == "f" and array.itemsize in (4, 8)
    if array.ndim != 3 or not array.size or not valid_dtype:
        return value
    # A byte map uses one gather instead of two dependent gathers. Padding the
    # table to 256 entries proves every uint8 index is in bounds to XLA.
    bits = array.view(np.uint32 if array.dtype.itemsize == 4 else np.uint64)
    table = None
    for block in _material_tiles(array):
        if not np.isfinite(block).all():
            return value
        if table is None:
            table = np.unique(block.view(bits.dtype))
        elif table.size <= 256:
            table = np.union1d(table, np.unique(block.view(bits.dtype)))
    if table is None:
        return value
    if table.size == 1:
        return table.view(array.dtype)[0]
    budget = 0.75 * array.nbytes
    if table.size <= 256 and bits.size + 256 * array.itemsize <= budget:
        codes = _byte_ids(bits, table)
        pool = np.pad(table, (0, 256 - table.size), mode="edge").view(array.dtype)
        return MaterialBlocks(pool, codes, array.shape)
    del table
    if array.size >= np.iinfo(np.int32).max:
        return value
    if padding := -bits.size % BLOCK_SIZE:
        bits = np.pad(bits.ravel(), (0, padding), mode="edge")
    pages = bits.reshape(-1, BLOCK_SIZE)
    constant = pages.min(axis=1) == pages.max(axis=1)
    constants = np.unique(pages[constant, 0])
    pool_size = constants.size + BLOCK_SIZE * np.count_nonzero(~constant)
    packed_bytes = pool_size * array.itemsize + constant.size * 4
    if packed_bytes > budget or pool_size >= np.iinfo(np.int32).max:
        return value
    pool = np.concatenate((constants, pages[~constant].ravel())).view(array.dtype)
    headers = np.empty(constant.size, np.int32)
    headers[constant] = ~np.searchsorted(constants, pages[constant, 0]).astype(np.int32)
    headers[~constant] = np.arange(
        constants.size, pool_size, BLOCK_SIZE, dtype=np.int32
    )
    return MaterialBlocks(pool, headers, array.shape)
