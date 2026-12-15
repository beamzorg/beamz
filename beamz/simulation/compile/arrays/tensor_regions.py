"""Static, exact support compression for single-device tensor updates."""

from dataclasses import dataclass
from math import prod

import jax
import numpy as np

from beamz._region_array import active_bounds
from beamz.lattice import _YeeWindow


def _cell_support(bounds, shape):
    """Return the cell slices and zero node padding used for local averaging."""
    cells, padding = [], []
    for (start, stop), size in zip(bounds, shape, strict=True):
        low, high = int(start > 0), int(stop < size)
        cells.append(slice(start - low, stop + high - 1))
        padding.append((low, high))
    return tuple(cells), tuple(padding)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TensorRegion:
    """Shared-node coefficients on their fixed active bounding box.

    Bounds are static compilation metadata; values remain dynamic JAX leaves.
    The kernel adds an immutable zero halo for exact cropped averaging.
    """

    values: jax.Array | np.ndarray
    bounds: tuple[tuple[int, int], ...]
    node_shape: tuple[int, ...]

    @property
    def size(self):
        return self.values.size

    def tree_flatten(self):
        return (self.values,), (self.bounds, self.node_shape)

    @classmethod
    def tree_unflatten(cls, metadata, leaves):
        return cls(leaves[0], *metadata)


def compact_tensor_region(values):
    """Compress only when the halo-inclusive bounding box is substantially smaller.

    Exact zeros determine support: small physical cross coefficients are retained.
    Dense media retain the existing array representation and update path.
    """
    values = np.asarray(values)
    active = np.any(values, axis=-1)
    if not np.any(active):
        return values
    bounds = active_bounds(active)
    cells, _ = _cell_support(bounds, active.shape)
    volume = prod(size + 1 for size in _YeeWindow(cells).shape)
    if volume > 0.5 * active.size:
        return values
    region = _YeeWindow.from_bounds(bounds).cells
    return TensorRegion(values[region].copy(), bounds, active.shape)
