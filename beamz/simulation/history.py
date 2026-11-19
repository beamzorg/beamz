"""Bounded transfers for adjoint history held in CPU RAM, without disk storage."""

from dataclasses import dataclass, field

import jax
import numpy as np


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HostHistory:
    """CPU chunks and their absolute fine-step starts, carried through the VJP."""

    chunks: tuple[tuple[jax.Array, ...], ...] = field(repr=False)
    start_steps: tuple[int, ...]

    def tree_flatten(self):
        return self.chunks, self.start_steps

    @classmethod
    def tree_unflatten(cls, starts, chunks):
        return cls(tuple(chunks), starts)

    @property
    def frames(self):
        return sum(chunk[0].shape[0] for chunk in self.chunks)

    @property
    def values(self):
        return sum(v.size for chunk in self.chunks for v in chunk)

    @property
    def nbytes(self):
        return sum(v.nbytes for chunk in self.chunks for v in chunk)


def copy_state(state):
    """Own buffers before donating them; never invalidate a reusable initial state."""
    return jax.tree_util.tree_map(
        lambda v: jax.device_put(v, v.sharding, may_alias=False), state
    )


def download_chunk(values):
    """Assemble host arrays directly from device shards, without a GPU gather."""
    cpu = jax.devices("cpu")[0]
    result = []
    for value in values:
        if not value.is_fully_addressable:
            raise ValueError("Host history requires all device shards in one process.")
        host = np.empty(value.shape, dtype=value.dtype)
        shards = value.addressable_shards
        if value.is_fully_replicated:
            shards = shards[:1]
        for shard in shards:
            host[shard.index] = np.asarray(shard.data)
        host.setflags(write=False)
        result.append(jax.device_put(host, cpu, may_alias=True))
    return tuple(result)


def upload_chunk(values, target):
    """Transfer just this chunk directly to the requested runtime partitions."""
    result = []
    for value in values:
        host = np.asarray(value)
        result.append(
            jax.make_array_from_callback(
                host.shape, target, lambda index, host=host: host[index]
            )
        )
    return tuple(result)


def zeros_from_specs(specs):
    """Allocate independent zero buffers, safe to donate even for equal shapes."""
    return tuple(
        jax.make_array_from_callback(
            spec.shape,
            spec.sharding,
            lambda _, spec=spec: np.zeros(
                spec.sharding.shard_shape(spec.shape), dtype=spec.dtype
            ),
        )
        for spec in specs
    )
