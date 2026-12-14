"""Accumulate linear DFT contributions locally; reduce at the scan boundary."""

from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from beamz.devices.monitors.compiler import vector_dft_only
from beamz.simulation.distributed import (
    MESH_AXIS,
    field_spec,
    scan_local_map,
    shard_map,
)


def supported(program):
    return (
        program.config.is_3d
        and program.sharding.layout.enabled
        and bool(program.monitors)
        and all(map(vector_dft_only, program.monitors))
    )


def scan_local_dft(state, program, *, assemble=False):
    """Keep public one-dimensional arenas unchanged outside compiled scans.

    A continuation's prior integral is placed on rank zero exactly once. New
    contributions belong to the ranks owning their interpolation neighbors.
    Weights are replicated and count time samples, not devices.
    """

    def distribute(value):
        owned = jnp.where(jax.lax.axis_index(MESH_AXIS) == 0, value, 0)
        return cast(jax.Array, owned)[None, :]

    convert = scan_local_map(program.sharding, distribute, assemble=assemble)
    return state._replace(
        dft_vec_re=convert(state.dft_vec_re),
        dft_vec_im=convert(state.dft_vec_im),
    )


def accumulate_dft(program, mon, carry, fields, time, dt):
    from .observe import _accumulate_dft, _sample_components

    axis = program.sharding.layout.axis
    spec = field_spec(axis)
    global_shapes = tuple(field.shape for field in fields)

    @partial(
        shard_map,
        mesh=program.sharding.mesh,
        in_specs=(spec, P(MESH_AXIS), P(MESH_AXIS), P(), P(), P()),
        out_specs=(P(MESH_AXIS), P(MESH_AXIS), P()),
    )
    def local(local_fields, re, im, weight, time, dt):
        vectors = _sample_components(
            local_fields,
            mon.dft_flat_idx,
            mon.dft_weights,
            active_mask=np.asarray(mon.dft_component_mask),
            global_shapes=global_shapes,
            local_axis=axis,
            shard_index=jax.lax.axis_index(MESH_AXIS),
        )
        re, im, weight = _accumulate_dft(
            mon,
            (re[0], im[0], weight),
            None,
            time,
            dt,
            sampled_vectors=vectors,
        )
        return re[None, :], im[None, :], weight

    real, imag, weights = carry
    return local(fields, real, imag, weights, time, dt)
