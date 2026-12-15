"""Accumulate linear DFT contributions locally; reduce at the scan boundary."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from beamz.devices.monitors.compiler import vector_dft_only
from beamz.simulation.execute.sharding.exchange import (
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
        return jnp.where(jax.lax.axis_index(MESH_AXIS) == 0, value[None, :], 0)

    convert = scan_local_map(program.sharding, distribute, assemble=assemble)
    return state._replace(
        dft_vec_re=convert(state.dft_vec_re),
        dft_vec_im=convert(state.dft_vec_im),
    )


def accumulate_dft(program, mon, carry, fields, time, dt):
    from beamz.simulation.results.observe import _accumulate_dft

    axis = program.sharding.layout.axis
    carry_specs = (P(MESH_AXIS), P(MESH_AXIS), P())
    global_shapes = tuple(field.shape for field in fields)

    @partial(
        shard_map,
        mesh=program.sharding.mesh,
        in_specs=(field_spec(axis), *carry_specs, P(), P()),
        out_specs=carry_specs,
    )
    def local(local_fields, re, im, weight, time, dt):
        re, im, weight = _accumulate_dft(
            mon,
            (re[0], im[0], weight),
            local_fields,
            time,
            dt,
            global_shapes=global_shapes,
            local_axis=axis,
            shard_index=jax.lax.axis_index(MESH_AXIS),
        )
        return re[None, :], im[None, :], weight

    real, imag, weights = carry
    return local(fields, real, imag, weights, time, dt)
