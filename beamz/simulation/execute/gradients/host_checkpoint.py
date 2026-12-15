"""Memory-bounded reverse mode for a fixed simulation and material map."""

from dataclasses import replace
from functools import cache
from math import isqrt

import jax
import jax.numpy as jnp
from jax.core import Tracer

from ..scan import _bounded_steps
from ..schedule import _segments
from .autodiff import _step_index, build_differentiable_scan


def _positive_count(value, name):
    return _step_index(value, 1, f"{name} must be a positive integer")


def _fixed_clock(state):
    return state._replace(t=jax.lax.stop_gradient(state.t))


def _nested_scan(program, steps, levels):
    """Build the repeated block and a separate, unpadded tail exactly once."""
    if levels == 0 or steps <= 1:
        segment = replace(program, config=replace(program.config, num_steps=steps))
        return build_differentiable_scan(segment)
    target = max(2, round(steps ** (1 / (levels + 2))))
    block_steps = (steps + target - 1) // target
    blocks = {
        length: jax.checkpoint(_nested_scan(program, length, levels - 1))
        for length in (block_steps, steps % block_steps)
        if length
    }

    def run(state, coefficients):
        def advance(carry, count, _offset):
            return blocks[count](_fixed_clock(carry), coefficients)

        return _bounded_steps(state, steps, block_steps, advance)

    return run


def build_host_value_and_grad(
    solver, material_map, objective, segment_steps, segments_per_group, has_aux
):
    """Build a host-driven value-and-gradient function for material parameters."""
    segment_steps = _positive_count(segment_steps, "segment_steps")
    steps = solver.program.config.num_steps
    per_group = (
        max(1, isqrt((steps + segment_steps - 1) // segment_steps))
        if segments_per_group is None
        else _positive_count(segments_per_group, "segments_per_group")
    )

    @cache
    def segment(length):
        scan = _nested_scan(solver.program, length, 2)

        def advance(state, parameters):
            coefficients = solver.coefficients(material_map(parameters))
            return scan(_fixed_clock(state), coefficients)

        def transpose(state, parameters, seed):
            return jax.vjp(advance, state, parameters)[1](seed)

        return jax.jit(advance), jax.jit(transpose)

    @cache
    def group(length):
        return tuple(map(segment, _segments(length, segment_steps)))

    groups = tuple(map(group, _segments(steps, per_group * segment_steps)))
    terminal = jax.jit(jax.value_and_grad(objective, has_aux=has_aux, allow_int=True))

    def value_and_grad(parameters, *, initial_state=None):
        if any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(parameters)):
            raise TypeError("Host checkpointing must run outside JAX transformations.")
        state = solver.initial_state
        sharding = state.ex.sharding
        if initial_state is not None:
            state = jax.device_put(initial_state, sharding)

        def replay(state, group, checkpoints=None):
            for advance, _ in group:
                state = advance(state, parameters)
                if checkpoints is not None:
                    checkpoints.append(jax.device_get(state))
            return state

        outer = []
        for group in groups:
            outer.append(jax.device_get(state))
            state = replay(state, group)

        value, seed = terminal(state)
        del state
        gradient = jax.tree.map(jnp.zeros_like, parameters)
        for group in reversed(groups):
            inner = [outer.pop()]
            replay(jax.device_put(inner[0], sharding), group[:-1], inner)
            for _, transpose in reversed(group):
                start = jax.device_put(inner.pop(), sharding)
                seed, contribution = transpose(start, parameters, seed)
                gradient = jax.tree.map(jnp.add, gradient, contribution)
                jax.block_until_ready(gradient)
                del start
        return value, gradient

    return value_and_grad
