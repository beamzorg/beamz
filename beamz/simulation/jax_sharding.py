"""Explicit one-cell stencil exchange for uniform, diagonal pure-JAX updates."""

from __future__ import annotations

from functools import partial
from typing import cast

import jax
import jax.numpy as jnp

from beamz.lattice import CURL_TERMS
from beamz.simulation import distributed
from beamz.simulation.kernels import StepUpdateKernel, phase_inputs, replace_phase

_EDGES = (("front", "back"), ("bottom", "top"), ("left", "right"))


def supported(program, *, differentiable=False):
    return (
        program.config.backend == "jax"
        and program.config.is_3d
        and program.sharding.layout.enabled
        and program.config.metric_kind == "isotropic_uniform"
        and (program.boundary.cpml.enabled or differentiable)
        and not program.coefficients.e_inverse_offdiagonal.size
    )


def _phase(state, ctx, coeffs, *, phase):
    plan = ctx.sharding_plan
    axis = plan.layout.axis
    shapes = distributed.phase_shapes(plan.layout, phase)
    native_coefficients = ctx.config.backend != "jax"
    loss = (
        "decay"
        if native_coefficients
        else ("sigma_m" if phase == 0 else "conductivity")
    )
    inputs = phase_inputs(state, ctx, coeffs, phase, loss=loss)
    edges = ctx.boundary.cpml.metallic_edges

    def update(origin, targets, sources, materials, terms, memories, _metrics):
        halos = distributed.phase_halos(plan.layout, phase, sources, attach=True)
        fields, next_memories = [], []
        for component, target in enumerate(targets):
            shape = target.shape
            physical = shapes[component]
            coords = []
            valid = jnp.asarray(True)
            constrained = jnp.asarray(False)
            for d in range(3):
                broadcast = [1, 1, 1]
                broadcast[d] = shape[d]
                coordinate = jnp.arange(shape[d]).reshape(broadcast) + (
                    origin if d == axis else 0
                )
                coords.append(coordinate)
                valid = valid & (coordinate < physical[d])
                if (phase == 0) == (d == 2 - component):
                    if _EDGES[d][0] in edges:
                        constrained = constrained | (coordinate == 0)
                    if _EDGES[d][1] in edges:
                        constrained = constrained | (coordinate == physical[d] - 1)
            curl = jnp.zeros_like(target)
            for which, (source_component, derivative_axis) in enumerate(
                CURL_TERMS[component]
            ):
                source = halos[source_component]
                # One-cell zero pads make both stagger directions static slices.
                padding = [(0, 0) if d == axis else (1, 1) for d in range(3)]
                padded = jnp.pad(source, padding)
                starts = [1, 1, 1]
                neighbor = starts.copy()
                neighbor[derivative_axis] += 1 if phase == 0 else -1

                def sample(indices, padded=padded, shape=shape):
                    return padded[
                        tuple(
                            slice(start, start + n)
                            for start, n in zip(indices, shape, strict=True)
                        )
                    ]

                center, adjacent = sample(starts), sample(neighbor)
                derivative = (
                    adjacent - center if phase == 0 else center - adjacent
                ) / ctx.resolution
                coordinate = coords[derivative_axis]
                source_stop = shapes[3 + source_component][derivative_axis]
                if phase == 0:
                    derivative = cast(
                        jax.Array,
                        jnp.where(coordinate + 1 < source_stop, derivative, 0),
                    )
                else:
                    allowed = (coordinate > 0) & (coordinate < source_stop)
                    if _EDGES[derivative_axis][0] in edges:
                        allowed = allowed | (coordinate == 0)
                    if _EDGES[derivative_axis][1] in edges:
                        allowed = allowed | (coordinate == source_stop)
                    derivative = cast(jax.Array, jnp.where(allowed, derivative, 0))
                term_index = 2 * component + which
                if not terms:
                    curl = curl + (1 if which == 0 else -1) * derivative
                    continue
                term = terms[term_index]
                original = memories[term_index]
                memory = distributed.unpack_psi(original)
                packed = jnp.arange(term.slab.low + term.slab.high)
                global_positions = cast(
                    jax.Array,
                    jnp.where(
                        packed < term.slab.low,
                        packed,
                        physical[term.axis] - term.slab.high + packed - term.slab.low,
                    ),
                )
                indices = global_positions - (origin if term.axis == axis else 0)
                owned = (indices >= 0) & (indices < shape[term.axis])
                reshape = [1, 1, 1]
                reshape[term.axis] = len(packed)
                selected = jnp.take(derivative, indices, axis=term.axis, mode="clip")
                next_memory = cast(
                    jax.Array,
                    jnp.where(
                        owned.reshape(reshape), term.b * memory + term.a * selected, 0
                    ),
                ).astype(memory.dtype)
                correction = selected * (term.inv_kappa - 1) + next_memory
                # Positive out-of-range indices are dropped; negative indices must
                # never wrap around and modify the opposite physical boundary.
                indices = cast(jax.Array, jnp.where(owned, indices, shape[term.axis]))
                index: list[slice | jax.Array] = [slice(None)] * 3
                index[term.axis] = indices
                derivative = derivative.at[tuple(index)].add(correction, mode="drop")
                curl = curl + term.sign * derivative
                next_memories.append(
                    distributed.pack_psi(original, next_memory, term, axis)
                )
            signed_curl = -curl if phase == 0 else curl
            next_field = (
                materials[component] * target + materials[3 + component] * signed_curl
                if native_coefficients
                else target
                + materials[3 + component]
                * (signed_curl - materials[component] * target)
            )
            fields.append(jnp.where(valid & ~constrained, next_field, 0))
        return (*fields, *next_memories)

    outputs = distributed.map_phase(plan, inputs, update)
    return replace_phase(state, phase, outputs[:3], outputs[3:])


def select_kernel():
    return StepUpdateKernel(
        "jax_local_cpml", partial(_phase, phase=0), partial(_phase, phase=1)
    )
