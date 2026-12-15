"""Explicit one-cell stencil exchange for uniform, diagonal pure-JAX updates."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from beamz.lattice import _EDGES, CURL_TERMS

from ...compile.physics.kernels import StepUpdateKernel, phase_inputs, replace_phase
from . import exchange as distributed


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
    loss = "decay" if native_coefficients else ("sigma_m", "conductivity")[phase]
    inputs = phase_inputs(state, ctx, coeffs, phase, loss=loss)
    edges = ctx.boundary.cpml.metallic_edges

    def update(origin, targets, sources, materials, terms, memories, _metrics):
        halos = distributed.phase_halos(plan.layout, phase, sources, attach=True)
        # Pad each halo once, for both tangential derivatives.
        padding = [(0, 0) if d == axis else (1, 1) for d in range(3)]
        padded = tuple(jnp.pad(source, padding) for source in halos)
        fields, next_memories = [], []
        for component, target in enumerate(targets):
            loss, source_scale = materials[component], materials[3 + component]
            shape = target.shape
            physical = shapes[component]
            coords = list(jnp.indices(shape, sparse=True))
            coords[axis] += origin
            valid, constrained = jnp.asarray(True), jnp.asarray(False)
            for d, coordinate in enumerate(coords):
                valid = valid & (coordinate < physical[d])
                if (phase == 0) == (d == 2 - component):
                    if _EDGES[d][0] in edges:
                        constrained = constrained | (coordinate == 0)
                    if _EDGES[d][1] in edges:
                        constrained = constrained | (coordinate == physical[d] - 1)
            curl = jnp.zeros_like(target)
            for which, (source_id, d) in enumerate(CURL_TERMS[component]):
                source = padded[source_id]
                center = jax.lax.dynamic_slice(source, (1, 1, 1), shape)
                neighbor = [1, 1, 1]
                neighbor[d] = 2 if phase == 0 else 0
                adjacent = jax.lax.dynamic_slice(source, neighbor, shape)
                derivative = (
                    adjacent - center if phase == 0 else center - adjacent
                ) / ctx.resolution
                coordinate = coords[d]
                source_stop = shapes[3 + source_id][d]
                if phase == 0:
                    allowed = coordinate + 1 < source_stop
                else:
                    low, high = _EDGES[d]
                    allowed = (coordinate >= int(low not in edges)) & (
                        coordinate < source_stop + int(high in edges)
                    )
                derivative = jnp.where(allowed, derivative, 0)
                if not terms:
                    curl = curl + (1, -1)[which] * derivative
                    continue
                i = 2 * component + which
                term, original = terms[i], memories[i]
                memory = distributed.unpack_psi(original)
                indices, owned = distributed._slab_indices(
                    term.slab, physical[d], origin if d == axis else 0, shape[d]
                )
                selected = jnp.take(derivative, indices, axis=d, mode="clip")
                updated = term.b * memory + term.a * selected
                next_memory = distributed.mask_axis(updated, owned, d).astype(
                    memory.dtype
                )
                correction = selected * (term.inv_kappa - 1) + next_memory
                # Positive out-of-range indices are dropped; negative indices must
                # never wrap around and modify the opposite physical boundary.
                indices = jnp.where(owned, indices, shape[d])
                index = (slice(None),) * d + (indices,)
                derivative = derivative.at[index].add(correction, mode="drop")
                curl = curl + term.sign * derivative
                next_memories.append(
                    distributed.pack_psi(original, next_memory, term, axis)
                )
            signed_curl = -curl if phase == 0 else curl
            next_field = (
                loss * target + source_scale * signed_curl
                if native_coefficients
                else target + source_scale * (signed_curl - loss * target)
            )
            fields.append(jnp.where(valid & ~constrained, next_field, 0))
        return (*fields, *next_memories)

    outputs = distributed.map_phase(plan, inputs, update)
    return replace_phase(state, phase, outputs[:3], outputs[3:])


def select_kernel():
    return StepUpdateKernel(
        "jax_local_cpml", partial(_phase, phase=0), partial(_phase, phase=1)
    )
