"""Explicit one-cell stencil exchange for rectilinear, diagonal pure-JAX updates."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from beamz.lattice import CURL_TERMS
from beamz.simulation import distributed
from beamz.simulation.kernels import StepUpdateKernel, phase_inputs, replace_phase

_EDGES = (("front", "back"), ("bottom", "top"), ("left", "right"))


def _periodic_faces(value, axis, last_source, high_target):
    """Return the logical last face on rank zero and first face on the target rank."""
    extent = value.shape[axis]
    last_rank, last_index = divmod(last_source, extent)
    high_rank = high_target // extent
    first = jax.lax.slice_in_dim(value, 0, 1, axis=axis)
    last = jax.lax.slice_in_dim(value, last_index, last_index + 1, axis=axis)
    return (
        jax.lax.ppermute(last, distributed.MESH_AXIS, [(last_rank, 0)]),
        jax.lax.ppermute(first, distributed.MESH_AXIS, [(0, high_rank)]),
    )


def project_sharded_periodic_axis(value, plan, logical_size, phase):
    """Project duplicate seam faces with face-sized exchanges."""
    axis = plan.layout.axis
    spec = distributed.field_spec(axis, value.ndim)

    @partial(distributed.shard_map, mesh=plan.mesh, in_specs=spec, out_specs=spec)
    def project(local):
        last = logical_size - 1
        rank = jax.lax.axis_index(distributed.MESH_AXIS)
        extent = local.shape[axis]
        high_rank, high_index = divmod(last, extent)
        high_for_low, low_for_high = _periodic_faces(local, axis, last, last)
        low = jax.lax.slice_in_dim(local, 0, 1, axis=axis)
        high = jax.lax.slice_in_dim(local, high_index, high_index + 1, axis=axis)
        low_seam = 0.5 * (low + high_for_low / phase)
        high_seam = 0.5 * (low_for_high * phase + high)
        index = [slice(None)] * local.ndim
        index[axis] = slice(0, 1)
        local = local.at[tuple(index)].set(jnp.where(rank == 0, low_seam, low))
        index[axis] = slice(high_index, high_index + 1)
        keep = jax.lax.slice_in_dim(local, high_index, high_index + 1, axis=axis)
        return local.at[tuple(index)].set(jnp.where(rank == high_rank, high_seam, keep))

    return project(value)


def supported(program, *, differentiable=False):
    return (
        program.config.backend == "jax"
        and program.config.is_3d
        and program.sharding.layout.enabled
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

    def update(origin, targets, sources, materials, terms, memories, metrics):
        halos = distributed.phase_halos(plan.layout, phase, sources, attach=True)
        # Pad each halo once, for both tangential derivatives.
        padding = [(0, 0) if d == axis else (1, 1) for d in range(3)]
        padded = tuple(jnp.pad(source, padding) for source in halos)
        fields, next_memories = [], []
        for component, target in enumerate(targets):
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
            for which, (source_component, derivative_axis) in enumerate(
                CURL_TERMS[component]
            ):
                source = padded[source_component]
                center = jax.lax.dynamic_slice(source, (1, 1, 1), shape)
                neighbor = [1, 1, 1]
                neighbor[derivative_axis] = 2 if phase == 0 else 0
                adjacent = jax.lax.dynamic_slice(source, neighbor, shape)
                coordinate = coords[derivative_axis]
                source_stop = shapes[3 + source_component][derivative_axis]
                periodic = phase == 1 and derivative_axis in ctx.boundary.periodic_axes
                if periodic:
                    boundary_phase = ctx.boundary.periodic_phases[derivative_axis]
                    raw_source = sources[source_component]
                    if derivative_axis == axis:
                        last_face, first_face = _periodic_faces(
                            raw_source, axis, source_stop - 1, source_stop
                        )
                    else:
                        last_face = jax.lax.slice_in_dim(
                            raw_source,
                            source_stop - 1,
                            source_stop,
                            axis=derivative_axis,
                        )
                        first_face = jax.lax.slice_in_dim(
                            raw_source, 0, 1, axis=derivative_axis
                        )
                    adjacent = jnp.where(
                        coordinate == 0, last_face / boundary_phase, adjacent
                    )
                    center = jnp.where(
                        coordinate == source_stop, first_face * boundary_phase, center
                    )
                derivative = adjacent - center if phase == 0 else center - adjacent
                if metrics:
                    inverse = metrics[2 - derivative_axis]
                    if inverse.ndim:
                        inverse = jnp.take(inverse, coordinate, mode="clip")
                    derivative = derivative * inverse
                else:
                    derivative = derivative / ctx.resolution
                if phase == 0:
                    allowed = coordinate + 1 < source_stop
                elif periodic:
                    allowed = coordinate <= source_stop
                else:
                    low, high = _EDGES[derivative_axis]
                    allowed = (coordinate >= int(low not in edges)) & (
                        coordinate < source_stop + int(high in edges)
                    )
                derivative = jnp.where(allowed, derivative, 0)
                term_index = 2 * component + which
                if not terms:
                    curl = curl + (1 if which == 0 else -1) * derivative
                    continue
                term = terms[term_index]
                original = memories[term_index]
                if not original.size:
                    curl = curl + term.sign * derivative
                    next_memories.append(original)
                    continue
                memory = distributed.unpack_psi(original)
                lo, hi = term.slab.low, term.slab.high
                stop = physical[term.axis]
                positions = jnp.concatenate(
                    (jnp.arange(lo), jnp.arange(stop - hi, stop))
                )
                indices = positions - (origin if term.axis == axis else 0)
                owned = (indices >= 0) & (indices < shape[term.axis])
                selected = jnp.take(derivative, indices, axis=term.axis, mode="clip")
                updated = term.b * memory + term.a * selected
                masked = distributed.mask_axis(updated, owned, term.axis)
                next_memory = masked.astype(memory.dtype)
                correction = selected * (term.inv_kappa - 1) + next_memory
                # Positive out-of-range indices are dropped; negative indices must
                # never wrap around and modify the opposite physical boundary.
                indices = jnp.where(owned, indices, shape[term.axis])
                index = (slice(None),) * term.axis + (indices,)
                derivative = derivative.at[index].add(correction, mode="drop")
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

    metrics = ()
    if ctx.config.metric_kind != "isotropic_uniform":
        # Metric vectors are stored in physical xyz order, fields in zyx.
        metrics = ctx.metrics[3 * phase : 3 * phase + 3]
    outputs = distributed.map_phase(plan, inputs, update, metrics=metrics)
    return replace_phase(state, phase, outputs[:3], outputs[3:])


def select_kernel():
    return StepUpdateKernel(
        "jax_local_cpml", partial(_phase, phase=0), partial(_phase, phase=1)
    )
