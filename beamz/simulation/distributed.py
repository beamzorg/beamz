"""Shared mesh placement, Yee phase exchange, and scan-local ownership."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

MESH_AXIS = "fdtd"


def shard_map(*args, **kwargs):
    try:
        mapper = jax.shard_map
    except AttributeError:
        from jax.experimental.shard_map import shard_map as mapper

    return mapper(*args, **kwargs)


def field_spec(axis, ndim=3):
    return P(*(MESH_AXIS if dim == axis else None for dim in range(ndim)))


def scan_local_map(plan, distribute, *, assemble):
    """Split replicated state across owners or sum their disjoint contributions."""

    def collect(value):
        return jax.lax.psum(value[0], MESH_AXIS)

    return shard_map(
        collect if assemble else distribute,
        mesh=plan.mesh,
        in_specs=P(MESH_AXIS) if assemble else P(),
        out_specs=P() if assemble else P(MESH_AXIS),
    )


def phase_shapes(layout, phase):
    """Physical target then source supports, independent of partition padding."""
    return tuple(
        layout.logical_shapes[prefix + component]
        for prefix in ("HE", "EH")[phase]
        for component in "xyz"
    )


def map_phase(plan, inputs, update, *, metrics=()):
    """Map one local stencil with field-aligned materials and packed CPML."""
    targets, sources, materials, terms, psi = inputs
    axis = plan.layout.axis
    spec = field_spec(axis)
    material_specs = tuple(P() if value.ndim == 0 else spec for value in materials)
    psi_specs = tuple(
        P(MESH_AXIS) if value.ndim == 4 else P() if term.axis == axis else spec
        for term, value in zip(terms, psi, strict=True)
    )
    profiles = tuple((term.a, term.b, term.inv_kappa) for term in terms)

    @partial(
        shard_map,
        mesh=plan.mesh,
        in_specs=(spec, spec, material_specs, psi_specs, P(), P()),
        out_specs=(*(spec,) * 3, *psi_specs),
    )
    def local(targets, sources, materials, psi, metrics, profiles):
        origin = jax.lax.axis_index(MESH_AXIS) * targets[0].shape[axis]
        local_terms = tuple(
            replace(term, a=alpha, b=beta, inv_kappa=inverse)
            for term, (alpha, beta, inverse) in zip(terms, profiles, strict=True)
        )
        return update(origin, targets, sources, materials, local_terms, psi, metrics)

    return local(targets, sources, materials, psi, metrics, profiles)


def exchange_faces(value, *, axis, num_devices, lower=True, upper=True):
    """Exchange adjacent one-cell faces inside a manual ``fdtd`` mesh.

    The outer faces are zero, never periodic. Only source buffers have halos;
    the native phase returns owned cells in the original partition layout.
    """
    low = jax.lax.slice_in_dim(value, 0, 1, axis=axis)
    high = jax.lax.slice_in_dim(
        value, value.shape[axis] - 1, value.shape[axis], axis=axis
    )
    from_low = (
        jax.lax.ppermute(high, MESH_AXIS, [(i, i + 1) for i in range(num_devices - 1)])
        if lower
        else jnp.zeros_like(high)
    )
    from_high = (
        jax.lax.ppermute(low, MESH_AXIS, [(i + 1, i) for i in range(num_devices - 1)])
        if upper
        else jnp.zeros_like(low)
    )
    return from_low, from_high


def exchange_halos(value, *, axis, num_devices, lower=True, upper=True):
    """Attach exchanged faces for the pure-JAX stencil representation."""
    low, high = exchange_faces(
        value, axis=axis, num_devices=num_devices, lower=lower, upper=upper
    )
    return jnp.concatenate((low, value, high), axis=axis)


def phase_halos(layout, phase, sources, *, attach):
    """Exchange only transverse components, forward for H and backward for E."""
    halos = []
    for component, value in enumerate(sources):
        sides = dict(
            axis=layout.axis,
            num_devices=layout.num_devices,
            lower=phase == 1 and component != 2 - layout.axis,
            upper=phase == 0 and component != 2 - layout.axis,
        )
        if attach:
            halos.append(exchange_halos(value, **sides))
        else:
            halos.extend(exchange_faces(value, **sides))
    return tuple(halos)


def unpack_psi(value):
    return value[0] if value.ndim == 4 else value


def pack_psi(original, updated, term, axis):
    """Reduce a replicated normal slab only outside owner-local scans."""
    if original.ndim == 4:
        return updated[None, ...]
    return jax.lax.psum(updated, MESH_AXIS) if term.axis == axis else updated


def _owned_psi(value, term, *, axis, origin, extent, logical_shape):
    """Keep only this rank's physical recurrence entries; neutralize padding."""
    mask = jnp.asarray(True)
    for d, size in enumerate(value.shape):
        positions = jnp.arange(size, dtype=jnp.int32)
        if d == term.axis:
            positions = cast(
                jax.Array,
                jnp.where(
                    positions < term.slab.low,
                    positions,
                    positions - term.slab.low + logical_shape[d] - term.slab.high,
                ),
            )
        elif d == axis:
            positions = positions + origin
        valid = (positions >= 0) & (positions < logical_shape[d])
        if d == axis and d == term.axis:
            valid &= (positions >= origin) & (positions < origin + extent)
        shape = [1, 1, 1]
        shape[d] = size
        mask = mask & valid.reshape(shape)
    return cast(jax.Array, jnp.where(mask, value, jnp.zeros_like(value)))


def scan_local_cpml(state, program, *, assemble=False):
    """Keep normal CPML recurrences on their owners between scan boundaries.

    A leading mesh axis stores one packed slab per rank. The physical entries
    are disjoint; only the scan output reduces them into public continuation
    arrays. This is internal storage, never a change to SimulationState's API.
    """
    plan = program.sharding
    axis = plan.layout.axis
    updates = {}
    for phase in ("h", "e"):
        name = f"cpml_psi_{phase}_terms"
        values = []
        for value, term in zip(
            getattr(state, name),
            getattr(program.boundary.cpml, f"{phase}_terms"),
            strict=True,
        ):
            if term.axis != axis:
                values.append(value)
                continue
            extent = (
                plan.layout.padded_shapes[term.component][axis]
                // plan.layout.num_devices
            )
            logical_shape = plan.layout.logical_shapes[term.component]

            def distribute(
                value, term=term, extent=extent, logical_shape=logical_shape
            ):
                owned = _owned_psi(
                    value,
                    term,
                    axis=axis,
                    origin=jax.lax.axis_index(MESH_AXIS) * extent,
                    extent=extent,
                    logical_shape=logical_shape,
                )
                return owned[None, ...]

            convert = scan_local_map(plan, distribute, assemble=assemble)
            values.append(convert(value))
        updates[name] = tuple(values)
    return state._replace(**updates)
