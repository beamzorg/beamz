"""Shared mesh placement, Yee phase exchange, and scan-local ownership."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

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


def mask_axis(value, mask, axis, fill=0):
    """Apply a one-dimensional ownership mask across all transverse planes."""
    shape = [1] * value.ndim
    shape[axis] = mask.size
    return jnp.where(mask.reshape(shape), value, fill)


def scan_local_map(plan, distribute, *, assemble):
    """Split replicated state across owners or sum their disjoint contributions."""

    def collect(value):
        return jax.lax.psum(value[0], MESH_AXIS)

    local = P(MESH_AXIS)
    if assemble:
        return shard_map(collect, mesh=plan.mesh, in_specs=local, out_specs=P())
    return shard_map(distribute, mesh=plan.mesh, in_specs=P(), out_specs=local)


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
    ranks = range(num_devices)

    def send(direction, enabled):
        start = value.shape[axis] - 1 if direction > 0 else 0
        face = jax.lax.slice_in_dim(value, start, start + 1, axis=axis)
        if not enabled:
            return jnp.zeros_like(face)
        routes = [(i, i + direction) for i in ranks if i + direction in ranks]
        return jax.lax.ppermute(face, MESH_AXIS, routes)

    return send(1, lower), send(-1, upper)


def exchange_halos(value, *, axis, num_devices, lower=True, upper=True):
    """Attach exchanged faces for the pure-JAX stencil representation."""
    low, high = exchange_faces(
        value, axis=axis, num_devices=num_devices, lower=lower, upper=upper
    )
    return jnp.concatenate((low, value, high), axis=axis)


def phase_halos(layout, phase, sources, *, attach):
    """Exchange only transverse components, forward for H and backward for E."""
    exchange = exchange_halos if attach else exchange_faces
    halos = []
    for component, value in enumerate(sources):
        transverse = component != 2 - layout.axis
        faces = exchange(
            value,
            axis=layout.axis,
            num_devices=layout.num_devices,
            lower=phase == 1 and transverse,
            upper=phase == 0 and transverse,
        )
        halos.extend((faces,) if attach else faces)
    return tuple(halos)


def unpack_psi(value):
    return value[0] if value.ndim == 4 else value


def pack_psi(original, updated, term, axis):
    """Reduce a replicated normal slab only outside owner-local scans."""
    if original.ndim == 4:
        return updated[None, ...]
    return jax.lax.psum(updated, MESH_AXIS) if term.axis == axis else updated


def _slab_indices(slab, stop, origin, extent):
    """Local indices and ownership of the low and high physical CPML faces."""
    positions = jnp.concatenate(
        (jnp.arange(slab.low), jnp.arange(stop - slab.high, stop))
    )
    indices = positions - origin
    return indices, (indices >= 0) & (indices < extent)


def _owned_psi(value, term, layout, origin, extent):
    """Keep only this rank's physical recurrence entries; neutralize padding."""
    # Only the partition axis can be padded. Normal slabs pack the two faces
    # together, while transverse slabs already follow the local field slice.
    axis = layout.axis
    stop = layout.logical_shapes[term.component][axis]
    if term.axis == axis:
        _, owned = _slab_indices(term.slab, stop, origin, extent)
    else:
        owned = origin + jnp.arange(value.shape[axis]) < stop
    return mask_axis(value, owned, axis)


def _map_psi(state, program, transform):
    """Pair each continuation buffer with its compiled derivative term."""
    updates = {}
    for phase in ("h", "e"):
        name = f"cpml_psi_{phase}_terms"
        terms = getattr(program.boundary.cpml, f"{phase}_terms")
        pairs = zip(getattr(state, name), terms, strict=True)
        updates[name] = tuple(transform(value, term) for value, term in pairs)
    return updates


def scan_local_cpml(state, program, *, assemble=False):
    """Keep normal CPML recurrences on their owners between scan boundaries.

    A leading mesh axis stores one packed slab per rank. The physical entries
    are disjoint; only the scan output reduces them into public continuation
    arrays. This is internal storage, never a change to SimulationState's API.
    """
    plan = program.sharding
    layout, axis = plan.layout, plan.layout.axis

    def convert(value, term):
        if term.axis != axis:
            return value

        def distribute(buffer):
            extent = layout.padded_shapes[term.component][axis] // layout.num_devices
            origin = jax.lax.axis_index(MESH_AXIS) * extent
            return _owned_psi(buffer, term, layout, origin, extent)[None, ...]

        return scan_local_map(plan, distribute, assemble=assemble)(value)

    return state._replace(**_map_psi(state, program, convert))
