"""Placement and material interpolation for resident distributed reverse mode."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from beamz._region_array import any_nonzero, uniform_value
from beamz.const import EPS_0, MU_0
from beamz.lattice import _FIELD_COMPONENTS, component_axis_offsets_3d
from beamz.simulation import distributed_monitors, sharding
from beamz.simulation.distributed import (
    MESH_AXIS,
    exchange_halos,
    field_spec,
    mask_axis,
    shard_map,
)


def validate(program):
    """Reject physics/layouts without a bounded distributed transpose."""
    cfg, grid = program.config, program.grid
    if (
        cfg.backend not in {"jax", "cuda_streamed"}
        or not cfg.is_3d
        or cfg.metric_kind != "isotropic_uniform"
        or program.coefficients.e_inverse_offdiagonal.size
        or program.boundary.periodic_axes
        or jax.config.read("jax_enable_x64")
        or any(
            d.process_index != jax.process_index()
            for d in program.sharding.mesh.devices.flat
        )
        or any(
            np.dtype(getattr(grid, c).dtype) != np.dtype("float32")
            for c in _FIELD_COMPONENTS
        )
    ):
        raise ValueError(
            "Sharded autodiff requires single-host FP32 uniform 3D scalar Yee physics with PEC/CPML boundaries"
        )
    if any(
        any_nonzero(getattr(grid, f"sig_{a}"))
        or any_nonzero(getattr(grid, f"sigma_m_h{a}"))
        or uniform_value(getattr(grid, f"mu_h{a}")) != 1
        for a in "xyz"
    ):
        raise ValueError(
            "Sharded autodiff requires lossless dielectrics and unit permeability"
        )
    if program.monitors and (
        not distributed_monitors.supported(program)
        or any(mon.normal_axis not in (0, 1, 2) for mon in program.monitors)
    ):
        raise ValueError(
            "Sharded autodiff supports planar vector DFT observations only"
        )


def parameter_shape(program):
    layout = program.sharding.layout
    widths = {shape[layout.axis] for shape in layout.padded_shapes.values()}
    if len(widths) != 1:
        raise ValueError(
            "Sharded material interpolation requires aligned Yee partitions"
        )
    shape = list(program.grid.permittivity.shape)
    shape[layout.axis] = widths.pop()
    return tuple(shape)


def place_parameter(program, value):
    """Pad host cells directly into device shards, before applying grad/jit.

    Spatial differentiation inputs use this padded shape; padding has zero
    sensitivity. Scalars remain replicated compact parameters.
    """
    shape = parameter_shape(program)
    if np.ndim(value) == 0:
        return sharding.place_tree(program, value, shard_arrays=False)
    if tuple(value.shape) not in (program.grid.permittivity.shape, shape):
        raise ValueError(f"Cell parameters must have logical or padded shape {shape}")
    target = sharding._array_sharding(
        program, jax.ShapeDtypeStruct(shape, value.dtype), program.sharding.mesh
    )
    if sharding._is_host_array(value):
        return sharding._place_padded_host_array(value, shape, target)
    return sharding._place_array(sharding._pad_high_to_shape(value, shape), target)


def lossless_coefficients(program, supports):
    """Bind padded electric supports with zero sensitivity outside the grid."""
    layout, dt = program.sharding.layout, program.config.dt
    axis = layout.axis
    updates = {}
    for name, epsilon in zip("xyz", supports, strict=True):
        epsilon = jnp.asarray(epsilon, dtype=jnp.float32)
        # Only the partition axis has padding. Keep the validity mask 1-D.
        size = layout.logical_shapes["E" + name][axis]
        width = epsilon.shape[axis]
        if size < width:
            epsilon = mask_axis(epsilon, jnp.arange(width) < size, axis, fill=1)
        updates["e_decay_" + name] = updates["h_decay_" + name] = jnp.float32(1)
        updates["e_source_" + name] = dt / (EPS_0 * epsilon)
        updates["e_permittivity_" + name] = epsilon
        updates["h_source_" + name] = jnp.float32(dt / MU_0)
    return program.coefficients._replace(**updates)


def edge_weights(grid, axis, size):
    """Weights of the left cell center at each shared Yee edge."""
    widths = np.asarray(grid.cell_widths(axis))
    if widths.size != size:
        raise ValueError("Yee interpolation widths do not match cell fields.")
    return np.r_[1.0, widths[1:] / (widths[:-1] + widths[1:]), 0.0]


def sample_material(program, value, component):
    """Interpolate owning cells plus one halo, including the exact transpose."""
    plan = program.sharding
    axis, count = plan.layout.axis, plan.layout.num_devices
    spec = field_spec(axis)
    logical = program.grid.permittivity.shape
    shape = plan.layout.padded_shapes[component]
    offsets = component_axis_offsets_3d(component)
    cells = parameter_shape(program)
    if value.ndim == 0:
        value = jnp.broadcast_to(value, cells)
    if value.shape != cells:
        raise ValueError(
            "Place spatial parameters with solver.prepare_permittivity before grad/jit"
        )

    @partial(shard_map, mesh=plan.mesh, in_specs=spec, out_specs=spec)
    def sample(local):
        origin = jax.lax.axis_index(MESH_AXIS) * local.shape[axis]
        result = exchange_halos(local, axis=axis, num_devices=count, upper=False)
        for d, name in enumerate("zyx"):
            positions = jnp.arange(shape[d] // count if d == axis else shape[d])
            positions = positions + (origin if d == axis else 0)

            def take(field, shift, positions=positions, d=d):
                indices = jnp.clip(positions + shift, 0, logical[d] - 1)
                if d == axis:
                    indices = indices - origin + 1
                return jnp.take(field, indices, axis=d, mode="clip")

            if offsets[name] != 0:
                result = take(result, 0)
            elif program.config.metric_kind == "isotropic_uniform":
                result = 0.5 * (take(result, -1) + take(result, 0))
            else:
                weights = edge_weights(program.grid.geometry, name, logical[d])
                weight = jnp.take(
                    jnp.asarray(weights, result.dtype), positions, mode="clip"
                )
                dims = [1, 1, 1]
                dims[d] = weight.size
                w = weight.reshape(dims)
                result = w * take(result, -1) + (1 - w) * take(result, 0)
        return result

    return sample(value)
