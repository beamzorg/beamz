"""Fixed-plan material binding for the 2D/3D topology optimization backend."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from beamz.constitutive import collocate_yee_component
from beamz.lattice import component_shapes
from beamz.simulation.kernels import precompute_e_update_coefficients

# Histories created before the material/source/projection and observation-clock
# corrections, physical-thickness CPML default, or frequency-aligned reference
# normalization, or polarization-aware mode candidate selection cannot resume this objective.
TOPOLOGY_NUMERICS_VERSION = 6


def _cell_centers_to_yee(values, component, polarization):
    """Interpolate cell centers onto Yee supports without a preferred side."""
    values = jnp.asarray(values)
    shape = component_shapes(values.shape, polarization)[component]
    if values.ndim == 2 and shape == (1, 1):
        return values[:1, :1]
    return collocate_yee_component(values, "Cell", component, shape)


def topology_yee_permittivity(program, permittivity, mask):
    """Paint design cells onto Yee supports, preserving fixed raster interfaces.

    Interpolate neighboring design cells at staggered locations. Blend partially
    covered supports with the fixed rasterizer's Yee values. This convex map
    preserves reflection symmetry and positive material bounds; JAX applies its
    exact transpose when returning gradients to design cells.
    """
    values = []
    density_dtype = jnp.asarray(permittivity).dtype
    selected = jnp.asarray(mask, dtype=density_dtype)
    for component, axis in zip(("Ex", "Ey", "Ez"), "xyz", strict=True):
        if program.sharding.layout.enabled:
            from beamz.simulation import sharding
            from beamz.simulation.distributed_differentiation import sample_material

            fraction = sample_material(program, selected, component)
            sampled = sample_material(program, selected * permittivity, component)
            # Fixed host recipes must be placed eagerly even when the topology
            # map is traced; region placement performs bounded device transfers.
            with jax.ensure_compile_time_eval():
                fixed = sharding.place_tree(
                    program,
                    sharding._pad_high_to_shape(
                        getattr(program.grid, f"eps_{axis}"),
                        program.sharding.layout.padded_shapes[component],
                        pad_value=1,
                    ),
                )
        else:
            pol = program.config.polarization_2d
            fraction = _cell_centers_to_yee(selected, component, pol)
            sampled = _cell_centers_to_yee(selected * permittivity, component, pol)
            fixed = getattr(program.grid, f"eps_{axis}")
        values.append(sampled + (1.0 - fraction) * fixed)
    return tuple(values)


def topology_coefficients(program, permittivity, mask):
    """Bind scalar design permittivity to an existing execution plan."""
    updates = {}
    for axis, component, eps in zip(
        "xyz",
        ("Ex", "Ey", "Ez"),
        topology_yee_permittivity(program, permittivity, mask),
        strict=True,
    ):
        if program.config.is_3d:
            updates[f"e_permittivity_{axis}"] = eps
            if program.config.backend == "jax":
                continue
        decay, source = precompute_e_update_coefficients(
            shape=program.grid.component_shapes[component],
            conductivity=getattr(program.grid, f"sig_{axis}"),
            permittivity=eps,
            dt=program.config.dt,
            region=getattr(program.grid, f"region_{axis}"),
        )
        updates[f"e_decay_{axis}"] = (
            decay if program.config.backend == "jax" else jnp.float32(1.0)
        )
        updates[f"e_source_{axis}"] = source
    return program.coefficients._replace(**updates)


def topology_material_grid(program, permittivity, mask):
    """Detach the same material mapping for an independent ordinary simulation."""
    from dataclasses import replace

    original = program.grid.material_grid
    yee = dict(original.yee_materials)
    shapes = program.sharding.layout.logical_shapes
    values = topology_yee_permittivity(program, permittivity, mask)
    for axis, value in zip("xyz", values, strict=True):
        crop = tuple(slice(0, n) for n in shapes["E" + axis])
        yee["eps_" + axis] = np.asarray(value)[crop]
    # Cell tensors are metadata for the old geometry. This route is scalar only;
    # keep all electric metadata consistent with the new design cells.
    return replace(
        original,
        permittivity=np.asarray(permittivity)[
            tuple(slice(0, n) for n in original.shape)
        ],
        yee_materials=yee,
        smoothing="farjadpour_diagonal",
        tensors={},
        yee_tensors={},
    )
