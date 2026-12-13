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
    from beamz.simulation import sharding
    from beamz.simulation.distributed_differentiation import sample_material

    layout = program.sharding.layout
    selected = jnp.asarray(mask, dtype=jnp.asarray(permittivity).dtype)
    weighted = selected * permittivity

    def sample(values, component: str):
        if layout.enabled:
            return sample_material(program, values, component)
        return _cell_centers_to_yee(values, component, program.config.polarization_2d)

    values = []
    for axis in "xyz":
        component = "E" + axis
        fixed = getattr(program.grid, "eps_" + axis)
        if layout.enabled:
            # Place the fixed host recipe eagerly, even during tracing.
            with jax.ensure_compile_time_eval():
                shape = layout.padded_shapes[component]
                padded = sharding._pad_high_to_shape(fixed, shape, pad_value=1)
                fixed = sharding.place_tree(program, padded)
        fraction = sample(selected, component)
        values.append(sample(weighted, component) + (1.0 - fraction) * fixed)
    return tuple(values)


def topology_coefficients(program, permittivity, mask):
    """Bind scalar design permittivity to an existing execution plan."""
    values = topology_yee_permittivity(program, permittivity, mask)
    components = zip(("Ex", "Ey", "Ez"), values, strict=True)
    return _bind_permittivity(
        program, components, lossless=program.config.backend != "jax"
    )


def _bind_permittivity(program, components, *, lossless: bool = False):
    """Update active E sites only, preserving every other compiled coefficient."""
    grid, cfg = program.grid, program.config
    updates = {}
    for component, eps in components:
        axis = component[-1]
        if cfg.is_3d:
            updates["e_permittivity_" + axis] = eps
            if not lossless:
                continue
        decay, source = precompute_e_update_coefficients(
            grid.component_shapes[component],
            getattr(grid, "sig_" + axis),
            eps,
            cfg.dt,
            getattr(grid, "region_" + axis),
        )
        updates["e_decay_" + axis] = jnp.float32(1.0) if lossless else decay
        updates["e_source_" + axis] = source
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
