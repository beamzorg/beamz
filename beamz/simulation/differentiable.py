"""Fixed-plan material binding for the 2D/3D topology optimization backend."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from beamz.const import EPS_0
from beamz.constitutive import collocate_yee_component
from beamz.lattice import component_shapes
from beamz.simulation import distributed_differentiation as placement
from beamz.simulation.kernels import precompute_e_update_coefficients
from beamz.simulation.model import CompiledProgram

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


def _fixed_electric(program: CompiledProgram, prefix: str = "eps") -> tuple:
    """Place fixed Yee samples once, even while tracing a density transform."""
    from beamz.simulation import sharding

    fixed = tuple(getattr(program.grid, f"{prefix}_{a}") for a in "xyz")
    if not program.sharding.layout.enabled:
        return fixed
    with jax.ensure_compile_time_eval():
        return sharding._place_electric(program, fixed, fill=int(prefix == "eps"))


def topology_yee_permittivity(program, permittivity, mask):
    """Paint design cells onto Yee supports, preserving fixed raster interfaces.

    Interpolate neighboring design cells at staggered locations. Blend partially
    covered supports with the fixed rasterizer's Yee values. This convex map
    preserves reflection symmetry and positive material bounds; JAX applies its
    exact transpose when returning gradients to design cells.
    """
    selected = jnp.asarray(mask, dtype=jnp.asarray(permittivity).dtype)
    weighted = selected * permittivity

    if program.sharding.layout.enabled:
        sample = partial(placement.sample_material, program)
    else:
        sample = partial(
            _cell_centers_to_yee, polarization=program.config.polarization_2d
        )

    def blend(component, fixed):
        fraction = sample(selected, component)
        return sample(weighted, component) + (1.0 - fraction) * fixed

    return tuple(map(blend, ("Ex", "Ey", "Ez"), _fixed_electric(program)))


def topology_coefficients(program, permittivity, mask):
    """Bind scalar design permittivity to an existing execution plan."""
    values = topology_yee_permittivity(program, permittivity, mask)
    if program.sharding.layout.enabled:
        return placement.lossless_coefficients(program, values)
    components = zip(("Ex", "Ey", "Ez"), values, strict=True)
    return _bind_permittivity(
        program, components, lossless=program.config.backend.startswith("cuda")
    )


@jax.custom_jvp
def _lossless_drive(epsilon, dt):
    return dt / (EPS_0 * epsilon)


# Form the small derivative before multiplying by the field cotangent.
# The reciprocal of squared absolute permittivity can overflow that product.
_lossless_drive.defjvps(
    lambda de, drive, epsilon, dt: -(drive / epsilon) * de,
    lambda ddt, drive, epsilon, dt: ddt / (EPS_0 * epsilon),
)


def _electric_pair(grid, axis, sigma, epsilon, dt, *, lossless):
    shape = grid.component_shapes["E" + axis]
    region = getattr(grid, "region_" + axis)
    if not lossless:
        return precompute_e_update_coefficients(shape, sigma, epsilon, dt, region)
    # Scalar unit decay avoids retaining old E fields in the transpose.
    source = _lossless_drive(epsilon, dt).astype(jnp.float32)
    return jnp.float32(1), jnp.zeros(shape, jnp.float32).at[region].set(source)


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
        sigma = getattr(grid, "sig_" + axis)
        updates["e_decay_" + axis], updates["e_source_" + axis] = _electric_pair(
            grid, axis, sigma, eps, cfg.dt, lossless=lossless
        )
    return program.coefficients._replace(**updates)


def topology_material_grid(program, permittivity, mask):
    """Detach the same material mapping for an independent ordinary simulation."""
    original = program.grid.material_grid
    yee = dict(original.yee_materials)
    shapes = program.sharding.layout.logical_shapes
    values = topology_yee_permittivity(program, permittivity, mask)
    for axis, value in zip("xyz", values, strict=True):
        yee["eps_" + axis] = _logical_array(value, shapes["E" + axis])
    # Cell tensors are metadata for the old geometry. This route is scalar only;
    # keep all electric metadata consistent with the new design cells.
    return replace(
        original,
        permittivity=_logical_array(permittivity, original.shape),
        yee_materials=yee,
        smoothing="farjadpour_diagonal",
        tensors={},
        yee_tensors={},
    )


def _logical_array(value, shape):
    """Strip high-side padding after transferring a design or gradient to the host."""
    return np.asarray(value)[tuple(slice(0, size) for size in shape)]
