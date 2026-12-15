"""Full-tensor payloads for the existing streamed phase and program targets."""

import jax.numpy as jnp

from beamz.const import EPS_0
from beamz.lattice import component_shape_3d as _component_shape_3d
from beamz.simulation.compile.arrays.tensor_regions import TensorRegion, _cell_support
from beamz.simulation.cuda.storage.material_blocks import _with_electric


def coefficients(ctx, coeffs):
    """Form the true inverse-diagonal update once per compiled invocation."""
    scale = jnp.float32(ctx.dt) / jnp.float32(EPS_0)
    scaled = tuple(scale * getattr(coeffs, f"e_inverse_diagonal_{a}") for a in "xyz")
    # Block headers stay in the source slots and address the scaled decay pool.
    if coeffs.e_source_x.ndim == 2 and coeffs.e_source_x.dtype == jnp.int32:
        headers = (coeffs.e_source_x, coeffs.e_source_y, coeffs.e_source_z)
        return _with_electric(coeffs, scaled, headers)
    return _with_electric(coeffs, tuple(jnp.float32(1) for _ in scaled), scaled)


def payload(ctx, coeffs, *, scratch_factory=jnp.empty):
    if ctx.differentiable:
        raise ValueError("Full-tensor CUDA autodiff requires backend='jax'.")
    cross = coeffs.e_inverse_offdiagonal
    if isinstance(cross, TensorRegion):
        cells, padding = _cell_support(cross.bounds, cross.node_shape)
        values = jnp.pad(cross.values, (*padding, (0, 0)))
        origin = tuple(cell.start for cell in cells)
    else:
        values, origin = cross, (0, 0, 0)
    widths = tuple(
        jnp.float32(ctx.resolution)
        if ctx.config.metric_kind == "isotropic_uniform"
        else jnp.reciprocal(getattr(ctx.metrics, "e_to_h_" + axis))
        for axis in "zyx"
    )
    shape = tuple(size - 1 for size in values.shape[:3])
    scratch = tuple(
        scratch_factory(_component_shape_3d(name, shape), dtype=jnp.float32)
        for name in ("Ex", "Ey", "Ez")
    )
    return (values, jnp.asarray(origin, jnp.int32), *widths, *scratch)


def run_steps(
    state,
    ctx,
    coeffs,
    groups,
    monitors,
    nsteps,
    *,
    observation_origin,
    observation_step_offset,
):
    """Reuse the in-place CUDA graph's source/DFT ordering with a tensor payload."""
    from beamz.simulation.cuda import runtime as rt

    tensor = payload(ctx, coeffs)
    return rt.run_program_steps(
        state,
        ctx,
        coefficients(ctx, coeffs),
        groups,
        monitors,
        nsteps,
        observation_origin=observation_origin,
        observation_step_offset=observation_step_offset,
        tensor_payload=tensor,
    )
