"""Halo exchange and packed CPML ownership around native CUDA Yee phases."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from beamz.simulation import _cuda_abi as abi
from beamz.simulation import distributed
from beamz.simulation.backend import CudaBackendUnavailable
from beamz.simulation.kernels import StepUpdateKernel, phase_inputs, replace_phase


def _validate_devices(mesh):
    if any(device.platform != "gpu" for device in mesh.devices.flat):
        raise CudaBackendUnavailable("CUDA sharding requires a GPU device mesh")


def validate_sharded_config(config, boundary, plan):
    """Validate the streamed phase and its common component partition layout."""
    if config.backend != "cuda_streamed" or not config.is_3d:
        raise CudaBackendUnavailable(
            "CUDA sharding requires cuda_streamed and a 3D grid. "
            "Use backend='jax' for other sharded configurations."
        )
    if plan is None or not plan.layout.enabled or plan.mesh is None:
        raise ValueError("CUDA sharding requires a compiled device layout")
    axis = plan.layout.axis
    if len({shape[axis] for shape in plan.layout.padded_shapes.values()}) != 1:
        raise ValueError("CUDA component partitions must share global interfaces")
    _validate_devices(plan.mesh)


def _phase(state, ctx, coeffs, *, phase):
    from beamz.simulation.cuda import runtime

    plan = ctx.sharding_plan
    axis = plan.layout.axis
    phase_call = runtime._ffi_phase
    if (
        not ctx.low_memory
        and axis == 2
        and ctx.config.metric_kind == "isotropic_uniform"
        and runtime._uniform_cpml_thickness(ctx) > 0
        and not coeffs.e_inverse_offdiagonal.size
        and all(
            value.dtype == jnp.float32
            for value in (*state.cpml_psi_h_terms, *state.cpml_psi_e_terms)
        )
    ):
        from beamz.simulation.cuda.storage import wrap_sharded_phase

        phase_call = wrap_sharded_phase(phase_call, ctx.config.cuda_storage_axes)
    inputs = phase_inputs(state, ctx, coeffs, phase)
    tensor_update = phase == 1 and bool(coeffs.e_inverse_offdiagonal.size)
    logical = plan.layout.logical_shapes
    supports = distributed.phase_shapes(plan.layout, phase)
    shapes = jnp.asarray(supports, dtype=jnp.int32)

    def update(origin, targets, sources, materials, terms, psi, metrics):
        extent = targets[0].shape[axis]
        header = jnp.stack((jnp.int32(axis), origin, jnp.int32(tensor_update)))[None, :]
        geometry = jnp.concatenate((header, shapes), axis=0)
        local_psi = tuple(map(distributed.unpack_psi, psi))
        local_psi = tuple(
            distributed._owned_psi(
                value,
                term,
                axis=axis,
                origin=origin,
                extent=extent,
                logical_shape=logical[term.component],
            )
            for value, term in zip(local_psi, terms, strict=True)
        )
        outputs = phase_call(
            abi.CUDA_SHARDED_TARGET,
            phase,
            targets,
            sources,
            materials,
            terms,
            local_psi,
            metrics,
            metric_kind=runtime._metric_kind_code(ctx),
            dt=ctx.dt,
            resolution=ctx.resolution,
            cuda_flags=ctx.config.cuda_flags,
            metallic_edges=ctx.boundary.cpml.metallic_edges,
            shard_geometry=geometry,
            shard_halos=distributed.phase_halos(
                plan.layout, phase, sources, attach=False
            ),
        )
        return (
            *outputs[:3],
            *(
                distributed.pack_psi(original, value, term, axis)
                for original, value, term in zip(psi, outputs[3:], terms, strict=True)
            ),
        )

    outputs = distributed.map_phase(
        plan, inputs, update, metrics=runtime._phase_metrics(ctx, phase)
    )
    fields = outputs[:3]
    if tensor_update:
        from beamz.simulation.kernels import (
            advance_e_centered_tensor,
            fit_array_to_shape,
        )

        # Colocation extrapolates at physical support endpoints. Storage-only
        # zeros must not move that endpoint or halve an edge's coupled curl.
        targets = inputs[0]
        slices = tuple(
            tuple(slice(0, size) for size in shape) for shape in supports[:3]
        )
        node_shape = tuple(
            max(shape[d] for shape in logical.values()) for d in range(3)
        )
        node_slice = tuple(slice(0, n) for n in node_shape)

        fields = advance_e_centered_tensor(
            tuple(value[sl] for value, sl in zip(targets, slices, strict=True)),
            tuple(value[sl] for value, sl in zip(fields, slices, strict=True)),
            tuple(
                getattr(coeffs, f"e_inverse_diagonal_{c}")[sl]
                for c, sl in zip("xyz", slices, strict=True)
            ),
            coeffs.e_inverse_offdiagonal[node_slice],
            ("Ex", "Ey", "Ez"),
            ctx.dt_scalar,
        )
        fields = tuple(
            fit_array_to_shape(value, target.shape)
            for value, target in zip(fields, targets, strict=True)
        )
    return replace_phase(state, phase, fields, outputs[3:])


def select_sharded_kernel(ctx):
    validate_sharded_config(ctx.config, ctx.boundary, ctx.sharding_plan)
    phase_update = _differentiable_phase if ctx.differentiable else _phase
    return StepUpdateKernel(
        "cuda_streamed_sharded",
        partial(phase_update, phase=0),
        partial(phase_update, phase=1),
    )


def _differentiable_phase(state, ctx, coeffs, *, phase):
    """Native forward phase with a distributed JAX transpose of the same stencil.

    The single-device native adjoint ABI has no sharded geometry/halo operands.
    Keep the transpose in JAX until that ABI supports distributed reverse phases.
    """
    from beamz.simulation.jax_sharding import _phase as reference_phase

    @jax.custom_vjp
    def advance(state, coefficients):
        return _phase(state, ctx, coefficients, phase=phase)

    def forward(state, coefficients):
        return advance(state, coefficients), (state, coefficients)

    def backward(saved, cotangent):
        def reference(state, coefficients):
            return reference_phase(state, ctx, coefficients, phase=phase)

        return jax.vjp(reference, *saved)[1](cotangent)

    advance.defvjp(forward, backward)
    return advance(state, coeffs)
