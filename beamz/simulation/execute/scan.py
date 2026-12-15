"""Build the compiled scan and choose its kernel and CUDA schedule."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax.core import Tracer

from beamz.const import EPS_0, MU_0
from beamz.devices.monitors.compiler import vector_dft_only
from beamz.simulation.compile.arrays.boundary_masks import compact_boundary_masks
from beamz.simulation.compile.physics import kernels as update_runtime
from beamz.simulation.compile.resources.memory import cuda_capacity_schedule
from beamz.simulation.execute.step import compiled_source_batches, forward_step
from beamz.simulation.model import (
    CompiledProgram,
    RunConfig,
    SimulationState,
    UpdateCoefficients,
)

# Native CUDA calls capture one graph node sequence per step. Keep captures small
# enough to instantiate predictably, then replay the same executable from an XLA loop.
# The even bound also keeps the temporal ping-pong kernel on its fast return layout.
CUDA_GRAPH_MAX_STEPS = 256


class _BoundedCompileScan:
    """Apply compiler options only when this scan owns the compilation.

    JAX rejects per-jit options inside jit/grad/vmap. Under a transformation,
    trace the scan body normally and let the enclosing executable own its policy.
    """

    def __init__(self, body, compiled):
        self.body = body
        self.compiled = compiled

    def __call__(self, *arguments):
        if any(isinstance(value, Tracer) for value in jax.tree.leaves(arguments)):
            return self.body(*arguments)
        return self.compiled(*arguments)

    def __getattr__(self, name):
        return getattr(self.compiled, name)


def scan_compiler_options(program) -> dict:
    """Per-executable XLA options for a compiled scan."""
    # Empirical fusion autotuning allocates full-sized trial inputs/outputs during
    # compilation, outside executable.memory_analysis(). Use default emitters for
    # both FDTD backends so an otherwise fitting run can compile near capacity.
    options: dict[str, int | str] = {"xla_gpu_autotune_level": 0}
    if program.dispersion is not None and program.dispersion.anisotropic is not None:
        # XLA (jax 0.9) segfaults on the host executing CUDA graphs of some
        # tensor-media scans, depending on region sizes and on both backends.
        # Plain kernel launches cost about 10% on JAX and nothing measurable on
        # the per-step CUDA path.
        options["xla_gpu_enable_command_buffer"] = ""
    return options


def build_step_context(
    program, *, donate_state: bool = False, low_memory: bool | str = ""
):
    """Bind the shared source, boundary, and memory plan for one timestep."""
    return _step_context(
        program, program.config, donate_state=donate_state, low_memory=low_memory
    )


def _step_context(
    program: CompiledProgram,
    cfg: RunConfig,
    *,
    donate_state: bool = False,
    low_memory: bool | str = "",
    differentiable: bool = False,
) -> update_runtime.CompiledStepContext:
    # Single-device AD binds dynamic sources and uses the logical boundary and
    # storage layout. Sharded AD retains the distributed capacity and mask plan.
    logical = differentiable and not program.sharding.layout.enabled
    boundary = program.boundary
    if not logical and (cfg.backend == "jax" or cfg.sharding.enabled):
        boundary = compact_boundary_masks(boundary)
    if isinstance(low_memory, str):
        low_memory = not logical and cuda_capacity_schedule(
            program, donate_state=donate_state
        )
    return update_runtime.CompiledStepContext(
        config=cfg,
        boundary=boundary,
        source_batches=None
        if differentiable
        else compiled_source_batches(program.sources),
        metrics=program.metrics,
        resolution=float(cfg.resolution),
        dt=float(cfg.dt),
        dt_scalar=jnp.asarray(cfg.dt, dtype=jnp.float32),
        is_3d=cfg.is_3d,
        differentiable=differentiable,
        sharding_plan=None if logical else program.sharding,
        low_memory=low_memory,
    )


def _scan_layout(
    state: SimulationState,
    program: CompiledProgram,
    *,
    cpml: bool,
    dft: bool,
    assemble: bool = False,
) -> SimulationState:
    """Convert the two independent recorder and absorber banks at scan boundaries."""
    if cpml:
        from beamz.simulation.execute.sharding.exchange import scan_local_cpml

        state = scan_local_cpml(state, program, assemble=assemble)
    if dft:
        from beamz.simulation.execute.sharding.monitors import scan_local_dft

        state = scan_local_dft(state, program, assemble=assemble)
    return state


def _scan_steps(
    step: Callable, state: SimulationState, cfg, interval: int | None
) -> SimulationState:
    """Run a timestep transition, rematerializing both loop levels for reverse AD."""
    n = cfg.num_steps
    if interval is None:
        if cfg.loop_kind == "scan":
            return jax.lax.scan(step, state, jnp.arange(n, dtype=jnp.int32))[0]
        return jax.lax.fori_loop(0, n, lambda i, s: step(s, i)[0], state)
    remat = jax.checkpoint(step)

    def chunk(carry, count, start):
        indices = start + jnp.arange(count, dtype=jnp.int32)
        return jax.lax.scan(remat, carry, indices)[0]

    return _bounded_steps(
        state, n, interval, jax.checkpoint(chunk, static_argnums=(1,))
    )


def _scan_schedule(program, context, donate_state):
    """Bind graph dispatch and storage rotation once, outside the traced loop."""
    cfg = context.config
    batches = context.source_batches.values()
    native = (
        cfg.backend != "jax"
        and not cfg.sharding.enabled
        and getattr(program.dispersion, "anisotropic", None) is None
        and all(not rest for _, rest in batches)
        and (
            not program.monitors
            or (
                not jax.config.read("jax_enable_x64")
                and all(map(vector_dft_only, program.monitors))
            )
        )
    )
    monitors = None
    if native and program.monitors:
        from beamz.simulation.cuda import pack_dft_monitors

        monitors = pack_dft_monitors(program.monitors)
    groups = tuple(group for group, _ in batches) if native else ()
    from beamz.simulation.cuda.mstep.schedule import choose_execution_schedule

    plan, decision = choose_execution_schedule(
        program,
        groups,
        monitors,
        native_supported=native,
        donate_state=donate_state,
        low_memory=context.low_memory,
    )
    if decision.get("capacity_schedule") and not context.low_memory:
        context = replace(context, low_memory=True)
    axes = cfg.cuda_storage_axes
    rotate = axes != (0, 1, 2)
    rotate_graph = rotate and not cfg.sharding.enabled and not context.low_memory
    if rotate_graph and not (
        native and cfg.is_3d and cfg.metric_kind == "isotropic_uniform"
    ):
        raise ValueError(
            "CUDA storage-axis permutations require a 3D uniform-grid "
            "native graph with supported slab sources and DFT monitors"
        )
    if not native:
        return context, None, plan, decision

    from beamz.simulation.cuda import (
        run_program_steps,
        run_source_group_steps,
        run_steps,
    )
    from beamz.simulation.cuda.mstep import run_mstep
    from beamz.simulation.cuda.runtime import run_native_steps
    from beamz.simulation.cuda.storage import wrap_native_calls, wrap_program_call

    if plan is not None:

        def temporal(state, ctx, coeffs, sources, dft, steps, **clock):
            return run_mstep(state, ctx, coeffs, sources, dft, plan, steps, **clock)

        advance_cuda = wrap_program_call(temporal, axes) if rotate else temporal
    else:
        calls = None
        if rotate_graph:
            calls = wrap_native_calls(
                run_steps, run_program_steps, run_source_group_steps, axes
            )
        advance_cuda = partial(run_native_steps, native_calls=calls)

    def run(state, coeffs, origin, offset, buffers):
        options = {} if plan is None else {"plan_buffers": buffers}

        def advance(current, count, start):
            step = offset + start
            current = current._replace(
                t=origin + context.dt_scalar * step.astype(jnp.float32)
            )
            out = advance_cuda(
                current,
                context,
                coeffs,
                groups,
                monitors,
                count,
                observation_origin=origin,
                observation_step_offset=step,
                **options,
            )
            return out._replace(
                t=origin + context.dt_scalar * (step + count).astype(jnp.float32),
                current_step=state.current_step + start + count,
            )

        return _bounded_steps(state, cfg.num_steps, CUDA_GRAPH_MAX_STEPS, advance)

    return context, run, plan, decision


def _bounded_steps(state, steps, stride, advance):
    """Trace one full block and, only when needed, an unpadded tail."""
    if steps <= stride:
        return advance(state, steps, jnp.int32(0))
    count, tail = divmod(steps, stride)

    def block(index, carry):
        return advance(carry, stride, jnp.int32(index * stride))

    state = jax.lax.fori_loop(0, count, block, state)
    return advance(state, tail, jnp.int32(count * stride)) if tail else state


def _runtime_program(program, poles, anisotropic):
    """Bind traced coefficients without replacing static support descriptions."""
    if poles is None and anisotropic is None:
        return program
    dispersion = program.dispersion
    if poles is not None:
        pairs = zip(dispersion.coefficients, poles, strict=True)
        coefficients = tuple((record[0], *values) for record, values in pairs)
        dispersion = replace(dispersion, coefficients=coefficients)
    if anisotropic is not None:
        dispersion = replace(dispersion, anisotropic=anisotropic)
    return replace(program, dispersion=dispersion)


def _material_scales(context, coeffs):
    """Compute differentiable lossy increments once, not every timestep."""
    cfg = context.config
    if (
        cfg.backend == "jax"
        and cfg.is_3d
        and context.boundary.cpml.enabled
        and cfg.metric_kind == "isotropic_uniform"
        and not coeffs.e_inverse_offdiagonal.size
    ):
        from beamz.simulation.compile.arrays.material_blocks import (
            MaterialBlocks,
            material_values,
        )

        dt_mu, dt_eps = context.dt_scalar / MU_0, context.dt_scalar / EPS_0
        scales = {}
        for axis in "xyz":
            if not getattr(coeffs, f"h_source_{axis}").size:
                loss = getattr(coeffs, f"h_sigma_m_{axis}")
                scales[f"h_source_{axis}"] = dt_mu / (1 + 0.5 * dt_mu * loss)
            sigma = getattr(coeffs, f"e_conductivity_{axis}")
            epsilon = getattr(coeffs, f"e_permittivity_{axis}")
            compact = isinstance(epsilon, MaterialBlocks) and sigma.ndim == 0
            values = epsilon.values if compact else material_values(epsilon)
            scale = dt_eps / (values + 0.5 * dt_eps * sigma)
            scales[f"e_source_{axis}"] = (
                replace(epsilon, values=scale) if compact else scale
            )
        coeffs = coeffs._replace(**scales)

    return coeffs


def _observation_clock(state, context):
    """Keep absolute grid time across chunks unless a state overrides the origin."""
    origin = jnp.float32(context.config.t0)
    grid_time = origin + context.dt_scalar * state.current_step.astype(jnp.float32)
    precision = jnp.finfo(jnp.float32)
    tolerance = precision.eps * jnp.maximum(jnp.abs(grid_time), precision.tiny)
    on_grid = jnp.abs(state.t - grid_time) <= tolerance
    return jnp.where(on_grid, origin, state.t), jnp.where(
        on_grid, state.current_step, 0
    )


def _step_kernel(program, context, *, differentiable=False):
    from beamz.simulation.execute.sharding import jax_stencil as jax_sharding

    if jax_sharding.supported(program, differentiable=differentiable):
        return jax_sharding.select_kernel(), True
    return update_runtime.select_update_kernel(context), False


def build_scan(program, *, donate_state: bool = False, checkpoint_interval=None) -> Any:
    """Build the compiled scan, optionally rematerializing chunks for reverse AD.

    Checkpointed JAX execution uses the ordinary timestep, source, boundary,
    dispersion, and absolute observation-clock transition.
    """
    if checkpoint_interval is not None:
        if (
            isinstance(checkpoint_interval, bool)
            or int(checkpoint_interval) != checkpoint_interval
            or checkpoint_interval < 1
        ):
            raise ValueError("checkpoint_interval must be a positive integer.")
        if program.config.backend != "jax":
            raise ValueError("Checkpointed differentiation requires backend='jax'.")
        checkpoint_interval = int(checkpoint_interval)

    cfg = program.config
    context = build_step_context(program, donate_state=donate_state)
    from beamz.simulation.execute.sharding import monitors as distributed_monitors

    update_kernel, sharded = _step_kernel(program, context)
    layout = partial(
        _scan_layout,
        program=program,
        dft=distributed_monitors.supported(program),
        cpml=sharded
        or (cfg.backend == "cuda_streamed" and program.sharding.layout.enabled),
    )
    context, native, mstep_plan, schedule_decision = _scan_schedule(
        program, context, donate_state
    )

    def run_scan(
        state: SimulationState,
        coeffs: UpdateCoefficients,
        dispersion_coefficients=None,
        mstep_buffers=None,
        anisotropic_plan=None,
    ):
        origin, offset = _observation_clock(state, context)
        state = layout(state)
        if native is not None:
            return layout(
                native(state, coeffs, origin, offset, mstep_buffers), assemble=True
            )
        runtime = _runtime_program(program, dispersion_coefficients, anisotropic_plan)
        coeffs = _material_scales(context, coeffs)

        def step(carry, step_index):
            time = origin + context.dt_scalar * (offset + step_index + 1).astype(
                jnp.float32
            )
            return forward_step(
                carry,
                ctx=context,
                coeffs=coeffs,
                program=runtime,
                update_kernel=update_kernel,
                observation_time=time,
            ), None

        return layout(_scan_steps(step, state, cfg, checkpoint_interval), assemble=True)

    # Donation transfers ownership. Older JAX versions lack per-executable
    # options and must not change process-wide flags to emulate them.
    options = {}
    if "compiler_options" in inspect.signature(jax.jit).parameters:
        options["compiler_options"] = scan_compiler_options(program)
    scan: Any = jax.jit(
        run_scan, donate_argnums=(0,) if donate_state else (), **options
    )
    if options:
        scan = _BoundedCompileScan(run_scan, scan)
    if mstep_plan is not None:
        from beamz.simulation.cuda.mstep import bind_plan_buffers

        scan = bind_plan_buffers(scan, mstep_plan)
    scan.cuda_schedule_decision = schedule_decision
    return scan
