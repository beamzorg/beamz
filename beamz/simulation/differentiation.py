"""Pure, checkpointed FDTD execution with dynamic inverse-design parameters.

Build the solver outside ``jit``/``grad``. Compilation, rasterization, mode
solving, and analysis-result decoding remain setup operations; fields and raw
monitor accumulators stay in JAX throughout the differentiable execution.
"""

from __future__ import annotations

import math
import operator
from dataclasses import replace
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from beamz.const import EPS_0, MU_0
from beamz.lattice import (
    _material_conductivities,
    sample_voxel_grid_at_component_2d,
    sample_voxel_grid_at_component_3d,
)
from beamz.simulation import kernels
from beamz.simulation._cuda_abi import (
    CUDA_CPML_PAIR,
    CUDA_FIELD_PAD32,
    CUDA_FIELD_PAD64,
    CUDA_FIELD_PAD_Y8,
    CUDA_TEMPORAL_PAIR,
)
from beamz.simulation.backend import (
    cuda_storage_axes_from_env,
    resolve_backend,
)
from beamz.simulation.execute import (
    CUDA_GRAPH_MAX_STEPS,
    compiled_source_batches,
    forward_step,
    initial_program_state,
)
from beamz.simulation.model import CompiledProgram, SimulationState, UpdateCoefficients


def _resolve_differentiable_backend(backend):
    if backend != "auto":
        return resolve_backend(backend)
    if (
        jax.config.read("jax_enable_x64")
        or jax.default_backend() != "gpu"
        or getattr(jax.config.values["jax_default_device"], "platform", "gpu") != "gpu"
    ):
        return "jax"
    resolved = resolve_backend(backend)
    if resolved != "jax" and cuda_storage_axes_from_env() != (0, 1, 2):
        return "jax"
    return resolved


def _checkpoint_interval(value, program):
    num_steps = program.config.num_steps
    if value is None:
        if program.config.backend == "jax":
            return max(1, math.isqrt(num_steps))
        # The material VJP replays H and electric CPML history. A boundary
        # checkpoint keeps both field phases and both sets of CPML memories.
        fields = program.grid
        h_values = sum(math.prod(getattr(fields, f"H{axis}").shape) for axis in "xyz")
        e_values = sum(math.prod(getattr(fields, f"E{axis}").shape) for axis in "xyz")
        h_cpml = sum(
            math.prod(term.slab.shape) for term in program.boundary.cpml.h_terms
        )
        e_cpml = sum(
            math.prod(term.slab.shape) for term in program.boundary.cpml.e_terms
        )
        boundary_values = h_values + e_values + h_cpml + e_cpml
        replay_values = h_values + e_cpml
        return min(
            range(1, min(num_steps, CUDA_GRAPH_MAX_STEPS) + 1),
            key=lambda interval: (
                ((num_steps + interval - 1) // interval) * boundary_values
                + interval * replay_values
            ),
        )
    if isinstance(value, bool):
        raise ValueError("checkpoint_interval must be an integer >= 0 or None")
    try:
        interval = operator.index(value)
    except TypeError as exc:
        raise ValueError("checkpoint_interval must be an integer >= 0 or None") from exc
    if interval < 0:
        raise ValueError("checkpoint_interval must be an integer >= 0 or None")
    return min(interval, num_steps)


def build_differentiable_scan(program: CompiledProgram, *, checkpoint_interval=None):
    """Return ``run(state, coefficients, source_amplitudes=None)`` for ``jax.grad``.

    ``None`` balances the saved boundaries and replay tape for native CUDA,
    or selects approximately sqrt(T) steps for JAX. Zero disables
    rematerialization for small reference problems. Every chunk follows the same
    discrete transition as ordinary execution, including sources and monitors.
    CUDA uses float32 native timestep graphs where source/monitor plans permit,
    with out-of-place phase calls as the fallback and native first-order VJPs.
    Material-codebook compression is bypassed for trainable coefficients.
    """
    run, _plan = _build_differentiable_scan(program, checkpoint_interval)
    return run


def _build_differentiable_scan(program: CompiledProgram, checkpoint_interval):
    cfg = program.config
    if cfg.backend != "jax" and program.coefficients.e_inverse_offdiagonal.size:
        raise ValueError("Full-tensor CUDA autodiff requires backend='jax'.")
    if cfg.sharding.enabled:
        raise ValueError(
            "Differentiable execution currently requires an unsharded grid"
        )
    if (
        cfg.backend != "jax"
        and program.dispersion is not None
        and program.dispersion.anisotropic is not None
    ):
        raise ValueError(
            "Differentiating tensor permeability or tensor-pole media requires "
            "backend='jax'."
        )
    if cfg.num_steps < 1:
        raise ValueError("Differentiable execution requires at least one timestep")
    interval = _checkpoint_interval(checkpoint_interval, program)
    if program.dispersion is not None and (
        program.dispersion.regions or program.dispersion.interfaces
    ):
        raise ValueError(
            "Differentiable material binding requires nondispersive materials"
        )
    if cfg.backend != "jax" and cfg.cuda_storage_axes != (0, 1, 2):
        raise ValueError("CUDA autodiff requires BEAMZ_CUDA_STORAGE_AXES=012")
    # Differentiable fields use contiguous logical Yee supports. Forward-only
    # padding and temporal schedules do not define native adjoint layouts.
    forward_only_flags = (
        CUDA_FIELD_PAD32
        | CUDA_FIELD_PAD64
        | CUDA_FIELD_PAD_Y8
        | CUDA_TEMPORAL_PAIR
        | CUDA_CPML_PAIR
    )
    config = (
        replace(cfg, cuda_flags=cfg.cuda_flags & ~forward_only_flags)
        if cfg.backend != "jax"
        else cfg
    )
    context = kernels.CompiledStepContext(
        config=config,
        boundary=program.boundary,
        source_batches=None,
        metrics=program.metrics,
        resolution=float(cfg.resolution),
        dt=float(cfg.dt),
        dt_scalar=jnp.asarray(cfg.dt, dtype=jnp.float32),
        is_3d=cfg.is_3d,
        differentiable=True,
    )
    update_kernel = kernels.select_update_kernel(context)
    source_count = max((spec.source_index for spec in program.sources), default=-1) + 1

    def split_dft(state):
        if not any(mon.dft_enabled for mon in program.monitors):
            return state
        values, weights = [], []
        for mon in program.monitors:
            count = 6 * mon.freq_count * mon.dft_point_count if mon.dft_enabled else 0
            values.append(slice(mon.dft_value_offset, mon.dft_value_offset + count))
            weight_count = mon.freq_count if mon.dft_enabled else 0
            weights.append(
                slice(mon.dft_weight_offset, mon.dft_weight_offset + weight_count)
            )
        return state._replace(
            dft_vec_re=tuple(state.dft_vec_re[key] for key in values),
            dft_vec_im=tuple(state.dft_vec_im[key] for key in values),
            dft_weight_sum=tuple(state.dft_weight_sum[key] for key in weights),
        )

    def pack_dft(state):
        if not isinstance(state.dft_vec_re, tuple):
            return state
        return state._replace(
            dft_vec_re=jnp.concatenate(state.dft_vec_re),
            dft_vec_im=jnp.concatenate(state.dft_vec_im),
            dft_weight_sum=jnp.concatenate(state.dft_weight_sum),
        )

    native_step = None
    if cfg.backend != "jax":
        from beamz.simulation.cuda.differentiation import build_native_step

        native_step = build_native_step(
            program, context, update_kernel, split_dft, pack_dft
        )

    def run(state, coefficients, source_amplitudes=None):
        if cfg.backend != "jax":
            from beamz.simulation.cuda.storage.material_blocks import (
                differentiable_coefficients,
            )

            coefficients = differentiable_coefficients(coefficients, state)
        state = split_dft(state)
        if source_amplitudes is None:
            sources = program.sources
        else:
            amplitudes = jnp.asarray(source_amplitudes)
            if amplitudes.shape != (source_count,):
                raise ValueError(f"source_amplitudes must have shape {(source_count,)}")
            sources = tuple(
                replace(spec, coeff=spec.coeff * amplitudes[spec.source_index])
                for spec in program.sources
            )
        ctx = replace(context, source_batches=compiled_source_batches(sources))
        observation_origin, initial_step = state.t, state.current_step

        def step(carry, _unused):
            if native_step is not None:
                return native_step(
                    carry,
                    coefficients,
                    ctx,
                    observation_origin,
                    carry.current_step - initial_step,
                ), None
            return forward_step(
                carry,
                ctx=ctx,
                coeffs=coefficients,
                program=program,
                update_kernel=update_kernel,
                observation_time=observation_origin
                + (carry.current_step - initial_step + 1).astype(jnp.float32)
                * ctx.dt_scalar,
            ), None

        if interval == 0:
            return pack_dft(jax.lax.scan(step, state, xs=None, length=cfg.num_steps)[0])

        if native_step is not None:
            # One native forward graph per checkpoint. Its custom VJP retains
            # the boundary state, replays the local trajectory, and applies the
            # same complete discrete timestep transposes as the phase path.
            native_chunk = native_step.for_steps(interval)

            def chunk(carry, _unused):
                return native_chunk(
                    carry,
                    coefficients,
                    ctx,
                    observation_origin,
                    carry.current_step - initial_step,
                ), None

            chunks, tail = divmod(cfg.num_steps, interval)
            out = jax.lax.scan(chunk, state, xs=None, length=chunks)[0]
            if tail:
                out = native_step.for_steps(tail)(
                    out,
                    coefficients,
                    ctx,
                    observation_origin,
                    out.current_step - initial_step,
                )
            return pack_dft(out)

        def chunk(carry, _unused):
            return jax.lax.scan(step, carry, xs=None, length=interval)[0], None

        # Only chunk boundary states survive the forward pass. The backward pass
        # replays a chunk and retains its local trajectory, then releases it.
        chunks, tail = divmod(cfg.num_steps, interval)
        out = jax.lax.scan(
            jax.checkpoint(chunk, prevent_cse=False), state, xs=None, length=chunks
        )[0]
        if tail:
            out = jax.checkpoint(
                lambda carry: jax.lax.scan(step, carry, xs=None, length=tail)[0],
                prevent_cse=False,
            )(out)
        return pack_dft(out)

    plan = {
        "backend": cfg.backend,
        "metric": cfg.metric_kind,
        "checkpoint_interval": interval,
    }
    if cfg.backend == "jax":
        plan.update(forward="jax_scan", reverse="jax_vjp")
    elif native_step is None:
        plan.update(
            forward="cuda_phases",
            reverse="phase_vjp",
            reason="Native step graphs require streamed float32 CUDA, slab sources, "
            "and vector DFT monitors without power accumulation or recorders.",
        )
    elif not interval:
        plan.update(forward="native_step_scan", reverse="step_vjp")
    else:
        plan.update(
            forward="native_checkpoint_graph",
            material_replay=native_step.replay,
            material_reverse=native_step.transpose,
            compact_material_transpose=native_step.compact_transpose,
            batched_dft_phases=native_step.batch_dft_phases,
            material_tape="electric_curl_when_smaller"
            if native_step.curl_replay
            else "magnetic_field_and_electric_cpml",
            dense_loss_reverse="native_chunk"
            if native_step.decay_replay
            else "step_vjp",
            other_reverse="step_vjp",
            material_reverse_requires="Fixed sources and clock. "
            "Native loss gradients require all six dense electric coefficients.",
        )
        if native_step.replay != "native_direct_tape":
            plan["replay_reason"] = (
                "Direct replay is unavailable in this CUDA extension or program target."
            )
        if native_step.transpose != "native_chunk":
            plan["reverse_reason"] = (
                "Chunk transpose is unavailable in this CUDA extension or program target."
            )
    return jax.jit(run), MappingProxyType(plan)


class DifferentiableSimulation:
    """Reusable FDTD function with dynamic materials and JAX-native outputs.

    Construct through ``simulation.differentiable(...)`` outside transformations.
    Call with a cell-centered relative-permittivity array or a tuple of three
    arrays on Ex/Ey/Ez supports. ``None`` preserves the compiled materials.
    Conductivity accepts the same layouts, in S/m. Geometry, boundaries, time
    grid, source profiles, and monitor definitions remain fixed.
    """

    def __init__(self, program: CompiledProgram, *, t0=0.0, checkpoint_interval=None):
        self.program = program
        self._fixed_lossless_e = tuple(
            bool(np.all(np.asarray(getattr(program.grid, f"sig_{axis}")) == 0))
            for axis in "xyz"
        )
        self.run_coefficients, self._execution_plan = _build_differentiable_scan(
            program, checkpoint_interval
        )
        self.initial_state = initial_program_state(program, t=t0, current_step=0)
        self._run = jax.jit(self._advance)

    @property
    def execution_plan(self):
        """Report forward dispatch and the VJP selected for each input class."""
        return self._execution_plan

    def _sample(self, values, components):
        grid = self.program.grid
        if self.program.config.is_3d:
            return tuple(
                sample_voxel_grid_at_component_3d(values, component)
                for component in components
            )
        return tuple(
            sample_voxel_grid_at_component_2d(
                values, component, "xy", grid.polarization_2d
            )
            for component in components
        )

    def _electric_material(self, value, prefix):
        grid = self.program.grid
        if value is None:
            return tuple(
                jnp.asarray(getattr(grid, f"{prefix}_{axis}")) for axis in "xyz"
            )
        if isinstance(value, tuple):
            if len(value) != 3:
                raise ValueError(
                    "Yee materials require a tuple of three component arrays"
                )
            values = tuple(
                jnp.asarray(component, dtype=jnp.float32) for component in value
            )
            expected = tuple(getattr(grid, f"{prefix}_{axis}").shape for axis in "xyz")
            if tuple(component.shape for component in values) != expected:
                raise ValueError(f"Yee material component shapes must be {expected}")
            return values
        if prefix == "eps" and grid.material_grid.uses_direct_yee_materials:
            raise ValueError(
                "This grid has directly rasterized Yee materials; supply an Ex/Ey/Ez "
                "tuple to preserve its material sampling"
            )
        values = jnp.asarray(value, dtype=jnp.float32)
        if values.ndim == 0:
            values = jnp.broadcast_to(values, grid.permittivity.shape)
        if values.shape != grid.permittivity.shape:
            raise ValueError(f"Cell material shape must be {grid.permittivity.shape}")
        return self._sample(values, ("Ex", "Ey", "Ez"))

    def coefficients(
        self, permittivity=None, *, conductivity=None
    ) -> UpdateCoefficients:
        """Form dynamic Yee coefficients without recompiling or host conversion.

        Scalar/cell conductivity is physical electric loss, combined with the
        compiled absorber using the ordinary material rule. Only the sponge
        contribution has matched magnetic loss. A Yee tuple directly replaces
        total E losses and preserves compiled H losses; use ``run_coefficients``
        for independent H parameters.
        """
        program, grid = self.program, self.program.grid
        base, dt = program.coefficients, program.config.dt
        if (
            permittivity is not None or conductivity is not None
        ) and base.e_inverse_offdiagonal.size:
            raise ValueError(
                "Full-tensor material optimization requires dynamic inverse tensor "
                "coefficients through run_coefficients"
            )
        eps = self._electric_material(permittivity, "eps")
        sig = self._electric_material(conductivity, "sig")
        h_sigma = tuple(getattr(grid, f"sigma_m_h{axis}") for axis in "xyz")
        if conductivity is not None and not isinstance(conductivity, tuple):
            cell_sigma = jnp.broadcast_to(
                jnp.asarray(conductivity, dtype=jnp.float32), grid.permittivity.shape
            )
            total_sigma, sponge_sigma = _material_conductivities(
                replace(grid, conductivity=cell_sigma)
            )
            sig = self._sample(total_sigma, ("Ex", "Ey", "Ez"))
            if grid.has_pml and not grid.has_cpml:
                sigma_m = sponge_sigma * grid.permeability * (MU_0 / EPS_0)
                h_sigma = self._sample(sigma_m, ("Hx", "Hy", "Hz"))
        updates = {}
        anisotropic = (
            None if program.dispersion is None else program.dispersion.anisotropic
        )
        diagonal_mu = grid.material_grid.uses_magnetic_tensors and (
            anisotropic is None or anisotropic.magnetic is None
        )
        for axis, epsilon, sigma, magnetic_sigma, fixed_lossless in zip(
            "xyz", eps, sig, h_sigma, self._fixed_lossless_e, strict=True
        ):
            e_decay, e_source = kernels.precompute_e_update_coefficients(
                shape=getattr(grid, f"E{axis}").shape,
                conductivity=sigma,
                permittivity=epsilon,
                dt=dt,
                region=getattr(grid, f"region_{axis}"),
            )
            if conductivity is None and fixed_lossless:
                # With fixed zero conductivity the decay is identically one.
                # Express that independence explicitly so AD does not retain
                # old E fields to form a coefficient VJP that is later zeroed.
                e_decay = jnp.float32(1.0)
            mu = getattr(grid, f"mu_h{axis}") if diagonal_mu else 1.0
            h_decay, h_source = kernels.precompute_h_update_coefficients(
                magnetic_sigma / mu, dt
            )
            updates.update(
                {
                    f"e_decay_{axis}": e_decay,
                    f"e_source_{axis}": e_source,
                    f"e_conductivity_{axis}": sigma,
                    f"e_permittivity_{axis}": epsilon,
                    f"h_decay_{axis}": h_decay,
                    f"h_source_{axis}": h_source / mu,
                    f"h_sigma_m_{axis}": magnetic_sigma,
                }
            )
        return base._replace(**updates)

    def _advance(self, permittivity, conductivity, state, source_amplitudes):
        coefficients = self.coefficients(permittivity, conductivity=conductivity)
        return self.run_coefficients(state, coefficients, source_amplitudes)

    def _monitor(self, monitor):
        for spec in self.program.monitors:
            if (isinstance(monitor, str) and spec.name == monitor) or (
                not isinstance(monitor, str) and spec.monitor_index == monitor
            ):
                if not spec.dft_enabled or spec.freq_count <= 0:
                    raise ValueError(
                        "The selected monitor has no frequency-domain fields"
                    )
                return spec
        raise ValueError(f"Unknown monitor {monitor!r}")

    def host_checkpointed_value_and_grad(
        self,
        material_map,
        objective,
        *,
        segment_steps=256,
        segments_per_group=None,
        has_aux=False,
    ):
        """Build a material value-and-gradient call using host RAM for checkpoints.

        The material map takes parameters and returns the permittivity argument of
        the differentiable solver. The objective takes the final simulation state
        and returns a scalar or a (loss, auxiliary) pair when has_aux is enabled.
        The returned callable takes parameters and an optional fixed initial_state.

        The driver runs outside JAX transformations. It differentiates the full
        discrete trajectory while keeping both group and replay checkpoints in
        host RAM. Sources, the clock, and the initial state are fixed. Smaller
        segment_steps reduce device memory at the cost of more transfers and
        host checkpoints. The default group size balances the two sets of host
        checkpoints.
        """
        from beamz.simulation.host_checkpoint import build_host_value_and_grad

        return build_host_value_and_grad(
            self, material_map, objective, segment_steps, segments_per_group, has_aux
        )

    def monitor_fields(self, state, monitor=0):
        """Return normalized complex DFT fields with shape (6, frequencies, points).

        Component order is Ex, Ey, Ez, Hx, Hy, Hz on the canonical solver axes.
        H phasors are aligned with the electric leapfrog time. The monitor's
        configured native/physical units are preserved; source normalization is
        an explicit part of the caller's objective.
        """
        spec = self._monitor(monitor)
        count = 6 * spec.freq_count * spec.dft_point_count
        start = spec.dft_value_offset
        values = (
            state.dft_vec_re[start : start + count]
            + 1j * state.dft_vec_im[start : start + count]
        ).reshape((6, spec.freq_count, spec.dft_point_count))
        start = spec.dft_weight_offset
        weights = state.dft_weight_sum[start : start + spec.freq_count]
        values = values * (2.0 / jnp.maximum(weights, 1e-18))[None, :, None]
        h_phase = jnp.exp(-1j * jnp.pi * spec.freq_hz * self.program.config.dt)
        return values.at[3:].multiply(h_phase[None, :, None])

    def monitor_flux(self, state, monitor=0):
        """Return differentiable signed power per frequency through a planar monitor."""
        spec = self._monitor(monitor)
        axis = spec.normal_axis
        if axis not in (0, 1, 2):
            raise ValueError(
                "Flux objectives require a planar monitor with a normal axis"
            )
        fields = self.monitor_fields(state, monitor)
        first, second = ((1, 2), (2, 0), (0, 1))[axis]
        poynting = fields[first] * jnp.conj(fields[3 + second]) - (
            fields[second] * jnp.conj(fields[3 + first])
        )
        measure = spec.integration_weights
        if measure.size != spec.dft_point_count:
            measure = spec.power_scale
        return 0.5 * spec.normal_sign * jnp.real(jnp.sum(poynting * measure, axis=-1))

    def __call__(
        self,
        permittivity=None,
        *,
        conductivity=None,
        state: SimulationState | None = None,
        source_amplitudes=None,
    ) -> SimulationState:
        """Advance the fixed time segment, returning differentiable raw state.

        ``state`` must match ``initial_state`` including CPML and monitor buffers.
        Its fields can themselves be differentiation inputs. ``source_amplitudes``
        scales each original source by one dynamic real amplitude (default one).
        """
        return self._run(
            permittivity,
            conductivity,
            self.initial_state if state is None else state,
            source_amplitudes,
        )
