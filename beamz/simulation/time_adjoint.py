"""Finite-horizon discrete time adjoint with configurable overlap sampling.

Design-region electric fields or fine-step increments are retained at selected steps. A single
reverse scan synthesizes monitor forcing, transposes the source-free Yee/CPML
step, and accumulates dJ/deps = -lambda_E * (E_new-E_old)/eps. No AD traverses
either time loop. JAX differentiates the objective/material map and transposes
single linear update and observation operators. Source supports and CPML must
stay outside the design, as enforced by TopologyProblem. No terminal decay
approximation is made at stride one. Larger strides use weighted sampled
overlap quadrature, with finite-window and aliasing errors to be validated.
See arxiv.org/abs/2607.08159, section 4; this implementation samples the discrete
increment form or its finite-horizon summation-by-parts field/dual-difference form.
"""

import jax
import jax.numpy as jnp
from jax.core import Tracer

from beamz.simulation import jax_sharding, kernels
from beamz.simulation.execute import build_step_context, forward_step
from beamz.simulation.history import (
    HostHistory,
    copy_state,
    download_chunk,
    upload_chunk,
    zeros_from_specs,
)
from beamz.simulation.observe import (
    _accumulate_dft,
    monitor_dft_should_accumulate,
    sample_recorder_fields,
)
from beamz.simulation.spectral_adjoint import (
    SpectralAdjoint,
    build_adjoint_transition,
)


class TimeDomainAdjoint(SpectralAdjoint):
    """Share monitor VJP plumbing/material maps with the spectral backend.

    Forward storage and reverse accumulation below replace both spectral loops.
    The inherited restrictions keep the first implementation on the validated
    lossless, full-run rectangular-DFT topology subset.
    """

    supports_recorders = True
    supports_decimated_dft = True

    def _monitor_data(self, state):
        return (*super()._monitor_data(state), state.recorded_fields)

    def _monitor_state(self, data):
        return super()._monitor_state(data[:3])._replace(recorded_fields=data[3])

    def _backward_data(self, density, beta, history, cotangents):
        return self._backward(
            density, beta, history, cotangents[0], cotangents[1], cotangents[3]
        )

    def _validate(self):
        if (
            self.program.boundary.periodic_axes
            and self.program.sharding.layout.enabled
            and not jax_sharding.supported(self.program)
        ):
            raise ValueError(
                "Sharded periodic adjoints require the 3D local JAX CPML kernel."
            )
        if self.problem.sampling_stride > self.program.config.num_steps:
            raise ValueError("sampling_stride must not exceed the number of timesteps.")
        if self.problem.overlap_form == "field" and any(
            bool(jnp.any(getattr(self.problem._initial, name))) for name in self.e_names
        ):
            raise ValueError(
                "Field overlap currently requires zero initial electric fields."
            )
        if getattr(self.problem, "history_storage", "device") == "host":
            try:
                jax.devices("cpu")
            except RuntimeError as error:
                raise ValueError(
                    "Host history requires the CPU backend; enable JAX_PLATFORMS=cuda,cpu or leave it unset."
                ) from error
            if any(
                not getattr(self.problem._initial, name).is_fully_addressable
                for name in self.names
            ):
                raise ValueError(
                    "Host history requires all device shards in one process."
                )
        super()._validate()

    @staticmethod
    def _monitor_only(state):
        # The VJP needs monitor data and sampled E, not final Maxwell/CPML fields.
        return state._replace(
            **{name: None for name in ("ex", "ey", "ez", "hx", "hy", "hz")},
            cpml_psi_h_terms=(),
            cpml_psi_e_terms=(),
        )

    def _build_forward(self):
        problem, program = self.problem, self.program
        ctx = build_step_context(program)
        self._configure_update(ctx)
        self._time_initial = self._run_initial
        self._time_kernel = self._update_kernel
        initial, kernel = self._time_initial, self._time_kernel
        self._gather_design = self._build_design_gather()
        indices = self.design_indices
        stride = problem.sampling_stride
        field_form = problem.overlap_form == "field"
        steps = program.config.num_steps
        # Both duplicate seam faces share one permittivity. The material
        # pullback sums their sensitivities, so the projected field overlap
        # is equivalent to applying the seam transpose to the dual first.
        seam = self.design_touches_periodic_seam and not field_form
        electric_indices = tuple("xyz".index(name[-1]) for name in self.e_names)

        def segment(state, coefficients, *, num_steps):
            start_step = state.current_step
            samples = (num_steps + stride - 1) // stride

            def advance(state):
                if seam:
                    return forward_step(
                        state,
                        ctx=ctx,
                        coeffs=coefficients,
                        program=program,
                        update_kernel=kernel,
                        return_e_increment=True,
                    )
                return forward_step(
                    state,
                    ctx=ctx,
                    coeffs=coefficients,
                    program=program,
                    update_kernel=kernel,
                ), None

            def sample(state, after, raw_increment):
                # A projected seam mixes two electric updates. Retain the
                # unprojected increment for the material derivative.
                if seam:
                    return self._gather_design(
                        tuple(raw_increment[i] for i in electric_indices)
                    )
                # Gather only when retaining a sample.
                fields = tuple(
                    getattr(after, name)
                    if field_form
                    else getattr(after, name) - getattr(state, name)
                    for name in self.e_names
                )
                return self._gather_design(fields)

            if stride == 1:

                def step(state, _):
                    after, raw_increment = advance(state)
                    return after, sample(state, after, raw_increment)

                state, history = jax.lax.scan(step, state, None, length=num_steps)
                return state, history

            # Allocate only coarse storage. Never form a full history and slice
            # it afterwards: that would retain the original peak allocation.
            history = tuple(
                jnp.zeros((samples, idx.size), dtype=getattr(initial, name).dtype)
                for name, idx in zip(self.e_names, indices, strict=True)
            )

            if program.sharding.layout.enabled:
                target = jax.sharding.NamedSharding(
                    program.sharding.mesh, jax.sharding.PartitionSpec(None, "fdtd")
                )
                history = tuple(
                    jax.lax.with_sharding_constraint(v, target) for v in history
                )

            def sampled_step(carry, _):
                state, history = carry
                after, raw_increment = advance(state)
                i = state.current_step - start_step
                history = jax.lax.cond(
                    i % stride == 0,
                    lambda h: tuple(
                        a.at[i // stride].set(d)
                        for a, d in zip(
                            h, sample(state, after, raw_increment), strict=True
                        )
                    ),
                    lambda h: h,
                    history,
                )
                return (after, history), None

            (state, history), _ = jax.lax.scan(
                sampled_step, (state, history), None, length=num_steps
            )
            return state, history

        self._history_sharding = (
            jax.sharding.NamedSharding(
                program.sharding.mesh, jax.sharding.PartitionSpec(None, "fdtd")
            )
            if program.sharding.layout.enabled
            else initial.ex.sharding
        )
        history_shardings = tuple(self._history_sharding for _ in indices)
        if problem.history_storage == "host":
            self._forward_chunk = jax.jit(
                segment,
                static_argnames=("num_steps",),
                donate_argnums=(0,),
                out_shardings=(
                    jax.tree_util.tree_map(lambda v: v.sharding, initial),
                    history_shardings,
                ),
            )
            self._forward = self._forward_host
        else:

            def run(density, beta):
                state, history = segment(
                    initial, self._run_coefficients(density, beta), num_steps=steps
                )
                return self._monitor_only(state), history

            self._forward = jax.jit(
                run,
                out_shardings=(
                    jax.tree_util.tree_map(
                        lambda v: v.sharding, self._monitor_only(initial)
                    ),
                    history_shardings,
                ),
            )

    def _forward_host(self, density, beta):
        if any(
            isinstance(v, Tracer) for v in jax.tree_util.tree_leaves((density, beta))
        ):
            raise TypeError(
                "Host history requires eager orchestration; call value_and_grad outside jax.jit."
            )
        coefficients = self._run_coefficients(density, beta)
        # Own the continuation buffers before donation, including unchanged
        # monitor buffers; the reusable initial state must remain valid.
        state = copy_state(self._time_initial)
        chunk_steps = self.problem.history_chunk_size * self.problem.sampling_stride
        chunks, starts = [], []
        for start in range(0, self.program.config.num_steps, chunk_steps):
            count = min(chunk_steps, self.program.config.num_steps - start)
            state, device_history = self._forward_chunk(
                state, coefficients, num_steps=count
            )
            chunks.append(download_chunk(device_history))
            jax.block_until_ready(state)
            starts.append(start)
            del device_history
        return self._monitor_only(state), HostHistory(tuple(chunks), tuple(starts))

    def _checked_forward(self, density, beta):
        state, history = self._forward(density, beta)
        host = isinstance(history, HostHistory)
        count = (
            self.program.sharding.layout.num_devices
            if self.program.sharding.layout.enabled
            else 1
        )
        first = history.chunks[0] if host else history
        history_bytes = history.nbytes if host else sum(v.nbytes for v in history)
        device_bytes = (
            max(sum(v.nbytes for v in chunk) // count for chunk in history.chunks)
            if host
            else max(
                sum(
                    shard.data.nbytes
                    for v in history
                    for shard in v.addressable_shards
                    if shard.device == device
                )
                for device in history[0].devices()
            )
        )
        self.last_diagnostics = {
            "backend": "time",
            "retains_final_physics": False,
            "adjoint_primal_storage": "abstract_shapes",
            "spatial_update": "local_halo" if self._uses_local_halos else "global",
            "design_gather": "owner_reduce_scatter"
            if self.program.sharding.layout.enabled
            else "local",
            "device_count": self.program.sharding.layout.num_devices
            if self.program.sharding.layout.enabled
            else 1,
            "history_storage": self.problem.history_storage,
            "history_chunk_size": self.problem.history_chunk_size,
            "host_history_chunks": len(history.chunks) if host else 0,
            "host_history_bytes": history_bytes if host else 0,
            "history_shardings": tuple(str(v.sharding) for v in first),
            "device_history_sharding": str(self._history_sharding),
            "history_bytes_per_device": device_bytes,
            "history_bytes_per_device_scope": "staging_chunk"
            if host
            else "full_history",
            "overlap_form": self.problem.overlap_form,
            "history_representation": "electric_field"
            if self.problem.overlap_form == "field"
            else "electric_increment",
            "requested_sampling_stride": self.problem.requested_sampling_stride,
            "declared_max_frequency_hz": self.problem.sampling_max_frequency,
            "sampling_safety_factor": self.problem.sampling_safety_factor,
            "declared_nyquist_stride": self.problem.nyquist_stride,
            "sampling_within_declared_bound": None
            if self.problem.sampling_max_frequency is None
            else 2
            * self.problem.sampling_max_frequency
            * self.problem.sampling_safety_factor
            * self.problem.sampling_stride
            * self.program.config.dt
            <= 1 + 1e-12,
            "sampling_stride": self.problem.sampling_stride,
            "gradient_is_approximate": self.problem.sampling_stride > 1,
            "sampled_timesteps": history.frames if host else history[0].shape[0],
            "sample_interval_seconds": self.problem.sampling_stride
            * self.program.config.dt,
            "last_sample_weight": (self.program.config.num_steps - 1)
            % self.problem.sampling_stride
            + 1,
            "quadrature": "left_rectangle_with_partial_tail",
            "forward_timesteps": self.program.config.num_steps,
            "adjoint_solves": 0,
            "recorded_trace_bytes": sum(
                v.size * v.dtype.itemsize for v in state.recorded_fields
            ),
            "dft_frequencies": sum(m.freq_count for m in self.program.monitors),
            "stored_design_history_values": history.values
            if host
            else sum(v.size for v in history),
            "stored_design_history_bytes": history_bytes,
        }
        return state, history

    def _build_adjoint(self):
        problem, program = self.problem, self.program
        initial = self._time_initial
        stride = problem.sampling_stride
        field_form = problem.overlap_form == "field"
        ctx = build_step_context(program)
        zero, scales, transition = build_adjoint_transition(
            problem,
            self.names,
            self.e_names,
            dtype=initial.ex.dtype,
            initial=initial,
            kernel=self._time_kernel,
        )
        dft_zero = (
            jnp.zeros_like(initial.dft_vec_re),
            jnp.zeros_like(initial.dft_vec_im),
            jnp.zeros_like(initial.dft_weight_sum),
        )

        def observation(physics, i):
            # Identical phase rounding, gather weights, masks, physical scaling
            # and final-step gating to ordinary monitor accumulation.
            values = {
                name: v / scale
                for name, v, scale in zip(
                    self.names,
                    physics[: len(self.names)],
                    scales[: len(self.names)],
                    strict=True,
                )
            }
            fields = tuple(
                values.get(name, jnp.zeros_like(getattr(initial, name)))
                for name in ("ex", "ey", "ez", "hx", "hy", "hz")
            )
            t = initial.t + (i + 1).astype(jnp.float32) * ctx.dt_scalar
            data = dft_zero
            for mon in program.monitors:
                if mon.dft_enabled and mon.freq_count and mon.dft_point_count:
                    enabled = monitor_dft_should_accumulate(
                        True,
                        i,
                        t,
                        mon.dft_t_start,
                        mon.dft_t_end,
                        mon.dft_record_interval,
                    )
                    data = jax.lax.cond(
                        enabled,
                        lambda carry, mon=mon: _accumulate_dft(
                            mon, carry, fields, t, ctx.dt_scalar
                        ),
                        lambda carry: carry,
                        data,
                    )
            samples = [
                jnp.zeros(v.shape[1:], dtype=v.dtype) for v in initial.recorded_fields
            ]
            public_fields = dict(
                zip(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), fields, strict=True)
            )
            for mon in program.monitors:
                if mon.recorder_index >= 0:
                    for index, value in zip(
                        mon.field_buffer_indices,
                        sample_recorder_fields(mon, public_fields),
                        strict=True,
                    ):
                        samples[index] = value
            return (*data[:2], tuple(samples))

        def run(
            coefficients,
            material,
            history,
            grad_re,
            grad_im,
            grad_recorded,
            carry=None,
            start=0,
            *,
            num_steps=None,
        ):
            # Linearize once at zero so CPML's rounding primitive contributes
            # its registered identity tangent. No field trajectory is taped.
            dual_zero = tuple(
                jax.lax.with_sharding_constraint(
                    jnp.zeros(v.shape, v.dtype), v.sharding
                )
                for v in zero
            )
            _, transpose_step = jax.vjp(
                lambda x: transition(x, coefficients), dual_zero
            )

            complex_fields = jnp.iscomplexobj(initial.ex)
            observation_zero = dual_zero if complex_fields else zero

            def reverse(carry, data):
                dual, gradient, future_e = carry
                i = data

                def observe_step(x):
                    return observation(x, i)

                # The split real/imaginary monitor buffers make this a
                # real-linear map when the fields are complex.
                if complex_fields:
                    _, pullback = jax.vjp(observe_step, observation_zero)
                else:
                    pullback = jax.linear_transpose(observe_step, observation_zero)
                forcing = pullback(
                    (grad_re, grad_im, tuple(v[i] for v in grad_recorded))
                )[0]
                dual = tuple(a + b for a, b in zip(dual, forcing, strict=True))

                def gather_dual(_):
                    electric_dual = dual[: len(self.e_names)]
                    if self.design_touches_periodic_seam and not field_form:

                        def project(values):
                            return kernels.apply_post_source_boundaries(
                                values,
                                tuple(
                                    getattr(ctx.boundary.metallic, f"{name}_mask")
                                    for name in self.e_names
                                ),
                                components=tuple(
                                    name.capitalize() for name in self.e_names
                                ),
                                periodic_axes=ctx.boundary.periodic_axes,
                                periodic_phases=ctx.boundary.periodic_phases,
                                material_shape=ctx.boundary.material_shape,
                                logical_shapes=ctx.boundary.logical_component_shapes,
                                sharding_plan=ctx.sharding_plan,
                            )

                        electric_dual = jax.linear_transpose(project, electric_dual)(
                            electric_dual
                        )[0]
                    return self._gather_design(electric_dual)

                if stride == 1:
                    current_e = gather_dual(None)
                else:
                    # Field overlap also needs lambda_(i+1) for the next sampled
                    # step: retain the adjacent fine step, not just coarse duals.
                    needed = (i % stride == 0) | (field_form & (i % stride == 1))
                    current_e = jax.lax.cond(
                        needed,
                        gather_dual,
                        lambda _: tuple(
                            jnp.zeros_like(v, dtype=initial.ex.dtype) for v in material
                        ),
                        None,
                    )
                # Summation by parts with E_0=0 and lambda_T=0:
                # -sum lambda_i*(E_(i+1)-E_i)/eps
                # = sum E_(i+1)*(lambda_(i+1)-lambda_i)/eps.
                # future_e is lambda_(i+1), NOT A.T*lambda_(i+1).
                # Initializing it to zero retains the final boundary term.
                factor = (
                    tuple(a - b for a, b in zip(future_e, current_e, strict=True))
                    if field_form
                    else tuple(-v for v in current_e)
                )

                def accumulate(gradient):
                    # This is a quadrature of the exact discrete sensitivity,
                    # not a coarse finite difference of forward E. A sample at
                    # i represents [i, min(i+k, T)); sum of weights is exactly T.
                    delta = tuple(v[(i - start) // stride] for v in history)
                    weight = jnp.minimum(stride, program.config.num_steps - i)
                    return tuple(
                        g + weight * jnp.real(f * d) / eps
                        for g, f, d, eps in zip(
                            gradient, factor, delta, material, strict=True
                        )
                    )

                if stride == 1:
                    gradient = accumulate(gradient)
                else:
                    gradient = jax.lax.cond(
                        i % stride == 0, accumulate, lambda g: g, gradient
                    )
                return (
                    transpose_step(dual)[0],
                    gradient,
                    current_e if field_form else (),
                ), None

            # The ordinary device path initializes within its executable.
            # The streamed path receives a continuing dual/gradient/future-E
            # state, including the adjacent dual across chunk boundaries.
            if carry is None:
                carry = (
                    dual_zero,
                    tuple(jnp.zeros_like(v) for v in material),
                    tuple(jnp.zeros_like(v, dtype=initial.ex.dtype) for v in material)
                    if field_form
                    else (),
                )
            count = program.config.num_steps if num_steps is None else num_steps
            carry, _ = jax.lax.scan(
                reverse,
                carry,
                jnp.arange(count, dtype=jnp.int32) + start,
                reverse=True,
            )
            return carry[1] if num_steps is None else carry

        self._reverse_specs = zero
        self._reverse = jax.jit(run, static_argnames=("num_steps",))
        self._reverse_chunk = jax.jit(
            run, static_argnames=("num_steps",), donate_argnums=(6,)
        )

    def _backward(self, density, beta, history, grad_re, grad_im, grad_recorded=None):
        coefficients = self._run_coefficients(density, beta)
        if grad_recorded is None:
            grad_recorded = tuple(
                jnp.zeros_like(v) for v in self.problem._initial.recorded_fields
            )
        material = self._material_map(density, beta)
        if isinstance(history, HostHistory):
            specs = tuple(
                jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=v.sharding)
                for v in material
            )
            carry = (
                zeros_from_specs(self._reverse_specs),
                zeros_from_specs(specs),
                tuple(
                    jnp.zeros_like(v, dtype=self._time_initial.ex.dtype)
                    for v in material
                )
                if self.problem.overlap_form == "field"
                else (),
            )
            for start, chunk in reversed(
                tuple(zip(history.start_steps, history.chunks, strict=True))
            ):
                device_history = upload_chunk(chunk, self._history_sharding)
                count = min(
                    chunk[0].shape[0] * self.problem.sampling_stride,
                    self.program.config.num_steps - start,
                )
                carry = self._reverse_chunk(
                    coefficients,
                    material,
                    device_history,
                    grad_re,
                    grad_im,
                    grad_recorded,
                    carry,
                    jnp.asarray(start, dtype=jnp.int32),
                    num_steps=count,
                )
                # No prefetch: release this GPU chunk before uploading the next.
                jax.block_until_ready(carry)
                del device_history
            cotangent = carry[1]
        else:
            cotangent = self._reverse(
                coefficients,
                material,
                history,
                grad_re,
                grad_im,
                grad_recorded,
            )
        self.last_diagnostics.update(
            adjoint_solves=1, adjoint_timesteps=self.program.config.num_steps
        )
        return self._pullback(density, beta, cotangent)
