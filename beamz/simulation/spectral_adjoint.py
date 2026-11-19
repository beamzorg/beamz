"""Spectral Maxwell adjoint for the lossless 2D/3D Yee/CPML topology problem.

The forward solve is ordinary pulsed FDTD. Only electric DFTs in the design
region are retained. A custom simulation VJP constructs pulsed adjoint sources
from monitor sensitivities, runs a transposed Maxwell/CPML FDTD update, and
overlaps electric DFTs. No AD traverses either time loop. JAX transposes one
linear Maxwell step and differentiates the objective and material map.

The spectral equations omit terminal-state terms: the pulse response must decay.
This is not the exact derivative of a truncated time-domain experiment. Sources
can be grouped by frequency or a numerically verified broadband spatial basis.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from beamz.const import EPS_0, MU_0
from beamz.lattice import _ACTIVE_2D, _FIELD_COMPONENTS
from beamz.simulation import jax_sharding, kernels
from beamz.simulation.differentiable import topology_yee_permittivity
from beamz.simulation.execute import (
    _step_kernel,
    build_step_context,
    constrain_phase,
    forward_step,
)
from beamz.simulation.observe import monitor_dft_sample_scale

_PERIODIC_PULSE_SIGMA_CYCLES = 12.0
_IMPEDANCE = np.sqrt(MU_0 / EPS_0)
_COMPONENTS = tuple(c.lower() for c in _FIELD_COMPONENTS)


def build_adjoint_transition(
    problem, names, e_names, *, dtype, initial=None, kernel=None
):
    """Source-free Yee/CPML transition in a balanced field/auxiliary basis."""
    program = problem.program
    ctx = build_step_context(program)
    kernel = kernels.select_update_kernel(ctx) if kernel is None else kernel
    initial = problem._initial if initial is None else initial
    dx = program.config.resolution
    # Balance the state units before transposition: E, Z0 H, dx psi_H,
    # Z0 dx psi_E. Adjoint arrays are dual variables in this scaled basis.
    prototypes = tuple(getattr(initial, name) for name in names)
    prototypes += (*initial.cpml_psi_h_terms, *initial.cpml_psi_e_terms)
    zero = tuple(
        jax.ShapeDtypeStruct(v.shape, dtype, sharding=v.sharding) for v in prototypes
    )
    nfields = len(names)
    nhpsi = len(initial.cpml_psi_h_terms)
    scales = tuple(1.0 if name in e_names else _IMPEDANCE for name in names)
    scales += (dx,) * nhpsi + (_IMPEDANCE * dx,) * len(initial.cpml_psi_e_terms)

    def transition(physics, coefficients):
        values = tuple(v / scale for v, scale in zip(physics, scales, strict=True))
        state = initial._replace(
            **dict(zip(names, values[:nfields], strict=True)),
            cpml_psi_h_terms=values[nfields : nfields + nhpsi],
            cpml_psi_e_terms=values[nfields + nhpsi :],
        )
        if ctx.boundary.periodic_axes:
            state = constrain_phase(
                state, ctx.boundary, "pre_e", sharding_plan=ctx.sharding_plan
            )
        for phase, update in (("h", kernel.update_h), ("e", kernel.update_e)):
            state = constrain_phase(
                update(state, ctx, coefficients),
                ctx.boundary,
                phase,
                sharding_plan=ctx.sharding_plan,
            )
        fields = tuple(getattr(state, name) for name in names)
        values = fields + state.cpml_psi_h_terms + state.cpml_psi_e_terms
        return tuple(v * scale for v, scale in zip(values, scales, strict=True))

    return zero, scales, transition


class AdjointDecayError(ValueError):
    """A finite pulse residual exceeded the frequency-adjoint tolerance."""


class SpectralAdjoint:
    """Internal backend bound to a validated fixed-grid TopologyProblem."""

    def __init__(self, problem, reduce_objective, *, decay_tolerance):
        self.problem = problem
        self.program = program = problem.program
        self.decay_tolerance = decay_tolerance
        self.last_diagnostics = None
        cfg = program.config
        active = _FIELD_COMPONENTS if cfg.is_3d else _ACTIVE_2D[cfg.polarization_2d]
        self.names = tuple(c.lower() for c in active)
        self.e_names = tuple(c for c in self.names if c.startswith("e"))

        self.shapes = {
            name: getattr(problem._initial, name).shape for name in self.names
        }
        self._validate()
        # Index adjoint sources only on the union of monitor stencils. The
        # component order and sorted sites also fix the column order for SVD.
        self.sites = {}
        self.size = 0
        for name in self.names:
            ci = _COMPONENTS.index(name)
            points = [
                np.asarray(m.dft_flat_idx[ci]).ravel()
                for m in program.monitors
                if m.dft_enabled
            ]
            sites = (
                np.unique(np.concatenate(points))
                if points
                else np.empty(0, dtype=np.int32)
            )
            self.sites[name] = (sites, slice(self.size, self.size + sites.size))
            self.size += sites.size
        # Only frequencies that influence the objective require stored fields or
        # adjoint solves. The ordinary monitors can still record other frequencies.
        available = {m.name: m.freq_hz for m in program.monitors}
        requested = (
            available[name] if freqs is None else np.asarray(freqs, dtype=np.float32)
            for name, freqs in problem.frequency_requests
        )
        self.frequencies = np.unique([float(v) for group in requested for v in group])
        # Pad compact supports to a multiple of the device count. Material
        # and field arrays share the same high-side Yee padding.
        self.design_indices = []
        self.design_valid = []
        self.design_touches_periodic_seam = False
        for name in self.e_names:
            logical_shape, logical = problem._electric_design_support(name)
            coordinates = np.unravel_index(logical, logical_shape)
            for axis in program.boundary.periodic_axes:
                if logical_shape[axis] == program.boundary.material_shape[
                    axis
                ] + 1 and np.any(
                    (coordinates[axis] == 0)
                    | (coordinates[axis] == logical_shape[axis] - 1)
                ):
                    self.design_touches_periodic_seam = True

            field = np.ravel_multi_index(coordinates, self.shapes[name])
            count = logical.size
            devices = (
                program.sharding.layout.num_devices
                if program.sharding.layout.enabled
                else 1
            )
            padding = (-count) % devices
            self.design_indices.append(np.pad(field, (0, padding)))
            self.design_valid.append(jnp.arange(count + padding) < count)
        self.design_indices = tuple(self.design_indices)
        self.design_valid = tuple(self.design_valid)
        self._adjoint_run: Callable[..., tuple]
        self._uses_local_halos = False
        if program.config.backend == "metal":
            from .metal.spectral import metal_solves

            self._forward, self._adjoint_run = metal_solves(self, _IMPEDANCE)
            self._run_coefficients = problem._coefficients
        else:
            self._build_forward()
            self._build_adjoint()

        def objective(*data):
            return reduce_objective(self._monitor_state(data))

        def material_map(density, beta):
            eps = topology_yee_permittivity(
                program,
                problem._permittivity(density, beta),
                problem._mask,
                sampling=problem.material_sampling,
            )
            return tuple(
                self._partition_vector(
                    jnp.where(valid, eps["xyz".index(name[-1])].ravel()[idx], 1)
                )
                for name, idx, valid in zip(
                    self.e_names, self.design_indices, self.design_valid, strict=True
                )
            )

        self._material_map = jax.jit(material_map)
        self._pullback = jax.jit(
            lambda density, beta, cotangent: jax.vjp(material_map, density, beta)[1](
                cotangent
            )
        )

        def monitor_forward(density, beta):
            state, electric_dfts = self._checked_forward(density, beta)
            data = self._monitor_data(state)
            return data, (density, beta, electric_dfts)

        @jax.custom_vjp
        def monitor_run(density, beta):
            return monitor_forward(density, beta)[0]

        def monitor_backward(residual, cotangents):
            density, beta, electric_dfts = residual
            return self._backward_data(density, beta, electric_dfts, cotangents)

        monitor_run.defvjp(monitor_forward, monitor_backward)
        self._monitor_run = monitor_run
        # Host orchestration permits explicit decay failures and skips zero
        # sources. Each FDTD run is JIT compiled; the whole driver is not jittable.
        self.value_and_grad = jax.value_and_grad(
            lambda density, beta: objective(*monitor_run(density, beta))
        )

    supports_recorders = False
    supports_decimated_dft = False

    def _partition_vector(self, value):
        if self.program.sharding.layout.enabled:
            mesh = self.program.sharding.mesh
            return jax.lax.with_sharding_constraint(
                value,
                jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fdtd")),
            )
        return value

    def _monitor_data(self, state):
        return state.dft_vec_re, state.dft_vec_im, state.dft_weight_sum

    def _monitor_state(self, data):
        re, im, weights = data
        return self.problem._initial._replace(
            dft_vec_re=re, dft_vec_im=im, dft_weight_sum=weights
        )

    def _backward_data(self, density, beta, history, cotangents):
        # Sampling weights depend on the fixed plan, not material values.
        return self._backward(density, beta, history, cotangents[0], cotangents[1])

    def _validate(self):
        program = self.program
        if program.sharding.layout.enabled and not jax_sharding.supported(program):
            raise ValueError(
                "Sharded frequency adjoints require the 3D local JAX CPML kernel."
            )
        for mon in program.monitors:
            if mon.recorder_index >= 0:
                if self.supports_recorders and mon.record_interval == 1:
                    continue
                raise ValueError(
                    "This adjoint does not support the configured field recorder."
                )
            if (
                mon.dft_window_code != 0
                or mon.dft_t_start > float(self.problem.simulation.time[0])
                or mon.dft_t_end < float(self.problem.simulation.time[-1])
            ):
                raise ValueError("adjoint requires full-run rectangular DFT monitors.")
            if not self.supports_decimated_dft and mon.dft_record_interval != 1:
                raise ValueError(
                    "frequency adjoint requires full-run rectangular DFT monitors sampled every timestep."
                )

    def _build_design_gather(self):
        """Gather compact supports without replicating complete spatial fields."""
        from functools import partial

        from jax.sharding import PartitionSpec as P

        indices = tuple(jnp.asarray(v) for v in self.design_indices)
        if not self.program.sharding.layout.enabled:
            return lambda fields: tuple(
                jnp.where(valid, field.ravel()[idx], 0)
                for field, idx, valid in zip(
                    fields, indices, self.design_valid, strict=True
                )
            )
        plan = self.program.sharding
        axis = plan.layout.axis
        spec = P(*("fdtd" if d == axis else None for d in range(3)))
        try:
            shard_map = jax.shard_map
        except AttributeError:
            from jax.experimental.shard_map import shard_map

        def make_gather(shape):
            @partial(
                shard_map,
                mesh=plan.mesh,
                in_specs=(spec, P(), P()),
                out_specs=P("fdtd"),
            )
            def gather(field, indices, valid):
                coordinates = list(jnp.unravel_index(indices, shape))
                extent = field.shape[axis]
                owner = coordinates[axis] // extent
                selected = valid & (owner == jax.lax.axis_index("fdtd"))
                coordinates[axis] = coordinates[axis] % extent
                values = field[tuple(coordinates)]
                # Each owner contributes only the requested design points. A
                # reduce-scatter sends them to balanced history partitions;
                # no device receives another device's full spatial field.
                return jax.lax.psum_scatter(
                    jnp.where(selected, values, 0),
                    "fdtd",
                    scatter_dimension=0,
                    tiled=True,
                )

            return gather

        gathers = tuple(make_gather(self.shapes[name]) for name in self.e_names)
        return lambda fields: tuple(
            gather(field, idx, valid)
            for gather, field, idx, valid in zip(
                gathers, fields, indices, self.design_valid, strict=True
            )
        )

    def _configure_update(self, ctx):
        problem, program = self.problem, self.program
        self._run_initial = problem._initial
        self._update_kernel, self._uses_local_halos = _step_kernel(program, ctx)
        if self._uses_local_halos:
            from beamz.simulation.distributed import scan_local_cpml

            self._run_initial = scan_local_cpml(problem._initial, program)
        self._run_coefficients = jax.jit(problem._coefficients)

    def _design_dft_zeros(self, frequency_count):
        arrays = tuple(
            jnp.zeros((frequency_count, idx.size), dtype=jnp.complex64)
            for idx in self.design_indices
        )
        if self.program.sharding.layout.enabled:
            sharding = jax.sharding.NamedSharding(
                self.program.sharding.mesh, jax.sharding.PartitionSpec(None, "fdtd")
            )
            return tuple(jax.lax.with_sharding_constraint(v, sharding) for v in arrays)
        return arrays

    def _build_forward(self):
        problem, program = self.problem, self.program
        ctx = build_step_context(program)
        self._configure_update(ctx)
        self._gather_design = self._build_design_gather()
        initial, update_kernel = self._run_initial, self._update_kernel
        frequencies = jnp.asarray(self.frequencies)

        def run(initial, density, beta):
            coefficients = self._run_coefficients(density, beta)
            dfts = self._design_dft_zeros(frequencies.size)

            def step(carry, _):
                state, dfts, peak = carry
                state = forward_step(
                    state,
                    ctx=ctx,
                    coeffs=coefficients,
                    program=program,
                    update_kernel=update_kernel,
                    observation_time=problem._initial.t
                    + (state.current_step + 1).astype(jnp.float32) * ctx.dt_scalar,
                )
                phase = jnp.exp(2j * jnp.pi * frequencies * state.t)
                dfts = tuple(
                    acc + phase[:, None] * values[None, :]
                    for acc, values in zip(
                        dfts,
                        self._gather_design(
                            tuple(getattr(state, name) for name in self.e_names)
                        ),
                        strict=True,
                    )
                )
                energy = sum(
                    jnp.sum(jnp.abs(getattr(state, name)) ** 2)
                    * (1 if name in self.e_names else _IMPEDANCE**2)
                    for name in self.names
                )
                return (state, dfts, jnp.maximum(peak, energy)), None

            (state, dfts, peak), _ = jax.lax.scan(
                step,
                (initial, dfts, jnp.asarray(0.0)),
                None,
                length=program.config.num_steps,
            )
            terminal = sum(
                jnp.sum(jnp.abs(getattr(state, name)) ** 2)
                * (1 if name in self.e_names else _IMPEDANCE**2)
                for name in self.names
            )
            return state, dfts, jnp.sqrt(terminal / jnp.maximum(peak, 1e-30))

        execute = jax.jit(run)
        self._forward = lambda density, beta: execute(initial, density, beta)

    def _build_adjoint(self):
        problem, program = self.problem, self.program
        ctx = build_step_context(program)
        zero, _, transition = build_adjoint_transition(
            problem,
            self.names,
            self.e_names,
            dtype=jnp.complex64,
            initial=self._run_initial,
            kernel=self._update_kernel,
        )

        def run(coefficients, compact, frequencies, pulse_cycles, periodic_pulse):
            # Expand once per solve on device, after source grouping.
            source = [
                jax.lax.with_sharding_constraint(
                    jnp.zeros(v.shape, v.dtype), v.sharding
                )
                for v in zero
            ]
            for i, (sites, region) in enumerate(self.sites.values()):
                field = source[i]
                source[i] = (
                    field.ravel().at[sites].set(compact[region]).reshape(field.shape)
                )
            frequency = jnp.mean(frequencies)
            # One complex simulation is two real quadrature simulations sharing
            # the same real Maxwell operator. Normalize the pulse's measured DFT.
            transpose_step = jax.linear_transpose(
                lambda x: transition(x, coefficients), zero
            )
            dfts = self._design_dft_zeros(frequencies.size)
            # Several cycles and a negligible leading tail reduce off-band/DC
            # excitation of slowly decaying dual CPML states. The measured pulse
            # DFT below preserves the same frequency-domain source normalization.
            # A narrower spectrum avoids exciting nearby grazing diffraction
            # orders in a periodic cell with absorbing ends.
            sigma = pulse_cycles / frequency
            center = 8.0 * sigma

            def carrier(t):
                return jnp.exp(-0.5 * ((t - center) / sigma) ** 2) * jnp.exp(
                    -2j * jnp.pi * frequency * t
                )

            # Stop after 512 quiet steps beyond the pulse, checking the complete
            # dual state. Long forward windows need not force long adjoint runs.
            stopping_ratio = min(1e-7, self.decay_tolerance * 1e-3)
            limit = program.config.num_steps
            if program.boundary.periodic_axes:
                pulse_steps = jnp.ceil(16 * sigma / ctx.dt_scalar).astype(jnp.int32)
                limit = jnp.maximum(limit, pulse_steps + program.config.num_steps)

            def condition(carry):
                i, _, _, _, _, quiet = carry
                return (i < limit) & (quiet < 512)

            def advance(carry):
                i, physics, dfts, pulse_dft, peak, quiet = carry
                t = (i + 1) * ctx.dt_scalar
                phase = jnp.exp(2j * jnp.pi * frequencies * t)
                # A discrete temporal difference suppresses the zero-frequency
                # component that can excite stationary dual Maxwell/CPML states.
                # Its measured DFT still normalizes the desired frequency exactly.
                pulse = (
                    periodic_pulse[i]
                    if program.boundary.periodic_axes
                    else carrier(t)
                    - jnp.where(i == 0, 0.0j, carrier(i * ctx.dt_scalar))
                )
                physics = tuple(
                    v + pulse * src
                    for v, src in zip(transpose_step(physics)[0], source, strict=True)
                )
                dfts = tuple(
                    acc + phase[:, None] * values[None, :]
                    for acc, values in zip(
                        dfts,
                        self._gather_design(physics[: len(self.e_names)]),
                        strict=True,
                    )
                )
                energy = sum(jnp.sum(jnp.abs(v) ** 2) for v in physics)
                peak = jnp.maximum(peak, energy)
                small = (energy < stopping_ratio**2 * peak) & (t > center + 8 * sigma)
                return (
                    i + 1,
                    physics,
                    dfts,
                    pulse_dft + pulse * phase,
                    peak,
                    jnp.where(small, quiet + 1, 0),
                )

            steps, physics, dfts, pulse_dft, peak, _ = jax.lax.while_loop(
                condition,
                advance,
                (
                    jnp.asarray(0),
                    tuple(jnp.zeros_like(v) for v in source),
                    dfts,
                    jnp.zeros(frequencies.size, dtype=jnp.complex64),
                    jnp.asarray(0.0),
                    jnp.asarray(0),
                ),
            )
            terminal = sum(jnp.sum(jnp.abs(v) ** 2) for v in physics)
            return (
                tuple(v / pulse_dft[:, None] for v in dfts),
                jnp.sqrt(terminal / jnp.maximum(peak, 1e-30)),
                steps,
            )

        self._adjoint_run = jax.jit(run)

    @staticmethod
    @jax.jit
    def _accumulate_overlap(cotangent, adjoint, forward, material, indices, weight):
        return tuple(
            grad
            + jnp.real(
                jnp.sum(-dual * weight[:, None] * field[indices] / epsilon, axis=0)
            )
            for grad, dual, field, epsilon in zip(
                cotangent, adjoint, forward, material, strict=True
            )
        )

    def _adjoint_sources(self, grad_re, grad_im):
        plans = []
        for mon in self.program.monitors:
            real = np.asarray(mon.dft_view(grad_re))
            grads = real - 1j * np.asarray(mon.dft_view(grad_im))
            scale = float(
                monitor_dft_sample_scale(
                    1.0,
                    normalization_code=mon.dft_normalization_code,
                    base_dt=self.program.config.dt,
                    record_interval=1,
                    length_unit=mon.dft_length_unit,
                )
            )
            # Resolve each frequency once per monitor, retaining its first recorded bin.
            bins = {}
            for i, freq in enumerate(np.asarray(mon.freq_hz)):
                bins.setdefault(float(freq), i)
            for name, (indices, region) in self.sites.items():
                ci = _COMPONENTS.index(name)
                sites = np.searchsorted(indices, mon.dft_flat_idx[ci]) + region.start
                weights = np.asarray(mon.dft_weights[ci])
                mask = float(mon.dft_component_mask[ci])
                plans.append((bins, grads[ci], sites, weights, scale, mask, name))

        for frequency in self.frequencies:
            rhs = np.zeros(self.size, dtype=np.complex128)
            for bins, grad, sites, weights, scale, mask, name in plans:
                if frequency in bins:
                    values = grad[bins[frequency], :, None] * weights * scale * mask
                    if name.startswith("h"):
                        values /= _IMPEDANCE
                    np.add.at(rhs, sites, values)
            yield rhs

    def _source_groups(self, sources):
        """Use fewer broadband basis solves only after checking every source row.

        A basis vector has one fixed spatial profile. Its complex weights at
        each frequency are applied after the solve. SVD keeps frequency-varying
        modal profiles rather than assuming they are identical across a band.
        """
        assert self.last_diagnostics is not None
        # The shared three-cycle pulse must have useful spectrum throughout
        # the group. Wide bands retain independent, individually centered pulses.
        center = np.mean(self.frequencies)
        narrow = np.max(np.abs(self.frequencies - center)) <= 0.1 * center
        automatic = self.problem.adjoint_source_grouping == "auto"
        if (
            automatic
            and len(self.frequencies) > 1
            and narrow
            and not self.program.boundary.periodic_axes
        ):
            sources = np.stack(list(sources))
            norms = np.linalg.norm(sources, axis=1)
            active = np.flatnonzero(norms > 0)
            self.last_diagnostics["active_frequencies"] = int(active.size)
            if active.size > 1:
                normalized = sources[active] / norms[active, None]
                u, singular, vh = np.linalg.svd(normalized, full_matrices=False)
                for rank in range(1, active.size):
                    reconstructed = (u[:, :rank] * singular[:rank]) @ vh[:rank]
                    residual = np.linalg.norm(normalized - reconstructed, axis=1)
                    error = float(np.max(residual))
                    if error > 1e-7 or not np.isfinite(error):
                        continue
                    self.last_diagnostics.update(
                        source_grouping="broadband_basis",
                        source_basis_rank=rank,
                        source_reconstruction_error=error,
                    )
                    for column in range(rank):
                        weights = norms[active] * u[:, column] * singular[column]
                        yield active, vh[column], weights
                    return
        self.last_diagnostics.update(source_grouping="frequency")
        for fi, source in enumerate(sources):
            norm = np.linalg.norm(source)
            if norm:
                yield np.array([fi]), source / norm, np.array([norm])

    def _checked_forward(self, density, beta):
        state, electric_dfts, tail = self._forward(density, beta)
        tail = float(tail)
        self.last_diagnostics = {
            "terminal_field_ratio": tail,
            "decay_tolerance": self.decay_tolerance,
            "adjoint_solves": 0,
            "design_dft_shardings": tuple(
                str(getattr(v, "sharding", "host")) for v in electric_dfts
            ),
            "design_dft_partitions": tuple(
                1
                if not isinstance(v, jax.Array) or v.is_fully_replicated
                else len(v.addressable_shards)
                for v in electric_dfts
            ),
        }
        if not np.isfinite(tail):
            raise FloatingPointError("Nonfinite frequency-adjoint pulse residual.")
        if tail > self.decay_tolerance:
            raise AdjointDecayError(
                f"adjoint forward pulse has not decayed: terminal/peak field ratio {tail:.3g} exceeds {self.decay_tolerance:.3g}. Increase run_time or use gradient_backend='autodiff'."
            )
        return state, electric_dfts

    def _backward(self, density, beta, electric_dfts, grad_re, grad_im):
        """Pull monitor sensitivities back through independent adjoint FDTD runs.

        Let x_n = A(eps) x_(n-1) + s_n and q = exp(+i omega dt). Once the
        terminal state decays, (I - q A) X = S for the field DFT X. The dual
        solve is (I - q A.T) lambda = g, implemented with pulsed A.T stepping.
        In a source-free, lossless design cell, only the final electric update
        depends on eps, giving dJ/deps = Re[-lambda_E (1-q) E_hat / eps].
        The material-map VJP then transposes Yee sampling and density transforms.
        Complex cotangents use Re(g.T dX), with no conjugation in the overlap.
        """
        assert self.last_diagnostics is not None  # populated by the custom VJP forward
        sources = self._adjoint_sources(grad_re, grad_im)
        coefficients = self._run_coefficients(density, beta)
        material = self._material_map(density, beta)
        cotangent = tuple(jnp.zeros_like(v) for v in material)
        adjoint_tails = []
        adjoint_steps = []
        pulse_attempts = []
        periodic = bool(self.program.boundary.periodic_axes)
        dt = self.program.config.dt
        pulse_widths = (
            tuple(_PERIODIC_PULSE_SIGMA_CYCLES * factor for factor in (1, 2, 4))
            if periodic
            else (3.0,)
        )
        if periodic and self.frequencies.size:
            length = (
                self.program.config.num_steps
                + 2
                + int(
                    np.ceil(
                        16 * max(pulse_widths) / (float(np.min(self.frequencies)) * dt)
                    )
                )
            )
            clock = dt * np.arange(1, length + 1, dtype=np.float64)
        for freq_indices, source, weights in self._source_groups(sources):
            frequencies = self.frequencies[freq_indices]
            # Generate the narrow periodic pulse in FP64 before casting.
            # Large FP32 carrier angles add phase noise that can excite the
            # very grazing orders this pulse is intended to avoid.
            frequency = float(np.mean(frequencies, dtype=np.float64))
            attempts = []
            for width in pulse_widths:
                if periodic:
                    sigma = width / frequency
                    carrier = np.exp(
                        -0.5 * ((clock - 8 * sigma) / sigma) ** 2
                        - 2j * np.pi * frequency * clock
                    )
                    pulse = np.diff(carrier, prepend=0).astype(np.complex64)
                else:
                    pulse = np.empty(0, dtype=np.complex64)
                args = (
                    coefficients,
                    jnp.asarray(source, dtype=jnp.complex64),
                    jnp.asarray(frequencies, dtype=jnp.float32),
                )
                if self.program.config.backend == "metal":
                    adjoint, adjoint_tail, steps = self._adjoint_run(*args)
                else:
                    adjoint, adjoint_tail, steps = self._adjoint_run(
                        *args, jnp.asarray(width, dtype=jnp.float32), jnp.asarray(pulse)
                    )
                adjoint_tail = float(adjoint_tail)
                attempts.append((width, int(steps), adjoint_tail))
                if not np.isfinite(adjoint_tail):
                    raise FloatingPointError(
                        "Nonfinite frequency-adjoint pulse residual."
                    )
                if adjoint_tail <= self.decay_tolerance:
                    break
            adjoint_tails.append(adjoint_tail)
            adjoint_steps.append(sum(attempt[1] for attempt in attempts))
            pulse_attempts.append(tuple(attempts))
            self.last_diagnostics.update(
                adjoint_solves=sum(map(len, pulse_attempts)),
                adjoint_terminal_field_ratios=tuple(adjoint_tails),
                adjoint_timesteps=tuple(adjoint_steps),
                adjoint_pulse_attempts=tuple(pulse_attempts),
                spatial_update="local_halo" if self._uses_local_halos else "global",
                device_count=self.program.sharding.layout.num_devices,
            )
            if adjoint_tail > self.decay_tolerance:
                raise AdjointDecayError(
                    f"adjoint pulse has not decayed near {np.mean(frequencies):g} Hz: terminal/peak ratio {adjoint_tail:.3g} exceeds {self.decay_tolerance:.3g}. Increase run_time or use gradient_backend='autodiff'."
                )
            q = np.exp(2j * np.pi * frequencies * self.program.config.dt)
            cotangent = self._accumulate_overlap(
                cotangent,
                adjoint,
                electric_dfts,
                material,
                jnp.asarray(freq_indices),
                jnp.asarray(weights * (1 - q), dtype=jnp.complex64),
            )
        self.last_diagnostics.update(
            stored_design_dft_values=sum(v.size for v in electric_dfts)
        )
        return self._pullback(
            density, beta, tuple(jnp.asarray(v, dtype=density.dtype) for v in cotangent)
        )
