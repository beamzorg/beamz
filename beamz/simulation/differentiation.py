"""Pure, checkpointed FDTD execution with dynamic inverse-design parameters.

Build the solver outside ``jit``/``grad``. Compilation, rasterization, mode
solving, and analysis-result decoding remain setup operations. All backends
expose fields and raw monitor accumulators as JAX arrays.
"""

from __future__ import annotations

import math
import operator
from dataclasses import replace
from functools import partial
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from beamz._region_array import any_nonzero
from beamz.const import EPS_0, MU_0
from beamz.lattice import (
    _material_conductivities,
    sample_voxel_grid_at_component_2d,
    sample_voxel_grid_at_component_3d,
)
from beamz.simulation import _cuda_abi as abi
from beamz.simulation import distributed_differentiation as placement
from beamz.simulation import execute, kernels, sharding
from beamz.simulation import jax_sharding as jax_sharding
from beamz.simulation.backend import (
    _FIELD_PADDING,
    cuda_storage_axes_from_env,
    resolve_backend,
)
from beamz.simulation.differentiable import _electric_pair, _fixed_electric
from beamz.simulation.execute import (
    CUDA_GRAPH_MAX_STEPS,
    compiled_source_batches,
    forward_step,
    initial_program_state,
)
from beamz.simulation.model import CompiledProgram, SimulationState, UpdateCoefficients

_as_material = partial(jnp.asarray, dtype=jnp.float32)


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


def _step_index(value, minimum, error):
    try:
        steps = operator.index(value)
    except TypeError as exc:
        raise ValueError(error) from exc
    if isinstance(value, bool) or steps < minimum:
        raise ValueError(error)
    return steps


def _checkpoint_interval(value, program, groups=()):
    steps = program.config.num_steps
    if value is not None:
        error = "checkpoint_interval must be an integer >= 0 or None"
        return min(_step_index(value, 0, error), steps)
    if program.config.backend == "metal":
        # Each retained boundary includes E, H and CPML. A replay step only
        # records the electric curl. Align to GPU command batches when possible.
        stride = 64 * math.ceil(math.sqrt(4 * steps) / 64)
        # Balance partial final batches without adding more checkpoints.
        chunks = math.ceil(steps / stride)
        stride = 8 * math.ceil(steps / (8 * chunks))
        bytes_per_step = 12 * math.prod(n + 1 for n in program.grid.permittivity.shape)
        return min(steps, stride, max(1, (2**32 - 1) // bytes_per_step))
    if program.config.backend == "jax":
        chunks = steps
        for width in groups:
            if math.isqrt(chunks) * width >= chunks:
                break
            chunks //= width
        return math.isqrt(chunks)
    # The material VJP replays H and electric CPML history. A boundary
    # checkpoint keeps both field phases and both sets of CPML memories.
    cpml = program.boundary.cpml

    def size(phase: str, terms: tuple) -> int:
        fields = (getattr(program.grid, phase + axis) for axis in "xyz")
        return sum(math.prod(field.shape) for field in fields) + sum(
            math.prod(term.slab.shape) for term in terms
        )

    replay = size("H", cpml.e_terms)
    boundary = replay + size("E", cpml.h_terms)

    def storage(interval):
        # Only one group per level is live alongside the outer boundaries.
        chunks = (steps + interval - 1) // interval
        live = 0
        for width in groups:
            if chunks <= width:
                break
            live += width
            chunks = (chunks + width - 1) // width
        return (live + chunks) * boundary + interval * replay

    return min(range(1, min(steps, CUDA_GRAPH_MAX_STEPS) + 1), key=storage)


def _segmented_scan(steps, interval, build):
    """Build the repeated block and a separate, unpadded tail exactly once."""
    blocks = {size: build(size) for size in (interval, steps % interval) if size}

    def run(state, *args):
        def advance(carry, count, _offset):
            return blocks[count](carry, *args)

        return execute._bounded_steps(state, steps, interval, advance)

    return run


def build_differentiable_scan(
    program: CompiledProgram, *, checkpoint_interval=None, checkpoint_group_size=1
):
    """Return ``run(state, coefficients, source_amplitudes=None)`` for ``jax.grad``.

    ``None`` balances the saved boundaries and replay tape for native CUDA,
    or selects approximately sqrt(T / group size) steps for JAX. Zero disables
    rematerialization for small reference problems. Every chunk follows the same
    discrete transition as ordinary execution, including sources and monitors.
    CUDA uses float32 native timestep graphs where source/monitor plans permit,
    with out-of-place phase calls as the fallback and native first-order VJPs.
    Metal uses a native discrete transpose for lossless permittivity gradients.
    Material-codebook compression is bypassed for trainable coefficients.
    A group size or tuple of sizes (innermost first) trades additional
    forward replay for fewer simultaneously retained boundaries.
    """
    return _build_differentiable_scan(
        program, checkpoint_interval, checkpoint_group_size
    )[0]


def _scan_config(program, checkpoint_interval, groups):
    cfg = program.config
    cuda = cfg.backend.startswith("cuda")
    dispersion = program.dispersion
    if cuda and program.coefficients.e_inverse_offdiagonal.size:
        raise ValueError("Full-tensor CUDA autodiff requires backend='jax'.")
    if program.sharding.layout.enabled:
        placement.validate(program)
        if checkpoint_interval == 0:
            raise ValueError("Sharded autodiff requires checkpointing")
    if cuda and dispersion is not None and dispersion.anisotropic is not None:
        raise ValueError(
            "Differentiating tensor permeability or tensor-pole media requires "
            "backend='jax'."
        )
    if cfg.num_steps < 1:
        raise ValueError("Differentiable execution requires at least one timestep")
    interval = _checkpoint_interval(checkpoint_interval, program, groups)
    if dispersion is not None and (dispersion.regions or dispersion.interfaces):
        raise ValueError(
            "Differentiable material binding requires nondispersive materials"
        )
    # Adjoint layouts use logical Yee supports without forward-only padding or pairing.
    if cuda:
        if not program.sharding.layout.enabled and cfg.cuda_storage_axes != (0, 1, 2):
            raise ValueError("CUDA autodiff requires BEAMZ_CUDA_STORAGE_AXES=012")
        forward_only = _FIELD_PADDING | abi.CUDA_TEMPORAL_PAIR | abi.CUDA_CPML_PAIR
        cfg = replace(cfg, cuda_flags=cfg.cuda_flags & ~forward_only)
    return cfg, interval


def _state_layout(program, state, *, assemble=False):
    monitors = program.monitors
    if program.sharding.layout.enabled:
        return execute._scan_layout(
            state, program, cpml=True, dft=bool(monitors), assemble=assemble
        )
    if assemble and not isinstance(state.dft_vec_re, tuple):
        return state
    if not assemble and not any(monitor.dft_enabled for monitor in monitors):
        return state

    def convert(buffer, section):
        if assemble:
            return jnp.concatenate(buffer)
        return tuple(buffer[getattr(monitor, section)] for monitor in monitors)

    return state._replace(
        dft_vec_re=convert(state.dft_vec_re, "dft_value_slice"),
        dft_vec_im=convert(state.dft_vec_im, "dft_value_slice"),
        dft_weight_sum=convert(state.dft_weight_sum, "dft_weight_slice"),
    )


def _checkpoint_group(advance, stride):
    def group(carry, count, start):
        # Keep one FP32 observation clock across all levels and DFT windows.
        def chunk(state, length, offset):
            return advance(state, length, start + offset)

        # Expose the last chunk so JAX can drop its unused forward output
        # when reconstructing the inner boundary states.
        prefix = ((count - 1) // stride) * stride
        if prefix:
            carry = execute._bounded_steps(carry, prefix, stride, chunk)
        return chunk(carry, count - prefix, jnp.int32(prefix))

    return group


def _regional_sources(coefficients, region):
    # The primal always reads the full grid. Pass the only trainable slices
    # into the loop separately so its transpose sums just the Yee halo boxes.
    origin, shapes = region
    names = ("e_source_x", "e_source_y", "e_source_z")
    boxes = tuple(
        tuple(slice(i, i + m) for i, m in zip(origin, shape, strict=True))
        for shape in shapes
    )
    full = tuple(getattr(coefficients, name) for name in names)

    def crop(values):
        return tuple(v[box] for v, box in zip(values, boxes, strict=True))

    @jax.custom_vjp
    def read(grid, local):
        return grid

    read.defvjp(lambda grid, local: (grid, None), lambda _, g: (None, crop(g)))
    local = crop(full)
    fixed = jax.lax.stop_gradient(full)

    def bind():
        return coefficients._replace(
            **dict(zip(names, read(fixed, local), strict=True))
        )

    return bind


def _build_differentiable_scan(
    program: CompiledProgram, checkpoint_interval, checkpoint_group_size, region=None
):
    sizes = checkpoint_group_size
    if not isinstance(sizes, tuple):
        sizes = (sizes,)
    error = "checkpoint_group_size requires one or more positive integers"
    if not sizes:
        raise ValueError(error)
    groups = tuple(_step_index(size, 1, error) for size in sizes)
    groups = tuple(size for size in groups if size > 1)
    cfg, interval = _scan_config(program, checkpoint_interval, groups)
    if cfg.backend == "metal":
        if groups:
            raise ValueError("Metal requires checkpoint_group_size=1")
        from .metal.adjoint import build_metal_scan

        return build_metal_scan(
            program, interval, automatic=checkpoint_interval is None
        )
    if groups and not interval:
        raise ValueError("checkpoint_group_size > 1 requires checkpointing")
    span = interval
    for level, size in enumerate(groups):
        if span * size >= cfg.num_steps:
            groups = groups[:level]
            break
        span *= size
    group_size = groups if len(groups) > 1 else math.prod(groups)
    layout = program.sharding.layout
    distributed = layout.enabled
    native = cfg.backend != "jax" and not distributed
    context = execute._step_context(program, cfg, differentiable=True)
    kernel, _ = execute._step_kernel(program, context, differentiable=True)
    source_count = max((spec.source_index for spec in program.sources), default=-1) + 1

    split = partial(_state_layout, program)
    assemble = partial(_state_layout, program, assemble=True)
    native_step = None
    if native:
        from beamz.simulation.cuda.differentiation import build_native_step

        native_step = build_native_step(
            program, context, kernel, split, assemble, region
        )

    def run(state, coefficients, source_amplitudes=None):
        if native:
            from beamz.simulation.cuda.storage import material_blocks

            coefficients = material_blocks.differentiable_coefficients(
                coefficients, state
            )
        elif distributed:
            lowered = sharding._lower_coefficients(coefficients, layout)
            coefficients = sharding.place_tree(program, lowered)
        state = split(state)
        sources = program.sources
        if source_amplitudes is not None:
            amplitudes = jnp.asarray(source_amplitudes)
            if amplitudes.shape != (source_count,):
                raise ValueError(f"source_amplitudes must have shape {(source_count,)}")
            sources = tuple(
                replace(spec, coeff=spec.coeff * amplitudes[spec.source_index])
                for spec in sources
            )
        ctx = replace(context, source_batches=compiled_source_batches(sources))
        origin, initial_step = state.t, state.current_step

        def step(carry, _):
            elapsed = (carry.current_step - initial_step + 1).astype(jnp.float32)
            return forward_step(
                carry,
                ctx=ctx,
                coeffs=coefficients,
                program=program,
                update_kernel=kernel,
                observation_time=origin + elapsed * ctx.dt_scalar,
            ), None

        regional = (
            _regional_sources(coefficients, region)
            if region is not None and interval and native_step is not None
            else None
        )

        def advance(carry, count, offset):
            if native_step is not None:
                graph = native_step.for_steps(count) if interval else native_step
                return graph(
                    carry, regional() if regional else coefficients, ctx, origin, offset
                )
            return jax.lax.scan(step, carry, None, length=count)[0]

        if interval and native_step is None:
            advance = jax.checkpoint(advance, static_argnums=(1,), prevent_cse=False)
        stride = interval or (1 if native_step is not None else cfg.num_steps)
        if not groups:
            return assemble(
                execute._bounded_steps(state, cfg.num_steps, stride, advance)
            )

        replay = advance
        for width in groups:
            group = _checkpoint_group(replay, stride)
            replay = jax.checkpoint(group, static_argnums=(1,), prevent_cse=False)
            stride *= width
        # The final group is already live when the reverse sweep starts.
        # Save its inner boundaries directly to avoid replaying it twice.
        start = ((cfg.num_steps - 1) // stride) * stride
        state = execute._bounded_steps(state, start, stride, replay)
        return assemble(group(state, cfg.num_steps - start, jnp.int32(start)))

    return jax.jit(run), _execution_plan(
        cfg, interval, distributed, native_step, group_size
    )


def _execution_plan(cfg, interval, distributed, native_step, group_size):
    plan = {
        "backend": cfg.backend,
        "metric": cfg.metric_kind,
        "checkpoint_interval": interval,
        "checkpoint_group_size": group_size,
    }
    if distributed or cfg.backend == "jax":
        plan.update(
            forward="jax_scan" if cfg.backend == "jax" else "cuda_phases",
            reverse="distributed_jax_vjp" if distributed else "jax_vjp",
        )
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
    return MappingProxyType(plan)


def _initial_state(program, t0):
    state = initial_program_state(program, t=t0, current_step=0)
    if program.sharding.layout.enabled:
        return execute._place_state(program, state)
    return state


class DifferentiableSimulation:
    """Reusable FDTD function with dynamic materials and JAX-native outputs.

    Construct through ``simulation.differentiable(...)`` outside transformations.
    Call with a cell-centered relative-permittivity array or a tuple of three
    arrays on Ex/Ey/Ez supports. ``None`` preserves the compiled materials.
    Conductivity accepts the same layouts, in S/m. Geometry, boundaries, time
    grid, source profiles, and monitor definitions remain fixed.
    """

    def __init__(
        self,
        program: CompiledProgram,
        *,
        t0=0.0,
        checkpoint_interval=None,
        checkpoint_group_size=1,
    ):
        self.program = program
        self._fixed_lossless_e = tuple(
            program.sharding.layout.enabled
            or not any_nonzero(getattr(program.grid, f"sig_{axis}"))
            for axis in "xyz"
        )
        self.run_coefficients, self._execution_plan = _build_differentiable_scan(
            program, checkpoint_interval, checkpoint_group_size
        )
        self.initial_state = _initial_state(program, t0)
        self._run = jax.jit(self._advance)

    @property
    def execution_plan(self):
        """Report forward dispatch and the VJP selected for each input class."""
        return self._execution_plan

    def prepare_permittivity(self, values):
        """Place scalar or host cell parameters before applying ``jit``/``grad``.

        Distributed arrays include storage padding; returned material gradients
        use the same placement and have zero sensitivity in that padding.
        """
        program = self.program
        distributed = program.sharding.layout.enabled
        if isinstance(values, tuple):
            if len(values) != 3:
                raise ValueError("Yee materials require three component arrays")
            if distributed:
                return sharding._place_electric(program, values)
            return tuple(map(_as_material, values))
        if not distributed:
            return _as_material(values)
        if not isinstance(values, jax.Array):
            values = np.asarray(values, dtype=np.float32)
        return placement.place_parameter(program, values)

    def _sample(self, values, components):
        program = self.program
        if program.sharding.layout.enabled:
            sample = partial(placement.sample_material, program)
        elif program.config.backend == "metal":
            from .metal.adjoint import sample_permittivity as sample
        elif program.config.is_3d:
            sample = sample_voxel_grid_at_component_3d
        else:
            sample = partial(
                sample_voxel_grid_at_component_2d,
                plane="xy",
                polarization=program.grid.polarization_2d,
            )
        return tuple(sample(values, component) for component in components)

    def _cells(self, value):
        shape = self.program.grid.permittivity.shape
        cells = _as_material(value)
        if cells.ndim and cells.shape != shape:
            raise ValueError(f"Cell material shape must be {shape}")
        return jnp.broadcast_to(cells, shape)

    def _electric_material(self, value, prefix):
        grid, layout = self.program.grid, self.program.sharding.layout
        if value is None:
            return tuple(map(jnp.asarray, _fixed_electric(self.program, prefix)))
        if isinstance(value, tuple):
            if len(value) != 3:
                raise ValueError(
                    "Yee materials require a tuple of three component arrays"
                )
            values = tuple(map(_as_material, value))
            shapes = tuple(
                layout.padded_shapes["E" + a]
                if layout.enabled
                else getattr(grid, f"{prefix}_{a}").shape
                for a in "xyz"
            )
            if tuple(x.shape for x in values) != shapes:
                raise ValueError(f"Yee material component shapes must be {shapes}")
            return values
        if prefix == "eps" and grid.material_grid.uses_direct_yee_materials:
            raise ValueError(
                "This grid has directly rasterized Yee materials; supply an Ex/Ey/Ez tuple to preserve its material sampling"
            )
        cells = _as_material(value) if layout.enabled else self._cells(value)
        return self._sample(cells, ("Ex", "Ey", "Ez"))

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
        layout = program.sharding.layout
        if program.config.backend == "metal":
            if conductivity is not None:
                raise ValueError("Metal autodiff requires fixed zero conductivity")
            x, y, z = self._electric_material(permittivity, "eps")
            return base._replace(
                e_permittivity_x=x, e_permittivity_y=y, e_permittivity_z=z
            )
        if layout.enabled and conductivity is not None:
            raise ValueError("Sharded autodiff supports fixed zero conductivity only")
        if (
            permittivity is not None or conductivity is not None
        ) and base.e_inverse_offdiagonal.size:
            raise ValueError(
                "Full-tensor material optimization requires dynamic inverse tensor "
                "coefficients through run_coefficients"
            )
        eps = self._electric_material(permittivity, "eps")
        if layout.enabled:
            return placement.lossless_coefficients(program, eps)
        updates = {}
        h_sigma = tuple(getattr(grid, f"sigma_m_h{axis}") for axis in "xyz")
        if conductivity is not None and not isinstance(conductivity, tuple):
            cell_sigma = self._cells(conductivity)
            total_sigma, sponge_sigma = _material_conductivities(
                replace(grid, conductivity=cell_sigma)
            )
            sig = self._sample(total_sigma, ("Ex", "Ey", "Ez"))
            if grid.has_pml and not grid.has_cpml:
                sigma_m = sponge_sigma * grid.permeability * (MU_0 / EPS_0)
                h_sigma = self._sample(sigma_m, ("Hx", "Hy", "Hz"))
        else:
            sig = self._electric_material(conductivity, "sig")
        anisotropic = getattr(program.dispersion, "anisotropic", None)
        diagonal_mu = grid.material_grid.uses_magnetic_tensors and (
            anisotropic is None or anisotropic.magnetic is None
        )
        for axis, epsilon, sigma, magnetic_sigma, fixed_lossless in zip(
            "xyz", eps, sig, h_sigma, self._fixed_lossless_e, strict=True
        ):
            lossless = conductivity is None and fixed_lossless
            updates[f"e_decay_{axis}"], updates[f"e_source_{axis}"] = _electric_pair(
                grid, axis, sigma, epsilon, dt, lossless=lossless
            )
            mu = getattr(grid, f"mu_h{axis}") if diagonal_mu else 1.0
            h_decay, h_source = kernels.precompute_h_update_coefficients(
                magnetic_sigma / mu, dt
            )
            updates[f"e_conductivity_{axis}"] = sigma
            updates[f"e_permittivity_{axis}"] = epsilon
            updates[f"h_decay_{axis}"] = h_decay
            updates[f"h_source_{axis}"] = h_source / mu
            updates[f"h_sigma_m_{axis}"] = magnetic_sigma
        return base._replace(**updates)

    def _advance(self, permittivity, conductivity, state, source_amplitudes):
        coefficients = self.coefficients(permittivity, conductivity=conductivity)
        return self.run_coefficients(state, coefficients, source_amplitudes)

    def bind_permittivity_region(self, region):
        """Return a run function accepting only a trainable (z, y, x) voxel box.

        Pass three unit-stride slices, then call the result with a permittivity
        array of that shape. Other cells keep their original permittivity.
        For lossless CUDA runs with fixed sources and clock, the forward pass
        can save local curls including the Yee interpolation halo. Storage grows
        with box volume and steps. Use checkpoint groups to limit this history.
        """
        program = self.program
        if program.config.backend == "metal":
            raise ValueError(
                "Use the Metal solver's built-in regional gradient support"
            )
        if not program.config.is_3d or program.sharding.layout.enabled:
            raise ValueError("A permittivity region requires a single 3D grid")
        if program.grid.material_grid.uses_direct_yee_materials:
            raise ValueError("A permittivity region requires cell-centered materials")
        base = self._cells(program.grid.material_grid.permittivity)
        if (
            not isinstance(region, tuple)
            or len(region) != 3
            or not all(isinstance(s, slice) and s.step in (None, 1) for s in region)
        ):
            raise ValueError("Expected three unit-stride slices in (z, y, x) order")
        bounds = tuple(s.indices(n) for s, n in zip(region, base.shape, strict=True))
        origin = tuple(lo for lo, _, _ in bounds)
        shape = tuple(hi - lo for lo, hi, _ in bounds)
        if min(shape) <= 0:
            raise ValueError("The permittivity region must be nonempty")
        # Cell-to-E interpolation uses the upper node on each transverse axis.
        shapes = tuple(
            tuple(n + (i != axis) for i, n in enumerate(shape)) for axis in (2, 1, 0)
        )
        plan = self.execution_plan
        run, _ = _build_differentiable_scan(
            program,
            plan["checkpoint_interval"],
            plan["checkpoint_group_size"],
            (origin, shapes),
        )

        def advance(values, *, state=None, source_amplitudes=None):
            cells = _as_material(values)
            if cells.shape != shape:
                raise ValueError(f"Expected regional permittivity shape {shape}")
            epsilon = base.at[region].set(cells)
            return run(
                self.initial_state if state is None else state,
                self.coefficients(epsilon),
                source_amplitudes,
            )

        return jax.jit(advance)

    def _monitor(self, monitor):
        key = "name" if isinstance(monitor, str) else "monitor_index"
        for spec in self.program.monitors:
            if getattr(spec, key) != monitor:
                continue
            if not spec.dft_enabled or spec.freq_count <= 0:
                raise ValueError("The selected monitor has no frequency-domain fields")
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
        values = spec.complex_dft(state)
        weights = state.dft_weight_sum[spec.dft_weight_slice]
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
