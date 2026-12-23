"""Native timestep primals with the exact, existing streamed/JAX transpose.

The linearization substitutes already computed post-source fields. Phase VJPs
need only their inputs; additive sources and field DFTs are linear in fields.
Consequently the unused forward phase launches disappear from the backward HLO.
"""

from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.core import Tracer

from beamz.devices.monitors.compiler import vector_dft_only
from beamz.devices.sources.compiler import BatchedSlabGroup
from beamz.simulation.backend import _env_enabled, _load_extension
from beamz.simulation.cuda.runtime import (
    _DFT,
    _EMPTY,
    _FIELDS,
    _materialize_cotangents,
    _uniform_cpml_thickness,
    pack_dft_monitors,
    record_region_steps,
    replay_source_group_steps,
    reverse_material_step,
    run_program_steps,
    run_source_group_steps,
)
from beamz.simulation.execute import compiled_source_batches, forward_step
from beamz.simulation.observe import update_monitors

_E_SOURCE = tuple(f"e_source_{axis}" for axis in "xyz")
_E_DECAY = tuple(f"e_decay_{axis}" for axis in "xyz")
_LOSS_COLUMNS = _E_SOURCE + _E_DECAY
_NATIVE_COEFFICIENTS = frozenset(
    f"{phase}_{kind}_{axis}"
    for phase in "eh"
    for kind in ("decay", "source")
    for axis in "xyz"
)


def _native_primals(primals):
    """Only inexact inputs read by the native step can have active columns."""
    values = jax.tree.map(lambda primal: primal.value, primals)
    state, coeffs, sources, clock = jax.tree.map(
        lambda primal: (
            bool(primal.perturbed) and jnp.issubdtype(primal.value.dtype, jnp.inexact)
        ),
        primals,
    )
    coeffs = coeffs._replace(
        **{name: False for name in coeffs._fields if name not in _NATIVE_COEFFICIENTS}
    )
    return values, (state, coeffs, sources, clock)


def _active_coefficients(flags):
    return {name for name, active in flags._asdict().items() if active}


def _dense(state, coeffs, columns):
    return all(
        getattr(coeffs, name).shape == getattr(state, "e" + name[-1]).shape
        for name in columns
    )


def _material_columns(inputs, flags, decay_replay):
    if any(jax.tree.leaves(flags[2:])):
        return ()
    active = _active_coefficients(flags[1])
    if active.issubset(_E_SOURCE):
        return _E_SOURCE
    if decay_replay and active == set(_LOSS_COLUMNS):
        return _LOSS_COLUMNS if _dense(inputs[0], inputs[1], _LOSS_COLUMNS) else ()
    return ()


def _replay_steps(advance, inputs, indices, *, save_fields=False):
    state, coeffs, sources, (origin, offset) = inputs

    def replay(carry, index):
        updated = advance((carry, coeffs, sources, (origin, offset + index)))
        frame = (updated[3:6], carry.cpml_psi_e_terms) if save_fields else None
        return updated, frame

    return jax.lax.scan(replay, state, indices)


def _save_curl(state, coeffs, steps, axes):
    if not all(axes) or not _dense(state, coeffs, _E_SOURCE):
        return False
    # A curl frame displaces an H/psi frame. H/psi still need a scratch
    # frame while the electric update records the curl.
    electric = sum(field.size for field in state[:3])
    magnetic = sum(field.size for field in (*state[3:6], *state.cpml_psi_e_terms))
    return steps * electric + magnetic < steps * magnetic


def _step_residuals(values, flags, out):
    # Save only the nonlinear primal factors needed by an active column.
    # DFT state enters linearly. Coefficient gradients use old fields and
    # corresponding CPML state. Only clock derivatives require post-E.
    old, coeffs, sources, clock = values
    active = _active_coefficients(flags[1])
    discard: set[str] = set(_DFT)
    if not any(name.startswith("h_source_") for name in active):
        discard.add("cpml_psi_h_terms")
        if active.isdisjoint(_E_DECAY):
            discard.update(_FIELDS[3:])
    electric_source = not active.isdisjoint(_E_SOURCE)
    if not electric_source:
        discard.add("cpml_psi_e_terms")
    discard.update("h" + axis for axis in "xyz" if f"h_decay_{axis}" not in active)
    saved = old._replace(
        **{key: jax.tree.map(jnp.zeros_like, getattr(old, key)) for key in discard}
    )
    post = _FIELDS if flags[3][0] else _FIELDS[:3] if electric_source else ()
    known = jax.tree.map(jnp.zeros_like, out)._replace(
        **{key: getattr(out, key) for key in post}
    )
    return (saved, coeffs, sources, clock), known


@jax.tree_util.register_static
@dataclass(frozen=True)
class _Columns:
    flags: tuple[bool, ...]

    def pullback(self, replay, inputs, cotangents):
        """Replay with active leaves only and scatter gradients into the input tree."""
        flags = jax.tree.structure(inputs).unflatten(self.flags)
        active = jax.tree.map(_active_leaf, flags, inputs)

        def linearize(variables):
            arguments = jax.tree.map(
                lambda value, var: jax.lax.stop_gradient(value) if var is None else var,
                inputs,
                variables,
            )
            return replay(*arguments)

        _, transpose = jax.vjp(linearize, active)
        return transpose(_materialize_cotangents(cotangents))[0]


def _active_leaf(active, value):
    return value if active else None


@dataclass(frozen=True)
class _NativeStepper:
    step: Callable[..., Any]
    chunk_factory: Callable[[int], Callable[..., Any]]
    replay: str
    transpose: str
    compact_transpose: bool
    batch_dft_phases: bool
    curl_replay: bool
    decay_replay: bool

    def __call__(self, *arguments):
        return self.step(*arguments)

    def for_steps(self, nsteps):
        return self.chunk_factory(nsteps)


def _supports_native_graph(program, context, batches):
    return (
        context.config.backend == "cuda_streamed"
        and not jax.config.read("jax_enable_x64")
        and not any(rest for _group, rest in batches.values())
        and all(map(vector_dft_only, program.monitors))
    )


def _native_vjp(
    advance, observe, linear_step, material_backward, decay_replay, record_region
):
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def native(steps, inputs):
        return advance(inputs, 1 if steps is None else steps)

    def forward(steps, primals):
        values, flags = _native_primals(primals)
        columns = _Columns(tuple(jax.tree.leaves(flags)))
        if steps is not None:
            if (
                record_region
                and _active_coefficients(flags[1]) == set(_E_SOURCE)
                and not any(jax.tree.leaves(flags[2:]))
                and _dense(values[0], values[1], _E_SOURCE)
            ):
                out, curls = advance(values, steps, record=True)
                return out, (values, curls, columns)
            return advance(values, steps), (values, None, columns)
        # Keep observation arithmetic outside the opaque FFI during tape replay.
        # It is linear in accumulated DFT state; XLA can remove its unused
        # primals while retaining the exact source/monitor transpose.
        out = advance(values, observe=False)
        out = observe(out, values[0].current_step, out.t)
        saved, known = _step_residuals(values, flags, out)
        return out, (saved, known, columns)

    def backward(steps, residuals, cotangents):
        inputs, known, columns = residuals
        if steps is None:
            replay = partial(linear_step, known)
        else:
            flags = jax.tree.structure(inputs).unflatten(columns.flags)
            material = _material_columns(inputs, flags, decay_replay)
            if material:
                return (
                    material_backward(
                        inputs, cotangents, flags, steps, material, known
                    ),
                )

            def replay(*values):
                indices = jnp.arange(steps, dtype=jnp.int32)
                return _replay_steps(partial(native, None), values, indices)[0]

        return (columns.pullback(replay, inputs, cotangents),)

    native.defvjp(forward, backward, symbolic_zeros=True)
    return native


def build_native_step(
    program, context, update_kernel, split_dft, pack_dft, region=None
):
    """Return a differentiable native step, or None for unsupported recorders."""
    batches = compiled_source_batches(program.sources)
    if not _supports_native_graph(program, context, batches):
        return None
    templates = {
        key: (group.starts_tuple, group.max_sizes, group.n) if group is not None else ()
        for key, (group, _) in batches.items()
    }
    packed_monitors = pack_dft_monitors(program.monitors) if program.monitors else None
    module = _load_extension() if context.config.cuda_program_target is None else None

    def compiled(feature):
        return getattr(module, "compiled_adjoint_" + feature, False)

    native_replay = compiled("replay") and (
        compiled("general_replay")
        or not context.boundary.cpml.enabled
        or _uniform_cpml_thickness(context) > 0
    )
    local_region = region is not None and compiled("local_region")
    inplace_h = (
        local_region
        and context.config.metric_kind == "isotropic_uniform"
        and not context.boundary.cpml.metallic_edges
        and _uniform_cpml_thickness(context) > 0
        # The region binding fixes magnetic loss and permeability.
        and not program.grid.material_grid.uses_magnetic_tensors
        and all(
            not isinstance(sigma, Tracer)
            and jnp.shape(sigma) == ()
            and float(sigma) == 0
            for sigma in (getattr(program.grid, f"sigma_m_h{a}") for a in "xyz")
        )
    )
    batch_dft_phases = compiled("batched_dft")
    native_transpose = compiled("chunk")
    curl_replay = (
        native_replay
        and native_transpose
        and compiled("curl_replay")
        and _env_enabled("BEAMZ_CUDA_ADJOINT_CURL_REPLAY", default=True)
    )
    decay_replay = curl_replay and compiled("decay_replay")

    def restore_context(values: tuple[tuple[jax.Array, jax.Array, jax.Array], ...]):
        iterator = iter(values)
        groups = tuple(
            BatchedSlabGroup(*next(iterator), *metadata) if metadata else None
            for metadata in templates.values()
        )
        pairs = zip(templates, groups, strict=True)
        restored = {key: (group, ()) for key, group in pairs}
        return replace(context, source_batches=restored), groups

    def timestamp(clock: tuple, steps):
        origin, offset = clock
        return origin + (offset + steps).astype(jnp.float32) * context.dt_scalar

    def observe(state, index, time):
        return update_monitors(
            program, state, index, time, context.dt_scalar, *state[:6]
        )

    def timing(clock):
        return dict(
            observation_origin=clock[0],
            observation_step_offset=clock[1],
            batch_dft_phases=batch_dft_phases,
        )

    def native_forward(inputs, nsteps=1, *, observe=True, record=False):
        state, coeffs, sources, clock = inputs
        ctx, groups = restore_context(sources)
        packed = pack_dft(state) if observe else state
        if record:
            out, curls = record_region_steps(
                packed, ctx, coeffs, groups, packed_monitors, nsteps, clock, region
            )
        elif observe and packed_monitors is not None:
            out = run_program_steps(
                packed, ctx, coeffs, groups, packed_monitors, nsteps, **timing(clock)
            )
        else:
            out = run_source_group_steps(packed, ctx, coeffs, groups, nsteps)
        out = out._replace(
            t=timestamp(clock, nsteps),
            current_step=state.current_step + jnp.int32(nsteps),
        )
        if record:
            return split_dft(out), curls
        return split_dft(out) if observe else out

    def linear_step(known, state, coeffs, sources, clock):
        return forward_step(
            state,
            ctx=restore_context(sources)[0],
            coeffs=coeffs,
            program=program,
            update_kernel=update_kernel,
            known_fields=known,
            observation_time=timestamp(clock, 1),
        )

    def material_backward(inputs, cotangents, flags, nsteps, material_columns, curls):
        state, coeffs, sources, clock = inputs
        ctx, groups = restore_context(sources)
        axes = tuple(getattr(flags[1], name) for name in _E_SOURCE)
        initial_step = state.current_step
        indices = jnp.arange(nsteps, dtype=jnp.int32)
        record_curl, old_e, tape = False, (), None
        # A fixed-coefficient Jacobian is linear and needs no trajectory.
        if curls is not None:
            record_curl = True
            tape = curls, (_EMPTY,) * len(state.cpml_psi_e_terms)
        elif any(axes) and native_replay:
            record_decay = material_columns == _LOSS_COLUMNS
            record_curl = record_decay or (
                curl_replay and _save_curl(state, coeffs, nsteps, axes)
            )
            magnetic, psi, old_e = replay_source_group_steps(
                state,
                ctx,
                coeffs,
                groups,
                nsteps,
                record_curl=record_curl,
                record_decay=record_decay,
            )
            tape = magnetic, psi
        elif any(axes):
            advance = partial(native_forward, observe=False)
            _, tape = _replay_steps(advance, inputs, indices, save_fields=True)
        origin = region[0] if region is not None and curls is not None else None
        if local_region and curls is not None:
            gradients = tuple(jnp.zeros(v.shape[1:], v.dtype) for v in curls)
        else:
            gradients = tuple(
                jnp.zeros_like(getattr(coeffs, name))
                if getattr(flags[1], name)
                else _EMPTY
                for name in material_columns
            )
        dy = _materialize_cotangents(cotangents)
        # Native ping-pong banks carry CPML adjoints outside the observation VJP.
        psi = (*dy.cpml_psi_h_terms, *dy.cpml_psi_e_terms)
        banks = tuple(jnp.stack((v, jnp.zeros_like(v))) for v in psi)
        dy = dy._replace(
            cpml_psi_h_terms=jax.tree.map(jnp.zeros_like, state.cpml_psi_h_terms),
            cpml_psi_e_terms=jax.tree.map(jnp.zeros_like, state.cpml_psi_e_terms),
        )

        def reverse(carry, frame, iteration, **options):
            seed, accumulated, buffers = carry
            known_h, old_psi_e = frame or (
                (_EMPTY,) * 3,
                (_EMPTY,) * len(state.cpml_psi_e_terms),
            )
            return reverse_material_step(
                seed,
                known_h,
                old_psi_e,
                ctx,
                coeffs,
                accumulated,
                axes,
                buffers,
                iteration,
                **options,
            )

        def transpose(carry, record):
            seed, accumulated, buffers = carry
            index, frame = record
            time = timestamp(clock, index + 1)
            # Only vector DFT recorders enter this path; their field Jacobian
            # is independent of the numeric field and accumulator primals.
            sample = partial(observe, index=initial_step + index, time=time)
            seed = jax.vjp(sample, state)[1](seed)[0]
            iteration = jnp.int32(nsteps - 1) - index
            return reverse((seed, accumulated, buffers), frame, iteration), None

        if native_transpose:
            packed = pack_dft(dy)._replace(current_step=initial_step)
            state_gradient, material_gradient, final_banks = reverse(
                (packed, gradients, banks),
                tape,
                indices,
                packed_monitors=packed_monitors,
                saved_curl=record_curl,
                inplace_h=inplace_h and origin is not None,
                curl_origin=origin,
                old_e=old_e,
                **timing(clock),
            )
            state_gradient = split_dft(state_gradient)
        else:
            result, _ = jax.lax.scan(
                transpose, (dy, gradients, banks), (indices, tape), reverse=True
            )
            state_gradient, material_gradient, final_banks = result
        nterms = len(state.cpml_psi_h_terms)
        final_psi = tuple(value[nsteps & 1] for value in final_banks)
        state_gradient = state_gradient._replace(
            t=None,
            current_step=None,
            cpml_psi_h_terms=final_psi[:nterms],
            cpml_psi_e_terms=final_psi[nterms:],
        )
        if local_region and origin is not None:

            def expand(name, g):
                shape = getattr(coeffs, name).shape
                axes = zip(origin, shape, g.shape, strict=True)
                return jnp.pad(g, tuple((lo, n - lo - m) for lo, n, m in axes))

            material_gradient = tuple(map(expand, material_columns, material_gradient))
        columns = dict(zip(material_columns, material_gradient, strict=True))
        result = state_gradient, coeffs._replace(**columns), sources, clock
        return jax.tree.map(_active_leaf, flags, result)

    native = _native_vjp(
        native_forward,
        observe,
        linear_step,
        material_backward,
        decay_replay,
        region is not None and curl_replay and compiled("region"),
    )

    def run(
        steps, state, coefficients, ctx, observation_origin, observation_step_offset
    ):
        clock = observation_origin, observation_step_offset
        sources = tuple(
            (group.waveforms, group.coeffs, group.starts)
            for key in templates
            if (group := ctx.source_batches[key][0]) is not None
        )
        return native(steps, (state, coefficients, sources, clock))

    return _NativeStepper(
        partial(run, None),
        lambda count: partial(run, count),
        "native_direct_tape" if native_replay else "per_step_scan",
        "native_chunk" if native_transpose else "per_step_scan",
        native_transpose and compiled("compact"),
        batch_dft_phases and packed_monitors is not None,
        curl_replay,
        decay_replay,
    )
