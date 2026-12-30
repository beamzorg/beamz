"""First-order discrete Yee/CPML transpose for lossless material design.

JAX owns the density transform, material sampling and objective. Each callback
owns its Metal buffers. Only arrays cross the JAX boundary, so overlapping
evaluations and repeated pullbacks never depend on a previous GPU session.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from math import prod
from types import MappingProxyType
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray

from beamz.const import EPS_0
from beamz.lattice import _sample_yee_axes, component_shape_3d

from . import MetalStepper, _Defines, _literal, _region, _slabs, _sources, _zero_fields

try:
    from jax.experimental.buffer_callback import buffer_callback
except ImportError:  # Older JAX releases
    buffer_callback = None


def _callback(func, spec, *args, checkpoints=False):
    """Borrow JAX CPU inputs for one synchronous call. Never mutate residuals."""
    if buffer_callback is None or jax.default_backend() != "cpu":
        return jax.pure_callback(func, spec, *args, vmap_method="sequential")

    def write(ctx, out, *xs):
        inputs = jax.tree.map(np.asarray, xs)
        if checkpoints:
            # Write packed checkpoints straight into the JAX result allocation.
            out, history = out
            result = func(*inputs, saved=np.asarray(history))
        else:
            result = func(*inputs)
        jax.tree.map(lambda dst, src: np.copyto(np.asarray(dst), src), out, result)

    return buffer_callback(write, spec, vmap_method="sequential")(*args)


def sample_permittivity(cells, component):
    """Keep contiguous plane gathers, avoid strided scatter-adds in their VJP."""
    nz, ny, nx = component_shape_3d(component, cells.shape)
    values = _sample_yee_axes(cells, component, [np.arange(nz, dtype=np.int32)], jnp)
    # Duplicate endpoints before averaging to match clipped Yee neighbors.
    for axis, length in ((1, ny), (2, nx)):
        if length == values.shape[axis]:
            continue
        take = partial(jax.lax.slice_in_dim, axis=axis)
        padded = jnp.concatenate(
            (take(values, 0, 1), values, take(values, -1, None)), axis=axis
        )
        values = 0.5 * (take(padded, 0, -1) + take(padded, 1, None))
    return values


def _bounds(shape, mask):
    if mask is None:
        return (0, 0, 0), shape
    # Each design cell touches at most the next Yee site along each axis.
    indices = np.nonzero(mask)
    start = tuple(int(i.min()) for i in indices)
    size = tuple(int(i.max() - i.min()) + 2 for i in indices)
    return start, size


def _material_box(program, origin, size) -> tuple[tuple[slice, ...], _Defines]:
    """Include the trainable Yee sites and all fixed contrasts to the background."""
    background = np.float32(program.grid.eps_x[0, 0, 0])
    low = np.array(origin)
    high = low + size
    for axis in "xyz":
        contrast = np.asarray(getattr(program.grid, "eps_" + axis)) != background
        for i, axes in enumerate(((1, 2), (0, 2), (0, 1))):
            used = np.flatnonzero(contrast.any(axis=axes))
            if used.size:
                low[i] = min(low[i], used[0])
                high[i] = max(high[i], used[-1] + 1)
    region = tuple(slice(int(lo), int(hi)) for lo, hi in zip(low, high, strict=True))
    scale = np.float32(program.config.dt) / np.float32(EPS_0)
    return region, dict(
        MAT_ORIGIN=",".join(map(str, low[::-1])),
        BACKGROUND=_literal(scale * np.reciprocal(background)),
    )


def _source_bounds(program):
    if not program.sources or any(s.slab_starts is None for s in program.sources):
        return {}
    starts = np.asarray([s.slab_starts for s in program.sources])
    ends = starts + np.asarray([s.coeff.shape for s in program.sources]) - 1
    return dict(
        SOURCE_MIN=",".join(map(str, starts.min(axis=0)[::-1])),
        SOURCE_MAX=",".join(map(str, ends.max(axis=0)[::-1])),
    )


def _concrete(g):
    if isinstance(g, jax.custom_derivatives.SymbolicZero):
        array = cast(ShapedArray, g.aval)
        return jnp.zeros(array.shape, array.dtype)
    return g


def _prepare_reverse(stepper):
    session = stepper.session
    ops = session.commands
    # The transpose has the same spatial dependencies as the forward sweep.
    # Reuse its strips and fused tiles, replacing the forward pipeline IDs.
    kernels = ops[:, 0]
    if len(stepper.samples):
        points, samples = stepper.points, stepper.samples
        rows = np.repeat(
            np.arange(len(points), dtype=np.uint32), points[:, 1] - points[:, 0]
        )
        order = np.argsort(samples[:, 0], kind="stable")
        # Group all interpolation taps for each destination, avoiding atomics.
        addresses = samples[order, 0]
        ends = np.flatnonzero(np.r_[addresses[:-1] != addresses[1:], True])
        session.upload(np.column_stack((addresses[ends], ends + 1)), np.uint32)
        session.upload(np.column_stack((rows[order], samples[order, 1])))
        ops[kernels == 3, 1] = len(ends)
    # Forward pipeline order is H, E, source (absent), DFT, fused.
    kernels[:] = np.array([5, 6, 0, 7, 8], np.uint32)[kernels]


def _values(stepper):
    h, e = stepper.memories
    return (*stepper.fields, tuple(h), tuple(e))


def _replay(primal, reverse, history, steps, stride):
    """Restore the next checkpoint while Metal reads the current curl tape."""

    def restore(start):
        if start:
            row = history[start // stride - 1]
            split = primal.packed.size
            primal.packed.ravel()[:] = row[:split]
            primal.memory.ravel()[:] = row[split:]
        else:
            primal.packed.fill(0)
            primal.memory.fill(0)
            if not primal.empty:
                for dst, src in zip(
                    jax.tree.leaves(_values(primal)),
                    jax.tree.leaves(primal.initial[:8]),
                    strict=True,
                ):
                    dst[...] = src

    # Only replay touches the primal fields and CPML. Join before reusing
    # either those buffers or the shared tape, including on callback failure.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for start in reversed(range(0, steps, stride)):
            n = min(stride, steps - start)
            if pending is None:
                restore(start)
            else:
                pending.result()
            primal.session.run(primal._completed + start, n)
            if start:
                pending = pool.submit(restore, start - stride)
            reverse.run(steps - start - n, n)


def _spec(values):
    return jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), values)


def build_metal_scan(program, interval, mask=None, *, automatic=False, spectral=False):
    """Retain local curls for topology, or replay bounded chunks for full grids."""
    cfg = program.config
    shape = tuple(n + 1 for n in program.grid.permittivity.shape)
    origin, size = _bounds(shape, mask)
    region, material = (
        ((), {}) if mask is None else _material_box(program, origin, size)
    )
    gradient_shape = tuple(s.stop - s.start for s in region) or shape
    reach = _source_bounds(program)
    steps = cfg.num_steps
    from .planning import memory_budget, tape_plan

    _, slots, _ = _slabs(program, shape, {})
    from .hybrid import requires_hybrid

    if (
        cfg.metric_kind != "isotropic_uniform"
        or requires_hybrid(program)
        or any(
            np.any(getattr(program.coefficients, "e_conductivity_" + axis))
            for axis in "xyz"
        )
    ):
        raise ValueError(
            "Metal differentiation requires lossless scalar uniform 3D without periodic or dispersive media"
        )
    if spectral:
        plan = dict(
            material_tape="spectral_dft",
            checkpoint_interval=None,
            tape_bytes=0,
            checkpoint_bytes=0,
            memory_budget_bytes=memory_budget(),
            estimated_peak_bytes=96 * prod(shape) + 24 * slots,
        )
    else:
        plan = tape_plan(
            steps,
            prod(shape),
            slots,
            prod(size),
            interval,
            automatic=automatic,
            local=mask is not None,
            budget=memory_budget(),
        )
    replay = plan["material_tape"] == "replay"
    stride = cast(int, plan["checkpoint_interval"]) if replay else steps
    checkpoints = range(stride, steps, stride)
    tape_shape = (stride, *size, 3)
    tape: _Defines = dict(
        TAPE_STEPS=stride,
        REVERSE_STEPS=steps,
        TAPE_ORIGIN=",".join(map(str, origin[::-1])),
        TAPE_SHAPE=",".join(map(str, size[::-1])),
    )
    if replay:
        # Store contiguous packed snapshots to avoid a gather per Yee component.
        history_shape = (len(checkpoints), 6 * prod(shape) + 2 * slots)
    else:
        history_shape = tape_shape

    # Fixed additive sources have an identity state Jacobian. Only replay
    # needs their waveforms. The reverse pass injects monitor cotangents.
    transpose = replace(program, sources=())
    sources = lru_cache(maxsize=1)(partial(_sources, program, shape))

    def prepare(
        plan,
        state,
        scales,
        sweep="forward",
        *,
        prune=False,
        zero_seed=False,
        reverse=None,
    ):
        defines = material | tape
        if prune:
            defines.update(reach)
        stepper = MetalStepper(
            plan,
            state,
            scales=scales,
            defines=defines,
            sweep=sweep,
            zero_seed=zero_seed,
            source_plan=sources if plan is program else None,
            reverse=reverse,
        )
        session = stepper.session
        if session.tiles is None:
            # Slot 13 is reserved for the fused tile origins.
            session.allocate((0,))
        return stepper

    def forward(state, scales, *, record, saved=None):
        if record and not replay:
            stepper = prepare(program, state, scales)
            history = stepper.session.allocate(tape_shape)
        else:
            stepper = MetalStepper(
                program, state, scales=scales, defines=material, source_plan=sources
            )
            history = ()
        session = stepper.session
        first = stepper._completed
        if record and replay:
            history = np.empty(history_shape, np.float32) if saved is None else saved
            fields = stepper.packed.ravel()
            for row in history:
                session.run(first, stride)
                row[: fields.size] = fields
                row[fields.size :] = stepper.memory.ravel()
                first += stride
        session.run(first, stepper._stop - first)
        values = dict(zip(state._fields[:8], _values(stepper), strict=True))
        out = state._replace(
            **values,
            dft_vec_re=stepper.dft[:, 0],
            dft_vec_im=stepper.dft[:, 1],
            dft_weight_sum=stepper.weights,
            current_step=np.int32(stepper._stop),
            t=np.float32(state.t) + np.float32(steps) * np.float32(cfg.dt),
        )
        return out if saved is not None else (out, history)

    def reverse(state, scales, history, fields, re, im, *, want_state):
        # Monitor-only pullbacks reuse state for shapes. The fresh Metal
        # fields and CPML buffers stay zero even for a nonzero primal state.
        seed = state._replace(dft_vec_re=re, dft_vec_im=im)
        if fields:
            seed = seed._replace(**dict(zip(state._fields[:8], fields, strict=True)))
        # Outside the causal cone of the sources all primal curls vanish.
        # State derivatives can still be nonzero there, so they need a full sweep.
        dense = os.getenv("BEAMZ_METAL_SCHEDULE") == "dense"
        prune = not want_state and bool(reach) and not dense and _zero_fields(state)
        stepper = prepare(
            transpose, seed, scales, "reverse", prune=prune, zero_seed=not fields
        )
        session = stepper.session
        history = np.asarray(history)
        if replay:
            primal = prepare(
                program, state, scales, "replay", zero_seed=prune, reverse=stepper
            )
            # Replay writes one chunk of curls directly into reverse buffer 14.
            session.allocate_replay(tape_shape)
            primal.session.buffers.append(session.buffers[14])
        else:
            session.upload(history)
        gradient = session.allocate((*gradient_shape, 3))
        scratch = session.allocate(stepper.memory.shape)
        _prepare_reverse(stepper)
        if replay:
            _replay(primal, session, history, steps, stride)
        else:
            session.run(0, steps)
        # CPML adjoints alternate buffers to keep neighbor reads race-free.
        if want_state and steps % 2:
            stepper.memory[...] = scratch
        return (_values(stepper) if want_state else ()), tuple(
            gradient[_region(v.shape) + (i,)] for i, v in enumerate(scales)
        )

    def apply(state, scales, record):
        desc = jax.ShapeDtypeStruct(history_shape, np.float32) if record else ()
        return _callback(
            partial(forward, record=record),
            (_spec(state), desc),
            state,
            scales,
            checkpoints=record and replay,
        )

    @jax.custom_vjp
    def solve(state, scales):
        return apply(state, scales, False)[0]

    def fwd(state, scales):
        # Keep the residual tree identical when a cached solver switches
        # differentiation targets. The marker's size stays static under jit.
        want_state = any(x.perturbed for x in jax.tree.leaves(state))
        active = jnp.empty(int(want_state), dtype=bool)
        state, scales = jax.tree.map(lambda x: x.value, (state, scales))
        out, history = apply(state, scales, True)
        return out, (state, scales, history, active)

    def bwd(saved, bar):
        state, scales, history, active = saved
        want_state = bool(active.size)
        monitor_only = all(
            isinstance(g, jax.custom_derivatives.SymbolicZero)
            for g in jax.tree.leaves(bar[:8])
        )
        bar = jax.tree.map(_concrete, bar)
        fields, ds = _callback(
            partial(reverse, want_state=want_state),
            _spec((state[:8] if want_state else (), scales)),
            state,
            scales,
            history,
            () if monitor_only else bar[:8],
            bar.dft_vec_re,
            bar.dft_vec_im,
        )
        if not want_state:
            return None, ds
        # Existing DFT sums and weights pass through their additive updates.
        return bar._replace(**dict(zip(state._fields[:8], fields, strict=True))), ds

    solve.defvjp(fwd, bwd, symbolic_zeros=True)

    def run(state, coefficients, source_amplitudes=None):
        if source_amplitudes is not None:
            raise ValueError("Metal autodiff requires fixed source amplitudes")
        scale = np.float32(cfg.dt) / np.float32(EPS_0)
        scales = tuple(
            scale * jnp.reciprocal(getattr(coefficients, "e_permittivity_" + a)[region])
            for a in "xyz"
        )
        return apply(state, scales, False)[0] if spectral else solve(state, scales)

    return jax.jit(run), MappingProxyType(
        dict(
            backend="metal",
            metric=cfg.metric_kind,
            forward="metal",
            reverse="metal_spectral" if spectral else "metal_vjp",
            **plan,
        )
    )
