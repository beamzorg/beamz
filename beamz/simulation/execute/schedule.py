"""Dispatch and drive fixed and adaptive runs across JAX and native CUDA."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial, reduce
from time import perf_counter
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np

from beamz import _helpers
from beamz import lattice as _lattice
from beamz.const import EPS_0, MU_0
from beamz.devices.monitors.compiler import _compact_dft, _has_dft
from beamz.lattice import _ACTIVE_2D, _FIELD_COMPONENTS, component_axis_offsets_3d

from ..compile.physics import kernels as update_runtime
from ..model import AutoTermination, CompiledProgram, SimulationState, _StateContract
from ..results import (
    RunProgress,
    RunTermination,
    SimulationResults,
    SimulationRun,
    _raw_dft_fields,
)
from . import runtime
from .sharding import placement as sharding_runtime


def _energy_supports(program, components):
    """Pair each material with its separable Yee control-volume widths."""
    from beamz.devices.modes.spatial._sampling import dual_widths

    grid = program.grid
    cells = tuple(grid.geometry.cell_widths(axis) for axis in "xyz")
    widths = {axis: (dual_widths(w), w) for axis, w in zip("xyz", cells, strict=True)}

    def support(shape, component=None):
        offsets = component_axis_offsets_3d(component) if component else {}
        axes = []
        for axis, count in zip("zyx"[-len(shape) :], shape, strict=True):
            centered = bool(offsets.get(axis))
            width = widths[axis][centered]
            if width.size != count:
                kind = "Center" if centered else "Edge"
                raise ValueError(f"{kind}-aligned Yee support does not match the grid.")
            axes.append(width)
        return tuple(axes)

    fields = []
    for component in components:
        shape = getattr(grid, component).shape
        material = _lattice.material_for_component(grid, component)
        fields.append((component.lower(), material, shape, support(shape, component)))

    nodes = None
    if getattr(grid.material_grid, "uses_full_permittivity", False):
        tensor = grid.material_grid.yee_tensors["eps_node"]
        nodes = tensor, support(tensor.shape[1:])
    x, y, z = grid.geometry.extent
    return fields, nodes, float(x * y * (z if program.config.is_3d else 1.0)), cells


def _energy_terms(program: CompiledProgram, state: SimulationState | None = None):
    """Precompute field, material, and measure names for energy diagnostics.

    With ``state``, each full-grid material and measure takes the sharding of its
    field. A sharded run then integrates energy where the fields live instead of
    building whole-grid arrays on the default device.
    """
    cfg = program.config
    active = _FIELD_COMPONENTS if cfg.is_3d else _ACTIVE_2D[cfg.polarization_2d]
    fields, nodes, volume, cells = _energy_supports(program, active)

    def measure(axes, target=None):
        # Multiply in float64, casting only the last product to the field
        # precision. This avoids a full double-precision volume before placement.
        leading = reduce(np.multiply.outer, axes[:-1])
        dtype = jax.dtypes.canonicalize_dtype(leading.dtype)
        weights = np.empty((*leading.shape, axes[-1].size), dtype)
        np.multiply.outer(leading, axes[-1], out=weights)
        if target is None:
            return jnp.asarray(weights) / volume
        return sharding_runtime._place_array(weights, target) / volume

    terms = []
    for name, material, shape, axes in fields:
        constant = EPS_0 if name[0] == "e" else MU_0
        target = getattr(getattr(state, name, None), "sharding", None)
        if target is not None and len(target.device_set) < 2:
            target = None
        if target is not None and getattr(material, "shape", ()) == shape:
            material = sharding_runtime._place_array(material, target)
        terms.append((name, material, measure(axes, target), constant))

    cross_terms = ()
    if nodes is not None:
        tensor = np.asarray(nodes[0])
        weights = measure(nodes[1])
        cross_terms = tuple(
            (left, right, jnp.asarray(tensor[i]), weights)
            for left, right, i in (("Ex", "Ey", 3), ("Ex", "Ez", 4), ("Ey", "Ez", 5))
            if left in active and right in active
        )
    widths = tuple(map(jnp.asarray, cells))
    return tuple(terms), cross_terms, volume, widths


def _field_diagnostics(state: SimulationState, plan) -> tuple[float, float, bool]:
    """Compute integrated electromagnetic energy, maximum field, and finiteness."""
    terms, cross_terms, domain_measure, widths = plan
    energy_density = jnp.asarray(0.0, dtype=jnp.float32)
    max_field = jnp.asarray(0.0, dtype=jnp.float32)
    finite = jnp.asarray(True)
    for field_name, material, measure, constant in terms:
        values = jnp.asarray(getattr(state, field_name))
        finite = finite & jnp.all(jnp.isfinite(values))
        max_field = jnp.maximum(max_field, jnp.max(jnp.abs(values), initial=0.0))
        density = jnp.asarray(material) * jnp.abs(values) ** 2
        energy_density = energy_density + 0.5 * float(constant) * jnp.sum(
            density * jnp.asarray(measure)
        )
    centered = {}
    for left, right, material, measure in cross_terms:
        for component in (left, right):
            if component not in centered:
                centered[component] = update_runtime.collocate_yee_component(
                    getattr(state, component.lower()),
                    component,
                    "Node",
                    material.shape,
                    cell_widths=widths,
                )
        product = jnp.real(centered[left] * jnp.conj(centered[right]))
        energy_density = energy_density + float(EPS_0) * jnp.sum(
            material * product * jnp.asarray(measure)
        )
    return float(energy_density) * domain_measure, float(max_field), bool(finite)


def _remaining_source_activity(program: CompiledProgram, total_steps: int, stride: int):
    """Maximum future relative amplitude at each check, then zero at the end."""
    activity = np.zeros(len(range(0, total_steps, stride)) + 1, dtype=np.float64)
    waveforms = {id(src.waveform): src.waveform for src in program.sources}
    for values in waveforms.values():
        amplitude = np.abs(np.asarray(values).reshape(-1))
        peak = float(amplitude.max(initial=0.0))
        if peak > 0.0:
            samples = amplitude[:total_steps]
            if stride > 1:
                samples = np.maximum.reduceat(
                    samples, np.arange(0, samples.size, stride)
                )
            head = activity[: samples.size]
            np.maximum(head, np.divide(samples, peak, dtype=float), out=head)
            # A shorter waveform holds its final sample through the last chunk.
            tail = activity[samples.size : -1]
            np.maximum(tail, float(amplitude[-1]) / peak, out=tail)
    np.maximum.accumulate(activity[::-1], out=activity[::-1])
    return activity


def _selected_monitors(program: CompiledProgram, policy: AutoTermination):
    available = {
        spec.name: spec
        for spec in program.monitors
        if _has_dft(spec) and np.any(np.asarray(spec.dft_component_mask) > 0.0)
    }
    if policy.monitor_names:
        missing = set(policy.monitor_names) - available.keys()
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(
                "Automatic termination monitors must be applicable "
                f"frequency-domain monitors: {names}."
            )
        return {name: available[name] for name in policy.monitor_names}
    return available


def _monitor_vectors(monitors, state, config):
    """Keep one matrix per component instead of indexing each frequency twice."""
    values = {
        (name, component): vectors
        for name, spec in monitors.items()
        for component, vectors in _raw_dft_fields(spec, state, config).items()
    }
    if monitors and not values:
        raise ValueError("Automatic termination monitors produced no DFT data.")
    return values


def _relative_monitor_change(current, previous):
    """Return the largest scale-safe change over all components and frequencies."""
    if previous is None:
        return None
    if current.keys() != previous.keys():
        raise ValueError("Automatic termination monitor values changed structure.")
    tiny = np.finfo(float).tiny
    changes = []
    for key, values in current.items():
        old = previous[key]
        if values.shape != old.shape:
            raise ValueError("Automatic termination monitor values changed shape.")
        pairs = zip(values, old, strict=True) if values.ndim == 2 else ((values, old),)
        for a, b in pairs:
            delta = float(np.linalg.norm(a - b))
            norm = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)))
            changes.append(0.0 if delta <= tiny and norm <= tiny else delta / norm)
    return max(changes, default=0.0)


def _configured_dft_weight_sum(simulation, spec) -> float:
    """Return a monitor's DFT window weight through the configured time limit."""
    interval = max(1, int(spec.dft_record_interval))
    steps = range(0, int(simulation.num_steps), interval)
    origin, dt = float(simulation.time[0]), float(simulation.dt)
    start, end = float(spec.dft_t_start), float(spec.dft_t_end)

    def timestamp(step):
        return origin + (step + 1) * dt

    # Compare the same rounded times as the sampler, including both endpoints.
    lower = bisect_left(steps, start, key=timestamp)
    upper = bisect_right(steps, end, lo=lower, key=timestamp)
    if lower == upper or int(spec.dft_window_code) != 1 or not np.isfinite(end):
        return float(upper - lower)
    times = timestamp(np.arange(lower, upper, dtype=np.float64) * interval)
    tau = np.clip((times - start) / max(end - start, 1e-30), 0.0, 1.0)
    return float(np.sum(0.5 * (1.0 - np.cos(2.0 * np.pi * tau))))


_PROGRESS_CHUNK_COUNT = 20


def _chunk_lengths(
    total_steps: int, progress=True, callback=None, *, alignment: int = 1
) -> tuple[int, ...]:
    """Run once unless observers need updates; never split schedule blocks."""
    if not progress and callback is None:
        return (total_steps,)
    blocks = _PROGRESS_CHUNK_COUNT * alignment
    stride = max(1, (total_steps + blocks - 1) // blocks) * alignment
    return tuple(_segments(total_steps, stride))


def _segments(steps, stride):
    for offset in range(0, steps, stride):
        yield min(stride, steps - offset)


@contextmanager
def _compiling(enabled):
    if enabled:
        _helpers._print_inline_status("Compiling simulation...")
    try:
        yield
    finally:
        if enabled:
            _helpers._finish_inline_progress()


def _run_chunks(
    stepper,
    lengths,
    *,
    initial_step=0,
    progress=False,
    progress_callback=None,
    wall_start=None,
    snapshot=True,
):
    """Advance whole schedule blocks; callbacks only need clocks, not snapshots."""
    if wall_start is None:
        wall_start = perf_counter() if progress_callback is not None else 0.0
    if isinstance(lengths, _AdaptiveSchedule):
        adaptive = lengths
        if adaptive.native is not None:
            initial_step = int(stepper.initial.current_step)
        snapshot = not adaptive.device_checks
        total = adaptive.total - initial_step
        lengths = adaptive.segments(stepper, total, wall_start)
    else:
        adaptive = None
        total = sum(lengths)
    completed, elapsed, state = 0, 0.0, None
    if progress:
        _helpers._print_inline_progress(0, total, label="Running simulation")
    try:
        for length in lengths:
            completed += length
            observe = adaptive is not None or completed == total
            state, duration = stepper._advance(length, snapshot=snapshot and observe)
            elapsed += duration
            if progress:
                _helpers._print_inline_progress(
                    completed, total, label="Running simulation"
                )
            if adaptive is not None:
                if adaptive.device_checks:
                    state = stepper._clock_state()
                adaptive.update(state, stepper.program)
            if progress_callback is not None:
                clock = stepper._clock_state() if state is None else state
                progress_callback(
                    RunProgress(
                        int(clock.current_step),
                        initial_step + total,
                        float(clock.t),
                        perf_counter() - wall_start,
                        **({} if adaptive is None else adaptive.measurements),
                    )
                )
    finally:
        if progress:
            _helpers._finish_inline_progress()
    return state, elapsed


@overload
def execute_simulation(
    simulation, mode: Literal["step"], **kwargs
) -> SimulationState: ...


@overload
def execute_simulation(
    simulation, mode: Literal["advance"], **kwargs
) -> SimulationRun: ...


@overload
def execute_simulation(
    simulation, mode: Literal["run"], **kwargs
) -> SimulationResults: ...


def execute_simulation(
    simulation,
    mode: Literal["step", "advance", "run"],
    *,
    state=None,
    num_steps=None,
    donate_state=False,
    sharding=None,
    termination=None,
    expected_runs=1,
    **options: Any,
):
    """Dispatch once, keeping full runs distinct from checkpoint-producing segments."""
    from ..compile.backend import normalize_execution_request
    from ..cuda.engine._runtime import _clear, _dispatch

    wall_start = (
        perf_counter()
        if termination is not None or options.get("progress_callback") is not None
        else None
    )
    initial = 0 if state is None else int(state.current_step)
    if mode == "step" and initial >= simulation.num_steps:
        return state
    contract = _StateContract(
        simulation.num_steps,
        initial,
        simulation.num_steps - initial if num_steps is None else int(num_steps),
        "private" if state is None else "donated" if donate_state else "preserved",
    )
    options["backend"], options["schedule"], expected_runs = (
        normalize_execution_request(
            options["backend"], options["schedule"], expected_runs
        )
    )
    result, plan = _dispatch(
        simulation,
        **options,
        sharding=sharding,
        segment=None if mode == "run" else contract,
        state=state,
        termination=termination,
        state_only=mode == "step",
        wall_start=wall_start,
    )
    if result is not None:
        return result
    assert plan is not None
    _clear(simulation)
    if plan.binding == "jax" and options["schedule"] == "auto":
        options["backend"] = "jax"
    options.update(
        sharding=sharding, expected_runs=expected_runs, dispatch_reason=plan.reason
    )
    if termination is not None:
        return run_until_terminated(
            simulation, termination, _wall_start=wall_start, **options
        )
    return _advance_interop(
        simulation,
        contract=contract,
        state=state,
        donate_state=mode == "run" or bool(donate_state),
        mode=mode,
        wall_start=wall_start,
        **options,
    )


def _compile_segment(simulation, *, private, **options):
    program = simulation.compile(**options)
    if not (
        private
        and program.monitors
        and program.config.backend == "jax"
        and not program.sharding.layout.enabled
    ):
        return program
    cache = runtime.execution_cache(program)
    if cache.private_program is not None:
        return cache.private_program
    cache.private_program = compact = _compact_dft(program)
    return compact


def _advance_interop(
    simulation,
    *,
    contract,
    state=None,
    progress=False,
    sharding=None,
    donate_state=False,
    backend="auto",
    schedule=None,
    expected_runs=1,
    performance=True,
    progress_callback=None,
    mode="advance",
    **result_options,
):
    """Run a fixed JAX or CUDA FFI segment, with one scan per distinct length."""
    lengths = _chunk_lengths(contract.steps, progress, progress_callback)
    with _compiling(progress):
        programs = {
            length: _compile_segment(
                simulation,
                private=mode == "run",
                num_steps=length,
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs * uses,
                progress=False,
            )
            for length, uses in Counter(lengths).items()
        }
        remaining = contract.total_steps - contract.initial_step
        if mode == "step":
            program = programs[1]
            state = runtime.runtime_inputs(program, state, monitor_steps=remaining)
            return sharding_runtime.crop_state(
                program, runtime.step_program(program, state, donate_state=donate_state)
            )
        stepper = runtime._ProgramStepper(
            programs,
            state,
            monitor_steps=remaining,
            donate_state=donate_state,
            timed=performance,
            precompile=progress or progress_callback is not None,
        )
    return _run_schedule(
        simulation,
        stepper,
        lengths,
        contract=contract,
        checkpoint=mode == "advance",
        progress=progress,
        progress_callback=progress_callback,
        performance=performance,
        **result_options,
    )


class _AdaptiveSchedule:
    """Plan chunks lazily, preserving the last valid residuals on failure."""

    def __init__(self, policy, total, compile_segment, native, progress):
        self.stride = min(policy.chunk_steps, total)
        self.total = total
        self.compile = compile_segment
        self.program = program = (
            native.program
            if native is not None
            else compile_segment(num_steps=self.stride, progress=progress)
        )
        if program.grid.material_grid.dispersion:
            raise ValueError(
                "Automatic energy termination does not yet include dispersive material energy. Use a fixed run_time and check spectral convergence with advance()."
            )
        self.policy = policy
        self.monitors = _selected_monitors(program, policy)
        self.tolerance = policy.monitor_change if self.monitors else None
        if not policy.field_decay and self.tolerance is None:
            raise ValueError(
                "Automatic termination has no applicable field or monitor criterion."
            )
        self.native = native
        self.device_checks = False
        if native is not None and hasattr(native, "_configure_monitor_checks"):
            native._monitor_check_bytes = native._configure_monitor_checks(
                tuple(self.monitors)
            )
            self.device_checks = native._monitor_check_bytes >= 0
        self.activity = _remaining_source_activity(program, total, self.stride)
        self.terms = self.previous_monitor = None
        self.peak = self.maximum = self.energy = 0.0
        self.successes = self.growth = 0
        self.field_decay = self.change = None
        self.source_decay = float(self.activity[0])
        self.reason = "time_limit"

    def segments(self, stepper, steps, wall_start):
        limit = self.policy.max_wall_time
        for index, length in enumerate(_segments(steps, self.stride)):
            if self.reason != "time_limit":
                break
            if index and limit is not None and perf_counter() - wall_start >= limit:
                self.reason = "wall_time_limit"
                break
            if self.native is None and length != self.stride:
                stepper.programs[length] = self.compile(
                    num_steps=length, progress=False
                )
            yield length

    def _monitor_check(self, state, config):
        if self.native is not None and self.device_checks:
            return self.native._monitor_check()
        current = _monitor_vectors(self.monitors, state, config)
        finite = all(
            np.isfinite(value).all() for rows in current.values() for value in rows
        )
        change = _relative_monitor_change(current, self.previous_monitor)
        if self.tolerance is not None:
            self.previous_monitor = current
        return change, finite

    def update(self, state, program):
        previous = self.energy
        if self.native is None:
            if self.terms is None:
                self.terms = _energy_terms(program, state)
            diagnostics = _field_diagnostics(state, self.terms)
        else:
            diagnostics = self.native._field_diagnostics()
        self.energy, self.maximum, fields_finite = diagnostics
        change, monitors_finite = self._monitor_check(state, program.config)
        if not fields_finite or not np.isfinite(self.energy) or not monitors_finite:
            self.reason = "nonfinite"
            return

        step, policy, tiny = int(state.current_step), self.policy, np.finfo(float).tiny
        self.peak = max(self.peak, self.energy)
        self.field_decay = self.energy / self.peak if self.peak > tiny else 0.0
        self.source_decay = float(
            self.activity[(step + self.stride - 1) // self.stride]
        )
        self.change = change if self.tolerance is not None else None
        source_off = self.source_decay <= policy.source_decay
        growing = previous > tiny and self.energy > policy.growth_factor * previous
        self.growth = self.growth + 1 if source_off and growing else 0
        if self.growth >= policy.growth_checks:
            self.reason = "diverged"
            return
        stable = (
            source_off
            and step >= policy.min_steps
            and (not policy.field_decay or self.field_decay <= policy.field_decay)
            and (
                self.tolerance is None
                or (change is not None and change <= self.tolerance)
            )
        )
        self.successes = self.successes + 1 if stable else 0
        if self.successes >= policy.consecutive_checks:
            self.reason = "converged"

    @property
    def measurements(self) -> dict[str, Any]:
        return dict(
            field_decay=self.field_decay,
            monitor_change=self.change,
            source_decay=self.source_decay,
            energy=self.energy,
            consecutive_checks=self.successes,
        )

    def finalize(self, simulation, state):
        if state is None or not int(state.current_step):
            raise RuntimeError("Automatic termination executed no simulation steps.")
        recorded = any(spec.recorder_index >= 0 for spec in self.program.monitors)
        if self.native is not None and (self.device_checks or recorded):
            state = self.native._final_observations()
        report = RunTermination(
            reason=self.reason,
            steps=int(state.current_step),
            time=float(state.t),
            converged=self.reason == "converged",
            peak_energy=self.peak,
            max_field=self.maximum,
            **self.measurements,
        )
        if report.converged and state.dft_weight_sum.size:
            weights = np.array(state.dft_weight_sum, dtype=np.float64, copy=True)
            for spec in self.program.monitors:
                if spec.dft_enabled and spec.freq_count > 0:
                    weights[spec.dft_weight_slice] = _configured_dft_weight_sum(
                        simulation, spec
                    )
            state = state._replace(dft_weight_sum=weights)
        return state, report


def _run_schedule(
    simulation,
    stepper,
    lengths,
    *,
    contract=None,
    checkpoint=False,
    collect=None,
    state_only=False,
    dispatch_reason="",
    store_full_materials=False,
    performance=True,
    **progress_options,
):
    """Advance, collect once after callbacks, then detach results for every backend."""
    state, elapsed = _run_chunks(
        stepper,
        lengths,
        initial_step=0 if contract is None else contract.initial_step,
        snapshot=collect is None,
        **progress_options,
    )
    if collect is not None:
        state = collect()
    if state_only:
        return state
    program = stepper.program
    if isinstance(lengths, _AdaptiveSchedule):
        state, termination = lengths.finalize(simulation, state)
        steps = termination.steps
        completed = steps if termination.reason == "wall_time_limit" else None
    else:
        steps, termination = sum(lengths), None
        completed = stepper._completed if contract is None else contract._stop
    options = {}
    if isinstance(stepper, runtime._ProgramStepper):
        del stepper.state, stepper.inputs
    else:
        options = stepper._recording_result_options(checkpoint=checkpoint)
    results = runtime._run_results(
        simulation,
        program,
        state,
        steps=steps,
        runtime_s=elapsed if performance else None,
        completed_steps=completed,
        store_full_materials=store_full_materials,
        termination=termination,
        **options,
    )
    if isinstance(stepper, runtime._ProgramStepper):
        plan = runtime._execution_report(
            program,
            donate_state=stepper.donate_state,
            reason=dispatch_reason,
            contract=contract,
        )
        object.__setattr__(results, "_cuda_plan", plan)
    if not checkpoint:
        return results
    assert state is not None
    return SimulationRun(results=results, state=state)


def run_until_terminated(
    simulation,
    policy: AutoTermination,
    *,
    progress: bool,
    store_full_materials: bool,
    sharding,
    backend: str,
    performance: bool,
    schedule: str | None = None,
    expected_runs: int = 1,
    progress_callback: Callable[[RunProgress], None] | None = None,
    _native=None,
    dispatch_reason="",
    _wall_start: float | None = None,
) -> SimulationResults:
    """Run reusable chunks until convergence, failure, or the configured time limit."""
    if not isinstance(policy, AutoTermination):
        raise TypeError("termination must be an AutoTermination instance or None.")
    wall_start = perf_counter() if _wall_start is None else _wall_start
    total = int(simulation.num_steps)
    compile_segment = partial(
        _compile_segment,
        simulation,
        private=True,
        sharding=sharding,
        backend=backend,
        schedule=schedule,
        expected_runs=expected_runs,
    )
    checks = _AdaptiveSchedule(policy, total, compile_segment, _native, progress)
    first, stepper = checks.program, _native
    if stepper is None:
        initial = SimulationState.initial(first.grid, t=float(simulation.time[0]))
        compiling = progress and not runtime.program_is_compiled(
            first, donate_state=True
        )
        with _compiling(compiling):
            stepper = runtime._ProgramStepper(
                {checks.stride: first},
                initial,
                monitor_steps=total,
                donate_state=True,
                timed=performance,
                precompile=compiling,
            )
    result = _run_schedule(
        simulation,
        stepper,
        checks,
        dispatch_reason=dispatch_reason,
        progress=progress,
        progress_callback=progress_callback,
        wall_start=wall_start,
        performance=performance,
        store_full_materials=store_full_materials,
    )
    assert isinstance(result, SimulationResults)
    return result
