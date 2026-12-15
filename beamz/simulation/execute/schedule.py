"""Dispatch and drive fixed and adaptive runs across JAX and native CUDA."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from time import perf_counter
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np

from beamz._helpers import (
    _finish_inline_progress,
    _print_inline_progress,
    _print_inline_status,
)
from beamz.const import EPS_0, MU_0
from beamz.lattice import _ACTIVE_2D, _FIELD_COMPONENTS, component_axis_offsets_3d
from beamz.simulation.compile.physics import kernels as update_runtime
from beamz.simulation.execute.runtime import (
    _execution_report,
    _ProgramStepper,
    _run_results,
    program_is_compiled,
    runtime_inputs,
    step_program,
)
from beamz.simulation.execute.sharding import placement as sharding_runtime
from beamz.simulation.model import (
    AutoTermination,
    CompiledProgram,
    SimulationState,
    _StateContract,
)
from beamz.simulation.results import (
    RunProgress,
    RunTermination,
    SimulationResults,
    SimulationRun,
    _raw_dft_fields,
)


def _axis_integration_weights(edges, offset: float, count: int) -> np.ndarray:
    """Return control-volume widths for one edge- or center-aligned Yee axis."""
    edges = np.asarray(edges, dtype=np.float64)
    widths = np.diff(edges)
    count = int(count)
    if offset == 0.5:
        if count != widths.size:
            raise ValueError("Center-aligned Yee support does not match the grid.")
        return widths
    if offset != 0.0 or count != edges.size:
        raise ValueError("Edge-aligned Yee support does not match the grid.")
    padded = np.pad(widths, 1)
    return 0.5 * (padded[:-1] + padded[1:])


def _integration_widths(
    geometry, shape: tuple[int, ...], component: str | None = None
) -> tuple[np.ndarray, ...]:
    """Separable volume weights for a Yee component or the shared nodes."""
    offsets = component_axis_offsets_3d(component) if component else {}
    return tuple(
        _axis_integration_weights(
            getattr(geometry, axis + "_edges"), offsets.get(axis, 0.0), count
        )
        for axis, count in zip("zyx"[-len(shape) :], shape, strict=True)
    )


def _energy_terms(program: CompiledProgram, state: SimulationState | None = None):
    """Precompute field, material, and measure names for energy diagnostics.

    With ``state``, each full-grid material and measure takes the sharding of its
    field. A sharded run then integrates energy where the fields live instead of
    building whole-grid arrays on the default device.
    """
    grid, cfg = program.grid, program.config
    active = _FIELD_COMPONENTS if cfg.is_3d else _ACTIVE_2D[cfg.polarization_2d]
    extent = grid.geometry.extent
    volume = float(extent[0] * extent[1] * (extent[2] if cfg.is_3d else 1.0))

    def measure(shape: tuple, component: str | None = None, target=None):
        weights, *rest = _integration_widths(grid.geometry, shape, component)
        for width in rest:
            weights = weights[..., None] * width
        if target is None:
            return jnp.asarray(weights) / volume
        # Match jnp.asarray rounding on the host before placing each slice.
        weights = weights.astype(jax.dtypes.canonicalize_dtype(weights.dtype))
        return sharding_runtime._place_array(weights, target) / volume

    terms = []
    for component in active:
        name = component.lower()
        shape = getattr(grid, component).shape
        prefix, constant = ("eps_", EPS_0) if name[0] == "e" else ("mu_", MU_0)
        material = getattr(grid, prefix + name)
        target = getattr(getattr(state, name, None), "sharding", None)
        if target is not None and len(target.device_set) < 2:
            target = None
        if target is not None and getattr(material, "shape", ()) == shape:
            material = sharding_runtime._place_array(material, target)
        terms.append((name, material, measure(shape, component, target), constant))

    cross_terms = ()
    if grid.material_grid.uses_full_permittivity:
        nodes = np.asarray(grid.material_grid.yee_tensors["eps_node"])
        weights = measure(nodes.shape[1:])
        cross_terms = tuple(
            (left, right, jnp.asarray(nodes[i]), weights)
            for left, right, i in (("Ex", "Ey", 3), ("Ex", "Ez", 4), ("Ey", "Ez", 5))
            if left in active and right in active
        )
    widths = tuple(jnp.asarray(grid.geometry.cell_widths(a)) for a in ("x", "y", "z"))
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


def _remaining_source_activity(
    program: CompiledProgram, total_steps: int
) -> np.ndarray:
    """Return the maximum future source amplitude relative to each term's peak."""
    total_steps = int(total_steps)
    activity = np.zeros(total_steps, dtype=np.float64)
    waveforms = {id(src.waveform): src.waveform for src in program.sources}
    for values in waveforms.values():
        amplitude = np.abs(np.asarray(values).reshape(-1))
        peak = float(amplitude.max(initial=0.0))
        if peak > 0.0:
            samples = amplitude[:total_steps].astype(np.float64) / peak
            np.maximum(activity[: samples.size], samples, out=activity[: samples.size])
            if samples.size < total_steps:
                tail = activity[samples.size :]
                np.maximum(tail, samples[-1], out=tail)
    np.maximum.accumulate(activity[::-1], out=activity[::-1])
    return activity


def _source_residual(remaining_activity: np.ndarray, current_step: int) -> float:
    """Return the largest normalized source drive at or after ``current_step``."""
    index = int(current_step)
    if index < 0:
        raise ValueError("current_step must be non-negative.")
    return float(remaining_activity[index]) if index < remaining_activity.size else 0.0


def _selected_monitors(program: CompiledProgram, policy: AutoTermination):
    available = {
        spec.name: spec
        for spec in program.monitors
        if spec.dft_enabled
        and spec.freq_count > 0
        and spec.dft_point_count > 0
        and np.any(np.asarray(spec.dft_component_mask) > 0.0)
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


def _monitor_vectors(monitors, state, config) -> dict[tuple[str, str, int], np.ndarray]:
    """Return one raw DFT convergence vector per monitor, component, and frequency."""
    values = {
        (name, component, frequency): vector
        for name, spec in monitors.items()
        for component, vectors in _raw_dft_fields(spec, state, config).items()
        for frequency, vector in enumerate(vectors)
    }
    if monitors and not values:
        raise ValueError("Automatic termination monitors produced no DFT data.")
    return values


def _relative_monitor_change(
    current: dict[tuple[str, str, int], np.ndarray],
    previous: dict[tuple[str, str, int], np.ndarray] | None,
):
    """Return the largest scale-safe change among cumulative monitor values."""
    if previous is None:
        return None
    if current.keys() != previous.keys():
        raise ValueError("Automatic termination monitor values changed structure.")
    changes = []
    for key, value in current.items():
        old = previous[key]
        if value.shape != old.shape:
            raise ValueError("Automatic termination monitor values changed shape.")
        delta = float(np.linalg.norm(value - old))
        norm = max(float(np.linalg.norm(value)), float(np.linalg.norm(old)))
        tiny = np.finfo(float).tiny
        changes.append(0.0 if delta <= tiny and norm <= tiny else delta / norm)
    return max(changes, default=0.0)


def _configured_dft_weight_sum(simulation, spec) -> float:
    """Return a monitor's DFT window weight through the configured time limit."""
    interval = max(1, int(spec.dft_record_interval))
    steps = np.arange(0, int(simulation.num_steps), interval, dtype=np.float64)
    times = float(simulation.time[0]) + (steps + 1) * float(simulation.dt)
    start, end = float(spec.dft_t_start), float(spec.dft_t_end)
    times = times[(times >= start) & (times <= end)]
    if not times.size or int(spec.dft_window_code) != 1 or not np.isfinite(end):
        return float(times.size)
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
        _print_inline_status("Compiling simulation...")
    try:
        yield
    finally:
        if enabled:
            _finish_inline_progress()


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
        _print_inline_progress(0, total, label="Running simulation")
    try:
        for length in lengths:
            completed += length
            observe = adaptive is not None or completed == total
            state, duration = stepper._advance(length, snapshot=snapshot and observe)
            elapsed += duration
            if progress:
                _print_inline_progress(completed, total, label="Running simulation")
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
            _finish_inline_progress()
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
    from beamz.simulation.compile.backend import normalize_execution_request
    from beamz.simulation.cuda.engine._runtime import _clear, _dispatch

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


def _advance_interop(
    simulation,
    *,
    contract,
    state=None,
    progress=False,
    store_full_materials=False,
    sharding=None,
    donate_state=False,
    backend="auto",
    schedule=None,
    expected_runs=1,
    performance=True,
    dispatch_reason="",
    progress_callback=None,
    wall_start=None,
    mode="advance",
):
    """Run a fixed JAX or CUDA FFI segment, with one scan per distinct length."""
    lengths = _chunk_lengths(contract.steps, progress, progress_callback)
    with _compiling(progress):
        programs = {
            length: simulation.compile(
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
            state = runtime_inputs(program, state, monitor_steps=remaining)
            return sharding_runtime.crop_state(
                program, step_program(program, state, donate_state=donate_state)
            )
        stepper = _ProgramStepper(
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
        dispatch_reason=dispatch_reason,
        progress=progress,
        progress_callback=progress_callback,
        wall_start=wall_start,
        performance=performance,
        store_full_materials=store_full_materials,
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
        self.activity = _remaining_source_activity(program, total)
        self.terms = self.previous_monitor = None
        self.peak = self.maximum = self.energy = 0.0
        self.successes = self.growth = 0
        self.field_decay = self.change = None
        self.source_decay = _source_residual(self.activity, 0)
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
        finite = all(np.isfinite(value).all() for value in current.values())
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
        self.source_decay = _source_residual(self.activity, step)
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
    if isinstance(stepper, _ProgramStepper):
        del stepper.state, stepper.inputs
    else:
        options = stepper._recording_result_options(checkpoint=checkpoint)
    results = _run_results(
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
    if isinstance(stepper, _ProgramStepper):
        plan = _execution_report(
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
        simulation.compile,
        sharding=sharding,
        backend=backend,
        schedule=schedule,
        expected_runs=expected_runs,
    )
    checks = _AdaptiveSchedule(policy, total, compile_segment, _native, progress)
    first, stepper = checks.program, _native
    if stepper is None:
        initial = SimulationState.initial(first.grid, t=float(simulation.time[0]))
        compiling = progress and not program_is_compiled(first, donate_state=True)
        with _compiling(compiling):
            stepper = _ProgramStepper(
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
