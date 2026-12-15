"""Execution planning, adaptive observations and memory accounting."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from beamz import (
    AutoTermination,
    Bloch,
    CustomSource,
    FieldMonitor,
    FieldRecorder,
    GaussianBeamSource,
    GaussianSource,
    ModeMonitor,
    Simulation,
    SimulationState,
    um,
)
from beamz.simulation.execute import _configured_dft_weight_sum, schedule
from beamz.simulation.execute import runtime as execute
from beamz.simulation.memory import _tensor_workspace
from beamz.simulation.tensor_regions import compact_tensor_region


@pytest.mark.parametrize(
    ("minimum", "compiled", "observed", "reason"),
    [(0, [4], [4], "converged"), (12, [4, 3], [4, 8, 11], "time_limit")],
)
def test_adaptive_tail_is_lowered_only_when_reached(
    monkeypatch, minimum, compiled, observed, reason
):
    simulation = Simulation(
        size=(um, um), resolution=0.25 * um, time=np.arange(11) * 1e-16
    )
    programs, events = [], []
    compile_program = Simulation.compile

    def track(self, **options):
        program = compile_program(self, **options)
        programs.append(program)
        return program

    monkeypatch.setattr(Simulation, "compile", track)
    result = simulation.run(
        backend="jax",
        performance=False,
        progress_callback=events.append,
        termination=AutoTermination(
            chunk_steps=4, consecutive_checks=1, min_steps=minimum, monitor_change=None
        ),
    )
    assert [program.config.num_steps for program in programs] == compiled
    assert programs[-1].coefficients is programs[0].coefficients
    assert [event.step for event in events] == observed
    assert all(event.total_steps == simulation.num_steps for event in events)
    assert result.termination.reason == reason
    assert result.termination.steps == events[-1].step


def test_segment_preparation_shares_only_matching_acquisitions_and_clocks():
    time = np.arange(11) * 1e-16
    source = GaussianSource(position=(0, 0), width=0.25 * um, signal=np.arange(11.0))
    monitor = FieldMonitor(center=(0, 0), size=(um, 0), freqs=np.array([2e14]))
    simulation = Simulation(
        size=(um, um),
        resolution=0.25 * um,
        time=time,
        sources=[source],
        monitors=[monitor, FieldRecorder(("Ez",), interval=2)],
    )
    first = simulation.compile(backend="jax", num_steps=4, expected_runs=2)
    tail = simulation.compile(backend="jax", num_steps=3)
    assert tail.config.num_steps == 3 and tail.config.cuda_expected_runs == 1
    assert tail.sources is first.sources and tail.monitors is first.monitors
    shifted = simulation.updated_copy(time=time + 1e-16).compile(backend="jax")
    assert shifted.sources is not first.sources
    other = simulation.updated_copy(monitors=[monitor.updated_copy(freqs=[3e14])])
    changed = other.compile(backend="jax", num_steps=4)
    assert changed.monitors is not first.monitors
    np.testing.assert_array_equal(changed.monitors[0].freq_hz, np.float32(3e14))


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("index", [True, (False, True, True, False, False)])
def test_segment_preparation_distinguishes_boolean_and_integer_injections(steps, index):
    source = CustomSource("Ez", "e", (index,), 1.0, np.ones(4), (5, 5))
    sim = Simulation(
        size=(um, um), resolution=0.25 * um, time=np.arange(4) * 1e-16, sources=[source]
    )
    sim.compile(num_steps=steps, backend="jax")
    # A Boolean mask and the corresponding integer indices compare equal.
    rows = tuple(map(int, index)) if isinstance(index, tuple) else 1
    row = sim.updated_copy(sources=[source.updated_copy(index=(rows,))])
    state = row.advance(num_steps=1, backend="jax", performance=False).state
    expected = np.zeros((5, 5))
    expected[1, 1:4] = 2 if isinstance(index, tuple) else 1
    np.testing.assert_array_equal(state.ez, expected)


def test_waveform_cache_includes_custom_pulse_inputs():
    @dataclass(frozen=True)
    class Pulse:
        _amplitude: float
        freq0: float = 2e14

        def sample(self, time):
            return np.full_like(time, self._amplitude), np.zeros_like(time)

    beam = GaussianBeamSource(
        center=(0, 0, 0),
        size=(0.8 * um, 0.8 * um, 0),
        waist_radius=0.2 * um,
        source_time=Pulse(1.0),
    )
    sim = Simulation(
        size=(um,) * 3, resolution=0.1 * um, time=np.arange(8) * 1e-16, sources=[beam]
    )
    changed = sim.updated_copy(sources=[beam.updated_copy(source_time=Pulse(2.0))])
    assert sim.compile(backend="jax").sources[0].waveform[0] == 1
    for steps in (8, 3):
        assert (
            changed.compile(num_steps=steps, backend="jax").sources[0].waveform[0] == 2
        )


def test_custom_compiler_cannot_replace_the_standard_monitor_plan():
    from beamz.simulation.compile import compile_program, compile_simulation

    def omit_monitors(request):
        return replace(compile_simulation(request), monitors=())

    sim = Simulation(
        size=(um, um),
        resolution=0.25 * um,
        time=np.arange(5) * 1e-16,
        monitors=[FieldRecorder(("Ez",), name="frames")],
    )
    custom = compile_program(
        sim, backend="jax", num_steps=3, compile_factory=omit_monitors
    )
    assert not custom.monitors
    for steps in (5, 3):
        assert sim.compile(backend="jax", num_steps=steps).monitors[0].name == "frames"


def test_compiled_plan_does_not_keep_compiler_captures_alive():
    import gc
    import weakref

    from beamz.simulation.compile import compile_program, compile_simulation

    def prepare():
        sim = Simulation(size=(um, um), resolution=0.25 * um, time=np.arange(4) * 1e-16)

        def custom(request):
            assert request.run.total_steps == sim.num_steps
            return compile_simulation(request)

        plan = compile_program(sim, backend="jax", compile_factory=custom)
        assert compile_program(sim, backend="jax", compile_factory=custom) is plan
        return weakref.ref(sim), weakref.ref(custom)

    scene, compiler = prepare()
    gc.collect()
    assert scene() is compiler() is None


def test_cached_materials_still_reject_incompatible_mode_monitor():
    sim = Simulation(
        size=(um, um),
        resolution=0.05 * um,
        time=np.arange(4) * 1e-16,
        boundaries=[Bloch(wavevector=(1e6, 0, 0))],
    )
    mode = ModeMonitor(center=(0, 0, 0), size=(0, um, um), freqs=np.array([2e14]))
    sim.compile(backend="jax")
    with pytest.raises(ValueError, match="Bloch mode sources/monitors"):
        sim.updated_copy(monitors=[mode]).compile(backend="jax")


def test_timed_segments_reuse_only_matching_recorder_capacities():
    sim = Simulation(
        size=(um, um),
        resolution=0.25 * um,
        time=np.arange(20) * 1e-16,
        monitors=[FieldRecorder(("Ez",), name="frames", interval=3)],
    )
    grid = sim.compile(num_steps=4, backend="jax").grid
    for start in (0, 5, 9, 0):
        initial = SimulationState.initial(grid, t=sim.time[start], current_step=start)
        run = sim.advance(state=initial, num_steps=4, backend="jax", performance=True)
        assert run.state.recorded_steps[0].shape == ((20 - start + 2) // 3,)
        steps = np.arange(start + 1, start + 5)
        np.testing.assert_array_equal(
            run.results["frames"].field_steps, steps[steps % 3 == 0]
        )


def test_fixed_tail_keeps_the_same_recorder_and_continuation():
    simulation = Simulation(
        size=(um, um),
        resolution=0.25 * um,
        time=np.arange(25) * 1e-16,
        monitors=[FieldRecorder(("Ez",), interval=1, name="frames")],
    )
    first = simulation.advance(num_steps=2, backend="jax", performance=False)
    events = []
    with patch.object(
        execute, "runtime_inputs", wraps=execute.runtime_inputs
    ) as inputs:
        final = simulation.advance(
            state=first.state,
            backend="jax",
            performance=False,
            progress_callback=events.append,
        )
    inputs.assert_called_once()
    assert [event.step for event in events] == [*range(4, 25, 2), 25]
    assert int(first.state.recorded_counts[0]) == 2
    for segment, steps in ((first, 2), (final, 25)):
        clock = segment.results.metadata.time
        np.testing.assert_array_equal(clock, simulation.time[:steps])
        assert not np.shares_memory(clock, simulation.time)
        assert not clock.flags.writeable
    np.testing.assert_array_equal(final.results["frames"].field_steps, np.arange(1, 26))


@pytest.mark.parametrize("hann", [False, True])
def test_adaptive_dft_window_uses_sampled_end_of_step_times(hann):
    simulation = SimpleNamespace(time=[3.0], dt=0.5, num_steps=11)
    spec = SimpleNamespace(
        dft_record_interval=3, dft_t_start=5.0, dft_t_end=8.0, dft_window_code=int(hann)
    )
    assert _configured_dft_weight_sum(simulation, spec) == pytest.approx(
        1 if hann else 3
    )


def test_source_activity_retains_interior_peaks_and_holds_short_waveforms():
    # The pulse at step 6 would be missed by sampling only chunk boundaries.
    pulse = np.zeros(11, np.float32)
    pulse[[1, 6, 9]] = [2.0, 1.5, 0.125]
    long = SimpleNamespace(waveform=pulse)
    short = SimpleNamespace(waveform=np.array([4, 0, 1j]))
    program = SimpleNamespace(sources=[long, short, long])
    activity = schedule._remaining_source_activity(program, len(pulse), stride=4)
    np.testing.assert_array_equal(activity, [1.0, 0.75, 0.25, 0.0])


def test_dft_window_includes_rounded_endpoints_at_nonzero_origin():
    sim = SimpleNamespace(time=[0.1], dt=0.1, num_steps=1000)
    first, last = (0.1 + (step + 1) * 0.1 for step in (3, 12))
    spec = SimpleNamespace(
        dft_record_interval=3, dft_t_start=first, dft_t_end=last, dft_window_code=0
    )
    assert _configured_dft_weight_sum(sim, spec) == 4
    spec.dft_t_start = np.nextafter(first, np.inf)
    spec.dft_t_end = np.nextafter(last, -np.inf)
    assert _configured_dft_weight_sum(sim, spec) == 2


def test_tensor_workspace_uses_clipped_halo_at_each_boundary():
    cross = np.zeros((8, 8, 8, 3), dtype=np.float32)
    cross[0, 3, -1] = 1
    coefficients = SimpleNamespace(
        e_inverse_offdiagonal=compact_tensor_region(cross),
        e_inverse_diagonal_x=np.ones(1),
        e_inverse_diagonal_y=np.ones(2),
        e_inverse_diagonal_z=np.ones(3),
    )
    curls = 1 * 3 * 2 + 2 * 2 * 2 + 2 * 3 * 1
    assert _tensor_workspace(coefficients) == 4 * (curls + 3 * 2 * 3 * 2 + 6)
