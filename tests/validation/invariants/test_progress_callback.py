"""Progress callbacks report completed chunks and the convergence residuals."""

import numpy as np
import pytest

from beamz import (
    LIGHT_SPEED,
    PML,
    AutoTermination,
    Design,
    FieldMonitor,
    GaussianSource,
    Material,
    RunProgress,
    Simulation,
    calc_optimal_fdtd_params,
    um,
)
from beamz.simulation import execute

pytestmark = [pytest.mark.compiled, pytest.mark.component]


def _pulse_simulation(num_steps=420):
    wavelength = 1.0 * um
    resolution, dt = calc_optimal_fdtd_params(
        wavelength, 1.0, dims=2, points_per_wavelength=10
    )
    time = np.arange(num_steps, dtype=float) * dt
    step = np.arange(num_steps)
    frequency = LIGHT_SPEED / wavelength
    signal = np.exp(-0.5 * ((step - 24) / 7) ** 2) * np.cos(
        2.0 * np.pi * frequency * time
    )
    signal[65:] = 0.0
    return Simulation(
        design=Design(width=8 * um, height=8 * um, material=Material(permittivity=1.0)),
        sources=(
            GaussianSource(position=(2 * um, 4 * um), width=0.3 * um, signal=signal),
        ),
        monitors=(
            FieldMonitor(
                center=(6 * um, 4 * um, 0.0),
                size=(0.0, 4 * um, 0.0),
                freqs=(frequency,),
                fields=("Ez",),
                name="output",
            ),
        ),
        boundaries=(PML(thickness=wavelength),),
        time=time,
        resolution=resolution,
    )


def test_termination_callback_reports_each_check(capsys):
    simulation = _pulse_simulation()
    policy = AutoTermination(chunk_steps=30, monitor_names=("output",))
    events: list[RunProgress] = []

    results = simulation.run(
        termination=policy, performance=False, progress_callback=events.append
    )

    report = results.termination
    assert capsys.readouterr().out == ""
    assert [e.step for e in events] == list(
        range(policy.chunk_steps, report.steps + 1, policy.chunk_steps)
    )
    assert all(e.total_steps == simulation.num_steps for e in events)
    assert np.all(np.diff([e.elapsed for e in events]) >= 0)
    last = events[-1]
    assert last.step == report.steps
    assert last.field_decay == report.field_decay
    assert last.monitor_change == report.monitor_change
    assert last.source_decay == report.source_decay
    assert last.consecutive_checks == report.consecutive_checks
    assert last.time == pytest.approx(report.time)
    assert events[0].monitor_change is None


@pytest.mark.parametrize(
    ("fields_finite", "reason"),
    [(False, "nonfinite"), (True, "diverged")],
)
def test_failure_callback_matches_termination_report(
    monkeypatch, fields_finite, reason
):
    simulation = _pulse_simulation(num_steps=100)
    policy = AutoTermination(
        chunk_steps=15,
        field_decay=1.0,
        monitor_change=None,
        source_decay=1.0,
        growth_checks=1,
    )
    # A finite doubling triggers divergence after one successful check. An
    # invalid field at the same point exercises the nonfinite termination path.
    diagnostics = iter(((1.0, 1.0, True), (2.0, 1.0, fields_finite)))
    monkeypatch.setattr(
        execute.schedule, "_field_diagnostics", lambda *_: next(diagnostics)
    )
    events: list[RunProgress] = []

    results = simulation.run(
        termination=policy, performance=False, progress_callback=events.append
    )

    report = results.termination
    assert report.reason == reason
    assert report.steps == 30
    assert [event.step for event in events] == [15, 30]
    last = events[-1]
    assert last.time == pytest.approx(report.time)
    assert last.energy == report.energy
    assert last.field_decay == report.field_decay
    assert last.monitor_change == report.monitor_change
    assert last.source_decay == report.source_decay
    assert last.consecutive_checks == report.consecutive_checks == 1


def test_fixed_run_callback_reports_completed_steps(capsys):
    simulation = _pulse_simulation(num_steps=203)
    events: list[RunProgress] = []

    results = simulation.run(performance=False, progress_callback=events.append)

    assert capsys.readouterr().out == ""
    steps = [e.step for e in events]
    assert steps == sorted(steps) and steps[-1] == simulation.num_steps
    assert all(e.total_steps == simulation.num_steps for e in events)
    assert all(e.field_decay is None for e in events)
    assert events[-1].fraction == 1.0
    reference = simulation.run(performance=False)
    np.testing.assert_allclose(
        results["output"].get_dft_component("Ez"),
        reference["output"].get_dft_component("Ez"),
    )


def test_advance_callback_counts_from_continuation_state():
    simulation = _pulse_simulation(num_steps=200)
    first = simulation.advance(num_steps=80, performance=False)
    events: list[RunProgress] = []

    segment = simulation.advance(
        state=first.state,
        num_steps=63,
        performance=True,
        progress_callback=events.append,
    )

    assert [event.step for event in events] == [*range(84, 143, 4), 143]
    assert all(event.total_steps == 143 for event in events)
    assert segment.results.performance.steps == 63
    assert segment.results.cuda_plan["state_ownership"] == "preserved"
    reference = simulation.advance(state=first.state, num_steps=63, performance=False)
    np.testing.assert_array_equal(segment.state.ez, reference.state.ez)
    np.testing.assert_array_equal(segment.state.dft_vec_re, reference.state.dft_vec_re)
    np.testing.assert_array_equal(
        segment.state.dft_weight_sum, reference.state.dft_weight_sum
    )


@pytest.mark.parametrize("adaptive", [False, True])
def test_repeated_chunks_place_state_only_once(monkeypatch, adaptive):
    simulation = _pulse_simulation(num_steps=100)
    placements = []
    events = []
    prepare = execute.sharding_runtime.prepare_state

    def track_placement(program, state, **kwargs):
        placements.append(program.config.num_steps)
        return prepare(program, state, **kwargs)

    monkeypatch.setattr(execute.sharding_runtime, "prepare_state", track_placement)
    simulation.run(
        backend="jax",
        performance=False,
        progress_callback=events.append,
        termination=AutoTermination(chunk_steps=5, min_steps=200) if adaptive else None,
    )
    assert len(events) == 20
    assert placements == [5]
