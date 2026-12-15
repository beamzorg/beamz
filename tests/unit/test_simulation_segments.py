"""Execution planning, adaptive observations and memory accounting."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from beamz import AutoTermination, FieldRecorder, Simulation, um
from beamz.simulation.execute import _configured_dft_weight_sum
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
