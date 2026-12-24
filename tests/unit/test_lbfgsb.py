"""Bounded L-BFGS-B bookkeeping on problems with known solutions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import beamz.optimization as bi
from beamz.optimization.lbfgsb import _AcceptedPoint, _run_lbfgsb

pytestmark = pytest.mark.optimization

OPTIONS = {"maxcor": 10, "ftol": 0.0, "gtol": 1e-6}
# A coupled quadratic: clipping its free minimum does not solve it.
CURVATURE = np.array([[4.0, 1.5, 0.0], [1.5, 3.0, -1.0], [0.0, -1.0, 2.0]])


class Counted:
    """A jax.value_and_grad objective that logs the parameters it solves."""

    def __init__(self, target):
        matrix, target = jnp.asarray(CURVATURE), jnp.asarray(target)

        def score(params, weight=1.0):
            offset = params - target
            post = -0.5 * weight * offset @ matrix @ offset
            return post, (post, jnp.asarray(0.0))

        self.solve = jax.value_and_grad(score, has_aux=True)
        self.points = []

    def __call__(self, params, **settings):
        self.points.append((np.asarray(params).tobytes(), tuple(settings.items())))
        return self.solve(params, **settings)


class Valley(Counted):
    """Rosenbrock's function: many updates, some of them with several trials."""

    def __init__(self):
        def score(params, weight=1.0):
            x, y = params[:-1], params[1:]
            post = -weight * jnp.sum(10 * (y - x**2) ** 2 + (0.9 - x) ** 2)
            return post, (post, jnp.asarray(0.0))

        self.solve = jax.value_and_grad(score, has_aux=True)
        self.points = []


VALLEY_START = [0.05, 0.9, 0.1]


def start(params):
    params = np.asarray(params, dtype=np.float32)
    return bi.InverseDesignResult(None, (params,), _AcceptedPoint.init(params))


def run(evaluate, result, steps, bounds=(0.0, 1.0), **kwargs):
    kwargs = {"settings": lambda i: {}, "options": OPTIONS, **kwargs}
    return _run_lbfgsb(result, steps, evaluate=evaluate, bounds=bounds, **kwargs)


def bounded_solution(target, low, high):
    """Projected gradient descent to the same bounded minimum."""
    x = np.zeros(3)
    for _ in range(4000):
        x = np.clip(x - 0.15 * CURVATURE @ (x - target), low, high)
    return x


@pytest.mark.parametrize(
    ("bounds", "initial", "target"),
    [
        ((0.0, 1.0), [0.5, 0.5, 0.5], [1.6, 0.4, -0.7]),
        ((-1.0, 1.0), [0.0, 0.0, 0.0], [-1.8, 0.3, 1.9]),
        ((-0.1, 0.3), [0.0, 0.0, 0.0], [-1.8, 0.3, 1.9]),
    ],
)
def test_solution_on_the_boundary(bounds, initial, target):
    evaluate = Counted(target)
    result = run(evaluate, start(initial), 50, bounds)
    expected = bounded_solution(np.asarray(target), *bounds)
    assert np.isin(np.round(expected, 6), bounds).any()
    np.testing.assert_allclose(result.final_params, expected, atol=1e-4)
    # The float32 parameters themselves respect the float32 bounds.
    assert result.final_params.min() >= np.float32(bounds[0])
    assert result.final_params.max() <= np.float32(bounds[1])
    assert result.termination == "converged"
    assert result.completed_steps < 50


def test_history_counts_updates_and_solves_without_duplicates():
    evaluate = Valley()
    seen = []
    result = run(evaluate, start(VALLEY_START), 4, snapshots=True, callback=seen.append)
    assert result.termination == "steps"
    assert [r.completed_steps for r in seen] == [1, 2, 3, 4]
    assert [h.step for h in result.history] == [1, 2, 3, 4]
    assert sum(h.evaluations for h in result.history) == len(evaluate.points)
    assert len(set(evaluate.points)) == len(evaluate.points)

    # Each record scores the parameters before and after its own update.
    for index, record in enumerate(result.history):
        before, after = (
            float(evaluate.solve(jnp.asarray(p))[0][0])
            for p in result.params[index : index + 2]
        )
        assert record.objective_before == pytest.approx(before)
        assert record.post_process_val == pytest.approx(before)
        assert record.objective == pytest.approx(after)
        assert after > before
    assert result.objective == result.history[-1].objective
    assert result.initial_objective == result.history[0].objective_before


def test_minimizing_reports_the_sign_of_the_objective():
    maximized = run(Valley(), start(VALLEY_START), 3)
    minimized = run(Valley(), start(VALLEY_START), 3, score_sign=-1)
    assert minimized.objective == -maximized.objective
    np.testing.assert_array_equal(minimized.final_params, maximized.final_params)


@pytest.mark.parametrize("budget", [1, 2, 3, 5, 9])
def test_evaluation_budget_returns_the_last_accepted_update(budget):
    unlimited = run(Valley(), start(VALLEY_START), 50, snapshots=True)
    evaluate = Valley()
    result = run(evaluate, start(VALLEY_START), 50, max_evaluations=budget)
    assert len(evaluate.points) == budget
    assert result.termination == "evaluations"
    affordable = np.cumsum([h.evaluations for h in unlimited.history]) <= budget
    assert result.completed_steps == affordable.sum()
    np.testing.assert_array_equal(
        result.final_params, unlimited.params[result.completed_steps]
    )


def test_resuming_reuses_the_accepted_solve():
    partial = run(Valley(), start(VALLEY_START), 2)
    evaluate = Valley()
    resumed = run(evaluate, partial, 50)
    assert np.asarray(partial.final_params).tobytes() not in [
        point for point, _ in evaluate.points
    ]
    assert [h.step for h in resumed.history] == list(
        range(1, resumed.completed_steps + 1)
    )
    assert resumed.history[:2] == partial.history
    uninterrupted = run(Valley(), start(VALLEY_START), 50)
    np.testing.assert_allclose(
        resumed.final_params, uninterrupted.final_params, atol=1e-3
    )
    # Nothing is left to do for a target already reached.
    again = Valley()
    assert run(again, partial, 2).final_params is partial.final_params
    assert not again.points


def test_schedule_change_solves_again_and_restarts():
    evaluate = Valley()

    def settings(index):
        return {"weight": 1.0 if index < 2 else 3.0}

    result = run(evaluate, start(VALLEY_START), 4, settings=settings, snapshots=True)
    assert result.completed_steps == 4
    assert len(set(evaluate.points)) == len(evaluate.points)
    # The third update starts from the second one's parameters under new settings.
    switched = result.params[2]
    assert (switched.tobytes(), (("weight", 1.0),)) in evaluate.points
    assert (switched.tobytes(), (("weight", 3.0),)) in evaluate.points
    assert result.history[2].objective_before == pytest.approx(
        3 * result.history[1].objective
    )
    resumed = run(
        Valley(),
        run(Valley(), start(VALLEY_START), 2, settings=settings),
        4,
        settings=settings,
    )
    # The switch resets the curvature anyway, so stopping there changes nothing.
    np.testing.assert_array_equal(resumed.final_params, result.final_params)


def test_convergence_and_line_search_failure_are_told_apart():
    at_optimum = run(Counted([0.2, 0.4, 0.7]), start([0.2, 0.4, 0.7]), 5)
    assert at_optimum.termination == "converged"
    assert at_optimum.completed_steps == 0

    def wrong_gradient(params):
        value = -jnp.sum(params**2)
        return (value, (value, jnp.asarray(0.0))), 2 * params

    failed = run(wrong_gradient, start([0.5] * 3), 5)
    assert failed.termination == "line_search"
    np.testing.assert_array_equal(failed.final_params, np.float32([0.5] * 3))


def test_rejects_nonfinite_solves_and_bad_limits():
    def nonfinite(params):
        value = jnp.asarray(jnp.nan)
        return (value, (value, value)), params

    with pytest.raises(FloatingPointError):
        run(nonfinite, start([0.5] * 3), 1)
    evaluate = Valley()
    with pytest.raises(ValueError, match="max_evaluations"):
        run(evaluate, start(VALLEY_START), 1, max_evaluations=0)
    with pytest.raises(ValueError, match="checkpoint_every"):
        run(evaluate, start(VALLEY_START), 1, checkpoint_every=0)
    with pytest.raises(ValueError, match="completed steps"):
        run(evaluate, run(evaluate, start(VALLEY_START), 2), 1)
