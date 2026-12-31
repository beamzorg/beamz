"""Bounded quasi-Newton workflow built on SciPy's L-BFGS-B."""

import time
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ._validation import step_count
from .design import InverseDesign
from .optimizer import _check_specification, _optimizer_fingerprint
from .region import Specification
from .result import InverseDesignResult, OptimizationStep, load_result
from .schedules import OptimizationSchedule
from .topology import _readonly_array


class _Evaluation(NamedTuple):
    """The solve at one point: what a checkpoint keeps of the accepted one.

    Only the point is resumable. SciPy does not expose its curvature history in
    a portable form, so that is rebuilt after a restart.
    """

    scores: np.ndarray  # score (to maximize), post-process value, penalty
    gradient: np.ndarray
    known: np.ndarray  # False before the first solve


class _AcceptedPoint:
    """Checkpoint template with the interface of an optax optimizer."""

    @staticmethod
    def init(params):
        shape = np.shape(params)
        return _Evaluation(
            np.zeros(3), np.zeros(shape, dtype=np.float32), np.array(False)
        )


class _OutOfEvaluations(Exception):
    """Leave SciPy when the next trial would exceed the evaluation budget."""


def _solve(evaluate, params, settings):
    value, gradient = evaluate(jnp.asarray(params), **settings)
    score, (post, penalty) = value
    scores = np.array([float(v) for v in (score, post, penalty)])
    gradient = np.asarray(gradient)
    if not np.isfinite(scores).all() or not np.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite objective, penalty, or gradient.")
    return _Evaluation(scores, gradient, np.array(True))


def _run_lbfgsb(
    result,
    stop,
    *,
    evaluate,
    bounds,
    settings,
    options,
    max_evaluations=None,
    snapshots=False,
    score_sign=1,
    checkpoint=None,
    checkpoint_every=1,
    callback=None,
):
    """Record each accepted iterate until stop, convergence, or an empty budget."""
    step_count(checkpoint_every, "checkpoint_every", minimum=1)
    if max_evaluations is not None:
        step_count(max_evaluations, "max_evaluations", minimum=1)
    if stop < result.completed_steps:
        raise ValueError("steps must be at least the number of completed steps.")
    shape = np.shape(result.final_params)
    # Solves use float32. Bounds rounded to float32 stay satisfied when an
    # iterate is rounded too.
    low, high = (float(np.float32(bound)) for bound in bounds)
    # Trials since the last accepted point, by the exact parameters solved.
    solved: dict[bytes, _Evaluation] = {}
    used = 0
    since_accepted = 0
    started = time.perf_counter()

    def as_params(vector):
        # Adding zero turns -0.0 into 0.0, so equal parameters have equal bytes.
        return np.asarray(vector, dtype=np.float32).reshape(shape) + np.float32(0)

    def objective(vector, current):
        nonlocal used, since_accepted
        params = as_params(vector)
        key = params.tobytes()
        if key not in solved:
            if max_evaluations is not None and used >= max_evaluations:
                raise _OutOfEvaluations
            used += 1
            since_accepted += 1
            solved[key] = _solve(evaluate, params, current)
        point = solved[key]
        gradient = -np.asarray(point.gradient, dtype=np.float64).ravel()
        return -float(point.scores[0]), gradient

    def accept(vector, current):
        nonlocal result, since_accepted, started
        params = as_params(vector)
        key = params.tobytes()
        point, previous = solved[key], result.optimizer_state
        score, post, penalty = map(float, previous.scores)
        now = time.perf_counter()
        record = OptimizationStep(
            result.completed_steps + 1,
            current.get("beta"),
            score * score_sign,
            float(point.scores[0]) * score_sign,
            float(np.linalg.norm(previous.gradient)),
            float(np.max(np.abs(params - result.final_params))),
            now - started,
            post,
            penalty,
            since_accepted,
        )
        result = result._append(
            params, point, record, snapshots=snapshots, gradient=previous.gradient
        )
        solved.clear()
        solved[key] = point
        since_accepted = 0
        if checkpoint is not None and record.step % checkpoint_every == 0:
            result.save(checkpoint)
        if callback is not None:
            callback(result)
        started = time.perf_counter()

    reason = "steps"
    known = result.optimizer_state
    if known.known and result.completed_steps:
        # The accepted point was solved with the settings of its own update.
        last = settings(result.completed_steps - 1)
        solved[as_params(result.final_params).tobytes()] = known
    else:
        last = None
    while result.completed_steps < stop:
        first = result.completed_steps
        current = settings(first)
        if last is not None and current != last:
            # The objective changed: earlier solves and curvature do not apply.
            solved.clear()
        last = current
        until = first + 1
        while until < stop and settings(until) == current:
            until += 1
        start = np.asarray(result.final_params, dtype=np.float64).ravel()
        try:
            objective(start, current)
            point = solved[as_params(start).tobytes()]
            result = replace(result, optimizer_state=point)
            outcome = minimize(
                objective,
                start,
                args=(current,),
                jac=True,
                method="L-BFGS-B",
                bounds=[(low, high)] * start.size,
                callback=partial(accept, current=current),
                options={
                    **options,
                    "maxiter": until - first,
                    "maxfun": np.iinfo(np.int32).max,
                },
            )
        except _OutOfEvaluations:
            reason = "evaluations"
            break
        if result.completed_steps < until:
            reason = "converged" if outcome.status == 0 else "line_search"
            break
    result = replace(result, termination=reason)
    if checkpoint is not None:
        result.save(checkpoint)
    return result


@dataclass(frozen=True)
class LBFGSBOptimizer(Specification):
    """Run or resume bounded L-BFGS-B to a target number of accepted updates.

    Each update is one accepted quasi-Newton iterate and can need several
    value-and-gradient solves, which its history record counts. Bounds come from
    the design region. The run ends early when the relative improvement of an
    update falls below ftol, or when no component of the projected gradient
    exceeds gtol; result.termination is then "converged". The ftol default stays
    above the rounding noise of float32 solves.

    history_size is the number of past updates that approximate the curvature. That
    history is not part of a checkpoint. A resumed run starts from the accepted
    parameters without solving them again, but rebuilds the curvature, so it can
    differ from an uninterrupted one. A schedule change resets the curvature too:
    prefer a StepSchedule, which keeps each value for many updates, to a
    LinearSchedule, which would make every update a scaled gradient step.
    """

    design: InverseDesign
    maximize: bool = True
    store_full_results: bool = False
    objective_id: str | None = None
    schedule: OptimizationSchedule | None = None
    history_size: int = 10
    ftol: float = 1e-6
    gtol: float = 0.0

    def __post_init__(self):
        _check_specification(self)
        step_count(self.history_size, "history_size", minimum=1)
        for name in ("ftol", "gtol"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")

    def _fingerprint(self, post_process_fn):
        return _optimizer_fingerprint(
            self,
            ("L-BFGS-B", self.history_size, self.ftol, self.gtol),
            post_process_fn,
        )

    def run(
        self,
        objective,
        callback=None,
        *,
        steps,
        max_evaluations=None,
        resume=None,
        checkpoint=None,
        checkpoint_every=1,
    ):
        """Reach steps total accepted updates, or stop early.

        max_evaluations limits the value-and-gradient solves of this call. When
        it runs out, the last accepted update is returned, which is the best one
        found under its schedule settings. result.termination is "steps",
        "evaluations", "converged", or "line_search" when no trial improved the
        objective. callback(result) receives each accepted update.
        """
        steps = step_count(steps, "steps")
        fingerprint = self._fingerprint(objective)
        if resume is None:
            params = self.design.design_region.initial_parameters
            result = InverseDesignResult(
                self.design,
                (_readonly_array(params),),
                _AcceptedPoint.init(params),
                fingerprint=fingerprint,
                schedule=self.schedule,
            )
        else:
            result = (
                resume
                if isinstance(resume, InverseDesignResult)
                else self.load_result(resume, objective)
            )
            if result.fingerprint != fingerprint:
                raise ValueError(
                    "Result belongs to a different design, objective, or optimizer."
                )
        evaluate = partial(
            self.design._evaluate, post_process_fn=objective, maximize=self.maximize
        )
        return _run_lbfgsb(
            result,
            steps,
            evaluate=jax.value_and_grad(evaluate, has_aux=True),
            bounds=self.design.design_region.parameter_bounds,
            settings=lambda i: {} if self.schedule is None else self.schedule.values(i),
            options={
                "maxcor": self.history_size,
                "ftol": self.ftol,
                "gtol": self.gtol,
            },
            max_evaluations=max_evaluations,
            snapshots=self.store_full_results,
            score_sign=1 if self.maximize else -1,
            checkpoint=checkpoint,
            checkpoint_every=checkpoint_every,
            callback=callback,
        )

    def load_result(self, path, post_process_fn):
        region = self.design.design_region
        return load_result(
            path,
            design=self.design,
            fingerprint=self._fingerprint(post_process_fn),
            optimizer=_AcceptedPoint,
            shape=region.params_shape,
            schedule=self.schedule,
            bounds=region.parameter_bounds,
        )
