"""Adam workflow and inspectable, non-pickle optimization histories."""

import inspect
import time
import types
from dataclasses import dataclass
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

from beamz._cache_tokens import cache_token
from beamz.simulation.differentiable import TOPOLOGY_NUMERICS_VERSION

from ._validation import step_count
from .design import InverseDesign
from .objectives import ModalObjective
from .region import FilterProject, Specification
from .result import (
    InverseDesignResult,
    OptimizationStep,
    _checkpoint_fingerprint,
    load_result,
)
from .schedules import OptimizationSchedule
from .topology import _readonly_array as _frozen


def _bounded_update(optimizer, params, state, gradient):
    updates, state = optimizer.update(-gradient, state, params)
    updated = jnp.clip(params + cast(jax.Array, updates), 0, 1)
    return updated, state, jnp.max(jnp.abs(updated - params))


def _optimize(
    result,
    stop,
    *,
    evaluate,
    optimizer,
    settings,
    update=None,
    evaluate_after=None,
    snapshots=False,
    score_sign=1,
    checkpoint=None,
    checkpoint_every=1,
    callback=None,
):
    """Shared gradient/update/history loop for rectangular and arbitrary-mask designs."""
    step_count(checkpoint_every, "checkpoint_every", minimum=1)
    if stop < result.completed_steps:
        raise ValueError("steps must be at least the number of completed steps.")
    initial_steps = result.completed_steps
    store_gradient = update is None
    params = jnp.asarray(result.final_params) if store_gradient else result.final_params
    advance = partial(_bounded_update, optimizer) if update is None else update
    state = result.optimizer_state
    for index in range(initial_steps, stop):
        start = time.perf_counter()
        current = settings(index)
        value, gradient = evaluate(params, **current)
        if isinstance(value, tuple):
            score, (post, penalty) = value
        else:
            score, post, penalty = value, value, 0.0
        score, post, penalty = map(float, (score, post, penalty))
        finite = np.isfinite([score, post, penalty]).all()
        if not finite or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite objective, penalty, or gradient.")
        params, state, change = advance(params, state, gradient)
        after = None if evaluate_after is None else evaluate_after(params, **current)
        record = OptimizationStep(
            index + 1,
            cast(float | None, current.get("beta")),
            score * score_sign,
            after,
            float(np.linalg.norm(gradient)),
            float(change),
            time.perf_counter() - start,
            post,
            penalty,
        )
        result = result._append(
            params,
            state,
            record,
            snapshots=snapshots,
            gradient=gradient if store_gradient else None,
        )
        if checkpoint is not None and (
            record.step % checkpoint_every == 0 or record.step == stop
        ):
            result.save(checkpoint)
        if callback is not None:
            callback(result)
    if checkpoint is not None and stop == initial_steps:
        result.save(checkpoint)
    return result


def _function_token(function, seen=None, *, legacy_defaults=False):
    """Include closure/configuration values, not merely a callable's name."""
    seen = set() if seen is None else seen
    if id(function) in seen:
        return (function.__module__, function.__qualname__)
    if not isinstance(function, types.FunctionType):
        raise TypeError("For callable objects, supply objective_id.")
    seen.add(id(function))

    def token(value):
        if isinstance(value, types.ModuleType):
            return ("module", value.__name__)
        if inspect.isfunction(value) and value.__module__ == function.__module__:
            return _function_token(value, seen, legacy_defaults=legacy_defaults)
        if isinstance(value, types.CodeType):
            return (
                value.co_code.hex(),
                tuple(map(token, value.co_consts)),
                value.co_names,
            )
        return cache_token(value, legacy_defaults=legacy_defaults)

    closure = inspect.getclosurevars(function)
    captured = {**closure.globals, **closure.nonlocals}
    return (
        token(function.__code__),
        token(function.__defaults__),
        token(function.__kwdefaults__),
        tuple(sorted((name, token(value)) for name, value in captured.items())),
    )


def _check_specification(optimizer):
    """Validate the fields that every optimizer shares."""
    schedule = optimizer.schedule
    if schedule is not None:
        if not isinstance(schedule, OptimizationSchedule):
            raise TypeError("schedule must be an OptimizationSchedule.")
        if (
            schedule.beta is not None
            and not optimizer.design.design_region._has_transform(FilterProject)
        ):
            raise ValueError("A beta schedule requires a FilterProject transformation.")
    if optimizer.objective_id is not None and (
        not isinstance(optimizer.objective_id, str) or not optimizer.objective_id
    ):
        raise ValueError("objective_id must be a nonempty string.")


def _optimizer_fingerprint(
    optimizer, hyperparameters, post_process_fn, *, legacy_defaults=False
):
    """Identify the design, objective and update rule that a checkpoint belongs to."""
    if not callable(post_process_fn):
        raise TypeError("Supply a callable post_process_fn.")
    token = partial(cache_token, legacy_defaults=legacy_defaults)
    function_token = partial(_function_token, legacy_defaults=legacy_defaults)
    identify = token if isinstance(post_process_fn, ModalObjective) else function_token
    # Also track captured configuration in user-defined transformations and
    # penalties; a function's qualified name alone does not identify it.
    region = optimizer.design.design_region
    pipeline = tuple(
        function_token(fn) if inspect.isfunction(fn) else token(fn)
        for fn in region.transformations + region.penalties
    )
    return _checkpoint_fingerprint(
        (
            TOPOLOGY_NUMERICS_VERSION,
            optimizer.design,
            *hyperparameters,
            optimizer.maximize,
            optimizer.objective_id or identify(post_process_fn),
            pipeline,
            optimizer.schedule,
            region.penalty_input,
            optimizer.design.adjoint_source_grouping,
        ),
        optimizer.design.simulation,
        legacy_defaults=legacy_defaults,
    )


@dataclass(frozen=True)
class AdamOptimizer(Specification):
    """Run or resume a differentiable objective to a target total step count.

    Scalar history and the latest state are retained by default. Enable
    store_full_results to retain parameter and gradient snapshots as well.
    """

    design: InverseDesign
    learning_rate: float
    maximize: bool = True
    store_full_results: bool = False
    objective_id: str | None = None
    schedule: OptimizationSchedule | None = None

    def __post_init__(self):
        _check_specification(self)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")

    def _fingerprint(self, post_process_fn, *, legacy_defaults=False):
        return _optimizer_fingerprint(
            self,
            (self.learning_rate,),
            post_process_fn,
            legacy_defaults=legacy_defaults,
        )

    def run(
        self,
        objective,
        callback=None,
        *,
        steps,
        resume=None,
        checkpoint=None,
        checkpoint_every=1,
    ):
        """Reach steps total updates; resume accepts a result or checkpoint path.

        callback(result) receives each completed update. The final checkpoint is
        always saved, including when checkpoint_every exceeds the run length.
        """
        steps = step_count(steps, "steps")
        fingerprint = self._fingerprint(objective)
        optimizer = optax.adam(self.learning_rate)
        if resume is None:
            params = self.design.design_region.initial_parameters
            result = InverseDesignResult(
                self.design,
                (_frozen(params),),
                optimizer.init(jnp.asarray(params)),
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
        return _optimize(
            result,
            steps,
            evaluate=jax.value_and_grad(evaluate, has_aux=True),
            optimizer=optimizer,
            settings=lambda i: {} if self.schedule is None else self.schedule.values(i),
            snapshots=self.store_full_results,
            score_sign=1 if self.maximize else -1,
            checkpoint=checkpoint,
            checkpoint_every=checkpoint_every,
            callback=callback,
        )

    def load_result(self, path, post_process_fn):
        return load_result(
            path,
            design=self.design,
            fingerprint=self._fingerprint(post_process_fn),
            optimizer=optax.adam(self.learning_rate),
            shape=self.design.design_region.params_shape,
            schedule=self.schedule,
            legacy_fingerprint=(
                (lambda: self._fingerprint(post_process_fn, legacy_defaults=True))
                if self.design.backend == "jax"
                else None
            ),
        )
