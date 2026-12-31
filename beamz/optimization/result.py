"""One inspectable result and non-pickle checkpoint format for inverse design."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import jax
import numpy as np

from beamz._cache_tokens import cache_token
from beamz.devices.sources import ModeSource

from ._checkpoint import load_optimizer_state, save_checkpoint
from ._validation import check_density
from .schedules import OptimizationSchedule
from .topology import _readonly_array


@dataclass(frozen=True)
class OptimizationStep:
    """One update; objective is None unless the new parameters were evaluated.

    evaluations counts the value-and-gradient solves of the update, including
    rejected line-search trials. It is None for optimizers that use one each.
    """

    step: int
    beta: float | None
    objective_before: float
    objective: float | None = None
    gradient_norm: float = 0.0
    max_update: float = 0.0
    elapsed_seconds: float = 0.0
    post_process_val: float = 0.0
    penalty: float = 0.0
    evaluations: int | None = None


@dataclass(frozen=True)
class InverseDesignResult:
    """Latest resumable state, scalar update records, and optional snapshots.

    History scores belong to the parameters before each update. Use
    simulation_data() to evaluate final_params, which includes the last update.
    Only the latest optimizer state is stored, even when snapshots are enabled.
    termination names why the last run ended, for optimizers that can stop early.
    """

    design: Any
    params: tuple
    optimizer_state: Any
    history: tuple[OptimizationStep, ...] = ()
    grad: tuple = ()
    fingerprint: str = ""
    schedule: OptimizationSchedule | None = None
    initial_objective: float | None = None
    total_steps: int | None = None
    _initial_beta: float | None = None
    termination: str | None = None

    @property
    def completed_steps(self):
        return len(self.history)

    @property
    def final_params(self):
        return self.params[-1]

    @property
    def beta(self):
        return self.history[-1].beta if self.history else self._initial_beta

    @property
    def objective(self):
        return self.history[-1].objective if self.history else self.initial_objective

    def settings(self, index=-1):
        index = range(len(self.params))[index]
        step = min(
            max(0, self.completed_steps - 1),
            self.completed_steps + 1 - len(self.params) + index,
        )
        return {} if self.schedule is None else self.schedule.values(step)

    @property
    def schedule_history(self):
        if self.schedule is None:
            return ()
        return tuple(map(self.schedule.values, range(self.completed_steps)))

    def to_simulation(self, index=-1):
        beta = self.beta if self.schedule is None else self.settings(index)["beta"]
        return self.design.to_simulation(self.params[index], beta=beta)

    def simulation_data(self, index=-1):
        beta = self.beta if self.schedule is None else self.settings(index)["beta"]
        return self.design.to_simulation_data(self.params[index], beta=beta)

    def export_design(
        self, index=-1, *, threshold=0.5, mode="contour", sample_spacing=None
    ):
        """Export physical density as contours or exact pixels (lengths in metres)."""
        options = dict(threshold=threshold, mode=mode, sample_spacing=sample_spacing)
        if hasattr(self.design, "topology"):
            return self.design.export_design(self, **options)
        return self.design.export_design(
            self.params[index],
            **options,
            beta=self.settings(index).get("beta"),
        )

    def plot_optimization(self, ax=None):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        for label, values in (
            ("Objective", "objective_before"),
            ("Post-process", "post_process_val"),
            ("Penalty", "penalty"),
        ):
            ax.plot([getattr(h, values) for h in self.history], label=label)
        ax.set(xlabel="Iteration", ylabel="Value")
        ax.legend()
        return ax

    def _append(
        self, params, optimizer_state, record, *, gradient=None, snapshots=False
    ):
        def capture(history, value):
            current = _readonly_array(value)
            return (*history, current) if snapshots else (current,)

        initial = self.initial_objective
        return replace(
            self,
            params=capture(self.params, params),
            optimizer_state=optimizer_state,
            history=(*self.history, record),
            grad=() if gradient is None else capture(self.grad, gradient),
            initial_objective=record.objective_before if initial is None else initial,
        )

    def save(self, path):
        leaves = jax.tree.leaves(self.optimizer_state)
        save_checkpoint(
            path,
            dict(
                schema=2,
                fingerprint=self.fingerprint,
                history=[asdict(h) for h in self.history],
                initial_objective=self.initial_objective,
                total_steps=self.total_steps,
                beta=self.beta,
                termination=self.termination,
                leaf_count=len(leaves),
            ),
            params=np.asarray(self.params),
            grad=np.asarray(self.grad),
            **{f"opt_{i}": np.asarray(v) for i, v in enumerate(leaves)},
        )


TopologyResult = InverseDesignResult


def _checkpoint_fingerprint(spec, simulation, *, legacy_defaults=False):
    if any(
        isinstance(source, ModeSource) and source.band_taper is not None
        for source in simulation.sources
    ):
        # Earlier tapered runs used a different excitation or objective scaling.
        spec = (*spec, "tapered_mode_source_quadrature")
    token = cache_token(spec, legacy_defaults=legacy_defaults)
    return hashlib.sha256(repr(token).encode()).hexdigest()


def load_result(
    path,
    *,
    design,
    fingerprint,
    optimizer,
    shape,
    schedule=None,
    legacy_fingerprint=None,
    prepare_parameters=None,
    bounds=(0.0, 1.0),
):
    """Restore against a known design and optimizer; never deserialize code."""
    with np.load(path, allow_pickle=False) as saved:
        meta = json.loads(str(saved["metadata"]))
        if meta.get("schema") != 2:
            raise ValueError(
                "Unsupported optimization checkpoint schema; start a new run."
            )
        stored_fingerprint = meta.get("fingerprint")
        if stored_fingerprint != fingerprint:
            previous = legacy_fingerprint() if legacy_fingerprint is not None else None
            if previous is None or previous != stored_fingerprint:
                raise ValueError(
                    "Checkpoint belongs to a different design or a different optimization problem."
                )
        params, grads = saved["params"], saved["grad"]
        try:
            history = tuple(OptimizationStep(**h) for h in meta["history"])
            n = len(history)
            if [h.step for h in history] != list(range(1, n + 1)) or any(
                not np.isscalar(v) or not np.isfinite(v)
                for h in history
                for v in asdict(h).values()
                if v is not None
            ):
                raise ValueError("Invalid scalar checkpoint history.")
        except (TypeError, KeyError) as exc:
            raise ValueError("Invalid scalar checkpoint history.") from exc
        if params.ndim != len(shape) + 1 or not 1 <= len(params) <= n + 1:
            raise ValueError("Invalid checkpoint parameter history.")
        check_density(
            params, (len(params), *shape), "Checkpoint parameters", bounds=bounds
        )
        valid_shape = grads.shape == (0,) or (
            grads.ndim == len(shape) + 1
            and grads.shape[1:] == shape
            and len(grads) <= n
        )
        if not valid_shape or not np.isfinite(grads).all():
            raise ValueError("Invalid checkpoint gradient shape or values.")
        parameters = (
            prepare_parameters(params[-1])
            if prepare_parameters is not None
            else jax.numpy.asarray(params[-1], dtype=jax.numpy.float32)
        )
        template = optimizer.init(parameters)
        state = load_optimizer_state(
            saved, template, count=meta["leaf_count"], prefix="opt_"
        )
    total = meta.get("total_steps")
    if total is not None and not 0 <= n <= total:
        raise ValueError("Checkpoint history exceeds its continuation schedule.")
    return InverseDesignResult(
        design,
        tuple(map(_readonly_array, params)),
        state,
        history,
        tuple(map(_readonly_array, grads)),
        fingerprint,
        schedule,
        meta.get("initial_objective"),
        total,
        meta.get("beta"),
        meta.get("termination"),
    )
