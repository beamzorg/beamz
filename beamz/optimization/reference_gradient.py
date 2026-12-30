"""Checkpointed finite-window reference with a compiler memory preflight."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isqrt
from time import perf_counter

import jax
import numpy as np

from .problem import TopologyProblem


@dataclass(frozen=True)
class CheckpointGradientResult:
    value: float
    gradient: np.ndarray
    checkpoint_interval: int
    compiler_memory_bytes: int
    compile_seconds: float
    execution_seconds: float


@dataclass(frozen=True)
class CheckpointGradientPlan:
    checkpoint_interval: int
    compiler_memory_bytes: int
    compile_seconds: float
    _compiled: Callable
    _params: tuple

    def run(self):
        """Execute the compiled reference using the inputs measured at preflight."""
        started = perf_counter()
        value, gradient = jax.block_until_ready(self._compiled(*self._params))
        value, gradient = float(value), np.asarray(gradient)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError(
                "Nonfinite checkpointed reference objective or gradient."
            )
        return CheckpointGradientResult(
            value,
            gradient,
            self.checkpoint_interval,
            self.compiler_memory_bytes,
            self.compile_seconds,
            perf_counter() - started,
        )


def compile_checkpointed_reference_gradient(
    simulation,
    topology,
    objective,
    density,
    *,
    memory_budget_bytes,
    beta=1.0,
    checkpoint_interval=None,
    material_sampling="linear",
):
    """Compile a finite-window gradient that replays segments on the reverse pass.

    The budget is applied to the compiler's executable memory estimate, not
    allocator peak or device capacity. Start near the square-root balance
    between saved segment boundaries and the replay tape for one segment.
    """
    if (
        isinstance(memory_budget_bytes, bool)
        or not isinstance(memory_budget_bytes, (int, np.integer))
        or memory_budget_bytes <= 0
    ):
        raise ValueError("memory_budget_bytes must be a positive integer.")
    if checkpoint_interval is None:
        checkpoint_interval = max(1, isqrt(len(simulation.time)))
    started = perf_counter()
    problem = TopologyProblem(
        simulation,
        topology,
        objective,
        gradient_backend="autodiff",
        checkpoint_interval=checkpoint_interval,
        material_sampling=material_sampling,
    )
    params = problem._parameters(density, beta)
    compiled = problem._value_and_grad.lower(*params).compile()
    analysis = compiled.memory_analysis()
    if analysis is None:
        raise RuntimeError("The backend did not provide a memory estimate.")
    byte_count = (
        analysis.argument_size_in_bytes
        + analysis.output_size_in_bytes
        + analysis.temp_size_in_bytes
        - analysis.alias_size_in_bytes
    )
    if byte_count > memory_budget_bytes:
        raise MemoryError(
            f"Estimated checkpoint gradient memory is {byte_count:,} bytes, "
            f"above budget {memory_budget_bytes:,}; interval={checkpoint_interval}."
        )
    compile_seconds = perf_counter() - started
    return CheckpointGradientPlan(
        checkpoint_interval, byte_count, compile_seconds, compiled, params
    )


def checkpointed_reference_gradient(
    simulation,
    topology,
    objective,
    density,
    *,
    memory_budget_bytes,
    beta=1.0,
    checkpoint_interval=None,
    material_sampling="linear",
):
    """Compile and evaluate the exact finite-window gradient within a memory budget."""
    return compile_checkpointed_reference_gradient(
        simulation,
        topology,
        objective,
        density,
        memory_budget_bytes=memory_budget_bytes,
        beta=beta,
        checkpoint_interval=checkpoint_interval,
        material_sampling=material_sampling,
    ).run()
