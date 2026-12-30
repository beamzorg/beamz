"""Estimate the concurrent Metal and JAX buffers of a material pullback."""

import os
from math import isqrt

from . import driver


def memory_budget():
    override = os.getenv("BEAMZ_METAL_MEMORY_MB")
    if override is not None:
        mb = int(override)
        if mb < 1:
            raise ValueError("BEAMZ_METAL_MEMORY_MB must be a positive integer")
        return mb << 20
    # Leave space for the application, JAX executables and the window server.
    return driver.driver().bz_working_set() * 3 // 4


def tape_plan(steps, sites, slots, active, interval, *, automatic, local, budget):
    """Choose the fastest fitting strategy, preserving explicit chunk widths."""
    field = 24 * sites
    memory = 8 * slots
    snapshot = field + memory
    curl = 12 * active
    # Forward state, adjoint, CPML scratch, Yee coefficients, gradients and
    # their JAX counterparts. One extra working state is live during replay.
    base = 2 * snapshot + memory + 4 * 12 * sites
    limit = (2**32 - 1) // curl

    def choice(width):
        replay = width < steps
        snapshots = (steps - 1) // width * snapshot
        tape = width * curl
        # A direct history exists both as the JAX residual and its Metal copy.
        peak = base + snapshots + tape + (snapshot if replay else tape)
        return dict(
            checkpoint_interval=width if replay else 0,
            material_tape="replay" if replay else "electric_curl",
            tape_bytes=tape,
            checkpoint_bytes=snapshots,
            estimated_peak_bytes=peak,
            memory_budget_bytes=budget,
        )

    if not limit:
        raise ValueError("A single Metal curl frame exceeds the 32-bit tape limit")
    width = min(interval or steps, steps)
    direct = local and (automatic or active * width <= 2 * sites)
    if direct and steps <= limit and choice(steps)["estimated_peak_bytes"] <= budget:
        return choice(steps)
    if automatic:
        width = min(width, limit)
        if choice(width)["estimated_peak_bytes"] > budget:
            # Search the distinct checkpoint counts, O(sqrt(steps)) candidates.
            n = steps - 1
            small = range(1, isqrt(n) + 1)
            widths = set(small) | {n // k + 1 for k in small} | {1}
            width = min(
                (k for k in widths if k <= limit),
                key=lambda k: choice(k)["estimated_peak_bytes"],
            )
    if width > limit:
        raise ValueError(
            f"Metal curl tape too large, use checkpoint_interval <= {limit}"
        )
    plan = choice(width)
    if plan["estimated_peak_bytes"] > budget:
        raise MemoryError(
            f"Estimated Metal pullback needs {plan['estimated_peak_bytes']} bytes, "
            f"budget is {budget}. Try automatic checkpointing, a smaller grid "
            "or adjust BEAMZ_METAL_MEMORY_MB."
        )
    return plan
