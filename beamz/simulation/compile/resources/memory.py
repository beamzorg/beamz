"""Capacity-aware CUDA scheduling, independent of input-buffer ownership.

This is a conservative workspace estimate, not an allocator reservation. A
choice is frozen when a scan is built; it does not change inside a timestep.
"""

from __future__ import annotations

import math
import os
from dataclasses import fields
from typing import Any

import jax

from beamz.simulation.compile.resources import _cuda_abi as abi


def _rotated_block_workspace_bytes(program) -> int:
    """Budget dense coefficient expansion and index scratch for rotated headers.

    Constant-block headers encode canonical flat order. Rotation currently
    restores dense float32 source coefficients; the original tiny codebooks
    cannot stand in for the size of these runtime arrays.
    """
    if program.config.cuda_storage_axes == (0, 1, 2):
        return 0
    return 2 * sum(
        math.prod(program.boundary.logical_component_shapes["E" + c]) * 4
        for c in "xyz"
        if (
            getattr(program.coefficients, "e_source_" + c).ndim == 2
            and str(getattr(program.coefficients, "e_source_" + c).dtype) == "int32"
        )
    )


def cuda_memory_policy_from_env() -> str:
    policy = os.environ.get("BEAMZ_CUDA_MEMORY_POLICY", "auto").strip().lower()
    if policy not in {"auto", "speed", "capacity"}:
        raise ValueError("BEAMZ_CUDA_MEMORY_POLICY must be auto, speed, or capacity")
    return policy


def _tensor_workspace(coefficients):
    """Count corrected curls, halo-padded cross terms and scaled diagonals."""
    from beamz.simulation.compile.arrays.tensor_regions import (
        TensorRegion,
        _cell_support,
    )

    cross = coefficients.e_inverse_offdiagonal
    if isinstance(cross, TensorRegion):
        cells, _ = _cell_support(cross.bounds, cross.node_shape)
        shape = tuple(region.stop - region.start + 1 for region in cells)
    else:
        shape = cross.shape[:3]
    curls = sum(
        math.prod(size - (axis == component) for axis, size in enumerate(shape))
        for component in range(3)
    )
    diagonal = sum(
        getattr(coefficients, f"e_inverse_diagonal_{axis}").size for axis in "xyz"
    )
    return 4 * (curls + 3 * math.prod(shape) + diagonal)


def cuda_workspace_estimate(
    program, *, donate_state: bool, mstep_plan=None, mstep=False, low_memory=False
) -> int:
    """Estimate optional fast-schedule workspace on the busiest device.

    Include both field banks for pair kernels, rotated materials for layout
    transforms, replicated normal CPML slabs, and retained input ownership.
    This intentionally overestimates rather than promising an exact peak.
    With mstep=True and no plan, count only unavoidable mstep allocations. This
    is a lower bound for early rejection, not permission to skip the full check.
    """
    layout, cfg = program.sharding.layout, program.config
    coefficients, cpml = program.coefficients, program.boundary.cpml
    count = layout.num_devices if layout.enabled else 1
    fields = (
        sum(math.prod(shape) * 4 for shape in layout.padded_shapes.values()) // count
    )
    psi = sum(
        math.prod(term.slab.shape)
        * 4
        // (count if layout.enabled and term.axis != layout.axis else 1)
        for term in (*cpml.h_terms, *cpml.e_terms)
    )
    state = fields + psi
    tensor = coefficients.e_inverse_offdiagonal.size and not layout.enabled
    if tensor and cfg.backend == "cuda_streamed":
        workspace = state + _tensor_workspace(coefficients)
    elif mstep or mstep_plan is not None:
        # Output state, alternate bank, compact intermediate fields and static
        # dependency arrays. Retained caller state is accounted for below.
        workspace = state + fields
        if mstep_plan is not None:
            _, scratch_cells = mstep_plan.allocation
            workspace += 6 * scratch_cells * 4 + mstep_plan.nbytes
        workspace += sum(
            int(m.freq_count) * int(m.dft_point_count) * 6 * 2 * 4
            for m in program.monitors
        )
    else:
        # Frozen-input streamed graphs may use an alternate bank even without the
        # temporal-pair flag. Pair graphs can use a third bank. Count those possible
        # banks conservatively; capacity mode uses only the in-place output state.
        banks = 3 if cfg.cuda_flags & abi.CUDA_TEMPORAL_PAIR else 2
        workspace = state if low_memory else banks * state
    if (layout.enabled and layout.axis == 2) or cfg.cuda_storage_axes != (0, 1, 2):
        materials = sum(value.size * value.dtype.itemsize for value in coefficients)
        workspace += (
            2 * state + materials // count + _rotated_block_workspace_bytes(program)
        )
    return workspace if donate_state else workspace + state


def _cuda_working_set(
    program: Any = "",
    *,
    donate_state: bool = False,
    low_memory: bool | str = "",
    enforce: bool = False,
) -> int:
    budget = getattr(program.config, "_cuda_memory_budget_bytes", 0)
    if not budget or program.config.backend == "jax":
        return 0
    if isinstance(low_memory, str):
        low_memory = program.config.cuda_memory_policy != "speed"
    from beamz.simulation.results.observe import _monitor_layout

    plans = (
        *program.sources,
        *program.monitors,
        *program.boundary.cpml.h_terms,
        *program.boundary.cpml.e_terms,
    )
    values = jax.tree_util.tree_leaves(
        (
            program.coefficients,
            tuple(tuple(getattr(v, f.name) for f in fields(v)) for v in plans),
        )
    )
    unique = {id(v): v for v in values if hasattr(v, "dtype") and hasattr(v, "size")}
    static = sum(int(v.size) * int(v.dtype.itemsize) for v in unique.values())
    monitors = _monitor_layout(program)
    output = sum(
        math.prod(v.shape) * int(v.dtype.itemsize)
        for v in jax.tree_util.tree_leaves(monitors)
    )
    required = (
        static
        + output * (1 if donate_state else 2)
        + cuda_workspace_estimate(
            program, donate_state=donate_state, low_memory=bool(low_memory)
        )
        + (512 << 20)
    )
    if enforce and required > budget:
        raise MemoryError(
            f"CUDA estimated per-run storage {required} including reserve exceeds declared budget {budget}"
        )
    return required


def cuda_capacity_schedule(program, *, donate_state: bool) -> bool:
    """Keep fast kernels when they fit; use existing in-place kernels otherwise."""
    if program.config.backend != "cuda_streamed":
        return False
    policy = program.config.cuda_memory_policy
    _cuda_working_set(program, donate_state=donate_state, enforce=True)
    if policy != "auto":
        return policy == "capacity"
    available = cuda_available_bytes(program)
    # CPU contract tests and older backends may not expose allocator statistics.
    # Explicit capacity mode is available without querying or initializing a GPU.
    if available is None:
        return False
    return (
        cuda_workspace_estimate(program, donate_state=donate_state) + (64 << 20)
        > available
    )


def cuda_available_bytes(program) -> int | None:
    """Return the smallest remaining CUDA allocator budget, when available."""
    mesh = program.sharding.mesh
    devices = tuple(mesh.devices.flat) if mesh is not None else tuple(jax.devices())
    budgets = []
    for device in devices:
        if device.platform != "gpu":
            continue
        stats = device.memory_stats()
        if stats and "bytes_limit" in stats and "bytes_in_use" in stats:
            budgets.append(int(stats["bytes_limit"]) - int(stats["bytes_in_use"]))
    budget = getattr(program.config, "_cuda_memory_budget_bytes", 0)
    if budget:
        workspace = cuda_workspace_estimate(program, donate_state=False)
        static_and_reserve = _cuda_working_set(program, donate_state=False) - workspace
        budgets.append(max(0, budget - static_and_reserve))
    return min(budgets, default=None)


def check_mstep_workspace(program, plan, *, donate_state):
    """Check a forced temporal workspace before lowering its allocations."""
    from beamz.simulation.compile.backend import CudaBackendUnavailable

    required = cuda_workspace_estimate(
        program, donate_state=donate_state, mstep_plan=plan
    )
    available = cuda_available_bytes(program)
    if program.config.cuda_memory_policy == "capacity":
        raise CudaBackendUnavailable(
            "schedule='mstep' requires additional field workspace; "
            "memory policy 'capacity' requires schedule='streamed' or 'auto'"
        )
    if available is not None and required + (64 << 20) > available:
        raise CudaBackendUnavailable(
            f"schedule='mstep' estimates {required / 2**20:.0f} MiB of workspace "
            f"plus 64 MiB headroom, but only {available / 2**20:.0f} MiB remains; "
            "use schedule='streamed' or 'auto', or reduce the simulation size"
        )
    return required, available
