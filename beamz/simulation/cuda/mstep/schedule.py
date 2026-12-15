"""Explicit legacy-ABI overrides; automatic planning belongs to the CUDA engine."""

from __future__ import annotations

import operator
from dataclasses import replace


def normalize_schedule_request(backend, schedule, expected_runs):
    aliases = {
        "cuda_streamed": "streamed",
        "cuda_mstep": "mstep",
        "cuda-mstep": "mstep",
    }
    default = aliases.get(backend, "auto")
    requested = default if schedule is None else str(schedule).strip().lower()
    if requested not in {"auto", "streamed", "mstep"}:
        raise ValueError("schedule must be auto, streamed, or mstep")
    if backend in aliases and requested != aliases[backend]:
        raise ValueError(
            f"backend={backend!r} requires schedule={aliases[backend]!r}; use backend='cuda' to choose another schedule"
        )
    if backend == "jax" and requested != "auto":
        raise ValueError("CUDA schedules require backend='cuda' or 'auto'")
    return requested, normalize_expected_runs(expected_runs)


def normalize_expected_runs(expected_runs):
    """Validate the caller's reuse hint before progress multiplies it."""
    try:
        runs = operator.index(expected_runs)
    except TypeError as exc:
        raise ValueError("expected_runs must be a positive integer") from exc
    if isinstance(expected_runs, bool) or runs < 1:
        raise ValueError("expected_runs must be a positive integer")
    return runs


def choose_execution_schedule(
    program,
    groups,
    packed_monitors,
    *,
    native_supported,
    donate_state,
    low_memory=False,
):
    """Select the binding's schedule and account for exactly its workspace."""
    from beamz.simulation.compile.resources.memory import cuda_workspace_estimate

    cfg = program.config
    requested = "mstep" if cfg.backend == "cuda_mstep" else cfg.cuda_schedule
    decision = dict(
        requested=requested, selected="streamed", expected_runs=cfg.cuda_expected_runs
    )
    if cfg.backend == "jax":
        return None, dict(decision, selected="jax", reason="JAX execution")
    if requested == "streamed":
        reason = "explicit streamed schedule"
    elif not (
        native_supported
        and cfg.is_3d
        and not cfg.sharding.enabled
        and cfg.metric_kind == "isotropic_uniform"
        and not program.coefficients.e_inverse_offdiagonal.size
    ):
        if requested == "mstep":
            from beamz.simulation.compile.backend import CudaBackendUnavailable

            raise CudaBackendUnavailable(
                "cuda_mstep requires unsharded isotropic float32 3D fields, "
                "batched slab sources and vector DFT monitors; recorders, flux/power "
                "monitors and other configurations require schedule='streamed' or jax"
            )
        reason = "features require streamed execution"
    elif cfg.num_steps < 2:
        reason = "single step"
    elif requested == "auto":
        reason = (
            "ordinary CUDA interoperability; native planning owns temporal selection"
        )
    else:
        from beamz.simulation.compile.resources.memory import check_mstep_workspace
        from beamz.simulation.cuda.mstep import build_mstep_geometry, build_mstep_plan
        from beamz.simulation.cuda.mstep.mstep_config import variant_summary
        from beamz.simulation.cuda.storage import mstep_plan_inputs

        inputs = mstep_plan_inputs(program, groups, packed_monitors)
        geometry = build_mstep_geometry(*inputs[:3])
        if geometry.core_cells:
            plan = build_mstep_plan(*inputs, _geometry=geometry)
            plan = replace(plan, _allocation=plan.allocation)
            required, available = check_mstep_workspace(
                program, plan, donate_state=donate_state
            )
            target, scratch = plan.allocation
            return plan, {
                **decision,
                **plan.summary(),
                **variant_summary(cfg.cuda_flags),
                "selected": "mstep",
                "reason": "explicit mstep schedule",
                "workspace_bytes": required,
                "available_bytes": available,
                "mstep_ffi_target": target,
                "allocated_scratch_bytes": 6 * scratch * 4,
            }
        decision.update(geometry.summary())
        reason = "no eligible columns"
    capacity = low_memory or requested == "mstep"
    return None, dict(
        decision,
        reason=reason,
        capacity_schedule=capacity,
        workspace_bytes=cuda_workspace_estimate(
            program, donate_state=donate_state, low_memory=capacity
        ),
    )
