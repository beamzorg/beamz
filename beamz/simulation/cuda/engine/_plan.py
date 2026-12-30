"""The sole production CUDA schedule decision: deterministic and immutable."""
from __future__ import annotations

import math
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from beamz.simulation import _cuda_abi as abi

from ._capabilities import _packet_restriction, _Unsupported
from ._contracts import _CPML, _FIELDS, _YEE, _Buffer, _Layout, _ResourcePlanner

_RESERVE_BYTES = 512 << 20
_SLAB_MACROS = 16
# A 32 x 32 transverse tile owns 24 x 24 cells after the four-step
# halo. Tiles containing sources or monitors are split every 16 planes.
_PACKED_JOB_CELLS = 24 * 24 * 16


@dataclass(frozen=True, slots=True)
class _Plan:
    backend: str = "cuda"
    binding: str = "native"
    state_ownership: str = "private"
    schedule: str = "ordinary"
    ordinary_general: bool = False
    depth: int = 1
    rolling_band: int = 0
    packed_temporal: bool = False
    direct_volume_recording: bool = False
    boundary_gather_bytes: int = 0
    raw_slots: int = 0
    macro_slab_count: int = 0
    macro_level_stride: int = 0
    scheduling_sms: int = 0
    observation_slots: int = 0
    payload_bytes: int = 0
    memory_budget_bytes: int = 0
    memory_policy: str = "auto"
    reserve_bytes: int = _RESERVE_BYTES
    reason: str = ""
    physics_sha256: str = ""
    estimated_ordinary_s: float = 0.0
    estimated_first_solve_s: float = 0.0

    def _report(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def _available(self) -> int:
        return max(0, self.memory_budget_bytes - self.payload_bytes - self.reserve_bytes)


def _effective_budget(device, budget):
    total = device["total_memory_bytes"]
    return min(budget or int(total * 0.9), int(device.get("free_memory_bytes", total)))


def _resident_packet_bytes(inputs, module, layout):
    """Count physical allocations once under the native packet aliasing contract."""
    electric = layout.inputs["e_decay_x"]
    compact_indices = getattr(module, "compiled_compact_temporal_indices", False)
    aliasing = getattr(module, "compiled_immutable_aliases", False)
    seen = set()
    starts = layout.source_slots(abi.SOURCE_GROUP_STARTS_INPUT)
    phases_and_clocks = range(layout.monitor + abi.MONITOR_PHASE_SIN_INPUT, layout.monitor + abi.MONITOR_INPUT_COUNT)
    payload = 4
    for index, value in enumerate(inputs):
        if index in layout.deferred:
            continue
        mutable = index in layout.zeroable or index in phases_and_clocks
        capture = (
            (abi.FIELD_COUNT <= index < 2 * abi.FIELD_COUNT and not value.shape)
            or electric <= index < electric + abi.FIELD_COUNT
            or index == layout.monitor + abi.MONITOR_INDICES_INPUT
            or (index == layout.monitor + abi.MONITOR_COUNTS_INPUT and compact_indices)
            or index in starts
        )
        key = (id(value), capture) if aliasing and not mutable else index
        if key not in seen:
            payload += value.nbytes
            seen.add(key)
    return payload


def _rolling_band(shape, device, steps):
    """Width of a sliding z-band for measured large, regular GPU workloads."""
    if steps < 128 or math.prod(shape) < 100_000_000 or min(shape) < 128:
        return 0
    name = device.get("name", "")
    if name in ("NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3") and shape[0] >= 512:
        return 256 if shape[0] >= 1024 else 128
    if name == "NVIDIA GeForce RTX 5090":
        return 128 if shape[0] < 1024 else 256
    return 0


def _admit_rolling(resource, cells, preferred, available, *, envelope=None):
    """Price the widest measured rolling band against the live frontier and the device limit."""
    # A compact group of mode apertures can profit from rolling even when it
    # observes several components. Dense box monitors favor the wavefront.
    if resource.get("observation_keys", 0) * 128 > cells or resource.get("scatter_sweep_planes", 0) > 2:
        return 0, None
    if envelope is None:
        envelope = resource["extra_gpu_bytes"]
        if not resource.get("scatter_sweep_planes"):
            envelope += resource.get("field_frontier_bytes", 0)
    choices = resource.get("rolling_band_bytes")
    if choices is None:
        choices = {preferred: resource.get("rolling_extra_bytes")}
    for width, extra in sorted(choices.items(), reverse=True):
        if width <= preferred and extra is not None and extra <= min(available, envelope):
            return width, extra
    return 0, None


def _volume_frame_density(recorders):
    return sum(1.0 / interval for _, interval, _, indices, _, history in recorders
               if not indices.size and history.shape[0])


def _single_rolling_band(shape, device, steps, module, layout, attributes, effects, direct_volume=False):
    """Check the regular-grid rolling contract and any full-frame acquisition."""
    if (layout is not _CPML or effects.get("tensor")
            or attributes.get("boundary_code") != 12 << 8 or attributes.get("metric_kind", 0)
            or not getattr(module, "compiled_rolling_tiles", False)):
        return 0
    recorders = effects.get("recorders")
    scatters = effects.get("scatters")
    if not recorders and not scatters:
        return _rolling_band(shape, device, steps)
    if (device.get("name") != "NVIDIA GeForce RTX 3090"
            or (device.get("major"), device.get("minor")) != (8, 6)
            or steps < 128 or min(shape) < 256 or math.prod(shape) < 100_000_000):
        return 0
    if scatters:
        return 64 if not recorders and getattr(module, "compiled_rolling_source_bounds", False) else 0
    if not getattr(module, "compiled_rolling_volume_windows", False):
        return 0
    # A slice contributes sparse observation keys to native memory admission.
    # Whole-volume records share the fast bulk between acquired frames.
    density = 1 / min(spec[1] for spec in recorders) if direct_volume else _volume_frame_density(recorders)
    return 64 if 1 / 64 <= density <= 1 / 17 else 0


def _boundary_recorder_bytes(recorders, shape, module):
    """Price a completed-field acquisition on the common recorder clock."""
    interval = min(record[1] for record in recorders)
    if interval % 16 > 1 or any(
        cadence % interval or not history.shape[0] or not history.flags.c_contiguous
        or not history.flags.writeable or history.dtype != np.float32
        for _, cadence, _, _, _, history in recorders
    ):
        return None
    if all(not indices.size for _, _, _, indices, _, _ in recorders):
        return 0 if _volume_frame_density(recorders) <= 6 / 64 else None
    if (interval % 16 or not 32 <= interval <= 64 or not getattr(module, "compiled_boundary_acquisition", False)
            or any(not indices.size or history.shape[1] > math.prod(sorted(shape)[-2:])
                   for _, _, _, indices, _, history in recorders)):
        return None
    return sum(indices.nbytes + weights.nbytes + history.shape[1] * history.itemsize
               for _, _, _, indices, weights, history in recorders)


def _choose(inputs: tuple[_Buffer, ...] = (), module: _ResourcePlanner | str = "",
            device: Mapping[str, Any] = MappingProxyType({}), *, recorders: tuple = (),
            recorder_staging_bytes: int = 0, **options: Any) -> _Plan:
    """Compare a boundary download with ordinary/staged execution at its own memory cost."""
    if isinstance(module, str): raise ValueError("A native CUDA resource planner is required")
    if options.get("memory_policy") == "capacity" and options.get("requested") == "temporal":
        from beamz.simulation.backend import CudaBackendUnavailable
        raise CudaBackendUnavailable("Temporal CUDA requires extra workspace; memory policy 'capacity' requires ordinary execution")
    layout = _CPML if len(inputs) == _CPML.input_count else _YEE
    resident = _resident_packet_bytes(inputs, module, layout)
    options["budget"] = _effective_budget(device, options.get("budget", 0))
    schedule = partial(_schedule, inputs, module, device, layout, resident, recorders=recorders, **options)
    extra = options.get("extra_payload_bytes", 0)
    if (not recorders or not 0 < recorder_staging_bytes <= extra
            or device.get("name") != "NVIDIA GeForce RTX 3090"
            or options.get("requested") == "ordinary" or options.get("memory_policy") == "capacity"):
        return schedule()
    boundary = _boundary_recorder_bytes(recorders, inputs[0].shape, module)
    if boundary is None or boundary > recorder_staging_bytes:
        return schedule()
    prior = None
    if boundary:
        # Sparse recorder keys can make ordinary CUDA the smaller prior
        # schedule. Charge a new band to that actual plan.
        with suppress(MemoryError):
            prior = schedule()
    with suppress(MemoryError):
        plan = schedule(direct_volume_recording=boundary == 0, boundary_gather_bytes=boundary,
                        extra_payload_bytes=extra - recorder_staging_bytes + boundary,
                        rolling_payload_limit=prior.payload_bytes if prior else options.get("rolling_payload_limit"))
        if plan.rolling_band:
            return plan
    return prior or schedule()


def _fit_overlap(base, inputs, module, depth, slots, effects, *, steps, measured, cells, boundary, limit):
    if getattr(module, "compiled_rolling_tiles", False):
        effects["macro_slab_count"] = max(2, min(_SLAB_MACROS, (steps // depth) // 2 * 2))
    while slots >= 2:
        resource = module.moving_resource_plan(inputs, depth=depth, raw_slots=slots, **effects)
        slots = int(resource.get("raw_slots", slots))
        # Driver-owned graph storage grows with the number of captured
        # wavefront levels. The RTX 3090 process peaks include this cost.
        reserve = base.reserve_bytes
        if measured:
            reserve = max(reserve, (320 << 20) + int(resource["macro_levels"]) * (256 << 10))
        width, rolling_bytes = 0, None
        if effects.get("rolling_band"):
            available = base.memory_budget_bytes - reserve
            if limit is not None:
                available = min(available, limit)
            width, rolling_bytes = _admit_rolling(resource, cells, effects["rolling_band"],
                available - base.payload_bytes, envelope=resource["extra_gpu_bytes"] if boundary else None)
        payload = base.payload_bytes + (int(resource["extra_gpu_bytes"]) if rolling_bytes is None else rolling_bytes)
        if payload + reserve <= base.memory_budget_bytes:
            return resource, replace(base, schedule="temporal", depth=depth, raw_slots=slots,
                                     payload_bytes=payload, reserve_bytes=reserve, rolling_band=width)
        slots -= 1
    return None


def _wavefront_seconds(resource, depth, steps, cells, sms, hardware, startup):
    # Measured RTX3090 tile-step priors: bulk, CPML-only, and remaining source/observer work.
    # Counts and frontier costs come from the shared native planner, never geometry names.
    policies = resource["policy_tile_counts"]
    tile_step = policies[0] * 1.2e-7 + policies[1] * 1.6e-7 + sum(policies[2:]) * 4.5e-7
    frontier = resource["max_frontier"]
    cold = 2.0
    if hardware == ("RTX 3090", (8, 6)) and "rank_count" in resource:
        # Sparse ends of each wavefront also execute. A peak frontier can
        # overstate occupancy on small cubes even with several macros live.
        frontier = min(frontier, resource["tile_count"] / max(1, resource["rank_count"]))
        cold = startup + 1e-7 * resource.get("observation_keys", 0)
    utilization = max(1.0, sms / max(1, frontier))
    waves = 1 + sms * resource["macro_levels"] / max(1, resource["tile_count"] * 32)
    # The reference tile costs were collected at depth 16 on Ampere.
    # At depth 32 the measured Blackwell cost per tile-step is lower.
    if hardware == ("RTX 5090", (12, 0)) and depth == 32:
        tile_step *= 0.7
    return cold + tile_step * (steps // depth * depth) * utilization * waves + cells * (steps % depth) / 6e9


def _short_slab(fit_depth, fit, steps, cells, effects, compiled):
    """Pair isolated wavefronts at depth 8; keep more reuse on already paired small grids."""
    _, plan = fit
    macros, tail = divmod(steps, plan.depth)
    half = plan.depth // 2
    if macros <= plan.raw_slots or steps > half * _SLAB_MACROS or tail >= half:
        return fit
    depth, max_cells = (half, 256**3) if macros % 2 else (12, 3 * 1024**2)
    if depth not in compiled or cells > max_cells:
        return fit
    try:
        alternative = fit_depth(depth, plan.raw_slots, effects.copy())
    except (MemoryError, OverflowError):
        return fit
    if alternative is not None:
        _, shorter = alternative
        if (shorter.raw_slots == plan.raw_slots and shorter.payload_bytes < plan.payload_bytes
                and shorter.reserve_bytes <= plan.reserve_bytes):
            return alternative
    return fit


def _packed_candidate(shape, steps, device, requested, enabled):
    """Keep small jobs on the ordinary path and explicit wavefront requests intact."""
    if enabled is False or steps < 8 or min(shape) < 48:
        return False
    if int(device.get("major", 0)) < 8:
        return False
    if int(device.get("shared_memory_per_block_optin", 0)) < 88 * 1024:
        return False
    if enabled:
        return True
    # Require at least two waves of short jobs per SM to cover latency.
    sms = int(device.get("multiprocessors", 0))
    return (requested == "auto" and steps >= 128 and sms > 0
            and math.prod(shape) >= 2 * sms * _PACKED_JOB_CELLS)


def _schedule(
    inputs: tuple[_Buffer, ...],
    module: _ResourcePlanner,
    device: Mapping[str, Any],
    layout: _Layout,
    resident: int,
    *,
    budget: int,
    steps: int = 0,
    requested: str = "auto",
    temporal_reason: str = "",
    memory_policy: str = "auto",
    packed: bool | None = False,
    extra_payload_bytes: int = 0,
    scatters: tuple = (),
    recorders: tuple = (),
    tensor: bool = False,
    direct_volume_recording: bool = False, boundary_gather_bytes: int = 0,
    rolling_payload_limit: int | None = None,
    attributes: Mapping[str, Any] = MappingProxyType({}),
) -> _Plan:
    payload = resident + extra_payload_bytes
    if payload + _RESERVE_BYTES > budget:
        raise MemoryError(f"CUDA ordinary payload {payload} plus reserve {_RESERVE_BYTES} exceeds budget {budget}")
    shape = tuple(map(min, *(value.shape for value in inputs[:len(_FIELDS)])))
    cells = math.prod(shape)
    ordinary = cells * steps / 6e9 + steps * 6e-6
    base = _Plan(payload_bytes=payload, memory_budget_bytes=budget, memory_policy=memory_policy,
                 physics_sha256=str(module.compiled_program_sha256),
                 estimated_ordinary_s=ordinary, estimated_first_solve_s=ordinary)
    reason = _packet_restriction(inputs, layout, module, temporal_reason)
    explicit = requested == "temporal"
    if reason:
        if explicit:
            raise _Unsupported("Temporal CUDA unsupported: " + reason)
        return replace(base, ordinary_general=True, reason=reason)
    if memory_policy == "capacity":
        return replace(base, reason="capacity policy selects minimum-memory ordinary execution")
    if requested == "ordinary":
        return replace(base, reason="ordinary explicitly requested")
    if tensor and not explicit:
        return replace(base, reason="ordinary CUDA is faster for measured full tensor workloads")
    if (getattr(module, "compiled_packed_temporal", False)
            and layout is _CPML and not (tensor or direct_volume_recording or boundary_gather_bytes)
            and attributes.get("metric_kind") == 0 and attributes.get("boundary_code", 0) > 0
            and _packed_candidate(shape, steps, device, requested, packed)):
        resource = module.moving_resource_plan(
            inputs, depth=4, raw_slots=2, scatters=scatters, recorders=recorders,
            boundary_code=attributes["boundary_code"], macro_slab_count=2, packed_only=True,
        )
        extra = resource.get("packed_extra_bytes")
        # A dense observation grid turns most columns into gather work.
        # Measured port workloads break even near 50 cells per field
        # sample. Use the stricter cutoff with fewer than four waves.
        wave = int(device.get("multiprocessors", 0)) * _PACKED_JOB_CELLS
        cells_per_key = 48 if cells >= 4 * wave else 56
        sparse = resource.get("observation_keys", 0) * cells_per_key <= cells
        if extra is not None and extra <= base._available and (packed or sparse):
            return replace(base, schedule="temporal", depth=4, packed_temporal=True, raw_slots=2,
                           macro_slab_count=2, observation_slots=int(bool(resource.get("observation_keys"))),
                           payload_bytes=payload + extra, reason="four-step packed temporal sweep")
    model = str(device.get("name", "")).removeprefix("NVIDIA ").removeprefix("GeForce ")
    capability = (int(device.get("major", 0)), int(device.get("minor", 0)))
    hardware = model, capability
    # Cold setup scans material blocks and builds the graph. Measured costs
    # grow with the grid and the distinct field values gathered by monitors.
    startup = 0.04 + 4.5e-9 * cells if hardware == ("RTX 3090", (8, 6)) else 2.0
    if not explicit and ordinary <= startup:
        return replace(base, reason="ordinary execution cannot amortize temporal startup")
    # Preferred (time depth, simultaneous wavefronts, speed-policy overlap)
    # measured on independent CPML/DFT workloads. Wider overlap improved warm
    # MMI and large dielectric runs; the native planner still owns admission.
    profile = {
        ("RTX 3090", (8, 6)): (16, 4, 4), ("RTX 5090", (12, 0)): (32, 4, 8),
        ("A100-SXM4-80GB", (8, 0)): (16, 6, 6), ("H100 NVL", (9, 0)): (16, 6, 6),
        ("H100 80GB HBM3", (9, 0)): (16, 6, 12),
    }.get(hardware)
    if not explicit and profile is None:
        return replace(base, reason="temporal cost model unvalidated for this device")
    preferred_depth, slots, speed_slots = profile if profile and requested == "auto" else (16, 4, 4)
    speed = memory_policy == "speed"
    effects: dict[str, Any] = {name: values for name, values in (
        ("scatters", scatters), ("recorders", recorders), ("tensor", tensor),
    ) if values}
    # The native planner can reuse one physical partition for all overlaps.
    if getattr(module, "compiled_budgeted_overlap", False):
        effects.update(budget=base._available, minimum_overlap=2)
    sms = int(device.get("multiprocessors", 82))
    if (model == "RTX 3090" and requested == "auto" and memory_policy == "auto"
            and getattr(module, "compiled_observation_spacing", False)):
        effects["scheduling_sms"] = sms
    direct = direct_volume_recording or bool(boundary_gather_bytes)
    band = _single_rolling_band(shape, device, steps, module, layout, attributes, effects, direct)
    if direct:
        if not band:
            return base
        # Completed fields supply each sample at the acquisition step. Weighted
        # gathers use their priced frame buffer, with no per-step recorder keys.
        effects.pop("recorders")
    # Once the preferred depth exhausts its overlap choices, a shorter
    # block can keep the field updates tiled inside the same device budget.
    compiled = getattr(module, "compiled_depths", (16,))
    depths = (4,) if tensor else (depth for depth in (32, 16, 12, 8, 4) if depth <= preferred_depth and depth in compiled)
    fit_depth = partial(_fit_overlap, base, inputs, module, steps=steps, measured=profile is not None,
                        cells=cells, boundary=boundary_gather_bytes, limit=rolling_payload_limit)
    for depth in depths:
        if band and depth % 8 == 0:
            effects.update(rolling_band=band, boundary_code=attributes["boundary_code"])
        else:
            effects.pop("rolling_band", None)
        fit = fit_depth(depth, speed_slots if speed else slots, effects)
        if fit is None:
            continue
        if (explicit and hardware == ("RTX 3090", (8, 6)) and depth == 16
                and not (band or recorders or scatters) and "macro_slab_count" in effects):
            fit = _short_slab(fit_depth, fit, steps, cells, effects, compiled)
        resource, plan = fit
        depth = plan.depth
        temporal = _wavefront_seconds(resource, depth, steps, cells, sms, hardware, startup)
        prefer_ordinary = not explicit and temporal >= ordinary * (1.0 if speed else .9)
        if plan.rolling_band and not (scatters and prefer_ordinary):
            rolling_rate = {(8, 0): 23e9, (9, 0): 38e9}.get(capability, 49e9)
            estimated = 2.0 + cells * steps / rolling_rate
            if scatters or recorders:
                # Large Ampere windows pay the band rate plus transfer time for
                # each full FP32 frame. A narrow current adds no frame transfer.
                per_cell = 0.075e-9 if plan.rolling_band == 32 else 0.0625e-9
                estimated = startup + cells * steps * (per_cell + 0.75e-9 * _volume_frame_density(recorders))
            return replace(plan, direct_volume_recording=direct_volume_recording, boundary_gather_bytes=boundary_gather_bytes,
                macro_slab_count=int(resource["macro_slab_count"]), observation_slots=int(bool(resource.get("observation_keys"))),
                estimated_first_solve_s=estimated,
                reason="four-step rolling tiles fit the measured workload and memory envelope")
        if prefer_ordinary:
            return replace(base, reason="modeled temporal startup, tiles and tails exceed ordinary cost" if speed else "modeled temporal first-solve improvement is below the 10% automatic benefit threshold")
        return replace(plan, observation_slots=int(resource.get("observation_slots", plan.raw_slots)),
            macro_slab_count=int(resource.get("macro_slab_count", _SLAB_MACROS)), macro_level_stride=int(resource.get("macro_level_stride", 0)),
            scheduling_sms=effects.get("scheduling_sms", 0), estimated_first_solve_s=temporal,
            reason="explicit temporal request" if explicit else "modeled temporal startup, tiles and tails improve first-solve cost within budget")
    if explicit:
        raise MemoryError(f"No bounded CUDA temporal overlap fits budget {budget}")
    return replace(base, reason="temporal storage exceeds the declared memory budget")
