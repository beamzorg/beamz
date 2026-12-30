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
    layered_savings_bytes: int = 0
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
    headers = range(electric + 3, electric + 6)
    shared = False
    if getattr(module, "compiled_shared_material_headers", False):
        codes = [inputs[i] for i in headers]
        shared = all(
            isinstance(a, np.ndarray) and a.dtype == np.int32 and a.ndim == 2
            and a.ctypes.data == codes[0].ctypes.data for a in codes
        )
        if shared:
            payload += max(a.nbytes for a in codes)
    for index, value in enumerate(inputs):
        if shared and index in headers:
            continue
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


def _layered_candidate(inputs, module, layout, attributes, tensor):
    """Check whether diagonal CPML can use compact electric coefficient planes."""
    return (
        layout is _CPML and not tensor and attributes.get("boundary_code") == 12 << 8
        and (not attributes.get("metric_kind", 0) or
             attributes.get("metric_kind") == 2 and getattr(module, "compiled_rectilinear_planes", False))
        and getattr(module, "compiled_layered_material", False)
        and len(inputs[layout.inputs["e_decay_x"]].shape) == 3
        and len(inputs[layout.inputs["e_source_x"]].shape) == 3
    )


def _layered_plan(base, module, inputs, attributes, shape, savings, band, *, compact_dft):
    """Price the short Z sweep independently of general wavefront storage."""
    cells = math.prod(shape)
    if not savings:
        savings = int(module.layered_savings(inputs, dict(attributes)))
        base = replace(base, payload_bytes=base.payload_bytes - savings, layered_savings_bytes=savings)
    # Require substantial reuse of the six FP32 coefficient arrays. A
    # non-repeating grid retains the in-place solver and its smaller footprint.
    available = base._available
    if savings < cells * 12 or available < 4 * shape[1] * shape[2] * 24:
        return base
    depth = 4 if compact_dft else 8
    resource = module.moving_resource_plan(
        inputs, depth=depth, raw_slots=4, macro_slab_count=4, rolling_band=band,
        boundary_code=attributes["boundary_code"], budget=available, minimum_overlap=2,
    )
    for width, extra in sorted(resource.get("layered_band_bytes", {}).items(), reverse=True):
        if extra <= available:
            return replace(
                base, schedule="temporal", rolling_band=width, depth=depth, raw_slots=4,
                macro_slab_count=4, observation_slots=int(bool(resource.get("observation_keys"))),
                payload_bytes=base.payload_bytes + extra,
                reason="two-step slab sweep reuses repeated electric coefficient planes",
            )
    return replace(base, reason="layered slab workspace exceeds the available memory")


def _rolling_band(shape, device, steps):
    """Width of a sliding z-band for measured large, regular GPU workloads."""
    if steps < 128:
        return 0
    name = device.get("name", "")
    hopper = name == "NVIDIA H100 80GB HBM3" and (device.get("major"), device.get("minor")) == (9, 0)
    nz, ny, nx = shape
    cells = math.prod(shape)
    if hopper and nz < 512:
        # Broad XY cross-sections fill Hopper with one or two Z tiles.
        # Longer runs also amortize the startup cost on smaller guides.
        area = ny * nx
        if min(ny, nx) < 128 or nz < 64:
            return 0
        if nz <= 128:
            enough_steps = steps >= 512 or (nz == 128 and cells >= 100_000_000)
            return 32 if area >= 512 * 1024 and enough_steps else 0
        if cells >= 100_000_000 and area >= 512 * 1024:
            return 64
        return 64 if steps >= 512 and cells >= 64 * 1024**2 and area >= 256 * 1024 else 0
    if cells < 100_000_000 or min(shape) < 128:
        return 0
    if hopper:
        return 256 if nz >= 1024 else 128
    if name == "NVIDIA A100-SXM4-80GB" and shape[0] >= 512:
        return 256 if shape[0] >= 1024 else 128
    if name == "NVIDIA GeForce RTX 5090":
        return 128 if shape[0] < 1024 else 256
    return 0


def _admit_rolling(resource, cells, preferred, available, *, envelope=None, minimum=32):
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
        if minimum <= width <= preferred and extra is not None and extra <= min(available, envelope):
            return width, extra
    return 0, None


def _volume_frame_density(recorders):
    return sum(1.0 / interval for _, interval, _, indices, _, history in recorders
               if not indices.size and history.shape[0])


def _rolling_grid(module, layout, attributes, effects):
    code = attributes.get("boundary_code")
    cpml = layout is _CPML and code == 12 << 8
    pec = (
        layout is _YEE and code == 63 and getattr(module, "compiled_rolling_pec", False)
        and not (effects.get("recorders") or effects.get("scatters"))
    )
    return (
        (cpml or pec) and not effects.get("tensor")
        and not attributes.get("metric_kind", 0)
        and getattr(module, "compiled_rolling_tiles", False)
    )


def _single_rolling_band(shape, device, steps, module, layout, attributes, effects, direct_volume=False):
    """Check the regular-grid rolling contract and any full-frame acquisition."""
    if not _rolling_grid(module, layout, attributes, effects):
        return 0
    if layout is _YEE and device.get("name") != "NVIDIA H100 80GB HBM3":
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
    if isinstance(module, str):
        raise ValueError("A native CUDA resource planner is required")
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


def _rolling_graph_reserve(base, reserve, nz, steps, depth, effects, resource):
    """Bound storage for the distinct graphs captured by RunMoving."""
    windows = (nz // 32 + 1) * (steps // 4) if nz else 0
    if 0 < windows <= 1024:
        return base.reserve_bytes
    # A single CPML rolling graph enqueues blocks in order and reuses
    # one observation buffer. Reducing wavefront overlap under a tight
    # limit must not charge its extra graph levels to the rolling path.
    if (0 < windows <= 2048 and effects.get("boundary_code") == 12 << 8
            and depth == 16 and steps <= _SLAB_MACROS * depth and not steps % depth
            and resource.get("observation_keys", 0) <= 8192):
        return base.reserve_bytes
    if (not nz or effects.get("boundary_code") != 63 or resource.get("observation_keys")
            or steps % depth):
        return reserve
    # The 3090 single-device PEC path replays one full graph and at most
    # one shorter graph. Widths >= 32 need at most one extra high face.
    # Do not charge the unused wavefront levels when overlap was reduced.
    batches, tail = divmod(steps, _SLAB_MACROS * depth)
    captured = (_SLAB_MACROS * depth if batches else 0) + tail
    windows = (nz // 32 + 1) * (captured // 4)
    if windows > 3072:
        return reserve
    # Keep the existing floor and budget up to 128 KiB per band window
    # over the fixed context cost within the measured graph range.
    graph = (320 << 20) + windows * (128 << 10)
    return min(reserve, max(base.reserve_bytes, graph))


def _fit_overlap(base, inputs, module, depth, slots, effects, *, steps, measured, cells,
                 boundary, limit, rolling_nz=0, deep_rolling=False):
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
            rolling_reserve = _rolling_graph_reserve(base, reserve, rolling_nz, steps, depth, effects, resource)
            available = base.memory_budget_bytes - rolling_reserve
            if limit is not None:
                available = min(available, limit)
            workspace = available - base.payload_bytes
            # On flat domains the small wavefront underprices a rolling
            # workspace. Use the actual budget even for a narrower sweep.
            envelope = resource["extra_gpu_bytes"] if boundary else None
            if deep_rolling or 0 < rolling_nz <= max(128, effects["rolling_band"]):
                envelope = workspace
            width, rolling_bytes = _admit_rolling(
                resource, cells, effects["rolling_band"], workspace, envelope=envelope
            )
            if width:
                reserve = rolling_reserve
            elif rolling_nz and resource.get("rolling_band_bytes"):
                # Only the measured 3090 single-device path may use sub-tile
                # bands. More graph launches require the full reserve.
                workspace = min(available, base.memory_budget_bytes - reserve) - base.payload_bytes
                width, rolling_bytes = _admit_rolling(
                    resource, cells, 24, workspace, envelope=envelope, minimum=8
                )
        payload = base.payload_bytes + (int(resource["extra_gpu_bytes"]) if rolling_bytes is None else rolling_bytes)
        if payload + reserve <= base.memory_budget_bytes:
            return resource, replace(base, schedule="temporal", depth=depth, raw_slots=slots,
                                     payload_bytes=payload, reserve_bytes=reserve, rolling_band=width)
        slots -= 1
    return None


def _short_pec_point(inputs, module, attributes):
    """Match the zero-field, single-site drive without scanning a field."""
    zero = getattr(module, "ZeroBuffer", ())
    if attributes.get("monitor_count") or not all(isinstance(a, zero) for a in inputs[:6]):
        return False
    if not all(tuple(inputs[_YEE.inputs[f"e_decay_{axis}"]].shape) == (1,) for axis in "xyz"):
        return False
    return sum(int(inputs[i].size) for i in _YEE.source_slots(abi.SOURCE_GROUP_COEFFICIENTS_INPUT)) == 1


def _compact_cpml_drive(inputs, module):
    """Recognize small apertures from descriptors. Native code proves each skipped tile."""
    if not getattr(module, "compiled_rolling_cpml_bounds", False):
        return False
    zero = getattr(module, "ZeroBuffer", ())
    if not all(isinstance(a, zero) for a in inputs[:6]):
        return False
    if not all(isinstance(inputs[_CPML.inputs[f"{phase}_psi_{i}"]], zero)
               for phase in ("h", "e") for i in range(abi.CPML_TERM_COUNT)):
        return False
    sources = _CPML.source_slots(abi.SOURCE_GROUP_COEFFICIENTS_INPUT)
    return 0 < sum(int(inputs[i].size) for i in sources) <= 4096


def _rolling_rate(shape, layout, band):
    """Estimate cell updates per second for regular RTX 3090 sweeps."""
    nz, ny, nx = shape
    rate = {
        8: 8e9, 12: 9e9, 16: 10e9, 24: 12e9,
        32: 13e9, 64: 16e9, 128: 19e9, 256: 23e9,
    }[band]
    # Wide PEC planes amortize even the smallest scratch window.
    if layout is _YEE and nz >= 64 and ny * nx >= 256 * 1024:
        rate = max(rate, 10e9)
    if band >= 32 and nz >= 64 and ny * nx >= 512 * 1024:
        rate = max(rate, 16e9)
    if nz < 48 or min(ny, nx) < 96:
        rate = min(rate, 12e9)
    return rate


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


def _ordinary_preference(base, inputs, layout, module, temporal_reason, requested, tensor):
    """Apply packet restrictions and explicit choices before pricing GPU schedules."""
    reason = _packet_restriction(inputs, layout, module, temporal_reason)
    if reason:
        if requested == "temporal":
            raise _Unsupported("Temporal CUDA unsupported: " + reason)
        return replace(base, ordinary_general=True, reason=reason)

    if base.memory_policy == "capacity":
        return replace(base, reason="capacity policy selects minimum-memory ordinary execution")
    if requested == "ordinary":
        return replace(base, reason="ordinary explicitly requested")
    if tensor and requested != "temporal":
        return replace(base, reason="ordinary CUDA is faster for measured full tensor workloads")
    return None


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


def _packed_plan(base, module, inputs, layout, attributes, device, shape, steps,
                 requested, packed, tensor, direct_volume_recording, boundary_gather_bytes,
                 scatters, recorders):
    # Packed sweeps cannot use the layered ordinary solver's storage discount.
    cells = math.prod(shape)
    if (not base.layered_savings_bytes and getattr(module, "compiled_packed_temporal", False)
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
                           payload_bytes=base.payload_bytes + extra, reason="four-step packed temporal sweep")
    return None


def _layered_preference(base, module, inputs, attributes, shape, hardware, steps, requested, effects):
    if (requested != "temporal" and hardware in (("RTX 3090", (8, 6)), ("H100 80GB HBM3", (9, 0)))
            and not attributes.get("metric_kind") and shape[0] <= 128 and min(shape[1:]) >= 256):
        if (requested == "auto" and steps >= 512 and shape[0] >= 64 and min(shape[1:]) >= 512
                and getattr(module, "compiled_layered_rolling", False)
                and not effects):
            # Wide XY planes fill the 3090 with three shorter launches.
            # Keep the larger cap for smaller apertures and the speed policy.
            band = 128 if hardware[1] == (9, 0) and shape[0] > 64 else 64
            if (hardware[1] == (8, 6) and base.memory_policy == "auto"
                    and shape[0] >= 96 and min(shape[1:]) >= 1280):
                band = 1 + shape[0] // 3
            # A forward and reverse two-step sweep restore the original
            # field addresses. Accumulate the DFT at that point so only
            # four samples per observation site have to remain resident.
            short = (hardware[1] == (8, 6) and base.memory_policy == "auto"
                     and attributes.get("monitor_count")
                     and getattr(module, "compiled_layered_depth4", False))
            return _layered_plan(base, module, inputs, attributes, shape, base.layered_savings_bytes, band, compact_dft=short)
        return replace(base, reason="ordinary CUDA avoids dense temporal loads on wide conductive grids")
    if base.layered_savings_bytes:
        return replace(base, reason="layered ordinary CUDA fits within the memory budget")
    return None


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
    # Dense coefficients are an upper bound. Only rescan the host arrays if
    # the ordinary solver would otherwise be rejected for lack of memory.
    savings = 0
    layered = _layered_candidate(inputs, module, layout, attributes, tensor)
    if (layered and requested != "temporal" and payload + _RESERVE_BYTES > budget
            and (layered_savings := getattr(module, "layered_savings", None)) is not None):
        savings = int(layered_savings(inputs, dict(attributes)))
        payload -= savings
    if payload + _RESERVE_BYTES > budget:
        raise MemoryError(f"CUDA ordinary payload {payload} plus reserve {_RESERVE_BYTES} exceeds budget {budget}")
    shape = tuple(map(min, *(value.shape for value in inputs[:len(_FIELDS)])))
    cells = math.prod(shape)
    ordinary = cells * steps / 6e9 + steps * 6e-6
    base = _Plan(payload_bytes=payload, layered_savings_bytes=savings,
                 memory_budget_bytes=budget, memory_policy=memory_policy,
                 physics_sha256=str(module.compiled_program_sha256),
                 estimated_ordinary_s=ordinary, estimated_first_solve_s=ordinary)
    ordinary_plan = _ordinary_preference(base, inputs, layout, module, temporal_reason, requested, tensor)
    if ordinary_plan is not None:
        return ordinary_plan
    explicit = requested == "temporal"
    sweep = _packed_plan(base, module, inputs, layout, attributes, device, shape, steps,
                         requested, packed, tensor, direct_volume_recording, boundary_gather_bytes,
                         scatters, recorders)
    if sweep is not None:
        return sweep
    model = str(device.get("name", "")).removeprefix("NVIDIA ").removeprefix("GeForce ")
    capability = (int(device.get("major", 0)), int(device.get("minor", 0)))
    hardware = model, capability
    if layered:
        slab = _layered_preference(base, module, inputs, attributes, shape, hardware,
                                   steps, requested, recorders or scatters or direct_volume_recording or boundary_gather_bytes)
        if slab is not None:
            return slab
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
    # More concurrent macros shorten partially occupied wavefronts. Price
    # their frontier and the rolling alternative against the same budget.
    nz, ny, nx = shape
    wide_wavefront = (
        hardware == ("RTX 3090", (8, 6)) and requested == "auto"
        and steps >= (64 if cells >= 32_000_000 else 96)
        and cells >= 4_000_000 and nz >= 32 and min(ny, nx) >= 64
        and not (recorders or scatters)
        and _rolling_grid(module, layout, attributes, effects)
        and getattr(module, "compiled_budgeted_overlap", False)
    )
    if wide_wavefront:
        slots = speed_slots = 8
        # The total XY area determines how many blocks a band can
        # launch in parallel. Long guides can fill the GPU with few rows.
        band = 0
        # Long Z guides can fill the device with several tiles per band
        # even when one XY plane has too little parallel work.
        narrow = (layout is _CPML and nz >= 1024 and steps >= 256
                  and ny * nx < 20_000 and _compact_cpml_drive(inputs, module))
        if cells >= 8_000_000 and (ny * nx >= 20_000 or narrow):
            band = min(128, 1 << (int(nz) - 1).bit_length())
            # With a wide XY plane, a single layer of tiles fills the
            # device. Retaining more planes mostly grows the guard buffers.
            if not speed and nz <= 128 and ny * nx >= 512 * 1024:
                band = 32
                # On wide CPML guides of this depth, five balanced cuts
                # reduce guard storage and shorten partially active tiles.
                if (layout is _CPML and 96 <= nz <= 112 and steps <= 1024
                        and _compact_cpml_drive(inputs, module)):
                    band = 24
            elif not speed and nz >= 128 and ny * nx >= 384 * 1024:
                band = 64
            elif not speed and layout is _YEE and min(shape) >= 256:
                # The previous reflecting-wall wavefront used less storage
                # than a 128-plane guard at these sizes.
                band = 64
            elif speed and min(shape) >= 384:
                band = 256
            # Earlier in propagation a shorter Z window reduces work on
            # untouched planes and uses a smaller guard on wide grids.
            large = min(shape) >= 768
            wide = nz >= 256 and ny * nx >= 1024**2
            if (band == 64 and not speed and steps <= 512
                    and ((layout is _YEE and (large or wide) and _short_pec_point(inputs, module, attributes))
                         or (layout is _CPML and large and _compact_cpml_drive(inputs, module)))):
                band = 32
    else:
        band = _single_rolling_band(shape, device, steps, module, layout, attributes, effects, direct)
        if (speed and hardware == ("H100 80GB HBM3", (9, 0)) and band in (32, 64)
                and nz >= 4 * band and steps >= 512 and not (recorders or scatters)):
            band *= 2
    if direct:
        if not band:
            return base
        # Completed fields supply each sample at the acquisition step. Weighted
        # gathers use their priced frame buffer, with no per-step recorder keys.
        effects.pop("recorders")
    # Once the preferred depth exhausts its overlap choices, a shorter
    # block can keep the field updates tiled inside the same device budget.
    compiled = getattr(module, "compiled_depths", (16,))
    deep_rolling = (
        hardware == ("H100 80GB HBM3", (9, 0)) and requested == "auto" and band >= 128
        and min(shape) >= 1024 and 8 in compiled and getattr(module, "compiled_deep_rolling", False)
        and all(value.dtype == np.int32 and len(value.shape) == 2
                for value in (inputs[layout.inputs[f"e_source_{axis}"]] for axis in "xyz"))
    )
    if deep_rolling:
        # Eight steps keep the ordinary tail short. A 128-plane guard
        # keeps automatic storage at the previous large-domain footprint.
        preferred_depth = 8
        band = 256 if speed else 128
    depths = (4,) if tensor else (depth for depth in (32, 16, 12, 8, 4) if depth <= preferred_depth and depth in compiled)
    fit_depth = partial(_fit_overlap, base, inputs, module, steps=steps, measured=profile is not None,
                        cells=cells, boundary=boundary_gather_bytes, limit=rolling_payload_limit,
                        rolling_nz=nz if wide_wavefront else 0, deep_rolling=deep_rolling)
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
        if wide_wavefront and plan.rolling_band:
            # Price the admitted band, including fallback widths. Partial
            # macros still run as ordinary steps.
            rate = _rolling_rate(shape, layout, plan.rolling_band)
            tail = steps % depth
            temporal = (startup + 1e-7 * resource.get("observation_keys", 0)
                        + cells * ((steps - tail) / rate + tail / 6e9))
        else:
            temporal = _wavefront_seconds(resource, depth, steps, cells, sms, hardware, startup)
        prefer_ordinary = not explicit and temporal >= ordinary * (1.0 if speed else .9)
        if plan.rolling_band and not ((scatters or wide_wavefront) and prefer_ordinary):
            if wide_wavefront:
                estimated = temporal
            elif scatters or recorders:
                # Large Ampere windows pay the band rate plus transfer time for
                # each full FP32 frame. A narrow current adds no frame transfer.
                per_cell = 0.075e-9 if plan.rolling_band == 32 else 0.0625e-9
                estimated = startup + cells * steps * (per_cell + 0.75e-9 * _volume_frame_density(recorders))
            else:
                rolling_rate = {(8, 0): 23e9, (9, 0): 38e9}.get(capability, 49e9)
                if deep_rolling:
                    rolling_rate = 88e9 if plan.rolling_band >= 128 else 65e9
                estimated = 2.0 + cells * steps / rolling_rate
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
