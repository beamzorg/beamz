"""Partition resident CUDA packets and assemble their sparse observations."""

from __future__ import annotations

import threading
import weakref
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from itertools import chain, pairwise
from math import prod
from time import perf_counter
from typing import Any, cast

import numpy as np

from beamz.devices.monitors.compiler import dft_sizes, pack_monitor_layout
from beamz.simulation.compile.backend import CudaBackendUnavailable, _CudaOptions
from beamz.simulation.compile.resources import _cuda_abi as abi
from beamz.simulation.cuda.engine import _prepare as host
from beamz.simulation.cuda.engine import _runtime as runtime
from beamz.simulation.cuda.engine._capabilities import _Unsupported, _validate
from beamz.simulation.cuda.engine._contracts import (
    _CPML,
    _DFT,
    _FIELDS,
    _YEE,
    _fields,
    _graph_leaves,
    _graph_updates,
)
from beamz.simulation.cuda.engine._plan import (
    _RESERVE_BYTES,
    _admit_rolling,
    _effective_budget,
    _resident_packet_bytes,
    _rolling_band,
)
from beamz.simulation.cuda.storage import _field_indices
from beamz.simulation.execute.sharding.placement import _select_sharding_axis
from beamz.simulation.model import CompiledProgram, SimulationState

from . import _FIELD_ORDER, _slab_masks, _uniform_cpml_thickness


@contextmanager
def _on_device(module, ordinal):
    previous = module._set_device(ordinal)
    try:
        yield
    finally:
        module._set_device(previous)


def _slice(axis, lo, hi):
    return (slice(None),) * axis + (slice(lo, hi),)


def _with_axis(values, axis, replacement):
    return (*values[:axis], replacement, *values[axis + 1 :])


def _face_bytes(shape, axis):
    return 4 * prod(shape[:axis]) * prod(shape[axis + 1 :])


def _material_slice(value, axis, lo, hi):
    from beamz._region_array import RegionArray

    if not isinstance(value, RegionArray):
        return value[_slice(axis, lo, hi)]

    def read(box):
        span = slice(box[axis].start + lo, box[axis].stop + lo)
        return value[_with_axis(box, axis, span)]

    shape = _with_axis(value.shape, axis, min(hi, value.shape[axis]) - lo)
    return RegionArray(shape, value.dtype, read)


def _packed_slice(slab, lo, hi):
    """Map a physical interval to consecutive entries in the low/high CPML bank."""
    high_origin = slab.logical_stop - slab.high

    def prefix(position):
        return min(position, slab.low) + min(slab.high, max(0, position - high_origin))

    return slice(prefix(lo), prefix(hi))


def _local_sources(groups, axis, lo, stops, runtime):
    """Clip owned source slabs before upload, leaving time samples intact."""
    arguments, boxes = [], []
    for index, group in enumerate(groups):
        if group is None:
            arguments.extend(runtime._EMPTY_SOURCE_GROUP)
            continue
        coefficients = np.asarray(group.coeffs)
        starts = np.asarray(group.starts)
        stop = stops[_FIELD_ORDER[index % len(_FIELD_ORDER)]]
        origin = starts[:, axis].astype(np.int64)
        begin = np.maximum(origin, lo)
        end = np.minimum(origin + coefficients.shape[axis + 1], stop)
        rows = np.flatnonzero(begin < end)
        if not len(rows):
            arguments.extend(runtime._EMPTY_SOURCE_GROUP)
            continue
        width = int((end - begin)[rows].max())
        shape = _with_axis(coefficients.shape[1:], axis, width)
        local = np.zeros((len(rows), *shape), dtype=np.float32)
        local_starts = starts[rows]
        local_starts[:, axis] = np.minimum(begin[rows], stop - width) - lo
        for dst, src in enumerate(rows):
            a, b = begin[src], end[src]
            aligned = lo + int(local_starts[dst, axis])
            start = origin[src]
            local[(dst, *_slice(axis, a - aligned, b - aligned))] = coefficients[
                (src, *_slice(axis, a - start, b - start))
            ]
        # Padded slab boxes can overlap after clipping even if the original
        # contribution regions did not. Certify the actual launch boxes.
        boxes.append((index, local_starts.tolist(), shape))
        arguments.extend((local, np.asarray(group.waveforms)[rows], local_starts))
    return tuple(arguments), *_slab_masks(boxes)


@dataclass(frozen=True, slots=True)
class _Partition:
    # Ordinary packets split the largest component support. Temporal packets
    # split material cells and compute an overlapping standalone Yee grid.
    logical: dict[str, tuple[int, ...]]
    axis: int
    length: int
    begin: int
    end: int
    halo: int = 0

    @property
    def lo(self) -> int:
        return max(0, self.begin - self.halo)

    @property
    def hi(self) -> int:
        return min(self.length, self.end + self.halo)

    def interval(self, size: int = 0, *, owned: bool = False) -> slice:
        # Keep the upper node on every computed grid but emit it only at
        # the physical boundary. Shorter ordinary supports end one node early.
        if owned:
            return slice(
                self.begin, size if self.end == self.length else min(size, self.end)
            )
        return slice(self.lo, min(size, self.hi + max(0, size - self.length)))

    def shape(self, name: str) -> tuple[int, ...]:
        dims = self.logical[name]
        span = self.interval(dims[self.axis])
        return _with_axis(dims, self.axis, span.stop - span.start)

    @property
    def cut(self) -> tuple[int, int, int]:
        """Halo limits in local cells. Physical boundaries have no neighbor."""
        left = self.begin - self.lo if self.begin else -1
        right = self.end - self.lo if self.end < self.length else -1
        return self.axis, left, right

    def _supports(self, cpml):
        for name in _FIELDS:
            yield self.logical[name], None
        for term in (*cpml.h_terms, *cpml.e_terms):
            yield term.slab.shape, term.slab if term.axis == self.axis else None

    def banks(self, cpml: Any = "", *, owned: bool = False):
        for shape, slab in self._supports(cpml):
            size = shape[self.axis] if slab is None else slab.logical_stop
            span = self.interval(size, owned=owned)
            yield span if slab is None else _packed_slice(slab, span.start, span.stop)

    def transfers(self, cpml):
        # Restore the full computed halo but publish only the owned cells.
        prefix = (slice(None),) * self.axis
        spans = zip(self.banks(cpml), self.banks(cpml, owned=True), strict=True)
        for read, write in spans:
            local = slice(write.start - read.start, write.stop - read.start)
            yield (*prefix, read), (*prefix, write), (*prefix, local)

    def indices(self, name, raw, *, owned=True):
        shape = self.logical[name]
        size = shape[self.axis]
        return _field_indices(
            np.asarray(raw, np.int64),
            shape,
            self.axis,
            computed=self.interval(size),
            owned=self.interval(size, owned=True) if owned else None,
        )

    def gather(self, name, raw, weights):
        flat = self.indices(name, raw)
        keep = (flat >= 0) & (np.asarray(weights) != 0)
        flat[~keep] = -1
        return flat, np.where(keep, weights, 0), keep.any(axis=1)


def _slab_rows(shape, axis, start, extent):
    """Enumerate a full-volume recorder slab in C order without coordinate grids."""
    stride = prod(shape[axis + 1 :])
    bases = np.arange(prod(shape[:axis]), dtype=np.int64) * (shape[axis] * stride)
    offsets = np.arange(start * stride, (start + extent) * stride, dtype=np.int64)
    return (bases[:, None] + offsets).ravel()


def _local_monitors(monitors, part: _Partition):
    local_specs, scatter = [], []
    for spec in monitors:
        indices, weights = [], []
        active = np.zeros(spec.dft_point_count, dtype=bool)
        for component, raw, weight, enabled in zip(
            _FIELD_ORDER,
            spec.dft_flat_idx,
            spec.dft_weights,
            np.asarray(spec.dft_component_mask) > 0,
            strict=True,
        ):
            flat, values, rows = part.gather(
                component, raw, weight if enabled else np.float32(0)
            )
            active |= rows
            if np.any(flat > np.iinfo(np.int32).max):
                raise _Unsupported(
                    "A local CUDA monitor index exceeds int32; increase the shard count"
                )
            indices.append(flat.astype(np.int32))
            weights.append(values)
        points = np.flatnonzero(active)
        if not len(points):
            if part.begin:
                continue
            # The first rank carries the reference window clock even when it
            # owns no nonzero component samples from this monitor.
            points = np.zeros(1, dtype=np.int32)
            for flat in indices:
                flat[0, 0] = 0
        local_specs.append(
            replace(
                spec,
                dft_flat_idx=tuple(x[points] for x in indices),
                dft_weights=tuple(x[points] for x in weights),
                dft_point_count=len(points),
            )
        )
        scatter.append((spec, points))
    return pack_monitor_layout(local_specs), tuple(scatter)


def _local_scatters(sources, part: _Partition):
    packets = []
    for timing, component, indices, ends, coefficients, waveform in sources:
        name = _FIELDS[(0 if timing == 1 else 3) + component]
        local = part.indices(name, indices, owned=False)
        keep = local >= 0
        if not keep.any():
            continue
        local = local[keep]
        if np.max(local) > np.iinfo(np.int32).max:
            raise _Unsupported("A local CUDA sparse source index exceeds int32")
        if ends.size:
            counts = np.diff(ends, prepend=np.int32(0))
            coefficients = coefficients[np.repeat(keep, counts)]
            ends = np.cumsum(counts[keep], dtype=np.int32)
        else:
            coefficients = coefficients[keep]
        packets.append(
            (timing, component, local.astype(np.int32), ends, coefficients, waveform)
        )
    return packets


def _local_recorders(monitors, state, part: _Partition, window):
    plans, outputs = [], []
    for name, interval, sign, index, raw, weights in host._recorder_channels(monitors):
        if not np.size(raw):
            axis = part.axis
            shape = part.logical[name]
            span = part.interval(shape[axis], owned=True)
            extent = span.stop - span.start
            if extent <= 0:
                continue
            rows = _slab_rows(shape, axis, span.start, extent)
            indices = _slab_rows(part.shape(name), axis, span.start - part.lo, extent)[
                :, None
            ]
            weights = np.ones(indices.shape, dtype=np.float32)
        else:
            indices, weights, active = part.gather(name, raw, weights)
            rows = np.flatnonzero(active)
            if not rows.size:
                continue
            indices, weights = indices[rows], weights[rows]
            # Zero-weight neighbors must still have a valid local index.
            first = np.argmax(indices >= 0, axis=1, keepdims=True)
            anchor = np.take_along_axis(indices, first, axis=1)
            indices = np.where(indices < 0, anchor, indices)
        count = state.recorded_fields[index].shape[0]
        history = np.zeros((count, rows.size), dtype=np.float32)
        plans.append(
            host._recorder_packet(name, interval, sign, indices, weights, history)
        )
        outputs.append((index, rows, history, interval))
    return plans, outputs, host._recording_bytes(plans, window)


def _local_coefficients(program, table, part: _Partition, lossless: frozenset[str]):
    from beamz._region_array import uniform_value
    from beamz.simulation.cuda.storage.material_blocks import _pack_epsilon

    axis, lo, logical = part.axis, part.lo, part.logical
    changes = {}
    for name, shape in logical.items():
        hi = part.interval(shape[axis]).stop
        phase, component = name
        decay_name = f"{phase}_decay_{component}"
        source_name = f"{phase}_source_{component}"
        if phase == "e" and component in lossless:
            value = getattr(program.grid, "eps_" + name)
            if value.shape != shape:
                value = np.broadcast_to(np.asarray(value), shape)
            epsilon = _material_slice(value, axis, lo, hi)
            packed = _pack_epsilon(
                (epsilon,), program.config.dt, table, epsilon.size * 4
            )
            if packed is not None:
                changes[decay_name], codes = packed
                changes[source_name] = codes[0]
                continue
        for kind in (decay_name, source_name):
            value = getattr(program.coefficients, kind)
            if value.ndim == 3 and value.shape[axis] != 1:
                value = _material_slice(value, axis, lo, hi)
            scalar = uniform_value(value)
            changes[kind] = scalar if scalar is not None else np.asarray(value)
    return program.coefficients._replace(**changes)


def _local_term(term, support, packed, transparent):
    """Slice a recurrence, or keep its fixed bank and neutralize internal faces."""
    axis = term.axis
    width = packed.stop - packed.start
    low = min(width, max(0, term.slab.low - packed.start))
    shape = _with_axis(support, axis, width)
    slab = term.slab._replace(
        low=low, high=width - low, shape=shape, logical_stop=support[axis]
    )

    def profile(value, identity):
        if not value.size or not width:
            return np.empty(_with_axis((1, 1, 1), axis, 0), np.float32)
        if not transparent:
            return np.asarray(value)[_slice(axis, packed.start, packed.stop)]
        samples = np.array(value, dtype=np.float32, copy=True)
        if transparent[0]:
            samples.flat[:low] = identity
        if transparent[1]:
            samples.flat[low:] = identity
        return samples

    return replace(
        term,
        slab=slab,
        a=profile(term.a, 0),
        b=profile(term.b, 0),
        inv_kappa=profile(term.inv_kappa, 1),
    )


def _shard_graph(context, part: _Partition, owned, compact, fixed, transparent):
    axis, lo, logical = part.axis, part.lo, part.logical
    cpml = context.boundary.cpml
    memory, geometry, profiles, metrics = {}, [], {}, {}
    phases = (("h", _FIELDS, "e_to_h"), ("e", _FIELD_ORDER, "h_to_e"))
    for phase, names, metric in phases:
        terms = getattr(cpml, phase + "_terms")
        offsets = [0] * abi.CPML_TERM_COUNT
        local, psi = [], []
        for index, term in enumerate(terms):
            support = owned[term.component.lower()]
            slab = term.slab
            normal = term.axis == axis
            packed = slice(0, slab.low + slab.high)
            if normal and not fixed:
                packed = _packed_slice(slab, lo, lo + support[axis])
                offsets[index] = packed.start
            if compact or (normal and transparent):
                term = _local_term(term, support, packed, transparent)
            local.append(term)
            width = packed.stop - packed.start if normal else support[axis]
            psi.append(
                np.broadcast_to(np.float32(0), _with_axis(slab.shape, axis, width))
            )
        memory[f"cpml_psi_{phase}_terms"] = tuple(psi)
        profiles[phase + "_terms"] = tuple(local)
        shapes = [logical[name] for name in names]
        geometry.append(
            np.asarray([(axis, lo, 0), *shapes, offsets[:3], offsets[3:]], np.int32)
        )
        if compact:
            key = f"{metric}_{'zyx'[axis]}"
            values = getattr(context.metrics, key)
            if values.size > 1:
                extent = max(owned[name][axis] for name in names[:3])
                metrics[key] = np.asarray(values)[lo : lo + extent]
    if cpml.enabled and (compact or transparent):
        boundary = replace(context.boundary, cpml=replace(cpml, **profiles))
        context = replace(context, boundary=boundary)
    if metrics:
        context = replace(context, metrics=context.metrics._replace(**metrics))
    return context, memory, tuple(geometry)


def _local_tensor(payload, module, axis, start, stop):
    cross, origin, *metrics = payload
    origin = np.asarray(origin, dtype=np.int32).copy()
    cross = np.asarray(cross)
    original = int(origin[axis])
    begin = max(start, original)
    end = min(stop + 1, original + cross.shape[axis])
    if end <= begin:
        origin[:] = 0
        cross = np.zeros((2, 2, 2, 3), dtype=np.float32)
    else:
        cross = cross[_slice(axis, begin - original, end - original)]
        origin[axis] = begin - start
        if end - begin == 1:
            # One intersecting node still changes the adjacent Yee edge.
            pad = (0, 1) if end <= stop else (1, 0)
            cross = np.pad(cross, _with_axis(((0, 0),) * 4, axis, pad))
            origin[axis] -= pad[0]
    widths = [np.asarray(x) for x in metrics[:3]]
    if widths[axis].ndim:
        widths[axis] = widths[axis][start:stop]
    scratch = [
        module.ZeroBuffer(
            [n - int(a == 2 - c) for a, n in enumerate(cross.shape[:3])], "float32"
        )
        for c in range(3)
    ]
    return np.ascontiguousarray(cross), origin, *widths, *scratch


def _dft_counts(specs):
    count, weights = dft_sizes(specs)
    return count, count, weights


def _local_packet(
    program,
    context,
    groups,
    initial,
    module,
    part: _Partition,
    staged,
    coefficients,
    fixed_cpml=False,
    window=0,
    tensor_payload=(),
    scatter_sources=(),
):
    from beamz.simulation.cuda import runtime as rt

    cpml = program.boundary.cpml
    axis, lo, hi = part.axis, part.lo, part.hi
    owned = {name: part.shape(name) for name in part.logical}
    stops = {name: lo + shape[axis] for name, shape in owned.items()}
    if any(min(shape) < 1 for shape in owned.values()):
        raise _Unsupported("native shard count leaves an empty Yee component")
    compact = bool(window) and not fixed_cpml
    internal = lo > 0, hi < part.length
    transparent = fixed_cpml and getattr(module, "compiled_transparent_halos", False)
    graph_context, relative, geometry = _shard_graph(
        context, part, owned, compact, fixed_cpml, internal if transparent else ()
    )
    specs, scatter = _local_monitors(host._spectral(program), part)
    # Only the three DFT arenas enter the graph. The global state already
    # owns the recorder histories and fixes the accumulator precision.
    arenas = zip(_DFT, _dft_counts(specs), strict=True)
    state = initial._replace(
        **host._virtual_zeros(owned.items()),
        **relative,
        **host._virtual_zeros(arenas, initial.dft_vec_re.dtype),
    )
    graph = rt._graph_io(state, graph_context, coefficients)
    sources = _local_sources(groups, axis, lo, stops, rt)
    buffers, attributes = host._host_program(
        module,
        state,
        context,
        coefficients,
        graph,
        sources,
        specs,
        program.config.num_steps,
        ownership=bool(window),
        known_zero=True,
    )
    if compact:
        # Local metadata is authoritative. Internal Yee faces are transparent.
        faces = int(internal[0]) | (int(internal[1]) << 1)
        boundary_code = attributes["boundary_code"] & 0x3F
        attributes["boundary_code"] = boundary_code & ~(faces << (2 * axis))
    packet = buffers, attributes, geometry, specs, scatter
    if window:
        payload = _resident_packet_bytes(
            buffers, module, _CPML if cpml.enabled else _YEE
        )
        if not (tensor_payload or scatter_sources or initial.recorded_fields):
            return packet, ((), (), (), ()), payload
        tensor = (
            _local_tensor(tensor_payload, module, axis, lo, hi)
            if tensor_payload
            else ()
        )
        scatters = _local_scatters(scatter_sources, part)
        recorders, outputs, staging = _local_recorders(
            program.monitors, initial, part, window
        )
        payload += host._effect_bytes(tensor, scatters, staging)
        return packet, (tensor, scatters, recorders, outputs), payload
    # E arrives from above, H from below. Strided faces also stage the send.
    copies = (sum(staged),) * 2 if axis else staged
    surface_bytes = sum(
        _face_bytes(owned[name], axis) * copies[name[0] == "e"]
        for name in _FIELDS
        if name[1] != "zyx"[axis]
    )
    payload = sum(a.nbytes for a in chain(buffers, geometry)) + surface_bytes + 4
    return packet, ((), (), (), ()), payload


@dataclass(frozen=True, slots=True)
class _Shard:
    """One native owner and the geometry used to gather its checkpoints."""

    device: int
    owner: Any
    part: _Partition
    specs: tuple
    scatter: tuple

    def _dft_buffers(self) -> tuple:
        return tuple(np.zeros(n, np.float32) for n in _dft_counts(self.specs))


@dataclass(frozen=True, slots=True)
class _ShardKey:
    """Every option that changes native allocation or execution on a shard."""

    cuda: _CudaOptions
    uuids: tuple[str, ...]
    devices: tuple[int, ...]
    axis: int
    temporal: tuple
    minimum_band: int
    checkpoint: bool
    adaptive: bool


@dataclass
class _ShardStepper:
    module: Any
    program: CompiledProgram
    initial: SimulationState
    shards: tuple[_Shard, ...]
    domain_measure: float
    edges: tuple
    payloads: tuple
    temporal: tuple
    recordings: tuple
    key: _ShardKey
    release: weakref.finalize
    lock: Any = field(default_factory=threading.RLock)
    _completed: int = 0
    temporal_windows: int = 0
    prefix: SimulationState | None = None
    observation_step: int = 0

    def __post_init__(self):
        layout = _CPML if self.program.boundary.cpml.enabled else _YEE
        # Ordinary shard packets omit the workspace between state and DFT.
        physical = len(layout.outputs) - len(_DFT)
        self._dft_offset = layout.outputs[_DFT[0]] if self.temporal else physical

    @cached_property
    def _transfers(self):
        cpml = self.program.boundary.cpml
        return tuple((s, tuple(s.part.transfers(cpml))) for s in self.shards)

    @property
    def device_uuids(self) -> tuple[str, ...]:
        return self.key.uuids

    def _close(self):
        with self.lock:
            self.release()

    def reset(self):
        for shard in self.shards:
            with _on_device(self.module, shard.device):
                shard.owner.reset()
        self._completed = 0
        self.temporal_windows = 0
        self.prefix = None
        self.observation_step = 0

    def restore_checkpoint(self, simulation, state, contract):
        step = contract.initial_step
        self.prefix, origin, on_grid = runtime._continuation(
            simulation, self.program, state, step, sharded=True
        )
        self.observation_step = 0 if on_grid else step
        leaves = _graph_leaves(self.prefix)
        for shard, banks in self._transfers:
            packet = [
                np.ascontiguousarray(np.asarray(value)[read])
                for value, (read, _, _) in zip(leaves, banks, strict=True)
            ]
            # The prefix stays on the host. Resume every rank's local DFT at zero.
            packet.extend(shard._dft_buffers())
            with _on_device(self.module, shard.device):
                shard.owner.restore_state(
                    packet, origin, step, step - self.observation_step
                )
            del packet
        self.prefix = self.prefix._replace(**_graph_updates(_fields(self.initial)))
        self._completed = step

    def checkpoint(self):
        state = self._snapshot()
        supports = self.shards[0].part._supports(self.program.boundary.cpml)
        leaves = tuple(np.empty(shape, np.float32) for shape, _ in supports)
        for shard, banks in self._transfers:
            with _on_device(self.module, shard.device):
                for index, (read, write, local) in enumerate(banks):
                    if write[-1].start == write[-1].stop:
                        continue
                    array = leaves[index]
                    values = np.empty_like(array[read], order="C")
                    shard.owner.download_into(index, values)
                    array[write] = values[local]
                    del values
        return state._replace(**_graph_updates(leaves))

    def _advance(self, steps, *, snapshot=True):
        owners = [s.owner for s in self.shards]
        if self.temporal:
            spans, axis, window, depth, slots, *packet_links = self.temporal
            elapsed = self.module.NativeSession._run_temporal_partitions(
                owners, spans, axis, steps, window, depth, slots, True, *packet_links
            )
            self.temporal_windows += steps // window
        else:
            elapsed = self.module.NativeSession._run_shards(owners, steps)
        self._completed += steps
        return self._snapshot(include_recorders=False) if snapshot else None, elapsed

    def _clock_state(self):
        first = self.shards[0]
        with _on_device(self.module, first.device):
            clock = first.owner.clocks()
        return self.initial._replace(
            current_step=clock["current_step"], t=np.float32(clock["time"])
        )

    def _report(self):
        devices = self.key.devices
        plan = dict(
            backend="cuda",
            binding="native",
            schedule="mstep" if self.temporal else "ordinary",
            payload_bytes=sum(self.payloads),
            shard_payload_bytes=self.payloads,
            reserve_bytes=_RESERVE_BYTES,
            shard_axis="zyx"[self.key.axis],
            shard_devices=tuple(dict.fromkeys(devices)),
            partition_devices=devices,
            shard_edges=self.edges,
            reason=(
                "temporal wavefronts with overlapped boundary exchange"
                if self.temporal
                else "native slab partitions with peer halo exchange"
            ),
        )
        if self.temporal:
            plan.update(
                exchange_window=self.temporal[2],
                temporal_windows=self.temporal_windows,
                moving_depth=self.temporal[3],
                overlap_slots=self.temporal[4],
                rolling_bands=tuple(
                    s.owner.metadata().get("rolling_band", 0) for s in self.shards
                ),
            )
        return plan

    def _recording_result_options(self, *, checkpoint=False):
        return {"owned_recordings": True}

    def _final_observations(self):
        return self._snapshot()

    def _snapshot(self, *, include_recorders=True):
        dft = tuple(
            np.zeros(getattr(self.initial, name).shape, np.float32) for name in _DFT
        )
        elapsed = self._completed - self.observation_step
        for shard in self.shards:
            with _on_device(self.module, shard.device):
                clocks = shard.owner.clocks()
                if (clocks["current_step"], clocks["elapsed_steps"]) != (
                    self._completed,
                    elapsed,
                ):
                    raise RuntimeError(
                        "native shards diverged in their physical clocks"
                    )
                if not shard.specs:
                    continue
                parts = shard._dft_buffers()
                for index in range(len(parts)):
                    shard.owner.download_into(self._dft_offset + index, parts[index])
            for local, (full, points) in zip(shard.specs, shard.scatter, strict=True):
                for lane in (0, 1):
                    full.dft_view(dft[lane])[..., points] += local.dft_view(parts[lane])
                dft[2][full.dft_weight_slice] = parts[2][local.dft_weight_slice]
            del parts
        if self.prefix is not None:
            for name, values in zip(_DFT, dft, strict=True):
                values += np.asarray(getattr(self.prefix, name))
        recordings = {}
        if include_recorders and self.initial.recorded_fields:
            specs = tuple(
                spec for spec in self.program.monitors if spec.recorder_index >= 0
            )
            histories = tuple(
                np.zeros_like(history) for history in self.initial.recorded_fields
            )
            previous_steps = 0 if self.prefix is None else int(self.prefix.current_step)
            prefix = runtime._recording_prefix(
                specs, histories, self.prefix, validate=False
            )
            for index, rows, history, interval in self.recordings:
                frames = slice(previous_steps // interval, self._completed // interval)
                host._history_view(histories[index])[frames, rows] += history[frames]
            recordings = runtime._recording_state(
                specs, histories, clocks, self.program.config.dt, prefix
            )
        return self.initial._replace(
            **dict(zip(_DFT, dft, strict=True)),
            **recordings,
            **runtime._clock_updates(clocks),
        )

    def _field_diagnostics(self):
        reports = []
        for shard in self.shards:
            with _on_device(self.module, shard.device):
                reports.append(shard.owner.field_diagnostics())
        samples = {
            key: [report[key] for report in reports]
            for key in ("sums", "max_fields", "finite")
        }
        samples["sums"] = np.sum(samples["sums"], axis=0)
        return runtime._summarize_diagnostics(samples, self.domain_measure)


class _RollingUnavailable(Exception):
    """The short exchange window cannot use rolling on every local partition."""


def _admit_peer_packets(devices, remaining, payloads, module):
    """Admit both ends of each non-peer cut after every mandatory rank has been priced."""
    cost = module.temporal_peer_staging_bytes
    links = []
    for rank, (left, right) in enumerate(pairwise(devices)):
        pack = (
            left != right
            and not module._has_direct_exchange(left, right)
            and min(remaining[left], remaining[right]) >= cost
        )
        links.append(pack)
        if pack:
            for index, dev in ((rank, left), (rank + 1, right)):
                remaining[dev] -= cost
                payloads[index] += cost
    return tuple(links)


class _ShardPlan:
    """Resolve cell ownership, exchange halos and workspace requirements together."""

    def __init__(self, module, key, logical, context, temporal, tensor):
        self.module, self.key, self.tensor = module, key, tensor
        axis, count = key.axis, len(key.devices)
        length = (min if temporal else max)(shape[axis] for shape in logical.values())
        self.edges = tuple(rank * length // count for rank in range(count + 1))
        self.neighbor_storage = not temporal and getattr(
            module, "compiled_shard_rows", False
        )
        self.peer_packets = axis == 0 and getattr(
            module, "compiled_temporal_packet_links", False
        )
        self.staging = self.window = halo = 0
        self.fixed = False
        if temporal:
            if tensor:
                temporal = (8, 4, temporal[2])
            self.window = temporal[0]
            cpml = context.boundary.cpml
            self.fixed = (
                not tensor
                and not key.checkpoint
                and context.config.metric_kind == "isotropic_uniform"
                and _uniform_cpml_thickness(context) == 12
                and not cpml.metallic_edges
                and length // count >= self.window + 12
            )
            exchange = self.window * (2 if tensor else 1)
            halo = exchange + (_halo_guard(module) if self.fixed else 2)
            if length // count < halo:
                raise _Unsupported("Temporal shards require sufficient halo depth")
        self.temporal = temporal
        self.parts = tuple(
            _Partition(logical, axis, length, begin, end, halo)
            for begin, end in pairwise(self.edges)
        )
        if temporal and axis:
            faces = sum(
                _face_bytes(shape, axis)
                for shape, slab in self.parts[0]._supports(cpml)
                if slab is None or not self.fixed
            )
            self.staging = 2 * (exchange + 1) * faces

    def workspace(self, packet, effects, part, info, steps, available, reference):
        """Use the same packet for admission and native allocation."""
        args, attrs = packet[:2]
        settings = dict(recorders=effects[2], scatters=effects[1])
        shape = tuple(map(min, zip(*(field.shape for field in args[:6]), strict=True)))
        band = 0
        if getattr(self.module, "compiled_shard_resource_cuts", False):
            settings.update(
                partition_cut=part.cut, boundary_code=attrs["boundary_code"]
            )
            if (
                self.fixed
                and not part.axis
                and self.temporal[1] % 8 == 0
                and getattr(self.module, "compiled_rolling_tiles", False)
            ):
                band = _rolling_band(shape, info, steps)

        def price(choice, **options):
            span, depth, slots = choice
            return self.module.moving_resource_plan(
                args,
                depth=depth,
                raw_slots=slots,
                macro_slab_count=span // depth,
                **settings,
                **options,
            )

        if not part.axis and not self.peer_packets:
            attrs["allow_peer_packets"] = 0
        resource = price(
            self.temporal,
            tensor=self.tensor,
            **({"rolling_band": band} if band else {}),
        )
        if band:
            envelope = None
            if reference and resource.get("rolling_extra_bytes") is not None:
                old = price(reference)
                planes = sum(cut >= 0 for cut in part.cut[1:]) * (
                    reference[0] - self.window
                )
                extra = planes * sum(_face_bytes(field.shape, 0) for field in args[:6])
                envelope = (
                    old["extra_gpu_bytes"] + old.get("field_frontier_bytes", 0) + extra
                )
            width, cost = _admit_rolling(
                resource, prod(shape), band, available, envelope=envelope
            )
            if (
                cost is not None
                and width
                and (not reference or width >= self.key.minimum_band)
            ):
                attrs["rolling_band"] = width
                return int(cost)
        if reference:
            raise _RollingUnavailable
        return int(resource["extra_gpu_bytes"])


def _prepare_shards(
    simulation,
    module,
    key: _ShardKey,
    resources: ExitStack,
    temporal: tuple,
    reference: tuple,
) -> _ShardStepper:
    devices, axis, cuda = key.devices, key.axis, key.cuda
    steps = min(host._CHUNK_STEPS, simulation.num_steps)
    program = host._native_program(simulation, steps, cuda)
    _validate(program, native_effects=bool(temporal))
    context, logical, groups, scatter_sources, coeffs, tensor_payload = (
        host._resident_inputs(module, program, temporal=temporal)
    )
    tensor = bool(tensor_payload)
    local_program = replace(program, coefficients=coeffs) if tensor else program
    plan = _ShardPlan(module, key, logical, context, temporal, tensor)
    initial = host._initial_state(simulation, program, logical=logical)
    shards, payloads, shard_recordings = [], [], []
    domain_measure = 0.0
    reserve = _RESERVE_BYTES
    remaining = {}
    neighbor_storage = plan.neighbor_storage

    def close(owner, device: int) -> None:
        with _on_device(module, device):
            owner.close()

    table = host._coefficient_table(simulation, module)
    lossless = frozenset() if tensor_payload else host._lossless_axes(program.grid)
    ranks = (-1, *devices, -1)
    for rank, (ordinal, part) in enumerate(zip(devices, plan.parts, strict=True)):
        with _on_device(module, ordinal):
            neighbors = ranks[rank], ranks[rank + 2]
            staged = (True, True)
            if neighbor_storage or plan.staging:
                staged = tuple(
                    peer >= 0 and not module._has_direct_exchange(ordinal, peer)
                    for peer in neighbors
                )
            packet, effects, payload = _local_packet(
                local_program,
                context,
                groups,
                initial,
                module,
                part,
                staged,
                _local_coefficients(local_program, table, part, lossless),
                fixed_cpml=plan.fixed,
                window=plan.window,
                tensor_payload=tensor_payload,
                scatter_sources=scatter_sources,
            )
            diagnostics = None
            if key.adaptive:
                diagnostics = host._diagnostic_inputs(program, part, tensor=tensor)
                domain_measure = diagnostics[2]
                payload += diagnostics[3]
            info = module.device_info()
            available = min(
                remaining.get(ordinal, _effective_budget(info, cuda.budget) - reserve),
                info["free_memory_bytes"] - reserve,
            )
            if temporal:
                payload += plan.staging * sum(staged)
                payload += plan.workspace(
                    packet,
                    effects,
                    part,
                    info,
                    simulation.num_steps,
                    available - payload,
                    reference,
                )
            if payload > available:
                raise MemoryError(
                    f"CUDA shard {rank} needs {payload} bytes plus {reserve} reserve"
                )
            remaining[ordinal] = available - payload
            kind = "mstep" if temporal else "generated"
            device_sm = info.get("major"), info.get("minor")
            if neighbor_storage and device_sm in ((8, 0), (8, 6), (9, 0), (12, 0)):
                kind = "sharded"
            owner = module.NativeSession(
                *packet[:2], preserve_inputs=False, kind=kind, initialize_scratch=False
            )
            resources.callback(close, owner, ordinal)
            if any(effects[:3]):
                owner.configure_effects(*effects[:3], plan.window)
            geometry, specs, scatter = packet[2:]
            if not temporal:
                peers = (neighbors,) if neighbor_storage else ()
                owner._configure_shard(geometry, *peers)
            if diagnostics is not None:
                if len(diagnostics) == 5:
                    owner.configure_diagnostics(
                        *diagnostics[:3], interpolation=diagnostics[4]
                    )
                elif temporal:
                    selection = axis, part.begin - part.lo, part.cut[2]
                    owner.configure_diagnostics(*diagnostics[:3], selection)
                else:
                    owner.configure_diagnostics(*diagnostics[:3])
            shards.append(_Shard(ordinal, owner, part, specs, scatter))
            shard_recordings.extend(effects[3])
            payloads.append(
                payload
                if temporal
                else int(owner.metadata()["allocated_payload_bytes"])
            )
            del packet, effects, diagnostics, geometry
    layout = ()
    if temporal:
        spans = tuple((part.lo, part.begin, part.end) for part in plan.parts)
        layout = (spans, axis, *plan.temporal)
        if plan.peer_packets:
            layout += (_admit_peer_packets(devices, remaining, payloads, module),)
    return _ShardStepper(
        module=module,
        program=program,
        initial=initial,
        shards=tuple(shards),
        domain_measure=domain_measure,
        edges=plan.edges,
        payloads=tuple(payloads),
        temporal=layout,
        recordings=tuple(shard_recordings),
        key=key,
        release=weakref.finalize(simulation, resources.pop_all().close),
    )


def _run_shards(
    simulation,
    module,
    devices,
    axis,
    *,
    temporal=(),
    minimum_band=0,
    cuda=None,
    segment=None,
    state=None,
    **options: Any,
):
    import jax

    callback = options.get("progress_callback") is not None
    if callback and options.get("wall_start") is None:
        options["wall_start"] = perf_counter()
    infos = {ordinal: module.device_info(ordinal) for ordinal in set(devices)}
    uuids = tuple(sorted({str(info["uuid"]) for info in infos.values()}))
    with (
        runtime._device_ownership(uuids) as stack,
        jax.default_device(jax.devices("cpu")[0]),
    ):
        key = _ShardKey(
            cuda or _CudaOptions.from_env(),
            uuids,
            tuple(devices),
            axis,
            temporal,
            minimum_band,
            segment is not None,
            options.get("termination") is not None,
        )

        def prepare(choice, reference=()):
            with ExitStack() as resources:
                return _prepare_shards(
                    simulation, module, key, resources, choice, reference
                )

        def create(_previous):
            if (
                not key.checkpoint
                and temporal
                and temporal[0] > 16
                and axis == 0
                and getattr(module, "compiled_rolling_tiles", False)
            ):
                shape = simulation.grid.shape_zyx
                owned = (shape[0] // len(devices), *shape[1:])
                if _rolling_band(owned, infos[devices[0]], simulation.num_steps):
                    with suppress(_RollingUnavailable):
                        return prepare((16, 8, 6), temporal)
            if minimum_band:
                raise _Unsupported("The admitted rolling band underfills this GPU")
            return prepare(temporal)

        owner, reused = runtime._reserve(
            stack, simulation, set(uuids), lambda owner: owner.key == key, create
        )
        stepper = cast(_ShardStepper, owner)
        if reused:
            stepper.reset()
        if key.checkpoint and state is not None:
            stepper.restore_checkpoint(simulation, state, segment)
        alignment = stepper.temporal[2] if callback and stepper.temporal else 1
        return runtime._run_native(
            stepper,
            simulation,
            alignment=alignment,
            report=stepper._report,
            collect=stepper.checkpoint if key.checkpoint else stepper._snapshot,
            segment=segment,
            **options,
        )


def _native_shard_axis(request, shape, count):
    # A face normal to x reads one FP32 value from each strided row. Each
    # such load costs at least one 32-byte sector. The y and z faces read rows.
    if request == "auto":
        eligible = [axis for axis in range(3) if shape[axis] >= count]
        if eligible:
            return max(eligible, key=lambda axis: shape[axis] / (8 if axis == 2 else 1))
    return "zyx".index(_select_sharding_axis(request, shape))


def _temporal_shard_choice(
    shape, axis, count, steps, device, *, automatic, tile=(), guard=14
):
    """Amortize the halo and wavefront over the cells owned by each GPU."""
    name = device.get("name", "")
    local_3090 = count == 1 and name == "NVIDIA GeForce RTX 3090"
    rolling_a100 = (
        name == "NVIDIA A100-SXM4-80GB"
        and axis == 0
        and bool(_rolling_band((shape[0] // count, *shape[1:]), device, steps))
    )
    measured = (
        local_3090
        or rolling_a100
        or name in ("NVIDIA H100 80GB HBM3", "NVIDIA GeForce RTX 5090")
    )
    if automatic and (not measured or prod(shape) // count < 60_000_000 or steps < 128):
        return ()
    depth = 32 if name == "NVIDIA GeForce RTX 5090" else 16
    extent = shape[axis] // count
    window = 2 * depth
    if extent < window + guard:
        return ()
    if local_3090:
        return window, depth, 4
    for width in (64, 128):
        if extent >= 10 * width and steps >= 2 * width:
            window = max(window, width)
    if (
        name in ("NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB")
        and window >= 64
        and tile
        and device.get("multiprocessors", 0) > 0
        and _frontier_tiles(shape, axis, tile) >= 6 * device["multiprocessors"]
    ):
        # Broad slabs already fill the GPU. Further widening the halo increases
        # redundant work and storage without exposing more concurrent tiles.
        return 64, depth, 8
    slots = 4 if depth == 32 else (8 if window == 128 else 6)
    return window, depth, slots


def _frontier_tiles(shape, axis, tile):
    return prod(
        (n + t - 1) // t
        for k, (n, t) in enumerate(zip(shape, tile, strict=True))
        if k != axis
    )


def _halo_guard(module):
    return 2 if getattr(module, "compiled_transparent_halos", False) else 14


def _minimum_temporal_slabs(shape, axis, count, window, guard=14):
    """Fit staggered local fields, including both exchange halos, in int32."""
    width = shape[axis]
    face = prod(n + 1 for k, n in enumerate(shape) if k != axis)
    span = np.iinfo(np.int32).max // face - 1
    halo = window + guard
    if (width + count - 1) // count + min(count - 1, 2) * halo <= span:
        return 1
    owned = span - 2 * halo
    if owned < halo:
        raise _Unsupported("CUDA partition cross-section exceeds the local index range")
    return max(2, (width + count * owned - 1) // (count * owned))


def _split_underfilled_frontier(shape, axis, count, depth, device, tile):
    """A second resident slab supplies independent tiles during narrow wavefronts."""
    name = device.get("name")
    eligible = name == "NVIDIA GeForce RTX 5090" or (
        count == 1 and name == "NVIDIA GeForce RTX 3090"
    )
    return (
        eligible
        and bool(tile)
        and _frontier_tiles(shape, axis, tile) <= device.get("multiprocessors", 0)
        and shape[axis] // (2 * count) >= 16 * depth
        and prod(shape) // count >= 60_000_000
    )


def _try_sharded_run(
    simulation,
    config,
    module,
    cuda,
    *,
    requested,
    automatic,
    termination,
    segment,
    state,
    **options,
):
    """Place an admitted native workload, or defer to a single owner or FFI."""
    try:
        device_count = module._device_count()
    except (AttributeError, RuntimeError):
        return None, config.num_devices != 1
    count = device_count if config.num_devices is None else int(config.num_devices)
    if count < 1 or (count == 1 and device_count == 0):
        return None, False
    if count > device_count:
        raise ValueError(
            f"Requested {count} sharding devices, but only {device_count} CUDA devices are available"
        )
    shape = simulation.grid.shape_zyx
    ordinary_axis = _native_shard_axis(config.axis, shape, count)
    axis = (
        max(range(3), key=shape.__getitem__) if config.axis == "auto" else ordinary_axis
    )
    temporal = ()
    if (
        requested != "ordinary"
        and cuda.memory_policy != "capacity"
        and hasattr(module, "_has_direct_exchange")
        and hasattr(getattr(module, "NativeSession", None), "_run_temporal_partitions")
    ):
        device = module.device_info(0)
        tile = getattr(module, "compiled_owned_zyx", ())
        guard = _halo_guard(module)
        temporal = _temporal_shard_choice(
            shape,
            axis,
            count,
            simulation.num_steps,
            device,
            automatic=requested == "auto",
            tile=tile,
            guard=guard,
        )
    devices = tuple(range(count))
    run = partial(
        _run_shards, simulation, module, cuda=cuda, termination=termination, **options
    )
    if temporal:
        window, depth, slots = temporal
        if termination is not None:
            # Checks occur at the requested physical steps. Fit a complete
            # two-macro exchange between checks whenever the cadence allows it.
            while depth > 4 and 2 * depth > termination.chunk_steps:
                depth //= 2
            pair = 2 * depth
            window = min(window, max(1, termination.chunk_steps // pair) * pair)
        per_gpu = _minimum_temporal_slabs(shape, axis, count, window, guard)
        choices = []
        if per_gpu == 1 and _split_underfilled_frontier(
            shape, axis, count, depth, device, tile
        ):
            choices.append((2, (2 * depth, depth, slots)))
        if count * per_gpu > 1:
            choices.append((per_gpu, (window, depth, slots)))
        prefer_rolling = (
            requested == "auto" and device.get("name") == "NVIDIA A100-SXM4-80GB"
        )
        for copies, choice in choices:
            placement = tuple(ordinal for ordinal in devices for _ in range(copies))
            try:
                result = run(
                    placement,
                    axis,
                    temporal=choice,
                    segment=segment,
                    state=state,
                    minimum_band=64 if prefer_rolling else 0,
                )
                return result, False
            except _Unsupported:
                break
            except CudaBackendUnavailable:
                if not automatic or requested != "auto":
                    raise
                return None, True
            except MemoryError:
                if copies == per_gpu and (per_gpu > 1 or requested == "temporal"):
                    raise
    if count == 1:
        return None, False
    if requested == "temporal" or segment is not None:
        return None, True
    try:
        result = run(devices, ordinary_axis)
    except (CudaBackendUnavailable, _Unsupported):
        return None, True
    return result, False
