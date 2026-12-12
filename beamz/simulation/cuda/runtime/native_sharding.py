"""Partition resident CUDA packets and assemble their sparse observations."""

from __future__ import annotations

import threading
import weakref
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from math import prod
from time import perf_counter
from typing import Any, cast

import numpy as np

from beamz.devices.monitors.compiler import dft_sizes, pack_monitor_layout
from beamz.simulation import _cuda_abi as abi
from beamz.simulation.backend import CudaBackendUnavailable, _CudaOptions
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
    _admit_rolling,
    _resident_packet_bytes,
    _rolling_band,
)
from beamz.simulation.model import CompiledProgram, SimulationState
from beamz.simulation.sharding import _select_sharding_axis

_FIELD_ORDER = (*_FIELDS[3:], *_FIELDS[:3])


@contextmanager
def _on_device(module, ordinal):
    previous = module._set_device(ordinal)
    try:
        yield
    finally:
        module._set_device(previous)


def _slice(axis, lo, hi):
    return tuple(
        slice(lo, hi) if dimension == axis else slice(None) for dimension in range(3)
    )


def _face_bytes(shape, axis):
    return 4 * prod(shape[:axis]) * prod(shape[axis + 1 :])


def _material_slice(value, axis, lo, hi):
    from beamz._region_array import RegionArray

    if not isinstance(value, RegionArray):
        return value[_slice(axis, lo, hi)]
    shape = list(value.shape)
    shape[axis] = min(hi, shape[axis]) - lo

    def read(box):
        key = list(box)
        key[axis] = slice(box[axis].start + lo, box[axis].stop + lo)
        return value[tuple(key)]

    return RegionArray(tuple(shape), value.dtype, read)


def _packed_slice(slab, lo, hi):
    """Map a physical interval to consecutive entries in the low/high CPML bank."""
    high_origin = slab.logical_stop - slab.high

    def prefix(position):
        return min(position, slab.low) + min(slab.high, max(0, position - high_origin))

    return slice(prefix(lo), prefix(hi))


def _local_sources(groups, axis, lo, stops, runtime):
    """Clip owned source slabs before upload, leaving time samples intact."""
    from . import _slab_masks

    arguments, boxes = [], []
    for index, group in enumerate(groups):
        if group is None:
            arguments.extend(runtime._EMPTY_SOURCE_GROUP)
            continue
        coefficients, samples, starts = (
            np.asarray(value) for value in (group.coeffs, group.waveforms, group.starts)
        )
        field = _FIELDS[index % 3 + (0 if 3 <= index < 6 else 3)]
        stop = stops[field]
        span = coefficients.shape[axis + 1]
        intersections = [
            (i, max(lo, int(start)), min(stop, int(start) + span))
            for i, start in enumerate(starts[:, axis])
            if max(lo, int(start)) < min(stop, int(start) + span)
        ]
        if not intersections:
            arguments.extend(runtime._EMPTY_SOURCE_GROUP)
            continue
        shape = list(coefficients.shape)
        shape[0] = len(intersections)
        shape[axis + 1] = max(end - begin for _, begin, end in intersections)
        local = np.zeros(shape, dtype=np.float32)
        local_starts = np.copy(starts[[i for i, _, _ in intersections]])
        for dst, (src, begin, end) in enumerate(intersections):
            start = int(starts[src, axis])
            aligned = min(begin, stop - shape[axis + 1])
            local[(dst, *_slice(axis, begin - aligned, end - aligned))] = coefficients[
                (src, *_slice(axis, begin - start, end - start))
            ]
            local_starts[dst, axis] = aligned - lo
        # Padded slab boxes can overlap after clipping even if the original
        # contribution regions did not. Certify the actual launch boxes.
        boxes.append((index, local_starts.tolist(), shape[1:]))
        arguments.extend(
            (local, samples[[i for i, _, _ in intersections]], local_starts)
        )
    return tuple(arguments), *_slab_masks(boxes)


def _slab_indices(raw, shape, local, axis, origin, begin, end):
    """Change the cut-axis stride in flat Yee indices before narrowing to int32."""
    stride = prod(shape[axis + 1 :])
    outer, offset = np.divmod(np.asarray(raw, np.int64), shape[axis] * stride)
    owned = (outer >= 0) & (outer < prod(shape[:axis]))
    owned &= (offset >= begin * stride) & (offset < end * stride)
    return outer * (local[axis] * stride) + offset - origin * stride, owned


def _slab_rows(shape, axis, start, extent):
    """Enumerate a full-volume recorder slab in C order without coordinate grids."""
    stride = prod(shape[axis + 1 :])
    bases = np.arange(prod(shape[:axis]), dtype=np.int64) * (shape[axis] * stride)
    offsets = np.arange(start * stride, (start + extent) * stride, dtype=np.int64)
    return (bases[:, None] + offsets).ravel()


def _local_monitors(monitors, logical, owned, axis, lo, hi, origin=None):
    """Remap only owned interpolation neighbors into ragged local DFT rows."""
    origin = lo if origin is None else origin
    local_specs, scatter = [], []
    for spec in monitors:
        indices, weights = [], []
        active = np.zeros(spec.dft_point_count, dtype=bool)
        component_mask = np.asarray(spec.dft_component_mask) > 0
        for index, (component, raw, weight) in enumerate(
            zip(_FIELD_ORDER, spec.dft_flat_idx, spec.dft_weights, strict=True)
        ):
            flat, local = _slab_indices(
                raw, logical[component], owned[component], axis, origin, lo, hi
            )
            local &= (np.asarray(weight) != 0) & component_mask[index]
            active |= np.any(local, axis=1)
            flat = np.where(local, flat, -1)
            if np.any(flat > np.iinfo(np.int32).max):
                raise _Unsupported(
                    "A local CUDA monitor index exceeds int32; increase the shard count"
                )
            indices.append(flat.astype(np.int32))
            weights.append(np.where(local, weight, np.float32(0)))
        points = np.flatnonzero(active)
        if not len(points):
            if lo:
                continue
            # The first rank carries the reference window clock even when it
            # owns no nonzero component samples from this monitor.
            points = np.zeros(1, dtype=np.int32)
            # Preserve a valid clock-only gather, owned by this first rank.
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


def _local_scatters(sources, logical, shapes, axis, lo):
    packets = []
    for timing, component, indices, ends, coefficients, waveform in sources:
        name = _FIELDS[(0 if timing == 1 else 3) + component]
        local, keep = _slab_indices(
            indices, logical[name], shapes[name], axis, lo, lo, lo + shapes[name][axis]
        )
        if not np.any(keep):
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


def _local_recorders(monitors, state, logical, shapes, axis, lo, begin, end, window):
    from beamz.simulation.cuda.engine._prepare import (
        _recorder_channels,
        _recorder_packet,
        _recording_bytes,
    )

    plans, outputs = [], []
    for name, interval, sign, index, raw, weights in _recorder_channels(monitors):
        shape, local = logical[name], shapes[name]
        if not np.size(raw):
            extent = min(end, shape[axis]) - begin
            if extent <= 0:
                continue
            rows = _slab_rows(shape, axis, begin, extent)
            indices = _slab_rows(local, axis, begin - lo, extent)[:, None]
            weights = np.ones(indices.shape, dtype=np.float32)
        else:
            indices, owned = _slab_indices(raw, shape, local, axis, lo, begin, end)
            weights = np.asarray(weights)
            owned &= weights != 0
            rows = np.flatnonzero(np.any(owned, axis=1))
            if not rows.size:
                continue
            indices, keep = indices[rows], owned[rows]
            # Zero-weight neighbors must still have a valid local index.
            anchor = np.take_along_axis(
                indices, np.argmax(keep, axis=1)[:, None], axis=1
            )
            indices = np.where(keep, indices, anchor)
            weights = np.where(keep, weights[rows], 0)
        count = state.recorded_fields[index].shape[0]
        history = np.zeros((count, rows.size), dtype=np.float32)
        plans.append(_recorder_packet(name, interval, sign, indices, weights, history))
        outputs.append((index, rows, history, interval))
    return plans, outputs, _recording_bytes(plans, window)


def _local_coefficients(
    program, coefficient_table, axis, lo, stops, logical, *, pack_lossless=True
):
    from beamz._region_array import uniform_value
    from beamz.const import EPS_0
    from beamz.simulation.cuda.storage.material_blocks import pack_material_blocks

    changes = {}
    for name in _FIELDS:
        hi = stops[name]
        h_or_e, component = name
        decay_name = f"{h_or_e}_decay_{component}"
        source_name = f"{h_or_e}_source_{component}"
        if h_or_e == "e" and pack_lossless:
            conductivity = getattr(program.grid, "sig_" + component)
            if uniform_value(conductivity) == 0:
                value = getattr(program.grid, "eps_" + name)
                if value.shape == logical[name]:
                    epsilon = _material_slice(value, axis, lo, hi)
                else:
                    epsilon = np.broadcast_to(np.asarray(value), logical[name])[
                        _slice(axis, lo, hi)
                    ]
                packed = pack_material_blocks(
                    (epsilon,), max_bytes=prod(epsilon.shape) * 4, host=True
                )
                if packed is not None:
                    tables, codes = packed
                    changes[decay_name] = coefficient_table(
                        np.ascontiguousarray(tables[0], dtype=np.float32),
                        np.float32(program.config.dt),
                        np.float32(EPS_0),
                    )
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
    shape = list(support)
    shape[axis] = width
    slab = term.slab._replace(
        low=low, high=width - low, shape=tuple(shape), logical_stop=support[axis]
    )

    def profile(value, identity):
        if not value.size or not width:
            empty = tuple(0 if dim == axis else 1 for dim in range(3))
            return np.empty(empty, np.float32)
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


def _shard_graph(context, logical, owned, axis, lo, *, compact, fixed, transparent):
    """Derive local graph inputs and global exchange geometry from the same cuts."""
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
            shape = list(slab.shape)
            shape[axis] = packed.stop - packed.start if normal else support[axis]
            psi.append(np.broadcast_to(np.float32(0), shape))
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
    begin = max(start, int(origin[axis]))
    end = min(stop + 1, int(origin[axis]) + cross.shape[axis])
    if end - begin < 2:
        # A one-node intersection still affects a local Yee edge. Pad it on
        # the available side, while an empty intersection has no correction.
        if end <= begin:
            origin[:] = 0
            cross = np.zeros((2, 2, 2, 3), dtype=np.float32)
        else:
            original = int(origin[axis])
            pads = [(0, 0)] * 4
            if end <= stop:
                pads[axis] = (0, 1)
            else:
                pads[axis] = (1, 0)
            cross = np.pad(cross[_slice(axis, begin - original, end - original)], pads)
            origin[axis] = begin - start - pads[axis][0]
    else:
        original = int(origin[axis])
        cross = cross[_slice(axis, begin - original, end - original)]
        origin[axis] = begin - start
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


def _local_packet(
    program,
    context,
    groups,
    initial,
    module,
    axis,
    lo,
    hi,
    logical,
    ownership: tuple[int, int] | None = None,
    staged=(True, True),
    coefficient_table=None,
    tensor_coefficients=None,
    fixed_cpml=False,
    window=0,
    tensor_payload=(),
    scatter_sources=(),
):
    from beamz.simulation import execute
    from beamz.simulation.cuda import runtime as rt
    from beamz.simulation.cuda.engine._prepare import _host_buffers, _host_program

    cpml = program.boundary.cpml
    # Each halo uses the staggered supports of a standalone Yee grid.
    minimum = min(shape[axis] for shape in logical.values())
    stops = {
        name: hi + shape[axis] - minimum if ownership else min(hi, shape[axis])
        for name, shape in logical.items()
    }
    owned = {
        name: tuple(stops[name] - lo if k == axis else n for k, n in enumerate(shape))
        for name, shape in logical.items()
    }
    if any(min(shape) < 1 for shape in owned.values()):
        raise _Unsupported("native shard count leaves an empty Yee component")
    compact = ownership is not None and not fixed_cpml
    transparent = fixed_cpml and getattr(module, "compiled_transparent_halos", False)
    graph_context, relative, geometry = _shard_graph(
        context,
        logical,
        owned,
        axis,
        lo,
        compact=compact,
        fixed=fixed_cpml,
        transparent=(lo > 0, hi < minimum) if transparent else (),
    )
    specs, scatter = _local_monitors(
        (
            spec
            for spec in program.monitors
            if spec.dft_enabled and spec.freq_count and spec.dft_point_count
        ),
        logical,
        owned,
        axis,
        *(ownership or (lo, hi)),
        origin=lo,
    )
    local_program = replace(program, monitors=specs)
    state = initial._replace(
        **{
            name: np.broadcast_to(np.float32(0), shape) for name, shape in owned.items()
        },
        **relative,
        **execute.monitor_runtime.empty_monitor_values(
            local_program, num_steps=program.config.num_steps, virtual_dft=True
        ),
    )
    if tensor_coefficients is not None:
        program = replace(program, coefficients=tensor_coefficients)
    coefficients = _local_coefficients(
        program,
        coefficient_table or module.electric_coefficient_table,
        axis,
        lo,
        stops,
        logical,
        pack_lossless=tensor_coefficients is None,
    )
    graph = rt._graph_io(state, graph_context, coefficients)
    sources = _local_sources(groups, axis, lo, stops, rt)
    packed = (
        rt.pack_dft_monitors(
            specs,
            host=True,
            ragged=getattr(module, "compiled_ragged_dft_gather", False),
        )
        if specs
        else None
    )
    args, _, _, attributes = _host_program(
        state,
        context,
        coefficients,
        graph,
        sources,
        packed,
        program.config.num_steps,
        ownership=bool(ownership),
    )
    layout = _CPML if cpml.enabled else _YEE
    zeroable = layout.zeroable - layout.deferred
    if ownership:
        workspace = layout.inputs["workspace_hx"]
        zeroable = zeroable.union(range(workspace, workspace + abi.FIELD_COUNT))
    else:
        zeroable = {
            index if index < layout.monitor else index - 2 * abi.FIELD_COUNT
            for index in zeroable
        }
    buffers, attributes = _host_buffers(
        module, args, attributes, zeroable, known_zero=True
    )
    if compact:
        # Local metadata is authoritative. Internal Yee faces are transparent.
        boundary_code = attributes["boundary_code"] & 0x3F
        if lo:
            boundary_code &= ~(1 << (2 * axis))
        if hi < minimum:
            boundary_code &= ~(2 << (2 * axis))
        attributes["boundary_code"] = boundary_code
    packet = buffers, attributes, geometry, specs, scatter
    if ownership:
        payload = _resident_packet_bytes(buffers, module, layout)
        if not (tensor_payload or scatter_sources or initial.recorded_fields):
            return packet, ((), (), (), ()), payload
        tensor = (
            _local_tensor(tensor_payload, module, axis, lo, hi)
            if tensor_payload
            else ()
        )
        scatters = _local_scatters(scatter_sources, logical, owned, axis, lo)
        recorders, outputs, staging = _local_recorders(
            program.monitors, initial, logical, owned, axis, lo, *ownership, window
        )
        payload += staging + sum(array.nbytes for array in tensor)
        payload += sum(array.nbytes for source in scatters for array in source[2:])
        return packet, (tensor, scatters, recorders, outputs), payload
    surface_bytes = 0
    for name in _FIELDS:
        if "xyz".index(name[1]) == 2 - axis:
            continue
        incoming = int(
            name[0] == "e"
        )  # E arrives from the upper neighbor, H from the lower.
        copies = int(staged[incoming]) + int(axis != 0 and staged[1 - incoming])
        surface_bytes += _face_bytes(owned[name], axis) * copies
    payload = sum(a.nbytes for a in buffers) + surface_bytes
    payload += 4 + sum(x.nbytes for x in geometry)
    return packet, ((), (), (), ()), payload


def _download_dft(session, specs, scatter, cpml, target, temporal=False):
    if not specs:
        return
    value_count, weight_count = dft_sizes(specs)
    parts = tuple(
        np.empty(n, dtype=np.float32) for n in (value_count, value_count, weight_count)
    )
    offset = abi.CPML_GRAPH_OUTPUT_COUNT if cpml else abi.YEE_GRAPH_OUTPUT_COUNT
    if temporal:
        offset += 12
    for i, part in enumerate(parts):
        session.download_into(offset + i, part)
    for local, (full, points) in zip(specs, scatter, strict=True):
        for dst, src in zip(target[:2], parts[:2], strict=True):
            full.dft_view(dst)[:, :, points] += local.dft_view(src)
        target[2][full.dft_weight_slice] = parts[2][local.dft_weight_slice]


@dataclass
class _ShardStepper:
    module: Any
    program: CompiledProgram
    initial: SimulationState
    shards: tuple
    domain_measure: float
    axis: int
    edges: tuple
    payloads: tuple
    temporal: tuple
    recordings: tuple
    regions: tuple
    key: tuple
    device_uuids: tuple
    release: weakref.finalize
    lock: Any = field(default_factory=threading.RLock)
    _completed: int = 0
    temporal_windows: int = 0
    prefix: SimulationState | None = None
    observation_step: int = 0

    def _close(self):
        with self.lock:
            self.release()

    def reset(self):
        for ordinal, owner, _, _ in self.shards:
            with _on_device(self.module, ordinal):
                owner.reset()
        self._completed = 0
        self.temporal_windows = 0
        self.prefix = None
        self.observation_step = 0

    def _checkpoint_slices(self, lo, hi, *, staggered_high=True):
        """Select physical and packed intervals in CUDA graph bank order."""

        def stop(length):
            return hi + int(staggered_high and length > self.edges[-1])

        for value in _fields(self.initial):
            yield slice(lo, stop(value.shape[self.axis]))
        cpml = self.program.boundary.cpml
        for term in (*cpml.h_terms, *cpml.e_terms):
            slab = term.slab
            if term.axis == self.axis:
                yield _packed_slice(slab, lo, stop(slab.logical_stop))
            else:
                yield slice(lo, stop(slab.shape[self.axis]))

    def restore_checkpoint(self, simulation, state, contract):
        from beamz.simulation.execute import runtime_inputs

        self.prefix = runtime_inputs(
            self.program,
            state,
            monitor_steps=simulation.num_steps - contract.initial_step,
        )
        step = contract.initial_step
        origin = np.float32(simulation.time[0])
        spacing = np.float32(self.program.config.dt)
        time = np.float32(state.t)
        if not np.isfinite(time):
            raise _Unsupported(
                "Native sharded continuation requires a finite state time"
            )
        on_grid = np.abs(time - (origin + spacing * np.float32(step))) <= np.spacing(
            abs(time)
        )
        if not on_grid:
            origin = time
            self.observation_step = step
        leaves = _graph_leaves(self.prefix)
        for (ordinal, owner, specs, _), (lo, hi) in zip(
            self.shards, self.regions, strict=True
        ):
            sections = self._checkpoint_slices(lo, hi)
            packet = [
                np.ascontiguousarray(
                    np.asarray(value)[_slice(self.axis, cut.start, cut.stop)]
                )
                for value, cut in zip(leaves, sections, strict=True)
            ]
            lengths = dft_sizes(specs)
            packet.extend(np.zeros(n, np.float32) for n in (lengths[0], *lengths))
            with _on_device(self.module, ordinal):
                owner.restore_state(
                    packet, float(origin), step, step - self.observation_step
                )
        self.prefix = self.prefix._replace(**_graph_updates(_fields(self.initial)))
        self._completed = step

    def checkpoint(self):
        state = self._snapshot()
        axis = self.axis
        cpml = self.program.boundary.cpml
        shapes = [value.shape for value in _fields(self.initial)]
        shapes.extend(term.slab.shape for term in (*cpml.h_terms, *cpml.e_terms))
        leaves = tuple(np.empty(shape, np.float32) for shape in shapes)
        for rank, ((ordinal, owner, _, _), (lo, hi)) in enumerate(
            zip(self.shards, self.regions, strict=True)
        ):
            begin, end = self.edges[rank : rank + 2]
            # Internal cuts assign the staggered interface sample to the upper
            # owner. The final rank owns the actual staggered exterior sample.
            local = self._checkpoint_slices(lo, hi)
            owned = self._checkpoint_slices(
                begin, end, staggered_high=end == self.edges[-1]
            )
            with _on_device(self.module, ordinal):
                for index, (array, region, target) in enumerate(
                    zip(leaves, local, owned, strict=True)
                ):
                    if target.start == target.stop:
                        continue
                    shape = list(array.shape)
                    shape[axis] = region.stop - region.start
                    values = np.empty(shape, dtype=array.dtype)
                    owner.download_into(index, values)
                    start = target.start - region.start
                    array[_slice(axis, target.start, target.stop)] = values[
                        _slice(axis, start, target.stop - region.start)
                    ]
        return state._replace(**_graph_updates(leaves))

    def _advance(self, steps, *, snapshot=True):
        owners = [owner for _, owner, _, _ in self.shards]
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
        ordinal, owner, _, _ = self.shards[0]
        with _on_device(self.module, ordinal):
            clock = owner.clocks()
        return self.initial._replace(
            current_step=clock["current_step"], t=np.float32(clock["time"])
        )

    def _report(self):
        devices = tuple(ordinal for ordinal, *_ in self.shards)
        plan = dict(
            backend="cuda",
            binding="native",
            schedule="mstep" if self.temporal else "ordinary",
            payload_bytes=sum(self.payloads),
            shard_payload_bytes=self.payloads,
            reserve_bytes=512 << 20,
            shard_axis="zyx"[self.axis],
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
                    owner.metadata().get("rolling_band", 0)
                    for _, owner, _, _ in self.shards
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
        for ordinal, owner, specs, scatter in self.shards:
            with _on_device(self.module, ordinal):
                clocks = owner.clocks()
                if (
                    clocks["current_step"] != self._completed
                    or clocks["elapsed_steps"] != elapsed
                ):
                    raise RuntimeError(
                        "native shards diverged in their physical clocks"
                    )
                _download_dft(
                    owner,
                    specs,
                    scatter,
                    self.program.boundary.cpml.enabled,
                    dft,
                    bool(self.temporal),
                )
        if self.prefix is not None:
            for name, values in zip(_DFT, dft, strict=True):
                values += np.asarray(getattr(self.prefix, name))
        recordings = {}
        if include_recorders and self.initial.recorded_fields:
            from beamz.simulation.cuda.engine._runtime import _recording_state

            specs = tuple(
                spec for spec in self.program.monitors if spec.recorder_index >= 0
            )
            histories = tuple(
                np.zeros_like(history) for history in self.initial.recorded_fields
            )
            prefix = []
            previous_steps = 0 if self.prefix is None else int(self.prefix.current_step)
            if self.prefix is not None and previous_steps:
                for spec in specs:
                    count = previous_steps // spec.record_interval
                    prefix.append(
                        self.prefix.recorded_times[spec.recorder_index][:count]
                    )
                    for index in spec.field_buffer_indices:
                        histories[index][:count] = self.prefix.recorded_fields[index][
                            :count
                        ]
            for index, rows, history, interval in self.recordings:
                count = self._completed // interval
                start = previous_steps // interval
                histories[index].reshape(history.shape[0], -1)[start:count, rows] += (
                    history[start:count]
                )
            recordings = _recording_state(
                specs, histories, clocks, self.program.config.dt, prefix
            )
        return self.initial._replace(
            **dict(zip(_DFT, dft, strict=True)),
            **recordings,
            current_step=np.asarray(self._completed, np.int32),
            t=np.asarray(clocks["time"], np.float32),
        )

    def _field_diagnostics(self):
        from beamz.simulation.cuda.engine._runtime import _summarize_diagnostics

        reports = []
        for ordinal, owner, _, _ in self.shards:
            with _on_device(self.module, ordinal):
                reports.append(owner.field_diagnostics())
        return _summarize_diagnostics(
            {
                "sums": np.sum([report["sums"] for report in reports], axis=0),
                "max_fields": [report["max_fields"] for report in reports],
                "finite": [report["finite"] for report in reports],
            },
            self.domain_measure,
        )


class _RollingUnavailable(Exception):
    """The short exchange window cannot use rolling on every local partition."""


def _admit_peer_packets(devices, remaining, payloads, module):
    """Admit both ends of each non-peer cut after every mandatory rank has been priced."""
    cost = module.temporal_peer_staging_bytes
    links = []
    for rank, (left, right) in enumerate(zip(devices[:-1], devices[1:], strict=True)):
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


def _shard_diagnostics(program, axis, lo, hi, begin, end, ownership, tensor):
    from beamz.simulation.cuda.engine._prepare import _diagnostic_inputs

    if tensor:
        return _diagnostic_inputs(program, (axis, lo, hi), owned=ownership)
    return _diagnostic_inputs(
        program, (axis, begin, ownership[1] if ownership else end)
    )


def _prepare_shards(
    simulation,
    module,
    devices,
    axis,
    adaptive,
    cuda,
    resources,
    temporal=(),
    reference=(),
    minimum_band=0,
    checkpoint=False,
):
    from beamz.simulation import execute
    from beamz.simulation.compile import compile_program
    from beamz.simulation.cuda.engine._prepare import (
        _coefficient_table,
        _host_sources,
        _host_tensor,
    )

    program = compile_program(
        simulation,
        num_steps=min(256, simulation.num_steps),
        backend="cuda_streamed",
        native_preparation=True,
        native_options=cuda,
    )
    _validate(program, native_effects=bool(temporal))
    context = execute.build_step_context(program, low_memory=True)
    _validate(program, context, native_effects=bool(temporal))
    tensor_payload, tensor_coefficients = (), None
    tensor = bool(program.coefficients.e_inverse_offdiagonal.size)
    if tensor:
        if not temporal or not getattr(module, "compiled_temporal_tensor", False):
            raise _Unsupported(
                "Sharded tensor CUDA requires a tensor-capable temporal component"
            )
        tensor_coefficients, tensor_payload = _host_tensor(
            context, program.coefficients
        )
    logical = {
        name: tuple(getattr(program.grid, name.capitalize()).shape) for name in _FIELDS
    }
    groups, scatter_sources = _host_sources(
        context, logical.__getitem__, index_dtype=np.int64
    )
    length = max(shape[axis] for shape in logical.values())
    window = depth = slots = exchange = guard = 0
    fast_cpml = False
    if temporal:
        from beamz.simulation.cuda.runtime import _uniform_cpml_thickness

        window, depth, slots = temporal
        thickness = _uniform_cpml_thickness(context)
        length = min(shape[axis] for shape in logical.values())
        fast_cpml = (
            not tensor
            and not checkpoint
            and program.config.metric_kind == "isotropic_uniform"
            and thickness == 12
            and not context.boundary.cpml.metallic_edges
            and length // len(devices) >= window + 12
        )
        guard = _halo_guard(module) if fast_cpml else 2
        if tensor:
            window, depth = 8, 4
            temporal = window, depth, slots
        exchange = 2 * window if tensor else window
        if length // len(devices) < exchange + guard:
            raise _Unsupported("Temporal shards require sufficient halo depth")
    spans = []
    edges = [rank * length // len(devices) for rank in range(len(devices) + 1)]
    initial = SimulationState(
        **{
            name: np.broadcast_to(np.float32(0), shape)
            for name, shape in logical.items()
        },
        cpml_psi_h_terms=(),
        cpml_psi_e_terms=(),
        **execute.monitor_runtime.empty_monitor_values(
            program,
            num_steps=simulation.num_steps,
            host_recorders=True,
            virtual_dft=True,
        ),
        t=np.asarray(simulation.time[0], np.float32),
        current_step=np.asarray(0, np.int32),
    )
    shards, payloads = [], []
    domain_measure = 0.0
    reserve = 512 << 20
    remaining = {}
    shard_recordings, shard_regions = [], []
    neighbor_storage = not temporal and getattr(module, "compiled_shard_rows", False)
    per_link_packets = (
        temporal
        and axis == 0
        and getattr(module, "compiled_temporal_packet_links", False)
    )
    staging_per_peer = 0
    if temporal and axis != 0:
        cpml = program.boundary.cpml
        faces = sum(_face_bytes(shape, axis) for shape in logical.values())
        faces += sum(
            _face_bytes(term.slab.shape, axis)
            for term in (*cpml.h_terms, *cpml.e_terms)
            if term.axis != axis or not fast_cpml
        )
        staging_per_peer = 2 * (exchange + 1) * faces

    def close(owner, device):
        with _on_device(module, device):
            owner.close()

    for rank, ordinal in enumerate(devices):
        with _on_device(module, ordinal):
            begin, end = edges[rank : rank + 2]
            lo, hi = begin, end
            ownership = None
            if temporal:
                halo = exchange + guard
                lo = begin - halo if rank else 0
                hi = end + halo if rank + 1 < len(devices) else length
                ownership = (begin, end + int(rank == len(devices) - 1))
                spans.append((lo, begin, end))
            shard_regions.append((lo, hi))
            neighbors = (
                devices[rank - 1] if rank else -1,
                devices[rank + 1] if rank + 1 < len(devices) else -1,
            )
            staged = (True, True)
            if neighbor_storage or staging_per_peer:
                staged = tuple(
                    peer >= 0 and not module._has_direct_exchange(ordinal, peer)
                    for peer in neighbors
                )
            packet, effects, payload = _local_packet(
                program,
                context,
                groups,
                initial,
                module,
                axis,
                lo,
                hi,
                logical,
                ownership,
                staged,
                coefficient_table=_coefficient_table(simulation, module),
                tensor_coefficients=tensor_coefficients,
                fixed_cpml=fast_cpml,
                window=window,
                tensor_payload=tensor_payload,
                scatter_sources=scatter_sources,
            )
            args, attrs, geometry, specs, scatter = packet
            local_tensor, scatters, recorders, outputs = effects
            shard_recordings.extend(outputs)
            diagnostics = (
                _shard_diagnostics(program, axis, lo, hi, begin, end, ownership, tensor)
                if adaptive
                else None
            )
            if diagnostics is not None:
                payload += diagnostics[3]
            info = module.device_info()
            budget = cuda.budget or int(info["total_memory_bytes"] * 0.9)
            available = min(
                remaining.get(ordinal, budget - reserve),
                info["free_memory_bytes"] - reserve,
            )
            if temporal:
                payload += staging_per_peer * sum(staged)
                cut = {}
                if getattr(module, "compiled_shard_resource_cuts", False):
                    cut = {
                        "partition_cut": (
                            axis,
                            begin - lo if rank else -1,
                            end - lo if rank + 1 < len(devices) else -1,
                        ),
                        "boundary_code": attrs["boundary_code"],
                    }
                local_shape = tuple(min(f.shape[k] for f in args[:6]) for k in range(3))
                band = 0
                if (
                    fast_cpml
                    and axis == 0
                    and cut
                    and depth % 8 == 0
                    and getattr(module, "compiled_rolling_tiles", False)
                ):
                    band = _rolling_band(local_shape, info, simulation.num_steps)
                    if band:
                        cut["rolling_band"] = band
                resource_plan = module.moving_resource_plan(
                    args,
                    depth=depth,
                    raw_slots=slots,
                    macro_slab_count=window // depth,
                    recorders=recorders,
                    scatters=scatters,
                    tensor=tensor,
                    **cut,
                )
                envelope = None
                if reference and resource_plan.get("rolling_extra_bytes") is not None:
                    # Shortening the exchange removes entire resident Yee planes.
                    # Price the old workspace on the smaller input conservatively.
                    old_window, old_depth, old_slots = reference
                    old_plan = module.moving_resource_plan(
                        args,
                        depth=old_depth,
                        raw_slots=old_slots,
                        macro_slab_count=old_window // old_depth,
                        recorders=recorders,
                        scatters=scatters,
                        **{
                            key: value
                            for key, value in cut.items()
                            if key != "rolling_band"
                        },
                    )
                    neighbors = int(rank > 0) + int(rank + 1 < len(devices))
                    fields_per_plane = sum(prod(field.shape[1:]) for field in args[:6])
                    envelope = (
                        old_plan["extra_gpu_bytes"]
                        + old_plan.get("field_frontier_bytes", 0)
                        + 4 * fields_per_plane * neighbors * (old_window - window)
                    )
                width, rolling_bytes = (
                    _admit_rolling(
                        resource_plan,
                        prod(local_shape),
                        band,
                        available - payload,
                        envelope=envelope,
                    )
                    if band
                    else (0, None)
                )
                if reference and (not width or width < minimum_band):
                    raise _RollingUnavailable
                if width:
                    attrs = dict(attrs, rolling_band=width)
                payload += int(
                    resource_plan["extra_gpu_bytes"]
                    if rolling_bytes is None
                    else rolling_bytes
                )
                if axis == 0 and not per_link_packets:
                    # Older binaries can still exchange dense faces without scratch.
                    attrs = dict(attrs, allow_peer_packets=0)
            if payload > available:
                raise MemoryError(
                    f"CUDA shard {rank} needs {payload} bytes plus {reserve} reserve"
                )
            remaining[ordinal] = available - payload
            kind = "mstep" if temporal else "generated"
            if neighbor_storage and (info.get("major"), info.get("minor")) in (
                (8, 0),
                (8, 6),
                (9, 0),
                (12, 0),
            ):
                kind = "sharded"
            owner = module.NativeSession(
                args,
                attrs,
                preserve_inputs=False,
                kind=kind,
                initialize_scratch=False,
            )
            resources.callback(close, owner, ordinal)
            if local_tensor or recorders or scatters:
                owner.configure_effects(local_tensor, scatters, recorders, window)
            if not temporal:
                if neighbor_storage:
                    owner._configure_shard(geometry, neighbors)
                else:
                    owner._configure_shard(geometry)
            if diagnostics is not None:
                domain_measure = diagnostics[2]
                selection = (
                    axis,
                    begin - lo,
                    end - lo if rank + 1 < len(devices) else -1,
                )
                if len(diagnostics) == 5:
                    owner.configure_diagnostics(
                        *diagnostics[:3], interpolation=diagnostics[4]
                    )
                else:
                    owner.configure_diagnostics(
                        *diagnostics[:3], *((selection,) if ownership else ())
                    )
            shards.append((ordinal, owner, specs, scatter))
            payloads.append(
                payload
                if temporal
                else int(owner.metadata()["allocated_payload_bytes"])
            )
            del packet, args, geometry
    packet_links = (
        (_admit_peer_packets(devices, remaining, payloads, module),)
        if per_link_packets
        else ()
    )
    return (
        program,
        initial,
        tuple(shards),
        domain_measure,
        axis,
        tuple(edges),
        tuple(payloads),
        (tuple(spans), axis, *temporal, *packet_links) if temporal else (),
        tuple(shard_recordings),
        tuple(shard_regions),
    )


def _run_shards(
    simulation,
    module,
    devices,
    axis,
    *,
    progress=False,
    store_full_materials=False,
    performance=True,
    termination=None,
    wall_start=None,
    temporal=(),
    minimum_band=0,
    cuda=None,
    segment=None,
    state=None,
    progress_callback=None,
):
    """Execute spatial partitions on their assigned CUDA devices."""
    import jax

    from beamz.simulation.cuda.engine._runtime import (
        _LOCK,
        _SESSIONS,
        _clear,
        _device_ownership,
        _reserve,
        _retire_overlapping,
        _run_native,
    )

    if progress_callback is not None and wall_start is None:
        wall_start = perf_counter()
    checkpoint = segment is not None
    infos = {ordinal: dict(module.device_info(ordinal)) for ordinal in set(devices)}
    uuids = sorted({str(info["uuid"]) for info in infos.values()})
    with _device_ownership(uuids) as stack, jax.default_device(jax.devices("cpu")[0]):
        cuda = cuda or _CudaOptions.from_env()
        key = (
            "sharded",
            cuda,
            tuple(uuids),
            tuple(devices),
            axis,
            temporal,
            minimum_band,
            checkpoint,
            termination is not None,
        )

        def prepare(choice, reference=()):
            with ExitStack() as resources:
                parts = _prepare_shards(
                    simulation,
                    module,
                    devices,
                    axis,
                    termination is not None,
                    cuda,
                    resources,
                    choice,
                    reference,
                    minimum_band,
                    checkpoint,
                )
                return _ShardStepper(
                    module,
                    *parts,
                    key=key,
                    device_uuids=tuple(uuids),
                    release=weakref.finalize(simulation, resources.pop_all().close),
                )

        with _LOCK:
            _retire_overlapping(simulation, set(uuids))
            stepper = cast("_ShardStepper | None", _SESSIONS.get(simulation))
            if stepper is not None and stepper.key != key:
                _clear(simulation)
                stepper = None
            reused = stepper is not None
            if (
                not reused
                and not checkpoint
                and temporal
                and temporal[0] > 16
                and axis == 0
                and getattr(module, "compiled_rolling_tiles", False)
            ):
                shape = simulation.grid.shape_zyx
                owned = (shape[0] // len(devices), *shape[1:])
                if _rolling_band(owned, infos[devices[0]], simulation.num_steps):
                    with suppress(_RollingUnavailable):
                        stepper = prepare((16, 8, 6), temporal)
            if stepper is None:
                if minimum_band:
                    raise _Unsupported("The admitted rolling band underfills this GPU")
                stepper = prepare(temporal)
            if not reused:
                _SESSIONS[simulation] = stepper
            _reserve(stack, simulation, stepper)
        if reused:
            stepper.reset()
        if checkpoint and state is not None:
            stepper.restore_checkpoint(simulation, state, segment)
        alignment = (
            stepper.temporal[2]
            if progress_callback is not None and stepper.temporal
            else 1
        )
        return _run_native(
            stepper,
            simulation,
            alignment=alignment,
            report=stepper._report,
            collect=stepper.checkpoint if checkpoint else stepper._snapshot,
            segment=segment,
            termination=termination,
            progress=progress,
            progress_callback=progress_callback,
            wall_start=wall_start,
            store_full_materials=store_full_materials,
            performance=performance,
        )


def _native_shard_axis(request, shape, count):
    if request != "auto":
        return "zyx".index(_select_sharding_axis(request, shape))
    # A face normal to x reads one FP32 value from each strided row. Each
    # such load costs at least one 32-byte sector. The y and z faces read rows.
    eligible = [axis for axis in range(3) if shape[axis] >= count]
    if not eligible:
        return "zyx".index(_select_sharding_axis("auto", shape))
    return max(eligible, key=lambda axis: shape[axis] / (8 if axis == 2 else 1))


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
    if automatic and (
        (
            not local_3090
            and not rolling_a100
            and name not in ("NVIDIA H100 80GB HBM3", "NVIDIA GeForce RTX 5090")
        )
        or prod(shape) // count < 60_000_000
        or steps < 128
    ):
        return ()
    depth = 32 if name == "NVIDIA GeForce RTX 5090" else 16
    extent = shape[axis] // count
    if extent < 2 * depth + guard:
        return ()
    window = 2 * depth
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
    if (
        device.get("name") not in ("NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 3090")
        or not tile
    ):
        return False
    return (
        (count == 1 or device["name"] == "NVIDIA GeForce RTX 5090")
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
    temporal_axis = (
        max(range(3), key=shape.__getitem__) if config.axis == "auto" else ordinary_axis
    )
    temporal = ()
    device = {}
    if (
        requested != "ordinary"
        and cuda.memory_policy != "capacity"
        and hasattr(module, "_has_direct_exchange")
        and hasattr(getattr(module, "NativeSession", None), "_run_temporal_partitions")
    ):
        device = module.device_info(0)
        temporal = _temporal_shard_choice(
            shape,
            temporal_axis,
            count,
            simulation.num_steps,
            device,
            automatic=requested == "auto",
            tile=getattr(module, "compiled_owned_zyx", ()),
            guard=_halo_guard(module),
        )
        if temporal and termination is not None:
            window, depth, slots = temporal
            # Checks occur at the requested physical steps. Fit a complete
            # two-macro exchange between checks whenever the cadence allows it.
            while depth > 4 and 2 * depth > termination.chunk_steps:
                depth //= 2
            window = min(
                window,
                max(2 * depth, termination.chunk_steps // (2 * depth) * (2 * depth)),
            )
            temporal = window, depth, slots
    devices = tuple(range(count))
    options.update(cuda=cuda, termination=termination)
    if temporal:
        window, depth, slots = temporal
        per_gpu = _minimum_temporal_slabs(
            shape, temporal_axis, count, window, _halo_guard(module)
        )
        minimum = tuple(ordinal for ordinal in devices for _ in range(per_gpu))
        placements: list[tuple[tuple[int, ...], tuple[int, int, int]]] = (
            [(minimum, temporal)] if len(minimum) > 1 else []
        )
        if per_gpu == 1 and _split_underfilled_frontier(
            shape,
            temporal_axis,
            count,
            depth,
            device,
            getattr(module, "compiled_owned_zyx", ()),
        ):
            paired = tuple(ordinal for ordinal in devices for _ in range(2))
            placements.insert(0, (paired, (2 * depth, depth, slots)))
        for placement, choice in placements:
            try:
                return _run_shards(
                    simulation,
                    module,
                    placement,
                    temporal_axis,
                    temporal=choice,
                    minimum_band=(
                        64
                        if requested == "auto"
                        and device.get("name") == "NVIDIA A100-SXM4-80GB"
                        else 0
                    ),
                    segment=segment,
                    state=state,
                    **options,
                ), False
            except _Unsupported:
                break
            except CudaBackendUnavailable:
                if not automatic or requested != "auto":
                    raise
                return None, True
            except MemoryError:
                if placement == minimum and (per_gpu > 1 or requested == "temporal"):
                    raise
    if count == 1:
        return None, False
    if requested == "temporal" or segment is not None:
        return None, True
    try:
        result = _run_shards(simulation, module, devices, ordinary_axis, **options)
    except (CudaBackendUnavailable, _Unsupported):
        return None, True
    return result, False
