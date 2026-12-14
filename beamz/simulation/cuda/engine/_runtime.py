"""One CUDA controller, with a frozen plan and owned native state per simulation."""
from __future__ import annotations

import gc
import os
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from beamz.devices.monitors.compiler import pack_monitor_layout
from beamz.simulation import backend as backends

from ._capabilities import _Unsupported
from ._contracts import (
    _CPML,
    _DFT,
    _FIELDS,
    _YEE,
    _fields,
    _graph_leaves,
    _Packet,
    _StateContract,
)
from ._plan import _choose, _Plan
from ._prepare import _capture, _compile, _diagnostic_inputs, _host_buffers

if TYPE_CHECKING:
    from beamz.simulation.cuda.runtime.native_sharding import _ShardStepper

_SESSIONS: weakref.WeakKeyDictionary[Any, _Session | _ShardStepper] = weakref.WeakKeyDictionary()
_LOCK = threading.RLock()
_DEVICE_LOCKS: dict[str, Any] = {}

def _summarize_diagnostics(diagnostics, domain_measure):
    from beamz.const import EPS_0, MU_0

    energy = np.float32(0)
    for index in (3, 4, 5, 0, 1, 2):
        constant = EPS_0 if index >= 3 else MU_0
        energy = np.float32(energy + np.float32(0.5 * constant) * np.float32(diagnostics["sums"][index]))
    for cross in diagnostics["sums"][6:]:
        energy = np.float32(energy + np.float32(EPS_0) * np.float32(cross))
    return float(energy) * domain_measure, float(np.max(diagnostics["max_fields"])), bool(np.all(diagnostics["finite"]))


def _recording_state(specs, histories, clocks, dt, prefix, *, checkpoint_steps=()):
    """Rebuild each recorder's physical clock, retaining any resumed prefix."""
    step = int(clocks["current_step"])
    offset = step - int(clocks["elapsed_steps"])
    origin, dt = np.float32(clocks["observation_origin"]), np.float32(dt)
    frames, steps, times, counts = [], [], [], []
    for spec in specs:
        interval = int(spec.record_interval)
        count = step // interval
        indices = np.arange(1, count + 1, dtype=np.int32) * interval
        physical = origin + (indices - offset).astype(np.float32) * dt
        if prefix:
            previous = prefix[spec.recorder_index]
            physical[:previous.size] = previous
        for index in spec.field_buffer_indices:
            history = histories[index]
            if checkpoint_steps:
                detached = np.zeros_like(history)
                detached[:count] = history[:count]
                history = detached
            frames.append(history)
        if checkpoint_steps:
            padding = checkpoint_steps[spec.recorder_index].size - count
            indices = np.pad(indices, (0, padding))
            physical = np.pad(physical, (0, padding))
        steps.append(indices)
        times.append(physical)
        counts.append(np.asarray(count, np.int32))
    return {
        "recorded_fields": tuple(frames), "recorded_steps": tuple(steps),
        "recorded_times": tuple(times), "recorded_counts": tuple(counts),
    }


def _run_native(
    stepper, simulation, *, alignment, report, collect=None, segment=None, state_only=False,
    progress=False, store_full_materials=False, performance=True, termination=None,
    progress_callback=None, wall_start=None,
):
    """Drive an admitted owner, deferring checkpoint or shard collection until the last callback."""
    from beamz.simulation import execute
    from beamz.simulation.results import SimulationRun

    initial_step = 0 if segment is None else segment.initial_step
    state = None
    if termination is not None:
        result = execute.run_until_terminated(
            simulation, termination, backend="cuda", sharding=None, _native=stepper,
            progress=progress, progress_callback=progress_callback, _wall_start=wall_start,
            store_full_materials=store_full_materials, performance=performance,
        )
    else:
        steps = simulation.num_steps if segment is None else segment.steps
        state, elapsed = execute._run_chunks(
            stepper, execute._chunk_lengths(steps, progress, progress_callback, alignment=alignment),
            initial_step=initial_step, progress=progress, snapshot=collect is None,
            progress_callback=progress_callback, wall_start=wall_start,
        )
        if collect is not None:
            state = collect()
        if state_only:
            return state
        result = execute._run_results(
            simulation, stepper.program, state, steps=steps, completed_steps=stepper._completed,
            runtime_s=elapsed if performance else None, store_full_materials=store_full_materials,
            **stepper._recording_result_options(checkpoint=segment is not None),
        )
    plan = report()
    plan.update(initial_step=initial_step, final_step=stepper._completed,
                state_ownership=segment.ownership if segment is not None else "private")
    object.__setattr__(result, "_cuda_plan", MappingProxyType(plan))
    if segment is None:
        return result
    assert state is not None
    return SimulationRun(results=result, state=state)


class _Session:
    def __init__(self, simulation: Any = "", module: Any = "", *, requested: str = "auto", cuda: backends._CudaOptions | None = None, diagnostics: bool = False, compact_monitors: bool = False) -> None:
        import jax

        from beamz.simulation import execute
        from beamz.simulation.model import SimulationState

        cuda = cuda or backends._CudaOptions.from_env()
        self.lock = threading.RLock()
        self.has_diagnostics = diagnostics
        self._checkpoint_refs = ()
        self._checkpoint_tree = None
        self._completed = 0
        self._temporal_blocks = self._ordinary_tail_steps = 0
        self._on_grid = True
        self._compact_monitors = False
        self._monitor_check_bytes = -1
        if diagnostics and not hasattr(module.NativeSession, "configure_diagnostics"):
            raise _Unsupported("Installed CUDA component lacks native termination diagnostics; rebuild it")
        with jax.default_device(jax.devices("cpu")[0]):
            device = module.device_info()
            self.device_uuid = str(device["uuid"])
            self.device_uuids = (self.device_uuid,)
            self.key = (requested, cuda, self.device_uuid)
            effective_budget = min(cuda.budget or int(device["total_memory_bytes"]*.9), int(device["free_memory_bytes"]))
            prepared_steps = min(execute._chunk_lengths(simulation.num_steps)[0], 256)
            if cuda.budget and not getattr(module,"compiled_coefficient_staging_bytes",0):
                raise _Unsupported("Installed component lacks bounded native coefficient preparation")
            self.program = _compile(simulation, module, steps=prepared_steps, memory_budget=effective_budget, cuda=cuda)
            psi_zero = np.zeros((), dtype=np.float32)
            if compact_monitors and getattr(module, "compiled_compact_dft_components", False):
                self.program = self._pack_monitor_components(self.program)
                self._compact_monitors = any(m.dft_packed_components is not None for m in self.program.monitors)
            fields = {name: np.asarray(getattr(self.program.grid, name.capitalize())) for name in _FIELDS}
            self.initial = SimulationState(**fields,
                cpml_psi_h_terms=tuple(np.broadcast_to(psi_zero, t.slab.shape) for t in self.program.boundary.cpml.h_terms),
                cpml_psi_e_terms=tuple(np.broadcast_to(psi_zero, t.slab.shape) for t in self.program.boundary.cpml.e_terms),
                polarization=(), **execute.monitor_runtime.empty_monitor_values(self.program, num_steps=simulation.num_steps, host_recorders=True, virtual_dft=True),
                t=np.asarray(simulation.time[0], np.float32), current_step=np.asarray(0, np.int32))
            temporal_recorders = getattr(module, "compiled_temporal_recorders", False)
            temporal_tensors = getattr(module, "compiled_temporal_tensor", False)
            depth = 4 if temporal_tensors and self.program.coefficients.e_inverse_offdiagonal.size else 16
            packet = _capture(self.program, self.initial, prepared_steps,
                native_effects=hasattr(module.NativeSession, "configure_effects"),
                clamp_source_tails=getattr(module, "compiled_clamped_source_tails", False),
                ragged_gather=getattr(module, "compiled_ragged_dft_gather", False),
                minimum_recorder_chunk=depth if requested=="temporal" and temporal_recorders else 1)
            tensor, scatters, recorders = packet["effects"]
            effects_bytes = packet["effects_bytes"]
            self._chunk_steps = packet["chunk_steps"]
            self._recorder_specs = tuple(m for m in self.program.monitors if m.recorder_index >= 0)
            self._recording_prefix = ()
            self._shared_recordings = False
            layout = _CPML if len(packet["arguments"]) == _CPML.input_count else _YEE
            self.packet = _Packet(*_host_buffers(module, packet["arguments"], packet["attributes"], layout.zeroable))
            device = module.device_info()
            temporal_reason = ""
            if not getattr(module, "compiled_temporal_boundary_widths", False):
                if self.packet.attributes["boundary_code"] != (12 << 8):
                    temporal_reason = "temporal execution requires symmetric CPML12 without PEC"
                elif min(min(self.packet._buffer(name).shape) for name in _FIELDS) <= 24:
                    temporal_reason = "temporal execution requires a positive interior beyond CPML12"
            groups = tuple(self.packet.arguments[i].shape[0] for i in range(layout.source,layout.monitor,3))
            coincident = int(self.packet.attributes["coincident_source_group_mask"])
            temporal_sources = getattr(module, "compiled_temporal_sources", False)
            if not temporal_sources and any(count>1 and not (coincident>>i)&1 for i,count in enumerate(groups)):
                temporal_reason = "noncoincident sources require ordinary execution"
            if tensor and not temporal_tensors:
                temporal_reason = "off-diagonal electric tensors require ordinary execution"
            elif scatters and not temporal_sources:
                temporal_reason = "irregular sources require ordinary execution"
            if recorders and not temporal_recorders:
                temporal_reason = "installed CUDA component requires ordinary execution for field recorders"
            elif recorders and self._chunk_steps < depth:
                temporal_reason = f"field recorder staging cannot fit a {depth}-step temporal block"
            if diagnostics and tensor and not getattr(module, "compiled_tensor_diagnostics", False):
                raise _Unsupported("Installed CUDA component lacks native tensor energy diagnostics")
            diagnostic_inputs = _diagnostic_inputs(self.program) if diagnostics else None
            diagnostic_bytes = diagnostic_inputs[3] if diagnostic_inputs is not None else 0
            self.plan = _choose(
                self.packet.arguments, module, device, steps=simulation.num_steps,
                requested=requested, budget=cuda.budget, temporal_reason=temporal_reason, memory_policy=cuda.memory_policy,
                extra_payload_bytes=diagnostic_bytes + effects_bytes,
                recorder_staging_bytes=effects_bytes if recorders and not (tensor or scatters) else 0,
                scatters=scatters, recorders=recorders, tensor=bool(tensor), attributes=self.packet.attributes,
            )
            if self.plan.direct_volume_recording:
                recorders = ()
                effects_bytes = 0
            elif self.plan.boundary_gather_bytes:
                effects_bytes = self.plan.boundary_gather_bytes
            if self.plan.ordinary_general and not getattr(module,"compiled_general_ordinary",False):
                raise _Unsupported("Installed component lacks general native ordinary execution: " + self.plan.reason)
            if self.plan.payload_bytes + self.plan.reserve_bytes > int(device["free_memory_bytes"]):
                raise MemoryError("The frozen CUDA plan does not fit currently free GPU memory")
            self.initial = self.initial._replace(**self.packet._state_inputs())
            del packet, fields
            gc.collect()
            native_attributes = dict(self.packet.attributes)
            if self.plan.schedule == "temporal" and getattr(module, "compiled_rolling_tiles", False):
                native_attributes.update(moving_macros=self.plan.macro_slab_count, rolling_band=self.plan.rolling_band)
            self.native = module.NativeSession(self.packet.arguments, native_attributes, preserve_inputs=False,
                kind="mstep" if self.plan.schedule=="temporal" else "generated", initialize_scratch=False)
            try:
                if tensor or scatters or recorders:
                    tensor_inputs = tuple(
                        module.ZeroBuffer(a.shape, "float32") if i >= 5
                        else np.ascontiguousarray(a) if a.ndim else np.asarray(a)
                        for i, a in enumerate(tensor)
                    )
                    acquisition = {"at_boundaries": True} if self.plan.boundary_gather_bytes else {}
                    allocated = self.native.configure_effects(tensor_inputs, scatters, recorders, self._chunk_steps, **acquisition)
                    if allocated != effects_bytes:
                        raise RuntimeError("Native CUDA effect allocations differ from the admitted plan")
                if diagnostic_inputs is not None:
                    self._domain_measure = diagnostic_inputs[2]
                    report = self.native.configure_diagnostics(*diagnostic_inputs[:3])
                    self.plan = replace(self.plan, payload_bytes=self.plan.payload_bytes - diagnostic_bytes + int(report["gpu_bytes"]))
            except BaseException:
                self.native.close()
                raise

    @staticmethod
    def _pack_monitor_components(program):
        spectral = tuple(m for m in program.monitors if m.dft_enabled and m.freq_count and m.dft_point_count)
        components = {
            m.monitor_index: tuple(int(c) for c in np.flatnonzero(np.asarray(m.dft_component_mask) > 0))
            for m in spectral
        }
        if not all(components.values()) or all(len(c) == 6 for c in components.values()):
            return program
        monitors = pack_monitor_layout(program.monitors, components=components)
        return replace(program, monitors=monitors)

    def _advance(self, steps, *, snapshot=True):
        """Advance owned state in place; download only cumulative observations."""
        start = time.perf_counter()
        if self.plan.schedule == "temporal":
            # Direct full frames reuse the staggered field at its acquisition
            # boundary. Native batching owns the internal graph slabs.
            options = {"scheduling_sms": self.plan.scheduling_sms} if self.plan.scheduling_sms else {}
            interval = min(s.record_interval for s in self._recorder_specs) if self.plan.direct_volume_recording else 0
            step, end = self._completed, self._completed + steps
            while step < end:
                length = end - step
                if interval:
                    length = min(length, interval - step % interval)
                report = self.native.run_moving([length], self.plan.depth, self.plan.raw_slots, **options)
                if report is not None:
                    self._temporal_blocks += int(report["moving_macro_count"])
                    self._ordinary_tail_steps += int(report["ordinary_tail_steps"])
                step += length
                if interval and step % interval == 0:
                    self._download_volume_frames(step)
        else:
            chunk_steps = getattr(self, "_chunk_steps", 256)
            complete, tail = divmod(steps, chunk_steps)
            chunks = [chunk_steps] * complete + ([tail] if tail else [])
            self.native.run_schedule(chunks)
        elapsed = time.perf_counter() - start
        self._completed += steps
        if not snapshot:
            return None, elapsed
        return self._final_observations(), elapsed

    def _download_volume_frames(self, step):
        for spec in self._recorder_specs:
            count, remainder = divmod(step, spec.record_interval)
            if remainder:
                continue
            for name, sign, index in zip(spec.canonical_components, spec.component_signs, spec.field_buffer_indices, strict=True):
                component = _FIELDS.index(name.lower())
                history = self.initial.recorded_fields[index]
                frame = history[count - 1].reshape(self.packet.arguments[component].shape)
                self.native.download_into(component, frame)
                if sign < 0:
                    np.negative(frame, out=frame)

    def _restore_recordings(self, state):
        self._recording_prefix = ()
        if state is None or not self._recorder_specs:
            return
        step = int(state.current_step)
        if len(state.recorded_counts) != len(self._recorder_specs):
            raise _Unsupported("Continuation requires a compatible recorder history")
        prefix = []
        for spec in self._recorder_specs:
            rid = spec.recorder_index
            count = int(state.recorded_counts[rid])
            indices = np.asarray(state.recorded_steps[rid])[:count]
            times = np.asarray(state.recorded_times[rid])[:count]
            interval = int(spec.record_interval)
            if count != step // interval or not np.array_equal(indices, np.arange(1, count + 1) * interval):
                raise _Unsupported("Continuation requires a complete recorder prefix")
            for index in spec.field_buffer_indices:
                dst = self.initial.recorded_fields[index]
                src = np.asarray(state.recorded_fields[index])
                if src.dtype != dst.dtype or src.shape[1:] != dst.shape[1:] or src.shape[0] < count:
                    raise _Unsupported("Continuation requires matching recorder frame supports")
                np.copyto(dst[:count], src[:count])
            prefix.append(times.copy())
        self._recording_prefix = tuple(prefix)

    def _reset_recording_destination(self):
        if not getattr(self, "_shared_recordings", False):
            return
        histories = tuple(np.empty_like(value) for value in self.initial.recorded_fields)
        if not self.plan.direct_volume_recording:
            self.native.rebind_recordings(tuple(
                histories[i].reshape(histories[i].shape[0], prod(histories[i].shape[1:]))
                for spec in self._recorder_specs for i in spec.field_buffer_indices
            ))
        self.initial = self.initial._replace(recorded_fields=histories)
        self._shared_recordings = False

    def _recording_result_options(self, *, checkpoint=False):
        if checkpoint:
            return {}
        self._shared_recordings = bool(getattr(self, "_recorder_specs", ())) and hasattr(self.native, "rebind_recordings")
        return {"owned_recordings": True} if self._shared_recordings else {}

    def _snapshot(self, clocks, *, template=None, fields=False, device_checkpoint=False):
        """Detach monitored values, and physical state only for public checkpoints."""
        layout = self.packet._layout
        names = tuple(layout.outputs) if fields else _DFT
        detached = None
        if device_checkpoint:
            available = self.plan.memory_budget_bytes - self.plan.reserve_bytes - self.plan.payload_bytes
            detached = self.native.download_device_state(max(0, available))
        if detached is None:
            detached = []
            for name in names:
                buffer = self.packet._buffer(name)
                if fields:
                    # Align the CPU snapshot so JAX can share the backing storage.
                    # The NumPy owner is local and no writable alias escapes.
                    storage = np.empty(buffer.nbytes + 64, np.uint8)
                    start = -storage.ctypes.data % 64
                    value = storage[start:start + buffer.nbytes].view(buffer.dtype).reshape(buffer.shape)
                else:
                    value = np.empty(buffer.shape, buffer.dtype)
                self.native.download_into(layout.outputs[name], value)
                detached.append(value)
        values: dict[str, Any] = (
            layout.unpack_state(tuple(detached)) if fields else dict(zip(_DFT, detached, strict=True))
        )
        if getattr(self, "_recorder_specs", ()):
            values.update(_recording_state(
                self._recorder_specs, self.initial.recorded_fields, clocks, self.program.config.dt,
                self._recording_prefix, checkpoint_steps=self.initial.recorded_steps if fields else (),
            ))
        return (self.initial if template is None else template)._replace(
            **values,
            t=np.asarray(clocks["time"], np.float32),
            current_step=np.asarray(clocks["current_step"], np.int32),
        )

    def _restore_checkpoint(self, simulation, state, contract):
        import jax

        from beamz.simulation.execute import runtime_inputs

        step = contract.initial_step
        time_value = np.float32(state.t)
        t0 = np.float32(simulation.time[0])
        grid_time = t0 + np.float32(simulation.dt) * np.float32(step)
        tolerance = np.finfo(np.float32).eps * max(abs(grid_time), np.finfo(np.float32).tiny)
        if not np.isfinite(time_value):
            raise _Unsupported("Native continuation requires a finite state time")
        self._on_grid = bool(abs(time_value - grid_time) <= tolerance)
        observation_origin, observation_step = (t0, step) if self._on_grid else (time_value, 0)
        # Reuse compatibility semantics for changed boundaries or monitor plans.
        with jax.default_device(jax.devices("cpu")[0]):
            restored = runtime_inputs(self.program, state, monitor_steps=simulation.num_steps - step)
        for name, b in self.packet._state_inputs().items():
            a = getattr(restored, name)
            xa, xb = (a, b) if isinstance(a, tuple) else ((a,), (b,))
            if len(xa) != len(xb) or any(
                tuple(x.shape) != tuple(y.shape) or np.dtype(x.dtype) != np.dtype(y.dtype)
                for x, y in zip(xa, xb, strict=True)
            ):
                raise _Unsupported(f"Explicit state {name} dtype or shape requires the CUDA interoperability binding")
        leaves = (*_graph_leaves(restored), *(getattr(restored, name) for name in _DFT))
        self._restore_recordings(restored)
        self.native.restore_state(tuple(np.ascontiguousarray(value) for value in leaves),
                                  float(observation_origin), step, observation_step)
        self._completed = step
        return restored

    def _field_diagnostics(self):
        return _summarize_diagnostics(self.native.field_diagnostics(), self._domain_measure)

    def _configure_monitor_checks(self, names):
        if not hasattr(self.native, "_configure_monitor_diagnostics"):
            return -1
        ranges = []
        for spec in self.program.monitors:
            if spec.name not in names:
                continue
            width = spec.freq_count * spec.dft_point_count
            slots = (
                range(len(spec.dft_packed_components)) if spec.dft_packed_components is not None
                else np.flatnonzero(np.asarray(spec.dft_component_mask) > 0)
            )
            ranges.extend(
                (spec.dft_value_offset + slot * width, spec.freq_count, spec.dft_point_count)
                for slot in slots
            )
        outputs = self.packet._layout.outputs
        remaining = self.plan.memory_budget_bytes - self.plan.reserve_bytes - self.plan.payload_bytes
        return self.native._configure_monitor_diagnostics(
            outputs["dft_vec_re"], outputs["dft_vec_im"], sorted(ranges),
            min(256 << 20, max(0, remaining)),
        )

    def _monitor_check(self):
        return self.native._monitor_diagnostics()

    def _clocks(self):
        clocks = self.native.clocks()
        if int(clocks["current_step"]) != self._completed:
            raise RuntimeError("CUDA execution did not complete the requested physical horizon")
        return clocks

    def _clock_state(self):
        clocks = self._clocks()
        return self.initial._replace(
            current_step=np.asarray(clocks["current_step"], np.int32),
            t=np.asarray(clocks["time"], np.float32),
        )

    def _final_observations(self):
        return self._snapshot(self._clocks())

    def _observation_report(self):
        layout = self.packet._layout
        gathers = self.packet.arguments[layout.monitor:layout.monitor + 2]
        return {
            "temporal_blocks": self._temporal_blocks,
            "ordinary_tail_steps": self._ordinary_tail_steps,
            "dft_storage": "compact" if self._compact_monitors else "dense",
            "dft_accumulator_bytes": sum(self.packet._buffer(name).nbytes for name in _DFT),
            "dft_gather_bytes": sum(value.nbytes for value in gathers),
            "dft_gather_layout": "ragged" if len(gathers[0].shape) == 2 else "rectangular",
            "source_waveform_bytes": sum(
                self.packet.arguments[i].nbytes for i in range(layout.source + 1, layout.monitor, 3)
            ),
        }

    def _run(self, simulation, *, segment=None, state=None, state_only=False, termination=None, **options):
        self._reset_recording_destination()
        self._temporal_blocks = self._ordinary_tail_steps = 0
        if state is None:
            self.native.reset()
            self._completed = 0
            self._on_grid = True
            self._checkpoint_refs = ()
            self._restore_recordings(None)
            template, resident = self.initial, False
        else:
            template, resident = self._resume(simulation, state, segment)

        def report():
            plan = self.plan._report()
            plan.update(self._observation_report())
            if segment is not None:
                plan["reused_resident_checkpoint"] = resident
            if termination is not None:
                plan.update(monitor_convergence="device" if self._monitor_check_bytes >= 0 else "host",
                            monitor_convergence_gpu_bytes=max(0, self._monitor_check_bytes))
            return plan

        alignment = self.plan.depth * self.plan.macro_slab_count if self.plan.schedule == "temporal" else 1
        try:
            return _run_native(
                self, simulation, alignment=alignment, report=report,
                collect=(lambda: self._checkpoint(template, state_only)) if segment is not None else None,
                segment=segment, state_only=state_only, termination=termination, **options,
            )
        finally:
            if termination is not None and hasattr(self.native, "_clear_monitor_diagnostics"):
                self.native._clear_monitor_diagnostics()

    def _resume(self, simulation, state, contract):
        import jax

        leaves, tree = jax.tree_util.tree_flatten(state)
        # Only snapshots created by this owner can match by object identity.
        # Reusing a prior branch or a modified leaf restores it into our bank.
        resident = (
            bool(self._checkpoint_refs) and self._on_grid and contract.initial_step == self._completed
            and tree == self._checkpoint_tree and len(leaves) == len(self._checkpoint_refs)
            and all(ref() is value and not value.is_deleted()
                    for ref, value in zip(self._checkpoint_refs, leaves, strict=True))
        )
        self._checkpoint_refs = ()
        if resident:
            return state, True
        return self._restore_checkpoint(simulation, state, contract), False

    def _checkpoint(self, template, state_only):
        import jax

        clocks = self._clocks()
        device_checkpoint = False
        if state_only and not self._recorder_specs and hasattr(self.native, "download_device_state"):
            # CUDA can run independently while JAX is configured CPU-only.
            with suppress(RuntimeError):
                device_checkpoint = bool(jax.devices("gpu"))
        snapshot = self._snapshot(clocks, template=template, fields=True, device_checkpoint=device_checkpoint)
        # Keep existing CUDA-backed leaves and create uncommitted CPU leaves
        # for detached host data and scalar clocks. JAX can place those scalars
        # with device fields when an application consumes the combined state.
        with jax.default_device(jax.devices("cpu")[0]):
            snapshot = jax.tree_util.tree_map(
                lambda v: v if isinstance(v, jax.Array) else jax.device_put(v, may_alias=True),
                snapshot,
            )
        leaves, self._checkpoint_tree = jax.tree_util.tree_flatten(snapshot)
        self._checkpoint_refs = tuple(weakref.ref(value) for value in leaves)
        return snapshot

    def _close(self) -> None:
        with self.lock: self.native.close()


@contextmanager
def _device_ownership(uuids):
    """Acquire device locks in a stable order, outside the session registry lock."""
    with _LOCK:
        locks = tuple(_DEVICE_LOCKS.setdefault(uuid, threading.RLock()) for uuid in uuids)
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(lock)
        yield stack


def _reserve(stack, simulation, session):
    """Pin the owner before releasing the registry, unlocking before failure cleanup."""
    def discard_failed(exc_type, _error, _traceback):
        if exc_type is not None:
            with _LOCK:
                if _SESSIONS.get(simulation) is session:
                    _clear(simulation)

    stack.push(discard_failed)
    stack.enter_context(session.lock)


def _retire_overlapping(simulation, uuids):
    """Retire other resident owners before admitting work on their devices."""
    for owner, session in tuple(_SESSIONS.items()):
        if owner is not simulation and not uuids.isdisjoint(session.device_uuids):
            _clear(owner)


def _clear(simulation: Any = "") -> None:
    with _LOCK:
        if simulation != "":
            session = _SESSIONS.pop(simulation, None)
            if session is not None: session._close()
        else:
            for session in tuple(_SESSIONS.values()): session._close()
            _SESSIONS.clear()


def _dispatch(simulation: Any = "", *, backend="auto", schedule="auto", sharding=None,
              termination=None, wall_start=None, segment: _StateContract | None = None,
              state=None, state_only=False, progress=False, store_full_materials=False,
              performance=True, progress_callback=None) -> tuple[Any, _Plan | None]:
    from beamz.simulation.model import AutoTermination
    from beamz.simulation.sharding import normalize_sharding_config

    if termination is not None and not isinstance(termination, AutoTermination):
        raise TypeError("termination must be an AutoTermination instance or None.")
    config = normalize_sharding_config(sharding) if sharding is not None else None
    if backend == "jax" or (backend == "auto" and os.getenv("JAX_PLATFORMS") == "cpu"):
        return None, _Plan(binding="jax", reason="explicit CPU/JAX policy")
    if not simulation.is_3d:
        return None, _Plan(binding="ffi", reason="reduced-dimensional physics uses the CUDA interoperability binding")
    if config and config.enabled and config.backend not in (None, "gpu", "cuda"):
        return None, _Plan(binding="ffi", reason="non-CUDA sharding requested")
    try:
        module = backends._load_extension()
    except (ImportError, OSError):
        return None, _Plan(binding="ffi", reason="installed component has no coherent native runtime")
    if not getattr(module, "coherent_backend_version", 0):
        return None, _Plan(binding="ffi", reason="legacy component: preserve its registered CUDA interface")
    try:
        backends._require_cuda_abi(module)
    except backends.CudaBackendUnavailable as error:
        if backend == "auto":
            return None, _Plan(binding="jax", reason=str(error))
        raise
    cuda = backends._CudaOptions.from_env()
    if cuda.requires_ffi:
        return None, _Plan(binding="ffi", reason="explicit legacy CUDA options")
    requested = {"streamed": "ordinary", "mstep": "temporal", "auto": "auto"}[schedule]
    options: dict[str, Any] = dict(progress=progress, store_full_materials=store_full_materials, performance=performance,
                   progress_callback=progress_callback, wall_start=wall_start if wall_start is not None else time.perf_counter())
    if config and config.enabled:
        from beamz.simulation.cuda.runtime.native_sharding import _try_sharded_run

        result, interop = _try_sharded_run(simulation, config, module, cuda, requested=requested, automatic=backend == "auto",
            segment=segment, state=state, termination=termination, **options)
        if result is not None:
            return result, None
        if interop:
            return None, _Plan(binding="ffi", reason="sharded execution uses the CUDA interoperability binding")
    if segment is not None:
        if not hasattr(module.NativeSession, "restore_state"):
            return None, _Plan(binding="ffi", reason="installed component lacks native continuation")
        if state is not None and (state.polarization or any(
            value.dtype != np.dtype("float32")
            or len(getattr(getattr(value, "sharding", None), "device_set", ())) > 1
            for value in _fields(state)
        )):
            return None, _Plan(binding="ffi", reason="continuation requires unsharded FP32 Yee state")
    try:
        uuid = str(module.device_info()["uuid"])
    except RuntimeError as error:
        if backend == "auto": return None, _Plan(binding="jax", reason="native CUDA device unavailable")
        raise backends.CudaBackendUnavailable(str(error)) from error
    with _device_ownership((uuid,)) as ownership:
        with _LOCK:
            session = cast("_Session | None", _SESSIONS.get(simulation))
            if requested == "auto" and segment is not None and segment.steps < 16 and (
                session is None or session.key != (requested, cuda, uuid) or session._compact_monitors
            ):
                requested = "ordinary"
            if session is not None and (
                session.key != (requested, cuda, uuid)
                or (termination is not None and not session.has_diagnostics)
                or (segment is not None and session._compact_monitors)
            ):
                _clear(simulation)
                session = None
            if session is None:
                _retire_overlapping(simulation, {uuid})
                try:
                    session = _Session(simulation, module, requested=requested, cuda=cuda,
                        diagnostics=termination is not None, compact_monitors=segment is None)
                except _Unsupported as error:
                    if requested == "temporal" and segment is None:
                        raise backends.CudaBackendUnavailable(str(error)) from error
                    return None, _Plan(binding="ffi", reason=str(error))
                _SESSIONS[simulation] = session
            _reserve(ownership, simulation, session)
        try:
            return session._run(simulation, segment=segment, state=state, state_only=state_only,
                                termination=termination, **options), session.plan
        except _Unsupported as error:
            if segment is None:
                raise
            return None, _Plan(binding="ffi", reason=str(error))
