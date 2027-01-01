"""One CUDA controller, with a frozen plan and owned native state per simulation."""
from __future__ import annotations

import os
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from beamz.devices.monitors.compiler import pack_monitor_layout
from beamz.simulation import _cuda_abi as abi
from beamz.simulation import backend as backends

from ._capabilities import _effect_restriction, _Unsupported
from ._contracts import (
    _DFT,
    _FIELDS,
    _fields,
    _graph_leaves,
    _StateContract,
)
from ._plan import _choose, _effective_budget, _layered_candidate, _Plan
from ._prepare import (
    _CHUNK_STEPS,
    _affine_gathers,
    _affine_window_bytes,
    _capture,
    _compile,
    _dft_compensation_bytes,
    _diagnostic_inputs,
    _history_view,
    _initial_state,
    _recorder_channels,
    _share_monitor_samples,
    _spectral,
)

if TYPE_CHECKING:
    from beamz.simulation.cuda.runtime.native_sharding import _ShardStepper

_SESSIONS: weakref.WeakKeyDictionary[Any, _Session | _ShardStepper] = weakref.WeakKeyDictionary()
_LOCK = threading.RLock()
_DEVICE_LOCKS: dict[str, Any] = {}


def _clock_updates(clocks):
    return dict(t=np.asarray(clocks["time"], np.float32), current_step=np.asarray(clocks["current_step"], np.int32))


def _continuation(simulation, program, state, step, *, sharded=False):
    """Restore compatible buffers and rebase off-grid observation clocks."""
    import jax

    from beamz.simulation.execute import runtime_inputs

    time_value = np.float32(state.t)
    if not np.isfinite(time_value):
        kind = "Native sharded" if sharded else "Native"
        raise _Unsupported(f"{kind} continuation requires a finite state time")
    origin = np.float32(simulation.time[0])
    dt = np.float32(program.config.dt if sharded else simulation.dt)
    grid_time = origin + dt * np.float32(step)
    precision = np.finfo(np.float32)
    tolerance = np.spacing(abs(time_value)) if sharded else precision.eps * max(abs(grid_time), precision.tiny)
    on_grid = bool(abs(time_value - grid_time) <= tolerance)
    with jax.default_device(jax.devices("cpu")[0]):
        restored = runtime_inputs(program, state, monitor_steps=simulation.num_steps - step)
    return restored, float(origin if on_grid else time_value), on_grid


def _summarize_diagnostics(diagnostics, domain_measure):
    from beamz.const import EPS_0, MU_0

    energy = np.float32(0)
    for index in (3, 4, 5, 0, 1, 2):
        constant = EPS_0 if index >= 3 else MU_0
        energy = np.float32(energy + np.float32(0.5 * constant) * np.float32(diagnostics["sums"][index]))
    for cross in diagnostics["sums"][6:]:
        energy = np.float32(energy + np.float32(EPS_0) * np.float32(cross))
    return float(energy) * domain_measure, float(np.max(diagnostics["max_fields"])), bool(np.all(diagnostics["finite"]))


def _recording_prefix(specs, histories, state, *, validate: bool = True) -> tuple:
    """Copy only completed frames and preserve their original physical times."""
    if state is None or not specs:
        return ()
    if validate and len(state.recorded_counts) != len(specs):
        raise _Unsupported("Continuation requires a compatible recorder history")
    step = int(state.current_step)
    prefix = []
    for spec in specs:
        rid, interval = spec.recorder_index, int(spec.record_interval)
        count = step // interval
        if validate:
            steps = state.recorded_steps[rid][:count]
            if count != int(state.recorded_counts[rid]) or not np.array_equal(steps, np.arange(1, count + 1) * interval):
                raise _Unsupported("Continuation requires a complete recorder prefix")
        for index in spec.field_buffer_indices:
            dst, src = histories[index], state.recorded_fields[index]
            if validate and (src.dtype != dst.dtype or src.shape[1:] != dst.shape[1:] or src.shape[0] < count):
                raise _Unsupported("Continuation requires matching recorder frame supports")
            dst[:count] = src[:count]
        prefix.append(np.array(state.recorded_times[rid][:count], copy=True))
    return tuple(prefix)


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

    if termination is not None:
        result = execute.run_until_terminated(
            simulation, termination, backend="cuda", sharding=None, _native=stepper,
            progress=progress, progress_callback=progress_callback, _wall_start=wall_start,
            store_full_materials=store_full_materials, performance=performance,
        )
    else:
        steps = simulation.num_steps if segment is None else segment.steps
        lengths = execute._chunk_lengths(steps, progress, progress_callback, alignment=alignment)
        result = execute._run_schedule(
            simulation, stepper, lengths, contract=segment, checkpoint=segment is not None,
            collect=collect, state_only=state_only, progress=progress, performance=performance,
            progress_callback=progress_callback, wall_start=wall_start, store_full_materials=store_full_materials,
        )
        if state_only:
            return result
    plan = report()
    plan.update(initial_step=0 if segment is None else segment.initial_step, final_step=stepper._completed,
                state_ownership=segment.ownership if segment is not None else "private")
    results = result.results if isinstance(result, SimulationRun) else result
    object.__setattr__(results, "_cuda_plan", MappingProxyType(plan))
    return result


def _device_uuid(module):
    # Querying free memory would synchronously create the CUDA context.
    device = module.device_identity() if hasattr(module, "device_identity") else module.device_info()
    backends._require_native_device(module, device)
    return str(device["uuid"])


def _preparation_budget(module, budget):
    """Overlap context creation with CPU work, then check memory before upload."""
    if not hasattr(module, "begin_device_setup"):
        return _effective_budget(module.device_info(), budget)
    ready = module.begin_device_setup()

    def available():
        try:
            return _effective_budget(ready(), budget)
        except RuntimeError as error:
            raise backends.CudaBackendUnavailable(str(error)) from error

    return available


class _Session:
    _shared_recordings = False
    _recorder_specs: tuple = ()
    _chunk_steps = _CHUNK_STEPS

    def __init__(self, simulation: Any = "", module: Any = "", *, requested: str = "auto", cuda: backends._CudaOptions | None = None, diagnostics: bool = False, compact_monitors: bool = False) -> None:
        import jax

        from beamz.simulation import execute

        cuda = cuda or backends._CudaOptions.from_env()
        self.lock = threading.RLock()
        self.has_diagnostics = diagnostics
        self._checkpoint_refs = ()
        self._checkpoint_tree = None
        self._completed = 0
        self._temporal_blocks = self._ordinary_tail_steps = 0
        self._rolling_source_support = False
        self._mirror_y = False
        self._skip_empty = False
        self._monitor_cone = False
        self._observations_only = False
        self._on_grid = True
        self._compact_monitors = False
        self._monitor_check_bytes = -1
        if diagnostics and not hasattr(module.NativeSession, "configure_diagnostics"):
            raise _Unsupported("Installed CUDA component lacks native termination diagnostics; rebuild it")
        with jax.default_device(jax.devices("cpu")[0]):
            self.device_uuid = _device_uuid(module)
            self.device_uuids = (self.device_uuid,)
            self.key = (requested, cuda, self.device_uuid)
            prepared_steps = min(execute._chunk_lengths(simulation.num_steps)[0], _CHUNK_STEPS)
            if cuda.budget and not getattr(module,"compiled_coefficient_staging_bytes",0):
                raise _Unsupported("Installed component lacks bounded native coefficient preparation")
            self.program = _compile(
                simulation, module, steps=prepared_steps, cuda=cuda,
                memory_budget=_preparation_budget(module, cuda.budget),
            )
            if compact_monitors and getattr(module, "compiled_compact_dft_components", False):
                self.program = self._pack_monitor_components(self.program)
                self._compact_monitors = any(m.dft_packed_components is not None for m in self.program.monitors)
            acquisition = self.program
            if self._compact_monitors:
                self.program, acquisition = _share_monitor_samples(self.program, simulation.monitors)
            self.initial = _initial_state(simulation, self.program)
            depth = 4 if getattr(module, "compiled_temporal_tensor", False) and self.program.coefficients.e_inverse_offdiagonal.size else 16
            force_chunk = requested == "temporal" and getattr(module, "compiled_temporal_recorders", False)
            self.packet, effects, effects_bytes, self._chunk_steps = _capture(
                module, acquisition, self.initial, prepared_steps,
                minimum_recorder_chunk=depth if force_chunk else 1,
            )
            tensor, scatters, recorders = effects
            self._recorder_specs = tuple(m for m in self.program.monitors if m.recorder_index >= 0)
            self._recording_prefix = ()
            device = module.device_info()
            temporal_reason = _effect_restriction(module, self.packet, effects, self._chunk_steps, depth)
            if diagnostics and tensor and not getattr(module, "compiled_tensor_diagnostics", False):
                raise _Unsupported("Installed CUDA component lacks native tensor energy diagnostics")
            diagnostic_inputs = _diagnostic_inputs(self.program) if diagnostics else None
            diagnostic_bytes = diagnostic_inputs[3] if diagnostic_inputs is not None else 0
            arguments = self.packet.arguments
            native_attributes = dict(self.packet.attributes)
            options = dict(
                steps=simulation.num_steps, budget=cuda.budget, temporal_reason=temporal_reason,
                memory_policy=cuda.memory_policy, extra_payload_bytes=diagnostic_bytes + effects_bytes,
                packed=cuda.packed,
                recorder_staging_bytes=effects_bytes if recorders and not (tensor or scatters) else 0,
                scatters=scatters, recorders=recorders, tensor=bool(tensor), attributes=native_attributes,
            )
            self._affine = None
            if (self._compact_monitors and requested != "temporal" and native_attributes.get("metric_kind") == 2
                    and getattr(module, "compiled_affine_dft", False)):
                slot = self.packet._layout.monitor
                self._affine = _affine_gathers(*arguments[slot:slot + 5])

            # Temporal planning needs every neighbor. A compact ordinary solve
            # can still fit when the original gather table exceeds the budget.
            plan = None
            if self._affine and requested == "auto":
                with suppress(MemoryError):
                    plan = _choose(arguments, module, device, requested=requested, **options)
            if plan and plan.schedule == "temporal":
                self._affine = None
                self.plan = plan
            else:
                if self._affine:
                    arguments = arguments[:slot] + self._affine + arguments[slot + 2:]
                    native_attributes["affine_dft"] = 1
                    requested = "ordinary"
                self.plan = _choose(arguments, module, device, requested=requested, **options)
            self._dft_window_bytes = 0
            if self._affine:
                self._dft_window_bytes = _affine_window_bytes(
                    module,
                    acquisition,
                    self.plan,
                    min(self._chunk_steps, simulation.num_steps),
                )
                if self._dft_window_bytes:
                    native_attributes["affine_dft_window_bytes"] = (
                        self._dft_window_bytes
                    )
                    self.plan = replace(
                        self.plan,
                        payload_bytes=self.plan.payload_bytes + self._dft_window_bytes,
                    )
            # Only run() permits private monitor storage. Public advance()
            # states must carry every bit needed for arbitrary checkpoint splits.
            correction = _dft_compensation_bytes(
                module, acquisition, self.plan, simulation.num_steps,
                self.packet._buffer("dft_vec_re").nbytes,
            )
            self._dft_compensation_bytes = correction if compact_monitors else 0
            self._deferred_compensation = bool(correction and not compact_monitors)
            if self._dft_compensation_bytes:
                native_attributes["dft_compensation_bytes"] = correction
                self.plan = replace(self.plan, payload_bytes=self.plan.payload_bytes + correction)
            if self.plan.ordinary_general and not getattr(module,"compiled_general_ordinary",False):
                raise _Unsupported("Installed component lacks general native ordinary execution: " + self.plan.reason)
            if self.plan.payload_bytes + self.plan.reserve_bytes > int(device["free_memory_bytes"]):
                raise MemoryError("The frozen CUDA plan does not fit currently free GPU memory")
            self.initial = self.initial._replace(**self.packet._state_inputs())
            temporal = self.plan.schedule == "temporal"
            if temporal and getattr(module, "compiled_rolling_tiles", False):
                native_attributes.update(moving_macros=self.plan.macro_slab_count, rolling_band=self.plan.rolling_band)
            layered = (not temporal or bool(self.plan.rolling_band and self.plan.layered_savings_bytes)) and _layered_candidate(
                self.packet.arguments, module, self.packet._layout, native_attributes, bool(tensor)
            )
            if layered:
                native_attributes["layered_material"] = 1
            if self.plan.packed_temporal:
                native_attributes["packed_temporal"] = 1
                native_attributes["packed_sparse"] = int(cuda.skip_empty)
                native_attributes["packed_mirror"] = int(cuda.mirror)
                # Only a plain run discards its terminal fields. Diagnostics
                # and advance() require the entire grid, even on a cache hit.
                self._observations_only = (
                    compact_monitors and not diagnostics and cuda.skip_empty
                    and cuda.monitor_cone and bool(self.program.monitors)
                )
                if self._observations_only:
                    native_attributes["packed_monitor_steps"] = simulation.num_steps
            self.native = module.NativeSession(arguments, native_attributes, preserve_inputs=False,
                kind="mstep" if temporal else "generated", initialize_scratch=False)
            try:
                if layered:
                    savings = int(self.native.metadata()["layered_savings_bytes"])
                    if self.plan.layered_savings_bytes and savings != self.plan.layered_savings_bytes:
                        raise RuntimeError("Layered CUDA allocation differs from its admitted size")
                    dense = self.plan.payload_bytes + self.plan.layered_savings_bytes
                    self.plan = replace(self.plan, payload_bytes=dense - savings, layered_savings_bytes=savings)
                if any(effects) and not self.plan.direct_volume_recording:
                    tensor_inputs = tuple(
                        module.ZeroBuffer(a.shape, "float32") if i >= 5
                        else np.ascontiguousarray(a) if a.ndim else np.asarray(a)
                        for i, a in enumerate(tensor)
                    )
                    acquisition = {"at_boundaries": True} if self.plan.boundary_gather_bytes else {}
                    allocated = self.native.configure_effects(tensor_inputs, scatters, recorders, self._chunk_steps, **acquisition)
                    if allocated != (self.plan.boundary_gather_bytes or effects_bytes):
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
        components = {
            m.monitor_index: tuple(int(c) for c in np.flatnonzero(np.asarray(m.dft_component_mask) > 0))
            for m in _spectral(program)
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
                    self._rolling_source_support |= bool(report.get("rolling_source_support"))
                    self._mirror_y = bool(report.get("mirror_y", False))
                    self._skip_empty = bool(report.get("skip_empty", False))
                    self._monitor_cone = bool(report.get("monitor_cone", False))
                step += length
                if interval and step % interval == 0:
                    self._download_volume_frames(step)
        else:
            complete, tail = divmod(steps, self._chunk_steps)
            self.native.run_schedule([self._chunk_steps] * complete + ([tail] if tail else []))
        elapsed = time.perf_counter() - start
        self._completed += steps
        return self._final_observations() if snapshot else None, elapsed

    def _download_volume_frames(self, step):
        for name, interval, sign, index, _, _ in _recorder_channels(self._recorder_specs):
            count, remainder = divmod(step, interval)
            if remainder:
                continue
            frame = self.initial.recorded_fields[index][count - 1].reshape(self.packet._buffer(name).shape)
            self.native.download_into(_FIELDS.index(name), frame)
            if sign < 0:
                np.negative(frame, out=frame)

    def _reset_recording_destination(self):
        if not self._shared_recordings:
            return
        histories = tuple(np.empty_like(value) for value in self.initial.recorded_fields)
        if not self.plan.direct_volume_recording:
            self.native.rebind_recordings(tuple(
                _history_view(histories[index]) for spec in self._recorder_specs for index in spec.field_buffer_indices
            ))
        self.initial = self.initial._replace(recorded_fields=histories)
        self._shared_recordings = False

    def _recording_result_options(self, *, checkpoint=False):
        if checkpoint:
            return {}
        self._shared_recordings = bool(self._recorder_specs) and hasattr(self.native, "rebind_recordings")
        return {"owned_recordings": True} if self._shared_recordings else {}

    def _snapshot(self, clocks, *, template=None, fields=False, device_checkpoint=False):
        """Detach monitored values, and physical state only for public checkpoints."""
        layout = self.packet._layout
        names = tuple(layout.outputs) if fields else _DFT
        detached = self.native.download_device_state(self.plan._available) if device_checkpoint else None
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
        if self._recorder_specs:
            values.update(_recording_state(
                self._recorder_specs, self.initial.recorded_fields, clocks, self.program.config.dt,
                self._recording_prefix, checkpoint_steps=self.initial.recorded_steps if fields else (),
            ))
        return (self.initial if template is None else template)._replace(**values, **_clock_updates(clocks))

    def _restore_checkpoint(self, simulation, state, contract):
        step = contract.initial_step
        restored, origin, self._on_grid = _continuation(simulation, self.program, state, step)

        def signature(values):
            buffers = values if isinstance(values, tuple) else (values,)
            return tuple((tuple(buffer.shape), np.dtype(buffer.dtype)) for buffer in buffers)

        for name, expected in self.packet._state_inputs().items():
            if signature(getattr(restored, name)) != signature(expected):
                raise _Unsupported(f"Explicit state {name} dtype or shape requires the CUDA interoperability binding")
        leaves = (*_graph_leaves(restored), *(getattr(restored, name) for name in _DFT))
        self._recording_prefix = _recording_prefix(
            self._recorder_specs, self.initial.recorded_fields, restored
        )
        self.native.restore_state(tuple(np.ascontiguousarray(value) for value in leaves),
                                  origin, step, step if self._on_grid else 0)
        self._completed = step
        return restored

    def _field_diagnostics(self):
        return _summarize_diagnostics(self.native.field_diagnostics(), self._domain_measure)

    def _configure_monitor_checks(self, names):
        if not hasattr(self.native, "_configure_monitor_diagnostics"):
            return -1
        # A shared component contributes the same residual to the maximum
        # once or several times. A subset reader must not select extra fields.
        ranges = set()
        for spec in self.program.monitors:
            if spec.name not in names:
                continue
            width = spec.freq_count * spec.dft_point_count
            components = spec.dft_packed_components or range(6)
            mask = np.asarray(spec.dft_component_mask)
            ranges.update(
                (
                    spec.dft_value_offset + slot * width,
                    spec.freq_count,
                    spec.dft_point_count,
                )
                for slot, component in enumerate(components)
                if mask[component] > 0
            )
        outputs = self.packet._layout.outputs
        return self.native._configure_monitor_diagnostics(
            outputs["dft_vec_re"],
            outputs["dft_vec_im"],
            sorted(ranges),
            min(256 << 20, self.plan._available),
        )

    def _monitor_check(self):
        return self.native._monitor_diagnostics()

    def _clocks(self):
        clocks = self.native.clocks()
        if int(clocks["current_step"]) != self._completed:
            raise RuntimeError("CUDA execution did not complete the requested physical horizon")
        return clocks

    def _clock_state(self):
        return self.initial._replace(**_clock_updates(self._clocks()))

    def _final_observations(self):
        return self._snapshot(self._clocks())

    def _observation_report(self):
        layout = self.packet._layout
        gathers = self._affine or self.packet.arguments[layout.monitor:layout.monitor + 2]
        gather_layout = "ragged" if len(gathers[0].shape) == 2 else "rectangular"
        waves = (self.packet.arguments[i] for i in layout.source_slots(abi.SOURCE_GROUP_WAVEFORMS_INPUT))
        return {
            "temporal_blocks": self._temporal_blocks,
            "rolling_source_support": self._rolling_source_support,
            "ordinary_tail_steps": self._ordinary_tail_steps,
            "mirror_y": self._mirror_y,
            "skip_empty": self._skip_empty,
            "monitor_cone": self._monitor_cone,
            "dft_storage": "compact" if self._compact_monitors else "dense",
            "dft_accumulator_bytes": sum(self.packet._buffer(name).nbytes for name in _DFT),
            "dft_window_bytes": self._dft_window_bytes,
            "dft_compensation_bytes": self._dft_compensation_bytes,
            "dft_gather_bytes": sum(value.nbytes for value in gathers),
            "dft_gather_layout": "affine" if self._affine else gather_layout,
            "source_waveform_bytes": sum({id(wave): wave.nbytes for wave in waves}.values()),
        }

    def _run(self, simulation, *, segment=None, state=None, state_only=False, termination=None, **options):
        self._reset_recording_destination()
        self._temporal_blocks = self._ordinary_tail_steps = 0
        self._rolling_source_support = False
        if state is None:
            self.native.reset()
            self._completed = 0
            self._on_grid = True
            self._checkpoint_refs = ()
            self._recording_prefix = ()
            template, resident = self.initial, False
        else:
            template, resident = self._resume(simulation, state, segment)

        def report():
            plan = {**self.plan._report(), **self._observation_report()}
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


def _reserve(stack, simulation, uuids, reuse, prepare):
    """Pin a compatible owner under the registry lock; unlock before failure cleanup."""
    def discard_failed(exc_type, _error, _traceback):
        if exc_type is not None:
            with _LOCK:
                if _SESSIONS.get(simulation) is session:
                    _clear(simulation)

    with _LOCK:
        session = _SESSIONS.get(simulation)
        if session is not None and reuse(session):
            reused = True
        else:
            reused = False
            if session is not None:
                _clear(simulation)
            for owner, resident in tuple(_SESSIONS.items()):
                if not uuids.isdisjoint(resident.device_uuids):
                    _clear(owner)
            session = prepare(session)
            _SESSIONS[simulation] = session
        stack.push(discard_failed)
        stack.enter_context(session.lock)
        return session, reused


def _clear(simulation: Any = "") -> None:
    with _LOCK:
        if simulation != "":
            session = _SESSIONS.pop(simulation, None)
            if session is not None: session._close()
        else:
            for session in tuple(_SESSIONS.values()): session._close()
            _SESSIONS.clear()


def _native_admission(simulation, backend, config):
    if backend == "jax" or (backend == "auto" and os.getenv("JAX_PLATFORMS") == "cpu"):
        return _Plan(binding="jax", reason="explicit CPU/JAX policy")
    if not simulation.is_3d:
        return _Plan(binding="ffi", reason="reduced-dimensional physics uses the CUDA interoperability binding")
    if config and config.enabled and config.backend not in (None, "gpu", "cuda"):
        return _Plan(binding="ffi", reason="non-CUDA sharding requested")
    try:
        module = backends._load_extension()
    except (ImportError, OSError):
        return _Plan(binding="ffi", reason="installed component has no coherent native runtime")
    if not getattr(module, "coherent_backend_version", 0):
        return _Plan(binding="ffi", reason="legacy component: preserve its registered CUDA interface")
    try:
        backends._require_cuda_abi(module)
    except backends.CudaBackendUnavailable as error:
        if backend == "auto":
            return _Plan(binding="jax", reason=str(error))
        raise
    try:
        cuda = backends._CudaOptions.from_env()
    except ValueError:
        if backend != "auto":
            raise
        # Defer to compile_program's physics selection. It reads the same
        # options if it selects CUDA, and ignores them for JAX-only media.
        return _Plan(binding="ffi", reason="defer CUDA options until backend selection")
    if cuda.requires_ffi:
        return _Plan(binding="ffi", reason="explicit legacy CUDA options")
    return module, cuda


def _dispatch(simulation: Any = "", *, backend="auto", schedule="auto", sharding=None,
              termination=None, wall_start=None, segment: _StateContract | None = None,
              state=None, state_only=False, progress=False, store_full_materials=False,
              performance=True, progress_callback=None) -> tuple[Any, _Plan | None]:
    from beamz.simulation.model import AutoTermination
    from beamz.simulation.sharding import normalize_sharding_config

    if termination is not None and not isinstance(termination, AutoTermination):
        raise TypeError("termination must be an AutoTermination instance or None.")
    config = normalize_sharding_config(sharding) if sharding is not None else None
    admission = _native_admission(simulation, backend, config)
    if isinstance(admission, _Plan):
        return None, admission
    module, cuda = admission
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
        uuid = _device_uuid(module)
    except backends.CudaBackendUnavailable as error:
        if backend == "auto": return None, _Plan(binding="jax", reason=str(error))
        raise
    except RuntimeError as error:
        if backend == "auto": return None, _Plan(binding="jax", reason="native CUDA device unavailable")
        raise backends.CudaBackendUnavailable(str(error)) from error
    short = requested == "auto" and segment is not None and segment.steps < 16
    diagnostics = termination is not None

    def needs_full_state(owner):
        return segment is not None and (
            owner._compact_monitors or owner._observations_only or owner._dft_compensation_bytes
        )

    def schedule_for(owner):
        if short and (owner is None or owner.key != (requested, cuda, uuid) or needs_full_state(owner)):
            return "ordinary"
        return requested

    def reuse(owner):
        return (
            owner.key == (schedule_for(owner), cuda, uuid)
            and (not diagnostics or owner.has_diagnostics)
            and not needs_full_state(owner)
            and (segment is not None or not getattr(owner, "_deferred_compensation", False))
        )

    def prepare(previous):
        return _Session(simulation, module, requested=schedule_for(previous),
                        cuda=cuda, diagnostics=diagnostics, compact_monitors=segment is None)

    with _device_ownership((uuid,)) as ownership:
        try:
            owner, _ = _reserve(ownership, simulation, {uuid}, reuse, prepare)
            session = cast(_Session, owner)
        except backends.CudaBackendUnavailable as error:
            if backend == "auto":
                return None, _Plan(binding="jax", reason=str(error))
            raise
        except _Unsupported as error:
            if requested == "temporal" and segment is None:
                raise backends.CudaBackendUnavailable(str(error)) from error
            return None, _Plan(binding="ffi", reason=str(error))
        try:
            return session._run(simulation, segment=segment, state=state, state_only=state_only,
                                termination=termination, **options), session.plan
        except _Unsupported as error:
            if segment is None:
                raise
            return None, _Plan(binding="ffi", reason=str(error))
