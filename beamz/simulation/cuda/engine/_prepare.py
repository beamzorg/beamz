"""CPU preparation and typed native-packet boundary for the CUDA backend."""
from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import Any, Callable

import numpy as np

from beamz.devices.monitors.compiler import pack_monitor_layout
from beamz.simulation import _cuda_abi as abi
from beamz.simulation.gpu import recorder_channels as _recorder_channels
from beamz.simulation.gpu import source_indices

from ..storage.material_blocks import (
    _pack_epsilon,
    _with_electric,
    pack_material_blocks,
)
from ._capabilities import _Unsupported, _validate
from ._contracts import _CPML, _DFT, _FIELDS, _METRICS, _YEE, _Packet
from ._plan import _RESERVE_BYTES

_CHUNK_STEPS = 256
_RECORDING_STAGING_BYTES = 64 << 20


def _encode_diagnostic_material(material, shape=None):
    from beamz._region_array import RegionArray, flat_tiles

    if not isinstance(material, RegionArray):
        material = np.asarray(material)
        if material.size == 1 or not any(material.strides):
            return {"values": np.asarray([material.flat[0]], np.float32), "ends": np.empty(0, np.int32)}
    if shape is not None and material.shape != shape:
        material = np.broadcast_to(np.asarray(material), shape)
    if material.size > np.iinfo(np.int32).max:
        raise ValueError("Native energy diagnostics require int32 field indices")
    starts, values = [], []
    cursor = run_count = 0
    last = None
    for region in flat_tiles(material.shape, material.dtype, budget=4 << 20):
        flat = np.asarray(material[region]).reshape(-1)
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        if last is None or last != flat[0]:
            changes = np.r_[0, changes]
        run_count += changes.size
        if run_count * 2 >= material.size:
            starts.clear()
            values.clear()
            return {
                "values": np.asarray(material, dtype=np.float32, order="C").ravel(),
                "ends": np.empty(0, np.int32),
            }
        if changes.size:
            starts.append(changes.astype(np.int32) + cursor)
            values.append(np.asarray(flat[changes], np.float32))
        last = flat[-1]
        cursor += flat.size
    coefficients = np.concatenate(values)
    ends = (
        np.r_[np.concatenate(starts)[1:], np.int32(cursor)]
        if run_count > 1 else np.empty(0, np.int32)
    )
    return {"values": coefficients, "ends": ends}


def _diagnostic_inputs(program, partition=None, *, tensor=False):
    from beamz.simulation.execute import _axis_integration_weights, _integration_widths

    materials, axes = [], []
    def region(shape):
        if partition is None: return (slice(None),)*3
        axis = partition.axis
        span = partition.interval(shape[axis], owned=not tensor)
        return (slice(None),)*axis + (span,) + (slice(None),)*(2-axis)

    def measure(shape, crop, component=None):
        axes = _integration_widths(program.grid.geometry, shape, component)
        widths = [v[sl] for v, sl in zip(axes, crop, strict=True)]
        if tensor and partition is not None:
            axis = partition.axis
            owned = partition.interval(shape[axis], owned=True)
            local = widths[axis].copy()
            local[:owned.start - partition.lo] = 0
            local[owned.stop - partition.lo:] = 0
            widths[axis] = local
        return tuple(widths)

    for name in _FIELDS:
        component = name.capitalize()
        shape = getattr(program.grid, component).shape
        crop = region(shape)
        material = getattr(program.grid, ("eps_" if name[0] == "e" else "mu_") + name)
        if partition is not None and material.size != 1:
            if material.shape != shape:
                material = np.broadcast_to(np.asarray(material), shape)
            material = material[crop]
        materials.append(_encode_diagnostic_material(material, shape if partition is None else None))
        axes.append(measure(shape, crop, component))
    if getattr(program.grid.material_grid, "uses_full_permittivity", False):
        if partition is not None and not tensor:
            raise _Unsupported("Native tensor diagnostics require complete local Yee supports")
        nodes = program.grid.material_grid.yee_tensors["eps_node"]
        crop = region(nodes.shape[1:])
        node_widths = measure(nodes.shape[1:], crop)
        for entry in nodes[3:6]:
            materials.append(_encode_diagnostic_material(np.asarray(entry[crop])))
            axes.append(node_widths)
    if tensor and partition is not None and len(materials) == 9:
        selection = region(program.grid.geometry.shape_zyx)
        interpolation = tuple(
            _axis_integration_weights(
                getattr(program.grid.geometry, "zyx"[2 - component] + "_edges"),
                0.5,
                getattr(program.grid, "E" + "xyz"[component]).shape[2 - component],
            )[selection[2 - component]]
            for component in range(3)
        )
    else:
        interpolation = ()
    domain_measure = float(np.prod(program.grid.geometry.extent))
    # Bound device partials and kernel bookkeeping before selecting a schedule.
    required = sum(a.nbytes for spec in materials for a in spec.values()) + sum(a.nbytes for weights in axes for a in weights) + (1 << 20)
    result = materials, axes, domain_measure, required + sum(a.nbytes for a in interpolation)
    return (*result, interpolation) if tensor and partition is not None else result


def _coefficient_table(simulation, module):
    """Match the resolved setup device's FP32 division on each lossless material table."""
    if getattr(simulation, "setup_device_resolved", None) == "cpu":
        from beamz.simulation.region_materials import lossless_electric_source

        return lossless_electric_source
    return module.electric_coefficient_table


def _compile(simulation: Any = "", module: Any = "", *, steps: int = 0,
             memory_budget: int | Callable[[], int] = -1, cuda=None) -> Any:
    from beamz.simulation.backend import (
        CudaBackendUnavailable,
        _CudaOptions,
        _require_cuda_abi,
    )
    from beamz.simulation.compile import compile_program

    _require_cuda_abi(module)
    metrics = _METRICS if getattr(module, "compiled_rectilinear", False) else ("isotropic_uniform",)
    if not simulation.is_3d or simulation.grid.metric_kind not in metrics:
        raise _Unsupported("A metric-aware module is required for nonuniform 3D grids")
    # The module's native constructor validates CUDA availability and the full
    # packet before execution. This is preparation only, with no FFI execution.
    exact_coefficients = getattr(module, "compiled_electric_coefficient_math", "") == "cuda_fast_divide_f32"
    try:
        program = compile_program(
            simulation,
            num_steps=steps,
            backend="cuda_streamed",
            native_options=cuda or _CudaOptions.from_env(),
            native_preparation=exact_coefficients,
        )
    except CudaBackendUnavailable as error:
        # Capability rejection occurs before native allocation or launch. Let the
        # established frontend preserve auto/JAX and explicit-CUDA error policy.
        raise _Unsupported(str(error)) from error
    _validate(program, native_effects=hasattr(getattr(module, "NativeSession", None), "configure_effects"))
    if callable(memory_budget):
        memory_budget = memory_budget()
    if 0 <= memory_budget <= _RESERVE_BYTES:
        raise MemoryError("CUDA memory budget cannot fit preparation and context reserve")
    if exact_coefficients and not program.coefficients.e_inverse_offdiagonal.size:
        program = _lower_coefficients(program, module, _coefficient_table(simulation, module))
    return program


def _pack_electric(coeffs, state):
    from beamz.simulation.kernels import phase_materials

    material = tuple(map(np.asarray, phase_materials(coeffs, 1)))
    decay, source = material[:3], material[3:]
    if all(value.dtype == np.int32 and value.ndim in (1, 2) for value in source):
        return coeffs
    if not all(value.dtype == np.float32 and np.isfinite(value).all() for value in material):
        raise ValueError("Native CUDA requires finite FP32 electric coefficients")
    if not all(np.all(value == np.float32(1)) for value in decay):
        return coeffs
    shapes = (state.ex.shape, state.ey.shape, state.ez.shape)
    if all(value.ndim == 0 for value in source):
        tables = (np.asarray(source, np.float32),) * 3
        codes = tuple(
            np.full((1, (prod(shape) + 31) // 32), ~index, np.int32)
            for index, shape in enumerate(shapes)
        )
    else:
        dense = tuple(np.broadcast_to(value, shape) for value, shape in zip(source, shapes, strict=True))
        packed = pack_material_blocks(dense, max_bytes=2**63 - 1)
        if packed is None:
            raise ValueError("Cannot losslessly encode rectilinear electric coefficients")
        tables, codes = packed
    return _with_electric(coeffs, tables, codes)


def _source_scatter(spec, shape, timing, component, *, index_dtype: type[np.int32] | type[np.int64] = np.int32):
    """Flatten NumPy-style indices without constructing a dense coordinate grid."""
    if prod(shape) > np.iinfo(index_dtype).max:
        raise _Unsupported("Native sparse sources exceed the field index range")
    try:
        flat, coefficients = source_indices(spec, shape, index_dtype)
    except (IndexError, TypeError) as error:
        raise _Unsupported("Source index requires the general scatter binding") from error
    if not flat.size:
        return None
    if flat.size > np.iinfo(np.int32).max:
        raise _Unsupported("Native sparse sources require int32 contribution offsets")
    order = np.argsort(flat, kind="stable")
    flat = flat[order]
    changed = np.r_[True, flat[1:] != flat[:-1]]
    ends = np.r_[np.flatnonzero(changed)[1:], flat.size].astype(np.int32) if not np.all(changed) else np.empty(0, np.int32)
    return (
        timing, component, np.ascontiguousarray(flat[changed]), ends,
        np.ascontiguousarray(coefficients[order]), np.ascontiguousarray(spec.waveform, dtype=np.float32),
    )


def _host_sources(ctx, field_shape, *, index_dtype: type[np.int32] | type[np.int64] = np.int32):
    """Keep the ABI's nine slab groups and lower the remaining sparse sources."""
    from beamz.simulation.execute import SOURCE_PHASE_COMPONENTS

    groups, scatters = [], []
    for timing, (phase, components) in enumerate(SOURCE_PHASE_COMPONENTS.items()):
        for component, name in enumerate(components):
            group, rest = ctx.source_batches[(phase, name)]
            groups.append(group)
            for source in rest:
                scatter = _source_scatter(
                    source, field_shape(name.lower()), timing, component, index_dtype=index_dtype
                )
                if scatter is not None:
                    scatters.append(scatter)
    return tuple(groups), tuple(scatters)


def _host_tensor(ctx, coeffs):
    from beamz.simulation.cuda.storage.tensor import coefficients, payload

    tensor = payload(
        ctx, coeffs, scratch_factory=lambda shape, dtype: np.broadcast_to(np.zeros((), dtype), shape),
    )
    return coefficients(ctx, coeffs), tensor


def _history_view(history):
    return history.reshape(history.shape[0], prod(history.shape[1:]))


def _recorder_packet(name, interval, sign, indices, weights, history):
    indices = np.asarray(indices)
    if np.max(indices, initial=0) > np.iinfo(np.int32).max:
        raise _Unsupported("Native recorder gather requires int32 field indices")
    return (
        _FIELDS.index(name), interval, sign,
        np.ascontiguousarray(indices, dtype=np.int32),
        np.ascontiguousarray(weights, dtype=np.float32),
        _history_view(history),
    )


def _recording_bytes(recorders, steps, *, scratch_only=False):
    return sum(
        min(history.shape[0], (steps + interval - 1) // interval) * history.shape[1] * history.itemsize
        + (0 if scratch_only else indices.nbytes + weights.nbytes)
        for _, interval, _, indices, weights, history in recorders
    )


def _recorder_inputs(program, state, *, minimum_chunk=1):
    recorders = tuple(
        _recorder_packet(name, interval, sign, indices, weights, state.recorded_fields[index])
        for name, interval, sign, index, indices, weights in _recorder_channels(program.monitors)
    )
    chunk = _CHUNK_STEPS
    cap = max(_RECORDING_STAGING_BYTES, _recording_bytes(recorders, minimum_chunk, scratch_only=True))
    while _recording_bytes(recorders, chunk, scratch_only=True) > cap:
        chunk //= 2
    return recorders, chunk, _recording_bytes(recorders, chunk)


def _host_buffers(module, arguments, attributes, zeroable, *, known_zero=False):
    """Use virtual zero storage without discarding signed zero or restored inputs."""
    from beamz.simulation.region_materials import _LayeredMaterial

    layered = (
        attributes.get("cpml_enabled")
        and attributes.get("boundary_code") == 12 << 8
        and not attributes.get("metric_kind", 0)
        and getattr(module, "compiled_mapped_electric_planes", False)
    )
    changes = {}
    first = abi.CPML_E_INPUT_OFFSET
    buffers = []
    for index, value in enumerate(arguments):
        if layered and first <= index < first + 6 and isinstance(value, _LayeredMaterial):
            planes = value.mapped_planes(changes)
            if planes is not None:
                buffers.append(planes)
                continue
        host = np.asarray(value)
        if host.ndim and index in zeroable:
            if known_zero or not host.size:
                empty = True
            else:
                data = host if any(host.strides) else np.asarray([host.flat[0]], dtype=host.dtype)
                empty = not np.any(np.ascontiguousarray(data).view(np.uint8))
            if empty:
                buffers.append(module.ZeroBuffer(list(host.shape), host.dtype.name))
                continue
        buffers.append(np.ascontiguousarray(host) if host.ndim else host)
    return tuple(buffers), {key: value.item() if hasattr(value, "item") else value for key, value in attributes.items()}


def _initial_state(simulation, program, *, logical=None):
    from beamz.simulation.model import SimulationState
    from beamz.simulation.observe import empty_monitor_values

    zero = np.float32(0)
    if logical is None:
        fields = {name: np.asarray(getattr(program.grid, name.capitalize())) for name in _FIELDS}
        cpml = program.boundary.cpml
        magnetic, electric = cpml.h_terms, cpml.e_terms
    else:
        fields = {name: np.broadcast_to(zero, shape) for name, shape in logical.items()}
        magnetic = electric = ()
    return SimulationState(
        **fields,
        cpml_psi_h_terms=tuple(np.broadcast_to(zero, term.slab.shape) for term in magnetic),
        cpml_psi_e_terms=tuple(np.broadcast_to(zero, term.slab.shape) for term in electric),
        **empty_monitor_values(program, num_steps=simulation.num_steps, host_recorders=True, virtual_dft=True),
        t=np.asarray(simulation.time[0], np.float32), current_step=np.asarray(0, np.int32),
    )


def _spectral(program):
    return tuple(m for m in program.monitors if m.dft_enabled and m.freq_count and m.dft_point_count)


def _same_samples(owner, reader):
    """Prove that every field requested by the reader uses the same Yee stencil."""
    for c in reader.dft_packed_components:
        if (
            c not in owner.dft_packed_components
            or not np.array_equal(reader.dft_flat_idx[c], owner.dft_flat_idx[c])
            or not np.array_equal(reader.dft_weights[c], owner.dft_weights[c])
        ):
            return False
    return True


def _share_monitor_samples(program, monitors):
    """Return logical results and the subset of DFTs to launch for a private run.

    A mode plane often contains all the samples needed by a colocated flux
    plane. Keep each monitor's own mask, name and quadrature for analysis.
    Never alias externally supplied accumulators or checkpoint layouts.
    """
    groups = {}
    aliases = {}
    # Consider supersets first, independent of the order of the public monitors.
    for spec in sorted(_spectral(program), key=lambda m: -len(m.dft_packed_components)):
        monitor = monitors[spec.monitor_index]
        key = (
            monitor.center,
            monitor.size,
            spec.dft_point_count,
            spec.freq_count,
            np.asarray(spec.freq_hz).tobytes(),
            spec.dft_record_interval,
            spec.dft_t_start,
            spec.dft_t_end,
            spec.dft_window_code,
            spec.dft_normalization_code,
            spec.dft_length_unit,
        )
        candidates = groups.setdefault(key, [])
        for owner in candidates:
            if _same_samples(owner, spec):
                aliases[spec.monitor_index] = owner.monitor_index
                break
        else:
            candidates.append(spec)
    if not aliases:
        return program, program

    unique = pack_monitor_layout(
        m for m in program.monitors if m.monitor_index not in aliases
    )
    by_index = {m.monitor_index: m for m in unique}
    for reader, owner in aliases.items():
        src = by_index[owner]
        by_index[reader] = replace(
            program.monitors[reader],
            dft_packed_components=src.dft_packed_components,
            dft_value_offset=src.dft_value_offset,
            dft_weight_offset=src.dft_weight_offset,
        )
    views = tuple(by_index[m.monitor_index] for m in program.monitors)
    return replace(program, monitors=views), replace(program, monitors=unique)


def _dft_compensation_bytes(module, program, plan, steps, values):
    """Bound roundoff storage for long, narrow-band acquisitions."""
    limit = getattr(module, "compiled_dft_compensation_limit", 0)
    if not limit or plan.memory_policy == "capacity":
        return 0
    monitors = _spectral(program)
    if not monitors or max(m.freq_count for m in monitors) >= limit:
        return 0
    if all(steps // max(1, m.dft_record_interval) < 1024 for m in monitors):
        return 0
    # One low part per real and imaginary accumulator. Keep the extra
    # storage below 1/32 of the payload on both large and small devices.
    size = 2 * values
    return size if size <= min(plan._available, plan.payload_bytes // 32, np.iinfo(np.int32).max) else 0


def _affine_window_bytes(module, program, plan, steps):
    """Price private sample and phase storage only when many bins reuse each gather."""
    capability = getattr(module, "compiled_affine_dft_window", None)
    if not capability or plan.memory_policy == "capacity":
        return 0
    batch, depth = capability
    if steps < depth:
        return 0
    monitors = _spectral(program)
    width = bins = observed = 0
    for m in monitors:
        if m.freq_count > batch:
            points = m.dft_point_count * len(m.dft_packed_components)
            width += points
            bins += points * m.freq_count
            observed += points * m.freq_count // max(1, m.dft_record_interval)
    # A reduction touches every broadband bin once per window. Skip it
    # when sparse sampling already costs less, or launch overhead dominates.
    if observed < 256 * 1024 or observed * depth <= bins:
        return 0
    phases = len(monitors) * max(m.freq_count for m in monitors)
    size = 4 * depth * (width + 3 * phases)
    return size if size <= min(plan._available, np.iinfo(np.int32).max) else 0


def _resident_inputs(module, program, *, state=None, temporal=()):
    """Lower the physical program once, before any rank cuts its own buffers."""
    from beamz.simulation.execute import build_step_context

    sharded = state is None
    native_effects = bool(temporal) if sharded else hasattr(module.NativeSession, "configure_effects")
    context = build_step_context(program, low_memory=True, host_sources=True)
    _validate(program, context, native_effects=native_effects)
    if not sharded and state.polarization:
        raise _Unsupported("Native compiler does not support dispersive state")
    shapes = {name: tuple(getattr(program.grid, name.capitalize()).shape) for name in _FIELDS}
    groups, scatters = _host_sources(context, shapes.__getitem__, index_dtype=np.int64 if sharded else np.int32)
    coeffs, tensor = program.coefficients, ()
    if coeffs.e_inverse_offdiagonal.size:
        if sharded and not (temporal and getattr(module, "compiled_temporal_tensor", False)):
            raise _Unsupported("Sharded tensor CUDA requires a tensor-capable temporal component")
        coeffs, tensor = _host_tensor(context, coeffs)
    elif not sharded and program.config.metric_kind != "isotropic_uniform":
        coeffs = _pack_electric(coeffs, state)
    return context, shapes, groups, scatters, coeffs, tensor


def _effect_bytes(tensor, scatters, recording_bytes):
    return recording_bytes + sum(value.nbytes for value in tensor) + sum(
        array.nbytes for source in scatters for array in source[2:]
    )


def _host_program(module, state, ctx, coeffs, graph, sources, specs, steps, *,
                  ownership=True, known_zero=False):
    """Lower resident and halo-exchange packets from the same launch bank order."""
    from beamz.simulation.cuda import runtime as rt

    layout = _CPML if ctx.boundary.cpml.enabled else _YEE
    packed = rt.pack_dft_monitors(
        specs, host=True, ragged=getattr(module, "compiled_ragged_dft_gather", False),
        phase_dt=ctx.dt if getattr(module, "compiled_split_dft_clock", False) else None,
    ) if specs else None
    if ownership:
        fields = (np.broadcast_to(np.zeros((), field.dtype), field.shape) for field in rt._fields(state))
        graph.inout(fields)
    mutable = len(graph.banks)
    if ownership:
        graph.inout((np.empty(0, np.float32),) * abi.FIELD_COUNT)
    slabs, *masks = sources
    graph.arguments.extend(slabs)
    dft = len(graph.banks)
    count = rt._add_monitors(graph, state, packed, state.t, 0, host=True)
    if ownership:
        graph.arguments.extend((np.empty(0, np.int32),) * abi.MSTEP_PLAN_BUFFER_COUNT)
        if len(graph.arguments) != layout.input_count or len(graph.banks) != layout.output_count:
            raise ValueError("Unexpected shared native packet ABI")
    attributes = rt._mstep_attributes(ctx, coeffs, steps, count, masks, ownership=ownership)
    zeroable = layout.zeroable
    if known_zero:
        zeroable = set(graph.banks[:mutable])
        zeroable.update(graph.banks[dft:dft + len(_DFT)])
    return _host_buffers(module, graph.arguments, attributes, zeroable, known_zero=known_zero)


def _affine_gathers(indices, weights, _frequencies, masks, counts):
    """Compress only planes whose entire interpolation stencil translates exactly."""
    if len(indices.shape) not in (2, 4) or indices.shape[-1] > 8 or indices.nbytes < 16384:
        return None
    active = masks != 0
    if len(masks) > 8 or np.any(counts[:, 3] >= 0) or not np.all(np.any(active, axis=1)):
        return None
    if not np.array_equal(masks, np.cumsum(active, axis=1) * active):
        return None
    if indices.ndim == 4:
        starts = np.arange(masks.size) * indices.shape[2]
        indices = indices.reshape(-1, indices.shape[-1])
        weights = weights.reshape(indices.shape)
    else:
        starts = indices.ravel()[:masks.size]
    maps = np.zeros((masks.size, 12), np.int32)
    scales = np.zeros_like(maps, dtype=np.float32)
    for k in np.flatnonzero(masks):
        start, size = int(starts[k]), int(counts[k // 6, 1])
        if start < 0 or size < 1 or start + size > len(indices):
            return None
        rows = indices[start:start + size]
        bits = weights[start:start + size].view(np.uint32)
        n = np.count_nonzero(rows[0] >= 0)
        if not n or np.any(rows[:, n:] >= 0) or np.any(rows[:, :n] < 0) or not np.all(bits == bits[0]):
            return None
        first = rows[:, 0]
        dx = first[1] - first[0] if size > 1 else 0
        jumps = np.flatnonzero(np.diff(first) != dx)
        width = int(jumps[0]) + 1 if jumps.size else size
        dy = first[width] - first[0] if width < size else 0
        points = np.arange(size, dtype=np.int64)
        shift = points // width * dy + points % width * dx
        if any(not np.array_equal(rows[:, i], rows[0, i] + shift) for i in range(n)):
            return None
        maps[k, :4] = width, dx, dy, n
        maps[k, 4:4 + n] = rows[0, :n]
        scales[k, :n] = weights[start, :n]
    return maps, scales


def _share_waveforms(arguments):
    """Keep signed zero and NaN bits when sharing immutable source samples."""
    arguments = list(arguments)
    unique = []
    for i in range(abi.SOURCE_GROUP_WAVEFORMS_INPUT, len(arguments), abi.SOURCE_GROUP_BUFFER_COUNT):
        wave = arguments[i]
        if wave.nbytes < 1024:
            continue
        for other in unique:
            if wave.shape == other.shape and np.array_equal(wave.view(np.uint32), other.view(np.uint32)):
                arguments[i] = other
                break
        else:
            unique.append(wave)
    return arguments


def _capture(module, program, state, steps, *, minimum_recorder_chunk=1):
    from beamz.simulation.cuda import runtime as rt

    ctx, _, groups, scatters, coeffs, tensor = _resident_inputs(module, program, state=state)
    spectral = _spectral(program)
    if spectral and state.dft_vec_re.dtype != np.float32:
        raise _Unsupported("Native vector DFT acquisition requires FP32 accumulators")
    graph = rt._graph_io(state, ctx, coeffs)
    clamp_source_tails = getattr(module, "compiled_clamped_source_tails", False)
    source_arguments = rt._source_group_arguments(groups, clamp_source_tails=clamp_source_tails)
    if getattr(module, "compiled_immutable_aliases", False):
        source_arguments = _share_waveforms(source_arguments)
    sources = (source_arguments, *rt._source_group_masks(groups))
    buffers, attributes = _host_program(module, state, ctx, coeffs, graph, sources, spectral, steps)
    recorders, chunk, recording_bytes = _recorder_inputs(
        program, state, minimum_chunk=minimum_recorder_chunk,
    )
    effects_bytes = _effect_bytes(tensor, scatters, recording_bytes)
    if clamp_source_tails:
        attributes["clamp_source_tails"] = True
    return _Packet(buffers, attributes), (tensor, scatters, recorders), effects_bytes, chunk


def _lossless_axes(grid: Any) -> frozenset[str]:
    """Inspect each global electric support once, before partitioning."""
    from beamz._region_array import any_nonzero

    return frozenset(a for a in "xyz" if not any_nonzero(getattr(grid, "sig_" + a)))


def _lower_coefficients(program, module, coefficient_table):
    from beamz.simulation.compile import _elide_uniform_grid

    epsilon = []
    for component, axis in zip(("Ex", "Ey", "Ez"), "xyz", strict=True):
        shape = getattr(program.grid, component).shape
        region = getattr(program.grid, "region_" + axis)
        if any(s.indices(n) != (0, n, 1) for s, n in zip(region, shape, strict=True)):
            raise _Unsupported("CUDA coefficient lowering requires complete Yee supports")
        values = getattr(program.grid, "eps_" + axis)
        if values.dtype != np.float32:
            raise _Unsupported(
                "CUDA coefficient lowering requires explicit FP32 Yee permittivity"
            )
        epsilon.append(values if values.shape == shape else np.broadcast_to(values, shape))
    if len(_lossless_axes(program.grid)) != 3:
        if not getattr(module,"compiled_general_ordinary",False):
            raise _Unsupported("Installed coefficient lowering requires lossless materials")
        changes = {f"e_{kind}_{axis}": _elide_uniform_grid(getattr(program.coefficients, f"e_{kind}_{axis}")) for kind in ("decay", "source") for axis in "xyz"}
        return replace(program, coefficients=program.coefficients._replace(**changes))
    from ._rounding import paired_coefficients

    program, coefficient_table = paired_coefficients(program, coefficient_table)
    packed = _pack_epsilon(tuple(epsilon), program.config.dt, coefficient_table, 2**63 - 1)
    if packed is None:
        raise ValueError("Cannot losslessly encode the epsilon tables")
    table, headers = packed
    if not np.isfinite(table).all():
        raise ValueError("Electric coefficients must remain finite FP32")
    table.setflags(write=False)
    return replace(program, coefficients=_with_electric(program.coefficients, (table,) * 3, headers))
