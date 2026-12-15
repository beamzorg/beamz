"""Optional multi-device lowering, padding, placement, and result cropping."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.sharding import NamedSharding as _NamedSharding
from jax.sharding import PartitionSpec as _PartitionSpec

from beamz._region_array import RegionArray, place_region_array
from beamz.constitutive import _fit_shape
from beamz.lattice import _FIELD_COMPONENTS

from ...compile.resources.preparation_trace import trace_preparation
from ...model import DerivativeMetricPlan, ShardingConfig, ShardingLayout, ShardingPlan
from .exchange import MESH_AXIS, _map_psi, field_spec

# Sharding may pad the high side for equal device partitions. Padding is storage-only;
# logical component shapes remain authoritative for curls, monitors, and result crops.
_AXES = ("z", "y", "x")


def normalize_sharding_config(value) -> ShardingConfig:
    """Normalize public sharding input into a stable configuration."""

    if value is None or isinstance(value, bool):
        return ShardingConfig(enabled=bool(value))
    if isinstance(value, ShardingConfig):
        return value
    if isinstance(value, Mapping):
        raw = dict(value)
        enabled = bool(raw.pop("enabled", True))
        return ShardingConfig(enabled=enabled, **raw)
    raise TypeError(
        "sharding must be None, bool, dict, or beamz.simulation.ShardingConfig"
    )


def sharding_cache_token(value) -> tuple[bool, str, int | None, str | None]:
    """Return a stable scalar cache token for a sharding selection."""
    # Key cached work by semantic execution inputs so equivalent states reuse
    # compilation safely.
    cfg = normalize_sharding_config(value)
    return (bool(cfg.enabled), cfg.axis, cfg.num_devices, cfg.backend)


def _select_sharding_axis(axis: str, grid_shape: tuple[int, int, int]) -> str:
    axis = str(axis).lower()
    if axis == "auto":
        return _AXES[max(range(3), key=grid_shape.__getitem__)]
    if axis not in _AXES:
        raise ValueError("sharding axis must be one of: 'auto', 'z', 'y', 'x'")
    return axis


def _jax_devices_for_config(cfg: ShardingConfig) -> tuple[object, ...]:
    if not cfg.enabled:
        return ()
    backend = cfg.backend or "default"
    unavailable = f"No JAX devices are available for backend {backend!r}"
    try:
        devices = tuple(jax.devices(cfg.backend) if cfg.backend else jax.devices())
    except Exception as exc:
        raise ValueError(unavailable) from exc
    if not devices:
        raise ValueError(unavailable)
    num_devices = len(devices) if cfg.num_devices is None else int(cfg.num_devices)
    if num_devices <= 1:
        return ()
    if num_devices > len(devices):
        raise ValueError(
            f"Requested {num_devices} sharding devices, but only {len(devices)} "
            f"are available for backend {backend}"
        )
    return devices[:num_devices]


def build_sharding_plan(
    fields, cfg: ShardingConfig, *, is_3d: bool, aligned_components: bool = False
) -> ShardingPlan:
    """Resolve one logical layout, padding only the selected partition axis."""
    shape = tuple(map(int, fields.permittivity.shape))
    if len(shape) == 2:
        shape = (1, *shape)
    if len(shape) != 3:
        raise ValueError(
            f"Compiled storage requires a rank-2 or rank-3 material grid, got {shape!r}."
        )
    if cfg.enabled and not is_3d:
        raise NotImplementedError("compiled sharding currently supports 3D runs only")
    devices = _jax_devices_for_config(cfg)
    count = len(devices) or 1
    logical_shapes = {
        name: tuple(map(int, getattr(fields, name).shape)) for name in _FIELD_COMPONENTS
    }
    padded_shapes = logical_shapes.copy()
    axis, mesh = 0, None
    if devices:
        axis = _AXES.index(_select_sharding_axis(cfg.axis, shape))
        extent = max(sizes[axis] for sizes in logical_shapes.values())
        for name, sizes in logical_shapes.items():
            width = extent if aligned_components else sizes[axis]
            width += -width % count
            padded_shapes[name] = (*sizes[:axis], width, *sizes[axis + 1 :])
        mesh = jax.sharding.Mesh(np.asarray(devices, dtype=object), (MESH_AXIS,))
    layout = ShardingLayout(
        enabled=bool(devices),
        axis_name=_AXES[axis],
        axis=axis,
        num_devices=count,
        backend=cfg.backend,
        logical_shapes=logical_shapes,
        padded_shapes=padded_shapes,
    )
    return ShardingPlan(layout, mesh)


def _pad_high_to_shape(arr, shape: tuple[int, ...], *, pad_value=0.0):
    # Preserve NumPy setup arrays on the host and use the same crop/pad recipe for JAX.
    if isinstance(arr, RegionArray):
        return arr.padded(tuple(map(int, shape)), pad_value)
    xp = np if _is_host_array(arr) else jnp
    return _fit_shape(xp.asarray(arr), shape, xp, pad_value)


def _crop_high_to_shape(arr, shape: tuple[int, ...]) -> jnp.ndarray:
    # Read dimensions from the authoritative layout so all allocations share one
    # static contract.
    return jnp.asarray(arr)[tuple(slice(0, int(v)) for v in shape)]


def _lower_coefficients(coefficients, layout: ShardingLayout):
    """Pad compiled material coefficients without recreating a fields object."""
    if not layout.enabled:
        return coefficients
    updates = {}
    for name, value in coefficients._asdict().items():
        shape = np.shape(value)
        if not shape or 0 in shape:
            continue
        neutral = 1.0 if "_decay_" in name or "_permittivity_" in name else 0.0
        if name == "e_inverse_offdiagonal":
            axes = zip(*layout.padded_shapes.values(), strict=True)
            target_shape = (*map(max, axes), shape[-1])
        else:
            # Component coefficients are named <phase>_<quantity>_<axis>.
            component = name[0].upper() + name[-1]
            target_shape = layout.padded_shapes[component]
        updates[name] = _pad_high_to_shape(value, target_shape, pad_value=neutral)
    return coefficients._replace(**updates)


def _cpml_shape(shapes, term):
    shape = list(shapes[term.component])
    shape[term.axis] = term.slab.low + term.slab.high
    return tuple(shape)


def _lower_cpml_term(term, layout: ShardingLayout):
    """Extend one packed CPML slab across padded transverse dimensions."""
    target_shape = _cpml_shape(layout.padded_shapes, term)

    def profile(value, neutral):
        # Separable profiles broadcast across transverse dimensions. Expanding
        # a singleton with zero padding would turn off CPML everywhere except
        # the first plane. Only pad dimensions that already carry spatial data.
        extents = zip(value.shape, target_shape, strict=True)
        shape = tuple(
            1 if size == 1 and axis != term.axis else target
            for axis, (size, target) in enumerate(extents)
        )
        return _pad_high_to_shape(value, shape, pad_value=neutral)

    return replace(
        term,
        a=profile(term.a, 0.0),
        b=profile(term.b, 1.0),
        inv_kappa=profile(term.inv_kappa, 1.0),
        slab=term.slab._replace(shape=target_shape),
    )


def lower_compiled_arrays(coefficients, boundary, layout: ShardingLayout):
    """Lower logical coefficients and boundary arrays to a sharded storage layout."""
    if not layout.enabled:
        return coefficients, boundary
    coefficients = _lower_coefficients(coefficients, layout)
    cpml = replace(
        boundary.cpml,
        h_terms=tuple(_lower_cpml_term(term, layout) for term in boundary.cpml.h_terms),
        e_terms=tuple(_lower_cpml_term(term, layout) for term in boundary.cpml.e_terms),
    )
    # Storage-only cells behave like PEC cells and remain identically zero.
    masks = {
        name.lower() + "_mask": _pad_high_to_shape(
            getattr(boundary.metallic, name.lower() + "_mask"), shape, pad_value=True
        )
        for name, shape in layout.padded_shapes.items()
    }
    return coefficients, replace(
        boundary, cpml=cpml, metallic=replace(boundary.metallic, **masks)
    )


def lower_derivative_metrics(
    metrics: DerivativeMetricPlan, layout: ShardingLayout
) -> DerivativeMetricPlan:
    """Extend separable metrics across storage-only cells on the sharded axis."""
    if not layout.enabled:
        return metrics

    transverse = "y" if layout.axis_name == "x" else "x"
    updates = {}
    for source, target in ("eh", "he"):
        name = f"{source}_to_{target}_{layout.axis_name}"
        metric = jnp.asarray(getattr(metrics, name))
        if not metric.ndim or not metric.size:
            continue
        component = source.upper() + transverse
        logical = layout.logical_shapes[component][layout.axis]
        padded = layout.padded_shapes[component][layout.axis]
        if padded > logical:
            updates[name] = jnp.pad(metric, (0, padded - logical), mode="edge")
    return metrics._replace(**updates)


def _replicated_sharding(mesh):
    return None if mesh is None else _NamedSharding(mesh, _PartitionSpec())


def _shape_sharding(layout, shape, mesh, *, crop=False):
    axes = (layout.axis, *range(len(shape))) if crop else (layout.axis,)
    for axis in axes:
        size = shape[axis] if axis < len(shape) else 0
        if size > 0 and size % layout.num_devices == 0:
            return _NamedSharding(mesh, field_spec(axis, len(shape)))
    return None if crop else _replicated_sharding(mesh)


def _array_sharding(program, arr, mesh):
    return _shape_sharding(program.sharding.layout, np.shape(arr), mesh)


@trace_preparation("placement")
def place_tree(program, tree, *, shard_arrays: bool = True, replicate=None):
    """Place one complete pytree according to the program's backend plan."""
    if not program.sharding.layout.enabled:
        devices = jax.devices()
        arrays = jax.tree_util.tree_map(jnp.asarray, tree)
        return jax.device_put(arrays, devices[0]) if devices else arrays
    mesh = program.sharding.mesh
    trace = os.getenv("BEAMZ_TRACE_PLACEMENT")
    replicated = _replicated_sharding(mesh)

    def place(path, value):
        target = replicated
        if shard_arrays and (replicate is None or not replicate(path)):
            target = _array_sharding(program, value, mesh)
        if not trace:
            return _place_array(value, target)
        name = jax.tree_util.keystr(path)
        operation = partial(_place_array, value, target)
        return _trace_placement(name, value, target, operation)

    return jax.tree_util.tree_map_with_path(place, tree)


def _trace_placement(path, value, target, operation):
    trace_path = os.getenv("BEAMZ_TRACE_PLACEMENT")
    if not trace_path:
        return operation()
    devices = sorted(target.addressable_devices, key=lambda d: d.id)
    before = [dict(id=d.id, stats=d.memory_stats()) for d in devices]
    placed = operation()
    placed.block_until_ready()
    sources = value.devices() if isinstance(value, jax.Array) else ["host"]
    record = dict(
        path=path,
        shape=list(getattr(value, "shape", ())),
        output_shape=list(placed.shape),
        dtype=str(getattr(value, "dtype", type(value).__name__)),
        source_devices=list(map(str, sources)),
        target=str(target),
        before=before,
        after=[dict(id=d.id, stats=d.memory_stats()) for d in devices],
    )
    with open(trace_path, "a") as stream:
        stream.write(json.dumps(record) + "\n")
    return placed


def _place_padded_host_array(value, shape, target, *, fill: float = 0):
    """Crop/pad only destination shards, never a full global field copy."""
    host = np.asarray(value)

    def shard(index):
        bounds = [part.indices(size) for part, size in zip(index, shape, strict=True)]
        if any(step != 1 for _, _, step in bounds):
            raise ValueError("Host padding requires contiguous shard indices")
        # Normal NumPy slicing clips to the available host data. Only the
        # destination shard needs padding, including a wholly empty tail.
        local_shape = tuple(hi - lo for lo, hi, _ in bounds)
        return _fit_shape(host[index], local_shape, np, fill)

    return jax.make_array_from_callback(shape, target, shard)


def _prepare_component(program, component, value, *, fill: float = 0):
    layout = program.sharding.layout
    shape = layout.padded_shapes[component]
    if layout.enabled and _is_host_array(value):
        target = _shape_sharding(layout, shape, program.sharding.mesh)
        place = partial(_place_padded_host_array, value, shape, target, fill=fill)
        return _trace_placement(f"padded.{component}", value, target, place)
    return _pad_high_to_shape(value, shape, pad_value=fill)


def _place_electric(program, values: tuple, *, fill: float = 0) -> tuple:
    """Place all three Yee supports directly in their padded layouts."""
    padded = tuple(
        _prepare_component(program, component, value, fill=fill)
        for component, value in zip(_FIELD_COMPONENTS[:3], values, strict=True)
    )
    return place_tree(program, padded)


@lru_cache(maxsize=128)
def _device_reshard(sharding):
    # Eager device_put can assemble a differently partitioned array on the host.
    # Let compiled collectives convert public and solver layouts on-device.
    return jax.jit(lambda value: value, out_shardings=sharding)


def _is_host_array(value):
    return isinstance(value, np.ndarray) or (
        isinstance(value, jax.Array)
        and not isinstance(value, Tracer)
        and value.is_fully_addressable
        and len(devices := value.devices()) == 1
        and next(iter(devices)).platform == "cpu"
    )


def _place_array(value, target):
    if isinstance(value, Tracer):
        # Device metadata is unavailable while tracing checkpointed gradients.
        # Express placement in the compiled graph, preserving its transpose.
        return jax.lax.with_sharding_constraint(value, target)
    if isinstance(value, RegionArray):
        return place_region_array(value, target)
    if isinstance(value, jax.Array):
        source = value.sharding
        if len(source.device_set) > 1 and source.device_set == target.device_set:
            if source.is_equivalent_to(target, value.ndim):
                return value
            return _device_reshard(target)(value)
    # A CPU JAX array can be uncommitted. Eager device_put's multi-slice may
    # execute on the default accelerator after the CPU setup context has ended.
    # Slice host storage explicitly, so no global array is staged on GPU 0.
    if _is_host_array(value):
        host = np.asarray(value)
        return jax.make_array_from_callback(host.shape, target, host.__getitem__)
    return jax.device_put(value, target)


def pad_component(program, component: str, value):
    """Pad one logical component to its optional device-partition shape."""
    return _pad_high_to_shape(value, program.sharding.layout.padded_shapes[component])


def crop_component(program, component: str, value):
    """Crop one backend component back to its logical Yee support."""
    layout = program.sharding.layout
    shape = layout.logical_shapes[component]
    if layout.enabled:
        # A staggered logical extent need not divide the device count. Letting
        # SPMD infer the crop layout can replicate the entire field on every GPU.
        # Prefer the simulation axis, then another divisible physical axis. The
        # canonical public shape is unchanged, including during continuation.
        target = _shape_sharding(layout, shape, program.sharding.mesh, crop=True)
        if target is not None:
            return _component_crop(target)(value, shape)
    return _crop_high_to_shape(value, shape)


@lru_cache(maxsize=64)
def _component_crop(sharding):
    # Repeated public calls reuse compilation; the cache owns no field buffers.
    return jax.jit(_crop_high_to_shape, static_argnums=(1,), out_shardings=sharding)


def prepare_state(program, state, *, replicated_fields):
    """Place each state leaf directly in its scan input layout."""
    layout = program.sharding.layout
    fields = {
        name.lower(): _prepare_component(program, name, value)
        for name, shape in layout.padded_shapes.items()
        if (value := getattr(state, name.lower())).shape != shape
    }
    state = state._replace(**fields)
    if not layout.enabled:
        return place_tree(program, state)
    from . import jax_stencil as jax_sharding

    normal = {}
    if program.config.backend == "cuda_streamed" or jax_sharding.supported(program):
        # Public scan inputs replicate normal slabs; the scan distributes their
        # recurrence entries internally. Transverse slabs follow field ownership.
        normal = _map_psi(state, program, lambda _value, term: term.axis == layout.axis)

    def replicate(path):
        name = path[0].name
        return name in replicated_fields or (
            name in normal and normal[name][path[1].idx]
        )

    return place_tree(program, state, replicate=replicate)


def crop_state(program, state):
    """Remove backend padding before publishing a continuation state."""
    layout = program.sharding.layout
    if not layout.enabled:
        return state
    updates = {
        name.lower(): crop_component(program, name, getattr(state, name.lower()))
        for name in _FIELD_COMPONENTS
    }

    def crop(value, term):
        return _crop_high_to_shape(value, logical_cpml_shape(layout, term))

    return state._replace(**updates, **_map_psi(state, program, crop))


def logical_cpml_shape(layout, term):
    """Physical packed-slab shape independent of the device partition layout."""
    return _cpml_shape(layout.logical_shapes, term)
