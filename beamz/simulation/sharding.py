"""Optional multi-device lowering, padding, placement, and result cropping."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz._region_array import RegionArray, place_region_array
from beamz.simulation.model import (
    CpmlPackedSlabSpec,
    DerivativeMetricPlan,
    ShardingConfig,
    ShardingLayout,
    ShardingPlan,
)
from beamz.simulation.preparation_trace import trace_preparation

# Sharding may pad the high side for equal device partitions. Padding is storage-only;
# logical component shapes remain authoritative for curls, monitors, and result crops.
_COMPONENT_NAMES = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
_AXIS_TO_INDEX = {"z": 0, "y": 1, "x": 2}
_INDEX_TO_AXIS = ("z", "y", "x")
_MESH_AXIS = "fdtd"


def _disabled_sharding_config() -> ShardingConfig:
    # Use one canonical disabled value so cache tokens do not depend on input spelling.
    return ShardingConfig(enabled=False)


def normalize_sharding_config(value) -> ShardingConfig:
    """Normalize public sharding input into a stable configuration."""

    # Resolve device layout once on the host so execution receives concrete placement
    # objects.
    if value is None or value is False:
        return _disabled_sharding_config()
    if isinstance(value, ShardingConfig):
        return value
    if value is True:
        return ShardingConfig(enabled=True)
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
    # Resolve device layout once on the host so execution receives concrete placement
    # objects.
    axis = str(axis).lower()
    if axis != "auto":
        if axis not in _AXIS_TO_INDEX:
            raise ValueError("sharding axis must be one of: 'auto', 'z', 'y', 'x'")
        return axis
    lengths = tuple(int(v) for v in grid_shape)
    best = max(range(3), key=lambda idx: (lengths[idx], -idx))
    return _INDEX_TO_AXIS[best]


def _jax_devices_for_config(cfg: ShardingConfig) -> tuple[object, ...]:
    # Choose devices deterministically to keep cache keys and array placement
    # reproducible.
    if not cfg.enabled:
        return ()
    try:
        devices = (
            tuple(jax.devices(cfg.backend)) if cfg.backend else tuple(jax.devices())
        )
    except Exception as exc:
        backend = cfg.backend or "default"
        raise ValueError(
            f"No JAX devices are available for backend {backend!r}"
        ) from exc
    if not devices:
        backend = cfg.backend or "default"
        raise ValueError(f"No JAX devices are available for backend {backend!r}")
    num_devices = len(devices) if cfg.num_devices is None else int(cfg.num_devices)
    if num_devices <= 1:
        return ()
    if num_devices > len(devices):
        raise ValueError(
            f"Requested {num_devices} sharding devices, but only {len(devices)} "
            f"are available for backend {cfg.backend or 'default'}"
        )
    return devices[:num_devices]


def _pad_shape_for_devices(
    shape: tuple[int, ...], axis: int, num_devices: int
) -> tuple[int, ...]:
    # Read dimensions from the authoritative layout so all allocations share one
    # static contract.
    out = list(int(v) for v in shape)
    size = out[int(axis)]
    remainder = size % int(num_devices)
    if remainder:
        out[int(axis)] = size + (int(num_devices) - remainder)
    return tuple(out)


def build_sharding_plan(
    fields,
    cfg: ShardingConfig,
    *,
    is_3d: bool,
    aligned_components: bool = False,
) -> ShardingPlan:
    # 1. Normalize the material-grid rank to canonical z-y-x order so every later shape
    # calculation starts from the same physical domain contract.
    logical_base_values = tuple(int(v) for v in fields.permittivity.shape)
    if len(logical_base_values) == 2:
        logical_base_shape = (
            1,
            logical_base_values[0],
            logical_base_values[1],
        )
    elif len(logical_base_values) == 3:
        logical_base_shape = (
            logical_base_values[0],
            logical_base_values[1],
            logical_base_values[2],
        )
    else:
        raise ValueError(
            f"Compiled storage requires a rank-2 or rank-3 material grid, got "
            f"{logical_base_values!r}."
        )
    # 2. Build the unsharded layout directly from the canonical physical supports.
    if not cfg.enabled:
        logical_shapes = {
            name: tuple(int(v) for v in getattr(fields, name).shape)
            for name in _COMPONENT_NAMES
        }
        return ShardingPlan(
            ShardingLayout(
                enabled=False,
                axis_name="z",
                axis=0,
                num_devices=1,
                backend=cfg.backend,
                logical_shapes=logical_shapes,
                padded_shapes=dict(logical_shapes),
            ),
            None,
        )
    # 3. Validate the sharded path early because its partitioning assumptions only hold
    # for three-dimensional component grids.
    if not is_3d:
        raise NotImplementedError("compiled sharding currently supports 3D runs only")
    if len(logical_base_shape) != 3:
        raise ValueError(
            f"3D sharding requires a 3-axis grid, got {logical_base_shape}"
        )

    # 4. Resolve eligible devices, falling back through this same planner when the
    # requested backend supplies none.
    devices = _jax_devices_for_config(cfg)
    if not devices:
        return build_sharding_plan(
            fields,
            ShardingConfig(enabled=False, backend=cfg.backend),
            is_3d=is_3d,
        )
    # 5. Select the partition axis and pad every staggered component independently so
    # each device receives an equal static extent.
    axis_name = _select_sharding_axis(cfg.axis, logical_base_shape)
    axis = _AXIS_TO_INDEX[axis_name]
    num_devices = len(devices)
    logical_shapes = {
        name: tuple(int(v) for v in getattr(fields, name).shape)
        for name in _COMPONENT_NAMES
    }
    padded_shapes = {
        name: _pad_shape_for_devices(shape, axis, num_devices)
        for name, shape in logical_shapes.items()
    }
    if aligned_components:
        # Explicit local stencils use the same coordinate for every component.
        # Independent rounding can otherwise put their interfaces on different
        # global cells (for example 16 versus 18 cells split across two GPUs).
        extent = max(shape[axis] for shape in padded_shapes.values())
        padded_shapes = {
            name: tuple(extent if i == axis else size for i, size in enumerate(shape))
            for name, shape in padded_shapes.items()
        }
    # 6. Resolve the mesh once; every later placement reuses this exact object.
    return ShardingPlan(
        ShardingLayout(
            enabled=True,
            axis_name=axis_name,
            axis=axis,
            num_devices=num_devices,
            backend=cfg.backend,
            logical_shapes=logical_shapes,
            padded_shapes=padded_shapes,
        ),
        jax.sharding.Mesh(np.asarray(devices, dtype=object), (_MESH_AXIS,)),
    )


def _array_shape(arr) -> tuple[int, ...]:
    # Read dimensions from the authoritative layout so all allocations share one
    # static contract.
    return tuple(int(v) for v in getattr(arr, "shape", np.shape(arr)))


def _array_ndim(arr) -> int:
    # Make conversion explicit to keep dtype and device placement from changing
    # tracing signatures.
    ndim = getattr(arr, "ndim", None)
    if ndim is not None:
        return int(ndim)
    return len(_array_shape(arr))


def _pad_high_to_shape(arr, shape: tuple[int, ...], *, pad_value=0.0):
    # Preserve NumPy setup arrays on the host and use the same crop/pad recipe for JAX.
    target_shape = tuple(int(v) for v in shape)
    if isinstance(arr, RegionArray):
        return arr.padded(target_shape, pad_value)
    xp = np if _is_host_array(arr) else jnp
    arr = xp.asarray(arr)
    if tuple(arr.shape) == target_shape:
        return arr
    if arr.ndim != len(target_shape):
        raise ValueError(
            f"Cannot fit rank-{arr.ndim} array to rank-{len(target_shape)} shape"
        )
    out = arr[
        tuple(
            slice(0, min(int(size), target))
            for size, target in zip(arr.shape, target_shape, strict=True)
        )
    ]
    padding = tuple(
        (0, max(0, target - int(size)))
        for size, target in zip(out.shape, target_shape, strict=True)
    )
    return (
        xp.pad(out, padding, mode="constant", constant_values=pad_value)
        if any(high for _, high in padding)
        else out
    )


def _crop_high_to_shape(arr, shape: tuple[int, ...]) -> jnp.ndarray:
    # Read dimensions from the authoritative layout so all allocations share one
    # static contract.
    slices = tuple(slice(0, int(v)) for v in shape)
    return jnp.asarray(arr)[slices]


_COEFFICIENT_COMPONENTS = {
    **{
        f"h_{kind}_{axis}": f"H{axis}"
        for axis in "xyz"
        for kind in ("decay", "source", "sigma_m")
    },
    **{
        f"e_{kind}_{axis}": f"E{axis}"
        for axis in "xyz"
        for kind in (
            "decay",
            "source",
            "conductivity",
            "permittivity",
            "inverse_diagonal",
        )
    },
    "e_inverse_offdiagonal": "Node",
}


def _lower_coefficients(coefficients, layout: ShardingLayout):
    """Pad compiled material coefficients without recreating a fields object."""
    if not layout.enabled:
        return coefficients
    updates = {}
    for name, component in _COEFFICIENT_COMPONENTS.items():
        value = getattr(coefficients, name)
        if _array_ndim(value) == 0 or not int(np.prod(_array_shape(value))):
            continue
        is_tensor = name == "e_inverse_offdiagonal"
        neutral = (
            1.0
            if "_decay_" in name or ("_permittivity_" in name and not is_tensor)
            else 0.0
        )
        target_shape = (
            _pad_shape_for_devices(
                tuple(
                    max(shape[axis] for shape in layout.logical_shapes.values())
                    for axis in range(len(next(iter(layout.logical_shapes.values()))))
                ),
                layout.axis,
                layout.num_devices,
            )
            if component == "Node"
            else layout.padded_shapes[component]
        )
        if is_tensor:
            target_shape = (*target_shape, int(value.shape[-1]))
        updates[name] = _pad_high_to_shape(value, target_shape, pad_value=neutral)
    return coefficients._replace(**updates)


def _lower_cpml_term(term, layout: ShardingLayout):
    """Extend one packed CPML slab across padded transverse dimensions."""
    target_shape = list(layout.padded_shapes[term.component])
    target_shape[term.axis] = term.slab.low + term.slab.high
    target_shape = tuple(target_shape)
    slab = CpmlPackedSlabSpec(
        term.axis,
        term.slab.low,
        term.slab.high,
        target_shape,
        term.slab.logical_stop,
    )

    def profile(value, neutral):
        # Separable profiles broadcast across transverse dimensions. Expanding
        # a singleton with zero padding would turn off CPML everywhere except
        # the first plane. Only pad dimensions that already carry spatial data.
        shape = tuple(
            1 if size == 1 and axis != term.axis else target
            for axis, (size, target) in enumerate(
                zip(value.shape, target_shape, strict=True)
            )
        )
        return _pad_high_to_shape(value, shape, pad_value=neutral)

    return replace(
        term,
        a=profile(term.a, 0.0),
        b=profile(term.b, 1.0),
        inv_kappa=profile(term.inv_kappa, 1.0),
        slab=slab,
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
    masks = {
        f"{component.lower()}_mask": _pad_high_to_shape(
            getattr(boundary.metallic, f"{component.lower()}_mask"),
            layout.padded_shapes[component],
            # Storage-only cells behave like PEC cells and remain identically zero.
            pad_value=True,
        )
        for component in _COMPONENT_NAMES
    }
    return coefficients, replace(
        boundary,
        cpml=cpml,
        metallic=replace(boundary.metallic, **masks),
    )


_METRIC_SOURCE_COMPONENTS = {
    "e_to_h_x": "Ey",
    "e_to_h_y": "Ex",
    "e_to_h_z": "Ex",
    "h_to_e_x": "Hy",
    "h_to_e_y": "Hx",
    "h_to_e_z": "Hx",
}


def lower_derivative_metrics(
    metrics: DerivativeMetricPlan, layout: ShardingLayout
) -> DerivativeMetricPlan:
    """Extend separable metrics across storage-only cells on the sharded axis."""
    if not layout.enabled:
        return metrics

    updates = {}
    for name, component in _METRIC_SOURCE_COMPONENTS.items():
        if not name.endswith(f"_{layout.axis_name}"):
            continue
        metric = jnp.asarray(getattr(metrics, name))
        if metric.ndim == 0 or not metric.size:
            continue
        logical = layout.logical_shapes[component][layout.axis]
        padded = layout.padded_shapes[component][layout.axis]
        extra = int(padded) - int(logical)
        if extra > 0:
            updates[name] = jnp.concatenate(
                (metric, jnp.full((extra,), metric[-1], dtype=metric.dtype))
            )
    return metrics._replace(**updates)


def _replicated_sharding(mesh):
    return (
        None
        if mesh is None
        else jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    )


def _array_sharding(program, arr, mesh):
    shape, axis = _array_shape(arr), int(program.sharding.layout.axis)
    if (
        len(shape) > axis
        and int(shape[axis]) > 0
        and int(shape[axis]) % int(program.sharding.layout.num_devices) == 0
    ):
        spec: list[str | None] = [None] * len(shape)
        spec[axis] = _MESH_AXIS
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*spec))
    return _replicated_sharding(mesh)


@trace_preparation("placement")
def place_tree(program, tree, *, shard_arrays: bool = True):
    """Place one complete pytree according to the program's backend plan."""
    if not program.sharding.layout.enabled:
        try:
            devices = jax.devices(jax.default_backend())
        except Exception:
            devices = jax.devices()
        return jax.tree_util.tree_map(
            lambda value: (
                jax.device_put(jnp.asarray(value), devices[0])
                if devices
                else jnp.asarray(value)
            ),
            tree,
        )
    mesh = program.sharding.mesh
    trace_path = os.getenv("BEAMZ_TRACE_PLACEMENT")
    if trace_path:

        def traced_place(path, value):
            target = (
                _array_sharding(program, value, mesh)
                if shard_arrays
                else _replicated_sharding(mesh)
            )
            return _trace_placement(
                jax.tree_util.keystr(path),
                value,
                target,
                lambda: _place_array(value, target),
            )

        return jax.tree_util.tree_map_with_path(traced_place, tree)
    return jax.tree_util.tree_map(
        lambda value: _place_array(
            value,
            _array_sharding(program, value, mesh)
            if shard_arrays
            else _replicated_sharding(mesh),
        ),
        tree,
    )


def _trace_placement(path, value, target, operation):
    trace_path = os.getenv("BEAMZ_TRACE_PLACEMENT")
    if not trace_path:
        return operation()
    devices = sorted(target.addressable_devices, key=lambda d: d.id)
    before = [dict(id=d.id, stats=d.memory_stats()) for d in devices]
    placed = operation()
    placed.block_until_ready()
    record = dict(
        path=path,
        shape=list(getattr(value, "shape", ())),
        output_shape=list(placed.shape),
        dtype=str(getattr(value, "dtype", type(value).__name__)),
        source_devices=[str(d) for d in value.devices()]
        if isinstance(value, jax.Array)
        else ["host"],
        target=str(target),
        before=before,
        after=[dict(id=d.id, stats=d.memory_stats()) for d in devices],
    )
    with open(trace_path, "a") as stream:
        stream.write(json.dumps(record) + "\n")
    return placed


def _place_padded_host_array(value, shape, target):
    """Crop/pad only destination shards, never a full global field copy."""
    host = np.asarray(value)

    def shard(index):
        bounds = [part.indices(size) for part, size in zip(index, shape, strict=True)]
        if any(step != 1 for _, _, step in bounds):
            raise ValueError("Host padding requires contiguous shard indices")
        slices = tuple(
            slice(min(lo, size), min(hi, size))
            for (lo, hi, _), size in zip(bounds, host.shape, strict=True)
        )
        local = host[slices]
        padding = tuple(
            (0, hi - lo - size)
            for (lo, hi, _), size in zip(bounds, local.shape, strict=True)
        )
        return np.pad(local, padding) if any(high for _, high in padding) else local

    return jax.make_array_from_callback(shape, target, shard)


def _prepare_component(program, component, value):
    layout = program.sharding.layout
    if layout.enabled and _is_host_array(value):
        shape = layout.padded_shapes[component]
        target = _array_sharding(
            program,
            jax.ShapeDtypeStruct(shape, value.dtype),
            program.sharding.mesh,
        )
        return _trace_placement(
            f"padded.{component}",
            value,
            target,
            lambda: _place_padded_host_array(value, shape, target),
        )
    return pad_component(program, component, value)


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
        and len(value.devices()) == 1
        and all(device.platform == "cpu" for device in value.devices())
    )


def _place_array(value, target):
    if isinstance(value, Tracer):
        # Device metadata is unavailable while tracing checkpointed gradients.
        # Express placement in the compiled graph, preserving its transpose.
        return jax.lax.with_sharding_constraint(value, target)
    if isinstance(value, RegionArray):
        return place_region_array(value, target)
    if (
        isinstance(value, jax.Array)
        and len(value.sharding.device_set) > 1
        and value.sharding.device_set == target.device_set
    ):
        if value.sharding.is_equivalent_to(target, value.ndim):
            return value
        return _device_reshard(target)(value)
    # A CPU JAX array can be uncommitted. Eager device_put's multi-slice may
    # execute on the default accelerator after the CPU setup context has ended.
    # Slice host storage explicitly, so no global array is staged on GPU 0.
    if _is_host_array(value):
        host = np.asarray(value)
        return jax.make_array_from_callback(
            host.shape, target, lambda index: host[index]
        )
    return jax.device_put(value, target)


def pad_component(program, component: str, value):
    """Pad one logical component to its optional device-partition shape."""
    return _pad_high_to_shape(
        value,
        program.sharding.layout.padded_shapes[component],
        pad_value=0.0,
    )


def crop_component(program, component: str, value):
    """Crop one backend component back to its logical Yee support."""
    layout = program.sharding.layout
    shape = layout.logical_shapes[component]
    if layout.enabled:
        # A staggered logical extent need not divide the device count. Letting
        # SPMD infer the crop layout can replicate the entire field on every GPU.
        # Prefer the simulation axis, then another divisible physical axis. The
        # canonical public shape is unchanged, including during continuation.
        axes = (
            layout.axis,
            *(axis for axis in range(len(shape)) if axis != layout.axis),
        )
        for axis in axes:
            if shape[axis] > 0 and shape[axis] % layout.num_devices == 0:
                spec: list[str | None] = [None] * len(shape)
                spec[axis] = _MESH_AXIS
                sharding = jax.sharding.NamedSharding(
                    program.sharding.mesh, jax.sharding.PartitionSpec(*spec)
                )
                return _component_crop(sharding)(value, shape)
    return _crop_high_to_shape(value, shape)


@lru_cache(maxsize=64)
def _component_crop(sharding):
    # Repeated public calls reuse compilation; the cache owns no field buffers.
    return jax.jit(_crop_high_to_shape, static_argnums=(1,), out_shardings=sharding)


def prepare_state(program, state, *, replicated_fields):
    """Pad and place a logical runtime state for execution."""
    state = state._replace(
        **{
            name.lower(): _prepare_component(
                program, name, getattr(state, name.lower())
            )
            for name in _COMPONENT_NAMES
        }
    )
    placed = place_tree(program, state)
    if not program.sharding.layout.enabled:
        return placed
    from beamz.simulation import jax_sharding

    if program.config.backend == "cuda_streamed" or jax_sharding.supported(program):
        # Public scan inputs replicate normal slabs; the scan distributes their
        # recurrence entries internally. Transverse slabs follow field ownership.
        updates = {}
        for phase in ("h", "e"):
            name = f"cpml_psi_{phase}_terms"
            terms = getattr(program.boundary.cpml, f"{phase}_terms")
            updates[name] = tuple(
                place_tree(program, value, shard_arrays=False)
                if term.axis == program.sharding.layout.axis
                else value
                for value, term in zip(getattr(placed, name), terms, strict=True)
            )
        placed = placed._replace(**updates)
    return placed._replace(
        **{
            name: place_tree(program, getattr(state, name), shard_arrays=False)
            for name in replicated_fields
        }
    )


def crop_state(program, state):
    """Remove backend padding before publishing a continuation state."""
    if not program.sharding.layout.enabled:
        return state
    updates: dict[str, jax.Array | tuple[jax.Array, ...]] = {
        name.lower(): crop_component(program, name, getattr(state, name.lower()))
        for name in _COMPONENT_NAMES
    }
    for phase in ("h", "e"):
        terms = getattr(program.boundary.cpml, f"{phase}_terms")
        updates[f"cpml_psi_{phase}_terms"] = tuple(
            _crop_high_to_shape(
                value, logical_cpml_shape(program.sharding.layout, term)
            )
            for value, term in zip(
                getattr(state, f"cpml_psi_{phase}_terms"), terms, strict=True
            )
        )
    return state._replace(**updates)


def logical_cpml_shape(layout, term):
    """Physical packed-slab shape independent of the device partition layout."""
    shape = list(layout.logical_shapes[term.component])
    shape[term.axis] = term.slab.low + term.slab.high
    return tuple(shape)
