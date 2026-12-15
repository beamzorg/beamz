"""Compile monitor specs into static packed monitor specs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any

import jax.numpy as jnp
import numpy as np

from beamz import lattice
from beamz.devices._placement import (
    SnappedRegion,
    _monitor_plane,
    line_region_points,
    snap_axis_aligned_line_region_grid,
)
from beamz.devices.monitors.monitors import (
    FieldMonitor,
    FieldRecorder,
    ModeMonitor,
    _line_normal_2d,
    _Monitor,
)

_Array = jnp.ndarray | np.ndarray


def _empty_array() -> np.ndarray:
    return np.frombuffer(b"", dtype=np.float32)


def _compact_sample_region(region: SnappedRegion | None) -> SnappedRegion | None:
    """Retain exact indices and plane coordinates without duplicating grid edges."""
    if region is None:
        return None
    intervals = {
        axis: replace(v, edges=None, physical_bounds=(v.lower, v.upper))
        for axis, v in region.intervals.items()
    }
    return replace(region, intervals=intervals)


@dataclass(frozen=True, kw_only=True)
class CompiledMonitorSpec:
    """Canonical spatial sampling, reduction, and accumulation plan."""

    name: str
    monitor_index: int
    record_interval: int
    accumulate_power: bool = False
    power_scale: float = 0.0
    normal_axis: int = -1
    normal_sign: float = 1.0
    accumulate_frequency: bool = False
    freq_record_interval: int = 1
    freq_count: int = 0
    freq_hz: _Array = field(default_factory=_empty_array)
    freq_rot_re: _Array = field(default_factory=_empty_array)
    freq_rot_im: _Array = field(default_factory=_empty_array)
    dft_enabled: bool = False
    dft_record_interval: int = 1
    dft_t_start: float = 0.0
    dft_t_end: float = np.inf
    dft_window_code: int = 0  # 0=rect, 1=hann
    dft_normalization_code: int = 0  # 0=native, 1=physical
    dft_length_unit: float = 1e-6
    dft_point_count: int = 0
    dft_value_offset: int = 0
    dft_packed_components: tuple[int, ...] | None = None
    dft_weight_offset: int = 0
    dft_component_mask: _Array = field(default_factory=_empty_array)
    sample_flat_idx: tuple[_Array, ...] = ()
    sample_weights: tuple[_Array, ...] = ()
    dft_flat_idx: tuple[_Array, ...] = ()
    dft_weights: tuple[_Array, ...] = ()
    integration_weights: _Array = field(default_factory=_empty_array)
    recorder_index: int = -1
    components: tuple[str, ...] = ()
    canonical_components: tuple[str, ...] = ()
    component_signs: tuple[float, ...] = ()
    field_buffer_indices: tuple[int, ...] = ()
    field_shapes: tuple[tuple[int, ...], ...] = ()
    field_interp_flat_idx: tuple[_Array, ...] = ()
    field_interp_weights: tuple[_Array, ...] = ()
    sample_region: SnappedRegion | None = None

    @property
    def dft_shape(self):
        packed = self.dft_packed_components
        return (
            6 if packed is None else len(packed),
            self.freq_count,
            self.dft_point_count,
        )

    @property
    def dft_value_slice(self):
        return slice(
            self.dft_value_offset, self.dft_value_offset + prod(self.dft_shape)
        )

    @property
    def dft_weight_slice(self):
        return slice(self.dft_weight_offset, self.dft_weight_offset + self.freq_count)

    def dft_view(self, arena):
        return arena[self.dft_value_slice].reshape(self.dft_shape)

    def complex_dft(self, state):
        values = self.dft_value_slice
        return (state.dft_vec_re[values] + 1j * state.dft_vec_im[values]).reshape(
            self.dft_shape
        )


def _has_dft(monitor):
    return (
        monitor.dft_enabled and monitor.freq_count > 0 and monitor.dft_point_count > 0
    )


def vector_dft_only(monitor):
    return (
        monitor.recorder_index < 0
        and not monitor.accumulate_power
        and not monitor.accumulate_frequency
        and _has_dft(monitor)
    )


def _dft_offsets(specs) -> dict[str, Any]:
    values, weights = dft_sizes(specs)
    return dict(dft_value_offset=values, dft_weight_offset=weights)


def pack_monitor_layout(specs, *, components=None):
    """Assign contiguous real, imaginary and normalization ranges in monitor order."""
    packed = []
    for spec in specs:
        offsets = _dft_offsets(packed)
        if components is not None:
            offsets["dft_packed_components"] = components.get(spec.monitor_index)
        packed.append(replace(spec, **offsets))
    return tuple(packed)


def _compact_dft(program):
    """Keep only measured lanes in a private run, preserving public checkpoints."""
    components = {
        m.monitor_index: tuple(
            map(int, np.flatnonzero(np.asarray(m.dft_component_mask) > 0))
        )
        for m in program.monitors
        if _has_dft(m)
    }
    if not all(components.values()) or all(len(c) == 6 for c in components.values()):
        return program
    return replace(
        program, monitors=pack_monitor_layout(program.monitors, components=components)
    )


def dft_sizes(specs):
    return (
        (specs[-1].dft_value_slice.stop, specs[-1].dft_weight_slice.stop)
        if specs
        else (0, 0)
    )


def _interpolate_2d(fields, components, grid, targets):
    """Reuse each Yee axis search across fields with the same offset."""
    cached = {}
    x, y = targets

    def neighbors(axis, offset, target):
        key = axis, offset
        if key not in cached:
            i, j, a, b = lattice._axis_plan(
                offset, axis, fields.permittivity.shape, fields.resolution, grid, target
            )
            if axis == "x":
                pairs = (i, j, i, j), (a, b, a, b)
            else:
                pairs = (i, i, j, j), (a, a, b, b)
            cached[key] = tuple(
                np.array(p).T.copy().reshape(*target.shape, 4) for p in pairs
            )
        return cached[key]

    plans = {}
    for name in components:
        offsets = lattice.component_axis_offsets_3d(name)
        # Broadcast only at the final gather, keeping left and right adjacent.
        cols, wx = neighbors("x", offsets["x"], x)
        rows, wy = neighbors("y", offsets["y"], y)
        indices = np.ravel_multi_index(
            (rows, cols), getattr(fields, name).shape
        ).astype(np.int32)
        plans[name] = indices.reshape(-1, 4), (wy * wx).reshape(-1, 4)
    return plans


def _area_targets(monitor, fields, grid, resolution):
    shape = fields.permittivity.shape
    region = _monitor_plane(monitor, grid, resolution, (1, *shape))
    x, y = (
        lattice._axis_samples_m(
            0.5, axis, shape, resolution, grid, region.intervals[axis].as_slice()
        )
        for axis in "xy"
    )
    return region, (x[None, :], y[:, None])


def _point_plan(coordinates: np.ndarray, shape: tuple):
    valid = np.all((coordinates >= 0) & (coordinates < shape), axis=1)
    indices = np.ravel_multi_index(coordinates.T, shape, mode="clip")
    return np.asarray(indices, dtype=np.int32).reshape(-1, 1), valid[:, None].astype(
        np.float32
    )


def _compile_sampling(
    monitor, fields, components, grid, padded_shapes, plane_2d
) -> tuple[
    Mapping[str, tuple[np.ndarray, np.ndarray]], tuple[int, ...], dict[str, Any]
]:
    """Share placement and weighted gathers between recorders and DFT monitors."""
    resolution = fields.resolution
    if fields.permittivity.ndim == 3:
        shape = lattice.common_grid_shape_3d(fields)
        region = _monitor_plane(monitor, grid, resolution, shape)
        plane = lattice.compile_yee_plane_quadrature_3d(
            center=monitor.center,
            size=monitor.size,
            normal_axis=monitor.plane_normal,
            region=region,
            resolution=resolution,
            grid_shape=shape,
            component_shapes=padded_shapes,
            grid=grid,
            components=components,
        )
        return (
            plane.plans,
            tuple(axis.size for axis in plane.coordinates),
            dict(
                sample_region=_compact_sample_region(region),
                power_scale=plane.sample_area,
                normal_axis=plane.normal_axis,
                integration_weights=plane.integration_weights,
            ),
        )

    recorder = isinstance(monitor, FieldRecorder)
    geometry: dict[str, Any]
    if (
        isinstance(monitor, FieldMonitor)
        and all(extent > 0 for extent in monitor.size[:2])
        and monitor.size[2] == 0
    ):
        if plane_2d != "xy":
            raise ValueError("Planar 2D FieldMonitor sampling requires the xy plane.")
        grid = fields.geometry
        region, targets = _area_targets(monitor, fields, grid, resolution)
        geometry = dict(normal_axis=2, power_scale=1.0)
    else:
        start, end = monitor.start, monitor.end
        axis, sign = _line_normal_2d(start, end) or ("", 1.0)
        region = (
            None
            if grid is None
            else snap_axis_aligned_line_region_grid(start, end, grid)
        )
        geometry = dict(power_scale=resolution)
        if region is None:
            targets = (
                monitor._line_sample_coords_2d(
                    resolution, resolution, fields.permittivity.shape, compact=True
                )
                if recorder
                else None
            )
        else:
            assert grid is not None
            if axis != region.normal_axis:
                axis, sign = region.normal_axis, 1.0
            tangent = "y" if axis == "x" else "x"
            span = region.intervals[tangent].as_slice()
            edges = grid.axis_edges(tangent)[span.start : span.stop + 1]
            centers = 0.5 * (edges[:-1] + edges[1:])
            fixed = np.array([region.plane_coord])
            targets = (fixed, centers) if axis == "x" else (centers, fixed)
            geometry.update(power_scale=1.0, integration_weights=np.diff(edges))
        geometry.update(normal_axis={"x": 0, "y": 1}.get(axis, -1), normal_sign=sign)

    if targets is not None and targets[0].size and fields.plane_2d == "xy":
        count = np.broadcast(*targets).size
        plans = _interpolate_2d(fields, components, grid, targets)
    else:
        if recorder:
            raise ValueError(
                "A 2D FieldRecorder slice must be a non-empty axis-aligned line."
            )
        points = (
            line_region_points(region)
            if region is not None
            else monitor.get_grid_points_2d(resolution, resolution)
        )
        count = len(points)
        coordinates = np.asarray(points, dtype=np.int32).reshape(-1, 2)[:, ::-1]
        plans = {
            name: _point_plan(coordinates, getattr(fields, name).shape)
            for name in components
        }
    geometry["sample_region"] = None if recorder else _compact_sample_region(region)
    return plans, (count,), geometry


def _static_array(array, host):
    if host:
        array.setflags(write=False)
        return array
    return jnp.asarray(array)


def _sampling_indices(indices, *, host=False):
    """Keep global flat indices on the host when JAX could narrow them to int32."""
    return _static_array(indices, host or indices.dtype == np.int64)


def compile_monitor_specs(
    monitors: tuple[_Monitor, ...],
    fields,
    padded_shapes: Mapping[str, tuple[int, ...]],
    plane_2d: str,
    *,
    host=False,
) -> tuple[CompiledMonitorSpec, ...]:
    """Resolve monitor geometry once, then assign DFT or recorder storage."""
    if not monitors:
        return ()

    def static_float(value):
        return _static_array(np.asarray(value, dtype=np.float32), host)

    is_3d = fields.permittivity.ndim == 3
    polarization_2d = fields.polarization_2d
    grid = fields.geometry
    axes = ("x", "y", "z") if is_3d else ("x", "y")
    if (
        grid is not None
        and grid.metric_kind_for(axes) == "isotropic_uniform"
        and grid.origin == (0.0, 0.0, 0.0)
    ):
        grid = None

    specs = []
    recorder_index = buffer_index = 0
    for index, monitor in enumerate(monitors):
        if not isinstance(monitor, _Monitor):
            raise TypeError(f"Unsupported monitor object {type(monitor).__name__!s}.")
        if (
            not is_3d
            and isinstance(monitor, ModeMonitor)
            and monitor.mode_spec.polarization not in {None, polarization_2d}
        ):
            raise ValueError(
                f"ModeMonitor polarization {monitor.mode_spec.polarization!r} does "
                f"not match the Simulation polarization {polarization_2d!r}."
            )
        recorder = isinstance(monitor, FieldRecorder)
        components = (
            monitor.components
            if recorder
            else getattr(monitor, "dft_components", lattice._FIELD_COMPONENTS)
        )
        if not is_3d:
            canonical = []
            for component in components:
                name = lattice.canonical_component_2d(
                    component, plane_2d, polarization_2d
                )
                if name is not None:
                    canonical.append(name)
                elif recorder:
                    raise ValueError(
                        f"FieldRecorder component {component!r} is inactive for the {plane_2d!r} 2D plane."
                    )
            components = tuple(canonical)

        options = _dft_offsets(specs)
        if recorder and monitor.region == "domain":
            shapes = tuple(fields.component_shapes[name] for name in components)
            indices = weights = (_empty_array(),) * len(components)
        else:
            plans, shape, geometry = _compile_sampling(
                monitor, fields, components, grid, padded_shapes, plane_2d
            )
            order = components if recorder else lattice._FIELD_COMPONENTS
            gathers = {
                name: (_sampling_indices(idx, host=host), static_float(w))
                for name, (idx, w) in plans.items()
            }
            if len(gathers) < len(order):
                empty = (prod(shape), 1)
                broadcast = np.broadcast_to if host else jnp.broadcast_to
                zeros = broadcast(np.int32(0), empty), broadcast(np.float32(0), empty)
                gathers.update(dict.fromkeys(set(order) - gathers.keys(), zeros))
            indices, weights = zip(*(gathers[name] for name in order), strict=True)
            if recorder:
                options["sample_region"] = geometry["sample_region"]
                shapes = (shape,) * len(components)
            else:
                options.update(geometry)
                options.update(
                    integration_weights=static_float(
                        geometry.get("integration_weights", ())
                    ),
                    freq_count=monitor.freqs.size,
                    freq_hz=static_float(monitor.freqs),
                    dft_enabled=True,
                    dft_record_interval=monitor.interval,
                    dft_point_count=prod(shape),
                    dft_component_mask=static_float(
                        [name in components for name in order]
                    ),
                    dft_flat_idx=indices,
                    dft_weights=weights,
                )

        if recorder:
            signs = tuple(
                1.0
                if is_3d
                else lattice.public_component_2d(name, plane_2d, polarization_2d)[1]
                for name in components
            )
            options.update(
                recorder_index=recorder_index,
                components=monitor.components,
                canonical_components=components,
                component_signs=signs,
                field_buffer_indices=tuple(
                    range(buffer_index, buffer_index + len(components))
                ),
                field_shapes=shapes,
                field_interp_flat_idx=indices,
                field_interp_weights=weights,
            )
            recorder_index += 1
            buffer_index += len(components)
        specs.append(
            CompiledMonitorSpec(
                name=monitor.name or f"monitor_{index}",
                monitor_index=index,
                record_interval=monitor.interval,
                **options,
            )
        )
    return tuple(specs)
