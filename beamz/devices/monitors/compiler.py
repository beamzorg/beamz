"""Compile monitor specs into static packed monitor specs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any

import jax.numpy as jnp
import numpy as np

from beamz.devices._placement import (
    SnappedInterval,
    SnappedRegion,
    line_region_points,
    snap_axis_aligned_line_region_grid,
    snap_plane_region_grid,
)
from beamz.devices.monitors.monitors import (
    FieldMonitor,
    FieldRecorder,
    ModeMonitor,
    _line_normal_2d,
    _Monitor,
)
from beamz.lattice import (
    _FIELD_COMPONENTS,
    canonical_component_2d,
    common_grid_shape_3d,
    compile_yee_plane_quadrature_3d,
    component_coordinates_2d_um,
    component_coordinates_rectilinear,
    linear_interpolation_plan,
    public_component_2d,
)


def _sampling_indices(indices, *, host=False):
    # Keep wide 3D plan metadata on the host when JAX x64 is disabled. Runtime
    # samplers decode it to small per-axis coordinates before device placement.
    if host or indices.dtype == np.int64:
        indices.setflags(write=False)
        return indices
    return jnp.asarray(indices)


_Array = jnp.ndarray | np.ndarray


def _empty_array() -> np.ndarray:
    return np.frombuffer(b"", dtype=np.float32)


def _compact_sample_region(region: SnappedRegion | None) -> SnappedRegion | None:
    """Retain exact indices and plane coordinates without duplicating grid edges."""
    if region is None:
        return None
    intervals = {
        axis: SnappedInterval(
            interval.start,
            interval.stop,
            interval.step,
            physical_bounds=(interval.lower, interval.upper),
        )
        for axis, interval in region.intervals.items()
    }
    return SnappedRegion(
        region.ndim,
        region.normal_axis,
        region.plane_index,
        region.plane_coord,
        intervals,
        region.companion_index,
        region.companion_coord,
    )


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


def vector_dft_only(monitor):
    return (
        monitor.recorder_index < 0
        and not monitor.accumulate_power
        and not monitor.accumulate_frequency
        and monitor.dft_enabled
        and monitor.freq_count > 0
        and monitor.dft_point_count > 0
    )


def pack_monitor_layout(specs, *, components=None):
    """Assign contiguous real, imaginary and normalization ranges in monitor order."""
    values = weights = 0
    packed = []
    for spec in specs:
        spec = replace(
            spec,
            dft_value_offset=values,
            dft_weight_offset=weights,
            dft_packed_components=(
                spec.dft_packed_components
                if components is None
                else components.get(spec.monitor_index)
            ),
        )
        packed.append(spec)
        values, weights = spec.dft_value_slice.stop, spec.dft_weight_slice.stop
    return tuple(packed)


def dft_sizes(specs):
    return (
        (specs[-1].dft_value_slice.stop, specs[-1].dft_weight_slice.stop)
        if specs
        else (0, 0)
    )


def _monitor_normal_2d(
    monitor: _Monitor, resolution: float, snapped=None
) -> tuple[int, float]:
    snapped = snapped or monitor.get_snapped_region(dx=resolution, dy=resolution)
    line_normal = _line_normal_2d(
        getattr(monitor, "start", None),
        getattr(monitor, "end", None),
    )
    if snapped is not None:
        axis = str(snapped.normal_axis).lower()
        sign = (
            float(line_normal[1])
            if line_normal is not None and line_normal[0] == axis
            else 1.0
        )
        return {"x": 0, "y": 1}.get(axis, -1), sign
    if line_normal is None:
        return -1, 1.0
    axis, sign = line_normal
    return {"x": 0, "y": 1}.get(axis, -1), float(sign)


def _interpolate_2d(fields, component, resolution, grid, targets):
    plane = fields.plane_2d
    if grid is not None:
        coords = component_coordinates_rectilinear(
            component, grid, plane=plane, polarization=fields.polarization_2d
        )
    else:
        coords = component_coordinates_2d_um(
            component,
            fields.permittivity.shape,
            resolution,
            plane,
            fields.polarization_2d,
        )
    columns, rows = targets
    left, right, left_weight, right_weight = linear_interpolation_plan(
        coords["x"], columns
    )
    lower, upper, lower_weight, upper_weight = linear_interpolation_plan(
        coords["y"], rows
    )
    indices = np.ravel_multi_index(
        (
            np.stack((lower, lower, upper, upper), axis=1),
            np.stack((left, right, left, right), axis=1),
        ),
        getattr(fields, component).shape,
    )
    weights = np.stack(
        (
            lower_weight * left_weight,
            lower_weight * right_weight,
            upper_weight * left_weight,
            upper_weight * right_weight,
        ),
        axis=1,
    )
    return indices.astype(np.int32), weights.astype(np.float32)


def _plane_region(monitor, grid, resolution, shape):
    if grid is not None:
        return snap_plane_region_grid(
            center=monitor.center,
            size=monitor.size,
            plane_normal=monitor.plane_normal,
            grid=grid,
        )
    return monitor.get_snapped_region(
        dx=resolution, dy=resolution, dz=resolution, field_shape=shape
    )


def _span(region: SnappedRegion, axis: str):
    interval = region.axis_interval(axis)
    assert interval is not None
    return slice(interval.start, interval.stop)


def _area_targets(monitor, fields, grid, resolution):
    shape = fields.permittivity.shape
    region = _plane_region(monitor, grid, resolution, (1, *shape))
    axes = []
    for axis, count in zip(("x", "y"), reversed(shape), strict=True):
        centers = (
            grid.centers(axis)
            if grid is not None
            else (np.arange(count) + 0.5) * resolution
        )
        axes.append(centers[_span(region, axis)])
    columns, rows = np.meshgrid(*axes, indexing="xy")
    return region, (columns.ravel(), rows.ravel())


def _line_targets(monitor, grid, resolution, field_shape):
    region = (
        snap_axis_aligned_line_region_grid(monitor.start, monitor.end, grid)
        if grid is not None
        else None
    )
    if region is None:
        return None, monitor._line_sample_coords_2d(
            resolution, resolution, field_shape=field_shape
        )
    tangent = "y" if region.normal_axis == "x" else "x"
    assert grid is not None
    centers = grid.centers(tangent)[_span(region, tangent)]
    fixed = np.full(centers.shape, float(region.plane_coord))
    return region, (fixed, centers) if tangent == "y" else (centers, fixed)


def _point_plan(points, shape):
    coordinates = np.asarray(points, dtype=np.int32).reshape(-1, 2)[:, ::-1]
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
        shape = common_grid_shape_3d(fields)
        region = _plane_region(monitor, grid, resolution, shape)
        plane = compile_yee_plane_quadrature_3d(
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
        region, targets = _line_targets(
            monitor, grid, resolution, fields.permittivity.shape if recorder else None
        )
        axis, sign = _monitor_normal_2d(monitor, resolution, region)
        tangent = "y" if axis == 0 else "x"
        geometry = dict(normal_axis=axis, normal_sign=sign, power_scale=resolution)
        if region is not None:
            geometry.update(
                power_scale=1.0,
                integration_weights=grid.cell_widths(tangent)[_span(region, tangent)],
            )

    if targets is not None and targets[0].size and fields.plane_2d == "xy":
        count = len(targets[0])
        plans = {
            name: _interpolate_2d(fields, name, resolution, grid, targets)
            for name in components
        }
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
        plans = {
            name: _point_plan(points, getattr(fields, name).shape)
            for name in components
        }
    geometry["sample_region"] = None if recorder else _compact_sample_region(region)
    return plans, (count,), geometry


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

    def static_array(value, dtype=np.float32):
        if not host:
            return jnp.asarray(value, dtype=dtype)
        array = np.asarray(value, dtype=dtype)
        array.setflags(write=False)
        return array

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
        common: dict[str, Any] = dict(
            name=monitor.name or f"monitor_{index}",
            monitor_index=index,
            record_interval=monitor.interval,
        )
        recorder = isinstance(monitor, FieldRecorder)
        components = (
            monitor.components
            if recorder
            else getattr(monitor, "dft_components", _FIELD_COMPONENTS)
        )
        signs = (1.0,) * len(components)
        if not is_3d:
            canonical = []
            for component in components:
                name = canonical_component_2d(component, plane_2d, polarization_2d)
                if name is not None:
                    canonical.append(name)
                elif recorder:
                    raise ValueError(
                        f"FieldRecorder component {component!r} is inactive for the {plane_2d!r} 2D plane."
                    )
            components = tuple(canonical)
            signs = tuple(
                public_component_2d(name, plane_2d, polarization_2d)[1]
                for name in components
            )

        if recorder and monitor.region == "domain":
            shapes = tuple(fields.component_shapes[name] for name in components)
            gathers = ((_empty_array(), _empty_array()),) * len(components)
            region = None
        else:
            plans, shape, geometry = _compile_sampling(
                monitor, fields, components, grid, padded_shapes, plane_2d
            )
            gathers_by_name = {
                name: (_sampling_indices(indices, host=host), static_array(weights))
                for name, (indices, weights) in plans.items()
            }
            if not recorder:
                count = prod(shape)
                inactive = tuple(
                    np.broadcast_to(dtype(0), (count, 1))
                    if host
                    else jnp.zeros((count, 1), dtype=dtype)
                    for dtype in (np.int32, np.float32)
                )
                indices, weights = zip(
                    *(
                        gathers_by_name.get(name, inactive)
                        for name in _FIELD_COMPONENTS
                    ),
                    strict=True,
                )
                geometry["integration_weights"] = static_array(
                    geometry.get("integration_weights", ())
                )
                specs.append(
                    CompiledMonitorSpec(
                        **common,
                        **geometry,
                        freq_count=monitor.freqs.size,
                        freq_hz=static_array(monitor.freqs),
                        dft_enabled=True,
                        dft_record_interval=monitor.interval,
                        dft_point_count=count,
                        dft_component_mask=static_array(
                            [name in components for name in _FIELD_COMPONENTS]
                        ),
                        dft_flat_idx=indices,
                        dft_weights=weights,
                    )
                )
                continue
            shapes = (shape,) * len(components)
            gathers = tuple(gathers_by_name[name] for name in components)
            region = geometry["sample_region"]

        indices, weights = zip(*gathers, strict=True)
        specs.append(
            CompiledMonitorSpec(
                **common,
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
                sample_region=region,
            )
        )
        recorder_index += 1
        buffer_index += len(components)
    return pack_monitor_layout(specs)
