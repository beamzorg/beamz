"""Geometry and phase helpers for modal projection."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from beamz.analysis._coordinates import _component_coordinates
from beamz.analysis.data import AnalysisData, static_fields
from beamz.const import LIGHT_SPEED, µm
from beamz.design.grid import Axis
from beamz.devices._placement import snap_plane_region_grid
from beamz.lattice import (
    plane_axes_3d,
    yee_plane_coordinates_3d,
)


def _grid_shape(sim):
    if isinstance(sim, AnalysisData):
        return sim.coordinates.fields.grid_shape
    fields = static_fields(sim)
    shape = getattr(fields, "grid_shape", None)
    if shape is not None:
        return tuple(int(v) for v in shape)
    return tuple(int(v) for v in np.asarray(fields.permittivity).shape)


def _analysis_grid(sim):
    if isinstance(sim, AnalysisData):
        return sim.coordinates.grid
    try:
        fields = static_fields(sim)
    except TypeError:
        return None
    return getattr(fields, "geometry", None)


def _monitor_projection_phase(component, frequencies, dt):
    """Phase-align raw monitor phasors to the E-field sample time.

    BeamZ's DFT uses the phasor convention

        f(t) = Re{F exp(-i omega t)}
        F ~= 2 sum_t f(t) exp(+i omega t) / sum_t 1

    Monitors are sampled after the E update at timestamp T = t + dt. At
    that instant E is stored at T, while the leapfrog H fields are stored at
    T - dt/2. If a component is actually sampled at T + tau but accumulated
    with exp(+i omega T), the accumulator returns F exp(-i omega tau). To
    recover the common-time modal phasor F, multiply by exp(+i omega tau).
    Therefore E has tau = 0 and H has tau = -dt/2.
    """
    freq_arr = np.atleast_1d(np.asarray(frequencies, dtype=float))
    comp = str(component)
    if comp.startswith("H"):
        return np.exp(-1j * np.pi * freq_arr * float(dt))
    return np.ones_like(freq_arr, dtype=np.complex128)


def _modal_projection_spatial_phase(component, frequencies, plane_delay_s):
    """Phase-align E components from their Yee plane to the H-referenced mode.

    Mode profiles are gauged to the dominant H component, matching the
    ModeSource launch convention. After the temporal Yee correction, E
    samples still need the spatial propagation phase from the E Yee plane
    to that H reference plane.
    """
    freq_arr = np.atleast_1d(np.asarray(frequencies, dtype=float))
    comp = str(component)
    delay = float(plane_delay_s)
    if comp.startswith("E") and delay != 0.0:
        return np.exp(1j * 2.0 * np.pi * freq_arr * delay)
    return np.ones_like(freq_arr, dtype=np.complex128)


def _modal_projection_plane_delay_s(sim, spec, frequency, mode_neff):
    """Return the E-to-H modal-plane delay used by S-parameter projection."""
    if getattr(sim, "is_3d", False):
        # 3D monitors interpolate every recorded component onto the same
        # physical analysis plane. There is no remaining normal-direction
        # Yee half-cell offset to compensate during modal extraction.
        return 0.0
    freq = float(frequency)
    neff = float(np.real(np.asarray(mode_neff)))
    if (not np.isfinite(freq)) or freq <= 0.0:
        return 0.0
    if (not np.isfinite(neff)) or neff <= 0.0:
        return 0.0
    grid = _analysis_grid(sim)
    if grid is not None and grid.metric_kind_for(("x", "y")) != "isotropic_uniform":
        axis = cast(Axis, str(getattr(spec, "axis", "x")))
        center = tuple(
            float(value) for value in getattr(spec, "center", (0.0, 0.0, 0.0))
        )
        coordinate = center[{"x": 0, "y": 1, "z": 2}[axis]]
        index = int(np.argmin(np.abs(np.asarray(grid.centers(axis)) - coordinate)))
        d_axis = float(grid.cell_widths(axis)[index])
    else:
        d_axis = float(getattr(sim, "resolution", 0.0) or 0.0)
    if (not np.isfinite(d_axis)) or d_axis <= 0.0:
        return 0.0

    return 0.5 * d_axis * neff / LIGHT_SPEED


def _apply_modal_projection_spatial_phase(component, values, frequency, projection):
    phase = _modal_projection_spatial_phase(
        component,
        np.asarray([float(frequency)], dtype=float),
        float(projection.get("modal_plane_delay_s", 0.0)),
    )[0]
    return np.asarray(values, dtype=np.complex128) * phase


def _mode_components_for_port(spec):
    axis = spec.axis
    if axis not in {"x", "y", "z"}:
        raise ValueError(f"Unsupported port axis '{axis}'.")
    high, low = plane_axes_3d(axis)
    e, h = (high, low) if spec.polarization == "tm" else (low, high)
    e_comp, h_comp = "E" + e, "H" + h
    # E cross H points along the normal for cyclic permutations of xyz.
    sign = 1.0 if axis + e + h in ("xyz", "yzx", "zxy") else -1.0
    return {
        "axis": axis,
        "e_component": e_comp,
        "h_component": h_comp,
        "e_mode_index": "xyz".index(e),
        "h_mode_index": "xyz".index(h),
        "signed_flux_sign": sign,
        "projection_components": (e_comp, h_comp),
        "projection_components_3d": ("E" + low, "E" + high, "H" + low, "H" + high),
    }


def _clamp_monitor_grid_index(idx, limit):
    if isinstance(idx, slice):
        start = 0 if idx.start is None else int(idx.start)
        stop = limit if idx.stop is None else int(idx.stop)
        start = max(0, min(start, max(limit - 1, 0)))
        stop = max(start + 1, min(stop, limit))
        return slice(start, stop)
    return max(0, min(int(idx), limit - 1))


def _component_shape(sim, component):
    if isinstance(sim, AnalysisData):
        return sim.coordinates.fields.component_shapes[component]
    fields = static_fields(sim)
    shapes = getattr(fields, "component_shapes", None)
    if shapes is not None:
        return tuple(int(v) for v in shapes[component])
    return tuple(int(v) for v in np.asarray(getattr(fields, component)).shape)


def _monitor_indices(sim: Any, monitor: Any, component: str) -> tuple:
    shape = _component_shape(sim, component)
    indices = monitor.get_grid_slice_3d(*[sim.resolution] * 3, shape)
    return tuple(
        _clamp_monitor_grid_index(index, limit)
        for index, limit in zip(indices, shape, strict=True)
    )


def _indexed_coordinates(
    sim: Any, component: str, index: tuple, axis: str, grid: Any
) -> tuple[np.ndarray, np.ndarray]:
    coords = _component_coordinates(
        component, _grid_shape(sim), float(sim.resolution / µm), grid
    )
    first, second = plane_axes_3d(axis)

    def samples(name: str) -> np.ndarray:
        values = coords[name][index["zyx".index(name)]]
        return np.asarray(values, dtype=float).ravel()

    return samples(first), samples(second)


def _monitor_analysis_plane_3d(
    sim,
    monitor,
    axis: str,
    component: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve canonical samples, or crop raw Yee planes to their common support."""
    grid = _analysis_grid(sim)
    step = sim.resolution
    method = getattr(monitor, "get_analysis_plane_coords_3d", None)
    if grid is not None and grid.metric_kind != "isotropic_uniform":
        snapped = snap_plane_region_grid(
            center=monitor.center, size=monitor.size, plane_normal=axis, grid=grid
        )
        a, b = yee_plane_coordinates_3d(
            monitor.center, monitor.size, axis, snapped, grid=grid
        )
    elif callable(method):
        a, b = cast(Any, method)(
            dx=step, dy=step, dz=step, field_shape=_grid_shape(sim)
        )
    else:
        indices = {
            name: _monitor_indices(sim, monitor, name)
            for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        }
        if component is None:
            snapped = monitor.get_snapped_region(
                dx=step, dy=step, dz=step, field_shape=_grid_shape(sim)
            )
            if snapped is None:
                raise ValueError(f"Monitor '{monitor.name}' has no snapped 3D region.")
            coords = []
            for name in plane_axes_3d(axis):
                span = snapped.axis_interval(name)
                if span is None:
                    raise ValueError(
                        f"Monitor '{monitor.name}' is missing tangential intervals for axis '{axis}'."
                    )
                coords.append(
                    (np.arange(span.start, span.stop, dtype=float) + 0.5) * step
                )
            a, b = coords
        else:
            a, b = _indexed_coordinates(sim, component, indices[component], axis, grid)
        # Clamped tangential slices already encode the two plane dimensions.
        lengths = [
            [s.stop - s.start for s in index if isinstance(s, slice)]
            for index in indices.values()
        ]
        a = a[: min(row[0] for row in lengths)]
        b = b[: min(row[1] for row in lengths)]
    return np.asarray(a, dtype=float), np.asarray(b, dtype=float)


def _monitor_component_plane_coords_3d(
    sim, monitor, component: str, axis: str
) -> tuple[np.ndarray, np.ndarray]:
    return _monitor_analysis_plane_3d(sim, monitor, axis, component)
