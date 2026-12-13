"""Video export helpers for recorded time-domain fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from beamz import lattice
from beamz.analysis._coordinates import _axis_extent as _axis_extent
from beamz.analysis._coordinates import (
    _field_coordinates,
    _image_extent_um,
    _monitor_plane_edges,
)
from beamz.analysis._coordinates import (
    monitor_plane_coordinates_3d as monitor_plane_coordinates_3d,
)
from beamz.simulation.results import MonitorResults, SimulationResults

_UM = 1e-6


@dataclass(frozen=True, slots=True)
class _VideoData:
    frames: np.ndarray
    times: np.ndarray
    extent: tuple[float, float, float, float]
    horizontal: str
    vertical: str
    slice_label: str | None = None


def _mpl_types():
    from matplotlib import pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import LinearSegmentedColormap

    return plt, FFMpegWriter, LinearSegmentedColormap


def _resolve_cmap(cmap: Any, linear_segmented_colormap):
    if cmap != "twilight_zero":
        return cmap
    colors = [
        (1.0, 1.0, 1.0),
        (0.2, 0.3, 0.8),
        (0.1, 0.1, 0.5),
        (0.1, 0.1, 0.1),
        (0.5, 0.1, 0.1),
        (0.8, 0.3, 0.2),
        (1.0, 1.0, 1.0),
    ]
    return linear_segmented_colormap.from_list("twilight_zero", colors, N=256)


def _select_recording(results, *, monitor_name, field) -> MonitorResults:
    if not isinstance(results, SimulationResults):
        raise TypeError("save_field_video requires SimulationResults.")
    if monitor_name is not None:
        try:
            recording = results.monitor(str(monitor_name))
        except KeyError as exc:
            raise ValueError(f"Unknown monitor {monitor_name!r}.") from exc
        if field not in recording.fields:
            raise ValueError(
                f"Monitor {monitor_name!r} did not record {field!r}; "
                f"available fields: {sorted(recording.fields)}."
            )
        return recording

    monitors = results.monitors
    matches = [item for item in monitors.values() if field in item.fields]
    if not matches:
        available = {
            name: sorted(item.fields) for name, item in monitors.items() if item.fields
        }
        raise ValueError(
            f"No recorder contains field {field!r}; available fields: {available}."
        )
    if len(matches) > 1:
        names = [str(recording.monitor.name) for recording in matches]
        raise ValueError(
            f"Multiple recorders contain {field!r}: {names}; pass monitor_name."
        )
    return matches[0]


def _video_data(results, recording, *, field, plane, index):
    metadata = results.metadata
    frames = np.asarray(recording.fields[field])
    times = np.asarray(recording.field_times, dtype=float)
    if frames.shape[0] != times.size or times.size == 0:
        raise RuntimeError(
            f"Recorder {recording.monitor.name!r} has no complete {field!r} frames."
        )

    monitor = recording.monitor
    if getattr(monitor, "region", "domain") == "slice":
        if not metadata.is_3d or frames.ndim != 3:
            raise ValueError(
                "save_field_video requires two-dimensional image frames; "
                "a 2D line recorder cannot be exported as a field video."
            )
        normal = monitor.plane_normal
        vertical, horizontal = lattice.plane_axes_3d(normal)
        origin = metadata.coordinate_offset
        region, shape, x_edges, y_edges = _monitor_plane_edges(
            metadata, monitor, recording.sample_region, origin
        )
        if frames.shape[1:] != shape:
            raise ValueError(
                f"Recorded {field!r} frame shape {frames.shape[1:]} does not match "
                f"the monitor plane {shape}."
            )
        position = (region.plane_coord - origin["xyz".index(normal)]) / _UM
        bounds = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1])
        return _VideoData(
            frames, times, bounds, horizontal, vertical, f"{normal}={position:.3g} um"
        )

    dim = 3 if metadata.is_3d else 2
    if frames.ndim != dim + 1:
        raise ValueError(
            f"Full-domain {dim}D frames must have rank {dim + 1}, got {frames.shape}."
        )
    shape = frames.shape[1:]
    if metadata.is_3d:
        normal = str(plane).lower()
        if normal not in ("x", "y", "z"):
            raise ValueError("plane must be 'x', 'y', or 'z'.")
        # A basic slice keeps a view into the recording, even for strided planes.
        planes = np.moveaxis(frames, "zyx".index(normal) + 1, 0)
        size = len(planes)
        selected = size // 2 if index is None else int(index)
        if not -size <= selected < size:
            raise IndexError(
                f"index {selected} is outside the {normal} axis with length {size}."
            )
        selected %= size
        frames = planes[selected]
        vertical, horizontal = lattice.plane_axes_3d(normal)
    else:
        horizontal, vertical = metadata.plane_2d

    coordinates = _field_coordinates(metadata, field, shape)
    bounds = _image_extent_um(
        coordinates, horizontal, vertical, resolution=metadata.resolution
    )
    label = (
        f"{normal}={coordinates[normal][selected] / _UM:.3g} um"
        if metadata.is_3d
        else None
    )
    return _VideoData(frames, times, bounds, horizontal, vertical, label)


def _color_limits(frames, cmap_limits, *, vmin, vmax):
    message = "cmap_limits must be 'dynamic', 'global', or a (vmin, vmax) pair."
    explicit = vmin is not None or vmax is not None
    if cmap_limits is None or isinstance(cmap_limits, str):
        if cmap_limits is None or cmap_limits.lower() == "dynamic":
            return vmin, vmax, True
        if cmap_limits.lower() not in {"max", "global", "global_max", "field_max"}:
            raise ValueError(message)
        if explicit:
            raise ValueError("Use either cmap_limits='global' or vmin/vmax, not both.")
        # Bound peak temporary storage to one frame for full-domain recordings.
        peaks = [np.fmax.reduce(np.abs(frame), axis=None) for frame in frames]
        limit = float(np.nanmax(peaks))
        if not 0 < limit < np.inf:
            limit = 1.0
        return -limit, limit, False
    if explicit:
        raise ValueError("Use either cmap_limits or vmin/vmax, not both.")
    try:
        low, high = cmap_limits
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    return (
        None if low is None else float(low),
        None if high is None else float(high),
        False,
    )


def _dynamic_limits(frame, *, vmin, vmax):
    finite = np.asarray(frame)[np.isfinite(frame)]
    if finite.size == 0:
        return (-1.0 if vmin is None else vmin, 1.0 if vmax is None else vmax)
    low = float(np.min(finite)) if vmin is None else float(vmin)
    high = float(np.max(finite)) if vmax is None else float(vmax)
    if low == high:
        margin = max(abs(low) * 1e-6, 1e-12)
        low, high = low - margin, high + margin
    return low, high


def _format_time(value):
    magnitude = abs(float(value))
    for limit, scale, unit in (
        (1e-12, 1e15, "fs"),
        (1e-9, 1e12, "ps"),
        (1e-6, 1e9, "ns"),
    ):
        if magnitude < limit:
            return f"{value * scale:.2f} {unit}"
    return f"{value:.3g} s"


def _set_even_pixel_canvas(fig, dpi):
    """Size a figure so raw RGBA frames have stable, even pixel dimensions."""
    size = np.asarray(fig.get_size_inches(), dtype=float)
    pixels = np.maximum(2, np.rint(size * float(dpi)).astype(int))
    pixels += pixels % 2
    # Move toward +inf so Matplotlib's integer conversion cannot turn an exact
    # quotient such as 826 / 150 back into 825 through floating-point roundoff.
    inches = np.nextafter(pixels.astype(float) / float(dpi), np.inf)
    fig.set_size_inches(inches, forward=True)
    return int(pixels[0]), int(pixels[1])


def save_field_video(
    results,
    filename,
    *,
    monitor_name=None,
    field="Ez",
    fps=30,
    dpi=150,
    cmap="twilight_zero",
    cmap_limits="dynamic",
    clean_visualization=False,
    interpolation="bicubic",
    vmin=None,
    vmax=None,
    plane="z",
    index=None,
    colorbar=True,
):
    """Save recorded time-domain fields from simulation results as an MP4 video.

    Parameters
    ----------
    results : SimulationResults
        Completed results containing at least one ``FieldRecorder`` acquisition.
    filename : path-like
        Destination video path. FFmpeg determines the container from its suffix.
    monitor_name : str, optional
        Recorder to export. Omit it when exactly one recorder contains ``field``.
    field : str, default="Ez"
        Recorded electric or magnetic field component.
    fps : int, default=30
        Encoded frames per second.
    dpi : int, default=150
        Output figure resolution.
    cmap : str or Colormap, default="twilight_zero"
        Matplotlib colormap. ``"twilight_zero"`` restores BeamZ's historical map.
    cmap_limits : {"dynamic", "global"} or pair, default="dynamic"
        Per-frame scaling, one symmetric global scale, or explicit limits.
    clean_visualization : bool, default=False
        Remove axes, title, and colorbar for a field-only video.
    interpolation : str, default="bicubic"
        Matplotlib image interpolation method.
    vmin, vmax : float, optional
        Explicit limits used with dynamic scaling. Do not combine with a limit pair
        or ``cmap_limits="global"``.
    plane : {"x", "y", "z"}, default="z"
        Slice normal for a full-domain 3D recorder. Ignored for 2D recordings and
        recorder planes.
    index : int, optional
        Slice index for a full-domain 3D recorder. The centered slice is the default.
    colorbar : bool, default=True
        Include a field-amplitude colorbar unless ``clean_visualization`` is true.

    Returns
    -------
    pathlib.Path
        The destination path after all frames have been written.
    """
    fps, dpi = int(fps), int(dpi)
    if fps <= 0 or dpi <= 0:
        raise ValueError("fps and dpi must be positive integers.")
    field = str(field)
    recording = _select_recording(results, monitor_name=monitor_name, field=field)
    data = _video_data(results, recording, field=field, plane=plane, index=index)
    low, high, dynamic = _color_limits(data.frames, cmap_limits, vmin=vmin, vmax=vmax)
    if dynamic:
        low, high = _dynamic_limits(data.frames[0], vmin=low, vmax=high)

    plt, writer_type, linear_segmented_colormap = _mpl_types()
    if hasattr(writer_type, "isAvailable") and not writer_type.isAvailable():
        raise RuntimeError("Saving a field video requires FFmpeg to be installed.")
    output = Path(filename)
    if clean_visualization:
        x0, x1, y0, y1 = data.extent
        epsilon = np.finfo(float).eps
        width = 6.0 * max(x1 - x0, epsilon) / max(y1 - y0, epsilon)
        fig = plt.figure(figsize=(width, 6.0))
        ax = fig.add_axes([0, 0, 1, 1])
    else:
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
    image = ax.imshow(
        data.frames[0],
        origin="lower",
        extent=data.extent,
        cmap=_resolve_cmap(cmap, linear_segmented_colormap),
        interpolation=interpolation,
        vmin=low,
        vmax=high,
        aspect="equal",
    )
    ax.set_xlim(*data.extent[:2])
    ax.set_ylim(*data.extent[2:])
    ax.margins(0.0)
    if clean_visualization:
        ax.set_axis_off()
    else:
        ax.set_xlabel(f"{data.horizontal} (um)")
        ax.set_ylabel(f"{data.vertical} (um)")
        if colorbar:
            units = "V/m" if field.startswith("E") else "A/m"
            fig.colorbar(image, ax=ax, label=f"{field} ({units})")
        fig.tight_layout()

    # Own the raw-frame dimensions before opening FFmpeg. Matplotlib's special
    # codec="h264" resizing differs across versions and can declare one height while
    # emitting another, which makes consecutive raw frames appear to slide vertically.
    _set_even_pixel_canvas(fig, dpi)
    writer = writer_type(
        fps=fps,
        # libx264 avoids Matplotlib's codec="h264" canvas adjustment while producing
        # the same H.264 bitstream. The pad remains a harmless encoder-side safeguard.
        codec="libx264",
        bitrate=5000,
        extra_args=[
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
        ],
    )
    location = "" if data.slice_label is None else f", {data.slice_label}"
    try:
        with writer.saving(fig, str(output), dpi=dpi):
            for time, frame in zip(data.times, data.frames, strict=True):
                image.set_data(frame)
                if dynamic:
                    image.set_clim(*_dynamic_limits(frame, vmin=vmin, vmax=vmax))
                if not clean_visualization:
                    ax.set_title(f"{field} at t = {_format_time(time)}{location}")
                writer.grab_frame()
    finally:
        plt.close(fig)
    return output


__all__ = ["save_field_video"]
