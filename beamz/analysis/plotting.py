"""Small matplotlib plotting helpers used by examples and notebooks."""

from __future__ import annotations

import colorsys
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from beamz._helpers import get_si_scale_and_label
from beamz.analysis._coordinates import monitor_plane_coordinates_3d
from beamz.analysis.data import AnalysisData, analysis_inputs, static_fields
from beamz.devices.visualization import visual_spec_from_device
from beamz.simulation.observe import source_field_amplitude_normalization

_UM = 1e-6
_AXIS_INDEX: dict[str, int] = {"z": 0, "y": 1, "x": 2}
_PLANE_AXES: dict[str, tuple[str, str]] = {
    "x": ("z", "y"),
    "y": ("z", "x"),
    "z": ("y", "x"),
}
_DESIGN_EXTENT: dict[str, str] = {
    "x": "width",
    "y": "height",
    "z": "depth",
}


@dataclass(frozen=True, slots=True)
class AxisSlice:
    """An axis-aligned 2D array plus its plotting coordinates."""

    values: np.ndarray
    normal: str
    vertical: str
    horizontal: str
    index: int
    position: float
    extent: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class FieldView:
    """Scalar display data derived from a scalar or complex field."""

    values: np.ndarray
    kind: str
    magnitude: bool
    power: bool


def _pyplot():
    import matplotlib.pyplot as plt

    return plt


def _figure_axes(ax, *, figsize):
    if ax is not None:
        return ax.figure, ax
    return _pyplot().subplots(figsize=figsize)


def _maybe_show(fig, *, show):
    if show:
        _pyplot().show()
    return fig


def _axis_labels(ax, *, width, height, x_label="x", y_label="y"):
    scale, unit = get_si_scale_and_label(max(float(width), float(height), 1e-30))
    ax.set_xlabel(f"{x_label} ({unit})")
    ax.set_ylabel(f"{y_label} ({unit})")
    ax.xaxis.set_major_formatter(lambda value, _pos: f"{value * scale:g}")
    ax.yaxis.set_major_formatter(lambda value, _pos: f"{value * scale:g}")


def _material_color(structure, index):
    explicit = getattr(structure, "color", None)
    if explicit:
        return explicit
    material = getattr(structure, "material", None)
    key = repr(
        (
            getattr(material, "permittivity", None),
            getattr(material, "permeability", None),
            getattr(material, "conductivity", None),
            index,
        )
    )
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    hue = (seed % 1000) / 1000.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.45, 0.78)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def _vertices_2d(vertices):
    return [(float(v[0]), float(v[1])) for v in vertices or ()]


def _draw_polygon(ax, structure, *, index=0, fill=True, alpha=None, edgecolor="black"):
    vertices = _vertices_2d(getattr(structure, "vertices", ()))
    if len(vertices) < 3:
        return None

    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    coords = []
    codes = []
    for path in [
        vertices,
        *[_vertices_2d(p) for p in getattr(structure, "interiors", ())],
    ]:
        if len(path) < 3:
            continue
        coords.append(path[0])
        codes.append(Path.MOVETO)
        coords.extend(path[1:])
        codes.extend([Path.LINETO] * (len(path) - 1))
        coords.append(path[0])
        codes.append(Path.CLOSEPOLY)

    facecolor = _material_color(structure, index) if fill else "none"
    patch = PathPatch(
        Path(np.asarray(coords), np.asarray(codes)),
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
        alpha=0.22
        if alpha is None and index == 0
        else (0.65 if alpha is None else alpha),
    )
    ax.add_patch(patch)
    return patch


def draw_geometry(ax, design, *, sources=(), monitors=()):
    for index, structure in enumerate(getattr(design, "structures", ())):
        _draw_polygon(ax, structure, index=index)
    for source in sources or ():
        _draw_source(ax, source)
    for monitor in monitors or ():
        _draw_monitor(ax, monitor)


def _draw_source(ax, source):
    spec = visual_spec_from_device(source)
    if spec is None:
        return None
    center = tuple(float(v) for v in spec.center[:2])
    direction = str(spec.direction or "").lower()
    size = np.asarray(spec.size, dtype=float).reshape(-1)
    width = float(np.max(np.abs(size[:2]))) if size.size else 0.25e-6
    color = "crimson"
    if direction in {"+x", "-x"}:
        x = [center[0], center[0]]
        y = [center[1] - 0.5 * width, center[1] + 0.5 * width]
    elif direction in {"+y", "-y"}:
        x = [center[0] - 0.5 * width, center[0] + 0.5 * width]
        y = [center[1], center[1]]
    else:
        from matplotlib.patches import Circle

        circle = Circle(
            (center[0], center[1]),
            radius=0.5 * width,
            fill=False,
            ec=color,
            lw=1.5,
        )
        ax.add_patch(circle)
        return circle
    (line,) = ax.plot(x, y, color=color, linewidth=2.0, solid_capstyle="round")
    return line


def _monitor_rect(spec):
    center = np.asarray(spec.center, dtype=float).reshape(-1)
    size = np.asarray(spec.size, dtype=float).reshape(-1)
    if center.size < 2 or size.size < 2:
        return None
    return (
        float(center[0] - 0.5 * abs(size[0])),
        float(center[1] - 0.5 * abs(size[1])),
        float(abs(size[0])),
        float(abs(size[1])),
    )


def _draw_monitor(ax, monitor):
    spec = visual_spec_from_device(monitor)
    if spec is None:
        return None
    if spec.kind == "monitor-line":
        style = spec.style or {}
        start = style.get("start")
        end = style.get("end")
        if start is None or end is None:
            return None
        (line,) = ax.plot(
            [float(start[0]), float(end[0])],
            [float(start[1]), float(end[1])],
            color="navy",
            linewidth=2.0,
        )
        return line

    rect = _monitor_rect(spec)
    if rect is None:
        return None
    from matplotlib.patches import Rectangle

    patch = Rectangle(
        rect[:2],
        rect[2],
        rect[3],
        facecolor="none",
        edgecolor="navy",
        linestyle="--",
        linewidth=1.5,
    )
    ax.add_patch(patch)
    return patch


def _draw_boundaries(ax, sim):
    design = sim.design
    width, height = float(design.width), float(design.height)
    for boundary in getattr(sim, "boundaries", ()) or ():
        thicknesses = _boundary_face_thicknesses(sim, boundary)
        overlay_boundaries(
            ax,
            (0.0, width, 0.0, height),
            thicknesses,
            facecolor="none",
            edgecolor="red",
            linestyle=":",
            linewidth=1.0,
            alpha=0.6,
        )


def plot_design(
    design,
    *,
    sources=None,
    monitors=None,
    ax=None,
    figsize=None,
    show=True,
    title="Design Layout",
):
    """Plot a design layout and optional source/monitor overlays."""
    if figsize is None:
        width = max(float(design.width), 1e-30)
        figsize = (6.0, max(2.0, 6.0 * float(design.height) / width))
    fig, ax = _figure_axes(ax, figsize=figsize)
    draw_geometry(ax, design, sources=sources or (), monitors=monitors or ())
    ax.set_xlim(0.0, float(design.width))
    ax.set_ylim(0.0, float(design.height))
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    _axis_labels(ax, width=design.width, height=design.height)
    fig.tight_layout()
    _maybe_show(fig, show=show)
    return fig, ax


def _index_from_position(position, *, step, count, default):
    if position is None:
        return int(default)
    idx = int(round(float(position) / max(float(step), 1e-30)))
    return int(np.clip(idx, 0, int(count) - 1))


def extract_axis_aligned_slice(
    values,
    *,
    axis,
    step,
    position=None,
    index=None,
    origin=(0.0, 0.0, 0.0),
    display_position=False,
    lengths=None,
    unit=1.0,
) -> AxisSlice:
    """Extract a 3D array plane and attach consistent display coordinates."""
    array = np.asarray(values)
    normal = str(axis).lower()
    if array.ndim != 3 or normal not in _PLANE_AXES:
        raise ValueError("Axis-aligned slices require a 3D array and x, y, or z axis.")
    axis_index = _AXIS_INDEX[normal]
    origin_by_axis: dict[str, float] = dict(
        zip(("x", "y", "z"), map(float, origin), strict=True)
    )
    absolute_position = position
    if position is not None and display_position:
        absolute_position = float(position) + origin_by_axis[normal]
    if index is None:
        index = _index_from_position(
            absolute_position,
            step=step,
            count=array.shape[axis_index],
            default=array.shape[axis_index] // 2,
        )
    index = int(np.clip(index, 0, array.shape[axis_index] - 1))
    vertical, horizontal = _PLANE_AXES[normal]
    if lengths is None:
        lengths = {
            name: array.shape[_AXIS_INDEX[name]] * float(step)
            for name in ("x", "y", "z")
        }
    extent = (
        (0.0 - origin_by_axis[horizontal]) / unit,
        (float(lengths[horizontal]) - origin_by_axis[horizontal]) / unit,
        (0.0 - origin_by_axis[vertical]) / unit,
        (float(lengths[vertical]) - origin_by_axis[vertical]) / unit,
    )
    shown_position = (
        float(position)
        if position is not None and display_position
        else index * float(step) - origin_by_axis[normal]
    )
    return AxisSlice(
        values=np.take(array, index, axis=axis_index),
        normal=normal,
        vertical=vertical,
        horizontal=horizontal,
        index=index,
        position=shown_position,
        extent=extent,
    )


def _field_view(values, *, val="real", vector=False) -> FieldView:
    """Reduce scalar or vector complex data to one plottable scalar array."""
    key = str(val or "real").lower().replace(" ", "")
    power = key in {"abs^2", "abs2", "abs_sq", "abssq", "power", "intensity"}
    magnitude = key in {"abs", "magnitude"} or power
    arrays = [np.asarray(value) for value in values] if vector else [np.asarray(values)]
    if vector:
        if not magnitude:
            raise ValueError("Derived vector fields support val='abs' or val='abs^2'.")
        reduced = np.sum([np.abs(array) ** 2 for array in arrays], axis=0)
        return FieldView(reduced if power else np.sqrt(reduced), key, True, power)
    array = arrays[0]
    transforms = {
        "real": np.real,
        "re": np.real,
        "imag": np.imag,
        "imaginary": np.imag,
        "im": np.imag,
        "abs": np.abs,
        "magnitude": np.abs,
        "phase": np.angle,
    }
    if power:
        reduced = np.abs(array) ** 2
    elif key in transforms:
        reduced = transforms[key](array)
    else:
        raise ValueError(
            "val must be one of 'real', 'imag', 'abs', 'abs^2', or 'phase'."
        )
    return FieldView(np.asarray(reduced), key, magnitude, power)


def plot_field_view(
    ax,
    values,
    *,
    val=None,
    vector=False,
    extent=None,
    cmap: Any = "RdBu",
    vmin=None,
    vmax=None,
    percentile=None,
    aspect=None,
    interpolation="nearest",
    norm=None,
    x_edges=None,
    y_edges=None,
):
    """Plot scalar or complex field data through the shared image primitive."""
    view = (
        values
        if isinstance(values, FieldView)
        else (
            _field_view(values, val="real" if val is None else val, vector=vector)
            if val is not None or vector or np.iscomplexobj(values)
            else FieldView(np.asarray(values), "scalar", False, False)
        )
    )
    array = view.values
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if percentile is not None and vmax is None:
        scale = float(np.nanpercentile(np.abs(array), float(percentile)))
        vmax = scale if np.isfinite(scale) and scale > 0.0 else 1.0
    if vmax is not None and vmin is None:
        vmin = 0.0 if view.magnitude else -float(vmax)
    if (x_edges is None) != (y_edges is None):
        raise ValueError("x_edges and y_edges must be provided together.")
    if x_edges is not None and y_edges is not None:
        x_edges = np.asarray(x_edges, dtype=float)
        y_edges = np.asarray(y_edges, dtype=float)
        if x_edges.shape != (array.shape[1] + 1,) or y_edges.shape != (
            array.shape[0] + 1,
        ):
            raise ValueError(
                "Rectilinear plot edges must have one more entry than their "
                f"field axis; got field {array.shape}, x {x_edges.shape}, "
                f"and y {y_edges.shape}."
            )
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            array,
            shading="flat",
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_aspect(aspect or ("auto" if array.shape[0] == 1 else "equal"))
    else:
        image = ax.imshow(
            array,
            origin="lower",
            extent=extent,
            cmap=cmap,
            norm=norm,
            aspect=aspect or ("auto" if array.shape[0] == 1 else "equal"),
            vmin=vmin,
            vmax=vmax,
            interpolation=interpolation,
        )
    return image, view


def _simulation_origin(sim):
    offset = getattr(sim, "coordinate_offset", None)
    if offset is not None:
        values = tuple(float(v) for v in offset)
        if len(values) == 3:
            return values
    return (0.0, 0.0, 0.0)


def _material_category_array(
    eps, *, core_permittivity=None, substrate_permittivity=None
):
    eps = np.real(np.asarray(eps))
    finite = eps[np.isfinite(eps)]
    if finite.size == 0:
        return np.zeros(eps.shape, dtype=int)
    eps_min = float(np.nanmin(finite))
    eps_max = float(np.nanmax(finite))
    if np.isclose(eps_max, eps_min):
        return np.zeros(eps.shape, dtype=int)
    if substrate_permittivity is None:
        unique = np.unique(np.round(finite, decimals=8))
        substrate_permittivity = float(unique[1]) if unique.size >= 3 else eps_min
    if core_permittivity is None:
        core_permittivity = eps_max

    sub_mid = 0.5 * (eps_min + float(substrate_permittivity))
    core_mid = 0.5 * (float(substrate_permittivity) + float(core_permittivity))
    return np.where(eps >= core_mid, 2, np.where(eps >= sub_mid, 1, 0))


def _material_cmap():
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(["#f5f5f5", "#83abc0", "#d86c96"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    return cmap, norm


# These are deliberately semantic layout colours, rather than colours sampled from
# the FDTD material grid.  A setup plot is a drawing of the design and should stay
# clean when the numerical mesh changes.
_LAYOUT_MATERIAL_COLORS = (
    "#f7fbff",  # air / lowest-index background
    "#9ecae1",  # oxide / intermediate-index material
    "#d81b60",  # silicon / highest-index material in the common SOI stack
    "#7b2cbf",
    "#f6bd60",
    "#2a9d8f",
)


def _material_display_key(material):
    """Return a stable, physically meaningful colour key for a material."""
    values = np.asarray(getattr(material, "permittivity", 1.0), dtype=float)
    values = np.real(values).reshape(-1)
    return tuple(float(value) for value in np.round(values, decimals=12))


def _material_display_value(material) -> float:
    values = np.asarray(getattr(material, "permittivity", 1.0), dtype=float)
    finite = np.real(values[np.isfinite(values)])
    return float(np.max(finite)) if finite.size else 1.0


def _layout_material_colors(design) -> dict[tuple[float, ...], str]:
    """Assign one consistent fake colour to every distinct design material."""
    materials = [getattr(design, "background", None)]
    materials.extend(
        getattr(structure, "material", None) for structure in design.structures
    )
    unique = {
        _material_display_key(material): material
        for material in materials
        if material is not None
    }
    ordered = sorted(
        unique.items(), key=lambda item: (_material_display_value(item[1]), item[0])
    )
    if len(ordered) == 1:
        palette = (_LAYOUT_MATERIAL_COLORS[0],)
    elif len(ordered) == 2:
        # A two-material SOI design normally means SiO2 + Si, whereas air + Si
        # should keep its white background.  Both should make the core prominent.
        palette = (
            (_LAYOUT_MATERIAL_COLORS[0], _LAYOUT_MATERIAL_COLORS[2])
            if _material_display_value(ordered[0][1]) <= 1.1
            else (_LAYOUT_MATERIAL_COLORS[1], _LAYOUT_MATERIAL_COLORS[2])
        )
    else:
        palette = _LAYOUT_MATERIAL_COLORS
    return {
        key: palette[index % len(palette)]
        for index, (key, _material) in enumerate(ordered)
    }


def _layout_color(material, colors) -> str:
    return colors.get(_material_display_key(material), _LAYOUT_MATERIAL_COLORS[0])


def _field_permittivity(sim):
    if isinstance(sim, AnalysisData):
        return (
            np.asarray(())
            if sim.materials is None
            else np.asarray(sim.materials.permittivity)
        )
    fields = getattr(sim, "fields", None)
    materials = getattr(fields, "materials", None)
    value = (
        getattr(materials, "permittivity", None)
        if materials is not None
        else getattr(fields, "permittivity", None)
    )
    return np.asarray(()) if value is None else np.asarray(value)


def _material_levels(sim):
    eps = _field_permittivity(sim)
    finite = np.real(eps[np.isfinite(eps)]) if eps.size else np.asarray(())
    if finite.size == 0:
        return None, None
    unique = np.unique(np.round(finite, decimals=8))
    substrate = float(unique[1]) if unique.size >= 3 else None
    core = float(unique[-1])
    return core, substrate


def _boundary_face_thicknesses(sim, boundary):
    """Resolve physical layer widths on each selected face without compiling."""
    from beamz.devices.boundaries import PML

    thickness = getattr(boundary, "thickness", 0.0)
    if thickness is not None and thickness <= 0.0:
        return {}
    if thickness is None and not isinstance(boundary, PML):
        return {}
    edges = boundary._get_edges_for_dimensionality(sim.is_3d)
    if thickness is not None:
        return {edge: float(thickness) for edge in edges}
    faces = {
        "left": ("x", False),
        "right": ("x", True),
        "bottom": ("y", False),
        "top": ("y", True),
        "front": ("z", False),
        "back": ("z", True),
    }
    widths = {}
    for edge in edges:
        axis, high = faces[edge]
        coordinates = np.asarray(sim.grid.axis_edges(axis))
        cells = min(boundary.DEFAULT_CELLS, coordinates.size - 1)
        widths[edge] = float(
            coordinates[-1] - coordinates[-1 - cells]
            if high
            else coordinates[cells] - coordinates[0]
        )
    return widths


def _pml_section_layers(sim, normal):
    """Yield PML widths in micrometres on the visible section edges."""
    from beamz.devices.boundaries import PML

    edge_map = (
        {"left": "left", "right": "right", "bottom": "bottom", "top": "top"}
        if normal == "z"
        else {"left": "left", "right": "right", "front": "bottom", "back": "top"}
    )
    visible = {}
    for boundary in getattr(sim, "boundaries", ()) or ():
        if not isinstance(boundary, PML):
            continue
        thicknesses = _boundary_face_thicknesses(sim, boundary)
        for edge, value in thicknesses.items():
            if edge in edge_map:
                section_edge = edge_map[edge]
                visible[section_edge] = max(visible.get(section_edge, 0.0), value / _UM)
    if visible:
        yield visible


def _field_eps_slice(simulation, *, plane="z", index=None, plane_position=None):
    eps = _field_permittivity(simulation)
    if eps.size == 0:
        return None
    try:
        normal = {"xy": "z", "xz": "y", "yz": "x"}.get(
            str(plane).lower(), str(plane).lower()
        )
        return extract_axis_aligned_slice(
            eps,
            axis=normal,
            step=float(simulation.resolution),
            position=plane_position,
            index=index,
        ).values
    except Exception:
        return None


def _draw_field_eps_overlay(
    ax,
    eps_slice,
    *,
    extent,
    reverse=False,
    alpha=0.2,
    core_permittivity=None,
    x_edges=None,
    y_edges=None,
):
    if eps_slice is None:
        return None
    eps_real = np.real(np.asarray(eps_slice))
    finite = eps_real[np.isfinite(eps_real)]
    if finite.size == 0:
        return None
    eps_min = float(np.nanmin(finite))
    eps_max = (
        float(core_permittivity)
        if core_permittivity is not None
        else float(np.nanmax(finite))
    )
    eps_span = max(eps_max - eps_min, 1e-5)
    eps_fraction = np.clip((eps_real - eps_min) / eps_span, 0.0, 1.0)
    eps_color = eps_fraction if reverse else 1.0 - eps_fraction
    core = eps_real >= 0.5 * eps_max
    if not np.any(core):
        return None
    rgba = np.zeros((*core.shape, 4), dtype=float)
    rgba[core, :3] = eps_color[core, None]
    rgba[core, 3] = np.clip(float(alpha), 0.0, 1.0)
    if x_edges is not None and y_edges is not None:
        overlay = ax.pcolormesh(
            x_edges,
            y_edges,
            rgba,
            shading="flat",
        )
        ax.set_aspect("equal")
        return overlay
    return ax.imshow(
        rgba,
        origin="lower",
        extent=(extent[0], extent[1], extent[2], extent[3]),
        aspect="equal",
        interpolation="nearest",
    )


def _field_display_scale_and_units(field):
    family = str(field)[:1].upper()
    if family == "E":
        return _UM, "V/um"
    if family == "H":
        return _UM, "A/um"
    return 1.0, ""


def _draw_device_slice_overlay(
    ax: Any, device: Any, *, normal: str, origin: tuple, color: str, source: bool
) -> None:
    from matplotlib.patches import Circle, Rectangle

    spec = visual_spec_from_device(device)
    if spec is None:
        return
    vertical, horizontal = _PLANE_AXES[normal]
    indices = ["xyz".index(axis) for axis in (horizontal, vertical)]
    offset = np.asarray(origin, dtype=float)[indices]
    center = np.asarray(spec.center, dtype=float)
    if (spec.style or {}).get("shape") == "circle":
        xy = center if len(center) == 2 else center[indices]
        ax.add_patch(
            Circle(
                tuple((xy - offset) / _UM),
                0.5 * spec.size[0] / _UM,
                fill=False,
                edgecolor=color,
                linewidth=2.0,
            )
        )
        return
    if len(center) < 3:
        return

    direction = str(spec.direction or "").lower()
    size = np.asarray(spec.size, dtype=float)
    axis = next((name for name in _PLANE_AXES if direction.endswith(name)), None)
    if axis is None:
        if size.size != 3 or not np.any(np.isclose(size, 0.0)):
            return
        axis = "xyz"[int(np.argmin(np.abs(size)))]
    if size.size == 2:
        size = np.insert(size, "xyz".index(axis), 0.0)

    # Work in the displayed frame for both face-on and edge-on devices.
    xy = (center[indices] - offset) / _UM
    span = size[indices] / _UM
    if axis == normal:
        ax.add_patch(
            Rectangle(
                tuple(xy - 0.5 * span),
                *span,
                facecolor=color,
                edgecolor=color,
                alpha=0.25,
                linewidth=2.0,
            )
        )
        return
    along = int(axis == vertical)
    span[along] = 0.0
    ax.plot(*np.column_stack((xy - span / 2, xy + span / 2)), color=color, lw=2.0)
    if source:
        end = xy.copy()
        end[along] += -0.55 if direction.startswith("-") else 0.55
        ax.annotate(
            "",
            xy=tuple(end),
            xytext=tuple(xy),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.0},
        )


def overlay_boundaries(
    ax, extent, thickness: float | Mapping[str, float], *, edges=None, **style
):
    """Draw PML bands from a scalar width or widths keyed by section edge."""
    from matplotlib.patches import Rectangle

    x0, x1, y0, y1 = (float(v) for v in extent)
    width = max(x1 - x0, 0.0)
    height = max(y1 - y0, 0.0)
    if width <= 0.0 or height <= 0.0:
        return ()

    names = ("left", "right", "bottom", "top")
    selected = frozenset(names if edges is None else edges)
    values = (
        thickness if isinstance(thickness, Mapping) else dict.fromkeys(names, thickness)
    )
    left, right, bottom, top = (
        min(max(float(values.get(edge, 0.0)), 0.0), 0.5 * length)
        if edge in selected
        else 0.0
        for edge, length in zip(names, (width, width, height, height), strict=True)
    )
    side_height = max(height - bottom - top, 0.0)
    specs = (
        (x0, y0 + bottom, left, side_height),
        (x1 - right, y0 + bottom, right, side_height),
        (x0, y0, width, bottom),
        (x0, y1 - top, width, top),
    )
    rectangles = tuple(
        Rectangle((x, y), w, h, **style) for x, y, w, h in specs if w and h
    )
    for rect in rectangles:
        ax.add_patch(rect)
    return rectangles


def _layout_slice(normal, position, *, design, origin) -> AxisSlice:
    """Describe a displayed design plane without quantizing it to the grid."""
    vertical, horizontal = _PLANE_AXES[normal]
    offsets = dict(zip("xyz", map(float, origin), strict=True))
    extent = tuple(
        (end - offsets[axis]) / _UM
        for axis in (horizontal, vertical)
        for end in (0.0, float(getattr(design, _DESIGN_EXTENT[axis]) or 0))
    )
    return AxisSlice(
        np.empty((0, 0)),
        normal,
        vertical,
        horizontal,
        0,
        float(position),
        cast(tuple[float, float, float, float], extent),
    )


def _structure_z_bounds(structure, design) -> tuple[float, float]:
    """Return the physical z extent used by the design rasterization bridge."""
    lower = float(getattr(structure, "z", 0.0) or 0.0)
    depth = float(getattr(structure, "depth", 0.0) or 0.0)
    if depth == 0.0:
        depth = float(design.depth)
    return lower, lower + depth


def _planar_structure_geometry(structure):
    """Build a Shapely geometry for a planar BeamZ structure when available."""
    vertices = _vertices_2d(getattr(structure, "vertices", ()))
    if len(vertices) < 3:
        return None
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    holes = [
        _vertices_2d(interior)
        for interior in getattr(structure, "interiors", ())
        if len(interior) >= 3
    ]
    geometry = Polygon(vertices, holes=holes)
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    return orient(geometry, sign=1.0) if not geometry.is_empty else None


def _geometry_parts(geometry: Any, kind: str) -> Any:
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == kind:
        yield geometry
    else:
        for child in getattr(geometry, "geoms", ()):
            yield from _geometry_parts(child, kind)


def _draw_geometry_cross_section(
    ax: Any,
    sim: Any,
    *,
    normal: str,
    position: float,
    origin: tuple,
    colors: dict,
) -> None:
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path
    from shapely.geometry import LineString, box

    from beamz.design.structures import Box, Sphere

    design = sim.design
    fixed = "xyz".index(normal)
    indices = [i for i in range(3) if i != fixed]
    offset = np.asarray(origin)[indices]
    style = dict(edgecolor="none", linewidth=0.0, antialiased=True)

    def paint(geometry: Any, color: str) -> None:
        # Projected polygons already use the two in-plane coordinates. Keep
        # each interior ring as a separate subpath so holes remain transparent.
        for polygon in _geometry_parts(geometry, "Polygon"):
            paths = [
                Path((np.asarray(r.coords)[:, :2] - offset) / _UM, closed=True)
                for r in (polygon.exterior, *polygon.interiors)
                if len(r.coords) >= 4
            ]
            if paths:
                patch = PathPatch(
                    Path.make_compound_path(*paths),
                    facecolor=color,
                    joinstyle="round",
                    **style,
                )
                ax.add_patch(patch)

    height = design.height if normal == "z" else design.depth
    paint(box(0.0, 0.0, design.width, height), _layout_color(design.background, colors))
    for structure in design.structures:
        material = getattr(structure, "material", None)
        if material is None:
            continue
        color = _layout_color(material, colors)
        if not design.is_3d:
            paint(_planar_structure_geometry(structure), color)
        elif isinstance(structure, Sphere):
            center = np.asarray(structure.center, dtype=float)
            radius2 = float(structure.radius) ** 2 - (position - center[fixed]) ** 2
            if radius2 >= 0:
                xy = tuple((center[indices] - offset) / _UM)
                ax.add_patch(
                    Circle(xy, np.sqrt(radius2) / _UM, facecolor=color, **style)
                )
        elif isinstance(structure, Box):
            lower, upper = structure.lower, structure.upper
            if lower[fixed] <= position <= upper[fixed]:
                i, j = indices
                paint(box(lower[i], lower[j], upper[i], upper[j]), color)
        else:
            geometry = _planar_structure_geometry(structure)
            if geometry is None:
                continue
            bottom, top = _structure_z_bounds(structure, design)
            if normal == "z":
                if bottom <= position <= top:
                    paint(geometry, color)
            elif bottom <= top:
                left, _, right, _ = geometry.bounds
                cut = LineString(((left, position), (right, position)))
                for part in _geometry_parts(geometry.intersection(cut), "LineString"):
                    low, _, high, _ = part.bounds
                    if high > low:
                        paint(box(low, bottom, high, top), color)


def overlay_simulation_devices(
    axes, sim, origin, *, source_markers=True, monitor_markers=True
):
    """Overlay projected sources and monitors on xy/xz slice axes."""
    for ax, normal in zip(axes, ("z", "y"), strict=True):
        _overlay_layout_devices(
            ax,
            sim,
            normal=normal,
            origin=origin,
            source_markers=source_markers,
            monitor_markers=monitor_markers,
        )


def _overlay_layout_devices(
    ax, sim, *, normal, origin, source_markers, monitor_markers
):
    """Use the same device colors and glyphs in 2D and 3D layouts."""
    groups = []
    if source_markers:
        groups.append((getattr(sim, "sources", ()), "#2ca02c", True))
    if monitor_markers:
        groups.append((getattr(sim, "monitors", ()), "#ff9800", False))
    for devices, color, source in groups:
        for device in devices:
            _draw_device_slice_overlay(
                ax, device, normal=normal, origin=origin, color=color, source=source
            )


def _overlay_layout_pml(ax, sim, *, normal, extent):
    for thicknesses in _pml_section_layers(sim, normal):
        overlay_boundaries(
            ax,
            extent,
            thicknesses,
            facecolor="#666666",
            alpha=0.22,
            hatch="///",
            edgecolor="#666666",
            linewidth=0.0,
        )


def plot_simulation_permittivity(
    sim,
    *,
    x=None,
    z=None,
    y=None,
    ax=None,
    figsize=None,
    show=True,
    source_markers=True,
    monitor_markers=True,
    colorbar=True,
    cmap="Greys",
    vmin=None,
    vmax=None,
    xlim=None,
    ylim=None,
    title="Relative permittivity",
):
    """Plot the actual material raster, including inverse-design material grids.

    Positions are in metres in the public simulation frame; display axes are
    micrometres. A 3D simulation accepts one x, y, or z slice (z=0 by default).
    """
    materials = sim._material_grid()
    eps = np.real(np.asarray(materials.permittivity))
    grid = materials.grid
    origin = _simulation_origin(sim)
    edges = {
        axis: np.asarray(grid.axis_edges(axis)) - grid.origin[index] - origin[index]
        for index, axis in enumerate(("x", "y", "z"))
    }
    selected = [
        (axis, value)
        for axis, value in (("x", x), ("y", y), ("z", z))
        if value is not None
    ]
    if len(selected) > 1:
        raise ValueError("Specify one permittivity slice, x, y, or z.")
    normal, position = selected[0] if selected else ("z", 0.0)
    if eps.ndim == 3:
        position = float(position)
        if not edges[normal][0] <= position <= edges[normal][-1]:
            raise ValueError("Permittivity slice lies outside the simulation.")
        index = np.clip(
            np.searchsorted(edges[normal], position, side="right") - 1,
            0,
            len(edges[normal]) - 2,
        )
        eps = np.take(eps, int(index), axis=_AXIS_INDEX[normal])
    elif sim.plane_2d != "xy" or normal != "z":
        raise ValueError("2D permittivity plotting currently supports the xy plane.")
    vertical, horizontal = _PLANE_AXES[normal]
    x_edges, y_edges = edges[horizontal] / _UM, edges[vertical] / _UM
    fig, ax = _figure_axes(ax, figsize=figsize or (7.0, 4.5))
    image, _ = plot_field_view(
        ax, eps, x_edges=x_edges, y_edges=y_edges, cmap=cmap, vmin=vmin, vmax=vmax
    )
    if colorbar:
        _add_field_colorbar(fig, ax, image, label="Relative permittivity")
    _overlay_layout_devices(
        ax,
        sim,
        normal=normal,
        origin=origin,
        source_markers=source_markers,
        monitor_markers=monitor_markers,
    )
    ax.set(
        xlabel=f"{horizontal} (um)",
        ylabel=f"{vertical} (um)",
        title=title,
        xlim=(x_edges[0], x_edges[-1]) if xlim is None else xlim,
        ylim=(y_edges[0], y_edges[-1]) if ylim is None else ylim,
    )
    fig.tight_layout()
    _maybe_show(fig, show=show)
    return fig, ax


def plot_simulation(
    sim,
    *,
    z=None,
    y=None,
    categorical_cross_sections=True,
    source_markers=True,
    monitor_markers=True,
    width_ratios=None,
    xlim=None,
    ylim=None,
    zlim=None,
    origin=None,
    ax=None,
    figsize=None,
    show=True,
    title="Simulation Layout",
    **_kwargs,
):
    """Plot styled 2D layouts or 3D cross sections, with axes in micrometres."""
    markers = dict(source_markers=source_markers, monitor_markers=monitor_markers)
    if not sim.is_3d:
        from beamz.lattice import (
            grid_axes_in_physical_frame_2d,
            physical_vector_to_grid_2d,
        )

        origin = _simulation_origin(sim) if origin is None else origin
        local = physical_vector_to_grid_2d(origin, sim.plane_2d)
        horizontal, vertical, normal = grid_axes_in_physical_frame_2d(sim.plane_2d)
        extent = _layout_slice("z", 0.0, design=sim.design, origin=local).extent
        fig, ax = _figure_axes(ax, figsize=figsize or (7.0, 4.5))
        if sim.material_grid is None:
            _draw_geometry_cross_section(
                ax,
                sim,
                normal="z",
                position=0.0,
                origin=local,
                colors=_layout_material_colors(sim.design),
            )
        else:
            materials = sim._material_grid()
            grid = materials.grid
            x_edges, y_edges = (
                (np.asarray(grid.axis_edges(axis)) - grid.origin[i] - local[i]) / _UM
                for i, axis in enumerate("xy")
            )
            cmap, norm = _material_cmap()
            plot_field_view(
                ax,
                _material_category_array(materials.permittivity),
                x_edges=x_edges,
                y_edges=y_edges,
                cmap=cmap,
                norm=norm,
            )
        _overlay_layout_pml(ax, sim, normal="z", extent=extent)
        _overlay_layout_devices(ax, sim, normal=normal, origin=origin, **markers)
        ax.set(
            title=title,
            xlabel=f"{horizontal} (um)",
            ylabel=f"{vertical} (um)",
            xlim=extent[:2] if xlim is None else xlim,
            ylim=extent[2:] if ylim is None else ylim,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.grid(False)
        fig.tight_layout()
        return _maybe_show(fig, show=show), ax

    if z is None and y is None:
        fig, ax = plot_design(
            sim.design,
            sources=getattr(sim, "sources", ()),
            monitors=getattr(sim, "monitors", ()),
            ax=ax,
            figsize=figsize,
            show=False,
            title=title,
        )
        _draw_boundaries(ax, sim)
        fig.tight_layout()
        return _maybe_show(fig, show=show), ax
    if ax is not None:
        raise ValueError("3D cross-section plots create their own axes.")

    # Geometry stays continuous. Only a sampled material view needs a grid.
    categorical = categorical_cross_sections
    geometry = categorical and getattr(sim, "material_grid", None) is None
    if categorical:
        origin = _simulation_origin(sim) if origin is None else origin
        z, y = (0.0 if z is None else z), (0.0 if y is None else y)
    else:
        origin = (0.0, 0.0, 0.0)
    positions = (("z", z), ("y", y))
    figsize = figsize or (11.0 if categorical else 10.0, 4.0)
    lengths = {
        axis: float(getattr(sim.design, attr)) for axis, attr in _DESIGN_EXTENT.items()
    }
    if geometry:
        slices = [
            _layout_slice(axis, pos, design=sim.design, origin=origin)
            for axis, pos in positions
        ]
        colors = _layout_material_colors(sim.design)
    else:
        fields = static_fields(sim)
        eps = np.asarray(fields.permittivity)
        if eps.ndim != 3:
            return plot_design(
                sim.design,
                sources=sim.sources,
                monitors=sim.monitors,
                figsize=figsize,
                show=show,
                title="Simulation Layout",
            )
        resolution = float(getattr(sim, "resolution", 1.0))
        slices = [
            extract_axis_aligned_slice(
                eps,
                axis=axis,
                step=float(getattr(fields, "d" + axis, resolution)),
                position=pos,
                origin=origin,
                display_position=categorical,
                lengths=lengths,
                unit=_UM if categorical else 1.0,
            )
            for axis, pos in positions
        ]
        values = [item.values for item in slices]
        cmap, norm = "Grays", None
        if categorical:
            core, substrate = _material_levels(sim)
            xy, xz = (
                _material_category_array(
                    data, core_permittivity=core, substrate_permittivity=substrate
                )
                for data in values
            )
            if abs(slices[0].position) <= 0.5 * resolution:
                xy = np.where(xy >= 2, xy, 1)
            above = (
                np.arange(eps.shape[0], dtype=float) * resolution > float(origin[2])
            )[:, None]
            xz = np.where(above & (xz == 1), 0, xz)
            values = [xy, np.where(~above & (xz == 0), 1, xz)]
            cmap, norm = _material_cmap()

    fig, axes = _pyplot().subplots(
        1,
        2,
        figsize=figsize,
        gridspec_kw={"width_ratios": width_ratios} if width_ratios else None,
        constrained_layout=True if geometry else None,
    )
    for index, (axis, item) in enumerate(zip(axes, slices, strict=True)):
        if geometry:
            position = item.position + float(origin["xyz".index(item.normal)])
            _draw_geometry_cross_section(
                axis,
                sim,
                normal=item.normal,
                position=position,
                origin=origin,
                colors=colors,
            )
            _overlay_layout_pml(axis, sim, normal=item.normal, extent=item.extent)
        else:
            image, _ = plot_field_view(
                axis,
                values[index],
                extent=item.extent,
                cmap=cmap,
                norm=norm,
                aspect="equal" if categorical or item.normal == "z" else "auto",
            )
            if not categorical:
                axis.set_title(f"{item.normal} slice {item.index}")
                _axis_labels(
                    axis,
                    width=lengths[item.horizontal],
                    height=lengths[item.vertical],
                    y_label=item.vertical,
                )
                fig.colorbar(image, ax=axis, label="permittivity")
    if not categorical:
        fig.tight_layout()
        return _maybe_show(fig, show=show), axes

    overlay_simulation_devices(axes, sim, origin, **markers)
    for index, (axis, item) in enumerate(zip(axes, slices, strict=True)):
        if geometry:
            axis.grid(False)
            axis.set_ylim(item.extent[2:])
            axis.set_aspect("equal" if index == 0 else "auto", adjustable="box")
        else:
            for thicknesses in _pml_section_layers(sim, item.normal):
                overlay_boundaries(
                    axis,
                    item.extent,
                    thicknesses,
                    facecolor="#9a9a9a",
                    alpha=0.35,
                    hatch="xx",
                    edgecolor="#777777",
                    linewidth=0.0,
                )
        axis.set(
            title=f"cross section at {item.normal}={item.position / _UM:.2f} (um)",
            xlabel=f"{item.horizontal} (um)",
            ylabel=f"{item.vertical} (um)",
            xlim=item.extent[:2],
        )
        if xlim is not None:
            axis.set_xlim(*xlim)
        limit = ylim if index == 0 else zlim
        if limit is not None:
            axis.set_ylim(*limit)
    if not geometry:
        fig.tight_layout()
    return _maybe_show(fig, show=show), list(axes)


def view_simulation_3d(sim, *, mode="auto", open_browser=True, show=False, **kwargs):
    """Return a static view for notebooks without restoring the old viewer stack."""
    del mode, open_browser
    if bool(getattr(sim, "is_3d", False)):
        origin = _simulation_origin(sim)
        if any(abs(value) > 0.0 for value in origin):
            kwargs.setdefault("z", 0.0)
            kwargs.setdefault("y", 0.0)
        else:
            kwargs.setdefault("z", 0.5 * float(getattr(sim.design, "depth", 0.0)))
            kwargs.setdefault("y", 0.5 * float(getattr(sim.design, "height", 0.0)))
    return plot_simulation(sim, show=show, **kwargs)


def _coord_extent_um(da, *, sim=None):
    offset = (
        (0.0, 0.0, 0.0)
        if da.attrs.get("coordinate_frame") == "public"
        else getattr(sim, "coordinate_offset", (0.0, 0.0, 0.0))
    )
    offset_by_dim = {"x": offset[0], "y": offset[1], "z": offset[2]}
    dims = [dim for dim in da.dims if dim in {"x", "y", "z", "s"}]
    if len(dims) < 2:
        width = max(int(da.shape[-1]) - 1, 1)
        height = max(int(da.shape[-2]) - 1, 1) if da.ndim > 1 else 1
        return (0.0, float(width), 0.0, float(height)), ("sample", "sample")
    y_dim, x_dim = dims[-2], dims[-1]

    def axis_extent(dim):
        coord = np.asarray(da.coords[dim], dtype=float)
        if coord.size == 0:
            return (0.0, 1.0)
        values = (coord - float(offset_by_dim.get(dim, 0.0))) / 1e-6
        if values.size == 1:
            return (float(values[0] - 0.5), float(values[0] + 0.5))
        step = float(np.nanmedian(np.diff(values)))
        return (float(values[0] - 0.5 * step), float(values[-1] + 0.5 * step))

    x0, x1 = axis_extent(x_dim)
    y0, y1 = axis_extent(y_dim)
    return (x0, x1, y0, y1), (x_dim, y_dim)


def _plot_image(
    values,
    *,
    ax=None,
    figsize=None,
    extent=None,
    xlabel="x (um)",
    ylabel="y (um)",
    title=None,
    cmap="RdBu",
    colorbar=True,
    show=True,
    vmin=None,
    vmax=None,
    xlim=None,
    ylim=None,
    interpolation="nearest",
):
    fig, ax = _figure_axes(ax, figsize=(6.0, 4.0) if figsize is None else figsize)
    im, _view = plot_field_view(
        ax,
        values,
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation=interpolation,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if colorbar:
        _add_field_colorbar(fig, ax, im)
    fig.tight_layout(pad=0.5)
    _maybe_show(fig, show=show)
    return fig, ax


def _select_saved_field(da, *, frame=None, z=None, y=None):
    selected = da
    if "t" in selected.dims:
        selected = selected.isel(t=-1 if frame is None else int(frame))
    elif "frame" in selected.dims:
        selected = selected.isel(frame=-1 if frame is None else int(frame))
    if "z" in selected.dims:
        if z is None:
            selected = selected.isel(z=selected.sizes["z"] // 2)
        else:
            selected = selected.sel(z=float(z), method="nearest")
    if selected.ndim > 2 and "y" in selected.dims and y is not None:
        selected = selected.sel(y=float(y), method="nearest")
    while selected.ndim > 2:
        selected = selected.isel(
            {selected.dims[0]: selected.sizes[selected.dims[0]] // 2}
        )
    return selected


def _monitor_frequency_index(data, frequency):
    freqs = np.asarray(data.frequencies, dtype=float)
    if freqs.size == 0:
        raise ValueError(f"Monitor {data.name!r} has no DFT data.")
    if frequency is None:
        return 0, freqs
    return int(np.argmin(np.abs(freqs - float(frequency)))), freqs


def _available_dft_component(data, component):
    try:
        return np.asarray(data.field(component), dtype=np.complex128)
    except ValueError:
        return None


def _monitor_dft_values(data, field_name, *, frequency=None, val="real"):
    field_name = str(field_name or "Ez")
    idx, freqs = _monitor_frequency_index(data, frequency)
    if field_name in {"E", "H"}:
        arrays = [
            comp_values
            for comp in (f"{field_name}{axis}" for axis in "xyz")
            if (comp_values := _available_dft_component(data, comp)) is not None
        ]
        if not arrays:
            raise ValueError(f"No DFT components found for field {field_name!r}.")
        vector_val = (
            val if str(val).lower() in {"abs^2", "power", "intensity"} else "abs"
        )
        return _field_view(
            [array[idx] for array in arrays], val=vector_val, vector=True
        ).values, freqs[idx]

    values = _available_dft_component(data, field_name)
    if values is None:
        raise ValueError(f"No DFT component found for field {field_name!r}.")
    return _field_view(values[idx], val=val).values, freqs[idx]


def _monitor_plane_shape_and_coords(simulation, monitor, *, region=None):
    plane_shape = getattr(monitor, "_compiled_dft_shape_3d", None)
    region, coords0, coords1 = monitor_plane_coordinates_3d(
        simulation, monitor, region=region
    )
    if plane_shape is None:
        plane_shape = (int(coords0.size), int(coords1.size))
    else:
        plane_shape = tuple(int(v) for v in plane_shape)
        coords0 = coords0[: plane_shape[0]]
        coords1 = coords1[: plane_shape[1]]
    return plane_shape, coords0, coords1, region


def _reshape_dft_plane(values, f_idx, plane_shape):
    shape = tuple(int(v) for v in plane_shape)
    samples = np.asarray(values[f_idx], dtype=np.complex128)
    expected = int(np.prod(shape))
    if samples.size != expected:
        raise ValueError(
            f"Recorded DFT plane has {samples.size} samples, but its exact "
            f"rectilinear coordinates require shape {shape} ({expected} samples)."
        )
    return samples.reshape(shape)


def _dft_plane_components(data, field, frequency_index, plane_shape):
    """Return one or more reshaped component planes for a DFT field request."""
    field = str(field)
    if field not in {"E", "H"}:
        values = np.asarray(data.field(field), dtype=np.complex128)
        return [_reshape_dft_plane(values, frequency_index, plane_shape)], False
    names = tuple(f"{field}{axis}" for axis in "xyz")
    components = [
        _reshape_dft_plane(values, frequency_index, plane_shape)
        for name in names
        if (values := _available_dft_component(data, name)) is not None
    ]
    if not components:
        raise ValueError(
            f"No DFT data recorded for derived field {field!r}. "
            f"Expected at least one of: {', '.join(names)}."
        )
    return components, True


def _normalize_dft_components(components, normalization, frequency_index, count):
    if normalization is None:
        return components
    try:
        normalization = source_field_amplitude_normalization(normalization)
    except Exception:
        normalization = np.asarray(normalization, dtype=np.complex128).reshape(-1)
    if (
        normalization is None
        or normalization.size != count
        or abs(normalization[frequency_index]) <= 1e-12
    ):
        return components
    return [value / normalization[frequency_index] for value in components]


def _coordinate_extent(coords0, coords1, *, origin0, origin1, fallback_step):
    def bounds(coords, origin):
        coords = np.asarray(coords, dtype=float)
        step = (
            float(np.mean(np.diff(coords))) if coords.size > 1 else float(fallback_step)
        )
        return (
            (float(coords[0]) - 0.5 * step - float(origin)) / _UM,
            (float(coords[-1]) + 0.5 * step - float(origin)) / _UM,
        )

    x0, x1 = bounds(coords1, origin1)
    y0, y1 = bounds(coords0, origin0)
    return x0, x1, y0, y1


def _edges_are_uniform(edges) -> bool:
    edges = np.asarray(edges, dtype=float)
    widths = np.diff(edges)
    if widths.size < 2:
        return True
    scale = max(1.0, float(np.max(np.abs(edges), initial=0.0)))
    return bool(
        np.allclose(
            widths,
            widths[0],
            rtol=1e-12,
            atol=8.0 * np.finfo(float).eps * scale,
        )
    )


def _field_colorbar_label(
    field, view, *, display_field=None, units="", show_units=True
):
    label = display_field or field
    if view.power:
        text = f"|{label}|" + r"$^2$"
    elif view.magnitude:
        text = f"|{label}|"
    elif view.kind in {"imag", "imaginary", "im"}:
        text = f"Im({label})"
    elif view.kind == "phase":
        text = f"phase({label})"
    else:
        text = f"Re({label})"
    if show_units and units:
        text += f" ({f'({units})^2' if view.power else units})"
    return text


def _add_field_colorbar(fig, ax, image, **kwargs):
    """Add a compact colorbar whose orientation follows the visible field extent."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_span = abs(x1 - x0)
    y_span = abs(y1 - y0)
    if y_span >= x_span:
        return fig.colorbar(
            image,
            ax=ax,
            location="right",
            fraction=0.05,
            pad=0.04,
            aspect=30,
            **kwargs,
        )
    return fig.colorbar(
        image,
        ax=ax,
        location="bottom",
        fraction=0.075,
        # Keep the colorbar clear of the x-axis label after tight_layout().
        pad=0.2,
        aspect=35,
        **kwargs,
    )


def _overlay_material_slice(
    ax: Any,
    simulation: AnalysisData,
    *,
    normal: str,
    position: float,
    offsets: dict,
    reverse: bool,
    alpha: float,
    core_permittivity: float | None,
    region: Any,
    extent: tuple,
    x_edges: Any,
    y_edges: Any,
) -> None:
    if x_edges is not None:
        # The monitor already supplied the exact tangential edges. Only the
        # selectors need translating from the full grid to the stored crop.
        materials = simulation.materials
        if materials is None or np.ndim(materials.permittivity) != 3:
            return
        eps = np.asarray(materials.permittivity)
        selectors = []
        for axis, offset, count in zip("zyx", materials.origin, eps.shape, strict=True):
            if axis == normal:
                plane = region.plane_index - offset
                if not 0 <= plane < count:
                    return
                selectors.append(plane)
            else:
                interval = region.axis_interval(axis)
                if interval is None:
                    return
                start, stop = interval.start - offset, interval.stop - offset
                if not 0 <= start < stop <= count:
                    return
                selectors.append(slice(start, stop))
        values = eps[tuple(selectors)]
    else:
        values = _field_eps_slice(simulation, plane=normal, plane_position=position)
        if values is None:
            return
        # Uniform snapshots may cover a larger plane than the monitor.
        extent = tuple(
            (end - offsets[axis]) / _UM
            for axis, count in zip(
                reversed(_PLANE_AXES[normal]), values.shape[::-1], strict=True
            )
            for end in (
                0.0,
                float(
                    getattr(simulation.coordinates, _DESIGN_EXTENT[axis])
                    or count * simulation.resolution
                ),
            )
        )
    _draw_field_eps_overlay(
        ax,
        values,
        extent=extent,
        reverse=reverse,
        alpha=alpha,
        core_permittivity=core_permittivity,
        x_edges=x_edges,
        y_edges=y_edges,
    )


def plot_dft_field(
    simulation,
    monitor=None,
    *,
    field="Ey",
    display_field=None,
    frequency=None,
    frequency_index=0,
    val="real",
    source_normalization=None,
    source_normalize=True,
    sample_region=None,
    origin=None,
    percentile=99.5,
    vmin=None,
    vmax=None,
    ax=None,
    figsize=(6, 4),
    cmap="RdBu",
    colorbar=True,
    overlay_core=True,
    eps_alpha=0.2,
    core_permittivity=None,
    xlim=None,
    ylim=None,
    show_grid=False,
    grid_color="black",
    grid_linewidth=0.2,
    grid_alpha=0.18,
    show_units=True,
    show=True,
):
    """Plot a frequency-domain scalar or vector field on a monitor plane.

    Pass ``show_grid=True`` to draw the physical cell edges; grid lines are
    hidden by default.
    """
    if not isinstance(simulation, AnalysisData):
        raise TypeError("plot_dft_field requires AnalysisData.")
    data = simulation
    monitor = data.monitor_geometry
    if monitor is None:
        raise ValueError("A monitor geometry is required to plot a DFT field.")
    if not getattr(monitor, "is_3d", False):
        raise ValueError("plot_dft_field expects a 3D plane monitor.")
    axis = str(getattr(monitor, "plane_normal", "z")).lower()
    if axis not in _PLANE_AXES:
        raise ValueError("DFT field monitor plane_normal must be one of x, y, or z.")
    axis0, axis1 = _PLANE_AXES[axis]

    freqs = np.asarray(data.frequencies, dtype=float)
    selected_frequency = (
        freqs[int(np.clip(frequency_index, 0, max(freqs.size - 1, 0)))]
        if frequency is None and freqs.size
        else frequency
    )
    f_idx, freqs = _monitor_frequency_index(data, selected_frequency)

    field_key = str(field)
    coordinate_context = data.coordinates
    plane_shape, target0, target1, sample_region = _monitor_plane_shape_and_coords(
        coordinate_context, monitor, region=sample_region
    )
    components, vector = _dft_plane_components(data, field_key, f_idx, plane_shape)

    if source_normalize:
        components = _normalize_dft_components(
            components, source_normalization, f_idx, freqs.size
        )

    field_scale, field_units = _field_display_scale_and_units(field_key)
    components = [component * field_scale for component in components]
    view = _field_view(components if vector else components[0], val=val, vector=vector)

    if origin is None:
        origin = _simulation_origin(coordinate_context)
    origin_by_axis = dict(zip("xyz", map(float, origin), strict=True))
    grid = getattr(coordinate_context, "grid", None)
    plot_x_edges = plot_y_edges = None
    if grid is not None:
        edges = []
        for name in (axis1, axis0):
            interval = sample_region.axis_interval(name)
            if interval is None:
                raise ValueError(
                    "A 3D DFT monitor is missing a tangential grid interval."
                )
            bounds = grid.axis_edges(name)[interval.start : interval.stop + 1]
            edges.append((bounds - origin_by_axis[name]) / _UM)
        x_edges, y_edges = edges
        extent = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1])
        if not all(map(_edges_are_uniform, edges)):
            plot_x_edges, plot_y_edges = edges
    else:
        extent = _coordinate_extent(
            target0,
            target1,
            origin0=origin_by_axis[axis0],
            origin1=origin_by_axis[axis1],
            fallback_step=simulation.resolution,
        )
    fig, ax = _figure_axes(ax, figsize=figsize)
    im, _ = plot_field_view(
        ax,
        view,
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        percentile=percentile,
        aspect="equal",
        x_edges=plot_x_edges,
        y_edges=plot_y_edges,
    )

    if overlay_core:
        _overlay_material_slice(
            ax,
            simulation,
            normal=axis,
            position=float(getattr(monitor, "plane_position", 0.0)),
            offsets=origin_by_axis,
            reverse=view.magnitude,
            alpha=eps_alpha,
            core_permittivity=core_permittivity,
            region=sample_region,
            extent=extent,
            x_edges=plot_x_edges,
            y_edges=plot_y_edges,
        )

    if show_grid and grid is not None:
        style: dict[str, Any] = dict(
            colors=grid_color, linewidths=float(grid_linewidth), alpha=float(grid_alpha)
        )
        ax.vlines(x_edges, y_edges[0], y_edges[-1], **style)
        ax.hlines(y_edges, x_edges[0], x_edges[-1], **style)

    ax.set_xlabel(f"{axis1} (um)")
    ax.set_ylabel(f"{axis0} (um)")
    plane_value = float(getattr(monitor, "plane_position", 0.0)) - origin_by_axis[axis]
    ax.set_title(f"cross section at {axis}={plane_value / _UM:.2f} (um)")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if colorbar:
        _add_field_colorbar(
            fig,
            ax,
            im,
            label=_field_colorbar_label(
                field_key,
                view,
                display_field=display_field,
                units=field_units,
                show_units=show_units,
            ),
            extend="max" if view.magnitude else "both",
        )
    fig.tight_layout(pad=0.5)
    _maybe_show(fig, show=show)
    return fig, ax


def _monitor_extent_um(monitor, values, *, sim=None):
    arr = np.asarray(values)
    if arr.ndim == 1:
        length = max(arr.size - 1, 1)
        return (0.0, float(length), 0.0, 1.0), "sample", "sample"
    start = getattr(monitor, "start", None)
    size = getattr(monitor, "size", None)
    if start is not None and size is not None:
        start = np.asarray(start, dtype=float).reshape(-1)
        size = np.asarray(size, dtype=float).reshape(-1)
        offset = np.asarray(
            getattr(sim, "coordinate_offset", (0.0, 0.0, 0.0)), dtype=float
        ).reshape(-1)
        if start.size >= 2 and size.size >= 2:
            return (
                (
                    float((start[0] - offset[0]) / 1e-6),
                    float((start[0] + size[0] - offset[0]) / 1e-6),
                    float((start[1] - offset[1]) / 1e-6),
                    float((start[1] + size[1] - offset[1]) / 1e-6),
                ),
                "x",
                "y",
            )
    return (0.0, float(arr.shape[-1]), 0.0, float(arr.shape[-2])), "sample", "sample"


def plot_result_field(
    results,
    *args,
    field_monitor_name=None,
    monitor_name=None,
    field_name=None,
    field=None,
    frequency=None,
    f=None,
    val="real",
    frame=None,
    z=None,
    y=None,
    ax=None,
    figsize=None,
    cmap=None,
    show=True,
    colorbar=True,
    vmin=None,
    vmax=None,
    xlim=None,
    ylim=None,
    show_grid=False,
    grid_color="black",
    grid_linewidth=0.2,
    grid_alpha=0.18,
    **_kwargs,
):
    """Plot saved simulation fields or a monitor DFT field."""
    inputs = analysis_inputs(results)
    if args:
        first_arg = str(args[0])
        if first_arg in results.monitors or len(args) > 1:
            monitor_name = first_arg
        else:
            field_name = first_arg
    if len(args) > 1:
        field_name = args[1]
    monitor_name = field_monitor_name or monitor_name
    field_name = field_name or field
    frequency = f if frequency is None else frequency
    image_cmap = cmap or ("magma" if str(val).lower() == "abs^2" else "RdBu")

    style: dict[str, Any] = dict(
        ax=ax,
        figsize=figsize,
        cmap=image_cmap,
        show=show,
        colorbar=colorbar,
        vmin=vmin,
        vmax=vmax,
        xlim=xlim,
        ylim=ylim,
    )
    if monitor_name is not None:
        data = inputs[str(monitor_name)]
        monitor = data.monitor_geometry
        if getattr(monitor, "is_3d", False) and data.frequencies.size:
            return plot_dft_field(
                data,
                field=field_name or "Ez",
                frequency=frequency,
                val=val,
                sample_region=results.monitors[str(monitor_name)].sample_region,
                show_grid=show_grid,
                grid_color=grid_color,
                grid_linewidth=grid_linewidth,
                grid_alpha=grid_alpha,
                **style,
            )
        values, freq = _monitor_dft_values(
            data,
            field_name or "Ez",
            frequency=frequency,
            val=val,
        )
        extent, x_dim, y_dim = _monitor_extent_um(
            monitor,
            values,
            sim=data.coordinates,
        )
        title = f"{field_name or 'field'} at {freq * 1e-12:g} THz"
    else:
        from beamz.analysis.adapters import to_xarray

        fields = to_xarray(results)
        if fields is None or not getattr(fields, "data_vars", None):
            raise RuntimeError("No saved fields are available to plot.")
        name = field_name or next(iter(fields.data_vars))
        selected = _select_saved_field(fields[str(name)], frame=frame, z=z, y=y)
        values = _field_view(selected, val=val).values
        data = next(iter(inputs.values()))
        extent, (x_dim, y_dim) = _coord_extent_um(selected, sim=data.coordinates)
        title = str(name)
    return _plot_image(
        values,
        extent=extent,
        xlabel=f"{x_dim} (um)",
        ylabel=f"{y_dim} (um)",
        title=title,
        **style,
    )


def plot_mode_field_components(
    modes,
    *,
    field_names=("Ey", "Ez"),
    mode_indices=(0,),
    val="abs",
    f=None,
    ax=None,
    figsize=None,
    cmap=None,
    show=True,
):
    """Plot selected electric or magnetic components on their physical grid."""
    import matplotlib.pyplot as plt

    value_kind = str(val).lower()
    fields = tuple(map(str, field_names))
    selected_modes = tuple(map(int, mode_indices))
    f_idx = modes._frequency_index(f)
    shape = (len(selected_modes), len(fields))
    if ax is None:
        figsize = figsize or (4.0 * shape[1], 3.2 * shape[0])
        fig, axes = plt.subplots(*shape, squeeze=False, figsize=figsize)
    else:
        axes = np.asarray(ax, dtype=object).reshape(shape)
        fig = axes.flat[0].figure
    component_index = {name: idx for idx, name in enumerate(("Ex", "Ey", "Ez"))}
    component_index.update({name: idx for idx, name in enumerate(("Hx", "Hy", "Hz"))})
    grid_edges = getattr(modes, "grid_edges", None)
    transverse_axes = getattr(modes, "transverse_axes", None)
    neffs = []
    for row, mode_index in enumerate(selected_modes):
        neff = np.asarray(modes.neffs)[f_idx, mode_index]
        neffs.append(neff)
        for col, field_name in enumerate(fields):
            if field_name not in component_index:
                raise ValueError(f"Unsupported modal field component {field_name!r}.")
            source = modes.e_fields if field_name.startswith("E") else modes.h_fields
            values = np.asarray(source)[f_idx, mode_index, component_index[field_name]]
            default_cmap = (
                "RdBu"
                if value_kind in {"real", "imag"}
                else "twilight"
                if value_kind == "phase"
                else "magma"
            )
            raw_field = np.asarray(values)
            field = (
                raw_field
                if grid_edges is not None and raw_field.ndim == len(grid_edges)
                else np.squeeze(raw_field)
            )
            plot_edges = None
            if grid_edges is not None and len(grid_edges) == field.ndim:
                plot_edges = tuple(
                    np.asarray(edge, dtype=float) / _UM for edge in grid_edges
                )
            if field.ndim == 2 and plot_edges is not None:
                y_edges, x_edges = plot_edges
                y_axis, x_axis = (
                    tuple(transverse_axes)
                    if transverse_axes is not None and len(transverse_axes) == 2
                    else ("axis 0", "axis 1")
                )
                xlabel = f"{x_axis} (um)"
                ylabel = f"{y_axis} (um)"
            elif field.ndim == 1 and plot_edges is not None:
                x_edges = plot_edges[0]
                y_edges = np.asarray([-0.5, 0.5])
                x_axis = (
                    str(transverse_axes[0])
                    if transverse_axes is not None and len(transverse_axes) == 1
                    else "axis 0"
                )
                xlabel = f"{x_axis} (um)"
                ylabel = ""
            else:
                x_edges = y_edges = None
                xlabel = ylabel = "grid index"
            plot_field_view(
                axes[row, col],
                field,
                val=value_kind,
                cmap=cmap or default_cmap,
                x_edges=x_edges,
                y_edges=y_edges,
            )
            axes[row, col].set(
                title=f"{field_name} mode {mode_index}, n_eff={np.real(neff):.4g}",
                xlabel=xlabel,
                ylabel=ylabel,
            )
    fig.suptitle(f"Mode fields at f={float(modes.frequencies[f_idx]):.6g} Hz")
    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes, np.asarray(neffs)
