"""Small matplotlib plotting helpers used by examples and notebooks."""

from __future__ import annotations

import colorsys
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from beamz._helpers import get_si_scale_and_label
from beamz._plane_array import physical_crop
from beamz._region_array import RegionArray
from beamz.analysis._coordinates import _axis_extent as _axis_extent
from beamz.analysis._coordinates import _image_extent_um, _monitor_plane_edges
from beamz.analysis._coordinates import (
    monitor_plane_coordinates_3d as monitor_plane_coordinates_3d,
)
from beamz.analysis.data import (
    AnalysisData,
    analysis_data,
    static_fields,
)
from beamz.analysis.data import (
    analysis_inputs as analysis_inputs,
)
from beamz.devices.visualization import visual_spec_from_device
from beamz.lattice import _FIELD_COMPONENTS, plane_axes_3d
from beamz.simulation.results.observe import source_field_amplitude_normalization

_UM = 1e-6
_PLANE_AXES = {axis: plane_axes_3d(axis) for axis in "xyz"}
_DESIGN_EXTENT = {"x": "width", "y": "height", "z": "depth"}
_SECTION_EDGES = ("left", "right", "bottom", "top")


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

    @classmethod
    def _from_plane(cls, values, normal, index, position, lengths, offsets, unit):
        vertical, horizontal = _PLANE_AXES[normal]

        def limits(axis):
            start = offsets[axis]
            return -start / unit, (float(lengths[axis]) - start) / unit

        extent = (*limits(horizontal), *limits(vertical))
        return cls(values, normal, vertical, horizontal, index, float(position), extent)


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
    ax.set(xlabel=f"{x_label} ({unit})", ylabel=f"{y_label} ({unit})")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda value, _pos: f"{value * scale:g}")


def _material_color(structure, index):
    explicit = getattr(structure, "color", None)
    if explicit:
        return explicit
    material = getattr(structure, "material", None)
    properties = ("permittivity", "permeability", "conductivity")
    values = tuple(getattr(material, name, None) for name in properties)
    key = repr((*values, index))
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    hue = (seed % 1000) / 1000.0
    rgb = colorsys.hsv_to_rgb(hue, 0.45, 0.78)
    return "#" + bytes(int(channel * 255) for channel in rgb).hex()


def _polygon_rings(structure: Any) -> list:
    """Keep the original winding of the exterior and every valid interior."""
    exterior = getattr(structure, "vertices", ())
    if exterior is None or len(exterior) < 3:
        return []
    return [
        np.asarray(ring, dtype=float)[:, :2]
        for ring in (exterior, *getattr(structure, "interiors", ()))
        if len(ring) >= 3
    ]


def draw_geometry(ax, design, *, sources=(), monitors=()):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    for index, structure in enumerate(getattr(design, "structures", ())):
        rings = _polygon_rings(structure)
        if rings:
            paths = [Path(np.vstack((ring, ring[0])), closed=True) for ring in rings]
            ax.add_patch(
                PathPatch(
                    Path.make_compound_path(*paths),
                    facecolor=_material_color(structure, index),
                    edgecolor="black",
                    linewidth=1.0,
                    alpha=0.22 if index == 0 else 0.65,
                )
            )
    _overlay_layout_devices(ax, _device_specs(sources, monitors))


def _device_specs(sources, monitors):
    return [
        (spec, source)
        for devices, source in ((sources, True), (monitors, False))
        for device in devices or ()
        if (spec := visual_spec_from_device(device)) is not None
    ]


def _draw_device(ax, spec, *, source, normal, origin):
    from matplotlib.patches import Circle, Rectangle

    center, size = np.asarray(spec.center), np.asarray(spec.size)
    direction = str(spec.direction or "").lower()
    style = spec.style or {}
    if normal is None:
        center, size = center[:2], size[:2]
        if source:
            radius = 0.5 * max(size, default=0.25e-6)
            if direction in {"+x", "-x", "+y", "-y"}:
                delta = np.zeros(2)
                delta["yx".index(direction[1])] = radius
                ends = np.column_stack((center - delta, center + delta))
                ax.plot(*ends, color="crimson", lw=2, solid_capstyle="round")
            else:
                ax.add_patch(
                    Circle(tuple(center), radius, fill=False, ec="crimson", lw=1.5)
                )
        elif spec.kind == "monitor-line":
            ax.plot(*np.asarray([style["start"], style["end"]]).T, color="navy", lw=2)
        elif center.size == size.size == 2:
            lower = tuple(center - size / 2)
            ax.add_patch(Rectangle(lower, *size, fc="none", ec="navy", ls="--", lw=1.5))
        return

    vertical, horizontal = _PLANE_AXES[normal]
    indices = ["xyz".index(axis) for axis in (horizontal, vertical)]
    offset = np.asarray(origin, dtype=float)[indices]
    color = "#2ca02c" if source else "#ff9800"
    # Work in the displayed frame for both face-on and edge-on devices.
    xy = ((center if len(center) == 2 else center[indices]) - offset) / _UM
    if style.get("shape") == "circle":
        ax.add_patch(Circle(tuple(xy), 0.5 * size[0] / _UM, fill=False, ec=color, lw=2))
        return
    if len(center) < 3:
        return
    axis = next((name for name in _PLANE_AXES if direction.endswith(name)), None)
    if axis is None:
        if size.size != 3 or not np.any(np.isclose(size, 0.0)):
            return
        axis = "xyz"[int(np.argmin(size))]
    if size.size == 2:
        size = np.insert(size, "xyz".index(axis), 0.0)
    span = size[indices] / _UM
    if axis == normal:
        ax.add_patch(
            Rectangle(tuple(xy - span / 2), *span, fc=color, ec=color, alpha=0.25, lw=2)
        )
        return
    along = int(axis == vertical)
    span[along] = 0.0
    ax.plot(*np.column_stack((xy - span / 2, xy + span / 2)), color=color, lw=2.0)
    if source:
        end = xy.copy()
        end[along] += -0.55 if direction.startswith("-") else 0.55
        arrow = dict(arrowstyle="-|>", color=color, lw=2.0)
        ax.annotate("", xy=tuple(end), xytext=tuple(xy), arrowprops=arrow)


def _draw_boundaries(ax, sim):
    design = sim.design
    extent = (0.0, float(design.width), 0.0, float(design.height))
    style = dict(
        facecolor="none", edgecolor="red", linestyle=":", linewidth=1.0, alpha=0.6
    )
    for boundary in getattr(sim, "boundaries", ()) or ():
        widths = _boundary_face_thicknesses(sim, boundary)
        overlay_boundaries(ax, extent, widths, **style)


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
    return _maybe_show(fig, show=show), ax


def _plane(values: Any, normal: str, index: int) -> np.ndarray:
    """Select the plane before reading a lazy, broadcast or device volume."""
    selector = tuple(index if a == normal else slice(None) for a in "zyx")
    return np.asarray(physical_crop(values[selector]))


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
    array = values if isinstance(values, RegionArray) else np.asarray(values)
    normal = str(axis).lower()
    if array.ndim != 3 or normal not in _PLANE_AXES:
        raise ValueError("Axis-aligned slices require a 3D array and x, y, or z axis.")
    count = array.shape["zyx".index(normal)]
    offset = dict(zip("xyz", map(float, origin), strict=True))
    if index is None:
        if position is None:
            index = count // 2
        else:
            absolute = float(position) + (offset[normal] if display_position else 0.0)
            index = round(absolute / max(float(step), 1e-30))
    index = int(np.clip(index, 0, count - 1))
    if lengths is None:
        lengths = {a: n * float(step) for a, n in zip("zyx", array.shape, strict=True)}
    shown = (
        float(position)
        if position is not None and display_position
        else index * float(step) - offset[normal]
    )
    values = _plane(array, normal, index).copy()
    return AxisSlice._from_plane(values, normal, index, shown, lengths, offset, unit)


def _field_view(values, *, val="real", vector=False) -> FieldView:
    """Reduce scalar or vector complex data to one plottable scalar array."""
    key = str(val or "real").lower().replace(" ", "")
    power = key in {"abs^2", "abs2", "abs_sq", "abssq", "power", "intensity"}
    magnitude = key in {"abs", "magnitude"} or power
    if vector:
        if not magnitude:
            raise ValueError("Derived vector fields support val='abs' or val='abs^2'.")
        squared = np.sum([np.abs(component) ** 2 for component in values], axis=0)
        reduced = squared if power else np.sqrt(squared)
    elif magnitude:
        reduced = np.abs(values) ** 2 if power else np.abs(values)
    elif key in {"real", "re"}:
        reduced = np.real(np.asarray(values))
    elif key in {"imag", "imaginary", "im"}:
        reduced = np.imag(np.asarray(values))
    elif key == "phase":
        reduced = np.angle(values)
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
    if isinstance(values, FieldView):
        view = values
    elif val is not None or vector or np.iscomplexobj(values):
        view = _field_view(values, val="real" if val is None else val, vector=vector)
    else:
        view = FieldView(np.asarray(values), "scalar", False, False)
    array = view.values
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if percentile is not None and vmax is None:
        scale = float(np.nanpercentile(np.abs(array), float(percentile)))
        vmax = scale if np.isfinite(scale) and scale > 0.0 else 1.0
    if vmax is not None and vmin is None:
        vmin = 0.0 if view.magnitude else -float(vmax)
    aspect = aspect or ("auto" if array.shape[0] == 1 else "equal")
    colors = dict(cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    if x_edges is not None or y_edges is not None:
        if x_edges is None or y_edges is None:
            raise ValueError("x_edges and y_edges must be provided together.")
        x_edges = np.asarray(x_edges, dtype=float)
        y_edges = np.asarray(y_edges, dtype=float)
        height, width = array.shape[:2]
        if x_edges.shape != (width + 1,) or y_edges.shape != (height + 1,):
            raise ValueError(
                "Rectilinear plot edges must have one more entry than their "
                f"field axis; got field {array.shape}, x {x_edges.shape}, "
                f"and y {y_edges.shape}."
            )
        image = ax.pcolormesh(x_edges, y_edges, array, shading="flat", **colors)
        ax.set_aspect(aspect)
    else:
        image = ax.imshow(
            array,
            origin="lower",
            extent=extent,
            aspect=aspect,
            interpolation=interpolation,
            **colors,
        )
    return image, view


def _simulation_origin(sim):
    offset = getattr(sim, "coordinate_offset", None)
    values = () if offset is None else tuple(map(float, offset))
    return values if len(values) == 3 else (0.0, 0.0, 0.0)


def _material_category_array(eps, *, core=None, substrate=None):
    eps = np.real(np.asarray(eps))
    finite = eps[np.isfinite(eps)]
    if finite.size == 0:
        return np.zeros(eps.shape, dtype=int)
    eps_min, eps_max = float(finite.min()), float(finite.max())
    if np.isclose(eps_max, eps_min):
        return np.zeros(eps.shape, dtype=int)
    if substrate is None:
        unique = np.unique(np.round(finite, decimals=8))
        substrate = float(unique[1]) if unique.size >= 3 else eps_min
    if core is None:
        core = eps_max

    sub_mid = 0.5 * (eps_min + substrate)
    core_mid = 0.5 * (substrate + core)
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
    values = np.asarray(getattr(material, "permittivity", 1.0), dtype=float).ravel()
    return tuple(map(float, np.round(values, decimals=12)))


def _layout_material_colors(design) -> dict[tuple[float, ...], str]:
    """Assign one consistent fake colour to every distinct design material."""
    levels = {}
    materials = (getattr(item, "material", None) for item in design.structures)
    for material in (getattr(design, "background", None), *materials):
        if material is not None:
            values = np.asarray(getattr(material, "permittivity", 1.0), dtype=float)
            finite = values[np.isfinite(values)]
            levels[_material_display_key(material)] = (
                float(finite.max()) if finite.size else 1.0
            )
    ordered = sorted(levels, key=lambda key: (levels[key], key))
    palette = _LAYOUT_MATERIAL_COLORS
    if len(ordered) == 2:
        # A two-material SOI design normally means SiO2 + Si, whereas air + Si
        # should keep its white background.  Both should make the core prominent.
        palette = (palette[int(levels[ordered[0]] > 1.1)], palette[2])
    return {key: palette[index % len(palette)] for index, key in enumerate(ordered)}


def _layout_color(material, colors) -> str:
    return colors.get(_material_display_key(material), _LAYOUT_MATERIAL_COLORS[0])


def _material_levels(sim):
    fields = sim if isinstance(sim, AnalysisData) else getattr(sim, "fields", None)
    materials = getattr(fields, "materials", None)
    value = getattr(fields if materials is None else materials, "permittivity", None)
    eps = np.asarray(value if value is not None else ())
    levels = np.unique(np.round(np.real(eps[np.isfinite(eps)]), decimals=8))
    core = float(levels[-1]) if levels.size else None
    substrate = float(levels[1]) if levels.size >= 3 else None
    return core, substrate


def _boundary_face_thicknesses(sim, boundary):
    """Resolve physical layer widths on each selected face without compiling."""
    from beamz.devices.boundaries import _AXIS_FACES, PML

    thickness = getattr(boundary, "thickness", 0.0)
    if thickness is not None:
        if thickness <= 0.0:
            return {}
        return dict.fromkeys(
            boundary._get_edges_for_dimensionality(sim.is_3d), float(thickness)
        )
    if not isinstance(boundary, PML):
        return {}
    edges = boundary._get_edges_for_dimensionality(sim.is_3d)
    widths = {}
    for axis, (low, high) in _AXIS_FACES.items():
        if low not in edges and high not in edges:
            continue
        coords = sim.grid.axis_edges(axis)
        cells = min(boundary.DEFAULT_CELLS, len(coords) - 1)
        if low in edges:
            widths[low] = float(coords[cells] - coords[0])
        if high in edges:
            widths[high] = float(coords[-1] - coords[-1 - cells])
    return widths


def overlay_boundaries(
    ax, extent, thickness: float | Mapping[str, float], *, edges=None, **style
):
    """Draw PML bands from a scalar width or widths keyed by section edge."""
    from matplotlib.patches import Rectangle

    x0, x1, y0, y1 = (float(v) for v in extent)
    width, height = x1 - x0, y1 - y0
    if width <= 0.0 or height <= 0.0:
        return ()

    selected = _SECTION_EDGES if edges is None else frozenset(edges)
    if not isinstance(thickness, Mapping):
        thickness = dict.fromkeys(selected, thickness)
    lengths = (width, width, height, height)
    left, right, bottom, top = (
        min(max(float(thickness.get(edge, 0.0)), 0.0), 0.5 * length)
        if edge in selected
        else 0.0
        for edge, length in zip(_SECTION_EDGES, lengths, strict=True)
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


def _structure_z_bounds(structure, design) -> tuple[float, float]:
    """Return the physical z extent used by the design rasterization bridge."""
    lower = float(getattr(structure, "z", 0.0) or 0.0)
    depth = float(getattr(structure, "depth", 0.0) or 0.0)
    return lower, lower + (depth or float(design.depth))


def _planar_structure_geometry(structure):
    """Build a Shapely geometry for a planar BeamZ structure when available."""
    rings = _polygon_rings(structure)
    if not rings:
        return None
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    geometry = Polygon(rings[0], holes=rings[1:])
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
    from matplotlib.patches import Circle
    from shapely.affinity import affine_transform
    from shapely.geometry import LineString, box
    from shapely.plotting import patch_from_polygon

    from beamz.design.structures import Box, Sphere

    design = sim.design
    fixed = "xyz".index(normal)
    indices = [i for i in range(3) if i != fixed]
    offset = np.asarray(origin)[indices]
    style = dict(edgecolor="none", linewidth=0.0, antialiased=True)
    transform = (1 / _UM, 0, 0, 1 / _UM, *(-offset / _UM))

    def paint(geometry: Any, color: str) -> None:
        # Projected polygons already use the two in-plane coordinates. Keep
        # each interior ring as a separate subpath so holes remain transparent.
        for polygon in _geometry_parts(geometry, "Polygon"):
            section = affine_transform(polygon, transform)
            ax.add_patch(
                patch_from_polygon(section, facecolor=color, joinstyle="round", **style)
            )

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
    devices = _layout_devices(sim, source_markers, monitor_markers)
    for ax, normal in zip(axes, ("z", "y"), strict=True):
        _overlay_layout_devices(ax, devices, normal, origin)


def _layout_devices(sim, source_markers, monitor_markers):
    return _device_specs(
        getattr(sim, "sources", ()) if source_markers else (),
        getattr(sim, "monitors", ()) if monitor_markers else (),
    )


def _overlay_layout_devices(ax, devices, normal=None, origin=None):
    """Use the same device colors and glyphs in 2D and 3D layouts."""
    for spec, source in devices:
        _draw_device(ax, spec, normal=normal, origin=origin, source=source)


def _overlay_layout_pml(ax, sim, *, normal, extent, sampled: bool = False) -> None:
    """Draw PML widths in micrometres on the visible section edges."""
    from beamz.devices.boundaries import _AXIS_FACES, PML

    vertical, horizontal = _PLANE_AXES[normal]
    faces = (*_AXIS_FACES[horizontal], *_AXIS_FACES[vertical])
    visible = {}
    for boundary in getattr(sim, "boundaries", ()) or ():
        if isinstance(boundary, PML):
            for edge, width in _boundary_face_thicknesses(sim, boundary).items():
                visible[edge] = max(visible.get(edge, 0.0), width / _UM)
    if not visible:
        return
    projection = zip(_SECTION_EDGES, faces, strict=True)
    widths = {name: visible.get(face, 0.0) for name, face in projection}
    style = (
        dict(facecolor="#9a9a9a", alpha=0.35, hatch="xx", edgecolor="#777777")
        if sampled
        else dict(facecolor="#666666", alpha=0.22, hatch="///", edgecolor="#666666")
    )
    overlay_boundaries(ax, extent, widths, linewidth=0.0, **style)


def _grid_edges(grid, origin):
    return {
        axis: np.asarray(grid.axis_edges(axis)) - grid.origin[index] - origin[index]
        for index, axis in enumerate("xyz")
    }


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
    eps = materials.permittivity
    origin = _simulation_origin(sim)
    edges = _grid_edges(materials.grid, origin)
    positions = {"x": x, "y": y, "z": z}
    selected = [axis for axis, value in positions.items() if value is not None]
    if len(selected) > 1:
        raise ValueError("Specify one permittivity slice, x, y, or z.")
    normal = selected[0] if selected else "z"
    if eps.ndim == 3:
        position = positions[normal]
        position = 0.0 if position is None else float(position)
        bounds = edges[normal]
        if not bounds[0] <= position <= bounds[-1]:
            raise ValueError("Permittivity slice lies outside the simulation.")
        index = np.searchsorted(bounds[1:-1], position, side="right")
        eps = _plane(eps, normal, int(index))
    elif sim.plane_2d != "xy" or normal != "z":
        raise ValueError("2D permittivity plotting currently supports the xy plane.")
    vertical, horizontal = _PLANE_AXES[normal]
    x_edges, y_edges = edges[horizontal] / _UM, edges[vertical] / _UM
    fig, ax = _figure_axes(ax, figsize=figsize or (7.0, 4.5))
    eps = np.real(np.asarray(eps))
    image, _ = plot_field_view(
        ax, eps, x_edges=x_edges, y_edges=y_edges, cmap=cmap, vmin=vmin, vmax=vmax
    )
    if colorbar:
        _add_field_colorbar(fig, ax, image, label="Relative permittivity")
    devices = _layout_devices(sim, source_markers, monitor_markers)
    _overlay_layout_devices(ax, devices, normal, origin)
    ax.set(
        xlabel=f"{horizontal} (um)",
        ylabel=f"{vertical} (um)",
        title=title,
        xlim=(x_edges[0], x_edges[-1]) if xlim is None else xlim,
        ylim=(y_edges[0], y_edges[-1]) if ylim is None else ylim,
    )
    fig.tight_layout()
    return _maybe_show(fig, show=show), ax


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
    from beamz import lattice

    three = sim.is_3d
    if three and z is None and y is None:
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
    if three and ax is not None:
        raise ValueError("3D cross-section plots create their own axes.")

    categorical = not three or categorical_cross_sections
    geometry = categorical and getattr(sim, "material_grid", None) is None
    sampled = three and not geometry
    if not categorical:
        origin = (0.0, 0.0, 0.0)
    elif origin is None:
        origin = _simulation_origin(sim)
    local = (
        origin if three else lattice.physical_vector_to_grid_2d(origin, sim.plane_2d)
    )
    offsets = dict(zip("xyz", map(float, local), strict=True))
    lengths = {
        axis: float(getattr(sim.design, attr, 0) or 0)
        for axis, attr in _DESIGN_EXTENT.items()
    }
    positions = {"z": z, "y": y} if three else {"z": 0.0}
    if categorical:
        positions = {
            axis: 0.0 if pos is None else pos for axis, pos in positions.items()
        }
    size = figsize or (11.0 if categorical else 10.0, 4.0)
    # Continuous sections and planar grids use the physical design bounds.
    # Sampled 3D sections derive their extents from the field slices.
    if sampled:
        slices = _sampled_sections(sim, positions, lengths, origin, categorical)
        if not slices:
            return plot_design(
                sim.design,
                sources=sim.sources,
                monitors=sim.monitors,
                figsize=size,
                show=show,
                title="Simulation Layout",
            )
    else:
        slices = [
            AxisSlice._from_plane(np.empty((0, 0)), axis, 0, pos, lengths, offsets, _UM)
            for axis, pos in positions.items()
        ]
    if three:
        fig, axes = _pyplot().subplots(
            1,
            2,
            figsize=size,
            gridspec_kw={"width_ratios": width_ratios} if width_ratios else None,
            constrained_layout=True if geometry else None,
        )
    else:
        fig, ax = _figure_axes(ax, figsize=figsize or (7.0, 4.5))
        axes = [ax]
    devices = _layout_devices(sim, source_markers, monitor_markers)
    colors = _layout_material_colors(sim.design) if geometry else {}
    cmap, norm = _material_cmap() if categorical else ("Grays", None)
    for axis, item in zip(axes, slices, strict=True):
        normal = item.normal
        horizontal, vertical = item.horizontal, item.vertical
        if geometry:
            position = item.position + offsets[normal] if three else 0.0
            _draw_geometry_cross_section(
                axis, sim, normal=normal, position=position, origin=local, colors=colors
            )
        else:
            if sampled:
                coords: dict[str, Any] = dict(extent=item.extent)
                values = item.values
            else:
                materials = sim._material_grid()
                edges = _grid_edges(materials.grid, local)
                coords = dict(x_edges=edges["x"] / _UM, y_edges=edges["y"] / _UM)
                values = _material_category_array(materials.permittivity)
            aspect = "equal" if categorical or normal == "z" else "auto"
            image, _ = plot_field_view(
                axis, values, cmap=cmap, norm=norm, aspect=aspect, **coords
            )
            if not categorical:
                axis.set_title(f"{normal} slice {item.index}")
                _axis_labels(
                    axis,
                    width=lengths[horizontal],
                    height=lengths[vertical],
                    y_label=vertical,
                )
                fig.colorbar(image, ax=axis, label="permittivity")
                continue
        if not sampled:
            _overlay_layout_pml(axis, sim, normal=normal, extent=item.extent)
            axis.grid(False)
            axis.set_ylim(item.extent[2:])
            axis.set_aspect("equal" if normal == "z" else "auto", adjustable="box")
        limit = ylim if normal == "z" else zlim
        if three:
            title = f"cross section at {normal}={item.position / _UM:.2f} (um)"
        else:
            horizontal, vertical, normal = lattice.grid_axes_in_physical_frame_2d(
                sim.plane_2d
            )
        _overlay_layout_devices(axis, devices, normal, origin)
        if sampled:
            _overlay_layout_pml(
                axis, sim, normal=normal, extent=item.extent, sampled=True
            )
        axis.set(
            title=title,
            xlabel=f"{horizontal} (um)",
            ylabel=f"{vertical} (um)",
            xlim=item.extent[:2] if xlim is None else xlim,
        )
        if limit is not None:
            axis.set_ylim(*limit)
    if not geometry or not three:
        fig.tight_layout()
    if categorical and three:
        axes = list(axes)
    return _maybe_show(fig, show=show), axes if three else ax


def _sampled_sections(sim, positions, lengths, origin, categorical):
    fields = static_fields(sim)
    eps = fields.permittivity
    if eps.ndim != 3:
        return []
    resolution = float(getattr(sim, "resolution", 1.0))
    slices = [
        extract_axis_aligned_slice(
            eps,
            axis=axis,
            step=float(getattr(fields, "d" + axis, resolution)),
            position=position,
            origin=origin,
            display_position=categorical,
            lengths=lengths,
            unit=_UM if categorical else 1.0,
        )
        for axis, position in positions.items()
    ]
    if not categorical:
        return slices
    core, substrate = _material_levels(sim)
    xy, xz = (
        _material_category_array(item.values, core=core, substrate=substrate)
        for item in slices
    )
    if abs(slices[0].position) <= 0.5 * resolution:
        xy = np.where(xy >= 2, xy, 1)
    above = (np.arange(eps.shape[0], dtype=float) * resolution > float(origin[2]))[
        :, None
    ]
    xz = np.where(above & (xz == 1), 0, xz)
    xz = np.where(~above & (xz == 0), 1, xz)
    return [replace(slices[0], values=xy), replace(slices[1], values=xz)]


def view_simulation_3d(sim, *, mode="auto", open_browser=True, show=False, **kwargs):
    """Return a static view for notebooks without restoring the old viewer stack."""
    del mode, open_browser
    if bool(getattr(sim, "is_3d", False)):
        shifted = any(_simulation_origin(sim))
        for axis in ("z", "y"):
            length = getattr(sim.design, _DESIGN_EXTENT[axis], 0.0)
            kwargs.setdefault(axis, 0.0 if shifted else 0.5 * float(length))
    return plot_simulation(sim, show=show, **kwargs)


def _coord_extent_um(da, *, sim=None):
    dims = [dim for dim in da.dims if dim in {"x", "y", "z", "s"}]
    if len(dims) < 2:
        width = max(int(da.shape[-1]) - 1, 1)
        height = max(int(da.shape[-2]) - 1, 1) if da.ndim > 1 else 1
        return (0.0, float(width), 0.0, float(height)), ("sample", "sample")
    axes = dims[-1], dims[-2]
    public = da.attrs.get("coordinate_frame") == "public"
    origin = None if public else _simulation_origin(sim)
    return _image_extent_um(da.coords, *axes, origin=origin), axes


def _plot_image(
    values,
    *,
    ax=None,
    figsize=(6.0, 4.0),
    xlabel="x (um)",
    ylabel="y (um)",
    title=None,
    colorbar=True,
    show=True,
    xlim=None,
    ylim=None,
    overlay=None,
    bar_options=None,
    **image,
):
    fig, ax = _figure_axes(ax, figsize=figsize)
    im, _ = plot_field_view(ax, values, **image)
    if overlay is not None:
        overlay(ax)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if title:
        ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if colorbar:
        _add_field_colorbar(fig, ax, im, **(bar_options or {}))
    fig.tight_layout(pad=0.5)
    return _maybe_show(fig, show=show), ax


def _select_saved_field(da, *, frame=None, z=None, y=None):
    time = "t" if "t" in da.dims else "frame"
    if time in da.dims:
        da = da.isel({time: -1 if frame is None else int(frame)})
    if "z" in da.dims:
        da = (
            da.isel(z=da.sizes["z"] // 2)
            if z is None
            else da.sel(z=float(z), method="nearest")
        )
    if da.ndim > 2 and "y" in da.dims and y is not None:
        da = da.sel(y=float(y), method="nearest")
    return da.isel({dim: da.sizes[dim] // 2 for dim in da.dims[:-2]})


def _monitor_frequency_index(data, frequency, frequency_index: int | None = None):
    freqs = np.asarray(data.frequencies, dtype=float)
    if freqs.size == 0:
        raise ValueError(f"Monitor {data.name!r} has no DFT data.")
    if frequency is None:
        if frequency_index is None:
            return 0, freqs
        frequency = freqs[int(np.clip(frequency_index, 0, freqs.size - 1))]
    return int(np.argmin(np.abs(freqs - float(frequency)))), freqs


def _dft_view(
    data: AnalysisData,
    field: str,
    index: int,
    val,
    *,
    shape=(),
    normalization=None,
    scale=1.0,
) -> FieldView:
    # Convert just the requested frequency bin, even for full 3D sweeps.
    vector = field in {"E", "H"}
    names = tuple(field + a for a in "xyz") if vector else (field,)
    recorded = [name for name in names if name in data.fields]
    if not recorded:
        if shape and not vector:
            raise ValueError(f"No analysis field recorded for {field!r}.")
        if shape:
            raise ValueError(
                f"No DFT data recorded for derived field {field!r}. Expected at least one of: {', '.join(names)}."
            )
        label = "components" if vector else "component"
        raise ValueError(f"No DFT {label} found for field {field!r}.")
    norm = source_field_amplitude_normalization(normalization)
    divisor = (
        norm[index] if norm is not None and norm.size == data.frequencies.size else None
    )
    components = []
    expected = int(np.prod(shape)) if shape else None
    for name in recorded:
        samples = np.asarray(data.field(name)[index], dtype=np.complex128)
        if shape and samples.size != expected:
            raise ValueError(
                f"Recorded DFT plane has {samples.size} samples, but its exact "
                f"rectilinear coordinates require shape {shape} ({expected} samples)."
            )
        if divisor is not None and not abs(divisor) <= 1e-12:
            samples = samples / divisor
        components.append(samples.reshape(shape) * scale if shape else samples)
    return _field_view(components if vector else components[0], val=val, vector=vector)


def _edges_are_uniform(edges) -> bool:
    edges = np.asarray(edges, dtype=float)
    widths = np.diff(edges)
    if widths.size < 2:
        return True
    scale = max(1.0, float(np.max(np.abs(edges), initial=0.0)))
    tolerance = 8.0 * np.finfo(float).eps * scale
    return bool(np.allclose(widths, widths[0], rtol=1e-12, atol=tolerance))


def _field_colorbar_label(label: str, view: FieldView, units: str = "") -> str:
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
    if units:
        text += f" ({f'({units})^2' if view.power else units})"
    return text


def _add_field_colorbar(fig, ax, image, **kwargs):
    """Add a compact colorbar whose orientation follows the visible field extent."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    # A horizontal bar needs extra padding below the x-axis label.
    vertical = abs(y1 - y0) >= abs(x1 - x0)
    return fig.colorbar(
        image,
        ax=ax,
        location="right" if vertical else "bottom",
        fraction=0.05 if vertical else 0.075,
        pad=0.04 if vertical else 0.2,
        aspect=30 if vertical else 35,
        **kwargs,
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
    if not monitor.is_3d:
        raise ValueError("plot_dft_field expects a 3D plane monitor.")
    axis = monitor.plane_normal
    vertical, horizontal = _PLANE_AXES[axis]
    position = monitor.plane_position
    metadata = data.coordinates
    origin = metadata.coordinate_offset if origin is None else tuple(map(float, origin))
    index, _ = _monitor_frequency_index(data, frequency, frequency_index)
    sample_region, shape, x_edges, y_edges = _monitor_plane_edges(
        metadata, monitor, sample_region, origin
    )
    field_key = str(field)
    units = {"E": "V/um", "H": "A/um"}.get(field_key[:1].upper(), "")
    view = _dft_view(
        data,
        field_key,
        index,
        val,
        shape=shape,
        normalization=source_normalization if source_normalize else None,
        scale=_UM if units else 1.0,
    )
    graded = not all(map(_edges_are_uniform, (x_edges, y_edges)))
    coordinates = (
        dict(x_edges=x_edges, y_edges=y_edges)
        if graded
        else dict(extent=(x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]))
    )

    def overlay(ax):
        if overlay_core and data.materials is not None:
            section = _material_section(
                data, axis, position, origin, sample_region if graded else None
            )
            if section is not None:
                values, extent = section
                coords = coordinates if graded else dict(extent=extent)
                _overlay_core(
                    ax, values, view.magnitude, core_permittivity, eps_alpha, coords
                )
        if show_grid and metadata.grid is not None:
            style = dict(
                colors=grid_color,
                linewidths=float(grid_linewidth),
                alpha=float(grid_alpha),
            )
            ax.vlines(x_edges, y_edges[0], y_edges[-1], **style)
            ax.hlines(y_edges, x_edges[0], x_edges[-1], **style)

    plane_value = position - origin["xyz".index(axis)]
    label = _field_colorbar_label(
        display_field or field_key, view, units if show_units else ""
    )
    return _plot_image(
        view,
        ax=ax,
        figsize=figsize,
        xlabel=f"{horizontal} (um)",
        ylabel=f"{vertical} (um)",
        title=f"cross section at {axis}={plane_value / _UM:.2f} (um)",
        xlim=xlim,
        ylim=ylim,
        overlay=overlay,
        colorbar=colorbar,
        bar_options=dict(label=label, extend="max" if view.magnitude else "both"),
        show=show,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        percentile=percentile,
        aspect="equal",
        **coordinates,
    )


def _material_section(data, axis, position, origin, region):
    materials = data.materials
    eps = materials.permittivity
    if eps.ndim != 3 or not eps.size:
        return None
    if region is not None:
        # Apply the same intervals used for the monitor image to its material crop.
        selectors = []
        for name, offset, count in zip("zyx", materials.origin, eps.shape, strict=True):
            if name == axis:
                index = region.plane_index - offset
                if not 0 <= index < count:
                    return None
                selectors.append(index)
            else:
                interval = region.intervals[name]
                start, stop = interval.start - offset, interval.stop - offset
                if not 0 <= start < stop <= count:
                    return None
                selectors.append(slice(start, stop))
        return physical_crop(eps[tuple(selectors)]), None
    # Uniform snapshots can extend beyond the monitor. Resolve both the
    # plane and its public extent with the same slicer used for geometry.
    lengths = {
        name: getattr(data.coordinates, attr)
        or eps.shape["zyx".index(name)] * data.resolution
        for name, attr in _DESIGN_EXTENT.items()
    }
    try:
        section = extract_axis_aligned_slice(
            eps,
            axis=axis,
            step=data.resolution,
            position=position,
            origin=origin,
            lengths=lengths,
            unit=_UM,
        )
    except (ValueError, TypeError, IndexError, OverflowError):
        return None
    return section.values, section.extent


def _overlay_core(ax, values, magnitude, permittivity, alpha, coords):
    values = np.real(values)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return
    low = float(finite.min())
    high = float(finite.max() if permittivity is None else permittivity)
    core = values >= 0.5 * high
    if np.any(core):
        shade = np.clip((values[core] - low) / max(high - low, 1e-5), 0.0, 1.0)
        rgba = np.zeros((*values.shape, 4))
        rgba[core, :3] = (shade if magnitude else 1.0 - shade)[:, None]
        rgba[core, 3] = np.clip(float(alpha), 0.0, 1.0)
        plot_field_view(ax, rgba, cmap=None, aspect="equal", **coords)


def _monitor_extent_um(monitor, values, *, sim=None):
    arr = np.asarray(values)
    if arr.ndim == 1:
        length = max(arr.size - 1, 1)
        return (0.0, float(length), 0.0, 1.0), "sample", "sample"
    start, size = (
        np.asarray(getattr(monitor, name, ()), dtype=float).ravel()[:2]
        for name in ("start", "size")
    )
    if start.size == size.size == 2:
        offset = np.asarray(getattr(sim, "coordinate_offset", (0.0, 0.0)), dtype=float)
        bounds = np.column_stack((start, start + size))
        extent = (bounds - offset.reshape(-1)[:2, None]) / _UM
        return tuple(map(float, extent.flat)), "x", "y"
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
    if len(args) > 1:
        monitor_name, field_name = str(args[0]), args[1]
    elif args:
        first = str(args[0])
        if first in results.monitors:
            monitor_name = first
        else:
            field_name = first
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
        data = analysis_data(results, str(monitor_name))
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
        index, freqs = _monitor_frequency_index(data, frequency)
        freq = freqs[index]
        component = str(field_name or "Ez")
        if component in {"E", "H"} and str(val).lower() not in {
            "abs^2",
            "power",
            "intensity",
        }:
            val = "abs"
        values = _dft_view(data, component, index, val).values
        extent, x_dim, y_dim = _monitor_extent_um(monitor, values, sim=data.coordinates)
        title = f"{field_name or 'field'} at {freq * 1e-12:g} THz"
    else:
        from beamz.analysis.adapters import to_xarray

        fields = to_xarray(results)
        if fields is None or not getattr(fields, "data_vars", None):
            raise RuntimeError("No saved fields are available to plot.")
        name = field_name or next(iter(fields.data_vars))
        selected = _select_saved_field(fields[str(name)], frame=frame, z=z, y=y)
        values = _field_view(selected, val=val).values
        extent, (x_dim, y_dim) = _coord_extent_um(selected)
        title = str(name)
    if figsize is None:
        style["figsize"] = (6.0, 4.0)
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
    value_kind = str(val).lower()
    fields = tuple(map(str, field_names))
    selected_modes = tuple(map(int, mode_indices))
    f_idx = modes._frequency_index(f)
    shape = (len(selected_modes), len(fields))
    if ax is None:
        figsize = figsize or (4.0 * shape[1], 3.2 * shape[0])
        fig, axes = _pyplot().subplots(*shape, squeeze=False, figsize=figsize)
    else:
        axes = np.asarray(ax, dtype=object).reshape(shape)
        fig = axes.flat[0].figure
    # All modes in a solve share transverse coordinates and a colormap.
    if not cmap:
        cmap = {"real": "RdBu", "imag": "RdBu", "phase": "twilight"}.get(
            value_kind, "magma"
        )
    grid_edges = getattr(modes, "grid_edges", None)
    if grid_edges is None:
        grid_edges = ()
    edges = tuple(np.asarray(edge, dtype=float) / _UM for edge in grid_edges)
    mesh: dict[str, Any] = {}
    index_labels = ("grid index", "grid index")
    labels = index_labels
    if len(edges) in (1, 2):
        names = getattr(modes, "transverse_axes", None)
        if names is None or len(names) != len(edges):
            names = ("axis 0", "axis 1")[: len(edges)]
        mesh = dict(
            x_edges=edges[-1], y_edges=edges[0] if len(edges) == 2 else [-0.5, 0.5]
        )
        labels = (f"{names[-1]} (um)", f"{names[0]} (um)" if len(edges) == 2 else "")
    neffs = np.asarray(modes.neffs)[f_idx, list(selected_modes)]
    for col, name in enumerate(fields):
        if name not in _FIELD_COMPONENTS:
            raise ValueError(f"Unsupported modal field component {name!r}.")
        source = modes.e_fields if name[0] == "E" else modes.h_fields
        samples = np.asarray(source)[f_idx, :, "xyz".index(name[1])]
        for row, mode in enumerate(selected_modes):
            values = samples[mode]
            if not edges or values.ndim != len(edges):
                values = np.squeeze(values)
            coords = mesh if values.ndim == len(edges) else {}
            xlabel, ylabel = labels if coords else index_labels
            axis = axes[row, col]
            plot_field_view(axis, values, val=value_kind, cmap=cmap, **coords)
            axis.set(
                title=f"{name} mode {mode}, n_eff={np.real(neffs[row]):.4g}",
                xlabel=xlabel,
                ylabel=ylabel,
            )
    fig.suptitle(f"Mode fields at f={float(modes.frequencies[f_idx]):.6g} Hz")
    fig.tight_layout()
    return _maybe_show(fig, show=show), axes, neffs
