"""Import and export GDS layouts as BeamZ designs.

The module has no import-time dependency on gdsfactory. Install ``beamz[gds]``
before calling its public functions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping

import numpy as np

from beamz.const import µm
from beamz.design.core import Design, _unify_polygons
from beamz.design.materials import Material, _static_values
from beamz.design.structures import Box, Polygon, Rectangle
from beamz.devices.ports import Port

Layer = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _ImportView:
    bounds: tuple[Sequence[float], Sequence[float]] | None
    padding: tuple[float, float]
    port_overlap: float
    validate_source: bool = False

    def __post_init__(self):
        if self.bounds is not None:
            from .raster.importers.gdsfactory import _validate_bounds

            if any(self.padding):
                raise ValueError(
                    "Choose bounds or padding, not both; "
                    "use zero padding with explicit bounds."
                )
            object.__setattr__(self, "bounds", _validate_bounds(self.bounds))


@dataclass(frozen=True, slots=True)
class _ImportSource:
    render: Callable[..., tuple[Design, tuple[Port, ...], tuple, tuple]]
    bounds: Any
    design: Design


@dataclass(frozen=True, slots=True)
class ImportedComponent:
    """A layout component converted into simulation-ready BeamZ objects.

    Attributes
    ----------
    design
        Imported and extruded simulation geometry in local design coordinates.
    ports
        Canonical modal ports at the original component port planes.
    component_name
        Name reported by the source layout component.
    world_origin
        Translation from local design coordinates to centered world coordinates.
    source_origin
        Add this metre-valued translation to local coordinates to recover the
        original layout/LayerStack frame.
    report
        Immutable per-level statuses, source z bounds, effective mesh orders,
        profile policy and associated optical ports. Empty in simple mode.
    """

    design: Design
    ports: tuple[Port, ...]
    component_name: str
    world_origin: tuple[float, float, float]
    source_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    report: tuple[Mapping[str, Any], ...] = ()
    _source: _ImportSource | None = field(default=None, repr=False, compare=False)

    def port(self, name: str) -> Port:
        """Return a port by name."""
        for port in self.ports:
            if port.name == name:
                return port
        available = ", ".join(port.name for port in self.ports) or "none"
        raise KeyError(f"Unknown port {name!r}; available ports: {available}.")


def _gdsfactory(*, activate_pdk=True):
    try:
        import gdsfactory as gf  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "GDS support requires BeamZ's optional layout dependency. "
            "Install it with `pip install beamz[gds]`."
        ) from exc
    if activate_pdk:
        try:
            gf.get_active_pdk()
        except ValueError:
            generic_pdk = getattr(getattr(gf, "gpdk", None), "get_generic_pdk", None)
            if generic_pdk is None:
                raise
            generic_pdk().activate()
    return gf


def _resolve_component(component: Any, settings: Mapping[str, Any] | None):
    gf = _gdsfactory()
    try:
        return gf.get_component(component, settings=dict(settings or {}))
    except Exception as exc:
        raise ValueError(f"Could not resolve layout component {component!r}.") from exc


def _polygons_on_layer(component: Any, layer: Layer) -> tuple[np.ndarray, ...]:
    polygons_by_layer = component.get_polygons_points(by="tuple")
    polygons = tuple(
        np.asarray(points, dtype=float)[:, :2]
        for points in polygons_by_layer.get(tuple(layer), ())
    )
    if not polygons:
        raise ValueError(
            f"Layer {tuple(layer)} is absent from component {component.name!r}; "
            f"available layers: {sorted(polygons_by_layer)}."
        )
    return polygons


@dataclass(frozen=True, slots=True)
class _PortDatum:
    name: str
    layer: Layer
    center: tuple[float, float]
    width: float
    axis: int
    direction: Literal["+", "-"]

    def local(self, origin):
        return replace(self, center=tuple(np.subtract(self.center, origin[:2])))

    def optical(self, z, low, high):
        """Span the active stack symmetrically around the optical core."""
        size = [self.width, self.width, 2.0 * max(z - low, high - z)]
        size[self.axis] = 0.0
        return Port(
            center=(*self.center, z),
            size=tuple(size),
            name=self.name,
            direction=self.direction,
        )


def _component_ports(component: Any) -> tuple[_PortDatum, ...]:
    ports = []
    for port in component.ports:
        if getattr(port, "port_type", "optical") != "optical":
            continue
        orientation = float(port.orientation) % 360.0
        if not np.isfinite(orientation):
            raise ValueError(f"Port {port.name!r} orientation must be finite.")
        quadrant = round(orientation / 90.0) % 4
        if abs((orientation - 90 * quadrant + 180) % 360 - 180) > 1e-6:
            raise ValueError(
                f"Port {port.name!r} has unsupported orientation {orientation}; "
                "BeamZ requires axis-aligned ports."
            )
        info = component.kcl.layout.get_info(port.layer)
        center = getattr(port, "dcenter", port.center)
        ports.append(
            _PortDatum(
                str(port.name),
                (info.layer, info.datatype),
                (float(center[0]) * µm, float(center[1]) * µm),
                float(getattr(port, "dwidth", port.width)) * µm,
                quadrant % 2,
                "-" if quadrant < 2 else "+",
            )
        )
    return tuple(ports)


def _extend_stack_polygon(polygon, ports, bounds):
    """Continue each intersecting process footprint through a port datum.

    Union before tapering keeps longitudinal seams out of the physical geometry
    and continues slab/cladding footprints along with the port's core.
    """
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union

    area = polygon._area()
    limits = area.bounds
    additions = [area]
    for port in ports:
        i = port.axis
        plane = port.center[i] + bounds[0][i]
        edge = bounds[0 if port.direction == "+" else 1][i]
        if plane == edge or not limits[i] <= plane <= limits[i + 2]:
            continue
        # Intersect at the actual port datum so extensions never bridge gaps.
        span = sorted((plane, edge))
        line = LineString([(plane, p[1]) if i == 0 else (p[0], plane) for p in bounds])
        section = area.intersection(line)
        for part in getattr(section, "geoms", (section,)):
            if part.geom_type == "LineString" and not part.is_empty:
                rectangle = list(part.bounds)
                low, high = rectangle[1 - i :: 2]
                if high > low:
                    rectangle[i::2] = span
                    additions.append(box(*rectangle))
    return polygon._from_area(unary_union(additions))


def _stack_ports(ports, port_levels, groups, bounds):
    origin = bounds[0]
    extent = np.subtract(bounds[1], origin)
    ports = tuple(port.local(origin) for port in ports)
    if port_levels.keys() - {port.name for port in ports}:
        raise ValueError("port_levels contains unknown optical port names.")
    active = [level for level, _, _ in groups]
    associations = {}
    optical = []
    for port in ports:
        key = port.name
        if key in port_levels:
            candidates = [level for level in active if level.name == port_levels[key]]
        else:
            candidates = [level for level in active if port.layer in level.port_layers]
        if not candidates:
            raise ValueError(f"Port {key!r} has no physical level; set port_levels.")
        # Overlapping core/slab levels share a port: the winning level supplies
        # its datum. Vertically separated levels require an explicit selection.
        minima, maxima = zip(*(level.z_bounds for level in candidates), strict=True)
        if max(minima) >= min(maxima):
            raise ValueError(f"Port {key!r} maps to multiple heights; set port_levels.")
        winner = max(candidates, key=lambda level: level.priority)
        associations.setdefault(winner.name, []).append(key)
        position = np.array((*port.center, np.mean(winner.z_bounds) - origin[2]))
        if not np.all((position >= 0) & (position <= extent)):
            raise ValueError(f"Port {key!r} lies outside bounds.")
        low, high = winner.z_bounds
        center = 0.5 * ((low - origin[2]) + (high - origin[2]))
        optical.append(port.optical(center, 0, extent[2]))
    return ports, tuple(optical), associations


def _stack_source(component, stack, material_map, fill_levels, port_levels, unify=True):
    if material_map is None:
        raise ValueError("layer_stack requires an explicit material_map.")
    from .raster.importers.gdsfactory import _read_stack

    levels = _read_stack(component, stack, fill_levels=fill_levels)
    locate = partial(_stack_ports, _component_ports(component), dict(port_levels or {}))
    return partial(_import_stack, levels, dict(material_map), locate, unify)


def _import_stack(
    levels, material_map, locate, unify, view: _ImportView, *, extend_ports
):
    from .raster.importers.gdsfactory import _resolve_levels, _validate_bounds

    resolve = partial(_resolve_levels, levels, material_map=material_map)
    check = view.validate_source and any(view.padding)
    refill = check and any(level.background for level in levels)
    groups, report, bounds = resolve(
        bounds=view.bounds,
        padding=(0.0, 0.0) if check else view.padding,
        collect_report=not refill,
    )
    if check:
        # Validate ports before padding. Only fills depend on the padded domain.
        locate(groups, bounds)
        if refill:
            del groups, report
            groups, report, bounds = resolve(padding=view.padding)
        else:
            xy, z = view.padding
            offsets = np.outer((-1, 1), (xy, xy, z))
            bounds = _validate_bounds(np.add(bounds, offsets))
    assert bounds is not None  # The design path always supplies padding.
    origin = bounds[0]
    ports, optical, associations = locate(groups, bounds)
    structures = []
    for level, material, shapes in sorted(groups, key=lambda group: group[0].priority):
        group = tuple(
            _local_polygon(polygon, shape, origin, material)
            for shape in shapes
            for polygon in (
                _extend_stack_polygon(shape.polygon, ports, bounds)
                if extend_ports and not level.background
                else (shape.polygon,)
            )
        )
        # Unify only within a process level: merging across priorities changes ownership.
        structures.extend(_unify_polygons(group) if unify else group)
    design = Design(*np.subtract(bounds[1], origin), structures=structures)
    records = tuple(
        MappingProxyType(dict(entry, ports=tuple(associations.get(entry["name"], ()))))
        for entry in report
    )
    return design, optical, origin, records


def _local_polygon(polygon, shape, origin, material):
    def ring(points):
        return ((x - origin[0], y - origin[1]) for x, y in points)

    return Polygon(
        vertices=ring(polygon.exterior),
        interiors=map(ring, polygon.holes),
        z=shape.z_min - origin[2],
        depth=shape.z_max - shape.z_min,
        material=material,
        sidewall_angle=getattr(shape, "sidewall_angle_degrees", 0),
        width_to_z=getattr(shape, "width_to_z", 0),
    )


def import_component(
    component: Any = "mmi1x2",
    *,
    layer: Layer = (1, 0),
    n_core: float = 3.47,
    n_clad: float = 1.44,
    core_thickness: float = 0.22e-6,
    clad_below: float = 1.0e-6,
    clad_above: float = 1.0e-6,
    xy_padding: float = 0.0,
    z_padding: float = 0.0,
    extend_ports: bool = False,
    port_overlap: float = 0.0,
    settings: Mapping[str, Any] | None = None,
    layer_stack: Any | None = None,
    material_map: Mapping[str, Material | float] | None = None,
    unify: bool = True,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    fill_levels: Sequence[str] = (),
    port_levels: Mapping[str, str] | None = None,
) -> ImportedComponent:
    """Convert a gdsfactory component or active-PDK cell into a BeamZ design.

    Optional PDK stack interpretation is explicit: pass a gdsfactory
    ``LayerStack`` through ``layer_stack``. Cell names are resolved by
    ``gdsfactory.get_component``, so the active PDK remains the authority for
    component discovery.

    Parameters
    ----------
    component
        Component object, callable, or cell specification understood by
        gdsfactory.
    layer
        GDS layer and datatype containing the imported core geometry.
    n_core, n_clad
        Refractive indices used for core and simple cladding materials.
    core_thickness, clad_below, clad_above
        Simple vertical geometry in metres, used when ``layer_stack`` is absent.
    xy_padding, z_padding
        Legacy geometry-view padding in metres. For simulation preparation,
        specify padding once through gdsfactory.Settings instead.
    extend_ports
        Extend imported waveguides from their port planes to the domain edges.
    port_overlap
        Inward overlap between imported polygons and port extensions.
    settings
        Settings forwarded to gdsfactory component resolution.
    layer_stack
        Optional explicit gdsfactory PDK layer stack.
    material_map
        Mapping from PDK material names to BeamZ materials or permittivities.
        Required with layer_stack. Supplied objects are preserved, including
        tensors and dispersion; process material names are never guessed.
    bounds
        Optional ((xmin, ymin, zmin), (xmax, ymax, zmax)) crop in metres in the
        source stack frame. Mutually exclusive with padding. Source taper
        references are retained outside the crop.
    fill_levels
        Names of levels to fill across the domain, including older PDKs without
        background metadata. Background exclusions remain holes.
    port_levels
        Explicit port-name to physical-level mapping when several heights share
        a mask. Overlapping core/slab levels otherwise use mesh-order priority.
    unify
        Merge compatible touching polygons within each physical level. Levels
        retain their separate priority. Port extension continues full footprints;
        port_overlap is only needed by the simple no-stack extrusion.
    """
    for name, value in (
        ("xy_padding", xy_padding),
        ("z_padding", z_padding),
        ("port_overlap", port_overlap),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    view = _ImportView(bounds, (xy_padding, z_padding), port_overlap)
    component = _resolve_component(component, settings)
    if layer_stack is not None:
        render = _stack_source(
            component, layer_stack, material_map, fill_levels, port_levels, unify
        )
    else:
        if material_map is not None:
            raise ValueError(
                "material_map requires layer_stack; use n_core/n_clad for simple extrusion."
            )
        if bounds is not None or fill_levels or port_levels:
            raise ValueError("bounds, fill_levels and port_levels require layer_stack.")
        render = partial(
            _import_simple,
            _polygons_on_layer(component, layer),
            _component_ports(component),
            unify=unify,
            core=Material(float(n_core) ** 2),
            cladding=Material(float(n_clad) ** 2),
            layers=tuple(map(float, (clad_below, core_thickness, clad_above))),
        )

    return _render_import(render, str(component.name), view, extend_ports=extend_ports)


def _render_import(render, name, view: _ImportView, *, extend_ports):
    design, ports, origin, report = render(view, extend_ports=extend_ports)
    world = (-0.5 * design.width, -0.5 * design.height, float(origin[2]))
    source = _ImportSource(render, view.bounds, design)
    return ImportedComponent(design, ports, name, world, origin, report, source)


def _import_simple(
    polygons, ports, view: _ImportView, *, core, cladding, layers, unify, extend_ports
):
    if view.bounds is not None:
        raise ValueError("bounds requires layer_stack.")

    xy_padding, z_padding = view.padding
    below, thickness, above = layers
    points = np.vstack(polygons)
    lower = points.min(axis=0)
    extent = (points.max(axis=0) - lower) * µm + 2.0 * float(xy_padding)
    origin = lower * µm - xy_padding
    ports = tuple(port.local(origin) for port in ports)
    z = float(z_padding) + below
    top = z + thickness
    depth = top + above + float(z_padding)

    # Collect the simple extrusion and any extensions before freezing a Design.
    profile = dict(z=z, depth=top - z, material=core)
    structures: list[Polygon | Rectangle] = [
        Polygon(((path - lower) * µm + float(xy_padding)).tolist(), **profile)
        for path in polygons
    ]
    if extend_ports:
        overlap = float(view.port_overlap)
        for port in ports:
            axis = port.axis
            position = list(port.center)
            size = [port.width] * 2
            edge, offset = (
                (0.0, overlap) if port.direction == "+" else (extent[axis], -overlap)
            )
            start = position[axis] + offset
            position[axis] = min(start, edge)
            position[1 - axis] -= 0.5 * port.width
            size[axis] = abs(edge - start)
            structures.append(Rectangle(position, *size, **profile))
    group = _unify_polygons(tuple(structures)) if unify else structures
    design = Design(*extent, depth=depth, background=cladding, structures=group)
    center = 0.5 * (z + top)
    optical = tuple(
        port.optical(center, z_padding, depth - z_padding) for port in ports
    )
    return design, optical, (*origin, -z), ()


def import_gds(path: str | Path, **kwargs: Any) -> ImportedComponent:
    """Read a GDS file and convert its top component into a BeamZ design.

    Additional keyword arguments are forwarded to :func:`import_component`.
    """
    gf = _gdsfactory()
    source = Path(path)
    try:
        component = gf.read.import_gds(source)
    except Exception as exc:
        raise ValueError(f"Could not read GDS file {source}.") from exc
    return import_component(component, **kwargs)


def _add_polygon(cell, structure, layer_index, *, kdb, precision):
    vertices = getattr(structure, "vertices", ())
    if not vertices:
        raise TypeError(f"GDS export does not support {type(structure).__name__}.")
    limit = precision * (np.iinfo(np.int32).max - 1)

    def points(ring):
        xy = np.asarray(ring, dtype=float)[:, :2]
        if not np.isfinite(xy).all():
            raise ValueError("GDS coordinates must be finite.")
        if np.any(np.abs(xy) > limit):
            raise ValueError("GDS precision is too fine for the exported coordinates.")
        return [kdb.DPoint(float(x / µm), float(y / µm)) for x, y in xy]

    polygon = kdb.DPolygon(points(vertices))
    for hole in getattr(structure, "interiors", ()):
        polygon.insert_hole(points(hole))
    cell.shapes(layer_index).insert(polygon)


def export_gds(
    design: Design,
    path: str | Path,
    *,
    cell_name: str = "beamz_design",
    precision: float = 1e-9,
    layer_map: Mapping[Material, Layer] | None = None,
) -> Path:
    """Export planar structures to GDS with an explicit coordinate precision.

    ``precision`` is the database grid in metres (default 1 nm). A private
    KLayout database avoids quantization through gdsfactory's global grid.
    Coordinates remain in GDS micrometres. Interior rings remain holes.

    By default, equal materials share automatically assigned layers. An explicit
    ``layer_map={material: (layer, datatype)}`` selects only those materials,
    e.g. the core mask without low-index region-clearing polygons. Volumetric
    structures without a planar projection are rejected explicitly.
    """
    if not np.isfinite(precision) or precision <= 0:
        raise ValueError("precision must be finite and positive (metres).")
    if layer_map is not None:
        for layer in layer_map.values():
            if len(layer) != 2 or any(
                isinstance(v, bool)
                or not isinstance(v, (int, np.integer))
                or not 0 <= v <= 65535
                for v in layer
            ):
                raise ValueError("GDS layer/datatype must be integers in [0, 65535].")
    gf = _gdsfactory(activate_pdk=False)
    layout = gf.kdb.Layout()
    layout.dbu = precision / µm
    cell = layout.create_cell(cell_name)
    material_layers: dict[tuple[float, ...], Layer] = {}
    count = 0
    for structure in design.unified_polygons().structures:
        material = getattr(structure, "material", None)
        if material is None or getattr(structure, "is_pml", False):
            continue
        if layer_map is not None and material not in layer_map:
            continue
        if isinstance(structure, Box):
            structure = structure.to_rectangle()
        material_key = tuple(map(float, _static_values(material, (1.0, 1.0, 0.0))))
        layer = (
            layer_map[material]
            if layer_map is not None
            else material_layers.setdefault(material_key, (len(material_layers), 0))
        )
        _add_polygon(
            cell, structure, layout.layer(*layer), kdb=gf.kdb, precision=precision
        )
        count += 1
    if not count:
        raise ValueError("The design has no planar material structures to export.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    layout.write(str(destination))
    return destination


__all__ = ["ImportedComponent", "export_gds", "import_component", "import_gds"]
