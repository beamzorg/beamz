from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, cast

import numpy as np

from beamz.design.structures import _positive

from ..schema import (
    ExtrudedPolygon as ExtrudedPolygon,
)
from ..schema import (
    Material,
    Object,
    Polygon,
    Scene,
)
from ..schema import (
    TaperedExtrudedPolygon as TaperedExtrudedPolygon,
)

_BUILTIN_MATERIALS_NEAR_1550_NM = {
    "air": Material(1.0),
    "si": Material(3.48**2),
    "silicon": Material(3.48**2),
    "sio2": Material(1.444**2),
    "oxide": Material(1.444**2),
    "sin": Material(2.0**2),
    "si3n4": Material(2.0**2),
}


def _polygons_by_layer(component: Any) -> Mapping[tuple[int, int], Any]:
    try:
        return component.get_polygons_points(by="tuple")
    except TypeError:
        return component.get_polygons_points(by_spec=True)


def _region_polygons(component, layer, masks, unit_scale):
    if callable(get_shapes := getattr(layer, "get_shapes", None)):
        scale = float(component.kcl.dbu) * unit_scale

        def ring(points):
            return tuple(
                (float(point.x) * scale, float(point.y) * scale) for point in points
            )

        region: Any = get_shapes(component)
        for polygon in region.each():
            holes = tuple(
                ring(polygon.each_point_hole(index)) for index in range(polygon.holes())
            )
            yield Polygon(ring(polygon.each_point_hull()), holes)
    elif isinstance(layer, (tuple, list)) and len(layer) == 2:
        for path in masks.get(tuple(map(int, layer)), ()):
            yield Polygon(
                tuple(map(tuple, np.asarray(path, dtype=float)[:, :2] * unit_scale))
            )


def _z_to_bias_profile(value: Any) -> tuple[np.ndarray, np.ndarray]:
    """Normalize tabulated bias or approximate a callable with fixed policy."""
    if callable(value):
        knots = {0.0, 1.0}

        @cache
        def evaluate(z: float) -> float:
            bias = float(cast(Any, value(z)))
            if not np.isfinite(bias):
                raise ValueError("z_to_bias callable returned a non-finite bias.")
            return bias

        def refine(z0: float, z1: float, depth: int) -> None:
            b0, b1 = evaluate(z0), evaluate(z1)
            probes = [z0 + portion * (z1 - z0) for portion in (0.25, 0.5, 0.75)]
            error = max(
                abs(evaluate(z) - (b0 + (z - z0) / (z1 - z0) * (b1 - b0)))
                for z in probes
            )
            if error <= 1e-3:
                return
            if depth >= 10:
                raise ValueError(
                    "z_to_bias callable did not converge within the importer policy."
                )
            middle = probes[1]
            knots.add(middle)
            refine(z0, middle, depth + 1)
            refine(middle, z1, depth + 1)

        refine(0.0, 1.0, 0)
        heights = sorted(knots)
        return np.asarray(heights), np.asarray(list(map(evaluate, heights)))

    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("z_to_bias must be a (normalized_z, bias) pair or callable.")
    z = np.asarray(value[0], dtype=float)
    bias = np.asarray(value[1], dtype=float)
    if z.ndim != 1 or bias.ndim != 1 or len(z) < 2 or len(z) != len(bias):
        raise ValueError(
            "z_to_bias coordinate and bias arrays must have equal length >= 2."
        )
    if (
        not np.isfinite(z).all()
        or not np.isfinite(bias).all()
        or np.any(np.diff(z) <= 0.0)
        or not np.isclose(z[0], 0.0)
        or not np.isclose(z[-1], 1.0)
        or z[0] < 0.0
        or z[-1] > 1.0
    ):
        raise ValueError(
            "z_to_bias coordinates must be finite, strictly increasing, "
            "and span normalized z=0 through z=1."
        )
    return z, bias


def _level_profile(level, name, z_start, z_end, unit_scale):
    bias_value = getattr(level, "bias", 0.0)
    if bias_value is not None and not np.isscalar(bias_value):
        raise ValueError(f"Layer {name!r}: only scalar bias is supported.")
    mask_bias = float(cast(Any, bias_value) or 0.0) * unit_scale
    sidewall = float(getattr(level, "sidewall_angle", 0.0) or 0.0)
    reference = float(getattr(level, "width_to_z", 0.0) or 0.0)
    if (
        not np.isfinite([mask_bias, sidewall, reference]).all()
        or abs(sidewall) >= 89
        or not 0 <= reference <= 1
    ):
        raise ValueError(f"Layer {name!r}: invalid bias, sidewall angle or width_to_z.")
    downward = z_end < z_start
    lower, upper = sorted((z_start, z_end))
    if downward:
        sidewall, reference = -sidewall, 1.0 - reference
    profile = getattr(level, "z_to_bias", None)
    segments = [(lower, upper, mask_bias, sidewall, reference)]
    margin = abs(mask_bias) + (upper - lower) * abs(np.tan(np.radians(sidewall)))
    kind = "sidewall"
    if profile is not None:
        try:
            heights, bias = _z_to_bias_profile(profile)
        except ValueError as exc:
            raise ValueError(f"Layer {name!r}: {exc}") from exc
        # GDSFactory's default zero profile must not disable sidewalls.
        if np.any(bias):
            if sidewall:
                raise ValueError(
                    f"Layer {name!r}: specify sidewall_angle or z_to_bias, not both."
                )
            if downward:
                heights, bias = 1 - heights[::-1], bias[::-1]
            margin += float(np.max(np.abs(bias))) * unit_scale
            kind = "tabulated"
            knots = lower + heights * (upper - lower)
            offsets = mask_bias + bias * unit_scale
            angles = np.degrees(np.arctan2(-np.diff(offsets), np.diff(knots)))
            segments = [
                (bottom, top, offset, float(angle), 0.0)
                for bottom, top, offset, angle in zip(
                    knots[:-1], knots[1:], offsets[:-1], angles, strict=True
                )
            ]
    if callable(profile):
        return tuple(segments), margin, "sampled callable", 1e-3 * unit_scale
    return tuple(segments), margin, kind, 0.0


@dataclass(frozen=True)
class _Layer:
    name: str
    polygons: tuple
    background: bool
    port_layers: frozenset
    z_bounds: tuple[float, float]
    material: str
    mesh_order: int
    priority: int
    segments: tuple
    margin: float
    profile: str
    tolerance: float

    def geometry(self, bounds):
        lower, upper = self.z_bounds
        if not np.isfinite(self.z_bounds).all():
            raise ValueError(f"Layer {self.name!r}: zmin and thickness must be finite.")
        if lower == upper:
            return "zero thickness", ()
        if bounds is not None and (upper <= bounds[0][2] or lower >= bounds[1][2]):
            return "outside bounds", ()
        polygons = self.polygons
        if self.background:
            if bounds is None:
                raise ValueError(
                    f"Layer {self.name!r}: background fills require bounds."
                )
            polygons = _fill_polygons(polygons, bounds, self.margin)
        if not polygons:
            return "empty mask", ()
        if bounds is not None and not _intersects_bounds(polygons, bounds, self.margin):
            return "outside bounds", ()
        shapes = []
        for polygon in polygons:
            for bottom, top, offset, angle, reference in self.segments:
                parts = (
                    Polygon._from_area(polygon._area().buffer(offset))
                    if offset
                    else (polygon,)
                )
                shapes.extend(
                    part._extrude(bottom, top, angle, reference) for part in parts
                )
        return ("included" if shapes else "empty after bias"), tuple(shapes)


def _resolve_levels(
    levels,
    *,
    material_map: Mapping[str, Material | float] | None = None,
    use_builtin_materials: bool = False,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    padding: tuple[float, float] | None = None,
):
    """Convert a GDSFactory component and PDK layer stack.

    GDSFactory layout and layer-stack coordinates are conventionally expressed
    in micrometres, hence the default ``unit_scale=1e-6``. PDK material names
    must be resolved through ``material_map``. Set ``use_builtin_materials=True``
    only to opt into nondispersive Si/SiO2/SiN approximations near 1.55 µm.
    """

    if not isinstance(use_builtin_materials, (bool, np.bool_)):
        raise TypeError("use_builtin_materials must be a boolean.")
    lookup = _BUILTIN_MATERIALS_NEAR_1550_NM.copy() if use_builtin_materials else {}
    for key, value in (material_map or {}).items():
        lookup[str(key).strip().lower()] = (
            value if isinstance(value, Material) else Material(float(value))
        )
    groups = []
    reports = {}
    next_id = 1
    # Patterned layers must be resolved before fills that infer domain bounds.
    for level in sorted(levels, key=lambda layer: layer.background):
        if level.background and bounds is None and padding is not None:
            bounds = _geometry_bounds(groups, padding)
        status, shapes = level.geometry(bounds)
        record: dict[str, Any] = dict(
            name=level.name,
            z_bounds=level.z_bounds,
            material=level.material,
            status=status,
            object_ids=(),
        )
        reports[level.name] = record
        if not shapes:
            continue
        material = level.material.strip().lower()
        if material not in lookup:
            raise ValueError(
                f"No BeamZ raster material is configured for PDK material "
                f"{material!r} on layer {level.name!r}. Pass material_map=... "
                "with the intended wavelength-dependent model, or explicitly set "
                "use_builtin_materials=True for approximate 1.55 µm constants."
            )
        groups.append((level, lookup[material], shapes))
        record.update(
            mesh_order=level.mesh_order,
            object_ids=tuple(range(next_id, next_id + len(shapes))),
            bias_tolerance=level.tolerance,
            profile=level.profile,
        )
        next_id += len(shapes)
    if not groups:
        raise ValueError("No physical layer-stack levels matched component polygons.")
    if bounds is None and padding is not None:
        bounds = _geometry_bounds(groups, padding)
    return groups, tuple(reports[level.name] for level in levels), bounds


def _validate_bounds(bounds):
    if bounds is None:
        return None
    values = np.asarray(bounds, dtype=float)
    if (
        values.shape != (2, 3)
        or not np.isfinite(values).all()
        or np.any(values[1] <= values[0])
    ):
        raise ValueError(
            "bounds must be finite increasing ((xmin, ymin, zmin), (xmax, ymax, zmax)) in metres."
        )
    return (tuple(float(x) for x in values[0]), tuple(float(x) for x in values[1]))


def _fill_polygons(exclusions, bounds, profile_margin):
    from shapely.geometry import box
    from shapely.ops import unary_union

    # The outside rectangle is a computational boundary, not a tapered material
    # interface. Extend it beyond the domain before applying an exclusion profile.
    margin = max(np.subtract(bounds[1], bounds[0])) * 2 + profile_margin
    area = box(*np.subtract(bounds[0][:2], margin), *np.add(bounds[1][:2], margin))
    if exclusions:
        area = area.difference(unary_union([polygon._area() for polygon in exclusions]))
    return Polygon._from_area(area)


def from_gdsfactory(
    component: Any,
    layer_stack: Any,
    *,
    material_map: Mapping[str, Material | float] | None = None,
    use_builtin_materials: bool = False,
    background: Material | None = None,
    unit_scale: float = 1e-6,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    fill_levels: Sequence[str] = (),
) -> Scene:
    """Resolve each physical LayerStack level into metre-valued raster geometry.

    ``bounds`` sets the domain used by background fills and skips outside levels;
    source geometry is retained so a crop never changes a sidewall reference.
    Rasterize on a grid within these bounds. ``fill_levels`` selects full-domain
    slabs in older PDKs; background metadata and exclusions are also supported.
    Materials are explicit unless approximate 1.55 µm constants are opted into.
    """
    groups, _, _ = _resolve_levels(
        _read_stack(component, layer_stack, unit_scale, fill_levels),
        material_map=material_map,
        use_builtin_materials=use_builtin_materials,
        bounds=_validate_bounds(bounds),
    )
    material_ids = {Material() if background is None else background: 0}
    objects = []
    for level, material, shapes in groups:
        material_id = material_ids.setdefault(material, len(material_ids))
        for shape in shapes:
            objects.append(
                Object(shape, material_id, level.priority, id=len(objects) + 1)
            )
    return Scene(tuple(material_ids), tuple(objects))


def _geometry_bounds(groups, padding):
    if not groups:
        raise ValueError(
            "Cannot infer bounds without patterned geometry; pass bounds explicitly."
        )
    boxes = [shape._bounds() for _, _, shapes in groups for shape in shapes]
    lower, upper = zip(*boxes, strict=True)
    pad = np.array([padding[0], padding[0], padding[1]])
    return _validate_bounds((np.min(lower, axis=0) - pad, np.max(upper, axis=0) + pad))


def _intersects_bounds(polygons, bounds, margin):
    from shapely.geometry import box

    domain = box(*bounds[0][:2], *bounds[1][:2])
    for polygon in polygons:
        area = polygon._area()
        # Conservative envelope across the whole taper/profile, including holes.
        if margin:
            area = area.buffer(margin, join_style="mitre")
        if area.intersection(domain).area > 0:
            return True
    return False


def _mesh_order(level):
    return int(
        (getattr(level, "info", None) or {}).get(
            "mesh_order", getattr(level, "mesh_order", 3)
        )
    )


def _read_stack(component, stack, unit_scale=1e-6, fill_levels=()):
    unit_scale = _positive("unit_scale", unit_scale)
    levels = getattr(stack, "layers", {})
    if unknown := set(fill_levels) - set(levels):
        raise ValueError(f"Unknown fill_levels: {sorted(unknown)}.")
    masks = _polygons_by_layer(component)
    # Low mesh orders and later ties win. User objects stay above the stack.
    orders = {name: _mesh_order(level) for name, level in levels.items()}
    ranked = sorted(orders, key=lambda name: -orders[name])
    priorities = dict(zip(ranked, range(-len(ranked), 0), strict=True))
    result = []
    for name, level in levels.items():
        fill = name in fill_levels or bool(getattr(level, "background", False))
        layer = getattr(level, "layer", None)
        polygons = []
        if fill:
            for exclusion in getattr(level, "background_exclude_layers", ()):
                from gdsfactory.technology import LogicalLayer

                if not hasattr(exclusion, "get_shapes"):
                    exclusion = LogicalLayer(layer=exclusion)
                polygons.extend(
                    _region_polygons(component, exclusion, masks, unit_scale)
                )
        else:
            polygons.extend(_region_polygons(component, layer, masks, unit_scale))
        start = float(level.zmin) * unit_scale
        end = start + float(level.thickness) * unit_scale
        profile = (
            _level_profile(level, name, start, end, unit_scale)
            if polygons or fill
            else ((), 0.0, "sidewall", 0.0)
        )
        sources = _source_layers(layer) | _source_layers(
            getattr(level, "derived_layer", None)
        )
        result.append(
            _Layer(
                str(name),
                tuple(polygons),
                fill,
                frozenset(sources),
                (min(start, end), max(start, end)),
                str(getattr(level, "material", "")),
                orders[name],
                priorities[name],
                *profile,
            )
        )
    return tuple(result)


def _source_layers(expression):
    if expression is None:
        return set()
    if isinstance(expression, (tuple, list)) and len(expression) == 2:
        return {tuple(expression)}
    if isinstance(expression, (int, str)):
        import gdsfactory as gf

        return {tuple(gf.get_layer_tuple(cast(Any, expression)))}
    if (layer := getattr(expression, "layer", None)) is not None:
        return _source_layers(layer)
    layers = _source_layers(getattr(expression, "layer1", None))
    if getattr(expression, "operation", None) != "not":
        layers |= _source_layers(getattr(expression, "layer2", None))
    return layers
