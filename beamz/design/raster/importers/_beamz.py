from __future__ import annotations

from typing import Any

import numpy as np

from beamz._cache_tokens import HashToken, cache_token
from beamz.design import structures

from ..schema import (
    Box,
    Cylinder,
    ExtrudedPolygon,
    Material,
    Object,
    Polygon,
    Scene,
    Sphere,
    TaperedExtrudedPolygon,
)


def _same_coordinate(first: float, second: float) -> bool:
    tolerance = 16.0 * np.finfo(float).eps * max(abs(first), abs(second))
    return abs(first - second) <= tolerance


def _extrude(
    item, size, padded, z, end, sidewall
) -> ExtrudedPolygon | TaperedExtrudedPolygon:
    vertices, holes = structures._outline(item)
    if len(vertices) < 3:
        raise TypeError(f"Unsupported BeamZ structure {type(item).__name__}.")
    # Continue full edges only. Leave isolated boundary vertices in place.
    for axis in (0, 1):
        if size[axis] == padded[axis]:
            continue
        on_edge = [_same_coordinate(p[axis], size[axis]) for p in vertices]
        points = list(vertices)
        for i, (x, y) in enumerate(vertices):
            if on_edge[i] and (on_edge[i - 1] or on_edge[(i + 1) % len(vertices)]):
                points[i] = (padded[0], y) if axis == 0 else (x, padded[1])
        vertices = tuple(points)
    reference = float(getattr(item, "width_to_z", 0.0) or 0.0)
    return Polygon(vertices, holes)._extrude(z, end, sidewall, reference)


def from_beamz(
    design: Any,
    *,
    two_dimensional_depth: float = 1.0,
    padded_size: tuple[float, float, float] | None = None,
) -> Scene:
    """Convert a BeamZ ``Design`` without invoking its existing rasterizer.

    Painter order becomes increasing object priority. A 2D BeamZ design is
    extruded through ``two_dimensional_depth``; that depth cancels from area
    fractions when a single z cell spanning the same interval is used.
    """

    planar = design.depth == 0
    if planar and two_dimensional_depth <= 0:
        raise ValueError("two_dimensional_depth must be positive.")
    physical_size = (float(design.width), float(design.height), float(design.depth))
    padded_size = physical_size if padded_size is None else padded_size

    materials: list[Material] = []
    material_ids: dict[HashToken, int] = {}

    def add_material(value: Any) -> int:
        material = (
            value
            if isinstance(value, Material)
            else Material(*value.get_sample(0.0, 0.0, None))
        )
        key = cache_token(material.cache_spec())
        if key not in material_ids:
            material_ids[key] = len(materials)
            materials.append(material)
        return material_ids[key]

    background_id = add_material(design.background)
    objects = []
    height = float(two_dimensional_depth) if planar else padded_size[2]

    def upper(value: float, axis: int) -> float:
        return (
            padded_size[axis] if _same_coordinate(value, physical_size[axis]) else value
        )

    for index, item in enumerate(design.structures, start=1):
        material_id = add_material(item.material)
        if isinstance(item, structures.Sphere):
            x, y, z = item.center
            radius = float(item.radius)
            if planar:
                # The design plane cuts the sphere at z=0.
                squared = radius**2 - z**2
                if squared <= 0.0:
                    continue
                geometry = Cylinder((x, y), float(np.sqrt(squared)), 0.0, height)
            else:
                geometry = Sphere((x, y, z), radius)
        elif isinstance(item, structures.Box):
            x, y, z = item.lower
            right, top, end = item.upper
            if planar or z == end:
                z, end = 0.0, height
            geometry = Box((x, y, z), (upper(right, 0), upper(top, 1), upper(end, 2)))
        else:
            sidewall = float(getattr(item, "sidewall_angle", 0.0) or 0.0)
            z = 0.0 if planar else float(getattr(item, "z", 0.0) or 0.0)
            depth = float(getattr(item, "depth", 0.0) or design.depth)
            end = height if planar else upper(z + depth, 2)
            if isinstance(item, structures.Rectangle) and not sidewall:
                x, y, _ = item.vertices[0]
                right, top, _ = item.vertices[2]
                geometry = Box((x, y, z), (upper(right, 0), upper(top, 1), end))
            else:
                geometry = _extrude(item, physical_size, padded_size, z, end, sidewall)
        objects.append(Object(geometry, material_id, index, index))
    return Scene(tuple(materials), tuple(objects), background_id)
