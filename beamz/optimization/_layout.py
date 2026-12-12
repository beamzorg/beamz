"""Optional Euclidean checks on the final painted layout, independent of FDTD."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from shapely.geometry import Polygon

from beamz.design.core import _material_key
from beamz.design.materials import MaterialProtocol
from beamz.design.structures import Box, PlanarStructure

_Point = tuple[float, float]
_Edge = tuple[_Point, _Point]


@dataclass(frozen=True)
class LayoutViolation:
    """Two offending edge segments and the affected z interval in metres."""

    rule: str
    first: _Edge
    second: _Edge
    z_range: tuple[float, float]


def _units(values, grid):
    scaled = np.asarray(values, dtype=float) / grid
    if not np.isfinite(scaled).all() or np.any(abs(scaled) >= 2**30):
        raise ValueError("Layout coordinates exceed the supported integer grid range.")
    return np.rint(scaled).astype(np.int64)


def _polygon(db, structure, grid, depth):
    if isinstance(structure, Box):
        x, y, z = structure.lower
        a, b, top = structure.upper
        if z == top:
            z, top = 0.0, depth
        shell = [(x, y), (a, y), (a, b), (x, b)]
        holes = ()
    elif isinstance(structure, PlanarStructure) and not structure.sidewall_angle:
        z = structure.z
        top = z + (structure.depth or depth)
        shell = structure.vertices
        holes = structure.interiors
    else:
        raise ValueError("Layout checks require vertical polygon extrusions or boxes.")

    def snap(ring):
        return _units([(x, y) for x, y, *_ in ring], grid).tolist()

    outline = snap(shell)
    interiors = [snap(ring) for ring in holes]
    shape = Polygon(outline, interiors)
    if not shape.is_valid or shape.is_empty or not shape.area:
        raise ValueError(
            "Invalid or collapsed polygon on layout grid. Use a finer grid_size."
        )
    polygon = db.Polygon([db.Point(*p) for p in outline])
    for ring in interiors:
        polygon.insert_hole([db.Point(*p) for p in ring])
    return polygon, z, top


def layout_violations(design, material, rule, grid_size):
    try:
        import klayout.db as db
    except ImportError as exc:
        raise ImportError(
            "Install beamz[layout] for geometric feature checks."
        ) from exc

    if not np.isfinite(grid_size) or grid_size <= 0:
        raise ValueError("grid_size must be finite and positive.")
    if not isinstance(material, MaterialProtocol):
        raise TypeError("Pass a BeamZ material to identify the layer to check.")
    width, height = _units([design.width, design.height], grid_size)
    if min(width, height) < 1:
        raise ValueError("Layout grid is coarser than the domain.")
    domain = db.Region(db.Box(0, 0, int(width), int(height)))
    target = _material_key(material)
    shapes = []
    planes = {0.0, design.depth}
    for structure in design.structures:
        polygon, bottom, top = _polygon(db, structure, grid_size, design.depth)
        shapes.append(
            (polygon, bottom, top, _material_key(structure.material) == target)
        )
        planes.update(z for z in (bottom, top) if 0 < z < design.depth)

    def edge(e):
        return (
            (e.p1.x * grid_size, e.p1.y * grid_size),
            (e.p2.x * grid_size, e.p2.y * grid_size),
        )

    limits = {}
    for name, limit in (("width", rule.min_width), ("spacing", rule.min_spacing)):
        if limit:
            units = limit / grid_size
            if units >= 2**30:
                raise ValueError(
                    "Layout rule exceeds the supported integer grid range."
                )
            limits[name] = max(1, int(np.ceil(np.nextafter(units, -np.inf))))

    slabs = pairwise(sorted(planes)) if design.is_3d else [(0.0, 0.0)]
    result = []
    for lower, upper in slabs:
        # Adjacent extrusions can compute the same interface a few ulps apart.
        if design.is_3d and upper - lower <= 32 * np.spacing(design.depth):
            continue
        z = lower + (upper - lower) / 2
        solid = (
            domain.dup() if target == _material_key(design.background) else db.Region()
        )
        for polygon, bottom, top, add in shapes:
            if design.is_3d and not bottom <= z < top:
                continue
            if add:
                solid.insert(polygon)
            elif not solid.is_empty():
                solid -= db.Region(polygon)
        solid = (solid & domain).merged()
        for name, units in limits.items():
            check = solid.width_check if name == "width" else solid.space_check
            for pair in check(units, False, db.Region.Euclidian).each():
                result.append(
                    LayoutViolation(
                        name, edge(pair.first), edge(pair.second), (lower, upper)
                    )
                )
    return tuple(result)
