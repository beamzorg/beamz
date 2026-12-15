"""Opt-in region assembly for sparse, isotropic, nondispersive scenes.

Local rasters use the original grid edges and guarded strips. Callers prepare
their own scene; this module does not simplify imported geometry or change the
normal scene raster path.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from beamz.design.discretization import _CELL_FIELDS
from beamz.design.dispersion import PoleResidue
from beamz.design.materials import Material, _static_values

from .engine import RasterOptions, compile_scene
from .result import RasterResult
from .schema import Box, ExtrudedPolygon, Grid, Mesh, Object, Scene, _integer


def _validate_region_inputs(scene: Scene, grid: Grid, options: RasterOptions) -> None:
    if not isinstance(scene, Scene) or not isinstance(grid, Grid):
        raise TypeError("Region rasterization requires a Scene and Grid.")
    if not isinstance(options, RasterOptions):
        raise TypeError("options must be RasterOptions.")
    if options.periodic_axes:
        raise ValueError("Region rasterization does not support periodic axes.")
    if not scene.objects:
        raise ValueError("Region rasterization requires at least one object.")
    for material in scene.materials:
        if not isinstance(material, Material) or isinstance(material, PoleResidue):
            raise ValueError("Region rasterization requires nondispersive materials.")
        if any(np.ndim(value) for value in _static_values(material)):
            raise ValueError("Region rasterization requires isotropic materials.")
    for obj in scene.objects:
        if not isinstance(obj.geometry, (Box, ExtrudedPolygon, Mesh)):
            raise TypeError(
                f"Unsupported raster geometry: {type(obj.geometry).__name__}"
            )


def rasterize_regions(
    scene: Scene,
    grid: Grid,
    *,
    options: RasterOptions | None = None,
    tile_x_cells: int = 100,
    guard_cells: int = 2,
    substrate_object: Object | None = None,
) -> RasterResult:
    """Raster guarded x strips and return a validated full-grid result.

    ``substrate_object`` may identify one disjoint full-width box whose remote
    interface is rasterized separately. This path does not use the normal
    full-raster cache and must be chosen explicitly for a prepared scene.
    """
    options = RasterOptions() if options is None else options
    _validate_region_inputs(scene, grid, options)
    tile_x_cells = _integer(tile_x_cells, "tile_x_cells", minimum=1)
    guard_cells = _integer(guard_cells, "guard_cells", minimum=2)
    if substrate_object is None:
        assembled, details = rasterize_tiled_x(
            scene, grid, options, tile_x_cells, guard_cells
        )
    else:
        assembled, details = rasterize_split_substrate(
            scene, grid, options, tile_x_cells, substrate_object, guard_cells
        )
        assembled.scene_hash = compile_scene(scene).hash
    assembled.diagnostics = {"strategy": "regions", "details": details}
    return RasterResult._from_arrays(**vars(assembled))


def geometry_bounds(geometry) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(geometry, Box):
        return np.asarray(geometry.minimum), np.asarray(geometry.maximum)
    if isinstance(geometry, ExtrudedPolygon):
        return geometry._bounds()
    if isinstance(geometry, Mesh):
        vertices = np.asarray(geometry.vertices)
        return vertices.min(axis=0), vertices.max(axis=0)
    raise TypeError(f"Unsupported raster geometry: {type(geometry).__name__}")


def _interval(
    edges: np.ndarray, lower: float, upper: float, guard: int
) -> tuple[int, int]:
    start = int(np.searchsorted(edges, lower, side="right")) - 1
    stop = int(np.searchsorted(edges, upper, side="left"))
    return max(0, start - guard), min(len(edges) - 1, stop + guard)


def _subgrid(grid: Grid, region: tuple) -> Grid:
    return Grid(*(e[a : b + 1] for e, (a, b) in zip(grid.edges, region, strict=True)))


def _field_value(material: Material, name: str) -> float:
    field = name.partition("_")[0]
    return float(getattr(material, _CELL_FIELDS.get(field, field)))


def occupied_region(scene, grid, guard_cells: int = 2) -> tuple[tuple[int, int], ...]:
    region, _ = _occupied(scene, grid, guard_cells)
    return region


def _occupied(scene, grid, guard_cells):
    if not scene.objects:
        raise ValueError("The occupied-region method requires at least one object")
    bounds = [geometry_bounds(obj.geometry) for obj in scene.objects]
    lower, upper = zip(*bounds, strict=True)
    region = tuple(
        _interval(e, a, b, guard_cells)
        for e, a, b in zip(
            grid.edges, np.min(lower, axis=0), np.max(upper, axis=0), strict=True
        )
    )
    if any(start >= stop for start, stop in region):
        raise ValueError("Scene object is outside the raster grid")
    return region, bounds


def _region_cells(region):
    return [stop - start for start, stop in region]


def _background(local, region, grid, fill):
    # Preserve each Yee support's extra edge sites on the full grid.
    counts = np.add(grid.shape_zyx, local.shape[1:]) - _region_cells(region)[::-1]
    full = np.zeros((local.shape[0], *counts), dtype=local.dtype)
    full[:3] = fill
    return full


def _place(target, source, region, strip=None):
    (left, _), (bottom, _), (base, _) = region
    count, depth, height, width = source.shape
    if count > target.shape[0]:
        expanded = np.zeros((count, *target.shape[1:]), dtype=target.dtype)
        expanded[:3] = target[:3]
        target = expanded
    start, stop = strip or (left, None)
    if stop is None:
        stop = left + width
    slab = target[:, base : base + depth, bottom : bottom + height, start:stop]
    # A single isotropic component broadcasts into all three diagonal entries.
    components = max(3, count)
    slab[:components] = source[..., start - left : stop - left]
    slab[components:] = 0
    return target


def padded_array(
    local: np.ndarray, region: tuple[tuple[int, int], ...], grid, fill: float
) -> np.ndarray:
    return _place(_background(local, region, grid, fill), local, region)


def _footprints(scene: Scene, bounds):
    from shapely import Polygon

    # Reuse polygon geometry and triangle bounds for every guarded strip.
    for obj, (lo, hi) in zip(scene.objects, bounds, strict=True):
        geometry = obj.geometry
        if isinstance(geometry, Mesh):
            vertices = np.asarray(geometry.vertices)
            triangles = np.asarray(geometry.triangles)
            x = vertices[triangles, 0]
            xy = (x.min(axis=1), x.max(axis=1), vertices[:, 1], triangles)
        elif isinstance(geometry, ExtrudedPolygon):
            xy = Polygon(geometry.polygon.exterior)
        else:
            xy = None
        yield lo, hi, xy


def _tile_y_bounds(
    footprints: tuple, x_min: float, x_max: float
) -> tuple[float, float] | None:
    from shapely import box

    lower, upper = np.inf, -np.inf
    for lo, hi, xy in footprints:
        if hi[0] < x_min or lo[0] > x_max:
            continue
        low, high = lo[1], hi[1]
        if isinstance(xy, tuple):
            left, right, y, triangles = xy
            crossing = triangles[(left <= x_max) & (right >= x_min)]
            if crossing.size:
                values = y[crossing]
                low, high = values.min(), values.max()
        elif xy is not None:
            clipped = xy.intersection(box(x_min, low, x_max, high))
            if clipped.is_empty:
                continue
            _, low, _, high = clipped.bounds
        lower, upper = min(lower, low), max(upper, high)
    return (lower, upper) if lower <= upper else None


def rasterize_tiled_x(scene, grid, options, tile_cells: int, guard_cells: int = 2):
    """Raster x strips with a tight y range, then fill the known background."""
    return _raster_strips(scene, grid, options, tile_cells, guard_cells)


def _raster_strips(scene, grid, options, tile_cells, guard_cells, domain=None):
    if tile_cells < 1:
        raise ValueError("tile_cells must be positive")
    occupied, bounds = domain or _occupied(scene, grid, guard_cells)
    (first, last), _, z_region = occupied
    left, right = occupied[0] if domain else (0, grid.shape[0])
    footprints = tuple(_footprints(scene, bounds))
    background = scene.materials[scene.background_material]
    compiled = compile_scene(scene)
    result = None
    tiles, diagnostics = [], []
    native_seconds = 0.0
    expand_seconds = 0.0
    for x_start in range(first, last, tile_cells):
        x_stop = min(x_start + tile_cells, last)
        local_x = max(left, x_start - guard_cells), min(right, x_stop + guard_cells)
        y_bounds = _tile_y_bounds(
            footprints, grid.x_edges[local_x[0]], grid.x_edges[local_x[1]]
        )
        if y_bounds is None:
            continue
        region = (local_x, _interval(grid.y_edges, *y_bounds, guard_cells), z_region)
        local_grid = _subgrid(grid, region)
        started = perf_counter()
        local = compiled.rasterize(local_grid, options=options)
        native_seconds += perf_counter() - started
        diagnostics.append(dict(local.diagnostics))
        started = perf_counter()
        # Only the last strip owns the outermost x edge.
        strip = x_start, None if x_stop == right else x_stop
        result = _place_fields(result, local, grid, region, background, strip)
        expand_seconds += perf_counter() - started
        tiles.append(
            {
                "x_start": x_start - left,
                "x_stop": x_stop - left,
                "region_cells_xyz": _region_cells(region),
            }
        )
    if result is None or not result.tensors:
        raise ValueError("No occupied strips were rasterized.")
    if domain is None:
        result.scene_hash = compiled.hash
    result.diagnostics = {"tiles": diagnostics}
    return result, {
        "tiles": tiles,
        "native_raster_s": native_seconds,
        "expand_s": expand_seconds,
    }


def _place_fields(result, local, grid, region, fill, strip=None, *, substrate=False):
    """Write a guarded strip, a whole core, or its separate substrate interface."""
    if result is None:
        result = SimpleNamespace(
            grid_edges=grid.edges, smoothing=local.smoothing, tensors={}, yee_tensors={}
        )
    for group in ("tensors", "yee_tensors"):
        fields = getattr(result, group)
        arrays = getattr(local, group)
        if substrate and fields.keys() != arrays.keys():
            raise ValueError("Split material fields differ")
        for name, array in arrays.items():
            if substrate:
                fields[name][:3, : region[2][0]] = _field_value(fill, name)
            elif name not in fields:
                value = _field_value(fill, name)
                if strip is None:
                    fields[name] = padded_array(array, region, grid, value)
                    continue
                fields[name] = _background(array, region, grid, value)
            fields[name] = _place(fields[name], array, region, strip)
    return result


def rasterize_split_substrate(
    scene,
    grid,
    options,
    core_tile_cells: int = 0,
    substrate_object: Object | None = None,
    guard_cells: int = 2,
):
    """Raster a remote, full-width substrate interface apart from the device."""
    substrate = substrate_object
    objects = tuple(obj for obj in scene.objects if obj is not substrate)
    if substrate is None or len(objects) == len(scene.objects):
        raise ValueError("substrate_object must be an object in the scene.")
    geometry = substrate.geometry
    if not isinstance(geometry, Box):
        raise ValueError("Split substrate must be a Box.")
    xy = geometry.minimum[:2], geometry.maximum[:2]
    bounds = grid.origin[:2], grid.maximum[:2]
    if not np.allclose(xy, bounds, rtol=0, atol=1e-15):
        raise ValueError("Split substrate must span the entire x-y grid")
    if not np.isclose(geometry.minimum[2], grid.z_edges[0], rtol=0, atol=1e-15):
        raise ValueError("Split substrate must start at the lower z grid edge")
    core_scene = replace(scene, objects=objects)
    substrate_scene = replace(scene, objects=(substrate,))
    domain = _occupied(core_scene, grid, guard_cells) if core_tile_cells else None
    core_region = (
        domain[0] if domain else occupied_region(core_scene, grid, guard_cells)
    )
    edge = int(np.searchsorted(grid.z_edges, geometry.maximum[2]))
    nx, ny, nz = grid.shape
    substrate_region = ((0, nx), (0, ny), (max(0, edge - 3), min(nz, edge + 3)))
    if substrate_region[2][1] >= core_region[2][0]:
        raise ValueError("Substrate and core regions overlap")

    started = perf_counter()
    if core_tile_cells:
        core, core_tiles = _raster_strips(
            core_scene, grid, options, core_tile_cells, guard_cells, domain
        )
        result = core
    else:
        core = compile_scene(core_scene).rasterize(
            _subgrid(grid, core_region), options=options
        )
        core_tiles = None
        result = None
    core_done = perf_counter()
    lower = compile_scene(substrate_scene).rasterize(
        _subgrid(grid, substrate_region), options=options
    )
    substrate_done = perf_counter()
    if result is None:
        background = scene.materials[scene.background_material]
        result = _place_fields(None, core, grid, core_region, background)
    material = scene.materials[substrate.material_id]
    _place_fields(result, lower, grid, substrate_region, material, substrate=True)
    result.diagnostics = {
        "core": dict(core.diagnostics),
        "substrate": dict(lower.diagnostics),
    }
    details = {
        "core_region_cells_xyz": _region_cells(core_region),
        "substrate_region_cells_xyz": _region_cells(substrate_region),
        "core_native_s": core_done - started,
        "core_tiles": core_tiles,
        "substrate_native_s": substrate_done - core_done,
        "expand_s": perf_counter() - substrate_done,
    }
    return result, details
