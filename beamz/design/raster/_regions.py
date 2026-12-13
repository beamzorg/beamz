"""Opt-in region assembly for sparse, isotropic, nondispersive scenes.

Local rasters use the original grid edges and guarded strips. Callers prepare
their own scene; this module does not simplify imported geometry or change the
normal scene raster path.
"""

from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace

import numpy as np

from beamz.design.dispersion import PoleResidue
from beamz.design.materials import Material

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
        for value in (
            material.permittivity,
            material.permeability,
            material.conductivity,
        ):
            if np.asarray(value).ndim != 0:
                raise ValueError("Region rasterization requires isotropic materials.")
    for obj in scene.objects:
        geometry_bounds(obj.geometry)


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
            scene, grid, options, tile_cells=tile_x_cells, guard_cells=guard_cells
        )
    else:
        assembled, details = rasterize_split_substrate(
            scene,
            grid,
            options,
            core_tile_cells=tile_x_cells,
            substrate_object=substrate_object,
            guard_cells=guard_cells,
        )
    return RasterResult._from_arrays(
        grid_edges=grid.edges,
        smoothing=assembled.smoothing,
        tensors=assembled.tensors,
        yee_tensors=assembled.yee_tensors,
        diagnostics={"strategy": "regions", "details": details},
        scene_hash=compile_scene(scene).hash,
    )


def geometry_bounds(geometry) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(geometry, Box):
        return np.asarray(geometry.minimum), np.asarray(geometry.maximum)
    if isinstance(geometry, ExtrudedPolygon):
        xy = np.asarray(geometry.polygon.exterior)
        return np.r_[xy.min(axis=0), geometry.z_min], np.r_[
            xy.max(axis=0), geometry.z_max
        ]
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
    attr = {"epsilon": "permittivity", "mu": "permeability"}.get(field, field)
    return float(getattr(material, attr))


def occupied_region(scene, grid, guard_cells: int = 2) -> tuple[tuple[int, int], ...]:
    if not scene.objects:
        raise ValueError("The occupied-region method requires at least one object")
    lower, upper = zip(
        *(geometry_bounds(obj.geometry) for obj in scene.objects), strict=True
    )
    region = tuple(
        _interval(e, a, b, guard_cells)
        for e, a, b in zip(
            grid.edges, np.min(lower, axis=0), np.max(upper, axis=0), strict=True
        )
    )
    if any(start >= stop for start, stop in region):
        raise ValueError("Scene object is outside the raster grid")
    return region


def _isotropic_array(shape, fill: float, dtype) -> np.ndarray:
    array = np.zeros(shape, dtype=dtype)
    array[: min(3, shape[0])] = fill
    return array


def _promote_components(array: np.ndarray, count: int) -> np.ndarray:
    """Expand compact tensors without copying diagonal values off diagonal."""
    if array.shape[0] == count:
        return array
    expanded = np.zeros((count, *array.shape[1:]), dtype=array.dtype)
    expanded[:3] = array[:3]
    return expanded


def _background(
    local: np.ndarray, region: tuple, grid: Grid, fill: float
) -> np.ndarray:
    # Preserve each Yee support's extra edge sites on the full grid.
    counts = (
        n + size - (b - a)
        for n, size, (a, b) in zip(
            grid.shape_zyx, local.shape[1:], reversed(region), strict=True
        )
    )
    return _isotropic_array((local.shape[0], *counts), fill, local.dtype)


def padded_array(
    local: np.ndarray, region: tuple[tuple[int, int], ...], grid, fill: float
) -> np.ndarray:
    full = _background(local, region, grid, fill)
    part = tuple(
        slice(a, a + n)
        for (a, _), n in zip(reversed(region), local.shape[1:], strict=True)
    )
    full[(slice(None), *part)] = local
    return full


def _tile_y_bounds(scene, x_min: float, x_max: float) -> tuple[float, float] | None:
    """Conservative y bounds of objects crossing an x strip."""
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.geometry import box as shapely_box

    from beamz.design.raster import Box, ExtrudedPolygon, Mesh

    intervals = []
    for obj in scene.objects:
        geometry = obj.geometry
        lower, upper = geometry_bounds(geometry)
        if upper[0] < x_min or lower[0] > x_max:
            continue
        if isinstance(geometry, ExtrudedPolygon):
            polygon = ShapelyPolygon(geometry.polygon.exterior)
            clipped = polygon.intersection(
                shapely_box(x_min, lower[1], x_max, upper[1])
            )
            if clipped.is_empty:
                continue
            intervals.append((clipped.bounds[1], clipped.bounds[3]))
        elif isinstance(geometry, Box):
            intervals.append((lower[1], upper[1]))
        elif isinstance(geometry, Mesh):
            vertices = np.asarray(geometry.vertices)
            triangles = np.asarray(geometry.triangles)
            triangle_x = vertices[triangles, 0]
            crossing = (triangle_x.min(axis=1) <= x_max) & (
                triangle_x.max(axis=1) >= x_min
            )
            if np.any(crossing):
                crossing_y = vertices[triangles[crossing], 1]
                intervals.append((float(crossing_y.min()), float(crossing_y.max())))
            else:
                intervals.append((lower[1], upper[1]))
        else:
            intervals.append((lower[1], upper[1]))
    if not intervals:
        return None
    return min(start for start, _ in intervals), max(stop for _, stop in intervals)


def rasterize_tiled_x(scene, grid, options, tile_cells: int, guard_cells: int = 2):
    """Raster x strips with a tight y range, then fill the known background."""
    if tile_cells < 1:
        raise ValueError("tile_cells must be positive")
    occupied = occupied_region(scene, grid, guard_cells=guard_cells)
    z_region = occupied[2]
    background = scene.materials[scene.background_material]
    compiled = compile_scene(scene)
    tensors = {}
    yee_tensors = {}
    tiles = []
    tile_diagnostics = []
    native_seconds = 0.0
    expand_seconds = 0.0
    smoothing = None
    for x_start in range(occupied[0][0], occupied[0][1], tile_cells):
        x_stop = min(x_start + tile_cells, occupied[0][1])
        local_x = (
            max(0, x_start - guard_cells),
            min(len(grid.x_edges) - 1, x_stop + guard_cells),
        )
        y_bounds = _tile_y_bounds(
            scene, grid.x_edges[local_x[0]], grid.x_edges[local_x[1]]
        )
        if y_bounds is None:
            continue
        y_start, y_stop = _interval(grid.y_edges, *y_bounds, guard_cells)
        region = (local_x, (y_start, y_stop), z_region)
        local_grid = _subgrid(grid, region)
        started = perf_counter()
        local = compiled.rasterize(local_grid, options=options)
        native_seconds += perf_counter() - started
        tile_diagnostics.append(dict(local.diagnostics))
        started = perf_counter()
        smoothing = local.smoothing
        for group_name, destination in (
            ("tensors", tensors),
            ("yee_tensors", yee_tensors),
        ):
            for name, local_array in getattr(local, group_name).items():
                if name not in destination:
                    destination[name] = _background(
                        local_array, region, grid, _field_value(background, name)
                    )
                target = destination[name]
                count = max(target.shape[0], local_array.shape[0])
                target = destination[name] = _promote_components(target, count)
                source = _promote_components(local_array, count)
                # Only the last strip owns the outermost x edge.
                stop = target.shape[-1] if x_stop == grid.shape[0] else x_stop
                slab = source[..., x_start - local_x[0] : stop - local_x[0]]
                z = z_region[0]
                target[
                    :,
                    z : z + slab.shape[1],
                    y_start : y_start + slab.shape[2],
                    x_start:stop,
                ] = slab
        expand_seconds += perf_counter() - started
        tiles.append(
            {
                "x_start": x_start,
                "x_stop": x_stop,
                "region_cells_xyz": [end - start for start, end in region],
            }
        )
    result = SimpleNamespace(
        grid_edges=grid.edges,
        smoothing=smoothing,
        tensors=tensors,
        yee_tensors=yee_tensors,
        diagnostics={"tiles": tile_diagnostics},
    )
    if not tensors:
        raise ValueError("No occupied strips were rasterized.")
    return result, {
        "tiles": tiles,
        "native_raster_s": native_seconds,
        "expand_s": expand_seconds,
    }


def rasterize_split_substrate(
    scene,
    grid,
    options,
    core_tile_cells: int = 0,
    substrate_object: Object | None = None,
    guard_cells: int = 2,
):
    """Raster a remote, full-width substrate interface apart from the device."""
    if substrate_object is None or not any(
        obj is substrate_object for obj in scene.objects
    ):
        raise ValueError("substrate_object must be an object in the scene.")
    substrate = substrate_object
    if not isinstance(substrate.geometry, Box):
        raise ValueError("Split substrate must be a Box.")
    xy = np.array([substrate.geometry.minimum[:2], substrate.geometry.maximum[:2]])
    bounds = np.array([(edges[0], edges[-1]) for edges in grid.edges[:2]]).T
    if not np.allclose(xy, bounds, rtol=0, atol=1e-15):
        raise ValueError("Split substrate must span the entire x-y grid")
    if not np.isclose(
        substrate.geometry.minimum[2], grid.z_edges[0], rtol=0, atol=1e-15
    ):
        raise ValueError("Split substrate must start at the lower z grid edge")
    core_scene = Scene(
        scene.materials,
        tuple(obj for obj in scene.objects if obj is not substrate),
        scene.background_material,
    )
    substrate_scene = Scene(scene.materials, (substrate,), scene.background_material)
    core_region = occupied_region(core_scene, grid, guard_cells=guard_cells)
    interface_edge = int(
        np.searchsorted(grid.z_edges, substrate.geometry.maximum[2], side="left")
    )
    substrate_region = (
        (0, len(grid.x_edges) - 1),
        (0, len(grid.y_edges) - 1),
        (max(0, interface_edge - 3), min(len(grid.z_edges) - 1, interface_edge + 3)),
    )
    if substrate_region[2][1] >= core_region[2][0]:
        raise ValueError("Substrate and core regions overlap")

    def raster_local(part_scene: Scene, region: tuple, tile: int = 0):
        local = _subgrid(grid, region)
        started = perf_counter()
        if tile:
            result, tiles = rasterize_tiled_x(
                part_scene, local, options, tile, guard_cells
            )
        else:
            result = compile_scene(part_scene).rasterize(local, options=options)
            tiles = None
        return result, tiles, perf_counter() - started

    core, core_tiles, core_seconds = raster_local(
        core_scene, core_region, core_tile_cells
    )
    lower, _, substrate_seconds = raster_local(substrate_scene, substrate_region)
    started = perf_counter()
    background = scene.materials[scene.background_material]
    silicon = scene.materials[substrate.material_id]
    filled_tensors = {}
    filled_yee = {}
    for group_name, destination in (
        ("tensors", filled_tensors),
        ("yee_tensors", filled_yee),
    ):
        core_group = getattr(core, group_name)
        substrate_group = getattr(lower, group_name)
        if set(core_group) != set(substrate_group):
            raise ValueError("Split material fields differ")
        for name, core_array in core_group.items():
            lower_array = substrate_group[name]
            count = max(core_array.shape[0], lower_array.shape[0])
            template = _promote_components(core_array, count)
            global_array = padded_array(
                template, core_region, grid, _field_value(background, name)
            )
            z = substrate_region[2][0]
            global_array[:, :z] = _isotropic_array(
                (count, 1, 1, 1), _field_value(silicon, name), global_array.dtype
            )
            global_array[:, z : z + lower_array.shape[1]] = _promote_components(
                lower_array, count
            )
            destination[name] = global_array
    expand_seconds = perf_counter() - started
    result = SimpleNamespace(
        grid_edges=grid.edges,
        smoothing=core.smoothing,
        tensors=filled_tensors,
        yee_tensors=filled_yee,
        diagnostics={
            "core": dict(core.diagnostics),
            "substrate": dict(lower.diagnostics),
        },
    )
    details = {
        "core_region_cells_xyz": [end - start for start, end in core_region],
        "substrate_region_cells_xyz": [end - start for start, end in substrate_region],
        "core_native_s": core_seconds,
        "core_tiles": core_tiles,
        "substrate_native_s": substrate_seconds,
        "expand_s": expand_seconds,
    }
    return result, details
