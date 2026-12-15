"""Resolve the design, material grid and rasterization options."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from beamz.design.core import Design
from beamz.design.discretization import MaterialGrid
from beamz.design.grid import RectilinearGrid
from beamz.design.grid_spec import GridSpec
from beamz.design.materials import Material
from beamz.design.structures import Box
from beamz.devices.boundaries import periodic_storage_axes


def _structure_to_domain(structure, offset, domain_size):
    # Clip infinite boxes to the finite simulation domain before shifting centered geometry.
    if not isinstance(structure, Box):
        return structure.shift(*offset)
    if not all(map(np.isfinite, structure.size)):
        structure = structure.updated_copy(
            size=tuple(map(min, structure.size, domain_size))
        )
    return structure.to_rectangle(offset=offset)


def _shift_grid_spec_to_domain(grid_spec, offset):
    """Translate public mesh constraints with their geometry and devices."""

    def translate(point: tuple) -> tuple:
        return tuple(
            None if v is None else v + d for v, d in zip(point, offset, strict=True)
        )

    return replace(
        grid_spec,
        overrides=tuple(
            replace(x, center=translate(x.center)) for x in grid_spec.overrides
        ),
        snapping_points=tuple(map(translate, grid_spec.snapping_points)),
    )


def _prepare_design(
    design: Design | None,
    size: tuple | None,
    background: Any,
    grid_spec: GridSpec | None,
) -> tuple[Design, tuple, GridSpec | None]:
    """Translate centered geometry and mesh constraints into the same domain."""
    if design is not None:
        if not isinstance(design, Design):
            raise TypeError("Simulation design must be a canonical Design.")
        if size is None or not design._centered_coordinates:
            return design, (0.0, 0.0, 0.0), grid_spec
    if size is None:
        raise ValueError("Simulation requires either design=... or domain=....")

    offset = tuple(v * 0.5 for v in size)
    medium = background or (design.background if design is not None else Material(1.0))
    # Construct once to avoid copying and revalidating every preceding shape.
    shapes = design.structures if design is not None else ()
    translated = Design(
        *size,
        background=medium,
        structures=(_structure_to_domain(s, offset, size) for s in shapes),
    )
    if grid_spec is not None:
        grid_spec = _shift_grid_spec_to_domain(grid_spec, offset)
    return translated, offset, grid_spec


def _grid_domain(
    material_grid: MaterialGrid, requested: tuple | None
) -> tuple[RectilinearGrid, tuple, Design]:
    """Recover the domain and coordinate translation from a solver grid."""
    grid = material_grid.grid
    assert grid is not None
    extent = grid.extent if len(material_grid.shape) == 3 else (*grid.extent[:2], 0.0)
    if requested is not None and not np.allclose(
        requested, extent, rtol=32.0 * np.finfo(float).eps, atol=0.0
    ):
        raise ValueError(
            "Simulation domain/size must match the material_grid grid extents."
        )
    return (
        grid,
        tuple(-float(x) for x in grid.origin),
        Design(*extent, background=Material(1.0)),
    )


def _validate_material_input(
    design, material_grid, scene, raster_grid, background, grid_spec, options
):
    """Check exclusive material inputs before constructing a mesh or raster."""
    if (scene is None) != (raster_grid is None):
        raise ValueError("Pass scene and raster_grid together.")
    if scene is not None:
        if design is not None or material_grid is not None:
            raise ValueError(
                "Pass exactly one material source: design, material_grid, or scene."
            )
        kind, reason = "scene", "use raster_grid"
    elif material_grid is not None:
        if not isinstance(material_grid, MaterialGrid):
            raise TypeError("Simulation material_grid must be a MaterialGrid.")
        if design is not None:
            raise ValueError("Pass either design=... or material_grid=..., not both.")
        kind, reason = "material_grid", "the grid has already been rasterized"
    else:
        return
    if background is not None:
        raise ValueError(f"background cannot be combined with {kind}.")
    if grid_spec is not None:
        raise ValueError(f"grid_spec cannot be combined with {kind}; {reason}.")
    if material_grid is not None and options is not None:
        raise ValueError(
            "raster_options cannot be combined with material_grid; smoothing has "
            "already been applied."
        )


def _scene_grid(scene, grid, options, sources, boundaries, plane, polarization):
    from beamz.design.raster import Grid, Scene
    from beamz.design.raster.integration import _rasterize_solver_grid

    if not isinstance(scene, Scene):
        raise TypeError("Simulation scene must be a raster Scene.")
    if not isinstance(grid, Grid):
        raise TypeError("Simulation raster_grid must be a raster Grid.")
    dimensions = 2 if grid.shape[2] == 1 else 3
    options = _resolved_raster_options(
        options, sources, boundaries=boundaries, is_3d=dimensions == 3, plane_2d=plane
    )
    if dimensions == 3 and polarization != "tm":
        raise ValueError("polarization applies only to 2D simulations.")
    return _rasterize_solver_grid(scene, grid, options, dimensions, polarization)


def _raster_options(options):
    from beamz.design.raster import RasterOptions

    if options is None:
        return RasterOptions()
    if not isinstance(options, RasterOptions):
        raise TypeError("raster_options must be RasterOptions or None.")
    return options


def _resolved_raster_options(
    options, sources, *, boundaries=(), is_3d=True, plane_2d="xy"
):
    """Resolve source frequency and periodic raster topology from the simulation."""
    options = _raster_options(options)
    if options.reference_frequency is None:
        frequencies = (
            getattr(getattr(s, "source_time", None), "freq0", None)
            for s in (() if sources is None else sources)
        )
        positive = [
            float(f) for f in frequencies if f is not None and np.isfinite(f) and f > 0
        ]
        if positive:
            options = replace(options, reference_frequency=float(np.mean(positive)))
    storage_axes = periodic_storage_axes(boundaries, is_3d=is_3d, plane_2d=plane_2d)
    axes = "zyx" if is_3d else "yx"
    return replace(options, periodic_axes=tuple(axes[i] for i in sorted(storage_axes)))
