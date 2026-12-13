"""BeamZ ``Design`` integration for the native rasterization engine."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from beamz._helpers import env_bool
from beamz.design.discretization import MaterialGrid
from beamz.design.grid import RectilinearGrid
from beamz.design.grid_spec import _realize_uniform_grid
from beamz.lattice import normalize_polarization_2d

from .engine import RasterOptions, rasterize
from .importers._beamz import from_beamz
from .schema import Grid, Scene


def _dimensions(design: Any, grid_type: str) -> Literal[2, 3]:
    if not isinstance(grid_type, str):
        raise TypeError("grid_type must be 'auto', '2d', or '3d'.")
    kind = grid_type.lower()
    if kind not in ("auto", "2d", "3d"):
        raise ValueError(f"Unknown grid_type {grid_type!r}.")
    return 3 if kind == "3d" or (kind == "auto" and design.is_3d) else 2


def _rasterize_design(
    design: Any,
    resolution: float | RectilinearGrid,
    *,
    grid_type: str = "auto",
    force_recompute: bool = False,
    progress: bool = False,
    resolution_z: float | None = None,
    quality: str = "balanced",
    smoothing: str = "farjadpour_diagonal",
    metal_smoothing: str = "staircase",
    reference_frequency: float | None = None,
    periodic_axes: tuple[str, ...] = (),
    polarization: str = "tm",
    cache_directory: str | Path | None = None,
    _mode_window: tuple[str, int, int] | None = None,
):
    """Rasterize a BeamZ design into its immutable solver material grid.

    Simulation conversion retains compatible staggered Yee arrays on a uniform
    grid. Mode paths that cannot reproduce those supports reject them explicitly.
    Standalone rasterization also supports nonuniform grids. Spatial coefficient
    arrays enter simulation through ``MaterialGrid`` without geometry resampling.
    A guarded mode window returns ``None`` when it needs the full domain.
    """

    dimensions = _dimensions(design, grid_type)
    if isinstance(resolution, RectilinearGrid):
        native_grid = resolution
        if resolution_z is not None:
            raise ValueError("resolution_z cannot be combined with a realized grid.")
        if dimensions == 2 and native_grid.shape[2] != 1:
            raise ValueError("A 2D design requires exactly one z cell.")
        if any(native_grid.origin):
            raise ValueError("Design raster grids must start at the design origin.")
        lengths = (design.width, design.height, design.depth)
        for axis in range(dimensions):
            actual, required = native_grid.extent[axis], float(lengths[axis])
            tolerance = 64.0 * np.finfo(float).eps * max(1.0, abs(required))
            padding = actual - required
            maximum_padding = float(np.max(native_grid.cell_widths(axis)))
            if padding < -tolerance or padding >= maximum_padding + tolerance:
                raise ValueError(
                    "Design raster grids must cover the design with less than one "
                    "terminal cell of padding per active axis."
                )
        representative_resolution = min(native_grid.min_spacings[:dimensions])
    else:
        representative_resolution = float(resolution)
        native_grid = _realize_uniform_grid(
            design,
            representative_resolution,
            dimensions=dimensions,
            resolution_z=resolution_z,
        )

    extent = native_grid.extent
    scene = (
        from_beamz(design, padded_size=extent)
        if dimensions == 3
        else from_beamz(
            design, two_dimensional_depth=extent[2], padded_size=(*extent[:2], 0.0)
        )
    )
    if progress:
        print(
            f"Rasterizing structures ({len(design.structures)}) with native Rust engine"
        )
    if cache_directory is None and env_bool("BEAMZ_RASTER_CACHE", False):
        cache_directory = (
            Path(os.getenv("BEAMZ_RASTER_CACHE_DIR", ".beamz_cache/raster")) / "native"
        )
    if force_recompute:
        cache_directory = None

    polarization = normalize_polarization_2d(polarization)
    from beamz.design.dispersion import PoleResidue

    from .dispersion import has_tensor_dispersion

    if _mode_window is not None:
        axis, start, stop = _mode_window
        dim = "xyz".index(axis)
        count = native_grid.shape[dim]
        # Wrap only across true domain faces. Preserve whole-grid validation
        # and tensor metadata when the port cannot determine them locally.
        if (
            (axis in periodic_axes and (start == 0 or stop == count))
            or any(isinstance(m, PoleResidue) for m in scene.materials)
            or has_tensor_dispersion(scene)
            or (smoothing == "farjadpour_full" and len(scene.materials) > 1)
            or any(
                np.any(m.conductivity) or any(m.epsilon_r[3:]) for m in scene.materials
            )
        ):
            return None
        edges = list(native_grid.edges)
        edges[dim] = edges[dim][start : stop + 1]
        slab = Grid(*edges)
        # With volume smoothing the choice between native Yee coefficients and
        # cell sampling depends on the full grid metric and painted anisotropy.
        if smoothing == "volume" and (
            slab.metric_kind != native_grid.metric_kind
            or any(
                np.ndim(m.permittivity) or np.ndim(m.permeability)
                for m in scene.materials
            )
        ):
            return None
        native_grid = slab
        periodic_axes = tuple(a for a in periodic_axes if a != axis)
        cache_directory = None

    options = RasterOptions(
        quality=quality,
        smoothing=smoothing,
        metal_smoothing=metal_smoothing,
        reference_frequency=reference_frequency,
        periodic_axes=periodic_axes,
    )
    return _rasterize_solver_grid(
        scene,
        native_grid,
        options,
        dimensions,
        polarization,
        resolution=representative_resolution,
        cache_directory=cache_directory,
    )


def _rasterize_solver_grid(
    scene: Scene,
    grid: Grid,
    options: RasterOptions,
    dimensions: Literal[2, 3],
    polarization: Literal["tm", "te"],
    *,
    resolution: float | None = None,
    cache_directory: str | Path | None = None,
) -> MaterialGrid:
    """Lower a design or imported scene, including its dispersive coefficients."""
    from beamz.design.dispersion import PoleResidue

    from .dispersion import (
        has_tensor_dispersion,
        rasterize_dispersion,
        rasterize_tensor_dispersion,
    )

    components = "all" if dimensions == 3 else f"two_dimensional_{polarization}"
    result = rasterize(
        scene,
        grid,
        options=replace(options, components=components),
        cache_directory=cache_directory,
        _for_solver=True,
    )
    material_grid = MaterialGrid.from_raster_result(
        result,
        dimensions=dimensions,
        polarization=polarization,
        resolution=resolution,
        _owned_raster_arrays=True,
    )
    dispersion_options = dict(
        kind=f"{dimensions}d",
        polarization=polarization,
        quality=options.quality,
        resolution=material_grid.resolution,
        cache_directory=cache_directory,
        periodic_axes=options.periodic_axes,
    )
    if any(isinstance(m, PoleResidue) for m in scene.materials):
        # Design rasterization supplies a representative resolution. Imported
        # scenes retain their own background and infer spacing from the grid.
        if resolution is not None and material_grid.uses_full_permittivity:
            raise ValueError(
                "Dispersive media currently require scalar/diagonal background materials."
            )
        regions, interfaces = rasterize_dispersion(
            scene,
            grid,
            **dispersion_options,
            smoothing=options.smoothing,
            metal_smoothing=options.metal_smoothing,
            reference_frequency=options.reference_frequency,
        )
        material_grid = replace(
            material_grid, dispersion=regions, dispersion_interfaces=interfaces
        )
    if has_tensor_dispersion(scene):
        tensor = rasterize_tensor_dispersion(scene, grid, **dispersion_options)
        material_grid = replace(material_grid, tensor_dispersion=tensor)
    return material_grid
