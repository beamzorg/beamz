"""Rasterize dispersive material ownership on electric Yee supports.

A separate indicator raster for each medium preserves painter order and native
geometry integration. Tangential response uses volume-averaged poles. Sparse native interface data
provide the harmonic normal response through a coupled constituent-field ADE.
"""

from dataclasses import replace
from itertools import chain

import numpy as np

from beamz.design.anisotropic import _needs_fraction
from beamz.design.discretization import _SUPPORTS, _cell_mean, _support_diagonal
from beamz.design.dispersion import PoleResidue
from beamz.design.dispersive_interfaces import DispersiveInterface
from beamz.design.materials import Material
from beamz.lattice import component_shapes

from .engine import (
    CompiledScene,
    RasterOptions,
    compile_scene,
    rasterize,
    staircase_materials,
)


def _indicators(scene, grid, select, plane, quality, periodic_axes, cache, metals=None):
    """Read indicator tensors directly. Unit conductivity tracks each medium in painter order."""
    options = RasterOptions(
        quality=quality,
        smoothing="volume",
        periodic_axes=periodic_axes,
        components="all" if plane is None else f"two_dimensional_{plane}",
    )
    inactive, active = Material(), Material(conductivity=1.0)
    for index, medium in enumerate(scene.materials):
        if not select(medium):
            continue
        indicators = [inactive] * len(scene.materials)
        indicators[index] = active
        result = rasterize(
            replace(scene, materials=tuple(indicators)),
            grid,
            options=options,
            cache_directory=cache,
            _staircase_materials=metals,
        )
        if plane is not None and result.tensors["conductivity"].shape[1] != 1:
            raise ValueError("A 2D MaterialGrid requires exactly one z cell.")
        yield medium, result


def _indicator_plane(
    kind: str, polarization: str, resolution: float | None
) -> str | None:
    if resolution is not None and (not np.isfinite(resolution) or resolution <= 0):
        raise ValueError("MaterialGrid resolution must be finite and positive.")
    return None if kind == "3d" else polarization


def rasterize_dispersion(
    scene,
    grid,
    *,
    kind,
    polarization,
    quality,
    resolution,
    cache_directory,
    smoothing="volume",
    metal_smoothing="staircase",
    reference_frequency=None,
    periodic_axes=(),
):
    compiled = None
    if isinstance(scene, CompiledScene):
        compiled, scene = scene, scene._scene
    options = RasterOptions(
        metal_smoothing=metal_smoothing, reference_frequency=reference_frequency
    )
    metals = staircase_materials(scene, options)
    interfaces: dict[str, list[DispersiveInterface]] = {}
    if smoothing == "farjadpour_full":
        raise ValueError(
            "Dispersive full-tensor interfaces are not supported; use farjadpour_diagonal or volume."
        )
    if smoothing == "farjadpour_diagonal":
        # Geometry integration classifies laminar supports even when all material
        # epsilon-infinity values are equal. No permittivity-gradient normal guess.
        samples = (compiled or compile_scene(scene))._native.interface_samples(
            tuple(e.tolist() for e in grid.edges),
            quality,
            "all" if kind == "3d" else f"two_dimensional_{polarization}",
            metals,
            tuple(axis in periodic_axes for axis in "xyz"),
        )
        shape = grid.shape_zyx if kind == "3d" else grid.shape_zyx[1:]
        shapes = component_shapes(shape, polarization)
        for component, record in samples.items():
            indices = np.asarray(record["indices"], dtype=np.int64)
            fractions = np.asarray(record["fractions"]).reshape(
                -1, len(scene.materials)
            )
            normals = np.asarray(record["normal_squared"])
            # A 2D electric support uses the first of the identical extruded z planes.
            interfaces[component] = []
            groups = {}
            for row in np.flatnonzero(indices < np.prod(shapes[component])):
                owners = tuple(np.flatnonzero(fractions[row] > 1e-12))
                if len(owners) > 1 and any(
                    isinstance(scene.materials[j], PoleResidue) for j in owners
                ):
                    groups.setdefault(owners, []).append(row)
            for owners, rows in groups.items():
                weights = fractions.T[np.ix_(owners, rows)]
                weights /= weights.sum(axis=0)
                interface = DispersiveInterface(
                    component,
                    indices[rows],
                    weights,
                    normals[rows],
                    tuple(scene.materials[j] for j in owners),
                )
                interfaces[component].append(interface)
    regions = []
    plane = _indicator_plane(kind, polarization, resolution)

    def scalar(medium) -> bool:
        return isinstance(medium, PoleResidue)

    for medium, result in _indicators(
        scene, grid, scalar, plane, quality, periodic_axes, cache_directory, metals
    ):
        supports = {}
        for spec in _SUPPORTS[plane].values():
            if spec.cell != "conductivity":
                continue
            diagonal = _support_diagonal(
                result.yee_tensors[spec.raster], spec.diagonal, plane
            )
            component = spec.component
            # Each native support appears once. Apply the normal correction
            # only there, preserving the original float64 weighted result.
            dtype = float if component in interfaces else diagonal.dtype
            weight = np.clip(diagonal, 0.0, 1.0, dtype=dtype)
            for interface in interfaces.get(component, ()):
                weight.flat[interface.indices] *= 1 - interface.normal_squared
            supports[component] = weight
        regions.append((medium, supports))
    return tuple(regions), tuple(chain.from_iterable(interfaces.values()))


def rasterize_tensor_dispersion(
    scene,
    grid,
    *,
    kind,
    polarization,
    quality,
    resolution,
    cache_directory,
    periodic_axes=(),
):
    """Return ``(medium, cell_fraction)`` for every dispersive tensor medium.

    Media whose static tensors need the box-local update (non-symmetric
    tensors, off-diagonal or magnetic conductivity) are included too. Painter
    order is preserved by rasterizing one indicator scene per medium; the
    volume-smoothed indicator is the medium's fraction of each cell.
    """
    plane = _indicator_plane(kind, polarization, resolution)
    entries = []
    for medium, result in _indicators(
        scene, grid, _needs_fraction, plane, quality, periodic_axes, cache_directory
    ):
        fraction = _cell_mean(result.tensors["conductivity"], "E", plane)
        entries.append((medium, np.clip(np.asarray(fraction, dtype=float), 0, 1)))
    return tuple(entries)


def has_tensor_dispersion(scene) -> bool:
    return any(_needs_fraction(m) for m in scene.materials)
