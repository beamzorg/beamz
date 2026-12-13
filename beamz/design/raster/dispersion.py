"""Rasterize dispersive material ownership on electric Yee supports.

A separate indicator raster for each medium preserves painter order and native
geometry integration. Tangential response uses volume-averaged poles. Sparse native interface data
provide the harmonic normal response through a coupled constituent-field ADE.
"""

from dataclasses import replace

import numpy as np

from beamz.design.discretization import _SUPPORTS, _cell_mean, _support_diagonal
from beamz.design.dispersion import PoleResidue
from beamz.design.dispersive_interfaces import DispersiveInterface
from beamz.design.materials import Material
from beamz.lattice import component_shapes

from . import _native  # type: ignore[attr-defined]
from .engine import RasterOptions, rasterize, staircase_materials


def _indicators(scene, grid, select, plane, quality, periodic_axes, cache, metals=None):
    """Read indicator tensors directly. Unit conductivity tracks each medium in painter order."""
    options = RasterOptions(
        quality=quality,
        smoothing="volume",
        periodic_axes=periodic_axes,
        components="all" if plane is None else f"two_dimensional_{plane}",
    )
    for index, medium in enumerate(scene.materials):
        if not select(medium):
            continue
        indicators = tuple(
            Material(1.0, conductivity=float(i == index))
            for i in range(len(scene.materials))
        )
        result = rasterize(
            replace(scene, materials=indicators),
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
    metals = staircase_materials(
        scene,
        RasterOptions(
            metal_smoothing=metal_smoothing, reference_frequency=reference_frequency
        ),
    )
    interfaces = []
    normal_weights = {}
    if smoothing == "farjadpour_full":
        raise ValueError(
            "Dispersive full-tensor interfaces are not supported; use farjadpour_diagonal or volume."
        )
    if smoothing == "farjadpour_diagonal":
        # Geometry integration classifies laminar supports even when all material
        # epsilon-infinity values are equal. No permittivity-gradient normal guess.
        native = _native.compile_scene(scene.to_json())
        samples = native.interface_samples(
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
            keep = indices < np.prod(shapes[component])
            indices, fractions, normals = indices[keep], fractions[keep], normals[keep]
            groups = {}
            for row, f in enumerate(fractions):
                owners = tuple(np.flatnonzero(f > 1e-12))
                if len(owners) > 1 and any(
                    isinstance(scene.materials[j], PoleResidue) for j in owners
                ):
                    groups.setdefault(owners, []).append(row)
            mask = np.zeros(shapes[component], dtype=float)
            for owners, rows in groups.items():
                f = fractions[rows][:, owners].T
                f /= f.sum(axis=0)
                interface = DispersiveInterface(
                    component,
                    indices[rows],
                    f,
                    normals[rows],
                    tuple(scene.materials[j] for j in owners),
                )
                interfaces.append(interface)
                mask.reshape(-1)[interface.indices] = interface.normal_squared
            normal_weights[component] = mask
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
            diagonal = _support_diagonal(result.yee_tensors[spec.raster], spec.diagonal)
            weight = np.clip(diagonal if plane is None else diagonal[0], 0.0, 1.0)
            component = spec.component
            if component in normal_weights:
                weight = weight * (1 - normal_weights[component])
            supports[component] = weight
        regions.append((medium, supports))
    return tuple(regions), tuple(interfaces)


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


def _needs_fraction(medium) -> bool:
    """Tensor poles and box-local static tensor terms both need a cell fraction."""
    from beamz.design.anisotropic import AnisotropicMedium

    return isinstance(medium, AnisotropicMedium) and (
        medium.is_dispersive or medium.requires_static_correction
    )
