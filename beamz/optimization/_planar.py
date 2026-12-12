"""Sparse physical overlap of extruded density pixels with fixed Yee volumes."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from beamz.design.materials import Material
from beamz.design.structures import Rectangle
from beamz.lattice import component_axis_offsets_3d


@dataclass(frozen=True)
class _Overlap:
    span: slice
    source: np.ndarray
    target: np.ndarray
    weight: np.ndarray

    def apply(self, values):
        """Integrate along the leading axis, normalized by full support width."""
        out = jnp.zeros(
            (self.span.stop - self.span.start, values.shape[1]), dtype=values.dtype
        )
        return out.at[self.target].add(values[self.source] * self.weight[:, None])


def _overlap(edges, pixels):
    # Splitting at the union of edges gives at most N + M intervals.
    cuts = np.unique(np.r_[pixels, edges[(edges > pixels[0]) & (edges < pixels[-1])]])
    mid = cuts[:-1] + np.diff(cuts) / 2
    target = np.searchsorted(edges, mid, side="right") - 1
    source = np.searchsorted(pixels, mid, side="right") - 1
    widths = np.diff(cuts)
    keep = widths > 32 * np.finfo(float).eps * edges[-1]
    source, target, widths = source[keep], target[keep], widths[keep]
    if not len(target):
        raise ValueError(
            "Design thickness or pixel size is below grid coordinate precision."
        )
    span = slice(int(target[0]), int(target[-1]) + 1)
    weights = widths / np.diff(edges)[target]
    return _Overlap(span, source, target - span.start, weights.astype(np.float32))


@dataclass(frozen=True)
class _Patch:
    x: _Overlap
    y: _Overlap
    z: _Overlap
    background: np.ndarray

    @property
    def slices(self):
        return self.z.span, self.y.span, self.x.span

    def paint(self, base, contrast):
        xy = self.y.apply(self.x.apply(contrast.T).T)
        patch = self.background + self.z.weight[:, None, None] * xy
        return jnp.asarray(base).at[self.slices].set(patch)


class PlanarBinding:
    """Freeze the grid, low-index fill and overlap weights outside the JAX trace."""

    def __init__(self, sim, region):
        if not sim.is_3d or region.parameterization != "planar":
            raise ValueError("Subpixel mapping requires a planar region in 3D.")
        materials = sim._material_grid()
        if (
            materials.dispersion
            or materials.tensor_dispersion
            or materials.magnetic_tensors
            or materials.uses_full_permittivity
        ):
            raise ValueError(
                "Subpixel mapping requires scalar nondispersive dielectrics."
            )
        grid = sim.grid
        center = np.asarray(region.center) + np.asarray(sim.coordinate_offset)
        lower = center - np.asarray(region.size) / 2
        upper = center + np.asarray(region.size) / 2
        if np.any(lower <= 0) or np.any(upper >= grid.extent):
            raise ValueError("The design region must stay inside the domain boundary.")
        self.shape = region.density_shape
        self.contrast = region.eps_bounds[1] - region.eps_bounds[0]
        maps = {}
        for axis, lo, hi, count in zip(
            "xyz", lower, upper, (*self.shape[::-1], 1), strict=True
        ):
            edges = grid.axis_edges(axis) - grid.axis_edges(axis)[0]
            pixels = np.linspace(lo, hi, count + 1)
            dual = np.r_[edges[0], edges[:-1] + np.diff(edges) / 2, edges[-1]]
            maps[axis] = (_overlap(dual, pixels), _overlap(edges, pixels))
        low = region.eps_bounds[0]
        if sim.material_grid is None:
            # Resolve fixed geometry once with an empty design window. Its
            # complement can include other layers inside the same dual volume.
            design = sim.design
            design += Rectangle(
                position=tuple(lower),
                width=region.size[0],
                height=region.size[1],
                depth=region.size[2],
                material=Material(low),
            )
            seed = design.rasterize(grid, smoothing="volume")
        else:
            seed = materials

        def patch(component):
            offsets = (
                component_axis_offsets_3d(component)
                if component
                else dict.fromkeys("xyz", 0.5)
            )
            x, y, z = (maps[a][int(offsets[a] != 0)] for a in "xyz")
            values = (
                seed.yee_materials.get("eps_" + component[1])
                if component
                else seed.permittivity
            )
            if values is None:
                raise ValueError(
                    "Subpixel mapping requires explicit Yee permittivities."
                )
            background = np.asarray(values)[z.span, y.span, x.span]
            if sim.material_grid is not None and not np.allclose(
                background, low, rtol=1e-6, atol=0
            ):
                raise ValueError(
                    "A pre-rasterized grid requires a uniform low-index design window on all affected supports."
                )
            return _Patch(x, y, z, np.array(background, dtype=np.float32))

        self.cell = patch(None)
        self.electric = tuple(patch("E" + a) for a in "xyz")

    def supports(self, program, density):
        contrast = self.contrast * density
        return tuple(
            patch.paint(getattr(program.grid, "eps_" + axis), contrast)
            for axis, patch in zip("xyz", self.electric, strict=True)
        )
