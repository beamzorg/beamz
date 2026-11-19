"""User-defined objectives over differentiable simulation data."""

from dataclasses import dataclass, field
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz.devices.monitors import ModeMonitor
from beamz.simulation.api import Simulation

from .data import ModeData
from .problem import TopologyProblem
from .region import Specification, TopologyDesignRegion
from .topology import TopologySpec


@dataclass(frozen=True)
class InverseDesign(Specification):
    simulation: Simulation
    design_region: TopologyDesignRegion
    output_monitor_names: tuple[str, ...] | None = None
    gradient_backend: str = "frequency"
    adjoint_decay_tolerance: float = 1e-4
    checkpoint_interval: int | None = 32
    adjoint_source_grouping: str = field(
        default="frequency", metadata={"beamz_cache": False}
    )
    backend: str = field(
        default="jax", metadata={"beamz_checkpoint_legacy_default": True}
    )
    _problem: TopologyProblem = field(init=False, repr=False, compare=False)
    _slices: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        sim, region = self.simulation, self.design_region
        center = np.asarray(region.center) + np.asarray(sim.coordinate_offset)
        shape = sim._material_grid().shape
        ndim = len(shape)
        if region.parameterization == "volumetric" and ndim != 3:
            raise ValueError("Volumetric design regions require a 3D simulation.")
        sizes = np.asarray(region.size[:ndim])
        if ndim == 3 and (not np.isfinite(sizes[2]) or sizes[2] <= 0):
            raise ValueError("A 3D design region requires finite positive thickness.")
        bounds = np.stack((center[:ndim] - sizes / 2, sizes)) / sim.resolution
        cells = np.rint(bounds)
        if not np.allclose(bounds, cells, rtol=0, atol=1e-6):
            raise ValueError("Design-region bounds must align to the simulation grid.")
        starts, counts = cells.astype(int)[:, ::-1]
        if np.any(starts < 0) or np.any(starts + counts > shape):
            raise ValueError("The design region must lie inside the simulation.")
        slices = tuple(
            slice(start, start + count)
            for start, count in zip(starts, counts, strict=True)
        )
        mask = np.zeros(shape, dtype=bool)
        mask[slices] = True
        available = tuple(m.name for m in sim.monitors if isinstance(m, ModeMonitor))
        requested = self.output_monitor_names
        names = available if requested is None else tuple(requested)
        if (
            not names
            or not all(isinstance(n, str) and n in available for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "output_monitor_names must select unique existing ModeMonitor names."
            )
        topology = TopologySpec(
            design=sim.design,
            region_mask=mask,
            resolution=sim.resolution,
            eps_min=region.eps_bounds[0],
            eps_max=region.eps_bounds[1],
            projection_type="identity",
        )
        # Request monitor data directly; the user objective supplies its VJP.
        problem = TopologyProblem(
            sim,
            topology,
            output_monitor_names=names,
            backend=self.backend,
            gradient_backend=self.gradient_backend,
            adjoint_decay_tolerance=self.adjoint_decay_tolerance,
            checkpoint_interval=self.checkpoint_interval,
            adjoint_source_grouping=self.adjoint_source_grouping,
        )
        object.__setattr__(self, "output_monitor_names", names)
        object.__setattr__(self, "_problem", problem)
        object.__setattr__(self, "_slices", slices)

    def _physical(self, params: Any, beta: float | None) -> jax.Array:
        if not isinstance(params, Tracer):
            self.design_region.check_params(params)
        return self.design_region.material_density(params, beta=beta)

    def _embed(self, physical: jax.Array) -> jax.Array:
        # Planar density broadcasts through the extrusion, even on a 3D grid.
        target = tuple(s.stop - s.start for s in self._slices)
        if self.design_region.parameterization == "planar":
            target = target[-2:]
        if physical.shape != target:
            physical = jax.image.resize(
                physical, target, method="linear", antialias=False
            )
        grid = jnp.zeros(self._problem.topology.region_mask.shape, dtype=physical.dtype)
        return grid.at[self._slices].set(physical)

    def _density(self, params, *, beta=None):
        return self._embed(self._physical(params, beta))

    @property
    def initial_simulation(self):
        return self.to_simulation(self.design_region.initial_parameters)

    def to_simulation(self, params, *, beta=None):
        """Return an ordinary BeamZ simulation for inspection or verification."""
        return self._problem.material_simulation(self._density(params, beta=beta))

    def export_design(
        self, params, *, threshold=0.5, beta=None, mode="contour", sample_spacing=None
    ):
        """Threshold density and export extruded polygons (one layer per z voxel).

        The returned geometry can be rasterized at a different verification mesh.
        ``mode`` is "contour" or "pixel_exact"; ``sample_spacing`` optionally
        refines bilinear contour sampling in metres. Fixed cells remain exact.
        """
        from beamz.design.materials import Material
        from beamz.design.structures import Rectangle

        from .polygonize import _extrude, density_to_shapely_geometry

        self.design_region.check_params(params)
        if not 0 < threshold < 1:
            raise ValueError("threshold must lie strictly between zero and one.")
        region = self.design_region
        y, x = self._slices[-2:]
        dx = self.simulation.resolution
        depth = region.size[2] if len(self._slices) == 3 else 0.0
        z = (
            region.center[2] + self.simulation.coordinate_offset[2] - depth / 2
            if depth
            else 0.0
        )
        low = (x.start * dx, y.start * dx, z)
        design = self.simulation.design
        background = Rectangle(
            position=low,
            width=region.size[0],
            height=region.size[1],
            depth=depth,
            material=Material(region.eps_bounds[0]),
        )
        density = np.asarray(region.material_density(params, beta=beta))
        volumetric = region.parameterization == "volumetric"
        step = region.pixel_size if volumetric else depth
        solid = Material(region.eps_bounds[1])
        structures = [*design.structures, background]

        def layer_mask(mask, index: int):
            return mask[index] if volumetric and mask is not None else mask

        for i, layer in enumerate(density if volumetric else density[None]):
            geometry = density_to_shapely_geometry(
                layer,
                level=threshold,
                x0=low[0],
                y0=low[1],
                dx=region.pixel_size,
                mode=mode,
                sample_spacing=sample_spacing,
                fixed_solid=layer_mask(region.fixed_solid, i),
                fixed_void=layer_mask(region.fixed_void, i),
            )
            structures.extend(_extrude(geometry, solid, z=z + i * step, depth=step))
        return design.updated_copy(structures=structures)

    def to_simulation_data(self, params, *, beta=None):
        """Run either backend and return trace-preserving modal amplitudes."""
        return self._modal_data(self._physical(params, beta))

    def _modal_data(self, physical: jax.Array) -> Mapping[str, ModeData]:
        return self._problem.simulation_data(
            self._embed(physical), monitor_names=self.output_monitor_names
        )

    def _evaluate(
        self,
        params,
        post_process_fn,
        maximize,
        *,
        beta=None,
        penalty_weight=1.0,
        post_process_kwargs=None,
    ):
        physical = self._physical(params, beta)
        data = self._modal_data(physical)
        post = jnp.asarray(post_process_fn(data, **(post_process_kwargs or {})))
        region = self.design_region
        inputs = (
            jnp.asarray(params) if region.penalty_input == "parameters" else physical
        )
        penalty = penalty_weight * jnp.asarray(region._penalty(inputs))
        if any(v.shape or jnp.iscomplexobj(v) for v in (post, penalty)):
            raise ValueError(
                "post_process_fn and combined penalties must return real scalars."
            )
        score = (post if maximize else -post) - penalty
        return score, (post, penalty)

    def make_objective_fn(
        self,
        post_process_fn,
        maximize=True,
        *,
        beta=None,
        penalty_weight=1.0,
        post_process_kwargs=None,
    ):
        """Return a scalar function usable with jax.value_and_grad."""
        if not callable(post_process_fn):
            raise TypeError("post_process_fn must be callable.")
        return lambda params: self._evaluate(
            params,
            post_process_fn,
            maximize,
            beta=beta,
            penalty_weight=penalty_weight,
            post_process_kwargs=post_process_kwargs,
        )[0]

    @property
    def execution_plan(self):
        """Metal differentiation strategy and estimated workspace, when available."""
        return self._problem.execution_plan

    @property
    def gradient_diagnostics(self):
        return self._problem.gradient_diagnostics
