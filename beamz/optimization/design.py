"""User-defined objectives over differentiable simulation data."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz.devices.monitors import ModeMonitor
from beamz.simulation.api import Simulation

from .problem import TopologyProblem
from .region import (
    EtchRobustness,
    MinimumFeaturePenalty,
    Specification,
    TopologyDesignRegion,
)
from .topology import TopologySpec


@dataclass(frozen=True)
class InverseDesign(Specification):
    simulation: Simulation
    design_region: TopologyDesignRegion
    output_monitor_names: tuple[str, ...] | None = None
    gradient_backend: str = "adjoint"
    adjoint_decay_tolerance: float = 1e-4
    checkpoint_interval: int | None = 32
    adjoint_source_grouping: str = field(
        default="frequency", metadata={"beamz_cache": False}
    )
    backend: str = field(
        default="jax", metadata={"beamz_checkpoint_legacy_default": True}
    )
    material_mapping: str = field(default="cell", metadata={"beamz_cache": False})
    etch_robustness: EtchRobustness | None = field(
        default=None, metadata={"beamz_cache": False}
    )
    _problem: TopologyProblem = field(init=False, repr=False, compare=False)
    _slices: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.etch_robustness is not None and not isinstance(
            self.etch_robustness, EtchRobustness
        ):
            raise TypeError("etch_robustness must be an EtchRobustness specification.")
        sim, region = self.simulation, self.design_region
        center = np.asarray(region.center) + np.asarray(sim.coordinate_offset)
        shape = sim._material_grid().shape
        ndim = len(shape)
        if region.parameterization == "volumetric" and ndim != 3:
            raise ValueError("Volumetric design regions require a 3D simulation.")
        sizes = np.asarray(region.size[:ndim])
        if ndim == 3 and (not np.isfinite(sizes[2]) or sizes[2] <= 0):
            raise ValueError("A 3D design region requires finite positive thickness.")
        planar = None
        if self.material_mapping == "subpixel":
            from ._planar import PlanarBinding

            if self.gradient_backend != "autodiff":
                raise ValueError(
                    "Subpixel mapping requires gradient_backend='autodiff'."
                )
            planar = PlanarBinding(sim, region)
            slices = planar.cell.slices
        elif self.material_mapping == "cell":
            low = (center[:ndim] - sizes / 2) / sim.resolution
            counts = sizes / sim.resolution
            if not (
                np.allclose(low, np.round(low), rtol=0, atol=1e-6)
                and np.allclose(counts, np.round(counts), rtol=0, atol=1e-6)
            ):
                raise ValueError(
                    "Design-region bounds must align to the simulation grid."
                )
            starts, counts = (
                np.round(low).astype(int)[::-1],
                np.round(counts).astype(int)[::-1],
            )
            if np.any(starts < 0) or np.any(starts + counts > shape):
                raise ValueError("The design region must lie inside the simulation.")
            slices = tuple(
                slice(start, start + count)
                for start, count in zip(starts, counts, strict=True)
            )
        else:
            raise ValueError("material_mapping must be 'cell' or 'subpixel'.")
        mask = np.zeros(shape, dtype=bool)
        mask[slices] = True
        names = self.output_monitor_names
        names = (
            tuple(names)
            if names is not None
            else tuple(m.name for m in sim.monitors if isinstance(m, ModeMonitor))
        )
        available = {m.name for m in sim.monitors if isinstance(m, ModeMonitor)}
        if (
            not names
            or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
            or not set(names) <= available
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
            _base_grid=sim._material_grid() if planar is not None else None,
        )
        # Request monitor data directly; the user objective supplies its VJP.
        problem = TopologyProblem(
            sim,
            topology,
            _planar=planar,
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

    def _density(self, params, *, beta=None, etch_bias=0.0):
        if not isinstance(params, Tracer):
            self.design_region.check_params(np.asarray(params))
        physical = self.design_region.material_density(
            params, beta=beta, etch_bias=etch_bias
        )
        if self.material_mapping == "subpixel":
            return physical
        target_shape = tuple(s.stop - s.start for s in self._slices)
        if self.design_region.parameterization == "planar":
            target_shape = target_shape[-2:]
        if physical.shape != target_shape:
            physical = jax.image.resize(
                physical, target_shape, method="linear", antialias=False
            )
        return (
            jnp.zeros(self._problem.topology.region_mask.shape, dtype=physical.dtype)
            .at[self._slices]
            .set(physical)
        )

    @property
    def initial_simulation(self):
        return self.to_simulation(self.design_region.initial_parameters)

    def to_simulation(self, params, *, beta=None, etch_bias=0.0):
        """Return an ordinary BeamZ simulation for inspection or verification."""
        return self._problem.material_simulation(
            self._density(params, beta=beta, etch_bias=etch_bias)
        )

    def export_design(
        self,
        params,
        *,
        threshold=0.5,
        beta=None,
        mode="contour",
        sample_spacing=None,
        check_features=False,
        layout_grid_size=1e-9,
    ):
        """Threshold density and export extruded polygons (one layer per z voxel).

        The returned geometry can be rasterized at a different verification mesh.
        ``mode`` is "contour" or "pixel_exact"; ``sample_spacing`` optionally
        refines bilinear contour sampling in metres. Fixed cells remain exact.
        For pixel_exact, check_features rejects violations of any configured
        MinimumFeaturePenalty on the thresholded physical density.
        Set check_features="layout" for Euclidean checks on the finished
        design in either export mode. The layout grid size is in metres.
        """
        from beamz.design.materials import Material
        from beamz.design.structures import Polygon, Rectangle

        from .polygonize import density_to_polygons

        self.design_region.check_params(params)
        if not 0 < threshold < 1:
            raise ValueError("threshold must lie strictly between zero and one.")
        region = self.design_region
        density = np.asarray(region.material_density(params, beta=beta))
        if check_features not in (False, True, "layout"):
            raise ValueError("check_features must be False, True or 'layout'.")
        rules = [p for p in region.penalties if isinstance(p, MinimumFeaturePenalty)]
        if check_features and not rules:
            raise ValueError("Feature checks require a MinimumFeaturePenalty.")
        if check_features and check_features != "layout":
            if mode != "pixel_exact":
                raise ValueError("Feature checks require mode='pixel_exact'.")
            for rule in rules:
                masks = rule.violations(density, region.pixel_size, threshold=threshold)
                width, spacing = masks["width"].sum(), masks["spacing"].sum()
                if width or spacing:
                    raise ValueError(
                        f"Feature violations for {rule}: {width} width pixels, "
                        f"{spacing} spacing pixels."
                    )
        center = np.asarray(region.center) + np.asarray(
            self.simulation.coordinate_offset
        )
        low = center - np.asarray(region.size) / 2
        # Use the already-validated integer grid placement. Center-size arithmetic
        # can leave a one-ulp seam against guides on the same cell edge.
        if self.simulation.material_grid is not None:
            raise ValueError(
                "Geometry export requires a Design, not a pre-rasterized grid."
            )
        if self.material_mapping == "cell":
            low[:2] = [
                self._slices[-1].start * self.simulation.resolution,
                self._slices[-2].start * self.simulation.resolution,
            ]
        is_3d = self._problem.program.config.is_3d
        z, depth = (float(low[2]), region.size[2]) if is_3d else (0.0, 0.0)
        design = self.simulation.design
        design += Rectangle(
            position=(low[0], low[1], z),
            width=region.size[0],
            height=region.size[1],
            depth=depth,
            material=Material(region.eps_bounds[0]),
        )
        layers = density if region.parameterization == "volumetric" else density[None]
        layer_depth = (
            region.pixel_size if region.parameterization == "volumetric" else depth
        )
        for index, layer in enumerate(layers):
            layer_z = z + index * layer_depth
            solid = region.fixed_solid
            void = region.fixed_void
            if region.parameterization == "volumetric":
                solid = None if solid is None else solid[index]
                void = None if void is None else void[index]
            for polygon in density_to_polygons(
                layer,
                level=threshold,
                x0=low[0],
                y0=low[1],
                dx=region.pixel_size,
                material=Material(region.eps_bounds[1]),
                mode=mode,
                sample_spacing=sample_spacing,
                fixed_solid=solid,
                fixed_void=void,
            ):
                design += Polygon(
                    vertices=[(x, y, layer_z) for x, y, _ in polygon.vertices],
                    interiors=[
                        [(x, y, layer_z) for x, y, _ in ring]
                        for ring in polygon.interiors
                    ],
                    material=polygon.material,
                    depth=layer_depth,
                    z=layer_z,
                )
        if check_features == "layout":
            for rule in rules:
                violations = rule.layout_violations(
                    design, Material(region.eps_bounds[1]), grid_size=layout_grid_size
                )
                if violations:
                    raise ValueError(
                        f"{len(violations)} layout violations for {rule}. "
                        f"First violation: {violations[0]}"
                    )
        return design

    def to_simulation_data(self, params, *, beta=None, etch_bias=0.0):
        """Run either backend and return trace-preserving modal amplitudes."""
        return self._problem.simulation_data(
            self._density(params, beta=beta, etch_bias=etch_bias),
            monitor_names=self.output_monitor_names,
        )

    def etch_scores(
        self, params, post_process_fn, *, beta=None, post_process_kwargs=None
    ):
        """Return unpenalized scalar objectives for each configured etch case."""
        biases = (
            self.etch_robustness.biases if self.etch_robustness else {"nominal": 0.0}
        )
        scores = {}
        for name, bias in biases.items():
            data = self.to_simulation_data(params, beta=beta, etch_bias=bias)
            score = jnp.asarray(post_process_fn(data, **(post_process_kwargs or {})))
            if score.shape != () or jnp.iscomplexobj(score):
                raise ValueError(
                    "post_process_fn and combined penalties must return real scalars."
                )
            scores[name] = score
        return scores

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
        scores = self.etch_scores(
            params, post_process_fn, beta=beta, post_process_kwargs=post_process_kwargs
        )
        post = (
            scores["nominal"]
            if self.etch_robustness is None
            else self.etch_robustness.aggregate(scores, maximize=maximize)
        )
        penalty = penalty_weight * jnp.asarray(
            self.design_region.penalty_value(params, beta=beta)
        )
        if penalty.shape != () or jnp.iscomplexobj(penalty):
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
    def gradient_diagnostics(self):
        return self._problem.gradient_diagnostics
