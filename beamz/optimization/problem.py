"""A complete fixed-grid topology optimization workflow."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz._region_array import any_nonzero
from beamz.const import LIGHT_SPEED
from beamz.design.discretization import _allclose_bounded
from beamz.design.materials import Material
from beamz.devices.monitors import FieldMonitor, ModeMonitor
from beamz.devices.sources import GaussianBeamSource, ModeSource
from beamz.simulation.execute import _run_results, build_scan
from beamz.simulation.execute import initial_program_state as initial_program_state
from beamz.simulation.execute.gradients.autodiff import (
    _checkpoint_interval,
    _initial_state,
    build_differentiable_scan,
)
from beamz.simulation.execute.gradients.coefficients import (
    TOPOLOGY_NUMERICS_VERSION,
    _logical_array,
    topology_coefficients,
    topology_material_grid,
)
from beamz.simulation.execute.gradients.coefficients import (
    topology_yee_permittivity as topology_yee_permittivity,
)
from beamz.simulation.execute.sharding import placement as sharding
from beamz.simulation.execute.sharding.gradients import place_parameter

from ._validation import _readonly_array, check_density, step_count
from .objectives import ModePower, WeightedObjective
from .objectives import SoftMinModePower as _SoftMinModePower
from .polygonize import density_to_polygons
from .result import TopologyResult, _checkpoint_fingerprint, load_result
from .topology import TopologySpec
from .topology import TopologyState as TopologyState


class TopologyProblem:
    """Optimize a topology region against a scalar modal objective.

    Supports uniform grids, scalar lossless dielectrics, a fixed mode or
    Gaussian-beam source, and spectral monitors. Geometry, port modes,
    boundaries, timestep, and run length stay fixed across iterations.

    Parameters
    ----------
    simulation : Simulation
        Base simulation containing the fixed geometry, source, and monitors.
    topology : TopologySpec
        Existing density transform, design mask, and optimizer configuration.
    objective : ModePower, SoftMinModePower, or WeightedObjective
        Modal power averaged across selected frequencies, or a weighted combination
        rewarding transmission and penalizing reflection/unwanted-port power.
        SoftMinModePower targets the weakest selected frequencies instead.
    checkpoint_interval : int, default=32
        Timestep chunk length for reverse-mode rematerialization. With ``None``,
        JAX retains ordinary history and CUDA balances saved boundary and replay storage.
    backend : {"jax", "cuda"}, default="jax"
        Execution backend. CUDA supports exact checkpointed autodiff on 3D grids.
    gradient_backend : {"autodiff", "adjoint"}, default="autodiff"
        Exact checkpointed differentiation through FDTD, or a spectral Maxwell
        adjoint after a pulsed FDTD forward run. The latter runs adjoint FDTD
        simulations and requires decayed fields and full-run rectangular monitors.
    sharding : ShardingConfig or compatible value, optional
        Device placement for checkpointed 3D autodiff with the JAX backend.
    adjoint_decay_tolerance : float, default=1e-4
        Maximum terminal/peak field norm for the spectral backend. This check is
        necessary, but run-duration convergence must still be verified.
    """

    def __init__(
        self,
        simulation,
        topology: TopologySpec,
        objective: ModePower | WeightedObjective | None = None,
        *,
        checkpoint_interval: int | None = 32,
        backend="jax",
        gradient_backend="autodiff",
        adjoint_decay_tolerance=1e-4,
        adjoint_source_grouping="frequency",
        output_monitor_names=None,
        sharding=None,
    ):
        if gradient_backend not in ("autodiff", "adjoint"):
            raise ValueError("gradient_backend must be 'autodiff' or 'adjoint'.")
        if backend not in ("jax", "cuda"):
            raise ValueError("backend must be 'jax' or 'cuda'.")
        if backend == "cuda" and gradient_backend == "adjoint":
            raise ValueError("The spectral Maxwell adjoint requires backend='jax'.")
        tolerance = adjoint_decay_tolerance
        if not isinstance(tolerance, (int, float)) or not 0 < tolerance < 1:
            raise ValueError(
                "adjoint_decay_tolerance must be finite and between zero and one."
            )
        if adjoint_source_grouping not in ("frequency", "auto"):
            raise ValueError("adjoint_source_grouping must be frequency or auto.")
        self.adjoint_source_grouping = adjoint_source_grouping
        self.gradient_backend = gradient_backend
        self.backend = backend
        self.adjoint_decay_tolerance = float(tolerance)
        self.simulation = simulation
        self.topology = topology
        self.objective = objective
        if objective is None:
            if not output_monitor_names:
                raise ValueError("Supply an objective or output_monitor_names.")
            terms = ()
            self.frequency_requests = tuple(
                (name, None) for name in output_monitor_names
            )
        elif isinstance(objective, (ModePower, WeightedObjective)):
            terms = objective.terms
            self.frequency_requests = tuple((t.monitor, t.frequencies) for t in terms)
        else:
            raise TypeError(
                "TopologyProblem supports ModePower and weighted modal objectives."
            )
        self._design = None
        compile_simulation = simulation
        if topology.materials is not None:
            if backend != "jax":
                raise ValueError(
                    "Tensor and multi-material topology design requires backend='jax'."
                )
            from .anisotropic_design import AnisotropicDesignBinding

            self._design = AnisotropicDesignBinding(
                simulation._material_grid(), topology.region_mask, topology.materials
            )
            compile_simulation = simulation.updated_copy(
                material_grid=self._design.compile_grid()
            )
        self.program = program = compile_simulation.compile(
            backend=backend, sharding=sharding
        )
        self.checkpoint_interval = (
            _checkpoint_interval(checkpoint_interval, program)
            if backend == "cuda"
            else checkpoint_interval
        )
        self._distributed = program.sharding.layout.enabled
        self._validate()
        scan = self._prepare_scan(float(simulation.time[0]))
        # Built-in objectives bind coordinates and materials, never field samples.
        # Let custom binders inspect the complete initial state as before.
        builtin = (ModePower, _SoftMinModePower, WeightedObjective)
        custom = objective is not None and any(
            type(term) not in builtin for term in (objective, *terms)
        )
        self._binding_results = results = _run_results(
            simulation, program, self._initial if custom else None
        )
        cache = {}
        reduce_objective = (
            objective.bind(results, program, cache)
            if objective is not None
            else lambda _: jnp.asarray(0.0)
        )
        spectra = [term.bind_spectrum(results, program, cache) for term in terms]

        def simulate(density, beta):
            design = self._design
            if design is None:
                return scan(self._initial, self._coefficients(density, beta))
            rho = self._physical_density(density, beta)
            supports = design.supports(rho)
            coefficients = design.coefficients(program, supports)
            plan = design._bound_plan(program, rho, supports, coefficients)
            return scan(self._initial, coefficients, None, None, plan)

        def evaluate(density, beta):
            return reduce_objective(simulate(density, beta))

        def evaluate_spectra(density, beta):
            state = simulate(density, beta)
            return tuple(spectrum(state) for spectrum in spectra)

        self._evaluate = jax.jit(evaluate)
        self._spectra = jax.jit(evaluate_spectra)
        self._simulate = jax.jit(simulate)
        self._modal_data_bindings = {}
        self._spectral_adjoint = None
        if gradient_backend == "adjoint":
            from beamz.simulation.execute.gradients.spectral_adjoint import (
                SpectralAdjoint,
            )

            self._spectral_adjoint = SpectralAdjoint(
                self, reduce_objective, decay_tolerance=self.adjoint_decay_tolerance
            )
            self._value_and_grad = self._spectral_adjoint.value_and_grad
        else:
            self._value_and_grad = jax.jit(jax.value_and_grad(evaluate))
        self.fingerprint = self._fingerprint()

    def _prepare_scan(self, t0):
        program = self.program
        needs_ad = self._distributed or self.backend == "cuda"
        build = build_differentiable_scan if needs_ad else build_scan
        scan = build(program, checkpoint_interval=self.checkpoint_interval)
        self._initial = _initial_state(program, t0)
        options = self.topology._transform_options
        if self._distributed:
            # Place the immutable masks once. Sharded runs never stage the whole
            # design on the default accelerator before distributing it.
            self._base_eps = place_parameter(program, program.grid.permittivity)
            for name in ("mask", "fixed_structure_mask", "fixed_solid", "fixed_void"):
                if options[name] is not None:
                    options[name] = place_parameter(program, options[name])
        else:
            options["mask"] = jnp.asarray(options["mask"])
            if self._design is None:
                self._base_eps = jnp.asarray(program.grid.material_grid.permittivity)
        self._transform_options = options
        self._mask = cast(jax.Array, options["mask"])
        return scan

    def _coefficients(self, density, beta):
        eps = self._permittivity(density, beta)
        return topology_coefficients(self.program, eps, self._mask)

    def _fingerprint(self, *, legacy_defaults=False):
        return _checkpoint_fingerprint(
            (
                TOPOLOGY_NUMERICS_VERSION,
                self.simulation,
                self.topology,
                self.objective or self.frequency_requests,
                self.gradient_backend,
                self.adjoint_decay_tolerance,
                self.adjoint_source_grouping,
            ),
            self.simulation,
            legacy_defaults=legacy_defaults,
        )

    def simulation_data(self, density, *, beta=1.0, monitor_names=None):
        """Run and return differentiable ``data[name].amps.sel(...).values``.

        Use inside a JAX scalar objective and call ``jax.value_and_grad``. Names,
        port modes, and coordinates are static; complex amplitude values retain
        the selected simulation derivative. This modal subset is not xarray and
        does not support arbitrary field-monitor or interpolation operations.
        """
        from .data import bind_modal_data

        if monitor_names is None:
            monitor_names = (
                m.name for m in self.simulation.monitors if isinstance(m, ModeMonitor)
            )
        names = tuple(monitor_names)
        if names not in self._modal_data_bindings:
            if not names or len(set(names)) != len(names):
                raise ValueError("monitor_names must be nonempty and unique.")
            with jax.ensure_compile_time_eval():
                self._modal_data_bindings[names] = bind_modal_data(
                    self._binding_results, self.program, names
                )
        values = self._density(density)
        beta = jnp.asarray(beta, dtype=jnp.float32)
        if self._spectral_adjoint is None:
            state = self._simulate(values, beta)
        else:
            # The low-level problem plans frequencies from its objective. A
            # data-returning caller must not silently access unplanned outputs.
            available = self._spectral_adjoint.frequencies
            requested = (m for m in self.program.monitors if m.name in names)
            if not all(np.isin(m.freq_hz, available).all() for m in requested):
                raise ValueError(
                    "Requested monitor frequencies are not included in this adjoint problem's objective."
                )
            state = self._spectral_adjoint._monitor_state(values, beta)
        return self._modal_data_bindings[names](state)

    def _validate_sharding(self):
        if self.gradient_backend != "autodiff":
            raise ValueError("Sharded topology requires gradient_backend='autodiff'.")
        if self.backend != "jax":
            raise ValueError("Sharded topology requires backend='jax'.")
        if self._design is not None:
            raise ValueError("Sharded topology requires scalar two-material design.")

    def _validate(self):
        sim, spec, program = self.simulation, self.topology, self.program
        if self._distributed:
            self._validate_sharding()
        grid, config = program.grid, program.config
        media, mask = grid.material_grid, spec.region_mask
        axes = tuple("xyz" if config.is_3d else "xy")
        if not config.is_3d and sim.plane_2d != "xy":
            raise ValueError("TopologyProblem supports 2D xy or 3D simulations.")
        if grid.geometry.metric_kind_for(axes) != "isotropic_uniform":
            raise ValueError("TopologyProblem requires a uniform grid.")
        design = sim.design
        if design != spec.design:
            raise ValueError(
                "TopologySpec.design must match the base simulation design."
            )
        if sim.material_grid is not None:
            raise ValueError(
                "TopologyProblem currently requires design-rasterized materials."
            )
        materials = (design.background, *(s.material for s in design.structures))
        if any(
            not isinstance(m, Material) or np.ndim(m.permittivity) for m in materials
        ):
            raise ValueError("TopologyProblem requires scalar Material permittivity.")
        if mask.shape != media.shape or not mask.any():
            raise ValueError(
                "Topology mask must be nonempty and match the simulation material grid."
            )
        if spec.resolution is None or not np.isclose(
            spec.resolution, sim.resolution, rtol=1e-10, atol=0
        ):
            raise ValueError("Topology and simulation resolution must agree.")
        if not 0 < spec.eps_min < spec.eps_max < np.inf:
            raise ValueError("Require finite 0 < eps_min < eps_max.")
        if not np.isfinite(spec.beta_schedule).all() or min(spec.beta_schedule) <= 0:
            raise ValueError(
                "The optimization beta schedule must be finite and positive."
            )
        if not 0 < spec.learning_rate < np.inf:
            raise ValueError(
                "The optimization learning rate must be finite and positive."
            )
        if config.is_3d and (spec.filter_radius != 0 or spec.projection_type == "ssp"):
            raise ValueError(
                "3D low-level topology requires zero filter radius and no SSP; apply density transforms through TopologyDesignRegion."
            )
        if not 0 <= spec.filter_radius < np.inf:
            raise ValueError("filter_radius must be finite and nonnegative.")
        if not 0 < spec.projection_eta < 1:
            raise ValueError("projection_eta must lie strictly between zero and one.")
        if media.uses_full_permittivity and self._design is None:
            raise ValueError(
                "TopologyProblem requires scalar permittivity; use TopologySpec "
                "materials (or material_min/material_max) for anisotropic designs."
            )
        for axis in "xyz":
            if any_nonzero(getattr(grid, f"sig_{axis}")):
                raise ValueError(
                    "TopologyProblem requires lossless materials; use CPML instead of sponge PML."
                )
            if not media.uses_magnetic_tensors and not _allclose_bounded(
                getattr(grid, f"mu_h{axis}"), 1
            ):
                raise ValueError("TopologyProblem requires relative permeability one.")
        self._validate_tensor_media(mask)
        self._validate_devices()
        # Every design material's smallest principal permittivity bounds dt.
        min_eps = min(
            spec.eps_min,
            float(np.min(grid.permittivity)),
            getattr(self._design, "min_permittivity", np.inf),
        )
        cfl = sim.resolution * np.sqrt(min_eps / len(axes)) / LIGHT_SPEED
        if config.dt > cfl * (1 + 1e-6):
            raise ValueError(
                "Simulation timestep violates the CFL bound for the topology material range."
            )
        self._validate_clearance()

    def _validate_devices(self):
        sim = self.simulation
        supported = (ModeSource, GaussianBeamSource)
        if len(sim.sources) != 1 or not isinstance(sim.sources[0], supported):
            raise ValueError(
                "TopologyProblem requires exactly one fixed ModeSource or GaussianBeamSource."
            )
        if not all(isinstance(m, (ModeMonitor, FieldMonitor)) for m in sim.monitors):
            raise ValueError(
                "TopologyProblem accepts frequency-domain ModeMonitor/FieldMonitor only."
            )
        if not self.program.config.is_3d and any(
            np.argmin(m.size) == 2 for m in sim.monitors
        ):
            raise ValueError("2D spectral monitors must be lines normal to x or y.")
        monitor_names = {monitor.name for monitor in sim.monitors}
        for term in () if self.objective is None else self.objective.terms:
            if term.monitor not in monitor_names:
                raise ValueError("Objective monitor is not present in the simulation.")
            ref = term.reference_monitor
            if ref is not None and ref not in monitor_names:
                raise ValueError("Reference monitor is not present in the simulation.")

    def _validate_tensor_media(self, mask: np.ndarray) -> None:
        """Allow tensor permeability and tensor-pole media only outside the design.

        Their corrections use static compile-time constitutive coefficients, so
        the design density must not reach their supports. The default
        differentiable scan differentiates through them; the spectral adjoint
        replays bare Yee kernels and cannot.
        """
        design, program = self._design, self.program
        adjoint = self.gradient_backend == "adjoint"
        if design is not None and adjoint:
            raise ValueError(
                "TopologySpec design materials require the default autodiff "
                "gradient backend."
            )
        plan = None if program.dispersion is None else program.dispersion.anisotropic
        if plan is None:
            return
        if plan.electric is not None:
            # Design bindings rebuild E coefficients from the grid, which would
            # undo the vacuum coefficients the full static-tensor box relies on.
            raise ValueError(
                "TopologyProblem does not yet support media with non-symmetric "
                "tensors or off-diagonal conductivity."
            )
        if adjoint:
            raise ValueError(
                "gradient_backend='adjoint' does not support tensor permeability or "
                "tensor-pole media; use the default differentiable scan."
            )
        # The design media's own regions are rebuilt from the density each run.
        fixed = (
            plan.electric_regions
            if design is None
            else (r for r, owner in design._electric_regions(program) if owner is None)
        )
        if any(
            region is not None and mask[region.box.cell_slices].any()
            for region in (*fixed, *plan.magnetic_regions, plan.magnetic)
        ):
            raise ValueError(
                "TopologyProblem design regions must not overlap tensor permeability "
                "or tensor-pole media (including their two-cell coupling halo)."
            )

    def _validate_clearance(self) -> None:
        sim = self.simulation
        # A fixed source or modal basis is valid only if its entire transverse
        # material slice is outside the design, with a two-cell sampling margin.
        mask = self.topology.region_mask
        planes = [np.moveaxis(mask, -1 - i, 0) for i in range(mask.ndim)]
        if any(cells[0].any() or cells[-1].any() for cells in planes):
            raise ValueError("The design region must stay inside the domain boundary.")
        pml = self.program.grid.pml_data
        monitors = (m for m in sim.monitors if isinstance(m, ModeMonitor))
        for device in (*sim.sources, *monitors):
            if isinstance(device, GaussianBeamSource):
                axis = "xyz".index(device.direction[-1])
                clearance = max(2, device.max_shift + 1)
            else:
                axis = int(np.argmin(device.size))
                clearance = 2
            if axis >= mask.ndim:
                raise ValueError(
                    "Optimization mode planes must be normal to an active grid axis."
                )
            position = float(device.center[axis]) / sim.resolution
            index = round(position)
            sigma = None if pml is None else pml.get("sigma_" + "xyz"[axis])
            if sigma is not None:
                profile = np.moveaxis(np.asarray(sigma), -1 - axis, 0)
                if 0 <= index < len(profile) and np.max(profile[index]) > 0:
                    raise ValueError(
                        "Keep source and mode-monitor planes outside the absorber along their normal axis."
                    )
            # Trim the outer cells by their actual distance. Rounding
            # position +/- clearance first changes near-integer decisions.
            lo, hi = index - clearance, index + clearance
            start = max(0, lo + int(position - lo > clearance))
            stop = max(0, hi + int(hi - position <= clearance))
            if planes[axis][start:stop].any():
                label = "two" if clearance == 2 else str(clearance)
                raise ValueError(
                    f"Keep the design at least {label} cells away from source and mode-monitor planes."
                )
        if pml is not None:
            profiles = (
                (np.asarray(pml["mask"]),)
                if "mask" in pml
                else tuple(np.asarray(pml["sigma_" + a]) > 0 for a in "xyz")
            )
            if np.broadcast_shapes(*(p.shape for p in profiles)) != mask.shape:
                raise ValueError("Unsupported absorber mask for topology optimization.")
            for profile in profiles:
                # Project the design onto each profile instead of broadcasting
                # three 1D CPML profiles into a dense volume.
                axes = tuple(
                    i for i, n in enumerate(profile.shape, -profile.ndim) if n == 1
                )
                occupied = mask.any(axis=axes, keepdims=True) if axes else mask
                if np.any(profile & occupied):
                    raise ValueError("The design region must not overlap the absorber.")

    def _physical_density(self, density, beta):
        # Only a spatial filter can carry exterior samples across the mask.
        # The transform itself always masks the filtered output.
        if self.topology.filter_radius_cells:
            density = jnp.where(self._mask, density, 0.0)
        return self.topology._transform(density, beta, options=self._transform_options)

    def _permittivity(self, density, beta):
        physical = self._physical_density(density, beta)
        spec = self.topology
        return jnp.where(
            self._mask,
            spec.eps_min + (spec.eps_max - spec.eps_min) * physical,
            self._base_eps,
        )

    def _density(self, density):
        # Preserve nested tracer inputs without copying them through host NumPy.
        if isinstance(density, (tuple, list, Tracer)):
            density = jnp.asarray(density, dtype=jnp.float32)
        shape = self.topology.density_shape
        if isinstance(density, Tracer):
            if not self._distributed and density.shape != shape:
                raise ValueError("Density must match the topology density shape.")
        else:
            density = np.asarray(density, dtype=np.float32)
            if self._distributed and density.shape == self._mask.shape:
                shape = density.shape
            check_density(density, shape)
        if self._distributed:
            return place_parameter(self.program, density)
        return jnp.asarray(density)

    def _logical(self, values) -> np.ndarray:
        """Strip the high-side padding of sharded density and gradient arrays."""
        return _logical_array(values, self.topology.density_shape)

    def value(self, density, *, beta=1.0):
        """Evaluate the reduced scalar objective for latent design parameters."""
        value = float(self._evaluate(self._density(density), self._beta(beta)))
        if not np.isfinite(value):
            raise FloatingPointError(
                "Nonfinite objective; check stability and incoming modal power."
            )
        return value

    @staticmethod
    def _beta(beta: float | None):
        if (
            not isinstance(beta, (int, float, np.integer, np.floating))
            or not np.isfinite(beta)
            or beta <= 0
        ):
            raise ValueError("beta must be a finite positive scalar.")
        return jnp.asarray(beta, dtype=jnp.float32)

    def value_and_grad(self, density, *, beta=1.0):
        """Return the scalar objective and the selected backend's density gradient."""
        value, gradient = self._value_and_grad(self._density(density), self._beta(beta))
        value, gradient = float(value), self._logical(gradient)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError(
                "Nonfinite objective/gradient; check FDTD stability and source spectrum."
            )
        return value, gradient

    @property
    def gradient_diagnostics(self):
        """Return spectral decay/solve diagnostics from the last gradient call."""
        diagnostics = getattr(self._spectral_adjoint, "last_diagnostics", None)
        return None if diagnostics is None else dict(diagnostics)

    def spectra(self, density, *, beta=1.0):
        """Return unweighted per-frequency powers for each objective term.

        The tuple follows ``objective.terms``; each array follows that term's
        requested frequencies, or its monitor's order when no subset is supplied.
        Ratios include reference normalization. One forward solve produces every
        spectrum. Keeping these physical values separate from the weighted score
        makes transmission, reflection, and crosstalk individually inspectable.
        """
        values = tuple(
            map(np.asarray, self._spectra(self._density(density), self._beta(beta)))
        )
        if not all(np.isfinite(v).all() for v in values):
            raise FloatingPointError(
                "Nonfinite modal spectrum; check stability and incoming modal power."
            )
        return values

    def physical_density(self, result: TopologyResult):
        """Return final physical density at the recorded projection strength."""
        self._check_result(result)
        params = self._density(result.final_params)
        return self._logical(self._physical_density(params, self._beta(result.beta)))

    def _check_result(self, result):
        if result.fingerprint != self.fingerprint:
            raise ValueError("Result belongs to a different optimization problem.")

    def run(
        self,
        num_steps=None,
        *,
        steps=None,
        initial_density=None,
        resume=None,
        stop_after=None,
        checkpoint=None,
        checkpoint_every=1,
        callback=None,
    ):
        """Optimize an arbitrary mask using the shared result/checkpoint API.

        steps defines the fixed beta horizon; stop_after pauses at an absolute
        completed-step limit. Retain that horizon when resuming. num_steps is
        accepted for existing callers. Rectangular regions can instead use
        InverseDesign and AdamOptimizer with an independent projection schedule.
        """
        from .optimizer import _bounded_update, _optimize

        if steps is not None and num_steps is not None:
            raise ValueError("Supply steps or num_steps, not both.")
        total = step_count(
            num_steps if steps is None else steps, "num_steps", minimum=1
        )
        limit = total if stop_after is None else step_count(stop_after, "stop_after")
        if limit > total:
            raise ValueError(
                "stop_after must be an integer between zero and num_steps."
            )
        spec = self.topology
        optimizer = spec._optimizer()
        if resume is not None:
            if initial_density is not None:
                raise ValueError("Use initial_density or resume, not both.")
            result = resume if isinstance(resume, TopologyResult) else self.load(resume)
            self._check_result(result)
            if result.total_steps != total or limit < result.completed_steps:
                raise ValueError(
                    "Resume must preserve the total beta schedule and completed steps."
                )
        else:
            density = self._density(spec.initial_state(initial_density).density)
            beta = spec.beta(0, total)
            result = TopologyResult(
                self,
                (_readonly_array(self._logical(density), float),),
                optimizer.init(density),
                initial_objective=self.value(density, beta=beta),
                fingerprint=self.fingerprint,
                total_steps=total,
                _initial_beta=beta,
            )

        if self._distributed:
            advance = jax.jit(partial(_bounded_update, optimizer, mask=self._mask))

            def update(density, opt_state, gradient):
                grad = place_parameter(self.program, np.asarray(gradient, np.float32))
                updated, state, change = advance(
                    self._density(density), opt_state, grad
                )
                return self._logical(updated), state, change
        else:
            update = partial(spec._update_parameters, optimizer)

        return _optimize(
            result,
            limit,
            evaluate=self.value_and_grad,
            optimizer=optimizer,
            settings=lambda i: dict(beta=spec.beta(i, total)),
            update=update,
            evaluate_after=self.value,
            checkpoint=checkpoint,
            checkpoint_every=checkpoint_every,
            callback=callback,
        )

    def load(self, path):
        result = load_result(
            path,
            design=self,
            fingerprint=self.fingerprint,
            optimizer=self.topology._optimizer(),
            shape=self.topology.density_shape,
            legacy_fingerprint=(
                (lambda: self._fingerprint(legacy_defaults=True))
                if self.backend == "jax" and self._design is None
                else None
            ),
            prepare_parameters=self._density if self._distributed else None,
        )
        if self._distributed:
            state = sharding.place_tree(self.program, result.optimizer_state)
            return replace(result, optimizer_state=state)
        return result

    def material_simulation(self, density, *, beta=1.0):
        """Create an ordinary simulation with the identical density material map."""
        params, strength = self._density(density), self._beta(beta)
        if self._design is None:
            eps = self._permittivity(params, strength)
            materials = topology_material_grid(self.program, eps, self._mask)
        else:
            rho = self._physical_density(params, strength)
            materials = self._design.material_grid_at(rho)
        return self.simulation.updated_copy(material_grid=materials)

    to_simulation = material_simulation
    to_simulation_data = simulation_data

    def export_design(
        self, result, *, threshold=0.5, mode="contour", sample_spacing=None
    ):
        """Return fixed geometry plus thresholded topology polygons, for re-solving.

        ``mode`` is "contour" or "pixel_exact". ``sample_spacing`` optionally
        refines bilinear contour sampling in metres. Outside fixed structures
        supply contour context; the region itself is clipped to exact cell edges.

        The base design must contain only fixed structures in the design region's
        background. A low-index region polygon overwrites any initial geometry in
        that region before adding solid topology contours.

        With design materials the region polygon uses the first material. Each
        later material ``k`` adds the contour where the nested fraction ``Q_k``
        of material ``k`` or later exceeds ``threshold``, in order, so binarized
        multi-material designs export exactly.
        """
        if self.program.config.is_3d:
            raise ValueError(
                "3D polygon export is not supported by TopologyProblem; use the extruded design-region export workflow."
            )
        if not 0 < threshold < 1:
            raise ValueError("threshold must lie strictly between zero and one.")
        from .anisotropic_design import solid_fractions

        physical = self.physical_density(result)
        spec = self.topology
        origin = self.program.grid.material_grid.origin
        dx = float(self.simulation.resolution)
        kwargs = {"dx": dx, "x0": origin[0], "y0": origin[1]}
        design = spec.design
        materials = spec.materials or (Material(spec.eps_min), Material(spec.eps_max))
        fractions = solid_fractions(physical, len(materials))
        polygons = density_to_polygons(
            spec.region_mask.astype(float),
            material=materials[0],
            mode="pixel_exact",
            **kwargs,
        )
        for fraction, material in zip(fractions, materials[1:], strict=True):
            values = np.where(spec.region_mask, fraction, spec.fixed_structure_mask)
            polygons.extend(
                density_to_polygons(
                    values,
                    level=threshold,
                    material=material,
                    mode=mode,
                    sample_spacing=sample_spacing,
                    region_mask=spec.region_mask,
                    fixed_solid=spec.fixed_solid,
                    fixed_void=spec.fixed_void,
                    **kwargs,
                )
            )
        return design.updated_copy(structures=(*design.structures, *polygons))
