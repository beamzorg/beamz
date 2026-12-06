"""A complete fixed-grid topology optimization workflow."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz.const import LIGHT_SPEED
from beamz.design.materials import Material
from beamz.devices.monitors import FieldMonitor, ModeMonitor
from beamz.devices.sources import GaussianBeamSource, ModeSource
from beamz.simulation.differentiable import (
    TOPOLOGY_NUMERICS_VERSION,
    topology_coefficients,
    topology_material_grid,
)
from beamz.simulation.differentiation import (
    _checkpoint_interval,
    build_differentiable_scan,
)
from beamz.simulation.execute import (
    _compiled_source_launch_powers,
    _decode_monitor_results,
    build_scan,
    initial_program_state,
)
from beamz.simulation.results import SimulationResults

from ._validation import check_density, step_count
from .objectives import ModePower, WeightedObjective
from .polygonize import density_to_polygons
from .result import TopologyResult, _checkpoint_fingerprint, load_result
from .topology import TopologySpec, TopologyState, _readonly_array, transform_density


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
        if (
            isinstance(adjoint_decay_tolerance, bool)
            or not isinstance(adjoint_decay_tolerance, (int, float))
            or not np.isfinite(adjoint_decay_tolerance)
            or not 0 < adjoint_decay_tolerance < 1
        ):
            raise ValueError(
                "adjoint_decay_tolerance must be finite and between zero and one."
            )
        if adjoint_source_grouping not in ("frequency", "auto"):
            raise ValueError("adjoint_source_grouping must be frequency or auto.")
        self.adjoint_source_grouping = adjoint_source_grouping
        self.gradient_backend = gradient_backend
        self.backend = backend
        self.adjoint_decay_tolerance = float(adjoint_decay_tolerance)
        self.simulation = simulation
        self.topology = topology
        self.objective = objective
        if objective is not None and not isinstance(
            objective, (ModePower, WeightedObjective)
        ):
            raise TypeError(
                "TopologyProblem supports ModePower and weighted modal objectives."
            )
        if objective is None and not output_monitor_names:
            raise ValueError("Supply an objective or output_monitor_names.")
        self.frequency_requests = (
            tuple((term.monitor, term.frequencies) for term in objective.terms)
            if objective is not None
            else tuple((name, None) for name in output_monitor_names or ())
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
        self.program = compile_simulation.compile(backend=backend, sharding=sharding)
        self.checkpoint_interval = (
            _checkpoint_interval(checkpoint_interval, self.program)
            if backend == "cuda"
            else checkpoint_interval
        )
        if self.program.sharding.layout.enabled:
            if gradient_backend != "autodiff":
                raise ValueError(
                    "Sharded topology requires gradient_backend='autodiff'."
                )
            if self.backend != "jax":
                raise ValueError("Sharded topology requires backend='jax'.")
            if self._design is not None:
                raise ValueError(
                    "Sharded topology requires scalar two-material design."
                )
        self._validate()
        array = np.asarray if self.program.sharding.layout.enabled else jnp.asarray
        self._mask = array(topology.region_mask)
        self._base_eps = array(self.program.grid.material_grid.permittivity)
        self._distributed_solver = None
        if self.program.sharding.layout.enabled:
            from beamz.simulation.differentiation import DifferentiableSimulation
            from beamz.simulation.distributed_differentiation import place_parameter

            self._distributed_solver = DifferentiableSimulation(
                self.program,
                t0=float(simulation.time[0]),
                checkpoint_interval=checkpoint_interval,
            )
            self._mask = place_parameter(self.program, topology.region_mask)
            self._base_eps = place_parameter(
                self.program, np.asarray(self.program.grid.permittivity)
            )
            self._distributed_transform_options = self.topology._transform_options
            for name in ("mask", "fixed_structure_mask", "fixed_solid", "fixed_void"):
                value = self._distributed_transform_options[name]
                if value is not None:
                    self._distributed_transform_options[name] = place_parameter(
                        self.program, np.asarray(value)
                    )
            self._initial = self._distributed_solver.initial_state
        else:
            self._initial = initial_program_state(
                self.program, t=float(simulation.time[0]), current_step=0
            )
        empty_results = SimulationResults.from_run(
            simulation,
            runtime_fields=self.program.grid,
            monitor_results=_decode_monitor_results(
                simulation, self.program, self._initial
            ),
            source_launch_powers=_compiled_source_launch_powers(
                self.program, len(simulation.sources)
            ),
        )
        cache = {}
        reduce_objective = (
            objective.bind(empty_results, self.program, cache)
            if objective is not None
            else lambda _: jnp.asarray(0.0)
        )
        spectra = [
            term.bind_spectrum(empty_results, self.program, cache)
            for term in (() if objective is None else objective.terms)
        ]
        if self._distributed_solver is not None:
            scan = self._distributed_solver.run_coefficients
        else:
            build = build_differentiable_scan if backend == "cuda" else build_scan
            scan = build(self.program, checkpoint_interval=self.checkpoint_interval)

        def simulate(density, beta):
            if self._design is not None:
                rho = self._physical_density(density, beta)
                supports = self._design.supports(rho)
                coefficients = self._design.coefficients(self.program, supports)
                plan = self._design.plan(self.program, rho, supports)
                return scan(self._initial, coefficients, None, None, plan)
            eps = self._permittivity(density, beta)
            coefficients = topology_coefficients(self.program, eps, self._mask)
            if self._distributed_solver is not None:
                coefficients = self._distributed_solver.coefficients(
                    tuple(getattr(coefficients, f"e_permittivity_{a}") for a in "xyz")
                )
            return scan(self._initial, coefficients)

        def evaluate(density, beta):
            return reduce_objective(simulate(density, beta))

        def evaluate_spectra(density, beta):
            state = simulate(density, beta)
            return tuple(spectrum(state) for spectrum in spectra)

        self._evaluate = jax.jit(evaluate)
        self._value_and_grad = jax.jit(jax.value_and_grad(evaluate))
        self._spectra = jax.jit(evaluate_spectra)
        self._simulate = jax.jit(simulate)
        self._modal_data_bindings = {}
        self._binding_results = empty_results
        self._spectral_adjoint = None
        if gradient_backend == "adjoint":
            from beamz.simulation.spectral_adjoint import SpectralAdjoint

            self._spectral_adjoint = SpectralAdjoint(
                self, reduce_objective, decay_tolerance=self.adjoint_decay_tolerance
            )
            self._value_and_grad = self._spectral_adjoint.value_and_grad
        self.fingerprint = self._fingerprint()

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

        names = (
            tuple(monitor_names)
            if monitor_names is not None
            else tuple(
                m.name for m in self.simulation.monitors if isinstance(m, ModeMonitor)
            )
        )
        if not names or len(set(names)) != len(names):
            raise ValueError("monitor_names must be nonempty and unique.")
        if names not in self._modal_data_bindings:
            with jax.ensure_compile_time_eval():
                self._modal_data_bindings[names] = bind_modal_data(
                    self._binding_results, self.program, names
                )
        if self._distributed_solver is not None and not isinstance(density, Tracer):
            values = self._density(density)
        else:
            values = jnp.asarray(density, dtype=jnp.float32)
            if self._distributed_solver is not None:
                from beamz.simulation.distributed_differentiation import place_parameter

                values = place_parameter(self.program, values)
            elif values.shape != self.topology.density_shape:
                raise ValueError("Density must match the topology density shape.")
            elif not isinstance(values, Tracer):
                values = self._density(values)
        if self._spectral_adjoint is None:
            state = self._simulate(values, jnp.asarray(beta, dtype=jnp.float32))
        else:
            # The low-level problem plans frequencies from its objective. A
            # data-returning caller must not silently access unplanned outputs.
            available = self._spectral_adjoint.frequencies
            for name in names:
                mon = next(m for m in self.program.monitors if m.name == name)
                if not np.isin(np.asarray(mon.freq_hz), available).all():
                    raise ValueError(
                        "Requested monitor frequencies are not included in this adjoint problem's objective."
                    )
            re, im, weights = self._spectral_adjoint._monitor_run(
                values, jnp.asarray(beta, dtype=jnp.float32)
            )
            state = self._initial._replace(
                dft_vec_re=re, dft_vec_im=im, dft_weight_sum=weights
            )
        return self._modal_data_bindings[names](state)

    def _validate(self):
        sim, spec, program = self.simulation, self.topology, self.program
        grid = program.grid
        if not program.config.is_3d and sim.plane_2d != "xy":
            raise ValueError("TopologyProblem supports 2D xy or 3D simulations.")
        if (
            grid.geometry.metric_kind_for(
                tuple("xyz" if program.config.is_3d else "xy")
            )
            != "isotropic_uniform"
        ):
            raise ValueError("TopologyProblem requires a uniform grid.")
        if sim.design != spec.design:
            raise ValueError(
                "TopologySpec.design must match the base simulation design."
            )
        if sim.material_grid is not None:
            raise ValueError(
                "TopologyProblem currently requires design-rasterized materials."
            )
        materials = [
            sim.design.background,
            *(s.material for s in sim.design.structures),
        ]
        if any(
            not isinstance(m, Material) or np.ndim(m.permittivity) != 0
            for m in materials
        ):
            raise ValueError("TopologyProblem requires scalar Material permittivity.")
        if spec.region_mask.shape != grid.material_grid.shape or not np.any(
            spec.region_mask
        ):
            raise ValueError(
                "Topology mask must be nonempty and match the simulation material grid."
            )
        if spec.resolution is None or not np.isclose(
            spec.resolution, sim.resolution, rtol=1e-10, atol=0
        ):
            raise ValueError("Topology and simulation resolution must agree.")
        if (
            not np.isfinite([spec.eps_min, spec.eps_max]).all()
            or not 0 < spec.eps_min < spec.eps_max
        ):
            raise ValueError("Require finite 0 < eps_min < eps_max.")
        if not np.isfinite(spec.beta_schedule).all() or min(spec.beta_schedule) <= 0:
            raise ValueError(
                "The optimization beta schedule must be finite and positive."
            )
        if not np.isfinite(spec.learning_rate) or spec.learning_rate <= 0:
            raise ValueError(
                "The optimization learning rate must be finite and positive."
            )
        if program.config.is_3d and (
            spec.filter_radius != 0 or spec.projection_type == "ssp"
        ):
            raise ValueError(
                "3D low-level topology requires zero filter radius and no SSP; apply density transforms through TopologyDesignRegion."
            )
        if not np.isfinite(spec.filter_radius) or spec.filter_radius < 0:
            raise ValueError("filter_radius must be finite and nonnegative.")
        if not 0 < spec.projection_eta < 1:
            raise ValueError("projection_eta must lie strictly between zero and one.")
        if grid.material_grid.uses_full_permittivity and self._design is None:
            raise ValueError(
                "TopologyProblem requires scalar permittivity; use TopologySpec "
                "materials (or material_min/material_max) for anisotropic designs."
            )
        for axis in "xyz":
            if np.any(np.asarray(getattr(grid, f"sig_{axis}")) != 0):
                raise ValueError(
                    "TopologyProblem requires lossless materials; use CPML instead of sponge PML."
                )
            if not grid.material_grid.uses_magnetic_tensors and not np.allclose(
                getattr(grid, f"mu_h{axis}"), 1
            ):
                raise ValueError("TopologyProblem requires relative permeability one.")
        _require_design_clear_of_tensor_media(
            program, spec.region_mask, self.gradient_backend, self._design
        )
        if len(sim.sources) != 1 or not isinstance(
            sim.sources[0], (ModeSource, GaussianBeamSource)
        ):
            raise ValueError(
                "TopologyProblem requires exactly one fixed ModeSource or GaussianBeamSource."
            )
        if not all(
            isinstance(monitor, (ModeMonitor, FieldMonitor)) for monitor in sim.monitors
        ):
            raise ValueError(
                "TopologyProblem accepts frequency-domain ModeMonitor/FieldMonitor only."
            )
        if not program.config.is_3d and any(
            np.argmin(m.size) == 2 for m in sim.monitors
        ):
            raise ValueError("2D spectral monitors must be lines normal to x or y.")
        monitor_names = {monitor.name for monitor in sim.monitors}
        for term in () if self.objective is None else self.objective.terms:
            if term.monitor not in monitor_names:
                raise ValueError("Objective monitor is not present in the simulation.")
            if (
                term.reference_monitor is not None
                and term.reference_monitor not in monitor_names
            ):
                raise ValueError("Reference monitor is not present in the simulation.")
        # Every design material's smallest principal permittivity bounds dt.
        min_eps = min(
            spec.eps_min,
            float(np.min(grid.permittivity)),
            getattr(self._design, "min_permittivity", np.inf),
        )
        cfl = (
            sim.resolution
            * np.sqrt(min_eps / (3 if program.config.is_3d else 2))
            / LIGHT_SPEED
        )
        if program.config.dt > cfl * (1 + 1e-6):
            raise ValueError(
                "Simulation timestep violates the CFL bound for the topology material range."
            )
        # A fixed source or modal basis is valid only if its entire transverse
        # material slice is outside the design, with a two-cell sampling margin.
        coordinates = np.nonzero(spec.region_mask)[::-1]
        if any(
            np.any(np.take(spec.region_mask, [0, -1], axis=a))
            for a in range(spec.region_mask.ndim)
        ):
            raise ValueError("The design region must stay inside the domain boundary.")
        for device in (
            *sim.sources,
            *(m for m in sim.monitors if isinstance(m, ModeMonitor)),
        ):
            axis = (
                "xyz".index(device.direction[-1])
                if isinstance(device, GaussianBeamSource)
                else int(np.argmin(np.asarray(device.size)))
            )
            if axis >= len(coordinates):
                raise ValueError(
                    "Optimization mode planes must be normal to an active grid axis."
                )
            position = float(device.center[axis]) / sim.resolution
            if grid.pml_data is not None:
                sigma = grid.pml_data.get(f"sigma_{'xyz'[axis]}")
                if sigma is not None:
                    sigma = np.asarray(sigma)
                    normal_axis = sigma.ndim - 1 - axis
                    transverse = tuple(i for i in range(sigma.ndim) if i != normal_axis)
                    profile = np.max(sigma, axis=transverse)
                    plane_index = int(round(position))
                    if 0 <= plane_index < profile.size and profile[plane_index] > 0:
                        raise ValueError(
                            "Keep source and mode-monitor planes outside the absorber along their normal axis."
                        )
            indices = coordinates[axis]
            clearance = (
                max(2, device.max_shift + 1)
                if isinstance(device, GaussianBeamSource)
                else 2
            )
            if np.any(np.abs(indices - position) <= clearance):
                label = "two" if clearance == 2 else str(clearance)
                raise ValueError(
                    f"Keep the design at least {label} cells away from source and mode-monitor planes."
                )
        if grid.pml_data is not None:
            pml_mask = (
                np.asarray(grid.pml_data["mask"])
                if "mask" in grid.pml_data
                else (np.asarray(grid.pml_data["sigma_x"]) > 0)
                | (np.asarray(grid.pml_data["sigma_y"]) > 0)
                | (np.asarray(grid.pml_data["sigma_z"]) > 0)
            )
            if pml_mask.shape != spec.region_mask.shape:
                raise ValueError("Unsupported absorber mask for topology optimization.")
            if np.any(pml_mask & spec.region_mask):
                raise ValueError("The design region must not overlap the absorber.")

    def _physical_density(self, density, beta):
        selected = jnp.where(self._mask, density, 0.0)
        if self._distributed_solver is None:
            return self.topology._transform(selected, beta)
        return transform_density(
            selected, beta=beta, **self._distributed_transform_options
        )

    def _permittivity(self, density, beta):
        physical = self._physical_density(density, beta)
        spec = self.topology
        return jnp.where(
            self._mask,
            spec.eps_min + (spec.eps_max - spec.eps_min) * physical,
            self._base_eps,
        )

    def _density(self, density):
        density = np.asarray(density, dtype=np.float32)
        if self._distributed_solver is not None:
            check_density(
                density,
                density.shape
                if density.shape == self._mask.shape
                else self.topology.region_mask.shape,
            )
            return cast(
                jax.Array, self._distributed_solver.prepare_permittivity(density)
            )
        check_density(density, self.topology.density_shape)
        return jnp.asarray(density)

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
        value, gradient = float(value), np.asarray(gradient)
        if self._distributed_solver is not None:
            gradient = gradient[
                tuple(slice(0, n) for n in self.topology.region_mask.shape)
            ]
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError(
                "Nonfinite objective/gradient; check FDTD stability and source spectrum."
            )
        return value, gradient

    @property
    def gradient_diagnostics(self):
        """Return spectral decay/solve diagnostics from the last gradient call."""
        if (
            self._spectral_adjoint is None
            or self._spectral_adjoint.last_diagnostics is None
        ):
            return None
        return dict(self._spectral_adjoint.last_diagnostics)

    def spectra(self, density, *, beta=1.0):
        """Return unweighted per-frequency powers for each objective term.

        The tuple follows ``objective.terms``; each array follows that term's
        requested frequencies, or its monitor's order when no subset is supplied.
        Ratios include reference normalization. One forward solve produces every
        spectrum. Keeping these physical values separate from the weighted score
        makes transmission, reflection, and crosstalk individually inspectable.
        """
        values = tuple(
            np.asarray(v)
            for v in self._spectra(self._density(density), self._beta(beta))
        )
        if not all(np.isfinite(v).all() for v in values):
            raise FloatingPointError(
                "Nonfinite modal spectrum; check stability and incoming modal power."
            )
        return values

    def physical_density(self, result: TopologyResult):
        """Return final physical density at the recorded projection strength."""
        self._check_result(result)
        density = np.asarray(
            self._physical_density(
                self._density(result.final_params), self._beta(result.beta)
            )
        )
        if self._distributed_solver is not None:
            density = density[tuple(slice(0, n) for n in self.topology.density_shape)]
        return density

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
        from .optimizer import _optimize

        if steps is not None and num_steps is not None:
            raise ValueError("Supply steps or num_steps, not both.")
        num_steps = step_count(
            num_steps if steps is None else steps, "num_steps", minimum=1
        )
        limit = (
            num_steps if stop_after is None else step_count(stop_after, "stop_after")
        )
        if limit > num_steps:
            raise ValueError(
                "stop_after must be an integer between zero and num_steps."
            )
        if resume is not None:
            if initial_density is not None:
                raise ValueError("Use initial_density or resume, not both.")
            result = resume if isinstance(resume, TopologyResult) else self.load(resume)
            self._check_result(result)
            if result.total_steps != num_steps or limit < result.completed_steps:
                raise ValueError(
                    "Resume must preserve the total beta schedule and completed steps."
                )
        else:
            density = self._density(
                self.topology.initial_state(initial_density).density
            )
            beta = self.topology.beta(0, num_steps)
            result = TopologyResult(
                self,
                (
                    _readonly_array(
                        np.asarray(density)[
                            tuple(slice(0, n) for n in self.topology.density_shape)
                        ],
                        float,
                    ),
                ),
                self.topology._optimizer().init(density),
                initial_objective=self.value(density, beta=beta),
                fingerprint=self.fingerprint,
                total_steps=num_steps,
                _initial_beta=beta,
            )

        def evaluate(params, settings):
            value, gradient = self.value_and_grad(params, **settings)
            return (value, (value, 0.0)), gradient

        def update(params, state, gradient):
            if self._distributed_solver is not None:
                params = self._density(params)
                gradient = self._distributed_solver.prepare_permittivity(gradient)
                updated, state, change = distributed_update(params, state, gradient)
                return (
                    np.asarray(updated)[
                        tuple(slice(0, n) for n in self.topology.region_mask.shape)
                    ],
                    state,
                    float(change),
                )
            state, change = self.topology.apply_parameter_gradient(
                TopologyState(params, state), gradient
            )
            return state.density, state.optimizer_state, change

        @jax.jit
        def distributed_update(params, state, gradient):
            changes, state = self.topology._optimizer().update(
                -cast(jax.Array, jnp.where(self._mask, gradient, 0)), state, params
            )
            updated = jnp.clip(params + cast(jax.Array, changes), 0, 1)
            return updated, state, jnp.max(jnp.abs(updated - params))

        return _optimize(
            result,
            limit,
            evaluate=evaluate,
            optimizer=self.topology._optimizer(),
            settings=lambda i: dict(beta=self.topology.beta(i, num_steps)),
            update=update,
            evaluate_after=lambda params, settings: self.value(params, **settings),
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
            prepare_parameters=self._density
            if self._distributed_solver is not None
            else None,
        )
        if self._distributed_solver is not None:
            from beamz.simulation.sharding import place_tree

            result = replace(
                result, optimizer_state=place_tree(self.program, result.optimizer_state)
            )
        return result

    def material_simulation(self, density, *, beta=1.0):
        """Create an ordinary simulation with the identical density material map."""
        if self._design is not None:
            rho = self._physical_density(self._density(density), self._beta(beta))
            materials = self._design.material_grid_at(np.asarray(rho))
            return self.simulation.updated_copy(material_grid=materials)
        eps = self._permittivity(self._density(density), self._beta(beta))
        materials = topology_material_grid(self.program, eps, self._mask)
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
        physical = self.physical_density(result)
        spec = self.topology
        origin = self.program.grid.material_grid.origin
        dx = float(self.simulation.resolution)
        kwargs = {"dx": dx, "x0": origin[0], "y0": origin[1]}
        design = spec.design
        if spec.materials is None:
            background = Material(permittivity=spec.eps_min)
            layers = [(physical, Material(permittivity=spec.eps_max))]
        else:
            from .anisotropic_design import solid_fractions

            background = spec.materials[0]
            fractions = solid_fractions(physical, len(spec.materials))
            layers = list(zip(fractions, spec.materials[1:], strict=True))
        for polygon in density_to_polygons(
            spec.region_mask.astype(float),
            level=0.5,
            material=background,
            mode="pixel_exact",
            **kwargs,
        ):
            design += polygon
        for fraction, material in layers:
            for polygon in density_to_polygons(
                np.where(spec.region_mask, fraction, spec.fixed_structure_mask),
                level=threshold,
                material=material,
                mode=mode,
                sample_spacing=sample_spacing,
                region_mask=spec.region_mask,
                fixed_solid=spec.fixed_solid,
                fixed_void=spec.fixed_void,
                **kwargs,
            ):
                design += polygon
        return design


def _require_design_clear_of_tensor_media(
    program, mask, gradient_backend, design=None
) -> None:
    """Allow tensor permeability and tensor-pole media only outside the design.

    Their corrections use static compile-time constitutive coefficients, so
    the design density must not reach their supports. The default
    differentiable scan differentiates through them; the spectral adjoint
    replays bare Yee kernels and cannot.
    """
    if design is not None and gradient_backend == "adjoint":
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
    if gradient_backend == "adjoint":
        raise ValueError(
            "gradient_backend='adjoint' does not support tensor permeability or "
            "tensor-pole media; use the default differentiable scan."
        )
    mask = np.asarray(mask, dtype=bool)
    # The design media's own regions are rebuilt from the density each run.
    owners = (
        design._electric_region_owners(program)
        if design is not None
        else [None] * len(plan.electric_regions)
    )
    boxes = [
        region.box
        for region, owner in zip(plan.electric_regions, owners, strict=True)
        if owner is None or owner.indices is None
    ]
    boxes += [region.box for region in plan.magnetic_regions]
    if plan.magnetic is not None:
        boxes.append(plan.magnetic.box)
    for box in boxes:
        if np.any(mask[box.cell_slices]):
            raise ValueError(
                "TopologyProblem design regions must not overlap tensor permeability "
                "or tensor-pole media (including their two-cell coupling halo)."
            )
