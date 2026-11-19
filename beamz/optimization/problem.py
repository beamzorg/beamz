"""A complete fixed-grid topology optimization workflow."""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from beamz._region_array import any_nonzero
from beamz.const import LIGHT_SPEED
from beamz.design.discretization import _allclose_bounded
from beamz.design.materials import Material
from beamz.devices.monitors import FieldMonitor, FieldRecorder, FluxMonitor, ModeMonitor
from beamz.devices.sources import (
    CustomSource,
    GaussianBeamSource,
    GaussianSource,
    ModeSource,
)
from beamz.simulation import sharding
from beamz.simulation.differentiable import (
    TOPOLOGY_NUMERICS_VERSION,
    _cell_centers_to_yee,
    _logical_array,
    join_periodic_yee_supports,
    topology_coefficients,
    topology_material_grid,
)
from beamz.simulation.differentiable import (
    topology_yee_permittivity as topology_yee_permittivity,
)
from beamz.simulation.differentiation import (
    _checkpoint_interval,
    _initial_state,
    build_differentiable_scan,
)
from beamz.simulation.distributed_differentiation import place_parameter
from beamz.simulation.execute import _run_results, build_scan
from beamz.simulation.execute import initial_program_state as initial_program_state

from ._validation import check_density, step_count
from .objectives import (
    FieldIntensity,
    FluxPower,
    ModePower,
    TimeIntegratedIntensity,
    WeightedObjective,
)
from .polygonize import density_to_polygons
from .result import TopologyResult, _checkpoint_fingerprint, load_result
from .topology import TopologySpec, _readonly_array
from .topology import TopologyState as TopologyState


class TopologyProblem:
    """Optimize a topology region against a scalar power or intensity objective.

    Scalar JAX designs support rectilinear grids with uniform spacing inside
    the design mask. Geometry, sources, port modes, boundaries, timestep, and
    run length stay fixed across iterations.

    Parameters
    ----------
    simulation : Simulation
        Base simulation containing the fixed geometry, source, and monitors.
    topology : TopologySpec
        Existing density transform, design mask, and optimizer configuration.
    objective : ModePower, SoftMinModePower, FluxPower, FieldIntensity, TimeIntegratedIntensity, or WeightedObjective
        Modal power, detector flux, field intensity, or a weighted combination.
        SoftMinModePower emphasizes the weakest selected frequencies.
        TimeIntegratedIntensity uses a field recorder and requires the time
        or autodiff gradient backend.
    checkpoint_interval : int or None, default=32
        Timestep chunk length for reverse-mode rematerialization. With ``None``,
        JAX retains ordinary history, CUDA balances checkpoint and replay storage,
        and Metal plans a direct or replay tape within its memory budget.
    backend : {"jax", "cuda", "metal"}, default="jax"
        Execution backend. CUDA and Metal support checkpointed autodiff on 3D grids.
    gradient_backend : {"autodiff", "frequency", "time"}, default="autodiff"
        ``autodiff`` differentiates the FDTD trajectory with checkpointing.
        ``frequency`` uses a spectral Maxwell adjoint with decayed fields and
        full-run rectangular monitors. ``time`` runs one explicit reverse sweep
        over the finite window, retaining design fields at the chosen stride.
    sampling_stride : int or "auto", default=1
        For the time backend, retain one fine-step electric increment every k steps
        or field per k steps and accumulate with rectangle weights (shortened for
        the final partial interval). One gives the full-sampling reference.
        Larger values approximate the gradient; bandwidth/endpoint effects must
        be validated. FDTD still advances every timestep. Monitors use their
        configured sampling intervals independently of the adjoint stride.
        "auto" resolves floor(1/(2*f_max*safety*dt)), clamped to [1, num_steps].
    sampling_max_frequency : float or None
        Declared upper bound in Hz covering forward and adjoint responses;
        required for automatic stride calculation. Not inferred from the source.
    sampling_safety_factor : float, default=1.1
        Multiplier >= 1 on the declared bound. Does not certify a gradient error.
    overlap_form : {"increment", "field"}, default="increment"
        Sample -lambda*dE/eps, or forward E times adjacent dual differences/eps.
        Both are exact at stride one; sampled quadratures may differ.
    sharding : dict or None, default=None
        Existing simulation sharding configuration, for example
        {"axis": "z", "num_devices": 3, "backend": "gpu"}. Supported by 3D
        JAX gradients. Spatial parameters follow the field partition. Time
        histories and frequency accumulators partition over design points.
    history_storage : {"device", "host"}, default="device"
        Time backend only: keep design-field history on the compute devices, or
        stream lossless FP32 chunks to CPU RAM and reload them during reverse
        propagation. Host mode uses eager orchestration around compiled chunks;
        fields, coefficients and monitor traces remain on the compute devices.
    history_chunk_size : int or None, default=None
        Sampled frames per GPU staging chunk in host mode (default 32).
        Smaller chunks reduce history memory at the cost of more transfers and
        dispatches. This is independent of sampling_stride and does not alter
        its quadrature. Omit for device history.
    material_sampling : {"linear", "nearest"}, default="linear"
        Linear sampling preserves fixed raster interfaces. Nearest sampling
        reproduces the low-level 2D cell sampler and requires a homogeneous
        background design with no fixed structures.
    adjoint_decay_tolerance : float, default=1e-4
        Maximum terminal/peak field norm for the spectral backend. This check is
        necessary, but run-duration convergence must still be verified.
    """

    def __init__(
        self,
        simulation,
        topology: TopologySpec,
        objective: ModePower
        | FieldIntensity
        | FluxPower
        | TimeIntegratedIntensity
        | WeightedObjective
        | None = None,
        *,
        checkpoint_interval: int | None = 32,
        backend="jax",
        gradient_backend="autodiff",
        adjoint_decay_tolerance=1e-4,
        adjoint_source_grouping="frequency",
        output_monitor_names=None,
        material_sampling="linear",
        sampling_stride=1,
        sampling_max_frequency=None,
        sampling_safety_factor=1.1,
        overlap_form="increment",
        sharding=None,
        history_storage="device",
        history_chunk_size=None,
    ):
        backend_aliases = {"adjoint": "frequency"}
        if gradient_backend in backend_aliases:
            replacement = backend_aliases[gradient_backend]
            warnings.warn(
                f"gradient_backend={gradient_backend!r} is deprecated; use {replacement!r}.",
                DeprecationWarning,
                stacklevel=2,
            )
            gradient_backend = replacement
        if gradient_backend not in ("autodiff", "frequency", "time"):
            raise ValueError("gradient_backend must be autodiff, frequency, or time.")
        if backend not in ("jax", "cuda", "metal"):
            raise ValueError("backend must be 'jax', 'cuda' or 'metal'.")
        if gradient_backend == "time" and backend != "jax":
            raise ValueError("Time gradients require backend='jax'.")
        if backend == "cuda" and gradient_backend == "frequency":
            raise ValueError(
                "The spectral Maxwell adjoint requires backend='jax' or 'metal'."
            )
        self._configure_history(gradient_backend, history_storage, history_chunk_size)
        self._configure_sampling(
            gradient_backend,
            sampling_stride,
            sampling_max_frequency,
            sampling_safety_factor,
            overlap_form,
        )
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
        self.adjoint_decay_tolerance = float(adjoint_decay_tolerance)
        if material_sampling not in ("linear", "nearest"):
            raise ValueError("material_sampling must be linear or nearest.")
        self.material_sampling = material_sampling
        self.simulation = simulation
        self.topology = topology
        self.objective = objective
        if objective is not None and not isinstance(
            objective,
            (
                ModePower,
                FieldIntensity,
                FluxPower,
                TimeIntegratedIntensity,
                WeightedObjective,
            ),
        ):
            raise TypeError(
                "TopologyProblem supports power/intensity and weighted objectives."
            )
        if objective is None and not output_monitor_names:
            raise ValueError("Supply an objective or output_monitor_names.")
        self.has_time_objective = objective is not None and any(
            isinstance(t, TimeIntegratedIntensity) for t in objective.terms
        )
        if self.has_time_objective and gradient_backend == "frequency":
            raise ValueError(
                "Time-integrated objectives require autodiff or time, not the frequency backend."
            )
        self.frequency_requests = (
            tuple(
                (term.monitor, term.frequencies)
                for term in objective.terms
                if not isinstance(term, TimeIntegratedIntensity)
            )
            if objective is not None
            else tuple((name, None) for name in output_monitor_names or ())
        )
        terms = () if objective is None else objective.terms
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
            if backend != "jax"
            else checkpoint_interval
        )
        self._distributed = program.sharding.layout.enabled
        self.nyquist_stride = None
        if self.sampling_max_frequency is not None:
            rate = (
                2
                * self.sampling_max_frequency
                * self.sampling_safety_factor
                * program.config.dt
            )
            steps = program.config.num_steps
            self.nyquist_stride = (
                steps if rate <= 1 / steps else max(1, int(np.floor(1 / rate)))
            )
            if self.requested_sampling_stride == "auto":
                self.sampling_stride = self.nyquist_stride
        self._validate()
        self._transform_options = topology._transform_options
        self.execution_plan = None
        scan = self._prepare_scan(
            float(simulation.time[0]), checkpoint_interval is None
        )
        self._mask = cast(jax.Array, self._transform_options["mask"])
        self._binding_results = empty_results = _run_results(
            simulation,
            program,
            self._initial,
            steps=0,
            runtime_s=None,
            completed_steps=None,
            store_full_materials=False,
        )
        cache = {}
        reduce_objective = (
            objective.bind(empty_results, program, cache)
            if objective is not None
            else lambda _: jnp.asarray(0.0)
        )
        spectra = [
            term.bind_spectrum(empty_results, program, cache)
            for term in terms
            if not isinstance(term, TimeIntegratedIntensity)
        ]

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
        if gradient_backend in ("frequency", "time"):
            from beamz.simulation.spectral_adjoint import (
                AdjointDecayError,
                SpectralAdjoint,
            )
            from beamz.simulation.time_adjoint import TimeDomainAdjoint

            adjoint_type = (
                TimeDomainAdjoint if gradient_backend == "time" else SpectralAdjoint
            )
            self._spectral_adjoint = adjoint_type(
                self, reduce_objective, decay_tolerance=self.adjoint_decay_tolerance
            )
            self._value_and_grad = self._spectral_adjoint.value_and_grad
            if gradient_backend == "frequency" and self.program.boundary.periodic_axes:
                frequency = self._spectral_adjoint
                fallback = None

                def periodic_value_and_grad(density, beta):
                    nonlocal fallback
                    try:
                        result = frequency.value_and_grad(density, beta)
                    except AdjointDecayError as error:
                        failed_diagnostics = dict(frequency.last_diagnostics or {})
                        if fallback is None:
                            fallback = TimeDomainAdjoint(
                                self,
                                reduce_objective,
                                decay_tolerance=self.adjoint_decay_tolerance,
                            )
                        result = fallback.value_and_grad(density, beta)
                        frequency.last_diagnostics = {
                            **(fallback.last_diagnostics or {}),
                            "gradient_backend_used": "time",
                            "fallback_reason": str(error),
                            "frequency_attempt": failed_diagnostics,
                        }
                    else:
                        assert frequency.last_diagnostics is not None
                        frequency.last_diagnostics["gradient_backend_used"] = (
                            "frequency"
                        )
                    return result

                self._value_and_grad = periodic_value_and_grad
        else:
            self._value_and_grad = jax.jit(jax.value_and_grad(evaluate))
        self.fingerprint = self._fingerprint()

    def _configure_history(self, gradient_backend, history_storage, history_chunk_size):
        if history_storage not in ("device", "host"):
            raise ValueError("history_storage must be device or host.")
        if history_storage == "host" and gradient_backend != "time":
            raise ValueError("Host history requires gradient_backend='time'.")
        if history_chunk_size is not None and (
            isinstance(history_chunk_size, (bool, np.bool_))
            or not isinstance(history_chunk_size, (int, np.integer))
            or history_chunk_size < 1
        ):
            raise ValueError(
                "history_chunk_size must be a positive integer of sampled frames."
            )
        if history_storage == "device" and history_chunk_size is not None:
            raise ValueError("history_chunk_size requires history_storage='host'.")
        self.history_storage = history_storage
        self.history_chunk_size = (
            (32 if history_chunk_size is None else int(history_chunk_size))
            if history_storage == "host"
            else None
        )

    def _configure_sampling(
        self,
        gradient_backend,
        sampling_stride,
        sampling_max_frequency,
        sampling_safety_factor,
        overlap_form,
    ):
        automatic = isinstance(sampling_stride, str) and sampling_stride == "auto"
        if not automatic and (
            isinstance(sampling_stride, (bool, np.bool_))
            or not isinstance(sampling_stride, (int, np.integer))
            or sampling_stride < 1
        ):
            raise ValueError("sampling_stride must be a positive integer or auto.")
        if sampling_max_frequency is not None and (
            isinstance(sampling_max_frequency, (bool, np.bool_))
            or not isinstance(
                sampling_max_frequency, (int, float, np.integer, np.floating)
            )
            or not np.isfinite(sampling_max_frequency)
            or sampling_max_frequency <= 0
        ):
            raise ValueError(
                "sampling_max_frequency must be finite and positive in Hz."
            )
        if automatic and sampling_max_frequency is None:
            raise ValueError(
                "Automatic sampling requires sampling_max_frequency in Hz."
            )
        if (
            not isinstance(
                sampling_safety_factor, (int, float, np.integer, np.floating)
            )
            or isinstance(sampling_safety_factor, (bool, np.bool_))
            or not np.isfinite(sampling_safety_factor)
            or sampling_safety_factor < 1
        ):
            raise ValueError("sampling_safety_factor must be finite and at least one.")
        if overlap_form not in ("increment", "field"):
            raise ValueError("overlap_form must be increment or field.")
        if gradient_backend != "time" and (
            automatic
            or sampling_stride != 1
            or sampling_max_frequency is not None
            or sampling_safety_factor != 1.1
            or overlap_form != "increment"
        ):
            raise ValueError("Temporal sampling requires gradient_backend='time'.")
        self.requested_sampling_stride = "auto" if automatic else int(sampling_stride)
        self.sampling_stride = 1 if automatic else int(sampling_stride)
        self.sampling_max_frequency = (
            None if sampling_max_frequency is None else float(sampling_max_frequency)
        )
        self.sampling_safety_factor = float(sampling_safety_factor)
        self.overlap_form = overlap_form

    def _prepare_scan(self, t0, automatic):
        program, options = self.program, self._transform_options
        if self.backend == "metal":
            from beamz.simulation.metal.adjoint import build_metal_scan

            scan, self.execution_plan = build_metal_scan(
                program,
                self.checkpoint_interval,
                self.topology.region_mask,
                automatic=automatic,
                spectral=self.gradient_backend == "frequency",
            )
        else:
            needs_ad = (
                self._distributed and self.gradient_backend == "autodiff"
            ) or self.backend == "cuda"
            build = build_differentiable_scan if needs_ad else build_scan
            scan = build(program, checkpoint_interval=self.checkpoint_interval)
        self._initial = _initial_state(program, t0)
        if self._distributed:
            # Place the immutable masks once. Sharded runs never stage the whole
            # design on the default accelerator before distributing it.
            self._base_eps = place_parameter(program, program.grid.permittivity)
            for name in ("mask", "fixed_structure_mask", "fixed_solid", "fixed_void"):
                if options[name] is not None:
                    options[name] = place_parameter(program, options[name])
        else:
            options["mask"] = jnp.asarray(options["mask"])
            self._base_eps = jnp.asarray(program.grid.material_grid.permittivity)
        return scan

    def _coefficients(self, density, beta):
        eps = self._permittivity(density, beta)
        return topology_coefficients(
            self.program, eps, self._mask, sampling=self.material_sampling
        )

    def _fingerprint(self, *, legacy_defaults=False):
        return _checkpoint_fingerprint(
            (
                TOPOLOGY_NUMERICS_VERSION,
                self.simulation,
                self.topology,
                self.objective or self.frequency_requests,
                "adjoint"
                if self.gradient_backend == "frequency"
                else self.gradient_backend,
                *(
                    (
                        self.material_sampling,
                        self.sampling_stride,
                        self.requested_sampling_stride,
                        self.sampling_max_frequency,
                        self.sampling_safety_factor,
                        self.overlap_form,
                    )
                    if self.gradient_backend == "time"
                    or self.material_sampling != "linear"
                    or self.program.boundary.periodic_axes
                    else ()
                ),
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
        values = self._density(density)
        beta = jnp.asarray(beta, dtype=jnp.float32)
        if self._spectral_adjoint is None:
            state = self._simulate(values, beta)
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
            state = self._spectral_adjoint._monitor_state(
                self._spectral_adjoint._monitor_run(values, beta)
            )
        return self._modal_data_bindings[names](state)

    def _validate_sharding(self):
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
        uniform = grid.geometry.metric_kind_for(axes) == "isotropic_uniform"
        if not uniform and (
            (self._distributed and self.gradient_backend == "autodiff")
            or self.backend != "jax"
            or self._design is not None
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
            not isinstance(m, Material) or np.ndim(m.permittivity) for m in materials
        ):
            raise ValueError("TopologyProblem requires scalar Material permittivity.")
        if mask.shape != media.shape or not np.any(mask):
            raise ValueError(
                "Topology mask must be nonempty and match the simulation material grid."
            )
        if spec.resolution is None:
            raise ValueError("TopologySpec must declare its design resolution.")
        if uniform:
            if not np.isclose(spec.resolution, sim.resolution, rtol=1e-10, atol=0):
                raise ValueError("Topology and simulation resolution must agree.")
        else:
            for i, axis in enumerate(axes):
                selected = np.any(
                    mask,
                    axis=tuple(d for d in range(mask.ndim) if d != mask.ndim - 1 - i),
                )
                if not np.allclose(
                    grid.geometry.cell_widths(axis)[selected],
                    spec.resolution,
                    rtol=1e-10,
                    atol=0,
                ):
                    raise ValueError(
                        "Every cell intersecting the topology region must use the declared topology resolution."
                    )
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
        self._validate_sources()
        self._validate_custom_sources()
        self._validate_monitors()
        # Every design material's smallest principal permittivity bounds dt.
        min_eps = min(
            spec.eps_min,
            float(np.min(grid.permittivity)),
            getattr(self._design, "min_permittivity", np.inf),
        )
        cfl = np.sqrt(min_eps) / (
            LIGHT_SPEED
            * np.sqrt(
                sum(1.0 / np.min(grid.geometry.cell_widths(axis)) ** 2 for axis in axes)
            )
        )
        if config.dt > cfl * (1 + 1e-6):
            raise ValueError(
                "Simulation timestep violates the CFL bound for the topology material range."
            )
        self._validate_clearance()

    def _validate_sources(self):
        sim, program = self.simulation, self.program
        if self.material_sampling == "nearest" and (
            program.config.is_3d or sim.design.structures
        ):
            raise ValueError(
                "Nearest topology sampling requires a 2D homogeneous background design."
            )
        fixed_sources = bool(sim.sources) and all(
            isinstance(s, (GaussianSource, CustomSource)) for s in sim.sources
        )
        if fixed_sources and (
            (
                program.config.is_3d
                and any(isinstance(s, GaussianSource) for s in sim.sources)
            )
            or self.objective is None
            or any(
                isinstance(t, ModePower)
                for t in (() if self.objective is None else self.objective.terms)
            )
        ):
            raise ValueError(
                "Fixed current sources require flux or field-intensity objectives; GaussianSource collections remain 2D only."
            )
        if not fixed_sources and (
            len(sim.sources) != 1
            or not isinstance(sim.sources[0], (ModeSource, GaussianBeamSource))
        ):
            raise ValueError(
                "TopologyProblem requires exactly one fixed ModeSource or GaussianBeamSource."
            )

    def _validate_custom_sources(self):
        from scipy.ndimage import binary_dilation

        sources = self.simulation.sources
        custom = {i for i, s in enumerate(sources) if isinstance(s, CustomSource)}
        if not custom:
            return
        # All custom currents are fixed, real, electric post-update injections.
        for i in custom:
            source = sources[i]
            if (
                source.timing != "e"
                or source.component not in ("Ex", "Ey", "Ez")
                or np.iscomplexobj(source.waveform)
                or not np.isfinite(np.asarray(source.waveform)).all()
                or not np.isfinite(np.asarray(source.coeff)).all()
            ):
                raise ValueError(
                    "Topology custom sources must be fixed real electric e-phase injections."
                )
        protected = binary_dilation(self.topology.region_mask, iterations=2)
        for source in self.program.sources:
            if source.source_index in custom:
                affected = np.asarray(
                    _cell_centers_to_yee(
                        protected.astype(np.float32),
                        source.component,
                        self.program.config.polarization_2d,
                        grid=self.program.grid.geometry,
                    )
                )
                if np.any(affected[source.index] * np.asarray(source.coeff)):
                    raise ValueError(
                        "Keep CustomSource injection supports outside the design region."
                    )

    def _validate_gaussian_clearance(self, device, coordinates):
        # Gaussian injection is truncated at four widths. Keep all affected
        # Yee supports (plus a sampling margin) outside trainable cells.
        spacing = self.topology.resolution
        assert spacing is not None
        near = np.ones(coordinates[0].shape, dtype=bool)
        for a, axis in enumerate("xyz"[: len(coordinates)]):
            indices = coordinates[a]
            positions = self.program.grid.geometry.centers(axis)[indices]
            near &= (
                np.abs(positions - device.position[a]) <= 4 * device.width + 2 * spacing
            )
        if np.any(near):
            raise ValueError(
                "Keep GaussianSource injection supports outside the design region."
            )

    def _validate_monitors(self):
        sim, program = self.simulation, self.program
        if not all(
            isinstance(monitor, (ModeMonitor, FieldMonitor, FluxMonitor))
            or (
                self.has_time_objective
                and isinstance(monitor, FieldRecorder)
                and monitor.region == "slice"
                and monitor.interval == 1
            )
            for monitor in sim.monitors
        ):
            raise ValueError(
                "TopologyProblem requires spectral monitors or interval-one slice recorders for time objectives."
            )
        if not program.config.is_3d and any(
            np.argmin(m.size) == 2 for m in sim.monitors
        ):
            raise ValueError("2D optimization monitors must be lines normal to x or y.")
        monitor_names = {monitor.name for monitor in sim.monitors}
        for term in () if self.objective is None else self.objective.terms:
            if isinstance(term, FluxPower) and sim.normalize_source is not None:
                raise ValueError(
                    "FluxPower requires normalize_source=None; use raw incident reference flux."
                )
            if term.monitor not in monitor_names:
                raise ValueError("Objective monitor is not present in the simulation.")
            if (
                term.reference_monitor is not None
                and term.reference_monitor not in monitor_names
            ):
                raise ValueError("Reference monitor is not present in the simulation.")

    def _validate_tensor_media(self, mask: np.ndarray) -> None:
        """Allow tensor permeability and tensor-pole media only outside the design.

        Their corrections use static compile-time constitutive coefficients, so
        the design density must not reach their supports. The default
        differentiable scan differentiates through them; the spectral adjoint
        replays bare Yee kernels and cannot.
        """
        design, program = self._design, self.program
        adjoint = self.gradient_backend != "autodiff"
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
                f"The {self.gradient_backend} adjoint does not support tensor "
                "permeability or tensor-pole media. Use the default differentiable scan."
            )
        mask = np.asarray(mask, dtype=bool)
        # The design media's own regions are rebuilt from the density each run.
        fixed = (
            plan.electric_regions
            if design is None
            else (
                region
                for region, owner in design._electric_regions(program)
                if owner is None
            )
        )
        for region in (*fixed, *plan.magnetic_regions, plan.magnetic):
            if region is not None and np.any(mask[region.box.cell_slices]):
                raise ValueError(
                    "TopologyProblem design regions must not overlap tensor permeability "
                    "or tensor-pole media (including their two-cell coupling halo)."
                )

    def _validate_clearance(self) -> None:
        sim = self.simulation
        # A fixed source or modal basis is valid only if its entire transverse
        # material slice is outside the design, with a two-cell sampling margin.
        mask = self.topology.region_mask
        if any(
            np.take(mask, [0, -1], axis=i).any()
            for i in range(mask.ndim)
            if i not in self.program.boundary.periodic_axes
        ):
            raise ValueError("The design region must stay inside the domain boundary.")
        pml = self.program.grid.pml_data
        planes = [m for m in sim.monitors if isinstance(m, ModeMonitor)]
        for device in (*sim.sources, *planes):
            if isinstance(device, CustomSource):
                continue
            if isinstance(device, GaussianSource):
                self._validate_gaussian_clearance(device, np.nonzero(mask)[::-1])
                continue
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
            edges = self.program.grid.geometry.axis_edges("xyz"[axis])
            position = float(
                np.interp(device.center[axis], edges, np.arange(len(edges)))
            )
            sigma = None if pml is None else pml.get("sigma_" + "xyz"[axis])
            if sigma is not None:
                profile = np.moveaxis(np.asarray(sigma), -1 - axis, 0)
                index = round(position)
                if 0 <= index < len(profile) and np.max(profile[index]) > 0:
                    raise ValueError(
                        "Keep source and mode-monitor planes outside the absorber along their normal axis."
                    )
            # Inspect only the slab in range of this plane. Extracting a dense
            # coordinate list scales with the occupied volume of the design.
            cells = np.moveaxis(mask, -1 - axis, 0)
            nearby = np.flatnonzero(
                np.abs(np.arange(len(cells)) - position) <= clearance
            )
            if nearby.size and cells[nearby[0] : nearby[-1] + 1].any():
                label = "two" if clearance == 2 else str(clearance)
                raise ValueError(
                    f"Keep the design at least {label} cells away from source and mode-monitor planes."
                )
        if pml is not None:
            if "mask" in pml:
                absorber = np.asarray(pml["mask"])
            else:
                x, y, z = (np.asarray(pml["sigma_" + a]) > 0 for a in "xyz")
                absorber = x | y | z
            if absorber.shape != mask.shape:
                raise ValueError("Unsupported absorber mask for topology optimization.")
            if np.any(absorber & mask):
                raise ValueError("The design region must not overlap the absorber.")

    def _electric_design_support(self, name):
        """Return logical Yee sites affected by design changes, including both seam faces."""
        component = name.capitalize()
        support = _cell_centers_to_yee(
            self.topology.region_mask.astype(np.float32),
            component,
            self.program.config.polarization_2d,
            grid=self.program.grid.geometry,
        )
        support = np.asarray(
            join_periodic_yee_supports(self.program, support, component)
        )
        return support.shape, np.flatnonzero(support)

    def _parameters(self, density, beta):
        return self._density(density), self._beta(beta)

    def _physical_density(self, density, beta):
        selected = jnp.where(self._mask, density, 0.0)
        return self.topology._transform(selected, beta, options=self._transform_options)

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
        value, gradient = self._value_and_grad(*self._parameters(density, beta))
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
        if self.has_time_objective:
            raise ValueError(
                "Time-integrated objectives have no frequency spectrum; inspect the recorder trace."
            )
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
        horizon = num_steps if steps is None else steps
        num_steps = step_count(horizon, "num_steps", minimum=1)
        limit = (
            num_steps if stop_after is None else step_count(stop_after, "stop_after")
        )
        if limit > num_steps:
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
            if result.total_steps != num_steps or limit < result.completed_steps:
                raise ValueError(
                    "Resume must preserve the total beta schedule and completed steps."
                )
        else:
            density = self._density(spec.initial_state(initial_density).density)
            beta = spec.beta(0, num_steps)
            result = TopologyResult(
                self,
                (_readonly_array(self._logical(density), float),),
                optimizer.init(density),
                initial_objective=self.value(density, beta=beta),
                fingerprint=self.fingerprint,
                total_steps=num_steps,
                _initial_beta=beta,
            )

        def update(params, state, gradient):
            if not self._distributed:
                return spec._update_parameters(optimizer, params, state, gradient)
            gradient = place_parameter(self.program, np.asarray(gradient, np.float32))
            params = self._density(params)
            updated, state, change = distributed_update(params, state, gradient)
            return self._logical(updated), state, change

        @jax.jit
        def distributed_update(params, state, gradient):
            masked = jnp.where(self._mask, gradient, 0)
            return _bounded_update(optimizer, params, state, masked)

        return _optimize(
            result,
            limit,
            evaluate=self.value_and_grad,
            optimizer=optimizer,
            settings=lambda i: dict(beta=spec.beta(i, num_steps)),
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
            materials = topology_material_grid(
                self.program, eps, self._mask, sampling=self.material_sampling
            )
        else:
            rho = self._physical_density(params, strength)
            materials = self._design.material_grid_at(np.asarray(rho))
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
