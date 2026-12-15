"""Immutable public simulation specification, setup and execution methods."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np

from beamz import lattice
from beamz._cache_tokens import cache_token
from beamz._helpers import positive_float
from beamz.const import μm
from beamz.design.core import Design
from beamz.design.discretization import MaterialGrid, build_material_grid
from beamz.design.grid import RectilinearGrid
from beamz.design.grid_spec import GridSpec, _realize_uniform_grid
from beamz.devices.boundaries import (
    normalize_boundaries,
    validate_boundary_compatibility,
)
from beamz.devices.monitors.monitors import _Monitor

from .. import compile as compiler
from ..compile import _resolved_setup_device_context, compile_simulation
from ..compile.resources.preparation_trace import trace_preparation
from ..execute import clear_execution_cache, execute_simulation
from ..execute import compiled_xla_memory_analysis as analyze_compiled_xla_memory
from ..model import (
    AutoTermination,
    CompiledProgram,
    DomainSpec,
    RunSpec,
    SimulationRequest,
    SimulationState,
)
from ..results import RunProgress, SimulationResults, SimulationRun, _analysis_function
from . import configuration as config
from . import geometry

_MAX_MATERIAL_GRIDS = 4
_MATERIAL_GRID_CACHE = OrderedDict()


@dataclass(frozen=True, init=False, eq=False)
class Simulation:
    """Define an immutable FDTD simulation.

    Use :meth:`run` for detached results, :meth:`advance` for results and
    continuation state, or :meth:`step` for a single state update. All three
    compile lazily and reuse cached programs.

    Parameters
    ----------
    design : Design, optional
        Physical geometry and material distribution. Supply exactly one of
        ``design``, ``material_grid``, or ``scene``.
    material_grid : MaterialGrid, optional
        A compatible uniform or rectilinear solver grid, such as one produced by
        ``MaterialGrid.from_raster_result()``. This is the simulation bridge for
        imported GDS, STL, Gmsh, and raw-mesh scenes.
    scene : beamz.design.raster.Scene, optional
        Reusable scene produced by an importer. Supply it with ``raster_grid``;
        BeamZ rasterizes and validates it during simulation setup.
    raster_grid : beamz.design.raster.Grid, optional
        Explicit uniform or nonuniform rectilinear solver grid for ``scene``.
    sources : sequence, optional
        Immutable source specifications to inject during execution.
    monitors : sequence of monitor specifications, optional
        Quantities to record. Results are keyed by monitor name.
    boundaries : sequence of PEC, PML, Absorber, Periodic, or Bloch, optional
        Domain boundary conditions. An all-edge PEC boundary is used when omitted.
    resolution : float, default=0.02 * um
        Uniform cell spacing in metres when ``grid_spec`` does not override it.
        Geometry-aware specifications expose their exact mesh through ``grid``;
        this attribute remains a representative scalar for compatibility.
    time : numpy.ndarray, optional
        One-dimensional, uniformly spaced time samples in seconds. Exactly one of
        ``time`` and ``run_time`` may be supplied.
    plane_2d : {"xy", "xz", "yz"}, default="xy"
        Physical plane represented by a two-dimensional design.
    polarization : {"tm", "te"}, default="tm"
        Electromagnetic polarization for a 2D simulation. ``"tm"`` advances the
        out-of-plane electric field; ``"te"`` advances the out-of-plane magnetic
        field. Three-dimensional simulations require the default.
    domain, size : sequence of float, optional
        Alternative domain extents in public ``(x, y, z)`` order. Passing both is
        invalid. Two values create a 2D domain.
    background : Material, optional
        Background material used when constructing a design from ``domain`` or
        ``size``.
    grid_spec : GridSpec, optional
        Automatic or explicit spatial-discretization policy.
    run_time : float, optional
        Total physical duration in seconds. BeamZ derives a stable time grid when
        this is supplied instead of ``time``.
    setup_device : {"auto", "cpu", "default"}, optional
        Device policy for setup-time rasterization and lowering. Runtime placement
        is controlled independently by ``sharding`` on execution methods.
    normalize_source : int or None, default=0
        Source index used to normalize frequency-domain monitor data. Use ``None``
        to retain raw acquisitions.
    raster_options : RasterOptions, optional
        Native raster quality and smoothing policy. Component selection remains
        automatic for the simulation dimensionality. Simulations default to
        ``farjadpour_diagonal`` for dielectrics and staircasing for metals
        (Re(epsilon_r) < 1 at the mean source center frequency). Select
        ``metal_smoothing="inherit"`` to smooth metals too, or
        ``farjadpour_full`` to retain lossless
        off-diagonal electric coupling.

    Examples
    --------
    >>> import numpy as np
    >>> import beamz as bz
    >>> sim = bz.Simulation(
    ...     domain=(4 * bz.um, 3 * bz.um),
    ...     time=np.arange(100) * 1e-16,
    ...     monitors=[bz.FieldRecorder(("Ez",), name="fields")],
    ... )
    >>> results = sim.run()
    >>> frames = results["fields"].fields["Ez"]
    """

    design: Design
    material_grid: MaterialGrid | None
    sources: tuple[object, ...]
    monitors: tuple[_Monitor, ...]
    boundaries: tuple[object, ...]
    resolution: float
    grid: RectilinearGrid
    time: np.ndarray
    plane_2d: str
    polarization: str
    grid_spec: GridSpec | None
    run_time: float | None
    setup_device_policy: str
    setup_device_resolved: str
    normalize_source: int | None
    raster_options: Any
    coordinate_offset: tuple[float, float, float]
    _uses_realized_grid: bool

    def __init__(
        self,
        design: Design | None = None,
        sources: Sequence[Any] | None = None,
        monitors: Sequence[_Monitor] | None = None,
        boundaries: Sequence[Any] | None = None,
        resolution: float = 0.02 * µm,
        time: np.ndarray | None = None,
        plane_2d: str = "xy",
        polarization: Literal["tm", "te"] = "tm",
        *,
        domain=None,
        size=None,
        background=None,
        material_grid: MaterialGrid | None = None,
        scene=None,
        raster_grid=None,
        grid_spec=None,
        run_time: float | None = None,
        setup_device: Literal["auto", "cpu", "default"] | None = None,
        normalize_source: int | None = 0,
        raster_options=None,
    ):
        polarization = lattice.normalize_polarization_2d(polarization)
        plane_2d = config._normalize_plane_2d(plane_2d)
        if time is not None and run_time is not None:
            raise ValueError("Pass only one of time=... or run_time=....")
        resolution = positive_float(resolution, name="Simulation resolution")
        if run_time is not None:
            run_time = positive_float(run_time, name="run_time")
        geometry._validate_material_input(
            design,
            material_grid,
            scene,
            raster_grid,
            background,
            grid_spec,
            raster_options,
        )
        # Raster topology and boundary compilation must see the same input,
        # including when boundaries were supplied as a one-shot iterable.
        boundaries = normalize_boundaries(boundaries)
        if scene is not None:
            material_grid = geometry._scene_grid(
                scene,
                raster_grid,
                raster_options,
                sources,
                boundaries,
                plane_2d,
                polarization,
            )
            raster_options = None
        # Coordinates, mesh and clock are resolved once for every input form.
        requested = config._normalize_domain(domain, size)
        if material_grid is None:
            design, offset, spec = geometry._prepare_design(
                design, requested, background, grid_spec
            )
            if spec is None:
                grid = _realize_uniform_grid(design, resolution)
            else:
                grid = spec.realize(design)
                resolution = (
                    grid.minimum_spacing
                    if spec.is_automatic
                    else spec._target_spacing()
                )
        else:
            spec = None
            grid, offset, design = geometry._grid_domain(material_grid, requested)
            resolution = material_grid.resolution

        is_3d = bool(design.is_3d)
        if time is None and run_time is not None:
            clock = spec if spec is not None else GridSpec.uniform(grid.minimum_spacing)
            dt = clock.resolve_time_step(grid, dims=3 if is_3d else 2)
            time = np.arange(0.0, float(run_time) + 0.5 * dt, dt)
        if not is_3d:
            offset = lattice.grid_vector_to_physical_2d(offset, plane_2d)
        if any(offset):
            sources = config._shift_devices(sources, offset, plane_2d)
            monitors = config._shift_devices(monitors, offset, plane_2d)
        if is_3d and polarization != "tm":
            raise ValueError("polarization applies only to 2D simulations.")
        if (
            material_grid is not None
            and not is_3d
            and material_grid.polarization != polarization
        ):
            raise ValueError(
                "MaterialGrid polarization does not match Simulation polarization."
            )
        sources, monitors = config._normalize_devices(
            sources=sources, monitors=monitors
        )
        normalize_source = config._normalization_index(normalize_source, sources)
        time = config._normalize_time(time)
        validate_boundary_compatibility(boundaries, is_3d=is_3d, plane_2d=plane_2d)
        if raster_options is not None:
            geometry._raster_options(raster_options)
        # Store the public grid spec. Only the realized grid uses translated coordinates.
        setup_device_policy, setup_device_resolved = config._setup_device_policy(
            setup_device
        )
        uses_realized_grid = spec is not None and spec.is_automatic
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "material_grid", material_grid)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "monitors", monitors)
        object.__setattr__(self, "boundaries", boundaries)
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "plane_2d", plane_2d)
        object.__setattr__(self, "polarization", polarization)
        object.__setattr__(self, "grid_spec", grid_spec)
        object.__setattr__(self, "run_time", run_time)
        object.__setattr__(self, "setup_device_policy", setup_device_policy)
        object.__setattr__(self, "setup_device_resolved", setup_device_resolved)
        object.__setattr__(self, "normalize_source", normalize_source)
        object.__setattr__(self, "raster_options", raster_options)
        object.__setattr__(self, "coordinate_offset", tuple(float(v) for v in offset))
        object.__setattr__(self, "_uses_realized_grid", uses_realized_grid)

    @property
    def size(self):
        """Return the domain size in metres.

        Returns
        -------
        tuple of float
            Width, height and depth in (x, y, z) order. Depth is zero in 2D.
        """
        design = self.design
        return float(design.width), float(design.height), float(design.depth)

    @property
    def domain(self):
        """Alias for :attr:`size` in public (x, y, z) order.

        Returns
        -------
        tuple of float
        """
        return self.size

    @property
    def is_3d(self):
        """Return whether the domain has positive depth.

        Returns
        -------
        bool
        """
        return bool(self.design.is_3d)

    @property
    def dt(self):
        """Return the spacing between successive time samples in seconds.

        Returns
        -------
        float
        """
        return float(self.time[1] - self.time[0])

    @property
    def num_steps(self):
        """Return the number of timesteps in the simulation.

        Returns
        -------
        int
        """
        return int(self.time.size)

    def canonical_spec(self):
        """Return the values used for equality, hashing and compilation caches.

        Returns
        -------
        tuple
            Design, devices, boundaries, grid, time and normalization settings.
        """
        return tuple(self._spec_values().values())

    def _spec_values(self) -> dict[str, Any]:
        # Constructor keywords in canonical cache order, plus the realized grid.
        # Dataclass order defines cache identity. Host policy resolution and
        # coordinate translations are derived, never constructor overrides.
        derived = {"setup_device_resolved", "coordinate_offset", "_uses_realized_grid"}
        return {
            "setup_device" if f.name == "setup_device_policy" else f.name: getattr(
                self, f.name
            )
            for f in fields(Simulation)
            if f.name not in derived
        }

    def __eq__(self, other):
        if not isinstance(other, Simulation):
            return NotImplemented
        return cache_token(self.canonical_spec()) == cache_token(other.canonical_spec())

    def __hash__(self):
        return hash(cache_token(self.canonical_spec()))

    def updated_copy(self, **changes):
        """Validate changes and return a new specification.

        Parameters
        ----------
        **changes : object
            Stored constructor options, such as ``design``, ``material_grid``,
            ``time``, ``grid_spec``, ``sources`` or ``normalize_source``.

        Returns
        -------
        Simulation
            Immutable copy with a separate cache identity when numerical inputs change.

        Raises
        ------
        TypeError
            For unknown fields.
        ValueError
            For invalid combinations of options.

        Examples
        --------
        >>> longer = sim.updated_copy(time=np.arange(200) * sim.dt)
        >>> raw = sim.updated_copy(normalize_source=None)
        """
        values = self._spec_values()
        del values["grid"]
        if self.material_grid is not None:
            values["design"] = None
        unknown = changes.keys() - values.keys()
        if unknown:
            raise TypeError(
                f"Unknown Simulation field(s): {', '.join(sorted(unknown))}."
            )
        # Devices of retained designs use domain coordinates. Imported grids
        # expect public coordinates and translate them in the constructor.
        replacing = changes.keys() & {"design", "material_grid"}
        offset = self.coordinate_offset
        for key in ("sources", "monitors"):
            if key in changes and not replacing and any(offset):
                changes[key] = config._shift_devices(
                    changes[key], offset, self.plane_2d
                )
            if self.material_grid is not None and not (replacing and key in changes):
                inverse = tuple(-x for x in offset)
                changes[key] = config._shift_devices(
                    changes.get(key, values[key]), inverse, self.plane_2d
                )
        values.update(changes)
        if replacing == {"design"}:
            values["material_grid"] = None
        elif replacing == {"material_grid"}:
            values["design"] = None
            if changes["material_grid"] is not None:
                values["raster_options"] = changes.get("raster_options")
        # A run_time clock must be regenerated if mesh spacing changes.
        if "time" in changes and "run_time" not in changes:
            values["run_time"] = None
        elif "time" not in changes and (
            "run_time" in changes or self.run_time is not None
        ):
            values["time"] = None
        if replacing or self.material_grid is not None:
            return type(self)(**values)
        spec = values["grid_spec"]
        local = (
            offset
            if self.is_3d
            else lattice.physical_vector_to_grid_2d(offset, self.plane_2d)
        )
        if spec is not None and any(offset):
            values["grid_spec"] = geometry._shift_grid_spec_to_domain(spec, local)
        result = type(self)(**values)
        # Keep mesh constraints public so later copies translate exactly once.
        object.__setattr__(result, "grid_spec", spec)
        if not self.is_3d and str(values["plane_2d"]) != self.plane_2d:
            offset = lattice.grid_vector_to_physical_2d(local, str(values["plane_2d"]))
        object.__setattr__(result, "coordinate_offset", offset)
        return result

    @trace_preparation("material_grid")
    def _material_grid(self, *, progress: bool = False):
        """Return Design's immutable cell-centered material raster."""
        if self.material_grid is not None:
            return self.material_grid
        grid = self.grid if self._uses_realized_grid else self.resolution
        return compiler._cached(
            _MATERIAL_GRID_CACHE,
            self._material_grid_token(),
            _MAX_MATERIAL_GRIDS,
            lambda: self._rasterize_materials(grid, progress=progress),
        )

    @property
    def _mode_window_grid(self):
        """Design grid whose native rasterizer supports a guarded mode slab."""
        if (
            self.is_3d
            and self.material_grid is None
            and type(self.design).rasterize is Design.rasterize
        ):
            return self.grid
        return None

    def _raster_settings(self):
        return geometry._resolved_raster_options(
            self.raster_options,
            self.sources,
            boundaries=self.boundaries,
            is_3d=self.is_3d,
            plane_2d=self.plane_2d,
        )

    def _rasterize_materials(self, grid, **kwargs):
        options = self._raster_settings()
        with _resolved_setup_device_context(self.setup_device_resolved):
            return build_material_grid(
                self.design,
                grid,
                quality=options.quality,
                smoothing=options.smoothing,
                metal_smoothing=options.metal_smoothing,
                reference_frequency=options.reference_frequency,
                periodic_axes=options.periodic_axes,
                polarization=self.polarization,
                **kwargs,
            )

    def _material_window(self, axis: str, start: int, stop: int):
        """Rasterize a guarded 3D mode slab, or request the full material grid."""
        return self._rasterize_materials(self.grid, _mode_window=(axis, start, stop))

    def _material_grid_token(self):
        """Hash only values that change Design's cell-centered raster."""
        if self.material_grid is not None:
            return cache_token(self.material_grid)
        return cache_token(
            (
                self.resolution,
                self.grid,
                *self.design.canonical_spec(),
                self._raster_settings(),
                self.polarization,
            )
        )

    @property
    def pml_data(self):
        """Inspect absorber profiles. Access can trigger rasterization and compilation.

        Returns
        -------
        mapping or None
            Grid-aligned coefficients, or ``None`` if no absorber is present.
        """
        return self.compile().grid.pml_data

    def initial_state(self) -> SimulationState:
        """Create a fresh state for stepping, debugging or branching.

        Returns
        -------
        SimulationState
            Zero fields, boundary memory and monitor accumulators at step zero.

        Examples
        --------
        >>> state = sim.initial_state()
        >>> int(state.current_step)
        0
        """
        from ..compile.physics.dispersion import initial_polarization

        program = self.compile()
        state = SimulationState.initial(program.grid, t=float(self.time[0]))
        return state._replace(polarization=initial_polarization(program.dispersion))

    def step(
        self,
        state=None,
        *,
        donate_state=False,
        backend="auto",
        schedule=None,
        expected_runs=1,
    ) -> SimulationState:
        """Advance one timestep without detaching analysis results.

        Parameters
        ----------
        state : SimulationState, optional
            Start from this state or from :meth:`initial_state` when omitted.
        donate_state : bool, default=False
            Allow buffer reuse. Never reuse a donated input state.
        backend, schedule, expected_runs
            Execution options as in :meth:`compile`. CUDA schedules are independent
            of donation.

        Returns
        -------
        SimulationState
            Next state, or the input unchanged at the end of the grid. Native
            CUDA returns detached device buffers when the checkpoint budget
            allows and CPU snapshots otherwise.

        Examples
        --------
        >>> state = sim.step(sim.initial_state())
        >>> int(state.current_step)
        1
        """
        return execute_simulation(
            self,
            "step",
            state=state,
            num_steps=1,
            donate_state=donate_state,
            backend=backend,
            schedule=schedule,
            expected_runs=expected_runs,
            performance=False,
        )

    def to_request(
        self,
        *,
        num_steps: int | None = None,
        loop_kind: str = "scan",
        source_single_slab_dense: bool = False,
        backend: str = "jax",
        sharding=(False, "auto", None, None),
        compiler_sharding=None,
        progress: bool = False,
        schedule: str | None = None,
        expected_runs: int = 1,
    ) -> SimulationRequest:
        """Build a reproducible compiler request without compiling a program.

        Parameters
        ----------
        num_steps : int, optional
            Segment length, defaulting to the full time grid.
        loop_kind : {"scan", "fori_loop"}, default="scan"
            JAX timestep loop.
        source_single_slab_dense : bool, default=False
            Use experimental dense lowering for a single slab source.
        backend : str, default="jax"
            Resolved execution backend.
        sharding : tuple, optional
            Stable token for the compilation cache.
        compiler_sharding : object, optional
            Runtime sharding configuration.
        progress : bool, default=False
            Show rasterization progress.
        schedule, expected_runs
            CUDA schedule and reuse hint as in :meth:`compile`.

        Returns
        -------
        SimulationRequest
            Immutable compiler inputs. Execution methods build these automatically.
        """
        from ..compile.backend import normalize_execution_request

        backend, cuda_schedule, expected_runs = normalize_execution_request(
            backend, schedule, expected_runs
        )
        return SimulationRequest(
            RunSpec(
                dt=self.dt,
                num_steps=self.num_steps if num_steps is None else int(num_steps),
                total_steps=self.num_steps,
                t0=float(self.time[0]),
                loop_kind=str(loop_kind),
                source_single_slab_dense=bool(source_single_slab_dense),
                backend=backend,
                cuda_schedule=cuda_schedule,
                cuda_expected_runs=expected_runs,
                sharding=sharding,
            ),
            DomainSpec(
                self.size,
                self.is_3d,
                self.plane_2d,
                self.coordinate_offset,
                self.polarization,
            ),
            self._material_grid(progress=progress),
            self.sources,
            self.monitors,
            self.boundaries,
            compiler_sharding,
        )

    def compile(
        self,
        num_steps=None,
        sharding=None,
        backend="auto",
        progress: bool = False,
        schedule: str | None = None,
        expected_runs: int = 1,
    ) -> CompiledProgram:
        """Prepare or reuse a program. Execution methods call this automatically.

        Parameters
        ----------
        num_steps : int, optional
            Static segment length, defaulting to the full time grid.
        sharding : ShardingConfig or compatible value, optional
            Runtime device placement.
        backend : {"auto", "jax", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Auto falls back to JAX. Explicit CUDA variants override the automatic
            schedule and require compatible hardware and FFI targets.
        progress : bool, default=False
            Show rasterization and lowering progress.
        schedule : {"auto", "streamed", "mstep"}, optional
            Select from workload, device and memory budget, or request ordinary
            (``streamed``) or temporal (``mstep``) execution.
        expected_runs : int, default=1
            Reuse hint for interoperability programs. Native CUDA plans ignore
            this hint and run no timing trials.

        Returns
        -------
        CompiledProgram
            Immutable numerical plan. JIT compilation is normally lazy.

        Examples
        --------
        >>> sim.compile(num_steps=50).config.num_steps
        50

        Notes
        -----
        On RTX3090, large lossless CPML12 programs of at least 32 steps use
        geometry to select storage. Set ``BEAMZ_CUDA_AUTOTUNE=off`` for canonical
        storage or ``calibrate`` to measure up to 256 steps and cache the choice.
        Explicit CUDA layout and kernel overrides take precedence.
        """
        return compiler.compile_program(
            self,
            num_steps=num_steps,
            sharding=sharding,
            backend=backend,
            progress=progress,
            schedule=schedule,
            expected_runs=expected_runs,
            setup_context_factory=_resolved_setup_device_context,
            compile_factory=compile_simulation,
        )

    def differentiable(
        self, *, num_steps=None, backend="auto", checkpoint_interval=None, sharding=None
    ):
        """Build once outside JAX transformations, then vary materials or sources.

        Geometry, source profiles, boundaries and monitors stay fixed. Pass
        cell permittivity or an Ex/Ey/Ez tuple to the returned solver.

        Parameters
        ----------
        num_steps : int, optional
            Fixed segment length, defaulting to the full time grid.
        backend : str, default="auto"
            Prefer supported CUDA autodiff or select ``jax`` or ``cuda`` explicitly.
            Native CUDA uses FP32 forward and reverse Yee/CPML kernels.
        checkpoint_interval : int or None, optional
            Steps between checkpoints. Zero disables chunking. None balances
            storage and replay for CUDA and selects sqrt(T) for JAX.
        sharding : ShardingConfig or compatible value, optional
            Single-host partitioning for lossless scalar FP32 3D grids. Call
            ``solver.prepare_permittivity`` on spatial inputs before AD.

        Returns
        -------
        DifferentiableSimulation
            Callable returning differentiable fields and raw monitor accumulators
            in a ``SimulationState`.
        """
        from ..execute.gradients.autodiff import (
            DifferentiableSimulation,
            _resolve_differentiable_backend,
        )

        program = compiler.compile_program(
            self,
            num_steps=num_steps,
            backend=backend,
            sharding=sharding,
            backend_resolver=_resolve_differentiable_backend,
            setup_context_factory=_resolved_setup_device_context,
            compile_factory=compile_simulation,
        )
        return DifferentiableSimulation(
            program, t0=float(self.time[0]), checkpoint_interval=checkpoint_interval
        )

    def clear_compiled_cache(self) -> None:
        """Release cached material grids, plans, JIT references and resident CUDA
        sessions for all simulations in this process.

        Existing results and the persistent JAX disk cache remain valid.

        Returns
        -------
        None
        """
        _MATERIAL_GRID_CACHE.clear()
        compiler.clear_program_cache()
        clear_execution_cache()

    def memory_estimate(
        self,
        *,
        include_compiled: bool = True,
        num_steps: int | None = None,
        sharding=None,
    ) -> dict:
        """Estimate storage for known arrays without compiling an executable.

        Parameters
        ----------
        include_compiled : bool, default=True
            Include coefficients, boundaries, sources, monitors and initial buffers.
        num_steps : int, optional
            Segment length for step-dependent monitor buffers.
        sharding : ShardingConfig or compatible value, optional
            Placement for padded and per-device storage.

        Returns
        -------
        dict
            Grid shape, byte and GiB totals, categories, residency, entries and
            optional ``compiled`` report. For backend workspace estimates, use
            :meth:`compiled_xla_memory_analysis`.

        Examples
        --------
        >>> sim.memory_estimate(num_steps=100)["total_bytes"] > 0
        True
        """
        return compiler.simulation_memory_estimate(
            self,
            include_compiled=include_compiled,
            num_steps=num_steps,
            sharding=sharding,
        )

    def compiled_xla_memory_analysis(
        self, *, num_steps: int | None = None, sharding=None
    ) -> dict:
        """Compile a JAX executable for memory analysis without advancing state.

        Parameters
        ----------
        num_steps : int, optional
            Static segment length, defaulting to the full time grid.
        sharding : ShardingConfig or compatible value, optional
            Placement during lowering.

        Returns
        -------
        dict
            Backend memory statistics, or ``available=False`` when unsupported.
        """
        program = self.compile(num_steps=num_steps, sharding=sharding, backend="jax")
        state = SimulationState.initial(program.grid, t=float(self.time[0]))
        return analyze_compiled_xla_memory(
            program, state, monitor_steps=max(1, int(program.config.num_steps))
        )

    def advance(
        self,
        *,
        state=None,
        num_steps=None,
        progress=False,
        store_full_materials=False,
        sharding=None,
        donate_state=False,
        backend="auto",
        schedule=None,
        expected_runs=1,
        performance=True,
        progress_callback: Callable[[RunProgress], None] | None = None,
    ) -> SimulationRun:
        """Execute a segment and return results plus next state.

        Parameters
        ----------
        state : SimulationState, optional
            Continue this checkpoint or start at step zero.
        num_steps : int, optional
            Positive length within the remaining time grid. Defaults to all
            remaining steps.
        donate_state : bool, default=False
            Allow JAX to recycle input buffers to reduce peak memory. A donated
            state must never be reused. CUDA uses in-place execution if workspace
            is limited. Set ``BEAMZ_CUDA_MEMORY_POLICY`` to ``speed`` or ``capacity``
            to override ``auto``.
        progress, store_full_materials, sharding, performance, progress_callback
            Same as :meth:`run`. Callback steps are absolute across segments.
        backend, schedule, expected_runs
            Execution options as in :meth:`compile`.

        Returns
        -------
        SimulationRun
            Detached results and a separate continuation state. Native CUDA can
            reuse resident buffers when resuming the latest detached checkpoint.

        Raises
        ------
        ValueError
            For a state or segment length outside the time grid.

        Examples
        --------
        By default a checkpoint can be reused for multiple branches.

        >>> first = sim.advance(num_steps=40)
        >>> second = sim.advance(state=first.state, num_steps=20)
        >>> int(second.state.current_step)
        60
        >>> branch = sim.advance(state=first.state, num_steps=10)

        Donate a checkpoint only on its final use.

        >>> last = sim.advance(state=second.state, num_steps=10, donate_state=True)
        """
        return execute_simulation(
            self,
            "advance",
            state=state,
            num_steps=num_steps,
            donate_state=donate_state,
            progress=bool(progress),
            store_full_materials=bool(store_full_materials),
            sharding=sharding,
            backend=backend,
            schedule=schedule,
            expected_runs=expected_runs,
            performance=bool(performance),
            progress_callback=progress_callback,
        )

    def run(
        self,
        *,
        progress=False,
        store_full_materials=False,
        sharding=None,
        backend="auto",
        schedule=None,
        expected_runs=1,
        termination: AutoTermination | None = None,
        performance: bool = True,
        progress_callback: Callable[[RunProgress], None] | None = None,
    ) -> SimulationResults:
        """Execute the full time grid and return detached results.

        This is the normal user-facing execution method. BeamZ compiles
        automatically and donates its private initial buffers to reduce peak
        memory. Use :meth:`advance` when you need continuation state.

        Parameters
        ----------
        progress : bool, default=False
            Show terminal progress. Leave disabled for uninterrupted native CUDA.
        store_full_materials : bool, default=False
            Retain the full material grid. By default only monitor regions are kept.
        sharding : ShardingConfig or compatible value, optional
            Runtime device placement.
        backend, schedule, expected_runs
            Execution options as in :meth:`compile`. The ``cuda`` backend chooses
            the best compatible CUDA target.
        termination : AutoTermination, optional
            Check convergence between chunks after sources decay. A wall-time
            budget includes compilation. The last chunk and result construction
            may exceed it. Partial results report ``"wall_time_limit"``.
        performance : bool, default=True
            Time execution excluding setup and JIT, and print runtime and GCUPS.
            False disables timing and reporting.
        progress_callback : callable, optional
            Receive a :class:`RunProgress` on the host after each chunk, including
            any convergence diagnostics, independently of terminal output.

        Returns
        -------
        SimulationResults
            Immutable monitor acquisitions, metadata and source normalization.

        Examples
        --------
        >>> results = sim.run(progress=True)
        >>> field_data = results["fields"]
        >>> results = sim.run(termination=AutoTermination(chunk_steps=200))
        >>> results.termination.reason in {"converged", "time_limit"}
        True
        >>> limited = sim.run(termination=AutoTermination(max_wall_time=600.0))

        Log each convergence check as it completes.

        >>> def report(p):
        ...     print(f"{p.step}/{p.total_steps} field_decay={p.field_decay}")
        >>> results = sim.run(termination=AutoTermination(), progress_callback=report)
        """
        return execute_simulation(
            self,
            "run",
            progress=bool(progress),
            store_full_materials=bool(store_full_materials),
            sharding=sharding,
            backend=backend,
            schedule=schedule,
            expected_runs=expected_runs,
            termination=termination,
            performance=bool(performance),
            progress_callback=progress_callback,
        )

    def plot(self, **kwargs):
        """Create a Matplotlib view of the simulation layout.

        Parameters
        ----------
        **kwargs : object
            Plot options forwarded to the analysis plotting backend, including
            ``ax``, ``figsize``, ``z``, ``y``, axis limits, and marker controls.
            ``show`` defaults to ``False`` for this method.

            Two-dimensional layouts share the 3D material palette, shaded PML
            bands, and source/monitor glyphs. Display coordinates and axis limits
            are in micrometres; slice positions and simulation inputs use metres.

            For a native three-dimensional :class:`~beamz.Design`, passing ``z``
            or ``y`` creates antialiased geometry cross sections. These setup
            plots preserve polygon boundaries and do not compile or show the FDTD
            grid. Pass ``categorical_cross_sections=False`` to inspect the
            rasterized material field instead.

        Returns
        -------
        tuple
            Matplotlib ``(figure, axes)`` objects. A 3D cross-section layout may
            return an array of axes.

        Examples
        --------
        >>> fig, ax = sim.plot()
        """
        kwargs.setdefault("show", False)
        return _analysis_function("plotting", "plot_simulation")(self, **kwargs)

    def plot_eps(self, **kwargs):
        """Plot the simulation's actual relative-permittivity raster.

        Uses the supplied MaterialGrid when present, including optimized density
        designs. Accepts one ``x``, ``y``, or ``z`` slice for 3D, source/monitor marker
        controls, and Matplotlib axes/color limits.
        Slice positions are metres; display axes are micrometres.

        Returns
        -------
        tuple
            Matplotlib ``(figure, axes)`` containing the permittivity plot.
        """
        kwargs.setdefault("show", False)
        return _analysis_function("plotting", "plot_simulation_permittivity")(
            self, **kwargs
        )

    def show(self, *, mode="auto", open_browser=True, **kwargs):
        """Display :meth:`plot` with ``show=True`` by default.

        The static Matplotlib backend accepts ``mode`` and ``open_browser`` for
        compatibility and ignores both. All other options go to :meth:`plot`.

        Returns
        -------
        tuple
            Matplotlib figure and axes.
        """
        del mode, open_browser
        kwargs.setdefault("show", True)
        return self.plot(**kwargs)

    def view3d(self, **kwargs):
        """Create static antialiased cross sections using :meth:`plot` options.

        Display defaults to off. Use ``categorical_cross_sections=False`` for the
        rasterized material field.

        Returns
        -------
        tuple
            Matplotlib figure and axes.
        """
        return _analysis_function("plotting", "view_simulation_3d")(self, **kwargs)

    def show3d(self, **kwargs):
        """Alias for :meth:`view3d` with the same options and display policy.

        Returns
        -------
        tuple
            Matplotlib figure and axes.
        """
        return self.view3d(**kwargs)
