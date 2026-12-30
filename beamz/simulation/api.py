"""Public immutable simulation specification and convenience API."""

from __future__ import annotations

import os
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
from typing import Any, Literal

import numpy as np

from beamz import lattice
from beamz._cache_tokens import cache_token
from beamz._helpers import env_bool, positive_float

# ``Simulation`` is an immutable specification; explicit ``SimulationState`` values
# carry all mutable runtime data.
from beamz.const import µm
from beamz.design.core import Design
from beamz.design.discretization import MaterialGrid, build_material_grid
from beamz.design.grid import RectilinearGrid
from beamz.design.grid_spec import (
    GridSpec,
    _realize_uniform_grid,
)
from beamz.design.materials import Material
from beamz.design.structures import Box
from beamz.devices.boundaries import (
    normalize_boundaries,
    periodic_storage_axes,
    validate_boundary_compatibility,
)
from beamz.devices.monitors.monitors import (
    FieldMonitor,
    FieldRecorder,
    FluxMonitor,
    ModeMonitor,
    _Monitor,
)
from beamz.devices.sources import CANONICAL_SOURCE_TYPES
from beamz.simulation.compile import CompiledProgramKey as CompiledProgramKey
from beamz.simulation.compile import _cached, clear_program_cache, compile_program
from beamz.simulation.compile import (
    _resolved_setup_device_context as _resolved_setup_device_context,
)
from beamz.simulation.compile import compile_simulation as compile_simulation
from beamz.simulation.compile import simulation_memory_estimate as memory_estimate
from beamz.simulation.execute import clear_execution_cache, execute_simulation
from beamz.simulation.execute import (
    compiled_xla_memory_analysis as analyze_compiled_xla_memory,
)
from beamz.simulation.model import (
    AutoTermination,
    CompiledProgram,
    DomainSpec,
    RunSpec,
    SimulationRequest,
    SimulationState,
)
from beamz.simulation.preparation_trace import trace_preparation
from beamz.simulation.results import MonitorResults as MonitorResults
from beamz.simulation.results import RunProgress, _analysis_function
from beamz.simulation.results import SimulationResults as SimulationResults
from beamz.simulation.results import SimulationRun as SimulationRun

_MONITOR_TYPES = (FieldMonitor, FieldRecorder, FluxMonitor, ModeMonitor)
_MAX_MATERIAL_GRIDS = 4
_MATERIAL_GRID_CACHE = OrderedDict()


def _normalize_domain(domain, size):
    # Collapse flexible public inputs here so internal code handles one validated representation.
    if domain is not None and size is not None and tuple(domain) != tuple(size):
        raise ValueError("Pass only one of domain=... or size=....")
    sim_size = size if domain is None else domain
    if sim_size is None:
        return None
    sim_size = tuple(map(float, sim_size))
    if len(sim_size) == 2:
        return (*sim_size, 0.0)
    if len(sim_size) != 3:
        raise ValueError("Simulation size must be a 2D or 3D tuple.")
    return sim_size


def _structure_to_domain(structure, offset, domain_size):
    # Clip infinite boxes to the finite simulation domain before shifting centered geometry.
    if not isinstance(structure, Box):
        return structure.shift(*offset)
    if not all(map(np.isfinite, structure.size)):
        structure = structure.updated_copy(
            size=tuple(map(min, structure.size, domain_size))
        )
    return structure.to_rectangle(offset=offset)


def _shift_devices(
    devices: Sequence[Any] | None = (),
    offset: tuple[float, ...] = (0.0, 0.0, 0.0),
    plane: str = "xy",
) -> tuple[Any, ...]:
    # Only planar Gaussian positions use in-plane coordinates.
    shifted = []
    for device in devices or ():
        position = getattr(device, "position", None)
        delta = offset
        if position is not None and len(position) == 2 and len(offset) == 3:
            delta = lattice.in_plane_vector_2d(offset, plane)
        shifted.append(device.shifted(delta))
    return tuple(shifted)


def _normalize_plane_2d(plane) -> str:
    if not isinstance(plane, str):
        raise TypeError("plane_2d must be 'xy', 'yz', or 'xz'.")
    plane = plane.lower()
    if plane not in {"xy", "yz", "xz"}:
        raise ValueError("plane_2d must be 'xy', 'yz', or 'xz'.")
    return plane


def _shift_grid_spec_to_domain(grid_spec, offset):
    """Translate public mesh constraints with their geometry and devices."""

    def translate(point: tuple) -> tuple:
        return tuple(
            None if v is None else v + d for v, d in zip(point, offset, strict=True)
        )

    return replace(
        grid_spec,
        overrides=tuple(
            replace(x, center=translate(x.center)) for x in grid_spec.overrides
        ),
        snapping_points=tuple(map(translate, grid_spec.snapping_points)),
    )


def _prepare_design(
    design: Design | None,
    size: tuple | None,
    background: Any,
    grid_spec: GridSpec | None,
) -> tuple[Design, tuple, GridSpec | None]:
    """Translate centered geometry and mesh constraints into the same domain."""
    if design is not None:
        if not isinstance(design, Design):
            raise TypeError("Simulation design must be a canonical Design.")
        if size is None or not design._centered_coordinates:
            return design, (0.0, 0.0, 0.0), grid_spec
    if size is None:
        raise ValueError("Simulation requires either design=... or domain=....")

    offset = tuple(v * 0.5 for v in size)
    medium = background or (design.background if design is not None else Material(1.0))
    # Construct once to avoid copying and revalidating every preceding shape.
    shapes = design.structures if design is not None else ()
    translated = Design(
        *size,
        background=medium,
        structures=(_structure_to_domain(s, offset, size) for s in shapes),
    )
    if grid_spec is not None:
        grid_spec = _shift_grid_spec_to_domain(grid_spec, offset)
    return translated, offset, grid_spec


def _grid_domain(
    material_grid: MaterialGrid, requested: tuple | None
) -> tuple[RectilinearGrid, tuple, Design]:
    """Recover the domain and coordinate translation from a solver grid."""
    grid = material_grid.grid
    assert grid is not None
    extent = grid.extent if len(material_grid.shape) == 3 else (*grid.extent[:2], 0.0)
    if requested is not None and not np.allclose(
        requested, extent, rtol=32.0 * np.finfo(float).eps, atol=0.0
    ):
        raise ValueError(
            "Simulation domain/size must match the material_grid grid extents."
        )
    return (
        grid,
        tuple(-float(x) for x in grid.origin),
        Design(*extent, background=Material(1.0)),
    )


def _validate_material_input(
    design, material_grid, scene, raster_grid, background, grid_spec, options
):
    """Check exclusive material inputs before constructing a mesh or raster."""
    if (scene is None) != (raster_grid is None):
        raise ValueError("Pass scene and raster_grid together.")
    if scene is not None:
        if design is not None or material_grid is not None:
            raise ValueError(
                "Pass exactly one material source: design, material_grid, or scene."
            )
        kind, reason = "scene", "use raster_grid"
    elif material_grid is not None:
        if not isinstance(material_grid, MaterialGrid):
            raise TypeError("Simulation material_grid must be a MaterialGrid.")
        if design is not None:
            raise ValueError("Pass either design=... or material_grid=..., not both.")
        kind, reason = "material_grid", "the grid has already been rasterized"
    else:
        return
    if background is not None:
        raise ValueError(f"background cannot be combined with {kind}.")
    if grid_spec is not None:
        raise ValueError(f"grid_spec cannot be combined with {kind}; {reason}.")
    if material_grid is not None and options is not None:
        raise ValueError(
            "raster_options cannot be combined with material_grid; smoothing has "
            "already been applied."
        )


def _scene_grid(scene, grid, options, sources, boundaries, plane, polarization):
    from beamz.design.raster import Grid, Scene
    from beamz.design.raster.integration import _rasterize_solver_grid

    if not isinstance(scene, Scene):
        raise TypeError("Simulation scene must be a raster Scene.")
    if not isinstance(grid, Grid):
        raise TypeError("Simulation raster_grid must be a raster Grid.")
    dimensions = 2 if grid.shape[2] == 1 else 3
    options = _resolved_raster_options(
        options, sources, boundaries=boundaries, is_3d=dimensions == 3, plane_2d=plane
    )
    if dimensions == 3 and polarization != "tm":
        raise ValueError("polarization applies only to 2D simulations.")
    return _rasterize_solver_grid(scene, grid, options, dimensions, polarization)


def _raster_options(options):
    from beamz.design.raster import RasterOptions

    if options is None:
        return RasterOptions()
    if not isinstance(options, RasterOptions):
        raise TypeError("raster_options must be RasterOptions or None.")
    return options


def _resolved_raster_options(
    options, sources, *, boundaries=(), is_3d=True, plane_2d="xy"
):
    """Resolve source frequency and periodic raster topology from the simulation."""
    options = _raster_options(options)
    if options.reference_frequency is None:
        frequencies = (
            getattr(getattr(s, "source_time", None), "freq0", None)
            for s in (() if sources is None else sources)
        )
        positive = [
            float(f) for f in frequencies if f is not None and np.isfinite(f) and f > 0
        ]
        if positive:
            options = replace(options, reference_frequency=float(np.mean(positive)))
    storage_axes = periodic_storage_axes(boundaries, is_3d=is_3d, plane_2d=plane_2d)
    axes = "zyx" if is_3d else "yx"
    return replace(options, periodic_axes=tuple(axes[i] for i in sorted(storage_axes)))


def _setup_device_policy(policy: str | None) -> tuple[str, str]:
    label = os.getenv("BEAMZ_SETUP_DEVICE", "auto") if policy is None else str(policy)
    normalized = label.strip().lower()
    if normalized in {"default", "device", "gpu", "accelerator"}:
        return label, "default"
    if normalized not in {"auto", "cpu", "host"}:
        raise ValueError(
            f"setup_device must be one of 'auto', 'cpu', or 'default', got {policy!r}."
        )
    use_cpu = normalized != "auto" or env_bool("BEAMZ_SETUP_CPU")
    if use_cpu and not isinstance(_resolved_setup_device_context("cpu"), nullcontext):
        return label, "cpu"
    return label, "default"


def _normalize_devices(*, sources, monitors):
    def dedupe(devices, *, expected_types, kind):
        # Deduplicate by identity, not equality, because equal devices may be intentional repeats.
        unique = {}
        for device in devices or ():
            if type(device) not in expected_types:
                expected = ", ".join(cls.__name__ for cls in expected_types)
                raise TypeError(
                    f"Simulation {kind} must use canonical immutable device types "
                    f"({expected}); got {type(device).__name__}."
                )
            unique[id(device)] = device
        return tuple(unique.values())

    sources = dedupe(sources, expected_types=CANONICAL_SOURCE_TYPES, kind="sources")
    monitors = dedupe(monitors, expected_types=_MONITOR_TYPES, kind="monitors")
    counts = Counter(m.name for m in monitors)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate monitor names: {', '.join(duplicates)}.")
    return sources, monitors


def _normalization_index(index, sources):
    if index is None:
        return None
    index = int(index)
    if index < 0:
        raise ValueError("normalize_source must be a non-negative index or None.")
    if sources and index >= len(sources):
        raise ValueError(f"normalize_source={index} exceeds {len(sources)} sources.")
    return index


def _normalize_time(time):
    # Collapse flexible public inputs here so internal code handles one validated representation.
    if time is None:
        raise ValueError("Simulation requires time=... or run_time=....")
    values = np.array(time, dtype=float, copy=True)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("FDTD requires a 1D time array with at least two entries")
    steps = np.diff(values)
    if not np.all(np.isfinite(values)) or np.any(steps <= 0.0):
        raise ValueError(
            "Simulation time values must be finite and strictly increasing"
        )
    if not np.allclose(steps, steps[0], rtol=1e-7, atol=0.0):
        raise ValueError("Simulation time values must be uniformly spaced")
    values.setflags(write=False)
    return values


@dataclass(frozen=True, init=False, eq=False)
class Simulation:
    """Define an immutable FDTD simulation specification.

    ``Simulation`` contains configuration only: geometry, devices, boundaries,
    discretization, and the time grid. It never stores evolving electromagnetic
    fields. Use :meth:`run` for the normal complete-simulation workflow and
    :meth:`advance` only when an application needs explicit continuation state.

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

    Notes
    -----
    The three execution methods have deliberately different contracts:

    - :meth:`run` executes the complete time grid and returns only durable,
      immutable :class:`SimulationResults`.
    - :meth:`advance` executes a fresh or continued segment and returns a
      :class:`SimulationRun` containing both results and the next
      :class:`SimulationState`.
    - :meth:`step` advances state by exactly one timestep without constructing
      analysis results. It is intended for debugging and numerical verification.

    Compilation is lazy and cached. Calling :meth:`run` does not require a prior
    call to :meth:`compile`.

    Examples
    --------
    Run a complete simulation and inspect a named monitor:

    >>> import numpy as np
    >>> import beamz as bz
    >>> sim = bz.Simulation(
    ...     domain=(4 * bz.um, 3 * bz.um),
    ...     time=np.arange(100) * 1e-16,
    ...     monitors=[bz.FieldRecorder(("Ez",), name="fields")],
    ... )
    >>> results = sim.run()
    >>> frames = results["fields"].fields["Ez"]

    Execute two continuation segments while preserving the branch point:

    >>> first = sim.advance(num_steps=40)
    >>> second = sim.advance(state=first.state, num_steps=30)
    >>> alternative = sim.advance(state=first.state, num_steps=20)
    """

    # The class stores semantic configuration only; mutable compilation and execution resources are intentionally external.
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
        plane_2d = _normalize_plane_2d(plane_2d)
        if time is not None and run_time is not None:
            raise ValueError("Pass only one of time=... or run_time=....")
        resolution = positive_float(resolution, name="Simulation resolution")
        if run_time is not None:
            run_time = positive_float(run_time, name="run_time")
        _validate_material_input(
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
            material_grid = _scene_grid(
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
        requested = _normalize_domain(domain, size)
        if material_grid is None:
            design, offset, spec = _prepare_design(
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
            grid, offset, design = _grid_domain(material_grid, requested)
            resolution = material_grid.resolution

        is_3d = bool(design.is_3d)
        if time is None and run_time is not None:
            clock = spec if spec is not None else GridSpec.uniform(grid.minimum_spacing)
            dt = clock.resolve_time_step(grid, dims=3 if is_3d else 2)
            time = np.arange(0.0, float(run_time) + 0.5 * dt, dt)
        if not is_3d:
            offset = lattice.grid_vector_to_physical_2d(offset, plane_2d)
        if any(offset):
            sources = _shift_devices(sources, offset, plane_2d)
            monitors = _shift_devices(monitors, offset, plane_2d)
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
        sources, monitors = _normalize_devices(sources=sources, monitors=monitors)
        normalize_source = _normalization_index(normalize_source, sources)
        time = _normalize_time(time)
        validate_boundary_compatibility(boundaries, is_3d=is_3d, plane_2d=plane_2d)
        if raster_options is not None:
            _raster_options(raster_options)
        # Store the public grid spec. Only the realized grid uses translated coordinates.
        setup_device_policy, setup_device_resolved = _setup_device_policy(setup_device)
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
        """Return the domain extents in public ``(x, y, z)`` order.

        Returns
        -------
        tuple of float
            Width, height, and depth in metres. A 2D simulation has zero depth.
        """
        return (
            float(self.design.width),
            float(self.design.height),
            float(self.design.depth),
        )

    @property
    def domain(self):
        """Return the domain extents; an alias of :attr:`size`.

        Returns
        -------
        tuple of float
            Domain extents in public ``(x, y, z)`` order.
        """
        return self.size

    @property
    def is_3d(self):
        """Return whether the simulation has a positive z extent.

        Returns
        -------
        bool
            ``True`` for a three-dimensional lattice and ``False`` for a 2D plane.
        """
        return bool(self.design.is_3d)

    @property
    def dt(self):
        """Return the uniform simulation timestep.

        Returns
        -------
        float
            Difference between consecutive entries of :attr:`time`, in seconds.
        """
        return float(self.time[1] - self.time[0])

    @property
    def num_steps(self):
        """Return the number of timesteps executed by :meth:`run`.

        Returns
        -------
        int
            Length of the simulation time grid.
        """
        return int(self.time.size)

    def canonical_spec(self):
        """Return the immutable values defining simulation identity.

        Returns
        -------
        tuple
            Canonical design, device, boundary, grid, time, and normalization
            values used by equality, hashing, and compilation caches.

        Notes
        -----
        This is an advanced introspection method. Use :meth:`updated_copy` to
        construct a modified simulation instead of editing the returned values.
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

    def _identity_key(self):
        # MaterialGrid already has a lazy, content-aware equality contract.
        # Let it compare snapshots only on a collision. Tokenizing the whole
        # simulation here would read every Yee array on the first cache lookup.
        values = self._spec_values()
        material = values.pop("material_grid")
        return cache_token(tuple(values.values())), material

    def __eq__(self, other):
        if not isinstance(other, Simulation):
            return NotImplemented
        return self is other or self._identity_key() == other._identity_key()

    def __hash__(self):
        return hash(self._identity_key())

    def updated_copy(self, **changes):
        """Return a validated simulation with selected fields replaced.

        Parameters
        ----------
        **changes : object
            Any supported constructor field, including ``design``, ``sources``,
            ``monitors``, ``boundaries``, ``resolution``, ``time``, ``plane_2d``,
            ``grid_spec``, ``run_time``, ``setup_device``, and
            ``normalize_source``, ``material_grid``, and ``raster_options``.

        Returns
        -------
        Simulation
            A new immutable specification. The original simulation is unchanged.

        Raises
        ------
        TypeError
            If a replacement key is not a supported simulation field.
        ValueError
            If the reconstructed configuration violates a simulation invariant.

        Examples
        --------
        >>> longer = sim.updated_copy(time=np.arange(200) * sim.dt)
        >>> raw = sim.updated_copy(normalize_source=None)

        Notes
        -----
        Replacement goes through the normal constructor validation and therefore
        produces independent compilation-cache identity when numerical inputs change.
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
                changes[key] = _shift_devices(changes[key], offset, self.plane_2d)
            if self.material_grid is not None and not (replacing and key in changes):
                inverse = tuple(-x for x in offset)
                changes[key] = _shift_devices(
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
            values["grid_spec"] = _shift_grid_spec_to_domain(spec, local)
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
        return _cached(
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
        return _resolved_raster_options(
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
        """Return compiled absorber profiles for the current lattice.

        Returns
        -------
        mapping or None
            Grid-aligned PML/absorber coefficient arrays, or ``None`` when no
            absorber profile is present.

        Notes
        -----
        Accessing this property may rasterize and compile the simulation. It is
        intended for diagnostics; normal execution does not require it.
        """
        return self.compile().grid.pml_data

    def initial_state(self) -> SimulationState:
        """Create a fresh runtime state at the beginning of the time grid.

        Returns
        -------
        SimulationState
            Zero-initialized fields, boundary memory, monitor accumulators, time,
            and timestep index compatible with this simulation.

        Examples
        --------
        >>> state = sim.initial_state()
        >>> int(state.current_step)
        0

        Notes
        -----
        Normal applications should call :meth:`run`. Create state explicitly only
        for :meth:`step`, branching, debugging, or custom continuation workflows.
        """
        # Allocate disabled features as empty fixed-rank arrays to keep runtime state structurally stable.
        from beamz.simulation.dispersion import initial_polarization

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
        """Advance runtime state by exactly one timestep.

        Parameters
        ----------
        state : SimulationState, optional
            State to advance. A fresh state is created when omitted.
        donate_state : bool, default=False
            Allow JAX to recycle buffers owned by ``state``. After a donating call,
            the input state must not be read or reused.
            CUDA selects its execution schedule separately from buffer ownership.
        backend : {"auto", "jax", "metal", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. ``auto`` can use native Metal on Apple Silicon,
            the optional CUDA extension, or JAX. ``cuda_mstep``
            explicitly selects the experimental two-step CUDA scheduler.
        schedule, expected_runs
            CUDA schedule and reuse hint follow :meth:`compile`. Explicit backend
            variants override the automatic schedule.

        Returns
        -------
        SimulationState
            State after one timestep, or the unchanged input when it is already at
            the end of the time grid.

        Examples
        --------
        >>> state = sim.initial_state()
        >>> state = sim.step(state)
        >>> int(state.current_step)
        1

        Notes
        -----
        ``step`` returns state only and does not detach :class:`SimulationResults`.
        Use :meth:`run` for normal simulations and :meth:`advance` for multi-step
        continuation with monitor results.
        Compatible native CUDA runs return detached CUDA field buffers when the
        budget allows, and use CPU snapshots when CUDA checkpoint storage is unavailable.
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
        """Build the immutable compiler request for this simulation.

        Parameters
        ----------
        num_steps : int, optional
            Number of timesteps represented by the request. The full time grid is
            used when omitted.
        loop_kind : {"scan", "fori_loop"}, default="scan"
            JAX control-flow lowering selected for the timestep loop.
        source_single_slab_dense : bool, default=False
            Use dense lowering for a single slab source. This is an advanced
            compilation experiment and does not change source semantics.
        backend : str, default="jax"
            Resolved execution backend embedded in the compiler request.
        sharding : tuple, optional
            Stable sharding token used in request and compilation cache identity.
        compiler_sharding : object, optional
            Runtime sharding configuration consumed by the compiler.
        progress : bool, default=False
            Display setup progress while rasterizing the material grid.
        schedule : {"auto", "streamed", "mstep"}, optional
            CUDA execution schedule. The default freezes a deterministic plan
            from workload, device and memory budget. ``streamed`` forces ordinary
            execution; ``mstep`` requests temporal execution. Compatibility
            backend names remain explicit schedule overrides.
        expected_runs : int, default=1
            Expected executions reusing an interoperability program. Native CUDA
            plans are independent of this hint and never execute timing trials.

        Returns
        -------
        SimulationRequest
            Immutable, data-only input to the BeamZ compiler.

        Notes
        -----
        Most users should call :meth:`run` or :meth:`advance`; both construct and
        cache requests automatically. This method is exposed for diagnostics,
        compiler development, and reproducibility tooling.
        """
        from beamz.simulation.backend import normalize_execution_request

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
        """Prepare or retrieve a reusable compiled execution plan.

        Parameters
        ----------
        num_steps : int, optional
            Static segment length compiled into the JAX loop. The complete time-grid
            length is used when omitted.
        sharding : ShardingConfig or compatible value, optional
            Runtime device-sharding policy. ``None`` selects the default placement.
        backend : {"auto", "jax", "metal", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. Explicit CUDA variants fail if their required typed
            FFI target or GPU architecture is unavailable.
        progress : bool, default=False
            Display setup progress while rasterizing and lowering the simulation.
        schedule : {"auto", "streamed", "mstep"}, optional
            CUDA execution schedule. The default freezes a deterministic plan
            from workload, device and memory budget. ``streamed`` forces ordinary
            execution; ``mstep`` requests temporal execution. Compatibility
            backend names remain explicit schedule overrides.
        expected_runs : int, default=1
            Expected executions reusing an interoperability program. Native CUDA
            plans are independent of this hint and never execute timing trials.

        Returns
        -------
        CompiledProgram
            Immutable numerical plan. Executables are normally JIT-compiled lazily.
            Eligible CUDA workloads select storage from domain geometry during
            this call, without calibration runs.

        Examples
        --------
        >>> program = sim.compile(num_steps=50)
        >>> program.config.num_steps
        50

        Notes
        -----
        Calling :meth:`compile` is optional. :meth:`run`, :meth:`advance`, and
        :meth:`step` compile and reuse the appropriate plan automatically.
        On RTX3090, large lossless CPML12 programs of at least 32 steps estimate
        a storage layout from domain geometry, without executing timing trials.
        Set ``BEAMZ_CUDA_AUTOTUNE=off`` to retain canonical storage, or
        ``BEAMZ_CUDA_AUTOTUNE=calibrate`` to explicitly measure candidates and
        cache the result. Explicit CUDA layout or kernel overrides take
        precedence. Opt-in calibration probes at most 256 steps for long runs.
        """
        # Lower an immutable request and cache by every value that changes generated code or storage.
        return compile_program(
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
        self,
        *,
        num_steps=None,
        backend="auto",
        checkpoint_interval=None,
        checkpoint_group_size=1,
        sharding=None,
    ):
        """Build a reusable solver for ``jax.grad`` and inverse design.

        Construct once outside JAX transformations, then call with dynamic cell
        permittivity or Ex/Ey/Ez arrays. The result is a ``SimulationState`` with
        differentiable fields and raw monitor accumulators. ``backend='cuda'``
        uses native float32 forward and reverse-mode Yee/CPML kernels on one GPU.
        ``checkpoint_interval=None`` selects automatic checkpoint spacing.
        Geometry, source profiles, boundaries, and monitor definitions stay fixed.

        Parameters
        ----------
        num_steps : int, optional
            Number of fixed timesteps to execute; defaults to this time grid.
        backend : str, default "auto"
            Select native CUDA autodiff when supported, or use JAX. Explicit
            "metal" provides first-order reverse mode for lossless 3D
            permittivity design with fixed sources and clock on Apple Silicon.
        checkpoint_interval : int or None, optional
            Steps per checkpoint. None balances boundary and replay storage
            for CUDA, aligns Metal replay to command batches and selects
            about sqrt(T / group size) for JAX. Zero disables chunking.
        checkpoint_group_size : int or tuple of int, default 1
            Intervals per group on JAX or CUDA. Metal requires one. Larger values trade extra forward work for
            fewer stored field and CPML states during backpropagation. With
            a fixed interval, try the square root of the interval count.
            For tighter budgets, (6, 6) groups six intervals together and
            then six such groups. Levels spanning the whole run are skipped.
        sharding : ShardingConfig or compatible value, optional
            Single-host spatial partitioning for FP32, lossless scalar 3D grids.
            Place spatial inputs with ``solver.prepare_permittivity`` before AD.

        Returns
        -------
        DifferentiableSimulation
            Callable solver with dynamic material/source parameters and raw,
            differentiable field and monitor state.
        """
        from beamz.simulation.differentiation import (
            DifferentiableSimulation,
            _resolve_differentiable_backend,
        )

        program = compile_program(
            self,
            num_steps=num_steps,
            backend=backend,
            sharding=sharding,
            backend_resolver=_resolve_differentiable_backend,
            setup_context_factory=_resolved_setup_device_context,
            compile_factory=compile_simulation,
        )
        return DifferentiableSimulation(
            program,
            t0=float(self.time[0]),
            checkpoint_interval=checkpoint_interval,
            checkpoint_group_size=checkpoint_group_size,
        )

    def clear_compiled_cache(self) -> None:
        """Clear BeamZ's in-process simulation compilation caches.

        Returns
        -------
        None

        Notes
        -----
        This clears cached material grids, immutable compiled plans, and JIT function
        references and resident native CUDA sessions for all simulations in the
        current process, not only this object.
        It does not modify the simulation or any existing results and does not remove
        JAX's optional persistent on-disk compilation cache.
        """
        _MATERIAL_GRID_CACHE.clear()
        clear_program_cache()
        clear_execution_cache()

    def memory_estimate(
        self,
        *,
        include_compiled: bool = True,
        num_steps: int | None = None,
        sharding=None,
    ) -> dict:
        """Estimate deterministic array storage for a simulation plan.

        Parameters
        ----------
        include_compiled : bool, default=True
            Include update coefficients, boundary terms, sources, monitors, and
            initialized monitor-state buffers in addition to the discretized grid.
        num_steps : int, optional
            Segment length used when sizing step-dependent monitor buffers.
        sharding : ShardingConfig or compatible value, optional
            Device-sharding policy used to report padded and per-device storage.

        Returns
        -------
        dict
            Allocation report containing total bytes, GiB totals, category and
            residency summaries, individual entries, grid shape, and—when requested—
            a nested ``compiled`` report.

        Examples
        --------
        >>> report = sim.memory_estimate(num_steps=100)
        >>> report["total_bytes"] > 0
        True

        Notes
        -----
        The report counts known array payloads. Backend temporary allocations and
        compiler-dependent workspace are available, when supported, through
        :meth:`compiled_xla_memory_analysis`.
        """
        return memory_estimate(
            self,
            include_compiled=include_compiled,
            num_steps=num_steps,
            sharding=sharding,
        )

    def compiled_xla_memory_analysis(
        self, *, num_steps: int | None = None, sharding=None
    ) -> dict:
        """Return backend memory analysis for the lowered JAX executable.

        Parameters
        ----------
        num_steps : int, optional
            Static segment length to lower. The full time grid is used when omitted.
        sharding : ShardingConfig or compatible value, optional
            Runtime placement used during lowering.

        Returns
        -------
        dict
            Scalar fields reported by the backend's compiled memory analysis. The
            mapping contains ``available=False`` when the backend provides no report.

        Notes
        -----
        Unlike :meth:`memory_estimate`, this method lowers and compiles an executable
        and may therefore be expensive. It does not advance simulation state.
        """
        # Lower an immutable request and cache by every value that changes generated code or storage.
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
        """Execute a fresh or continued segment and return results plus next state.

        Parameters
        ----------
        state : SimulationState, optional
            Continuation state. Omitting it starts from zero fields at the beginning
            of the simulation time grid.
        num_steps : int, optional
            Number of timesteps to execute. The remaining time grid is used when
            omitted.
        progress : bool, default=False
            Display JIT and execution progress in an interactive terminal.
            Leave disabled for complete native CUDA schedules without intermediate
            progress boundaries.
        store_full_materials : bool, default=False
            Retain the full material grid in result metadata. By default BeamZ stores
            only material regions required by configured analysis monitors.
        sharding : ShardingConfig or compatible value, optional
            Runtime device-sharding policy.
        donate_state : bool, default=False
            Transfer ownership of the input state's device buffers to JAX. This can
            reduce peak memory, but the input state must never be used afterward.
            CUDA keeps its fast schedule when estimated workspace fits; otherwise
            it selects in-place execution. Set BEAMZ_CUDA_MEMORY_POLICY to
            ``speed`` or ``capacity`` to override the default ``auto`` policy.
        backend : {"auto", "jax", "metal", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. ``auto`` can use native Metal on Apple Silicon,
            the optional CUDA runtime, or JAX.
        performance : bool, default=True
            Print JIT- and setup-free runtime and GCUPS after this segment finishes.
        schedule, expected_runs
            CUDA schedule and reuse hint follow :meth:`compile`. Explicit backend
            variants override the automatic schedule.
        progress_callback : callable, optional
            Called on the host with a :class:`RunProgress` after each completed
            chunk, independently of terminal progress output. Steps are
            counted from the start of the simulation, including on continuation.

        Returns
        -------
        SimulationRun
            A small owner containing durable ``results`` and the separate
            continuation ``state`` produced at the end of the segment.

        Raises
        ------
        ValueError
            If ``state.current_step`` is outside the time grid or ``num_steps`` is
            not positive and within the remaining number of timesteps.

        Examples
        --------
        Start a segmented run, then continue it:

        >>> first = sim.advance(num_steps=40)
        >>> second = sim.advance(state=first.state, num_steps=20)
        >>> int(second.state.current_step)
        60

        Branch safely from the same state; preservation is the default:

        >>> branch_a = sim.advance(state=first.state, num_steps=10)
        >>> branch_b = sim.advance(state=first.state, num_steps=10)

        Opt into buffer donation only for a state that will not be reused:

        >>> last = sim.advance(
        ...     state=second.state,
        ...     num_steps=10,
        ...     donate_state=True,
        ... )

        Notes
        -----
        Use :meth:`run` when final analysis data is all that is needed. ``run``
        executes the complete grid, returns :class:`SimulationResults` directly,
        and safely donates its private initial state. ``advance`` exists specifically
        for checkpointing, branching, streaming, and other continuation workflows.
        ``SimulationResults`` never contains continuation state.
        Native CUDA returns detached checkpoints and can reuse its resident buffers
        when continuing immediately from the latest checkpoint.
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
        """Execute the complete simulation and return immutable analysis results.

        Parameters
        ----------
        progress : bool, default=False
            Display JIT and execution progress in an interactive terminal.
            Leave disabled for complete native CUDA schedules without intermediate
            progress boundaries.
        store_full_materials : bool, default=False
            Retain the full material grid in result metadata. The default stores only
            material regions needed by configured analysis monitors.
        sharding : ShardingConfig or compatible value, optional
            Runtime device-sharding policy.
        backend : {"auto", "jax", "metal", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. ``cuda`` chooses the best compatible CUDA target.
            ``metal`` supports native 3D FP32 propagation, CPML, electric loss,
            graded spacing and field recordings on macOS. Periodic, dispersive
            and tensor simulations use a hybrid Metal/JAX path. Xcode Command
            Line Tools are required to compile the native bridge on first use.
        termination : AutoTermination, optional
            Bounded convergence policy. When supplied, BeamZ executes reusable
            chunks and may stop before the end of the time grid after sources are
            inactive and the requested field and monitor residuals stabilize.
        performance : bool, default=True
            Print JIT- and setup-free runtime and GCUPS after completion. Set to
            ``False`` to suppress reporting and timing instrumentation.
        schedule, expected_runs
            CUDA schedule and reuse hint follow :meth:`compile`. Explicit backend
            variants override the automatic schedule.
        progress_callback : callable, optional
            Called on the host with a :class:`RunProgress` after each completed
            chunk, independently of terminal progress output. With automatic
            termination, each event also carries the convergence diagnostics.

        Returns
        -------
        SimulationResults
            Detached monitor acquisitions, immutable simulation metadata, and source
            normalization information. No continuation state is attached.

        Examples
        --------
        >>> results = sim.run(progress=True)
        >>> field_data = results["fields"]

        Enable bounded automatic termination:

        >>> results = sim.run(termination=AutoTermination(chunk_steps=200))
        >>> results.termination.reason in {"converged", "time_limit"}
        True

        Limit elapsed execution time while retaining partial measurements:

        >>> results = sim.run(termination=AutoTermination(max_wall_time=600.0))

        The elapsed-time budget includes compilation and is checked between
        chunks. A time-limited run returns its acquired results with termination
        reason ``"wall_time_limit"``; finishing a chunk and constructing the result
        may take execution beyond the budget.

        Log each convergence check as it completes:

        >>> def report(p):
        ...     print(f"{p.step}/{p.total_steps} field_decay={p.field_decay}")
        >>> results = sim.run(termination=AutoTermination(), progress_callback=report)

        Notes
        -----
        This is the normal user-facing execution method. Compilation is automatic.
        Since the initial runtime state belongs only to this call and is not returned,
        BeamZ donates its buffers internally to reduce peak device memory.

        Use :meth:`advance` instead when execution must be split into segments or the
        final :class:`SimulationState` is required. Use :meth:`step` only for
        state-only single-timestep debugging.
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
        """Display the simulation layout using Matplotlib.

        Parameters
        ----------
        mode : str, default="auto"
            Compatibility parameter retained for older viewer calls. The static
            Matplotlib backend ignores it.
        open_browser : bool, default=True
            Compatibility parameter retained for older viewer calls. No browser is
            opened by the current backend.
        **kwargs : object
            Plot options accepted by :meth:`plot`. ``show`` defaults to ``True``.

        Returns
        -------
        tuple
            Matplotlib ``(figure, axes)`` objects.
        """
        # Route display through the plotting API while changing only the presentation flag.
        del mode, open_browser
        kwargs.setdefault("show", True)
        return self.plot(**kwargs)

    def view3d(self, **kwargs):
        """Create a static, 3D-oriented cross-section view.

        Parameters
        ----------
        **kwargs : object
            Cross-section and Matplotlib options forwarded to the plotting backend.
            ``show`` defaults to ``False``.

        Returns
        -------
        tuple
            Matplotlib figure and axes for the selected cross sections.

        Notes
        -----
        This method creates static notebook-friendly, antialiased geometry cross
        sections; it does not launch an interactive browser viewer. Pass
        ``categorical_cross_sections=False`` to inspect the rasterized material
        field instead of the design layout.
        """
        return _analysis_function("plotting", "view_simulation_3d")(self, **kwargs)

    def show3d(self, **kwargs):
        """Return the same static 3D-oriented view as :meth:`view3d`.

        Parameters
        ----------
        **kwargs : object
            Cross-section and Matplotlib options forwarded to :meth:`view3d`.

        Returns
        -------
        tuple
            Matplotlib figure and axes for the selected cross sections.

        Notes
        -----
        ``show3d`` is currently an alias and does not force interactive display.
        """
        # Route display through the plotting API while changing only the presentation flag.
        return self.view3d(**kwargs)
