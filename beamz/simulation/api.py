"""Public immutable simulation specification and convenience API."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from importlib import import_module
from time import perf_counter
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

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
from beamz.lattice import (
    grid_vector_to_physical_2d,
    in_plane_vector_2d,
    normalize_polarization_2d,
    physical_vector_to_grid_2d,
)
from beamz.simulation.compile import CompiledProgramKey as CompiledProgramKey
from beamz.simulation.compile import (
    _resolved_setup_device_context as _resolved_setup_device_context,
)
from beamz.simulation.compile import clear_program_cache, compile_program
from beamz.simulation.compile import compile_simulation as compile_simulation
from beamz.simulation.compile import simulation_memory_estimate as memory_estimate
from beamz.simulation.execute import (
    clear_execution_cache,
    execute_step,
    initial_program_state,
    run_simulation_program,
    run_simulation_with_progress,
    run_until_terminated,
)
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
from beamz.simulation.results import RunProgress
from beamz.simulation.results import SimulationResults as SimulationResults
from beamz.simulation.results import SimulationRun as SimulationRun

_MONITOR_TYPES = (FieldMonitor, FieldRecorder, FluxMonitor, ModeMonitor)
_MAX_MATERIAL_GRIDS = 4
_MATERIAL_GRID_CACHE = OrderedDict()


def _analysis_function(module: str, name: str):
    """Resolve analysis lazily so solver imports remain dependency-safe."""
    return getattr(import_module(f"beamz.analysis.{module}"), name)


def _design_depth(design) -> float:
    return float(design.depth)


def _design_domain(design):
    # Assemble extents in public x/y/z order rather than the z/y/x array-storage order.
    return (float(design.width), float(design.height), _design_depth(design))


def _design_is_3d(design) -> bool:
    return bool(design.is_3d)


def _normalize_domain(domain, size):
    # Collapse flexible public inputs here so internal code handles one validated representation.
    if domain is not None and size is not None and tuple(domain) != tuple(size):
        raise ValueError("Pass only one of domain=... or size=....")
    sim_size = size if domain is None else domain
    if sim_size is None:
        return None
    sim_size = tuple(float(v) for v in sim_size)
    if len(sim_size) == 2:
        sim_size = (sim_size[0], sim_size[1], 0.0)
    if len(sim_size) != 3:
        raise ValueError("Simulation size must be a 2D or 3D tuple.")
    return sim_size


def _structure_to_domain(structure, offset, domain_size):
    # Clip infinite boxes to the finite simulation domain before shifting centered geometry.
    if isinstance(structure, Box):
        if any(not np.isfinite(v) for v in structure.size):
            structure = Box(
                center=structure.center,
                size=tuple(
                    float(d) if not np.isfinite(s) else min(float(s), float(d))
                    for s, d in zip(structure.size, domain_size, strict=True)
                ),
                material=structure.material,
            )
        return structure.to_rectangle(offset=offset, material=structure.material)
    return structure.shift(*offset)


def _shift_device_to_domain(device, offset, *, plane_2d):
    # Simulation domains always use public xyz offsets. A 2D Gaussian source
    # intentionally stores only its in-plane position, so lower the offset at
    # this domain-normalization boundary rather than widening its standalone API.
    position = getattr(device, "position", None)
    if position is not None and len(position) == 2 and len(offset) == 3:
        offset = in_plane_vector_2d(offset, plane_2d)
    return device.shifted(offset)


def _normalize_plane_2d(plane) -> str:
    if not isinstance(plane, str):
        raise TypeError("plane_2d must be 'xy', 'yz', or 'xz'.")
    plane = plane.lower()
    if plane not in {"xy", "yz", "xz"}:
        raise ValueError("plane_2d must be 'xy', 'yz', or 'xz'.")
    return plane


def _time_from_run_time(time, run_time, grid_spec, resolution, dims):
    # Preserve an explicit time grid; otherwise derive a stable step and include the endpoint.
    if time is not None or run_time is None:
        return time
    spec = grid_spec
    if spec is None:
        representative = (
            resolution.minimum_spacing
            if hasattr(resolution, "minimum_spacing")
            else resolution
        )
        spec = GridSpec.uniform(representative)
    dt = spec.resolve_time_step(resolution, dims=dims)
    return np.arange(0.0, float(run_time) + 0.5 * dt, dt)


def _resolve_design_time_and_grid(
    design,
    *,
    grid_spec,
    resolution,
    time,
    run_time,
):
    # Compute and cache the authoritative setup value.
    use_realized_grid = grid_spec is not None and grid_spec.is_automatic
    if grid_spec is None:
        grid = _realize_uniform_grid(design, resolution)
    else:
        grid = grid_spec.realize(design)
        resolution = (
            grid.minimum_spacing if use_realized_grid else grid_spec._target_spacing()
        )
    dims = 3 if _design_is_3d(design) else 2
    time = _time_from_run_time(time, run_time, grid_spec, grid, dims)
    return resolution, grid, time, use_realized_grid


def _shift_grid_spec_to_domain(grid_spec, offset):
    """Translate public mesh constraints with their geometry and devices."""
    return replace(
        grid_spec,
        overrides=tuple(
            replace(
                item,
                center=tuple(
                    value + delta
                    for value, delta in zip(item.center, offset, strict=True)
                ),
            )
            for item in grid_spec.overrides
        ),
        snapping_points=tuple(
            tuple(
                None if value is None else value + delta
                for value, delta in zip(point, offset, strict=True)
            )
            for point in grid_spec.snapping_points
        ),
    )


def _prepare_design(design, *, domain, size, background, grid_spec, resolution, time, run_time, plane_2d):  # fmt: skip
    # 1. Resolve the optional domain/size alias. An already domain-based design can keep its coordinates and only needs grid/time normalization.
    sim_size = _normalize_domain(domain, size)
    if design is not None and not isinstance(design, Design):
        raise TypeError("Simulation design must be a canonical Design.")
    if design is not None and sim_size is None:
        resolution, grid, time, use_realized_grid = _resolve_design_time_and_grid(
            design,
            grid_spec=grid_spec,
            resolution=resolution,
            time=time,
            run_time=run_time,
        )
        return design, resolution, grid, time, (0.0, 0.0, 0.0), use_realized_grid
    if design is not None and not design._centered_coordinates:
        resolution, grid, time, use_realized_grid = _resolve_design_time_and_grid(
            design,
            grid_spec=grid_spec,
            resolution=resolution,
            time=time,
            run_time=run_time,
        )
        return design, resolution, grid, time, (0.0, 0.0, 0.0), use_realized_grid
    # 2. A centered-coordinate design or explicit size must be converted into Beamz's
    # positive-domain coordinate system; reject the request when neither form is present.
    if sim_size is None:
        raise ValueError("Simulation requires either design=... or domain=....")
    design_structures = list(design.structures) if design is not None else []
    source_structures = design_structures
    background = background or (
        design.background if design is not None else Material(1.0)
    )
    offset = (0.5 * sim_size[0], 0.5 * sim_size[1], 0.5 * sim_size[2])
    # 3. Rebuild the design at the requested domain size and translate every structure by the half-domain offset so its physical placement is preserved.
    new_design = Design(
        width=sim_size[0], height=sim_size[1], depth=sim_size[2], background=background
    )
    for structure in source_structures:
        new_design += _structure_to_domain(structure, offset, sim_size)
    if grid_spec is not None:
        # Mesh requests use the same public coordinates as geometry and devices.
        grid_spec = _shift_grid_spec_to_domain(grid_spec, offset)
    # 4. Resolve adaptive spacing from the rebuilt material set, derive the final time
    # grid, and return the offset needed to shift sources and monitors consistently.
    resolution, grid, time, use_realized_grid = _resolve_design_time_and_grid(
        new_design,
        grid_spec=grid_spec,
        resolution=resolution,
        time=time,
        run_time=run_time,
    )
    public_offset = (
        offset if new_design.is_3d else grid_vector_to_physical_2d(offset, plane_2d)
    )
    return new_design, resolution, grid, time, public_offset, use_realized_grid


def _prepare_material_grid(
    material_grid,
    *,
    design,
    domain,
    size,
    background,
    grid_spec,
    raster_options,
    time,
    run_time,
    plane_2d,
):
    """Create domain metadata for an already rasterized solver grid."""

    if not isinstance(material_grid, MaterialGrid):
        raise TypeError("Simulation material_grid must be a MaterialGrid.")
    if design is not None:
        raise ValueError("Pass either design=... or material_grid=..., not both.")
    if background is not None:
        raise ValueError("background cannot be combined with material_grid.")
    if grid_spec is not None:
        raise ValueError(
            "grid_spec cannot be combined with material_grid; the grid has "
            "already been rasterized."
        )
    if raster_options is not None:
        raise ValueError(
            "raster_options cannot be combined with material_grid; smoothing has "
            "already been applied."
        )

    assert material_grid.grid is not None
    inferred_size = (
        material_grid.grid.extent
        if len(material_grid.shape) == 3
        else (*material_grid.grid.extent[:2], 0.0)
    )
    requested_size = _normalize_domain(domain, size)
    if requested_size is not None and not np.allclose(
        requested_size,
        inferred_size,
        rtol=32.0 * np.finfo(float).eps,
        atol=0.0,
    ):
        raise ValueError(
            "Simulation domain/size must match the material_grid grid extents."
        )

    metadata_design = Design(
        width=inferred_size[0],
        height=inferred_size[1],
        depth=inferred_size[2],
        background=Material(1.0),
    )
    dimensions = 3 if len(material_grid.shape) == 3 else 2
    resolved_time = _time_from_run_time(
        time,
        run_time,
        None,
        material_grid.grid,
        dimensions,
    )
    origin = material_grid.grid.origin
    grid_offset = (-float(origin[0]), -float(origin[1]), -float(origin[2]))
    offset = (
        grid_offset
        if dimensions == 3
        else grid_vector_to_physical_2d(grid_offset, plane_2d)
    )
    return (
        metadata_design,
        material_grid.resolution,
        material_grid.grid,
        resolved_time,
        offset,
        False,
    )


def _resolved_raster_options(
    options, sources, *, boundaries=(), is_3d=True, plane_2d="xy"
):
    """Resolve source frequency and periodic raster topology from the simulation."""
    from beamz.design.raster import RasterOptions

    if options is None:
        options = RasterOptions()
    if not isinstance(options, RasterOptions):
        raise TypeError("raster_options must be RasterOptions or None.")
    if options.reference_frequency is None:
        frequencies = [
            getattr(getattr(s, "source_time", None), "freq0", None)
            for s in (() if sources is None else sources)
        ]
        positive = [
            float(f) for f in frequencies if f is not None and np.isfinite(f) and f > 0
        ]
        if positive:
            options = replace(options, reference_frequency=float(np.mean(positive)))
    storage_axes = periodic_storage_axes(boundaries, is_3d=is_3d, plane_2d=plane_2d)
    axes = "zyx" if is_3d else "yx"
    return replace(options, periodic_axes=tuple(axes[i] for i in sorted(storage_axes)))


def _rasterize_scene_for_simulation(
    scene,
    raster_grid,
    raster_options,
    polarization: Literal["tm", "te"],
    *,
    sources=None,
    boundaries=(),
    plane_2d="xy",
):
    """Convert an imported scene into the same solver grid used by Design."""

    from beamz.design.raster import Grid, Scene, rasterize

    if not isinstance(scene, Scene):
        raise TypeError("Simulation scene must be a raster Scene.")
    if not isinstance(raster_grid, Grid):
        raise TypeError("Simulation raster_grid must be a raster Grid.")
    dimensions = 2 if raster_grid.shape[2] == 1 else 3
    options = _resolved_raster_options(
        raster_options,
        sources,
        boundaries=boundaries,
        is_3d=dimensions == 3,
        plane_2d=plane_2d,
    )
    if dimensions == 3 and polarization != "tm":
        raise ValueError("polarization applies only to 2D simulations.")
    from beamz.design.dispersion import PoleResidue

    has_dispersion = any(isinstance(m, PoleResidue) for m in scene.materials)
    options = replace(
        options,
        components=(f"two_dimensional_{polarization}" if dimensions == 2 else "all"),
    )
    material_grid = MaterialGrid.from_raster_result(
        rasterize(scene, raster_grid, options=options, _for_solver=True),
        dimensions=dimensions,
        polarization=polarization,
        _owned_raster_arrays=True,
    )
    if has_dispersion:
        from beamz.design.raster.dispersion import rasterize_dispersion

        regions, interfaces = rasterize_dispersion(
            scene,
            raster_grid,
            kind="3d" if dimensions == 3 else "2d",
            polarization=polarization,
            quality=options.quality,
            resolution=material_grid.resolution,
            cache_directory=None,
            smoothing=options.smoothing,
            metal_smoothing=options.metal_smoothing,
            reference_frequency=options.reference_frequency,
            periodic_axes=options.periodic_axes,
        )
        material_grid = replace(
            material_grid, dispersion=regions, dispersion_interfaces=interfaces
        )
    from beamz.design.raster.dispersion import (
        has_tensor_dispersion,
        rasterize_tensor_dispersion,
    )

    if has_tensor_dispersion(scene):
        material_grid = replace(
            material_grid,
            tensor_dispersion=rasterize_tensor_dispersion(
                scene,
                raster_grid,
                kind="3d" if dimensions == 3 else "2d",
                polarization=polarization,
                quality=options.quality,
                resolution=material_grid.resolution,
                cache_directory=None,
                periodic_axes=options.periodic_axes,
            ),
        )
    return material_grid


def _setup_device_policy_label(policy) -> str:
    # An explicit argument overrides the environment; both become one normalized label later.
    return os.getenv("BEAMZ_SETUP_DEVICE", "auto") if policy is None else str(policy)


def _setup_device_context(policy, *, design, resolution):
    # Device selection affects setup allocation only; numerical compilation chooses separately.
    del design, resolution
    resolved = _setup_device_policy_label(policy)
    normalized = resolved.strip().lower()
    if normalized not in {
        "auto",
        "cpu",
        "host",
        "default",
        "device",
        "gpu",
        "accelerator",
    }:
        raise ValueError(f"setup_device must be one of 'auto', 'cpu', or 'default', got {policy!r}.")  # fmt: skip
    use_cpu = normalized in {"cpu", "host"} or (
        env_bool("BEAMZ_SETUP_CPU", False) and normalized == "auto"
    )
    if not use_cpu:
        return nullcontext(None), "default"
    try:
        import jax

        devices = jax.devices("cpu")
        return (
            (jax.default_device(devices[0]), "cpu")
            if devices
            else (nullcontext(None), "default")
        )
    except Exception:
        return nullcontext(None), "default"


def _normalize_devices(*, sources, monitors):
    def dedupe(devices, *, expected_types, kind):
        # Deduplicate by identity, not equality, because equal devices may be intentional repeats.
        seen, out = set(), []
        for device in devices:
            if type(device) not in expected_types:
                expected = ", ".join(cls.__name__ for cls in expected_types)
                raise TypeError(
                    f"Simulation {kind} must use canonical immutable device types "
                    f"({expected}); got {type(device).__name__}."
                )
            if id(device) not in seen:
                seen.add(id(device))
                out.append(device)
        return out

    # Normalize both collections through the same identity/type policy before name checks.
    sources = dedupe(sources, expected_types=CANONICAL_SOURCE_TYPES, kind="sources")
    monitors = dedupe(monitors, expected_types=_MONITOR_TYPES, kind="monitors")
    duplicates = sorted(
        {
            monitor.name
            for monitor in monitors
            if sum(m.name == monitor.name for m in monitors) > 1
        }
    )
    if duplicates:
        raise ValueError(f"Duplicate monitor names: {', '.join(duplicates)}.")
    return tuple(sources), tuple(monitors)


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
        polarization = normalize_polarization_2d(polarization)
        plane_2d = _normalize_plane_2d(plane_2d)
        if time is not None and run_time is not None:
            raise ValueError("Pass only one of time=... or run_time=....")
        resolution = positive_float(resolution, name="Simulation resolution")
        if run_time is not None:
            run_time = positive_float(run_time, name="run_time")
        if scene is not None or raster_grid is not None:
            if scene is None or raster_grid is None:
                raise ValueError("Pass scene and raster_grid together.")
            if design is not None or material_grid is not None:
                raise ValueError(
                    "Pass exactly one material source: design, material_grid, or scene."
                )
            if background is not None:
                raise ValueError("background cannot be combined with scene.")
            if grid_spec is not None:
                raise ValueError(
                    "grid_spec cannot be combined with scene; use raster_grid."
                )
            # Raster topology and boundary compilation must see the same input,
            # including when boundaries were supplied as a one-shot iterable.
            boundaries = normalize_boundaries(boundaries)
            material_grid = _rasterize_scene_for_simulation(
                scene,
                raster_grid,
                raster_options,
                polarization,
                sources=sources,
                boundaries=boundaries,
                plane_2d=plane_2d,
            )
            raster_options = None
        # 1. Normalize alternative domain, grid, and time forms into one concrete design;
        # this also returns any coordinate translation introduced by size-based domains.
        if material_grid is None:
            design, resolution, grid, time, offset, uses_realized_grid = (
                _prepare_design(
                    design=design,
                    domain=domain,
                    size=size,
                    background=background,
                    grid_spec=grid_spec,
                    resolution=resolution,
                    time=time,
                    run_time=run_time,
                    plane_2d=plane_2d,
                )
            )
        else:
            design, resolution, grid, time, offset, uses_realized_grid = (
                _prepare_material_grid(
                    material_grid,
                    design=design,
                    domain=domain,
                    size=size,
                    background=background,
                    grid_spec=grid_spec,
                    raster_options=raster_options,
                    time=time,
                    run_time=run_time,
                    plane_2d=plane_2d,
                )
            )
        # 2. Shift sources and monitors into the normalized domain coordinate system so their public positions remain physically unchanged.
        if offset != (0.0, 0.0, 0.0):
            sources = tuple(
                _shift_device_to_domain(s, offset, plane_2d=plane_2d)
                for s in (sources or ())
            )
            monitors = tuple(
                _shift_device_to_domain(m, offset, plane_2d=plane_2d)
                for m in (monitors or ())
            )

        # 3. Canonicalize devices, time, plane, and boundaries before resolving the setup
        # device; subsequent cache identity depends on these normalized values.
        is_3d = _design_is_3d(design)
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
        sources, monitors = _normalize_devices(
            sources=sources or (), monitors=monitors or ()
        )
        if normalize_source is not None:
            normalize_source = int(normalize_source)
            if normalize_source < 0:
                raise ValueError(
                    "normalize_source must be a non-negative index or None."
                )
            if sources and normalize_source >= len(sources):
                raise ValueError(
                    f"normalize_source={normalize_source} exceeds {len(sources)} sources."
                )
        time = _normalize_time(time)
        boundaries = normalize_boundaries(boundaries)
        validate_boundary_compatibility(boundaries, is_3d=is_3d, plane_2d=plane_2d)
        if raster_options is not None:
            from beamz.design.raster import RasterOptions

            if not isinstance(raster_options, RasterOptions):
                raise TypeError("raster_options must be RasterOptions or None.")
        setup_device_policy = _setup_device_policy_label(setup_device)
        _, setup_device_resolved = _setup_device_context(
            setup_device, design=design, resolution=resolution
        )
        # 4. Assign the fully normalized specification atomically through the frozen
        # dataclass escape hatch so no partially initialized simulation is observable.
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
        return _design_domain(self.design)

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
        return _design_is_3d(self.design)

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
        return (
            self.design,
            self.material_grid,
            self.sources,
            self.monitors,
            self.boundaries,
            self.resolution,
            self.grid,
            self.time,
            self.plane_2d,
            self.polarization,
            self.grid_spec,
            self.run_time,
            self.setup_device_policy,
            self.normalize_source,
            self.raster_options,
        )

    def __eq__(self, other):
        # Compare canonical cache tokens so array content, not object identity, defines equality.
        if not isinstance(other, Simulation):
            return NotImplemented
        return cache_token(self.canonical_spec()) == cache_token(other.canonical_spec())

    def __hash__(self):
        # Hash the same canonical specification used by equality to preserve the hash contract.
        return hash(cache_token(self.canonical_spec()))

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
        # Reject unknown replacement keys before reconstructing through the canonical constructor.
        allowed = {
            "design",
            "material_grid",
            "sources",
            "monitors",
            "boundaries",
            "resolution",
            "time",
            "plane_2d",
            "polarization",
            "grid_spec",
            "run_time",
            "setup_device",
            "normalize_source",
            "raster_options",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise TypeError(
                f"Unknown Simulation field(s): {', '.join(sorted(unknown))}."
            )
        # 2. Preserve the existing coordinate translation unless the design itself changes; replacement devices must be shifted into that normalized domain.
        material_source_changed = "design" in changes or "material_grid" in changes
        offset = (0.0, 0.0, 0.0) if material_source_changed else self.coordinate_offset
        if offset != (0.0, 0.0, 0.0):
            for name in ("sources", "monitors"):
                if name in changes:
                    changes[name] = tuple(
                        _shift_device_to_domain(value, offset, plane_2d=self.plane_2d)
                        for value in changes[name] or ()
                    )
        # 3. Start from the current public specification and overlay validated changes so omitted values retain their normalized forms.
        values = {
            "design": None if self.material_grid is not None else self.design,
            "material_grid": self.material_grid,
            "sources": self.sources,
            "monitors": self.monitors,
            "boundaries": self.boundaries,
            "resolution": self.resolution,
            "time": self.time,
            "plane_2d": self.plane_2d,
            "polarization": self.polarization,
            "grid_spec": self.grid_spec,
            "run_time": self.run_time,
            "setup_device": self.setup_device_policy,
            "normalize_source": self.normalize_source,
            "raster_options": self.raster_options,
        }
        values.update(changes)
        if "design" in changes and "material_grid" not in changes:
            values["material_grid"] = None
        if "material_grid" in changes and "design" not in changes:
            values["design"] = None
            if changes["material_grid"] is not None and "raster_options" not in changes:
                values["raster_options"] = None
        if self.material_grid is not None:
            inverse_offset = tuple(-value for value in self.coordinate_offset)
            for name in ("sources", "monitors"):
                if material_source_changed and name in changes:
                    continue
                values[name] = tuple(
                    _shift_device_to_domain(
                        value, inverse_offset, plane_2d=self.plane_2d
                    )
                    for value in values[name] or ()
                )
        # 4. Keep the two mutually exclusive time specifications mutually
        # exclusive during reconstruction. A simulation originally created from
        # run_time must regenerate its time grid when other fields change (for
        # example, resolution can change dt). An explicit replacement time grid
        # takes precedence over the stored run_time convenience specification.
        if "time" in changes and "run_time" not in changes:
            values["run_time"] = None
        elif "time" not in changes and (
            "run_time" in changes or self.run_time is not None
        ):
            values["time"] = None
        public_grid_spec = values["grid_spec"]
        if (
            self.material_grid is None
            and not material_source_changed
            and public_grid_spec is not None
            and offset != (0.0, 0.0, 0.0)
        ):
            # The retained design is already in domain coordinates, while mesh
            # requests remain in public coordinates, just like replacement devices.
            grid_offset = (
                offset
                if self.is_3d
                else physical_vector_to_grid_2d(offset, self.plane_2d)
            )
            values["grid_spec"] = _shift_grid_spec_to_domain(
                public_grid_spec, grid_offset
            )
        result = type(self)(**values)
        # Keep constraints public so subsequent copies translate them exactly once.
        object.__setattr__(result, "grid_spec", public_grid_spec)
        if self.material_grid is None and not material_source_changed:
            preserved_offset = offset
            target_plane = str(values["plane_2d"])
            if not self.is_3d and target_plane != self.plane_2d:
                preserved_offset = grid_vector_to_physical_2d(
                    physical_vector_to_grid_2d(offset, self.plane_2d), target_plane
                )
            object.__setattr__(result, "coordinate_offset", preserved_offset)
        return result

    @trace_preparation("material_grid")
    def _material_grid(self, *, progress: bool = False):
        """Return Design's immutable cell-centered material raster."""
        if self.material_grid is not None:
            return self.material_grid
        token = self._material_grid_token()
        cached = _MATERIAL_GRID_CACHE.get(token)
        if cached is None:
            options = _resolved_raster_options(
                self.raster_options,
                self.sources,
                boundaries=self.boundaries,
                is_3d=self.is_3d,
                plane_2d=self.plane_2d,
            )
            raster_kwargs = {
                "quality": options.quality,
                "smoothing": options.smoothing,
                "metal_smoothing": options.metal_smoothing,
                "reference_frequency": options.reference_frequency,
                "periodic_axes": options.periodic_axes,
            }
            with _resolved_setup_device_context(self.setup_device_resolved):
                cached = build_material_grid(
                    self.design,
                    self.grid if self._uses_realized_grid else self.resolution,
                    progress=progress,
                    polarization=self.polarization,
                    **raster_kwargs,
                )
            _MATERIAL_GRID_CACHE[token] = cached
            if len(_MATERIAL_GRID_CACHE) > _MAX_MATERIAL_GRIDS:
                _MATERIAL_GRID_CACHE.popitem(last=False)
        else:
            _MATERIAL_GRID_CACHE.move_to_end(token)
        return cached

    def _window_raster_grid(self):
        """Full design-frame 3D grid for window rasterization, or ``None``.

        ``None`` means the full raster is required: 2D or a supplied material grid.
        """
        from beamz.design.raster.integration import _cell_count

        if not self.is_3d or self.material_grid is not None:
            return None
        if self._uses_realized_grid:
            return self.grid
        spacing = float(self.resolution)
        nx, ny, nz = (
            _cell_count(extent, spacing)
            for extent in (self.design.width, self.design.height, self.design.depth)
        )
        return RectilinearGrid.uniform(
            (0.0, 0.0, 0.0), (nx * spacing, ny * spacing, nz * spacing), (nx, ny, nz)
        )

    def _material_window(self, grid, axis: str, start: int, stop: int):
        """Rasterize cells ``[start, stop)`` along ``axis`` with full transverse extent.

        ``grid`` comes from ``_window_raster_grid``. Returns ``(materials,
        origin_zyx)`` without allocating whole-domain arrays; cells away from
        the cropped faces equal the full raster's. ``None`` for dispersive designs.
        """
        from beamz.design.raster.integration import _rasterize_design_window

        position = {"z": 0, "y": 1, "x": 2}[axis]
        shape = grid.shape_zyx
        start_zyx = tuple(
            max(0, int(start)) if index == position else 0 for index in range(3)
        )
        stop_zyx = tuple(
            min(count, int(stop)) if index == position else count
            for index, count in enumerate(shape)
        )
        options = _resolved_raster_options(
            self.raster_options,
            self.sources,
            boundaries=self.boundaries,
            is_3d=self.is_3d,
            plane_2d=self.plane_2d,
        )
        with _resolved_setup_device_context(self.setup_device_resolved):
            materials = _rasterize_design_window(
                self.design,
                grid,
                (start_zyx[0], start_zyx[1], start_zyx[2]),
                (stop_zyx[0], stop_zyx[1], stop_zyx[2]),
                quality=options.quality,
                smoothing=options.smoothing,
                metal_smoothing=options.metal_smoothing,
                reference_frequency=options.reference_frequency,
                periodic_axes=options.periodic_axes,
                polarization=self.polarization or "tm",
            )
        return None if materials is None else (materials, start_zyx)

    def _material_grid_token(self):
        """Hash only values that change Design's cell-centered raster."""
        if self.material_grid is not None:
            return cache_token(self.material_grid)
        design = self.design
        return cache_token(
            (
                self.resolution,
                self.grid,
                design.width,
                design.height,
                design.depth,
                design.background,
                design.structures,
                _resolved_raster_options(
                    self.raster_options,
                    self.sources,
                    boundaries=self.boundaries,
                    is_3d=self.is_3d,
                    plane_2d=self.plane_2d,
                ),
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
        backend : {"auto", "jax", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. ``auto`` uses the optional CUDA extension when it is
            compatible and otherwise retains the JAX implementation. ``cuda_mstep``
            explicitly selects the experimental two-step CUDA scheduler.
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
        # Advance explicit state without mutating the immutable Simulation specification.
        current_step = 0 if state is None else int(state.current_step)
        if current_step >= self.num_steps:
            assert state is not None
            return state
        from beamz.simulation.cuda.engine._contracts import _StateContract
        from beamz.simulation.cuda.engine._runtime import _clear, _dispatch
        from beamz.simulation.cuda.mstep.schedule import normalize_expected_runs

        expected_runs = normalize_expected_runs(expected_runs)
        contract = _StateContract(
            self.num_steps,
            current_step,
            1,
            "private" if state is None else "donated" if donate_state else "preserved",
        )
        native_state, _ = _dispatch(
            self,
            backend=backend,
            schedule=schedule,
            performance=False,
            segment=contract,
            state=state,
            state_only=True,
        )
        if native_state is not None:
            return native_state
        _clear(self)
        program = self.compile(
            num_steps=1, backend=backend, schedule=schedule, expected_runs=expected_runs
        )
        if state is None:
            state = SimulationState.initial(program.grid, t=float(self.time[0]))
        return execute_step(
            program,
            state,
            monitor_steps=max(1, self.num_steps - current_step),
            donate_state=bool(donate_state),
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
        # 1. Resolve Design's material raster; numerical boundary lowering belongs to compile.py.
        from beamz.simulation.cuda.mstep.schedule import normalize_schedule_request

        cuda_schedule, expected_runs = normalize_schedule_request(
            backend, schedule, expected_runs
        )
        material_grid = self._material_grid(progress=progress)
        requested_steps = int(self.num_steps if num_steps is None else num_steps)
        # 2. Snapshot grid, run, and domain controls into immutable value objects, then
        # attach normalized sources, monitors, boundaries, and sharding configuration.
        return SimulationRequest(
            RunSpec(
                dt=float(self.dt),
                num_steps=requested_steps,
                total_steps=int(self.num_steps),
                t0=float(np.ravel(np.asarray(self.time, dtype=float))[0]),
                loop_kind=str(loop_kind),
                source_single_slab_dense=bool(source_single_slab_dense),
                backend=str(backend),
                cuda_schedule=cuda_schedule,
                cuda_expected_runs=expected_runs,
                sharding=sharding,
            ),
            DomainSpec(
                tuple(float(v) for v in self.size),  # type: ignore[arg-type]
                bool(self.is_3d),
                str(self.plane_2d),
                self.coordinate_offset,
                self.polarization,
            ),
            material_grid,
            tuple(self.sources),
            tuple(self.monitors),
            tuple(self.boundaries),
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
        backend : {"auto", "jax", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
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
        self, *, num_steps=None, backend="auto", checkpoint_interval=None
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
            Select native CUDA autodiff when supported, or use JAX. Set
            "jax" or "cuda" to select a backend explicitly.
        checkpoint_interval : int or None, optional
            Steps per retained checkpoint. None balances boundary and replay
            storage for CUDA and selects sqrt(T) for JAX. Zero disables chunking.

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
            backend_resolver=_resolve_differentiable_backend,
            setup_context_factory=_resolved_setup_device_context,
            compile_factory=compile_simulation,
        )
        return DifferentiableSimulation(
            program, t0=float(self.time[0]), checkpoint_interval=checkpoint_interval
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
            program,
            state,
            monitor_steps=max(1, int(program.config.num_steps)),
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
        backend : {"auto", "jax", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. ``auto`` preserves JAX as the fallback when the
            optional CUDA runtime is not installed.
        performance : bool, default=True
            Print JIT- and setup-free runtime and GCUPS after this segment finishes.
        schedule : {"auto", "streamed", "mstep"}, optional
            CUDA execution schedule. The default freezes a deterministic plan
            from workload, device and memory budget. ``streamed`` forces ordinary
            execution; ``mstep`` requests temporal execution. Compatibility
            backend names remain explicit schedule overrides.
        expected_runs : int, default=1
            Expected executions reusing an interoperability program. Native CUDA
            plans are independent of this hint and never execute timing trials.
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
        from beamz.simulation.cuda.engine._contracts import _StateContract

        wall_start = perf_counter() if progress_callback is not None else None
        current_step = 0 if state is None else int(state.current_step)
        if not 0 <= current_step <= self.num_steps:
            raise ValueError("state.current_step is outside the simulation time grid.")
        remaining = self.num_steps - current_step
        steps = remaining if num_steps is None else int(num_steps)
        contract = _StateContract(
            self.num_steps,
            current_step,
            steps,
            "private" if state is None else "donated" if donate_state else "preserved",
        )
        from beamz.simulation.backend import normalize_backend
        from beamz.simulation.cuda.engine._runtime import _dispatch
        from beamz.simulation.cuda.mstep.schedule import normalize_schedule_request

        _, expected_runs = normalize_schedule_request(
            normalize_backend(backend), schedule, expected_runs
        )
        sharding_interop = False
        if sharding is not None:
            from beamz.simulation.cuda.runtime.native_sharding import _try_sharded_run

            native_run, sharding_interop = _try_sharded_run(
                self,
                sharding,
                backend=backend,
                schedule=schedule,
                termination=None,
                wall_start=wall_start,
                progress_callback=progress_callback,
                progress=bool(progress),
                store_full_materials=bool(store_full_materials),
                performance=bool(performance),
                segment=contract,
                state=state,
            )
            if native_run is not None:
                return native_run
        native_run, plan = _dispatch(
            self,
            backend=backend,
            schedule=schedule,
            progress=bool(progress),
            store_full_materials=bool(store_full_materials),
            performance=bool(performance),
            interop_reason="sharded execution uses the CUDA interoperability binding"
            if sharding_interop
            else "",
            segment=contract,
            state=state,
            _wall_start=wall_start,
            progress_callback=progress_callback,
        )
        if native_run is not None:
            return native_run
        return self._advance_interop(
            contract=contract,
            state=state,
            progress=progress,
            store_full_materials=store_full_materials,
            sharding=sharding,
            donate_state=donate_state,
            backend=backend,
            schedule=schedule,
            expected_runs=expected_runs,
            performance=performance,
            dispatch_reason=plan.reason,
            progress_callback=progress_callback,
            wall_start=wall_start,
        )

    def _advance_interop(
        self,
        *,
        contract=None,
        state=None,
        progress=False,
        store_full_materials=False,
        sharding=None,
        donate_state=False,
        backend="auto",
        schedule=None,
        expected_runs=1,
        performance=True,
        dispatch_reason="",
        progress_callback=None,
        wall_start=None,
    ) -> SimulationRun:
        from beamz.simulation.cuda.engine._contracts import _StateContract
        from beamz.simulation.cuda.engine._runtime import _clear

        if contract is None:
            contract = _StateContract(self.num_steps, steps=self.num_steps)
        steps = contract.steps
        remaining = contract.total_steps - contract.initial_step
        _clear(self)
        if progress or progress_callback is not None:
            run = run_simulation_with_progress(
                self,
                state,
                num_steps=steps,
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs,
                store_full_materials=bool(store_full_materials),
                monitor_steps=remaining,
                donate_state=bool(donate_state),
                performance=bool(performance),
                report_performance=bool(performance),
                show_progress=bool(progress),
                _wall_start=wall_start,
                progress_callback=progress_callback,
            )

        else:
            program = self.compile(
                num_steps=steps,
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs,
                progress=False,
            )
            if state is None:
                state = initial_program_state(
                    program,
                    t=float(self.time[0]),
                    current_step=0,
                    monitor_steps=remaining,
                )
            run = run_simulation_program(
                self,
                program,
                state,
                progress=False,
                store_full_materials=bool(store_full_materials),
                monitor_steps=remaining,
                donate_state=bool(donate_state),
                performance=bool(performance),
                report_performance=bool(performance),
            )
        object.__setattr__(
            run.results,
            "_cuda_plan",
            MappingProxyType(
                {
                    **dict(run.results.cuda_plan),
                    **({"reason": dispatch_reason} if dispatch_reason else {}),
                    "state_ownership": contract.ownership,
                    "initial_step": contract.initial_step,
                    "final_step": contract._stop,
                }
            ),
        )
        return run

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
        backend : {"auto", "jax", "cuda", "cuda_streamed", "cuda_mstep"}, default="auto"
            Execution policy. ``cuda`` chooses the best compatible CUDA target.
        termination : AutoTermination, optional
            Bounded convergence policy. When supplied, BeamZ executes reusable
            chunks and may stop before the end of the time grid after sources are
            inactive and the requested field and monitor residuals stabilize.
        performance : bool, default=True
            Print JIT- and setup-free runtime and GCUPS after completion. Set to
            ``False`` to suppress reporting and timing instrumentation.
        schedule : {"auto", "streamed", "mstep"}, optional
            CUDA execution schedule. The default freezes a deterministic plan
            from workload, device and memory budget. ``streamed`` forces ordinary
            execution; ``mstep`` requests temporal execution. Compatibility
            backend names remain explicit schedule overrides.
        expected_runs : int, default=1
            Expected executions reusing an interoperability program. Native CUDA
            plans are independent of this hint and never execute timing trials.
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
        from beamz.simulation import execute
        from beamz.simulation.cuda.engine._runtime import _dispatch
        from beamz.simulation.cuda.mstep.schedule import normalize_expected_runs

        expected_runs = normalize_expected_runs(expected_runs)
        wall_start = (
            execute.perf_counter()
            if termination is not None or progress_callback is not None
            else None
        )
        sharding_interop = False
        if sharding is not None:
            from beamz.simulation.cuda.runtime.native_sharding import _try_sharded_run

            sharded_result, sharding_interop = _try_sharded_run(
                self,
                sharding,
                backend=backend,
                schedule=schedule,
                termination=termination,
                wall_start=wall_start,
                progress_callback=progress_callback,
                progress=bool(progress),
                store_full_materials=bool(store_full_materials),
                performance=bool(performance),
            )
            if sharded_result is not None:
                return sharded_result
        native_result, cuda_plan = _dispatch(
            self,
            backend=backend,
            schedule=schedule,
            progress=bool(progress),
            store_full_materials=bool(store_full_materials),
            performance=bool(performance),
            termination=termination,
            _wall_start=wall_start,
            progress_callback=progress_callback,
            interop_reason="sharded execution uses the CUDA interoperability binding"
            if sharding_interop
            else "",
        )
        if native_result is not None:
            return native_result
        if termination is not None:
            result = run_until_terminated(
                self,
                termination,
                progress=bool(progress),
                store_full_materials=bool(store_full_materials),
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs,
                performance=bool(performance),
                _wall_start=wall_start,
                progress_callback=progress_callback,
            )
        else:
            result = self._advance_interop(
                progress=bool(progress),
                store_full_materials=bool(store_full_materials),
                sharding=sharding,
                backend=backend,
                schedule=schedule,
                expected_runs=expected_runs,
                donate_state=True,
                performance=bool(performance),
                progress_callback=progress_callback,
                wall_start=wall_start,
            ).results
        object.__setattr__(
            result,
            "_cuda_plan",
            MappingProxyType({**dict(result.cuda_plan), "reason": cuda_plan.reason}),
        )
        return result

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
