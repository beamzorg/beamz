"""Run diagnostics, material snapshots and metadata retained for analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib import import_module
from types import MappingProxyType
from typing import Any

import numpy as np

from beamz import lattice
from beamz._cache_tokens import cache_token
from beamz._helpers import positive_float
from beamz.design.grid import RectilinearGrid
from beamz.devices._immutable import _convert, immutable_snapshot, readonly_array
from beamz.devices._placement import (
    snap_axis_aligned_line_region_grid,
    snap_rectilinear_cell_center,
)
from beamz.devices.monitors.monitors import _Monitor
from beamz.simulation.model import CompiledGrid


def _member(owner: Any, name: str, expected: type, *, optional: bool = False) -> None:
    value = getattr(owner, name)
    if not isinstance(value, expected) and not (optional and value is None):
        label = f"a {expected.__name__} or None" if optional else expected.__name__
        raise TypeError(f"{type(owner).__name__}.{name} must be {label}.")


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def _counts(owner: Any, *names: str, positive: bool = False) -> None:
    for name in names:
        value = getattr(owner, name)
        if (
            isinstance(value, (bool, np.bool_))
            or int(value) != value
            or int(value) < int(positive)
        ):
            kind = "positive" if positive else "non-negative"
            raise ValueError(f"{type(owner).__name__}.{name} must be a {kind} integer.")
        object.__setattr__(owner, name, int(value))


@dataclass(frozen=True, slots=True)
class SimulationPerformance:
    """JIT- and setup-free execution statistics for one simulation run.

    ``runtime_s`` measures only the ready compiled executable, from dispatch until
    its device work completes. Plan construction, JIT compilation, runtime setup,
    and result decoding are excluded.
    """

    runtime_s: float
    cells: int
    steps: int

    def __post_init__(self) -> None:
        runtime_s = positive_float(
            float(self.runtime_s), name="SimulationPerformance.runtime_s"
        )
        _counts(self, "cells", "steps", positive=True)
        object.__setattr__(self, "runtime_s", runtime_s)

    @property
    def gcups(self) -> float:
        """Billions of cell updates per second for this run."""
        return self.cells * self.steps / self.runtime_s / 1e9


@dataclass(frozen=True, slots=True)
class RunTermination:
    """Describe why a bounded simulation run stopped and its final residuals.

    Attributes
    ----------
    reason : {"converged", "time_limit", "wall_time_limit", "nonfinite", "diverged"}
        Terminal condition reached by the execution controller.
    steps : int
        Number of timesteps executed.
    time : float
        Physical time of the final runtime state, in seconds.
    converged : bool
        Whether every applicable convergence criterion passed.
    field_decay, monitor_change, source_decay : float or None
        Final normalized field-energy, monitor-change, and remaining-source residuals.
    energy, peak_energy, max_field : float or None
        Final integrated energy, recorded peak energy, and maximum absolute field.
    consecutive_checks : int
        Number of successful checks accumulated at termination.
    """

    reason: str
    steps: int
    time: float
    converged: bool
    field_decay: float | None = None
    monitor_change: float | None = None
    source_decay: float | None = None
    energy: float | None = None
    peak_energy: float | None = None
    max_field: float | None = None
    consecutive_checks: int = 0

    def __post_init__(self) -> None:
        reasons = {
            "converged",
            "time_limit",
            "wall_time_limit",
            "nonfinite",
            "diverged",
        }
        reason = str(self.reason)
        if reason not in reasons:
            raise ValueError(f"RunTermination.reason must be one of {sorted(reasons)}.")
        object.__setattr__(self, "reason", reason)
        _counts(self, "steps", "consecutive_checks")
        time = float(self.time)
        if not np.isfinite(time):
            raise ValueError("RunTermination.time must be finite.")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "converged", bool(self.converged))
        _convert(
            self,
            _optional_float,
            "field_decay",
            "monitor_change",
            "source_decay",
            "energy",
            "peak_energy",
            "max_field",
        )


@dataclass(frozen=True, slots=True)
class RunProgress:
    """Describe execution progress after one completed chunk of timesteps.

    Instances are passed to the ``progress_callback`` of :meth:`Simulation.run`
    and :meth:`Simulation.advance`. They are created on the host after the
    chunk has finished on the device, so ``step`` counts completed timesteps.
    With automatic termination, the final event's diagnostics match the
    termination report.

    Attributes
    ----------
    step : int
        Absolute number of timesteps completed.
    total_steps : int
        Final timestep of this call. Under automatic termination this is the
        time-grid upper bound; the run may stop earlier.
    time : float
        Physical time of the runtime state, in seconds.
    elapsed : float
        Wall time since the call started, in seconds, including compilation.
    field_decay, monitor_change, source_decay : float or None
        Latest convergence residuals. A nonfinite chunk retains the previous
        residual values, if available. They are ``None`` for
        runs without automatic termination; ``monitor_change`` is also ``None``
        before a second check or when no monitor criterion applies.
    energy : float or None
        Integrated electromagnetic energy after this chunk.
    consecutive_checks : int
        Successful convergence checks accumulated so far.
    """

    step: int
    total_steps: int
    time: float
    elapsed: float
    field_decay: float | None = None
    monitor_change: float | None = None
    source_decay: float | None = None
    energy: float | None = None
    consecutive_checks: int = 0

    @property
    def fraction(self) -> float:
        """Completed fraction of ``total_steps``."""
        return self.step / max(self.total_steps, 1)


def _analysis_function(module: str, name: str):
    """Resolve analysis lazily so result values do not import it eagerly."""
    return getattr(import_module(f"beamz.analysis.{module}"), name)


@dataclass(frozen=True, slots=True)
class MaterialRegion:
    """Detached material neighborhood retained for deferred analysis.

    Tensor and Yee coefficients preserve the material model used by mode sources
    and propagation. Rebuilding them from scalar permittivity loses interface
    smoothing and anisotropy. All arrays use the same global ``origin``; Yee
    arrays may include an extra upper sample for node-aligned components.
    """

    permittivity: np.ndarray
    permeability: np.ndarray
    origin: tuple[int, ...]
    full_shape: tuple[int, ...]
    material_tensors: Mapping[str, np.ndarray] = field(default_factory=dict)
    yee_materials: Mapping[str, np.ndarray] = field(default_factory=dict)
    yee_tensors: Mapping[str, np.ndarray] = field(default_factory=dict)
    # Present when the region reaches tensor-pole media: modal analysis must
    # then see eps_inf + Re chi(f) (and mu_inf + Re chi_m(f)) at each monitor
    # frequency.
    dispersion_folding: Any = None
    # Packed permeability on H supports (mu_hx, mu_hy, mu_hz, with the upper
    # node sample) and at cell centers (mu_cell); empty when mu=1 everywhere.
    magnetic_tensors: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        _convert(self, readonly_array, "permittivity", "permeability")
        _convert(self, _shape, "origin", "full_shape")
        _convert(
            self,
            immutable_snapshot,
            "material_tensors",
            "yee_materials",
            "yee_tensors",
            "magnetic_tensors",
        )

    def at_frequency(self, frequency: float) -> MaterialRegion:
        """Return the static region a CW mode solve at ``frequency`` sees."""
        if self.dispersion_folding is None:
            return self
        folded = self.dispersion_folding.fold(frequency)
        support = folded["yee_materials"]
        return replace(
            self,
            dispersion_folding=None,
            permittivity=folded["permittivity"],
            permeability=folded.get("permeability", self.permeability),
            material_tensors={
                k: folded.get(k, v) if k in ("epsilon", "mu") else v
                for k, v in self.material_tensors.items()
            },
            yee_materials={k: support.get(k, v) for k, v in self.yee_materials.items()},
            yee_tensors={**self.yee_tensors, **folded["yee_tensors"]},
            magnetic_tensors={
                **self.magnetic_tensors,
                **folded.get("magnetic_tensors", {}),
            },
        )


def _shape(values) -> tuple[int, ...]:
    return tuple(map(int, values))


def _snapshot_material_region(runtime_fields, crop=None, origin=None):
    """Keep the coefficients used by the source's 3D mode solve, including halos."""
    eps, mu = runtime_fields.permittivity, runtime_fields.permeability
    grid = runtime_fields.material_grid
    window = lattice._YeeWindow((slice(None),) * eps.ndim if crop is None else crop)
    crop, supports = window.cells, window.nodes
    tensors, yee = {}, {}
    if eps.ndim in (2, 3):
        tensors = window.packed(
            {key: grid.tensors[key] for key in ("epsilon", "mu") if key in grid.tensors}
        )
        if grid.uses_direct_yee_materials:
            yee = {
                k: np.asarray(v[supports])
                for k, v in grid.yee_materials.items()
                if k.startswith(("eps_", "mu_h"))
            }
    folding = None
    if getattr(grid, "tensor_dispersion", ()):
        from beamz.design.material_views import DispersionFolding, _media_in, foldable

        if any(foldable(medium) for medium, _ in _media_in(grid, crop)):
            folding = DispersionFolding.from_material_grid(grid).crop(crop, supports)
    return MaterialRegion(
        eps[crop],
        np.asarray(mu) if np.ndim(mu) == 0 else mu[crop],
        window.origin if origin is None else origin,
        eps.shape,
        material_tensors=tensors,
        yee_materials=yee,
        yee_tensors=window.packed(grid.yee_tensors),
        dispersion_folding=folding,
        magnetic_tensors=window.packed(getattr(grid, "magnetic_tensors", {})),
    )


def material_region_for_monitor(
    simulation, monitor: _Monitor, *, runtime_fields, cache=None
):
    """Return a compact material neighborhood around a DFT monitor plane."""
    if monitor.freqs.size == 0:
        return None
    axis = monitor.plane_normal
    permittivity = runtime_fields.permittivity
    grid = runtime_fields.geometry
    if permittivity.ndim == 3:
        dim = "zyx".index(axis)
        plane, _ = snap_rectilinear_cell_center(
            monitor.plane_position, grid.axis_edges(axis)
        )
    elif permittivity.ndim == 2:
        start, end = monitor.start, monitor.end
        snapped = snap_axis_aligned_line_region_grid(start, end, grid)
        if snapped is None:
            return None
        tangent = next(iter(snapped.intervals.values()))
        if tangent.stop <= tangent.start:
            return None
        if axis not in {"x", "y"}:
            axis = "x" if abs(end[0] - start[0]) <= abs(end[1] - start[1]) else "y"
        dim = 1 if axis == "x" else 0
        plane = (
            snapped.plane_index
            if axis == snapped.normal_axis
            else round((tangent.start + tangent.stop - 1) / 2)
        )
    else:
        return None

    from beamz.devices.modes.spatial.plane import TENSOR_MODE_NORMAL_HALO

    count = permittivity.shape[dim]
    plane = int(np.clip(plane, 0, count - 1))
    material = runtime_fields.material_grid
    radius = 2
    if material.yee_tensors or getattr(material, "magnetic_tensors", None):
        radius += TENSOR_MODE_NORMAL_HALO
    start, stop = max(0, plane - radius), min(count, plane + radius + 1)
    key = dim, start, stop
    if cache is not None and key in cache:
        return cache[key]
    crop = [slice(None)] * permittivity.ndim
    crop[dim] = slice(start, stop)
    region = _snapshot_material_region(runtime_fields, tuple(crop))
    if cache is not None:
        cache[key] = region
    return region


@dataclass(frozen=True, slots=True)
class FieldMetadata:
    """Describe stored field-array shapes and optional material data.

    Attributes
    ----------
    grid_shape : tuple of int
        Shape of the cell-centered material grid in canonical storage order.
    component_shapes : mapping of str to tuple of int
        Public ``Ex`` through ``Hz`` component shapes.
    materials : MaterialRegion or None
        Optional immutable material snapshot retained for analysis.
    """

    grid_shape: tuple[int, ...]
    component_shapes: Mapping[str, tuple[int, ...]]
    materials: MaterialRegion | None = None

    def __post_init__(self):
        _member(self, "materials", MaterialRegion, optional=True)
        if not isinstance(self.component_shapes, Mapping):
            raise TypeError("FieldMetadata.component_shapes must be a mapping.")
        shapes = {
            str(name): _shape(shape) for name, shape in self.component_shapes.items()
        }
        object.__setattr__(self, "grid_shape", _shape(self.grid_shape))
        object.__setattr__(self, "component_shapes", MappingProxyType(shapes))

    @property
    def permittivity(self):
        """Return stored relative permittivity, if available.

        Returns
        -------
        numpy.ndarray or None
            Read-only material-region permittivity, or ``None`` when material data
            was not retained.
        """
        return None if self.materials is None else self.materials.permittivity

    @property
    def permeability(self):
        """Return stored relative permeability, if available.

        Returns
        -------
        numpy.ndarray or None
            Read-only material-region permeability, or ``None`` when material data
            was not retained.
        """
        return None if self.materials is None else self.materials.permeability


@dataclass(frozen=True, slots=True, eq=False)
class SimulationMetadata:
    """Store compact immutable context required to analyze results.

    Attributes
    ----------
    dt, resolution : float
        Simulation timestep in seconds and spatial cell size in metres.
    is_3d : bool
        Whether the source simulation used a three-dimensional lattice.
    plane_2d : {"xy", "xz", "yz"}
        Physical plane represented by two-dimensional field arrays.
    polarization_2d : {"tm", "te"}
        Polarization used to interpret two-dimensional field arrays.
    coordinate_offset : tuple of float
        Translation added to public coordinates to obtain solver-local coordinates.
    time : numpy.ndarray
        Complete immutable simulation time grid in seconds.
    width, height, depth : float
        Domain extents in metres.
    fields : FieldMetadata
        Field shapes and optional material information.
    grid : RectilinearGrid, optional
        Exact physical grid used by the simulation. Older manually constructed
        metadata may omit it and fall back to ``resolution``.

    Notes
    -----
    Metadata intentionally contains values needed for interpretation rather than a
    reference to the originating ``Simulation``. Results therefore remain usable
    after the simulation object is deleted.
    """

    dt: float
    resolution: float
    is_3d: bool
    plane_2d: str
    coordinate_offset: tuple[float, float, float]
    time: np.ndarray
    width: float
    height: float
    depth: float
    fields: FieldMetadata
    polarization_2d: str = "tm"
    grid: RectilinearGrid | None = None

    def __post_init__(self):
        _member(self, "fields", FieldMetadata)
        if self.grid is not None and not isinstance(self.grid, RectilinearGrid):
            raise TypeError("SimulationMetadata.grid must be RectilinearGrid or None.")
        offset = tuple(map(float, self.coordinate_offset))
        if len(offset) != 3:
            raise ValueError(
                "SimulationMetadata.coordinate_offset must have three values."
            )
        time = readonly_array(self.time, dtype=float)
        if time.ndim != 1 or not np.all(np.isfinite(time)):
            raise ValueError("SimulationMetadata.time must be a finite 1D array.")
        plane_2d = str(self.plane_2d).lower()
        if plane_2d not in {"xy", "xz", "yz"}:
            raise ValueError("SimulationMetadata.plane_2d must be 'xy', 'xz', or 'yz'.")
        polarization_2d = str(self.polarization_2d).lower()
        if polarization_2d not in {"tm", "te"}:
            raise ValueError("SimulationMetadata.polarization_2d must be 'tm' or 'te'.")
        for name in ("dt", "resolution", "width", "height", "depth"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"SimulationMetadata.{name} must be finite.")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "is_3d", bool(self.is_3d))
        object.__setattr__(self, "plane_2d", plane_2d)
        object.__setattr__(self, "polarization_2d", polarization_2d)
        object.__setattr__(self, "coordinate_offset", offset)
        object.__setattr__(self, "time", time)

    def canonical_spec(self):
        """Return immutable values defining metadata equality and hashing.

        Returns
        -------
        tuple
            Canonical scalar, coordinate, time-grid, and field metadata values.
        """
        return (
            self.dt,
            self.resolution,
            self.is_3d,
            self.plane_2d,
            self.polarization_2d,
            self.coordinate_offset,
            self.time,
            self.width,
            self.height,
            self.depth,
            self.fields,
            self.grid,
        )

    def __eq__(self, other):
        if not isinstance(other, SimulationMetadata):
            return NotImplemented
        return cache_token(self.canonical_spec()) == cache_token(other.canonical_spec())

    def __hash__(self):
        return hash(cache_token(self.canonical_spec()))

    @classmethod
    def from_simulation(
        cls,
        simulation,
        *,
        runtime_fields: CompiledGrid,
        store_full_materials: bool = False,
    ) -> "SimulationMetadata":
        """Detach analysis metadata from a simulation and compiled lattice.

        Parameters
        ----------
        simulation : Simulation
            Immutable source specification.
        runtime_fields : CompiledGrid
            Compiled lattice providing material and Yee-component shapes.
        store_full_materials : bool, default=False
            Retain full-domain permittivity and permeability arrays.

        Returns
        -------
        SimulationMetadata
            Independent, immutable analysis context.

        Raises
        ------
        TypeError
            If either input is not a canonical BeamZ simulation or compiled grid.

        Notes
        -----
        Execution uses this constructor internally. Normal applications read the
        ``metadata`` attribute of ``SimulationResults``.
        """
        from beamz.simulation.api import Simulation

        if not isinstance(simulation, Simulation):
            raise TypeError("Result metadata requires a canonical Simulation.")
        if not isinstance(runtime_fields, CompiledGrid):
            raise TypeError("Result metadata requires a canonical CompiledGrid.")
        design = simulation.design
        shape = runtime_fields.permittivity.shape
        shapes = runtime_fields.component_shapes
        if not simulation.is_3d:
            names = lattice._CANONICAL_2D[simulation.polarization, simulation.plane_2d]
            shapes = {
                name: shapes[names[name]] if name in names else (1, 1)
                for name in lattice._FIELD_COMPONENTS
            }
        materials = (
            _snapshot_material_region(runtime_fields) if store_full_materials else None
        )
        return cls(
            dt=simulation.dt,
            resolution=simulation.resolution,
            is_3d=simulation.is_3d,
            plane_2d=simulation.plane_2d,
            coordinate_offset=simulation.coordinate_offset,
            time=simulation.time,
            width=design.width,
            height=design.height,
            depth=design.depth,
            fields=FieldMetadata(shape, shapes, materials),
            polarization_2d=simulation.polarization,
            # Field arrays are indexed on the compiler's normalized geometry. Imported
            # material grids may retain a nonzero public origin on ``simulation.grid``.
            grid=runtime_fields.geometry,
        )
