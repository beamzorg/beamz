"""Immutable boundary-condition specifications consumed by simulations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar, cast

import numpy as np

from beamz.const import µm
from beamz.devices._immutable import _wavevector

BoundaryEdges = tuple[str, ...] | str
BoundaryAxes = tuple[str, ...] | str
_PLANAR_EDGES = ("left", "right", "top", "bottom")
_VOLUME_EDGES = (*_PLANAR_EDGES, "front", "back")
_AXES = ("x", "y", "z")
_AXIS_FACES = {"x": ("left", "right"), "y": ("bottom", "top"), "z": ("front", "back")}


def _normalize_absorber(spec: PML | Absorber) -> None:
    for name in ("sigma_max", "alpha_max"):
        value = getattr(spec, name)
        if value is not None:
            value = float(value)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative and finite.")
            object.__setattr__(spec, name, value)
    kappa = float(spec.kappa_max)
    if not np.isfinite(kappa) or kappa < 1:
        raise ValueError("kappa_max must be finite and at least 1.")
    order = float(spec.m)
    if not np.isfinite(order) or order < 1 or not order.is_integer():
        raise ValueError("m must be a positive integer.")
    target = float(spec.target_reflection)
    if not 0 < target < 1:
        raise ValueError("target_reflection must lie strictly between 0 and 1.")
    if isinstance(spec, Absorber) or spec.thickness is not None:
        thickness = float(cast(float, spec.thickness))
        if not np.isfinite(thickness) or thickness < 0:
            raise ValueError(
                f"{type(spec).__name__} thickness must be a non-negative finite value."
            )
        object.__setattr__(spec, "thickness", thickness)
    if isinstance(spec, PML):
        object.__setattr__(spec, "kappa_max", kappa)
    object.__setattr__(spec, "m", int(spec.m))
    object.__setattr__(spec, "target_reflection", target)
    object.__setattr__(spec, "edges", normalize_edges(spec.edges))


def _selection(
    values: BoundaryEdges, allowed: tuple[str, ...], name: str
) -> BoundaryEdges:
    if isinstance(values, str) and values.lower() == "all":
        return "all"
    if isinstance(values, set):
        values = tuple(sorted(values))
    if not isinstance(values, (list, tuple)):
        values = (values,)
    normalized = tuple(str(item).lower() for item in values)
    if invalid := set(normalized).difference(allowed):
        raise ValueError(f"Unsupported {name}: {sorted(invalid)}")
    return normalized


def normalize_edges(edges: BoundaryEdges) -> BoundaryEdges:
    """Validate and freeze an edge selection while retaining the ``"all"`` sentinel."""
    return _selection(edges, _VOLUME_EDGES, "boundary edges")


def edges_for_dimension(edges: BoundaryEdges, is_3d: bool) -> tuple[str, ...]:
    """Resolve an edge selection after the compiler knows the domain dimension."""
    allowed = _VOLUME_EDGES if is_3d else _PLANAR_EDGES
    if edges == "all":
        return allowed
    resolved = tuple(edges)
    invalid = set(resolved).difference(allowed)
    if invalid:
        raise ValueError(
            f"Boundary edges {sorted(invalid)} are only available in 3D simulations."
        )
    return resolved


@dataclass(frozen=True, slots=True)
class _BoundarySpec:
    def updated_copy(self, **changes):
        """Return a validated boundary with selected fields replaced.

        Parameters
        ----------
        **changes : object
            Dataclass fields to replace.

        Returns
        -------
        Self
            New immutable boundary specification.

        Raises
        ------
        TypeError or ValueError
            If a field is unknown or a replacement is invalid.
        """
        return replace(self, **changes)


class _Wall(_BoundarySpec):
    __slots__ = ()
    edges: BoundaryEdges

    def _get_edges_for_dimensionality(self, is_3d: bool) -> list[str]:
        return list(edges_for_dimension(self.edges, bool(is_3d)))


@dataclass(frozen=True, slots=True)
class PEC(_Wall):
    """Request perfect-electric-conductor behavior on domain edges.

    Parameters
    ----------
    edges : "all", str, or sequence of str, default="all"
        Boundary edges to constrain, such as ``"left"`` or ``("top", "bottom")``.
    thickness : float, default=0.0
        Compatibility field. PEC boundaries are enforced at zero thickness.

    Examples
    --------
    >>> boundary = PEC(edges=("top", "bottom"))

    Notes
    -----
    PEC forces tangential electric fields to zero on the selected domain faces and
    is reflective. Use ``PML`` or ``Absorber`` for open-domain truncation.
    """

    edges: BoundaryEdges = "all"
    thickness: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", normalize_edges(self.edges))
        object.__setattr__(self, "thickness", 0.0)


@dataclass(frozen=True, slots=True)
class PML(_Wall):
    """Request a graded absorbing layer on selected domain edges.

    Parameters
    ----------
    edges : "all", str, or sequence of str, default="all"
        Domain faces covered by the layer.
    thickness : float, optional
        Physical layer thickness in metres. When omitted, the compiler uses
        exactly 12 grid cells on every selected face.
    sigma_max : float, optional
        Explicit maximum conductivity. When omitted, BeamZ derives it from
        ``target_reflection`` and the layer thickness.
    m : int, default=3
        Polynomial grading order.
    formulation : {"sponge", "cpml"}, default="sponge"
        Absorber formulation. CPML adds convolutional recurrence state and is
        generally preferred for broadband or oblique incidence.
    kappa_max : float, default=2.0
        Maximum CPML coordinate-stretching factor.
    alpha_max : float, optional
        Maximum CPML complex-frequency-shift coefficient in S/m. Defaults to
        ``0.1 * EPS_0 * LIGHT_SPEED / thickness`` in both 2D and 3D, independent
        of timestep. Specify a fixed physical thickness for mesh convergence.
    target_reflection : float, default=1e-6
        Analytical amplitude-reflection target used to derive conductivity,
        not a guarantee of the discretized absorber's measured reflection.

    Examples
    --------
    >>> boundary = PML(formulation="cpml")  # 12 cells per selected face

    Notes
    -----
    Geometry should normally be kept clear of the absorber or extruded through it
    along the boundary normal to avoid material discontinuities inside the layer.
    """

    DEFAULT_CELLS: ClassVar[int] = 12

    edges: BoundaryEdges = "all"
    thickness: float | None = None
    sigma_max: float | None = None
    m: int = 3
    formulation: str = "sponge"
    kappa_max: float = 2.0
    alpha_max: float | None = None
    target_reflection: float = 1e-6

    def __post_init__(self) -> None:
        _normalize_absorber(self)
        formulation = str(self.formulation).lower()
        if formulation not in {"sponge", "cpml"}:
            raise ValueError(
                f"Unsupported boundary formulation {self.formulation!r}. "
                "Expected one of: 'sponge', 'cpml'."
            )
        object.__setattr__(self, "formulation", formulation)


@dataclass(frozen=True, slots=True)
class Absorber(_Wall):
    """Request a graded-conductivity sponge on selected domain edges.

    Parameters
    ----------
    edges : "all", str, or sequence of str, default="all"
        Domain faces covered by the sponge.
    thickness : float, default=1 um
        Physical sponge thickness in metres.
    sigma_max : float, optional
        Explicit maximum conductivity. When omitted, BeamZ derives it from the
        reflection target.
    m : int, default=3
        Polynomial conductivity-grading order.
    target_reflection : float, default=1e-6
        Reflection target used to derive automatic conductivity.

    Examples
    --------
    >>> boundary = Absorber(edges=("left", "right"), thickness=1e-6)

    Notes
    -----
    ``Absorber`` is the explicit sponge-only counterpart of
    ``PML(formulation="sponge")``. Use CPML when convolutional matching is needed.
    """

    formulation: ClassVar[str] = "sponge"
    # Neutral CPML values let the shared profile compiler remain data-driven; they are
    # never used by the sponge branch.
    kappa_max: ClassVar[float] = 1.0
    alpha_max: ClassVar[None] = None

    edges: BoundaryEdges = "all"
    thickness: float = 1 * µm
    sigma_max: float | None = None
    m: int = 3
    target_reflection: float = 1e-6

    def __post_init__(self) -> None:
        _normalize_absorber(self)


@dataclass(frozen=True, slots=True)
class Periodic(_BoundarySpec):
    """Identify axes whose opposite domain faces are periodically coupled.

    Parameters
    ----------
    axes : "all", str, or sequence of str, default="all"
        Physical Cartesian axes to wrap. A periodic axis always owns both of its
        domain faces, so mismatched one-sided periodic configurations cannot be
        represented.

    Examples
    --------
    >>> boundary = Periodic(axes=("x", "y"))

    Notes
    -----
    This boundary implements zero-phase periodicity. Use ``Bloch`` for
    nonzero phase shifts. Periodic boundaries currently execute through the
    JAX backend. Automatic backend selection chooses JAX, while an explicit CUDA
    backend request raises an unsupported-backend error.
    """

    axes: BoundaryAxes = "all"

    def __post_init__(self) -> None:
        normalized = _selection(self.axes, _AXES, "periodic axes")
        if not normalized:
            raise ValueError("Periodic axes cannot be empty.")
        if normalized != "all" and len(set(normalized)) != len(normalized):
            raise ValueError("Periodic axes must be unique.")
        object.__setattr__(self, "axes", normalized)


@dataclass(frozen=True, slots=True)
class Bloch(Periodic):
    """Phase-periodic faces with a physical Cartesian wavevector in rad/m.

    ``F(r + L_i e_i) = exp(1j * wavevector[i] * L_i) * F(r)``.
    Components outside the selected axes must be zero. Nonzero wavevectors
    require complex fields. JAX can shard a diagonal 3D grid with CPML.
    """

    wavevector: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        Periodic.__post_init__(self)
        vector = _wavevector(self.wavevector, "Bloch wavevector")
        selected = _AXES if self.axes == "all" else self.axes
        if any(
            k and axis not in selected for axis, k in zip(_AXES, vector, strict=True)
        ):
            raise ValueError("Bloch wavevector must be zero outside its selected axes.")
        object.__setattr__(self, "wavevector", vector)


Boundary = PEC | PML | Absorber | Periodic | Bloch


def bloch_wavevector(boundaries, *, is_3d: bool, plane_2d: str = "xy"):
    """Resolve ownership and return the physical wavevector without aliasing."""
    active = active_physical_axes(is_3d, plane_2d)
    owners = {}
    for boundary in normalize_boundaries(boundaries):
        if not isinstance(boundary, Periodic):
            continue
        vector = boundary.wavevector if isinstance(boundary, Bloch) else (0.0,) * 3
        for axis in active if boundary.axes == "all" else boundary.axes:
            k = vector[_AXES.index(axis)]
            if axis in owners and owners[axis] != k:
                raise ValueError(
                    f"Conflicting periodic/Bloch wavevectors on axis {axis}."
                )
            owners[axis] = k
        if any(vector[_AXES.index(axis)] != 0 for axis in _AXES if axis not in active):
            raise ValueError("Bloch wavevector must be zero on inactive physical axes.")
    return tuple(owners.get(axis, 0.0) for axis in _AXES)


def bloch_storage_phases(boundaries, geometry, *, is_3d, plane_2d="xy"):
    """Compile forward seam phases in canonical storage-axis order."""
    vector = bloch_wavevector(boundaries, is_3d=is_3d, plane_2d=plane_2d)
    physical = active_physical_axes(is_3d, plane_2d)
    phases = []
    for axis, grid_axis in zip(physical, _AXES, strict=False):
        k = vector[_AXES.index(axis)]
        phases.append(
            complex(np.exp(1j * k * np.ptp(geometry.axis_edges(grid_axis))))
            if k
            else 1.0
        )
    return tuple(reversed(phases))


def active_physical_axes(is_3d: bool, plane_2d: str = "xy") -> tuple[str, ...]:
    """Return public Cartesian axes represented by a simulation lattice."""
    if is_3d:
        return _AXES
    plane = str(plane_2d).lower()
    if plane not in {"xy", "xz", "yz"}:
        raise ValueError(f"Unsupported 2D plane {plane_2d!r}.")
    return tuple(plane)


def periodic_storage_axes(
    boundaries, *, is_3d: bool, plane_2d: str = "xy"
) -> frozenset[int]:
    """Resolve periodic physical axes to canonical array-axis indices."""
    physical = active_physical_axes(bool(is_3d), plane_2d)
    requested: set[str] = set()
    for boundary in normalize_boundaries(boundaries):
        if not isinstance(boundary, Periodic):
            continue
        requested.update(physical if boundary.axes == "all" else boundary.axes)
    inactive = requested.difference(physical)
    if inactive:
        raise ValueError(
            f"Periodic axes {sorted(inactive)} are not active in a {plane_2d} simulation."
        )
    return frozenset(
        i for i, axis in enumerate(reversed(physical)) if axis in requested
    )


def validate_boundary_compatibility(
    boundaries, *, is_3d: bool, plane_2d: str = "xy"
) -> None:
    """Reject overlapping periodic and wall/absorber ownership before compilation."""
    normalized = normalize_boundaries(boundaries)
    bloch_wavevector(normalized, is_3d=is_3d, plane_2d=plane_2d)
    periodic = periodic_storage_axes(normalized, is_3d=bool(is_3d), plane_2d=plane_2d)
    if not periodic:
        return
    storage = "zyx" if is_3d else "yx"
    periodic_edges = {edge for axis in periodic for edge in _AXIS_FACES[storage[axis]]}
    conflicts = {
        face
        for boundary in normalized
        if isinstance(boundary, _Wall)
        for face in edges_for_dimension(boundary.edges, is_3d)
        if face in periodic_edges
    }
    if conflicts:
        raise ValueError(
            "Periodic axes cannot also use PEC, PML, or Absorber faces; "
            f"conflicting edges: {sorted(conflicts)}."
        )


def normalize_boundaries(boundaries) -> tuple[Boundary, ...]:
    """Freeze boundary input and preserve Beamz's historical all-PEC default."""
    resolved = tuple(boundaries) if boundaries else (PEC(),)
    if not all(
        isinstance(boundary, (PEC, PML, Absorber, Periodic)) for boundary in resolved
    ):
        raise TypeError(
            "boundaries must contain only PEC, PML, Absorber, or Periodic specifications"
        )
    return resolved


__all__ = [
    "Absorber",
    "Boundary",
    "Bloch",
    "PEC",
    "PML",
    "Periodic",
    "active_physical_axes",
    "bloch_wavevector",
    "bloch_storage_phases",
    "periodic_storage_axes",
    "validate_boundary_compatibility",
]
