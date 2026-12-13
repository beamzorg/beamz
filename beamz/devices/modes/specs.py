"""BeamZ-facing immutable mode selection and result values."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any

import numpy as np

from beamz.devices._immutable import (
    finite_tuple,
    immutable_snapshot,
    nonnegative_finite_extents,
    readonly_array,
)


@dataclass(frozen=True)
class ModeSpec:
    """Configure mode selection for previews, sources, and monitors.

    Parameters
    ----------
    num_modes : int, default=1
        Minimum number of eigenmode candidates; clamped to at least one.
        Monitors return this many modal amplitudes. Polarization selection may
        search additional candidates before returning the requested modes.
    mode_index : int, default=0
        Zero-based selected mode after polarization-aware ordering.
    polarization : {"te", "tm"}, optional
        Preferred polarization used to order candidate modes.
    target_neff : float, optional
        Effective index near which the eigensolver should search.
    num_freqs : int, optional
        Number of frequency samples used for a broadband mode representation.

    force_symmetry : bool, default=False
        Project 2D transverse solver planes about validated physical material/grid
        mirrors. One-dimensional line profiles remain unprojected.
        Applied before Yee interpolation and independent Maxwell refinement.
    min_aperture_fraction : float or None, default=None
        Prefer modes with at least this fraction of cell-weighted transverse
        electric intensity inside the aperture, within the requested polarization.
        Preserve decreasing-neff order within that group. A heterogeneous plane
        adaptively searches up to at least 64 candidates, then fails explicitly
        if the requested confined mode is unavailable. None restores unrestricted
        polarization/neff ordering. This fraction is not modal power or energy.

    solver_padding_cells : int or tuple[int, int] or None, default=None
        Extra cells on each side of the solve aperture. None and zero add no
        padding; the default solves only the outward-snapped requested aperture.
        A pair specifies (width, height):
        (y, z) for x-normal, (x, z) for y-normal, (x, y) for z-normal planes.
        Counts refer to actual cells, including on nonuniform grids. Bounds clip
        to the simulation domain; the minimum two-cell solver support remains.
        Injection/integration support follows the aperture and available Yee
        samples; no taper is applied. Fields should decay at the solve boundaries.
        A 2D line uses the width entry (y for x-normal, x for y-normal);
        the height entry is unused. Preview, launch and measurement share bounds.

    Examples
    --------
    >>> spec = ModeSpec(num_modes=4, mode_index=1, polarization="te")

    Notes
    -----
    ``num_modes`` sets the minimum eigensolver candidate count, whereas
    ``mode_index`` selects the mode launched or projected after polarization-aware
    ordering. The 3D solver oversamples candidates when polarization is specified
    so a one-mode request can select either polarization family.
    ``num_freqs`` controls broadband mode reconstruction and is independent of the
    frequencies configured on a monitor.
    """

    num_modes: int = 1
    mode_index: int = 0
    polarization: str | None = None
    target_neff: float | None = None
    num_freqs: int | None = None
    force_symmetry: bool = False
    min_aperture_fraction: float | None = None

    solver_padding_cells: int | tuple[int, int] | None = None

    def __post_init__(self) -> None:
        padding = (
            (0, 0) if self.solver_padding_cells is None else self.solver_padding_cells
        )
        values = padding if isinstance(padding, tuple) else (padding, padding)
        if len(values) != 2 or any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in values
        ):
            raise TypeError(
                "solver_padding_cells must be an integer, a pair of integers, or None"
            )
        if any(value < 0 for value in values):
            raise ValueError("solver_padding_cells must be nonnegative")
        object.__setattr__(
            self, "solver_padding_cells", tuple(int(value) for value in values)
        )
        if self.min_aperture_fraction is not None and (
            not np.isfinite(self.min_aperture_fraction)
            or not 0 <= self.min_aperture_fraction <= 1
        ):
            raise ValueError(
                "min_aperture_fraction must be between zero and one or None"
            )
        if not isinstance(self.force_symmetry, bool):
            raise TypeError("force_symmetry must be a bool")
        object.__setattr__(self, "num_modes", max(1, int(self.num_modes)))
        object.__setattr__(self, "mode_index", max(0, int(self.mode_index)))
        if self.num_freqs is not None:
            object.__setattr__(self, "num_freqs", max(1, int(self.num_freqs)))
        if self.polarization is not None:
            pol = str(self.polarization).lower()
            if pol not in {"te", "tm"}:
                raise ValueError(f"polarization must be 'te' or 'tm', got {pol!r}.")
            object.__setattr__(self, "polarization", pol)


def normalize_mode_plane(device: Any, name: str) -> None:
    """Normalize the signed plane shared by ports and modal sources."""
    center = finite_tuple(device.center, name=f"{name} center")
    size = nonnegative_finite_extents(device.size, name=f"{name} size")
    if len(center) != 3 or len(size) != 3:
        raise ValueError(f"{name} center and size must contain three values.")
    direction = str(device.direction)
    if direction not in {"+", "-"}:
        raise ValueError(f"{name} direction must be '+' or '-'.")
    object.__setattr__(device, "center", center)
    object.__setattr__(device, "size", size)
    object.__setattr__(device, "direction", direction)


def snapshot_mode_spec(value: Any, name: str) -> ModeSpec:
    spec = immutable_snapshot(value)
    if not isinstance(spec, ModeSpec):
        raise TypeError(f"{name} mode_spec must be a ModeSpec.")
    return spec


@dataclass(frozen=True)
class ModeData:
    """Store immutable modal fields returned by a mode solve.

    Parameters
    ----------
    frequencies : array-like
        Solved frequencies in hertz, shape ``(num_frequencies,)``.
    neffs : array-like
        Complex effective indices, shape ``(num_frequencies, num_modes)``.
    e_fields : array-like
        Complex electric modal fields with frequency and mode leading axes.
    h_fields : array-like
        Complex magnetic modal fields matching ``e_fields``.
    eps_profiles : array-like
        Scalar cell-centred relative-permittivity cross sections. Three-dimensional
        solves derive component-specific native Yee material samples from the
        simulation material supports.
    resolution : float
        Cross-section cell size in metres.
    solver_direction : str, optional
        Signed propagation direction used by the eigensolver.
    axis : str, optional
        Plane-normal axis, one of ``"x"``, ``"y"``, or ``"z"``.
    center : tuple, optional
        Mode-plane center in ``(x, y, z)`` order, in metres.
    plane : object, optional
        Original public plane specification.
    crop_slices : tuple of slice, optional
        Slices locating the solved aperture inside the full material plane.
    eps_profile_fulls : array-like, optional
        Full uncropped relative-permittivity planes for later analysis.
    grid_edges : tuple of array-like, optional
        Physical cell-edge coordinates for each transverse field axis, in metres.
        The arrays follow the storage order of the trailing modal-field axes.
    transverse_axes : tuple of str, optional
        Physical axis names corresponding to ``grid_edges``.

    diagnostics : tuple of mappings, optional
        Per-frequency processing diagnostics, including requested/applied symmetry.
        Entries and nested mappings are immutable snapshots.

    Notes
    -----
    Array inputs are copied and made read-only.
    """

    frequencies: np.ndarray
    neffs: np.ndarray
    e_fields: np.ndarray
    h_fields: np.ndarray
    eps_profiles: np.ndarray
    resolution: float
    solver_direction: str | None = None
    axis: str | None = None
    center: tuple[float, float, float] | None = None
    plane: Any = field(default=None, compare=False, hash=False, repr=False)
    crop_slices: tuple[slice, ...] | None = field(
        default=None, compare=False, hash=False
    )
    eps_profile_fulls: np.ndarray | None = field(
        default=None, compare=False, hash=False, repr=False
    )
    grid_edges: tuple[np.ndarray, ...] | None = field(
        default=None, compare=False, hash=False, repr=False
    )
    transverse_axes: tuple[str, ...] | None = field(
        default=None, compare=False, hash=False
    )

    diagnostics: tuple[Mapping[str, Any], ...] = field(
        default_factory=tuple, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frequencies", readonly_array(self.frequencies, dtype=float)
        )
        for name in ("neffs", "e_fields", "h_fields"):
            object.__setattr__(
                self, name, readonly_array(getattr(self, name), dtype=np.complex128)
            )
        object.__setattr__(self, "eps_profiles", readonly_array(self.eps_profiles))
        if self.eps_profile_fulls is not None:
            object.__setattr__(
                self, "eps_profile_fulls", readonly_array(self.eps_profile_fulls)
            )
        if self.grid_edges is not None:
            edges = tuple(
                readonly_array(values, dtype=float) for values in self.grid_edges
            )
            if not edges:
                raise ValueError("grid_edges must contain at least one edge array.")
            field_shape = self.e_fields.shape[-len(edges) :]
            for index, (values, cell_count) in enumerate(
                zip(edges, field_shape, strict=True)
            ):
                if values.ndim != 1 or values.size != int(cell_count) + 1:
                    raise ValueError(
                        "grid_edges must have one more entry than their modal-field "
                        f"axis; axis {index} has {values.shape} for {cell_count} cells."
                    )
                if not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0.0):
                    raise ValueError(
                        "grid_edges must be finite and strictly increasing."
                    )
            object.__setattr__(self, "grid_edges", edges)
        if self.transverse_axes is not None:
            axes = tuple(str(axis).lower() for axis in self.transverse_axes)
            if any(axis not in {"x", "y", "z"} for axis in axes):
                raise ValueError("transverse_axes entries must be 'x', 'y', or 'z'.")
            if self.grid_edges is not None and len(axes) != len(self.grid_edges):
                raise ValueError(
                    "transverse_axes must provide one name per grid edge array."
                )
            object.__setattr__(self, "transverse_axes", axes)
        object.__setattr__(self, "diagnostics", immutable_snapshot(self.diagnostics))
        if self.center is not None:
            object.__setattr__(self, "center", tuple(float(v) for v in self.center[:3]))

    def _frequency_index(self, f=None) -> int:
        if self.frequencies.size == 0:
            raise ValueError("ModeData contains no frequencies.")
        if f is None:
            return 0
        return int(
            np.argmin(np.abs(np.asarray(self.frequencies, dtype=float) - float(f)))
        )

    def selected_mode(self, *, f=None, mode_index=0):
        """Return arrays for the nearest frequency and selected mode index."""
        f_idx = self._frequency_index(f)
        m_idx = int(mode_index)
        neff = np.asarray(self.neffs)[f_idx, m_idx]
        e_field = np.asarray(self.e_fields)[f_idx, m_idx]
        h_field = np.asarray(self.h_fields)[f_idx, m_idx]
        eps_full = (
            np.asarray(self.eps_profile_fulls)[f_idx]
            if self.eps_profile_fulls is not None
            else np.asarray(self.eps_profiles)[f_idx]
        )
        return f_idx, m_idx, neff, e_field, h_field, eps_full
