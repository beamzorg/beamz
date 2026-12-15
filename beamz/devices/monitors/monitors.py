from dataclasses import dataclass, field, replace

import numpy as np

from beamz._helpers import positive_integer
from beamz.devices import _immutable, _placement
from beamz.devices.modes.specs import ModeSpec
from beamz.lattice import _FIELD_COMPONENTS, yee_plane_coordinates_3d


def _normalize_center_size(center, size):
    center = _immutable.finite_tuple(center, name="Monitor center")
    size = _immutable.nonnegative_finite_extents(size, name="Monitor size")
    if len(center) not in (2, 3) or len(size) not in (2, 3):
        raise ValueError("center and size must be 2D or 3D coordinate tuples.")
    center = center if len(center) == 3 else (*center, 0.0)
    size = size if len(size) == 3 else (*size, 0.0)
    return center, size


def _components(values, label: str) -> tuple[str, ...]:
    fields = tuple(map(str, values))
    invalid = set(fields).difference(_FIELD_COMPONENTS)
    if not fields or invalid:
        raise ValueError(f"Unsupported {label}: {sorted(invalid)}")
    return fields


def _line_normal_2d(start, end) -> tuple[str, float] | None:
    """Return the signed Cartesian normal for an axis-aligned 2D monitor line."""
    if start is None or end is None:
        return None
    dx = float(end[0]) - float(start[0])
    dy = float(end[1]) - float(start[1])
    tol = 1e-12 * max(abs(dx), abs(dy), 1.0)
    if abs(dx) <= tol and abs(dy) > tol:
        return "x", 1.0 if dy >= 0.0 else -1.0
    if abs(dy) <= tol and abs(dx) > tol:
        return "y", -1.0 if dx >= 0.0 else 1.0
    return None


def _line_integral_scale_2d(normal_axis: str, dx: float, dy: float) -> float:
    """Return the 2D line element for a monitor normal to `normal_axis`."""
    axis = str(normal_axis).lower()
    if axis in ("x", "y"):
        return float(dy if axis == "x" else dx)
    return 0.5 * (float(dx) + float(dy))


@dataclass(frozen=True, kw_only=True, eq=False)
class _Monitor:
    """Shared immutable geometry and frequency configuration for monitors."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    freqs: np.ndarray
    name: str | None = None
    interval: int = 1

    def __post_init__(self) -> None:
        center, size = _normalize_center_size(self.center, self.size)
        frequencies = _immutable.readonly_1d_array(self.freqs, dtype=float)
        if np.any(~np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
            raise ValueError("Monitor frequencies must be finite and positive.")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "freqs", frequencies)
        object.__setattr__(self, "name", None if self.name is None else str(self.name))
        _immutable._convert(self, positive_integer, "interval", name="Monitor interval")

    @property
    def size_spec(self):
        return self.size

    def _edge(self, sign: int) -> tuple[float, ...]:
        normal = self.plane_normal
        return tuple(
            v if a == normal else v + sign * 0.5 * s
            for v, s, a in zip(self.center, self.size, "xyz", strict=True)
        )

    @property
    def start(self):
        return self._edge(-1)

    @property
    def end(self):
        return self._edge(1)

    @property
    def plane_normal(self):
        return "xyz"[self.size.index(min(self.size))]

    @property
    def plane_position(self):
        return self.center["xyz".index(self.plane_normal)]

    @property
    def position(self):
        return self.center

    @property
    def is_3d(self):
        return sum(s > 0 for s in self.size) >= 2

    def updated_copy(self, **changes):
        return replace(self, **changes)

    def _comparison_key(self):
        return (
            type(self),
            self.center,
            self.size,
            tuple(map(float, self.freqs)),
            self.name,
            self.interval,
            getattr(self, "fields", None),
            getattr(self, "components", None),
            getattr(self, "region", None),
            getattr(self, "mode_spec", None),
        )

    def __eq__(self, other):
        return (
            isinstance(other, _Monitor)
            and self._comparison_key() == other._comparison_key()
        )

    def __hash__(self):
        return hash(self._comparison_key())

    def get_grid_points_2d(self, dx, dy):
        """Return integer grid points for a 2D line monitor.

        Parameters
        ----------
        dx, dy : float
            Cell spacing along x and y in metres.
        """
        start, end = self.start, self.end
        start = round(start[0] / dx), round(start[1] / dy)
        end = round(end[0] / dx), round(end[1] / dy)
        count = 1 + max(abs(b - a) for a, b in zip(start, end, strict=True))
        x, y = np.linspace(start, end, count, dtype=int).T
        return list(zip(x, y, strict=True))

    def _line_sample_coords_2d(self, dx, dy, field_shape=None, *, compact=False):
        snapped = self.get_snapped_region(dx=dx, dy=dy, field_shape=field_shape)
        if snapped is None:
            return None
        normal = "xy".index(snapped.normal_axis)
        interval = snapped.axis_interval("xy"[1 - normal])
        if interval is None:
            return None
        cells = np.arange(interval.start, interval.stop, dtype=np.float64)
        coords = (cells + 0.5) * interval.step
        position = 0.5 * (self.start[normal] + self.end[normal])
        fixed = np.full(1 if compact else coords.shape, position)
        return (fixed, coords) if normal == 0 else (coords, fixed)

    def get_grid_slice_3d(self, dx, dy, dz, field_shape):
        """Return array indices for a 3D plane monitor.

        Parameters
        ----------
        dx, dy, dz : float
            Cell spacing along each Cartesian axis in metres.
        field_shape : tuple of int
            Base field shape in ``(z, y, x)`` order.

        Returns
        -------
        tuple
            ``(z_index, y_index, x_index)`` in array order. The plane-normal
            entry is an integer and both tangential entries are slices.
        """
        snapped = self.get_snapped_region(dx=dx, dy=dy, dz=dz, field_shape=field_shape)
        if snapped is not None:
            return _placement.plane_region_slices(snapped)

        normal = "xyz".index(self.plane_normal)
        start, end = self.start, self.end
        return tuple(
            round(self.plane_position / step)
            if i == normal
            else slice(round(start[i] / step), round(end[i] / step))
            for i, step in ((2, dz), (1, dy), (0, dx))
        )

    def get_analysis_plane_coords_3d(
        self, *, dx: float, dy: float, dz: float, field_shape: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return canonical tangential analysis coordinates in metres."""
        snapped = self.get_snapped_region(dx=dx, dy=dy, dz=dz, field_shape=field_shape)
        if snapped is None:
            raise ValueError("3D analysis plane requires a snapped monitor region.")
        return yee_plane_coordinates_3d(
            self.center, self.size, self.plane_normal, snapped
        )

    def get_snapped_region(self, *, dx, dy, dz=None, field_shape=None):
        """Return the canonical snapped region for monitor sampling.

        Parameters
        ----------
        dx, dy : float
            Cell spacing along x and y in metres.
        dz : float, optional
            Cell spacing along z in metres; required for 3D monitors.
        field_shape : tuple of int, optional
            Base field shape in ``(z, y, x)`` order; required for 3D monitors.
        """
        if field_shape is None:
            return None
        shape = tuple(map(int, field_shape))
        if len(shape) != 3:
            return _placement.snap_axis_aligned_line_region(
                self.start, self.end, float(dx), float(dy), shape
            )
        if dz is None:
            return None
        normal = _placement._axis_pos(self.plane_normal)
        return _placement._snap_centered(
            normal, self.center, self.size, steps=(dx, dy, dz), shape=shape
        )

    def get_dft_frequencies(self):
        """Return DFT frequencies in hertz."""
        return self.freqs

    def shifted(self, offset):
        """Return a translated monitor."""
        return self.updated_copy(
            center=_immutable.shifted_center(self.center, offset, "Monitor")
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _FrequencyMonitor(_Monitor):
    def __post_init__(self) -> None:
        super().__post_init__()
        name = type(self).__name__
        if self.freqs.size == 0:
            raise ValueError(f"{name} requires at least one frequency.")
        if (
            not isinstance(self, FieldMonitor)
            and sum(s <= 1e-15 for s in self.size) != 1
        ):
            raise ValueError(f"{name} size must contain exactly one zero extent.")


@dataclass(frozen=True, kw_only=True, eq=False)
class FieldMonitor(_FrequencyMonitor):
    """Record selected frequency-domain field components on a plane or line."""

    fields: tuple[str, ...] = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")

    def __post_init__(self) -> None:
        if not any(abs(float(s)) <= 1e-15 for s in self.size):
            raise ValueError("FieldMonitor size must contain at least one zero extent.")
        super().__post_init__()
        _immutable._convert(self, _components, "fields", label="FieldMonitor fields")

    @property
    def dft_components(self):
        return self.fields


@dataclass(frozen=True, init=False, eq=False)
class FieldRecorder(_Monitor):
    """Record time-domain field snapshots on the domain or a center/size plane."""

    freqs: np.ndarray = field(init=False, repr=False)
    components: tuple[str, ...]
    region: str = field(init=False)

    def __init__(
        self, components=("Ez",), interval=10, *, name="fields", center=None, size=None
    ):
        components = _components(components, "FieldRecorder components")
        region = "domain" if center is None else "slice"
        if center is None and size is None:
            center = size = (0.0, 0.0, 0.0)
        elif center is None or size is None:
            raise ValueError("FieldRecorder requires both center and size.")
        super().__init__(
            center=center, size=size, freqs=np.empty(0), name=name, interval=interval
        )
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "region", region)

    @property
    def dft_components(self):
        return None

    def updated_copy(self, **changes):
        changes.setdefault("components", self.components)
        changes.setdefault("interval", self.interval)
        changes.setdefault("name", self.name)
        if self.region == "slice":
            changes.setdefault("center", self.center)
            changes.setdefault("size", self.size)
        return type(self)(**changes)

    def shifted(self, offset):
        if self.region == "domain":
            return self
        return super().shifted(offset)


@dataclass(frozen=True, kw_only=True, eq=False)
class FluxMonitor(_FrequencyMonitor):
    """Record frequency-domain power flux through a center/size plane."""

    @property
    def dft_components(self):
        normal = self.plane_normal
        return tuple(c for c in _FIELD_COMPONENTS if c[1] != normal)


@dataclass(frozen=True, kw_only=True, eq=False)
class ModeMonitor(_FrequencyMonitor):
    """Record modal amplitudes on a center/size plane."""

    mode_spec: ModeSpec = field(default_factory=ModeSpec)

    def __post_init__(self) -> None:
        super().__post_init__()
        _immutable.normalize_mode_spec(self, "ModeMonitor")

    @property
    def dft_components(self):
        return _FIELD_COMPONENTS
