"""Canonical material values shared by designs and imported raster scenes."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite as _isfinite
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class MaterialProtocol(Protocol):
    """Runtime contract accepted by designs and structures."""

    max_permittivity: float | None

    def get_sample(self, x=0, y=0, z=None) -> tuple[Any, Any, Any]: ...


_UNSET = object()
_RASTER_NAMES = {
    "permittivity": "epsilon_r",
    "permeability": "mu_r",
    "conductivity": "conductivity",
}
_FIELDS = _RASTER_NAMES.keys() | _RASTER_NAMES.values()


def _check_names(
    names, allowed, label: str, error: type[Exception] = ValueError
) -> None:
    if extra := names - allowed:
        raise error(f"{label}: {', '.join(sorted(extra))}.")


def _frequency_range(values):
    band = tuple(map(float, values))
    if len(band) != 2 or not 0 < band[0] < band[1] < np.inf:
        raise ValueError("frequency_range must contain increasing positive Hz.")
    return band


def _frequencies(values):
    samples = np.asarray(values, dtype=float)
    if not np.isfinite(samples).all() or np.any(samples <= 0):
        raise ValueError("Frequencies must be finite and positive.")
    return samples


def _static_values(material, defaults=(None, None, None)):
    return tuple(
        getattr(material, name, fallback)
        for name, fallback in zip(_RASTER_NAMES, defaults, strict=True)
    )


# Both static materials and frequency-dependent poles store xx, yy, zz, xy, xz, yz.
_PACKED_ENTRIES = ((0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2))
_MATRIX_INDEX = np.array(((0, 3, 4), (3, 1, 5), (4, 5, 2)))
_EIGENVALUE_RTOL = 64.0 * np.finfo(float).eps


def _tensor_scale(values, name: str, floor: float) -> float:
    scale = float(np.abs(values).max(initial=floor))
    if not _isfinite(scale):
        raise ValueError(f"{name} must contain finite values.")
    return scale


def _packed_from_any(value: Any, name: str, *, scaled: bool = True) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape in ((), (3,)):
        packed = np.zeros(6)
        packed[:3] = array
        return packed
    if array.shape == (6,):
        return array.copy()
    if array.shape == (3, 3):
        scale = np.abs(array).max(initial=1.0) if scaled else 1.0
        if not np.allclose(array, array.T, rtol=1e-12, atol=1e-14 * scale):
            raise ValueError(f"{name} must be symmetric.")
        return array[_PACKED_ENTRIES]
    raise ValueError(
        f"{name} must be a scalar, three diagonal values, six packed symmetric "
        "values, or a symmetric 3x3 matrix."
    )


def _tensor(value: Any, name: str) -> tuple[float, float, float, float, float, float]:
    """Normalize scalar, diagonal, packed, or matrix constitutive input."""

    if value is _UNSET and name != "conductivity":
        return (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    packed = _packed_from_any(value, name, scaled=False)
    tolerance = _EIGENVALUE_RTOL * _tensor_scale(packed, name, 1.0)
    minimum = np.linalg.eigvalsh(packed[_MATRIX_INDEX])[0]
    if name == "conductivity":
        if minimum < -tolerance:
            raise ValueError(f"{name} must be positive semidefinite.")
    elif minimum <= tolerance:
        raise ValueError(f"{name} must be positive definite.")
    return tuple(packed.tolist())


def _compact(tensor: tuple[float, ...]):
    if tensor[3:] != (0.0, 0.0, 0.0):
        return tensor
    diagonal = tensor[:3]
    return diagonal[0] if diagonal[0] == diagonal[1] == diagonal[2] else diagonal


@dataclass(frozen=True, init=False)
class Material:
    """Describe one homogeneous scalar or symmetric-tensor material.

    ``permittivity`` and ``permeability`` are the BeamZ design names;
    ``epsilon_r`` and ``mu_r`` are equivalent aliases accepted by raster
    workflows. Each coefficient accepts a scalar, three diagonal values, six
    packed symmetric values ``(xx, yy, zz, xy, xz, yz)``, or a symmetric 3×3
    matrix.
    """

    _epsilon_r: tuple[float, float, float, float, float, float]
    _mu_r: tuple[float, float, float, float, float, float]
    _conductivity: tuple[float, float, float, float, float, float]

    def __init__(
        self,
        permittivity: Any = _UNSET,
        permeability: Any = _UNSET,
        conductivity: Any = 0.0,
        *,
        epsilon_r: Any = _UNSET,
        mu_r: Any = _UNSET,
    ) -> None:
        if permittivity is not _UNSET and epsilon_r is not _UNSET:
            raise TypeError("Pass only one of permittivity or epsilon_r.")
        if permeability is not _UNSET and mu_r is not _UNSET:
            raise TypeError("Pass only one of permeability or mu_r.")
        eps = permittivity if epsilon_r is _UNSET else epsilon_r
        mu = permeability if mu_r is _UNSET else mu_r
        object.__setattr__(self, "_epsilon_r", _tensor(eps, "permittivity"))
        object.__setattr__(self, "_mu_r", _tensor(mu, "permeability"))
        object.__setattr__(self, "_conductivity", _tensor(conductivity, "conductivity"))

    @property
    def permittivity(self):
        """Return scalar, diagonal, or packed relative permittivity."""
        return _compact(self._epsilon_r)

    @property
    def epsilon_r(self):
        """Return relative permittivity packed as xx, yy, zz, xy, xz, yz."""
        return self._epsilon_r

    @property
    def permeability(self):
        """Return scalar, diagonal, or packed relative permeability."""
        return _compact(self._mu_r)

    @property
    def mu_r(self):
        """Return relative permeability packed as xx, yy, zz, xy, xz, yz."""
        return self._mu_r

    @property
    def conductivity(self):
        """Return scalar, diagonal, or packed electrical conductivity."""
        return _compact(self._conductivity)

    @property
    def max_permittivity(self) -> float:
        """Return the largest principal relative permittivity."""
        return float(np.linalg.eigvalsh(np.asarray(self._epsilon_r)[_MATRIX_INDEX])[-1])

    def get_sample(self, x=0, y=0, z=None):
        """Return permittivity, permeability, and conductivity."""
        del x, y, z
        return self.permittivity, self.permeability, self.conductivity

    def to_dict(self) -> dict[str, list[float]]:
        """Return the serialized representation consumed by the Rust scene."""
        return {
            "epsilon_r": list(self._epsilon_r),
            "mu_r": list(self._mu_r),
            "conductivity": list(self._conductivity),
        }

    def cache_spec(self):
        """Return the constitutive values that determine simulation behavior."""
        return self._epsilon_r, self._mu_r, self._conductivity

    def __repr__(self) -> str:
        return (
            f"Material(permittivity={self.permittivity!r}, "
            f"permeability={self.permeability!r}, "
            f"conductivity={self.conductivity!r})"
        )

    def copy(self):
        """Return this immutable material unchanged."""
        return self

    def updated_copy(self, **changes):
        """Return a material with selected coefficients replaced."""
        _check_names(changes.keys(), _FIELDS, "Unknown Material field(s)", TypeError)
        for name, alias in _RASTER_NAMES.items():
            if name not in changes and alias not in changes:
                changes[name] = getattr(self, name)
        return type(self)(**changes)
