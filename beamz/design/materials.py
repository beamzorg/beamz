"""Canonical material values shared by designs and imported raster scenes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class MaterialProtocol(Protocol):
    """Runtime contract accepted by designs and structures."""

    max_permittivity: float | None

    def get_sample(self, x=0, y=0, z=None) -> tuple[Any, Any, Any]: ...


_UNSET = object()

# Both static materials and frequency-dependent poles store xx, yy, zz, xy, xz, yz.
_PACKED_ENTRIES = ((0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2))
_MATRIX_INDEX = np.array(((0, 3, 4), (3, 1, 5), (4, 5, 2)))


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


def _tensor(
    value: Any,
    name: str,
    *,
    positive_definite: bool = True,
) -> tuple[float, float, float, float, float, float]:
    """Normalize scalar, diagonal, packed, or matrix constitutive input."""

    packed = _packed_from_any(value, name, scaled=False)
    if not np.isfinite(packed).all():
        raise ValueError(f"{name} must contain finite values.")
    matrix = packed[_MATRIX_INDEX]
    eigenvalues = np.linalg.eigvalsh(matrix)
    scale = max(1.0, float(np.max(np.abs(matrix))))
    tolerance = 64.0 * np.finfo(float).eps * scale
    if positive_definite and np.any(eigenvalues <= tolerance):
        raise ValueError(f"{name} must be positive definite.")
    if not positive_definite and np.any(eigenvalues < -tolerance):
        raise ValueError(f"{name} must be positive semidefinite.")
    return tuple(packed.tolist())


def _compact(tensor: tuple[float, ...]):
    diagonal = tensor[:3]
    if tensor[3:] == (0.0, 0.0, 0.0):
        if diagonal[0] == diagonal[1] == diagonal[2]:
            return diagonal[0]
        return diagonal
    return tensor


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
        if epsilon_r is not _UNSET:
            permittivity = epsilon_r
        if mu_r is not _UNSET:
            permeability = mu_r
        eps = 1.0 if permittivity is _UNSET else permittivity
        mu = 1.0 if permeability is _UNSET else permeability
        object.__setattr__(self, "_epsilon_r", _tensor(eps, "permittivity"))
        object.__setattr__(self, "_mu_r", _tensor(mu, "permeability"))
        sigma = _tensor(conductivity, "conductivity", positive_definite=False)
        object.__setattr__(self, "_conductivity", sigma)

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
        aliases = {"permittivity": "epsilon_r", "permeability": "mu_r"}
        unknown = (
            changes.keys() - aliases.keys() - set(aliases.values()) - {"conductivity"}
        )
        if unknown:
            raise TypeError(f"Unknown Material field(s): {', '.join(sorted(unknown))}.")
        for name, alias in aliases.items():
            if alias not in changes:
                changes.setdefault(name, getattr(self, name))
        changes.setdefault("conductivity", self.conductivity)
        return type(self)(**changes)
