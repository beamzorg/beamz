"""Internal validated inputs for the native mode solver."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from operator import index
from typing import Literal, SupportsIndex, cast

import numpy as np

from beamz.devices._immutable import readonly_array

BoundaryCondition = Literal["pec", "pmc"]


def _positive_parameters(owner, *names: str) -> None:
    for name in names:
        value = float(getattr(owner, name))
        if not 0 < value < np.inf:
            suffix = " when provided" if name == "dt" else ""
            raise ValueError(f"{name} must be finite and positive{suffix}")
        object.__setattr__(owner, name, value)


@dataclass(frozen=True)
class PmlSpec:
    num_cells: tuple[int, int] = (0, 0)
    sigma_max: float = 2.0
    kappa_min: float = 1.0
    kappa_max: float = 3.0
    order: int = 3

    def __post_init__(self) -> None:
        if len(self.num_cells) != 2:
            raise ValueError("num_cells must contain two non-negative integers")
        object.__setattr__(
            self,
            "num_cells",
            tuple(_integer("num_cells", value, 0) for value in self.num_cells),
        )
        _positive_parameters(self, "sigma_max", "kappa_min", "kappa_max")
        if self.kappa_max < self.kappa_min:
            raise ValueError("kappa_max must be greater than or equal to kappa_min")
        object.__setattr__(self, "order", _integer("order", self.order, 1))

    @classmethod
    def from_num_cells(cls, num_cells: tuple[int, int]) -> PmlSpec:
        return cls(num_cells=num_cells)

    def as_dict(self):
        return {"num_cells": self.num_cells, **self.profile_dict()}

    def profile_dict(self):
        return {
            "sigma_max": self.sigma_max,
            "kappa_min": self.kappa_min,
            "kappa_max": self.kappa_max,
            "order": self.order,
        }


@dataclass(frozen=True)
class BoundarySpec:
    low: tuple[BoundaryCondition, BoundaryCondition] = ("pec", "pec")

    def __post_init__(self) -> None:
        if len(self.low) != 2:
            raise ValueError("low must contain two boundary conditions")
        low = tuple(str(value).lower() for value in self.low)
        if set(low).difference({"pec", "pmc"}):
            raise ValueError("boundary conditions must be 'pec' or 'pmc'")
        object.__setattr__(self, "low", low)

    @property
    def dmin_pmc(self) -> tuple[bool, bool]:
        return self.low[0] == "pmc", self.low[1] == "pmc"

    @property
    def dmin_pml(self) -> tuple[bool, bool]:
        return self.low[0] == "pec", self.low[1] == "pec"

    def as_dict(self):
        return {"low": self.low}


def _validate_edges(
    name: str, values: Sequence[float], cell_count: int | None = None
) -> np.ndarray:
    """Validate mode-plane edge coordinates against a cell count."""
    edges = np.asarray(values, dtype=float)
    if cell_count is None:
        if edges.size < 2:
            raise ValueError(f"{name} must contain at least two values")
    elif edges.shape != (cell_count + 1,):
        raise ValueError(f"{name} must have length {cell_count + 1}")
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be finite and strictly increasing")
    return edges


@dataclass(frozen=True)
class Grid:
    x_edges: tuple[float, ...]
    y_edges: tuple[float, ...]
    normal_axis: Literal[0, 1, 2] = 2
    normal_coordinate: float = 0.0

    def __post_init__(self) -> None:
        for name in ("x_edges", "y_edges"):
            values = tuple(map(float, getattr(self, name)))
            _validate_edges(name, values)
            object.__setattr__(self, name, values)
        if self.normal_axis not in {0, 1, 2}:
            raise ValueError("normal_axis must be 0, 1, or 2")

    @property
    def shape(self):
        return len(self.x_edges) - 1, len(self.y_edges) - 1


@dataclass(frozen=True)
class Materials:
    grid: Grid
    eps_tensor: np.ndarray
    mu_tensor: np.ndarray

    def __post_init__(self) -> None:
        eps = readonly_array(self.eps_tensor, dtype=np.complex128)
        mu = readonly_array(self.mu_tensor, dtype=np.complex128)
        expected = (3, 3, *self.grid.shape)
        if eps.shape != expected or mu.shape != expected:
            raise ValueError(f"material tensors must have shape {expected}")
        if not np.all(np.isfinite(eps)) or not np.all(np.isfinite(mu)):
            raise ValueError("material tensors must contain finite values")
        object.__setattr__(self, "eps_tensor", eps)
        object.__setattr__(self, "mu_tensor", mu)

    @classmethod
    def from_components(
        cls,
        *,
        x_edges: Sequence[float],
        y_edges: Sequence[float],
        eps_xx: np.ndarray,
        eps_yy: np.ndarray | None = None,
        eps_zz: np.ndarray | None = None,
        eps_xy: np.ndarray | None = None,
        eps_xz: np.ndarray | None = None,
        eps_yx: np.ndarray | None = None,
        eps_yz: np.ndarray | None = None,
        eps_zx: np.ndarray | None = None,
        eps_zy: np.ndarray | None = None,
        mu_xx: np.ndarray | None = None,
        mu_yy: np.ndarray | None = None,
        mu_zz: np.ndarray | None = None,
        mu_xy: np.ndarray | None = None,
        mu_xz: np.ndarray | None = None,
        mu_yx: np.ndarray | None = None,
        mu_yz: np.ndarray | None = None,
        mu_zx: np.ndarray | None = None,
        mu_zy: np.ndarray | None = None,
        normal_axis: Literal[0, 1, 2] = 2,
        normal_coordinate: float = 0.0,
    ) -> Materials:
        grid = Grid(
            tuple(x_edges), tuple(y_edges), normal_axis, float(normal_coordinate)
        )
        eps = _tensor(
            "eps",
            grid.shape,
            (eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yx, eps_yz, eps_zx, eps_zy),
        )
        mu = _tensor(
            "mu",
            grid.shape,
            (mu_xx, mu_yy, mu_zz, mu_xy, mu_xz, mu_yx, mu_yz, mu_zx, mu_zy),
        )
        return cls(grid, eps, mu)

    @property
    def shape(self):
        return self.grid.shape

    @property
    def is_diagonal(self):
        # Check each view separately so a large plane never needs a six-plane copy.
        return all(
            np.all(np.abs(tensor[i, j]) <= 1e-12)
            for tensor in (self.eps_tensor, self.mu_tensor)
            for i, j in permutations(range(3), 2)
        )

    def flat_eps_tensor(self):
        return self.eps_tensor.reshape(3, 3, -1)

    def flat_mu_tensor(self):
        return self.mu_tensor.reshape(3, 3, -1)


def _tensor(label: str, shape: tuple[int, int], components: tuple) -> np.ndarray:
    tensor = np.zeros((3, 3, *shape), dtype=np.complex128)
    for suffix, values in zip(
        ("xx", "yy", "zz", "xy", "xz", "yx", "yz", "zx", "zy"), components, strict=True
    ):
        row, col = map("xyz".index, suffix)
        if values is None and not (label == "eps" and suffix == "xx"):
            if row == col:
                # Missing epsilon diagonals inherit xx. Mu defaults to vacuum.
                tensor[row, col] = tensor[0, 0] if label == "eps" else 1.0
            continue
        array = np.asarray(values, dtype=np.complex128)
        if array.shape != shape:
            raise ValueError(f"{label}_{suffix} must have shape {shape}")
        tensor[row, col] = array
    return tensor


def _integer(name, value, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must contain integers")
    try:
        result = index(cast(SupportsIndex, value))
    except TypeError as exc:
        raise ValueError(f"{name} must contain integers") from exc
    if result < minimum:
        qualifier = "non-negative" if minimum == 0 else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return int(result)
