"""Sparse constituent data for causal diagonal Farjadpour interfaces."""

from dataclasses import dataclass

import numpy as np

from beamz.design.dispersion import PoleResidue
from beamz.devices._immutable import readonly_array

_ELECTRIC = frozenset(("Ex", "Ey", "Ez"))


@dataclass(frozen=True)
class DispersiveInterface:
    component: str
    indices: np.ndarray
    fractions: np.ndarray
    normal_squared: np.ndarray
    materials: tuple

    def __post_init__(self):
        indices = np.asarray(self.indices, dtype=np.int64)
        fractions = np.asarray(self.fractions, dtype=float)
        normal = np.asarray(self.normal_squared, dtype=float)
        if self.component not in _ELECTRIC:
            raise ValueError("Interface component must be electric.")
        count = indices.size
        if indices.ndim != 1 or np.any(indices < 0) or np.unique(indices).size != count:
            raise ValueError("Interface indices must be unique nonnegative integers.")
        expected = (len(self.materials), count)
        if fractions.shape != expected or normal.shape != indices.shape:
            raise ValueError("Interface arrays have incompatible shapes.")
        if not (fractions >= 0).all() or not np.allclose(
            fractions.sum(axis=0), 1, atol=1e-8
        ):
            raise ValueError("Interface fractions must sum to one.")
        if not (normal.min(initial=0) >= 0 and normal.max(initial=1) <= 1):
            raise ValueError("Interface normal weights must be in [0,1].")
        if any(
            np.ndim(m.permittivity) or np.ndim(m.conductivity) or m.conductivity != 0
            for m in self.materials
        ):
            raise ValueError(
                "Polarized dispersive interfaces require scalar media without separate Ohmic conductivity; represent loss with poles."
            )
        if not any(isinstance(m, PoleResidue) for m in self.materials):
            raise ValueError(
                "A dispersive interface requires at least one pole-residue medium."
            )
        assign = object.__setattr__
        assign(self, "indices", readonly_array(indices))
        assign(self, "fractions", readonly_array(fractions))
        assign(self, "normal_squared", readonly_array(normal))
        assign(self, "materials", tuple(self.materials))

    def cache_spec(self):
        return (
            self.component,
            self.indices,
            self.fractions,
            self.normal_squared,
            tuple(m.cache_spec() for m in self.materials),
        )
