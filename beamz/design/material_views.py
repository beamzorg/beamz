"""Frequency-domain views of a material grid for modal solves.

Mode solvers need static coefficients. For grids with tensor poles, these
views fold ``Re chi(frequency)`` into every constitutive support so a CW mode
solved at that frequency sees the medium the time stepper propagates. Electric
poles fold into permittivity; magnetic tensor poles fold into permeability on
the H supports and cell centers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import jax.numpy as jnp
import numpy as np

from beamz.constitutive import collocate_yee_component, expand_packed
from beamz.design.discretization import _SUPPORTS
from beamz.lattice import (
    _MATERIAL_SUPPORTS,
    _TENSOR,
    _axis_index,
    _YeeWindow,
    component_shapes,
)


def foldable(medium) -> bool:
    """Whether a medium's poles can be frozen into static mode-solver tensors.

    Symmetric electric and magnetic tensor poles can. Gyrotropic
    (non-reciprocal) poles cannot; ports must avoid such media, which
    compilation enforces.
    """
    from beamz.design.anisotropic import GyrotropicPole

    poles = (*medium.electric_poles, *medium.magnetic_poles)
    return not any(isinstance(pole, GyrotropicPole) for pole in poles)


def _pole_arrays(medium, family: str = "E"):
    """Pole parameters of one family as plain arrays (resonance, damping, W[, B]).

    The ``E'`` coupling ``B`` of CCPR poles is appended only when some pole
    has one, so Lorentz-only foldings keep their three-array layout.
    """
    poles = medium.electric_poles if family == "E" else medium.magnetic_poles
    arrays = (
        np.array([p.resonance for p in poles], dtype=np.float64),
        np.array([p.damping for p in poles], dtype=np.float64),
        np.array([p.weight for p in poles], dtype=np.float64).reshape(-1, 6),
    )
    if any(getattr(p, "has_edot", False) for p in poles):
        arrays += (np.stack([p.edot_packed for p in poles]),)
    return arrays


def _packed_susceptibility(
    resonance, damping, weight, frequency, edot=None
) -> np.ndarray:
    """Real part of sum_p (W_p - i w B_p) / (w_p^2 - w^2 - i g_p w), packed (6,)."""
    omega = 2.0 * np.pi * float(frequency)
    response = 1.0 / (resonance**2 - omega**2 - 1j * damping * omega)
    numerator = weight if edot is None else weight - 1j * omega * np.asarray(edot)
    return np.real(np.sum(response[:, None] * numerator, axis=0))


@dataclass(frozen=True)
class DispersionFolding:
    """Precomputed data to freeze electric tensor poles at any frequency.

    Base coefficients and each medium's volume fraction on every support (cells,
    Yee sites, shared nodes) are collocated once on the full grid. Folding a
    frequency is then elementwise: ``eps(f) = eps_inf + sum_m fraction_m
    Re chi_m(f)``. ``crop`` keeps the same exact values for a monitor-local
    snapshot. Only arrays and numbers are stored, so results archives can
    serialize it.
    """

    components: tuple
    poles: tuple  # per medium: (resonance, damping, weight (P, 6)[, edot (P, 6)])
    cell_fraction: tuple  # per medium: cell array
    site_fraction: tuple  # per medium: {component: support array}
    node_fraction: tuple  # per medium: node array or None
    base_cell: np.ndarray  # packed (6, ...) cell eps_inf
    base_yee_materials: Mapping  # {"eps_x": array, ...} present in the source
    base_yee_tensors: Mapping  # packed support tensors, incl. eps_node, or {}
    # Magnetic poles, present only when some folded medium has them. Cell
    # coefficients reuse ``cell_fraction``; H sites carry their own fractions.
    magnetic_poles: tuple = ()  # per medium: (resonance, damping, weight (P, 6))
    h_site_fraction: tuple = ()  # per medium: {component: support array}
    base_magnetic_tensors: Mapping = field(default_factory=dict)  # mu_h*, mu_cell
    base_mu_yee_materials: Mapping = field(default_factory=dict)  # {"mu_hx": ...}

    @classmethod
    def from_material_grid(cls, material_grid, *, media=None) -> DispersionFolding:
        pol = material_grid.polarization
        supports = _SUPPORTS[pol if len(material_grid.shape) == 2 else None].values()
        electric = tuple(
            site.component for site in supports if site.cell == "permittivity"
        )
        magnetic = tuple(
            site.component for site in supports if site.cell == "permeability"
        )
        shapes = component_shapes(tuple(material_grid.shape), pol or "tm")
        shapes["Node"] = tuple(n + 1 for n in material_grid.shape)
        shapes["Cell"] = material_grid.shape

        def at(values, target: str) -> np.ndarray:
            values = collocate_yee_component(values, "Cell", target, shapes[target])
            return np.asarray(values, dtype=np.float64)

        def sites(components) -> tuple:
            return tuple({c: at(f, c) for c in components} for f in cells)

        def diagonals(components) -> Mapping:
            yee = material_grid.yee_materials
            names = (_TENSOR[component] for component in components)
            return MappingProxyType(
                {
                    name: np.asarray(yee[name], dtype=float)
                    for name in names
                    if name in yee
                }
            )

        if media is None:
            media = material_grid.tensor_dispersion
        media = tuple((m, f) for m, f in media if foldable(m))
        poles = tuple(_pole_arrays(m) for m, _ in media)
        cells = tuple(np.asarray(f, dtype=np.float64) for _, f in media)
        coupled = len(electric) > 1 and (
            bool(material_grid.yee_tensors)
            or any(np.any(packed[:, 3:] != 0.0) for p in poles for packed in p[2:])
        )
        base = expand_packed(
            material_grid.tensors.get(
                "epsilon", np.asarray(material_grid.permittivity)[None]
            )
        )
        epsilon = diagonals(electric)
        tensors = {}
        if coupled:
            for component in (*electric, "Node"):
                name = _TENSOR[component]
                if name in material_grid.yee_tensors:
                    tensors[name] = expand_packed(material_grid.yee_tensors[name])
                else:
                    data = np.stack([at(v, component) for v in base])
                    # Keep the smoothed self-diagonal the propagation uses.
                    if name in epsilon:
                        data[_axis_index(component)] = epsilon[name]
                    tensors[name] = data

        extra: dict = {}
        if any(m.magnetic_poles for m, _ in media):
            # Supports absent from a non-magnetic background carry identity.
            mu = {}
            for component in (*magnetic, "Cell"):
                name = _TENSOR[component]
                data = material_grid.magnetic_tensors.get(name)
                if data is None:
                    mu[name] = np.zeros((6, *shapes[component]))
                    mu[name][:3] = 1.0
                else:
                    mu[name] = expand_packed(data).copy()
            extra = dict(
                magnetic_poles=tuple(_pole_arrays(m, "H") for m, _ in media),
                h_site_fraction=sites(magnetic),
                base_magnetic_tensors=MappingProxyType(mu),
                base_mu_yee_materials=diagonals(magnetic),
            )
        return cls(
            electric,
            poles,
            cells,
            sites(electric),
            tuple(at(f, "Node") if coupled else None for f in cells),
            base,
            epsilon,
            MappingProxyType(tensors),
            **extra,
        )

    def overlaps(self) -> bool:
        return any(np.any(f > 1e-7) for f in self.cell_fraction)

    def crop(self, cells: tuple, supports: tuple) -> DispersionFolding:
        """Restrict to a snapshot: ``cells`` for cell arrays, ``supports`` else."""

        def cut(array, parts: tuple) -> np.ndarray:
            return np.asarray(array)[tuple(parts)].copy()

        def sites(group: tuple) -> tuple:
            return tuple({c: cut(a, supports) for c, a in row.items()} for row in group)

        def fields(group: Mapping, *, packed: bool = False) -> Mapping:
            if packed:
                result = _YeeWindow(cells).packed(group, supports=supports, copy=True)
            else:
                result = {name: cut(value, supports) for name, value in group.items()}
            return MappingProxyType(result)

        return DispersionFolding(
            self.components,
            self.poles,
            tuple(cut(f, cells) for f in self.cell_fraction),
            sites(self.site_fraction),
            tuple(None if f is None else cut(f, supports) for f in self.node_fraction),
            cut(self.base_cell, (slice(None), *cells)),
            fields(self.base_yee_materials),
            fields(self.base_yee_tensors, packed=True),
            self.magnetic_poles,
            sites(self.h_site_fraction),
            fields(self.base_magnetic_tensors, packed=True),
            fields(self.base_mu_yee_materials),
        )

    def fold(self, frequency: float) -> dict:
        """Static coefficients at ``frequency``: scalar, cell, Yee, and node arrays."""
        yee_materials = {}

        def family(
            poles: tuple, sites: tuple, diagonals: Mapping, bases: Mapping
        ) -> dict:
            chis = [
                _packed_susceptibility(r, d, w, frequency, *edot)
                for r, d, w, *edot in poles
            ]

            def add(name: str, base: np.ndarray, *, packed: bool) -> np.ndarray:
                if name == "eps_node":
                    fractions = self.node_fraction
                elif name in ("epsilon", "mu_cell"):
                    fractions = self.cell_fraction
                else:
                    component = _MATERIAL_SUPPORTS[name].component
                    fractions = (row[component] for row in sites)
                out = np.array(base, dtype=np.float64, copy=True)
                for chi, fraction in zip(chis, fractions, strict=True):
                    weight = (
                        chi.reshape((6,) + (1,) * fraction.ndim)
                        if packed
                        else chi[_axis_index(name)]
                    )
                    out += weight * fraction
                return out

            for k, v in diagonals.items():
                yee_materials[k] = add(k, v, packed=False)
            return {k: add(k, v, packed=True) for k, v in bases.items()}

        electric = family(
            self.poles,
            self.site_fraction,
            self.base_yee_materials,
            {"epsilon": self.base_cell, **self.base_yee_tensors},
        )
        cell = electric.pop("epsilon")
        axes = [_axis_index(c) for c in self.components]
        folded = {
            "permittivity": np.mean(cell[axes], axis=0),
            "epsilon": cell,
            "yee_materials": yee_materials,
            "yee_tensors": electric,
        }
        if self.magnetic_poles:
            magnetic = family(
                self.magnetic_poles,
                self.h_site_fraction,
                self.base_mu_yee_materials,
                self.base_magnetic_tensors,
            )
            mu = magnetic["mu_cell"]
            axes = [_axis_index(k) for k in magnetic if k != "mu_cell"]
            folded.update(
                mu=mu, permeability=np.mean(mu[axes], axis=0), magnetic_tensors=magnetic
            )
        return folded


def _media_in(material_grid, cells):
    return tuple(
        (medium, fraction)
        for medium, fraction in material_grid.tensor_dispersion
        if np.any(fraction[cells] > 1e-7)
    )


def mode_port_folding(material_grid, port=None) -> DispersionFolding | None:
    """Prepare just the tensor poles sampled by this source or monitor."""
    if material_grid is None or not material_grid.tensor_dispersion:
        return None
    media = material_grid.tensor_dispersion
    if port is not None:
        cells = _port_window(material_grid, port.center, port.size, port=port)
        media = _media_in(material_grid, cells)
    return (
        DispersionFolding.from_material_grid(material_grid, media=media)
        if media
        else None
    )


def static_material_grid(material_grid, frequency: float, *, folding=None):
    """Fold tensor poles into static coefficients at one frequency.

    The returned grid carries ``eps_inf + Re chi(frequency)`` on every
    constitutive support (cells, Yee sites, and the shared nodes), which is the
    material a CW mode solve at that frequency must see. Grids without tensor
    poles are returned unchanged.
    """

    if not material_grid.tensor_dispersion:
        return material_grid
    if folding is None:
        folding = DispersionFolding.from_material_grid(material_grid)
    folded = folding.fold(frequency)
    tensors = {**material_grid.tensors, "epsilon": folded["epsilon"]}
    if "mu" in folded:
        tensors["mu"] = folded["mu"]
    return replace(
        material_grid,
        permittivity=folded["permittivity"],
        permeability=folded.get("permeability", material_grid.permeability),
        tensors=tensors,
        yee_materials={**material_grid.yee_materials, **folded["yee_materials"]},
        yee_tensors={**material_grid.yee_tensors, **folded["yee_tensors"]},
        magnetic_tensors=folded.get("magnetic_tensors", material_grid.magnetic_tensors),
        tensor_dispersion=(),
    )


class FrequencyFields:
    """Compiled-lattice view whose materials are frozen at one frequency."""

    def __init__(self, fields, frequency: float, *, folding=None):
        self._fields = fields
        self.material_grid = static_material_grid(
            fields.material_grid, frequency, folding=folding
        )
        self.permittivity = jnp.asarray(self.material_grid.permittivity)
        self.permeability = jnp.asarray(self.material_grid.permeability)

    def __getattr__(self, name):
        return getattr(self._fields, name)


def fields_at_frequency(fields, frequency: float, port=None):
    """Return ``fields`` with tensor poles frozen at ``frequency`` for mode solves.

    With ``port`` (any object with ``center`` and ``size``), the view is only
    built when the padded modal aperture reaches tensor-pole media.
    """
    folding = mode_port_folding(getattr(fields, "material_grid", None), port)
    if folding is not None:
        return FrequencyFields(fields, frequency, folding=folding)
    return fields


def port_cells(material_grid, center, size, *, port=None) -> np.ndarray:
    """Cells supporting the padded modal aperture, in material storage order."""
    cells = np.zeros(material_grid.shape, dtype=bool)
    cells[_port_window(material_grid, center, size, port=port)] = True
    return cells


def _port_window(material_grid, center, size, *, port=None):
    from beamz.devices._placement import (
        snap_rectilinear_cell_center,
        snap_rectilinear_edge_interval,
    )
    from beamz.devices.modes.spatial.plane import (
        TENSOR_MODE_NORMAL_HALO,
        mode_plane_normal_bounds,
    )
    from beamz.devices.modes.support.policy import solve_interval

    spec = getattr(port, "mode_spec", None)
    direction = getattr(port, "direction", None)
    region = []
    pads = iter(getattr(spec, "solver_padding_cells", (0, 0)))
    for i, axis in enumerate("xyz"[: len(material_grid.shape)]):
        edges = material_grid.grid.axis_edges(axis)
        edges = edges - edges[0]  # Port coordinates are solver-local.
        count = len(edges) - 1
        c, extent = center[i], size[i]
        if extent > 1e-15:
            bounds = snap_rectilinear_edge_interval(
                c - extent / 2, c + extent / 2, edges
            )
            lo, hi = solve_interval(bounds.start, bounds.stop, count, next(pads))
            # The boundary Yee sites also sample the adjacent material cells.
            lo, hi = max(0, lo - 1), min(count, hi + 1)
        else:
            index, _ = snap_rectilinear_cell_center(c, edges)
            if len(material_grid.shape) == 3:
                left = index if direction == "-" else max(0, index - 1)
                right = index if direction == "+" else min(count - 1, index + 1)
                lo, hi = mode_plane_normal_bounds(
                    left, right, count, TENSOR_MODE_NORMAL_HALO + 1
                )
            else:
                lo, hi = max(0, index - 1), min(count, index + 2)
        region.append(slice(lo, hi))
    return tuple(reversed(region))
