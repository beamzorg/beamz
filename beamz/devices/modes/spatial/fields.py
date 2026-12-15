"""Shared field operations for BeamZ-native modes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING as TYPE_CHECKING
from typing import Literal, cast, get_args

import numpy as np

from beamz.const import LIGHT_SPEED
from beamz.lattice import _CYCLIC, component_axis_offsets_3d, plane_axes_3d

AxisName = Literal["x", "y", "z"]
DirectionName = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
ComponentIndex = tuple[slice | int, slice | int, slice | int]
SIGNED_AXES = frozenset(get_args(DirectionName))
AXES: tuple[AxisName, AxisName, AxisName] = ("x", "y", "z")
CYCLIC_AXES: dict[AxisName, tuple[AxisName, AxisName]] = {
    axis: (AXES[a], AXES[b]) for axis, (a, b) in zip(AXES, _CYCLIC, strict=True)
}

_TANGENTIAL_COMPONENTS = {
    axis: ("E" + first, "E" + second, "H" + second, "H" + first)
    for axis, (first, second) in CYCLIC_AXES.items()
}


def solver_axes(axis: str) -> tuple[AxisName, AxisName]:
    """Cartesian tangents, distinct from storage order and the cyclic flux basis."""
    return cast(tuple[AxisName, AxisName], plane_axes_3d(axis)[::-1])


def _direction_sign(direction: str) -> float:
    return 1.0 if str(direction).startswith("+") else -1.0


def _complex_profiles(profiles: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: np.asarray(value, complex) for name, value in profiles.items()}


def _dominant_phase(field: np.ndarray) -> float:
    flat = np.asarray(field, dtype=np.complex128).reshape(-1)
    return float(np.angle(flat[np.argmax(abs(flat))])) if flat.size else 0.0


def _axis_index(indices: ComponentIndex | None, axis: str) -> int | None:
    if indices is None:
        return None
    value = indices["zyx".index(axis)]
    return None if isinstance(value, slice) else int(value)


def _axis_positions(component, indices, axis, resolution, grid, *, extend=False):
    """Carrier coordinates on the compact launch lattice, including wall padding."""
    stagger = component_axis_offsets_3d(component)[axis]
    if grid is None:
        return (indices + (0.5 + stagger)) * float(resolution)
    positions = grid.axis_edges(axis)[1:] if stagger else grid.centers(axis)
    clipped = np.clip(indices, 0, len(positions) - 1)
    if extend:
        return positions[clipped] + (indices - clipped) * grid.cell_widths(axis)[-1]
    return positions[clipped]


def _axis_coordinate(
    component: str, index: int | None, axis: str, resolution: float, grid=None
) -> float:
    if index is None:
        return 0.0
    return float(_axis_positions(component, int(index), axis, resolution, grid))


def _numeric_wave_number(
    omega: float, dt: float | None, resolution: float, neff: complex
) -> float:
    neff_real = max(float(np.real(neff)), 1e-30)
    physical = float(omega) * neff_real / LIGHT_SPEED
    if dt is None:
        return physical
    courant = LIGHT_SPEED * float(dt) / (neff_real * float(resolution))
    if not 1e-30 < courant < np.inf:
        return physical
    rhs = np.sin(0.5 * float(omega) * float(dt)) / courant
    numeric = (2.0 / float(resolution)) * np.arcsin(np.clip(rhs, -1.0, 1.0))
    return float(numeric) if 0.0 < numeric < np.inf else physical


def _phase_delay(omega: float, wave_number: float, distance: float) -> float:
    return float(wave_number) * float(distance) / max(abs(float(omega)), 1e-30)


def _modal_overlap(
    fields: Mapping[str, np.ndarray],
    mode: Mapping[str, np.ndarray],
    axis: str,
    measure,
    direction_sign: float = 1.0,
) -> np.complex128:
    e1, e2, h2, h1 = _TANGENTIAL_COMPONENTS[axis]
    by_component = isinstance(measure, Mapping)

    def paired_term(e_name, h_name, sign):
        entries = (fields, e_name), (mode, h_name), (mode, e_name), (fields, h_name)
        arrays = [
            np.asarray(p[name], np.complex128).reshape(-1) if name in p else None
            for p, name in entries
        ]
        size = min((a.size for a in arrays if a is not None and a.size), default=0)
        if not size:
            return np.complex128(0.0)
        ef, hm, em, hf = (
            np.zeros(size, complex) if a is None else a[:size] for a in arrays
        )
        weights = np.asarray(measure[e_name] if by_component else measure, float)
        if by_component or weights.ndim:
            weights = weights.reshape(-1)[:size]
        return np.complex128(
            np.sum(weights * sign * (ef * np.conjugate(hm) + np.conjugate(em) * hf))
        )

    overlap = paired_term(e1, h2, 1.0) + paired_term(e2, h1, -1.0)
    return np.complex128(0.25 * float(direction_sign) * overlap)


def _modal_power(
    profiles: Mapping[str, np.ndarray], axis: str, measure, direction_sign: float = 1.0
) -> float:
    return float(_modal_overlap(profiles, profiles, axis, measure, direction_sign).real)


_TINY = float(np.finfo(float).tiny)


def _unit_amplitude(power, *, minimum=_TINY, max_scale=None):
    if not minimum < abs(power) < np.inf:
        return 1.0
    scale = np.sqrt(1.0 / abs(power))
    if max_scale is not None:
        scale = np.clip(scale, 1.0 / max_scale, max_scale)
    return float(scale)


def _normalize_profiles(
    profiles: dict[str, np.ndarray],
    axis: str,
    measure,
    direction_sign: float = 1.0,
    *,
    max_scale: float | None = None,
) -> float:
    power = _modal_power(profiles, axis, measure, direction_sign)
    if _TINY < abs(power) < np.inf:
        scale = _unit_amplitude(power, max_scale=max_scale)
        for name, values in profiles.items():
            profiles[name] = np.asarray(values, dtype=np.complex128) * scale
    return power
