"""Coupled trapezoidal ADE updates for scalar pole-residue media."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from beamz._region_array import active_bounds
from beamz.const import EPS_0
from beamz.constitutive import _as_material
from beamz.lattice import _YeeWindow
from beamz.simulation.compile.physics import anisotropic, interface_dispersion
from beamz.simulation.compile.physics.interface_dispersion import (
    _seam_widths,
    _trapezoid,
)


@dataclass(frozen=True)
class PolarizationRegion:
    component: str
    slices: tuple[slice, ...]
    a: object
    b: object
    weights: object
    shape: tuple[int, ...]


@dataclass(frozen=True)
class DispersionPlan:
    regions: tuple[PolarizationRegion, ...]
    coefficients: tuple[tuple[str, object, object, object], ...]
    interfaces: tuple = ()
    complex_fields: bool = False
    anisotropic: Any = None

    @property
    def scalar_state_count(self) -> int:
        return len(self.regions) + len(self.interfaces)


def periodic_support_average(value, cell_shape, periodic_axes, geometry=None):
    """Join the two half-support volumes at each periodic electric seam."""
    value = np.array(value, copy=True)
    if value.ndim != len(cell_shape):
        return value
    seams = _seam_widths(value.shape, cell_shape, periodic_axes, geometry)
    for axis, low, high in seams:
        planes = np.moveaxis(value, axis, 0)
        first, last = float(low), float(high)
        planes[0] = planes[-1] = (first * planes[0] + last * planes[-1]) / (
            first + last
        )
    return value


def compile_dispersion(
    grid,
    dt,
    periodic_axes=frozenset(),
    *,
    complex_fields=False,
    electric_inverse=None,
):
    regions = []
    alpha = {}
    cell_shape = grid.material_grid.shape
    shape = (-1,) + (1,) * len(cell_shape)
    for medium, supports in grid.material_grid.dispersion:
        # Coefficients depend on the material, not the staggered component.
        decay, drive, response = interface_dispersion._pole_coefficients(
            *_trapezoid(medium.poles, dt), 0, complex_fields, shape
        )
        for component, weight in supports.items():
            weight = np.asarray(weight)
            if periodic_axes:
                weight = periodic_support_average(
                    weight, cell_shape, periodic_axes, grid.geometry
                )
            active = weight > 1e-7
            if not active.any():
                continue
            slices = _YeeWindow.from_bounds(active_bounds(active)).cells
            cropped = np.asarray(weight[slices], dtype=np.float32)
            weights = jnp.asarray(cropped)
            state_shape = (len(decay), *weights.shape)
            region = PolarizationRegion(
                component.lower(), slices, decay, drive, weights, state_shape
            )
            regions.append(region)
            if component not in alpha:
                alpha[component] = np.zeros(weight.shape, dtype=np.float64)
            alpha[component][slices] += response * cropped
    interfaces = interface_dispersion.compile_interfaces(
        grid, dt, periodic_axes, complex_fields=complex_fields
    )
    for interface in interfaces:
        name = interface.component.capitalize()
        if name not in alpha:
            alpha[name] = np.zeros(grid.component_shapes[name], dtype=float)
        indices = np.asarray(interface.indices)
        np.add.at(alpha[name].reshape(-1), indices, np.asarray(interface.delta))
    coefficients = []
    for component, response in alpha.items():
        axis = component[-1].lower()
        loss = dt / (2 * EPS_0) * np.asarray(getattr(grid, f"sig_{axis}"))
        base = np.asarray(getattr(grid, f"eps_{axis}")) + loss
        denominator = base + response
        if not np.isfinite(denominator).all() or np.any(denominator <= 0):
            raise ValueError(
                "Dispersive update has nonpositive denominator; reduce timestep or refit medium."
            )
        values = base / denominator, 1 / denominator, response
        coefficients.append((component.lower(), *map(_as_material, values)))
    tensors = anisotropic.compile_anisotropic(
        grid, dt, periodic_axes, electric_inverse=electric_inverse
    )
    return DispersionPlan(
        tuple(regions), tuple(coefficients), interfaces, complex_fields, tensors
    )


def initial_polarization(plan, continuation=None):
    """Allocate auxiliary media state: scalar ADE states, then tensor poles."""
    shapes = tuple(region.shape for region in (*plan.regions, *plan.interfaces))
    if continuation is not None and continuation.polarization:
        old = continuation.polarization
        if plan.anisotropic is not None:
            shapes += plan.anisotropic.state_shapes
        if tuple(value.shape for value in old) != shapes:
            raise ValueError(
                "Continuation polarization does not match dispersive material layout."
            )
        return old
    fresh = tuple(jnp.zeros(shape, dtype=jnp.complex64) for shape in shapes)
    if plan.anisotropic is not None:
        fresh += anisotropic.initial_states(
            plan.anisotropic, jnp.complex64 if plan.complex_fields else jnp.float32
        )
    return fresh


def _update_tensor_states(update, old, state, plan, native):
    """Run ``update`` on the tensor-pole states that follow the scalar ones."""
    split = plan.scalar_state_count
    poles = state.polarization
    state, tail = update(old, state, plan.anisotropic, poles[split:], native)
    return state._replace(polarization=poles[:split] + tuple(tail))


def update_anisotropic_magnetic(old, state, plan, native=False):
    """Apply tensor permeability and magnetic poles after the H kernel."""
    return _update_tensor_states(anisotropic.update_magnetic, old, state, plan, native)


def update_anisotropic_electric(old, state, plan, native=False):
    """Apply electric tensor poles after the E kernel and its sources."""
    return _update_tensor_states(anisotropic.update_electric, old, state, plan, native)


def update_dispersion(old, state, plan):
    if not plan.scalar_state_count:
        return state
    histories = {
        name: jnp.zeros_like(getattr(state, name)) for name, *_ in plan.coefficients
    }
    # Polarization is ordered as bulk poles, interface poles, then tensor states.
    # Only the first two segments participate in this constitutive update.
    poles = state.polarization
    split = len(plan.regions)
    bulk = tuple(zip(plan.regions, poles[:split], strict=True))
    interfaces = poles[split : plan.scalar_state_count]
    for region, pole in bulk:
        change = interface_dispersion._pole_sum(
            (region.a - 1) * pole, 0, plan.complex_fields
        )
        name = region.component
        histories[name] = histories[name].at[region.slices].add(change)
    contexts = []
    for interface, pole in zip(plan.interfaces, interfaces, strict=True):
        name = interface.component
        history, context = interface_dispersion.interface_history(
            interface, pole, getattr(old, name), complex_fields=plan.complex_fields
        )
        contexts.append((interface, pole, context))
        value = histories[name]
        histories[name] = (
            value.reshape(-1).at[interface.indices].add(history).reshape(value.shape)
        )

    fields = {
        name: ratio * getattr(state, name)
        - inverse * (histories[name] + response * getattr(old, name))
        for name, ratio, inverse, response in plan.coefficients
    }
    advanced = []
    for region, pole in bulk:
        name, part = region.component, region.slices
        drive = getattr(old, name)[part] + fields[name][part]
        advanced.append(region.a * pole + region.b * region.weights * drive)
    for region, pole, context in contexts:
        field = fields[region.component]
        advanced.append(
            interface_dispersion.advance_interface(region, pole, context, field)
        )
    advanced.extend(poles[plan.scalar_state_count :])
    return state._replace(**fields, polarization=tuple(advanced))
