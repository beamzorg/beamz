"""Coupled trapezoidal ADE updates for scalar pole-residue media."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from beamz._region_array import active_bounds
from beamz.const import EPS_0
from beamz.simulation.interface_dispersion import (
    advance_interface,
    compile_interfaces,
    interface_history,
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
    for axis in sorted(periodic_axes):
        if value.shape[axis] != cell_shape[axis] + 1:
            continue
        planes = np.moveaxis(value, axis, 0)
        first = last = 1.0
        if geometry is not None:
            widths = geometry.cell_widths("zyx"[-value.ndim :][axis])
            first, last = float(widths[0]), float(widths[-1])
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
    for medium, supports in grid.material_grid.dispersion:
        poles = np.asarray(medium.poles, dtype=complex)
        scaled = dt * poles[:, 0]
        a = (2 + scaled) / (2 - scaled)
        b = dt * poles[:, 1] / (2 - scaled)
        response = 2 * b.real.sum()
        # A complex field drives conjugate poles independently.
        if complex_fields:
            a = np.concatenate((a, a.conj()))
            b = np.concatenate((b, b.conj()))
        # Coefficients depend on the material, not the staggered component.
        shape = (-1,) + (1,) * len(grid.material_grid.shape)
        a_device = jnp.asarray(a.reshape(shape), dtype=jnp.complex64)
        b_device = jnp.asarray(b.reshape(shape), dtype=jnp.complex64)
        for component, weight in supports.items():
            if periodic_axes:
                weight = periodic_support_average(
                    weight, grid.material_grid.shape, periodic_axes, grid.geometry
                )
            else:
                weight = np.asarray(weight)
            active = weight > 1e-7
            if not active.any():
                continue
            slices = tuple(slice(*bounds) for bounds in active_bounds(active))
            cropped = np.asarray(weight[slices], dtype=np.float32)
            region = PolarizationRegion(
                component.lower(),
                slices,
                a_device,
                b_device,
                jnp.asarray(cropped),
                (len(a), *cropped.shape),
            )
            regions.append(region)
            if component not in alpha:
                alpha[component] = np.zeros(weight.shape, dtype=np.float64)
            alpha[component][slices] += response * cropped
    interfaces = compile_interfaces(
        grid, dt, periodic_axes, complex_fields=complex_fields
    )
    for interface in interfaces:
        name = interface.component.capitalize()
        if name not in alpha:
            alpha[name] = np.zeros(grid.component_shapes[name], dtype=float)
        np.add.at(
            alpha[name].reshape(-1),
            np.asarray(interface.indices),
            np.asarray(interface.delta),
        )
    coefficients = []
    for component, response in alpha.items():
        axis = component[-1].lower()
        base = np.asarray(getattr(grid, f"eps_{axis}")) + dt / (2 * EPS_0) * np.asarray(
            getattr(grid, f"sig_{axis}")
        )
        denominator = base + response
        if not np.isfinite(denominator).all() or np.any(denominator <= 0):
            raise ValueError(
                "Dispersive update has nonpositive denominator; reduce timestep or refit medium."
            )
        coefficients.append(
            (
                component.lower(),
                jnp.asarray(base / denominator, dtype=jnp.float32),
                jnp.asarray(1 / denominator, dtype=jnp.float32),
                jnp.asarray(response, dtype=jnp.float32),
            )
        )
    from beamz.simulation.anisotropic import compile_anisotropic

    return DispersionPlan(
        tuple(regions),
        tuple(coefficients),
        interfaces,
        complex_fields,
        compile_anisotropic(grid, dt, periodic_axes, electric_inverse=electric_inverse),
    )


def initial_polarization(plan, continuation=None):
    """Allocate auxiliary media state: scalar ADE states, then tensor poles."""
    regions = (*plan.regions, *plan.interfaces)
    if continuation is not None and continuation.polarization:
        old = continuation.polarization
        shapes = [r.shape for r in regions]
        if plan.anisotropic is not None:
            shapes.extend(s for r in plan.anisotropic.regions for s in r.state_shapes)
        if [q.shape for q in old] != shapes:
            raise ValueError(
                "Continuation polarization does not match dispersive material layout."
            )
        return old
    fresh = tuple(jnp.zeros(r.shape, dtype=jnp.complex64) for r in regions)
    if plan.anisotropic is not None:
        from beamz.simulation.anisotropic import initial_states

        fresh += initial_states(
            plan.anisotropic, jnp.complex64 if plan.complex_fields else jnp.float32
        )
    return fresh


def _update_tensor_states(update, old, state, plan, native):
    """Run ``update`` on the tensor-pole states that follow the scalar ones."""
    head = state.polarization[: plan.scalar_state_count]
    tail = state.polarization[plan.scalar_state_count :]
    state, tail = update(old, state, plan.anisotropic, tail, native)
    return state._replace(polarization=head + tuple(tail))


def update_anisotropic_magnetic(old, state, plan, native=False):
    """Apply tensor permeability and magnetic poles after the H kernel."""
    from beamz.simulation.anisotropic import update_magnetic

    return _update_tensor_states(update_magnetic, old, state, plan, native)


def update_anisotropic_electric(old, state, plan, native=False):
    """Apply electric tensor poles after the E kernel and its sources."""
    from beamz.simulation.anisotropic import update_electric

    return _update_tensor_states(update_electric, old, state, plan, native)


def update_dispersion(old, state, plan):
    if not plan.regions and not plan.interfaces:
        return state
    histories = {
        name: jnp.zeros_like(getattr(state, name)) for name, *_ in plan.coefficients
    }
    bulk_states = state.polarization[: len(plan.regions)]
    interface_states = state.polarization[len(plan.regions) :]
    for region, q in zip(plan.regions, bulk_states, strict=True):
        total = jnp.sum((region.a - 1) * q, axis=0)
        change = total if plan.complex_fields else 2 * jnp.real(total)
        histories[region.component] = (
            histories[region.component].at[region.slices].add(change)
        )
    contexts = []
    for interface, q in zip(plan.interfaces, interface_states, strict=True):
        history, context = interface_history(
            interface,
            q,
            getattr(old, interface.component),
            complex_fields=plan.complex_fields,
        )
        contexts.append(context)
        value = histories[interface.component]
        histories[interface.component] = (
            value.reshape(-1).at[interface.indices].add(history).reshape(value.shape)
        )
    fields = {}
    for name, ratio, inverse, response in plan.coefficients:
        fields[name] = ratio * getattr(state, name) - inverse * (
            histories[name] + response * getattr(old, name)
        )
    polarization = tuple(
        region.a * q
        + region.b
        * region.weights
        * (
            getattr(old, region.component)[region.slices]
            + fields[region.component][region.slices]
        )
        for region, q in zip(plan.regions, bulk_states, strict=True)
    )
    polarization += tuple(
        advance_interface(interface, q, context, fields[interface.component])
        for interface, q, context in zip(
            plan.interfaces, interface_states, contexts, strict=True
        )
    )
    # Tensor-pole states (if any) follow the scalar states and advance elsewhere.
    polarization += tuple(state.polarization[plan.scalar_state_count :])
    return state._replace(**fields, polarization=polarization)
