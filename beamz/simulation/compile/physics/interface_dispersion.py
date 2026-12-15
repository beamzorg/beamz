"""Constituent-field realization of the harmonic dispersive normal response.

Normal constituents share D; their fraction-weighted electric fields sum to E.
Eliminating constituent E at each trapezoidal step avoids fitted effective poles.
"""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from beamz.constitutive import _as_material


@dataclass(frozen=True)
class InterfacePlan:
    component: str
    indices: object
    fractions: object
    weight: object
    epsilon: object
    a: object
    b: object
    response: object
    harmonic_inf: object
    harmonic_step: object
    delta: object
    shape: tuple[int, ...]


def _trapezoid(pairs, dt):
    poles, residues = np.asarray(pairs, dtype=complex).T
    scaled = dt * poles
    denominator = 2 - scaled
    return (2 + scaled) / denominator, dt * residues / denominator


def _pole_coefficients(decay, drive, axis, complex_fields, shape=None):
    # A complex field drives conjugate poles independently.
    response = 2 * drive.real.sum(axis=axis)
    if complex_fields:
        decay = np.concatenate((decay, decay.conj()), axis=axis)
        drive = np.concatenate((drive, drive.conj()), axis=axis)
    shape = shape or decay.shape
    return (
        jnp.asarray(decay.reshape(shape), jnp.complex64),
        jnp.asarray(drive.reshape(shape), jnp.complex64),
        response,
    )


def _pole_sum(values, axis, complex_fields):
    total = jnp.sum(values, axis=axis)
    return total if complex_fields else 2 * jnp.real(total)


def _seam_widths(shape, cell_shape, periodic_axes, geometry):
    axes = "zyx"[-len(shape) :]
    for axis in sorted(periodic_axes):
        if shape[axis] == cell_shape[axis] + 1:
            widths = (1.0,) if geometry is None else geometry.cell_widths(axes[axis])
            yield axis, widths[0], widths[-1]


def _periodic_copies(interface, shape, periodic_axes, geometry):
    indices = np.asarray(interface.indices)
    fractions = np.asarray(interface.fractions)
    weights = np.asarray(interface.normal_squared)
    cells = geometry.shape_zyx[-len(shape) :] if periodic_axes else ()
    for axis, low, high in _seam_widths(shape, cells, periodic_axes, geometry):
        coordinates = np.array(np.unravel_index(indices, shape))
        first = coordinates[axis] == 0
        last = coordinates[axis] == shape[axis] - 1
        seam = first | last
        if not np.any(seam):
            continue
        factors = np.where(first, low, high) / (low + high)
        weights = weights * np.where(seam, factors, 1)
        mirrors = coordinates[:, seam].copy()
        mirrors[axis] = shape[axis] - 1 - mirrors[axis]
        indices = np.r_[indices, np.ravel_multi_index(mirrors, shape)]
        fractions = np.concatenate((fractions, fractions[:, seam]), axis=1)
        weights = np.r_[weights, weights[seam]]
    return indices, fractions, weights


def compile_interfaces(grid, dt, periodic_axes, *, complex_fields=False):
    plans = []
    for interface in grid.material_grid.dispersion_interfaces:
        component = interface.component.lower()
        shape = grid.component_shapes[interface.component]
        indices, fractions, weights = _periodic_copies(
            interface, shape, periodic_axes, grid.geometry
        )
        media = interface.materials
        pole_lists: list[Any] = [getattr(medium, "poles", ()) for medium in media]
        a = np.zeros((len(pole_lists), max(map(len, pole_lists)), 1), dtype=complex)
        b = np.zeros_like(a)
        for row, poles in enumerate(pole_lists):
            if len(poles):
                part = (row, slice(len(poles)), 0)
                a[part], b[part] = _trapezoid(poles, dt)
        epsilon = np.array([medium.permittivity for medium in media], float)[:, None]
        a, b, response = _pole_coefficients(a, b, 1, complex_fields)
        if np.any(epsilon + response <= 0):
            raise ValueError(
                "Dispersive interface has a nonpositive constituent step denominator."
            )
        harmonic_inf = 1 / np.sum(fractions / epsilon, axis=0)
        harmonic_step = 1 / np.sum(fractions / (epsilon + response), axis=0)
        delta = weights * (harmonic_step - harmonic_inf)
        plans.append(
            InterfacePlan(
                component=component,
                indices=jnp.asarray(indices, dtype=jnp.int32),
                fractions=_as_material(fractions),
                weight=_as_material(weights),
                epsilon=_as_material(epsilon),
                a=a,
                b=b,
                response=_as_material(response),
                harmonic_inf=_as_material(harmonic_inf),
                harmonic_step=_as_material(harmonic_step),
                delta=_as_material(delta),
                shape=(len(pole_lists), a.shape[1], len(indices)),
            )
        )
    return tuple(plans)


def interface_history(plan, q, old_e, *, complex_fields=False):
    e = old_e.reshape(-1)[plan.indices]
    polarization = _pole_sum(q, 1, complex_fields)
    normal_p = plan.harmonic_inf * jnp.sum(
        plan.fractions * polarization / plan.epsilon, axis=0
    )
    normal_d = plan.harmonic_inf * e + normal_p
    local_old = (normal_d - polarization) / plan.epsilon
    h = _pole_sum(plan.a * q, 1, complex_fields) + plan.response * local_old
    harmonic_h = plan.harmonic_step * jnp.sum(
        plan.fractions * h / (plan.epsilon + plan.response), axis=0
    )
    history = plan.weight * (harmonic_h - normal_p) - plan.delta * e
    return history, (local_old, h, harmonic_h)


def advance_interface(plan, q, context, new_e):
    local_old, h, harmonic_h = context
    e = new_e.reshape(-1)[plan.indices]
    normal_d = plan.harmonic_step * e + harmonic_h
    local_new = (normal_d - h) / (plan.epsilon + plan.response)
    return plan.a * q + plan.b * (local_old + local_new)[:, None, :]
