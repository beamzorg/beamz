"""Modal extraction must invert the actual Yee monitor measurement."""

import numpy as np
import pytest

from beamz import RectilinearGrid
from beamz.analysis.adapters import ModeMonitorData
from beamz.analysis.modal_projection.colocation import _sample_modal_basis_normal_3d
from beamz.analysis.mode_projection import _project_modal_coefficients_3d_group
from beamz.lattice import (
    _component_plane_plan_3d,
    component_coordinates_rectilinear,
    component_shapes,
)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("grid_kind", ["uniform", "translated", "stretched"])
@pytest.mark.parametrize("position", [0.4, 0.45, 0.427, 0.46])
@pytest.mark.parametrize("amplitudes", [(1, 0), (0, 1), (0.7 + 0.2j, -0.3 + 0.4j)])
def test_sampled_modes_recover_directional_mixtures(
    axis, grid_kind, position, amplitudes
):
    """Gather analytic waves on native lattices, then recover their amplitudes.

    The oracle is a volume of traveling waves sampled by the production monitor
    gather, not fields synthesized from the projection matrix under test.
    """
    edges = np.linspace(0, 1, 11)
    normal = (
        np.array([0, 0.08, 0.19, 0.31, 0.44, 0.59, 0.72, 0.84, 0.93, 1])
        if grid_kind == "stretched"
        else edges
    )
    if grid_kind == "translated":
        normal = normal + 0.13
        position += 0.13
    axes = {key: normal if key == axis else edges for key in ("x", "y", "z")}
    grid = RectilinearGrid(axes["x"], axes["y"], axes["z"])
    shape = tuple(len(axes[key]) - 1 for key in ("z", "y", "x"))
    shapes = component_shapes(shape)
    e, h = {"x": ("Ey", "Hz"), "y": ("Ez", "Hx"), "z": ("Ex", "Hy")}[axis]
    components = {
        "x": ("Ey", "Ez", "Hy", "Hz"),
        "y": ("Ez", "Ex", "Hx", "Hz"),
        "z": ("Ex", "Ey", "Hx", "Hy"),
    }[axis]
    coords = (np.array([0.35, 0.55]), np.array([0.35, 0.55]))
    beta = 5.8
    basis = {
        name: np.full(4, np.sqrt(2) if name in (e, h) else 0, dtype=complex)
        for name in components
    }
    backward = {
        name: values * (-1 if name.startswith("H") else 1)
        for name, values in basis.items()
    }
    sampling = dict(
        axis=axis,
        plane_position=position,
        wave_number=beta,
        grid_shape=shape,
        resolution=0.1,
        measure=0.25,
        grid=None if grid_kind == "uniform" else grid,
    )
    forward_measured, forward_response = _sample_modal_basis_normal_3d(
        basis, direction=1, **sampling
    )
    backward_measured, backward_response = _sample_modal_basis_normal_3d(
        backward, direction=-1, **sampling
    )
    measured = {}
    for name in components:
        native = component_coordinates_rectilinear(name, grid)
        x = native[axis]
        normal_shape = [1, 1, 1]
        normal_shape[{"z": 0, "y": 1, "x": 2}[axis]] = len(x)
        values = amplitudes[0] * basis[name][0] * np.exp(
            1j * beta * (x - position)
        ) + amplitudes[1] * backward[name][0] * np.exp(-1j * beta * (x - position))
        volume = np.broadcast_to(values.reshape(normal_shape), shapes[name])
        indices, weights = _component_plane_plan_3d(
            name,
            normal_axis=axis,
            plane_position=position,
            coordinates=coords,
            resolution=0.1,
            grid_shape=shape,
            field_shape=shapes[name],
            grid=None if grid_kind == "uniform" else grid,
        )
        measured[name] = np.sum(volume.ravel()[indices] * weights, axis=1)
    projection = dict(
        components=components,
        axis=axis,
        d_area=0.25,
        direction_sign=1,
        mode_components=forward_measured,
        mode_components_bwd=backward_measured,
    )
    coefficients, residual, _, _ = _project_modal_coefficients_3d_group(
        measured, [projection]
    )
    # Independent normal interpolation of an analytic unit-power wave gives
    # its discrete flux. The recovered amplitudes must carry those watts.
    transfer = {}
    for name in (e, h):
        x = component_coordinates_rectilinear(name, grid)[axis]
        transfer[name] = np.interp(position, x, np.exp(1j * beta * (x - position)))
    unit_flux = np.real(transfer[e] * np.conj(transfer[h]))
    expected = np.asarray(amplitudes) * np.sqrt(unit_flux)
    np.testing.assert_allclose(coefficients[0], expected, atol=2e-7, rtol=2e-7)
    response = np.array([forward_response, backward_response])
    np.testing.assert_allclose(response, unit_flux, atol=2e-7, rtol=2e-7)
    data = ModeMonitorData(None, coefficients[0], normal_power_response=response)
    np.testing.assert_allclose(
        data.propagation_power, np.abs(amplitudes) ** 2, atol=2e-7, rtol=2e-7
    )
    measured_flux = 0.5 * np.real(np.sum(measured[e] * np.conj(measured[h]))) * 0.25
    a_plus, a_minus = coefficients[0]
    np.testing.assert_allclose(
        abs(a_plus) ** 2 - abs(a_minus) ** 2, measured_flux, atol=2e-7, rtol=2e-7
    )
    assert residual < 2e-7


@pytest.mark.parametrize("direction", [-1, 1])
def test_complex_power_response_uses_both_tangential_pairs(direction):
    # Non-unit profiles with reactive power distinguish Re(E H*) from |E| |H|.
    profiles = {"Ey": 2, "Hz": 1 + 0.5j, "Ez": 1j, "Hy": 1 - 2j}
    _, response = _sample_modal_basis_normal_3d(
        profiles,
        axis="x",
        plane_position=5.6,
        wave_number=0.898,
        direction=direction,
        grid_shape=(10, 10, 10),
        resolution=1,
        measure=1,
    )
    fields = {}
    for name, value in profiles.items():
        x = np.arange(10) + (0.5 if name.startswith("H") else 0)
        fields[name] = np.interp(5.6, x, value * np.exp(1j * direction * 0.898 * x))

    def flux(f):
        return (f["Ey"] * np.conj(f["Hz"]) - f["Ez"] * np.conj(f["Hy"])).real

    assert response == pytest.approx(flux(fields) / flux(profiles), abs=1e-7)
