"""The detector objective uses the same signed flux as forward results."""

import numpy as np

import beamz as bz
from beamz.optimization import TopologyProblem
from beamz.optimization.objectives import FluxPower
from tests.validation.invariants.test_field_intensity_adjoint import make_field_problem


def test_detector_flux_value_and_time_gradient():
    base, topology, _, density = make_field_problem()
    detector = bz.FluxMonitor(
        name="detector",
        center=(4.5e-6, 2e-6, 0),
        size=(0, 2.4e-6, 1e-7),
        freqs=(1.9e14, 2.1e14),
    )
    sim = base.updated_copy(
        time=base.time[:267],
        monitors=[detector],
        normalize_source=None,
    )
    incident_power = tuple(sim.run(backend="jax", progress=False)["detector"].flux)
    objective = FluxPower("detector", incident_power)
    reference = TopologyProblem(sim, topology, objective)
    value, gradient = reference.value_and_grad(density)
    with_material = reference.material_simulation(density).run(
        backend="jax", progress=False
    )
    expected = np.mean(with_material["detector"].flux / incident_power)
    np.testing.assert_allclose(value, expected, rtol=1e-5)
    actual, derivative = TopologyProblem(
        sim, topology, objective, gradient_backend="time"
    ).value_and_grad(density)
    np.testing.assert_allclose(actual, value, rtol=5e-6)
    assert np.linalg.norm(gradient - derivative) / np.linalg.norm(gradient) < 5e-4
