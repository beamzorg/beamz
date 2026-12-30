"""Frequency-free time-domain objective and field/increment adjoint checks."""

import numpy as np
import pytest

import beamz as bz
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem
from tests.validation.invariants.test_field_intensity_adjoint import make_field_problem

pytestmark = pytest.mark.optimization


def time_case(polarization="tm", steps=267):
    sim, topo, _, rho = make_field_problem(polarization)
    component = "Ez" if polarization == "tm" else "Hz"
    recorder = bz.FieldRecorder(
        (component,),
        interval=1,
        name="focus",
        center=sim.monitors[0].center,
        size=sim.monitors[0].size,
    )
    sim = sim.updated_copy(
        time=sim.time[:steps], monitors=[recorder], normalize_source=None
    )
    solver = sim.differentiable(backend="jax")
    state = solver()
    trace = np.asarray(state.recorded_fields[0], dtype=np.float64).reshape(
        len(sim.time), -1
    )
    weights = np.linspace(1.0, 2.0, trace.shape[1])
    weights /= weights.sum()
    reference = float(np.sum(trace**2 @ weights) * solver.program.config.dt)
    objective = TimeIntegratedIntensity("focus", tuple(weights), reference, component)
    return sim, topo, objective, rho


@pytest.mark.parametrize(
    "polarization,sampling,overlap",
    [("tm", "linear", "increment"), ("te", "nearest", "field")],
)
def test_time_integral_gradient_on_nondecayed_run(polarization, sampling, overlap):
    sim, topo, obj, rho = time_case(polarization)
    auto = TopologyProblem(sim, topo, obj, material_sampling=sampling)
    explicit = TopologyProblem(
        sim,
        topo,
        obj,
        material_sampling=sampling,
        gradient_backend="time",
        overlap_form=overlap,
    )
    value, expected = auto.value_and_grad(rho)
    actual_value, actual = explicit.value_and_grad(rho)
    np.testing.assert_allclose(actual_value, value, rtol=3e-6)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-5
    direction = expected / np.linalg.norm(expected)
    fd = (
        auto.value(rho + 0.02 * direction) - auto.value(rho - 0.02 * direction)
    ) / 0.04
    np.testing.assert_allclose(np.sum(actual * direction), fd, rtol=0.003)
    np.testing.assert_array_equal(actual[~topo.region_mask], 0)
    # Check the value against a NumPy integral of ordinary stored samples.
    state = auto._simulate(auto._density(rho), auto._beta(1.0))
    trace = np.asarray(state.recorded_fields[0], dtype=np.float64).reshape(
        len(sim.time), -1
    )
    integral = (
        np.sum(trace**2 @ np.asarray(obj.spatial_weights))
        * auto.program.config.dt
        / obj.reference_integral
    )
    np.testing.assert_allclose(actual_value, integral, rtol=3e-6)
    diag = explicit.gradient_diagnostics
    assert diag["dft_frequencies"] == 0
    assert diag["adjoint_solves"] == 1
    assert diag["recorded_trace_bytes"] == state.recorded_fields[0].size * 4
    assert not explicit.frequency_requests
    with pytest.raises(ValueError, match="no frequency spectrum"):
        explicit.spectra(rho)


def test_auto_stride_and_override():
    sim, topo, obj, rho = time_case(steps=400)
    common = dict(
        gradient_backend="time",
        sampling_max_frequency=3.5e14,
        sampling_safety_factor=1.25,
        overlap_form="field",
    )
    automatic = TopologyProblem(sim, topo, obj, sampling_stride="auto", **common)
    expected = max(
        1, int(np.floor(1 / (2 * 3.5e14 * 1.25 * automatic.program.config.dt)))
    )
    assert automatic.sampling_stride == expected
    explicit = TopologyProblem(sim, topo, obj, sampling_stride=expected, **common)
    v, g = automatic.value_and_grad(rho)
    v1, g1 = explicit.value_and_grad(rho)
    np.testing.assert_allclose(v, v1, rtol=1e-7)
    np.testing.assert_allclose(g, g1, rtol=1e-6, atol=1e-8)
    diag = automatic.gradient_diagnostics
    assert diag["requested_sampling_stride"] == "auto"
    assert diag["sampling_within_declared_bound"]
    assert automatic.fingerprint != explicit.fingerprint
    overridden = TopologyProblem(sim, topo, obj, sampling_stride=expected + 2, **common)
    assert overridden.sampling_stride == expected + 2


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(sampling_stride="auto"),
        dict(sampling_max_frequency=0),
        dict(sampling_max_frequency=np.nan),
        dict(sampling_safety_factor=0.9),
        dict(overlap_form="unknown"),
    ],
)
def test_invalid_sampling_controls(kwargs):
    with pytest.raises(ValueError):
        TopologyProblem(None, None, None, gradient_backend="time", **kwargs)


def test_spectral_backend_rejects_time_objective():
    sim, topo, obj, _ = time_case()
    with pytest.raises(ValueError, match="Time-integrated objectives require"):
        TopologyProblem(sim, topo, obj, gradient_backend="frequency")


@pytest.mark.parametrize("polarization", ["tm", "te"])
def test_time_integral_value_matches_ordinary_forward(polarization):
    sim, topo, obj, rho = time_case(polarization)
    problem = TopologyProblem(
        sim,
        topo,
        obj,
        material_sampling="nearest",
        gradient_backend="time",
        overlap_form="field",
    )
    value, _ = problem.value_and_grad(rho)
    result = problem.material_simulation(rho).run(backend="jax")
    fields = np.asarray(
        result["focus"].fields[obj.component], dtype=np.float64
    ).reshape(len(sim.time), -1)
    expected = float(
        np.sum(fields**2 @ np.asarray(obj.spatial_weights))
        * problem.program.config.dt
        / obj.reference_integral
    )
    np.testing.assert_allclose(value, expected, rtol=5e-6)


def test_mixed_time_and_dft_objective():
    from beamz.optimization import FieldIntensity

    sim, topo, time_obj, rho = time_case()
    monitor = bz.FieldMonitor(
        center=sim.monitors[0].center,
        size=sim.monitors[0].size,
        freqs=[1.9e14, 2.1e14],
        fields=("Ez",),
        name="spectral",
    )
    sim = sim.updated_copy(monitors=[*sim.monitors, monitor])
    solver = sim.differentiable(backend="jax")
    fields = np.asarray(
        solver.monitor_fields(solver(), "spectral")[2], dtype=np.complex128
    )
    spectral_obj = FieldIntensity(
        "spectral",
        tuple(np.ones(fields.shape[1])),
        tuple(np.mean(abs(fields) ** 2, axis=-1)),
    )
    objective = time_obj + 0.2 * spectral_obj
    auto = TopologyProblem(sim, topo, objective)
    manual = TopologyProblem(
        sim,
        topo,
        objective,
        gradient_backend="time",
        overlap_form="field",
    )
    value, expected = auto.value_and_grad(rho)
    actual_value, actual = manual.value_and_grad(rho)
    np.testing.assert_allclose(actual_value, value, rtol=3e-6)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-5


@pytest.mark.parametrize("reference", [0.0, -1.0, np.nan, np.inf])
def test_time_integral_reference_must_be_positive(reference):
    with pytest.raises(ValueError, match="finite and positive"):
        TimeIntegratedIntensity("focus", (1.0,), reference)


def test_automatic_stride_caps_before_reciprocal_overflow():
    sim, topo, obj, _ = time_case()
    problem = TopologyProblem(
        sim,
        topo,
        obj,
        gradient_backend="time",
        sampling_stride="auto",
        sampling_max_frequency=1e-300,
    )
    assert problem.sampling_stride == problem.program.config.num_steps


def test_2d_point_recorder_interpolates_at_the_requested_position():
    from beamz.lattice import component_coordinates_2d_um
    from beamz.simulation.observe import sample_recorder_fields

    dx = 0.1e-6
    probe = bz.FieldRecorder(
        ("Ez",), interval=1, center=(1.03e-6, 0.64e-6, 0), size=(0, 0, 0)
    )
    sim = bz.Simulation(
        design=bz.Design(width=2e-6, height=1.5e-6),
        resolution=dx,
        time=np.arange(2) * 1e-17,
        monitors=[probe],
        sources=[],
    )
    program = sim.compile(backend="jax")
    coords = component_coordinates_2d_um(
        "Ez", program.grid.permittivity.shape, dx, "xy"
    )
    field = (3 * coords["x"] + 2 * coords["y"][:, None]) / 1e-6
    (sample,) = sample_recorder_fields(program.monitors[0], {"Ez": field})
    np.testing.assert_allclose(sample, [3 * 1.03 + 2 * 0.64], rtol=2e-6)
    outside = probe.updated_copy(center=(1.03e-6, 1.51e-6, 0))
    with pytest.raises(ValueError, match="inside the domain"):
        sim.updated_copy(monitors=[outside]).compile(backend="jax")
