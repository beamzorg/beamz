"""Field-intensity gradients with fixed coherent Gaussian emitters."""

import numpy as np
import pytest

import beamz as bz
from beamz.optimization import FieldIntensity, TopologyProblem, TopologySpec

pytestmark = pytest.mark.optimization


def make_field_problem(polarization="tm", sampling="linear"):
    dx = 0.1e-6
    dt = 0.95 * dx / (bz.LIGHT_SPEED * np.sqrt(2))
    time = np.arange(0, 400e-15, dt)
    pulse = np.exp(-0.5 * ((time - 25e-15) / 4e-15) ** 2) * np.cos(
        2 * np.pi * 2e14 * (time - 25e-15)
    )
    source = bz.GaussianSource(position=(1e-6, 1.7e-6), width=0.04e-6, signal=pulse)
    component = "Ez" if polarization == "tm" else "Hz"
    sim = bz.Simulation(
        design=bz.Design(width=6e-6, height=4e-6, material=bz.Material(permittivity=1)),
        polarization=polarization,
        resolution=dx,
        time=time,
        sources=[source, source.updated_copy(position=(1e-6, 2.3e-6))],
        monitors=[
            bz.FieldMonitor(
                center=(4.5e-6, 2e-6, 0),
                size=(0, 2.4e-6, 0),
                freqs=[1.9e14, 2.1e14],
                name="focus",
                fields=(component,),
            )
        ],
        boundaries=[bz.PML(thickness=0.6e-6, formulation="cpml")],
    )
    grid = sim.compile(backend="jax").grid
    y, x = (np.indices(grid.material_grid.shape) + 0.5) * dx
    mask = (x >= 2e-6) & (x < 3.2e-6) & (y > 1.2e-6) & (y < 2.8e-6)
    points = sim.compile(backend="jax").monitors[0].dft_point_count
    solver = sim.differentiable(backend="jax")
    ci = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz").index(component)
    fields = np.asarray(solver.monitor_fields(solver(), "focus")[ci])
    reference = np.mean(np.abs(fields) ** 2, axis=-1)
    objective = FieldIntensity(
        "focus", tuple(np.ones(points)), tuple(reference), component=component
    )
    topo = TopologySpec(
        design=sim.design,
        region_mask=mask,
        resolution=dx,
        eps_min=1,
        eps_max=4,
        projection_type="identity",
        filter_radius=0,
    )
    density = np.full(mask.shape, 0.4, dtype=np.float32)
    return sim, topo, objective, density


@pytest.mark.parametrize("backend", ["frequency", "time"])
@pytest.mark.parametrize("polarization,sampling", [("tm", "linear"), ("te", "nearest")])
def test_field_intensity_spectral_gradient(polarization, sampling, backend):
    sim, topo, obj, rho = make_field_problem(polarization, sampling)
    auto = TopologyProblem(sim, topo, obj, material_sampling=sampling)
    spectral = TopologyProblem(
        sim, topo, obj, material_sampling=sampling, gradient_backend=backend
    )
    value, expected = auto.value_and_grad(rho)
    actual_value, actual = spectral.value_and_grad(rho)
    np.testing.assert_allclose(actual_value, value, rtol=3e-6)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < (
        5e-5 if backend == "time" else 0.005
    )
    np.testing.assert_array_equal(actual[~topo.region_mask], 0)
    direction = expected / np.linalg.norm(expected)
    fd = (
        auto.value(rho + 0.02 * direction) - auto.value(rho - 0.02 * direction)
    ) / 0.04
    np.testing.assert_allclose(np.sum(actual * direction), fd, rtol=0.005)
    # Objective composition must preserve the field-intensity derivative.
    weighted = TopologyProblem(sim, topo, 2 * obj - obj, material_sampling=sampling)
    v, g = weighted.value_and_grad(rho)
    np.testing.assert_allclose(v, value, rtol=2e-6)
    np.testing.assert_allclose(
        g, expected, rtol=2e-5, atol=1e-6 * np.max(abs(expected))
    )


def test_gaussian_source_must_not_overlap_design():
    sim, topo, obj, _ = make_field_problem()
    sim = sim.updated_copy(
        sources=[sim.sources[0].updated_copy(position=(2.5e-6, 2e-6))]
    )
    with pytest.raises(ValueError, match="injection supports"):
        TopologyProblem(sim, topo, obj)


@pytest.mark.parametrize(
    "weights,reference",
    [
        ((0.0, 0.0), (1.0,)),
        ((-1.0, 2.0), (1.0,)),
        ((1.0,), (0.0,)),
        ((1.0,), (np.nan,)),
    ],
)
def test_field_intensity_rejects_invalid_normalization(weights, reference):
    with pytest.raises(ValueError):
        FieldIntensity("focus", weights, reference)


@pytest.mark.parametrize("polarization", ["tm", "te"])
def test_time_adjoint_matches_truncated_modal_experiment(polarization):
    from tests.topology_case import make_problem

    base = make_problem(polarization=polarization, target_mode=0, run_time=80e-15)
    rho = base.topology.initial_state().density.copy()
    rho[base.topology.region_mask] += 0.02
    time = TopologyProblem(
        base.simulation, base.topology, base.objective, gradient_backend="time"
    )
    value, expected = base.value_and_grad(rho, beta=2)
    actual_value, actual = time.value_and_grad(rho, beta=2)
    np.testing.assert_allclose(actual_value, value, rtol=3e-6)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-5
    diagnostics = time.gradient_diagnostics
    assert diagnostics["adjoint_solves"] == 1
    assert diagnostics["sampling_stride"] == 1
    assert diagnostics["adjoint_timesteps"] == time.program.config.num_steps
    assert (
        diagnostics["stored_design_history_bytes"]
        == 4 * diagnostics["stored_design_history_values"]
    )


def test_time_adjoint_rejects_nonzero_initial_field_overlap():
    from types import SimpleNamespace

    from beamz.simulation.time_adjoint import TimeDomainAdjoint

    backend = SimpleNamespace(
        program=SimpleNamespace(
            config=SimpleNamespace(num_steps=10),
            boundary=SimpleNamespace(periodic_axes=()),
        ),
        problem=SimpleNamespace(
            sampling_stride=1,
            overlap_form="field",
            _initial=SimpleNamespace(ex=np.ones(1)),
        ),
        e_names=("ex",),
    )
    with pytest.raises(ValueError, match="zero initial electric fields"):
        TimeDomainAdjoint._validate(backend)


@pytest.mark.parametrize("polarization,form", [("tm", "increment"), ("te", "field")])
def test_sampled_time_adjoint_weights_and_partial_tail(polarization, form):
    import jax
    import jax.numpy as jnp

    sim, topo, objective, rho = make_field_problem(polarization)
    # Non-decayed finite window, deliberately not divisible by the stride.
    sim = sim.updated_copy(time=sim.time[:267])
    dense = TopologyProblem(
        sim, topo, objective, gradient_backend="time", overlap_form=form
    )
    sampled = TopologyProblem(
        sim,
        topo,
        objective,
        gradient_backend="time",
        sampling_stride=8,
        overlap_form=form,
    )
    full = dense._spectral_adjoint
    beta = jnp.asarray(1.0, dtype=jnp.float32)
    state, history = full._checked_forward(jnp.asarray(rho), beta)
    reduce = objective.bind(dense._binding_results, dense.program)

    def objective_data(re, im):
        return reduce(state._replace(dft_vec_re=re, dft_vec_im=im))

    grad_re, grad_im = jax.grad(objective_data, argnums=(0, 1))(
        state.dft_vec_re, state.dft_vec_im
    )
    steps = dense.program.config.num_steps
    assert steps % 8 != 0
    weights = np.zeros(steps, dtype=np.float32)
    for start in range(0, steps, 8):
        weights[start] = len(range(start, min(start + 8, steps)))
    assert weights.sum() == steps
    # Independent oracle: use the verified stride-one reverse sweep, retaining
    # only selected per-step increments with explicit quadrature weights.
    weighted = tuple(h * jnp.asarray(weights[:, None]) for h in history)
    expected, _ = full._backward(jnp.asarray(rho), beta, weighted, grad_re, grad_im)
    value, actual = sampled.value_and_grad(rho)
    np.testing.assert_allclose(value, dense.value(rho), rtol=3e-6)
    assert (
        np.linalg.norm(actual - np.asarray(expected)) / np.linalg.norm(expected) < 2e-5
    )
    _, sparse = sampled._spectral_adjoint._forward(jnp.asarray(rho), beta)
    for a, b in zip(sparse, history, strict=True):
        np.testing.assert_allclose(
            a, b[::8], rtol=1e-5, atol=float(np.max(abs(b))) * 1e-7
        )
    diagnostics = sampled.gradient_diagnostics
    assert diagnostics["sampled_timesteps"] == (steps + 7) // 8
    assert diagnostics["last_sample_weight"] == steps % 8
    assert diagnostics["adjoint_timesteps"] == steps
    assert diagnostics["adjoint_solves"] == 1
    assert diagnostics["gradient_is_approximate"]
    expected_values = ((steps + 7) // 8) * sum(idx.size for idx in full.design_indices)
    assert diagnostics["stored_design_history_values"] == expected_values
    assert diagnostics["stored_design_history_bytes"] == 4 * expected_values
    np.testing.assert_array_equal(actual[~topo.region_mask], 0)


@pytest.mark.parametrize("stride", [0, -1, True, 1.5, np.nan])
def test_reject_invalid_temporal_stride(stride):
    with pytest.raises(ValueError, match="positive integer"):
        TopologyProblem(
            None,
            None,
            None,
            gradient_backend="time",
            sampling_stride=stride,
        )


def test_reject_temporal_stride_for_other_backend():
    with pytest.raises(ValueError, match="Temporal sampling requires"):
        TopologyProblem(None, None, None, sampling_stride=2)


@pytest.mark.parametrize("polarization", ["tm", "te"])
def test_conservative_sampled_stride_matches_full_gradient(polarization):
    sim, topo, objective, rho = make_field_problem(polarization)
    dense = TopologyProblem(sim, topo, objective, gradient_backend="time")
    sparse = TopologyProblem(
        sim, topo, objective, gradient_backend="time", sampling_stride=4
    )
    value, expected = dense.value_and_grad(rho)
    actual_value, actual = sparse.value_and_grad(rho)
    np.testing.assert_allclose(actual_value, value, rtol=3e-6)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.01
    direction = expected / np.linalg.norm(expected)
    fd = (
        dense.value(rho + 0.02 * direction) - dense.value(rho - 0.02 * direction)
    ) / 0.04
    np.testing.assert_allclose(np.sum(actual * direction), fd, rtol=0.01)
