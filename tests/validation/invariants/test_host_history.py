"""CPU history streams match device histories across chunk and sampling tails."""

import jax
import numpy as np
import pytest

import beamz as bz
from beamz.optimization import FieldIntensity, TopologyProblem
from beamz.simulation.history import HostHistory
from tests.validation.invariants.test_field_intensity_adjoint import make_field_problem
from tests.validation.invariants.test_time_adjoint_3d import vector_case
from tests.validation.invariants.test_time_integrated_adjoint import time_case

pytestmark = pytest.mark.optimization


@pytest.mark.parametrize("form,stride,chunk", [("increment", 3, 5), ("field", 8, 1)])
def test_host_history_matches_device_with_repeated_calls(form, stride, chunk):
    device, rho = vector_case(stride=stride, form=form)
    host, _ = vector_case(
        stride=stride, form=form, history_storage="host", history_chunk_size=chunk
    )
    expected, gradient = device.value_and_grad(rho)
    for _ in range(2):
        value, actual = host.value_and_grad(rho)
        np.testing.assert_allclose(value, expected, rtol=3e-6)
        assert np.linalg.norm(actual - gradient) / np.linalg.norm(gradient) < 2e-5
        # Forward continuation donation must not invalidate reusable initial data.
        np.testing.assert_allclose(host.value(rho), expected, rtol=3e-6)
    state, history = host._spectral_adjoint._forward(*host._parameters(rho, 1.0))
    assert isinstance(history, HostHistory)
    assert state.ex is None
    frames = (125 + stride - 1) // stride
    assert history.frames == frames
    assert len(history.chunks) == (frames + chunk - 1) // chunk
    assert all(
        v.shape[0] <= chunk and all(d.platform == "cpu" for d in v.devices())
        for c in history.chunks
        for v in c
    )
    diagnostics = host.gradient_diagnostics
    assert diagnostics["host_history_bytes"] == history.nbytes
    assert (
        diagnostics["history_bytes_per_device"]
        <= min(frames, chunk)
        * sum(len(v) for v in host._spectral_adjoint.design_indices)
        * 4
    )
    assert diagnostics["sampled_timesteps"] == frames
    assert diagnostics["last_sample_weight"] == (125 - 1) % stride + 1
    with pytest.raises(TypeError, match="eager"):
        jax.jit(host._spectral_adjoint._forward)(*host._parameters(rho, 1.0))


def test_host_history_spectral_monitor_data_survives_donation():
    sim, topo, objective, rho = make_field_problem("te")
    sim = sim.updated_copy(time=sim.time[:267])
    options = dict(gradient_backend="time", sampling_stride=8, overlap_form="field")
    device = TopologyProblem(sim, topo, objective, **options)
    host = TopologyProblem(
        sim, topo, objective, history_storage="host", history_chunk_size=4, **options
    )
    v, g = device.value_and_grad(rho)
    for beta in (1.0, 2.0, 1.0):
        value, gradient = host.value_and_grad(rho, beta=beta)
        expected, reference = device.value_and_grad(rho, beta=beta)
        np.testing.assert_allclose(value, expected, rtol=5e-6)
        assert np.linalg.norm(gradient - reference) / np.linalg.norm(reference) < 3e-5
    np.testing.assert_allclose(value, v, rtol=5e-6)
    np.testing.assert_allclose(gradient, g, rtol=1e-4, atol=1e-6)


def test_host_history_mixed_time_and_dft_objective():
    sim, topo, time_objective, rho = time_case()
    monitor = bz.FieldMonitor(
        center=sim.monitors[0].center,
        size=sim.monitors[0].size,
        freqs=[1.9e14, 2.1e14],
        fields=("Ez",),
        name="spectral",
    )
    sim = sim.updated_copy(monitors=[*sim.monitors, monitor])
    solver = sim.differentiable(backend="jax")
    fields = np.asarray(solver.monitor_fields(solver(), "spectral")[2])
    objective = time_objective + 0.2 * FieldIntensity(
        "spectral",
        tuple(np.ones(fields.shape[1])),
        tuple(np.mean(abs(fields) ** 2, axis=-1)),
    )
    options = dict(gradient_backend="time", sampling_stride=8, overlap_form="field")
    device = TopologyProblem(sim, topo, objective, **options)
    host = TopologyProblem(
        sim, topo, objective, history_storage="host", history_chunk_size=3, **options
    )
    v, g = device.value_and_grad(rho)
    w, h = host.value_and_grad(rho)
    np.testing.assert_allclose(w, v, rtol=5e-6)
    assert np.linalg.norm(h - g) / np.linalg.norm(g) < 3e-5


@pytest.mark.parametrize(
    "options",
    [
        {"history_storage": "disk"},
        {"history_chunk_size": 4},
        {"history_storage": "host", "history_chunk_size": 0},
        {"history_storage": "host", "history_chunk_size": True},
        {"history_storage": "host", "history_chunk_size": 1.5},
        {"history_storage": "host", "gradient_backend": "autodiff"},
        {"history_storage": "host", "gradient_backend": "frequency"},
    ],
)
def test_history_options_reject_unsupported_combinations(options):
    kwargs = dict(gradient_backend="time")
    kwargs.update(options)
    with pytest.raises(ValueError, match="history|Host history"):
        # Invalid storage options must fail before simulation allocation.
        TopologyProblem(None, None, None, **kwargs)
