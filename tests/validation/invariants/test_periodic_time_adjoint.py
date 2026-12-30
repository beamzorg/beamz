"""Compare the periodic time adjoint with independent differentiation."""

from dataclasses import replace

import numpy as np
import pytest

import beamz as bz
from beamz.optimization import TopologyProblem
from beamz.optimization.objectives import FluxPower
from beamz.optimization.reference_gradient import checkpointed_reference_gradient
from tests.validation.invariants.test_field_intensity_adjoint import make_field_problem


@pytest.mark.parametrize("phase", [0.0, 0.7])
def test_periodic_time_adjoint(phase):
    sim, topology, objective, density = make_field_problem()
    lateral = (
        bz.Periodic(axes="y")
        if phase == 0
        else bz.Bloch(axes="y", wavevector=(0, phase / 4e-6, 0))
    )
    sim = sim.updated_copy(
        time=sim.time[:267],
        boundaries=[
            lateral,
            bz.PML(thickness=0.6e-6, edges=("left", "right"), formulation="cpml"),
        ],
    )
    reference = TopologyProblem(sim, topology, objective)
    value, gradient = reference.value_and_grad(density)
    direction = np.asarray(gradient) / np.max(np.abs(gradient))
    expected_direction = np.vdot(gradient, direction)
    finite_differences = [
        (
            reference.value(density + h * direction)
            - reference.value(density - h * direction)
        )
        / (2 * h)
        for h in (0.01, 0.005)
    ]
    np.testing.assert_allclose(finite_differences, expected_direction, rtol=0.02)
    sampled_device = None
    for form, stride, storage in (
        ("increment", 1, "device"),
        ("field", 1, "device"),
        ("field", 2, "device"),
        ("field", 2, "host"),
    ):
        adjoint = TopologyProblem(
            sim,
            topology,
            objective,
            gradient_backend="time",
            overlap_form=form,
            sampling_stride=stride,
            history_storage=storage,
            history_chunk_size=9 if storage == "host" else None,
        )
        actual, derivative = adjoint.value_and_grad(density)
        np.testing.assert_allclose(actual, value, rtol=5e-6)
        error = np.linalg.norm(derivative - gradient) / np.linalg.norm(gradient)
        assert error < (5e-4 if stride == 1 else 1e-2)
        if stride == 1:
            full_history_bytes = adjoint.gradient_diagnostics[
                "stored_design_history_bytes"
            ]
        else:
            assert (
                adjoint.gradient_diagnostics["stored_design_history_bytes"]
                < full_history_bytes
            )
            if sampled_device is None:
                sampled_device = derivative
            else:
                np.testing.assert_allclose(
                    derivative, sampled_device, rtol=3e-5, atol=1e-7
                )

    if phase == 0:
        frequency = TopologyProblem(
            sim, topology, objective, gradient_backend="frequency"
        )
        actual, derivative = frequency.value_and_grad(density)
        np.testing.assert_allclose(actual, value, rtol=5e-6)
        np.testing.assert_allclose(derivative, gradient, rtol=5e-4, atol=1e-6)
        diagnostics = frequency.gradient_diagnostics
        assert diagnostics["gradient_backend_used"] == "time"
        assert "pulse has not decayed" in diagnostics["fallback_reason"]
        assert "frequency_attempt" in diagnostics


@pytest.mark.parametrize("phase", [0.0, 0.7])
def test_narrow_periodic_frequency_pulse_passes_decay_check(phase):
    base, topology, objective, density = make_field_problem()
    time = np.arange(0, 4e-12, base.time[1] - base.time[0])
    sim = base.updated_copy(
        time=time,
        sources=[
            source.updated_copy(
                signal=np.pad(source.signal, (0, len(time) - len(source.signal)))
            )
            for source in base.sources
        ],
        boundaries=[
            bz.Periodic(axes="y")
            if phase == 0
            else bz.Bloch(axes="y", wavevector=(0, phase / 4e-6, 0)),
            bz.PML(thickness=0.6e-6, edges=("left", "right"), formulation="cpml"),
        ],
    )
    mask = np.broadcast_to(topology.region_mask.any(axis=0), density.shape)
    topology = replace(topology, region_mask=mask)
    # The empty periodic background avoids deliberately confining guided
    # modes while retaining trainable cells on both sides of the seam.
    density = np.zeros_like(density)
    frequency = TopologyProblem(sim, topology, objective, gradient_backend="frequency")
    value, gradient = frequency.value_and_grad(density)
    diagnostics = frequency.gradient_diagnostics
    assert diagnostics["gradient_backend_used"] == "frequency", diagnostics.get(
        "fallback_reason"
    )
    assert max(diagnostics["adjoint_terminal_field_ratios"]) < 1e-4
    time_adjoint = TopologyProblem(sim, topology, objective, gradient_backend="time")
    expected, derivative = time_adjoint.value_and_grad(density)
    np.testing.assert_allclose(value, expected, rtol=5e-6)
    assert np.linalg.norm(gradient - derivative) / np.linalg.norm(derivative) < 5e-4


@pytest.mark.parametrize("phase", [0.0, 0.7])
def test_periodic_material_gradient_at_seam(phase):
    sim, topology, _, density = make_field_problem()
    detector = bz.FluxMonitor(
        name="detector",
        center=(4.5e-6, 2e-6, 0),
        size=(0, 2.4e-6, 1e-7),
        freqs=(1.9e14, 2.1e14),
        interval=4,
    )
    sim = sim.updated_copy(
        time=sim.time[:267],
        monitors=[detector],
        normalize_source=None,
        boundaries=[
            bz.Periodic(axes="y")
            if phase == 0
            else bz.Bloch(axes="y", wavevector=(0, phase / 4e-6, 0)),
            bz.PML(thickness=0.6e-6, edges=("left", "right"), formulation="cpml"),
        ],
    )
    mask = np.broadcast_to(topology.region_mask.any(axis=0), density.shape)
    topology = replace(topology, region_mask=mask)
    rng = np.random.default_rng(42)
    density = np.where(mask, rng.uniform(0.25, 0.75, density.shape), 0).astype(
        np.float32
    )
    incident = sim.run(backend="jax", progress=False)["detector"].flux
    objective = FluxPower("detector", tuple(incident))
    reference = TopologyProblem(sim, topology, objective)

    result = checkpointed_reference_gradient(
        sim, topology, objective, density, memory_budget_bytes=128 * 1024**2
    )
    value, expected = result.value, result.gradient
    assert result.compiler_memory_bytes > 0
    assert result.execution_seconds >= 0
    direction = np.zeros_like(density)
    direction[[0, -1]] = expected[[0, -1]]
    direction /= np.max(np.abs(direction))
    plus = reference.value(density + 0.01 * direction)
    minus = reference.value(density - 0.01 * direction)
    np.testing.assert_allclose(
        (plus - minus) / 0.02, np.vdot(expected, direction), rtol=0.02
    )

    for overlap, stride in (("increment", 1), ("field", 1), ("field", 2)):
        adjoint = TopologyProblem(
            sim,
            topology,
            objective,
            gradient_backend="time",
            sampling_stride=stride,
            overlap_form=overlap,
        )
        assert adjoint._spectral_adjoint.design_touches_periodic_seam
        actual_value, actual = adjoint.value_and_grad(density)
        np.testing.assert_allclose(actual_value, value, rtol=5e-6)
        for subset in (
            mask,
            mask & (np.arange(mask.shape[0])[:, None] == 0),
            mask & (np.arange(mask.shape[0])[:, None] == mask.shape[0] - 1),
        ):
            error = np.linalg.norm((actual - expected)[subset]) / np.linalg.norm(
                expected[subset]
            )
            assert error < (5e-4 if stride == 1 else 1e-2)
