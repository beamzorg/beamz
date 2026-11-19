"""Standalone, bounded 3D adjoint validation; defaults to three real GPUs.

Run explicitly; this is not an automatically collected pytest benchmark.
Reports correctness and small-problem timings, not full-metalens scalability.
"""

import argparse
import json
import runpy
import time
from pathlib import Path

import jax
import numpy as np


def relative_error(actual, expected):
    return float(
        np.linalg.norm((actual - expected).astype(np.float64))
        / max(np.linalg.norm(expected.astype(np.float64)), 1e-30)
    )


def run(
    platform,
    quick,
    output,
    history_storage="device",
    history_chunk_size=None,
    *,
    periodic=False,
):
    devices = jax.devices(platform)
    if len(devices) != 3:
        raise RuntimeError(f"Expected three {platform} devices; found {devices}.")
    root = Path(__file__).resolve().parents[2]
    case = runpy.run_path(
        str(root / "tests/validation/invariants/test_time_adjoint_3d.py")
    )["vector_case"]
    from beamz.simulation.history import HostHistory

    storage = dict(
        history_storage=history_storage, history_chunk_size=history_chunk_size
    )
    report = {
        "periodic": periodic,
        "history_storage": history_storage,
        "history_chunk_size": history_chunk_size,
        "jax_version": jax.__version__,
        "platform": platform,
        "devices": [str(d) for d in devices],
        "device_kinds": [d.device_kind for d in devices],
        "scope": "20-cells-per-axis correctness case; timings include host transfers",
        "cases": [],
    }
    output.mkdir(parents=True, exist_ok=True)
    # Refuse to replace a previous result.
    with (output / "cases.jsonl").open("x") as log:
        configurations = [("Ex", 1, "increment", None)]
        if periodic:
            configurations = [("Ex", 1, "field", 0.0), ("Ex", 3, "field", 0.7)]
        elif not quick:
            configurations += [("Ey", 3, "field", None), ("Ez", 3, "increment", None)]
        for component, stride, form, phase in configurations:
            reference, rho = case(component, stride, form, periodic_phase=phase)
            value, gradient = reference.value_and_grad(rho)
            for count in (3,) if periodic else (2, 3):
                axes = (
                    ("y",)
                    if phase == 0
                    else ("y", "x")
                    if periodic
                    else ("z",)
                    if quick
                    else "xyz"
                )
                for axis in axes:
                    problem, _ = case(
                        component,
                        stride,
                        form,
                        periodic_phase=phase,
                        sharding=dict(axis=axis, num_devices=count, backend=platform),
                        **storage,
                    )
                    started = time.perf_counter()
                    actual, derivative = problem.value_and_grad(rho)
                    cold_seconds = time.perf_counter() - started
                    np.testing.assert_allclose(actual, value, rtol=2e-5)
                    error = relative_error(derivative, gradient)
                    assert error < 2e-4, error
                    started = time.perf_counter()
                    problem.value_and_grad(rho)
                    warm_seconds = time.perf_counter() - started
                    state, history = problem._spectral_adjoint._forward(
                        *problem._parameters(rho, 1.0)
                    )
                    jax.block_until_ready((state, history))
                    diagnostics = problem.gradient_diagnostics
                    if isinstance(history, HostHistory):
                        assert history_storage == "host"
                        assert all(
                            v.shape[0] <= problem.history_chunk_size
                            and all(d.platform == "cpu" for d in v.devices())
                            for chunk in history.chunks
                            for v in chunk
                        )
                        assert (
                            diagnostics["host_history_bytes"]
                            == diagnostics["stored_design_history_bytes"]
                        )
                        assert (
                            diagnostics["history_bytes_per_device"] * count
                            <= diagnostics["stored_design_history_bytes"]
                        )
                    else:
                        for array in history:
                            assert not array.is_fully_replicated
                            assert len(array.addressable_shards) == count
                            assert (
                                sum(s.data.nbytes for s in array.addressable_shards)
                                == array.nbytes
                            )
                            assert all(
                                s.device.platform == platform
                                for s in array.addressable_shards
                            )
                        assert (
                            diagnostics["history_bytes_per_device"] * count
                            == diagnostics["stored_design_history_bytes"]
                        )
                    for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
                        assert getattr(state, name) is None
                        assert not getattr(problem._initial, name).is_fully_replicated
                    row = dict(
                        component=component,
                        periodic_phase=phase,
                        stride=stride,
                        form=form,
                        axis=axis,
                        devices=count,
                        objective=actual,
                        relative_gradient_difference=error,
                        cold_seconds=cold_seconds,
                        warm_seconds=warm_seconds,
                        diagnostics=diagnostics,
                        device_memory_stats=[d.memory_stats() for d in devices[:count]],
                    )
                    report["cases"].append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print(json.dumps(row), flush=True)
        if periodic:
            report["passed"] = True
        else:
            sharding = dict(axis="z", num_devices=3, backend=platform)
            exact, rho = case(sharding=sharding, **storage)
            autodiff, _ = case(backend="autodiff", sharding=sharding)
            value, gradient = exact.value_and_grad(rho)
            expected, ad = autodiff.value_and_grad(rho)
            np.testing.assert_allclose(value, expected, rtol=2e-5)
            ad_error = relative_error(gradient, ad)
            assert ad_error < 1e-4, ad_error
            direction = ad / max(np.max(abs(ad)), 1e-30)
            finite_difference = (
                exact.value(rho + 0.002 * direction)
                - exact.value(rho - 0.002 * direction)
            ) / 0.004
            analytic = float(np.sum(gradient.astype(np.float64) * direction))
            np.testing.assert_allclose(finite_difference, analytic, rtol=0.005)
            report.update(
                passed=True,
                autodiff_relative_gradient_difference=ad_error,
                directional_finite_difference=finite_difference,
                directional_adjoint_derivative=analytic,
            )
    with (output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2)
    print("VALIDATION_PASSED", json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument(
        "--history-storage", choices=("device", "host"), default="device"
    )
    parser.add_argument("--history-chunk-size", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(
        args.platform,
        args.quick,
        args.output,
        args.history_storage,
        args.history_chunk_size,
        periodic=args.periodic,
    )
