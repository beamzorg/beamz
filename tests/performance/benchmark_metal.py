"""Measure synchronized BeamZ execution against JAX CPU or a Metal control.

Run with python -m tests.performance.benchmark_metal on Apple Silicon.
"""

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from time import perf_counter, sleep
from unittest.mock import patch

import jax
import numpy as np

from tests.performance.cuda_workload import build_simulation


def _sample(sim, backend):
    start = perf_counter()
    # Reserve stdout for the machine-readable benchmark report.
    with redirect_stdout(sys.stderr):
        run = sim.advance(backend=backend)
    jax.block_until_ready(run.state)
    return run, perf_counter() - start


def _timings(times, rates):
    return dict(
        gcups=np.median(rates),
        samples=rates,
        wall_seconds=np.median(times),
        wall_samples=times,
    )


def measure(sim, backend, repeats, *, rest_seconds=0):
    times, rates = [], []
    for sample in range(repeats + 1):
        if sample and rest_seconds:
            sleep(rest_seconds)
        run, wall = _sample(sim, backend)
        if sample:
            times.append(wall)
            rates.append(run.results.performance.gcups)
    return run, _timings(times, rates)


def _alternate(sim, schedules, repeats, rest_seconds):
    """Warm each pipeline, then alternate which Metal schedule runs first."""
    times, rates, runs = ([], []), ([], []), {}
    for sample in range(repeats + 1):
        for i in (0, 1) if sample % 2 else (1, 0):
            if sample and rest_seconds:
                sleep(rest_seconds)
            with patch.dict(os.environ, BEAMZ_METAL_SCHEDULE=schedules[i]):
                runs[i], wall = _sample(sim, "metal")
            if sample:
                times[i].append(wall)
                rates[i].append(runs[i].results.performance.gcups)
    return [(runs[i], _timings(times[i], rates[i])) for i in (0, 1)]


def work_counts(sim, steps):
    """Rebuild the cold-start plan outside the timers and count physical sites."""
    from beamz.simulation.execute import runtime_inputs
    from beamz.simulation.metal import MetalStepper

    program = sim.compile(backend="metal")
    state = runtime_inputs(program, None, monitor_steps=steps)
    session = MetalStepper(program, state).session
    shape = program.grid.permittivity.shape
    total = int(np.prod(shape)) * steps
    skipped = 0
    if session.tiles is not None and len(session.tiles):
        depth = session.depth
        tiles = session.tiles.astype(np.int64)
        group = session.commands[session.commands[:, 0] == 4, 4:7][0]
        size = group * np.array([session.sites_x, 1, 1])
        # A dispatch beginning before the threshold skips the entire tile.
        # Full 64-step command buffers contain an integral number of blocks.
        blocks = (tiles[:, 3] + depth - 1) // depth
        for t in range(depth):
            low = np.maximum(tiles[:, :3] - t, 0)
            high = np.minimum(tiles[:, :3] + size - t, shape[::-1])
            cells = np.maximum(0, high - low).prod(axis=1)
            skipped += int(cells @ np.minimum(blocks, (steps - t + depth - 1) // depth))
    return dict(
        physical_cell_steps=total,
        skipped_cell_steps=skipped,
        skipped_fraction=skipped / total,
    )


def relative_error(ref, test):
    ref, test = np.asarray(ref), np.asarray(test)
    if ref.shape != test.shape or not (
        np.isfinite(ref).all() and np.isfinite(test).all()
    ):
        raise RuntimeError("Invalid shape or non-finite benchmark output")
    if np.array_equal(ref, test):
        return 0.0
    dtype = np.result_type(ref, test, np.float64)
    ref, test = ref.astype(dtype), test.astype(dtype)
    return float(np.linalg.norm(test - ref) / max(float(np.linalg.norm(ref)), 1e-30))


def benchmark(
    shape,
    steps,
    pml,
    boundary,
    repeats,
    continuous_wave=False,
    *,
    reference="jax",
    rest_seconds=0,
    schedule="auto",
    reference_repeats=None,
    alternate=False,
    count_skipped=False,
):
    if repeats < 1:
        raise ValueError("At least one measured repeat is required")
    if reference == "jax" and jax.default_backend() != "cpu":
        raise RuntimeError("Run with JAX_PLATFORMS=cpu to benchmark the CPU reference")
    if reference not in ("jax", "split", "dense"):
        raise ValueError("Reference must be jax, split or dense")
    if reference_repeats is None:
        reference_repeats = repeats
    if reference_repeats < 1:
        raise ValueError("At least one reference repeat is required")
    sim = build_simulation(
        shape,
        steps,
        pml=pml,
        monitor_type="mode",
        boundary=boundary,
        continuous_wave=continuous_wave,
    )
    if alternate:
        if reference == "jax" or reference_repeats != repeats:
            raise ValueError(
                "Alternation requires two Metal schedules with equal repeat counts"
            )
        (ref, baseline), (m, metal) = _alternate(
            sim, (reference, schedule), repeats, rest_seconds
        )
    else:
        with patch.dict(
            os.environ, BEAMZ_METAL_SCHEDULE=reference if reference != "jax" else "auto"
        ):
            ref, baseline = measure(
                sim,
                "jax" if reference == "jax" else "metal",
                reference_repeats,
                rest_seconds=rest_seconds,
            )
        with patch.dict(os.environ, BEAMZ_METAL_SCHEDULE=schedule):
            m, metal = measure(sim, "metal", repeats, rest_seconds=rest_seconds)
    errors = {}
    for key in (
        "ex",
        "ey",
        "ez",
        "hx",
        "hy",
        "hz",
        "dft_vec_re",
        "dft_vec_im",
        "dft_weight_sum",
    ):
        errors[key] = relative_error(getattr(ref.state, key), getattr(m.state, key))
    memories = {}
    for phase in ("h", "e"):
        key = f"cpml_psi_{phase}_terms"
        memories[phase] = [
            relative_error(a, b)
            for a, b in zip(getattr(ref.state, key), getattr(m.state, key), strict=True)
        ]
        errors[key] = max(memories[phase])
    signals = {}
    for name in ("mode_0", "mode_1"):
        amps = np.asarray(ref.results.mode(name).amps)
        if not np.any(abs(amps) > 0):
            raise RuntimeError(f"No signal at {name}")
        actual = np.asarray(m.results.mode(name).amps)
        signals[name] = float(np.max(abs(actual)))
        errors[name] = relative_error(amps, actual)
    report = dict(
        shape=shape,
        continuous_wave=continuous_wave,
        steps=steps,
        pml=pml,
        boundary=boundary,
        reference=reference,
        schedule=schedule,
        rest_seconds=rest_seconds,
        alternate=alternate,
        **{reference: baseline},
        metal=metal,
        speedup=metal["gcups"] / baseline["gcups"],
        metal_peak_mode_amplitudes=signals,
        relative_l2=errors,
        cpml_term_relative_l2=memories,
        passed=max(errors.values()) <= 1e-4,
    )
    if count_skipped:
        del ref, m
        with patch.dict(os.environ, BEAMZ_METAL_SCHEDULE=schedule):
            report.update(work_counts(sim, steps))
        metal["executed_gcups"] = metal["gcups"] * (1 - report["skipped_fraction"])
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise RuntimeError(f"Metal parity check failed against {reference}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, nargs=3, default=(48, 64, 128))
    parser.add_argument("--pml", type=int, default=12)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--boundary", choices=("all", "ports"), default="all")
    parser.add_argument("--continuous-wave", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reference", choices=("jax", "split", "dense"), default="jax")
    parser.add_argument("--reference-repeats", type=int)
    parser.add_argument(
        "--schedule", choices=("auto", "split", "fused", "dense"), default="auto"
    )
    parser.add_argument("--rest-seconds", type=float, default=0)
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument(
        "--count-skipped",
        action="store_true",
        help="Rebuild the schedule after timing to report physical work",
    )
    benchmark(**vars(parser.parse_args()))
