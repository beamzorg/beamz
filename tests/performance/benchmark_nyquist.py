"""Measure the 2D metalens example in fresh CPU processes on Linux or macOS.

Run from the repository root with python -m tests.performance.benchmark_nyquist.
The high-water mark includes setup, reference illumination and compilation.
Only the five timed evaluations exclude the warmup.
"""

import json
import multiprocessing
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np


def measure(method):
    import resource

    # Reuse the two setup cells so the calibration, density and material
    # mapping cannot drift away from the example. Skip plots and AD tapes.
    notebook = (
        Path(__file__).parents[2] / "examples/notebooks/topology_metalens_2d.ipynb"
    )
    cells = {c["id"]: c for c in json.loads(notebook.read_text())["cells"]}
    lens = {}
    for key in ("metalens-1", "lens-objective"):
        exec(compile("".join(cells[key]["source"]), str(notebook), "exec"), lens)
    frequency = method == "frequency"
    options = (
        {}
        if frequency
        else dict(sampling_stride=method, sampling_max_frequency=lens["f_max"])
    )
    problem = lens["TopologyProblem"](
        lens["sim"],
        lens["topology"],
        lens["objective"],
        gradient_backend="frequency" if frequency else "time",
        material_sampling="nearest",
        **options,
    )
    problem.value_and_grad(lens["rho"])
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        value, gradient = problem.value_and_grad(lens["rho"])
        gradient = np.asarray(gradient)
        elapsed.append(perf_counter() - start)
    diag = problem.gradient_diagnostics
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(
        method=method,
        score=float(value),
        monitor_interval=int(problem.program.monitors[0].dft_record_interval),
        frames=diag.get("sampled_timesteps"),
        dft_values=diag.get("stored_design_dft_values"),
        retained_bytes=diag["stored_design_dft_values"]
        * np.dtype(np.complex64).itemsize
        if frequency
        else diag["stored_design_history_bytes"],
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        median_ms=1000 * float(np.median(elapsed)),
        slope=float(np.vdot(gradient, lens["direction"])),
    )
    if frequency:
        report["forward_ratio"] = diag["terminal_field_ratio"]
        report["adjoint_ratios"] = diag["adjoint_terminal_field_ratios"]
    else:
        report["stride"] = diag["sampling_stride"]
    return gradient, report


def main():
    os.environ.update(JAX_PLATFORMS="cpu", MPLBACKEND="Agg")
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        full = None
        for method in (1, "frequency", 4, 5, "auto", 7, 8, 10, 11):
            gradient, report = pool.apply(measure, (method,))
            if full is None:
                full = gradient
            report["error_percent_vs_full"] = 100 * float(
                np.linalg.norm(gradient - full) / np.linalg.norm(full)
            )
            print(json.dumps(report, default=float), flush=True)


if __name__ == "__main__":
    main()
