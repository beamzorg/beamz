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

    # Run the notebook's setup in order, skipping plots and gradient comparisons.
    notebook = (
        Path(__file__).parents[2] / "examples/notebooks/topology_metalens_2d.ipynb"
    )
    lens = {}
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] == "code" and "benchmark-setup" in cell["metadata"].get(
            "tags", ()
        ):
            exec(compile("".join(cell["source"]), str(notebook), "exec"), lens)
    frequency = method == "frequency"
    problem = (
        lens["make_problem"]("frequency")
        if frequency
        else lens["make_problem"]("time", method, lens["f_max"])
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
