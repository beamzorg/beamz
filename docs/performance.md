# Performance

Choose a measurement that matches your workload. Warm throughput estimates the
cost of taking more time steps on an existing grid. For a single design, include
setup, compilation and the time it takes the signal to reach the monitors.
For inverse design, time the objective and gradient together.

These results describe specific historical builds. Grid shape, precision,
boundaries, monitor count, device topology and the native extension all affect
performance. Follow the links for the original code revisions and measurements.

## Apple Silicon

The [Metal backend report](metal-backend-plan.md) compares native GPU execution
with JAX CPU on the same M4, including CPML and mode-monitor accuracy checks.

## Large 3D grids on eight H100 GPUs

The [scaling study](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/benchmarks/reports/H100_SCALING.md)
used eight H100 SXM 80 GB GPUs, an 80 nm grid, 12-cell FP32 CPML, a mode
source and two mode monitors with 101 frequencies each. Each entry is the
median of five synchronized, warm 256-step samples across all eight devices.

| Grid (z × y × x) | Cells | JAX | Streamed CUDA |
| --- | ---: | ---: | ---: |
| 640 × 640 × 5120 | 2.097 billion | 73.92 GCUPS | 151.57 GCUPS |
| 128 × 1024 × 8192 | 1.074 billion | 66.76 GCUPS | 135.50 GCUPS |

One GCUPS is a billion material-cell updates per second. Count one full Yee
step per cell, including all field components. A 256-step sample may end
before the pulse reaches the far monitor.

In a separate S-bend experiment, both runs reached the decay and spectrum
criteria after 16,384 steps. The CUDA run took 82.68 s and the earlier JAX
baseline took 95.17 s. Each was a single trial including construction,
compilation and final mode decomposition. The 80 nm propagated comparison
passed. At 64 nm the two flux spectra passed but the raw pointwise DFT
comparison failed. Use the [archived measurements](https://github.com/beamzorg/beamz/releases/tag/evidence-pr287-20260929)
for the exact builds, tolerances and capacity experiments.

## Forward and inverse design on one RTX 3090

The [autodiff study](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/tests/performance/CUDA_AUTODIFF.md)
compared FP32 JAX and native CUDA on the same GPU, using JAX 0.9.0 and
native component 0.27.0 (ABI 27, base `6836a6fe`). Both backends used
the same physical problem. The gradient timings include forward propagation,
checkpoint replay, reverse propagation and differentiation of the objective.

| Workload | GPU JAX median | CUDA median | Speedup |
| --- | ---: | ---: | ---: |
| FDTD, 64 × 128 × 192, 512 steps | 187.88 ms | 107.23 ms | 1.75× |
| Bend objective and gradient, 100 nm | 257.24 ms | 179.63 ms | 1.43× |
| Bend objective and gradient, 50 nm | 1768.76 ms | 1331.84 ms | 1.33× |

After three warmups the study alternated backend order and synchronized each
call. It collected nine samples for FDTD and the 100 nm bend, seven at 50 nm.
Compilation, device placement and mode solving were outside the timed interval.
The [samples and optimized parameters](https://github.com/beamzorg/beamz/tree/4ce904f163da62551f1c2345993c9beff6aa3779/tests/performance/cuda_autodiff_results)
include version and validation records.

## Choosing a configuration

- **First solve or repeated solves.** Compilation and startup can outweigh
  faster stepping. In a separate [scheduling study](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/benchmarks/reports/RTX3090_SCHEDULE.md)
  the calibrated planner selected the faster first solve in 12 of 13 held-out
  cases and the faster warm solve in 9. The [layout study](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/docs/reviews/cuda-layout-prediction-2026-09-18.md)
  explains why changing the contiguous dimension helps some domains. The
  [schedule measurements](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/docs/reviews/pr334-post-merge-validation-2026-10-17.md)
  document the timing model and its limits.
- **Accuracy per unit time.** Compare diagonal and full interface smoothing on
  the observable you need. Total transmission can agree even when modal power
  differs. The [interface smoothing tutorial](https://github.com/beamzorg/beamz/blob/main/examples/notebooks/interface_smoothing_choice.ipynb)
  and [convergence measurements](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/benchmarks/reports/CURVED_INTERFACE_SMOOTHING.md)
  show how changing the grid changes that trade-off.
- **Memory.** Report preparation, peak live allocation and device residency
  separately. A [capacity sweep](https://github.com/beamzorg/beamz/blob/4ce904f163da62551f1c2345993c9beff6aa3779/benchmarks/reports/COSINE_H100.md)
  can deliberately exhaust GPU memory. Use an isolated device for such runs.

## Measuring a new build

From a checkout with the matching native extension and GPU-enabled JAX, run
each backend in a fresh process on the same device. For example, to measure
the canonical single-device workload with the default 128 × 256 × 384 grid
and 500 steps, run

```bash
python -m tests.performance.benchmark_h100 --workload realistic_3d --backend jax --output results/jax.json
python -m tests.performance.benchmark_h100 --workload realistic_3d --backend cuda_streamed --output results/cuda.json
```

These commands exercise a smaller grid and a different source than the
eight-device study above. Record the GPU model, driver, clocks, topology,
revision and native build alongside the JSON. Compare matching cases and
check numerical agreement before interpreting timings. The
[benchmark guide](https://github.com/beamzorg/beamz/blob/main/tests/performance/README.md)
covers available runners and the distinction between kernel and public API time.
