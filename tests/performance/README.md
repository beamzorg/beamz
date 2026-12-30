# Performance tests and runners

Read [Performance](../../docs/performance.md) for historical results and their
limitations. Run the commands below from the checkout root in a development
environment. The `benchmark_*.py` modules are explicit commands. Pytest collects
only `test_*.py`. Use a fresh directory under the ignored `results/` tree for
each run. Store raw results as CI artifacts or attach them to a release.

## CUDA sphere

Run each command in a fresh process with the native CUDA component built
for the checkout under test. The default 256³ grid uses 50 nm cells, a
dielectric sphere of radius 800 nm and index 1.45, eight cells of CPML
on all faces and 4,000 steps. Each run returns every Ez probe sample.

```sh
BEAMZ_CUDA_MIRROR=0 BEAMZ_CUDA_SPARSE=0 python -m tests.performance.benchmark_cuda_sphere --output results/full.json
python -m tests.performance.benchmark_cuda_sphere --output results/auto.json
```

Compare synchronized loop GCUPS only for full-grid runs. Compare wall
seconds for automatic runs, which can exploit symmetry and skip work.
The JSON separates the first call from warm medians. Check the adjacent
`.npy` traces for equality. Use `--cells 512 --cpml 12 --steps 1000` for
the larger domain or `--offset-y 5` to move both nodes off axis.

## Compare matched workloads

Use one process per backend with the same device visibility, grid, steps,
precision, boundary conditions, sources and monitors. Record the revision,
native ABI, driver, GPU model, clock settings and topology. To repeat the
[single-device comparison](../../docs/performance.md#measuring-a-new-build)
with four devices, run

```sh
for backend in jax cuda_streamed; do
  python -m tests.performance.benchmark_h100 --workload realistic_3d \
    --backend "$backend" --devices 4 --shard-axis auto --output "results/$backend-4.json"
done
```

`bare_3d` isolates the stencil. `realistic_3d` includes a heterogeneous guide,
six-face CPML, a Gaussian source and a plane DFT monitor. Both default to
128 × 256 × 384 cells (z, y, x), 500 steps and five warm samples.
The record distinguishes tracing,
compilation, warm kernel time, warm public API time and peak memory.
Use `compare_benchmarks` in [benchmark_schema.py](benchmark_schema.py) for
same-backend changes and `compare_backend_speedup` for matched backends.
Only controlled hardware can establish a regression.

## Other measurements

Run `python -m tests.performance.<module> --help` for options.

| Question | Module |
| --- | --- |
| How do two revisions or CUDA schedules compare? | `benchmark_cuda_revision`, `benchmark_cuda_realistic` |
| How does the workload scale across H100s? | `benchmark_h100_backends`, `benchmark_modal_scaling`, `summarize_modal_scaling` |
| How long does propagation take? | `benchmark_device_completion`, `validate_modal_scaling`, `compare_modal_scaling` |
| What fits in memory? | `benchmark_public_preparation`, `benchmark_compile_capacity` |
| How expensive are gradients? | `benchmark_cuda_fdtd`, `benchmark_cuda_inverse_design`, `benchmark_cuda_checkpoint_adjoint` |
| How fast is mesh import? | `benchmark_mesh_import`, `benchmark_raster_ownership`, `inspect_raster_ownership` |

`benchmark_rtx3090_cuda` compares the checkout with JAX on `origin/main` in
isolated processes. Use `--profile matrix` for the 18-case feature sweep
(64 × 96 × 128 cells, 160 steps, three warmups and 11 samples by default).
The single-case hardware test requires `BEAMZ_RUN_RTX3090_BENCHMARK=1`.
Run `benchmark_rtx3090_capacity` and `benchmark_cosine_h100` only on a dedicated
device. Both intentionally probe the GPU allocation limit.

For `benchmark_raster_ownership`, pass `--benchmark-root .` for the local
crossing case or the path to a checkout at `372143da` for the original adapter.

## Replay and provenance

```sh
JAX_PLATFORMS=cpu python -m tests.performance.analyze_cuda_layout_prediction
```

[Layout samples](fixtures/rtx3090-layout.json) contain the 13 original profiles
in replay order. Each `source` is relative to the [archived checkout](https://github.com/beamzorg/beamz/tree/4ce904f163da62551f1c2345993c9beff6aa3779).
The fixture preserves all 468 timings used for medians. Replaying a predictor
against its calibration data cannot establish performance on unseen shapes.
The [four-domain comparison](fixtures/rtx3090-comparison.json) accompanies
the [RunPod instructions](../../docker/runpod/H100.md).

For retired experiments use the [reports](https://github.com/beamzorg/beamz/tree/4ce904f163da62551f1c2345993c9beff6aa3779/benchmarks/reports),
[CUDA reviews](https://github.com/beamzorg/beamz/tree/4ce904f163da62551f1c2345993c9beff6aa3779/docs/reviews), [performance logs](https://github.com/beamzorg/beamz/tree/4ce904f163da62551f1c2345993c9beff6aa3779/tests/performance)
and [scripts](https://github.com/beamzorg/beamz/tree/4ce904f163da62551f1c2345993c9beff6aa3779/scripts) at their pinned revisions. Some older reports
describe local-only artifacts. Only tracked files are available in these snapshots.
