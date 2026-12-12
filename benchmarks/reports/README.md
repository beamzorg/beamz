# GPU benchmark reports

These are historical measurements, not tests or performance guarantees. Each
report records its workload, code revision, hardware, limitations, and commands.
Maintained runners live in `scripts/` and automated contracts in `tests/performance/`.
For retired experiments, use the [archived scripts](https://github.com/beamzorg/beamz/tree/e76fde40c229f019868c5c6c99f5ce8ebfe7c6e0/scripts)
with the revisions and settings recorded in each report.

- [Streamed CUDA and JAX scaling](H100_SCALING.md): final PR #287 results,
  limitations, reproduction commands, and the archived experiment evidence.
- [CUDA preparation memory](CUDA_PREPARATION_MEMORY.md): the memory diagnosis,
  fixes, and local RTX3090 capacity measurements supporting PR #285.
- [Modal notebook parity](modal-notebook-memory-fixes/README.md): unchanged
  tutorial outputs on the local RTX3090 after the memory fixes.
- [Cosine crossing](COSINE_H100.md): realistic resolution sweep.
- [H100 CPML12 kernels](HOPPER_CPML12.md): unfused/fused kernels and queue tiles.
- [H100 configuration search](HOPPER_SEARCH.md): launch and workload search.
- [H100 cube sweep](HOPPER_CUBE_SWEEP.md): size and allocator measurements
  **before** the preparation memory fixes; peak setup memory is not runtime usage.
- [Curved-interface smoothing](CURVED_INTERFACE_SMOOTHING.md): when full-tensor
  smoothing helps on four 3D structures, with limitations.
- [Uniform CPML constants on RTX 3090](CPML_CONSTANTS_RTX3090.md): 18 comparisons
  against main; runtime, memory and exact numerical parity.
- [RTX 3090 native CUDA schedule](RTX3090_SCHEDULE.md): first-solve crossover,
  warm solves and independent validation of temporal blocking.

Small CSV summaries are versioned beside the reports. Raw telemetry, generated
plots, executed notebooks, and detailed comparison exports belong under the
ignored `benchmarks/results/` directory. Historical raw artifacts are local and
are not included in a fresh checkout. Reproduction commands generate new results.
