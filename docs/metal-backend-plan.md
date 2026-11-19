# Metal on Apple Silicon

**The default Metal schedule reached 4.93 effective GCUPS on a 383 × 383 × 127 pulse over 512 steps.** The same simulation reached 3.55 GCUPS with every tile active and 3.97 effective GCUPS including setup and checkpoint extraction. Two smaller guides ran 11.5× and 12.9× faster than JAX CPU on the same M4.

**The distinction matters for a running simulation.** BeamZ divides physical grid volume times steps by solver time. Starting from zero, the solver can leave some tiles at zero until the discrete stencil can reach them. This saves real time and preserves every checked output. No dense median reached 4 GCUPS. For a checkpoint or a long run after the wave has filled the grid, use the dense measurements.

## Running BeamZ

Install the Xcode Command Line Tools on macOS. The first Metal call compiles a small Objective-C bridge into a temporary directory. Metal compiles and caches the specialized shader pipelines in process. Use an explicit backend to reproduce a measurement.

```python
results = sim.run(backend="metal")
# For a checkpoint, use advance instead.
segment = sim.advance(backend="metal", num_steps=100)
continued = sim.advance(backend="metal", state=segment.state)
```

On Apple Silicon, `run` and `advance` with `backend="auto"` consider native Metal for single-device 3D CPU-JAX workloads of at least 175,000 cells and 64 steps. Automatic selection skips higher precision and hybrid workloads. Use `BEAMZ_METAL_AUTO=0` to opt out or `backend="jax"` to pin JAX. Check `results.execution_plan` for the selected backend, binding and schedule. Differentiable execution still requires an explicit Metal request.

The native solver handles real FP32 fields, electric conductivity, uniform and graded spacing, CPML and PEC walls, mode and sparse sources, field recorders and adaptive termination. Set a frequency monitor's `interval`, `t_start` and `t_end` in the simulation's absolute clock, with times in seconds and interval in steps. `window="hann"` requires a finite end time. The default rectangular window preserves existing monitor behavior. Recording synchronizes at capture steps. Adaptive checks read fields at chunk boundaries.

Explicit Metal uses a **hybrid forward path** for periodic and Bloch seams, dispersive and tensor media, and magnetic material updates. Metal takes the six spatial differences per phase. JAX handles ghost cells, CPML, material response, sources and observations. Two host callbacks per timestep can dominate the runtime. These cases are excluded from the native speed claims. Existing BeamZ restrictions on mode ports and dispersive automatic termination still apply. Use JAX for 2D and sharded execution.

## Inverse design

For an existing `InverseDesign` and a scalar objective over modal data, build the function once and reuse it across density updates.

```python
import jax

design = design.updated_copy(backend="metal", gradient_backend="autodiff")
evaluate = jax.jit(jax.value_and_grad(design.make_objective_fn(objective)))
value, gradient = evaluate(design.design_region.initial_parameters)
```

For direct material optimization, use `solver = sim.differentiable(backend="metal")` and differentiate a scalar function of `solver(epsilon)`. Supply cell permittivities or a tuple on the three electric Yee supports. Keep sources, conductivity and the simulation clock fixed. Metal gradients require uniform, lossless, scalar 3D media with fixed sources, CPML or PEC walls and frequency monitors. Use JAX for higher derivatives and trainable source amplitudes.

JAX differentiates the design mapping and objective. Metal transposes the discrete field updates, CPML recurrences and DFT interpolation. A small design region can retain just the corrected electric curls on its staggered supports. Larger regions use field and CPML checkpoints and replay one chunk at a time. Set `checkpoint_interval` to control replay length, or use zero to retain every curl on small problems. The direct tape costs 12 bytes per padded site per timestep in its bounding box.

With `checkpoint_interval=None`, Metal first tries a direct tape for a local design if it fits. Otherwise it balances replay chunks and searches smaller memory footprints when needed. Inspect `design.execution_plan` or `solver.execution_plan` for the tape strategy, checkpoint interval, estimated peak bytes, tape and checkpoint bytes, and budget. The default budget is 75% of Metal's recommended working set. Override it with `BEAMZ_METAL_MEMORY_MB` in MiB. Estimates cover major solver arrays and exclude the application's other allocations, compiler caches and allocator overhead. They are planning estimates, not measured process memory.

The replay buffer holds one chunk of curls. For example, 129 steps on a 79 × 95 × 127 grid use chunks of 48, 48 and 33 steps. This needs 540 MiB for curls and two saved checkpoints. An explicit interval of 64 uses 720 MiB for curls and the same number of checkpoints. Concurrent pullbacks use separate buffers. Metal keeps at most one idle replay buffer for reuse, and macOS can reclaim its contents.

On CPU, JAX's `buffer_callback` lets Metal write packed checkpoints directly into JAX output buffers. Other JAX backends and releases without buffer callbacks use `pure_callback`. A pullback leaves the checkpoints unchanged. While Metal reads the current chunk of curls, a CPU worker restores the next checkpoint into separate replay fields and CPML memory. The next replay waits for both operations before overwriting the curls. Replay and reverse share read-only material coefficients and CPML profiles.

For material gradients starting from zero fields and CPML memory, the fused reverse sweep can skip tiles that the source could not yet have reached. Nonzero initial fields, nonzero CPML memory and requested initial-state derivatives disable this source bound. Only monitors that contribute to the objective inject reverse signals. When all terminal field and CPML derivatives are zero, fused replay also skips work that cannot reach an active monitor in the remaining time. On short checkpointed runs with both bounds, the kernels also skip individual sites within a tile. Longer runs use tile bounds alone. Use `BEAMZ_METAL_SCHEDULE=dense` to run every tile as a control.

### Spectral gradients and optimizer benchmarks

For a decayed pulse and full-run rectangular DFT monitors sampled every step, select `backend="metal", gradient_backend="frequency"`. Use `jax.value_and_grad` without an outer `jit`. Metal stores electric spectra on the design supports and runs two real quadrature sweeps per complex adjoint source. JAX groups frequencies, projects modes and computes the material pullback. No time history is retained. The plan reports `dft_bytes` for one set of design spectra. The number of stored complex values scales with frequency count and design volume.

The spectral method checks the final field norm relative to the peak sampled every 64 steps and at the final step. Sampling can underestimate the peak and reject a borderline result. Inspect `design.gradient_diagnostics` for decay ratios and solve counts. For an unfinished pulse, a resonance that has yet to decay, or a time window, use exact autodiff.

Run the following commands from the repository root. The benchmark reports setup, first iteration, median warm iteration, objective trajectory and gradient norms as JSON lines.

```bash
python -m tests.performance.benchmark_metal_design --backend jax
python -m tests.performance.benchmark_metal_design --backend metal
python -m tests.performance.benchmark_metal_design --gradient frequency --run-fs 1000
```

On an Apple M4 with 24 GB, each 40 × 40 × 16 case used CPML, a mode source, modal readout and four Adam updates. The table shows seconds per warm iteration, including the objective, gradient and optimizer update. Exact autodiff used 2,624 timesteps, a 64-step JAX checkpoint interval and automatic Metal planning. The last column uses a longer 5,246-step window to exercise spectral decay checks.

| Design | JAX CPU exact | Metal exact | Metal spectral, longer run |
| --- | ---: | ---: | ---: |
| Bend | 2.620 | 0.176 | 0.979 |
| Splitter | 3.940 | 0.252 | 0.671 |
| Two-frequency demultiplexer | 3.375 | 0.237 | 0.952 |
| Volumetric splitter | 3.031 | 0.185 | 0.595 |

The maximum absolute objective difference between the exact runs was 8.95 × 10⁻⁸. On the longer demultiplexer run the first Metal spectral gradient differed from the exact Metal gradient by 5.79 × 10⁻⁵ in relative L2 norm on both schedules. These small fixtures exercise optimizer integration. They do not predict performance on a fabrication-scale device.

The optional Metal hardware workflow runs the parity suite and archives both sets of Metal timings on Mondays or by manual dispatch. It requires a trusted default-branch runner with the `self-hosted`, `macOS`, `ARM64` and `metal` labels, Xcode Command Line Tools, Rust and the repository variable `BEAMZ_METAL_RUNNER=enabled`. It never runs pull request code.

### Measuring throughput

Effective reverse GCUPS counts all physical cells, including skipped tiles, once per timestep. To time a complete pullback, synchronize the forward `jax.vjp` result before starting the timer and call `jax.block_until_ready` on the returned gradients. This includes transfers, checkpoint replay and JAX work in addition to the native reverse sweep.

## Fused measurements

Apple M4 with 10 GPU cores and 24 GB unified memory, macOS 15.6, Python 3.11.14 and JAX 0.10.2 on CPU. The Mac ran on battery alongside other work. Each comparison used one simulation of a binary silicon guide in silica on an 80 nm grid. All cases used FP32, 12-cell CPML on six faces, one TE mode source at 1.55 µm and two downstream mode monitors with three frequencies sampled every step. CW denotes continuous drive with a four-period turn-on.

One update covers both half-steps and all six field components. The solver timer includes dispatch, CPML, injection and DFT updates through device completion. The wall timer also includes setup and checkpoint extraction. Both exclude the later modal decomposition. Each backend had one warm-up, followed by fresh, synchronized calls. Rates and wall times are medians. See the [complete samples and per-output errors](metal-m4-fused.json).

### Default Metal schedule

These measurements used `backend="metal"` after the source and monitor dispatches were separated. Metal chose its schedule automatically. The two JAX comparisons used two CPU and five Metal timings each. The largest grid used three alternating pairs of dense and default Metal runs. The [raw data](metal-m4-fused.json) records these measurements under `auto_runs` and the earlier forced-fusion benchmarks below under `runs`.

| Grid (z × y × x) | Drive | Steps | Reference | Reference GCUPS | Metal effective GCUPS | Metal wall (s) | Speedup |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 95 × 63 × 127 | CW | 1,024 | JAX CPU | 0.218 | 2.509 | 0.331 | 11.5× |
| 103 × 95 × 127 | Pulse | 512 | JAX CPU | 0.201 | 2.595 | 0.274 | 12.9× |
| 383 × 383 × 127 | Pulse | 512 | Dense Metal | 3.546 | 4.926 | 2.403 | 1.39× |

On the large pulse, the field could not yet reach 28.1% of physical cell updates. Counting only executed updates gives 3.54 GCUPS. Every checked output matched dense Metal exactly. Both JAX comparisons matched all six fields and twelve CPML histories exactly. The largest relative L2 error across DFT data and mode amplitudes was 8.33 × 10⁻⁸.

### Earlier forced-fusion runs against JAX CPU

| Grid (z × y × x) | Drive | Steps | JAX GCUPS | Metal effective GCUPS | Metal range | Speedup | Metal wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 159 × 47 × 95 | Pulse | 1,024 | 0.153 | 2.475 | 2.47–2.52 | 16.2× | 0.31 |
| 95 × 63 × 127 | CW | 1,024 | 0.157 | 2.405 | 1.98–2.62 | 15.3× | 0.37 |
| 103 × 95 × 127 | Pulse | 512 | 0.150 | 2.441 | 2.36–2.58 | 16.2× | 0.30 |
| 319 × 319 × 95 | Pulse | 384 | 0.202 | 4.004 | 3.76–4.73 | 19.8× | 1.34 |

Each row used five consecutive Metal calls after the CPU measurements. There were three timed CPU calls for each smaller guide and one on 319 × 319 × 95. The speedup for that row is an estimate based on a single timed CPU call. Three of its five Metal runs cleared 4.

### Earlier forced-fusion runs against the same kernel with every tile active

The larger grids use dense Metal as the reference. Each row used three consecutive dense calls followed by five consecutive launches with skipping enabled, each series following its own warm-up.

| Grid (z × y × x) | Drive | Steps | Dense GCUPS | Effective GCUPS | Effective range | Wall (s) | Wall GCUPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 383 × 383 × 127 | Pulse | 512 | 3.38 | 4.51 | 4.36–4.99 | 2.67 | 3.57 |
| 255 × 255 × 255 | Pulse | 1,024 | 3.00 | 2.65 | 2.52–3.02 | 7.42 | 2.29 |
| 319 × 319 × 191 | CW | 768 | 2.25 | 2.72 | 2.55–3.13 | 6.33 | 2.36 |

On 255³ the second series slowed down over time. That run order makes it hard to separate changes in machine load from the benefit of skipping. I repeated both pulse cases with four timed calls per schedule, switching which ran first on each pair and pausing five seconds before each timed call. The pause is outside both timers. These measurements describe occasional launches. Use the consecutive measurements to plan a batch.

| Grid (z × y × x) | Drive | Steps | Dense GCUPS | Effective GCUPS | Effective range | Wall (s) | Wall GCUPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 383 × 383 × 127 | Pulse | 512 | 3.60 | 5.06 | 4.04–5.11 | 2.72 | 3.50 |
| 255 × 255 × 255 | Pulse | 1,024 | 3.59 | 4.15 | 2.40–4.27 | 4.76 | 3.57 |

### How much work was skipped?

For each tile and substep, I intersected its moving box with the physical grid, excluding padding. I counted those sites only in time blocks where the whole group returned early. The last column divides the remaining count by the same measured solver time. It measures the physical sites actually advanced in the consecutive runs. The separate dense control measures the cost of advancing the full grid.

| Grid (z × y × x) | Steps | Skipped | Effective GCUPS | Executed GCUPS |
| --- | ---: | ---: | ---: | ---: |
| 159 × 47 × 95 | 1,024 | 4.0% | 2.475 | 2.375 |
| 95 × 63 × 127 | 1,024 | 3.5% | 2.405 | 2.321 |
| 103 × 95 × 127 | 512 | 6.3% | 2.441 | 2.286 |
| 319 × 319 × 95 | 384 | 29.3% | 4.004 | 2.829 |
| 383 × 383 × 127 | 512 | 28.1% | 4.507 | 3.241 |
| 255 × 255 × 255 | 1,024 | 11.6% | 2.645 | 2.340 |
| 319 × 319 × 191 | 768 | 16.8% | 2.722 | 2.265 |

### Numerical checks

Every comparison passed the original per-output relative L2 limit of 1e-4. The six fields and twelve CPML arrays matched exactly at the final checkpoint of all four JAX comparisons. The largest relative L2 error was 1.18e-7, in the real DFT data. Both mode monitors received nonzero signals in every case. The dense and optimized Metal outputs agreed exactly on fields, memories, DFT values, weights and modal amplitudes. The harness compares the final timed result from each schedule. A timing range alone cannot establish numerical agreement on other grids.

## How the fused kernel works

Each Metal threadgroup advances a tile for 8 or 16 complete Yee steps. Physical position `p` at local step `t` belongs to the moving coordinate `q = p + (t,t,t)`. For an axis unit vector `u`, the magnetic update reads the previous electric field at `q - (1,1,1)` and `q - (1,1,1) + u`. The electric update reads the updated magnetic field at `q` and `q - u`. No dependency crosses into a later tile along any axis. Tiles with the same sum of tile indices can run together. Device-memory barriers synchronize the two half-steps inside each threadgroup. Metal dispatch order synchronizes successive diagonals. The final block can contain fewer steps.

A rectangular region holds every source site and nonzero monitor interpolation tap for the entire block. It uses separate half-steps. Electric injection now finishes before DFT sampling on every step, so overlapping and disjoint monitors follow the same path. CPML stays active on every affected derivative. Electric and magnetic fields each store three adjacent FP32 values per site with a 12-byte stride. Wide grids use two adjacent x sites per thread. Smaller guides use one. The shader relies on the GPU cache for intermediate magnetic values. An earlier version that explicitly staged them in threadgroup memory and repaired tile edges ran slower.

### Exact skipping on a fresh start

When every field and CPML memory starts at zero, no disturbance can travel more than one negative coordinate step and one positive coordinate step per Yee update. The two directions have separate bounds because they correspond to the two half-steps. CPML adds only local history. For each tile, the scheduler bounds both distances from the source box to its entire trajectory over a time block. The group returns early only if the tile is unreachable throughout that block. The source and monitor region still runs every step. No amplitude threshold or numerical approximation is involved.

Checkpoints with nonzero fields, nonzero CPML history or a nonzero step use every tile. Skipping saves the most work on wide grids during launch. Its benefit declines as the signal reaches more of the domain. The portable tests independently propagate Boolean support through both half-steps and check every skipped tile. They also verify ordering under reversed traversal of equal-rank tiles. Hardware tests cover nonzero initial states, CPML-only seeds, uneven dimensions, overlapping injections and observations, partial time blocks and cross-backend continuation.

Set `BEAMZ_METAL_SCHEDULE` to compare execution paths. These controls are for testing and tuning. They leave the public BeamZ backend selection unchanged.

| Setting | Execution |
| --- | --- |
| `auto` (default) | Fused at 175,000 padded sites and above. Smaller domains use the split schedule. |
| `fused` | Force moving tiles with exact skipping when eligible. |
| `dense` | Use the same fused kernel and advance every tile, including initially empty ones. |
| `split` | Use separate magnetic and electric dispatches with z strips where possible. |

Pre-electric injection requires a global barrier and always uses the global split schedule. The grid thresholds were tuned on this Mac.

## Reproduce the fused measurements

Run these commands from the repository root with BeamZ and test dependencies installed. The default reference is JAX CPU. Standard output contains JSON and standard error contains the per-run log. Add `--count-skipped` to any command to rebuild the launch schedule after timing and include the physical update counts and executed rate. Use `--reference split` to compare against separate half-steps.

```sh
python -m tests.performance.benchmark_metal --shape 95 63 127 --steps 1024 --continuous-wave --reference-repeats 2 --count-skipped
python -m tests.performance.benchmark_metal --shape 103 95 127 --steps 512 --reference-repeats 2 --count-skipped
python -m tests.performance.benchmark_metal --shape 383 383 127 --steps 512 --reference dense --alternate --repeats 3 --count-skipped
python -m tests.performance.benchmark_metal --schedule fused --shape 159 47 95 --steps 1024 --reference-repeats 3
python -m tests.performance.benchmark_metal --schedule fused --shape 95 63 127 --steps 1024 --continuous-wave --reference-repeats 3
python -m tests.performance.benchmark_metal --schedule fused --shape 103 95 127 --steps 512 --reference-repeats 3
python -m tests.performance.benchmark_metal --schedule fused --shape 319 319 95 --steps 384 --reference-repeats 1
python -m tests.performance.benchmark_metal --schedule fused --shape 383 383 127 --steps 512 --reference dense --reference-repeats 3
python -m tests.performance.benchmark_metal --schedule fused --shape 255 255 255 --steps 1024 --reference dense --reference-repeats 3
python -m tests.performance.benchmark_metal --schedule fused --shape 319 319 191 --steps 768 --continuous-wave --reference dense --reference-repeats 3
python -m tests.performance.benchmark_metal --schedule fused --shape 383 383 127 --steps 512 --reference dense --alternate --repeats 4 --rest-seconds 5
python -m tests.performance.benchmark_metal --schedule fused --shape 255 255 255 --steps 1024 --reference dense --alternate --repeats 4 --rest-seconds 5
python -m pytest tests/hardware/test_metal_backend.py tests/unit/test_metal_schedule.py tests/unit/test_jax_cpml_scales.py tests/validation/analytical/test_guided_cpml_projection.py
```

## Historical measurements before fusion

These [archived measurements](metal-m4-benchmark.json) describe the earlier solver and the CPML correction. They predate the packed field layout and the fused kernel. The current split option shares the new field layout.

Apple M4 with 10 GPU cores and 24 GB unified memory, macOS 15.6, Python 3.11.14 and JAX 0.10.2 on CPU. Each pair used the same BeamZ simulation, a binary silicon guide in silica on an 80 nm grid, 12-cell CPML on **all six faces**, one TE mode source at 1.55 µm and two downstream mode monitors with three frequencies each. CW denotes a sustained carrier with a four-period turn-on. The pulse uses the existing BeamZ CUDA benchmark envelope.

The rates below are medians after one warm-up and five fresh, synchronized `advance` calls per backend. One cell update covers both half-steps and all six field components. The count includes physical CPML cells and excludes storage padding. Timers include dispatch, source injection, CPML and DFT updates through device completion. They exclude setup, compilation and snapshot decoding. Modal decomposition runs afterward. The [raw measurements](metal-m4-benchmark.json) include every timed sample, median wall times and individual errors.

The Mac was running on battery and handling other work. Each row gives the JAX CPU run followed by Metal on the same simulation. The repeat column comes from a second sweep of all nine simulations on Metal alone, with the same warm-up and five samples. It provides a check on timing variability. The accuracy columns and wall time use the paired runs. Wall time includes setup and checkpoint extraction.

| Grid (z × y × x) | Drive | Steps | JAX GCUPS | Metal GCUPS | Metal repeat GCUPS | Metal wall (s) | Mode error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 159 × 47 × 95 | Pulse | 384 | 0.180 | 2.281 | 2.225 | 0.141 | 2.78e-08 |
| 95 × 63 × 127 | Pulse | 512 | 0.159 | 2.045 | 1.992 | 0.214 | 1.43e-08 |
| 95 × 63 × 127 | CW | 1,024 | 0.126 | 1.629 | 1.831 | 0.516 | 1.98e-08 |
| 48 × 64 × 128 | Pulse | 1,024 | 0.084 | 1.361 | 1.550 | 0.319 | 3.91e-08 |
| 159 × 47 × 95 | Pulse | 1,024 | 0.120 | 1.762 | 1.988 | 0.451 | 3.79e-08 |
| 95 × 63 × 127 | Pulse | 1,024 | 0.114 | 1.276 | 1.393 | 0.658 | 3.34e-08 |
| 159 × 47 × 191 | Pulse | 1,024 | 0.126 | 1.729 | 1.715 | 0.889 | 3.55e-08 |
| 159 × 47 × 95 | CW | 1,024 | 0.141 | 1.717 | 2.221 | 0.454 | 1.49e-08 |
| 319 × 63 × 95 | Pulse | 1,024 | 0.158 | 1.801 | 2.076 | 1.240 | 3.52e-08 |

Metal reached at least 2 GCUPS in two of nine paired cases and three of nine cases in the separate GPU sweep. The first eight rows repeat the original experiment. The ninth adds a larger cross section perpendicular to the guide. CPU timing varied substantially from the earlier measurements, so a change in the Metal-to-JAX ratio alone would overstate GPU improvements.

The 319 × 63 × 95 pulse reached 1.80 GCUPS after the JAX runs and 2.08 GCUPS in the separate sweep. In an additional test with an **eight-second pause between calls**, its five samples ranged from 2.41 to 2.48 GCUPS, with a median of 2.42. Median wall time for a complete warm call was 0.939 seconds, equivalent to 2.08 GCUPS including setup and checkpoint extraction. The pause is outside both timers. All five final states matched the warm-up. These spaced timings describe occasional simulations. Use the consecutive measurements to plan a batch.

### What changed numerically

On macOS, the CPU compiler could combine the scaling of one interior finite difference with the curl subtraction when BeamZ concatenated the corrected CPML walls. Which terms it contracted depended on the array shape. The old CPU path produced a nonzero interior curl in a one-step example where the two scaled differences were equal. The small discrepancy accumulated in weak residual fields after the pulse.

For 3D FP32 CPML on JAX CPU on macOS, BeamZ now reads the sign bit of the scaled derivative before the slab replacement. This makes the compiler round that product separately on the tested build. The operation preserves the value and the gradient, including at negative zero. Metal now spells out the fused multiply-add order for the memory recurrence and the corrected derivative. The CPML coefficients, physical model, source and monitor locations, and tolerance are unchanged. The parity result uses this corrected JAX path. The earlier CPU executable still differs.

The benchmark requires nonzero received mode amplitudes and a relative L2 error at most 1e-4 for each field component, each of 12 CPML arrays, the real and imaginary DFT data, the DFT weights and each monitor’s complex mode amplitudes. The table shows the larger of the two mode errors. The hardware tests also check cancellation, two magnetic memory updates against NumPy, long pulse decay, checkpoint continuation and equivalence of tiled and global timesteps. Exact agreement is an observation for these grids and software versions.

In a separate straight-guide test on Metal, the amplitude ratio of reflected to forward waves stayed below 0.002 for both propagation directions, both aperture widths and four monitor offsets. The projected and flux-based powers agreed within a relative tolerance of 5e-4. This tests that guide and boundary placement. Other modes, angles and materials can have different reflection levels.

### Alternating comparisons

To isolate the implementation changes, a second experiment alternated which Metal version ran first. Each used the same compiled inputs, a fresh initial state and 512 pulse steps. The table shows medians of six timings per version after warm-up. Setup covers creating the stepper, including packing monitor data and preparing the dispatch list. All corresponding fields, memories and DFT arrays were equal. These short trials help distinguish the code changes from differences in machine load between sweeps.

| Grid (z × y × x) | Earlier GCUPS | Current GCUPS | Change | Earlier setup (ms) | Current setup (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 159 × 47 × 95 | 2.148 | 2.206 | +2.7% | 15.4 | 7.3 |
| 95 × 63 × 127 | 1.429 | 1.601 | +12.0% | 18.0 | 7.8 |
| 159 × 47 × 191 | 1.746 | 1.685 | -3.5% | 35.9 | 19.3 |
| 48 × 64 × 128 | 1.339 | 1.422 | +6.2% | 13.1 | 5.2 |
| 319 × 63 × 95 | 1.724 | 1.767 | +2.5% | 41.0 | 26.5 |

A similar alternating test used two compiled JAX CPU scans on 159 × 47 × 95 with 256 pulse steps. The earlier CPU path reached 0.165 GCUPS and the corrected path reached 0.154 GCUPS (-6.4%, six samples each). This comparison measures just the synchronized scans. The raw file includes all timings from both alternating tests.

### Earlier measurements

These are the original eight measurements before either backend changed. The raw file preserves them under `before_fix`. The CPML column gives the largest relative L2 error over the 12 arrays. Four cases exceeded the tolerance.

| Grid (z × y × x) | Drive | Steps | JAX GCUPS | Metal GCUPS | CPML error | Check |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 159 × 47 × 95 | Pulse | 384 | 0.355 | 2.224 | 2.83e-05 | Pass |
| 95 × 63 × 127 | Pulse | 512 | 0.310 | 2.056 | 7.77e-05 | Pass |
| 95 × 63 × 127 | CW | 1,024 | 0.285 | 2.071 | 6.09e-05 | Pass |
| 48 × 64 × 128 | Pulse | 1,024 | 0.313 | 1.592 | 5.86e-05 | Pass |
| 159 × 47 × 95 | Pulse | 1,024 | 0.357 | 2.237 | 4.43e-04 | Fail |
| 95 × 63 × 127 | Pulse | 1,024 | 0.296 | 2.097 | 1.17e-04 | Fail |
| 159 × 47 × 191 | Pulse | 1,024 | 0.208 | 2.161 | 4.89e-04 | Fail |
| 159 × 47 × 95 | CW | 1,024 | 0.328 | 2.240 | 1.28e-04 | Fail |

### Earlier implementation

The backend reuses the BeamZ compiler, staggered component shapes, material and CPML coefficients, source waveforms, monitor interpolation and public result decoder. The Metal session owns shared buffers until the final snapshot. Pairs of transverse CPML memories share a packed slab. The shader uses one cross section of material coefficients when all three electric supports are invariant along x, and dense volumes otherwise. Overlapping source terms are grouped by field address. In the archived benchmarks, electric injection and DFT sampling shared a dispatch when their addresses were disjoint.

The initial two-pass implementation measured about 0.78 GCUPS on the 48 × 64 × 128 open guide. Threadgroup changes alone gave small gains. The larger improvement came from advancing 8 or 16 timesteps per z strip, moving each internal cut down one plane after each complete step. This keeps the required neighbors at the correct half-step while reusing fields and memories in cache. The wider strip containing all source and monitor sites preserves observation timing. Narrower surrounding strips target about 56,000 sites. The solver falls back to one global step at a time for unsuitable dimensions and pre-E sources. These thresholds were tuned on this M4.

## Original bandwidth estimate

On a 10-GPU-core Apple M4 with 24 GB unified memory, run
`swift tests/performance/metal_probe.swift` from the checkout. The standalone shader advances six field arrays with forward and backward curl differences. One warm-up precedes five batches of 32 complete steps. Median GPU time converted to throughput gave **1.43 GCUPS at 128³** and **1.34 GCUPS at 256³** (1.33–1.37). Like BeamZ, the numerator counts the full material grid, including a fixed outer layer skipped here. Counting only updated sites gives 1.31 GCUPS at 256³. Timing excludes host encoding and setup. This probe measures throughput only and has no numerical parity test.

For large grids with little reuse between phases, each phase reads six FP32 values and writes three per cell assuming ideal neighbor reuse. Two phases cost 72 bytes per step. At [Apple's 120 GB/s M4 specification](https://support.apple.com/en-gb/121555), that implies 1.67 GCUPS for this traffic pattern. The probe implies about 97 GB/s of useful traffic. Neither number measures DRAM transactions.

The original estimate assumed data would cross main memory on each pass. Temporal reuse changes that assumption. The standalone probe remains useful as a streaming baseline.
