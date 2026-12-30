# BeamZ CUDA backend

The optional `beamz._cuda` extension provides native CUDA execution for 3D
FDTD. Select it with `sim.run(backend="cuda")`. Its planner selects ordinary
Yee updates or temporal blocking based on the grid, workload, devices, and
available memory. Use `schedule="streamed"` or `schedule="mstep"` to request
a specific CUDA schedule. `results.cuda_plan` reports the selected binding,
schedule, allocation estimates, and selection reason.

```python
results = simulation.run(
    backend="cuda",
    sharding={"axis": "auto", "num_devices": 2},
)
print(dict(results.cuda_plan))
```

Temporal sharding supports uniform and rectilinear metrics, configured CPML
profiles, adaptive termination, and time-domain field recorders. CPML12 has a
specialized rolling kernel for eligible uniform grids. `simulation.advance()`
can return a detached checkpoint for resuming or branching a simulation.
`simulation.clear_compiled_cache()` releases resident CUDA sessions.

Set `BEAMZ_CUDA_MEMORY_BUDGET_BYTES` to constrain the native plan or
`BEAMZ_CUDA_MEMORY_POLICY=capacity` to select the ordinary schedule. Use
`backend="jax"` for 2D, periodic or Bloch, and for full-tensor gradients. Tensor permeability and tensor
poles require `backend="jax"` or the streamed CUDA FFI path
(`backend="cuda_streamed"`).

For prebuilt wheels see [GPU installation](../docs/getting-started.md#nvidia-gpu).

## Four-step temporal sweeps

On a single GPU, the automatic planner can advance four FP32 Yee timesteps
per sweep. It checks the device capability and shared memory, field and
absorber shapes, material representation, observation density and free
memory. The fast path currently covers uniform spacing, scalar lossless
magnetic coefficients, block-encoded dielectric coefficients and equal-width
CPML on all six faces. It requires compute capability 8.0 or later and at
least 88 KiB of opt-in shared memory per block. The ordinary and existing
temporal schedules remain available for other cases.

The sweep keeps full-precision field and convolution data in a sliding
allocation. It updates bands in one direction, then reverses direction on
the next sweep. The output of a band may reuse input storage only after
all readers and their halos have passed it. The spare band also holds
one component at a time during conversion to or from a checkpoint.
This happens automatically. The planner includes the band, alignment
padding, profiles and tile descriptors in `payload_bytes`. That estimate
excludes the CUDA context and other process allocations, so it differs
from the process memory sampled by NVML.

The planner checks the entire allocation against free memory and the
existing `BEAMZ_CUDA_MEMORY_BUDGET_BYTES` limit before selecting this sweep.
The existing `BEAMZ_CUDA_MEMORY_POLICY=capacity` still selects ordinary
stepping. Neither setting is needed for sliding storage. For short runs
that return only observations, the planner subdivides long columns so
each group of planes has a tighter bound on when it can affect a sample.

On eligible thin absorbers, the outer staggered plane at the high x and
y faces stays identically zero for an unexcited, zero-initialized boundary.
The kernel can use zero directly in the last physical cell's curl and
restore the plane on export. It still advances every physical cell.
A source or observation on the boundary tiles, or an uploaded checkpoint,
selects the complete staggered support.

Use `results.cuda_plan` to check what actually ran. `packed_temporal` marks
this implementation. `temporal_blocks` counts four-step sweeps and
`ordinary_tail_steps` counts residual steps. The other flags describe
work that can be omitted exactly.

* `mirror_y` requires zero initial fields and histories, reflection-symmetric
  material coefficients and CPML profiles, and sources of compatible parity.
  The solver reconstructs both halves on checkpoint export.
* `skip_empty` skips tiles before the earliest possible source arrival.
* `monitor_cone` permits a fixed-duration `run()` to stop updating tiles too
  far from all remaining samples. Diagnostics and `advance()` retain the
  terminal fields. Uploading an external checkpoint disables all reductions.

For full-grid stepping rates set both `BEAMZ_CUDA_MIRROR=0` and
`BEAMZ_CUDA_SPARSE=0`. To keep arrival skipping and disable only the
end-of-run optimization, set `BEAMZ_CUDA_MONITOR_CONE=0`.
`BEAMZ_CUDA_PACKED=0` disables the new sweep. The default `auto` uses
the planner and `1` bypasses the workload-size and density heuristics.
The memory and hardware checks still apply. See the
[sphere benchmark](../tests/performance/README.md#cuda-sphere) for
full-grid and automatic timing commands.

## Build from source

Use stable Rust, uv, CUDA 12.9.1 with nvcc and a compatible C++ compiler.
From the repository root, select the GPU architecture (86 for RTX 3090,
90 for H100) or omit the architecture option for all defaults.

```sh
uv sync --locked --extra cuda \
  --config-settings-package=beamz-cuda:cmake.define.BEAMZ_CUDA_ARCHITECTURES=86
uv run --no-sync beamz doctor --require-cuda
```

To use an existing CUDA and cuDNN installation instead of pip-managed libraries,
install from the checkout with `python -m pip install . ./cuda "jax[cuda12-local]"`.
Follow [JAX's local toolkit instructions](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu).
For a changed checkout, rebuild with `--reinstall-package beamz-cuda` on
the sync command. Remove manually copied `beamz/_cuda.*.so` files from older
setups first. New editable installs find the wheel in site-packages.

The `beamz-cuda` distribution version tracks the BeamZ release. The compiled
extension reports its own component and ABI versions from [abi_layout.json](abi_layout.json).

CUDA component ABI 32 includes the tensor-media FFI target and stores CPML
auxiliary fields in FP32. Rebuild and reinstall the optional component when
updating from an earlier ABI.

For a direct CMake build, set the architecture for the target GPU and configure
the toolkit, Python, and nanobind paths for your environment.

```sh
cmake -S cuda -B build/cuda -DBEAMZ_CUDA_ARCHITECTURES=86
cmake --build build/cuda -j2
cmake --install build/cuda --prefix /path/to/site-packages
```

CMake uses [compiler/physics.py](compiler/physics.py) to generate the shared Yee
operations and checks them against the sources in `src/physics`. To update the
Python and C++ ABI mirrors after changing [abi_layout.json](abi_layout.json),
run `python scripts/generate_cuda_abi.py` from the repository root.
