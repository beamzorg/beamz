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

## Install a release

On Linux x86-64 with glibc 2.35 or newer and a compatible NVIDIA driver, use
`python -m pip install -U "beamz[cuda12]"`, then `beamz doctor --require-cuda`.
See [installation and troubleshooting](../docs/getting-started.md#nvidia-gpu).
The first release with this extra follows 0.7.0. For a development checkout
or unreleased changes, build both extensions together.

## Build from source

Use a current stable Rust toolchain, uv, the CUDA 12.9.1 development toolkit
with nvcc and a compatible C++ compiler. This matches the release builder.
In testing on an RTX 3090, a multi-architecture CUDA 12.4.1 build passed the
small installation check but failed a rectilinear Gaussian-beam simulation
with `invalid device function`. Rebuilding with CUDA 12.9.1 fixed that case.

From the repository root, build for the installed GPU. The example uses SM86
(RTX 3090). Use 90 for an H100 or omit the architecture option for all defaults.

```sh
uv sync --locked --extra cuda12 \
  --config-settings-package=beamz-cuda12:cmake.define.BEAMZ_CUDA_ARCHITECTURES=86
uv run --no-sync beamz doctor --require-cuda
```

To use an existing CUDA and cuDNN installation instead of pip-managed libraries,
install from the checkout with `python -m pip install . ./cuda "jax[cuda12-local]"`.
Follow [JAX's local toolkit instructions](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu).
For a changed checkout, rebuild with `--reinstall-package beamz-cuda12` on
the sync command. Remove manually copied `beamz/_cuda.*.so` files from older
setups first. New editable installs find the wheel in site-packages.

The `beamz-cuda12` distribution version tracks the BeamZ release. The compiled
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
