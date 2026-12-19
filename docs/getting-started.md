# Getting Started

**BEAMZ** is a **GPU-accelerated** [electromagnetic](https://en.wikipedia.org/wiki/Electromagnetism) simulation framework for photonic chip designers using the [FDTD (Finite-difference time-domain) method](https://en.wikipedia.org/wiki/Finite-difference_time-domain_method). It enables fast, large-scale simulations and offers a **familiar, high-level API** for quick prototyping with just a few lines of code, as well as an **inverse design module** for gradient-based optimization using the **adjoint method**.


## Install

Start with a fresh virtual environment and standard CPython 3.11–3.14.
The CUDA extra and diagnostic command are new since BeamZ 0.7.0. If pip warns
about an unknown extra, check the installed version with `python -m pip show beamz`.
Before the next release, use the [source build](https://github.com/beamzorg/beamz/blob/main/cuda/README.md#build-from-source).

### CPU

```bash
python -m pip install beamz
beamz doctor
```

A successful CPU check reports `backend=jax` and a CPU device. Missing NVIDIA
tools are expected here. The base wheels include the Rust rasterizer on Linux
x86-64 and Arm64, macOS Apple silicon and Intel, and Windows x86-64.
On Intel Macs, use Python 3.11–3.13 because jaxlib lacks a Python 3.14 wheel.

### NVIDIA GPU

Use Linux x86-64, glibc 2.35 or newer and a current NVIDIA driver. JAX requires
at least driver 525 for CUDA 12 on Linux. See the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)
for driver and library compatibility. The BeamZ wheels target SM80, SM86,
SM89 and SM90 GPUs, including A100, RTX 3090, RTX 4090 and H100. For other
GPU generations use JAX or build for your GPU from source. For Windows,
JAX describes CUDA under WSL2 as
experimental. Follow the Linux instructions inside WSL2.

```bash
python -m pip install -U "beamz[cuda]"
beamz doctor --require-cuda
```

The extra installs the matching native extension, GPU-enabled JAX and
pip-managed CUDA libraries. Allow several gigabytes for the download.
A system CUDA toolkit, nvcc and a C++ compiler
are unnecessary for a wheel install. JAX can still compile simulation-specific
operations on the first run.

The strict check runs a small 3D simulation on JAX CPU, JAX GPU and native
CUDA. It verifies the device holding each JAX field and compares the recorded
fields against the CPU result. All three must pass. The basic 2D example below
uses JAX even with CUDA installed.

To choose a JAX device for a single simulation in a GPU environment, use
`jax.default_device` and explicitly select the JAX backend.

```python
import jax

def run_on_device(simulation, platform):
    device = jax.local_devices(backend=platform)[0]
    with jax.default_device(device):
        return simulation.run(backend="jax")

# After creating the simulation below, call run_on_device(simulation, "cpu")
# or run_on_device(simulation, "gpu") on a GPU host.
```

For JAX GPU acceleration alone, install base BeamZ and follow the
[JAX GPU instructions](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu).

### Upgrade an existing environment

If you installed the former private CUDA package from source, remove it
**before upgrading**. It pins a different version of JAX. Skip this step if
you only installed base BeamZ.

```bash
python -m pip uninstall beamz-cuda-component
```

For either a CPU-to-GPU upgrade or a migration, run

```bash
python -m pip install -U "beamz[cuda]"
python -m pip check
beamz doctor --require-cuda
```

The CUDA extra selects matching versions of JAX, jaxlib, the CUDA plugin and
the native extension. If another package requires incompatible versions, use
a separate environment. Restart running notebooks after changing packages.
To return to CPU execution, select the CPU as shown above. To remove the GPU
libraries completely, use a fresh environment with the base installation.
Installing the base package again leaves previously installed extras in place.

### Troubleshooting

- **JAX sees only a CPU.** Check `nvidia-smi` and verify the active environment.
  When using pip-managed libraries, check whether `LD_LIBRARY_PATH` points
  to a conflicting toolkit. Restart the notebook kernel after installation.
- **The GPU is temporarily unavailable.** JAX can print a CUDA initialization
  error before falling back to CPU. Run `CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu beamz doctor`
  to check the CPU installation without initializing the GPU.
- **The extension is missing or its ABI differs.** Run the GPU install command
  in a clean environment outside the source checkout. Remove stale local build
  products from the import path and repeat `beamz doctor --require-cuda`.
- **No matching CUDA wheel.** Check Python, operating system, CPU architecture
  and glibc. Pip may also select an older BeamZ release and warn about the
  missing extra. Check `python -m pip show beamz beamz-cuda` and use the
  base install on other platforms. To build from source,
  see the [CUDA build guide](https://github.com/beamzorg/beamz/blob/main/cuda/README.md#build-from-source).
- **The simulation runs on JAX.** Automatic selection falls back to JAX for
  unsupported problems or unavailable CUDA. Inspect `results.cuda_plan` after
  a run. Use `simulation.run(backend="cuda")` on an eligible 3D scene to
  require native execution and get an explicit error if it cannot run.

### Development

Install [uv](https://docs.astral.sh/uv/) and a current stable Rust toolchain
(1.89 or newer) to build the rasterizer. Then run

```bash
git clone https://github.com/beamzorg/beamz
cd beamz
uv sync --locked --extra dev --extra test
uv run --no-sync beamz doctor
```

## Basic Workflow

In the core workflow, you

1. build a design,
2. add sources and monitors,
3. then run the compile simulation from these specs.

For example:

```python
import os

import numpy as np
import beamz as bz

docs_test_mode = os.environ.get("BEAMZ_DOCS_TEST") == "1"
wl = 1.55 * bz.um
dx, dt = bz.dxdt(
    wl,
    n_max=3.48,
    dims=2,
    points_per_wavelength=6 if docs_test_mode else 10,
)
num_periods = 3 if docs_test_mode else 20
time = np.arange(0, num_periods * wl / bz.LIGHT_SPEED, dt)

cladding = bz.Material(permittivity=1.44**2)
core = bz.Material(permittivity=3.48**2)

design = bz.Design(width=6 * bz.um, height=3 * bz.um, material=cladding)
design += bz.Rectangle(
    position=(1.25 * bz.um, 1.25 * bz.um),
    width=3.5 * bz.um,
    height=0.5 * bz.um,
    material=core,
)

signal = bz.ramped_cosine(
    time,
    amplitude=1.0,
    frequency=bz.LIGHT_SPEED / wl,
    ramp_duration=3 * wl / bz.LIGHT_SPEED,
    t_max=time[-1] / 2,
)
source = bz.GaussianSource(
    position=(1.5 * bz.um, 1.5 * bz.um),
    width=wl / 6,
    signal=signal,
)

monitor = bz.FieldRecorder(components=("Ez",), interval=10, name="field_frames")

simulation = bz.Simulation(
    design=design,
    sources=[source],
    monitors=[monitor],
    boundaries=[bz.PML(edges="all")],
    time=time,
    resolution=dx,
)
results = simulation.run()
ez_frames = results.monitor("field_frames").fields["Ez"]
assert ez_frames.shape[0] > 0
assert np.isfinite(ez_frames).all()
```

`run()` is the normal execution method: it covers the complete time grid and
returns detached, immutable `SimulationResults`. Compilation happens lazily, so
there is no separate compilation step for ordinary use.

The time grid can instead act as a hard upper bound while the solver checks for
convergence in reusable chunks:

```python
termination = bz.AutoTermination(
    field_decay=1e-5,
    monitor_change=None,
    source_decay=1e-6,
    chunk_steps=simulation.num_steps if docs_test_mode else 256,
    min_steps=0,
    consecutive_checks=3,
)
bounded_results = simulation.run(termination=termination)
report = bounded_results.termination
assert report.reason in {"converged", "time_limit", "nonfinite", "diverged"}
```

`field_decay` compares integrated electromagnetic energy with the peak energy
observed at chunk boundaries. Set `monitor_change` to a relative tolerance to
also require consecutive stabilization of frequency-domain monitors; use
`monitor_names=("output",)` to select specific monitors. Convergence checks do
not begin until every source is below `source_decay` and `min_steps` has elapsed.
The report records the stop reason, executed steps, final residuals, energy, and
maximum field. A full-grid run leaves `results.termination` as `None`.

Use `advance()` only when you need the runtime state for chunking, checkpointing,
or branching:

```python
chunk_steps = min(100, max(1, simulation.num_steps // 3))
first = simulation.advance(num_steps=chunk_steps)
second = simulation.advance(state=first.state, num_steps=chunk_steps)

# first.results and second.results are durable analysis values.
# first.state remains reusable because continuation preserves inputs by default.
alternative = simulation.advance(
    state=first.state,
    num_steps=min(50, simulation.num_steps - first.state.current_step),
)
assert second.state.current_step > first.state.current_step
assert alternative.state.current_step > first.state.current_step
```

For the lower-memory continuation path, `donate_state=True` explicitly transfers
the input buffers to JAX. Never access that input state after the call. `step()` is
the state-only, one-timestep primitive for debugging; it is not needed for normal
simulations.
