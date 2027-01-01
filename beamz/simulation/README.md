# Simulation architecture

BEAMZ keeps configuration, execution, and analysis separate:

1. `Simulation` is an immutable user-facing specification.
2. `Simulation.to_request()` resolves it into an immutable, data-only request.
3. The compiled planner turns that request into immutable JAX plans.
4. `SimulationState` owns all evolving fields, clocks, boundary buffers, and
   monitor accumulators.
5. `SimulationRun` separates continuation state from immutable `SimulationResults`.

Configuration changes use `updated_copy(...)` and always produce a new value:

```python
changed = sim.updated_copy(time=new_time, sources=new_sources)
results = changed.run()
```

The `Simulation` itself never owns fields, an engine, a current step, monitor
buffers, or an executable cache.

## Public API

The supported `beamz.simulation` surface is intentionally small:

- `Simulation`, `SimulationState`, `SimulationRun`, `SimulationResults`, `MonitorResults`
- `AutoTermination`, `RunTermination`
- `GridSpec`, `GaussianPulse`, `ModeSpec`
- `Absorber`, `PML`, `PEC`, `Periodic`, `Bloch`, `Port`

`Periodic` means zero-phase periodicity. `Bloch(axes=("x", "y"),
wavevector=(kx, ky, 0))` applies `F(r + L_i e_i) = exp(1j * k_i * L_i) F(r)`,
with physical Cartesian wavevectors in rad/m. Periodic and Bloch boundaries
execute through JAX; nonzero Bloch wavevectors require single-device execution
and complex E/H, CPML, and polarization state. CUDA periodic kernels remain
unsupported. A zero Bloch wavevector keeps the ordinary real-field path.

`PlaneWaveSource.transverse_wavevector` must match the Bloch vector. Oblique
sources currently require 3D, full-cell apertures, and a quadrature pulse with
`fwidth <= 0.1 * freq0`. Its polarization angle mixes s and p relative to the
incidence plane. The wavevector is fixed over the pulse spectrum; use separate
frequency runs for a spectrum at a fixed incidence angle. Injection sheets must
lie in a homogeneous, lossless, nondispersive background.

Complex field DFTs use the full complex sample with `exp(+i omega t)`; their
amplitude conversion uses `1 / weight_sum`, versus `2 / weight_sum` for real
fields. Field recorders preserve complex samples. Complex-field diagnostic
energy uses magnitude squared, and power uses the real conjugated Poynting
product. Nonzero Bloch mode sources/monitors are explicitly unsupported.

Numerical Yee helpers, mutable mesh builders, source/monitor lowering, update
kernels, and compiled plan types remain private implementation details rather
than forming a second public solver API.

## Choosing an execution method

| Method | Intended use | Return value | Input-state ownership |
| --- | --- | --- | --- |
| `run()` | Normal complete or convergence-bounded simulation | `SimulationResults` | State is internal and safely donated |
| `advance()` | Chunking, continuation, checkpointing, or branching | `SimulationRun(results, state)` | Preserved by default; donation is explicit |
| `step()` | Single-timestep debugging and numerical verification | `SimulationState` | Preserved by default; donation is explicit |

All three methods share immutable compilation and numerical contracts. Eligible
3D CUDA runs, continuation and single steps use a resident native session.
Public checkpoints keep the same field, CPML, acquisition and clock state across
both native and interoperability routes. JAX execution remains available
explicitly. `compile()` is optional and intended for advanced inspection or
prewarming.

Private native CUDA runs can share DFT storage across coincident monitors when
the requested fields use identical Yee interpolation, frequencies, clocks and
normalization. Each result keeps its own component selection. For wide spectra
on rectilinear grids, an ordinary run can stage several samples before updating
the accumulators in time order. The plan reports this scratch allocation in
`dft_window_bytes`. Capacity mode uses the direct update.

Long, narrow-band acquisitions can lose weak samples to FP32 rounding when
the accumulated signal is large. Native single-GPU `run()` keeps a separate
roundoff correction for each real and imaginary sum across steps and chunks.
The plan reports the allocation as `dft_compensation_bytes`. It applies when
there are fewer than eight frequency bins per monitor and at least one monitor
has 1,024 or more scheduled samples. It requires space within both the memory
budget and 1/32 of the payload. Capacity mode, sharded runs and public
`advance()` checkpoints keep the original accumulator layout. Their results
may differ from a compensated acquisition at the level of summation roundoff.

On uniform, lossless, nonmagnetic grids with at most 256 distinct permittivities,
native CUDA can round the electric and magnetic update coefficients together.
Setup checks the nearest FP32 magnetic coefficient and its two neighbors,
including the rounded inverse grid spacing in the propagation error. A change
must reduce the worst coefficient-product error without increasing it for any
material. The relative impedance error must stay within twice FP32 machine
epsilon. The choice is global across shards and adds no per-cell storage or
work to the update loop.

Pass `AutoTermination` to `run(termination=...)` when the configured time grid
should be a maximum rather than a mandatory duration. Execution reuses a fixed
chunk program, waits for all sources to become inactive, and then requires the
configured energy and frequency-monitor residuals to pass for consecutive checks.
Checks inspect raw acquisitions; source normalization and durable material metadata
are constructed once after the stopping decision, avoiding repeated full-record
Fourier transforms during long runs.
`SimulationResults.termination` contains the executed step count, stop reason,
and final diagnostics. It remains `None` for an ordinary full-grid run.

Native CUDA uses this same stopping controller for both ordinary and temporal
schedules. Fields, CPML state, clocks and cumulative DFT sums stay in the resident
session between checks. GPU reductions supply energy, maximum field and finiteness.
When the selected DFT rows fit the scratch budget, the GPU also reduces their
convergence residual before transferring a scalar. The full monitor data is
then detached after stopping. Diagnostic
materials and separable Yee integration weights are allocated only for adaptive
runs and included in the CUDA memory plan. The wall-time budget includes setup.
Early convergence retains the configured DFT normalization window; a wall-time
stop returns the actual acquired prefix. Inspect `results.cuda_plan` to verify
the selected binding, schedule, and monitor convergence location. A broadband
`ModeSource` can use `band_taper=(start, end)` to give the emitted subbands a
smooth, finite tail. Validate that the chosen end time preserves the spectrum.
For multi-profile Gaussian pulses the compiler zero-pads the waveform before
frequency partitioning and smoothly continues the interpolation weights outside
the sampled band. This suppresses periodic wraparound without changing the
stopping thresholds. The compiler still calibrates each solved frequency after
applying any requested taper.

## Ownership

- `api.py`: immutable public `Simulation` specification and request creation.
- `model.py`: request, compiled-program, lattice, plan, and runtime-state values;
  compiled coefficients, sources, and monitors are stored directly without wrapper plans.
- `compile.py`: lowers a resolved request into an executable plan.
  Deterministic memory reporting lives here because it inspects that plan.
- `kernels.py`: all canonical 2D/3D Yee, material-loss, periodic, PEC, and packed CPML
  mathematics. Periodic, PML, sponge, and PEC profile lowering lives with the boundary
  specifications in `beamz.devices._boundary_compile`.
- `sharding.py`: optional multi-device lowering, padding, placement, and cropping.
- `distributed.py`: mesh layout, directional halo exchange, and scan-local CPML
  and DFT ownership shared by JAX and streamed CUDA.
- `cuda/engine`: native packet preparation, capability checks, a frozen ordinary
  or temporal plan, and resident ownership. See the [CUDA guide](../../cuda/README.md).
- `jax_sharding.py` and `cuda/runtime/sharding.py`: local stencil arithmetic and
  native phase calls respectively; both use the same source and monitor updates.
- `observe.py`: monitor accumulation plus the numerical interpretation and
  source normalization of those acquisitions.
- `results.py`: immutable execution-owned run outputs, decoding, and retained
  material context.
- `execute.py`: JAX execution, caching, continuation, and result assembly.

Memory reporting and observation stay with the compiled plan and monitor lifecycle
instead of adding one-function orchestration modules.

Shared Yee geometry is not owned here. `beamz.lattice` defines component
offsets, shapes, coordinates, public/canonical transforms, and material-grid
sampling. Boundary specifications and metallic-mask compilation live in
`beamz.devices.boundaries`. Geometry rasterization remains in `beamz.design`.

Public source, monitor, and boundary objects are canonical immutable Device specs.
Compilation consumes them directly and produces grid-aware internal plans;
there is no public adapter or lowering registry.

## Caches

Compiled programs, discretizations, and JIT execution artifacts live outside
immutable specs and plans in bounded private caches.
`Simulation.clear_compiled_cache()` is the supported explicit clear operation.
Compiled-plan identity is derived from canonical immutable configuration tokens.
Resident native CUDA sessions are weakly owned by their immutable Simulation;
clearing compilation caches also closes those sessions and releases their buffers.

## Output policy

Library status and timing information are emitted through standard logging, never
stdout. Terminal progress is opt-in: `Simulation.run(progress=False)`,
`Simulation.advance(progress=False)`, and `Design.rasterize()` are silent, while
`progress=True` shows mesh and execution progress.
Physics-changing fallbacks raise an exception or a Python warning rather than
printing a message.

## Results and analysis

Results deep-freeze mappings and NumPy arrays. By default they retain only the
material regions required by configured analysis monitors. A full material
snapshot is opt-in with `store_full_materials=True`.

Named acquisitions are explicit and remain notebook-friendly:

```python
frames = results.monitors["line_fields"].fields["Ez"]
power = results.monitors["output"].power_history
flux = results.monitors["output"].flux
```

Frequency-domain acquisitions are normalized to source `0` by default. Select
another source with `Simulation(normalize_source=1)`, disable normalization with
`normalize_source=None`, or create another immutable view after a run:

```python
raw = results.renormalize(None)
source_1 = results.renormalize(1)
```

Execution owns raw monitor decoding and source normalization. Flux interpretation,
modal projection, S-parameters, labeled data, and plotting live in
`beamz.analysis`. Optional result and simulation convenience methods resolve those
adapters lazily, so execution does not import analysis or retain a live simulation.

For example:

```python
from beamz.analysis import s_parameters

results = sim.run()
s = s_parameters(results, source_port="o1", ports=ports)
```

Continuation preserves its input state by default, so branching and retries are safe:

```python
first = sim.advance(num_steps=100)
branch_a = sim.advance(num_steps=50, state=first.state)
branch_b = sim.advance(num_steps=50, state=first.state)
```

When the old state is no longer needed, explicitly transfer ownership to JAX to
reduce peak device memory:

```python
next_run = sim.advance(
    num_steps=50,
    state=first.state,
    donate_state=True,
)
# Do not use first.state after this call; its device buffers may have been recycled.
```

`Simulation.step()` remains available as an advanced state-only primitive for
single-timestep debugging and numerical verification; normal simulations should use
`run()`, and chunked simulations should use `advance()`.

Changing only a continuation chunk's length reuses prepared materials,
coefficients, derivative metrics, and boundaries on both single-device and
sharded paths. Source and monitor plans are rebuilt for the requested horizon.
Changes to materials, timestep, boundaries, backend, or layout invalidate that
reuse. In particular, an automatic-termination run's short final chunk need not
allocate a second material bank.

## Dependency direction

Keep dependencies flowing toward orchestration:

`Design rasterization + Device specs -> lattice lowering -> compile -> kernels/observe -> execute -> results <- analysis`

Analysis may consume specs and results. A static architecture contract prevents
the simulation API, execution, result, monitor-result, normalization, and memory
modules from importing analysis behavior. Lazy plotting and labeled-data convenience
methods resolve analysis functions only when called.

## Differentiable execution

Build `solver = simulation.differentiable()` once, then
call `solver(permittivity, conductivity=..., state=..., source_amplitudes=...)`
inside `jax.grad` or `jax.value_and_grad`. The solver selects native CUDA autodiff
when supported. On Apple Silicon, select `backend="metal"` explicitly for
first-order permittivity gradients on lossless 3D grids. Keep the sources and
clock fixed. See the [Metal inverse design example](../../docs/metal-backend-plan.md#inverse-design).
It returns a JAX-native `SimulationState` with differentiable monitor accumulators. Use
`solver.monitor_fields(state, name)` and `solver.monitor_flux(state, name)` for
frequency-domain objectives. The [optimization guide](../optimization/README.md)
covers checkpointing, native CUDA reverse mode, and parameter restrictions.

`solver.execution_plan` reports the metric kind, checkpoint interval, forward
route, and available reverse routes. On CUDA, with fixed source profiles and clock,
gradients of the electric source coefficients can use native checkpoint
replay and transpose for uniform and rectilinear metrics. When a tape of
corrected electric curls uses less storage than magnetic fields and electric
CPML memories, dense material gradients use the curl tape. Joint gradients of
all six dense electric source and decay coefficients also record the old
electric fields. Source amplitudes, clocks, and other coefficient layouts use
the per-step VJP. Set `BEAMZ_CUDA_ADJOINT_CURL_REPLAY=0` to select the
magnetic-field tape and the per-step loss gradient.

For a fixed-clock material objective whose reverse sweep exceeds GPU memory,
use the host checkpoint driver:

```python
solver = simulation.differentiable(backend="cuda")
evaluate = solver.host_checkpointed_value_and_grad(
    material_map, objective, segment_steps=256
)
value, gradient = evaluate(parameters)
```

The material map returns the permittivity argument accepted by the solver.
The objective consumes the final state. The host driver keeps group boundaries
in RAM, then replays each group to reconstruct shorter boundaries during the
backward sweep. The CUDA kernels still perform forward and reverse segments.
Use a smaller segment size to trade additional host transfers and replay for
lower peak device memory. Call the returned function from Python, outside
JAX transformations.

Spatial gradients use the existing partition plan:

```python
solver = simulation.differentiable(
    sharding=dict(axis="x", num_devices=2, backend="gpu"),
    checkpoint_interval=32,
)
eps = solver.prepare_permittivity(host_cell_permittivity)
value, gradient = jax.value_and_grad(objective)(eps)
```

Build the objective from `solver(eps)` and its DFT fields/flux. Prepare spatial
inputs **before** `grad`/`jit`; their padded cells and returned gradients remain
partitioned. Scalars stay compact and shared. Yee tuples use the plan's padded
component shapes. Returned fields retain storage padding for continuation;
`program.sharding.layout.logical_shapes` describes their physical supports.
Checkpoints retain distributed fields, owner-local CPML, and partial DFTs;
only packed CPML faces and monitor integrals are reduced at scan boundaries.

| Distributed gradient capability | Support |
| --- | --- |
| JAX forward/replay/backward | Single host, FP32, uniform 3D, x/y/z partitions |
| Materials/boundaries | Lossless scalar dielectric, unit permeability, PEC/CPML |
| Sources/observations | Fixed source profiles with dynamic amplitudes; planar vector DFT, mode/flux objectives |
| `cuda_streamed` | Native forward/replay; distributed JAX phase transpose |
| `TopologyProblem` | `backend="jax"`, `sharding=...`, `gradient_backend="autodiff"`; partitioned density/Adam state |
| Unsupported | Dispersive/tensor/Bloch/rectilinear physics, trainable conductivity, time recorders, spectral adjoint, multi-host, disabled checkpointing |

`examples/optimization/multi_gpu_gradients.py` runs one optimization step.
Distributed regression tests are in `tests/hardware/test_sharded_differentiation.py`.
Numerical parity, real-GPU capacity beyond one GPU, peak backward memory, and
timing/scaling require separate numerical and hardware validation.

## Broadband dispersive materials

`bz.PoleResidue(epsilon_inf, poles, frequency_range=(fmin, fmax))` describes
scalar causal optical media. Evaluation frequencies and validity bands are in Hz;
poles and residues are in rad/s and represent conjugate pairs under the
`exp(-i omega t)` convention. `eps_model(freqs)` returns complex relative
permittivity. `PoleResidue.drude(...)` and `.lorentz(...)` construct passive models;
`bz.fit_nk(wavelengths, n, k)` fits positive-strength Lorentz oscillators to optical
data (wavelengths in metres), returning both a material and fit diagnostics.
`to_spec()`/`from_spec()` serialize the complete optical model. The inherited
`to_dict()` is the native rasterizer's epsilon-infinity/mu/conductivity payload.

```python
metal = bz.PoleResidue.drude(
    1.0,
    plasma_frequency=1.2e16,
    damping=2e14,
    frequency_range=(4e14, 8e14),
)
```

JAX advances the auxiliary polarization with a coupled trapezoidal constitutive
solve. Complex fields retain both conjugate-pole states independently, including
harmonic normal-interface constituents, instead of taking the real part of one
pole state. `SimulationState.polarization` retains that memory across `advance()` and
`step()`. Only occupied material bounding boxes carry oscillator state. The
non-dispersive update path has no polarization arrays. The compiler includes
pole data and Yee-support material fractions in its cache identity.

Both epsilon-infinity and oscillator strengths use volume-averaged support
fractions, including shared periodic seam supports. This deliberately replaces
static Farjadpour smoothing for dispersive designs. Convergence studies must
resolve metal skin depths, thin films, and the shortest internal wavelengths.
Pole stability and sampled passivity checks, epsilon-infinity >= 1, positive
update denominators, and the vacuum CFL bound are checked. Sampled passivity is
not a proof for arbitrary user-provided rational functions.

The first implementation supports single-device JAX (CPU or GPU), 2D TE/TM and
3D, uniform/rectilinear update metrics, and periodic/Bloch/PEC/absorbing boundaries.
Native CUDA kernels, multi-device sharding, coupled full-tensor media, and
dispersive mode sources/monitors are explicitly rejected. The uniform
`PlaneWaveSource` supports isotropic and rectilinear grids at normal
and narrowband oblique incidence; rectilinear injection must span the transverse domain and lie in a
lossless nondispersive background. Automatic energy termination is rejected for dispersive media because
its diagnostic does not include stored material energy; use a fixed runtime and
compare continued spectral acquisitions.

The CMOS notebook uses one broadband device run for 200 frequencies, plus one
empty-cell broadband reference for incident-power calibration. Its material data,
filter-fit diagnostics, GPU runner, and analytical film checks are checked in.

### Long-run monitor time

Monitor timestamps are derived from the simulation's time origin and integer
step count. They must not be advanced by repeated float32 additions: small clock
errors accumulate into large optical DFT phase errors in long simulations. The
same rule applies across `advance()` calls and automatic-termination chunks.
The source and monitor clocks therefore share the same absolute time grid.
An explicitly supplied continuation state whose time differs from that grid
retains its supplied time as the invocation origin. Grid-aligned continuation
states use the absolute step to avoid rounding the origin again at every chunk.
