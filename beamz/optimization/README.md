# BeamZ optimization

Use `beamz.optimization` for topology inverse design with BeamZ simulations,
metre units, and JAX objectives. The same workflow supports full autodiff and
spectral adjoint gradients.

## End-to-end FDTD autodiff

`Simulation.differentiable()` builds a reusable, pure solver whose fields and raw
monitor accumulators can be differentiated with `jax.grad`. Construct it once
outside JAX transformations; material values are runtime inputs and do not change
the compiled-program cache key.

```python
import jax
import jax.numpy as jnp

solver = simulation.differentiable(backend="cuda", checkpoint_interval=32)


def loss(density):
    epsilon = 1.0 + 11.0 * jax.nn.sigmoid(density)
    state = solver(epsilon)
    return -jnp.sum(solver.monitor_flux(state, "output"))


value, gradient = jax.value_and_grad(loss)(density)
```

JAX density maps and pointwise projections can replace `sigmoid` in this
example; apply the existing 2D filters slice by slice for a 3D design. This path
differentiates the discrete electromagnetic updates and the
objective together; it does not need `compute_overlap_gradient` or a manually
constructed adjoint source. A complete runnable example is
[`autodiff_cuda.py`](../../examples/optimization/autodiff_cuda.py).
For a step-by-step waveguide example with gradient checks and before/after field
plots, open [`cuda_autodiff_waveguide_bend.ipynb`](../../examples/notebooks/cuda_autodiff_waveguide_bend.ipynb).

- `backend="jax"` supports the portable 2D TM/TE and 3D solvers.
- `backend="metal"` supports first-order permittivity gradients on lossless
  3D Apple Silicon simulations. Keep conductivity, sources and clock fixed.
  For `InverseDesign`, select `gradient_backend="autodiff"`. See the
  [Metal example](../../docs/metal-backend-plan.md#inverse-design).
- `backend="cuda"` uses native streamed forward and reverse-mode Yee/CPML
  kernels for the existing single-GPU, float32 3D physics. Both lossy materials
  and mixed absorbing/PEC faces are supported. The CUDA component must be
  rebuilt for ABI 28.
- `checkpoint_interval=None` balances saved field/CPML boundaries against
  replay storage on CUDA and selects approximately sqrt(T) steps on JAX.
  A positive integer sets chunk length explicitly. Zero retains
  the trajectory for small reference problems. Chunk recomputation works with
  conductive materials and CPML; no time-reversible assumption is needed.
- `solver(epsilon, conductivity=sigma, state=initial_state,
  source_amplitudes=amplitudes)` accepts differentiable material values, initial
  fields/CPML memories, and one real amplitude per original source. Omitted
  arguments preserve compiled materials and use a fresh initial state.
- Uniform-grid cell permittivity is sampled differentiably onto the Yee
  supports, including the transpose of averaging and clipped edge sampling.
  Directly rasterized or nonuniform Yee materials should be supplied as an
  `(epsilon_x, epsilon_y, epsilon_z)` tuple on the compiled Ex/Ey/Ez supports.
  Conductivity accepts cell arrays, scalars, or corresponding Yee arrays. Cell
  conductivity describes physical electric loss and uses the ordinary solver's
  absorber-combination rule. Only the artificial sponge contribution receives
  matched magnetic loss; CPML damping stays in its auxiliary state. A Yee tuple
  directly replaces total electric losses (including any sponge contribution)
  and preserves compiled magnetic losses.
- `solver.monitor_fields(state, name)` returns complex DFT fields on canonical
  axes in `(Ex, Ey, Ez, Hx, Hy, Hz)` order, normalized by the actual window weight
  with H phasors aligned to E time. `solver.monitor_flux` returns signed planar
  flux per frequency and includes the compiled integration weights. These
  helpers preserve the monitor's configured native/physical units; source
  normalization belongs in the objective.

For a trainable box on one 3D grid, bind `run = solver.bind_permittivity_region(box)`
once with three unit-stride slices in (z, y, x) order. Call `run(epsilon[box])`
to keep other cells fixed. Eligible lossless CUDA runs save local curls during
the forward pass. For long runs, set `checkpoint_group_size` on
`simulation.differentiable()` to trade extra forward work for less history.

For eligible slab-source/vector-DFT plans, checkpoint chunks use native forward
graphs. Permittivity and initial-state gradients with fixed source amplitudes and
decay coefficients use a fused native reverse step with aliased field cotangents,
material accumulation, and two CPML cotangent banks. Conductivity, source-amplitude,
and clock derivatives retain the general native phase VJP path. Both paths
differentiate every discrete timestep and the monitor objective.

For guided-wave devices, optimize mode power rather than total flux, which can
include radiation. Freeze a projector from an ordinary unnormalized run with a
3D `ModeMonitor`; it uses the same mode basis as detached result analysis:

```python
from beamz.optimization.modes import build_mode_projector

initial_result = simulation.run(backend="cuda")  # normalize_source=None
project = build_mode_projector(initial_result, "output")


def loss(epsilon):
    state = solver(epsilon)
    amplitudes = project(solver.monitor_fields(state, "output"))
    # Shape: (frequency, direction, mode). Directions 0/1 mean +axis/-axis.
    return -(jnp.abs(amplitudes[0, 1, 0]) ** 2) / fixed_reference_mode_power
```

Keep the projector's port materials, geometry, frequencies, and mesh fixed. Its
mode solve and normalization are setup operations; its linear field projection
is differentiable. Gradient agreement verifies the discrete objective, while
binary layouts, longer time windows, and finer meshes require forward checks.

The differentiable path retains fixed geometry, grid/time spacing, boundaries,
source profiles and their launch normalization, and monitor definitions. Source
mode solving and rasterization are setup operations, and source profiles are not
recomputed when a design changes. Keep design regions away from source supports
when their normalization depends on local material values. `Simulation.run()`
continues to provide ordinary decoded analysis results; use the differentiable
state and helpers within a gradient objective.

CUDA provides first-order reverse mode; forward-mode JVPs and higher derivatives
of native FFI calls are not implemented. Sharded execution and coupled full-tensor constitutive updates are outside the native autodiff
path. For JAX tensor optimization or independent magnetic losses, use
`solver.run_coefficients(state, coefficients, source_amplitudes=None)` with
dynamic `UpdateCoefficients`. Checkpointing stores full chunk-boundary states, so
large field-recorder histories still consume their configured storage.

## Recommended workflow

For exact 3D checkpointed gradients, pass `backend="cuda"` with
`gradient_backend="autodiff"` to either `TopologyProblem` or `InverseDesign`.
The same modal objectives and `AdamOptimizer` work with that selection. The
spectral Maxwell adjoint runs on JAX or supported Metal configurations.

Given an ordinary `simulation` with a fixed mode or Gaussian-beam source and monitors:

```python
import jax.numpy as jnp
import beamz.optimization as opt

region = opt.TopologyDesignRegion(
    center=(2.5e-6, 2.5e-6, 1.1e-6),
    size=(3e-6, 3e-6, 200e-9),
    pixel_size=simulation.resolution,
    eps_bounds=(1, 4),
    transformations=[opt.FilterProject(radius=150e-9, beta=5)],
)
design = opt.InverseDesign(
    simulation=simulation,
    design_region=region,
    output_monitor_names=["input", "output"],
    gradient_backend="frequency",  # or "autodiff"
)


def transmission(data):
    incoming = opt.utils.get_amps(data, "input", direction="+", mode_index=0)
    outgoing = opt.utils.get_amps(data, "output", direction="+", mode_index=0)
    return jnp.mean(jnp.abs(outgoing / incoming) ** 2)


optimizer = opt.AdamOptimizer(
    design=design,
    learning_rate=0.1,
)
result = optimizer.run(transmission, steps=10, checkpoint="results/inverse-design.npz")
result.plot_optimization()
final_data = result.simulation_data()
```

By default, parameters use `(y, x)` order and the pattern is extruded through
finite z thickness. Set `parameterization="volumetric"` for independent `(z, y, x)`
voxels. `FilterProject` and `ErosionDilationPenalty` work in both dimensions;
the volumetric conic filter uses a spherical kernel and FFT convolution.

The density grid's `pixel_size` can differ from the FDTD `resolution`. Transform
and project on the density grid, then linearly sample physical density at FDTD
cell centers. The derivative includes the exact interpolation transpose.
Region bounds must align to the FDTD grid and sizes must be integer multiples
of `pixel_size`. Fixed-density masks constrain the density grid; interpolation
can blend their interfaces on a different FDTD grid.

A simulation may use one fixed `ModeSource` or 3D `GaussianBeamSource`. Its
source spectrum normalizes the modal amplitudes; `ModePower` divides by incident
source power to give coupling efficiency. Keep density away from source and
mode-monitor planes (two cells, or a larger margin for a beam's `max_shift`).
Source and mode-monitor planes must also stay outside the absorber along their
normal axis; measuring a mode inside PML understates its coupling efficiency.
For independent polarization experiments, combine objective functions over shared
parameters with `jax.value_and_grad`; see the
[polarization-insensitive grating-coupler notebook](../../examples/notebooks/polarization_insensitive_grating_coupler.ipynb).

`InverseDesign.export_design` thresholds a volumetric density into one extruded
polygon layer per z voxel. It supports `contour` or `pixel_exact` footprints,
including fixed density masks. Large volumes can create many polygons; re-simulate
the export to assess thresholding and rasterization effects.

The design must align to an unsharded uniform grid,
use scalar lossless materials, and stay outside the absorber and fixed mode
planes. The spectral adjoint additionally requires decayed fields and full-run
rectangular DFT monitors. Periodic and Bloch problems use individually
centered narrow adjoint pulses to suppress nearby grazing orders. The adjoint
run may extend past the forward window to fit its pulse, and it can retry with
two narrower pulses while retaining the same decay tolerance. A remaining
finite decay failure switches that periodic gradient call to the stride-one
time adjoint. Diagnostics record the pulse attempts, `gradient_backend_used`,
and `frequency_attempt` when a fallback occurs. Nonzero Bloch wavevectors
support field monitors.

`FilterProject` and `ErosionDilationPenalty` provide differentiable smoothing,
projection, and soft geometric penalties. They do not guarantee minimum feature
sizes, connectivity, or a binary final design. Verify the exported geometry with
an independent simulation and resolution checks.

Use `OptimizationSchedule` with `LinearSchedule` or `StepSchedule` for projection,
penalty, and objective-weight continuation. A schedule has its own fixed horizon;
`steps` always means the target total number of updates:

```python
result = optimizer.run(transmission, steps=20, resume="results/inverse-design.npz")
result.final_params
result.history[-1].post_process_val
simulation = result.to_simulation()
```

By default, retain scalar history and the latest parameters, gradient, and optimizer
state. Set `store_full_results=True` to retain parameter/gradient snapshots.
`checkpoint_every=5` saves every five updates and at the final update; callbacks
receive `callback(result)`. Both workflows share the same result and checkpoint
format. The two checkpoint formats previously introduced on this branch are
rejected explicitly; rerun the examples to generate current checkpoints.
Numerical fingerprint 6 also rejects earlier histories: the current 3D mode solver
searches additional eigenmode candidates before applying TE/TM preference,
including for a one-mode monitor request. Earlier one-candidate requests could
select the same physical mode for both polarizations. Frequency-aligned reference
normalization corrections are also included in this fingerprint.

Schema 2 checkpoints from before the CUDA backend and source taper options can
resume with the matching JAX and untapered source configuration. Loading
validates the legacy fingerprint and the next save writes the current one.
Checkpoints created with the earlier 2D taper behavior use a different
excitation and require a fresh run.

See the [mode-converter notebook](../../examples/notebooks/topology_mode_converter.ipynb)
and [scheduled WDM notebook](../../examples/notebooks/topology_wdm_4channel.ipynb)
for complete inverse-design examples.

## Lower-level control

`TopologyProblem` binds a `TopologySpec` mask to a simulation and a composable
modal objective. Its existing API remains available:

```python
problem = opt.TopologyProblem(
    simulation,
    topology,  # TopologySpec containing the design mask and optimizer settings
    opt.ModePower("output", reference_monitor="input"),
    gradient_backend="autodiff",
)
result = problem.run(steps=20, checkpoint="results/topology.npz")
geometry = problem.export_design(result)
```

For resident multi-GPU checkpointed gradients, pass `sharding=dict(axis="x",
num_devices=2, backend="gpu")` to `TopologyProblem` with `gradient_backend="autodiff"`.
Density and optimizer moments are partitioned; result snapshots are copied to
host memory. Its public `value_and_grad` preserves NumPy gradient returns.
The [distributed support matrix](../simulation/README.md#differentiable-execution)
lists physics and observation restrictions. For the time and frequency backends,
see [distributed gradients](#distributed-gradients).

`ModePower` and `SoftMinModePower` combine using arithmetic, for example
`transmission - 0.2 * reflection`. `autodiff.py`, `projections.py`, and
`polygonize.py` contain the density transforms, SSP projection, and geometry export
helpers for custom loops.

The lower-level `TopologyProblem` accepts rectilinear 2D xy and 3D grids. Every
cell intersecting its boolean topology mask must have `TopologySpec.resolution`;
other cells may use different widths. For an exactly pitched design region, use
`MeshOverride(..., enforced=True, exact=True)` in the simulation's `GridSpec`.
The `exact` option preserves the requested cell width and rejects bounds that do
not tile an integer number of cells. When fixed structures are present on a
rectilinear mesh, pass their rasterized context as `TopologySpec.fixed_structure_mask`;
the uniform design raster cannot provide that mask on an unrelated adaptive mesh.
With 3D JAX sharding, the time and frequency adjoints use the grid's rectilinear
derivative metrics and require CPML. Sharded autodiff requires a uniform grid.

```python
import beamz as bz
import beamz.optimization as opt

mesh = bz.GridSpec.auto(
    wavelength=440e-9,
    dl_min=10e-9,
    dl_max=20e-9,
    max_scale=1.3,
    overrides=(
        bz.MeshOverride(
            center=(cx, cy, cz),
            size=(design_width, design_height, design_depth),
            dl=10e-9,
            enforced=True,
            exact=True,
        ),
    ),
)
simulation = bz.Simulation(..., resolution=10e-9, grid_spec=mesh)
problem = opt.TopologyProblem(
    simulation,
    topology,
    objective,
    gradient_backend="time",
    sharding={"axis": "x", "num_devices": 3, "backend": "gpu"},
)
```

## Export topology to GDS

Both workflows and their results accept the same geometry controls:

```python
from beamz import Material
from beamz.design import export_gds

pixels = result.export_design(mode="pixel_exact")
contours = result.export_design(mode="contour")  # default
refined = result.export_design(mode="contour", sample_spacing=10e-9)

export_gds(
    refined,
    "device.gds",
    precision=1e-9,  # metres; 1 nm database grid
    layer_map={Material(4.0): (1, 0)},  # select your core material/layer
)
```

- `pixel_exact` unions the full footprints of density cells strictly above the
  threshold. It preserves the thresholded mask, including its staircase edges.
- `contour` reconstructs boundaries by linear interpolation. Edge samples extend
  to the exact region boundary, so contour closure cannot inset connecting ports.
- `sample_spacing` sets the maximum spacing of optional bilinear sampling before
  contour extraction, in metres. It is only valid for contour mode and refines
  the representation without recovering missing physical information. It does
  not change the FDTD mesh or smooth the density with an additional filter.

All density arrays use `(y, x)` order. For `density_to_polygons` and
`density_to_shapely_geometry`, `x0, y0` are **cell-edge origins**, while density
values are at cell centers. `dx, dy` are the physical cell sizes. Cropped arrays
need their true edge origin; retain surrounding samples when external material
context matters. `region_mask` clips a full density field to an exact union of
cells, with the exterior values supplying interpolation context.

To hold a waveguide connection during optimization, pass disjoint boolean
`fixed_solid` and `fixed_void` arrays to `TopologyDesignRegion` or `TopologySpec`.
Region arrays have `params_shape`; spec arrays have `region_mask.shape` and must
lie inside that region. Fixed cells are applied before filtering and after
projection, have zero gradients with respect to their parameters, and retain
exact footprints during geometry export. They do not guarantee connectivity
elsewhere in the design. Masks are copied and participate in checkpoint identity.

`export_gds` preserves holes and uses a private database at the requested
precision, without changing gdsfactory's global grid. `layer_map` selects only
specified materials; omitting it retains automatic material-to-layer assignment.
Explicitly select the core to exclude region-clearing and background polygons.

Run the [export showcase](../../examples/optimization/topology_gds_export.py) to
optimize a small 2D mode converter, compare the previous export with all three
current variants, and reimport and simulate the actual GDS files on two meshes:

```bash
JAX_PLATFORMS=cpu uv run --extra gds python examples/optimization/topology_gds_export.py
```

The script writes GDS masks, boundary zooms, an interpolation comparison, and
measured transmission to the ignored `results/gds-export/` directory. Revalidate
geometry changes and GDS quantization separately from mesh convergence; smoother
contours alone do not establish better performance.

## Focal field-intensity objectives

For detector routing, `beamz.optimization.objectives.FluxPower` integrates
signed DFT power through a `FluxMonitor`, including the magnetic half-step
phase correction. Use `normalize_source=None` and supply positive incident flux
from a separate reference run in the same frequency order. Assign the monitor
frequencies to the desired band and combine the detector terms with weights.

`FieldIntensity` binds a single recorded DFT component to a fixed spatial
weight vector and a positive reference intensity for every monitor frequency:

```python
from beamz.optimization import FieldIntensity, TopologyProblem

objective = FieldIntensity(
    "focus",
    spatial_weights=tuple(focal_window_weights),
    reference_intensity=tuple(empty_domain_intensity),
    component="Ez",
)
problem = TopologyProblem(
    simulation,
    topology,
    objective,
    gradient_backend="frequency",
    material_sampling="nearest",
)
value, gradient = problem.value_and_grad(density)
```

Weights follow flattened monitor point order and are normalized to sum to one.
References follow the monitor's configured frequency order. The result is a mean
intensity ratio, not power efficiency. References are fixed calibration values;
no extra source-spectrum normalization is applied. Use this objective through
`TopologyProblem`, rather than the modal `simulation_data` callback API. Terms
can be combined using scalar weights and objective arithmetic.

Two-dimensional fixed `GaussianSource` collections are supported for intensity
objectives. Their truncated injection supports, including a two-cell material
sampling margin, must stay outside the design. Modal objectives retain their
single mode/beam-source requirement. Spectral runs retain the existing pulse
decay, full-run rectangular DFT, lossless-material and boundary restrictions.

The default `material_sampling="linear"` averages design cell values onto Yee
supports while preserving fixed raster interfaces. For a homogeneous 2D
background design without fixed structures, `"nearest"` reproduces the low-level
cell material sampler. Match the sampling choice when comparing gradients.
The [2D metalens notebook](../../examples/notebooks/topology_metalens_2d.ipynb)
compares the two adjoints, checks directional derivatives against centered
differences and sweeps the sampling interval through an aliasing case.

## Finite-window validation for pulsed detectors

Use `run_until_spectra_converge` with an incident reference and a device
simulation on the same time grid. Supply the last driven step, a late-block
length, and a runtime cap. Use raw flux monitors with matching frequencies
and include the E and H components needed for the detector flux. The runner
continues both FDTD states, checks complex aperture fields and signed
incident-normalized flux, and requires consecutive passing blocks. A result
with `converged=False` reached the cap without accepting a window. Compare
the accepted spectrum to a longer direct run before using it as a reference.

For gradients, configure the simulation and incident powers for the same
finite window and keep the density and objective definition fixed. Use
`FluxPower` with one incident power per monitored frequency. The checkpointed
reference saves states at segment boundaries and replays each segment during
differentiation.

```python
from beamz.optimization.reference_gradient import checkpointed_reference_gradient

reference = checkpointed_reference_gradient(
    simulation,
    topology,
    objective,
    density,
    memory_budget_bytes=4 * 1024**3,
)
value, gradient = reference.value, reference.gradient
```

The budget checks the compiled executable estimate before execution. Measure
peak process or device memory separately. The default segment length is near
the square root of the step count. Compare exact gradients at different late
windows to assess duration sensitivity. Compare the sampled time adjoint and
the exact gradient at a single common window to isolate sampling error.

## Full-sampling time-domain adjoint reference

Use `TopologyProblem(..., gradient_backend="time")` for the explicit
2D/3D discrete time-domain adjoint. The objective and material sampling are the
same as for `"autodiff"` and `"frequency"`. At stride one it stores design-region electric-field
increments at every timestep, synthesizes the monitor cotangent at each forward
observation time, and accumulates the material derivative during one reverse
Yee/CPML sweep. JAX transposes individual linear steps and differentiates the
objective/material map; it does not differentiate either time loop.

This backend differentiates the finite-duration experiment, including
finite-window endpoint effects, so it does not require fields to decay. It
supports 2D and 3D rectilinear grids, with lossless scalar materials, a
source-free design region, and periodic or Bloch boundaries. The topology
map shares electric material supports across duplicate seam faces.
With `overlap_form="increment"` the forward pass retains unprojected electric
increments at seam-touching supports and the reverse pass transposes the seam
projection before computing the overlap. The field overlap uses projected
fields and combines the two face sensitivities through the shared material map.
Spectral objectives use full-run rectangular DFT monitors. The time adjoint
uses the monitor sampling interval from the forward run. Time-integrated
objectives use interval-one field recorders. Sharded execution is available for
3D JAX solves.
`gradient_diagnostics` reports stride 1, step counts, retained design-history
values and bytes, and one adjoint solve. It retains no adjoint history. Stride one provides the full-sampling reference for the explicit sampling
option below. Monitor/objective costs still depend on the frequency count.

### Explicit temporal sampling

```python
problem = TopologyProblem(
    simulation,
    topology,
    objective,
    gradient_backend="time",
    material_sampling="nearest",
    sampling_stride=4,
)
value, approximate_gradient = problem.value_and_grad(density)
```

Stride one retains the exact finite-horizon reference. For stride k > 1,
retain fine-step electric increments at indices 0, k, 2k, … and accumulate the
corresponding adjoint overlap with weight `min(k, T - index)`. This is left
rectangle quadrature of the discrete sensitivity sum: each sample represents a
block of fine timesteps. The last partial block has its actual length. No coarse
finite difference of E is used, no full history is formed before decimation,
and the forward/adjoint FDTD and monitor observations still run at every step.
The method follows the sampled-overlap idea in
[Park et al., section 4](https://arxiv.org/html/2607.08159#S4.SS2), using the
increment form of this solver's discrete material sensitivity.

The objective value is unchanged by the storage cadence; the gradient is
approximate for k > 1. Finite windows and weak spectral tails invalidate a
blanket accuracy guarantee from the source center frequency or bandwidth alone.
Aliasing error can be nonmonotonic with stride. Automatic calculation from an explicit bandwidth bound is now available (below);
it does not infer that bound. Validate the chosen stride against stride one for
the problem and accuracy tolerance of interest. Explicit strides must be positive
integers no larger than the step count and are only accepted for the time backend.

Diagnostics include `sampled_timesteps`, `last_sample_weight`,
`sample_interval_seconds`, `gradient_is_approximate`, and retained design-history
values/bytes. They describe forward design buffers, not peak process/device
memory. The metalens notebook compares gradient error, retained storage, and
warmed runtime for the three methods on one objective.

### Broadband metalens check

Run `python -m tests.performance.benchmark_nyquist` from the repository root
on Linux or macOS. The [benchmark](../../tests/performance/benchmark_nyquist.py)
uses the notebook's 1.45, 1.55 and 1.65 µm wavelengths, fixed illumination
reference and starting density. The monitor records every step of the 400 fs
window for all methods. Each row runs in a fresh process. Peak resident memory
includes setup and compilation. Runtime is the median of five warm evaluations,
including the gradient transfer to the host.

One Apple M1 Pro CPU run with JAX 0.10.2 gave the following results. The error
is the relative L2 distance from the stride-one gradient. The first three rows
meet a 0.1% target. Timings and peak memory vary with system load.

| Method | Retained design data | Bytes | Peak RSS (MB) | Time (ms) | Gradient error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frequency | 1,353 complex values | 10,824 | 703.4 | 753.4 | 0.00083% |
| Time, stride 1 | 1,786 frames | 3,221,944 | 682.8 | 120.1 | 0% |
| Time, stride 4 | 447 frames | 806,388 | 678.5 | 133.0 | 0.03582% |
| Time, stride 5 | 358 frames | 645,832 | 665.8 | 121.8 | 0.72304% |
| Time, auto (6) | 298 frames | 537,592 | 665.2 | 242.1 | 0.75049% |
| Time, stride 7 | 256 frames | 461,824 | 677.4 | 179.8 | 0.09254% |
| Time, stride 8 | 224 frames | 404,096 | 663.9 | 136.5 | 0.19415% |
| Time, stride 10 | 179 frames | 322,916 | 672.4 | 130.8 | 51.84070% |
| Time, stride 11 | 163 frames | 294,052 | 660.9 | 128.7 | 162.15053% |

Stride four saves 75% of the time history. The effect on whole-process memory
was small and the full-rate time run was faster. With just three frequencies
the spectral baseline retains the least data. Its terminal-to-peak field ratios
were 8.38e-7 forward and at most 1.66e-5 for the adjoint solves, below the
1e-4 decay threshold.

For the Gaussian pulse, the carrier plus four spectral standard deviations
gives a working bound of 320.74 THz. With safety factor 1.1 this selects stride
six, which misses the target. For the notebook's cosine perturbation, a
centered difference at step 0.005 gives −0.569093. The spectral, full-rate
and stride-four slopes are −0.569314, −0.569303 and −0.569026. At stride
eleven aliasing reverses the sign to +1.061593. Use stride one if a sweep
on the actual device cannot establish the required accuracy.

## Frequency-free time-integrated objectives

For broadband focusing without a target-frequency list, use an interval-one
slice or 2D point `FieldRecorder` and `TimeIntegratedIntensity`:

```python
from beamz import FieldRecorder
from beamz.optimization import TimeIntegratedIntensity, TopologyProblem

# Replace the DFT monitor with this recorder in both calibration and device runs.
recorder = FieldRecorder(
    ("Ez",),
    interval=1,
    name="focus_time",
    center=focal_center,
    size=focal_size,
)
objective = TimeIntegratedIntensity(
    "focus_time",
    spatial_weights=tuple(focal_weights),
    reference_integral=empty_domain_integral,
    component="Ez",
)
problem = TopologyProblem(
    simulation,
    topology,
    objective,
    gradient_backend="time",
    overlap_form="field",
    sampling_stride="auto",
    sampling_max_frequency=3.6e14,  # supplied bound covering forward AND adjoint
    sampling_safety_factor=1.25,
)
value, gradient = problem.value_and_grad(density)
```

With a positive reference, the objective is `dt * sum_t sum_p(w_p * |E(t,p)|²) / reference_integral`.
The default `reference_integral=None` instead returns the raw time integral.
For the supplementary S2 paper benchmark, use one point (`size=(0, 0, 0)`),
unit spatial weight, and multiply the raw objective by `0.5`; no empty-domain
calibration is needed.
With `reference_integral=None` (the default), the objective is the raw integral
without division. For the paper S2 objective use
`0.5 * TimeIntegratedIntensity("focus", (1.0,), reference_integral=None)`
with a 2D point recorder (`size=(0, 0)`).

Spatial weights are normalized to sum to one; an explicitly supplied positive reference
integral has units field squared times seconds. Calibrate it with an identical
source/time/monitor configuration and no lens, using unnormalized real field
recordings. This is an intensity-integral ratio, not electromagnetic energy or
focusing efficiency. It weights the emitted pulse spectrum implicitly and is a
different objective from an average of selected frequency-domain ratios.
Recorder sample positions can differ from DFT monitor positions; build weights
on the actual recorder geometry rather than copying a DFT weight vector.

No DFT accumulation or target-frequency list is needed for this path. The
adjoint forcing is the derivative of the recorded time signal's objective,
transposed through the same recorder interpolation as ordinary forward runs.
The scalar objective and material map are differentiated; neither FDTD loop is
differentiated. Calibration is fixed during design updates. Small monitor time
traces and their cotangents are retained in addition to sampled design fields;
`recorded_trace_bytes` reports the forward trace buffer separately. Adding DFT
monitors or mixed spectral objectives reintroduces their frequency-dependent
costs. `.spectra()` rejects time-integrated objectives rather than labeling time
samples as frequencies. Both autodiff and time support this objective;
the spectral backend rejects it. Objective arithmetic and TopologyProblem's
optimizer/checkpoint workflow are supported.

### Automatic stride and declared bandwidth

`sampling_stride="auto"` requires `sampling_max_frequency` in Hz. It
computes `max(1, floor(1/(2*f_max*safety*dt)))`, capped at the finite step count.
The safety multiplier defaults to 1.1 and must be at least one. The bound is a
user-supplied assumption covering relevant forward and adjoint responses,
including spectral tails; this API does not discover or certify it. A source
center frequency or sampled objective's largest frequency alone is insufficient.
An explicit integer stride remains an override for validation, including aliasing
experiments. Diagnostics distinguish the requested and resolved stride and
report compliance with the supplied, safety-adjusted bound. Compliance is not
a guarantee of a particular gradient-error tolerance. Stride one always remains
the reference for finite-window tests.

Spectral monitor decimation also sets the cadence of the
time-domain adjoint forcing. It can affect sampled-overlap
accuracy even when the source spectrum fits the declared
bandwidth. Validate the stride with the actual monitor
intervals. If reducing the overlap stride or recording the
DFT every time step changes the gradient substantially,
use a configuration checked against stride one.

### Field overlap and finite-window boundary terms

`overlap_form="increment"` preserves the earlier baseline. `"field"`
stores forward `E_(i+1)` and uses the adjacent fine-step dual difference:

```
-sum_i lambda_i * (E_(i+1) - E_i) / eps
 = sum_i E_(i+1) * (lambda_(i+1) - lambda_i) / eps
```

This discrete summation by parts assumes zero initial electric fields and
extends the post-step dual by `lambda_T=0`. Its final term retains the terminal
boundary contribution. During the reverse loop, keep the previous iteration's
electric dual before transposition to obtain `lambda_(i+1)`; the propagated
`A.T * lambda_(i+1)` is not that quantity. Material-map VJPs return the density
gradient after overlap accumulation. This field/dual-difference form is the
solver's discrete adaptation of the paper's field-based overlap, not an identity
between its physical adjoint field and this solver's dual arrays.

Both forms match finite-horizon autodiff at stride one, including non-decayed
runs. With stride k, each samples its own overlap with the same k-step rectangle
weights and shortened tail weight. Discrete summation by parts and downsampling
do not commute; the two sampled approximations are therefore checked separately.
The 3D local JAX CPML path exchanges logical periodic faces across shards
and applies Bloch phases at the two outer joins. The 3D path includes all three
electric components and point or plane recorders.

### Gradient API names

`gradient_backend` accepts `"autodiff"`, `"frequency"`, or `"time"`.
For the time backend, `sampling_stride=1` retains every design-field sample;
`sampling_stride="auto"` calculates a Nyquist stride from
`sampling_max_frequency` (Hz) and `sampling_safety_factor` (default 1.1).
`overlap_form="increment"` or `"field"` selects the overlap formulation.

The pre-existing backend name `"adjoint"` remains a deprecated alias for
`"frequency"`. The branch-only names `"time_adjoint"`, `adjoint_sampling_stride`,
`adjoint_max_frequency`, `adjoint_sampling_safety`, and `adjoint_overlap_form`
are removed. Historical saved result files retain their original backend labels;
the numerical results are unchanged.

### Distributed gradients

For a 3D problem, pass the same sharding configuration used by the simulation:

```python
problem = TopologyProblem(
    simulation,
    topology,
    objective,
    gradient_backend="time",
    sampling_stride="auto",
    sampling_max_frequency=max_frequency_hz,
    sharding={"axis": "z", "num_devices": 3, "backend": "gpu"},
)
```

The forward and reverse Yee/CPML updates use JAX spatial partitioning. Eligible
3D CPML time solves reuse the explicit halo stencil and packed CPML storage from
ordinary stepping. Only compact owned design values are reduce-scattered for
history/overlap sampling; full spatial fields are not gathered. Sampled
histories partition over design points, keeping all timesteps of each point on
one device; padding makes uneven support sizes divisible by the device count.
Padding contributes no gradient. The design parameters and masks follow the
spatial partition. `gradient_diagnostics` reports the device count, history
placements, and history bytes per device. These history figures exclude runtime
fields, material coefficients, compiler temporaries, and communication buffers.

The frequency backend supports sharding through the 3D local JAX CPML kernel.
Its design DFTs use the same compact owner-to-shard gather as the time history.
The [virtual CPU tests](../../tests/validation/invariants/test_time_adjoint_sharding.py)
compare three-device gradients against a single device with uneven Yee padding,
a partial final interval, periodic and Bloch seams, and a graded mesh. Run
[the GPU checks](../../tests/hardware/validate_time_adjoint_gpu.py) on the
target hardware before estimating scaling or device memory requirements.

### CPU history offloading

Use CPU RAM for the time/Nyquist adjoint's retained design fields:

```python
problem = TopologyProblem(
    simulation,
    topology,
    objective,
    gradient_backend="time",
    sampling_stride="auto",
    sampling_max_frequency=max_frequency_hz,
    history_storage="host",
    history_chunk_size=32,
    sharding={"axis": "x", "num_devices": 3, "backend": "gpu"},
)
```

`history_storage="device"` remains the default. With `"host"`, the forward solve
streams bounded chunks directly from device shards to CPU arrays. Reverse
propagation reloads one chunk at a time and carries its dual state, accumulated
material gradient and adjacent dual values across boundaries. The complete
history is never built on a GPU first. Storage is lossless FP32 RAM; no disk
files, compression or extra forward recomputation are used.

`history_chunk_size` counts **sampled frames**, not fine timesteps; its host-mode
default is 32. It changes storage/transfer scheduling, independently of
`sampling_stride`, which controls overlap quadrature and its approximation.
Host storage works with stride one and sampled/automatic strides, and with both
overlap forms. Smaller chunks use less GPU history memory but require more
synchronizations and dispatches. CPU RAM must hold the complete retained history,
and each chunk crosses the CPU/device link in both directions. This initial
implementation synchronizes transfers rather than prefetching multiple chunks.

Only design-history storage moves to CPU. Physics state, material coefficients,
monitor traces and runtime temporaries still need compute-device memory. Host
mode currently requires one process with all shards addressable, an available
CPU backend, and eager orchestration around compiled chunks. Use the normal
`problem.value_and_grad(...)`; do not wrap the whole call in `jax.jit`.

Diagnostics report `host_history_bytes`, `host_history_chunks` and
`history_bytes_per_device`. In host mode the latter describes the **logical GPU
staging chunk**, with scope `staging_chunk`, not the full GPU peak. In device mode
it describes the complete retained device history. Fingerprints do not change
with storage placement or chunk size because these do not change the objective
or sampling rule.
