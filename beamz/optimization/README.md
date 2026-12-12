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
spectral Maxwell adjoint continues to use the JAX execution backend.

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
    gradient_backend="adjoint",  # or "autodiff"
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

With the default `material_mapping="cell"`, bounds align to the uniform FDTD
grid. The density pixel size may differ from the simulation resolution.
The map interpolates transformed density at FDTD cell centers, including
interfaces of fixed pixels. The gradient uses the interpolation transpose.

For a planar region on a fixed 3D grid, choose `material_mapping="subpixel"`
and `gradient_backend="autodiff"` in `InverseDesign`. This supports unsharded
JAX and native CUDA with lossless, scalar, nonmagnetic dielectrics. The seed
simulation fixes the uniform or automatically graded grid, the time samples
and the port modes. Changing the mapping or grid invalidates an optimizer
checkpoint.

Each transformed pixel represents a constant permittivity extruded through
the exact layer thickness. The map weights it by physical overlap with each
cell and each Ex, Ey and Ez control volume. Affected supports use arithmetic
volume averaging, including the fixed geometry outside the editable part of
a partially covered support. Untouched supports retain their compiled values.
The sparse overlap tables are built once. JAX differentiates the same map
used by `to_simulation`. Use `export_design(..., mode="pixel_exact")` and
volume smoothing for an independent binary layout check.

For an explicit rectilinear `MaterialGrid`, supply direct electric Yee arrays
and a low-index fill throughout all affected supports. Geometry export requires
the original `Design`. Volumetric parameters and the spectral adjoint remain
available with the default cell mapping.

### Polygon shape optimization

Use `PolygonDesignRegion` instead of `TopologyDesignRegion` to move vertices
of one simple polygon. Supply `vertices` as ordered xy pairs in metres
relative to the region center. Omit the closing duplicate. Either winding
works, including concave shapes. Set `max_displacement` in metres as a
scalar, an xy pair or one xy pair per vertex. A zero pins that coordinate.
The region rejects motion bounds that could collapse edges, allow crossings
or move vertices outside the region.

Adam updates an array of shape `(vertex_count, 2)`. A parameter of 0.5
corresponds to the supplied vertex. Values 0 and 1 reach the negative and
positive displacement limits. Use `region.vertices_at(result.final_params)`
to inspect the optimized control polygon.

The solver samples signed distance at pixel centers. A cubic transition
of full width `smoothing` (default twice `pixel_size`) converts that distance
to density. Very narrow transitions can leave no pixels with useful gradients.
At equal distances the derivative follows one nearest edge. Masks use
`region.density_shape` and penalties act on physical density. The usual
filters, etch cases and material mappings apply. Export thresholds the
processed density, so the final contour can differ from the control polygon.
Check the exported layout and repeat the solve at finer resolution.

### Source and monitor placement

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

Both mappings require an unsharded grid and scalar lossless materials.
Keep the region outside the absorber and fixed mode planes. The spectral adjoint additionally requires decayed fields and full-run
rectangular DFT monitors and nonperiodic boundaries. Use autodiff for periodic
boundaries; nonzero Bloch wavevectors do not support mode sources or monitors.

`FilterProject` and `ErosionDilationPenalty` provide smoothing, projection
and soft geometric penalties. For separate width and gap limits, set
`penalties=(MinimumFeaturePenalty(min_width=200e-9, min_spacing=150e-9),)`
on the region. A zero limit disables that rule. Limits round up to design
pixels. Each solid pixel must fit inside an all-solid axis-aligned square
of the required width. Each void pixel must likewise fit inside an all-void
square of the required spacing. Squares stay inside the region and each
z layer is checked independently.

During optimization the penalty measures the mean squared density change
needed to open each phase with its square. For a binary design it equals
the weighted fraction of violating pixels. To locate failures, pass the
physical density to `rule.violations(density, region.pixel_size)` and inspect
the boolean `width` and `spacing` masks. The default threshold is 0.5.

`result.export_design(mode="pixel_exact", check_features=True)` rejects
violations of any configured minimum feature rule after thresholding,
including fixed pixels. This grid check does not certify diagonal distances,
connectivity, contour geometry or joins to external structures.

### Layout checks

Install the optional `beamz[layout]` extra to use KLayout.
`result.export_design(check_features="layout")` checks the final high-index
material against every configured `MinimumFeaturePenalty` and rejects
violations. Both contour and pixel-exact export support this option. Each
distinct xy cross-section is checked inside the design domain, including
fixed geometry, holes and joins. Later structures overwrite earlier ones.

For diagnostics, export without the guard and call
`rule.layout_violations(exported, material, grid_size=1e-9)` with the BeamZ
material to check. Each result identifies the rule, two offending edge
segments (`first` and `second`) and their `z_range`, all in metres.
Multiple edge pairs can describe one defect.

The Euclidean checks snap xy vertices to the nearest database unit and
round rule limits up to whole units. Set `layout_grid_size` on export to
match the fabrication grid (default 1 nm). Snapping only affects the check.
Use a finer grid if a polygon collapses. The checker supports vertical
polygon extrusions and boxes. Connectivity, vertical clearance and other
process rules still require separate verification.

### Etch robustness

Set `etch_robustness=EtchRobustness(over_etch=20e-9, under_etch=30e-9)` on
`InverseDesign` to evaluate the nominal design, a 20 nm loss of solid per
edge and a 30 nm gain per edge. Both magnitudes are in metres. Zero omits
that case. Each case adds a field solve using the same grid and port modes.

The optimizer maximizes the lowest score or minimizes the highest score.
A positive `temperature` in objective units replaces the worst score with
a smooth approximation using the log of the mean exponential. Equal scores
retain their value. The region penalty is applied once to the nominal design.
Changing the etch settings requires a new optimizer checkpoint.

Use `design.etch_scores(result.final_params, objective, beta=result.beta)`
to inspect individual scores before penalties. Pass the same objective
settings through `post_process_kwargs` if using scheduled weights.
`design.to_simulation` accepts a signed `etch_bias` in metres for verification.
Positive values grow the solid. Ordinary simulation and export default to
the nominal design.

This model applies square erosion or dilation to the transformed density
in each xy layer, interpolating between adjacent pixel radii along each
axis. Fixed pixels stay pinned. Only pixels inside the region contribute.
It approximates lateral bias and leaves layer thickness, external structures
and sidewall angles unchanged.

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

`ModePower` and `SoftMinModePower` combine using arithmetic, for example
`transmission - 0.2 * reflection`. `autodiff.py`, `projections.py`, and
`polygonize.py` contain the density transforms, SSP projection, and geometry export
helpers for custom loops.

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
