# Devices

Simulation devices define how fields enter, leave, and are sampled from a
simulation.

- `modes/`: native finite-difference mode solving, minimal labeled results,
  BeamZ-shaped discrete modes, and guarded Yee-grid refinement.
- `modes/plane.py`: shared finite-plane extraction and solving for source launch
  and modal analysis.
- `modes/specs.py`: immutable mode-selection and mode-data values shared by
  sources, monitors, and ports.
- `sources/specs.py`: immutable public source values.
- `sources/time.py`: sampled and analytic temporal waveforms.
- `sources/solve.py`: source-plane extraction and the 2D native-solver adapter.
- `sources/mode_launch.py`: 2D/3D launch planning, profile conversion, and power scaling.
- `sources/planar_tfsf.py`: discrete 3D total-field/scattered-field residuals.
- `sources/bloch.py`: narrowband oblique surface-current injection on physical Yee supports.
- `sources/compiler.py`: the single lowering boundary into executable source plans.
- `monitors/monitors.py`: immutable public monitor specifications.
- `monitors/compiler.py`: grid placement and packed acquisition plans. Runtime
  accumulation belongs to `simulation.observe`, not to device specifications.
- `ports.py`: named modal port metadata used by S-parameter analysis.
- `boundaries.py`: immutable periodic/Bloch, PEC, sponge `Absorber`, and PML specifications.
- `_placement.py`: shared grid-snapping rules for sources and monitors.
- `_boundary_compile.py`: grid-aware periodic/PEC/PML/absorber lowering kept separate from
  the public boundary values for the same reason as source and monitor compilation.
- `_immutable.py`: array freezing and canonicalization shared by every device spec.
- `visualization.py`: data-only visual descriptions consumed by analysis plotting.

These files separate public values, numerical planning, and runtime execution. Avoid
adding per-device facade modules; a new file should own a distinct numerical stage or
be folded into the nearest existing owner.

## 2D mode launch

TM and TE launches orient their E/H pair by signed Poynting flux for each of
`+x`, `-x`, `+y`, and `-y`. The source reference is an H cell centre; the electric
current occupies the adjacent node on the launched side. Its complex profile
includes the half-cell propagation phase and the half-timestep leapfrog phase,
lowered through the waveform's in-phase and quadrature components. TE retains
the mode solver's spatially varying impedance.

The directional regression measures both reflected power on the launched side
and unwanted outgoing power behind the source. It checks both polarizations,
sponge and CPML boundaries, and multiple resolutions/reference-plane placements.
A PEC-terminated guide is the positive control: it must return near-unit guided
power in every direction and polarization, including through the source plane.

## Closed surfaces and radiation

Create a `beamz.analysis.RadiationBox(center=..., size=..., freqs=...)` with
three-dimensional coordinates in metres and frequencies in Hz. Pass
`monitors=box.monitors` to `Simulation`. Each face records only its four
tangential DFT components. Keep the box inside the physical domain and away
from absorbing boundaries.

- `box.flux(results)` returns net outward spectral power. Negative values
  indicate net inward flow. Select faces with e.g. `faces=("-x", "+x")`.
- `box.far_field(results, directions, refractive_index=1.0, origin=None)`
  accepts Cartesian unit vectors. Enclose all radiating sources and material
  contrasts in a homogeneous, lossless, nonmagnetic exterior. This projection
  does not handle a substrate crossing the box or a periodic array.
- The phase origin defaults to the box centre. With the exp(−iωt) convention,
  the electric field at distance r is asymptotically
  `far.electric * exp(ikr) / r`. The array axes are frequency, direction and
  Cartesian component. `far.intensity` is the radiated power per solid angle.

Both operations preserve source normalization. For unnormalized SI phasors,
flux is in W and intensity in W/sr. Use `results.renormalize(None)` for raw
DFTs. Check convergence with mesh refinement and a second enclosing surface.

## Resonance frequency and Q

Use `beamz.analysis.fit_resonances` on a single real or complex field trace
from a `FieldRecorder`. Choose a point away from a mode node and a recording
interval that samples the highest frequency of interest above the Nyquist rate.
Select a window after the source and injection transients have ended.

```python
from beamz.analysis import fit_resonances

probe = results["fields"]
fit = fit_resonances(probe.field_times, probe.fields["Ez"][:, iy, ix],
                     start_time=drive_end, num_modes=1)
mode = fit.modes[0]
```

The matrix pencil estimates the requested number of poles. Nonlinear least
squares then fits all selected samples simultaneously. Each mode contributes
`amplitude * exp((-decay_rate - 2j*pi*frequency) * t)`, with t in seconds
relative to the first fitted sample. Real signals use the real part of this
sum. Complex signals must use the negative time exponent for positive
frequencies. The field decay rate γ is in inverse seconds, frequency f is in
Hz, and `q_factor` is πf/γ. The measured Q includes all loss mechanisms.

Check `fit.relative_error` and repeat with a later start time, a different
mode count and a finer mesh. The frequency and decay standard errors are local
linear estimates assuming independent noise. They exclude discretization
error and systematic bias from an incorrect mode count. The fit rejects
unresolved decay, insufficient samples and requested windows extending beyond
the recording. Set `stop_time` explicitly to detect premature termination.

## Projected LDOS and Purcell enhancement

Use `beamz.analysis.dipole_simulation(sim, position=xyz, component="Ez", signal=pulse)`
to create a copy with one point source and one colocated recorder. This replaces
all existing sources and monitors in the copy. Choose an electric or magnetic
Cartesian component. The source snaps to its nearest Yee site. Different
orientations can therefore sample slightly different positions.

Supply a real, broadband pulse with one field increment per time step.
A difference of successive Gaussian samples avoids residual DC excitation.
Run from zero initial fields through the complete decay. Use a uniform 3D
mesh, open or reflecting boundaries and a locally homogeneous, nonmagnetic,
lossless, nondispersive host at the dipole. The caller must verify these
material assumptions. Keep the site away from material interfaces and PML.

`beamz.analysis.projected_ldos(results, frequencies, background_index=n)`
returns the sampled public position, the density per Hz per cubic metre for
one orientation, and the total Purcell factor relative to the bulk host.
The normalized source work uses four times the timestep divided by the
cell volume times the real part of the field-to-increment spectral ratio.
A half-step phase correction aligns each field with its driving current.
The bulk density for one Cartesian projection is 8π n³ f²/(3 c³).
The result includes energy dissipated in surrounding material.

Pass `reference=bulk_results` to divide by the measured homogeneous response
before scaling by the analytical bulk density. Match host, orientation,
spacing and timestep. The reference can use a different pulse amplitude.
Check convergence with mesh refinement, recording duration and boundary
clearance. A complete recording alone does not guarantee that fields have
decayed. Negative density in passive media signals a numerical problem.
