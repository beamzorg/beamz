# BeamZ optics notebooks

![Simulated steering by two ridges, focusing by a pillar array and dipole radiation](optics.png)

Start with the photonic crystal to watch a pulse turn a corner, or the thin
film to check the numerical solution against an exact result. Each notebook
runs independently. Keep the adjacent Python helpers with the notebooks.

| Experiment | What to look for |
|---|---|
| [Photonic crystal waveguide](photonic_crystal_waveguide.ipynb) | Compare a straight channel, a blocked channel and a bend. Measure pulse velocity and animate the signed field. |
| [Thin-film interference](thin_film_interference.ipynb) | Predict the reflection minima of a slab and an antireflection coating. |
| [Dispersive material fitting](dispersive_material_fitting.ipynb) | Separate fitting and mesh errors using synthetic optical constants. |
| [Mie scattering](mie_scattering_sphere.ipynb) | Integrate scattered flux on six faces and compare three grids against the sphere solution. |
| [Dipole far field](dipole_far_field.ipynb) | Reconstruct the radiation pattern from two enclosing surfaces and test the angular dependence. |
| [Metagrating beam deflector](metagrating_beam_deflector.ipynb) | Resolve all propagating diffraction orders and check energy conservation. |
| [Binary metagrating design](topology_metagrating.ipynb) | Use gradients to choose edits and verify the resulting mask on a finer grid. |
| [2D metalens](metalens_2d.ipynb) | Choose 33 ridge widths from a phase library and find the line focus. |
| [3D metalens](metalens_3d.ipynb) | Illuminate 112 pillars and compare the measured peak with the design plane. |
| [Three-color metalens](topology_achromatic_metalens.ipynb) | Optimize post heights to reduce the separation of three axial intensity peaks. |
| [RGB hologram](topology_rgb_hologram.ipynb) | Optimize a shared height map and measure leakage between three letter masks. |

## Run the optics notebooks

From the repository root, launch JupyterLab with the development dependencies.

```bash
uv run --extra dev --with jupyterlab jupyter lab examples/notebooks
```

Select the project Python kernel and run the cells in order. All eleven
examples work on CPU at their default settings. If you copy a notebook to
another folder, put its helper in the same folder and use a kernel with
BeamZ installed.

| Notebook pair | Companion file | Model |
|---|---|---|
| Beam deflector and binary metagrating | [_metagrating.py](_metagrating.py) | A periodic cell resolves the power in the −1, 0 and +1 orders. |
| 2D and 3D silicon metalenses | [_metalens.py](_metalens.py) | Angular-spectrum propagation extends the simulated exit fields into air. The optional `FULL` setting uses a finer mesh. |
| Three-color lens and RGB hologram | [_visible_optics.py](_visible_optics.py) | Scalar diffraction combines periodic cell responses. This approximation omits coupling between dissimilar neighbors. |

The other five notebooks are self-contained.

## Check the results

Use the checks alongside the figures to decide which conclusions the simulations support.

- **Recording time.** Compare the waveguide flux at 170, 260 and 360 fs. The blocked channel carries very little net power. Its sign can change, so the example reports signed flux and avoids assigning a precise rejection in dB.
- **Independent calculations.** The metagratings compare all six reflected and transmitted powers at 41 wavelengths against a Fourier solution of the layer boundary conditions. A small power imbalance alone cannot detect an incorrect split between orders.
- **Mesh sensitivity.** The visible-light examples repeat selected post simulations for 135 fs, then recompute the full library at 12.5 nm spacing. The final check keeps the designs from the 25 nm grid fixed. It cannot test the local periodic approximation itself.
- **Focus and collection.** The silicon lenses report both the peak position and the power collected by a finite detector. A broad detector can collect substantial power even when the peak misses the design plane.

To check diffraction orders, phase and padding without running FDTD, run
`uv run --extra dev python -m pytest tests/docs/test_optics_examples.py`.

Use a separate directory for executed notebooks so that source notebooks stay
free of outputs. For example, run the following from the repository root.

```bash
uv run --extra dev jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir examples/results \
  examples/notebooks/photonic_crystal_waveguide.ipynb
```

## Metasurface notebooks

These two independently implemented Beamz notebooks follow the linked Tidy3D
examples' physical setups, experiment order, and plot layouts. To see the
original Beamz FDTD plots without running the simulations, open the archived
[Huygens notebook](https://github.com/beamzorg/beamz/blob/e76fde40c229f019868c5c6c99f5ce8ebfe7c6e0/examples/notebooks/huygens_surface.ipynb)
or [absorber notebook](https://github.com/beamzorg/beamz/blob/e76fde40c229f019868c5c6c99f5ce8ebfe7c6e0/examples/notebooks/dielectric_metasurface_absorber.ipynb).
The adjacent `_metasurface_utils.py`
provides geometry plotting and monitor-acquisition helpers; retain it when
copying a notebook.

- [Huygens' dielectric surfaces](huygens_surface.ipynb): silicon disks with
  242 nm radius, 220 nm height, and 666 nm period; 1.1–1.6 µm transmission and
  phase spectra in the source's two separate backgrounds; empty/device
  calibration; and all seven lateral mesh resolutions from P/2 to P/128.
  [Tidy3D community source](https://home.flexcompute.com/tidy3d/community/notebooks/Huygens/).
- [Dielectric metasurface absorber](dielectric_metasurface_absorber.ipynb):
  Drude silicon resonators on lossy PDMS; periodic-cell R/T/A and resonant field
  maps over 0.4–0.8 THz; a 15 × 15 finite array under Gaussian illumination;
  and a comparison against a periodic cell at the same coarse mesh target.
  [Tidy3D example source](https://www.flexcompute.com/tidy3d/examples/notebooks/DielectricMetasurfaceAbsorber/).

### Run the metasurface notebooks

From the repository root, install the development environment and register its
kernel. CPU JAX works; for the finite array a GPU with a compatible JAX CUDA
installation is recommended.

```bash
uv sync --extra dev
# Optional NVIDIA GPU support, using the CUDA version supported by your machine:
uv pip install 'jax[cuda12]==0.9.0'  # Match this repository's locked JAX version.
uv run python -m ipykernel install --user --name beamz-notebooks --display-name Beamz
uv run python -m jupyter nbconvert --to notebook --execute --output-dir examples/results \
  --ExecutePreprocessor.kernel_name=beamz-notebooks \
  --ExecutePreprocessor.timeout=-1 examples/notebooks/huygens_surface.ipynb \
  examples/notebooks/dielectric_metasurface_absorber.ipynb
```

All runs explicitly select the single-device JAX backend, including on a GPU.
Executed notebooks and numerical spectra (`*.npz`) go to the ignored
`examples/results/` directory. Rerunning recomputes the simulations. Keep
outputs and execution counts out of the source notebooks.

Both archived notebooks executed on an NVIDIA RTX 3090 (24 GB) with Python 3.11.15
and JAX 0.10.2. The 93 focused solver regression tests passed separately in the
repository's CPU JAX 0.9.0 environment. Execution and validation details are in
[the archived validation record](https://github.com/beamzorg/beamz/blob/e76fde40c229f019868c5c6c99f5ce8ebfe7c6e0/examples/results/metasurface_notebooks_validation.json).

### Differences from the source notebooks

The main periodic cases use explicit graded rectilinear meshes and Beamz's native
cylinder rasterization/subpixel averaging. Their interfaces are snapped to grid edges;
the reference and device runs use identical grids. Grid locations and subpixel
algorithms differ from Tidy3D, so identical mesh targets do not imply identical
spectra. We do not apply Tidy3D's mirror-symmetry reductions.

The Huygens notebook corrects the source's extra squaring of a power-flux ratio.
It extracts phase from area-averaged complex field amplitudes and keeps source
and monitor positions fixed during mesh refinement. Its mesh study changes
only lateral spacing; vertical and runtime convergence require further checks.

The absorber retains Tidy3D's Drude coefficients with an explicit cyclic-to-angular
frequency conversion, and represents PDMS with the same constant-permittivity /
constant-conductivity model as `Medium.from_nk`. Its periodic mesh has the
source's 40-cell wavelength target. The saved 225-disk finite-array example uses
a **coarse 8-cell target**, instead of the source's 30, to fit a 24 GB GPU and
32 GB system RAM. Change
`finite_steps_per_wavelength` to 30 for a larger-machine reproduction. The
notebook prints the cell budget for both choices. The Gaussian beam source currently
requires a cubic uniform mesh, so the finite array and its coarse periodic
comparison use uniform cells. Their domain extents expand by less than one cell
to accommodate integer cell counts. The 8 µm PDMS sheet is thinner than a coarse
cell and is represented by native subpixel material fractions. Sources and power monitors
exclude transverse CPML, and the finite-array comparison includes an equally
coarse periodic run. Finite-array `1 - R - T` includes uncollected lateral
scattering and is labeled apparent absorptance.

The original notebook authors and research papers are credited in each notebook.
The notebooks reproduce the physical experiments with Beamz code rather than
including source notebook code or plots.
