<div align="center">
  <picture style="padding-right: 0px; padding-bottom: 7px;">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/beamz_logo_black.png">
    <img alt="BeamZ logo" src="docs/assets/beamz_logo_white.png" width="130">
  </picture>

  <strong>BeamZ</strong> is a differentiable, <strong>GPU-accelerated</strong> <strong><a href="https://en.wikipedia.org/wiki/Electromagnetism">electromagnetic</a> simulation</strong> framework for photonic chip designers using the <strong><a href="https://en.wikipedia.org/wiki/Finite-difference_time-domain_method">FDTD</a> method</strong>. Its engine enables fast, large-scale simulations and offers a <strong>familiar, high-level API</strong> for fast prototyping with just a few lines of code as well as an <strong>inverse design module</strong> for gradient-based optimization.

  <h3>

  [Homepage](https://www.beamz.tech) / [Documentation](https://www.beamz.tech/docs/getting-started/) / [Example Library](https://www.beamz.tech/simulation-examples)

  </h3>

  [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/beamzorg/beamz/blob/main/LICENSE)
  [![Tests](https://github.com/beamzorg/beamz/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/beamzorg/beamz/actions/workflows/tests.yml)
  [![Coverage](https://raw.githubusercontent.com/beamzorg/beamz/main/.github/badges/coverage.svg)](https://github.com/beamzorg/beamz/actions/workflows/tests.yml)
  [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23085101.svg)](https://doi.org/10.5281/zenodo.23085101)
</div>



## Core Features
- **Python-first** with an intuitive and **familiar API**.
- **Free and open-source** FDTD simulation in **true 2D and 3D**.
- **GPU-accelerated**, achieving high **GCUPS performance**.
- **Multi-GPU** runs, handling **large-scale simulations** with _billions of cells_.
- CPU-capable for **fast prototyping**, even on your laptop.
- Dedicated CUDA backend for acceleration beyond default JAX.
- **CPML**, absorbing layers and PEC boundaries.
- **Unidirectional mode sources** (single freq. and broadband, Huygens fields + TFSF, TE/TM).
- **3D Gaussian sources**, e.g. for grating coupler simulations.
- **DFT monitors** and S-parameter extraction workflow for compact modeling.
- Integrated **FDFD mode solver** and **rasterization module**.
- Regular and **rectilinear meshing**.
- Full-tensor and diagonal Farjadpour (polarized averaging) **subpixel-smoothing**.
- Simple **GDS**, **Gmsh** and **STL** import and export.
- Streamlined, integrated **parametric design** module.
- 2D and 3D topology **inverse design** with autodiff or adjoint method.


## Examples

Try out notebooks from our growing **[example library](https://beamz.tech/simulation-examples/)**. It includes:

- [1) Mode Sources and Monitors (3D)](https://beamz.tech/examples/modal_sources_monitors)
- [2) Waveguide Crossing with Cosine Tapers (3D)](https://beamz.tech/examples/cosine_waveguide_crossing)
- [3) Grating Coupler (3D)](https://www.beamz.tech/examples/grating_coupler)
- [4) Microring Resonator (3D)](https://www.beamz.tech/examples/ring_resonator_add_drop)
- [5) 1x4 MMI Power Splitter (3D)](https://www.beamz.tech/examples/mmi1x4_power_splitter)
- [6) GDSFactory PDK 1x2 MMI (3D)](https://www.beamz.tech/examples/gdsfactory_component_sparameters)
- [7) Inverse-designed Mode Converter (2D)](examples/notebooks/topology_mode_converter.ipynb)
- [8) Broadband Inverse-designed Wavelength Demultiplexer](examples/notebooks/topology_broadband_demultiplexer.ipynb)
- [9) Inverse Design: 1-to-3 Splitter](examples/notebooks/topology_inverse_design_splitter.ipynb)
- [10) 3D Topology Waveguide Bend](examples/notebooks/topology_bend_3d.ipynb)
- [11) Scheduled Four-channel WDM](examples/notebooks/topology_wdm_4channel.ipynb)
- [12) Choosing Interface Smoothing: Volume, Diagonal or Full Tensor (3D)](examples/notebooks/interface_smoothing_choice.ipynb)

The notebooks in this checkout contain source only. Browse the
[archived notebooks with plots](https://github.com/beamzorg/beamz/tree/e76fde40c229f019868c5c6c99f5ce8ebfe7c6e0/examples/notebooks)
to inspect previous runs without executing them.

## Integration 

[Export S-parameters to Touchstone](docs/gdsfactory.md#export-s-parameters-to-touchstone).

BeamZ is used by several other OSS packages as an FDTD engine and integrates with workflows across the open-source photonics ecosystem:
+ [SiEPIC's GDS FDTD](https://github.com/SiEPIC/gds_fdtd), an EDA- and solver-agnostic 3D FDTD compact modeling framework using BeamZ as the default engine.
+ [Lumix](https://github.com/amiskandarmuda/lumix), a research codebase for optical neural networks and matrix inverse design, using BeamZ as the main solver.
+ [GDSFactory](https://github.com/gdsfactory/gdsfactory), the most popular open-source layout package for chip design for which BeamZ provides a simple workflow from PDK import to compact modeling.


## Installation

Use a fresh environment with **Python 3.11–3.14**. BeamZ 0.7.0 and earlier
lack the CUDA extra and `beamz doctor`. If your release lacks these features,
follow the [source build instructions](https://github.com/beamzorg/beamz/blob/main/cuda/README.md#build-from-source).

For CPU use or a first simulation on a laptop, run

```bash
python -m pip install beamz
beamz doctor
```

For **NVIDIA GPUs on Linux x86-64** with a compatible driver, use the CUDA 12 extra instead.

```bash
python -m pip install -U "beamz[cuda12]"
beamz doctor --require-cuda
```

This installs GPU-enabled JAX, CUDA libraries and the matching precompiled BeamZ extension.
The check runs a small 3D simulation and reports the backend it used.

See [Getting Started](https://www.beamz.tech/docs/getting-started/#install) for supported systems and
troubleshooting, [Contributing](https://github.com/beamzorg/beamz/blob/main/CONTRIBUTING.md#set-up-your-environment) for
source builds, and [RunPod](https://github.com/beamzorg/beamz/blob/main/docker/runpod/README.md) for GPU notebooks.

## Mission

BeamZ aims to become the FDTD engine of choice for **photonic simulations** in industry and research, including photonic circuits, inverse design, metamaterials, fiber optics, nanophotonics, sensors (planned), active photonic devices (planned), and RF (planned), focusing on **streamlined workflows** and bringing multi-physics GPU-acceleration for **maximum performance in large-scale simulations** to everyone. - [_Detailed roadmap coming soon_.](https://www.beamz.tech/roadmap)


## Contributing

**We appreciate all contributions.** If you are planning to contribute bug-fixes, please do so without any further discussion. If you would like to add new features, please first open an issue and discuss the feature with us. There may be ongoing work that could conflict with your changes, or we may be heading in a different direction and we don't want to waste your time working on something that might be rejected. - You can find [more information here](CONTRIBUTING.md).

The simplest way to support the project of course is by **giving this repo a star.** Thank you!


## Citation

If you use BeamZ in your research, please cite:

Quentin Wach (2026). *BeamZ: CUDA-accelerated Differentiable FDTD for Photonics*
(v0.7.0). Zenodo. https://doi.org/10.5281/zenodo.25104151

```bibtex
@software{wach_beamz,
  author = {Wach, Quentin},
  title = {{BeamZ}: {CUDA}-accelerated Differentiable {FDTD} for Photonics},
  year = {2026},
  version = {v0.7.0},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25104151},
  url = {https://doi.org/10.5281/zenodo.25104151}
}
```

Citation metadata is available in [CITATION.cff](CITATION.cff). For reproducible
research, cite the DOI of the specific release you used; the citation above is
for v0.7.0. If using an unreleased version, also report the commit hash.
To reference BeamZ across all versions, use the
[all-versions DOI](https://doi.org/10.5281/zenodo.23085101).

---

Copyright © 2026 Quentin Wach — [Apache-2.0](https://github.com/beamzorg/beamz/blob/HEAD/LICENSE)
