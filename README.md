# SoftFlow

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](https://www.python.org)
[![macOS · Linux](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)](INSTALL.md)
[![Release](https://img.shields.io/github/v/release/ramc77/SoftFlow)](https://github.com/ramc77/SoftFlow/releases)
[![install-check](https://github.com/ramc77/SoftFlow/actions/workflows/install-check.yml/badge.svg)](https://github.com/ramc77/SoftFlow/actions/workflows/install-check.yml)
[![regression-2d](https://github.com/ramc77/SoftFlow/actions/workflows/regression-2d.yml/badge.svg)](https://github.com/ramc77/SoftFlow/actions/workflows/regression-2d.yml)
[![GitHub stars](https://img.shields.io/github/stars/ramc77/SoftFlow)](https://github.com/ramc77/SoftFlow/stargazers)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/ramc77/SoftFlow/pulls)

[**Quick start**](#quick-start) | [**Gallery**](#gallery) | [**Capabilities**](#core-capabilities) | [**What sets it apart**](#what-sets-softflow-apart) | [**Documentation**](#documentation) | [**Citation**](#citation) | [**Release notes**](#release-notes) | [**Contact**](#contact)

## Brief description

SoftFlow is an open-source lattice Boltzmann (LBM) + immersed boundary (IBM)
simulator for suspensions of soft, deformable particles in microfluidic
channels: capsules, red blood cells, platelets, droplets and drug carriers.
A C++ engine with OpenMP runs the fluid, the membranes, contacts, adhesion
bonds and scalar transport; a LAMMPS-style Python API sets up a run in about
twenty lines and runs it on a laptop.

Developed by:

**Prof. Dr. Ram Chand**\
Professor of Physics\
Head, Computational Physics Research Group\
[The Begum Nusrat Bhutto Women University](https://www.bnbwu.edu.pk/research-areas/), Sukkur, Sindh, Pakistan\
Research Group: [sites.google.com/view/ram-cplab](https://sites.google.com/view/ram-cplab)

<p align="center">
    <img src="docs/images/softflow_banner.png" width="90%" alt="SoftFlow: capsule in shear, platelet margination, adhesion and quasi-2D clogging" />
</p>

## Overview

SoftFlow targets the mechanics of soft particles in confined flow:
deformation and tank-treading, margination and segregation, adhesion and
clustering, clogging and unclogging at constrictions, and the release and
transport of a drug. Runs are 2D, or **quasi-2D**: one call switches to the
gap-averaged flow between two plates of a Hele-Shaw cell or a flat chip, with
particles as 3D bodies in the gap.

A **3D mode** runs beside 2D on the same commands, chosen once with
`domain(..., dim=3)` as in LAMMPS's `dimension`. It has the fluid
(D3Q19/D3Q27), capsules, red cells, rigid spheres and ellipsoids, contact,
adhesion, scalar transport and two-phase and free-surface flow, with optional
Kokkos (GPU) and MPI builds. It is new in v3.0.0. Every 2D and quasi-2D result
stays the same, checked in CI.

SoftFlow is an actively developed research code released under the MIT
licence. It builds on macOS (Intel and Apple Silicon) and Linux.

## Gallery

Have a simulation to share? Open a [pull request](https://github.com/ramc77/SoftFlow/pulls)!
Each title links to the script that made the animation; click an animation
for the full-quality video where there is one.

### Deformable particles

| [Capsule in shear flow](docs/images/make_media.py) | [Platelet margination](docs/images/make_media.py) | [Soft and stiff capsules past posts](docs/images/make_demo.py) |
| :---: | :---: | :---: |
| [<img src="docs/images/tank_treading.gif" alt="Capsule in shear flow: deformation, alignment and tank-treading" width="240" />](docs/videos/tank_treading.mp4) | [<img src="docs/images/margination.gif" alt="Red cells push platelets to the walls" width="260" />](docs/videos/margination.mp4) | <img src="docs/images/gallery/deformability.gif" alt="Soft and stiff capsules of equal size flowing past posts" width="260" /> |
| Deformation, alignment and membrane tank-treading | Red cells push platelets to the walls | Soft capsules squeeze past posts; stiff ones keep their shape |

### Adhesion and clogging

| [Adhesion and clustering](docs/images/make_media.py) | [Clogging at a throat](validation/v12_clog_demo.py) |
| :---: | :---: |
| [<img src="docs/images/adhesion.gif" alt="Receptor-ligand bonds form and break; clusters grow" width="300" />](docs/videos/adhesion.mp4) | [<img src="docs/media/v12_clog.gif" alt="Arches of sticky capsules at a throat" width="300" />](docs/media/v12_clog.mp4) |
| Receptor-ligand bonds form and break; clusters grow | Static friction and adhesion build arches at a throat |

### Quasi-2D (Hele-Shaw) mode

| [Pancake droplets at a throat](docs/images/make_demo.py) | [Quasi-2D clogging](validation/v12_clog_demo.py) |
| :---: | :---: |
| <img src="docs/images/gallery/quasi2d_pancakes.gif" alt="Pancake droplets with bonds pass a throat in a Hele-Shaw gap" width="300" /> | [<img src="docs/media/v20_clog_q2d.gif" alt="Quasi-2D clogging between plates" width="300" />](docs/media/v20_clog_q2d.mp4) |
| Droplets as 3D columns in a gap h = 12, with films and bonds | Gap equal to the particle size, throat 2.2 diameters wide |

### Transport and chemistry

| [Drug release from carriers](docs/images/make_demo.py) | [Six features in one video](docs/images/make_demo.py) |
| :---: | :---: |
| <img src="docs/images/gallery/drug_release.gif" alt="Carriers leach a drug that the flow carries away" width="300" /> | [<img src="docs/images/softflow_demo_v2.0.2.gif" alt="Demo video: six SoftFlow features in turn" width="300" />](docs/videos/softflow_demo.mp4) |
| Carriers leach a drug (first-order release) that the flow carries away | Posts, margination, drug release, adhesion, clogging and quasi-2D (v2.0.2) |

### Verification

| [Brinkman profiles between plates](validation/v20_quasi2d.py) | [Posts in a thin slab vs full 3D](validation/v20_thinslab/analyse.py) | [Static friction on an incline](validation/v12_static_friction.py) | [MRT wall position vs tau](validation/v12_mrt_wall.py) |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/v20_brinkman_profiles.svg" alt="Quasi-2D Brinkman profiles against theory" width="200" /> | <img src="docs/media/v20_post_permeability.svg" alt="Quasi-2D post permeability against full 3D runs" width="200" /> | <img src="docs/media/v12_static_friction_incline.svg" alt="Static friction: stick and slide against theory" width="200" /> | <img src="docs/media/v12_mrt_wall.svg" alt="MRT wall position independent of tau" width="200" /> |

The full test list, with tolerances, is in [`docs/verification.md`](docs/verification.md).

## Core capabilities

- [**Lattice Boltzmann fluid**](docs/theory/lbm.md): D2Q9 with BGK, MRT and regularised collisions; power-law and Carreau viscosity; viscosity contrast inside capsules; periodic, wall, moving-wall, velocity-inlet and pressure boundaries; Shan-Chen two-phase and wet-dry free-surface options.
- [**Immersed boundary coupling**](docs/theory/ibm.md): Peskin 4-point delta; constraint forcing for rigid bodies.
- [**Membranes**](docs/theory/membrane.md): Hookean, neo-Hookean, Skalak (red cells) and WLC laws with Helfrich bending, area and perimeter constraints; capsule, red-cell, ellipse and rigid shapes.
- [**Contact and lubrication**](docs/theory/contact.md): repulsion, damping and Cundall-Strack static friction; [sub-grid squeeze-film correction](docs/theory/lubrication.md) for dense suspensions.
- [**Adhesion**](docs/theory/adhesion.md): reversible Bell and catch-slip bonds set by receptor and ligand densities, to capsules, walls and obstacles.
- [**Clogging**](docs/clogging.md): clog monitor (throat flux, passages, arches, packing), a declog protocol, avalanche statistics and batch parameter sweeps.
- [**Quasi-2D mode**](docs/quasi2d.md): Brinkman-Hele-Shaw plate friction with one switch; particles as lubricated 3D columns with films, leakage and 3D moduli.
- [**Scalar transport**](docs/theory/adr.md): advection-diffusion, Fick leaching and Langmuir adsorption, used by the [drug-delivery](docs/drug_delivery.md) module; a coarse [tumour-growth proxy](docs/tumor_growth.md).
- [**Analysis**](docs/analysis/README.md): segregation, mixing entropy, RDF, Hoshen-Kopelman clusters, lane order, CSV time series for machine learning.
- [**3D mode (new in v3.0)**](docs/theory/3d.md): D3Q19/D3Q27 [fluid](docs/3d/stage1.md); [capsules](docs/3d/stage3.md), [red cells, contact and adhesion](docs/3d/stage4.md); [scalars, two-phase flow and rigid ellipsoids](docs/3d/stage5.md); [Kokkos](docs/3d/backends.md) and [MPI](docs/3d/mpi.md) builds.
- [**Verification and reproducibility**](docs/verification.md): analytic and published benchmarks in `ctest`; one master seed, bit-exact restarts and the same result for any thread count; a `run_manifest.json` with every run.

## What sets SoftFlow apart

| Feature | What it does | Details |
| --- | --- | --- |
| Quasi-2D particles as lubricated columns | Particles are 3D bodies in a Hele-Shaw gap: film friction, pressure load and leakage from lubrication theory, 3D shell moduli, density and bond forces. Checked against full 3D thin-slab runs (posts within 0.6-3 %, free discs within 0.2-6 % at R = H). | [`docs/quasi2d.md`](docs/quasi2d.md) |
| Adhesion that does not depend on the mesh | Bond numbers come from receptor and ligand densities, so they stay the same at 48, 96 and 192 membrane nodes; catch-slip bonds; bonds to walls and obstacles. | [`docs/theory/adhesion.md`](docs/theory/adhesion.md) |
| Clogging toolkit | Static friction that can hold an arch, a clog monitor against a particle-free baseline, a declog protocol and avalanche statistics with confidence intervals. | [`docs/clogging.md`](docs/clogging.md) |
| Exact reproducibility | One master seed; every random stream and contact history in the checkpoint; the same bits for any number of threads. | [`docs/verification.md`](docs/verification.md) |
| One script for 2D and 3D | `domain(..., dim=3)` switches every later command to 3D, as in LAMMPS; 2D-only commands say which stage brings them to 3D. | [`docs/3d/stage1.md`](docs/3d/stage1.md) |

## Quick start

### Install from source

Use Python 3.10 to 3.12 on macOS or Linux, with a C++20 compiler and CMake
3.18 or newer.

```bash
git clone https://github.com/ramc77/SoftFlow.git
cd SoftFlow
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/01_poiseuille_lbm/run.py --smoke
```

The build runs CMake through `scikit-build-core` and compiles the C++ engine
for your machine. The first build takes 3 to 6 minutes; later edits rebuild
incrementally. Step-by-step instructions for macOS (Intel and Apple Silicon)
and Ubuntu, with troubleshooting, are in [`INSTALL.md`](INSTALL.md).

### Run a simulation

Thirty red-cell-like capsules in a periodic Poiseuille channel:

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(nx=400, ny=80)
sim.boundary(x="periodic", y="wall")
sim.fluid(tau=0.8, collision="regularized")
sim.body_force(fx=3e-5)
sim.particle_type("rbc", model="skalak", G_s=0.06)
sim.region("seed", x=(20, 380), y=(10, 70))
sim.generate("rbc", count=30, region="seed", radius=3.0, seed=42)
sim.output(format="vtk", directory="output", interval=500)
sim.thermo(interval=500)
sim.run(50000)
```

The same channel between two plates needs `sim.quasi2d(gap=...)` and 3D
particle inputs ([tutorial 5](docs/tutorials/05_quasi2d.md)). A 3D duct
flow, compared with the exact solution:

```bash
python examples/3d/duct_flow.py
```

### Visualization

Open `output/*.pvd` (2D and quasi-2D) or the `.vti` files (3D) in
[ParaView](https://www.paraview.org), press **Apply**, then play. The CSV
time series in the output folder load straight into pandas.

### How it works

<p align="center">
    <img src="docs/images/architecture.png" width="80%" alt="SoftFlow architecture: Python API over a C++ engine" />
</p>

The diagram is drawn by [`docs/images/make_diagrams.py`](docs/images/make_diagrams.py).

## Documentation

Documentation lives beside the code:

- **Start here:** [tutorials](docs/tutorials/README.md), from [install](docs/tutorials/00_install.md) and [your first channel](docs/tutorials/01_first_channel.md) to [sticky, frictional particles](docs/tutorials/02_adhesion_and_friction.md), [a clogging experiment](docs/tutorials/03_clogging.md), [parameter sweeps](docs/tutorials/04_sweeps.md) and [quasi-2D mode](docs/tutorials/05_quasi2d.md), [3D flow and particles](docs/tutorials/06_3d_flow_and_particles.md) and [3D capsules](docs/tutorials/07_3d_capsules.md).
- **Reference:** [Python API](docs/api/python_api.md), [install guide](INSTALL.md), [examples](examples/README.md).
- **Theory:** [overview](docs/theory/README.md), [3D](docs/theory/3d.md), [LBM](docs/theory/lbm.md), [IBM](docs/theory/ibm.md), [membranes](docs/theory/membrane.md), [contact](docs/theory/contact.md), [lubrication](docs/theory/lubrication.md), [adhesion](docs/theory/adhesion.md), [advection-diffusion-reaction](docs/theory/adr.md), [particle insertion](docs/theory/insertion.md).
- **Modules:** [clogging](docs/clogging.md), [quasi-2D](docs/quasi2d.md), 3D ([stage 0](docs/3d/stage0.md), [1](docs/3d/stage1.md), [2](docs/3d/stage2.md), [3](docs/3d/stage3.md), [4](docs/3d/stage4.md), [5](docs/3d/stage5.md), [backends](docs/3d/backends.md), [MPI](docs/3d/mpi.md)), [drug delivery](docs/drug_delivery.md), [tumour-growth proxy](docs/tumor_growth.md), [analysis](docs/analysis/README.md).
- **Quality:** [verification and reproducibility](docs/verification.md), [known limitations](docs/known_limitations.md), [changelog](CHANGELOG.md), [release history](docs/release_history.md).

### Examples

| # | Topic | Run | Output |
| --- | --- | --- | --- |
| 1 | Poiseuille channel | `python examples/01_poiseuille_lbm/run.py` | Parabolic profile (< 1 % L2 vs analytic) |
| 2 | Bidisperse segregation | `python examples/02_bidisperse_segregation/run.py` | Margination, lane order, RDF |
| 3 | Segregation and jamming diagnostics | `python examples/03_segregation_diagnostics/run.py` | Hoshen-Kopelman clusters, Z-matrix |
| 4 | Drug delivery (5 release modes) | `python examples/04_drug_delivery/run.py --mode first_order` | Delivery efficiency, dose maps |
| 5 | Tumour-growth proxy in flow | `python examples/05_tumor_growth/run.py` | Division events, embolization |
| 6 | Clogging at a throat | `python validation/v12_clog_demo.py` | Clog events, avalanches, movie |
| 7 | Tilted quasi-2D hopper | `python docs/tutorials/scripts/t05_quasi2d_hopper.py` | Gravity-driven clogging between plates |
| 8 | 3D square duct | `python examples/3d/duct_flow.py` | Error against the series solution |

Most take a `--smoke` flag for a 5 to 30 s check before the full run.

## Limitations

- **Some things stay 2D only:** quasi-2D, the ML
  surrogate, the 2D analysis tools, rigid shapes other than spheres and
  ellipsoids, and bonds on polygon or solid-mask obstacles. Plain 2D capsules
  are rings (cylinders).
- **3D accuracy.** Dense red-cell tube flow disagrees with experiment and is
  not grid converged ([validation](validation/3d/REPORT.md)).
- **GPU is 3D only and untested on hardware.** The optional Kokkos backend
  covers the 3D fluid and particle coupling; the CUDA build compiles but has
  not been run on a GPU ([backends](docs/3d/backends.md)). 2D runs use OpenMP
  on the CPU.
- **MPI is 3D only**, and does not yet cover scalars, multiphase, the free
  surface or the GPU backends ([MPI](docs/3d/mpi.md)).
- **Rheology** is Newtonian, power-law or Carreau; other non-Newtonian models
  are out of scope.
- **Chemistry** handles one species or a few, not full reaction networks.
- **Open issues** from the v2.0 review (open-end and periodic-y boundaries
  in the immersed boundary and contacts, scalar inlet values, contact forces
  that depend on the membrane resolution) are listed in
  [`docs/known_limitations.md`](docs/known_limitations.md), with how to stay
  clear of them.
- **No importer** for patient-specific geometry (DICOM/STL); the engine takes
  polygon domains.

The tumour-growth and drug-delivery modules are **coarse-grained
mechano-chemical proxies, not validated oncology or pharmacokinetic
models**, and must be described that way wherever they are reported.

## License

MIT, see [`LICENSE`](LICENSE). You are free to use, modify and redistribute
SoftFlow in research, teaching and (with the caveats above on the biomedical
modules) commercial work.

## Citation

If SoftFlow supports your research, please consider starring the repository
and citing:

```bibtex
@article{softflow_2026,
  author  = {Chand, Ram and Bukhari, Saqia},
  title   = {{SoftFlow}: a two-dimensional lattice {Boltzmann}--immersed
             boundary code for suspensions of deformable particles in
             microchannel flows},
  journal = {Computer Physics Communications},
  year    = {2026},
  note    = {Article 110544},
  doi     = {10.1016/j.cpc.2026.110544}
}
```

Please also state the SoftFlow version you used.

## Acknowledgements

SoftFlow supports graduate training in computational soft matter and
microfluidics at BNBWU. The implementation follows established practice from:

- T. Krüger *et al.*, *The Lattice Boltzmann Method* (Springer, 2017)
- C. S. Peskin, *The immersed boundary method* (Acta Numerica, 2002)
- R. Skalak *et al.*, *Strain energy function of red blood cell membranes* (Biophys. J., 1973)
- W. E. Thomas, V. Vogel, E. Sokurenko, *Biophysics of catch bonds* (Annu. Rev. Biophys., 2008)
- D. W. Holm *et al.*, *DLD sorting* (Lab Chip, 2011)

Contributions of any kind are welcome: report a bug or ask for a feature in
[GitHub Issues](https://github.com/ramc77/SoftFlow/issues), or send a pull request.

### Contributors

<a href="https://github.com/ramc77/SoftFlow/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=ramc77/SoftFlow" alt="SoftFlow contributors" />
</a>

## Contact

**Prof. Dr. Ram Chand**, Department of Natural Sciences, BNBWU, Sukkur,
Sindh, Pakistan. Email: ram.chand@bnbwu.edu.pk, ram.chand2k11@yahoo.com

GitHub issues are the best place for bug reports, feature requests and
install problems.

## Release notes

**v3.0.0**
- 3D mode, stages 0-6: a 2D regression gate in CI, the 3D fluid on the same commands as 2D, deformable
  capsules, contact, adhesion and scalars, a Kokkos GPU backend, MPI over many processes, and a
  mass-conserving free surface.
- Details in the [changelog](CHANGELOG.md).

| Version | Date | Highlights | Get it |
| --- | --- | --- | --- |
| [**v2.0.3**](https://github.com/ramc77/SoftFlow/releases/tag/v2.0.3) | Dec 31, 2026 | Viscosity contrast with non-Newtonian fluids, WLC stiffness | `git checkout v2.0.3` |
| [v2.0.2](https://github.com/ramc77/SoftFlow/releases/tag/v2.0.2) | Dec 28, 2026 | Quasi-2D contact, bond and rheology fixes | `git checkout v2.0.2` |
| [v2.0.1](https://github.com/ramc77/SoftFlow/releases/tag/v2.0.1) | Dec 25, 2026 | Open channels, scalars and the wheel fixed | `git checkout v2.0.1` |
| [v2.0](https://github.com/ramc77/SoftFlow/releases/tag/v2.0) | Dec 24, 2026 | Quasi-2D (Hele-Shaw) mode with 3D particles | `git checkout v2.0` |
| [v1.2](https://github.com/ramc77/SoftFlow/releases/tag/v1.2) | Dec 24, 2026 | Clogging of soft, sticky particles | `git checkout v1.2` |
| [v1.1](https://github.com/ramc77/SoftFlow/releases/tag/v1.1) | Dec 4, 2026 | Immersed-boundary and membrane fixes | `git checkout v1.1` |
| [v1.0](https://github.com/ramc77/SoftFlow/releases/tag/v1.0) | Dec 4, 2026 | First release | `git checkout v1.0` |

To upgrade a copy to the latest: `git fetch --tags && git checkout main && git pull && pip install -e ".[dev]"`.
The quasi-2D and 3D modes are off unless you call them, so earlier scripts
run unchanged. What each release added is told in the
[release history](docs/release_history.md).
