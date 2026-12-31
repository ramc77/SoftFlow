# SoftFlow

**A 2D Lattice-Boltzmann + Immersed-Boundary simulator for soft
particles in microfluidic channels.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](https://www.python.org)
[![macOS · Linux](https://img.shields.io/badge/platform-macOS%20%7C%20Linux-lightgrey.svg)](INSTALL.md)

## Demo

Six features in one video, simulated with SoftFlow 2.0.2: soft and stiff
capsules past posts, platelet margination, drug release from carriers,
adhesion and clustering, clogging at a throat (v1.2) and pancake droplets in
a Hele-Shaw gap (v2.0, quasi-2D).

[![Demo video: six SoftFlow features in turn](docs/images/softflow_demo_v2.0.2.gif)](docs/videos/softflow_demo.mp4)

*Click the animation for the full-quality video. Every segment is a short
run set up with the Python API in
[`docs/images/make_demo.py`](docs/images/make_demo.py). The v1.1 demo video
stays on the [v1.1 release](https://github.com/ramc77/SoftFlow/releases/tag/v1.1).*

| Deformability | Clogging (v1.2) | Quasi-2D (v2.0) |
|:---:|:---:|:---:|
| ![Soft and stiff capsules past posts](docs/images/softflow_demo_1.png) | ![Arches of sticky capsules at a throat](docs/images/softflow_demo_2.png) | ![Pancake droplets at a throat in a Hele-Shaw gap](docs/images/softflow_demo_3.png) |

## Gallery

| | | |
|:---:|:---:|:---:|
| [![Capsule in shear flow](docs/images/tank_treading.gif)](docs/videos/tank_treading.mp4) | [![Platelet margination](docs/images/margination.gif)](docs/videos/margination.mp4) | [![Adhesion and clustering](docs/images/adhesion.gif)](docs/videos/adhesion.mp4) |
| **Capsule in shear flow:** deformation, alignment and membrane tank-treading | **Margination:** red cells push platelets to the walls | **Adhesion:** receptor-ligand bonds form and break; clusters grow |

*Click an animation for the full-quality video. Every scene is a short SoftFlow run set up with the Python API in [`docs/images/make_media.py`](docs/images/make_media.py), which also serves as a set of usage examples.*

SoftFlow lets you set up a deformable-particle suspension simulation
in ~20 lines of Python and run it on a laptop. The C++ engine handles
the LBM fluid, the IBM coupling, the membrane mechanics, and an
optional advection-diffusion-reaction solver; the Python wrapper
exposes everything through a declarative LAMMPS-style API.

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

Run the script, open the resulting `output/*.pvd` files in ParaView,
and watch 30 red-blood-cell-like capsules flowing through a periodic
Poiseuille channel.

## How it works

![SoftFlow architecture](docs/images/architecture.png)

The diagram is drawn by [`docs/images/make_diagrams.py`](docs/images/make_diagrams.py).

---

## What's new


### v2.0.1: fixes for open channels, scalars and installs

v2.0.1 corrects v2.0 without new physics. **Results change for channels
with an inlet and an outlet, and for scalar transport at small
diffusivity**; periodic and closed flows without a scalar give the same
results as v2.0. Re-run studies of those two kinds.

- **Open channels:** the inlet and outlet columns are now collided and
  forced. A velocity-inlet channel had carried 43 % more flow than
  prescribed; flow rate, profile and pressure drop are now within 0.4 %.
  Pressure-driven channels (`use_pressure_bc`) are new.
- **Scalars:** concentrations stay non-negative at small diffusivity, with
  mass conserved to round-off.
- **Installs:** the wheel now contains the native module, pip builds are
  portable, and a check on Linux and macOS installs each version from
  scratch (`tests/wheel_smoke.py`).
- **Seven review fixes:** automatic checkpoints, the quasi-2D film limit,
  parameter checks, ROC AUC with ties, sweep folder names, a warning for
  conflicting contact settings, and the column-theory formulas.

Details are in the [changelog](CHANGELOG.md). The issues that are still
open are in [`docs/known_limitations.md`](docs/known_limitations.md).

### v2.0: quasi-2D (Hele-Shaw) mode with 3D particles

One call switches the simulation to the gap-averaged flow between two
plates, as in Hele-Shaw cells, flat microfluidic chips and tilted hoppers.
Particles are 3D bodies in the gap, described by 3D inputs:

```python
sim.quasi2d(gap=12)                                         # plate separation H
sim.particle_type("cell", model="skalak", G_s=0.03,         # 3D shell modulus
                  thickness=10, film=1.0, density=1.05)     # 3D thickness, films, density
```

Brinkman-Hele-Shaw friction 12 mu u / H^2 (implicit, stable for any gap),
the 6/5 gap-inertia factor, and particles as lubricated columns: film
friction, pressure load and leakage from lubrication theory, exact for
discs much larger than the gap. Shell moduli, density and bond forces are
mapped from 3D. Validated against an independent full 3D solver (posts
within 0.6-3 %, free discs within 0.2-6 % at R = H) and the dipolar
interactions of confined particles (Beatus, Tlusty & Bar-Ziv 2006).
See [`docs/quasi2d.md`](docs/quasi2d.md) and
[tutorial 5](docs/tutorials/05_quasi2d.md).

| Quasi-2D clogging (gap = d, w/d = 2.2) | Brinkman profiles vs theory |
|:---:|:---:|
| <img src="docs/media/v20_clog_q2d.gif" width="400" alt="Quasi-2D clog"> | <img src="docs/media/v20_brinkman_profiles.svg" width="400" alt="Brinkman"> |

### v1.2: clogging of soft, sticky particles

v1.2 implements the 20 fixes of the clogging code review. **Results with
adhesion, friction, MRT or contacts near walls differ from v1.1**, so state
the version you used. Full list: [`docs/clogging.md`](docs/clogging.md) and
[`CHANGELOG.md`](CHANGELOG.md).

- **Adhesion by receptor and ligand densities:** bond numbers no longer
  depend on the membrane mesh; bonds to obstacles; typed bond anchors;
  catch-slip rates for surface bonds; tension-only bonds.
- **Static friction:** Cundall-Strack tangential springs, so friction can
  hold an arch.
- **Clog monitor:** throat flux against a particle-free baseline, passages,
  arches between two named surfaces, local packing fraction, one declog
  protocol, event logs, and avalanche statistics with confidence intervals.
- **Exact reproducibility:** one master seed, every RNG and contact history
  in the checkpoint, the same result for any number of threads.
- **Numerics in the throat:** tau-independent wall position for MRT, no IBM
  force lost into solids, capsule-obstacle lubrication, Mach / Re /
  compressibility checks, NaN aborts the run with a dump.
- **Sweeps:** `pysoftflow.batch` runs parameter grids and rebuilds the
  summary from the event logs.

| Clogging at a throat (2D) | Throat flux and detected clogs |
|:---:|:---:|
| [![2D clogging](docs/media/v12_clog.gif)](docs/media/v12_clog.mp4) | ![Flux](docs/media/v12_clog_flux.svg) |
| **Bonds between capsules and to a pillar** | **Adhesion independent of the mesh** |
| ![Bonds](docs/media/v12_adhesion_snapshot.png) | ![Mesh](docs/media/v12_adhesion_mesh.svg) |
| **Static friction on an incline** | **MRT wall position vs tau** |
| ![Friction](docs/media/v12_static_friction_incline.svg) | ![MRT](docs/media/v12_mrt_wall.svg) |

### Choose a version

| Version | Get it |
|---|---|
| **v2.0.3** (viscosity contrast and WLC stiffness fixes) | `git checkout v2.0.3` |
| v2.0.2 (quasi-2D contact, bond and rheology fixes) | `git checkout v2.0.2` |
| v2.0.1 (v2.0 with the wheel fix) | `git checkout v2.0.1` |
| v2.0 (quasi-2D mode) | `git checkout v2.0` |
| **v1.2** (clogging fixes) | `git checkout v1.2` |
| v1.1 | `git checkout v1.1` |
| v1.0 (first release) | `git checkout v1.0` |

To upgrade an existing copy to the latest version (v2.0.3):

```bash
git fetch --tags && git checkout v2.0.3 && pip install -e ".[dev]"
```

To stay on an earlier release, check out its tag instead, for example
`git checkout v1.2`. The quasi-2D mode is off unless you call
`sim.quasi2d(...)`, so v1.2 scripts run unchanged on v2.0 and v2.0.1.

---

## Start here

New to SoftFlow? The [tutorials](docs/tutorials/README.md) take you from
install to a clogging sweep in short, runnable steps:

0. [Install and check](docs/tutorials/00_install.md)
1. [Your first channel](docs/tutorials/01_first_channel.md)
2. [Sticky, frictional particles](docs/tutorials/02_adhesion_and_friction.md)
3. [A clogging experiment](docs/tutorials/03_clogging.md)
4. [Parameter sweeps](docs/tutorials/04_sweeps.md)
5. [Quasi-2D (Hele-Shaw) mode](docs/tutorials/05_quasi2d.md)

---

## Why SoftFlow?

| Feature | What you get |
|---|---|
| **D2Q9 LBM** | BGK / MRT / **regularized** collision; built-in stability monitoring |
| **IBM coupling** | Peskin 4-pt delta; constraint forcing for rigid bodies (Luo 2007) |
| **Membrane mechanics** | Hookean, Neo-Hookean, **Skalak** (RBCs), **WLC** (cytoskeleton); Helfrich bending |
| **Adhesion** | Reversible **Bell** and **catch-slip** bonds with receptor/ligand densities; to capsules, walls and obstacles |
| **Contact** | Repulsion, damping and **static friction** (Cundall-Strack) |
| **Clogging** | Clog monitor, declog protocol, avalanche statistics, batch sweeps |
| **Quasi-2D** | Hele-Shaw / Brinkman plate friction with one switch |
| **Chemistry** | Advection-diffusion + Fick leaching + Langmuir adsorption |
| **Lubrication** | Sub-grid squeeze-film correction for dense suspensions |
| **Two-phase fluid** | Shan-Chen multiphase with Carnahan-Starling EOS |
| **Free surface** | Wet-dry LBM for dam-break / gravity-driven flows |
| **Diagnostics** | Segregation, mixing entropy, RDF, **Hoshen-Kopelman** clusters, lane order |
| **Reproducibility** | One master seed, bit-exact restarts, same result for any thread count; per-run `run_manifest.json` |
| **Output** | ParaView (`.pvd` / `.vti` / `.vtp`) + CSV time-series for ML |
| **Performance** | OpenMP-parallel C++ core; ~10k lattice cells × 30 capsules at ~40 steps/s on a laptop |

---

## Install

Quick path (macOS / Linux):

```bash
git clone https://github.com/ramc77/SoftFlow.git
cd SoftFlow
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/01_poiseuille_lbm/run.py --smoke
```

The build invokes CMake under the hood (`scikit-build-core`) and
compiles the C++ engine for your platform. First build takes 3–6
minutes; later edits rebuild incrementally.

**Full install instructions for macOS (Intel + Apple Silicon) and
Ubuntu are in [`INSTALL.md`](INSTALL.md), including troubleshooting.**

---

## Documentation map

| Doc | What's in it |
|---|---|
| **[`INSTALL.md`](INSTALL.md)** | Prerequisites + platform-specific install + troubleshooting |
| **[`docs/tutorials/`](docs/tutorials/README.md)** | Step-by-step lessons for new users |
| **[`docs/api/python_api.md`](docs/api/python_api.md)** | Full reference for every `sim.X()` method |
| [`docs/clogging.md`](docs/clogging.md) | v1.2 clogging features, models, tests, the 20 review items |
| [`docs/quasi2d.md`](docs/quasi2d.md) | v2.0 quasi-2D model, parameters, validation |
| [`docs/known_limitations.md`](docs/known_limitations.md) | What v2.0.1 fixed from the v2.0 review, and the limits still open |
| [`validation/`](validation/) | Scripts that make every plot and movie on this page |
| [`examples/README.md`](examples/README.md) | Five canonical runnable demos |
| [`docs/theory/`](docs/theory/) | LBM, IBM, ADR, adhesion, lubrication, membrane derivations |
| [`docs/drug_delivery.md`](docs/drug_delivery.md) | Drug-delivery module |
| [`docs/tumor_growth.md`](docs/tumor_growth.md) | Tumour-growth proxy module |
| [`docs/analysis/`](docs/analysis/) | Segregation / jamming / pattern diagnostics |

---

## Examples

Runnable scripts in [`examples/`](examples/) and [`validation/`](validation/), most with a
`--smoke` flag for a 5–30 s sanity run and a full production length:

| # | Topic | Run | Headline output |
|---|---|---|---|
| 1 | Poiseuille channel, hardened LBM | `python examples/01_poiseuille_lbm/run.py` | Parabolic profile (< 1 % L2 vs analytical) |
| 2 | Bidisperse segregation in a 400×80 channel | `python examples/02_bidisperse_segregation/run.py` | Margination, lane order, RDF |
| 3 | Segregation + jamming diagnostics | `python examples/03_segregation_diagnostics/run.py` | Hoshen-Kopelman cluster sizes, Z-matrix |
| 4 | Drug delivery (5 release modes) | `python examples/04_drug_delivery/run.py --mode first_order` | Delivery efficiency η, dose maps |
| 5 | Tumour-growth proxy in flow | `python examples/05_tumor_growth/run.py` | Division events, embolization detection |
| 6 | Clogging at a throat (v1.2) | `python validation/v12_clog_demo.py` | Clog events, avalanches, movie |
| 7 | Tilted quasi-2D hopper (v2.0) | `python docs/tutorials/scripts/t05_quasi2d_hopper.py` | Gravity-driven clogging between plates |

Open the resulting `output/<name>/{fluid,particles}.pvd` files in
ParaView and hit the play button.

---

## Verification & validation

A non-negotiable test suite (see [`tests/verification/`](tests/verification/)):

| Case | Expected result | Tolerance |
|---|---|---|
| Poiseuille flow (no particles) | Analytical parabolic profile | < 1 % L2 |
| Taylor–Green vortex decay | Exponential decay rate | < 2 % |
| Single capsule in shear | Tank-treading frequency vs Ca | < 5 % vs published |
| Rigid disk in Poiseuille | Segré–Silberberg radial focusing | < 10 % radial position |
| Pure diffusion of scalar | `σ² = 2Dt` | < 2 % |
| Advection–diffusion | `D_eff = D + Pe²·D/210` (Taylor dispersion) | < 5 % |
| Adhesion vs membrane mesh (v1.2) | Same bond number at 48, 96, 192 nodes | < 5 % |
| Static friction on an incline (v1.2) | Sticks for mu_s > tan(theta), slides as predicted below | ±0.1 lattice units |
| MRT wall position (v1.2) | Poiseuille error independent of tau | < 1e-7 |
| IBM force next to a wall (v1.2) | All spread force reaches the fluid | < 1e-12 |
| Reproducibility (v1.2) | Same hash for 1 and N threads, bit-exact restart | exact |
| Quasi-2D Darcy flow (v2.0) | u = f h^2 / (12 mu) for BGK and MRT | < 1e-10 |
| Quasi-2D Brinkman profile (v2.0) | Analytic side-wall profile | < 0.1 % for h >= 10 |
| Quasi-2D free disc (v2.0) | Full 3D thin-slab runs, R = H and 2H | 0.1-6 % |
| Quasi-2D post array (v2.0) | Full 3D thin-slab runs, R/H = 0.5-2 | 0.6-3 % |

Run with `ctest --test-dir build --output-on-failure` or
`pytest tests/ -q`. The plots above are made by `validation/*.py`
(no matplotlib needed).

---

## Reproducibility

Every `sim.run()` writes a `config/run_manifest.json` into the
output directory containing:

- Git SHA + branch + dirty flag
- Compiler ID, version, full resolved CXX flags
- OpenMP on/off and thread count
- All declared parameters (units, geometry, fluid, particles, …)
- All RNG seeds

Since v1.2 a run with the same seed and the same build gives the same
result for any number of OpenMP threads, and a checkpoint restart is
bit-exact. For identical results on another machine, build with
`-DSOFTFLOW_STRICT_FP=ON`.

---

## Limitations

- **2D and quasi-2D only.** A 3D extension is on the roadmap but not in this
  release. Plain 2D capsules are rings (cylinders).
- **No GPU.** The data layout is GPU-friendly (SoA), but the CUDA /
  HIP kernels are not implemented yet.
- **Newtonian fluid by default.** A power-law option exists but
  non-Newtonian rheology beyond that is out of scope.
- **Single-species chemistry** (or a small number); full reaction
  networks are not supported.
- **Known issues from the v2.0 review** that are still open (open-end and
  periodic-y boundaries in the immersed boundary and contacts, scalar inlet
  values, contact forces that depend on the membrane resolution) are listed
  in [`docs/known_limitations.md`](docs/known_limitations.md), with how to
  stay clear of them.
- **Patient-specific geometries** require a polygon-mask import
  step (the engine accepts polygon domains, but no DICOM/STL
  importer ships in this release).

The tumour-growth and drug-delivery modules are **coarse-grained
mechano-chemical proxies, not validated oncology / pharmacokinetic
models** — that language is required wherever they're reported.

---

## Citing

If you use SoftFlow in published work, please cite:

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

---

## Acknowledgements

Developed at the **Department of Natural Sciences, The Begum Nusrat
Bhutto Women University (BNBWU), Sukkur, Sindh, Pakistan**, in
support of graduate training in computational soft matter and
microfluidics.

The implementation follows established practice from:

- T. Krüger *et al.*, **The Lattice Boltzmann Method** (Springer, 2017)
- C. S. Peskin, **The Immersed Boundary Method** (Acta Numerica 2002)
- R. Skalak *et al.*, **Strain energy function of red blood cell
  membranes** (Biophys. J. 1973)
- W. E. Thomas, V. Vogel, E. Sokurenko, **Biophysics of catch bonds**
  (Annu. Rev. Biophys. 2008)
- D. W. Holm *et al.*, **DLD sorting** (Lab Chip 2011)

## License

MIT — see [`LICENSE`](LICENSE). You are free to use, modify, and
redistribute SoftFlow in research, teaching, and (subject to
appropriate caveats on the biomedical modules) commercial work.

---

## Contact

**Prof. Dr. Ram Chand** — Department of Natural Sciences, BNBWU, Sukkur,
Sindh, Pakistan. Emails: ram.chand@bnbwu.edu.pk, ram.chand2k11@yahoo.com

GitHub issues are the preferred channel for bug reports, feature
requests, and install problems.
