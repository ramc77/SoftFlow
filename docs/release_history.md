# SoftFlow release history

What each release added, as the README told it at release time. The full
list of changes is in the [changelog](../CHANGELOG.md), and the releases
themselves are on [GitHub](https://github.com/ramc77/SoftFlow/releases).

## v3.0.0: 3D

A 3D mode on the same Python commands: D3Q19/D3Q27 fluid, deformable capsules
and red cells, rigid spheres and ellipsoids, contact, adhesion, scalar
transport, two-phase and free-surface flow, with optional Kokkos and MPI
builds. 2D and quasi-2D results are as in v2.0.3. The GPU (CUDA) build has
not been run on a GPU, and dense red-cell tube flow disagrees with experiment
([validation](../validation/3d/REPORT.md)).

## v2.0.1: fixes for open channels, scalars and installs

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

Details are in the [changelog](../CHANGELOG.md). The issues that are still
open are in [`docs/known_limitations.md`](known_limitations.md).

## v2.0: quasi-2D (Hele-Shaw) mode with 3D particles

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
See [`docs/quasi2d.md`](quasi2d.md) and
[tutorial 5](tutorials/05_quasi2d.md).

| Quasi-2D clogging (gap = d, w/d = 2.2) | Brinkman profiles vs theory |
|:---:|:---:|
| <img src="media/v20_clog_q2d.gif" width="400" alt="Quasi-2D clog"> | <img src="media/v20_brinkman_profiles.svg" width="400" alt="Brinkman"> |

## v1.2: clogging of soft, sticky particles

v1.2 implements the 20 fixes of the clogging code review. **Results with
adhesion, friction, MRT or contacts near walls differ from v1.1**, so state
the version you used. Full list: [`docs/clogging.md`](clogging.md) and
[`CHANGELOG.md`](../CHANGELOG.md).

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
| [![2D clogging](media/v12_clog.gif)](media/v12_clog.mp4) | ![Flux](media/v12_clog_flux.svg) |
| **Bonds between capsules and to a pillar** | **Adhesion independent of the mesh** |
| ![Bonds](media/v12_adhesion_snapshot.png) | ![Mesh](media/v12_adhesion_mesh.svg) |
| **Static friction on an incline** | **MRT wall position vs tau** |
| ![Friction](media/v12_static_friction_incline.svg) | ![MRT](media/v12_mrt_wall.svg) |

## Choose a version

| Version | Get it |
|---|---|
| **v2.0.2** (quasi-2D contact, bond and rheology fixes) | `git checkout v2.0.2` |
| v2.0.1 (v2.0 with the wheel fix) | `git checkout v2.0.1` |
| v2.0 (quasi-2D mode) | `git checkout v2.0` |
| **v1.2** (clogging fixes) | `git checkout v1.2` |
| v1.1 | `git checkout v1.1` |
| v1.0 (first release) | `git checkout v1.0` |

To upgrade an existing copy to the latest version (v2.0.2):

```bash
git fetch --tags && git checkout main && git pull && pip install -e ".[dev]"
```

To stay on an earlier release, check out its tag instead, for example
`git checkout v1.2`. The quasi-2D mode is off unless you call
`sim.quasi2d(...)`, so v1.2 scripts run unchanged on v2.0 and v2.0.1.
