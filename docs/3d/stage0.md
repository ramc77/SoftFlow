# SoftFlow 3D, stage 0: groundwork

SoftFlow 3.0 adds a 3D mode beside the 2D and quasi-2D modes. Stage 0 adds
no physics. It adds what every later stage stands on: a check that 2D and
quasi-2D results stay exactly those of v2.0.3, the dimension templates the
3D solver will use, and the Python settings for the mode and the backend.

## 2D results stay those of v2.0.3

The baseline is commit 53e2341 (v2.0.2 plus the v2.0.3 fixes).

- `tools/golden/fingerprint.py` runs 11 small cases that between them use
  every 2D feature: BGK, MRT and regularised collisions; inlet/outlet,
  periodic and moving-wall channels; a pillar; power-law viscosity with
  viscosity contrast; the Hookean, neo-Hookean, Skalak and WLC laws;
  red-cell, ellipse and rigid shapes; DEM contact, adhesion and the clog
  monitor; scalar transport; quasi-2D Darcy flow and quasi-2D columns.
  For every field it records a SHA-256 of the raw bytes and exact sums,
  norms and samples.
- `tools/golden/compare_with_ref.sh 53e2341 strict` builds the baseline and
  the working tree the same way and compares them bit for bit
  (`SOFTFLOW_STRICT_FP=ON`). With `fast` it uses the default fast-math
  build and a relative 1e-12, because fast-math lets the compiler reorder
  sums. The CI workflow `regression-2d` runs both on every pull request.
- `tests/golden/v2.0.3-baseline.json` holds the baseline fingerprints
  (strict build, GCC 13.3, Linux x86_64) for a quick local check:
  `tests/python/test_v30_groundwork.py` compares bit for bit in a matching
  strict build, to 1e-9 on the same platform with fast-math (measured
  difference 1e-10), and to 1e-6 elsewhere.

Rules for the 3D work: no 2D kernel changes inside a 3D pull request; a
wanted 2D change gets its own pull request, release note and new baseline.

Results do not depend on the thread count: the fingerprints are the same
bits with 1, 2 and 4 OpenMP threads.

## Dimension templates (`src/nd/`)

Header-only and not yet used by the 2D engine, so the 2D binaries do not
change.

| Header | What it gives |
| --- | --- |
| `vec.h` | `Vec<D>`; `Vec<2>` is the existing `Vec2d` type itself, `Vec<3>` is the new `Vec3d` with a 3D cross product |
| `lattice_descriptor.h` | `D2Q9Lattice`, `D3Q19Lattice`, `D3Q27Lattice` (velocities, weights, opposites) and a generic `feq<L>()` |
| `delta.h` | `delta<D>()`, the product of D Peskin 4-point kernels (16 nodes in 2D, 64 in 3D) |
| `grid.h` | `Grid<D>` with 64-bit node and population indices (19 N passes 2^31 above about 480^3 nodes) |
| `mode.h` | the backends and dimensions compiled into the build |

`test_nd_templates` checks the lattice moments up to fourth order, the
opposites, that `D2Q9Lattice` and its equilibrium give the same bits as the
v2.x `D2Q9` code, the kernel's partition of unity, and 64-bit indexing.

## Mode and backend from Python

```python
import pysoftflow as sf
sf.available_backends()      # ['openmp', 'serial'] in a normal build
sf.build_info()              # compiler, flags, OpenMP, fast-math

sim = sf.SoftFlowSimulation()
sim.domain(200, 50)                      # 2D, as before
sim.backend("openmp", threads=4)         # or "serial"; "gpu" is planned
sim.backend("gpu", fallback="openmp")    # warns and runs on the CPU
sim.domain(128, 64, nz=64)               # NotImplementedError until stage 1
```

`Simulation(nx, ny, nz=..., dim=..., backend=..., fallback=..., threads=...)`
takes the same settings. The defaults are the v2.x behaviour. `"serial"`
sets one OpenMP thread for the process and gives the same bits as
`"openmp"`. MPI will be chosen by starting a run with `mpirun` (stage 6).

## Next: stage 1

D3Q19 fluid with BGK, regularised and TRT collisions, bounce-back walls,
periodic axes, body force, velocity and pressure planes, and power-law and
Carreau viscosity, validated with Poiseuille flow in a square duct and 3D
Taylor-Green decay.
