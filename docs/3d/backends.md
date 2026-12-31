# 3D backends: OpenMP, GPU and the Kokkos kernels

SoftFlow 3.0 stage 5. The 3D fluid step can run on a GPU through
[Kokkos](https://kokkos.org) (Trott et al., IEEE TPDS 33, 805, 2022), chosen
from Python. The classic OpenMP code stays the default and is unchanged:
without the Kokkos build option every result is the same as before.

## Choosing a backend

```python
import pysoftflow as sf
sf.available_backends()          # ['openmp', 'serial'], plus 'kokkos' and 'gpu' in Kokkos builds

sim = sf.SoftFlowSimulation().domain(128, 64, 64, dim=3)
sim.backend("gpu", fallback="openmp")   # the GPU if this build and machine have one, else OpenMP
```

| Backend | Runs on | In which builds | Results |
| --- | --- | --- | --- |
| `"openmp"` | all CPU cores (default) | every build | the reference |
| `"serial"` | one CPU core | every build | the same bits as `"openmp"` |
| `"gpu"` | one NVIDIA (CUDA) or AMD (HIP) GPU | Kokkos built for CUDA or HIP | the same as `"openmp"` to rounding |
| `"kokkos"` | the CPU cores, through the GPU's kernels | any Kokkos build | the same bits as `"openmp"` in a strict build |

`"kokkos"` exists for checks: it runs the exact code a GPU runs, so the GPU
path can be tested on a machine without a GPU (a Mac, a laptop, the CI). It
is slower than `"openmp"` on the CPU (see below).

With `fallback=`, a backend that this build or machine cannot run is
replaced by the fallback with a warning; without it SoftFlow raises
`RuntimeError` naming what is missing. A GPU build on a machine with no GPU
reports `Kokkos could not start (Cuda build): ... no CUDA-capable device`.

## What runs on the GPU

On `"gpu"` and `"kokkos"`, the 3D fluid step runs on Kokkos: collision
(BGK, TRT, regularised, MRT, with Guo forcing), streaming with walls, wall
velocities, solids and periodic axes, the velocity and pressure planes and
inlet profiles, power-law and Carreau viscosity, the viscosity field of
capsule interiors, gravity on the fluid and the immersed-boundary force
field, on D3Q19, D3Q27 and D2Q9 lattices.

Particles on `"gpu"` and `"kokkos"` (stage 6): the immersed-boundary
coupling of rigid spheres and ellipsoids, capsules and red cells runs as
Kokkos kernels next to the fluid. Each step the marker positions go to the
GPU, which builds the 4-point stencils, interpolates the velocity at the
markers and spreads the marker forces into the force field, correcting the
velocity there; only per-marker values cross between host and GPU, not
whole fields. Spreading sums each node's contributions in the order of the
CPU code (bins per node, sorted by marker and stencil position), so the
host space gives the same bits as `"openmp"` and a GPU the same to rounding.

These stay on the CPU:

- the per-particle mechanics: membrane forces of capsules and red cells,
  rigid-body motion, contact, friction, lubrication and adhesion (work per
  marker, not per fluid node), the inner-fluid momentum of rigid bodies
  (read from the few nodes inside each body) and the viscosity field of
  capsule interiors (sent up again when it changes); scalar transport;
- Shan-Chen two-phase flow and the free surface (refused on `"gpu"` and
  `"kokkos"`, or the fallback);
- the whole 2D engine and quasi-2D (refused, or the fallback), so 2D
  results stay those of v2.0.3.

Host copies of the fields are refreshed only when they are read
(`fluid_velocity()`, output, checkpoints), so a pure fluid run stays on the
GPU between outputs.

## Building

The Python wheel on PyPI is CPU-only. The Kokkos backend is built from
source with `-DSOFTFLOW_ENABLE_KOKKOS=ON`. CMake uses an installed Kokkos
(`-DKokkos_ROOT=...`) or downloads Kokkos 4.7.04 (`SOFTFLOW_KOKKOS_VERSION`).

CPU only (the `"kokkos"` backend):

```bash
pip install -C cmake.define.SOFTFLOW_ENABLE_KOKKOS=ON .
```

NVIDIA GPU, for example an A100 (Ampere, compute capability 8.0), with the
CUDA toolkit and a host compiler it supports:

```bash
pip install \
  -C cmake.define.SOFTFLOW_ENABLE_KOKKOS=ON \
  -C cmake.define.Kokkos_ENABLE_CUDA=ON \
  -C cmake.define.Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=ON \
  -C cmake.define.Kokkos_ARCH_AMPERE80=ON \
  -C cmake.define.CMAKE_CUDA_ARCHITECTURES=80 \
  -C cmake.define.CMAKE_CUDA_HOST_COMPILER=g++-12 .
```

The same options work with `cmake -D...`; that is how the CUDA build was
checked here. Only `src/nd/fluid_device.cpp` goes through `nvcc`; the rest of SoftFlow is
compiled by the host compiler as before. Other GPUs take their Kokkos
architecture flag (`Kokkos_ARCH_HOPPER90`, `Kokkos_ARCH_ADA89`, ...; see the
[Kokkos configuration guide](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html)).
AMD GPUs take `-DKokkos_ENABLE_HIP=ON` and their architecture flag; the HIP
path is written but has not been compiled here.

macOS has no CUDA and Kokkos has no Metal backend, so Macs run `"openmp"`,
and `"kokkos"` for checks.

## Checks

| Check | Result |
| --- | --- |
| Kokkos OpenMP against the classic code, strict build (`tests/v30/test_kokkos.cpp`): 14 setups over every lattice, collision and boundary, solids, inlet profiles, force and viscosity fields, power-law and Carreau, gravity, D2Q9 | 0 differing values in populations, density, velocity, shear rate and local tau after 25 to 40 steps |
| Switching from Kokkos back to the classic code mid-run | the same bits as a classic run |
| Python, `backend("kokkos")` against `"openmp"` (`tests/python/test_v30_backends.py`): duct with an inlet and a sphere; a suspension with a rigid particle, a neo-Hookean capsule, wall contact, adhesion, gravity and a scalar | the same bits for fluid, particles and concentration |
| Particles on the device (`test_v30_kokkos.cpp`): a rigid sphere, a rigid ellipsoid and a capsule with an inner fluid 3x as viscous, in a duct with a solid post and a periodic border, two-way and one-way coupling, 30 steps | 0 of 38,142 values differ (particles, fluid velocity, density, force field) |
| Python, `backend("kokkos")` against `"openmp"`: an ellipsoid, a capsule with viscosity contrast across the periodic border and a second capsule on D3Q27 | the same bits for fluid and particles |
| Restart from a checkpoint on `"kokkos"` | matches an unbroken run bit for bit |
| CUDA build (CUDA 12.0, g++ 12, Ampere 80) of the library and the C++ tests | compiles and links; not run, since there is no GPU here |
| GPU against OpenMP, FP64 | not measured yet: needs a GPU machine. `test_v30_kokkos` checks it to a relative 1e-10 when run on one |

## Speed on the CPU

`tools/bench/bench_fluid3d 96 20 1 2` (Kokkos host space) against
`... 1 0` (classic), 96³ nodes, 4 threads, strict build, million node
updates per second for whole steps:

| Lattice, collision | classic one-pass | Kokkos OpenMP |
| --- | --- | --- |
| D3Q19 BGK | 25.9 | 12.3 |
| D3Q19 TRT | 19.7 | 14.5 |
| D3Q19 MRT | 9.7 | 7.0 |
| D3Q27 TRT | 13.3 | 8.8 |

The Kokkos kernels collide and stream in two passes, one node per thread,
the layout a GPU wants; the classic code's one-pass, eight-node vectorised
kernel is faster on a CPU. So `"openmp"` stays the choice on CPUs.

With particles, 96 x 64 x 64 nodes, 40 capsules and 40 rigid spheres,
4 threads, milliseconds per step (the particle part is the total minus the
same run without particles):

| | whole step | particle part |
| --- | --- | --- |
| `"openmp"` | 54 | 37 |
| `"kokkos"`, whole fields copied each step (before stage 6) | 69 | 43 |
| `"kokkos"`, coupling as kernels (stage 6) | 51 | 24 |

On a GPU the gain should be larger, since the whole-field copies crossed the
PCIe link; that is not measured yet (no GPU here).

## Next

1. Run `test_v30_kokkos` and the bench on a GPU (a rented A100 or a
   cluster node) and record GPU against OpenMP and the speed.
2. Done in stage 6: the immersed-boundary coupling on the GPU. Still on
   the CPU: membrane forces and the other per-particle mechanics.
3. In-place (AA) streaming on the GPU, which halves the population memory.
4. MPI domain decomposition (stage 6), which combines with either backend.
