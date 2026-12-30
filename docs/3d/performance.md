# SoftFlow 3D: speed of the fluid

The 3D fluid now collides and streams in one pass, with the collision done
for 8 neighbouring nodes at once so the compiler can use SIMD lanes. Before,
it collided in place and then streamed in a second pass over all the
populations. The new kernel gives the same populations as the two passes, bit
for bit in a strict IEEE build (`-DSOFTFLOW_STRICT_FP=ON`, the build the CI
and the golden 2D fingerprints use), and to rounding (largest relative
difference 3e-13 after 25 steps) with the default `-ffast-math` build
(`tests/v30/test_fused.cpp`: every lattice and collision, walls with
velocities, solids, inlets and outlets, force and viscosity fields,
non-Newtonian fluids, Shan-Chen, free surface, any OpenMP thread count).
A coupled 3D run with spheres, capsules, contact, lubrication, adhesion and
a scalar gives the same bits as before the change.

## How it works

`LBFluid::collideAndStream()` calls `collideStream()`: each fluid node
collides in registers and pushes its post-collision populations straight to
the neighbours' slots. Every slot has one writer (a bounce-back from a wall
or a solid node writes back into the sender's own slot), so the threads
never write the same place and the result does not depend on their number.
Interior nodes, whose neighbours are all inside the box, skip the face tests;
a block of 8 interior nodes with no solid neighbour is stored with plain
vector stores. Per step the fluid reads and writes the populations once
instead of twice: about 0.5 kB of memory traffic per D3Q19 node for the
collision and streaming, and 0.2 kB for the macroscopic update, which stays
a separate pass because the immersed boundary corrects the velocity between
the two. `setFusedStreaming(false)` brings back the two passes for checks.

## Numbers

`tools/bench/bench_fluid3d` (`cmake --build build --target bench_fluid3d`),
a 96^3 box with walls in y, 30 steps, 4 OpenMP threads, on the 4-core
virtual machine (Xeon, 2.8 GHz, AVX-512) used for this work. Whole steps,
median of 5 runs; this machine's timings swing by up to 30% from run to
run, so treat the ratios as the result:

| Lattice and collision | default pip build (`-ffast-math`, portable) | `SOFTFLOW_NATIVE_ARCH=ON` (`-march=native`) |
| --- | --- | --- |
| D3Q19 BGK | 9.8 to 22.2 MLUPS (2.3x) | 12.1 to 26.6 (2.2x) |
| D3Q19 TRT | 9.8 to 16.2 (1.7x) | 9.6 to 22.4 (2.3x) |
| D3Q19 MRT | 4.8 to 6.4 (1.3x) | 7.6 to 13.1 (1.7x) |
| D3Q27 TRT | 5.6 to 7.5 (1.3x) | 6.3 to 9.6 (1.5x) |

A 96 x 48 x 48 channel with 8 capsules and 8 rigid spheres (TRT, default
pip build) went from 7.0 to 8.8 MLUPS, about 1.3 times faster: the immersed
boundary and the particles now take a larger share of the step.

The plan's 80 MLUPS for D3Q19 on 4 cores is not reached. This machine moves
about 26 GB/s (a copy-and-scale loop, 4 threads), so with 0.7 kB per node
the two passes that remain could reach roughly 35 to 55 MLUPS (depending on
how the write traffic counts), and the
collision itself still takes most of the time (MRT's 19 x 19 moment
transform most of all). The next steps, in order of what they would gain:
one population array with in-place streaming (the AA pattern, half the
memory and traffic), MRT with the sparse moment matrices, and the GPU and
MPI back ends of the plan.

To build for your own CPU, which lets the compiler use its widest vectors:

```bash
pip install -e . -C cmake.define.SOFTFLOW_NATIVE_ARCH=ON
```

The binary may then stop with "illegal instruction" on an older CPU, which
is why the default pip build is portable.
