# 3D runs over MPI: one domain split across processes

SoftFlow 3.0 stage 6. A 3D run can be split across MPI processes, on one
machine or on several nodes of a cluster, chosen from Python. It is a build
option, off by default: without it nothing changes, and with it a run on any
number of processes gives the same bits as the same run on one process.

## Building

MPI needs an MPI library (Open MPI, MPICH or Intel MPI) and its compiler
wrappers.

```bash
# Ubuntu / Debian: sudo apt install libopenmpi-dev openmpi-bin
# macOS:           brew install open-mpi
pip install -C cmake.define.SOFTFLOW_ENABLE_MPI=ON .
# or with CMake:   cmake -S . -B build -DSOFTFLOW_ENABLE_MPI=ON
```

`softflow_core.mpi_enabled()` tells whether the installed core has it.

## Running

```python
import pysoftflow as sf
sim = sf.SoftFlowSimulation().domain(192, 96, 96, dim=3)
sim.backend("openmp", threads=2, mpi=True)    # each process also uses 2 OpenMP threads
...
sim.run(20000)
```

```bash
mpirun -n 8 python run.py                     # 8 processes x 2 threads
```

The same script runs without `mpirun` too, as one process. `mpi=True` goes
with the CPU backends (`"openmp"`, `"serial"`); `"gpu"` and `"kokkos"` are
refused under MPI for now.

## What is split, and how

The fluid is cut into slabs along z, one per process, as even as the node
count allows. Each slab has one ghost layer on each side that has a
neighbour; after every step the first and last layers each process owns are
copied into its neighbours' ghost layers (populations, density, velocity,
shear rate and, for non-Newtonian fluids, the relaxation time). A ghost layer
then holds exactly what the neighbour holds, so the populations that stream
across the border are the ones a single process would stream, and the result
is the same bits.

Particles (rigid spheres and ellipsoids, capsules, red cells, with contact,
friction, lubrication, adhesion, gravity and viscosity contrast) are kept
whole on every process. After the fluid step each process gathers the
density and velocity of the whole domain, moves all particles the same way
from these same inputs, and takes back the immersed-boundary force and the
corrected velocity on its own slab. A particle that crosses a slab border
needs no hand-over. The fluid work is split; the particle work is repeated on
every process. For dilute suspensions in large boxes, where the fluid takes
most of the time, this is the right trade; for dense suspensions the particle
work does not shrink with more processes (see Limits).

Checkpoints are written by process 0 in the one-process format and can be
restarted on any number of processes, or without MPI, and the other way round.
VTK files and the run log are written by process 0 only; the fields they hold
are gathered from all processes first.

## Checks

Run here on Open MPI 4.1.6 with 1, 2, 3 and 4 processes, strict
floating-point build:

| Check | Result |
| --- | --- |
| Fluid: BGK, TRT, MRT, regularized; periodic and wall z with moving walls; solids across slab borders; D3Q19 and D3Q27 (`tests/v30/test_mpi.cpp`) | 0 differing values against one process |
| Inlet profile and pressure outlet; density inlet with power-law fluid and gravity; Carreau fluid on D3Q27 | 0 differing values |
| Rigid sphere and capsule crossing slab borders, saved at step 15 and restarted | 0 differing values in positions and fluid |
| Python: sphere, ellipsoid and capsule with adhesion, DEM friction and gravity (MRT, D3Q19); capsule with viscosity contrast (TRT, D3Q27); restarts | same hash on every process as one process; checkpoints byte for byte the same |
| Python: duct with an inlet and an obstacle, VTK file and checkpoint | byte for byte the same as one process |

`ctest -R test_v30_mpi` runs the C++ checks on 1 to 4 processes;
`tests/python/test_v30_mpi.py` runs the Python ones when the core has MPI
and `mpirun` is on the path. A CI job builds with MPI and runs both kinds.

The total mass printed on several processes can differ from one process in
the last digits: it is a sum taken in another order. The fields do not.

## Speed

Fluid only, 96³ nodes, TRT, one machine with 4 cores (MLUPS = million
lattice updates per second, higher is faster):

| Processes x threads | MLUPS |
| --- | --- |
| 1 x 1 | 6.2 |
| 2 x 1 | 11.5 |
| 4 x 1 | 19.2 |
| 2 x 2 | 22.4 |
| 1 x 4 (OpenMP only) | 22.9 |

On one machine OpenMP alone is as fast as MPI. MPI is for runs that do not
fit or are too slow on one machine: across cluster nodes. These numbers are
from a shared cloud machine and should be measured again on the target
cluster.

## Limits (stage 6)

- 3D only: 2D and quasi-2D runs are refused under MPI.
- Not yet under MPI: scalar transport, Shan-Chen multiphase, the free
  surface, runs without a fluid, and the GPU backends. Each raises an error
  that says so.
- Data files (`data_output`), clogging and metrics output are refused under
  MPI for now; VTK files and checkpoints work.
- A fluid checkpoint is streamed: rank 0 writes each field slab by slab and
  every process reads back only its own slab, so saving and restarting cost
  one slab on top of the run, not the whole box. The file is still the
  one-process format, so a run restarts on any number of processes, or on
  one.
- A checkpoint with particles is streamed the same way: the populations go
  slab by slab, and the rest of the file (the particles and the whole-domain
  fields they already need) is written and read as on one process.
- With particles, every process keeps whole-domain fields for them
  (density, velocity, force, shear rate; about 70 bytes per node of the whole
  box, and no populations). Fields asked for from Python, and output, are
  gathered to every process. Each slab must hold fewer than 2³¹ nodes.
- With particles, the particle work is repeated on every process and the
  per-step gathers cost communication; this suits dilute suspensions.
  Splitting the particles themselves across processes is the next step.
