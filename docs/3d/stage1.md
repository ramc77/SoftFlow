# SoftFlow 3D, stage 1: the 3D fluid, on the same commands as 2D

Stage 1 adds the three-dimensional fluid. As in LAMMPS, where
`dimension 3` switches every later command to 3D, the dimension is chosen
once in `domain()` (or in `Simulation(...)`) and the same commands then act
in 2D or 3D. Particles in 3D come in stages 2 to 4. The v2.x 2D and
quasi-2D engine is not touched, and its results stay bit for bit those of
v2.0.3 (checked by `regression-2d` in CI).

## Choosing the dimension

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(120, 42, 42, dim=3)                 # dimension=3 is the same; D3Q19
sim.boundary(x="inlet_outlet", y="wall", z="wall")
sim.fluid(tau=0.8, inlet_velocity=0.01, collision="trt")
sim.rheology("power_law", K=0.05, n=0.7)       # also in 2D
sim.obstacle("sphere", center=(40, 21, 21), radius=6)
sim.obstacle("circle", center=(80, 21), radius=4)   # 2D shapes are extruded in z
sim.output("vtk", directory="out", interval=1000)  # fluid_XXXXXXXX.vti
sim.thermo(1000)
sim.run(20000)
u = sim.fluid_velocity()                       # (3, nz, ny, nx); (2, ny, nx) in 2D
```

The `Simulation` class takes the same switch:
`Simulation(nx=120, ny=42, nz=42, dim=3)`, then `set_fluid`, `add_wall("all")`,
`add_circle_obstacle`, `set_body_force`, `set_rheology`, `set_output`, `run`.
Leave out `nz` and `dim` and every 2D and quasi-2D script runs as before.

| Command | 2D | 3D |
| --- | --- | --- |
| `domain(nx, ny, nz, dim, lattice)` | D2Q9 | D3Q19 (default) or D3Q27 |
| `boundary(x, y, z=...)` | x: periodic, inlet_outlet, closed; y: wall, periodic, open | x: periodic, inlet_outlet, wall/closed; y and z: wall, periodic |
| `fluid(tau, viscosity, density, inlet_velocity, outlet_density, collision)` | bgk, mrt, regularized | bgk, trt, regularized |
| `rheology(model, K, n, nu_0, nu_inf, lam, tau_min, tau_max)` | yes | yes |
| `body_force(fx, fy, fz)`, `pressure_gradient(dp_dx, dp_dy, dp_dz)` | fz = 0 | yes |
| `moving_wall(top, bottom)`, `wall_velocity(face, velocity)` | y walls along x | any wall face |
| `obstacle(shape, ...)`, `polygon_domain(vertices)` | circle, rect, polygon | also sphere, box, cylinder; 2D shapes extruded in z |
| `output`, `thermo`, `initialize`, `step`, `run`, `info` | yes | yes (`output("vtk")` writes `.vti`) |
| `fluid_velocity()`, `fluid_density()` | (2, ny, nx), (ny, nx) | (3, nz, ny, nx), (nz, ny, nx) |
| `solid_mask`, `inlet_profile`, `shear_rate`, `mass_flux`, `total_mass`, `write_vtk` | not yet | yes |
| particles, contact, IBM, quasi-2D, scalars, multiphase, gravity, checkpoints | yes | `NotAvailableIn3D`, naming the stage that brings it |

**Same layout in both.** In the 2D engine a wall is a layer of solid nodes,
so `domain(nx, ny)` with y walls has fluid in rows 1 to ny - 2. The 3D front
end keeps that layout on every wall axis: the same script describes the same
channel in 2D and 3D, and the tests check that a 2D channel and the middle
plane of the 3D slab give the same profile. Obstacles use the same
coordinates: a node is solid when its integer coordinates fall inside the
shape.

## One fluid code for 2D and 3D

In C++ the fluid is `softflow::nd::LBFluid<L>` (`src/nd/fluid.{h,cpp}`),
written once and compiled for D2Q9, D3Q19 and D3Q27; the dimension comes
from the lattice. On D2Q9 it runs the same code with nz = 1. The tests check
that D2Q9 gives exact plane Poiseuille with TRT, and that a D2Q9 channel with
an obstacle and open planes matches a one-node D3Q19 slab to 2e-14 (the slab
reduces to D2Q9). The v2.x engine, which carries the capsules, IBM, contact
and quasi-2D, keeps its own D2Q9 kernels in this stage, so no 2D result
changes; later stages move shared parts (IBM, contact) onto
dimension-templated code in the same way.

## What the 3D fluid does

| Part | Choice |
| --- | --- |
| Lattice | D3Q19 (default) or D3Q27 |
| Collision | TRT (the default from the Dec 31 review; magic parameter Lambda = 3/16, so walls sit half-way for every tau), BGK, MRT or regularised BGK; Guo forcing in all of them |
| Viscosity | Newtonian, power law, Carreau; local relaxation time from the non-equilibrium stress, one step behind, clamped to `[tau_min, tau_max]` |
| Walls | half-way bounce-back on any face with an optional wall velocity; in the front end the wall is the first and last node layer, as in 2D |
| Obstacles | any solid mask, half-way bounce-back |
| Open planes | velocity inlet (uniform or a profile over y and z) at x = 0 and pressure outlet at x = nx - 1, non-equilibrium extrapolation (Guo, Zheng and Shi 2002) |
| Forcing | uniform body force density |
| Storage | structure of arrays, 64-bit indices, OpenMP over z; results are the same bits for any thread count |
| Output | NumPy arrays of shape (nz, ny, nx); `write_vti()` for ParaView |


`examples/3d/duct_flow.py` runs this case and compares it with the series
solution.

## Verification (`tests/v30/test_fluid.cpp`, `tests/python/test_v30_dimension.py`)

| Case | Result |
| --- | --- |
| Square duct, TRT D3Q19, N = 8, 16, 32, 64 nodes across | L2 error 4.0e-3, 8.8e-4, 2.1e-4, 5.2e-5; order 2.19, 2.07, 2.02 |
| Square duct, N = 32, other operators | BGK 9.3e-4, regularised 4.5e-4, D3Q27 TRT 3.2e-5 |
| 3D Taylor-Green vortex in the xy, yz and xz planes, BGK | decay-rate error 1.6e-4 at N = 32, the same in all three planes |
| Taylor-Green, TRT, N = 16, 32, 64 | 8.6e-3, 2.1e-3, 5.0e-4 (order 2) |
| Velocity inlet and pressure outlet duct | flux equal in every interior section to 2e-11; delivered flux 3.9% (N = 8) and 1.0% (N = 16) below the prescribed profile, a second-order inlet error (order 1.9); pressure gradient within 1.8% of the duct law at N = 16 |
| Power-law slit, n = 0.7 | L2 error 6.8e-4 against the analytic profile |
| Carreau with lambda = 0 | identical to the Newtonian solver |
| Couette between moving walls | exact to 2e-14 |
| Closed box with a body force | mass conserved to 1e-13 |
| Duct built from a solid mask | identical to the duct built from face walls |
| OpenMP 1 and 4 threads | same bits |
| D2Q9 plane Poiseuille | exact to 3e-12 with TRT; 1.3e-3 with BGK |
| D2Q9 channel with obstacle and open planes vs one-node D3Q19 slab | 2e-14 (BGK and TRT, Newtonian); 2e-4 with a power law, where the slab's extra zz stress enters the shear rate |
| Same script in 2D (v2.x engine) and 3D (slab) | same channel profile to 1e-6 |

Notes:

- With BGK the half-way wall position depends on tau; TRT with
  Lambda = 3/16 makes Poiseuille flow exact on walls at any tau. Use TRT
  for walled flows.
- A velocity inlet loses a little flux next to the walls (1% at 16 nodes
  across, falling as N^-2). Use 16 or more nodes across, or give a
  slightly larger inlet velocity.
- Over long open ducts the weakly compressible fluid's density falls along
  the duct (about 3 G L), so a pressure drop read from density is a few
  percent off at coarse resolution and improves with N.

## Next: stage 2

The immersed boundary in 3D (64-node stencil, wall renormalisation) and
rigid spheres, checked against Stokes drag with the Hasimoto correction and
settling between plates.
