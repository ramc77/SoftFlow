# Tutorial 6: 3D flow and particles

You already know how to do this: the 3D mode uses the same commands as 2D.
Choose it once, in `domain(..., dim=3)`, and `boundary`, `fluid`,
`body_force`, `obstacle`, `particle_type`, `particle`, `run` and the rest act
in 3D. Lattice units as before (dx = dt = 1, nu = (tau - 1/2)/3).

Script: [`scripts/t06_3d_flow_sphere.py`](scripts/t06_3d_flow_sphere.py)
(about 15 seconds on 4 cores).

## 1. A square duct

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(3, 26, 26, dim=3)                  # D3Q19; lattice="D3Q27" also works
sim.boundary(x="periodic", y="wall", z="wall")
sim.fluid(tau=0.8, collision="trt")
sim.body_force(2e-6)
sim.run(6000)
u = sim.fluid_velocity()                      # shape (3, nz, ny, nx)
```

Three things differ from 2D:

| | 2D | 3D |
|---|---|---|
| Arrays | (ny, nx) | (nz, ny, nx); velocity has a leading component axis |
| Default collision | `bgk` | `trt` (walls sit half-way for every tau) |
| Walls | `y` | `y` and `z` |

As in 2D, a wall is a layer of solid nodes, so 26 nodes across hold a duct
24 lattice units wide. The script compares the profile with the series
solution; the relative L2 error here is 3.8e-4.

## 2. A sphere in the duct

```python
sim = SoftFlowSimulation()
sim.domain(48, 26, 26, dim=3)
sim.boundary(x="periodic", y="wall", z="wall")
sim.fluid(tau=0.8, collision="trt")
sim.body_force(2e-6)
sim.particle_type("bead", is_rigid=True, density=1.0)
sim.particle("bead", center=(12, 12.5, 12.5), radius=4)
sim.output("vtk", directory="out_t06", interval=2000)   # fluid_*.vti, spheres_*.vtp
sim.run(6000)
sim.particle_positions(), sim.particle_velocities()     # (N, 3) arrays
```

A neutrally buoyant sphere on the axis stays there and moves at 0.94 of the
centre speed of the empty duct. Open `out_t06/*.vti` and `*.vtp` in ParaView
(use a Glyph filter for the spheres).

**Try:**
- `particle(..., fixed=True)` holds the sphere still; `particle_forces()` then
  gives the drag.
- `shape="ellipsoid", aspect_ratio=2` in `particle_type` for a rigid
  spheroid; `particle_orientations()` follows its axis.
- `sim.gravity(0, -1e-5, apply_to="particles")` with `density=1.5` to let it
  settle.

**Resolution.** Use a radius of at least 4 for spheres (drag within 0.1% of
the periodic-array result at radius 4, [stage 2](../3d/stage2.md)) and keep
the thinnest semi-axis of an ellipsoid at 3 or more.

Next: [tutorial 7, capsules and red cells](07_3d_capsules.md).
