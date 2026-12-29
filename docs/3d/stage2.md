# SoftFlow 3D, stage 2: the immersed boundary and rigid spheres

Stage 2 adds the 3D immersed boundary to the shared fluid and moves rigid
spheres with it. As in stage 1, the same commands as 2D set it up; the v2.x
2D engine is untouched and its results stay bit for bit those of v2.0.3.

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(48, 66, 48, dim=3)                       # y walls are rows 0 and 65
sim.boundary(x="periodic", y="wall", z="periodic")
sim.fluid(tau=0.9, collision="trt")
sim.particle_type("bead", is_rigid=True, density=2.5)
sim.particle("bead", center=(24, 50, 24), radius=6)
sim.particle("bead", center=(24, 20, 24), radius=6, fixed=True)   # held: measures drag
sim.gravity(0.0, -1e-5, apply_to="particles")        # (rho_p - rho_f) V_p g on spheres
sim.output("vtk", directory="out", interval=500)     # fluid_*.vti and spheres_*.vtp
sim.run(10000)
sim.particle_positions(), sim.particle_velocities(), sim.particle_forces()
```

`Simulation(..., nz=..., dim=3)` takes `add_sphere(center, radius, density=,
fixed=)` and `set_gravity(gx, gy, gz)`. Capsules (`particle_type` without
`is_rigid=True`) raise `NotAvailableIn3D` until stage 3.

## Method (`src/nd/spheres.{h,cpp}`)

| Part | Choice |
| --- | --- |
| Kernel | Peskin 4-point, a product of three 1D kernels: 64 nodes per marker. Wraps across periodic axes; at walls and open planes the missing nodes are dropped and the weights renormalised to 1. On a 2D lattice the same code gives the 16-node stencil. |
| Markers | Fibonacci lattice on the sphere, about one marker per lattice area, volume 4 pi R_m^2 / N each, at radius R - (0.52 + 2.4 / R^2): the hydrodynamic-radius correction below |
| Forcing | multi-direct forcing, 3 passes: interpolate, F = 2 rho (U - u), spread, correct the velocity by f / (2 rho) (Guo forcing) |
| Motion | Newton-Euler with the inner fluid's momentum from the lattice (Kempe and Froehlich 2012); the marker force enters as the mean of this and the last step, which makes sphere and fluid exchange exactly the same momentum and removes the odd-even blow-up of a one-sided update; stable down to density ratio 0.3 |
| Fluid coupling | a per-node force field added to the body force in the shared fluid (no field: the stage 1 bits) |

## Verification (`tests/v30/test_spheres.cpp`, `tests/python/test_v30_dimension.py`)

| Case | Result |
| --- | --- |
| Kernel | weights sum to 1 and first moment 0 in the bulk; uniform field interpolated exactly at walls; 2D stencil on D2Q9 |
| Hydrodynamic radius, markers at R (Hasimoto drag, Sangani and Acrivos 1982) | R_h = R_m + 0.67 (R = 4, tau = 1), + 0.65 (R = 4, tau = 0.8), + 0.57 (R = 6) |
| Free sphere settling in a periodic box, R = 4, density 3 | terminal velocity 1.0001 of the fixed-sphere drag prediction (Re 0.03) |
| Free sphere in simple shear, R = 4, walls 4 radii away | rotation 0.98 of gamma / 2 |
| Sphere moving midway between two walls, R = 4, R / (H/2) = 1/3 | drag 1.002 of Faxen's correction (Happel and Brenner 1965, eq. 7-4.39) once the periodic copies of the sphere are removed; their effect falls as 1 / W^2 (F / F0 = 1.275, 1.333, 1.392, 1.435 at box widths 40, 48, 64, 96) |
| Momentum | steady drag carries the whole body force to 5e-7 |
| OpenMP 1 and 4 threads | same bits |

With the default correction (markers at R - (0.52 + 2.4 / R^2)):

| Sphere | Box | Drag / Hasimoto | R_h / R |
| --- | --- | --- | --- |
| R = 4 | 32³ | 0.9996 | 0.9998 |
| R = 8, markers at R - 0.6 (measured, 30,000 steps) | 64³ | 0.99 | 0.995 (R_h = 7.96) |
| R = 8, default (markers 0.04 further out) | 64³ | about 1.00 (estimated from the row above) | about 1.00 |

The plan's target was drag within 2% at radius 8 after the correction.
The radius-8 case takes about an hour on four cores, so it is a benchmark,
not a CI test.

## Not yet in stage 2

- Sphere-sphere and sphere-wall contact and lubrication come in stage 4.
- Random insertion of many spheres (`generate()` in 3D).
