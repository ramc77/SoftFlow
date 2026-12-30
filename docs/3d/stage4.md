# SoftFlow 3D, stage 4: red cells, contact, viscosity contrast

Stage 4 adds 3D red cells (biconcave rest shape, area-preserving Skalak or
Yeoh membrane, bending), contact between membranes and with walls, the inner
fluid of other viscosity, and heavy capsules. The same commands as 2D set it
up; the v2.x 2D engine is untouched and its results stay bit for bit those of
v2.0.3.

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(64, 42, 32, dim=3)                             # y walls: rows 0 and 41
sim.boundary(x="periodic", y="wall", z="periodic")
sim.fluid(tau=1.0, collision="trt")
sim.moving_wall(top_velocity=0.01, bottom_velocity=-0.01)
sim.particle_type("rbc", model="skalak", shape="rbc", G_s=0.002, C_skalak=100.0,
                  k_bend=0.0003, k_area=0.002, viscosity_ratio=5.0)
sim.viscosity_contrast(update_interval=1)                 # the inner fluid, as in 2D
sim.particle("rbc", center=(32, 20.5, 16), radius=8)      # radius of the cell
sim.interaction("particle-particle", epsilon=1e-3, r_cut=1.5)
sim.interaction("particle-wall")
sim.output("vtk", directory="out", interval=1000)
sim.run(20000)
```

| Input | 3D meaning |
| --- | --- |
| `shape="rbc"` | biconcave rest shape, z = +-R sqrt(1 - rho^2)(c0 + c1 rho^2 + c2 rho^4) with c0 = 0.1035805, c1 = 1.001279, c2 = -0.561381 (Evans & Skalak 1980, as in Li et al. 2005); `radius` is the cell's radius (3.91 um for a human cell), axis along z. At 3.91 um: area 133.8 um^2, volume 93.8 um^3 |
| `model="yeoh"` | W = (G_s/2) J + C_yeoh G_s J^3, J = I1 + 1/(I2+1) - 1: neo-Hookean plus the cubic term of Mills et al. 2004 (`C_yeoh = 1/30`) |
| `model="skalak"` with `C_skalak` 100 | area nearly fixed, as a red cell (Siguenza et al. 2017 case 5) |
| `viscosity_ratio` | inner / outer viscosity; needs `viscosity_contrast(update_interval)`, as in 2D. Nodes inside a capsule (ray casting along z) get tau = 1/2 + ratio (tau_out - 1/2) |
| `density` | with `gravity(..., apply_to="particles")`: buoyancy (rho_c - rho_f) V g spread over the membrane by area |
| `interaction("particle-particle" / "particle-wall" / "particle-obstacle", epsilon, sigma, r_cut, power)` | a repulsive pressure p(d) = epsilon [(sigma/d)^power - (sigma/r_cut)^power] on each vertex's area, d from the vertex to the other membrane's surface or to the wall; defaults epsilon 1e-3, sigma 1, r_cut 1.5, power 4. In 3D epsilon is a pressure (force per area), in 2D a force per node |

Not in 3D yet, each with a `NotAvailableIn3D` error: contact damping and
friction (`style="dem"` terms), `lubrication()`, `adhesion()` bonds, the
Hookean and WLC spring-network laws, membrane viscosity, random insertion
with `generate()`.

## Method

| Part | Choice (`src/nd/membrane3d.cpp`, `contact3d.cpp`, `spheres.cpp`, `fluid.cpp`) |
| --- | --- |
| Red-cell mesh | icosphere mapped onto the biconcave surface, then 200 passes of tangential smoothing projected back onto it (Newton on the implicit surface); smallest angle 44 degrees at 2,562 vertices |
| Static stretching | FIRE minimisation (Bitzek et al. 2006) of E_membrane - F . x with fixed vertex forces; steps back with a smaller step if it diverges; vertex groups can move rigidly (a glued bead) |
| Contact | vertex to nearest triangle of the other membrane, both ways, averaged; the nearest point lifted onto the Phong surface through the triangle's vertex normals with shape factor 1/2, which removes the h^2/8R sag of flat triangles; force = pressure x vertex area; the reaction goes to the triangle's vertices with barycentric weights. Periodic images by the nearest image of the centroids |
| Walls | wall faces of the box at half a node outside the first and last layers, and solid nodes through an exact Euclidean distance transform (Felzenszwalb & Huttenlocher 2012), interpolated trilinearly |
| Inner viscosity | a per-node viscosity multiplier in the shared fluid (none set: the stage 1 to 3 bits); with a power-law or Carreau fluid the inside viscosity is ratio x the local viscosity, as in 2D since v2.0.3 |

## Verification (`tests/v30/test_redcells.cpp`, `tests/python/test_v30_dimension.py`)

| Case | Result |
| --- | --- |
| Red-cell mesh at radius 3.91 um, 2,562 vertices | area 133.84 um^2, volume 93.81 um^3 |
| Yeoh forces against finite differences | below 1e-6 relative |
| Optical-tweezers stretching at 193 pN: Yeoh, G_s 7.3 uN/m, C3 = G_s/30, bending 2e-19 J, constant volume, 2 um contacts pulled at their edges | axial 16.17 um and transverse 4.95 um, against 16.14 and 4.90 um from the finite-element model that Mills et al. 2004 fitted to their measurements, as tabulated by Siguenza et al. 2017 (their own model 15.93 and 4.81 without bending). Area grows 29% (Siguenza: 28%) |
| Contact between two meshed spheres, gaps 0.5 and 1.0 | force at 642, 2,562 and 10,242 vertices within 0.3% and 0.8% (plan: under 5% from 642 to 2,562); momentum conserved to round-off |
| Wall face against a layer of solid nodes | the same force to 1e-9 |
| Inside nodes of a sphere | within 1% of the volume at radius 7 and 5% at radius 5 (node sampling); a sphere across periodic faces has the same count as its unwrapped copy |
| Neo-Hookean capsule in shear, Ca 0.0125, Re 0.027, viscosity ratio 1 and 5 | the long axis leans from 45 degrees by 0.0274 and 0.0733 rad against the theory's 0.0260 and 0.0677 (phi = pi/4 - 5 (2 lambda + 3) Ca / 12, arXiv:2602.15626 eq. 104); D changes by 2.4% with lambda (theory: none at first order) |

Benchmarks run by hand (`examples/3d/red_cell_shear.py`, a few minutes each
on 4 cores, so not in the automatic tests):

| Case | Result |
| --- | --- |
| Red cell in shear, radius 8, Skalak C 100, kappa / (G_s R^2) = 0.0025, viscosity ratio 5, Ca = 0.05, disk in the shear plane | tumbles; the long axis turns half a revolution in gamma t = 10.3, against Jeffery's pi (r + 1/r) = 10.6 for the cell's aspect ratio |
| The same with viscosity ratio 1 at Ca = 1 | tank-treads and swings: the inclination stays between 0.01 and 0.23 pi and the cell stretches to D = 0.61 |
| Two neo-Hookean capsules passing in shear, Ca 0.05, offset 0.28 R | they pass and end 1.22 R apart (an irreversible shift), mirror-symmetric to 1e-4; the closest approach is 2.2 lattice units, so the hydrodynamics alone keep them apart at this Ca |

**Not checked against.** The measured Mills et al. 2004 points: they are
only in the paper's figures; the comparison above is with the model they
fitted to them. Two-capsule trajectories against Lac et al. 2007: their
values are only in figures too.

**Small-Ca angle and inertia.** The lean from 45 degrees is sensitive to
the Reynolds number: at Re 0.1 (radius 6) it is a quarter smaller than at Re
0.027. Check the angle at Re below about 0.03.
