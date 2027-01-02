# Tutorial 7: capsules and red cells in 3D

A 3D capsule is a closed triangulated membrane in the fluid. You choose its
law (`neo_hookean`, `skalak`, `yeoh`, `wlc`, `hookean`), its rest shape
(`sphere`, `ellipsoid`, `rbc` or an OBJ mesh) and its moduli.

Script: [`scripts/t07_3d_capsules.py`](scripts/t07_3d_capsules.py)
(about 2 minutes on 4 cores).

## 1. A capsule in shear

```python
L, R, gamma, mu, Ca = 48, 6.0, 5e-4, 1.0 / 6.0, 0.05
sim = SoftFlowSimulation()
sim.domain(L, L + 2, L, dim=3)
sim.boundary(x="periodic", y="wall", z="periodic")
sim.fluid(tau=1.0, collision="trt")
sim.moving_wall(top_velocity=gamma * L / 2, bottom_velocity=-gamma * L / 2)
sim.particle_type("cap", model="neo_hookean", G_s=mu * gamma * R / Ca)
sim.particle("cap", center=(23.5, 24.5, 23.5), radius=R)
sim.run(4000)                                   # gamma t = 2
D, angle = sim.capsule_deformation("xy")[0]     # Taylor D and inclination
sim.capsule_volumes()                           # volume / rest volume
```

`G_s` sets the capillary number Ca = mu gamma R / G_s. The capsule reaches a
steady D = 0.100 at gamma t of about 1, inclined at 0.22 pi, with the volume
held to 2e-4. (Small-deformation theory, D = 25 Ca / 12 = 0.104, is not
directly comparable here: the immersed boundary makes a radius-6 capsule
about 13% too deformable at small Ca, and at Ca = 0.05 D no longer grows
linearly. See [stage 3](../3d/stage3.md).)

## 2. A red cell

```python
sim.particle_type("rbc", model="skalak", shape="rbc", G_s=G_s, C_skalak=100.0,
                  k_bend=0.0025 * G_s * R * R, k_area=G_s, viscosity_ratio=5.0)
sim.viscosity_contrast(update_interval=5)       # switches the inner fluid on
sim.particle("rbc", center=..., radius=R)       # radius of the cell
sim.ibm(membrane_iterations=4)                  # semi-implicit membrane force
```

| Input | Meaning |
|---|---|
| `shape="rbc"` | Biconcave rest shape (Evans & Skalak), axis along z |
| `C_skalak=100` | Area nearly fixed, as for a red cell |
| `k_bend` | Bending modulus |
| `k_area` | Penalty on the enclosed volume |
| `viscosity_ratio=5` | Inner / outer viscosity; needs `viscosity_contrast()` |

## Stiff membranes

The membrane force is explicit by default, and stable only up to a stiffness.
A large `C_skalak` or `G_s`, crowded cells and a high viscosity ratio all
lower the limit. A run that diverges stops with an error that names the fix:
`sim.ibm(membrane_iterations=4)`. It costs about 44% more time in a dense
case and raises the limit without removing it; a smaller time step (smaller
velocities and forces per step) is the other option.

## Many cells

```python
sim.region("feed", x=(0, 48), y=(1, 49), z=(0, 48))
sim.generate("rbc", count=None, region="feed", radius=R, volume_fraction=0.1)
sim.interaction("particle-particle", epsilon=1e-3, r_cut=1.5)
sim.interaction("particle-wall")
sim.lubrication()
```

Contacts, lubrication, adhesion, scalar transport, checkpoints and the
monitors work with 3D capsules as in 2D ([stage 4](../3d/stage4.md),
[stage 5](../3d/stage5.md)). For larger runs see the GPU backend
([backends](../3d/backends.md)) and MPI ([mpi](../3d/mpi.md)).

## Check before you trust a number

Refine the grid (radius 6, then 9) and see how much your result moves. A
dense tube flow of red cells in our [validation](../../validation/3d/REPORT.md)
disagrees with experiment and is not grid converged at cell radius 6 to 9.
