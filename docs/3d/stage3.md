# SoftFlow 3D, stage 3: deformable capsules

Stage 3 adds deformable 3D capsules: a closed triangulated membrane with a
neo-Hookean or Skalak law, moved by the immersed boundary of stage 2. The
same commands as 2D set it up; the v2.x 2D engine is untouched and its
results stay bit for bit those of v2.0.3.

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(50, 50, 50, dim=3)
sim.boundary(x="periodic", y="wall", z="periodic")
sim.fluid(tau=1.0, collision="trt")
sim.moving_wall(top_velocity=0.012, bottom_velocity=-0.012)       # gap 48: shear rate 5e-4
sim.particle_type("cap", model="neo_hookean", G_s=0.02)            # Ca = mu gamma R / G_s = 0.025
sim.particle("cap", center=(25, 25, 25), radius=6)                 # icosphere, edges ~1 lattice unit
sim.output("vtk", directory="out", interval=500)                   # fluid_*.vti, capsules_*.vtp
sim.run(4000)
sim.capsule_deformation("xy")    # [[D, inclination in radians]] per capsule
sim.capsule_volumes()            # volume / rest volume
```

`Simulation(..., nz=..., dim=3)` takes `add_capsule(center, radius, model=,
G_s=, C_skalak=, k_bend=, k_area=, k_perimeter=, shape=, aspect_ratio=,
mesh=)` and `capsule_deformation()`, `capsule_volumes()`.

| Input | 3D meaning |
| --- | --- |
| `model` | `"neo_hookean"` or `"skalak"` (with `C_skalak`); Hookean springs and WLC are 2D only |
| `G_s` | surface shear modulus (`k_stretch` if not given), so Ca = mu gamma R / G_s |
| `k_bend` | bending modulus kappa; dihedral springs k_b = 2 kappa / sqrt(3) (Gompper & Kroll 1996) about the rest angles; default 0 |
| `k_area`, `k_perimeter` | penalties on the enclosed volume and the surface area, (k/2) (X - X0)^2 / X0: the 3D counterparts of the 2D enclosed area and perimeter; default 0 |
| `shape` | `"sphere"`, or `"ellipsoid"` with `aspect_ratio` a (a:1:1) or (a, b) (a:b:1), equal in volume to the sphere of `radius` |
| `mesh` | a closed OBJ mesh as the rest shape, centred and scaled so its farthest vertex is at `radius` |
| `num_nodes` | in `particle()`: the icosphere with the nearest vertex count (12, 42, 162, 642, 2562, 10242) |

Not in 3D yet, each with a `NotAvailableIn3D` error that names the stage:
viscosity contrast, capsule density other than the fluid's, membrane
viscosity (`gamma_visc`, `eta_membrane` are 2D only), contact and adhesion,
random insertion with `generate()`, red-cell shapes and the WLC law (stage 4).

## Method (`src/nd/membrane3d.{h,cpp}`, `src/nd/spheres.cpp`)

| Part | Choice |
| --- | --- |
| Mesh | icosphere (midpoint subdivision of the icosahedron, projected), ellipsoid, OBJ import; faces turned outward by the sign of the volume |
| Elasticity | linear triangles; per face the invariants of the metric, I1 = tr(G^-1 g) - 2, I2 = det g / det G - 1, and the strain energy A0 W(I1, I2): neo-Hookean W = (Gs/2)(I1 + 1/(I2+1) - 1), Skalak W = (Gs/4)(I1^2 + 2 I1 - 2 I2 + C I2^2) (Barthes-Biesel, Diaz & Dhenin 2002). Nodal forces are the exact gradient: dE/de_a = 2 sum_b S_ab e_b with S = A0 (W1 G^-1 + W2 (I2+1) g^-1) |
| Bending | k_b sum over edges (1 - cos(theta - theta0)), with the dihedral-angle gradient of Bridson et al. 2003 |
| Coupling | the membrane forces are spread with the 4-point kernel (force, not density), the velocity is corrected by f / (2 rho), and the vertices move with the interpolated velocity (explicit by default, one step; semi-implicit on request, see below). Capsules and rigid spheres share the force field, so they mix in one run |
| Deformation | the second moment of the enclosed volume gives the ellipsoid of equal inertia, a_k = sqrt(5 m_k / V); D = (L - B)/(L + B) in a plane |

## Stiff membranes

The explicit force is only stable up to a stiffness. A stiff membrane (large
G_s, or Skalak C, which multiplies the resistance to area change) makes the
velocity and density oscillate and grow; crowded cells and a high viscosity
ratio lower the limit. The run then stops with an error once a vertex would
move more than one lattice spacing in a step.

```python
sim.ibm(membrane_iterations=4)          # C++: SphereParams::membrane_iterations
```

takes the elastic force at the position the vertex reaches with the velocity
that force itself produces, by relaxed fixed-point passes
(`membrane_relaxation`, default 0.5). It raises the limit; it does not remove
it. It is off by default, so earlier results are unchanged. In a dense tube
case (11 red cells, D = 12 um) four passes cost about 44% more time. With a
device fluid the coupling then runs on host copies of the marker nodes, as
one-way coupling does. A smaller time step is the alternative.

## Verification (`tests/v30/test_membrane3d.cpp`, `tests/v30/test_capsules.cpp`, `tests/python/test_v30_dimension.py`)

| Case | Result |
| --- | --- |
| Forces against finite differences of the energy (neo-Hookean, Skalak, bending, area, volume, all) | 7e-10 to 5e-8 relative; net force and torque zero to round-off |
| Uniform inflation by 5% and 20%, tension from the nodal forces against T = Gs(1 - lambda^-6) (neo-Hookean), Gs(lambda^2 - 1 + C lambda^2 (lambda^4 - 1)) (Skalak) | 0.48% low at 642 vertices, 0.12% at 2562 |
| Meshed 6:4:5 ellipsoid | D = 0.2000 (exact 0.2), orientation exact |
| Inflated capsule released in the fluid | pressure jump 1.1% from Laplace's 2T/R at 2562 vertices; volume within 0.3% |
| Neo-Hookean capsule in shear, Ca = 0.0125, walls 8 radii apart | D / (25 Ca / 12) = 1.134, 1.088, 1.064 at radius 6, 9, 12; extrapolated in 1/R from 6 and 9: 0.995, from 9 and 12: 1.007. Inclination 0.244 to 0.247 pi (theory 0.25 pi); volume drift below 1e-4 |
| Skalak capsule, C = 10 | D / theory (5 (2 + 3C) / (4 (1 + 2C)) Ca) = 1.199, 1.122 at radius 6, 9, extrapolated 0.967; ratio to neo-Hookean extrapolated 0.895 against 0.914. The area-stiff law converges more slowly with radius |

**Small-deformation theory.** For Ca = mu gamma R / G_s the neo-Hookean
and Skalak (C = 1) capsule has D = 25 Ca / 12 (Barthes-Biesel & Rallison
1981; restated with G_s in Li & Sarkar 2008 and arXiv:2602.15626). The
"25 Ca / 4" often quoted, and in the 3D plan, uses the Young-type modulus
E_s = 3 G_s (Kruger et al. 2011 write G = mu gamma r / k_s with k_s = 3 G_s).

**Resolution.** At a given radius D is too large by about (R + 0.7)/R: the
4-point kernel makes the capsule act about 0.7 lattice units larger, the
same thickness as for the rigid spheres of stage 2. Kruger et al. 2011
report 7% at radius 7 with the same kernel. Use radius 9 or more (6% at 9,
4% at 12 in our runs) where a few per cent matter, or correct Ca with the
effective radius.

**Not yet checked against.** The finite-Ca curves of Lac et al. 2004
(J. Fluid Mech. 516, 303): their values are only in figures, and the plan's
3% target needs their numbers, not readings off a plot. The case is ready
to run (`tests/v30/test_capsules.cpp`, `capsuleInShear`) once the values are
at hand.
