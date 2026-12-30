# SoftFlow 3D, stage 4: red cells, contact, viscosity contrast, spring networks, lubrication, adhesion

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

| `model="wlc"` with `G_s`, `wlc_L_max_ratio` | the WLC-POW spring network of Fedosov, Caswell & Karniadakis (Biophys. J. 98, 2215, 2010) on the mesh edges: U_WLC = kT/p l_max (3x^2 - 2x^3) / (4 (1 - x)), x = l / l_max, plus U_POW = k_p / ((m - 1) l^(m-1)), m = 2. Each edge gets its own k_BT/p and k_p so that it carries no force at its rest length and the network has shear modulus `G_s` (and area modulus 2 G_s); l_max = `wlc_L_max_ratio` x rest length (2.2 by default). `wlc_kBT_p` and `wlc_k_pow` are 2D settings: in 3D the springs are calibrated from `G_s` |
| `interaction(..., style="dem", damping_normal, friction_coeff, friction_model, static_friction_coeff, tangential_stiffness, tangential_damping)` | inside r_cut a normal dashpot -damping_normal v_n (the total normal pressure is kept at or above zero, so it never pulls) and Coulomb friction, all per unit membrane area, for capsules against capsules, walls, obstacles and rigid spheres; v is the vertex velocity over the last step relative to the other surface (moving walls and the sphere's spin included). `friction_model="cundall_strack"` (the default, as in 2D): each contact (a vertex against one surface) carries a tangential spring xi, rotated into the current tangent plane, f_t = -k_t xi - tangential_damping v_t while it is below static_friction_coeff p_n (sticks), else friction_coeff p_n with the spring reset (Cundall & Strack 1979; Luding 2008); k_t defaults to (2/7) power epsilon / sigma, static_friction_coeff to friction_coeff. `"kinetic"`: sliding friction min(friction_coeff p_n, slip_regularization v_t), smooth at small slip (slip_regularization default 1) |
| `lubrication(h_threshold, h_min, xi_max)` | between spheres, capsules, walls and obstacles in every combination: the squeeze-film force the lattice cannot resolve, F = -xi V_n with xi = 6 pi mu a_eff^2 (h_c - h)^2 / (h h_c^2) below h_c = `h_threshold` (default 1 in 3D), h at least `h_min`; a_eff = a1 a2 / (a1 + a2) for two bodies, a for a body and a wall (Nguyen & Ladd, PRE 66, 046708, 2002; the leading term is Cox & Brenner's 6 pi mu a^2 V / h). Between spheres and from spheres to walls it is applied implicitly in the velocity update (stable at any gap); for capsules explicitly, spread over the vertices within h_c, capped at `xi_max` (default 20). Walls include solid obstacles |
| `adhesion(k_on, k_off, k_bond, d_bond, F_crit, receptor_spacing, wall_adhesion, wall_k_on, wall_k_off, wall_k_bond, wall_receptor_spacing, tension_only, bond_model, pairs, adhesion_matrix, wall_types, obstacle_adhesion, adhesive_obstacles, obstacle_ligand_spacing, obstacle_k_on/k_off/k_bond, max_bonds_per_receptor, max_bonds_per_ligand, wall_k_off_catch, wall_k_off_slip)` | receptors on each capsule, one per `receptor_spacing`^2 of its rest area, placed at random inside the triangles and carried with them; ligands on the wall faces of the box, a square grid of spacing `wall_receptor_spacing`, moving with their wall; ligands on obstacle surfaces (all obstacles, or those in `adhesive_obstacles`) at one per `obstacle_ligand_spacing`^2. A receptor with room for a bond finds the nearest free partner of each kind within `d_bond` (a receptor of another capsule whose types `pairs` or `adhesion_matrix` allow, a wall ligand if its type is in `wall_types`, an obstacle ligand), binds with probability 1 - exp(-K), K the sum of their k_on, to each with probability k_on / K, as in 2D; at most `max_bonds_per_receptor` and `max_bonds_per_ligand` bonds per site, never two to the same partner. Obstacle rates below 0 take the wall's, and `wall_k_off_catch` / `wall_k_off_slip` set the catch-slip rates of wall and obstacle bonds; a bond breaks with probability 1 - exp(-k_off(F)), k_off(F) = k_off exp(F / F_crit) (Bell 1978) or the catch-slip law; a bond is a spring of stiffness `k_bond` and rest length its length at formation, tension-only by default. The random stream follows `seed()` |

| `model="hookean"` with `k_stretch` | linear springs on the mesh edges, U = (k/2)(l - l0)^2 with k = 4 `k_stretch` / sqrt(3), so `k_stretch` is the network's small-strain shear modulus (area modulus 2 `k_stretch`), as for linear springs on a triangular lattice (Seung & Nelson 1988); the 2D default law. As in 2D, `G_s` is refused for this law |
| `eta_membrane` | 3D: the membrane's surface shear viscosity eta_m, a dashpot on every edge, F = (4 eta_m / sqrt(3)) dl/dt along it (the central part of the dissipative force of Fedosov et al. 2010); default 0 in 3D (2D keeps its own default of 0.05) |
| contact of rigid spheres (`interaction("particle-particle" / "particle-wall")`) | spheres against spheres and walls feel the same pressure law as membranes, integrated over the sphere's surface (for two spheres both ways, averaged; for a flat wall 2 pi R int_h^rc p(d) dd), with the dashpot and friction of the chosen law on the area within range and their torques; applied in the next velocity update |
| `region(name, x, y, z)`, `generate(type, count, region, radius, method, seed, min_gap, packing, jitter, velocity, volume_fraction)` | particles placed in a box region without overlap: the spheres that enclose them stay `min_gap` apart (also across periodic faces and from particles placed earlier) and clear of walls and solid nodes; red cells and ellipsoids get uniformly random orientations; `volume_fraction` (a haematocrit) sets the count from the particle volume; `"random"` is random sequential addition, `"fill"` the sites of an FCC (`packing="hex"`) or cubic lattice; a warning says how many fit when fewer than asked |

Still 2D only, each with a `NotAvailableIn3D` error, and on later stages of
the 3D plan: scalar transport, multiphase, quasi-2D (a 2D mode by design),
density-weighted gravity on the fluid, checkpoints, the data files of
`data_output()`, MRT, the pressure inlet, and the 2D analysis and monitoring
commands (`clog_monitor`, `groups`, `metrics`, `stability`, `warmup`,
`fluid_fill`, `coupling`).

## Method

| Part | Choice (`src/nd/membrane3d.cpp`, `contact3d.cpp`, `spheres.cpp`, `fluid.cpp`) |
| --- | --- |
| Red-cell mesh | icosphere mapped onto the biconcave surface, then 200 passes of tangential smoothing projected back onto it (Newton on the implicit surface); smallest angle 44 degrees at 2,562 vertices |
| Static stretching | FIRE minimisation (Bitzek et al. 2006) of E_membrane - F . x with fixed vertex forces; steps back with a smaller step if it diverges; vertex groups can move rigidly (a glued bead) |
| Contact | vertex to nearest triangle of the other membrane, both ways, averaged; the nearest point lifted onto the Phong surface through the triangle's vertex normals with shape factor 1/2, which removes the h^2/8R sag of flat triangles; force = pressure x vertex area; the reaction goes to the triangle's vertices with barycentric weights. Periodic images by the nearest image of the centroids |
| Walls | wall faces of the box at half a node outside the first and last layers, and solid nodes through an exact Euclidean distance transform (Felzenszwalb & Huttenlocher 2012), interpolated trilinearly |
| Spring network | per-edge calibration of Fedosov et al. 2010: with x0 = l0 / l_max, A = x0 / (2 (1 - x0)^3) - 1 / (4 (1 - x0)^2) + 1/4 and B = 1 / (4 (1 - x0)^2) - 1/4 + x0, k_BT/p = 4 l0 mu0 / (sqrt(3) (A + (m + 1) B)) and k_p = l0^m k_BT/p B; on the same mesh as the continuum laws, so bending, area and volume penalties are shared |
| Lubrication fit | the lattice under-resolves the film only at gaps below about one lattice unit, and the shortfall against Brenner depends on the gap in lattice units alone (the same at sphere radius 4 and 6). The correction's form (the 1/h - 1/h_c law minus its slope at h_c, so it joins the resolved force smoothly) and h_c = 1 were fitted to the drag on a sphere approaching a wall at radii 4 and 6 |
| Sphere against sphere or wall | the normal force is the pressure law integrated over the sphere: 400-interval Simpson rule over the polar angle up to where the gap reaches r_cut (sphere-sphere, both ways), or the exact integral for a plane; Cundall-Strack springs per pair |
| Random insertion | random sequential addition (up to 2,000 tries per particle) or lattice sites, accepted when clear of placed particles (minimum image), wall faces and solid nodes within the enclosing radius plus half the gap; orientations from the QR decomposition of a Gaussian matrix (uniform on rotations); seeded |
| Sphere against capsule | the sphere's surface is exact: each vertex's distance to it, the sphere's surface velocity U + omega x R n there; the sphere takes minus the force on the membrane and the torque (R n) x (-f), in its next velocity update |
| Obstacle ligands | the faces between an obstacle's solid nodes and fluid nodes (the surface the wall distance uses); a staircase face stands for 1 / (\|n_x\| + \|n_y\| + \|n_z\|) of the true surface, n the shape's own normal (sphere, box, cylinder, prism) or that of the mask, so each face carries that many expected ligands per spacing^2, placed at random on the face with a seed |
| Adhesion | bond partners found through a grid of cell size d_bond; free receptors are visited in random order each step; bond forces go to the receptor's triangle with its barycentric weights and the reaction to the partner, so bonds between cells conserve momentum (a wall takes its share) |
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

Spring network, dissipative contact, lubrication and adhesion
(`tests/v30/test_interactions.cpp`, `tests/python/test_v30_dimension.py`):

| Case | Result |
| --- | --- |
| WLC-POW springs on a regular triangular lattice | no force at the rest length; shear modulus 0.99994 G_s and area modulus 1.99995 G_s (targets 1 and 2) |
| WLC-POW forces against finite differences, distorted red-cell mesh | 5.7e-8 relative |
| WLC-POW sphere mesh inflated by 0.2% | area modulus / (2 G_s) = 1.0026, 1.0062 and 1.0071 at 642, 2,562 and 10,242 vertices |
| WLC capsule against neo-Hookean capsule of the same G_s in shear, small strain | the same deformation within 10% |
| Contact dashpot and friction, prescribed velocities | approach adds damping_normal v_n per area, separation never pulls, with the kinetic law fast sliding gives friction_coeff p_n against the slip, slow sliding slip_regularization v_t; a sliding pair conserves momentum to round-off |
| Sphere of radius 4 driven toward a wall at constant speed, lubrication on | drag within 4.5% of Brenner's exact value (1961) at gaps 0.03 to 0.75 radii (the lattice alone: 4% low at 0.25 radii, 48% low at 0.06 and 70% low at 0.03; with the correction 0.86 of Brenner at 0.02 radii, where h_min = 0.1 lattice units starts to cap the force) |
| Brenner's series against known values | 2.1255 at h = a; within 0.2% of Cox & Brenner's 1/h + (1/5) ln(1/h) + 0.971 at h = 0.01 a and 0.003 a |
| Two capsules squeezing their film | the forces oppose the approach (and the separation) and are equal and opposite to round-off |
| Receptors on a sphere of area 452 at 642, 2,562 and 10,242 vertices | 450, 451 and 452 receptors |
| Unloaded bonds to wall ligands | bound fraction 0.669 against the stationary value 0.670 of the per-step rates (k_on / (k_on + k_off) = 0.667) |
| Bonds loaded to 2 F_crit, 1,170 bonds over 10 seeds | mean lifetime 14.09 steps against Bell's 14.24 |
| Bonds between two cells pulled apart | equal and opposite forces to round-off, along the pull |
| Heavy capsule settling onto a wall with ligands while the top wall shears the fluid | about 70 bonds form; the capsule slows to a fifth of the speed it slides at without them |

The last gaps (`tests/v30/test_interactions.cpp`, `tests/python/test_v30_dimension.py`):

| Case | Result |
| --- | --- |
| Cundall-Strack spring at constant slip, mu = 0.2, mu_s = 0.4 | loads at k_t v per step and gives way at the step where it reaches mu_s p_n (197, as computed); then stick-slip between mu p_n and mu_s p_n; with mu_s = mu it slides steadily at mu p_n; the spring turns with the contact normal and keeps its length |
| Heavy cell on a slope of 1 in 2, friction coefficient 1 | the membrane touching the wall slips 60 times slower with Cundall-Strack friction than with kinetic friction (8e-7 against 5e-5 per step); the cell rolls, as a deformable body may |
| Type rules | two cells of types allowed to bond form 27 bonds; forbidden, none; a type left out of `wall_types` binds no wall ligand |
| Obstacle ligands with three times the off rate | bound count 0.62 of the wall's against 0.60 from the rates |
| Wall and obstacle ligands both in reach, k_on 0.02 and 0.01 | bonds split 1.98 to 1 |
| `max_bonds_per_receptor=3` | receptors reach 3 bonds and never more; no ligand exceeds its limit |
| Ligands per area on obstacle surfaces | 0.99 to 1.02 of the area on spheres of radius 6 and 9 and on cylinders, 1.00 on a box, 0.95 on a triangular prism (sharp corners) |
| A cell settling on a box obstacle coated with ligands | bonds form, all of them to the obstacle |
| Sphere against a capsule, gap 0.6 | contact force within 0.06% and squeeze film within 0.1% of the same sphere meshed with 10,242 vertices; normal forces give no torque, sliding friction gives the sphere the torque R F_t |
| A sphere driven into a free capsule | the capsule is pushed along without touching it (smallest gap above 0.1), and the sphere feels it push back |

The rest of the port (`tests/v30/test_interactions.cpp`, `tests/python/test_v30_dimension.py`):

| Case | Result |
| --- | --- |
| Hookean springs on a regular lattice | shear modulus 0.99995 `k_stretch`, area modulus 2.00000 `k_stretch` |
| Hookean forces against finite differences, distorted red-cell mesh | 4.2e-8 relative |
| Hookean sphere mesh inflated by 0.2% | area modulus / (2 `k_stretch`) = 1.0069 at 2,562 vertices |
| Hookean capsule against neo-Hookean of the same modulus in shear | the same steady deformation within 10% |
| Edge dashpots on a lattice sheared at a steady rate | shear stress exactly 2 eta_m times the strain rate |
| Sphere mesh inflated at a steady rate | viscous tension 1.0099 x 2 eta_m times the area strain rate; no net force |
| Capsule in shear with eta_m = 2 against none | deforms more slowly at first, ends at about the same shape |
| Sphere-sphere and sphere-wall contact at gaps 0.3, 0.6 and 1.0 | within 0.02% of the same law summed over a sphere meshed with 10,242 vertices |
| Heavy sphere settling onto the wall | comes to rest at the gap where the contact force holds its buoyant weight (within 0.04 lattice units), never closer |
| Two spheres pushed together | stop short of touching; equal and opposite contact forces |
| Red cells generated at a volume fraction of 0.08 | the count that fills 0.08 of the region; no two enclosing spheres closer than the gap, also across periodic faces; clear of the walls; orientations spread over all directions |
| Asking for more particles than fit | a warning with the number placed; the lattice fill places at least as many as random addition |

**Not checked against.** The measured Mills et al. 2004 points: they are
only in the paper's figures; the comparison above is with the model they
fitted to them. Two-capsule trajectories against Lac et al. 2007: their
values are only in figures too.

**Small-Ca angle and inertia.** The lean from 45 degrees is sensitive to
the Reynolds number: at Re 0.1 (radius 6) it is a quarter smaller than at Re
0.027. Check the angle at Re below about 0.03.
