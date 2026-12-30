# SoftFlow 3D, stage 5: scalars, fluid options, data files, checkpoints, monitoring, two phases, rigid ellipsoids

Stage 5 brings to 3D the 2D commands that still raised `NotAvailableIn3D`
after stage 4. They are the same calls as in 2D; the v2.x 2D engine is
untouched and its results stay bit for bit those of v2.0.3 (11 golden cases),
and stage 1 to 4 3D results are unchanged.

```python
import numpy as np
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
sim.domain(96, 42, 42, dim=3)
sim.boundary(x="periodic", y="wall", z="wall")
sim.fluid(tau=0.9, collision="mrt")                  # walls half-way for every tau
sim.body_force(2e-6, 0, 0)
sim.particle_type("drug", is_rigid=True, density=1.2)
sim.particle_type("cell", model="neo_hookean", G_s=0.02)
sim.particle("drug", center=(20, 21, 21), radius=4)
sim.region("box", x=(40, 90))
sim.generate("cell", count=12, region="box", radius=5)
sim.gravity(0, 0, apply_to="all", gz=-5e-6)          # rho g on the fluid too
sim.scalar_transport(diffusivity=0.05, n_species=2, initial_concentration=[0.0, 0.1])
sim.scalar_source("drug", k_leach=0.01, C_eq=1.0, M_p_initial=50.0)
sim.scalar_source("cell", k_adsorb=0.01, k_desorb=0.002)
sim.clog_monitor(throat_x=60, throat_y=(10, 30), surfaces=(-1, -2))
sim.metrics(interval=1000)
sim.stability()
sim.data_output(interval=500)
sim.output("vtk", directory="out", interval=2000)
sim.checkpoint(interval=10000)
sim.warmup(steps=2000, ramp_steps=1000)
sim.run(50000)
```

| Input | 3D meaning |
| --- | --- |
| `scalar_transport(enabled, diffusivity, n_species, initial_concentration, inlet_concentration, periodic_y)` | D3Q7 advection-diffusion on the fluid's lattice, tau_s = 4 D + 1/2, BGK with the same non-negativity limiter as 2D; per-species lists allowed. The scalar uses the fluid's boundaries: periodic faces wrap, walls and solid nodes are no-flux (bounce-back), the x inlet holds `inlet_concentration`, the outlet is zero-gradient. `periodic_y` must match the fluid |
| `scalar_source(type, release_rate, absorption_rate, k_leach, C_eq, M_p_initial, k_adsorb, k_desorb, Gamma_max)` | on capsules (per vertex area) and rigid spheres (about one surface point per unit area): constant release or absorption, first-order leaching k_leach (C_in - C_s) with C_in = C_eq M / M_p_initial for a finite reservoir, Langmuir adsorption dGamma/dt = k_a C_s (1 - Gamma/Gamma_max) - k_d Gamma. Rates are per unit area in 3D (per node in 2D). Exchange uses the 4-point kernel over fluid nodes; removal is capped by what the fluid holds and takes from every population in proportion, so no population turns negative. A type's source acts on every species and its reservoir is shared, as in 2D; Langmuir coverage is kept per species |
| `get_concentration(species)`, `get_scalar_exchange()` | the field on the user's grid (zero in wall layers); per particle, released, absorbed, reservoir left (-1 unlimited) and adsorbed now |
| `fluid(collision="mrt", mrt_lambda)` | multiple-relaxation-time collision on D3Q19 and D3Q27: orthogonal moments by Gram-Schmidt on the lattice velocities (the basis of d'Humieres et al., Phil. Trans. R. Soc. A 360, 437, 2002, for D3Q19), shear moments at 1/tau, odd moments at the rate of the magic parameter Lambda = 3/16 (default) as in TRT and 2D MRT, bulk 1.19 and other even moments 1.4 (the paper's values); Guo forcing in moment space |
| `gravity(gx, gy, apply_to="fluid" or "all", gz)` | rho g on every fluid node (and with "all" the particles' (rho_p - rho_f) V g, as in 2D). Along walled axes the fluid starts in its hydrostatic profile rho ~ exp(g x / c_s^2), the lattice's exact steady state |
| `fluid(inlet_density, outlet_density)` | a density (pressure) inlet plane at x = 0 (non-equilibrium extrapolation as the outlet); the pressure drop is (rho_in - rho_out) / 3 |
| `data_output(interval, trajectory, timeseries, positions, bonds, node_positions, velocity_field, format, directory)` | the 2D files with x, y, z columns: `trajectory.csv` (spheres and capsules, three Taylor deformations, volume, area, scalar exchange), `timeseries.csv`, `concentration_timeseries.csv`, `bond_timeseries.csv`, and at the end of a run `positions_final`, `node_positions`, `bonds_final`; `field_<step>.csv` snapshots. Columns in `python/pysoftflow/_data3d.py` |
| `save_checkpoint(file)`, `restart(file)`, `checkpoint(interval)` | everything that evolves: fluid populations and fields (local tau, force and viscosity fields, Shan-Chen force, free-surface cells), spheres, capsule vertices and viscous edge lengths, contact springs, adhesion bonds and the random-number state, scalar populations and particle book-keeping, the clog monitor (a `.clog.json` beside the file). After the same setup a restarted run matches an unbroken one bit for bit; a different setup is refused with the count that differs |
| `clog_monitor(throat_x, throat_y, surfaces, ..., throat_z)` and `clog_events()` | the 2D monitor and state machine: throat flux Q = sum of u_x over the aperture (y by z, z the whole depth by default) against the particle-free Q0, passages of particle centroids through the plane, arches of capsules and rigid spheres (contact within `contact_tol` or a cell-cell bond) touching both surfaces (-1/-2 the y walls, -3/-4 the z walls, k >= 0 obstacle k), clog events, declogging pulses of the body force and/or gravity, the `_events`, `_passages` and `_flux` files; phi_local is a volume fraction. Passages are counted every `interval` steps (exact while a particle moves less than half the box between counts) |
| `groups()` | the 2D dimensionless groups (Re and Ma at channel and throat, compressibility 3 abs(F) Lx / rho0, Ca with the capsules' G_s, Da, Bell ratio, w/d) |
| `metrics(interval)`, `get_segregation_results()` | the 2D segregation metrics across the wall-normal axis (y if walled, else z): lateral distribution, margination and separation efficiency (15% of H at each wall), mixing entropy, cell-free layer from the membrane, deformation per type (Taylor D in the plane of x and the wall normal), velocity profiles, g(r) with spherical shells, bonded clusters; `metrics_<step>.csv` |
| `stability(max_mach, max_compressibility, abort_on_nan)` | warnings for Mach and compressibility; on the first non-finite value (checked every 100 steps) a `failure_dump_<step>.txt` and checkpoint, then `FloatingPointError`. The 3D immersed boundary always renormalises over fluid nodes, so `ibm_wall_renormalization=False` is refused |
| `warmup(steps, ramp_steps)` | as 2D: no body force or inlet flow, then a linear ramp |
| `fluid_phases(2, G, eos, T, a, b, R)` with `initial_density(rho)` | the single-component Shan-Chen pseudopotential, psi = 1 - exp(-rho) or Carnahan-Starling (Yuan & Schaefer 2006); walls, solids and open planes take the local psi (neutral wetting), as in 2D. `initial_density` takes an array on the user's grid or a function of (x, y, z); `fluid_pressure()` gives rho/3 + G psi^2 / 6 |
| `enable_free_surface(rho_atm, threshold)`, `set_empty_region(x, y, z)`, `liquid_mass()`, `fill_fraction()` | mass-conserving free surface, the same in 2D and 3D (Koerner et al. 2005, doi:10.1007/s10955-005-8879-8): gas, interface and liquid nodes; an interface node exchanges mass through the populations crossing each link, gets the populations from the gas rebuilt with the gas at rest at rho_atm, turns liquid past (1 + threshold) rho or with no gas neighbour, gas below -threshold rho or with no liquid neighbour, the excess going to the neighbouring interface. Gas nodes hold no fluid |
| `fluid_fill("region", name)` | the free surface with liquid in the region and gas outside it (turns the free surface on) |
| `coupling("ibm", "one_way")` | the fluid carries the particles and feels nothing from them: capsule vertices move with the fluid, rigid particles at the rigid fit of the fluid velocity at their markers |
| `coupling("none", drag)`, `fluid(type="none")` | dry, overdamped particles: no fluid forces, a capsule vertex moves at F / (drag A) with A its area share, a rigid particle at U = F / (drag A) and Omega = J^-1 T / drag, J = sum A (abs(r)^2 1 - r r) over the surface. With `type="none"` the fluid is not stepped and gives no buoyancy |
| `particle_type(is_rigid=True, shape="ellipsoid", aspect_ratio=a or (a, b))` | a rigid ellipsoid a:1:1 (spheroid; a < 1 oblate) or a:b:1, with the volume of the sphere of the particle's radius. Markers on the ellipsoid retracted by the sphere rule for the radius of equal volume, at most `marker_spacing` apart where sparsest, each with its own area; Newton-Euler with the inertia tensor in the body frame (Euler's equations with the gyroscopic term) and the inner-fluid momentum of the ellipsoid; the orientation is a unit quaternion turned by the angular velocity each step |
| `particle(..., orientation=v or R)`, `particle_orientations()` | the direction of the first body axis (the one `aspect_ratio` stretches) or a rotation matrix whose columns are the body axes; `generate()` turns each ellipsoid at random. `particle_orientations()` gives each particle's first axis (for a capsule its longest principal axis). Sphere VTP files carry `axis` and `semi_axes` for glyphs |
| contact and lubrication of ellipsoids | with walls, rigid spheres, other ellipsoids and capsules: the gap along the line of centres between the supports of the two bodies (a lower bound of the true distance, so contact starts no later), the Derjaguin force with the Gaussian curvature radius at the contact points, the wall gap from the planes nearest the centre and the six axis tips; against capsule vertices the first-order distance (s - 1) / abs(grad s) of the ellipsoid's level set s. The lubrication impulse acts on the centres' normal velocity, as for spheres (the squeeze from the spin of a tumbling ellipsoid is not included) |
| `tilted_gravity(g, tilt_deg, direction, target)` | the tilted cell with its plates normal to z: |g| sin(tilt) along `direction` and -|g| cos(tilt) along z |

Still 2D only: quasi-2D (a 2D mode by design), the ML surrogate (it learns
the 2D engine's immersed-boundary forces; the 3D immersed boundary computes
them directly), rigid shapes other than spheres and ellipsoids (a rigid red
cell or outline), and the facade's accessors of 2D engine objects (`core`,
`params`, `field`, ...).

## Verification

| Test | Result |
| --- | --- |
| Gaussian at rest, D = 0.05 (`tests/v30/test_scalar3d.cpp`) | variance grows as 2 D t: 1.00000 on x and y; mass to 1e-15 |
| Gaussian in uniform flow U = 0.05 | centre moves 5.00000 in 100 steps; spread along the flow 0.99000 of 2 D t, the scheme's D (1 - (tau - 1/2) U^2 / D) exactly, across it 1.00000 |
| Walls, a solid block and a body force, 1000 steps | mass change 6e-16, no negative concentration |
| Inlet front, U = 0.05, D = 0.1, 2000 steps | within 0.0027 of C_in of the exact 1D solution |
| Constant release from a sphere | the fluid gains rate x area x steps to 1e-10 |
| Leaching from a finite reservoir | fluid + reservoir = M_p_initial to 1e-10 |
| Langmuir on a sphere | coverage 0.66101 against the equilibrium 0.66101 at the local C; fluid + adsorbed conserved to 6e-15 relative |
| Absorbing capsule, rate far above what the fluid holds | no negative concentration; fluid + absorbed conserved |
| MRT with every rate 1/tau (`test_fluid_options.cpp`) | BGK to 1e-16 (D3Q19) and 5e-16 (D3Q27) |
| Poiseuille between walls, tau = 0.6, 1, 2 | MRT within 2e-8 of the profile with walls half-way (D3Q19 and D3Q27); BGK off by 2e-3, 8e-4, 2.5e-2 |
| Closed column with gravity | d ln(rho)/dz = g / c_s^2 to 1e-7, no flow (2.5e-15) |
| Gravity against a body force at rho = 1 | the same channel flow to 1e-12 |
| Density inlet, rho 1.002 to 1.0 over 80 nodes | centre velocity 0.99995 (MRT) and 0.99877 (BGK) of Poiseuille's |
| A neutral sphere with gravity on fluid and particles (`test_v30_fluid_options.py`) | stays at rest (1e-14); a heavy one sinks at the speed it has with gravity on the particles only, within 0.2% |
| Restart with bonds, contact springs, MRT, gravity and scalar sources (`test_v30_checkpoint.py`) | bit for bit the unbroken run |
| Two fixed spheres bridging a channel (`test_v30_monitor.py`) | one arch of both, one clog event after `clog_min_steps`; a declogging pulse reverses the body force for `declog_steps` and restores it |
| Shan-Chen flat interface, G = -5.5 (`test_multiphase3d.cpp`) | coexistence 2.24853921 / 0.05683895 on D2Q9, D3Q19 and D3Q27 alike (to 8 digits); mass to 4e-12 |
| Laplace law, droplets of radius 10.1 and 13.2 | Delta p R / 2 the same within 2.1% (the interface is about 5 nodes wide) |
| Carnahan-Starling, T = 0.085 and 0.075 (a = 1, b = 4, R = 1) | density ratio 6.2 and 43.6; T = 0.065 from a step start is unstable at tau = 1 |
| Dam break with free surface (60 x 30 column 15 x 20, tau 0.8) | the front moves from x 14 to 28 in 1000 steps; the liquid mass stays 1200 to 6e-14 (the earlier wet-dry rule gained 24% in 2D and 3D). Column 20 x 20 in 80 x 40, tau 0.6: fronts at x 58 after 2000 steps in 2D and in 3D, mass to 2e-13 |
| Dry particles (`test_v30_coupling_modes.py`) | without fluid a sphere of density 2 falls at 2 R g / 3 to 1e-9 (a disc at 2 R g / 2 within 0.3%, the polygon's area); `coupling("none", drag=2)` gives a quarter of that (half the weight after buoyancy, twice the drag) |
| One-way coupling | the fluid with particles equals the fluid without them bit for bit, in 2D and 3D |

| Ellipsoid geometry (`tests/v30/test_ellipsoids.cpp`) | support and curvature radius exact; marker areas sum to the surface area within 4e-6 (6:3:2); distance estimate within 6% at 0.8 from the surface |
| An ellipsoid with three equal semi-axes in shear | spins at 0.9817 of gamma/2, the same as the sphere of that radius |
| Jeffery orbits in simple shear, Re_p 0.18 to 0.55 (`validation/3d/jeffery_orbit.py`) | half a turn against Jeffery's pi (r + 1/r) / gamma: 2:1 prolate (semi-axes 6, 3, 3) 0.992, 3:1 prolate (10.5, 3.5, 3.5) 0.991, 1:2 oblate (3, 6, 6) 0.987; the axis stays in the shear plane (out-of-plane component below 1.1e-4) |
| A thin 3:1 prolate (7.5, 2.5, 2.5) | half turn 0.914 of Jeffery's: it tumbles as a 2.67:1 body, so keep the thinnest semi-axis at 3 lattice units or more |
| Ellipsoids pushed onto a wall and together, contact on | smallest gaps 1.28 and 0.61 (r_cut 1.5), no overlap |
| Restart and OpenMP thread count | orientation and spin bit for bit |

Retracting each semi-axis by the sphere's retraction t made a 2:1 spheroid
tumble as a 2.2:1 one (about 6% slow), the same within 0.5% in a box 1.7
times larger and at half the shear rate, so it is not confinement or
inertia: the kernel thickens the tips more than the sides. Scaling the
markers by (R - t) / R, with R the radius of the sphere of equal volume,
keeps the aspect ratio and brings the three shapes above within 1.3% of
Jeffery.

The 3D velocity inlet started from rest keeps a standing pressure wave for a
long time: in a 60-node channel at tau = 0.8 and inlet speed 0.05 the
density along the axis still swings by 7 to 9% after 600 steps. A 600-step
`warmup(steps=0, ramp_steps=600)` cuts the swing to 0.5 to 2.3% over the
next 300 steps.

Speed: the 3D fluid kernel was made faster after stage 5, with the same results; see [performance.md](performance.md).
