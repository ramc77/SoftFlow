# Quasi-2D (Hele-Shaw) mode with 3D particles (SoftFlow v2.0)

Droplets, gel discs, cells and capsules are often studied between two plates
a small distance H apart: Hele-Shaw cells, flat microfluidic chips, tilted
hoppers. A plain 2D simulation describes infinitely long cylinders, which
is a different system. SoftFlow v2.0 solves the **gap-averaged flow between
the plates**, and treats every particle as a **3D body of thickness b in
the gap**, held off the plates by two lubricating films. All particle
inputs are 3D: thickness, films, shell moduli, density, bond properties.

```python
sim.quasi2d(gap=12)                                       # plates H = 12 apart
sim.particle_type("disc", model="neo_hookean", G_s=0.02,  # 3D shell modulus
                  thickness=9, film=1.5)                  # b = 9, two films of 1.5
```

The particle then lags (or outruns) the fluid by the right amount, creates
the dipolar flow disturbance of a confined particle, and feels its 3D
weight, contacts and bonds, without any per-depth conversion by hand.

| | |
|:---:|:---:|
| ![Free disc speed](media/v20_disc_speed.svg) | ![Microfluidic crystal phonons](media/v20_crystal_dispersion.svg) |
| Free disc speed: lubrication theory, full 3D runs and SoftFlow | Phonons of a 1D crystal of confined discs |

---

## 1. Model

### 1.1 Fluid: Brinkman-Hele-Shaw

Averaging the Stokes-Navier equations over the parabolic (Poiseuille)
profile across the gap gives the Brinkman-Hele-Shaw equation for the
depth-averaged velocity **u** (Gondret & Rabaud 1997):

    rho (du/dt + 6/5 (u . grad) u) = -grad p + mu lap u - (12 mu / H^2) u + f      (1)

- **Plate friction** 12 mu / H^2 u. Far from walls and particles this is
  Darcy flow, u = -(H^2 / 12 mu) grad p. Within the Brinkman length
  H / sqrt(12) of a side wall or post the in-plane viscous term matters.
  Validated against full 3D runs of post arrays (section 5).
- **Gap inertia.** The profile makes the advective term 6/5 larger than
  in 2D (`gap_inertia=True`, outside particle footprints).
- **Implicit friction.** The friction rate can exceed 1 per step for small
  gaps; it is implicit in the Guo forcing and stable for any value.

### 1.2 Particles: lubricated 3D columns

A particle is a disc-like body (pancake droplet, gel disc, flattened
cell, capsule) of thickness b, separated from the bottom plate by a film
h1 and from the top plate by a film h2 (h1 + b + h2 = H). It moves in the
plane at velocity **U**. Lubrication theory of the films, with the pressure
p(x, y) uniform across the gap, gives per unit footprint area:

    plate drag on the particle:   -mu (1/h1 + 1/h2) U                              (2)
    pressure force on it:         -(b + (h1 + h2)/2) grad p = -d_eff grad p,       (3)
                                   d_eff = (H + b)/2
    column volume flux:            d_eff U - ((h1^3 + h2^3) / (12 mu)) grad p      (4)

(2) is the Couette shear of the two films (the friction coefficient
2 mu / h of Uspal, Eral & Doyle 2013 for symmetric films); (3) collects
the pressure on the rim (height b) and the share of the films' pressure
load that their Poiseuille shear passes to the particle (half of each
film); (4) is the particle and the Couette part of the films plus the
Poiseuille leakage through the films.

The lattice carries the depth-averaged velocity u_bar = flux / H.
Eliminating grad p between (4) and the force balance of the particle,
d_eff (-grad p) - mu (1/h1 + 1/h2) U + F_3D / A = 0, gives an exact
lattice form of lubrication theory:

    footprint friction rate     kappa_in = nu H / (z d_eff D)                       (5)
    particle forces             F_lattice = F_3D / D                                (6)
    particle velocity           U = (H / D) u_bar + (K / d_eff) F_lattice / A       (7)

with z = h1 h2 / (h1 + h2), K = (h1^3 + h2^3) / (12 mu) and the effective
depth D = d_eff + (h1^3 + h2^3) / (12 z d_eff). So inside a footprint the
lattice gets the friction of the films instead of 12 nu / H^2, every force
on the particle (contacts, bonds, gravity, plate friction) is a 3D force
divided by D, and the particle moves at H / D times the depth-averaged
velocity of its footprint, plus the extra slip that the film leakage
allows under a net external force. The input power F_3D . U equals the
power the depth-averaged fluid receives plus the leakage dissipation, so
the mapping conserves energy.

For a free disc (R >> H) in a uniform Darcy flow u_inf, (1)-(7) give

    U / u_inf = 24 H z d_eff / (H^3 + 12 z d_eff^2 + h1^3 + h2^3)                    (8)

with the right limits: **3/2** for a vanishing sheet at mid-gap (it moves
with the centre-line velocity), **~24 z / H -> 0** when the films vanish
(a particle that fills the gap is held by its films), and the dipolar
disturbance

    phi_d = zeta R^2 (u_inf . r) / r^2,   zeta = (H - kM) / (H + kM),               (9)
    k = 12 mu / H^2,   M = (d_eff^2 z + (h1^3 + h2^3)/12) / mu

(z = h1 h2 / (h1 + h2), so 24 z / H = 12 h / H for two films h).
zeta = 1 for a fixed post and 0 <= zeta <= 1 for any column that fits the
gap. zeta = 1 - u_d / u_inf, the form used by Beatus, Tlusty & Bar-Ziv
2006 for a squeezed droplet, is a special case: a disc can outrun the Darcy
flow and still have zeta > 0 (b = H/2 with films H/4: U/u_inf = 1.2,
zeta = 1/15). These formulas
are in `pysoftflow.quasi2d` (`disc_speed_ratio`, `disc_dipole`,
`disc_mobility`), and `groups()["speed_ratio_theory"]` reports (8).

**How the membrane moves.** The rigid motion of a particle (translation
and rotation) is taken from the depth-averaged velocity of its footprint
interior, times H / D. Its deformation velocity comes from the
immersed-boundary interpolation at the nodes, also times H / D. (The
interpolated velocity at the rim itself mixes in the outer fluid, whose
tangential velocity jumps across the rim of a confined particle.)

**Footprints** are rasterised from the membrane polygon with sub-cell
coverage (`footprint_subrows`, default 4 sub-rows per row) every
`footprint_update_interval` steps (default 1). Overlapping footprints in
contact share their friction by coverage.

### 1.3 Materials in 3D units

When a particle type has a `thickness`, its material inputs are 3D:

| Input | 3D meaning | What SoftFlow uses |
|---|---|---|
| `k_stretch`, `G_s`, `eta_membrane` | surface moduli of the closed shell | ring modulus x (b + 2R) / D (`faces=True`), x b / D (`faces=False`) |
| `k_bend` | shell bending modulus | x b / D (in-plane bending of the rim band) |
| `density` | 3D density | buoyancy (rho_p - rho_f) A b g / D |
| contact, bond and gravity forces (`epsilon`, `damping_normal`, `tangential_stiffness`, `k_bond`, `F_crit`, ...) | 3D forces | / D |
| `k_area`, `k_perimeter`, `gamma_visc` | numerical parameters per unit depth | unchanged |

The stretch factor (b + 2R) / D is the energy equivalence for the
dominant (elliptical) in-plane deformation of a pancake shell: its two
faces (area pi R^2 each) and its rim band (height b) store an energy
proportional to (2 R + b), which a ring of modulus G_ring stores per
depth D. It is exact for small elliptical deformations of a thin pancake
and approximate for large ones. With `faces=False` only the rim band
counts (an open band or a cortex-like ring). `pysoftflow.quasi2d.ring_moduli`
gives the numbers.

**Bonds.** A 2D receptor site on the rim stands for n = sigma b s bonds
(sigma bonds per area, site spacing s). `pysoftflow.quasi2d.bond_params`
converts 3D bond stiffness and Bell force into the SoftFlow inputs
(k_bond = n k_3D, F_crit = n F_crit,3D); the solver divides the bond
force on a particle by D and uses the undivided force in the bond kinetics. The lumped site uses
equal load sharing.

**Contacts.** The contact law gives a 3D force per membrane node; each
particle receives it divided by its own D, so partners of different
thickness feel equal and opposite 3D forces. Up to v2.0.1 contact and bond
forces were not divided: multiply `epsilon`, `damping_normal`,
`tangential_stiffness`, `tangential_damping`, `k_bond`, `F_crit`, `F_catch`
and `F_slip` (and the wall and obstacle bond stiffnesses) by D to repeat an
older quasi-2D run. D is `pysoftflow.quasi2d.column(H, b, h1, h2)["depth"]`.
With the default `epsilon` contacts are now softer by the factor D, so
check that particles do not overlap.

### 1.4 Droplet films (Bretherton) and plate friction

- `film_model="bretherton"`: a pancake droplet of surface tension gamma
  moving at U carries films h = 0.643 (H/2) (3 Ca)^(2/3), Ca = mu U / gamma
  (Bretherton 1961; Park & Homsy 1984), recomputed every step from the
  particle speed; b = H - 2h. Valid for Ca below about 1e-2. The droplet's
  in-plane shape still comes from its membrane model; SoftFlow has no
  constant-tension interface model yet.
- `plate_friction=mu_p`: a particle heavier (or lighter) than the fluid
  that rests on a plate feels Coulomb friction mu_p |rho_p - rho_f| g_n A b,
  with g_n from `quasi2d(gravity_normal=...)` or `tilted_gravity()`. It is
  regularised below `plate_friction_velocity` (dynamic friction only).

### 1.5 Non-Newtonian fluids

The viscosity of a power-law or Carreau fluid follows the total shear rate:
the in-plane rate and, in quadrature, the rate across the gap, c(n) u / H.
The coefficient

    12 c^(n-1) = 2 (2 (2n + 1) / n)^n,     c(1) = exp(ln 6 - 1/3) = 4.30       (10)

makes the plate friction of a power-law fluid exact. For a Carreau fluid
both plateaus are exact and the crossover is approximate. Under a particle
the gap term is switched off, and its films keep the Newtonian viscosity
given by `tau` (not modelled: shear-thinning in the films).

---

## 2. Python API

```python
sim.quasi2d(gap, *, enabled=True, friction_coeff=12.0, gap_inertia=True,
            gravity_normal=0.0, footprint_update_interval=1,
            footprint_subrows=4, keep_2d_lubrication=False)
sim.particle_type(name, ..., thickness=None, film=None, film_bottom=None,
                  film_top=None, film_model="fixed", surface_tension=0.0,
                  film_min=0.02, faces=True, plate_friction=0.0)
sim.tilted_gravity(g, tilt_deg, direction="-y", target="capsules")
```

| Option | Default | Meaning |
|---|---|---|
| `gap` | (required) | Plate separation H, lattice units |
| `thickness` | None | Particle thickness b (3D); turns on the column model for the type |
| `film` | (H - b)/2 | Both films (symmetric) |
| `film_bottom`, `film_top` | | Asymmetric films h1, h2 (one is enough) |
| `film_model` | `"fixed"` | `"bretherton"`: speed-dependent droplet films |
| `faces` | True | Shell moduli include the two faces |
| `plate_friction` | 0 | Coulomb coefficient against the plate the particle rests on |
| `gravity_normal` | 0 | Gravity component normal to the plates (load of the plate friction) |

`tilted_gravity` sets the in-plane gravity g sin(theta) and, in quasi-2D,
the normal component g cos(theta).

`sim.groups()` adds `gap`, `brinkman_length`, `kappa`, `gap_over_d`,
`Re_gap = U H^2 / (nu d)` and, for the first particle with a thickness,
`thickness`, `beta = b / H`, `film_bottom`, `film_top`, `d_eff`, `depth`
(D), `velocity_scale` (H / D), `kappa_footprint` and `speed_ratio_theory`
(eq. 8).

Low-level API: `MembraneParams.q2d` (`Quasi2DParticleParams`) and
`Simulation.enable_quasi2d(gap, ...)`; `Simulation.footprintCoverage()`
returns the footprint coverage field.

**Particle types without a thickness** are treated as depth-averaged
capsules (2D per-depth inputs, plate friction everywhere) and print a
warning. Give `thickness` and the films per particle type for the 3D
column model.

---

## 3. Choosing parameters

- **Gap and films.** H >= 6 lattice units keeps the Brinkman length
  H / sqrt(12) >= 1.7. Films can be thinner than a lattice unit: they
  enter only through (5)-(7).
- **Particle size.** The column model is exact for R >> H; see section 5
  for the error at R = H and R = 2H against full 3D runs.
- **Driving force.** For the same speed quasi-2D needs a larger force,
  f ~ 12 mu U / H^2. Keep `groups()["compressibility"]` below 0.01.
- **Reynolds number.** In a Hele-Shaw cell inertia is set by
  `Re_gap = U H^2 / (nu d)`; keep it below ~1 unless inertia is wanted.

---

## 4. Units

Fluid forces in the lattice are per unit depth H (multiply a fluid force
or a flux by H for 3D). Particle forces are 3D forces divided by D; the
3D inputs you give (moduli, densities, bonds) are converted for you.
`sim.units(...)` converts lattice values to SI as in 2D.

---

## 5. Validation

Scripts: `validation/v20_thinslab/` (an independent D3Q19 TRT solver for
full 3D thin-slab runs, the matching SoftFlow drivers, and
`analyse.py`), `validation/v20_quasi2d.py` and `tests/v20/`. The 3D
solver puts the plates exactly half-way between nodes (TRT, Lambda = 3/16;
plane Poiseuille flow exact to 1e-11 for any number of nodes, also for a
film one node thick). Each 3D free-disc speed comes from two fixed-disc
runs (applied pressure gradient; disc translating through fluid at rest),
combined by linearity.

All runs: tau = 1, Stokes regime, periodic boxes 6 R wide (discs, posts)
unless stated. U/u_D is the particle speed over the Darcy speed of the
drive; "theory R>>H" is eq. (8). The quasi-2D runs use the same voxel disc
area as the 3D runs.

| Check | Result |
|---|---|
| Free disc, R/H = 1, films 3/3 (b/H = 0.50) | U/u_D: 3D 1.233, SoftFlow 1.229 (-0.4 %), theory R>>H 1.200; sedimentation mobility -2.6 % |
| Free disc, R/H = 1, films 2/2 (b/H = 0.67) | U/u_D: 3D 1.025, SoftFlow 1.042 (+1.6 %), theory R>>H 0.978; sedimentation mobility -2.5 % |
| Free disc, R/H = 1, films 1/1 (b/H = 0.83) | U/u_D: 3D 0.709, SoftFlow 0.753 (+6.2 %), theory R>>H 0.645; sedimentation mobility +0.7 % |
| Free disc, R/H = 1, films 1/3 (b/H = 0.67) | U/u_D: 3D 0.875, SoftFlow 0.910 (+4.0 %), theory R>>H 0.813; sedimentation mobility +0.2 % |
| Free disc, R/H = 2, films 3/3 (b/H = 0.50) | U/u_D: 3D 1.216, SoftFlow 1.214 (-0.1 %), theory R>>H 1.200; sedimentation mobility -1.6 % |
| Free disc, R/H = 2, films 2/2 (b/H = 0.67) | U/u_D: 3D 0.999, SoftFlow 1.010 (+1.1 %), theory R>>H 0.978; sedimentation mobility -1.2 % |
| Free disc, R/H = 2, films 1/1 (b/H = 0.83) | U/u_D: 3D 0.671, SoftFlow 0.696 (+3.7 %), theory R>>H 0.645; sedimentation mobility +0.7 % |
| Free disc, R/H = 2, films 1/3 (b/H = 0.67) | U/u_D: 3D 0.839, SoftFlow 0.859 (+2.5 %), theory R>>H 0.813; sedimentation mobility +0.3 % |
| Free disc, R/H = 3, films 1/1 (b/H = 0.83) | U/u_D: 3D 0.656, SoftFlow 0.674 (+2.6 %), theory R>>H 0.645; sedimentation mobility +0.5 % |
| Post array, R/H = 0.5 | permeability 3D 0.6295, SoftFlow 0.6489 (+3.1 %) |
| Post array, R/H = 1 | permeability 3D 0.7389, SoftFlow 0.7482 (+1.3 %) |
| Post array, R/H = 2 | permeability 3D 0.7905, SoftFlow 0.7949 (+0.6 %) |
| 3D reference at twice the resolution (R = H, films H/12) | U/u_D 0.7093 -> 0.7034 (-0.8 %) |
| Pair, axial, s/R = 2.5 | U_pair/U_single - 1: SoftFlow -7.12 %, point-dipole theory -6.67 % |
| Pair, axial, s/R = 3 | U_pair/U_single - 1: SoftFlow -5.26 %, point-dipole theory -4.71 % |
| Pair, axial, s/R = 4 | U_pair/U_single - 1: SoftFlow -3.12 %, point-dipole theory -2.80 % |
| Pair, axial, s/R = 6 | U_pair/U_single - 1: SoftFlow -1.58 %, point-dipole theory -1.54 % |
| Pair, lateral, s/R = 2.5 | U_pair/U_single - 1: SoftFlow +6.04 %, point-dipole theory +6.53 % |
| Pair, lateral, s/R = 3 | U_pair/U_single - 1: SoftFlow +4.82 %, point-dipole theory +4.58 % |
| Pair, lateral, s/R = 4 | U_pair/U_single - 1: SoftFlow +3.14 %, point-dipole theory +2.72 % |
| Pair, lateral, s/R = 6 | U_pair/U_single - 1: SoftFlow +2.34 %, point-dipole theory +1.79 % |
| Dipole strength zeta (H = 6, films 0.5, R = 2H) | fitted 0.410, theory (9) 0.407 |
| Crystal a = 3R, long_m1 | omega SoftFlow -1.08e-05, theory -1.14e-05 (-6 %); amplitude growth rate 5.3e-06 per step |
| Crystal a = 3R, long_m2 | omega SoftFlow -1.14e-05, theory -1.53e-05 (-26 %); amplitude growth rate 1.6e-05 per step |
| Crystal a = 3R, trans_m1 | omega SoftFlow 2.59e-05, theory 1.95e-05 (+33 %); amplitude growth rate -4.4e-06 per step |
| Crystal a = 3R, trans_m2 | omega SoftFlow 3.81e-05, theory 2.17e-05 (+76 %); amplitude growth rate -1.9e-05 per step |

| | |
|:---:|:---:|
| ![Post arrays](media/v20_post_permeability.svg) | ![Pairs](media/v20_pair_interaction.svg) |
| Post arrays: Brinkman-Hele-Shaw vs 3D | Pair interactions vs point-dipole theory |
| ![Film sweep](media/v20_film_speed.svg) | ![Brinkman profiles](media/v20_brinkman_profiles.svg) |
| Free disc (R = 4H) vs eq. (8), all film thicknesses | Channel profiles vs the Brinkman solution |

What this shows:

- **Fluid.** Darcy flow is exact; Brinkman side-wall profiles are within
  0.09 % for H = 10; post arrays (full-height cylinders) match full 3D runs
  within 3.1 % at R = H/2, 1.3 % at R = H and 0.6 % at R = 2H.
- **Particles.** The free-disc speed and the sedimentation mobility match
  full 3D runs within 2.6 % for films of H/6 or more at any R/H tested.
  For thin films (H/12), SoftFlow is faster than 3D by 6 % at R = H,
  3.7 % at R = 2H and 2.6 % at R = 3H (falling about as H/R): the 3D rim layer slows a
  squeezed particle less than the Brinkman term does. The 3D reference
  itself changes by 0.8 % at twice the resolution. At R = 4H the free-disc
  speed follows eq. (8) over all film thicknesses, from 3/2 (sheet at
  mid-gap) to the squeezed limit, within 3.5 % for films of H/8 or more
  (10 % at H/32; the box is periodic and R/H finite).
- **Interactions.** The dipole strength of a free disc is within 1 % of
  eq. (9). Pairs reproduce the point-dipole theory (with the periodic
  back-flow correction) within 0.6 % of their speed at separations of
  2.5-6 R, axial pairs slowing down and lateral pairs speeding up.
- **Microfluidic crystal** (8 discs, spacing 3 R, channel 6 R). As in
  Beatus et al., longitudinal waves travel upstream and transverse waves
  downstream. The long-wave longitudinal frequency is within 6 % of the
  point-dipole theory; shorter and transverse waves differ by 26-76 %, and
  the amplitudes slowly grow (longitudinal) or decay (transverse), which
  the leading-order point-dipole theory does not contain. At a = 3R the
  finite size of the discs is not small ((R/a)^2 = 0.11); a quantitative
  test needs a = 5-6 R (longer runs).

---

## 6. What is not modelled

- **Non-disc shapes across the gap.** A sphere smaller than the gap has a
  film thickness that varies over its footprint; the column model takes
  uniform films. Spheres need an equivalent-disc calibration (not provided).
- **Rim layer at R ~ H.** Within about H of the rim the 3D flow is not a
  lubrication flow; this sets the error at R ~ H in section 5.
- **Out-of-plane motion.** Particles keep their films; they do not migrate
  across the gap, tilt or touch a plate (use `plate_friction` for
  particles resting on a plate).
- **Particle-particle lubrication.** The gap flow screens the 2D squeeze
  film, so the 2D-cylinder law is off; contacts are the usual repulsion and
  friction (3D forces / D).
- **Interfaces.** Droplets need a membrane model for their in-plane shape;
  meniscus forces and Marangoni effects are not included.
- **Uniform gap.** A varying gap H(x, y) is not supported yet.

## References

- P. Gondret, M. Rabaud, Shear instability of two-fluid parallel flow in a
  Hele-Shaw cell, Phys. Fluids 9, 3267 (1997).
- M. Nagel, P.-T. Brun, H. Berthet, A. Lindner, F. Gallaire, C. Duprat,
  Oscillations of confined fibres transported in microchannels,
  J. Fluid Mech. 835, 444 (2018).
- W. E. Uspal, H. B. Eral, P. S. Doyle, Engineering particle trajectories
  in microfluidic flows using particle shape, Nat. Commun. 4, 2666 (2013).
- T. Beatus, T. Tlusty, R. Bar-Ziv, Phonons in a one-dimensional
  microfluidic crystal, Nature Phys. 2, 743 (2006).
- F. P. Bretherton, The motion of long bubbles in tubes, J. Fluid Mech.
  10, 166 (1961).
- C.-W. Park, G. M. Homsy, Two-phase displacement in Hele Shaw cells:
  theory, J. Fluid Mech. 139, 291 (1984).
- I. Ginzburg, F. Verhaeghe, D. d'Humieres, Two-relaxation-time lattice
  Boltzmann scheme, Commun. Comput. Phys. 3, 427 (2008).
- A. J. C. Ladd, Numerical simulations of particulate suspensions via a
  discretized Boltzmann equation, J. Fluid Mech. 271, 285 (1994).
- Z. Guo, C. Zheng, B. Shi, Discrete lattice effects on the forcing term in
  the lattice Boltzmann method, Phys. Rev. E 65, 046308 (2002).
