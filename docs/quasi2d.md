# Quasi-2D (Hele-Shaw) mode (SoftFlow v2.0)

Many clogging and droplet experiments are done between two plates a small
distance h apart: Hele-Shaw cells, flat microfluidic chips, tilted hoppers of
oil droplets. A plain 2D simulation describes infinitely long cylinders, not
this geometry. SoftFlow v2.0 solves the **gap-averaged flow between the
plates** with one switch:

```python
sim.quasi2d(gap=12)          # plate separation h in lattice units
```

Everything else follows automatically: the plate friction acts on all fluid,
inside and outside the capsules (also with a viscosity contrast), the clog
monitor's particle-free baseline includes it, `groups()` reports the
quasi-2D numbers, the manifest records the settings, and the 2D-cylinder
lubrication law is switched off (it does not hold between plates).

| | |
|:---:|:---:|
| ![Quasi-2D clog demo](media/v20_clog_q2d.gif) | ![Brinkman profiles](media/v20_brinkman_profiles.svg) |
| Throat w/d = 2.2 between plates h = d apart | Channel profiles vs the Brinkman solution |

---

## 1. Model

Averaging the Stokes-Navier equations over a parabolic (Poiseuille) profile
across the gap gives the Brinkman-Hele-Shaw equation for the depth-averaged
velocity **u** (Gondret & Rabaud, Phys. Fluids 9, 3267, 1997; the same
Brinkman form is used for confined particles by Nagel et al., J. Fluid Mech.
835, 444, 2018, and Cappello et al., 2018):

    rho (du/dt + 6/5 (u . grad) u) = -grad p + mu lap u - c_f mu / h^2 u + f

- **Plate friction** `c_f mu / h^2 u`, with `c_f = 12` for the parabolic
  profile. Far from side walls and particles this gives Darcy flow,
  u = f h^2 / (12 mu). Near walls the in-plane viscous term matters over the
  Brinkman length h / sqrt(12).
- **Gap inertia.** The profile makes the advective term 6/5 larger than in
  2D. SoftFlow adds the extra 1/5 as an explicit force
  -(1/5) rho (u . grad) u (`gap_inertia=True`).
- **Implicit friction.** The friction rate kappa = c_f nu / h^2 can exceed 1
  per step for small gaps. It is applied implicitly inside the Guo forcing:
  the velocity used in the equilibrium is u = u* / (1 + kappa/2), and after
  streaming u = (u_c + kappa u_f / 2) / (1 + kappa/2). This is stable for
  any kappa (tested up to kappa ~ 2) and exact for steady Darcy flow.
- **Particle-plate films (optional).** When particles fill the gap (droplets
  or gels squeezed by the plates), a thin lubricating film of thickness
  h_film sits between particle and each plate. Each film exerts the Couette
  drag mu v / h_film per unit area. This is the thin-film limit of the gap
  friction 2 mu U q' A with q' = 6 / (H (1 - beta^3)), beta = particle
  thickness / H, of Nagel et al. (2018): for 1 - beta << 1, q' -> 1/h_film. In the per-depth variables
  the force on a membrane node is F_i = -(2 mu / (h_film h)) (A / N) v_i.
  Switch it on with `plate_film=h_film`.

### Units

All forces in SoftFlow 2D are per unit depth. In quasi-2D the depth is the
gap: multiply a force by h to get the 3D force on a particle, and a flux by
h to get the volume flux. Membrane moduli are in-plane tensions (force per
length) as in 2D.

---

## 2. Python API

```python
sim.quasi2d(gap, *, enabled=True, friction_coeff=12.0, gap_inertia=True,
            plate_film=0.0, keep_2d_lubrication=False)
sim.tilted_gravity(g, tilt_deg, direction="-y", target="capsules")
```

| Option | Default | Meaning |
|---|---|---|
| `gap` | (required) | Plate separation h, lattice units |
| `friction_coeff` | 12 | c_f; 12 = parabolic gap profile |
| `gap_inertia` | True | Add the 6/5 inertia factor |
| `plate_film` | 0 | Film thickness h_film for squeezed particles (0 = off) |
| `keep_2d_lubrication` | False | Keep the 2D-cylinder squeeze-film law |

`tilted_gravity` sets the in-plane gravity of a cell tilted by `tilt_deg`:
|g_plane| = g sin(theta), acting on the particle-fluid density difference.
This is the drive of the cohesive-droplet hopper of Hoggarth et al.

The low-level class API has the same switch:

```python
from pysoftflow.simulation import Simulation
sim = Simulation(nx=320, ny=96)
sim.enable_quasi2d(gap=12, plate_film=1.0)
```

`sim.groups()` adds `gap`, `brinkman_length`, `kappa`, `gap_over_d` and
`Re_gap = U h^2 / (nu d)` (the reduced Reynolds number that sets inertia in
a Hele-Shaw cell).

---

## 3. Choosing parameters

- **Driving force.** For the same speed, quasi-2D needs a larger force,
  f ~ 12 mu U / h^2. The pressure drop across a clog is about f Lx, so keep
  3 f Lx / rho0 below 0.01 (`groups()["compressibility"]`). A lower
  viscosity (tau closer to 0.5) helps: in the clog demo tau = 0.6 with
  h = 12 gives U_throat ~ 0.01 at f = 1e-5.
- **Gap vs particle size.** h/d ~ 1 for droplets or discs that touch both
  plates (use `plate_film`); h/d > 1 for particles that float between the
  plates.
- **Resolution.** The Brinkman boundary layer h/sqrt(12) should span at least
  2-3 lattice units (h >= 8) for side-wall profiles to be accurate (error
  0.5 % at h = 4, 0.09 % at h = 10).

---

## 4. Validation

`validation/v20_quasi2d.py` and `tests/v20/test_quasi2d.cpp`:

| Check | Result |
|---|---|
| Darcy flow u = f h^2 / (12 mu), BGK and MRT, tau = 0.7 and 1.3, h = 3 and 8 | relative error ~1e-11 |
| Brinkman channel profile, h = 4, 10, 20, 40 | max relative error 4.9e-3, 8.8e-4, 2.5e-4, 1.3e-4 |
| Spin-down of a uniform flow, u(t) = u0 exp(-kappa t) | within 8e-4, monotonic at kappa ~ 1.9 |
| Squeezed capsule with plate films, speed ratio vs h_film | 0.50, 0.67, 0.80, 0.89, 0.94, 0.97 for h_film = 0.25 ... 8 (1.0 without films) |

![Plate-film drag](media/v20_plate_film.svg)

---

## 5. Limits

- The model assumes a parabolic profile across the gap. It is accurate when
  in-plane lengths are larger than h; within about h of a particle or wall
  edge the true 3D flow differs.
- A particle thinner than the gap that sits at mid-plane moves faster than the
  depth-averaged fluid. That effect is not modelled: capsules follow the
  depth-averaged velocity (or lag it, with `plate_film`).
- Particle-particle contacts and adhesion stay 2D (per unit depth), and the
  meniscus forces of real droplets are not included.
- The gap is uniform. A varying gap h(x, y) (for example a tapered cell) is
  not yet supported.

## References

- P. Gondret, M. Rabaud, Shear instability of two-fluid parallel flow in a
  Hele-Shaw cell, Phys. Fluids 9, 3267 (1997).
- M. Nagel, P.-T. Brun, H. Berthet, A. Lindner, F. Gallaire, C. Duprat,
  Oscillations of confined fibres transported in microchannels,
  J. Fluid Mech. 835, 444 (2018), arXiv:1805.00267.
- J. Cappello, M. Bechert, C. Duprat, O. du Roure, F. Gallaire, A. Lindner,
  Transport of flexible fibers in confined microchannels, arXiv:1807.05158 (2018).
- J. Hoggarth et al., arXiv:2512.21410 (2025), cohesive droplets in a tilted
  quasi-2D hopper.
