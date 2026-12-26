# Tutorial 5: quasi-2D (Hele-Shaw) mode (v2.0)

Experiments on droplets, bubbles or gel discs between two plates are
quasi-2D: the plates add strong friction to the flow, and each particle is
a 3D body held off the plates by thin lubricating films. SoftFlow v2.0
switches the flow on with one line, and you describe each particle type by
its 3D thickness and films. Every other feature (contact, adhesion, clog
monitor, dimensionless groups, manifest) adapts automatically.

```python
sim.quasi2d(gap=12)                                   # plate separation H
sim.particle_type("cell", model="skalak", G_s=0.03,   # 3D shell modulus
                  thickness=10, film=1.0)             # b = 10, films of 1 to each plate
```

With a thickness, the particle's moduli, density and forces are 3D values;
SoftFlow maps them to the depth-averaged model (lubrication theory of the
two films, docs/quasi2d.md section 1). Check what you get:

```python
g = sim.groups()
g["beta"], g["film_bottom"], g["depth"]   # b/H, h1, effective depth D
g["speed_ratio_theory"]                   # free-disc speed / Darcy speed (R >> H)
```

For thickness 10 in a gap of 12 the theory gives 0.65: a squeezed particle
lags the fluid. A thin particle (thickness 6, films 3) outruns the mean flow
(1.2), because it sits at mid-gap where the Poiseuille profile is fastest.

Details of the model and its validation: [docs/quasi2d.md](../quasi2d.md).

## 1. A throat between plates

```bash
PYTHONPATH=build/python OMP_NUM_THREADS=4 python validation/v12_clog_demo.py --quasi2d 12 --aperture 2.2
```

| 2D, w/d = 1.7 | Quasi-2D, gap = d, w/d = 2.2 |
|:---:|:---:|
| ![2D](../media/v12_clog_snapshot_clogged.png) | ![Quasi-2D](../media/v20_clog_q2d_snapshot_clogged.png) |

What changed in the script: `quasi2d(gap=12)`, 3D cells
(`thickness=10, film=1.0`), a lower viscosity (`tau=0.6`) and a larger
force (`1e-5`). Between plates the same
sticky capsules clog the 1.7 d throat for good (no passages in 80,000
steps), so the demo uses w/d = 2.2. The plate friction slows
the flow (mean u ~ f h^2 / 12 mu), so a larger force is needed for the same
speed; check that `groups()["compressibility"]` stays below 0.01.

`groups()` now also reports `gap`, `brinkman_length` (h / sqrt 12, the
distance over which walls and particles disturb the flow), `kappa` (friction
rate per step), `gap_over_d` and `Re_gap`.

## 2. A tilted hopper of buoyant, sticky droplets

Script: [`scripts/t05_quasi2d_hopper.py`](scripts/t05_quasi2d_hopper.py),
modelled on the cohesive-droplet hopper of Hoggarth et al. (2025).

```python
sim.obstacle("polygon", vertices=[...])          # 45-degree hopper walls
sim.quasi2d(gap=12)
sim.tilted_gravity(g=1e-3, tilt_deg=10, direction="-x", target="capsules")
sim.particle_type("drop", model="skalak", G_s=0.15, density=0.8, thickness=10, film=1.0)
sim.clog_monitor(throat_x=200, throat_y=(y0, y1), surfaces=(0, 1),
                 criterion="passages", declog="gravity", declog_strength=-1.0)
```

- `tilted_gravity` gives the in-plane gravity g sin(theta) of a tilted
  cell. With `target="capsules"` only the particles feel it, through the 3D
  buoyancy (rho_particle - rho_fluid) A b: light droplets move up the slope.
  The normal part g cos(theta) loads `plate_friction`, if you give one.
- `G_s` is a 3D shell modulus: the ring that SoftFlow solves gets
  G_s (b + 2R) / D, about 2 G_s for these pancakes. A membrane that is too
  stiff for the time step makes the run fail with a non-finite-node error,
  so halve a 2D value when you give it as a 3D one.
- There is no net fluid flux in a gravity-driven hopper, so the clog monitor
  uses the passage rule: an arch spanning the outlet and no passage for
  `clog_min_steps`. The declog pulse reverses gravity briefly.
- Polygon obstacles are full obstacles since v1.2 (contact, adhesion,
  clog-monitor surfaces).

The script runs 100,000 steps (about 8 minutes on 2 cores). In our run
(seed 3) 8 droplets passed the outlet and one clog formed. The softer
membrane lets the droplet area drift by 1-1.7 % late in the run (the
stability check warns); add `k_area=1.0` to `particle_type` to hold it
below 1 %. This example is a starting point. To compare with the experiment, the
cohesion must be calibrated as a force per length (the experiment uses
depletion attraction), and the outlet width scanned in units of the cohesive
length.

## 3. Units

The fluid in the lattice is per unit depth H: multiply a fluid force or a
flux by `gap` for 3D. Particle inputs are 3D when the type has a
`thickness`; SoftFlow divides particle forces by the effective depth D
(about (H + b)/2). This includes contact and bond forces, so `epsilon`,
`damping_normal`, `k_bond` and `F_crit` are 3D values: a contact as stiff as
in a 2D run needs `epsilon` times D. Get the bond inputs of a receptor site
from `pysoftflow.quasi2d.bond_params(...)`.

## 4. Check it yourself

```python
from pysoftflow import quasi2d as q2
q2.disc_speed_ratio(12, 1, 1)     # 0.645: thickness 10, films 1
q2.disc_dipole(12, 1, 1)          # dipole strength of the flow disturbance
q2.disc_mobility(12, 1, 1, R=6, mu=nu)   # speed per 3D force (tilted cell)
```

The validation against full 3D runs is in docs/quasi2d.md, section 5.
