# Tutorial 5: quasi-2D (Hele-Shaw) mode (v2.0)

Experiments on droplets, bubbles or gel discs between two plates are
quasi-2D: the plates add strong friction to the flow. SoftFlow v2.0 switches
this on with one line, and every other feature (capsules, contact, adhesion,
clog monitor, dimensionless groups, manifest) adapts automatically.

```python
sim.quasi2d(gap=12)                 # plate separation in lattice units
sim.quasi2d(gap=12, plate_film=1.0) # particles fill the gap: add plate-film drag
```

Details of the model and its validation: [docs/quasi2d.md](../quasi2d.md).

## 1. A throat between plates

```bash
PYTHONPATH=build/python OMP_NUM_THREADS=4 python validation/v12_clog_demo.py --quasi2d 12 --aperture 2.2
```

| 2D, w/d = 1.7 | Quasi-2D, gap = d, w/d = 2.2 |
|:---:|:---:|
| ![2D](../media/v12_clog_snapshot_clogged.png) | ![Quasi-2D](../media/v20_clog_q2d_snapshot_clogged.png) |

What changed in the script: `quasi2d(gap=12, plate_film=1.0)`, a lower
viscosity (`tau=0.6`) and a larger force (`1e-5`). Between plates the same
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
sim.quasi2d(gap=12, plate_film=1.0)
sim.tilted_gravity(g=1e-3, tilt_deg=10, direction="-x", target="capsules")
sim.particle_type("drop", model="skalak", G_s=0.3, density=0.8)
sim.clog_monitor(throat_x=200, throat_y=(y0, y1), surfaces=(0, 1),
                 criterion="passages", declog="gravity", declog_strength=-1.0)
```

- `tilted_gravity` gives the in-plane gravity g sin(theta) of a tilted
  cell. With `target="capsules"` only the particles feel it, through
  (rho_particle - rho_fluid): light droplets move up the slope.
- There is no net fluid flux in a gravity-driven hopper, so the clog monitor
  uses the passage rule: an arch spanning the outlet and no passage for
  `clog_min_steps`. The declog pulse reverses gravity briefly.
- Polygon obstacles are full obstacles since v1.2 (contact, adhesion,
  clog-monitor surfaces).

The droplets drift slowly (about 0.002 lattice units per step) and reach the
outlet after roughly 40,000 steps; the script runs 100,000 (about 15 minutes
on 4 cores). This example is a starting point. To compare with the experiment, the
cohesion must be calibrated as a force per length (the experiment uses
depletion attraction), and the outlet width scanned in units of the cohesive
length.

## 3. Units

Forces in SoftFlow are per unit depth. In quasi-2D the depth is the gap:
multiply by `gap` for the 3D force on a particle, and multiply a flux by
`gap` for the volume flux.
