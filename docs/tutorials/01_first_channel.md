# Tutorial 1: your first channel

Twelve capsules (six soft, six stiff) flow past a round pillar in a periodic
channel. You will set up the run, check the dimensionless numbers, and make
pictures and a movie without any plotting library.

![Capsules flowing past a pillar](../media/t01_channel.png)

## The script

[`scripts/t01_first_channel.py`](scripts/t01_first_channel.py):

```python
from pysoftflow import SoftFlowSimulation
from pysoftflow.quicklook import render_frame, write_png, frames_to_movie

sim = SoftFlowSimulation()
sim.domain(nx=240, ny=60)                     # lattice nodes
sim.boundary(x="periodic", y="wall")          # flow in x, walls at y = 0 and 60
sim.obstacle("circle", center=(120, 30), radius=8)
sim.fluid(tau=0.8)                            # nu = (tau - 1/2) / 3 = 0.1
sim.body_force(fx=5e-6)                       # drives the flow
sim.particle_type("soft", model="skalak", G_s=0.02)
sim.particle_type("stiff", model="skalak", G_s=0.2)
sim.region("left", x=(10, 100), y=(8, 52))
sim.generate("soft", count=6, region="left", radius=5.0, seed=1)
sim.generate("stiff", count=6, region="left", radius=5.0, seed=2)
sim.interaction("particle-particle", style="dem", damping_normal=0.2)
sim.seed(42)
sim.output(format="vtk", directory="out_t01", interval=2000)
sim.initialize()

for step in range(1, 20001):
    sim.step()
    if step % 200 == 0:
        write_png(render_frame(sim.core, scale=3, periodic_x=240), f"out_t01/frames/f_{step//200 - 1:04d}.png")
    if step == 2000:
        print(sim.groups())
frames_to_movie("out_t01/frames/f_%04d.png", "out_t01/movie.mp4", fps=20)
```

Run it (about 1 minute on 4 cores):

```bash
cd docs/tutorials/scripts
PYTHONPATH=../../../build/python:../../../python OMP_NUM_THREADS=4 python t01_first_channel.py
```

(With `pip install -e .` you do not need `PYTHONPATH`.)

## What each block does

| Call | Meaning |
|---|---|
| `domain(nx, ny)` | Grid size in lattice units (dx = 1) |
| `boundary(x="periodic", y="wall")` | Capsules leaving at the right come back at the left |
| `obstacle(...)` | Solid circle, rectangle (`p1`, `p2`) or polygon (`vertices`) |
| `fluid(tau)` | LBM relaxation time; kinematic viscosity nu = (tau - 0.5)/3 |
| `body_force(fx)` | Uniform force density driving the flow |
| `particle_type(...)` | Membrane model and moduli: `G_s` is the shear modulus |
| `generate(...)` | Place capsules at random without overlap |
| `interaction(...)` | Contact forces (repulsion, damping, friction) |
| `seed(n)` | One master seed for every random choice; same seed, same run |

## Check the numbers before a long run

`sim.groups()` reports what governs the physics, measured from the current
flow: `Re_channel`, `Ma_max` (keep below 0.05), `compressibility`
(3 f Lx / rho0, keep below 0.01), `Ca` (capillary number: viscous stress /
membrane stiffness), and more. Warnings are printed when a limit is crossed.

## Outputs

- `out_t01/frames/*.png` and `movie.mp4`: quick look. Colour is the fluid
  speed, grey is solid, capsules are coloured by type, red lines are bonds.
- `out_t01/fluid.pvd`, `particles.pvd`: open in ParaView for full fields.
- `out_t01/config/run_manifest.json`: everything needed to reproduce the run.

**Try:** make all capsules soft and see whether they pass the pillar faster;
change `tau` and watch `Re_channel` in `groups()`.
