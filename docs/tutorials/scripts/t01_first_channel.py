"""Tutorial 1: soft capsules in a periodic channel, with pictures and a movie."""
import os
from pysoftflow import SoftFlowSimulation
from pysoftflow.quicklook import render_frame, write_png, frames_to_movie

out = "out_t01"
os.makedirs(f"{out}/frames", exist_ok=True)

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
sim.output(format="vtk", directory=out, interval=2000)   # ParaView files
sim.initialize()

n = 0
for step in range(1, 20001):
    sim.step()
    if step % 200 == 0:
        write_png(render_frame(sim.core, scale=3, periodic_x=240), f"{out}/frames/f_{n:04d}.png")
        n += 1
    if step == 2000:
        print(sim.groups())                   # Re, Ma, Ca of the developing flow
frames_to_movie(f"{out}/frames/f_%04d.png", f"{out}/movie.mp4", fps=20)
print("done: see", out)
