"""Tutorial 5: buoyant, sticky droplets in a tilted quasi-2D hopper.

The set-up of Hoggarth et al. (arXiv:2512.21410): a 45-degree hopper between
two plates, tilted so that the droplets' buoyancy drives them toward the
outlet. Here the cell is tilted by 10 degrees, the plates are one droplet
diameter apart, and cohesion comes from bonds (the experiment uses depletion
attraction). This is a starting point, not a validated reproduction.

    OMP_NUM_THREADS=4 python t05_quasi2d_hopper.py [--steps 100000]   (~15 min)
"""
import argparse
import os

from pysoftflow import SoftFlowSimulation
from pysoftflow import quasi2d as q2
from pysoftflow.quicklook import render_frame, write_png, frames_to_movie

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=100000)
args = ap.parse_args()

out = "out_t05"
os.makedirs(f"{out}/frames", exist_ok=True)
NX, NY, R = 300, 100, 6.0
XT = 200.0                        # hopper outlet (throat plane)
W = 2.0 * 2 * R                   # outlet width w/d = 2
y0, y1 = 0.5 * (NY - W), 0.5 * (NY + W)

sim = SoftFlowSimulation()
sim.domain(NX, NY)
sim.boundary(x="periodic", y="wall")
# 45-degree hopper walls, 4 lattice units thick behind the outlet
sim.obstacle("polygon", vertices=[(XT - y0, 0), (XT, y0), (XT + 4, y0), (XT + 4, 0)])                  # 0
sim.obstacle("polygon", vertices=[(XT - (NY - y1), NY), (XT + 4, NY), (XT + 4, y1), (XT, y1)])         # 1
sim.fluid(tau=0.6)
sim.quasi2d(gap=12)                                 # plates 1 diameter apart
# Light droplets (density 0.8) in a cell tilted 10 degrees: in-plane gravity
# points to -x, so buoyancy pushes the droplets toward +x, into the hopper.
sim.tilted_gravity(g=1e-3, tilt_deg=10, direction="-x", target="capsules")
# 3D droplets: pancakes of thickness 10 in the gap 12, films of 1 to each
# plate; G_s is the 3D surface modulus (the ring gets G_s (b + 2R) / D,
# about 2 G_s here), density the 3D density.
sim.particle_type("drop", model="skalak", G_s=0.15, density=0.8, thickness=10, film=1.0)
# Contact and bond inputs are 3D forces as well; the lattice gets them divided
# by the depth D (about 11 here), so they are set as (lattice value) x D.
D = q2.column(12, 10, 1, 1)["depth"]
sim.region("feed", x=(10, 130), y=(8, NY - 8))
sim.generate("drop", count=40, region="feed", radius=R, seed=11, min_gap=1.5)
sim.interaction("particle-particle", style="dem", epsilon=0.05 * D, damping_normal=0.2 * D,
                friction_coeff=0.2, static_friction_coeff=0.3)
sim.interaction("particle-obstacle", style="dem", epsilon=0.05 * D, damping_normal=0.2 * D,
                friction_coeff=0.2, static_friction_coeff=0.3)
sim.adhesion(k_on=0.01, k_off=0.0005, k_bond=0.01 * D, d_bond=4.0, F_crit=0.02 * D)   # cohesion
# No net fluid flux in a gravity-driven hopper: Q0 = 0, so the monitor uses
# the passage rule (arch + no passage for clog_min_steps).
sim.clog_monitor(throat_x=XT, throat_y=(y0, y1), surfaces=(0, 1), criterion="passages",
                 clog_min_steps=3000, declog="gravity", declog_strength=-1.0, declog_steps=1500)
sim.seed(3)
sim.output(directory=out, interval=0)
sim.initialize()

n = 0
for step in range(1, args.steps + 1):
    sim.step()
    if step % 300 == 0:
        write_png(render_frame(sim.core, scale=3, periodic_x=NX), f"{out}/frames/f_{n:04d}.png")
        n += 1
    if step == 3000:
        print(sim.groups())
frames_to_movie(f"{out}/frames/f_%04d.png", f"{out}/hopper.mp4", fps=20)
print(len(sim.clog_events()), "clogs;", sim.core.clogMonitor().totalPassages(), "passages")
