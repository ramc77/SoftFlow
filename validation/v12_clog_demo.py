"""Clogging demo (v1.2 features together; v2.0 with --quasi2d GAP).

Soft, sticky capsules driven through a two-post constriction in a periodic
channel. Shows the clog monitor (flux, arches, avalanches, declog pulses),
Cundall-Strack static friction, receptor/ligand adhesion to the posts, and
the quick-look renderer (PNG snapshots, MP4 and GIF without matplotlib).

    PYTHONPATH=build/python OMP_NUM_THREADS=4 python validation/v12_clog_demo.py
    PYTHONPATH=build/python python validation/v12_clog_demo.py --quasi2d 12 --aperture 2.2

Writes docs/media/<tag>_snapshot_*.png, <tag>.mp4, <tag>.gif,
<tag>_flux.svg and <tag>.json (tag = v12_clog or v20_clog_q2d).
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
from _common import MEDIA
from svgplot import Plot

from pysoftflow.setup import SoftFlowSimulation
from pysoftflow.quicklook import render_frame, write_png, frames_to_movie
from pysoftflow.analysis import clogging as cl

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=60000)
ap.add_argument("--frame-every", type=int, default=400)
ap.add_argument("--quasi2d", type=float, default=0.0, help="plate gap h (0 = 2D), e.g. 12 = d")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--aperture", type=float, default=1.7, help="throat width w/d")
args = ap.parse_args()

tag = "v20_clog_q2d" if args.quasi2d > 0 else "v12_clog"
work = f"/tmp/sf_{tag}"
shutil.rmtree(work, ignore_errors=True)
frames = os.path.join(work, "frames")
os.makedirs(frames)

NX, NY = 320, 96
R = 6.0                       # capsule radius, d = 12
W = args.aperture * 2 * R     # aperture w (default 1.7 d)
XT = 200.0                    # throat plane
POST = 10.0                   # post thickness in x
NCAP = 44
y0 = 0.5 * (NY - W)
y1 = 0.5 * (NY + W)

sim = SoftFlowSimulation()
sim.domain(NX, NY)
sim.boundary(x="periodic", y="wall")
sim.obstacle("rect", p1=(XT - POST / 2, 0.0), p2=(XT + POST / 2, y0))    # obstacle 0
sim.obstacle("rect", p1=(XT - POST / 2, y1), p2=(XT + POST / 2, NY))     # obstacle 1
if args.quasi2d > 0:
    # Plate friction 12 nu/h^2 slows the flow: mean u ~ F h^2 / (12 nu). A
    # lower viscosity keeps the needed force (and the pressure drop across a
    # clog, ~ F Lx) moderate. The capsules are 3D pancakes squeezed by the
    # plates: thickness 10 of the gap 12, with films of 1 to each plate.
    sim.fluid(tau=0.6)
    force = 1.0e-5
    sim.quasi2d(gap=args.quasi2d)
else:
    sim.fluid(tau=0.8)
    force = 4.0e-6
sim.body_force(fx=force)
# Faster flow past the membrane in quasi-2D needs a stiffer area constraint
q2d = dict(thickness=args.quasi2d - 2.0, film=1.0) if args.quasi2d > 0 else {}
sim.particle_type("cell", model="skalak", G_s=0.03, k_bend=0.004,
                  k_area=1.0 if args.quasi2d > 0 else 0.5, **q2d)   # quasi-2D: 3D shell moduli
sim.region("feed", x=(8, 185), y=(8, NY - 8))
sim.generate("cell", count=NCAP, region="feed", radius=R, method="random", min_gap=1.5,
             seed=args.seed)
# Quasi-2D contact and bond inputs are 3D forces (the lattice gets F / D).
D = 1.0
if args.quasi2d > 0:
    from pysoftflow.quasi2d import column
    D = column(args.quasi2d, args.quasi2d - 2.0, 1.0, 1.0)["depth"]
sim.interaction("particle-particle", style="dem", epsilon=0.05 * D, damping_normal=0.2 * D,
                friction_coeff=0.4, static_friction_coeff=0.5)
sim.interaction("particle-obstacle", style="dem", epsilon=0.05 * D, damping_normal=0.2 * D,
                friction_coeff=0.4, static_friction_coeff=0.5)
# d_bond must reach across the contact gap held by repulsion (r_cut = 3.5)
# Weak, fast-turnover bonds (Bell F_crit small): arches are sticky but can be
# broken by the declog pulse. Stronger bonds give permanent clogs.
sim.adhesion(k_on=0.002, k_off=0.002, k_bond=0.006 * D, d_bond=4.0, F_crit=0.005 * D,
             receptor_spacing=1.0, obstacle_adhesion=True, obstacle_ligand_spacing=2.0,
             wall_k_bond=0.05 * D,   # obstacle bonds use wall_k_bond (3D force too)
             obstacle_k_on=0.002, obstacle_k_off=0.002)
sim.clog_monitor(throat_x=XT, throat_y=(y0, y1), surfaces=(0, 1),
                 clog_flux_fraction=0.35, clog_min_steps=1500,
                 declog="body_force", declog_strength=-1.5, declog_steps=1500,
                 flux_output_interval=100)
sim.seed(args.seed)
sim.output(directory=work, interval=0)
sim.initialize()

core = sim.core
print("groups:", {k: round(v, 5) if isinstance(v, float) else v for k, v in sim.groups().items()})
t0 = time.time()
k = 0
snaps = {}
for s in range(1, args.steps + 1):
    sim.step()
    if s % args.frame_every == 0:
        img = render_frame(core, scale=3, vmax=None, periodic_x=NX)
        write_png(img, os.path.join(frames, f"frame_{k:05d}.png"))
        k += 1
        if s % 5000 == 0:
            print(f"step {s}  {time.time() - t0:.0f}s  events={len(sim.clog_events())}", flush=True)

ev = sim.clog_events()
flux = cl.read_flux(os.path.join(work, "clog_flux.csv"))

# Snapshots: flowing (early), first clog (arch at detection) and late
pick = {"flowing": args.frame_every * 10}
if ev:
    pick["clogged"] = ev[0]["detect_step"]
pick["late"] = args.steps
for name, step in pick.items():
    i = min(max(step // args.frame_every - 1, 0), k - 1)
    shutil.copy(os.path.join(frames, f"frame_{i:05d}.png"),
                os.path.join(MEDIA, f"{tag}_snapshot_{name}.png"))

frames_to_movie(os.path.join(frames, "frame_%05d.png"), os.path.join(MEDIA, f"{tag}.mp4"), fps=24)
# README GIF: every 2nd frame, 400 px wide, to keep it small
gifdir = os.path.join(work, "gif")
os.makedirs(gifdir, exist_ok=True)
for j, i in enumerate(range(0, k, 2)):
    os.symlink(os.path.join(frames, f"frame_{i:05d}.png"), os.path.join(gifdir, f"g_{j:05d}.png"))
frames_to_movie(os.path.join(gifdir, "g_%05d.png"), os.path.join(MEDIA, f"{tag}.gif"),
                fps=10, gif_width=400)

p = Plot(title=("Quasi-2D" if args.quasi2d > 0 else "2D") + " throat: flux and clogs",
         xlabel="step", ylabel="Q / Q0")
p.line(flux["step"], flux["Q_over_Q0"], label="Q/Q0")
p.line([flux["step"][0], flux["step"][-1]], [0.35, 0.35], label="clog threshold", dash="5,4")
for e in ev:
    p.line([e["detect_step"]] * 2, [0, 1.2], color="#d62728", width=1.0)
p.note(f"{len(ev)} clogs, red lines = detection")
p.save(os.path.join(MEDIA, f"{tag}_flux.svg"))

sizes = cl.avalanche_sizes(ev, discard_first=1)
out = dict(tag=tag, steps=args.steps, quasi2d_gap=args.quasi2d, seed=args.seed,
           aperture_over_d=W / (2 * R), n_capsules=NCAP, n_events=len(ev),
           avalanche_sizes=[int(x) for x in sizes],
           arch_sizes=[e["arch_size"] for e in ev],
           passages_total=int(flux["passages_total"][-1]) if len(flux["step"]) else 0,
           groups={k: v for k, v in sim.groups().items()},
           wall_time_s=round(time.time() - t0, 1))
if len(sizes) >= 2:
    cp = cl.clog_probability(sizes)
    out["clog_probability"] = dict(p=cp.p, ci_low=cp.ci_low, ci_high=cp.ci_high, mean_s=cp.mean_s)
json.dump(out, open(os.path.join(MEDIA, f"{tag}.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
