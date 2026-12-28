"""Front-page demo video: one short SoftFlow run per feature, in one style.

    python docs/images/make_demo.py               # every segment, then the video
    python docs/images/make_demo.py --quick       # short runs (checks the set-up)
    python docs/images/make_demo.py --segment clogging --work DIR   # one segment
    python docs/images/make_demo.py --assemble --work DIR           # video only

Writes docs/videos/softflow_demo.mp4 (full quality), docs/images/softflow_demo_v<version>.gif
(README animation) and docs/images/softflow_demo_{1,2,3}.png (stills). Every
segment is set up with the public Python API; the drawing helpers come from
make_media.py. Needs the built engine (SOFTFLOW_BUILD or ./build) and ffmpeg.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_media as mm  # noqa: E402
import numpy as np  # noqa: E402
from pysoftflow import SoftFlowSimulation, __version__  # noqa: E402

plt = mm.plt
W, H, FPS = 960, 540, 24


def record(name, work):
    """make_media.animate without its encoding: frames go to work/name/."""
    def animate(_name, sim, steps, n_frames, draw, _work, threads_note=""):
        d = os.path.join(work, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        every = max(steps // n_frames, 1)
        for k in range(n_frames):
            for _ in range(every):
                sim.step()
            draw(sim, (k + 1) * every).save(os.path.join(d, f"f{k:04d}.png"))
    return animate


# ── segments ───────────────────────────────────────────────────────────

def deformability(work, quick):
    """Soft and stiff capsules of equal size flowing past posts."""
    nx, ny = 400, 100
    sim = SoftFlowSimulation()
    sim.domain(nx=nx, ny=ny)
    sim.boundary(x="periodic", y="wall")
    for x, y in ((110, 32), (210, 68), (310, 32)):
        sim.obstacle("circle", center=(x, y), radius=12)
    sim.fluid(tau=0.8)
    sim.body_force(3.0e-6, 0.0)
    sim.particle_type("soft", model="skalak", G_s=0.002, C_skalak=10.0, k_bend=3e-4,
                      k_area=0.5, k_perimeter=0.05)
    sim.particle_type("stiff", model="skalak", G_s=0.05, C_skalak=10.0, k_bend=0.01,
                      k_area=0.5, k_perimeter=0.05)
    sim.region("left", x=(5, 85), y=(8, ny - 8))
    sim.generate("soft", count=6, region="left", radius=7.0, seed=11, min_gap=2.0)
    sim.region("mid", x=(140, 185), y=(8, ny - 8))
    sim.generate("stiff", count=5, region="mid", radius=7.0, seed=12, min_gap=2.0)
    sim.thermo(interval=10 ** 9)
    sim.initialize()
    mask = mm.solid_mask(sim, nx, ny)

    def draw(s, step):
        fr = mm.Frame(nx, ny, "Deformability", "soft and stiff capsules of equal size past posts")
        fr.field(mm.speed_field(s))
        fr.solids(mask)
        fr.walls()
        fr.particles(mm.outlines(s, nx), lambda m, n: {"soft": "#ff7f11", "stiff": "#3ddc97"}[n])
        fr.key("soft capsule", "#ff7f11")
        fr.key("stiff capsule", "#3ddc97")
        fr.note(f"step {step:,}")
        return fr
    record("deformability", work)(None, sim, 4000 if quick else 48000, 30 if quick else 144,
                                  draw, work)


def margination(work, quick):
    mm.animate = record("margination", work)
    mm.margination(work, quick)


def adhesion(work, quick):
    mm.animate = record("adhesion", work)
    mm.adhesion(work, quick)


def drug_release(work, quick):
    """Carriers leach a drug (first-order release from a finite reservoir)."""
    nx, ny = 300, 60
    sim = SoftFlowSimulation()
    sim.domain(nx=nx, ny=ny)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8)
    sim.body_force(3.0e-6, 0.0)
    sim.scalar_transport(diffusivity=0.05, n_species=1, initial_concentration=0.0)
    sim.particle_type("carrier", model="skalak", G_s=0.004, C_skalak=10.0, k_bend=6e-4,
                      k_area=0.6, k_perimeter=0.06)
    sim.scalar_source("carrier", k_leach=0.002, C_eq=1.0, M_p_initial=60.0)
    sim.region("inlet", x=(10, 130), y=(12, ny - 12))
    sim.generate("carrier", count=8, region="inlet", radius=7.0, seed=42, min_gap=2.0)
    sim.thermo(interval=10 ** 9)
    sim.initialize()

    def draw(s, step):
        fr = mm.Frame(nx, ny, "Drug delivery", "carriers leach a drug that the flow carries away")
        fr.field(mm.speed_field(s), alpha=0.55)
        C = np.asarray(s.core.advectionDiffusion().concentration(0))
        fr.field(C, cmap=CONC, vmax=max(float(C.max()), 1e-6))
        fr.walls()
        fr.particles(mm.outlines(s, nx), lambda m, n: "#ff7f11")
        fr.key("drug carrier (first-order release)", "#ff7f11")
        fr.key("drug", "#d070ff")
        fr.note(f"step {step:,}")
        return fr
    record("drug_release", work)(None, sim, 4000 if quick else 40000, 30 if quick else 120,
                                 draw, work)


CONC = mm.LinearSegmentedColormap.from_list(
    "conc", [(0.0, (0.75, 0.35, 0.95, 0.0)), (1.0, (0.85, 0.45, 1.0, 0.85))])


def _throat(work, quick, gap):
    """Sticky, frictional capsules at a throat (v1.2); in a Hele-Shaw gap (v2.0)."""
    name = "quasi2d" if gap else "clogging"
    nx, ny, R = 320, 96, 6.0
    w = (2.2 if gap else 1.7) * 2 * R
    xt, post = 200.0, 10.0
    y0, y1 = 0.5 * (ny - w), 0.5 * (ny + w)
    sim = SoftFlowSimulation()
    sim.domain(nx, ny)
    sim.boundary(x="periodic", y="wall")
    sim.obstacle("rect", p1=(xt - post / 2, 0.0), p2=(xt + post / 2, y0))
    sim.obstacle("rect", p1=(xt - post / 2, y1), p2=(xt + post / 2, ny))
    if gap:
        sim.fluid(tau=0.6)
        sim.body_force(fx=1.0e-5)
        sim.quasi2d(gap=gap)
        q2d = dict(thickness=gap - 2.0, film=1.0)
    else:
        sim.fluid(tau=0.8)
        sim.body_force(fx=4.0e-6)
        q2d = {}
    sim.particle_type("cell", model="skalak", G_s=0.03, k_bend=0.004,
                      k_area=1.0 if gap else 0.5, **q2d)
    sim.region("feed", x=(8, 185), y=(8, ny - 8))
    sim.generate("cell", count=44, region="feed", radius=R, method="random", min_gap=1.5, seed=7)
    # quasi-2D contact and bond inputs are 3D forces (the lattice gets F / D)
    D = 1.0
    if gap:
        from pysoftflow.quasi2d import column
        D = column(gap, gap - 2.0, 1.0, 1.0)["depth"]
    for pair in ("particle-particle", "particle-obstacle"):
        sim.interaction(pair, style="dem", epsilon=0.05 * D, damping_normal=0.2 * D, friction_coeff=0.4,
                        static_friction_coeff=0.5)
    sim.adhesion(k_on=0.002, k_off=0.002, k_bond=0.006 * D, d_bond=4.0, F_crit=0.005 * D,
                 receptor_spacing=1.0, obstacle_adhesion=True, obstacle_ligand_spacing=2.0,
                 wall_k_bond=0.05 * D,   # obstacle bonds use wall_k_bond (3D force too)
                 obstacle_k_on=0.002, obstacle_k_off=0.002)
    sim.clog_monitor(throat_x=xt, throat_y=(y0, y1), surfaces=(0, 1),
                     clog_flux_fraction=0.35, clog_min_steps=1500,
                     declog="body_force", declog_strength=-1.5, declog_steps=1500,
                     flux_output_interval=100)
    sim.seed(7)
    out = tempfile.mkdtemp(prefix=f"sf_demo_{name}_")
    sim.output(directory=out, interval=0)
    sim.thermo(interval=10 ** 9)
    sim.initialize()
    mask = mm.solid_mask(sim, nx, ny)
    title = ("Quasi-2D (v2.0)", f"pancake droplets in a Hele-Shaw gap h = {gap:g}, "
             "3D thickness and films") if gap else \
        ("Clogging (v1.2)", "static friction and adhesion build arches at a throat")

    def draw(s, step):
        fr = mm.Frame(nx, ny, *title)
        fr.field(mm.speed_field(s))
        fr.solids(mask)
        fr.walls()
        fr.particles(mm.outlines(s, nx), lambda m, n: "#e5534b")
        fr.bonds(s, color="white")
        fr.key("soft capsule" if not gap else "droplet (3D column)", "#e5534b")
        fr.key("bond", "#ffffff", marker="-")
        fr.note(f"{len(s.clog_events())} clogs detected   step {step:,}")
        return fr
    record(name, work)(None, sim, 4000 if quick else 60000, 30 if quick else 150, draw, work)


def clogging(work, quick):
    _throat(work, quick, 0.0)


def quasi2d(work, quick):
    _throat(work, quick, 12.0)


SEGMENTS = dict(deformability=deformability, margination=margination,
                drug_release=drug_release, adhesion=adhesion, clogging=clogging,
                quasi2d=quasi2d)


# ── assembly ───────────────────────────────────────────────────────────

def title_card(path, lines):
    fig = plt.figure(figsize=(W / 100, H / 100), facecolor=mm.BG)
    fig.text(0.5, 0.58, lines[0], color=mm.TXT, fontsize=34, fontweight="bold",
             ha="center", va="center")
    for k, line in enumerate(lines[1:]):
        fig.text(0.5, 0.44 - 0.07 * k, line, color=mm.SUB, fontsize=15, ha="center", va="center")
    fig.savefig(path, dpi=100, facecolor=mm.BG)
    plt.close(fig)


def encode_segment(src, out, still=False, seconds=2.0):
    fit = (f"scale=w={W}:h={H}:force_original_aspect_ratio=decrease,"
           f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0x1b1b1b,format=yuv420p")
    if still:
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-t", str(seconds),
               "-framerate", str(FPS), "-i", src]
    else:
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", src]
    subprocess.run(cmd + ["-vf", fit, "-r", str(FPS), "-c:v", "libx264", "-crf", "23",
                          "-pix_fmt", "yuv420p", out], check=True)


def assemble(work):
    videos = os.path.join(os.path.dirname(os.path.dirname(HERE)), "docs", "videos")
    os.makedirs(videos, exist_ok=True)
    parts = []
    card = os.path.join(work, "card_intro.png")
    title_card(card, [f"SoftFlow {__version__}", "lattice Boltzmann + immersed boundary",
                      "soft particles in microfluidic channels"])
    encode_segment(card, os.path.join(work, "p00.mp4"), still=True, seconds=2.5)
    parts.append("p00.mp4")
    for k, name in enumerate(SEGMENTS, start=1):
        pat = os.path.join(work, name, "f%04d.png")
        if not os.path.exists(pat % 0):
            sys.exit(f"segment '{name}' has no frames in {work}; run it first")
        encode_segment(pat, os.path.join(work, f"p{k:02d}.mp4"))
        parts.append(f"p{k:02d}.mp4")
    with open(os.path.join(work, "parts.txt"), "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    mp4 = os.path.join(videos, "softflow_demo.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                    os.path.join(work, "parts.txt"), "-c", "copy", "-movflags", "+faststart", mp4],
                   check=True)
    gif = os.path.join(HERE, f"softflow_demo_v{__version__}.gif")
    pal = os.path.join(work, "palette.png")
    flt = "fps=8,scale=640:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4, "-vf",
                    flt + ",palettegen=max_colors=96:stats_mode=diff", pal], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", mp4, "-i", pal, "-lavfi",
                    flt + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", gif], check=True)
    for k, name in enumerate(("deformability", "clogging", "quasi2d"), start=1):
        frames = sorted(os.listdir(os.path.join(work, name)))
        shutil.copy(os.path.join(work, name, frames[-1]),
                    os.path.join(HERE, f"softflow_demo_{k}.png"))
    for p in (mp4, gif):
        print(f"  {os.path.relpath(p, os.path.dirname(os.path.dirname(HERE)))}  "
              f"{os.path.getsize(p) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--segment", choices=list(SEGMENTS), action="append")
    ap.add_argument("--assemble", action="store_true", help="only build the video")
    ap.add_argument("--quick", action="store_true", help="short runs to check the set-up")
    ap.add_argument("--work", default=None, help="folder for frames (default: temporary)")
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="softflow_demo_")
    os.makedirs(work, exist_ok=True)
    if not a.assemble:
        for name in a.segment or SEGMENTS:
            print(name, flush=True)
            SEGMENTS[name](work, a.quick)
    if a.assemble or not a.segment:
        assemble(work)


if __name__ == "__main__":
    main()
