"""Front-page media: simulation videos, animated GIFs and stills.

Each scene is a short SoftFlow run set up with the public Python API (so the
scene functions double as usage examples). Frames are rendered in one dark
style and encoded with ffmpeg:

    docs/videos/<scene>.mp4     full-quality video (H.264)
    docs/images/<scene>.gif     README animation (smaller)
    docs/images/<scene>.png     last frame

    python docs/images/make_media.py                 # all scenes
    python docs/images/make_media.py tank_treading   # one scene
    python docs/images/make_media.py --quick         # short runs (checks)

Scenes: tank_treading, margination, adhesion.
Needs the built engine (SOFTFLOW_BUILD or ./build) and ffmpeg on PATH.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "python"))
_build = os.environ.get("SOFTFLOW_BUILD", os.path.join(ROOT, "build"))
if os.path.isdir(os.path.join(_build, "python")):
    sys.path.insert(0, os.path.join(_build, "python"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from pysoftflow import SoftFlowSimulation  # noqa: E402

VIDEOS = os.path.join(ROOT, "docs", "videos")

# ── style (same look as the v1.1 demo) ─────────────────────────────────
BG = "#1b1b1b"
TXT, SUB = "#f2f2f2", "#a8a8a8"
SPEED = LinearSegmentedColormap.from_list(
    "speed", ["#06101f", "#0d2a52", "#1f5fa8", "#4d9be6", "#a9d1f7"])
COL = dict(rbc="#e5534b", platelet="#f2c14e", cell="#3ddc97", capsule="#ff7f11",
           bond="#3ddc97")


def speed_field(sim):
    f = sim.core.lbmSolver().field()
    return np.hypot(np.asarray(f.velocity_x()), np.asarray(f.velocity_y()))


def nodes(sim):
    """Membrane nodes of every capsule: x, y, molecule (1-based) and type (1-based)."""
    caps = sim.core.capsules()
    x, y, mol, typ = [], [], [], []
    for i in range(caps.numCapsules()):
        c = caps[i]
        for k in range(c.numNodes()):
            p = c.nodePosition(k)
            x.append(p.x); y.append(p.y); mol.append(i + 1); typ.append(c.getTypeId() + 1)
    return dict(x=np.array(x), y=np.array(y), mol=np.array(mol), type=np.array(typ))


def bonds(sim):
    """End points of the adhesion bonds (empty without adhesion)."""
    adh = sim.core.adhesion()
    if adh is None:
        return {}
    caps = sim.core.capsules()
    out = dict(x0=[], y0=[], x1=[], y1=[])
    for b in adh.getBonds():
        pa, pb = adh.anchorPosition(caps, b.a), adh.anchorPosition(caps, b.b)
        out["x0"].append(pa.x); out["y0"].append(pa.y); out["x1"].append(pb.x); out["y1"].append(pb.y)
    return out


def solid_mask(sim, nx, ny):
    f = sim.core.lbmSolver().field()
    m = np.zeros((ny, nx), bool)
    for j in range(ny):
        for i in range(nx):
            m[j, i] = int(f.getCellType(i, j)) == 1 and 0 < j < ny - 1
    return m


def outlines(sim, nx, periodic=True):
    """Membrane polygons (unwrapped, with periodic copies) and their type names."""
    nd = nodes(sim)
    names = {v: k for k, v in sim._particle_type_ids.items()}
    out = []
    for mol in np.unique(nd["mol"]):
        sel = nd["mol"] == mol
        xy = np.c_[nd["x"][sel], nd["y"][sel]]
        if periodic:
            xy[:, 0] = xy[0, 0] + (xy[:, 0] - xy[0, 0] + nx / 2) % nx - nx / 2
        name = names[int(nd["type"][sel][0]) - 1]
        for shift in ((-nx, 0.0, nx) if periodic else (0.0,)):
            q = xy + [shift, 0.0]
            if q[:, 0].max() >= 0 and q[:, 0].min() <= nx - 1:
                out.append((int(mol), name, q))
    return out


class Frame:
    """One dark frame: title, field, particles, legend."""

    def __init__(self, nx, ny, title, subtitle, width=9.6):
        h = width * ny / nx
        H = h + 1.15
        self.fig = plt.figure(figsize=(width, H), facecolor=BG)
        self.ax = self.fig.add_axes([0.02, 0.62 / H, 0.96, h / H])
        self.ax.set_facecolor(BG)
        self.ax.set_xlim(-0.5, nx - 0.5)
        self.ax.set_ylim(-0.5, ny - 0.5)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.nx, self.ny = nx, ny
        self._r = self.fig.canvas.get_renderer()
        top = 1 - 0.36 / H
        t = self.fig.text(0.02, top, title, color=TXT, fontsize=15, fontweight="bold",
                          va="baseline")
        self.fig.text(self._right(t) + 0.015, top, subtitle, color=SUB, fontsize=10.5,
                      va="baseline")
        self.legend_x = 0.02

    def _right(self, text):
        return text.get_window_extent(self._r).x1 / self.fig.bbox.width

    def field(self, a, cmap=SPEED, vmax=None, alpha=1.0):
        self.ax.imshow(a, origin="lower", cmap=cmap, vmin=0, vmax=vmax or max(a.max(), 1e-12),
                       interpolation="bicubic", alpha=alpha,
                       extent=(-0.5, self.nx - 0.5, -0.5, self.ny - 0.5))

    def solids(self, mask):
        rgba = np.zeros(mask.shape + (4,))
        rgba[mask] = (0.36, 0.36, 0.36, 1.0)
        self.ax.imshow(rgba, origin="lower", interpolation="nearest",
                       extent=(-0.5, self.nx - 0.5, -0.5, self.ny - 0.5))

    def walls(self):
        for y in (-0.5, self.ny - 0.5):
            self.ax.axhline(y, color="#5c5c5c", lw=3)

    def particles(self, polys, color_of, lw=0.9):
        self.ax.add_collection(PolyCollection([p for _, _, p in polys],
                                              facecolors=[color_of(m, n) for m, n, _ in polys],
                                              edgecolors="white", linewidths=lw))

    def bonds(self, sim, color=COL["bond"]):
        b = bonds(sim)
        if b and len(b["x0"]):
            segs = [[(x0, y0), (x1, y1)] for x0, y0, x1, y1 in
                    zip(b["x0"], b["y0"], b["x1"], b["y1"]) if abs(x1 - x0) < self.nx / 2]
            self.ax.add_collection(LineCollection(segs, colors=color, linewidths=1.0, zorder=5))

    def key(self, label, color, marker="o"):
        y = 0.30 / self.fig.get_figheight()
        self.fig.text(self.legend_x, y, "●" if marker == "o" else "—", color=color,
                      fontsize=13, va="center")
        t = self.fig.text(self.legend_x + (0.017 if marker == "o" else 0.026), y, label, color=TXT, fontsize=10, va="center")
        self.legend_x = self._right(t) + 0.025

    def note(self, text):
        self.fig.text(0.98, 0.30 / self.fig.get_figheight(), text, color=SUB, fontsize=9.5,
                      va="center", ha="right")

    def save(self, path):
        self.fig.savefig(path, dpi=100, facecolor=BG)
        plt.close(self.fig)


def encode(frames_dir, name, fps=24):
    os.makedirs(VIDEOS, exist_ok=True)
    pat = os.path.join(frames_dir, "f%04d.png")
    mp4 = os.path.join(VIDEOS, name + ".mp4")
    gif = os.path.join(HERE, name + ".gif")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", pat,
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-crf", "23", "-movflags", "+faststart", mp4], check=True)
    pal = os.path.join(frames_dir, "palette.png")
    flt = "fps=15,scale=800:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", pat, "-vf",
                    flt + ",palettegen=max_colors=128:stats_mode=diff", pal], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", pat,
                    "-i", pal, "-lavfi", flt + "[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                    gif], check=True)
    frames = sorted(f for f in os.listdir(frames_dir) if f.startswith("f"))
    shutil.copy(os.path.join(frames_dir, frames[-1]), os.path.join(HERE, name + ".png"))
    for p in (mp4, gif):
        print(f"  {os.path.relpath(p, ROOT)}  {os.path.getsize(p) / 1e6:.1f} MB")


def animate(name, sim, steps, n_frames, draw, work, threads_note=""):
    d = os.path.join(work, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    every = max(steps // n_frames, 1)
    for k in range(n_frames):
        for _ in range(every):
            sim.step()
        draw(sim, (k + 1) * every).save(os.path.join(d, f"f{k:04d}.png"))
    encode(d, name)


# ── scenes ─────────────────────────────────────────────────────────────

def tank_treading(work, quick):
    """A capsule in Couette flow: it deforms, aligns and its membrane rotates."""
    nx, ny = 120, 80
    sim = SoftFlowSimulation()
    sim.domain(nx=nx, ny=ny)
    sim.boundary(x="periodic", y="wall")
    tau, uw, R, G_s = 1.0, 0.02, 14.0, 0.004
    Ca = (tau - 0.5) / 3.0 * (2 * uw / ny) * R / G_s          # mu * shear rate * R / G_s
    sim.fluid(tau=tau)
    sim.moving_wall(top_velocity=uw, bottom_velocity=-uw)
    sim.particle_type("capsule", model="skalak", G_s=G_s, C_skalak=10.0, k_bend=0.002,
                      k_area=0.5, k_perimeter=0.05)
    sim.particle("capsule", center=(nx / 2, ny / 2), radius=R)
    sim.thermo(interval=10 ** 9)
    sim.initialize()

    def draw(s, step):
        fr = Frame(nx, ny, "Capsule in shear flow",
                   "deformation, alignment and membrane tank-treading")
        fr.field(speed_field(s), vmax=0.02)
        fr.walls()
        polys = outlines(s, nx)
        fr.particles(polys, lambda m, n: COL["capsule"])
        nd = nodes(s)
        fr.ax.plot(nd["x"][0] % nx, nd["y"][0], "o", ms=7, mfc="white", mec=BG, mew=1.5, zorder=6)
        fr.key("capsule (Skalak membrane)", COL["capsule"])
        fr.key("marker node", "#ffffff")
        fr.note(f"Couette flow, Ca = {Ca:.2f}   step {step:,}")
        return fr
    animate("tank_treading", sim, 4000 if quick else 24000, 30 if quick else 120, draw, work)


def margination(work, quick):
    """Red cells push platelets to the walls (margination)."""
    nx, ny = 300, 60
    sim = SoftFlowSimulation()
    sim.domain(nx=nx, ny=ny)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8)
    sim.body_force(4.0e-6, 0.0)
    sim.particle_type("rbc", model="skalak", G_s=0.002, C_skalak=10.0, k_bend=3e-4,
                      k_area=0.5, k_perimeter=0.05, viscosity_ratio=5.0, shape="biconcave")
    sim.particle_type("platelet", model="neo_hookean", G_s=0.02, k_bend=0.002, k_area=0.8)
    sim.region("all", x=(5, nx - 5), y=(10, ny - 10))
    sim.generate("rbc", count=18, region="all", radius=8.0, seed=3, min_gap=2.0)
    Ht = 18 * np.pi * 8.0 ** 2 / (nx * ny)                    # red-cell area fraction
    sim.region("core", x=(5, nx - 5), y=(20, ny - 20))
    sim.generate("platelet", count=16, region="core", radius=2.5, seed=4, min_gap=1.5)
    sim.thermo(interval=10 ** 9)
    sim.initialize()

    def draw(s, step):
        fr = Frame(nx, ny, "Platelet margination",
                   "red cells crowd the centre and push platelets to the walls")
        fr.field(speed_field(s))
        fr.walls()
        fr.particles(outlines(s, nx), lambda m, n: COL[n])
        fr.key("red blood cell", COL["rbc"])
        fr.key("platelet (start at the centre)", COL["platelet"])
        fr.note(f"Poiseuille flow, Ht {Ht:.0%}   step {step:,}")
        return fr
    animate("margination", sim, 6000 if quick else 120000, 30 if quick else 150, draw, work)


def adhesion(work, quick):
    """Cells bond to each other in shear and form clusters (Bell kinetics)."""
    nx, ny = 240, 80
    sim = SoftFlowSimulation()
    sim.domain(nx=nx, ny=ny)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8)
    sim.body_force(2.0e-6, 0.0)
    sim.particle_type("cell", model="neo_hookean", G_s=0.01, k_bend=0.002, k_area=0.8)
    sim.region("all", x=(5, nx - 5), y=(10, ny - 10))
    sim.generate("cell", count=26, region="all", radius=6.0, seed=7, min_gap=1.5)
    sim.interaction("particle-particle", epsilon=2e-4, r_cut=1.0)
    sim.adhesion(enabled=True, pairs=[("cell", "cell")], k_on=0.05, k_off=5e-5, k_bond=0.02,
                 d_bond=2.5, F_crit=0.08, receptor_spacing=1.0,
                 max_bonds_per_receptor=2)
    sim.thermo(interval=10 ** 9)
    sim.initialize()
    palette = ["#3ddc97", "#ff7f11", "#f2c14e", "#e5534b", "#4d9be6", "#c77dff", "#ff4fa3",
               "#9be15d", "#00c2d1", "#ffb4a2"]

    def draw(s, step):
        fr = Frame(nx, ny, "Adhesion and clustering",
                   "receptor-ligand bonds form and break (Bell kinetics)")
        fr.field(speed_field(s), alpha=0.8)
        fr.walls()
        cid = list(s.core.adhesion().getClusterIds())
        sizes = np.bincount(cid) if cid else []
        order = {c: k for k, c in enumerate(sorted(set(cid), key=lambda c: -sizes[c]))}

        def colour(mol, name):
            c = cid[mol - 1] if mol - 1 < len(cid) else 0
            return "#7d8590" if sizes[c] < 2 else palette[order[c] % len(palette)]
        fr.particles(outlines(s, nx), colour)
        fr.bonds(s, color="white")
        fr.key("single cell", "#7d8590")
        fr.key("clusters (one colour each)", palette[0])
        fr.key("bond", "#ffffff", marker="-")
        n = int(s.core.adhesion().getNumBonds())
        fr.note(f"{n} bonds   step {step:,}")
        return fr
    animate("adhesion", sim, 4000 if quick else 60000, 30 if quick else 120, draw, work)


SCENES = dict(tank_treading=tank_treading, margination=margination, adhesion=adhesion)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenes", nargs="*", help=f"any of {', '.join(SCENES)} (default: all)")
    ap.add_argument("--quick", action="store_true", help="short runs to check the set-up")
    ap.add_argument("--work", default=None, help="folder for frames (default: temporary)")
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="softflow_media_")
    bad = set(a.scenes) - set(SCENES)
    if bad:
        ap.error(f"unknown scene(s) {sorted(bad)}; choose from {list(SCENES)}")
    for name in a.scenes or SCENES:
        print(name)
        SCENES[name](work, a.quick)


if __name__ == "__main__":
    main()
