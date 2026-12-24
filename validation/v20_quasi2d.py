"""v2.0 quasi-2D verification: Brinkman channel profiles for several gaps,
and the speed of a free 3D disc against lubrication theory vs film thickness."""
import json
import math
import numpy as np
from _common import MEDIA, core, quiet_params
from svgplot import Plot

sc = core()
ny, tau, F = 42, 0.8, 1e-6
nu = (tau - 0.5) / 3
W = ny - 2.0


def channel(gap):
    p = quiet_params(sc, 4, ny)
    p.fluid.tau = tau
    p.fluid.boundary_type = sc.BoundaryType.PERIODIC
    p.fluid.collision_model = sc.CollisionModel.MRT
    p.fluid.body_force_x = F
    p.enable_stability_checks = False
    if gap:
        p.quasi2d.enabled = True
        p.quasi2d.gap = gap
        p.quasi2d.gap_inertia = False
    s = sc.Simulation(p)
    s.initialize()
    steps = int(4 * W * W / nu) if not gap else int(min(4 * W * W / nu, 60 * gap * gap / (12 * nu))) + 3000
    for _ in range(steps):
        s.step()
    return s.field().velocity_x()[1:ny - 1, 1].copy()


y = np.arange(1, ny - 1) - (0.5 + 0.5 * W)
res = {}
pl = Plot("Quasi-2D channel: lattice (points) vs Brinkman-Hele-Shaw theory (lines)",
          "y - y_centre (lattice units)", "u_x / u_max(2D Poiseuille)")
u2d = F * W * W / (8 * nu)
cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
for i, gap in enumerate([4.0, 10.0, 20.0, 40.0]):
    u = channel(gap)
    kap = 12 * nu / gap ** 2
    k = math.sqrt(12) / gap
    ua = F / kap * (1 - np.cosh(k * y) / np.cosh(0.5 * k * W))
    err = float(np.max(np.abs(u - ua)) / ua.max())
    res[gap] = err
    pl.line(y, ua / u2d, f"gap h = {gap:g} (W/h = {W/gap:g})", color=cols[i])
    pl.scatter(y[::2], (u / u2d)[::2], color=cols[i], size=3.5)
u = channel(0.0)
pl.line(y, F / (2 * nu) * (0.25 * W * W - y ** 2) / u2d, "2D Poiseuille (quasi-2D off)", color="#000000", dash="5,4")
pl.scatter(y[::2], (u / u2d)[::2], color="#000000", size=3)
pl.save(f"{MEDIA}/v20_brinkman_profiles.svg")

# 3D column particles: free-disc speed vs film thickness against lubrication
# theory (docs/quasi2d.md eq. 8). R/H = 4 in a periodic box of 10 R.
import importlib.util, os
spec = importlib.util.spec_from_file_location(
    "q2", os.path.join(os.path.dirname(__file__), "..", "python", "pysoftflow", "quasi2d.py"))
q2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q2)
Hd, Rd, Ld, Fd = 8.0, 32.0, 320, 1e-6


def disc_speed(film):
    p = quiet_params(sc, Ld, Ld)
    p.fluid.tau = 1.0
    p.fluid.boundary_type = sc.BoundaryType.PERIODIC
    p.fluid.periodic_y = True
    p.fluid.collision_model = sc.CollisionModel.MRT
    p.fluid.body_force_x = Fd
    p.enable_stability_checks = False
    p.quasi2d.enabled = True
    p.quasi2d.gap = Hd
    p.quasi2d.gap_inertia = False
    s = sc.Simulation(p)
    mp = sc.MembraneParams()
    mp.model = sc.MembraneModel.HOOKEAN
    mp.k_stretch = 0.02
    mp.k_bend = 0.05
    q = sc.Quasi2DParticleParams()
    q.thickness = Hd - 2 * film
    mp.q2d = q
    s.addCapsule(sc.Vec2d(Ld / 2, Ld / 2), Rd, 0, mp, 0)
    s.initialize()
    for _ in range(8000):
        s.step()
    cap = s.capsules()[0]
    U = sum(cap.nodeVelocity(k).x for k in range(cap.numNodes())) / cap.numNodes()
    return U / (Fd * Hd * Hd / (12 * (1.0 / 6.0)))


films = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 3.75]
speeds = [disc_speed(f) for f in films]
theory = [q2.disc_speed_ratio(Hd, f, f) for f in films]
fine = np.linspace(0.1, 3.95, 60)
pl2 = Plot("Free confined disc (R = 4H): speed vs film thickness", "film thickness h / gap H",
           "U / u_Darcy")
pl2.line(fine / Hd, [q2.disc_speed_ratio(Hd, f, f) for f in fine], "lubrication theory, eq. (8)", color="#000000",
         dash="5,4")
pl2.scatter([f / Hd for f in films], speeds, "SoftFlow v2.0 quasi-2D", color="#D55E00")
pl2.note("H = 8, R = 32, periodic box 10 R; 3/2 = sheet at mid-gap, 0 = particle filling the gap")
pl2.save(f"{MEDIA}/v20_film_speed.svg")
json.dump(dict(brinkman_max_rel_error=res, films=films, speed_ratio=speeds, theory=theory),
          open(f"{MEDIA}/v20_quasi2d.json", "w"), indent=1)
print("brinkman errors", res)
print("speed", [round(v, 4) for v in speeds], "theory", [round(v, 4) for v in theory])
