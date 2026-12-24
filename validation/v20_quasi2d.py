"""v2.0 quasi-2D verification: Brinkman channel profiles for several gaps,
Darcy limit, spin-down rate, and the particle-plate film drag."""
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

# Particle-plate film drag: capsule speed / fluid speed vs film thickness
def lag(film):
    p = quiet_params(sc, 120, 40)
    p.fluid.tau = tau
    p.fluid.boundary_type = sc.BoundaryType.PERIODIC
    p.fluid.periodic_y = True
    p.fluid.body_force_x = 2e-6
    p.enable_stability_checks = False
    p.quasi2d.enabled = True
    p.quasi2d.gap = 8.0
    p.quasi2d.plate_film = film
    s = sc.Simulation(p)
    mp = sc.MembraneParams()
    mp.model = sc.MembraneModel.SKALAK
    mp.G_s = 0.05
    s.addCapsule(sc.Vec2d(30.0, 20.0), 6.0, 0, mp, 0)
    s.initialize()
    for _ in range(3000):
        s.step()
    x0 = s.capsules()[0].centroid().x
    for _ in range(2000):
        s.step()
    up = (s.capsules()[0].centroid().x - x0) / 2000
    uf = s.field().velocity_x()[5, 100]
    return up / uf


films = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
lags = [lag(f) for f in films]
pl2 = Plot("Confined capsule in Darcy flow: plate films slow it down", "film thickness h_film (lattice units)",
           "capsule speed / fluid speed", logx=True)
pl2.line(films, lags, "SoftFlow v2.0").scatter(films, lags, color="#0072B2")
pl2.line(films, [1.0] * len(films), "no film (force-free disc)", color="#000000", dash="5,4", width=1.5)
pl2.note("gap h = 8, capsule radius 6, film drag 2 mu v / h_film per area")
pl2.save(f"{MEDIA}/v20_plate_film.svg")
json.dump(dict(brinkman_max_rel_error=res, films=films, speed_ratio=lags),
          open(f"{MEDIA}/v20_quasi2d.json", "w"), indent=1)
print("brinkman errors", res)
print("lag", [round(l, 3) for l in lags])
