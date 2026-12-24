"""Fix 9: wall position vs tau, MRT with magic Lambda = 3/16 vs v1.1 fixed s_q."""
import json
from _common import MEDIA, core, quiet_params
from svgplot import Plot

sc = core()


def err(tau, lam, ny=17):
    p = quiet_params(sc, 4, ny)
    p.fluid.tau = tau
    p.fluid.boundary_type = sc.BoundaryType.PERIODIC
    p.fluid.collision_model = sc.CollisionModel.MRT
    p.fluid.mrt_lambda = lam
    p.fluid.mrt_sq = 1.4
    p.fluid.body_force_x = 1e-6
    p.enable_stability_checks = False
    s = sc.Simulation(p)
    s.initialize()
    nu = (tau - 0.5) / 3
    H = ny - 2.0
    for _ in range(int(8 * H * H / nu) + 2000):
        s.step()
    umax = 1e-6 * H * H / (8 * nu)
    u = s.field().velocity_x()[(ny - 1) // 2, 1]
    return abs(u - umax) / umax


taus = [0.55, 0.6, 0.7, 0.8, 1.0, 1.3, 1.6, 2.0]
magic = [err(t, 3 / 16) for t in taus]
fixed = [err(t, 0.0) for t in taus]
json.dump(dict(tau=taus, magic=magic, fixed=fixed), open(f"{MEDIA}/v12_mrt_wall.json", "w"), indent=1)
pl = Plot("Poiseuille centre-line error vs tau (MRT, half-way bounce-back)", "tau",
          "relative error of u_max", logy=True)
pl.line(taus, fixed, "v1.1: fixed s_q = 1.4").scatter(taus, fixed, color="#0072B2")
pl.line(taus, [max(m, 1e-12) for m in magic], "v1.2: Lambda = 3/16").scatter(taus, [max(m, 1e-12) for m in magic], color="#D55E00")
pl.save(f"{MEDIA}/v12_mrt_wall.svg")
print("magic", magic)
print("fixed", fixed)
