"""Tier 2 and 3: a single red cell in shear.

  regimes  the points [lambda, Ca] of arXiv:2209.02328 section 4, with its
           mu_s = 6 uN/m and Ca = eta_ext gamma R / mu_s
  fischer  lambda = 0.346 (eta_ext 28.9 mPa s, eta_int 10 mPa s) at the shear rates of
           the Fischer 2007 data: tank-treading frequency f / gamma
R is the cell radius 3.91 um (the paper's R is not stated in the part used, so its Ca
may differ from ours by the choice of R). Rest shape: biconcave; no membrane viscosity.
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t2_rbc.py
"""
from common import *

R, MU = 8.0, 1.0 / 6.0
KB_RATIO = 0.0022          # kappa / (G_s R^2): 2e-19 J, 6 uN/m, 3.91 um


def run_cell(label, Ca, lam, gamma, gt_end, level=4):
    nx, ny, nz = 64, 40, 32
    f = couette(nx, ny, nz, gamma * ny / 2)
    sus = sc.SphereSuspension_D3Q19(f, sc.SphereParams())
    Gs = MU * gamma * R / Ca
    c = np.array([nx / 2 - 0.5, ny / 2 - 0.5, nz / 2 - 0.5])
    p = sc.MembraneParams3D()
    p.law = sc.MembraneLaw3D.SKALAK
    p.Gs, p.C, p.kb, p.kA = Gs, 100.0, 2 * KB_RATIO * Gs * R * R / np.sqrt(3), Gs
    p.viscosity_ratio = lam
    mesh = sc.TriMesh.redCell(level, R, c.tolist())
    sus.addCapsule(mesh, p)
    sus.setViscosityUpdateInterval(1)
    cap = sus.capsule(0)
    d = np.array(cap.positions) - c
    cap.positions = (c + np.c_[d[:, 0], d[:, 2], -d[:, 1]]).tolist()   # disc axis along y
    V0 = cap.volume()
    chunk = max(1, int(0.25 / gamma))
    x0 = np.array(cap.positions)
    prev = np.arctan2(x0[:, 1] - c[1], x0[:, 0] - c[0])
    keep = np.hypot(x0[:, 0] - c[0], x0[:, 1] - c[1]) > 0.5 * R   # vertices away from the vorticity axis
    turned = 0.0
    t = 0
    while t < int(gt_end / gamma):
        sus.run(chunk)
        t += chunk
        cap = sus.capsule(0)
        x = np.array(cap.positions)
        xm = x.mean(axis=0)
        ang = np.arctan2(x[:, 1] - xm[1], x[:, 0] - xm[0])
        step = (ang - prev + np.pi) % (2 * np.pi) - np.pi
        prev = ang
        turned += np.median(step[keep])
        D, incl = cap.taylorD(0, 1)
        append_csv(f"t2_rbc_trace_{label}.csv", dict(
            gamma_t=round(t * gamma, 4), D=D, inclination_over_pi=incl / np.pi,
            material_turns=-turned / (2 * np.pi), volume_ratio=cap.volume() / V0))
        if not np.isfinite(D):
            break


def job(args):
    run_cell(*args)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "regimes":
        jobs = [("tumble_l6.67_Ca0.005", 0.005, 6.67, 1e-4, 20),
                ("tread_l0.4_Ca0.5", 0.5, 0.4, 5e-4, 40),
                ("transition_l0.417_Ca0.113", 0.113, 0.417, 2.5e-4, 40)]
    else:
        jobs = [(f"fischer_g{g:g}", 28.9e-3 * g * 3.91e-6 / 6e-6, 10 / 28.9, 4e-4, 70)
                for g in (61.8, 122.3, 249.9)]
    if len(sys.argv) > 2:                 # one case by index
        jobs = [jobs[int(sys.argv[2])]]
    for j in jobs:
        p = os.path.join(RESULTS, f"t2_rbc_trace_{j[0]}.csv")
        if os.path.exists(p):
            os.remove(p)
    pmap(job, jobs, workers=int(os.environ.get("WORKERS", "1")))
