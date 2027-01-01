"""Tier 1: Hasimoto drag (periodic cubic array), Jeffery orbits, and the
small-deformation capsule D = 25 Ca / 12.

Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t1_particles.py
"""
from common import *


def hasimoto_K(c, full=True):
    """Drag factor of a simple cubic array, F = 6 pi mu R U K (Hasimoto 1959;
    higher terms of Sangani & Acrivos 1982, as used in tests/v30/test_spheres.cpp)."""
    c13 = np.cbrt(c)
    d = 1 - 1.7601 * c13 + c - 1.5593 * c * c
    if full:
        d += 3.9799 * c13 ** 8 - 3.0734 * c13 ** 10
    return 1 / d


def effective_radius(F, U, mu, L):
    lo, hi = 0.1, 0.45 * L
    for _ in range(100):
        m = 0.5 * (lo + hi)
        drag = 6 * np.pi * mu * m * U * hasimoto_K(4 / 3 * np.pi * m ** 3 / L ** 3)
        lo, hi = (m, hi) if drag < F else (lo, m)
    return m


def hasimoto(job):
    series, R, L, tau, retraction = job
    mu = (tau - 0.5) / 3
    f = sc.LBFluid_D3Q19(params(L, L, L, tau=tau, g=(1e-6, 0, 0)))
    f.initialize()
    sp = sc.SphereParams()
    sp.retraction = retraction
    sus = sc.SphereSuspension_D3Q19(f, sp)
    s = sc.RigidSphere()
    s.center = [(L - 1) / 2] * 3
    s.radius = R
    s.fixed = True
    sus.addSphere(s)
    last = 0.0
    for k in range(800):
        sus.run(250)
        U = float(np.mean(f.velocity(0)))
        if k > 4 and abs(U - last) < 2e-6 * abs(U):
            break
        last = U
    F = sus.sphere(0).force[0]
    phi = 4 / 3 * np.pi * R ** 3 / L ** 3
    ratio = F / (6 * np.pi * mu * R * U * hasimoto_K(phi))
    append_csv("t1_hasimoto.csv", dict(series=series, R=R, L=L, tau=tau, retraction=retraction,
                                       phi=phi, steps=(k + 1) * 250, drag_over_theory=ratio,
                                       Rh_over_R=effective_radius(F, U, mu, L) / R))


def jeffery_angle(gt, r):
    """Angle turned from the flow axis: tan(phi) = tan(gt / (r + 1/r)) / r (Jeffery 1922)."""
    u = gt / (r + 1 / r)
    return np.arctan2(np.sin(u) / r, np.cos(u)) + 2 * np.pi * np.floor((u + np.pi) / (2 * np.pi))


def jeffery(job):
    label, axes, ny, nx = job
    r = axes[0] / axes[1]
    a_max = max(axes)
    gamma = 0.18 / 6 / a_max ** 2          # Re_p = gamma a_max^2 / nu = 0.18
    Uw = gamma * ny / 2
    f = couette(nx, ny, nx, Uw)
    sus = sc.SphereSuspension_D3Q19(f, sc.SphereParams())
    s = sc.RigidSphere()
    s.center = [(nx - 1) / 2, (ny - 1) / 2, (nx - 1) / 2]
    s.semi_axes = list(axes)
    s.density = 1.0
    sus.addSphere(s)
    half = np.pi * (r + 1 / r) / gamma
    chunk = max(1, int(half / 100))
    t, turned, prev, trace, t_half = 0, 0.0, 0.0, [], None
    while t < 2.4 * half:
        sus.run(chunk)
        t += chunk
        e = np.array(sus.sphere(0).axis[0])
        phi = np.arctan2(e[1], e[0])
        d = (phi - prev + 1.5 * np.pi) % np.pi - 0.5 * np.pi
        prev = phi
        if t_half is None and abs(turned + d) >= np.pi:
            t_half = t - chunk + chunk * (np.pi - abs(turned)) / abs(d)
        turned += d
        trace.append(dict(gamma_t=t * gamma, angle=abs(turned),
                          jeffery=float(jeffery_angle(t * gamma, r))))
    write_csv(f"t1_jeffery_trace_{label}_{int(min(axes))}.csv", trace)
    append_csv("t1_jeffery.csv", dict(shape=label, a1=axes[0], a2=axes[1], a3=axes[2], ny=ny, nx=nx,
                                      Re_p=0.18, half_turn_over_jeffery=t_half / half))


def capsule(job):
    R, level, gammaR = job
    Ca = 0.0125
    rows = capsule_in_shear(Ca, R, level, gammaR / R, 0.6)
    write_csv(f"t1_capsule_trace_R{int(R)}_gR{gammaR:g}.csv", rows)
    last = rows[-1]
    append_csv("t1_capsule.csv", dict(Ca=Ca, R=R, vertices=10 * 4 ** level + 2, gamma_R=gammaR,
                                      Re=gammaR * R * 6, D=last["D"],
                                      D_over_theory=last["D"] / (25 * Ca / 12),
                                      angle_over_pi=last["angle_over_pi"],
                                      volume_ratio=last["volume_ratio"]))


def run(job):
    kind, args = job
    {"h": hasimoto, "j": jeffery, "c": capsule}[kind](args)


if __name__ == "__main__":
    for n in ("t1_hasimoto.csv", "t1_jeffery.csv", "t1_capsule.csv"):
        if os.path.exists(os.path.join(RESULTS, n)):
            os.remove(os.path.join(RESULTS, n))
    jobs = []
    for R, L in ((2, 16), (3, 24), (4, 32), (6, 48), (8, 64)):
        for ret in (0.0, -1.0):
            jobs.append(("h", ("resolution", R, L, 1.0, ret)))
    for R in (3, 5, 9, 12):                       # volume fraction, default markers
        jobs.append(("h", ("volume_fraction", R, 48, 1.0, -1.0)))
    for tau in (0.7, 1.5):                        # other relaxation times
        jobs.append(("h", ("tau", 4, 32, tau, -1.0)))
    for b, ny, nx in ((3, 48, 32), (4, 64, 44), (5, 80, 54)):
        jobs.append(("j", ("prolate2", (2 * b, b, b), ny, nx)))
    jobs.append(("j", ("prolate3", (10.5, 3.5, 3.5), 64, 56)))
    jobs.append(("j", ("oblate2", (3, 6, 6), 48, 40)))
    for R, level in ((6, 3), (9, 4), (12, 4)):
        jobs.append(("c", (R, level, 0.003)))
    jobs.append(("c", (9, 4, 0.001)))             # inertia check
    jobs.sort(key=lambda j: {"c": 0, "j": 1, "h": 2}[j[0]])
    pmap(run, jobs, workers=int(os.environ.get("WORKERS", "2")))
