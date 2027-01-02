"""Tier 1: the apparent size of a capsule. A stiff, neutrally shaped spherical capsule is
pulled through a periodic box (edge 5 R) and its drift speed gives the radius of the
rigid sphere with the same drag (Sangani & Acrivos 1982 series for a cubic array).

Markers on the membrane, inside it (capsule_retraction = -1), and a rigid sphere as
control. The early value is the minimum over the samples, the late one the last: for a
stiff capsule the apparent radius keeps growing slowly.
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t1_capsule_drag.py
"""
from common import *


def apparent_radius(U, W, n, mu):
    lo, hi = 1.0, n / 2
    for _ in range(60):
        a = (lo + hi) / 2
        c = 4 / 3 * np.pi * a ** 3 / n ** 3
        K = 1 - 1.7601 * c ** (1 / 3) + c - 1.5593 * c ** 2 + 3.9799 * c ** (8 / 3) - 3.0734 * c ** (10 / 3)
        lo, hi = (a, hi) if W / (6 * np.pi * mu * a) * K > U else (lo, a)
    return lo


def case(job):
    R, kind, level, tau = job
    n, mu = int(round(5 * R)), (tau - 0.5) / 3
    W = 0.004 * 6 * np.pi * mu * R
    f = sc.LBFluid_D3Q19(params(n, n, n, tau=tau, g=(-W / n ** 3, 0, 0)))
    f.initializeFields(np.ones(n ** 3), *[np.zeros(n ** 3)] * 3)
    sp = sc.SphereParams()
    sp.membrane_iterations, sp.iterations = 4, 5
    sp.capsule_retraction = -1.0 if kind == "retracted" else 0.0
    sp.gravity = [1.0, 0, 0] if kind != "rigid" else [0.0, 0, 0]
    s = sc.SphereSuspension_D3Q19(f, sp)
    c = np.array([0.13, 0.27, 0.41]) + (n - 1) / 2
    if kind == "rigid":
        b = sc.RigidSphere()
        b.radius, b.density, b.center, b.external_force = R, 1.0, list(c), [W, 0, 0]
        s.addSphere(b)
        pos = lambda: s.sphere(0).center[0]
    else:
        m = sc.TriMesh.icosphere(level, R)
        m.x = (np.array(m.x) + c).tolist()
        p = sc.MembraneParams3D()
        p.law = sc.MembraneLaw3D.SKALAK
        p.Gs, p.C, p.kb, p.kV = 0.05, 10.0, 0.01 * R * R, 0.5
        p.density = 1 + W / sc.Membrane3D(m, sc.MembraneParams3D()).volume()
        s.addCapsule(m, p)
        pos = lambda: s.capsule(0).centroid()[0]
    T, h = int(0.25 * n * n / mu) // 5, []
    for _ in range(5):
        x0 = pos()
        s.run(T)
        h.append(apparent_radius((pos() - x0) / T - float(np.array(f.velocity(0)).mean()), W, n, mu) - R)
    return dict(R=R, kind=kind, mesh_level=level, tau=tau, offset_early=round(min(h), 3), offset_late=round(h[-1], 3))


if __name__ == "__main__":
    jobs = [(R, k, 3, 1.0) for R in (6.0, 4.0, 3.0) for k in ("membrane", "retracted", "rigid") if (R, k) != (3.0, "rigid")]
    jobs += [(4.0, "membrane", 3, 0.7), (4.0, "membrane", 3, 1.5), (4.0, "membrane", 4, 1.0), (4.0, "retracted", 4, 1.0)]
    rows = pmap(case, jobs)
    for r in rows:
        print(r)
    write_csv("t1_capsule_drag.csv", rows)
