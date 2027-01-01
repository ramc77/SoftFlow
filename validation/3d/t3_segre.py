"""Tier 3: Segre-Silberberg migration of a neutrally buoyant sphere in a round tube.

Tube of radius Rt along x (solid mask, half-way bounce-back), periodic length L,
body force. Released at two radii; the equilibrium radius is compared with about
0.6 Rt (Segre & Silberberg 1961, as stated in the literature).
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t3_segre.py [0|1|long]
"""
from common import *


def tube_mask(nx, n, Rt):
    c = (n - 1) / 2
    z, y = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    return np.repeat((np.hypot(y, z) > Rt)[:, :, None], nx, axis=2)


def job(args):
    Re, Rt, a, r0, L, tau, t_end = args
    nu = (tau - 0.5) / 3
    U = Re * nu / (2 * Rt)                  # mean velocity: Re = u0 Rt / nu, u0 = 2 U
    g = 8 * nu * U / Rt ** 2
    n = int(2 * Rt) + 4
    f = sc.LBFluid_D3Q19(params(L, n, n, tau=tau, g=(g, 0, 0)))
    mask = tube_mask(L, n, Rt)
    f.setSolidMask(mask.astype(np.uint8))
    c = (n - 1) / 2
    z, y = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    prof = np.where(np.hypot(y, z) <= Rt, 2 * U * (1 - (y ** 2 + z ** 2) / Rt ** 2), 0.0)
    ux = np.repeat(prof[:, :, None], L, axis=2)
    zero = np.zeros(ux.size)
    f.initializeFields(np.ones(ux.size), ux.ravel(), zero, zero)
    sus = sc.SphereSuspension_D3Q19(f, sc.SphereParams())
    s = sc.RigidSphere()
    s.center = [L / 2, c + r0 * Rt, c]
    s.radius = a
    s.density = 1.0
    s.velocity = [float(2 * U * (1 - r0 ** 2)), 0, 0]
    sus.addSphere(s)
    chunk, t, x_trav = 500, 0, 0.0
    name = f"t3_segre_trace_Re{Re:g}_r{r0:g}" + ("" if L == 64 else f"_L{L}") + ".csv"
    p = os.path.join(RESULTS, name)
    if os.path.exists(p):
        os.remove(p)
    while t < t_end:
        sus.run(chunk)
        t += chunk
        sp = sus.sphere(0)
        x = np.array(sp.center)
        x_trav += sp.velocity[0] * chunk
        append_csv(name, dict(step=t, Re=Re, Rt=Rt, a=a, r0=r0,
                              r_over_Rt=float(np.hypot(x[1] - c, x[2] - c) / Rt),
                              axial_travel_over_D=x_trav / (2 * Rt),
                              U_mean=float(np.array(f.velocity(0))[~mask].mean())))


if __name__ == "__main__":
    # a/R = 0.1 and Re = u0 R / nu as in the reference data; Re is set from the
    # empty-tube centreline velocity u0 = 2 U.
    jobs = [(100.0, 30.0, 3.0, r0, 64, 0.58, 250000) for r0 in (0.3, 0.8)]
    if sys.argv[1:] == ["long"]:          # periodic-length control
        jobs = [(100.0, 30.0, 3.0, 0.8, 128, 0.58, 110000)]
    elif len(sys.argv) > 1:               # one release point by index
        jobs = [jobs[int(sys.argv[1])]]
    pmap(job, jobs, workers=int(os.environ.get("WORKERS", "2")))
