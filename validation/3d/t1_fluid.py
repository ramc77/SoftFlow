"""Tier 1: square duct and 3D Beltrami (ABC) flow, grid convergence.

Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t1_fluid.py
"""
from common import *


def duct_exact(N, g, mu, terms=200):
    c = np.arange(N) + 0.5 - N / 2
    Z, Y = np.meshgrid(c, c, indexing="ij")
    a, s = N / 2, 0.0
    for n in range(1, terms, 2):
        k = n * np.pi / (2 * a)
        # cosh(kz)/cosh(ka) written to avoid overflow
        r = (np.exp(k * (np.abs(Z) - a)) + np.exp(-k * (np.abs(Z) + a))) / (1 + np.exp(-2 * k * a))
        s = s + (-1) ** ((n - 1) // 2) / n ** 3 * (1 - r) * np.cos(k * Y)
    return 16 * a ** 2 * g / (mu * np.pi ** 3) * s


def duct(job):
    lattice, coll, N = job
    tau = 0.8
    mu = (tau - 0.5) / 3
    g = 0.02 * mu / N ** 2 / 0.0737          # centre velocity ~ 0.02 * const
    f = getattr(sc, "LBFluid_" + lattice)(params(3, N, N, tau=tau, collision=coll, walls="yz", g=(g, 0, 0)))
    f.initialize()
    exact = duct_exact(N, g, mu)
    nu = mu
    chunk = int(max(50, 0.05 * N * N / nu))
    prev, t = None, 0
    while t < 200 * chunk:
        f.run(chunk)
        t += chunk
        u = np.array(f.velocity(0))[:, :, 1]
        if prev is not None and np.abs(u - prev).max() < 1e-9 * np.abs(u).max():
            break
        prev = u
    err = np.linalg.norm(u - exact) / np.linalg.norm(exact)
    return dict(case="square_duct", lattice=lattice, collision=coll, N=N, tau=tau, steps=t, L2_rel=err)


def beltrami(job):
    """ABC flow u=(A sin kz + C cos ky, B sin kx + A cos kz, C sin ky + B cos kx):
    an exact Navier-Stokes solution decaying as exp(-nu k^2 t), p + |u|^2/2 = const."""
    coll, N, tau = job
    nu = (tau - 0.5) / 3
    U0 = 0.02 * 16 / N                       # diffusive scaling: Re fixed, Ma -> 0
    k = 2 * np.pi / N
    A = B = C = U0
    z, y, x = np.meshgrid(*[np.arange(N) * k] * 3, indexing="ij")
    u = [A * np.sin(z) + C * np.cos(y), B * np.sin(x) + A * np.cos(z), C * np.sin(y) + B * np.cos(x)]
    ke = sum(v * v for v in u)
    rho = 1 - 1.5 * (ke - ke.mean())
    f = sc.LBFluid_D3Q19(params(N, N, N, tau=tau, collision=coll))
    f.initializeFields(rho.ravel(), u[0].ravel(), u[1].ravel(), u[2].ravel())
    T = int(round(np.log(2) / (nu * k * k)))  # amplitude halves
    f.run(T)
    d = np.exp(-nu * k * k * T)
    num = sum(((np.array(f.velocity(a)) - u[a] * d) ** 2).sum() for a in range(3))
    den = sum(((u[a] * d) ** 2).sum() for a in range(3))
    return dict(case="beltrami_3d", lattice="D3Q19", collision=coll, N=N, tau=tau, steps=T,
                L2_rel=float(np.sqrt(num / den)))


if __name__ == "__main__":
    jobs = [("D3Q19", c, n) for c in ("TRT", "BGK") for n in (8, 16, 32, 64)] + \
           [("D3Q27", "TRT", n) for n in (8, 16, 32, 64)]
    if "beltrami" not in sys.argv:
        write_csv("t1_duct.csv", pmap(duct, jobs))
    jobs = [(c, n, t) for c in ("TRT", "BGK") for n in (16, 32, 64, 96) for t in (0.8,)]
    write_csv("t1_beltrami.csv", pmap(beltrami, jobs, workers=4))
