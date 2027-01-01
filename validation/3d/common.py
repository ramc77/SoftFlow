"""Shared helpers for the 3D validation scripts (SoftFlow 3D).

Developed by Prof. Ram.

Conventions: lattice units (dx = dt = rho0 = 1); the C++ core is used directly,
so ny is the number of FLUID rows and the half-way walls are ny apart.
Run the scripts from any directory:  python validation/3d/<script>.py
"""
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import softflow_core as sc

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

F = sc.LBFace
PERIODIC6 = [F.PERIODIC] * 6


def params(nx, ny, nz, tau=1.0, collision="TRT", walls="", wall_u=None, g=(0, 0, 0)):
    """LBFluidParams; walls is a subset of "yz"; wall_u = U for Couette (+-U on y)."""
    p = sc.LBFluidParams()
    p.nx, p.ny, p.nz = int(nx), int(ny), int(nz)
    p.tau = tau
    p.collision = getattr(sc.LBCollision, collision)
    faces = list(PERIODIC6)
    if "y" in walls:
        faces[2] = faces[3] = F.WALL
    if "z" in walls:
        faces[4] = faces[5] = F.WALL
    p.faces = faces
    if wall_u is not None:
        wv = [[0.0, 0.0, 0.0] for _ in range(6)]
        wv[2], wv[3] = [-wall_u, 0.0, 0.0], [wall_u, 0.0, 0.0]
        p.wall_velocity = wv
    p.body_force = list(g)
    return p


def couette(L, gap, nz, Uw, tau=1.0):
    """Fluid between walls moving at -+Uw (x), started on the linear profile."""
    f = sc.LBFluid_D3Q19(params(L, gap, nz, tau=tau, walls="y", wall_u=Uw))
    n = L * gap * nz
    y = (np.arange(n) // L) % gap
    z = np.zeros(n)
    f.initializeFields(np.ones(n), Uw * (2 * (y + 0.5) / gap - 1), z, z)
    return f


def write_csv(name, rows):
    path = os.path.join(RESULTS, name)
    keys = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def read_csv(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def pmap(func, jobs, workers=None):
    """Independent single-thread runs side by side (start with OMP_NUM_THREADS=1)."""
    workers = workers or os.cpu_count()
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(func, jobs, chunksize=1)


def order(h, err):
    """Least-squares slope of log(err) against log(h)."""
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def append_csv(name, row):
    """Add one result row at once (safe from several processes; survives restarts)."""
    import fcntl
    path = os.path.join(RESULTS, name)
    with open(path, "a", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        w = csv.DictWriter(fh, fieldnames=list(row))
        if fh.tell() == 0:
            w.writeheader()
        w.writerow(row)
        fh.flush()


def capsule_in_shear(Ca, R, level, gamma, t_end, confinement=8, tau=1.0, nsample=100,
                     law="NEO_HOOKEAN"):
    """Initially spherical capsule midway between walls confinement*R apart
    (periodic in x and z). Ca = mu gamma R / G_s. Returns the time series."""
    L = int(round(confinement * R))
    mu = (tau - 0.5) / 3
    f = couette(L, L, L, gamma * L / 2, tau=tau)
    sus = sc.SphereSuspension_D3Q19(f, sc.SphereParams())
    mp_ = sc.MembraneParams3D()
    mp_.law = getattr(sc.MembraneLaw3D, law)
    mp_.Gs = mu * gamma * R / Ca
    c = (L - 1) / 2
    sus.addCapsule(sc.TriMesh.icosphere(level, R, [c, c, c]), mp_)
    V0 = sus.capsule(0).volume()
    steps = int(round(t_end / gamma))
    chunk = max(1, steps // nsample)
    rows, t = [], 0
    while t < steps:
        sus.run(chunk)
        t += chunk
        cap = sus.capsule(0)
        D, angle = cap.taylorD(0, 1)
        rows.append(dict(gamma_t=round(t * gamma, 5), D=D, angle_over_pi=angle / np.pi,
                         volume_ratio=cap.volume() / V0))
    return rows
