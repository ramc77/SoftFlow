"""Quasi-2D (Hele-Shaw) theory used by SoftFlow v2.0 (docs/quasi2d.md).

Everything here is plain lubrication theory for a disc-like particle of
thickness ``b`` between plates a distance ``H`` apart, separated from the
bottom and top plates by films ``h1`` and ``h2`` (h1 + b + h2 = H), with
Darcy flow u = -(H^2 / 12 mu) grad p around it. Any consistent units work
(lattice units in SoftFlow).

Functions
---------
column(H, b, h1=None, h2=None)       effective depths and coefficients of the column
disc_speed_ratio(H, h1, h2)          U / u_inf of a free disc in a uniform flow (R >> H)
disc_dipole(H, h1, h2)               dipole strength zeta: disturbance zeta R^2 grad(u.r / r^2)
disc_mobility(H, h1, h2, R, mu)      U per 3D force for a disc pushed through quiescent fluid
bretherton_film(H, mu, U, gamma)     film of a pancake droplet, 0.643 (H/2)(3 Ca)^(2/3)
ring_moduli(G3d, k_bend3d, ...)      3D shell moduli -> the ring moduli SoftFlow uses
bond_params(...)                     3D receptor-ligand bonds -> SoftFlow adhesion inputs
crystal_frequencies(...)             phonons of a 1D crystal of discs in a channel
                                     (Beatus, Tlusty & Bar-Ziv, Nature Phys. 2, 743 (2006))
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

__all__ = ["column", "disc_speed_ratio", "disc_dipole", "disc_mobility", "bretherton_film",
           "ring_moduli", "bond_params", "dipole_velocity", "crystal_velocities",
           "crystal_frequencies"]


def _films(H: float, b: float, h1: Optional[float], h2: Optional[float]):
    free = H - b
    if free < 0:
        raise ValueError("thickness exceeds the gap")
    if h1 is None and h2 is None:
        h1 = h2 = 0.5 * free
    elif h1 is None:
        h1 = free - h2
    elif h2 is None:
        h2 = free - h1
    if h1 <= 0 or h2 <= 0:
        raise ValueError("films must be > 0")
    if abs(h1 + h2 + b - H) > 1e-9 * H:
        raise ValueError("h1 + b + h2 must equal H")
    return float(h1), float(h2)


def column(H: float, b: float, h1: Optional[float] = None, h2: Optional[float] = None,
           nu: float = 1.0, rho: float = 1.0) -> Dict[str, float]:
    """Column of a particle (same numbers as the C++ Quasi2DColumns::columnFor).

    Returns d_eff = (H + b)/2 (pressure depth), z = h1 h2/(h1 + h2),
    depth D = d_eff + (h1^3 + h2^3)/(12 z d_eff) (lattice force = F_3D / D),
    velocity_scale H / D, slip K/d_eff with K = (h1^3 + h2^3)/(12 mu), and the
    footprint friction rate kappa_in = nu H / (z d_eff D).
    """
    h1, h2 = _films(H, b, h1, h2)
    z = h1 * h2 / (h1 + h2)
    leak = (h1 ** 3 + h2 ** 3) / 12.0
    d_eff = 0.5 * (H + b)
    D = d_eff + leak / (z * d_eff)
    return dict(H=H, b=b, h1=h1, h2=h2, beta=b / H, z=z, d_eff=d_eff, depth=D,
                velocity_scale=H / D, slip=leak / (nu * rho * d_eff),
                kappa_in=nu * H / (z * d_eff * D), kappa_out=12.0 * nu / H ** 2,
                buoyancy_scale=b / D)


def disc_speed_ratio(H: float, h1: float, h2: float) -> float:
    """Free disc in a uniform Darcy flow u_inf, R >> H (exact lubrication):

        U / u_inf = 24 H z d_eff / (H^3 + 12 z d_eff^2 + h1^3 + h2^3).

    Limits: 3/2 for a vanishing sheet at mid-gap; 24 z / H -> 0 as the films
    vanish (a particle that fills the gap is held by its films)."""
    b = H - h1 - h2
    z = h1 * h2 / (h1 + h2)
    d = 0.5 * (H + b)
    return 24.0 * H * z * d / (H ** 3 + 12.0 * z * d * d + h1 ** 3 + h2 ** 3)


def disc_dipole(H: float, h1: float, h2: float) -> float:
    """Dipole strength zeta of a free disc: the depth-averaged disturbance is
    zeta R^2 grad((u_inf . r) / r^2). zeta = 1 for a fixed post and
    0 <= zeta <= 1 for every column with h1 + b + h2 = H. A disc can outrun
    the Darcy flow and still have zeta > 0 (b = H/2, films H/4: U/u_inf = 1.2,
    zeta = 1/15), so zeta = 1 - U/u_inf is not a general relation."""
    b = H - h1 - h2
    z = h1 * h2 / (h1 + h2)
    d = 0.5 * (H + b)
    kM = 12.0 / H ** 2 * (d * d * z + (h1 ** 3 + h2 ** 3) / 12.0)   # k M with mu = 1
    return (H - kM) / (H + kM)


def disc_mobility(H: float, h1: float, h2: float, R: float, mu: float) -> float:
    """Speed per 3D force of a disc (radius R >> H) pushed through fluid at
    rest between the plates (sedimentation in a tilted cell):
    U = F / (pi R^2) * (z / mu) (K + H/k) / (M + H/k), k = 12 mu / H^2."""
    b = H - h1 - h2
    z = h1 * h2 / (h1 + h2)
    d = 0.5 * (H + b)
    K = (h1 ** 3 + h2 ** 3) / (12.0 * mu)
    M = d * d * z / mu + K
    Hk = H ** 3 / (12.0 * mu)
    return (z / mu) * (K + Hk) / (M + Hk) / (math.pi * R * R)


def bretherton_film(H: float, mu: float, U: float, gamma: float) -> float:
    """Lubricating film of a pancake droplet moving at U between plates H apart
    (Bretherton, J. Fluid Mech. 10, 166 (1961); Park & Homsy, J. Fluid Mech.
    139, 291 (1984)): h = 0.643 (H/2) (3 Ca)^(2/3), Ca = mu U / gamma."""
    return 0.643 * 0.5 * H * (3.0 * mu * abs(U) / gamma) ** (2.0 / 3.0)


def ring_moduli(G3d: float, k_bend3d: float, H: float, b: float, R: float,
                h1: Optional[float] = None, h2: Optional[float] = None,
                faces: bool = True) -> Dict[str, float]:
    """Ring moduli (lattice per-depth units) that SoftFlow uses for a shell of
    surface modulus G3d and bending modulus k_bend3d (done automatically when
    ``particle_type(thickness=...)`` is given): stretch G3d (b + 2R)/D with
    faces (elongation-mode energy of the two faces plus the rim band),
    G3d b / D without; bending k_bend3d b / D."""
    c = column(H, b, h1, h2)
    D = c["depth"]
    return dict(G_ring=G3d * ((b + 2.0 * R) if faces else b) / D, k_bend_ring=k_bend3d * b / D, depth=D)


def bond_params(k_bond3d: float, F_crit3d: float, receptor_density: float, H: float, b: float,
                site_spacing: float = 1.0, h1: Optional[float] = None,
                h2: Optional[float] = None) -> Dict[str, float]:
    """3D receptor-ligand bonds on the rim band -> SoftFlow adhesion inputs.

    A rim band of height b with ``receptor_density`` bonds per area holds
    n = receptor_density * b * site_spacing bonds per 2D receptor site. The
    site lumps them (equal load sharing): k_bond = n k_bond3d and
    F_crit = n F_crit3d (the Bell rate of the lumped site at load F
    equals the single-bond rate at F / n). These are 3D values: the solver
    divides the bond force on a particle by its depth D (until v2.0.1 it did
    not, and this function returned values already divided by D). Scale
    F_catch and F_slip of the catch-slip model by ``bonds_per_site`` too. Pass the results to
    ``sim.adhesion(k_bond=..., F_crit=..., receptor_spacing=site_spacing)``."""
    c = column(H, b, h1, h2)
    n = receptor_density * b * site_spacing
    return dict(k_bond=n * k_bond3d, F_crit=n * F_crit3d,
                receptor_spacing=site_spacing, bonds_per_site=n, depth=c["depth"])


# ── point-dipole theory of confined-particle interactions ─────────────────

def dipole_velocity(dx, dy, px: float, py: float, W: Optional[float] = None,
                    y_src=None, n_images: int = 30, include_direct: bool = True) -> np.ndarray:
    """Velocity at offset (dx, dy) from a 2D potential dipole of moment
    (px, py) (phi = p . r / r^2). Arrays broadcast. With a channel 0 < y < W
    (no-flux walls), ``y_src`` is the source's y and the image series of the
    strip is summed (images at 2jW + y_src with moment (px, py) and at
    2jW - y_src with moment (px, -py)); ``include_direct=False`` leaves out
    the source itself (a particle's own wall images)."""
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)

    def one(ddx, ddy, qx, qy):
        r2 = ddx * ddx + ddy * ddy
        pr = qx * ddx + qy * ddy
        return qx / r2 - 2 * pr * ddx / r2 ** 2, qy / r2 - 2 * pr * ddy / r2 ** 2

    if W is None:
        return np.stack(one(dx, dy, px, py))
    y_src = np.asarray(y_src, dtype=float)
    y = y_src + dy
    ux = np.zeros(np.broadcast(dx, y).shape)
    uy = np.zeros_like(ux)
    for j in range(-n_images, n_images + 1):
        for sgn in (1.0, -1.0):
            if j == 0 and sgn > 0 and not include_direct:
                continue
            ys = 2 * j * W + sgn * y_src
            a, b = one(dx, y - ys, px, sgn * py)
            ux = ux + a
            uy = uy + b
    return np.stack([ux, uy])


def crystal_velocities(pos: np.ndarray, u_inf: float, beta: float, zeta: float, R: float,
                       Lx: float, W: Optional[float] = None, n_periods: Optional[int] = None,
                       n_images: int = 30) -> np.ndarray:
    """Velocities of point-dipole discs (x periodic with period Lx): each disc
    moves at beta times the local flow, u_inf plus the disturbances
    zeta R^2 grad(u_inf . r / r^2) of all the others, of their periodic
    copies and (in a channel) of all wall images, its own included."""
    pos = np.asarray(pos, dtype=float)
    n = len(pos)
    if n_periods is None:
        n_periods = 40 if W is None else int(math.ceil(8.0 * W / Lx)) + 2
    px = zeta * R * R * u_inf
    vel = np.zeros_like(pos)
    m = np.arange(-n_periods, n_periods + 1)
    for i in range(n):
        u = np.array([u_inf, 0.0])
        for j in range(n):
            dx = pos[i, 0] - (pos[j, 0] + m * Lx)
            dy = np.full_like(dx, pos[i, 1] - pos[j, 1])
            if i == j:
                keep = m != 0
                u += dipole_velocity(dx[keep], dy[keep], px, 0.0, W, pos[j, 1], n_images).sum(axis=1)
                if W is not None:
                    u += dipole_velocity(np.array([0.0]), np.array([0.0]), px, 0.0, W, pos[j, 1],
                                         n_images, include_direct=False).sum(axis=1)
            else:
                u += dipole_velocity(dx, dy, px, 0.0, W, pos[j, 1], n_images).sum(axis=1)
        vel[i] = beta * u
    return vel


def crystal_frequencies(N: int, a: float, R: float, beta: float, zeta: float, u_inf: float,
                        W: Optional[float] = None, y_line: Optional[float] = None,
                        eps: float = 1e-4) -> Dict[str, np.ndarray]:
    """Linear phonons of a periodic 1D crystal (N discs, spacing a) of point
    dipoles moving along x, from a numerical Jacobian of crystal_velocities.
    Returns k (= 2 pi m / (N a), m = 1 .. N/2) and the angular frequencies
    omega_x (longitudinal) and omega_y (transverse), with the convention
    xi_n ~ exp(i (k n a - omega t)); the real growth rates are returned too
    (zero for a neutral, phonon-like crystal)."""
    Lx = N * a
    y0 = (0.5 * W) if (W is not None and y_line is None) else (y_line or 0.0)
    base = np.array([[n * a, y0] for n in range(N)], dtype=float)
    v0 = crystal_velocities(base, u_inf, beta, zeta, R, Lx, W)
    J = np.zeros((2 * N, 2 * N))
    for j in range(N):
        for c in range(2):
            pp = base.copy()
            pp[j, c] += eps
            vp = crystal_velocities(pp, u_inf, beta, zeta, R, Lx, W)
            pm = base.copy()
            pm[j, c] -= eps
            vm = crystal_velocities(pm, u_inf, beta, zeta, R, Lx, W)
            J[:, 2 * j + c] = ((vp - vm) / (2 * eps)).reshape(-1)
    ks, wx, wy, gx, gy = [], [], [], [], []
    for m in range(1, N // 2 + 1):
        k = 2 * math.pi * m / Lx
        e = np.exp(1j * k * a * np.arange(N))
        for c, (w_out, g_out) in ((0, (wx, gx)), (1, (wy, gy))):
            vec = np.zeros(2 * N, dtype=complex)
            vec[c::2] = e
            lam = (np.conj(vec) @ (J @ vec)) / (np.conj(vec) @ vec)
            # d xi/dt = lam xi with xi ~ exp(-i omega t): omega = i lam
            w_out.append(-lam.imag)
            g_out.append(lam.real)
        ks.append(k)
    return dict(k=np.array(ks), omega_x=np.array(wx), omega_y=np.array(wy),
                growth_x=np.array(gx), growth_y=np.array(gy), u_drift=float(v0[:, 0].mean()))
