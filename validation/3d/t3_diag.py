"""Diagnostic for the red-cell tube disagreement: does a cell act larger than it is?

One red cell on the axis of a round tube (D = 12 um, periodic length 10 um),
the same physical problem at several resolutions (Rc = nodes per cell radius).
The excess resistance over the empty tube at the same resolution,
U_empty / U_cell - 1, should not depend on Rc if the cell size is resolved.
Settings follow t3_tube.py, except viscosity ratio 1 and semi-implicit force.
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t3_diag.py Rc [D_um]
"""
import sys

from common import *

R_UM = 3.91


def run(Rc, D_um, cell, tau=1.0, U=0.025, Ca=0.34):
    dx = R_UM / Rc
    Rt = D_um / 2 / dx
    mu = (tau - 0.5) / 3
    n = int(np.ceil(2 * Rt)) + 4
    c = (n - 1) / 2
    L = int(round(10.0 / dx))
    z, y = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    disc = np.hypot(y, z) <= Rt
    Re = float(np.sqrt(disc.sum() / np.pi))
    mask = np.repeat((~disc)[:, :, None], L, axis=2)
    g = 8 * mu * U / Re ** 2
    f = sc.LBFluid_D3Q19(params(L, n, n, tau=tau, g=(g, 0, 0)))
    f.setSolidMask(mask.astype(np.uint8))
    prof = np.where(disc, 2 * U * np.clip(1 - (y ** 2 + z ** 2) / Re ** 2, 0, 1), 0.0)
    ux = np.repeat(prof[:, :, None], L, axis=2).ravel()
    f.initializeFields(np.ones(ux.size), ux, 0 * ux, 0 * ux)
    sp = sc.SphereParams()
    sp.membrane_iterations = 4
    sus = sc.SphereSuspension_D3Q19(f, sp)
    if cell:
        Gs = mu * (8 * U / (2 * Re)) * Rc / Ca
        p = sc.MembraneParams3D()
        p.law = sc.MembraneLaw3D.SKALAK
        p.Gs, p.C, p.kb, p.kA = Gs, 100.0, 2 * 0.0025 * Gs * Rc * Rc / np.sqrt(3), Gs
        m = sc.TriMesh.redCell(3 if Rc < 9 else 4, Rc)
        x = np.array(m.x)
        m.x = (np.array([L / 2, c, c]) + np.c_[x[:, 2], x[:, 0], x[:, 1]]).tolist()
        sus.addCapsule(m, p)
    chunk, hist = int(250 * Rc), []
    for k in range(40):                         # until the flow rate is steady
        sus.run(chunk)
        hist.append(float(np.array(f.velocity(0))[~mask].mean()))
        if k >= 3 and abs(hist[-1] / hist[-2] - 1) < 2e-3 and abs(hist[-2] / hist[-3] - 1) < 2e-3:
            break
    return hist[-1], (k + 1) * chunk


if __name__ == "__main__":
    Rc, D_um = float(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    U0, _ = run(Rc, D_um, cell=False)
    U1, steps = run(Rc, D_um, cell=True)
    append_csv("t3_diag_single_cell.csv", dict(Rc=Rc, D_um=D_um, U_empty=U0, U_cell=U1,
                                               excess=U0 / U1 - 1, steps=steps))
    print(f"Rc {Rc:g}: excess resistance {U0 / U1 - 1:.4f}  ({steps} steps)")
