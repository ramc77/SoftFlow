"""Diagnostic for the red-cell tube disagreement: does a cell act larger than it is?

One red cell on the axis of a round tube (D = 12 um, periodic length 10 um),
the same physical problem at several resolutions (Rc = nodes per cell radius).
The excess resistance over the empty tube at the same resolution,
U_empty / U_cell - 1, should not depend on Rc if the cell size is resolved.
Settings follow t3_tube.py, except viscosity ratio 1 and semi-implicit force.
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t3_diag.py Rc [D_um] [mesh_level]
"volume" or "retract" as a 4th argument (mesh_level 0: default) holds the volume
(kV = 10 G_s), "retract" with the markers inside the membrane; 5 samples, results in
t3_diag_retraction.csv.
"""
import sys

from common import *

R_UM = 3.91


def run(Rc, D_um, cell, tau=1.0, U=0.025, Ca=0.34, level=0, tag="", kV=0.0, retraction=0.0, samples=16):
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
    level = level or (3 if Rc < 9 else 4)      # 642 or 2562 vertices
    sp = sc.SphereParams()
    sp.membrane_iterations = 4
    sp.capsule_retraction = retraction
    sus = sc.SphereSuspension_D3Q19(f, sp)
    if cell:
        Gs = mu * (8 * U / (2 * Re)) * Rc / Ca
        p = sc.MembraneParams3D()
        p.law = sc.MembraneLaw3D.SKALAK
        p.Gs, p.C, p.kb, p.kA = Gs, 100.0, 2 * 0.0025 * Gs * Rc * Rc / np.sqrt(3), Gs
        p.kV = kV * Gs
        m = sc.TriMesh.redCell(level, Rc)
        x = np.array(m.x)
        m.x = (np.array([L / 2, c, c]) + np.c_[x[:, 2], x[:, 0], x[:, 1]]).tolist()
        sus.addCapsule(m, p)
        V0 = sus.capsule(0).volume()
    chunk = int(250 * Rc)
    nchunk = samples if cell else 6                  # the same physical time at every Rc
    history = []
    for k in range(nchunk):
        sus.run(chunk)
        Um = float(np.array(f.velocity(0))[~mask].mean())
        history.append(Um)
        if cell:                                # history: flow, position, shape
            cap = sus.capsule(0)
            v = np.array(cap.positions)
            cm = np.array(cap.centroid())
            ext = np.ptp(v, axis=0) / Rc
            append_csv(f"t3_diag_history{tag}.csv", dict(
                Rc=Rc, D_um=D_um, step=(k + 1) * chunk, U=Um,
                off_axis=float(np.hypot(cm[1] - c, cm[2] - c)) / Rc,
                len_x=ext[0], len_y=ext[1], len_z=ext[2], volume_ratio=cap.volume() / V0,
                min_wall_gap=(Re - np.hypot(v[:, 1] - c, v[:, 2] - c).max()) / Rc))
    if samples != 16:
        return history, cap.volume() / V0 if cell else 1.0
    return Um, nchunk * chunk


if __name__ == "__main__":
    Rc, D_um = float(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    U0, _ = run(Rc, D_um, cell=False)
    if len(sys.argv) > 4:
        mode = sys.argv[4]
        h, V = run(Rc, D_um, cell=True, level=int(sys.argv[3]), tag="_" + mode, kV=10.0,
                   retraction=-1.0 if mode == "retract" else 0.0, samples=5)
        row = dict(Rc=Rc, mode=mode, excess_mean_last3=round(U0 / np.mean(h[2:]) - 1, 3), volume_ratio=round(V, 3))
        row.update({f"excess_{i + 1}": round(U0 / u - 1, 3) for i, u in enumerate(h)})
        append_csv("t3_diag_retraction.csv", row)
        print(row)
        sys.exit()
    level = int(sys.argv[3]) if len(sys.argv) > 3 else 0     # mesh refinement
    tag = f"_level{level}" if level else ""
    U1, steps = run(Rc, D_um, cell=True, level=level, tag=tag)
    append_csv(f"t3_diag_single_cell{tag}.csv", dict(Rc=Rc, D_um=D_um, U_empty=U0, U_cell=U1,
                                               excess=U0 / U1 - 1, steps=steps))
    print(f"Rc {Rc:g}: excess resistance {U0 / U1 - 1:.4f}  ({steps} steps)")
