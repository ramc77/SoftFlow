"""Tier 3: red cells flowing in a round tube: cell-free layer, Fahraeus effect and
relative apparent viscosity (Pries et al. 1992).

Periodic tube along x driven by a body force, cells of radius 3.91 um on
Rc lattice units, initially in four stacks. Skalak membrane (G_s 5.5 uN/m basis
through Ca), C = 100, viscosity ratio 5. Ca = mu gamma_w Rc / G_s with
gamma_w = 8 U / D (target values; the measured U is reported).
Developed by Prof. Ram.   OMP_NUM_THREADS=4 python t3_tube.py D_um [steps] [control]
D_um = 12 needs the "semi" control (semi-implicit membrane force); explicit, it diverges
after about 200 steps and the run stops with an error (see REPORT.md).
"""
from common import *

R_UM = 3.91
VISC_EVERY = 5                          # viscosity-contrast field update interval (steps)


def main(D_um, steps, Rc=6.0, H=0.30, U=0.025, Ca=0.34, tau=1.0, lam=5.0, contact=True,
         cells=True, tag="", mem_iters=0, retraction=0.0, kV=0.0):
    dx = R_UM / Rc
    Rt = D_um / 2 / dx
    mu = (tau - 0.5) / 3
    n = int(np.ceil(2 * Rt)) + 4
    c = (n - 1) / 2
    z, y = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    disc = np.hypot(y, z) <= Rt
    area = float(disc.sum())                              # lattice cross-section
    Rt_eff = float(np.sqrt(area / np.pi))
    Vc = sc.Membrane3D(sc.TriMesh.redCell(3, Rc), sc.MembraneParams3D()).volume()
    stacks = 4 if D_um >= 18 else 1
    L = 48
    N = int(round(H * area * L / Vc))
    per = int(np.ceil(N / stacks))
    L = max(L, int(np.ceil(per * 4.4)))                   # cell thickness + gap
    N = int(round(H * area * L / Vc))
    per = int(np.ceil(N / stacks))
    assert L / per >= 4.1, (L, per)
    mask = np.repeat((~disc)[:, :, None], L, axis=2)
    eta_guess = 1.4
    g = 8 * mu * U * eta_guess / Rt_eff ** 2
    f = sc.LBFluid_D3Q19(params(L, n, n, tau=tau, g=(g, 0, 0)))
    f.setSolidMask(mask.astype(np.uint8))
    prof = np.where(disc, 2 * U * np.clip(1 - (y ** 2 + z ** 2) / Rt_eff ** 2, 0, 1), 0.0)
    ux = np.repeat(prof[:, :, None], L, axis=2)
    zero = np.zeros(ux.size)
    f.initializeFields(np.ones(ux.size), ux.ravel(), zero, zero)
    sp = sc.SphereParams()
    sp.membrane_iterations = mem_iters      # 4: semi-implicit membrane force
    sp.capsule_retraction = retraction      # -1: markers inside the membrane (drag-calibrated)
    sus = sc.SphereSuspension_D3Q19(f, sp)
    Gs = mu * (8 * U / (2 * Rt_eff)) * Rc / Ca
    p = sc.MembraneParams3D()
    p.law = sc.MembraneLaw3D.SKALAK
    p.Gs, p.C, p.kb, p.kA, p.viscosity_ratio = Gs, 100.0, 2 * 0.0025 * Gs * Rc * Rc / np.sqrt(3), Gs, lam
    p.kV = kV * Gs                          # volume control
    offsets = [(0.0, 0.0)]
    if stacks == 4:            # four stacks at (+-o, +-o); disc axis along the flow
        o = Rc * 1.02
        assert np.hypot(o, o) + Rc < Rt + 0.5, "four stacks do not fit"
        offsets = [(o * sy, o * sz) for sy in (-1, 1) for sz in (-1, 1)]
    N = N if cells else 0                                 # empty-tube control
    for k in range(N):
        s, j = k % stacks, k // stacks
        oy, oz = offsets[s]
        cen = np.array([(j + 0.5 + 0.25 * s) * L / per, c + oy, c + oz])
        m = sc.TriMesh.redCell(3, Rc)
        x = np.array(m.x)
        m.x = (cen + np.c_[x[:, 2], x[:, 0], x[:, 1]]).tolist()
        sus.addCapsule(m, p)
    sus.setViscosityUpdateInterval(VISC_EVERY)
    cp = sc.ContactParams3D()
    cp.enabled, cp.pairs, cp.walls = contact, contact, contact
    cp.epsilon, cp.sigma, cp.r_cut = 0.02 * Gs, 1.0, 1.0
    sus.setContact(cp)
    name = f"t3_tube_trace_D{D_um:g}{tag}.csv"
    path = os.path.join(RESULTS, name)
    if os.path.exists(path):
        os.remove(path)
    prev = [np.array(sus.capsule(i).centroid()) for i in range(N)]
    t, chunk, t0 = 0, 500, time.time()
    while t < steps:
        sus.run(chunk)
        t += chunk
        disp, rmax = [], np.zeros((36, 16))
        for i in range(N):
            cap = sus.capsule(i)
            cm = np.array(cap.centroid())
            d = cm[0] - prev[i][0]
            d -= L * np.round(d / L)
            prev[i] = cm
            disp.append(d)
            v = np.array(cap.positions)
            rr = np.hypot(v[:, 1] - c, v[:, 2] - c)
            th = ((np.arctan2(v[:, 2] - c, v[:, 1] - c) / (2 * np.pi) + 0.5) * 16).astype(int) % 16
            xb = (np.mod(v[:, 0], L) / L * 36).astype(int) % 36
            np.maximum.at(rmax, (xb, th), rr)
        U_tot = float(np.array(f.velocity(0))[~mask].mean())
        U_cell = float(np.mean(disp)) / chunk if N else U_tot
        occupied = rmax > 0.5 * Rt_eff
        cfl = float(np.mean(Rt_eff - rmax[occupied])) * dx if N else float("nan")
        eta = g * Rt_eff ** 2 / (8 * mu * U_tot)
        append_csv(name, dict(step=t, t_U_over_D=t * U_tot / (2 * Rt_eff), D_um=D_um, cells=N, L=L,
                              H_T=N * Vc / (area * L), U_mean=U_tot, U_cells=U_cell,
                              HT_over_HD=U_tot / U_cell, cfl_um=cfl, eta_rel=eta,
                              wall_s=round(time.time() - t0, 1)))
        if not np.isfinite(U_tot):
            break


CONTROLS = {                       # name: arguments that differ from the default run
    "lam1": dict(lam=1.0), "empty": dict(cells=False), "nocontact": dict(contact=False),
    "H15": dict(H=0.15), "Rc9": dict(Rc=9.0), "semi": dict(mem_iters=4),
    "volume": dict(mem_iters=4, kV=10.0),
    "retract": dict(mem_iters=4, kV=10.0, retraction=-1.0),
    "retractRc9": dict(Rc=9.0, mem_iters=4, kV=10.0, retraction=-1.0),
}

if __name__ == "__main__":
    name = sys.argv[3] if len(sys.argv) > 3 else ""
    tag = "" if not name else ("_" + name if name in ("lam1", "semi") else "_ctl_" + name)
    main(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60000, tag=tag, **CONTROLS.get(name, {}))
