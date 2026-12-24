"""Analyse the v2.0 quasi-2D validation runs of run_all.sh.

    python3 validation/v20_thinslab/analyse.py OUT_DIR

Writes docs/media/v20_*.svg (and .png), docs/media/v20_validation.json and
prints the markdown results table used in docs/quasi2d.md, section 5.
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
from svgplot import Plot  # noqa: E402

spec = importlib.util.spec_from_file_location("q2", os.path.join(ROOT, "python", "pysoftflow", "quasi2d.py"))
q2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q2)

OUT = sys.argv[1]
MEDIA = os.path.join(ROOT, "docs", "media")
H, NU, F = 12.0, 1.0 / 6.0, 1e-6
UD = F * H * H / (12 * NU)          # Darcy velocity of the drive


def rd(path):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                try:
                    out[p[0]] = float(p[1])
                except ValueError:
                    pass
    return out


def have(*paths):
    return all(os.path.exists(os.path.join(OUT, p, "result.txt")) for p in paths)


res = {"discs": [], "posts": [], "sedimentation": [], "pairs": [], "crystal": {}, "resolution": {}}

# ── 1. free discs and sedimentation ─────────────────────────────────────
for R in (12, 24, 36):
    for h1, h2 in ((3, 3), (2, 2), (1, 1), (1, 3)):
        tag = f"R{R}_f{h1}_{h2}"
        if not have(f"3d/flow_{tag}", f"3d/move_{tag}", f"q2d/disc_{tag}"):
            continue
        a, b, q = rd(f"{OUT}/3d/flow_{tag}/result.txt"), rd(f"{OUT}/3d/move_{tag}/result.txt"), \
            rd(f"{OUT}/q2d/disc_{tag}/result.txt")
        U3 = (a["Fx"] + a["fx"] * a["V_disc"]) / b["Fx"] * b["u_plate"]   # free disc, by linearity
        row = dict(R=R, R_over_H=R / H, h1=h1, h2=h2, beta=(H - h1 - h2) / H, U_3d=U3, U_q2d=q["U"],
                   theory=q2.disc_speed_ratio(H, h1, h2) * UD, err=q["U"] / U3 - 1)
        if have(f"q2d/sed_{tag}"):
            s = rd(f"{OUT}/q2d/sed_{tag}/result.txt")
            mob3 = -b["u_plate"] / -b["Fx"]
            mobq = s["U"] / s["F3D"]
            row.update(mobility_3d=mob3, mobility_q2d=mobq, mobility_err=mobq / mob3 - 1,
                       mobility_theory=q2.disc_mobility(H, h1, h2, a["R_eff"], NU))
        res["discs"].append(row)

if have("3d/flow_H24_R24_f2_2", "3d/move_H24_R24_f2_2", "3d/flow_R12_f1_1", "3d/move_R12_f1_1"):
    a, b = rd(f"{OUT}/3d/flow_H24_R24_f2_2/result.txt"), rd(f"{OUT}/3d/move_H24_R24_f2_2/result.txt")
    U24 = (a["Fx"] + a["fx"] * a["V_disc"]) / b["Fx"] * b["u_plate"]
    UD24 = F * 24 ** 2 / (12 * NU)
    a, b = rd(f"{OUT}/3d/flow_R12_f1_1/result.txt"), rd(f"{OUT}/3d/move_R12_f1_1/result.txt")
    U12 = (a["Fx"] + a["fx"] * a["V_disc"]) / b["Fx"] * b["u_plate"]
    res["resolution"] = dict(ratio_H12=U12 / UD, ratio_H24=U24 / UD24, change=(U24 / UD24) / (U12 / UD) - 1)

# ── 2. posts (full-height cylinders): permeability ────────────────────────
for R in (6, 12, 24):
    if not have(f"3d/post_R{R}", f"q2d/post_R{R}"):
        continue
    a, q = rd(f"{OUT}/3d/post_R{R}/result.txt"), rd(f"{OUT}/q2d/post_R{R}/result.txt")
    L = 6 * R
    nodal = F / (2 * NU) * sum((z + 0.5) * (H - 0.5 - z) for z in range(int(H))) / H   # 3D nodal mean of plate flow
    K3 = a["umean_fluid"] * (L * L - a["nvox_footprint"]) / (L * L) / nodal
    Kq = q["umean"] / UD
    res["posts"].append(dict(R=R, R_over_H=R / H, K_3d=K3, K_q2d=Kq, err=Kq / K3 - 1))

# ── 3. pairs ─────────────────────────────────────────────────────────────
Hp, hp, Rp, fp = 6.0, 0.5, 12.0, 2.8e-4
up = fp * Hp * Hp / (12 * NU)
zeta = q2.disc_dipole(Hp, hp, hp)
if have("q2d/pair_single"):
    W, Lx, yc = 144.0, 288.0, 72.0
    U1 = rd(f"{OUT}/q2d/pair_single/result.txt")["U"]
    # uniform back-flow that keeps the pressure periodic: each dipole in a strip
    # makes a potential jump 2 pi p / W per period
    corr = lambda n: -n * 2 * math.pi * zeta * Rp * Rp * up / (W * Lx)
    v1 = q2.crystal_velocities(np.array([[144.0, yc]]), up, 1.0, zeta, Rp, Lx, W)[0, 0] + corr(1)
    beta = U1 / v1
    for d, name in ((2, "axial"), (3, "lateral")):
        for s in (30, 36, 48, 72):
            if not have(f"q2d/pair_d{d}_s{s}"):
                continue
            U = rd(f"{OUT}/q2d/pair_d{d}_s{s}/result.txt")["U"]
            pos = np.array([[144 - s / 2, yc], [144 + s / 2, yc]]) if d == 2 else \
                np.array([[144.0, yc - s / 2], [144.0, yc + s / 2]])
            v = beta * (q2.crystal_velocities(pos, up, 1.0, zeta, Rp, Lx, W)[:, 0].mean() + corr(2))
            res["pairs"].append(dict(kind=name, s_over_R=s / Rp, sim=U / U1 - 1, theory=v / U1 - 1))
    res["pair_beta"], res["pair_zeta_theory"] = beta, zeta

# ── 4. crystal ───────────────────────────────────────────────────────────
N, a_c, Wc, ycc = 8, 36.0, 72.0, 36.5
if have("q2d/crystal_single", "q2d/crystal_d0_m1"):
    nx = 288
    s1 = rd(f"{OUT}/q2d/crystal_single/result.txt")
    ux = np.fromfile(f"{OUT}/q2d/crystal_single/ux.bin", dtype=np.float32).reshape(74, nx)
    tr = np.loadtxt(f"{OUT}/q2d/crystal_single/traj.csv", delimiter=",")
    xc = tr[-1, 1] % nx
    uref = float(ux[30:44, int(xc + nx / 2) % nx].mean())
    xs = np.arange(int(xc) + 18, int(xc) + 72)
    th, me = [], []
    m = np.arange(-6, 7)
    for xi in xs:
        th.append(q2.dipole_velocity(xi - xc + m * nx, np.zeros(len(m)), 1.0, 0.0, Wc, 36.0, 30).sum(axis=1)[0])
        me.append(0.5 * (ux[36, xi % nx] + ux[37, xi % nx]) - uref)
    th, me = np.array(th), np.array(me)
    zeta_fit = float((th @ me) / (th @ th)) / (Rp * Rp * uref)
    beta_c = s1["U"] / uref
    thr = q2.crystal_frequencies(N, a_c, Rp, beta_c, zeta_fit, uref, W=Wc)
    Lx = N * a_c
    sims = {}
    for d in (0, 1):
        for mm in (1, 2):
            p = f"{OUT}/q2d/crystal_d{d}_m{mm}"
            if not os.path.exists(p + "/result.txt"):
                continue
            T = np.loadtxt(p + "/traj.csv", delimiter=",")
            t, X, Y = T[:, 0], T[:, 1::2].copy(), T[:, 2::2]
            for n in range(N):
                X[1:, n] -= Lx * np.cumsum(np.round(np.diff(X[:, n]) / Lx))
            x0 = (np.arange(N) + 0.5) * a_c
            k = 2 * math.pi * mm / Lx
            xi = X - X.mean(axis=1, keepdims=True) - (x0 - x0.mean()) if d == 0 else Y - ycc
            P = (xi * np.exp(-1j * k * x0)).sum(axis=1)
            ph = np.unwrap(np.angle(P))
            w = -np.polyfit(t, ph, 1)[0]
            growth = np.polyfit(t, np.log(np.abs(P)), 1)[0]
            wt = (thr["omega_x"] if d == 0 else thr["omega_y"])[mm - 1]
            sims[f"{'long' if d == 0 else 'trans'}_m{mm}"] = dict(k=k, omega=w, omega_theory=float(wt),
                                                                  growth=growth, err=w / wt - 1)
    res["crystal"] = dict(beta=beta_c, zeta_fit=zeta_fit, zeta_theory=zeta, a_over_R=a_c / Rp,
                          W_over_R=Wc / Rp, modes=sims, k_theory=thr["k"].tolist(),
                          omega_x_theory=thr["omega_x"].tolist(), omega_y_theory=thr["omega_y"].tolist())

# ── plots ────────────────────────────────────────────────────────────────
cols = {(3, 3): "#0072B2", (2, 2): "#009E73", (1, 1): "#D55E00", (1, 3): "#CC79A7"}
pl = Plot("Free confined disc: speed / Darcy speed (H = 12)", "disc radius R / gap H", "U / u_Darcy")
for f, c in cols.items():
    rows = [r for r in res["discs"] if (r["h1"], r["h2"]) == f]
    if not rows:
        continue
    th = q2.disc_speed_ratio(H, *f)
    pl.line([0.8, 3.2], [th, th], f"films {f[0]}/{f[1]}: lubrication theory, R >> H", color=c, dash="5,4")
    pl.scatter([r["R_over_H"] for r in rows], [r["U_3d"] / UD for r in rows], f"films {f[0]}/{f[1]}: 3D", color=c,
               marker="s", size=5)
    pl.scatter([r["R_over_H"] for r in rows], [r["U_q2d"] / UD for r in rows], f"films {f[0]}/{f[1]}: SoftFlow quasi-2D",
               color=c, marker="o", size=4)
pl.save(f"{MEDIA}/v20_disc_speed.svg", png=True)

if res["posts"]:
    pl = Plot("Array of full-height posts: permeability (Brinkman-Hele-Shaw)", "post radius R / gap H",
              "mean velocity / Darcy velocity")
    pl.scatter([r["R_over_H"] for r in res["posts"]], [r["K_3d"] for r in res["posts"]], "3D thin slab",
               color="#000000", marker="s", size=5)
    pl.scatter([r["R_over_H"] for r in res["posts"]], [r["K_q2d"] for r in res["posts"]], "SoftFlow quasi-2D",
               color="#D55E00", size=4)
    pl.save(f"{MEDIA}/v20_post_permeability.svg", png=True)

if res["pairs"]:
    pl = Plot("Pair of confined discs: speed change from dipolar interaction", "separation s / R",
              "U_pair / U_single - 1")
    for kind, c in (("axial", "#0072B2"), ("lateral", "#D55E00")):
        rows = [r for r in res["pairs"] if r["kind"] == kind]
        pl.line([r["s_over_R"] for r in rows], [r["theory"] for r in rows], f"{kind}: point-dipole theory", color=c,
                dash="5,4")
        pl.scatter([r["s_over_R"] for r in rows], [r["sim"] for r in rows], f"{kind}: SoftFlow", color=c)
    pl.save(f"{MEDIA}/v20_pair_interaction.svg", png=True)

if res["crystal"]:
    cr = res["crystal"]
    kk = np.array(cr["k_theory"]) * a_c
    pl = Plot("1D crystal of confined discs (a = 3R): phonon frequencies", "k a", "omega (1/step)")
    pl.line(kk, cr["omega_x_theory"], "longitudinal: point-dipole theory (Beatus et al. 2006)", color="#0072B2",
            dash="5,4")
    pl.line(kk, cr["omega_y_theory"], "transverse: point-dipole theory", color="#D55E00", dash="5,4")
    for key, c in (("long", "#0072B2"), ("trans", "#D55E00")):
        ms = [v for kname, v in cr["modes"].items() if kname.startswith(key)]
        pl.scatter([v["k"] * a_c for v in ms], [v["omega"] for v in ms], f"{key}itudinal: SoftFlow" if key == "long"
                   else "transverse: SoftFlow", color=c)
    pl.save(f"{MEDIA}/v20_crystal_dispersion.svg", png=True)

with open(f"{MEDIA}/v20_validation.json", "w") as f:
    json.dump(res, f, indent=1, default=float)

# ── table ────────────────────────────────────────────────────────────────
print("| Check | Result |\n|---|---|")
for r in res["discs"]:
    line = (f"| Free disc, R/H = {r['R_over_H']:g}, films {r['h1']}/{r['h2']} (b/H = {r['beta']:.2f}) | "
            f"U/u_D: 3D {r['U_3d']/UD:.3f}, SoftFlow {r['U_q2d']/UD:.3f} ({100*r['err']:+.1f} %), "
            f"theory R>>H {r['theory']/UD:.3f}")
    if "mobility_err" in r:
        line += f"; sedimentation mobility {100*r['mobility_err']:+.1f} %"
    print(line + " |")
for r in res["posts"]:
    print(f"| Post array, R/H = {r['R_over_H']:g} | permeability 3D {r['K_3d']:.4f}, SoftFlow {r['K_q2d']:.4f} "
          f"({100*r['err']:+.1f} %) |")
if res["resolution"]:
    r = res["resolution"]
    print(f"| 3D reference at twice the resolution (R = H, films H/12) | U/u_D {r['ratio_H12']:.4f} -> "
          f"{r['ratio_H24']:.4f} ({100*r['change']:+.1f} %) |")
for r in res["pairs"]:
    print(f"| Pair, {r['kind']}, s/R = {r['s_over_R']:g} | U_pair/U_single - 1: SoftFlow {100*r['sim']:+.2f} %, "
          f"point-dipole theory {100*r['theory']:+.2f} % |")
if res["crystal"]:
    cr = res["crystal"]
    print(f"| Dipole strength zeta (H = 6, films 0.5, R = 2H) | fitted {cr['zeta_fit']:.3f}, theory (9) "
          f"{cr['zeta_theory']:.3f} |")
    for kname, v in cr["modes"].items():
        print(f"| Crystal a = 3R, {kname} | omega SoftFlow {v['omega']:.3g}, theory {v['omega_theory']:.3g} "
              f"({100*v['err']:+.0f} %); amplitude growth rate {v['growth']:.2g} per step |")
