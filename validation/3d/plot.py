"""Figures and summary tables of the 3D validation, from results/*.csv.

Developed by Prof. Ram.   python plot.py [tier1 tier2 tier3 perf]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titlelocation": "left",
})


def read(name, folder="results"):
    import csv
    with open(os.path.join(HERE, folder, name)) as fh:
        rows = list(csv.DictReader(l for l in fh if not l.startswith("#")))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (ValueError, TypeError):
                pass
    return rows


def col(rows, k, **where):
    return np.array([r[k] for r in rows if all(r[a] == b for a, b in where.items())])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", name), dpi=200, facecolor="white")
    plt.close(fig)
    print("figure", name)


def slope(n, e):
    return -np.polyfit(np.log(n), np.log(e), 1)[0]


def tier1():
    duct, bel = read("t1_duct.csv"), read("t1_beltrami.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=False)
    for a, rows, title, series in (
            (ax[0], duct, "Square duct", (("D3Q19", "TRT", BLUE, "o"), ("D3Q19", "BGK", ORANGE, "s"),
                                          ("D3Q27", "TRT", AQUA, "^"))),
            (ax[1], bel, "3D Beltrami (ABC) flow", (("D3Q19", "TRT", BLUE, "o"), ("D3Q19", "BGK", ORANGE, "s")))):
        for lat, c, colour, m in series:
            n, e = col(rows, "N", lattice=lat, collision=c), col(rows, "L2_rel", lattice=lat, collision=c)
            a.loglog(n, e, marker=m, color=colour, label=f"{lat} {c}, order {slope(n, e):.2f}")
        n = np.array([n.min(), n.max()])
        a.loglog(n, 0.6 * e[0] * (n / n[0]) ** -2.0, "--", color=MUTED, lw=1, label="slope -2")
        a.set(title=title, xlabel="N (nodes across)", ylabel="relative L2 error")
        a.legend(fontsize=7.5, loc="lower left")
    save(fig, "t1_fluid_convergence.png")

    h = read("t1_hasimoto.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ret, lab, colour, m in ((0.0, "markers at R (no correction)", ORANGE, "s"),
                                (-1.0, "default marker retraction", BLUE, "o")):
        s = sorted((r for r in h if r["series"] == "resolution" and r["retraction"] == ret), key=lambda r: r["R"])
        ax[0].plot([r["R"] for r in s], [r["drag_over_theory"] for r in s], marker=m, color=colour, label=lab)
    ax[0].axhline(1, color=INK, lw=1)
    ax[0].set(title="Periodic array, R/L = 1/8", xlabel="sphere radius R (nodes)", ylabel="drag / Hasimoto")
    ax[0].legend(fontsize=7.5)
    s = sorted((r for r in h if r["series"] == "volume_fraction"), key=lambda r: r["phi"])
    ax[1].plot([r["phi"] for r in s], [r["drag_over_theory"] for r in s], "o-", color=BLUE, label="tau = 1, L = 48")
    for tau, colour, m in ((0.7, AQUA, "^"), (1.5, MAGENTA, "D")):
        s2 = [r for r in h if r["series"] == "tau" and r["tau"] == tau]
        ax[1].plot([r["phi"] for r in s2], [r["drag_over_theory"] for r in s2], m, color=colour, label=f"tau = {tau}, R = 4")
    ax[1].axhline(1, color=INK, lw=1)
    ax[1].set(title="Default markers: checks off the fit", xlabel="solid volume fraction", ylabel="drag / Hasimoto")
    ax[1].legend(fontsize=7.5)
    save(fig, "t1_hasimoto.png")

    j = read("t1_jeffery.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    gt = col(read("t1_jeffery_trace_prolate2_5.csv"), "gamma_t")
    ax[0].plot(gt, col(read("t1_jeffery_trace_prolate2_5.csv"), "jeffery") / np.pi, color=INK, lw=1, label="Jeffery 1922")
    for b, colour in ((3, ORANGE), (5, BLUE)):
        t = read(f"t1_jeffery_trace_prolate2_{b}.csv")
        ax[0].plot(col(t, "gamma_t"), col(t, "angle") / np.pi, "--", color=colour, label=f"SoftFlow, b = {b}")
    ax[0].set(title="2:1 prolate spheroid", xlabel="shear strain", ylabel="angle turned / pi")
    ax[0].legend(fontsize=7.5)
    s = sorted((r for r in j if r["shape"] == "prolate2"), key=lambda r: r["a2"])
    ax[1].plot([r["a2"] for r in s], [r["half_turn_over_jeffery"] for r in s], "o-", color=BLUE, label="2:1 prolate")
    for shape, colour, m, lab in (("prolate3", AQUA, "^", "3:1 prolate"), ("oblate2", MAGENTA, "D", "1:2 oblate")):
        r = [r for r in j if r["shape"] == shape][0]
        ax[1].plot(min(r["a1"], r["a2"]), r["half_turn_over_jeffery"], m, color=colour, label=lab)
    ax[1].axhline(1, color=INK, lw=1)
    ax[1].set(title="Half-turn time", xlabel="shortest semi-axis (nodes)", ylabel="SoftFlow / Jeffery")
    ax[1].legend(fontsize=7.5)
    save(fig, "t1_jeffery.png")

    c = read("t1_capsule.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for R, colour in ((6, ORANGE), (9, AQUA), (12, BLUE)):
        t = read(f"t1_capsule_trace_R{R}_gR0.003.csv")
        ax[0].plot(col(t, "gamma_t"), col(t, "D"), color=colour, label=f"R = {R}")
    ax[0].axhline(25 * 0.0125 / 12, color=INK, lw=1, label="25 Ca / 12")
    ax[0].set(title="Neo-Hookean capsule, Ca = 0.0125", xlabel="shear strain", ylabel="Taylor D", ylim=(0, 0.039))
    ax[0].legend(fontsize=7.5, loc="lower right")
    m = [r for r in c if r["gamma_R"] == 0.003]
    x, y = np.array([1 / r["R"] for r in m]), np.array([r["D_over_theory"] for r in m])
    fit = np.polyfit(x, y, 1)
    ax[1].plot(x, y, "o", color=BLUE, label="SoftFlow")
    ax[1].plot([0, x.max()], np.polyval(fit, [0, x.max()]), "--", color=BLUE, lw=1,
               label=f"linear in 1/R, limit {fit[1]:.3f}")
    low = [r for r in c if r["gamma_R"] == 0.001]
    ax[1].plot([1 / r["R"] for r in low], [r["D_over_theory"] for r in low], "s", color=ORANGE, label="R = 9, Re / 3")
    ax[1].axhline(1, color=INK, lw=1)
    ax[1].set(title="Convergence with radius", xlabel="1 / R", ylabel="D / (25 Ca / 12)", xlim=(0, None))
    ax[1].legend(fontsize=7.5)
    save(fig, "t1_capsule.png")


def ref_csv(name):
    return read(name, folder="reference")


def tier2():
    ref, res = ref_csv("capsule_shear_fig5.csv"), read("t2_capsule.csv")
    # Their curves carry no Ca label in the file: they are only shown as the cloud of
    # published histories; steady values are compared in the right panel.
    cas = (0.0125, 0.025, 0.05, 0.1, 0.2)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for name, colour, m in (("Pozrikidis 1995", ORANGE, "s"), ("Ramanujan & Pozrikidis 1998", AQUA, "^"),
                            ("Doddi & Bagchi 2008", MAGENTA, "D")):
        ax[0].plot(col(ref, "gamma_t", source=name), col(ref, "D", source=name), m, ms=3.5, color=colour, label=name)
    for i, ca in enumerate(cas):
        R = 9 if os.path.exists(os.path.join(HERE, "results", f"t2_capsule_trace_Ca{ca:g}_R9.csv")) else 6
        t = read(f"t2_capsule_trace_Ca{ca:g}_R{R}.csv")
        ax[0].plot(col(t, "gamma_t"), col(t, "D"), color=BLUE, lw=1.4, label="SoftFlow, R = 9" if i == 0 else None)
        ax[0].annotate(f"{ca:g}", (t[-1]["gamma_t"], t[-1]["D"]), fontsize=7, va="center", xytext=(3, 0),
                       textcoords="offset points")
    ax[0].set(title="Capsule in shear: D(t), labels are Ca", xlabel="shear strain", ylabel="Taylor D", xlim=(0, 5.6))
    ax[0].set_ylim(-0.02, 0.68); ax[0].legend(fontsize=7, loc="upper left", ncol=2)
    for R, colour, m in ((6, ORANGE, "s"), (9, BLUE, "o")):
        s = sorted((r for r in res if r["R"] == R), key=lambda r: r["Ca_ref"])
        ax[1].plot([r["Ca_ref"] for r in s], [r["D"] for r in s], marker=m, color=colour, label=f"SoftFlow, R = {R}")
    ax[1].set(title="D at shear strain 5", xlabel="Ca = mu gamma a / Es", ylabel="Taylor D", xlim=(0, 0.21))
    ax[1].legend(fontsize=7.5)
    save(fig, "t2_capsule.png")

    cases = (("tumble_l6.67_Ca0.005", "viscosity ratio 6.67, Ca 0.005"),
             ("transition_l0.417_Ca0.113", "ratio 0.417, Ca 0.113"),
             ("tread_l0.4_Ca0.5", "ratio 0.4, Ca 0.5"))
    fig, ax = plt.subplots(3, 3, figsize=(7.4, 5.6), sharex="col")
    for j, (case, title) in enumerate(cases):
        t = read(f"t2_rbc_trace_{case}.csv")
        g = col(t, "gamma_t")
        for i, (key, lab) in enumerate((("inclination_over_pi", "inclination / pi"), ("D", "Taylor D"),
                                        ("material_turns", "membrane turns"))):
            ax[i, j].plot(g, col(t, key), color=BLUE)
            if j == 0:
                ax[i, j].set_ylabel(lab)
        ax[0, j].set_title(title, fontsize=8.5)
        ax[2, j].set_xlabel("shear strain")
    save(fig, "t2_rbc_regimes.png")


def tier3():
    ref = ref_csv("rbc_stretching_mills2004.csv")
    res = read("t3_stretch.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for which, m in (("axial", "o"), ("transverse", "s")):
        r = [x for x in ref if x["which"] == which]
        ax[0].errorbar([x["force_pN"] for x in r], [x["diameter_um"] for x in r], [x["half_bar_um"] for x in r],
                       fmt=m, color=INK, ms=4, lw=0.8, capsize=2, label=f"Mills 2004, {which}")
    for case, lab, colour, ls in (("yeoh_7.3", "Yeoh, Gs 7.3", BLUE, "-"), ("yeoh_5.3", "Yeoh, Gs 5.3", AQUA, ":"),
                                  ("yeoh_11.3", "Yeoh, Gs 11.3", MAGENTA, "-.")):
        s = [r for r in res if r["case"] == case]
        for k, which in enumerate(("axial_um", "transverse_um")):
            ax[0].plot([r["force_pN"] for r in s], [r[which] for r in s], ls, color=colour, label=lab if k == 0 else None)
    ax[0].set(title="Optical tweezers: Yeoh law", xlabel="force (pN)", ylabel="diameter (um)")
    ax[0].set_ylim(3, 24); ax[0].legend(fontsize=6.5, loc="upper left", ncol=2)
    for x, m in (("axial", "o"), ("transverse", "s")):
        r = [v for v in ref if v["which"] == x]
        ax[1].errorbar([v["force_pN"] for v in r], [v["diameter_um"] for v in r], [v["half_bar_um"] for v in r],
                       fmt=m, color=INK, ms=4, lw=0.8, capsize=2)
    for case, colour, ls in (("yeoh_7.3", BLUE, "-"), ("neohookean_7.3", ORANGE, "--"), ("skalak_C100_7.3", AQUA, ":")):
        s = [r for r in res if r["case"] == case]
        for k, which in enumerate(("axial_um", "transverse_um")):
            ax[1].plot([r["force_pN"] for r in s], [r[which] for r in s], ls, color=colour,
                       label=f"{s[0]['law']}" if k == 0 else None)
    ax[1].set(title="Effect of the membrane law, Gs 7.3", xlabel="force (pN)", ylabel="diameter (um)")
    ax[1].legend(fontsize=7)
    save(fig, "t3_stretch.png")

    ref = ref_csv("rbc_tanktread_fischer2007.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.4))
    ax[0].plot(col(ref, "shear_rate_1_s"), col(ref, "frequency_1_s"), "o", color=INK, ms=4, label="Fischer 2007")
    out = []
    for g in (61.8, 122.3, 249.9):
        t = read(f"t2_rbc_trace_fischer_g{g:g}.csv")
        x, y = col(t, "gamma_t"), col(t, "material_turns")
        half = x >= 0.5 * x[-1]
        k = np.polyfit(x[half], y[half], 1)[0]
        out.append(dict(shear_rate_1_s=g, f_over_gamma=k, frequency_1_s=k * g))
    ax[0].plot([o["shear_rate_1_s"] for o in out], [o["frequency_1_s"] for o in out], "s-", color=BLUE, label="SoftFlow")
    ax[0].set(title="Red cell tank-treading", xlabel="shear rate (1/s)", ylabel="frequency (1/s)")
    ax[0].legend(fontsize=7.5)
    from csv import DictWriter
    with open(os.path.join(HERE, "results", "t3_fischer.csv"), "w", newline="") as fh:
        w = DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    seg = ref_csv("segre_silberberg.csv")
    for name, colour, m, lab in (("Segre & Silberberg 1961", INK, "x", "Segre & Silberberg 1961"),
                                 ("sphere simulation (arXiv:2207.09586)", ORANGE, "s", "published simulation")):
        ax[1].plot(col(seg, "Re", source=name), col(seg, "r_over_R", source=name), m, color=colour, label=lab)
    for r0, colour in ((0.3, BLUE), (0.8, AQUA)):
        t = read(f"t3_segre_trace_Re100_r{r0:g}.csv")
        u0 = t[-1]["U_mean"] * 2
        nu = (0.58 - 0.5) / 3
        Re = u0 * t[-1]["Rt"] / nu
        ax[1].plot(Re, t[-1]["r_over_Rt"], "o", color=colour, label=f"SoftFlow, released at {r0:g}" + (" (under the other)" if r0 == 0.3 else ""))
    ax[1].set(title="Segre-Silberberg radius", xlabel="Re = u0 R / nu", ylabel="r / R", xlim=(0, 200), ylim=(0.5, 0.8))
    ax[1].legend(fontsize=7)
    save(fig, "t3_tanktread_segre.png")

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for r0, colour in ((0.3, BLUE), (0.8, AQUA)):
        t = read(f"t3_segre_trace_Re100_r{r0:g}.csv")
        ax.plot(col(t, "axial_travel_over_D"), col(t, "r_over_Rt"), color=colour, label=f"released at r/R = {r0:g}")
    ax.set(title="Radial migration", xlabel="distance travelled / tube diameter", ylabel="r / R")
    ax.legend(fontsize=7.5)
    save(fig, "t3_segre_migration.png")


def pries(D, HD):
    """Relative apparent viscosity (in vitro) and H_T/H_D, Pries et al. 1992 / 1990."""
    m45 = 220 * np.exp(-1.3 * D) + 3.2 - 2.44 * np.exp(-0.06 * D ** 0.645)
    s = 1 / (1 + 1e-11 * D ** 12)
    C = (0.8 + np.exp(-0.075 * D)) * (-1 + s) + s
    mu = 1 + (m45 - 1) * ((1 - HD) ** C - 1) / ((1 - 0.45) ** C - 1)
    ft = HD + (1 - HD) * (1 + 1.7 * np.exp(-0.415 * D) - 0.6 * np.exp(-0.011 * D))
    return mu, ft


def tube():
    """Means over the second half of each run (last quarter for the finer grid, which
    settles slowly). Rows after a divergence are dropped."""
    from csv import DictWriter
    runs = (("D12_lam1", "R_c 6, lambda 1", 2), ("D12_semi", "R_c 6, lambda 5, semi-implicit", 2),
            ("D20", "R_c 6, lambda 5", 2), ("D20_ctl_Rc9", "R_c 9, lambda 5", 4))
    out = []
    for stem, label, part in runs:
        t = [r for r in read(f"t3_tube_trace_{stem}.csv") if np.isfinite(r["eta_rel"]) and 0 < r["eta_rel"] < 100]
        tail = t[-(len(t) // part):]
        m = {k: float(np.mean([r[k] for r in tail])) for k in ("H_T", "HT_over_HD", "cfl_um", "eta_rel")}
        D, HD = t[-1]["D_um"], m["H_T"] / m["HT_over_HD"]
        mu, ft = pries(D, HD)
        out.append(dict(run=label, D_um=D, t_U_over_D=t[-1]["t_U_over_D"], H_T=m["H_T"], H_D=HD,
                        HT_over_HD=m["HT_over_HD"], HT_over_HD_pries=ft, eta_rel=m["eta_rel"],
                        eta_rel_pries=mu, cfl_um=m["cfl_um"]))
        print(out[-1])
    with open(os.path.join(HERE, "results", "t3_tube.csv"), "w", newline="") as fh:
        w = DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0))
    d = np.linspace(10, 24, 100)
    mu, ft = pries(d, 0.34)
    for a, key, curve, title in ((ax[0], "eta_rel", mu, "Relative viscosity"),
                                 (ax[1], "HT_over_HD", ft, "Fahraeus H_T / H_D"), (ax[2], "cfl_um", None, "Cell-free layer (um)")):
        if curve is not None:
            a.plot(d, curve, color=INK, lw=1, label="Pries fit, H_D 0.34")
        else:
            a.plot([20], [2.74], "x", color=INK, label="DPD, Lei et al. 2013")
        for r, colour, m in zip(out, (ORANGE, MAGENTA, BLUE, AQUA), ("s", "D", "o", "^")):
            a.plot(r["D_um"], r[key], m, color=colour, label=r["run"])
        a.set(title=title, xlabel="tube diameter (um)", xlim=(10, 24), ylim=(0, 7 if key == "eta_rel" else (1.1 if key == "HT_over_HD" else 3.5)))
    ax[0].legend(fontsize=6.5)
    ax[2].legend(fontsize=6.5, loc="lower left")
    save(fig, "t3_tube.png")


def perf():
    rows = read("perf.csv")
    threads = sorted({r["threads"] for r in rows})

    def med(**w):
        return [float(np.median(col(rows, "MLUPS", threads=t, **w))) for t in threads]

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for lat, coll, colour, m in (("D3Q19", "TRT", BLUE, "o"), ("D3Q19", "BGK", ORANGE, "s"), ("D3Q27", "TRT", AQUA, "^")):
        v = med(case="fluid_portable", lattice=lat, collision=coll)
        ax[0].plot(threads, v, marker=m, color=colour, label=f"{lat} {coll}")
    ax[0].set(title="Fluid only, 96^3", xlabel="threads", ylabel="MLUPS", ylim=(0, None), xticks=threads)
    ax[0].legend(fontsize=7.5)
    for case, lab, colour, m in (("fluid_portable", "fluid, D3Q19 TRT", BLUE, "o"),
                                 ("coupled_40_capsules", "40 capsules + fluid", MAGENTA, "D")):
        v = med(case=case, lattice="D3Q19", collision="TRT")
        ax[1].plot(threads, np.array(v) / v[0], marker=m, color=colour, label=lab)
    ax[1].plot(threads, threads, "--", color=MUTED, lw=1, label="ideal")
    ax[1].set(title="Thread scaling", xlabel="threads", ylabel="speed-up", xticks=threads)
    ax[1].legend(fontsize=7.5)
    save(fig, "performance.png")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["tier1", "tier2", "tier3", "tube", "perf"]:
        globals()[name]()
