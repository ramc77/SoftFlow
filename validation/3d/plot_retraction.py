"""Figure: dense red-cell tube with and without markers inside the membrane.
Developed by Prof. Ram.   python plot_retraction.py"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED = "#0b0b0b", "#52514e"
runs = [("volume", "#2a78d6", "On the membrane, $R_c$ 6"), ("retract", "#1baf7a", "Inside, $R_c$ 6"),
        ("retractRc9", "#eda100", "Inside, $R_c$ 9")]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
for ax, key, title, pries in ((axes[0], "eta_rel", "Relative viscosity", (1.34, 1.38)),
                              (axes[1], "HT_over_HD", "$H_T/H_D$", (0.67, 0.69))):
    for name, color, label in runs:
        with open(os.path.join(HERE, "results", f"t3_tube_trace_D20_ctl_{name}.csv")) as fh:
            r = [q for q in csv.DictReader(fh) if int(q["step"]) >= 1000]
        ax.plot([float(q["t_U_over_D"]) for q in r], [float(q[key]) for q in r], color=color, lw=2, label=label)
    ax.axhspan(*pries, color="#898781", alpha=0.6, lw=0, label="Experimental fit (Pries et al. 1992)")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Distance travelled (tube diameters)", color=MUTED)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
axes[0].set_ylim(1, 7)
axes[1].set_ylim(0.6, 1.0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Red cells in a 20 µm tube, $H_T$ = 0.30: fluid markers on or inside the membrane", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
fig.savefig(os.path.join(HERE, "figures", "t3_retraction.png"), dpi=200)
