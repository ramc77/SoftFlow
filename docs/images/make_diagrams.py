"""Front-page diagram: code architecture.

    python docs/images/make_diagrams.py

Writes docs/images/architecture.png. The boxes follow src/ and
python/pysoftflow/; update them when a module changes.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BG, TXT, SUB, EDGE = "#1b1b1b", "#f2f2f2", "#a8a8a8", "#3a3a3a"
C = dict(py="#4d9be6", bind="#c77dff", fluid="#2f7fd1", solid="#ff7f11", chem="#3ddc97",
         bond="#ff4fa3", out="#f2c14e")


def box(ax, x, y, w, h, title, lines=(), color="#4d9be6", fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#242424", ec=color, lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.06), w, 0.06, boxstyle="square,pad=0",
                                fc=color, ec="none"))
    ax.text(x + 0.15, y + h - 0.22, title, color=TXT, fontsize=fs, fontweight="bold", va="top")
    for k, line in enumerate(lines):
        ax.text(x + 0.15, y + h - 0.58 - 0.28 * k, line, color=SUB, fontsize=fs - 2.2, va="top")


def arrow(ax, p, q, color=SUB, both=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=12,
                                 color=color, lw=1.3, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h, title, subtitle):
    fig = plt.figure(figsize=(w, h), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    t = ax.text(0.35, h - 0.35, title, color=TXT, fontsize=17, fontweight="bold", va="top")
    fig.canvas.draw()
    x1 = ax.transData.inverted().transform(t.get_window_extent().get_points())[1, 0]
    ax.text(x1 + 0.2, h - 0.43, subtitle, color=SUB, fontsize=11, va="top")
    return fig, ax


def architecture():
    fig, ax = canvas(14, 8.6, "SoftFlow architecture",
                     "Python sets the problem up; the C++ engine does all the physics")
    # user layer
    box(ax, 0.4, 6.35, 4.2, 1.45, "Your script", ["sim = SoftFlowSimulation()",
        "sim.domain(...)  sim.particle_type(...)", "sim.run(50_000)"], C["py"])
    box(ax, 4.9, 6.35, 4.6, 1.45, "pysoftflow (Python API)", ["declarative set-up, presets, units",
        "batch sweeps, clogging statistics", "drug delivery, tumour growth"], C["py"])
    box(ax, 9.8, 6.35, 3.8, 1.45, "pybind11 bindings", ["python/bindings.cpp",
        "NumPy views of fields (no copy)"], C["bind"])
    arrow(ax, (4.6, 7.07), (4.9, 7.07))
    arrow(ax, (9.5, 7.07), (9.8, 7.07))
    # engine frame
    ax.add_patch(FancyBboxPatch((0.4, 1.85), 13.2, 4.15, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec=EDGE, lw=1.2, ls="--"))
    ax.text(0.6, 5.82, "C++ engine  (src/, OpenMP)", color=TXT, fontsize=11.5,
            fontweight="bold", va="top")
    ax.text(13.45, 5.82, "engine/simulation.cpp runs the step loop", color=SUB, fontsize=9,
            va="top", ha="right")
    arrow(ax, (11.7, 6.35), (11.7, 6.0))
    w, h, y1, y2 = 3.05, 1.6, 3.95, 2.1
    xs = [0.6, 3.85, 7.1, 10.35]
    box(ax, xs[0], y1, w, h, "Fluid  (lbm/)", ["D2Q9 lattice Boltzmann", "BGK, MRT, regularised",
        "walls, Couette, inlet/outlet", "Shan-Chen, free surface"], C["fluid"])
    box(ax, xs[1], y1, w, h, "Coupling  (coupling/)", ["immersed boundary method",
        "force spreading, velocity", "interpolation, rigid bodies", "viscosity contrast"], C["fluid"])
    box(ax, xs[2], y1, w, h, "Membranes  (membrane/)", ["Skalak, neo-Hookean, WLC",
        "Hookean, Helfrich bending", "area and perimeter terms"], C["solid"])
    box(ax, xs[3], y1, w, h, "Contacts  (membrane/)", ["repulsion, damping, lubrication",
        "Cundall-Strack static friction", "cell lists"], C["solid"])
    box(ax, xs[0], y2, w, h, "Quasi-2D  (lbm/)", ["Brinkman-Hele-Shaw gap flow",
        "3D particles as lubricated", "columns, Bretherton films"], C["fluid"])
    box(ax, xs[1], y2, w, h, "Adhesion  (membrane/)", ["Bell and catch-slip bonds",
        "receptor and ligand densities", "capsules, walls, obstacles"], C["bond"])
    box(ax, xs[2], y2, w, h, "Chemistry  (lbm/)", ["advection-diffusion",
        "scalar species, sources", "and sinks"], C["chem"])
    box(ax, xs[3], y2, w, h, "Geometry  (geometry/, core/)", ["channels, circle, rectangle",
        "and polygon obstacles", "particle insertion"], C["solid"])
    # outputs
    box(ax, 0.4, 0.3, 6.45, 1.3, "Outputs  (io/, analysis/)", ["VTK / ParaView, CSV, probes, global stats",
        "clog monitor, segregation metrics"], C["out"])
    box(ax, 7.15, 0.3, 6.45, 1.3, "Reproducibility", ["bit-exact restart (all state + RNG)",
        "run manifest, 35 C++ test programs, Python tests"], C["out"])
    arrow(ax, (3.6, 1.85), (3.6, 1.6))
    arrow(ax, (10.4, 1.85), (10.4, 1.6))
    fig.savefig(os.path.join(HERE, "architecture.png"), dpi=110, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    print("architecture.png")
