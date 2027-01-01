"""Segre-Silberberg equilibrium radius against Re = u0 R / nu, from Fig. 3 of
arXiv:2207.09586 (vector graphics): S&S 1961 experiment (crosses, phi 0.4%) and that
paper's single-sphere simulations (triangles, phi 0.02%), a/R = 0.1.

Developed by Prof. Ram.  Usage: python extract_segre.py arXiv2207.09586.pdf out.csv
"""
import csv, os, re, subprocess, sys, tempfile
import numpy as np

pdf, out = sys.argv[1], sys.argv[2]
svg = os.path.join(tempfile.mkdtemp(), "p.svg")
subprocess.run(["pdftocairo", "-f", "8", "-l", "8", "-svg", pdf, svg], check=True)
text = open(svg).read()


def box(p):
    d = re.search(r' d="([^"]*)"', p).group(1)
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
    xy = list(zip(v[0::2], v[1::2]))
    m = re.search(r'transform="matrix\(([^)]*)\)"', p)
    if m:
        a, b, c, e, f, g = map(float, m.group(1).split(","))
        xy = [(a * x + c * y + f, b * x + e * y + g) for x, y in xy]
    xs, ys = [q[0] for q in xy], [q[1] for q in xy]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)


paths = [p for p in re.findall(r"<path[^>]*>", text) if ' d="' in p]
gx, gy = set(), set()
for p in paths:
    if "rgb(69.0" in p:
        x, y, w, h = box(p)
        if w < 0.01 and h > 50:
            gx.add(round(x, 3))
        if h < 0.01 and w > 50:
            gy.add(round(y, 3))
gx, gy = sorted(gx), sorted(gy)
assert len(gx) == 7 and len(gy) == 6, (gx, gy)       # Re 0..600, r/R 0.9..0.4
Re = lambda x: (x - gx[0]) * 600 / (gx[6] - gx[0])
rb = lambda y: 0.9 - (y - gy[0]) * 0.5 / (gy[5] - gy[0])
tri = [box(p) for p in paths if 'fill="rgb(73.33' in p]
tri = [t for t in tri if t[2] < 12]
lower = sorted((Re(t[0]), rb(t[1]), t[1]) for t in tri if t[1] > gy[0] - 3 and Re(t[0]) < 610)
lower = [t for t in lower if t[1] > 0.52]             # drop the legend key
upper = sorted((Re(t[0]), t[1]) for t in tri if t[1] < gy[0] - 3)
upper = [u for u in upper if any(abs(u[0] - l[0]) < 2 for l in lower)]
print("lower", lower, "\nupper", upper)

# the upper panel has no grid: same Re axis; r/R from the triangles common to both panels
A = np.polyfit([l[1] for l in lower], [u[1] for u in upper], 1)
rows = [("sphere simulation (arXiv:2207.09586)", round(l[0], 1), round(l[1], 3)) for l in lower]
for p in paths:
    if 'fill="rgb(0%, 0%, 0%)"' in p:
        x, y, w, h = box(p)
        if abs(w - 4.8) < 0.2 and x < 100 and not (abs(x - 83.1) < 1):   # crosses; not the legend key
            rows.append(("Segre & Silberberg 1961", round(Re(x), 1), round((y - A[1]) / A[0], 3)))
with open(out, "w", newline="") as fh:
    fh.write("# Fig. 3 of arXiv:2207.09586, second hand. a/R = 0.1, Re = u0 R / nu (u0 centreline).\n"
             "# Extraction uncertainty about 2 in Re and 0.005 in r/R.\n")
    w_ = csv.writer(fh)
    w_.writerow(["source", "Re", "r_over_R"])
    w_.writerows(rows)
print(rows[len(lower):])
