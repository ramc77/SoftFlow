"""Measured red cell stretching (Mills et al. 2004, as re-plotted with error bars in
Fig. 3 of arXiv:1903.06479, where it is labelled Suresh 2005), from vector graphics.

Developed by Prof. Ram.  Usage: python extract_mills.py arXiv1903.06479.pdf out.csv
"""
import csv, os, re, subprocess, sys, tempfile

pdf, out = sys.argv[1], sys.argv[2]
svg = os.path.join(tempfile.mkdtemp(), "p.svg")
subprocess.run(["pdftocairo", "-f", "15", "-l", "15", "-svg", pdf, svg], check=True)
paths = re.findall(r"<path[^>]*>", open(svg).read())


def subpaths(p):
    m = re.search(r'transform="matrix\(([^)]*)\)"', p)
    a, b, c, e, f, g = map(float, m.group(1).split(",")) if m else (1, 0, 0, 1, 0, 0)
    for s in re.search(r' d="([^"]*)"', p).group(1).split("M")[1:]:
        v = [float(x) for x in re.findall(r"-?\d+\.?\d*", s)]
        yield [(a * x + c * y + f, b * x + e * y + g) for x, y in zip(v[0::2], v[1::2])]


markers, bars = [], []
for p in paths:
    if ' d="' not in p:
        continue
    for s in subpaths(p):
        xs, ys = [q[0] for q in s], [q[1] for q in s]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        if abs(w - 2.52) < 0.05 and abs(h - 2.52) < 0.05 and cy > 30:
            markers.append((cx, cy))
        if w < 0.01 and h > 3:
            bars.append((cx, cy, h))

# plot frame: x = 31.7 .. 341.3 is 0 .. 200 pN; y: 20 um .. 2 um over 205.2 units
x0, width, ytop, height = 31.7, 309.6, 107.06 - 102.6, 205.2
F = lambda x: (x - x0) / width * 200
D = lambda y: 20 - (y - ytop) / height * 18

rows = []
for x, y in sorted(set(markers)):
    err = [h for bx, by, h in bars if abs(bx - x) < 0.8 and min(abs(by + h / 2 - y), abs(by - h / 2 - y)) < 0.6]
    rows.append(("axial" if D(y) > 7.9 else "transverse" if D(y) < 7.8 else "rest",
                 round(F(x), 1), round(D(y), 2), round(sum(err) / len(err) / height * 18, 2) if err else ""))
with open(out, "w", newline="") as fh:
    fh.write("# Mills et al. 2004 optical tweezers data, second hand: marker centres and error bars of\n"
             "# Fig. 3 of arXiv:1903.06479 (vector graphics). Uncertainty of the extraction about\n"
             "# 0.1 um and 1 pN; half_bar is the plotted error bar half length.\n")
    w = csv.writer(fh)
    w.writerow(["which", "force_pN", "diameter_um", "half_bar_um"])
    w.writerows(rows)
print(rows)
