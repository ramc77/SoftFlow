"""Extract the marker centres of Fig. 5 of arXiv:2211.15814 from its vector graphics.

Developed by Prof. Ram.  Usage: python extract_fig5.py arXiv2211.15814.pdf out.csv
(needs pdftocairo).
"""
import csv, re, subprocess, sys, tempfile, os

pdf, out = sys.argv[1], sys.argv[2]
svg = os.path.join(tempfile.mkdtemp(), "p.svg")
subprocess.run(["pdftocairo", "-f", "17", "-l", "17", "-svg", pdf, svg], check=True)
paths = re.findall(r"<path[^>]*>", open(svg).read())


def pts(p):
    d = re.search(r' d="([^"]*)"', p).group(1)
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
    xy = list(zip(v[0::2], v[1::2]))
    m = re.search(r'transform="matrix\(([^)]*)\)"', p)
    if m:
        a, b, c, e, f, g = map(float, m.group(1).split(","))
        xy = [(a * x + c * y + f, b * x + e * y + g) for x, y in xy]
    return xy


def centre(xy):
    xs, ys = [p[0] for p in xy], [p[1] for p in xy]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)


# calibrate on the dotted grid lines (t = 0..5, D = 0.6..0 from the top)
gx, gy = set(), set()
for p in paths:
    if "rgb(62.7" in p:
        x0, y0, w, h = centre(pts(p))
        if w < 0.01 and h > 100:
            gx.add(round(x0, 3))
        if h < 0.01 and w > 100:
            gy.add(round(y0, 3))
gx, gy = sorted(gx), sorted(gy)
assert len(gx) == 6 and len(gy) == 7, (gx, gy)
to_t = lambda x: (x - gx[0]) * 5 / (gx[5] - gx[0])
to_D = lambda y: (gy[6] - y) * 0.6 / (gy[6] - gy[0])

colours = {"rgb(100%, 64.7": "Pozrikidis 1995", "rgb(25.4": "Ramanujan & Pozrikidis 1998",
           "rgb(0%, 39.2": "Doddi & Bagchi 2008"}
rows = []
for p in paths:
    for key, name in colours.items():
        if f'stroke="{key}' in p:
            x, y, w, h = centre(pts(p))
            if w < 20 and h < 20:
                rows.append((name, round(to_t(x), 4), round(to_D(y), 4)))
rows = sorted({r for r in rows if r[1] >= 0 and not (r[1] < 0.35 and r[2] > 0.3)})   # drop legend keys
with open(out, "w", newline="") as fh:
    fh.write("# Marker centres of Fig. 5 of arXiv:2211.15814 (neo-Hookean capsule, viscosity ratio 1),\n"
             "# which re-plots the named authors' results. Second-hand digitisation.\n"
             "# Ca there is mu*gamma*a/Es; this file does not convert it. t = gamma*t.\n")
    w = csv.writer(fh)
    w.writerow(["source", "gamma_t", "D"])
    w.writerows(rows)
print(len(rows), gx, gy)
