"""Tank-treading frequency measured by Fischer (2007), as re-plotted in Fig. 20 of
arXiv:2209.02328 (open circles; suspending medium 28.9 mPa s), from vector graphics.

Developed by Prof. Ram.  Usage: python extract_fischer.py arXiv2209.02328.pdf out.csv
"""
import csv, os, re, subprocess, sys, tempfile

pdf, out = sys.argv[1], sys.argv[2]
svg = os.path.join(tempfile.mkdtemp(), "p.svg")
subprocess.run(["pdftocairo", "-f", "23", "-l", "23", "-svg", pdf, svg], check=True)
rows = []
for p in re.findall(r"<path[^>]*>", open(svg).read()):
    if 'stroke="rgb(75%, 50%, 100%)"' not in p:
        continue
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*", re.search(r' d="([^"]*)"', p).group(1))]
    xs, ys = v[0::2], v[1::2]
    if max(xs) - min(xs) < 5:
        continue
    X, Y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    # frame of the plot in the path coordinates: 0..300 1/s and 0..10 1/s
    gamma = (X - 507.009) / (3365.482 - 507.009) * 300
    f = (Y - 260.008) / (2389.513 - 260.008) * 10
    rows.append((round(gamma, 1), round(f, 3)))
rows = sorted(set(r for r in rows if not (r[0] < 60 and r[1] > 7)))   # drop the legend key
with open(out, "w", newline="") as fh:
    fh.write("# Fischer 2007 (Biophys. J.) tank-treading frequency, second hand: circles of Fig. 20\n"
             "# of arXiv:2209.02328, suspending viscosity 28.9 mPa s. Overlapping circles may be lost.\n"
             "# Extraction uncertainty about 1 1/s in shear rate and 0.03 1/s in frequency.\n")
    w = csv.writer(fh)
    w.writerow(["shear_rate_1_s", "frequency_1_s"])
    w.writerows(rows)
print(len(rows), rows)
