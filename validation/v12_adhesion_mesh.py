"""Fix 1: bond number vs membrane node count, v1.2 receptor densities vs v1.1
node-to-node bonds. Usage: python v12_adhesion_mesh.py [<v1.1 build/python>]
(the v1.1 curve is drawn only if a v1.1 build is given)."""
import json
import os
import subprocess
import sys
from _common import HERE, MEDIA
from svgplot import Plot

WORKER = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import softflow_core as sc
v12 = hasattr(sc, "AnchorKind")
out = {}
for N in [32, 48, 64, 96, 128, 192, 256]:
    vals = []
    for seed in range(1, 5):
        ap = sc.AdhesionParams()
        ap.enabled = True; ap.wall_adhesion = True
        ap.wall_k_on = 0.02; ap.wall_k_off = 0.01; ap.F_crit = 1e9; ap.d_bond = 1.5
        ap.wall_receptor_spacing = 0.5
        if v12: ap.receptor_spacing = 1.0
        caps = sc.CapsuleSystem()
        caps.addCapsule(sc.Vec2d(100.0, 0.5 + 10.0 + 0.5), 10.0, N, sc.MembraneParams(), 0)
        adh = sc.AdhesionModel(ap, 1000 * seed + N)
        tot, n = 0.0, 0
        for s in range(5000):
            caps.clearAllForces()
            if v12: adh.update(caps, 1.0, 0.5, 60.0, 0, 200)
            else:   adh.update(caps, 1.0, 62, 0)
            if s > 1000: tot += adh.getNumBonds(); n += 1
        vals.append(tot / n)
    out[N] = sum(vals) / len(vals)
print(json.dumps(out))
'''


def run(pypath):
    r = subprocess.run([sys.executable, "-I", "-c", WORKER, pypath], capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError(r.stderr[-2000:])
    return {int(k): v for k, v in json.loads(lines[-1]).items()}


new = run(os.environ.get("SOFTFLOW_PY", os.path.join(HERE, "..", "build", "python")))
old = run(sys.argv[1]) if len(sys.argv) > 1 else None
json.dump(dict(v12=new, v11=old), open(f"{MEDIA}/v12_adhesion_mesh.json", "w"), indent=1)
Ns = sorted(new)
pl = Plot("Steady wall bonds of one capsule vs membrane resolution", "membrane nodes N",
          "mean number of bonds")
if old:
    pl.line(Ns, [old[n] for n in Ns], "v1.1 (node-to-node bonds)").scatter(Ns, [old[n] for n in Ns], color="#0072B2")
pl.line(Ns, [new[n] for n in Ns], "v1.2 (receptor density)").scatter(Ns, [new[n] for n in Ns], color="#D55E00")
pl.note("R = 10, gap 0.5, k_on = 0.02, k_off = 0.01, d_bond = 1.5, 4 seeds")
pl.save(f"{MEDIA}/v12_adhesion_mesh.svg")
print("v1.2", new)
print("v1.1", old)
