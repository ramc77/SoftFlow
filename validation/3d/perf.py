"""Speed on this machine: the repository's bench_fluid3d (fluid only, MLUPS) for
1..ncores threads, and a coupled suspension (40 capsules + fluid). Run on an idle
machine. No GPU was available, so the GPU path is not measured.

Developed by Prof. Ram.   python perf.py <bench_fluid3d> [<bench_fluid3d native>]
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

COUPLED = r'''
import sys, time
sys.path.insert(0, sys.argv[1])
from common import *
f = sc.LBFluid_D3Q19(params(96, 64, 64, walls="y", g=(1e-6, 0, 0)))
f.initialize()
sus = sc.SphereSuspension_D3Q19(f, sc.SphereParams())
m = sc.MembraneParams3D(); m.Gs = 0.02
k = 0
for i in range(5):
    for j in range(4):
        for l in range(2):
            sus.addCapsule(sc.TriMesh.icosphere(3, 6.0, [9.6 + 19.2 * i, 8.0 + 16 * j, 16.0 + 32 * l]), m)
            k += 1
sus.run(5)
t = time.time(); sus.run(60); dt = time.time() - t
print("COUPLED", 96 * 64 * 64 * 60 / dt / 1e6, k)
'''


def main(argv):
    ncores = os.cpu_count()
    rows = []
    for rep in range(3):
        for build, exe in zip(("portable", "native"), argv[1:]):
            for t in range(1, ncores + 1):
                env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_PROC_BIND="true")
                out = subprocess.run([exe, "96", "30"], env=env, capture_output=True, text=True, check=True).stdout
                for lat, coll, v in re.findall(r"(D3Q\d+) (\w+): step\s+([\d.]+) MLUPS", out):
                    rows.append((f"fluid_{build}", lat, coll, t, rep, float(v)))
        for t in range(1, ncores + 1):
            env = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_PROC_BIND="true")
            out = subprocess.run([sys.executable, "-c", COUPLED, HERE], env=env, capture_output=True,
                                 text=True, check=True).stdout
            rows.append(("coupled_40_capsules", "D3Q19", "TRT", t, rep, float(out.split()[1])))
        print("repeat", rep + 1, "done", flush=True)
    with open(os.path.join(HERE, "results", "perf.csv"), "w") as fh:
        fh.write("case,lattice,collision,threads,repeat,MLUPS\n")
        fh.writelines(",".join(map(str, r)) + "\n" for r in rows)


if __name__ == "__main__":
    main(sys.argv)
