"""Tier 3: optical-tweezers stretching of a red cell (static, no fluid) against
the measurements of Mills et al. 2004 (reference/rbc_stretching_mills2004.csv).

Parameters as in tests/v30/test_redcells.cpp: units um and pN (uN/m = pN/um),
cell radius 3.91 um, bending 2e-19 J, volume penalty, 2 um contact patches
pulled at their edges. G_s = 7.3 uN/m, C3 = G_s/30 is the fit of Mills et al.
TO THESE DATA, so the Yeoh curve is a check of the implementation and not an
independent prediction. Nothing was tuned here.
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t3_stretch.py
"""
from common import *

FORCES = (16.2, 30.6, 46.7, 67.5, 87.6, 108.9, 130.0, 151.0, 173.0, 193.4)
CASES = [  # label, law, G_s (uN/m), C, vertex level
    ("yeoh_7.3", "YEOH", 7.3, 1 / 30, 4), ("yeoh_5.3", "YEOH", 5.3, 1 / 30, 4),
    ("yeoh_11.3", "YEOH", 11.3, 1 / 30, 4), ("neohookean_7.3", "NEO_HOOKEAN", 7.3, 1.0, 4),
    ("skalak_C100_7.3", "SKALAK", 7.3, 100.0, 4),
    ("yeoh_7.3_642", "YEOH", 7.3, 1 / 30, 3), ("yeoh_7.3_10242", "YEOH", 7.3, 1 / 30, 5),
]


def case(job):
    label, law, Gs, C, level = job
    ref = sc.TriMesh.redCell(level, 3.91)
    x = np.array(ref.x)
    p = sc.MembraneParams3D()
    p.law = getattr(sc.MembraneLaw3D, law)
    p.Gs, p.C, p.kb, p.kV = Gs, C, 2 * 0.2 / np.sqrt(3), 2000.0
    m = sc.Membrane3D(ref, p)
    faces = np.array(ref.f)
    h = np.linalg.norm(x[faces[:, 0]] - x[faces[:, 1]], axis=1).mean()
    ends = []
    for xe in (x[:, 0].max(), x[:, 0].min()):
        d = np.sqrt((x[:, 0] - xe) ** 2 + x[:, 1] ** 2 + x[:, 2] ** 2)
        ends.append(np.where((d < 1.0) & (d > 1.0 - h))[0])
    for F in FORCES:
        Fe = np.zeros_like(x)
        Fe[ends[0], 0] = F / len(ends[0])
        Fe[ends[1], 0] = -F / len(ends[1])
        it = sc.relax_static(m, Fe.tolist(), 1e-4 * F / len(ends[0]), 400000)
        y = np.array(m.positions)
        append_csv("t3_stretch.csv", dict(
            case=label, law=law, Gs=Gs, C=C, vertices=len(x), force_pN=F,
            axial_um=np.ptp(y[:, 0]), transverse_um=np.ptp(y[:, 1]),
            area_ratio=m.area() / m.referenceArea(), volume_ratio=m.volume() / m.referenceVolume(),
            converged=int(it >= 0)))
        if it < 0:
            break


if __name__ == "__main__":
    if os.path.exists(os.path.join(RESULTS, "t3_stretch.csv")):
        os.remove(os.path.join(RESULTS, "t3_stretch.csv"))
    pmap(case, CASES, workers=int(os.environ.get("WORKERS", "1")))
