"""Tier 2: neo-Hookean capsule in shear at finite Ca (viscosity ratio 1), set up
as in arXiv:2211.15814: walls 8 radii apart, periodic in the other directions.

Their Ca is mu gamma a / Es with Es = 3 Gs, so Ca_here = 3 x theirs.
Developed by Prof. Ram.   OMP_NUM_THREADS=1 python t2_capsule.py
"""
from common import *

CA_REF = (0.0125, 0.025, 0.05, 0.1, 0.2)


def case(job):
    Ca_ref, R, level, gamma = job
    rows = capsule_in_shear(3 * Ca_ref, R, level, gamma, 5.0)
    write_csv(f"t2_capsule_trace_Ca{Ca_ref:g}_R{int(R)}.csv", rows)
    last = rows[-1]
    append_csv("t2_capsule.csv", dict(Ca_ref=Ca_ref, Ca=3 * Ca_ref, R=R, vertices=10 * 4 ** level + 2,
                                      Re=gamma * R * R * 6, D=last["D"],
                                      angle_over_pi=last["angle_over_pi"],
                                      volume_ratio=last["volume_ratio"]))


if __name__ == "__main__":
    if os.path.exists(os.path.join(RESULTS, "t2_capsule.csv")):
        os.remove(os.path.join(RESULTS, "t2_capsule.csv"))
    # Re = 0.05 (theirs 0.01)
    jobs = [(c, 6.0, 3, 0.05 / 6 / 36) for c in CA_REF] + [(c, 9.0, 4, 0.05 / 6 / 81) for c in CA_REF]
    pmap(case, jobs, workers=int(os.environ.get("WORKERS", "2")))
