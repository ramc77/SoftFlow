"""Tutorial 4: a small clogging sweep (2 apertures x 2 softnesses x 2 seeds).

    OMP_NUM_THREADS=1 python t04_sweep.py            # full (~1 h on 4 cores)
    OMP_NUM_THREADS=1 python t04_sweep.py --smoke    # ~2 min
"""
import argparse
import os

from pysoftflow import SoftFlowSimulation
from pysoftflow.batch import grid, run_sweep

NX, NY, R = 320, 96, 6.0


def build(point, out_dir, seed):
    w = point["w"] * 2 * R
    y0, y1 = 0.5 * (NY - w), 0.5 * (NY + w)
    sim = SoftFlowSimulation()
    sim.domain(NX, NY)
    sim.boundary(x="periodic", y="wall")
    sim.obstacle("rect", p1=(195, 0), p2=(205, y0))
    sim.obstacle("rect", p1=(195, y1), p2=(205, NY))
    sim.fluid(tau=0.8)
    sim.body_force(fx=4e-6)
    sim.particle_type("cell", model="skalak", G_s=point["Gs"])
    sim.region("feed", x=(8, 185), y=(8, NY - 8))
    sim.generate("cell", count=44, region="feed", radius=R, seed=seed, min_gap=1.5)
    sim.interaction("particle-particle", style="dem", damping_normal=0.2,
                    friction_coeff=0.4, static_friction_coeff=0.5)
    sim.interaction("particle-obstacle", style="dem", damping_normal=0.2,
                    friction_coeff=0.4, static_friction_coeff=0.5)
    sim.adhesion(k_on=0.005, k_off=0.001, k_bond=0.006, d_bond=4.0, F_crit=0.01,
                 obstacle_adhesion=True, obstacle_k_on=0.005, obstacle_k_off=0.001)
    sim.clog_monitor(throat_x=200, throat_y=(y0, y1), surfaces=(0, 1),
                     clog_flux_fraction=0.35, clog_min_steps=1500,
                     declog="body_force", declog_strength=-1.5, declog_steps=1500)
    sim.seed(seed)
    sim.output(directory=out_dir, interval=0)
    return sim


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    steps = 4000 if a.smoke else 200000
    rows = run_sweep(build, grid(w=[1.5, 1.8], Gs=[0.01, 0.05]), root="sweep_t04",
                     steps=steps, seeds=[1, 2], target_events=80, workers=min(4, os.cpu_count()))
    for r in rows:
        print({k: r[k] for k in r if k in ("run", "n_events", "p", "p_ci_low", "p_ci_high")})
