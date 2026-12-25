"""Parameter sweeps for clogging studies (v1.2).

Layout written by :func:`run_sweep`::

    <root>/
      sweep.json                  the grid, seeds and steps
      runs/<point>_s<seed>/       one directory per (point, seed)
          config/run_manifest.json   + "sweep" block: point, seed, threads,
                                       measured Re/Ma/Da at the end
          clog_events.csv  clog_passages.csv  clog_flux.csv
      summary.csv                 regenerated FROM THE EVENT LOGS

Regenerate the summary after changing a definition (e.g. the lifetime
threshold) with :func:`rebuild_summary`; no rerun needed.

``build`` is a module-level function ``build(point: dict, out_dir: str,
seed: int) -> sim`` returning an un-initialised ``SoftFlowSimulation`` (or
``pysoftflow.Simulation``) that already has a clog monitor. It must be
importable (picklable) when ``workers > 1``.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from .analysis import clogging

__all__ = ["grid", "run_point", "run_sweep", "rebuild_summary"]


def grid(**axes: Sequence) -> List[Dict]:
    """Cartesian product of named axes: grid(w=[1.2, 1.5], Gs=[0.01, 0.1])."""
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(axes[k] for k in keys))]


def _point_name(point: Dict) -> str:
    def fmt(v):
        return f"{v:g}" if isinstance(v, float) else str(v)
    return "_".join(f"{k}{fmt(v)}" for k, v in point.items()).replace("/", "-")


def run_point(build: Callable, point: Dict, out_dir: str, seed: int, steps: int,
              target_events: int = 0, check_every: int = 5000) -> Dict:
    """Run one (point, seed). Stops at ``steps`` or after ``target_events``
    clogs. Returns the summary row (from the event logs)."""
    os.makedirs(out_dir, exist_ok=True)
    sim = build(dict(point), out_dir, int(seed))
    sim.initialize()
    core = sim._core   # both SoftFlowSimulation and pysoftflow.Simulation keep the C++ object here
    t0 = time.time()
    done = 0
    while done < steps:
        n = min(check_every, steps - done)
        for _ in range(n):
            core.step()
        done += n
        mon = core.clogMonitor()
        if target_events and mon is not None and len(mon.events()) >= target_events:
            break
    mon = core.clogMonitor()
    if mon is not None:
        mon.flush()
    g = dict(core.dimensionlessGroups())
    # Record the sweep metadata next to the C++ manifest.
    mpath = os.path.join(out_dir, "config", "run_manifest.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            m = json.load(f)
        m["sweep"] = dict(point=point, seed=int(seed), steps_run=done,
                          wall_time_s=time.time() - t0,
                          omp_num_threads=os.environ.get("OMP_NUM_THREADS", ""),
                          measured=g)
        m.setdefault("derived", {}).update({f"measured_{k}": v for k, v in g.items()})
        with open(mpath, "w") as f:
            json.dump(m, f, indent=2)
    try:
        core.finalize()
    except Exception:
        pass
    row = clogging.summarize_run(out_dir)
    row.update({f"param_{k}": v for k, v in point.items()})
    row["seed"] = int(seed)
    row["steps_run"] = done
    return row


def _worker(args):
    build, point, out_dir, seed, steps, target = args
    return run_point(build, point, out_dir, seed, steps, target)


def run_sweep(build: Callable, points: Iterable[Dict], root: str, steps: int,
              seeds: Sequence[int] = (1,), target_events: int = 0,
              workers: int = 1) -> List[Dict]:
    """Run every (point, seed) and write ``summary.csv``.

    Aim for 50-100 clogs per point (``target_events``); with fewer the
    bootstrap interval on p is wide."""
    points = list(points)
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    with open(os.path.join(root, "sweep.json"), "w") as f:
        json.dump(dict(points=points, seeds=list(seeds), steps=steps,
                       target_events=target_events), f, indent=2)
    jobs = []
    names = {}
    for p in points:
        name = _point_name(p)
        if name in names and names[name] != p:
            raise ValueError(
                f"sweep points {names[name]} and {p} both map to the run folder '{name}' "
                "(folder names keep 6 significant digits); change the values or the axis names")
        names[name] = p
        for s in seeds:
            d = os.path.join(root, "runs", f"{name}_s{s}")
            jobs.append((build, p, d, s, steps, target_events))
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(_worker, jobs)
    else:
        rows = [_worker(j) for j in jobs]
    clogging.write_summary_csv(rows, os.path.join(root, "summary.csv"))
    return rows


def rebuild_summary(root: str, thresholds: Iterable[int] = (), discard_first: int = 1) -> List[Dict]:
    """Recompute ``summary.csv`` from the per-run event logs."""
    runs_dir = os.path.join(root, "runs")
    rows = []
    for d in sorted(os.listdir(runs_dir)):
        full = os.path.join(runs_dir, d)
        if not os.path.isdir(full):
            continue
        row = clogging.summarize_run(full, discard_first=discard_first, thresholds=thresholds)
        mpath = os.path.join(full, "config", "run_manifest.json")
        if os.path.exists(mpath):
            with open(mpath) as f:
                m = json.load(f)
            sw = m.get("sweep", {})
            row.update({f"param_{k}": v for k, v in sw.get("point", {}).items()})
            row["seed"] = sw.get("seed")
        rows.append(row)
    clogging.write_summary_csv(rows, os.path.join(root, "summary.csv"))
    return rows
