"""Shared helpers for the validation scripts (no matplotlib needed)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MEDIA = os.path.join(ROOT, "docs", "media")
os.makedirs(MEDIA, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, HERE)


def core():
    """Import softflow_core (set PYTHONPATH to the build/python directory)."""
    import softflow_core
    return softflow_core


def quiet_params(sc, nx, ny, out="/tmp/sf_validation"):
    p = sc.SimulationParams()
    p.nx, p.ny = nx, ny
    p.output_dir = out
    p.output_interval = 0
    p.vtk_dump_every = 0
    p.csv_dump_every = 0
    p.probe_dump_every = 0
    p.stats_dump_every = 0
    p.enable_profiling = False
    p.rng_seed = 2026
    return p
