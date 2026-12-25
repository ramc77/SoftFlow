"""Check an INSTALLED SoftFlow package: create and step a small simulation.

Run it with the interpreter the wheel was installed in, outside the checkout
and without a build directory on PYTHONPATH:

    cd "$(mktemp -d)" && python /path/to/tests/wheel_smoke.py
"""
import pathlib
import sys

import numpy as np

import pysoftflow
import softflow_core

repo = pathlib.Path(__file__).resolve().parents[1]
for mod in (pysoftflow, softflow_core):
    path = pathlib.Path(mod.__file__).resolve()
    if path.is_relative_to(repo):
        sys.exit(f"{mod.__name__} comes from the source tree: {path}")

sim = pysoftflow.SoftFlowSimulation()
sim.domain(nx=40, ny=24)
sim.boundary(x="periodic", y="wall")
sim.fluid(tau=0.8)
sim.body_force(1e-5, 0.0)
sim.particle_type("cell", model="skalak", G_s=0.01)
sim.particle("cell", center=(20, 12), radius=5.0)
sim.initialize()
for _ in range(200):
    sim.step()
u = np.asarray(sim.core.lbmSolver().field().velocity_x())
assert np.isfinite(u).all() and u.max() > 1e-5
print("wheel OK:", softflow_core.__file__)
