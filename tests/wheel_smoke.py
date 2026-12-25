"""Check an installed SoftFlow (wheel or editable), from outside the repository.

    env -u PYTHONPATH python tests/wheel_smoke.py

Imports both modules as installed (never through PYTHONPATH), prints
where they came from, and runs the quasi-2D Darcy benchmark: in a periodic
gap of height h, a body force f drives the depth-averaged flow
u = f h^2 / (12 nu). Exits non-zero on any failure.
"""
import os
import sys
import tempfile

# Never pick up a source tree: drop the script's folder and the working
# directory from the import path, and refuse to run with PYTHONPATH set.
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if p not in ("", here, os.getcwd())]
if os.environ.get("PYTHONPATH"):
    sys.exit("wheel_smoke: unset PYTHONPATH so that the installed package is tested")

import softflow_core  # noqa: E402
import pysoftflow  # noqa: E402
from pysoftflow import SoftFlowSimulation  # noqa: E402
from pysoftflow import quasi2d as q2  # noqa: E402

for mod in (softflow_core, pysoftflow):
    # An editable install maps pysoftflow to the source tree; softflow_core
    # always comes from the environment.
    print(f"{mod.__name__:14s} {os.path.realpath(mod.__file__)}")

if not hasattr(softflow_core, "Quasi2DParams"):
    sys.exit("wheel_smoke: softflow_core has no quasi-2D mode (not a v2.0 build)")

tau, gap, f = 0.8, 6.0, 1e-6
nu = (tau - 0.5) / 3.0
with tempfile.TemporaryDirectory() as out:
    sim = SoftFlowSimulation()
    sim.domain(16, 16)
    sim.boundary(x="periodic", y="periodic")
    sim.fluid(tau=tau)
    sim.body_force(fx=f)
    sim.quasi2d(gap=gap)
    sim.output(directory=out, interval=0)
    sim.initialize()
    for _ in range(600):
        sim.step()
    u = float(sim.core.field().velocity_x()[5, 5])
u_darcy = f * gap ** 2 / (12.0 * nu)
err = abs(u - u_darcy) / u_darcy
print(f"Darcy benchmark: u = {u:.10e}, f h^2/(12 nu) = {u_darcy:.10e}, rel. error {err:.2e}")
if err > 1e-6:
    sys.exit("wheel_smoke: quasi-2D Darcy benchmark failed")

# The pure-Python theory module ships with the package too.
r = q2.disc_speed_ratio(H=12.0, h1=3.0, h2=3.0)
print(f"pysoftflow.quasi2d free-disc speed ratio (films H/4): {r:.4f}  (theory 1.2)")
if abs(r - 1.2) > 1e-9:
    sys.exit("wheel_smoke: pysoftflow.quasi2d returned an unexpected value")
print("wheel_smoke: OK")
