"""v2.0: the quasi-2D mode is one Python call and everything follows."""
import os
import sys

import pytest

sc = pytest.importorskip("softflow_core")
if not hasattr(sc, "Quasi2DParams"):
    pytest.skip("built without the v2.0 quasi-2D mode", allow_module_level=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from pysoftflow.setup import SoftFlowSimulation  # noqa: E402


def test_one_switch_gives_darcy_flow(tmp_path):
    sim = SoftFlowSimulation()
    sim.domain(16, 16)
    sim.boundary(x="periodic", y="periodic")
    sim.fluid(tau=0.8)
    sim.body_force(fx=1e-6)
    sim.quasi2d(gap=6.0)                    # <- the switch
    sim.output(directory=str(tmp_path), interval=0)
    sim.initialize()
    assert sim.core.isQuasi2D()
    for _ in range(600):
        sim.step()
    nu = 0.1
    u_darcy = 1e-6 * 6.0 ** 2 / (12 * nu)
    u = sim.core.field().velocity_x()[5, 5]
    assert abs(u - u_darcy) / u_darcy < 1e-6
    g = sim.groups()
    assert g["gap"] == 6.0
    assert g["brinkman_length"] == pytest.approx(6.0 / 12 ** 0.5)
