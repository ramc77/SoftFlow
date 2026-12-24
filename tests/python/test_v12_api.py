"""v1.2 Python API: seed, static friction, receptor adhesion, clog monitor."""
import os
import sys

import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from pysoftflow.setup import SoftFlowSimulation  # noqa: E402


def _build(tmp, seed=11):
    sim = SoftFlowSimulation()
    sim.domain(160, 60)
    sim.boundary(x="periodic", y="wall")
    sim.obstacle("circle", center=(80, 22), radius=16)
    sim.fluid(tau=0.8)
    sim.body_force(fx=2e-6)
    sim.particle_type("cell", model="skalak", G_s=0.02)
    sim.region("up", x=(10, 60), y=(5, 55))
    sim.generate("cell", count=6, region="up", radius=5.0)
    sim.interaction("particle-particle", style="dem", friction_coeff=0.3,
                    static_friction_coeff=0.4)
    sim.adhesion(k_on=0.01, k_off=0.005, d_bond=3.0, obstacle_adhesion=True,
                 receptor_spacing=1.0)
    sim.clog_monitor(throat_x=80, throat_y=(38.5, 58.5), surfaces=(0, -2),
                     clog_min_steps=500, declog="body_force")
    sim.seed(seed)
    sim.output(directory=str(tmp), interval=0)
    return sim


def test_v12_api_runs_and_is_reproducible(tmp_path):
    a = _build(tmp_path / "a"); a.initialize()
    b = _build(tmp_path / "b"); b.initialize()
    for _ in range(300):
        a.step(); b.step()
    assert a.core.stateHash() == b.core.stateHash()
    g = a.groups()
    assert g["compressibility"] < 0.01 and g["Ma_max"] < 0.05
    assert a.core.clogMonitor().baselineFlux() > 0.0
    assert (tmp_path / "a" / "clog_flux.csv").exists()


def test_v12_stability_mrt_and_lubrication_options(tmp_path):
    sim = SoftFlowSimulation()
    sim.domain(60, 30)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.9, collision="mrt", mrt_lambda=0.25)
    sim.lubrication(obstacle_lubrication=False)
    sim.stability(max_mach=0.1, max_compressibility=0.02, abort_on_nan=False,
                  ibm_wall_renormalization=False)
    sim._build_params()
    p = sim._params
    assert abs(p.fluid.mrt_lambda - 0.25) < 1e-12
    assert p.lubrication.obstacle_lubrication is False
    assert p.max_mach == 0.1 and p.max_compressibility == 0.02
    assert p.abort_on_nan is False and p.ibm_wall_renormalization is False


def test_v12_polygon_obstacle_is_a_real_obstacle(tmp_path):
    sim = SoftFlowSimulation()
    sim.domain(80, 40)
    sim.boundary(x="periodic", y="wall")
    sim.obstacle("polygon", vertices=[(30, 0), (40, 12), (44, 12), (44, 0)])
    sim.fluid(tau=0.8)
    sim.body_force(fx=1e-6)
    sim.particle_type("cell", model="skalak", G_s=0.02)
    sim.particle("cell", center=(20, 20), radius=5.0)
    sim.adhesion(k_on=0.01, d_bond=4.0, obstacle_adhesion=True)
    sim.output(directory=str(tmp_path), interval=0)
    sim.initialize()
    sim.step()
    adh = sim.core.adhesion()
    assert len(adh.obstacleSites(0)) > 5          # ligands on the polygon surface
