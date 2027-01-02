"""SoftFlow 3.0: semi-implicit membrane force, sim.ibm(membrane_iterations=k).

A stiff capsule in shear diverges with the explicit force and stops with an
error instead of exhausting memory; with the semi-implicit force it runs.
"""
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation, Simulation  # noqa: E402


def capsule(G_s, iterations=0, steps=300):
    s = SoftFlowSimulation().domain(24, 26, 24, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.wall_velocity("y+", (0.02, 0.0, 0.0))
    s.wall_velocity("y-", (-0.02, 0.0, 0.0))
    s.particle_type("cap", model="neo_hookean", G_s=G_s)
    s.particle("cap", center=(12, 13, 12), radius=6)
    if iterations:
        s.ibm(membrane_iterations=iterations)
    s.run(steps)
    return np.asarray(s.fluid_velocity())


def test_stiff_capsule_raises_explicitly_and_runs_semi_implicitly():
    with pytest.raises(RuntimeError, match="membrane_iterations"):
        capsule(G_s=5.0)
    u = capsule(G_s=5.0, iterations=8)
    assert np.isfinite(u).all() and np.abs(u).max() < 0.1


def test_stable_capsule_is_unchanged_to_within_the_coupling_error():
    a, b = capsule(G_s=0.02), capsule(G_s=0.02, iterations=4)
    assert np.abs(a - b).max() < 1e-3


def test_ibm_rejects_bad_values():
    s = SoftFlowSimulation().domain(12, 12, 12, dim=3)
    with pytest.raises(ValueError):
        s.ibm(membrane_iterations=-1)
    with pytest.raises(ValueError):
        s.ibm(membrane_iterations=4, membrane_relaxation=0.0)
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(12, 12).ibm(membrane_iterations=4)


def simulation_capsule(iterations=0):
    s = Simulation(nx=24, ny=26, nz=24, dim=3)
    s.set_fluid(tau=1.0, collision="trt")
    s.set_periodic_x()
    s.set_moving_wall(0.02, -0.02)
    s.add_capsule((12, 13, 12), 6, G_s=5.0)
    if iterations:
        s.set_ibm_iterations(membrane_iterations=iterations)
    s.run(300, progress=False)
    return np.asarray(s.fluid_velocity())


def test_simulation_class_takes_the_semi_implicit_force():
    with pytest.raises(RuntimeError, match="membrane_iterations"):
        simulation_capsule()
    u = simulation_capsule(iterations=8)
    assert np.isfinite(u).all() and np.abs(u).max() < 0.1
    with pytest.raises(ValueError):
        Simulation(nx=20, ny=20).set_ibm_iterations(membrane_iterations=4)


def retracted(value, cls="setup"):
    if cls == "setup":
        s = SoftFlowSimulation().domain(24, 24, 24, dim=3)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
        s.wall_velocity("y+", (0.02, 0.0, 0.0))
        s.particle_type("cap", model="neo_hookean", G_s=0.02)
        s.particle("cap", center=(12, 12, 12), radius=5)
        s.ibm(capsule_retraction=value)
        s.run(50)
    else:
        s = Simulation(nx=24, ny=24, nz=24, dim=3)
        s.set_fluid(tau=1.0, collision="trt")
        s.set_periodic_x()
        s.set_moving_wall(0.02, 0.0)
        s.add_capsule((12, 12, 12), 5, G_s=0.02)
        s.set_ibm_iterations(capsule_retraction=value)
        s.run(50, progress=False)
    return np.asarray(s.fluid_velocity())


@pytest.mark.parametrize("cls", ["setup", "simulation"])
def test_capsule_retraction_reaches_the_engine(cls):
    off, auto = retracted(0.0, cls), retracted("auto", cls)
    same = retracted(sc.default_capsule_retraction(5.0), cls)
    assert np.isfinite(auto).all()
    assert np.abs(auto - off).max() > 1e-7
    assert np.abs(auto - same).max() < np.abs(auto - off).max() * 0.1   # the mesh volume is slightly below 4/3 pi R^3


def test_capsule_retraction_rejects_bad_values():
    s = SoftFlowSimulation().domain(12, 12, 12, dim=3)
    for bad in (-1.0, "big", float("nan")):
        with pytest.raises(ValueError):
            s.ibm(capsule_retraction=bad)
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(12, 12).ibm(capsule_retraction="auto")
    with pytest.raises(ValueError):
        Simulation(nx=20, ny=20).set_ibm_iterations(capsule_retraction="auto")
