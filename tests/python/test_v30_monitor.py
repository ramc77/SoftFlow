"""SoftFlow 3.0: monitoring commands in 3D.

groups(), metrics() / get_segregation_results(), stability(), warmup(),
clog_monitor() / clog_events(), fluid_fill() and coupling(): the same
commands and definitions as in 2D, on the 3D front end.
"""
import os
import sys
import warnings

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation, Simulation  # noqa: E402


def arch_setup(tmp_path, **clog):
    """Two fixed spheres bridging the y walls of a channel: an arch at x = 12."""
    s = SoftFlowSimulation().domain(24, 14, 10, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9).body_force(2e-6, 0, 0)
    s.output("vtk", directory=str(tmp_path), interval=0)
    s.particle_type("b", is_rigid=True)
    s.particle("b", center=(12, 3.6, 5), radius=3, fixed=True)
    s.particle("b", center=(12, 9.4, 5), radius=3, fixed=True)
    s.clog_monitor(throat_x=12, throat_y=(0.5, 12.5), interval=5, **clog)
    return s


def test_clog_monitor_finds_an_arch_and_records_the_event(tmp_path):
    s = arch_setup(tmp_path, criterion="passages", clog_min_steps=20, declog="none")
    s.run(60)
    ev = s.clog_events()
    assert len(ev) == 1
    e = ev[0]
    assert e["arch_size"] == 2 and e["arch_capsules"] == [0, 1]
    assert e["start_step"] == 5 and e["detect_step"] == 25 and e["end_step"] == -1
    rows = open(tmp_path / "clog_flux.csv").read().splitlines()
    assert rows[0] == "step,Q,Q_over_Q0,state,arch_size,phi_local,passages_total"
    assert os.path.exists(tmp_path / "clog_events.csv") and os.path.exists(tmp_path / "clog_passages.csv")


def test_no_arch_when_one_sphere_is_missing(tmp_path):
    s = SoftFlowSimulation().domain(24, 14, 10, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9).body_force(2e-6, 0, 0)
    s.output("vtk", directory=str(tmp_path), interval=0)
    s.particle_type("b", is_rigid=True)
    s.particle("b", center=(12, 3.6, 5), radius=3, fixed=True)
    s.clog_monitor(throat_x=12, throat_y=(0.5, 12.5), interval=5, criterion="passages", clog_min_steps=10)
    s.run(30)
    assert s.clog_events() == [] and s._clog3d.last_arch == []


def test_declog_pulse_scales_the_driving_and_restores_it(tmp_path):
    s = arch_setup(tmp_path, criterion="flux", clog_flux_fraction=0.5, clog_min_steps=10,
                   declog="body_force", declog_strength=-1.0, declog_steps=20)
    s.run(20)
    mon = s._clog3d
    assert mon.q0 > 0 and len(s.clog_events()) == 1                    # detected at step 15
    core = s._fluid3d.fl.core
    s.run(10)
    assert mon.state == mon.DECLOGGING and list(core.params().body_force) == [-2e-6, 0.0, 0.0]
    s.run(20)
    assert mon.state == mon.RECOVERING and list(core.params().body_force) == [2e-6, 0.0, 0.0]
    assert s.clog_events()[0]["declogged"]


def test_passages_count_a_sphere_carried_through_the_throat(tmp_path):
    s = SoftFlowSimulation().domain(20, 12, 12, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8)
    s.output("vtk", directory=str(tmp_path), interval=0)
    s.particle_type("b", is_rigid=True)
    s.particle("b", center=(8.5, 6.0, 6.0), radius=2.5, fixed=True)
    s.clog_monitor(throat_x=10, throat_y=(0.5, 10.5), interval=1, criterion="passages")
    s.initialize()
    sus = s._fluid3d.spheres
    for _ in range(30):   # move the sphere by hand through the throat plane and back across the period
        b = sus.sphere(0)
        b.center = [b.center[0] + 1.0, b.center[1], b.center[2]]
        s.run(1)
    assert s._clog3d.passages_total == 2       # first seen at x 9.5; to 38.5 it crosses x = 10 and 30
    rows = open(tmp_path / "clog_passages.csv").read().splitlines()
    assert rows[0] == "step,capsule,direction,state" and len(rows) == 3


def test_clog_monitor_restarts_from_a_checkpoint(tmp_path):
    a = arch_setup(tmp_path, criterion="passages", clog_min_steps=20, declog="none")
    a.run(30)
    path = a.save_checkpoint(str(tmp_path / "c.sfck"))
    b = arch_setup(tmp_path, criterion="passages", clog_min_steps=20, declog="none")
    b.restart(path)
    assert b.clog_events() == a.clog_events() and b._clog3d.q0 == a._clog3d.q0
    a.run(20)
    b.run(20)
    assert b.clog_events() == a.clog_events()


def test_groups_in_3d():
    s = SoftFlowSimulation().domain(24, 14, 10, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9).body_force(2e-6, 0, 0)
    s.particle_type("cell", model="neo_hookean", G_s=0.01)
    s.particle("cell", center=(12, 7, 5), radius=3)
    s.run(20)
    g = s.groups()
    assert g["nu"] == pytest.approx(0.4 / 3)
    assert g["compressibility"] == pytest.approx(3 * 2e-6 * 24)
    assert g["d_particle"] == pytest.approx(6.0, rel=0.03)
    assert g["Ca"] == pytest.approx(g["mu"] * g["U_channel"] * 0.5 * g["d_particle"] / 0.01)
    assert Simulation(nx=12, ny=10, nz=10, dimension=3).groups()["U_channel"] == 0.0


def test_metrics_follow_the_2d_definitions(tmp_path):
    s = SoftFlowSimulation().domain(24, 22, 10, dim=3)                 # H = 20 between the y walls
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9)
    s.output("vtk", directory=str(tmp_path), interval=0)
    s.particle_type("a", is_rigid=True)
    s.particle_type("b", is_rigid=True)
    s.particle("a", center=(5, 3.2, 5), radius=2.5, fixed=True)       # y - 0.5 = 2.7 < 0.15 H: near the wall
    s.particle("a", center=(14, 10.5, 5), radius=2.5, fixed=True)
    s.particle("b", center=(21, 10.5, 5), radius=2.5, fixed=True)
    s.metrics(interval=5)
    s.run(5)
    r = s.get_segregation_results()
    assert r.margination_parameter == [0.5, 0.0]
    assert r.separation_efficiency[0] == pytest.approx((0.5 - 0.3) / 0.7)
    assert r.cfl_bottom == pytest.approx((3.2 - 2.5 - 0.5) / 20)
    assert r.cfl_top == pytest.approx((22 - 1.5 - 13.0) / 20)
    assert np.sum(r.lateral_distribution[0]) * 20 / 20 == pytest.approx(1.0)
    assert len(r.rdf_r) == 50
    text = open(tmp_path / "metrics_5.csv").read()
    assert text.startswith("step,time,mixing_entropy,cfl_bottom")


def test_stability_dumps_and_stops_on_nan(tmp_path):
    s = SoftFlowSimulation().domain(10, 8, 8, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8)
    s.output("vtk", directory=str(tmp_path), interval=0)
    s.stability()
    s.initialize()
    core = s._fluid3d.fl.core
    shape = (6, 6, 10)                                  # the lattice: wall layers left out
    rho = np.ones(shape)
    rho[2, 2, 2] = np.nan
    z = np.zeros(shape)
    core.initializeFields(rho, z, z, z)
    with pytest.raises(FloatingPointError, match="step 100"):
        s.run(200)
    assert os.path.exists(tmp_path / "failure_dump_00000100.txt")
    assert os.path.exists(tmp_path / "failure_00000100.sfck")


def test_stability_warns_on_mach_and_refuses_no_renormalisation():
    s = SoftFlowSimulation().domain(10, 8, 8, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8).body_force(2e-3, 0, 0)
    s.stability(max_mach=0.01)
    with pytest.warns(UserWarning, match="Mach"):
        s.run(200)
    t = SoftFlowSimulation().domain(10, 8, 8, dim=3).fluid(tau=0.8)
    t.stability(ibm_wall_renormalization=False)
    with pytest.raises(ValueError, match="renormalises"):
        t.run(1)


def test_warmup_ramps_and_restores_the_driving():
    def make():
        s = SoftFlowSimulation().domain(10, 12, 8, dim=3)
        s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8).body_force(1e-5, 0, 0)
        return s
    s = make()
    s.warmup(steps=50, ramp_steps=50)
    core = s._fluid3d.fl.core
    assert list(core.params().body_force) == [1e-5, 0.0, 0.0] and core.currentStep() == 100
    t = make()
    t.run(100)
    # 50 steps at rest and a ramp give less flow than 100 steps at full force
    assert 0 < s.fluid_velocity()[0].max() < 0.7 * t.fluid_velocity()[0].max()


def test_inlet_warmup_uses_the_inlet_scale():
    s = SoftFlowSimulation().domain(30, 10, 8, dim=3)
    s.boundary(x="inlet_outlet", y="wall", z="wall").fluid(tau=0.8, inlet_velocity=0.02)
    s.warmup(steps=20, ramp_steps=0)
    assert np.abs(s.fluid_velocity()).max() < 1e-12      # nothing came in while the inlet was off
    s.run(10)
    assert s.fluid_velocity()[0, 4, 5, 0] == pytest.approx(0.02, rel=1e-9)


def test_fluid_fill_and_coupling_are_accepted_as_in_2d():
    s = SoftFlowSimulation().domain(10, 8, 8, dim=3)
    s.fluid_fill("all").coupling("ibm", "two_way")
    assert s._coupling["method"] == "ibm"
    with pytest.raises(ValueError):
        s.coupling("spring")
