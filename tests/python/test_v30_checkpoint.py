"""SoftFlow 3.0: 3D checkpoints.

save_checkpoint() writes everything that evolves (fluid populations and
fields, spheres, capsule vertices, contact springs, adhesion bonds and the
random-number state, scalar populations and particle book-keeping); after
the same setup, restart() continues so that the run matches an unbroken one
bit for bit.
"""
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation, Simulation  # noqa: E402


def setup(scalar=True, cells=2):
    s = SoftFlowSimulation().domain(30, 20, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9, collision="mrt").body_force(4e-6, 0, 0)
    s.particle_type("drug", is_rigid=True, density=1.2)
    s.particle_type("cell", model="neo_hookean", G_s=0.02)
    s.particle("drug", center=(7, 10, 10), radius=3)
    for k in range(cells):
        s.particle("cell", center=(17 + 8 * k, 10, 5.0 + 6 * k), radius=3.5)
    s.gravity(0, 0, apply_to="all", gz=-5e-6)
    s.interaction("particle-wall", epsilon=1e-4, sigma=1.0, r_cut=1.5, style="dem", friction_coeff=0.3)
    s.adhesion(enabled=True, k_on=0.5, k_off=0.002, d_bond=3.0, wall_adhesion=True)
    if scalar:
        s.scalar_transport(diffusivity=0.05, initial_concentration=0.1)
        s.scalar_source("drug", k_leach=0.01, C_eq=1.0, M_p_initial=20.0)
        s.scalar_source("cell", k_adsorb=0.01, k_desorb=0.002)
    s.seed(7)
    return s


def state(s):
    return (s.fluid_velocity(), s.fluid_density(), s.particle_positions(), s.particle_velocities(),
            s.get_concentration(), s.get_adhesion_bonds(), s.get_scalar_exchange())


def test_restart_matches_an_unbroken_run_bit_for_bit(tmp_path):
    a = setup()
    a.run(160)
    b = setup()
    b.run(80)
    path = b.save_checkpoint(str(tmp_path / "c.sfck"))
    c = setup()
    c.restart(path)
    assert c._fluid3d.fl.current_step == 80
    c.run(80)
    A, C = state(a), state(c)
    assert len(A[5]) > 0                                   # bonds formed and were carried over
    for x, y in zip(A[:5], C[:5]):
        assert np.array_equal(x, y)
    assert A[5] == C[5] and A[6] == C[6]


def test_restart_refuses_another_setup(tmp_path):
    b = setup()
    b.run(5)
    path = b.save_checkpoint(str(tmp_path / "c.sfck"))
    with pytest.raises(RuntimeError, match="capsules"):
        setup(cells=1).restart(path)
    with pytest.raises(RuntimeError, match="scalar"):
        setup(scalar=False).restart(path)
    with pytest.raises(FileNotFoundError):
        setup().restart(str(tmp_path / "missing.sfck"))


def test_checkpoint_interval_writes_files(tmp_path):
    s = SoftFlowSimulation().domain(12, 10, 10, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8).body_force(1e-5)
    s.output("vtk", directory=str(tmp_path), interval=0)
    s.checkpoint(interval=10)
    s.run(30)
    names = sorted(n for n in os.listdir(tmp_path) if n.endswith(".sfck"))
    assert names == ["checkpoint_00000010.sfck", "checkpoint_00000020.sfck", "checkpoint_00000030.sfck"]
    t = SoftFlowSimulation().domain(12, 10, 10, dim=3)
    t.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8).body_force(1e-5)
    t.restart(str(tmp_path / names[1]))
    t.run(10)
    assert np.array_equal(t.fluid_velocity(), s.fluid_velocity())


def test_facade_checkpoint_in_3d(tmp_path):
    def make():
        sim = Simulation(nx=12, ny=10, nz=10, dimension=3)
        sim.enable_scalar_transport(diffusivity=0.05, initial_concentration=0.2)
        return sim
    a = make()
    a.run(10)
    a.save_checkpoint(str(tmp_path / "f.sfck"))
    b = make()
    b.load_checkpoint(str(tmp_path / "f.sfck"))
    a.run(5)
    b.run(5)
    assert np.array_equal(a.get_concentration(), b.get_concentration())
