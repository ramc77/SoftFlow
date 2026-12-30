"""SoftFlow 3.0: two-phase fluid (Shan-Chen) and free surface in 3D from Python.

The models are checked in tests/v30/test_multiphase3d.cpp (coexistence
densities equal on D2Q9, D3Q19, D3Q27; Laplace law; Carnahan-Starling;
dam break). Here: the same commands as in 2D, initial_density() and
fluid_pressure().
"""
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation, Simulation  # noqa: E402


def droplet(lattice="D3Q19"):
    s = SoftFlowSimulation().domain(32, 32, 32, dim=3, lattice=lattice)
    s.boundary(x="periodic", y="periodic", z="periodic").fluid(tau=1.0)
    s.fluid_phases(2, G=-5.5, eos="exponential")
    s.initial_density(lambda x, y, z: 0.0568 + 0.5 * (2.2485 - 0.0568) * (1 - np.tanh(
        (np.sqrt((x - 15.5) ** 2 + (y - 15.5) ** 2 + (z - 15.5) ** 2) - 8.0) / 2.0)))
    return s


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_a_droplet_keeps_its_phases_and_mass(lattice):
    s = droplet(lattice)
    s.initialize()
    m0 = s.fluid_density().sum()
    s.run(1500)
    rho = s.fluid_density()
    assert rho[16, 16, 16] > 2.0 and rho[0, 0, 0] < 0.1
    assert rho.sum() == pytest.approx(m0, rel=1e-12)
    p = s.fluid_pressure()
    assert p[16, 16, 16] > p[0, 0, 0]                    # Laplace: higher pressure inside


def test_facade_surface_tension_in_3d():
    sim = Simulation(nx=16, ny=16, nz=16, dimension=3)
    sim.enable_surface_tension(G=-5.5)
    sim._s3.initial_density(np.full((16, 16, 16), 0.5))
    sim.run(5)
    assert np.isfinite(sim._s3.fluid_density()).all()


def test_initial_density_checks():
    s = SoftFlowSimulation().domain(8, 8, 8, dim=3).fluid(tau=0.8)
    s.initial_density(np.ones((8, 8, 7)))
    with pytest.raises(ValueError, match="shape"):
        s.initialize()
    t = SoftFlowSimulation().domain(8, 8, 8, dim=3).fluid(tau=0.8)
    t.initial_density(lambda x, y, z: x - 4.0)
    with pytest.raises(ValueError, match="> 0"):
        t.initialize()
    with pytest.raises(ValueError, match="3D"):
        SoftFlowSimulation().domain(8, 8).initial_density(np.ones((8, 8)))


def test_dam_break_spreads_keeps_its_mass_and_empty_cells_hold_no_fluid():
    s = SoftFlowSimulation().domain(62, 4, 32, dim=3)
    s.boundary(x="wall", y="periodic", z="wall").fluid(tau=0.8)
    s.gravity(0, 0, apply_to="fluid", gz=-1e-4)
    s.enable_free_surface()
    s.set_empty_region((16, 61), (0, 3))                 # z defaults to all of it
    s.set_empty_region((0, 61), (0, 3), (21, 31))
    s.run(1)
    m0 = s.liquid_mass()
    s.run(1000)
    rho = s.fluid_density()
    empty = s._fluid3d._full(s._fluid3d.fl.core.emptyMask()) > 0
    assert rho[empty].max() == 0.0
    floor = rho[1, 2, 1:-1] > 0                          # the first fluid layer above the floor
    assert floor[:25].all()                              # the water front passed x = 25
    assert abs(s.liquid_mass() / m0 - 1.0) < 1e-10       # mass-conserving free surface


def test_free_surface_restarts_from_a_checkpoint(tmp_path):
    def make():
        s = SoftFlowSimulation().domain(30, 4, 20, dim=3)
        s.boundary(x="wall", y="periodic", z="wall").fluid(tau=0.8)
        s.gravity(0, 0, apply_to="fluid", gz=-1e-4)
        s.enable_free_surface()
        s.set_empty_region((10, 29), (0, 3))
        return s
    a = make()
    a.run(100)
    path = a.save_checkpoint(str(tmp_path / "fs.sfck"))
    b = make()
    b.restart(path)
    a.run(100)
    b.run(100)
    assert np.array_equal(a.fluid_density(), b.fluid_density())
