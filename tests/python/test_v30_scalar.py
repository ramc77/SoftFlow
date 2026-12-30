"""SoftFlow 3.0: scalar transport in 3D from Python (D3Q7).

The solver itself is checked in tests/v30/test_scalar3d.cpp (diffusion,
advection, walls, inlet front, particle sources). These tests check the
Python commands: the same scalar_transport() and scalar_source() calls as in
2D, the concentration on the user's grid, mass bookkeeping, and that 2D runs
are untouched.
"""
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation, Simulation  # noqa: E402


def channel(nx=24, ny=16, nz=16):
    s = SoftFlowSimulation().domain(nx, ny, nz, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8).body_force(1e-5, 0, 0)
    return s


def test_uniform_concentration_stays_uniform_and_walls_are_zero():
    s = channel()
    s.scalar_transport(diffusivity=0.05, initial_concentration=0.4)
    s.run(50)
    C = s.get_concentration()
    assert C.shape == (16, 16, 24)
    inner = C[1:-1, 1:-1, :]
    assert np.allclose(inner, 0.4, rtol=0, atol=1e-7)   # the fluid start-up leaves u_y ~ 1e-9
    assert C[0].max() == 0.0 and C[:, 0].max() == 0.0


def test_species_take_their_own_values():
    s = channel()
    s.scalar_transport(diffusivity=[0.05, 0.1], n_species=2, initial_concentration=[0.0, 1.0])
    s.run(5)
    assert s.get_concentration(0).max() == 0.0
    assert np.allclose(s.get_concentration(1)[1:-1, 1:-1], 1.0, atol=1e-12)
    with pytest.raises(IndexError):
        s.get_concentration(2)
    with pytest.raises(ValueError, match="one per species"):
        channel().scalar_transport(diffusivity=[0.05], n_species=2).initialize()


def test_inlet_feeds_the_channel():
    s = SoftFlowSimulation().domain(60, 8, 8, dim=3)
    s.boundary(x="inlet_outlet", y="periodic", z="periodic")
    s.fluid(tau=0.8, inlet_velocity=0.05, outlet_density=1.0)
    s.scalar_transport(diffusivity=0.1, inlet_concentration=1.0)
    s.run(600)
    c = s.get_concentration()[4, 4, :]
    # the exact front is checked in C++ with the fluid started at the inlet
    # speed; here the fluid starts at rest and its start-up pressure waves
    # (div u != 0 while they last) bunch the scalar by a few percent
    assert c[:10].mean() > 0.95 and c[-5:].max() < 0.1
    assert c.max() < 1.1 and c.min() >= 0.0


def test_sources_on_spheres_and_capsules_conserve_mass():
    s = channel(40, 24, 24)
    s.particle_type("drug", is_rigid=True)
    s.particle_type("cell", model="neo_hookean", G_s=0.01)
    s.particle("drug", center=(10, 12, 12), radius=4, fixed=True)
    s.particle("cell", center=(28, 12, 12), radius=5)
    s.scalar_transport(diffusivity=0.05, initial_concentration=0.2)
    s.scalar_source("drug", k_leach=0.02, C_eq=1.0, M_p_initial=50.0)
    s.scalar_source("cell", absorption_rate=1e-3, k_adsorb=0.01, k_desorb=0.005)
    start = 0.2 * 40 * 22 * 22 + 50.0
    s.run(150)
    ex = s.get_scalar_exchange()
    fluid = s.get_concentration().sum()
    assert ex["released"][0] > 0 and ex["reservoir"][0] < 50.0
    assert ex["absorbed"][1] > 0 and ex["adsorbed"][1] > 0 and ex["reservoir"][1] == -1.0
    total = fluid + ex["reservoir"][0] + ex["adsorbed"][1] + (ex["absorbed"][1] - ex["adsorbed"][1])
    # the cell's absorbed amount includes what it adsorbed; absorbed - adsorbed is consumed
    assert total == pytest.approx(start, rel=1e-11)
    assert s.get_concentration().min() >= 0.0


def test_scalar_source_between_runs_takes_effect():
    s = channel()
    s.particle_type("drug", is_rigid=True)
    s.particle("drug", center=(12, 8, 8), radius=3, fixed=True)
    s.scalar_transport(diffusivity=0.05)
    s.run(10)
    assert s.get_concentration().sum() == 0.0
    s.scalar_source("drug", release_rate=1e-3)
    s.run(10)
    area = 4 * np.pi * 9
    assert s.get_concentration().sum() == pytest.approx(1e-3 * area * 10, rel=1e-9)


def test_periodic_y_must_match_the_fluid_in_3d():
    s = channel().scalar_transport(periodic_y=True)
    with pytest.raises(ValueError, match="periodic"):
        s.initialize()


def test_facade_runs_scalar_in_3d():
    sim = Simulation(nx=16, ny=12, nz=12, dimension=3)
    sim.enable_scalar_transport(diffusivity=0.05, initial_concentration=0.5)
    sim.run(5)
    assert sim.get_concentration().shape == (12, 12, 16)


def test_exchange_is_3d_only():
    s = SoftFlowSimulation().domain(16, 12).fluid(tau=0.8)
    with pytest.raises(RuntimeError, match="3D"):
        s.get_scalar_exchange()
