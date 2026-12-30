"""SoftFlow 3.0: 3D fluid options from Python and the 3D data files.

MRT (orthogonal moments, d'Humieres et al. 2002), gravity on the fluid
(rho g), the density (pressure) inlet, and data_output(). The C++ side is
checked in tests/v30/test_fluid_options.cpp.
"""
import csv
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation  # noqa: E402


@pytest.mark.parametrize("tau", [0.6, 1.5])
def test_mrt_puts_walls_half_way_for_every_tau(tau):
    s = SoftFlowSimulation().domain(3, 23, 3, dim=3)          # 21 fluid rows between the walls
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=tau, collision="mrt")
    F = 1e-6
    s.body_force(F, 0, 0)
    s.run(int(60 * 21 * 21 / ((tau - 0.5) / 3.0) / 21))
    u = s.fluid_velocity()[0, 0, 1:-1, 0]
    nu, H = (tau - 0.5) / 3.0, 21.0
    y = np.arange(21) + 0.5
    ex = F / (2 * nu) * y * (H - y)
    assert np.abs(u - ex).max() / ex.max() < 1e-5


def test_fluid_gravity_settles_to_the_hydrostatic_profile():
    s = SoftFlowSimulation().domain(4, 4, 32, dim=3)
    s.boundary(x="periodic", y="periodic", z="wall").fluid(tau=1.0)
    g = -1e-4
    s.gravity(0, 0, apply_to="fluid", gz=g)
    s.run(200)
    rho = s.fluid_density()[1:-1, 2, 2]
    slope = np.polyfit(np.arange(30), np.log(rho), 1)[0]
    assert slope == pytest.approx(3 * g, rel=1e-6)
    assert np.abs(s.fluid_velocity()).max() < 1e-10
    assert s.fluid_density()[1:-1].mean() == pytest.approx(1.0, rel=1e-12)


def test_neutral_sphere_floats_and_a_heavy_one_sinks_alike_with_fluid_gravity():
    def fall(apply_to, rho_p):
        s = SoftFlowSimulation().domain(20, 20, 32, dim=3)
        s.boundary(x="periodic", y="periodic", z="wall").fluid(tau=1.0)
        s.particle_type("b", is_rigid=True, density=rho_p)
        s.particle("b", center=(10, 10, 20), radius=3.5)
        s.gravity(0, 0, apply_to=apply_to, gz=-2e-5)
        s.run(600)
        return s.particle_velocities()[0][2]
    assert abs(fall("all", 1.0)) < 1e-12
    heavy_all, heavy_p = fall("all", 1.5), fall("particles", 1.5)
    assert heavy_all < 0 and heavy_all == pytest.approx(heavy_p, rel=2e-3)


def test_density_inlet_drives_poiseuille_flow():
    s = SoftFlowSimulation().domain(61, 23, 3, dim=3)
    s.boundary(x="inlet_outlet", y="wall", z="periodic")
    s.fluid(tau=0.8, collision="mrt", inlet_density=1.002, outlet_density=1.0)
    s.run(20000)
    u = s.fluid_velocity()[0, 1, 11, 30]          # the channel centre: user rows 1 to 21 are fluid
    nu, H, G = 0.1, 21.0, 0.002 / 3.0 / 60.0
    assert u == pytest.approx(G * H * H / (8 * 1.001 * nu), rel=5e-3)
    assert s.fluid_density()[1, 11, 0] == pytest.approx(1.002, rel=1e-12)


def test_fluid_option_errors():
    s = SoftFlowSimulation().domain(8, 8, 8, dim=3)
    with pytest.raises(ValueError, match="mrt_lambda"):
        s.fluid(tau=0.8, collision="mrt", mrt_lambda=0.0)
    with pytest.raises(ValueError, match="mrt_lambda"):
        s.fluid(tau=0.8, mrt_lambda=0.25)
    with pytest.raises(ValueError, match="not both"):
        s.fluid(tau=0.8, inlet_velocity=0.01, inlet_density=1.01)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.8, inlet_density=1.01)
    with pytest.raises(ValueError, match="inlet_outlet"):
        s.initialize()


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_data_output_writes_the_3d_files(tmp_path):
    s = SoftFlowSimulation().domain(32, 20, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9).body_force(5e-6, 0, 0)
    s.particle_type("drug", is_rigid=True)
    s.particle_type("cell", model="neo_hookean", G_s=0.02)
    s.particle("drug", center=(8, 10, 10), radius=3, fixed=True)
    s.particle("cell", center=(22, 10, 10), radius=4)
    s.scalar_transport(diffusivity=0.05)
    s.scalar_source("drug", release_rate=1e-3)
    s.data_output(interval=10, node_positions=True, velocity_field=True, directory=str(tmp_path))
    s.run(30)
    traj = read(tmp_path / "trajectory.csv")
    assert len(traj) == 6 and traj[0]["kind"] == "sphere" and traj[1]["kind"] == "capsule"
    assert {"x", "y", "z", "vz", "D_xz", "volume", "scalar_released"} <= set(traj[0])
    assert float(traj[-2]["scalar_released"]) == pytest.approx(1e-3 * 4 * np.pi * 9 * 30, rel=1e-9)
    ts = read(tmp_path / "timeseries.csv")
    assert [int(r["step"]) for r in ts] == [10, 20, 30]
    ct = read(tmp_path / "concentration_timeseries.csv")
    assert float(ct[-1]["total_0"]) == pytest.approx(1e-3 * 4 * np.pi * 9 * 30, rel=1e-9)
    pos = read(tmp_path / "positions_final.csv")
    assert len(pos) == 2 and pos[1]["type"] == "cell"
    nodes = read(tmp_path / "node_positions.csv")
    assert len(nodes) == 3 * len(s.capsule_vertices(0))
    field = np.loadtxt(tmp_path / "field_00000030.csv", delimiter=",", skiprows=1)
    assert field.shape == (32 * 20 * 20, 8)
    s.run(10)                                     # a second run appends
    assert len(read(tmp_path / "timeseries.csv")) == 4
