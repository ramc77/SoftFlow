"""v3.0: one front end for 2D and 3D, as in LAMMPS.

domain(..., dim=3) (or Simulation(..., nz=..., dim=3)) switches the same
commands to their 3D form; commands with no 3D version yet raise
NotAvailableIn3D. 2D scripts run as before.
"""
import base64
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
if not hasattr(sc, "LBFluid_D3Q19"):
    pytest.skip("softflow_core built before v3.0 stage 1", allow_module_level=True)

import pysoftflow as sf  # noqa: E402
from pysoftflow import SoftFlowSimulation, Simulation, NotAvailableIn3D  # noqa: E402
from pysoftflow._lbfluid import LBFluid  # noqa: E402


def _slit3d(lattice="D3Q19", collision="trt", N=16):
    # As in 2D, y walls are the node rows 0 and N + 1: N fluid rows between.
    s = SoftFlowSimulation().domain(3, N + 2, 3, dim=3, lattice=lattice)
    s.boundary(x="periodic", y="wall", z="periodic")
    s.fluid(tau=0.8, collision=collision)
    s.body_force(1e-6)
    s.run(12000)
    return s


@pytest.mark.parametrize("lattice,collision", [("D3Q19", "trt"), ("D3Q19", "bgk"),
                                               ("D3Q19", "regularized"), ("D3Q27", "trt")])
def test_slit_poiseuille_3d(lattice, collision):
    N = 16
    s = _slit3d(lattice, collision, N)
    u = s.fluid_velocity()[0, 1, 1:-1, 1]
    y = np.arange(N) + 0.5 - N / 2
    mu = (0.8 - 0.5) / 3
    exact = 1e-6 / (2 * mu) * ((N / 2) ** 2 - y ** 2)
    err = np.linalg.norm(u - exact) / np.linalg.norm(exact)
    assert err < (1e-6 if collision == "trt" else 5e-3), err   # TRT: parabola exact


def test_same_script_runs_in_2d_and_3d():
    """One function, the dimension as its only switch: a body-force channel."""
    def channel(dim):
        s = SoftFlowSimulation()
        if dim == 2:
            s.domain(20, 16)
        else:
            s.domain(20, 16, 4, dim=3)
            s.boundary(x="periodic", y="wall", z="periodic")
        if dim == 2:
            s.boundary(x="periodic", y="wall")
        s.fluid(tau=0.8)
        s.body_force(1e-6)
        s.run(6000)
        return s
    a, b = channel(2), channel(3)
    assert a.dimension == 2 and b.dimension == 3 and b.nz == 4 and a.nz == 1
    ua = a.fluid_velocity()                    # (2, ny, nx)
    ub = b.fluid_velocity()                    # (3, nz, ny, nx)
    assert ua.shape == (2, 16, 20) and ub.shape == (3, 4, 16, 20)
    # Same channel: walls are the node rows 0 and 15 in both, and the v2.x
    # 2D engine and the 3D fluid give the same profile.
    pa, pb = ua[0][:, 10], ub[0][2, :, 10]
    assert pa[0] == pb[0] == 0.0 and pa[-1] == pb[-1] == 0.0
    assert np.max(np.abs(pa - pb)) / pa.max() < 1e-6


def test_d2q9_on_the_shared_code_equals_a_d3q19_slab():
    def run(lattice, nz):
        f = LBFluid(30, 12, nz, tau=0.8, lattice=lattice, collision="trt")
        f.boundary(x="inlet_outlet", y="wall", z="periodic").inlet((0.01, 0, 0))
        m = np.zeros((nz, 12, 30), bool)
        m[:, 4:8, 10:13] = True
        f.solid(m)
        f.run(800)
        return f.velocity()
    a, b = run("D2Q9", 1), run("D3Q19", 1)
    assert np.max(np.abs(a[:2] - b[:2])) / np.abs(a[0]).max() < 1e-11
    assert np.all(b[2] == 0.0)


def test_shared_commands_in_3d_duct_with_obstacles(tmp_path):
    nx, ny, nz = 30, 10, 10
    s = SoftFlowSimulation().domain(nx, ny, nz, dim=3)
    s.boundary(x="inlet_outlet", y="wall", z="wall")
    s.fluid(tau=0.8, inlet_velocity=0.005, collision="trt")
    s.inlet_profile(np.full((nz, ny), 0.005))
    s.obstacle("sphere", center=(12, 5, 5), radius=2)
    s.obstacle("circle", center=(22, 5), radius=1.5)          # 2D shape, extruded in z
    s.output("vtk", directory=str(tmp_path / "out"), interval=1000)
    s.thermo(1000)
    s.run(3000)
    fluxes = [s.mass_flux(i) for i in range(1, nx - 1)]
    assert np.ptp(fluxes) / np.mean(fluxes) < 1e-6
    files = sorted(os.listdir(tmp_path / "out"))
    assert files == [f"fluid_{k:08d}.vti" for k in (0, 1000, 2000, 3000)]
    u = s.fluid_velocity()
    assert np.all(u[:, 5, 5, 12] == 0.0) and np.all(u[:, :, 5, 22] == 0.0)
    assert s.current_step == 3000


def test_rheology_is_one_command_for_2d_and_3d():
    s3 = SoftFlowSimulation().domain(3, 16, 3, dim=3)
    s3.boundary(x="periodic", y="wall", z="periodic")
    s3.fluid(tau=1.0, collision="trt").body_force(1e-4)
    s3.rheology("power_law", K=0.05, n=0.7, tau_max=5.0)
    s3.run(20000)
    tau = s3._fluid3d.relaxation_time()[1, 1:-1, 1]    # fluid rows
    assert tau[0] < tau[7]          # thinner at the wall than at the centre
    assert np.all(tau >= 0.505) and np.all(tau <= 5.0)
    s2 = SoftFlowSimulation().domain(10, 16).boundary(x="periodic", y="wall")
    s2.fluid(tau=1.0).rheology("carreau", nu_0=0.2, lam=2.0, n=0.6)
    s2.initialize()
    fp = s2._params.fluid
    assert fp.non_newtonian_model == sc.NonNewtonianModel.CARREAU and fp.nn_lambda == 2.0
    with pytest.raises(ValueError):
        s2.rheology("bingham")


def test_moving_wall_couette_in_3d():
    ny = 12                                    # wall rows 0 and 11, 10 fluid rows
    s = SoftFlowSimulation().domain(3, ny, 3, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=0.8)
    s.moving_wall(top_velocity=0.01, bottom_velocity=0.0)
    s.run(8000)
    u = s.fluid_velocity()[0, 1, 1:-1, 1]
    exact = 0.01 * (np.arange(ny - 2) + 0.5) / (ny - 2)
    assert np.max(np.abs(u - exact)) < 1e-6
    t = SoftFlowSimulation().domain(10, 10).wall_velocity("y+", (0.02, 0.0))
    assert t._moving_wall_config == {"top_velocity": 0.02, "bottom_velocity": 0.0}


def test_simulation_facade_takes_dim3():
    sim = Simulation(nx=20, ny=12, nz=10, dim=3)
    sim.set_fluid(tau=0.8, inlet_velocity=0.01, collision="trt").add_wall("all")
    sim.add_circle_obstacle(8, 6, 2)
    sim.run(300, progress=False)
    ux, uy, uz = sim.fluid_velocity()
    assert ux.shape == (10, 12, 20) and sim.nz == 10 and sim.current_step == 300
    assert np.all(ux[:, 6, 8] == 0.0)
    two = Simulation(nx=20, ny=12)
    assert two.dim == 2 and two.nz == 1


def test_write_vtk_round_trip(tmp_path):
    s = SoftFlowSimulation().domain(4, 3, 3, dim=3).boundary(x="periodic", y="wall", z="periodic")
    s.fluid(tau=0.8).body_force(1e-5).run(10)
    path = s.write_vtk(str(tmp_path / "f.vti"))
    root = ET.parse(path).getroot()
    assert root.get("type") == "ImageData"
    arrays = {a.get("Name"): a for a in root.iter("DataArray")}
    raw = base64.b64decode(arrays["velocity"].text)
    n = struct.unpack("<Q", raw[:8])[0]
    v = np.frombuffer(raw[8:8 + n], "<f8").reshape(3, 3, 4, 3)
    assert np.allclose(np.moveaxis(v, -1, 0), s.fluid_velocity())


@pytest.mark.parametrize("call", [
    lambda s: s.particle_type("cap", model="skalak"),   # capsules: stage 3
    lambda s: s.quasi2d(gap=4.0),
    lambda s: s.lubrication(),
    lambda s: s.scalar_transport(),
    lambda s: s.gravity(0.0, -1e-6),
    lambda s: s.data_output(),
])
def test_2d_only_commands_say_so_in_3d(call):
    s = SoftFlowSimulation().domain(8, 8, 8, dim=3)
    with pytest.raises(NotAvailableIn3D, match="not in 3D yet"):
        call(s)
    assert issubclass(NotAvailableIn3D, NotImplementedError)


def test_2d_settings_made_before_dim3_are_refused():
    s = SoftFlowSimulation()
    s.gravity(0.0, -1e-6)                      # before domain(): accepted as 2D
    s.domain(8, 8, 8, dim=3).fluid(tau=0.8)
    with pytest.raises(NotAvailableIn3D, match="gravity"):
        s.initialize()


def test_3d_argument_errors():
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(8, 8, 8, dim=3, lattice="D3Q15")
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(8, 8, lattice="D3Q19")
    s = SoftFlowSimulation().domain(8, 8, 8, dim=3)
    with pytest.raises(ValueError):
        s.boundary(x="periodic", y="open")
    with pytest.raises(NotAvailableIn3D):
        s.fluid(tau=0.8, collision="mrt")
    with pytest.raises(ValueError):
        s.output("csv")
    with pytest.raises(ValueError):
        s.solid_mask(np.zeros((8, 8, 7), bool))
    two = SoftFlowSimulation().domain(8, 8)
    with pytest.raises(ValueError):
        two.boundary(x="periodic", y="wall", z="wall")
    with pytest.raises(ValueError):
        two.body_force(1e-6, 0.0, 1e-6)
    with pytest.raises(ValueError, match="mrt"):
        two.fluid(tau=0.8, collision="trt")
    with pytest.raises(ValueError):
        two.obstacle("sphere", center=(4, 4, 4), radius=2)
    with pytest.raises(RuntimeError, match="not in this build"):
        SoftFlowSimulation().backend("gpu")
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(8, 8, 8, dim=3, dimension=2)


def test_serial_and_openmp_same_bits():
    n = sc.max_threads()

    def run(backend, threads=None):
        s = SoftFlowSimulation().domain(10, 8, 6, dim=3).backend(backend, threads=threads)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=0.7).body_force(1e-5)
        s.run(100)
        return s.fluid_velocity()
    try:
        assert np.array_equal(run("serial"), run("openmp", 4))
    finally:
        sc.set_num_threads(n)


# ── stage 2: rigid spheres on the same commands ─────────────────────────────

def test_fixed_sphere_drag_balances_the_body_force():
    L = 20
    s = SoftFlowSimulation().domain(L, L, L, dim=3)
    s.boundary(x="periodic", y="periodic", z="periodic").fluid(tau=1.0, collision="trt")
    s.body_force(1e-6)
    s.particle_type("bead", is_rigid=True, density=2.0)
    s.particle("bead", center=(9.5, 9.5, 9.5), radius=3.0, fixed=True)
    s.run(6000)
    F = s.particle_forces()[0]
    assert F[0] == pytest.approx(1e-6 * L ** 3, rel=1e-3)   # drag carries all the driving force
    assert abs(F[1]) < 1e-9 and abs(F[2]) < 1e-9
    assert np.allclose(s.particle_positions(), [[9.5, 9.5, 9.5]])


def test_free_sphere_settles_and_writes_vtp(tmp_path):
    s = SoftFlowSimulation().domain(16, 24, 16, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=0.9, collision="trt")
    s.particle_type("bead", is_rigid=True, density=3.0)
    s.particle("bead", center=(7.5, 14.0, 7.5), radius=3.0)
    s.gravity(0.0, -2e-5, apply_to="particles")
    s.output("vtk", directory=str(tmp_path), interval=500)
    s.run(1000)
    v = s.particle_velocities()[0]
    assert v[1] < 0 and abs(v[0]) < 1e-3 * abs(v[1]) and abs(v[2]) < 1e-3 * abs(v[1])
    assert s.particle_positions()[0, 1] < 14.0
    root = ET.parse(str(tmp_path / "spheres_00001000.vtp")).getroot()
    assert root.get("type") == "PolyData"


def test_simulation_facade_spheres():
    sim = Simulation(nx=16, ny=16, nz=16, dim=3)
    sim.set_fluid(tau=1.0).set_periodic_x(1e-6)
    sim.add_sphere((7.5, 7.5, 7.5), 3.0, fixed=True)
    sim.run(200, progress=False)
    assert sim.particle_forces().shape == (1, 3) and sim.particle_positions().shape == (1, 3)
    with pytest.raises(ValueError):
        Simulation(nx=16, ny=16).add_sphere((1, 2, 3), 2.0)


def test_capsules_in_3d_name_stage_3():
    s = SoftFlowSimulation().domain(16, 16, 16, dim=3)
    with pytest.raises(NotAvailableIn3D, match="stage 3"):
        s.particle_type("cap", model="skalak", G_s=0.01)
    with pytest.raises(NotAvailableIn3D):
        s.gravity(0, -1e-6)                       # gravity on the fluid: not yet in 3D
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(16, 16).particle_type("c").particle("c", (5, 5), fixed=True)
