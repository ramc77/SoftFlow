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
from pysoftflow import SoftFlowSimulation, Simulation, NotAvailableIn3D, build_info  # noqa: E402

# exactly zero in the strict build; -ffast-math (the default local build) may leave round-off
ZERO = 1e-15 if build_info().get("fast_math") else 0.0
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
        s.fluid(tau=0.8, collision="bgk")   # the 2D engine's operator (3D defaults to TRT)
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


def test_3d_defaults_to_trt_and_2d_to_bgk():
    s3 = SoftFlowSimulation().domain(12, 10, 8, dim=3).fluid(tau=0.9)
    s2 = SoftFlowSimulation().domain(12, 10).fluid(tau=0.9)
    assert s3._fluid_config["collision"] == "trt"
    assert s2._fluid_config["collision"] == "bgk"
    import softflow_core as sc
    assert LBFluid(8, 8, 8)._p.collision == sc.LBCollision.TRT
    assert LBFluid(8, 8, 1, lattice="D2Q9")._p.collision == sc.LBCollision.BGK
    assert SoftFlowSimulation().domain(12, 10, 8, dim=3).fluid(tau=0.9, collision="bgk")._fluid_config["collision"] == "bgk"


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
    assert np.all(np.abs(b[2]) <= ZERO)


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


def test_tilted_gravity_in_3d_tilts_the_gravity_vector():
    s = SoftFlowSimulation().domain(8, 8, 8, dim=3)
    s.tilted_gravity(1e-5, 30.0, direction="+x", target="all")
    assert np.allclose(s._gravity3, (0.5e-5, 0.0, -1e-5 * np.cos(np.radians(30.0))))
    assert s._gravity3_fluid == s._gravity3


@pytest.mark.parametrize("call", [
    lambda s: s.quasi2d(gap=4.0),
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
    with pytest.raises(ValueError):
        s.fluid(tau=0.8, collision="lbgk")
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


# ── stage 3: deformable capsules on the same commands ──────────────────────

def test_capsule_options_not_in_3d_name_the_stage():
    s = SoftFlowSimulation().domain(16, 16, 16, dim=3)
    s.particle_type("hk", model="hookean", k_stretch=0.01)   # Hookean springs are 3D too since stage 4
    with pytest.raises(ValueError, match="G_s is not used"):
        s.particle_type("hk2", model="hookean", G_s=0.01)
    s.particle_type("net", model="wlc", G_s=0.01)   # the WLC-POW network is 3D too since stage 4
    with pytest.raises(ValueError, match="apply_to"):
        s.gravity(0, -1e-6, apply_to="walls")     # gravity on the fluid is 3D too since stage 5
    s.particle_type("cap", model="neo_hookean", G_s=0.01)
    with pytest.raises(ValueError, match="fluid velocity"):
        s.particle("cap", center=(8, 8, 8), radius=4, velocity=(1e-3, 0, 0))
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(16, 16).particle_type("c").particle("c", (5, 5), fixed=True)
    with pytest.raises(ValueError):
        SoftFlowSimulation().domain(16, 16).particle_type("c", mesh="x.obj")


def test_icosphere_level_from_radius_and_num_nodes():
    from pysoftflow._dim3 import icosphere_level
    assert [icosphere_level(r) for r in (0.9, 2, 4, 6, 9, 12, 20)] == [0, 2, 3, 3, 4, 4, 5]
    assert icosphere_level(6, num_nodes=600) == 3 and icosphere_level(6, num_nodes=2000) == 4


def capsule_in_shear(**type_kw):
    s = SoftFlowSimulation().domain(24, 26, 24, dim=3)       # y walls: rows 0 and 25, gap 24
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.moving_wall(top_velocity=0.012, bottom_velocity=-0.012)   # shear rate 1e-3
    s.particle_type("cap", **type_kw)
    s.particle("cap", center=(12, 12.5, 12), radius=4)
    return s


def test_capsule_deforms_in_shear_and_keeps_its_volume(tmp_path):
    # Ca = mu gamma R / G_s = (1/6) 1e-3 4 / 0.0133 = 0.05
    s = capsule_in_shear(model="neo_hookean", G_s=1.0 / 75.0)
    s.output("vtk", directory=str(tmp_path), interval=600)
    s.run(1200)
    D, angle = s.capsule_deformation("xy")[0]
    assert 0.08 < D < 0.16                          # 25 Ca / 12 = 0.10, larger at radius 4
    assert 0.18 * np.pi < angle < 0.25 * np.pi      # leans into the flow
    assert abs(s.capsule_volumes()[0] - 1.0) < 2e-3
    assert np.allclose(s.particle_positions()[0], [12, 12.5, 12], atol=0.05)
    v = s.particle_velocities()[0]
    assert np.all(np.abs(v) < 1e-4)                 # at the centre of the shear: at rest
    assert np.allclose(s.particle_forces(), 0.0)
    w = s.particle_angular_velocities()[0]
    assert w[2] < 0                                 # tank-treads with the vorticity, -gamma/2
    x = s.capsule_vertices(0)
    assert x.shape == (642, 3) and s.capsule_faces(0).shape == (1280, 3)
    root = ET.parse(str(tmp_path / "capsules_00001200.vtp")).getroot()
    assert root.get("type") == "PolyData"
    piece = next(root.iter("Piece"))
    assert piece.get("NumberOfPoints") == "642" and piece.get("NumberOfPolys") == "1280"
    assert "Capsules: 1" in s.info()


def test_skalak_area_penalty_and_mixing_with_spheres():
    s = capsule_in_shear(model="skalak", G_s=1.0 / 75.0, C_skalak=10.0, k_perimeter=0.1, k_area=0.1)
    s.particle_type("bead", is_rigid=True, density=1.0)
    s.particle("bead", center=(5, 12.5, 5), radius=2.5)
    s.run(600)
    assert s.particle_positions().shape == (2, 3)             # capsule then sphere, as placed
    assert s.capsule_deformation().shape == (1, 2)
    assert 0.0 < s.capsule_deformation()[0, 0] < 0.16
    assert abs(s.capsule_volumes()[0] - 1.0) < 2e-3


def test_ellipsoid_and_obj_mesh_capsules(tmp_path):
    s = SoftFlowSimulation().domain(24, 24, 24, dim=3)
    s.boundary(x="periodic", y="periodic", z="periodic").fluid(tau=1.0)
    s.particle_type("egg", model="neo_hookean", G_s=0.01, shape="ellipsoid", aspect_ratio=1.5)
    s.particle("egg", center=(11.5, 11.5, 11.5), radius=4)
    s.initialize()
    D, angle = s.capsule_deformation("xy")[0]
    assert D == pytest.approx(0.5 / 2.5, rel=2e-3) and abs(angle) < 1e-9   # 1.5:1:1 -> D = 0.2
    # OBJ: a cube's 12 triangles, rest shape scaled to radius 4
    obj = tmp_path / "cube.obj"
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    obj.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a} {b} {c} {d}\n" for a, b, c, d in f))
    t = SoftFlowSimulation().domain(24, 24, 24, dim=3)
    t.boundary(x="periodic", y="periodic", z="periodic").fluid(tau=1.0)
    t.particle_type("box", model="neo_hookean", G_s=0.01, mesh=str(obj))
    t.particle("box", center=(11.5, 11.5, 11.5), radius=4)
    t.run(5)
    x = t.capsule_vertices(0)
    assert x.shape == (8, 3)
    assert np.allclose(np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1)), 4.0, atol=1e-3)


def test_simulation_facade_capsules():
    sim = Simulation(nx=20, ny=20, nz=20, dim=3)
    sim.set_fluid(tau=1.0).set_periodic_x(1e-6)
    sim.add_capsule((9.5, 9.5, 9.5), 3.0, G_s=0.02)
    sim.add_capsule((9.5, 9.5, 2.0), 2.0, G_s=0.02)       # same type, reused
    sim.run(100, progress=False)
    assert sim.capsule_deformation().shape == (2, 2) and sim.capsule_volumes().shape == (2,)
    with pytest.raises(ValueError):
        Simulation(nx=16, ny=16).add_capsule((1, 2, 3), 2.0)


# ── stage 4: red cells, contact, viscosity contrast, heavy capsules ────────

def test_red_cell_type_with_viscosity_contrast():
    s = SoftFlowSimulation().domain(32, 26, 24, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.moving_wall(top_velocity=0.006, bottom_velocity=-0.006)
    s.particle_type("rbc", model="skalak", shape="rbc", G_s=0.005, C_skalak=100.0, k_bend=0.002,
                    k_area=0.05, viscosity_ratio=5.0)
    s.viscosity_contrast(update_interval=1)
    s.particle("rbc", center=(16, 12.5, 12), radius=6)
    s.run(300)
    x = s.capsule_vertices(0)
    assert x.shape == (642, 3)                              # radius 6: edges of about 1 lattice unit
    assert 2.4 < np.ptp(x[:, 2]) < 2.9 * 6 / 3.91          # thickness of a red cell, 2.56 um at 3.91 um
    assert abs(s.capsule_volumes()[0] - 1.0) < 2e-3
    fl = s._fluid3d.fl.core
    vf = np.asarray(fl.viscosityField())
    assert vf.shape == (24, 24, 32)                         # y walls are left out of the lattice
    inside = int((vf == 5.0).sum())
    vol = s._fluid3d.spheres.capsule(0).volume()
    assert abs(inside / vol - 1.0) < 0.15                   # a sharp node count of a cell 1.2 nodes thick


def test_yeoh_is_a_3d_option_and_rbc_shape_works_in_both():
    with pytest.raises(ValueError, match="3D capsule option"):
        SoftFlowSimulation().domain(16, 16).particle_type("c", model="yeoh")
    SoftFlowSimulation().domain(16, 16).particle_type("c", model="skalak", shape="rbc")   # the 2D red cell
    s = SoftFlowSimulation().domain(16, 16, 16, dim=3)
    s.particle_type("c", model="yeoh", G_s=0.01)
    assert s._particle_types["c"]["C"] == pytest.approx(1 / 30)


def test_heavy_capsule_settles_and_rests_on_the_wall_with_contact():
    s = SoftFlowSimulation().domain(20, 24, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("drop", model="neo_hookean", G_s=0.02, density=2.0)
    s.particle("drop", center=(9.5, 8.0, 9.5), radius=4)
    s.gravity(0.0, -2e-5, apply_to="particles")
    s.interaction("particle-wall", epsilon=1e-3, r_cut=1.5)
    s.run(400)
    assert s.particle_velocities()[0, 1] < 0.0             # sinks
    s.run(6000)
    x = s.capsule_vertices(0)
    assert x[:, 1].min() > 0.5 + 0.2                        # wall surface at y = 0.5; kept off it
    assert abs(s.particle_velocities()[0, 1]) < 2e-4        # at rest on the wall


def test_3d_contact_options():
    # stage 4: dashpot, kinetic friction, lubrication and adhesion run in 3D
    s = SoftFlowSimulation().domain(16, 16, 16, dim=3).fluid(tau=1.0)
    s.interaction("particle-particle", style="dem", damping_normal=0.1, friction_coeff=0.3)
    s.lubrication().adhesion(wall_adhesion=True)
    s.initialize()
    # static friction, type rules, obstacle bonds and several bonds per site too
    s = SoftFlowSimulation().domain(16, 16, 16, dim=3).fluid(tau=1.0)
    s.interaction("particle-particle", style="dem", friction_coeff=0.3, friction_model="cundall_strack",
                  static_friction_coeff=0.5)
    s.adhesion(obstacle_adhesion=True, max_bonds_per_receptor=2, wall_k_off_catch=0.1, bond_model="catch_slip")
    s.initialize()
    s = SoftFlowSimulation().domain(16, 16, 16, dim=3).fluid(tau=1.0)
    s.interaction("particle-particle", style="dem", friction_model="spring")
    with pytest.raises(ValueError, match="friction_model"):
        s.initialize()
    with pytest.raises(ValueError, match="calibrated"):
        SoftFlowSimulation().domain(16, 16, 16, dim=3).particle_type("c", model="wlc", wlc_kBT_p=0.1)


def test_wlc_spring_network_capsule_in_3d():
    # model="wlc" is the WLC-POW network in 3D; at small strain it deforms like a
    # neo-Hookean capsule of the same G_s (the network's K = 2 G_s matches the
    # neo-Hookean small-strain area modulus)
    D = {}
    for model in ("wlc", "neo_hookean"):
        s = SoftFlowSimulation().domain(24, 24, 24, dim=3)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
        s.moving_wall(0.02, -0.02)
        s.particle_type("c", model=model, G_s=0.01)
        s.particle("c", center=(11.5, 11.5, 11.5), radius=4)
        s.run(1500)
        D[model] = s.capsule_deformation()[0, 0]
    assert 0.0 < D["wlc"]
    assert D["wlc"] == pytest.approx(D["neo_hookean"], rel=0.1)


def test_sphere_lubrication_against_a_wall_in_3d():
    # a fixed sphere driven toward a wall: the corrected drag near contact
    # stays close to Brenner's exact value, the lattice alone falls short
    def drag(lub):
        s = SoftFlowSimulation().domain(24, 24, 24, dim=3)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
        s.particle_type("ball", is_rigid=True)
        s.particle("ball", center=(11.5, 0.5 + 4.0 + 0.6, 11.5), radius=4, velocity=(0.0, -1e-4, 0.0), fixed=True)
        if lub:
            s.lubrication()
        s.run(3000)
        return s
    s1, s0 = drag(True), drag(False)
    import softflow_core as sc
    mu = 1.0 / 6.0
    sp1 = s1._fluid3d.spheres.sphere(0)
    sp0 = s0._fluid3d.spheres.sphere(0)
    h = sp1.center[1] + 0.5 - 4.0
    F1 = (sp1.force[1] + sp1.lubrication_force[1]) / (6 * np.pi * mu * 4.0 * 1e-4)
    F0 = sp0.force[1] / (6 * np.pi * mu * 4.0 * 1e-4)
    B = sc.brenner_factor(h / 4.0)
    assert sp0.lubrication_force[1] == 0.0
    assert sp1.lubrication_force[1] > 0.0
    assert abs(F1 / B - 1.0) < abs(F0 / B - 1.0)
    assert F1 / B == pytest.approx(1.0, abs=0.12)


def test_capsule_adheres_to_a_wall_in_3d():
    # a heavy capsule settles; with wall ligands it forms bonds that hold it
    # back in shear, without them it slides
    vx = {}
    for adh in (True, False):
        s = SoftFlowSimulation().domain(24, 20, 20, dim=3)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
        s.particle_type("cell", model="neo_hookean", G_s=0.02, density=2.0)
        s.particle("cell", center=(11.5, 5.6, 9.5), radius=4)
        s.gravity(0.0, -2e-5, apply_to="particles")
        s.interaction("particle-wall", epsilon=1e-3, r_cut=1.5)
        if adh:
            s.adhesion(wall_adhesion=True, wall_k_on=0.05, wall_k_off=1e-4, wall_k_bond=0.2, d_bond=2.0,
                       F_crit=0.05, receptor_spacing=0.7, wall_receptor_spacing=0.7, k_on=0.0)
        s.moving_wall(0.01, 0.0)
        s.run(2500)
        if adh:
            bonds = s.get_adhesion_bonds()
            assert len(bonds) > 20
            assert all(b["partner"] == -1 and b["capsule"] == 0 for b in bonds)
        vx[adh] = s.particle_velocities()[0, 0]
    assert vx[False] > 0.0
    assert vx[True] < 0.35 * vx[False]


def _settled_cell(gx, friction_model, steps=3000):
    s = SoftFlowSimulation().domain(24, 20, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("cell", model="neo_hookean", G_s=0.02, density=2.0)
    s.particle("cell", center=(11.5, 5.6, 9.5), radius=4)
    s.gravity(gx, -2e-5, apply_to="particles")
    s.interaction("particle-wall", style="dem", epsilon=1e-3, r_cut=1.5, friction_coeff=1.0,
                  friction_model=friction_model, tangential_stiffness=0.02)
    s.run(steps)
    return s


def test_static_friction_holds_a_cell_on_a_slope_in_3d():
    # a slope of 1 in 2 (friction coefficient 1): with Cundall-Strack friction
    # the membrane touching the wall sticks (the soft cell rolls down slowly,
    # as a deformable body may); with kinetic friction it slides along the wall
    slip, roll = {}, {}
    for fm in ("cundall_strack", "kinetic"):
        s = _settled_cell(1e-5, fm, 1500)
        x0 = s.capsule_vertices(0)
        s.run(100)
        x1 = s.capsule_vertices(0)
        near = (x0[:, 1] < 1.7) & (x1[:, 1] < 1.7)
        assert near.sum() >= 3
        slip[fm] = np.abs(x1[near, 0] - x0[near, 0]).mean() / 100
        roll[fm] = (x1[:, 0].mean() - x0[:, 0].mean()) / 100
    assert slip["kinetic"] > 1e-5
    assert slip["cundall_strack"] < 0.05 * slip["kinetic"]
    assert 0.0 < roll["cundall_strack"] < roll["kinetic"]


def test_adhesion_type_rules_and_obstacle_bonds_in_3d():
    def two_cells(pairs):
        s = SoftFlowSimulation().domain(30, 20, 20, dim=3)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
        s.particle_type("a", model="neo_hookean", G_s=0.02)
        s.particle_type("b", model="neo_hookean", G_s=0.02)
        s.particle("a", center=(9.5, 9.5, 9.5), radius=4)
        s.particle("b", center=(18.6, 9.5, 9.5), radius=4)
        s.adhesion(k_on=0.5, k_off=1e-4, d_bond=1.5, receptor_spacing=0.7, pairs=pairs)
        s.run(20)
        return s.get_adhesion_bonds()
    assert len(two_cells([("a", "b")])) > 5
    assert len(two_cells([("a", "a")])) == 0
    # a heavy cell settles onto a box obstacle coated with ligands
    s = SoftFlowSimulation().domain(24, 24, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.obstacle("box", p1=(0, 0, 0), p2=(23, 4, 19))
    s.particle_type("cell", model="neo_hookean", G_s=0.02, density=2.0)
    s.particle("cell", center=(11.5, 9.7, 9.5), radius=4)
    s.gravity(0.0, -2e-5, apply_to="particles")
    s.interaction("particle-wall", epsilon=1e-3, r_cut=1.5)
    s.adhesion(k_on=0.0, obstacle_adhesion=True, obstacle_ligand_spacing=0.7, obstacle_k_on=0.05,
               obstacle_k_off=1e-4, obstacle_k_bond=0.2, d_bond=2.0, receptor_spacing=0.7)
    s.run(2500)
    bonds = s.get_adhesion_bonds()
    assert len(bonds) > 10 and all(b["kind"] == "obstacle" for b in bonds)


def test_sphere_pushes_a_capsule_with_contact_and_lubrication_in_3d():
    s = SoftFlowSimulation().domain(40, 24, 24, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("ball", is_rigid=True)
    s.particle_type("cell", model="neo_hookean", G_s=0.05)
    s.particle("ball", center=(8.5, 11.5, 11.5), radius=4, velocity=(2e-3, 0.0, 0.0), fixed=True)
    s.particle("cell", center=(19.5, 11.5, 11.5), radius=4)
    s.interaction("particle-particle", epsilon=1e-3, r_cut=1.5)
    s.lubrication()
    gaps = []
    for _ in range(20):
        s.run(150)
        x = s.capsule_vertices(0)
        c = s._fluid3d.spheres.sphere(0).center
        off = np.array(s._fluid3d.pad[::-1], dtype=float)
        d = np.linalg.norm(x - (np.array(c) + off), axis=1) - 4.0
        gaps.append(d.min())
    sp = s._fluid3d.spheres.sphere(0)
    assert min(gaps) > 0.1                               # contact keeps the membrane off the sphere
    assert s.particle_velocities()[1, 0] > 5e-4          # the capsule is pushed along
    assert sp.capsule_force[0] < 0.0                     # and pushes back on the sphere


def test_hookean_and_membrane_viscosity_in_3d():
    # Hookean springs with k_stretch = G_s deform like neo-Hookean at small
    # strain; membrane viscosity slows the start-up and leaves the steady shape
    D = {}
    for key, kw in (("nh", dict(model="neo_hookean", G_s=0.01)), ("hk", dict(model="hookean", k_stretch=0.01)),
                    ("visc", dict(model="neo_hookean", G_s=0.01, eta_membrane=2.0))):
        s = SoftFlowSimulation().domain(24, 24, 24, dim=3)
        s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
        s.moving_wall(0.02, -0.02)
        s.particle_type("c", **kw)
        s.particle("c", center=(11.5, 11.5, 11.5), radius=4)
        s.run(150)
        early = s.capsule_deformation()[0, 0]
        s.run(2350)
        D[key] = (early, s.capsule_deformation()[0, 0])
    assert D["hk"][1] == pytest.approx(D["nh"][1], rel=0.1)
    assert D["visc"][0] < 0.8 * D["nh"][0]                     # slower to deform
    assert D["visc"][1] == pytest.approx(D["nh"][1], rel=0.15)  # about the same steady shape


def test_rigid_sphere_contact_in_3d():
    # a heavy sphere settles onto the wall and rests where the contact force
    # holds its buoyant weight
    import softflow_core as sc
    g = 1e-4
    p = sc.ContactParams3D()
    p.enabled = True
    W = 0.5 * 4.0 / 3.0 * np.pi * 4.0 ** 3 * g
    lo, hi = 0.26, 1.49   # the gap where contact holds the weight
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if sc.rigid_sphere_normal_force(4.0, 0.0, m, p) > W else (lo, m)
    s = SoftFlowSimulation().domain(20, 20, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("ball", is_rigid=True, density=1.5)
    s.particle("ball", center=(9.5, 0.5 + 4.0 + 1.0, 9.5), radius=4)
    s.gravity(0.0, -g, apply_to="particles")
    s.interaction("particle-wall", epsilon=1e-3, r_cut=1.5)
    hs = []
    for _ in range(12):
        s.run(500)
        sp = s._fluid3d.spheres.sphere(0)
        hs.append(sp.center[1] + 0.5 - 4.0)
    assert min(hs) > lo - 0.03                          # no overshoot into the wall
    assert hs[-1] == pytest.approx(lo, abs=0.04)        # rests where contact holds the weight
    assert sp.contact_force[1] == pytest.approx(W, rel=0.15)
    # two spheres driven at each other stop short of touching
    s = SoftFlowSimulation().domain(40, 20, 20, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("ball", is_rigid=True, density=1.5)
    s.particle("ball", center=(15.5, 9.5, 9.5), radius=4)
    s.particle("ball", center=(25.0, 9.5, 9.5), radius=4)
    s.interaction("particle-particle", epsilon=1e-3, r_cut=1.5)
    s.initialize()
    sus = s._fluid3d.spheres
    gaps = []
    for _ in range(30):
        for i, f in ((0, 5e-3), (1, -5e-3)):
            sus.sphere(i).external_force = [f, 0.0, 0.0]
        s.run(100)
        gaps.append(sus.sphere(1).center[0] - sus.sphere(0).center[0] - 8.0)
    assert min(gaps) > 0.0
    f0, f1 = sus.sphere(0).contact_force[0], sus.sphere(1).contact_force[0]
    assert f0 < 0.0 and f0 == pytest.approx(-f1, rel=1e-12)


def test_generate_in_a_region_in_3d():
    import warnings
    s = SoftFlowSimulation().domain(40, 32, 32, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s.particle_type("rbc", model="skalak", G_s=0.01, C_skalak=10.0, shape="rbc")
    s.particle_type("ball", is_rigid=True)
    s.region("box", x=(0, 40), y=(0, 32), z=(0, 32))
    s.generate("rbc", None, "box", radius=4, volume_fraction=0.08, seed=3, num_nodes=642)
    s.generate("ball", 5, "box", radius=3, seed=4)
    s.run(1)
    v = s.capsule_volumes()
    n_rbc = len(v)
    import softflow_core as sc
    vcell = sc.TriMesh.redCell(3, 4.0).volume()
    assert n_rbc == round(0.08 * 40 * 32 * 32 / vcell)
    # every pair apart by at least the enclosing radii plus the gap, walls clear
    caps = [s.capsule_vertices(i) for i in range(n_rbc)]
    cents = [x.mean(axis=0) for x in caps]
    for i in range(n_rbc):
        assert caps[i][:, 1].min() > 0.5 and caps[i][:, 1].max() < 32 - 1.5
        for j in range(i):
            d = cents[i] - cents[j]
            d[[0, 2]] -= np.array([40, 32]) * np.round(d[[0, 2]] / np.array([40, 32]))
            assert np.linalg.norm(d) >= 8.0 + 1.0 - 1e-6
    # random orientations: the cells' axes point different ways
    axes = []
    for x in caps:
        w, V = np.linalg.eigh(np.cov((x - x.mean(axis=0)).T))
        axes.append(V[:, 0])
    assert np.std([abs(a[2]) for a in axes]) > 0.1
    # FCC fill packs more than random addition; asking for too many warns
    s2 = SoftFlowSimulation().domain(24, 24, 24, dim=3)
    s2.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s2.particle_type("ball", is_rigid=True)
    s2.region("all")
    s2.generate("ball", 1000, "all", radius=2.5, method="fill", min_gap=1.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s2.initialize()
    assert any("placed" in str(x.message) for x in w)
    n_fill = len(s2.particle_velocities())
    s3 = SoftFlowSimulation().domain(24, 24, 24, dim=3)
    s3.boundary(x="periodic", y="wall", z="periodic").fluid(tau=1.0, collision="trt")
    s3.particle_type("ball", is_rigid=True)
    s3.region("all")
    s3.generate("ball", 1000, "all", radius=2.5, method="random", min_gap=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s3.initialize()
    assert n_fill >= len(s3.particle_velocities()) > 20
