"""SoftFlow 3.0 stage 5: the backends chosen from Python.

backend("kokkos") runs the 3D fluid step on the Kokkos kernels that a GPU
build runs on the GPU, here on the CPU cores. In a strict IEEE build they
give the same bits as backend("openmp"), with rigid particles, capsules,
adhesion, scalars and checkpoints; with -ffast-math the same to rounding.
The particles' stencils, interpolation and force spreading run as Kokkos
kernels too (particles on the GPU).
2D runs, Shan-Chen and the free surface stay on the CPU backends: they
refuse "gpu" and "kokkos", or take the fallback with a warning. The tests
need a build with -DSOFTFLOW_ENABLE_KOKKOS=ON and are skipped otherwise.
"""
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

import pysoftflow as sf  # noqa: E402
from pysoftflow import SoftFlowSimulation, Simulation  # noqa: E402

kokkos = pytest.mark.skipif(not getattr(sc, "kokkos_enabled", lambda: False)(),
                            reason="needs a build with -DSOFTFLOW_ENABLE_KOKKOS=ON")
FAST = bool(sf.build_info().get("fast_math"))


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if FAST:
        return np.allclose(a, b, rtol=1e-12, atol=1e-15)
    return np.array_equal(a, b)


def suspension(backend):
    s = SoftFlowSimulation().domain(30, 20, 20, dim=3).backend(backend)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9, collision="mrt").body_force(4e-6, 0, 0)
    s.particle_type("drug", is_rigid=True, density=1.2)
    s.particle_type("cell", model="neo_hookean", G_s=0.02)
    s.particle("drug", center=(7, 10, 10), radius=3)
    s.particle("cell", center=(17, 10, 5.0), radius=3.5)
    s.gravity(0, 0, apply_to="all", gz=-5e-6)
    s.interaction("particle-wall", epsilon=1e-4, sigma=1.0, r_cut=1.5, style="dem", friction_coeff=0.3)
    s.adhesion(enabled=True, k_on=0.5, k_off=0.002, d_bond=3.0, wall_adhesion=True)
    s.scalar_transport(diffusivity=0.05, initial_concentration=0.1)
    s.scalar_source("drug", k_leach=0.01, C_eq=1.0, M_p_initial=20.0)
    s.seed(7)
    return s


def state(s):
    return (s.fluid_velocity(), s.fluid_density(), s.particle_positions(), s.particle_velocities(),
            s.get_concentration())


def test_backends_list_and_checks():
    have = sf.available_backends()
    assert have[0] == "openmp" or have[0] == "serial"
    assert ("kokkos" in have) == bool(getattr(sc, "kokkos_enabled", lambda: False)())
    if "gpu" not in have:
        with pytest.raises(RuntimeError, match="not in this build"):
            SoftFlowSimulation().backend("gpu")


@kokkos
def test_kokkos_fluid_matches_openmp():
    def run(b):
        s = SoftFlowSimulation().domain(24, 16, 12, dim=3).backend(b)
        s.boundary(x="inlet_outlet", y="wall", z="periodic").fluid(tau=0.7, collision="trt", inlet_velocity=0.02)
        s.obstacle("sphere", center=(10, 8, 6), radius=3)
        s.run(50)
        return s
    a, b = run("openmp"), run("kokkos")
    assert b._fluid3d.fl.core.deviceName() == sc.kokkos_space_name(2)
    assert same(a.fluid_velocity(), b.fluid_velocity())
    assert same(a.fluid_density(), b.fluid_density())


@kokkos
def test_kokkos_suspension_matches_openmp():
    a, b = suspension("openmp"), suspension("kokkos")
    a.run(60)
    b.run(60)
    for x, y in zip(state(a), state(b)):
        assert same(x, y)


def crowd(backend):
    # rigid ellipsoid, capsules with an inner fluid 3x as viscous, a red cell,
    # periodic in x with a capsule across the border, TRT on D3Q27
    s = SoftFlowSimulation().domain(32, 20, 18, dim=3, lattice="D3Q27").backend(backend)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9).body_force(4e-6, 0, 0)
    s.particle_type("rod", is_rigid=True, shape="ellipsoid", aspect_ratio=2.0, density=1.1)
    s.particle_type("cell", model="neo_hookean", G_s=0.02, viscosity_ratio=3.0)
    s.particle("rod", center=(8, 9, 9), radius=3)
    s.particle("cell", center=(29.5, 10, 8), radius=3.5)
    s.particle("cell", center=(18, 11, 10), radius=3.0)
    s.interaction("particle-particle", epsilon=1e-4, sigma=1.0, r_cut=1.5)
    s.seed(3)
    return s


@kokkos
def test_kokkos_particles_on_the_device_match_openmp():
    """Stencils, interpolation and spreading as Kokkos kernels (particles on the GPU)."""
    a, b = crowd("openmp"), crowd("kokkos")
    a.run(50)
    b.run(50)
    for s_ in (a, b):
        assert len(s_.particle_positions()) == 3
    for get in ("fluid_velocity", "fluid_density", "particle_positions", "particle_velocities"):
        assert same(getattr(a, get)(), getattr(b, get)())


@kokkos
def test_kokkos_restart_matches_an_unbroken_run(tmp_path):
    a = suspension("kokkos")
    a.run(60)
    b = suspension("kokkos")
    b.run(30)
    path = b.save_checkpoint(str(tmp_path / "k.sfck"))
    c = suspension("kokkos")
    c.restart(path)
    c.run(30)
    for x, y in zip(state(a), state(c)):
        assert np.array_equal(x, y)


@kokkos
def test_cpu_only_features_refuse_or_fall_back():
    with pytest.raises(RuntimeError, match="2D engine"):
        SoftFlowSimulation().domain(10, 8).fluid(tau=0.8).backend("kokkos").initialize()
    with pytest.warns(RuntimeWarning, match="running on 'openmp'"):
        s = SoftFlowSimulation().domain(10, 8).fluid(tau=0.8).backend("kokkos", fallback="openmp")
        s.initialize()
    assert s._backend == "openmp"
    with pytest.raises(RuntimeError, match="2D engine"):
        Simulation(20, 10, backend="kokkos")

    def fs(**kw):
        s = SoftFlowSimulation().domain(20, 4, 12, dim=3).backend("kokkos", **kw)
        s.boundary(x="wall", y="periodic", z="wall").fluid(tau=0.8)
        s.enable_free_surface()
        s.set_empty_region((10, 19), (0, 3))
        return s
    with pytest.raises(RuntimeError, match="free surface"):
        fs().run(2)
    with pytest.warns(RuntimeWarning, match="free surface"):
        s = fs(fallback="openmp")
        s.run(2)
    assert s._fluid3d.fl.core.deviceName() == "classic"
