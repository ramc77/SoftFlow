"""SoftFlow 3.0: rigid ellipsoids from Python.

particle_type(is_rigid=True, shape="ellipsoid", aspect_ratio=...) gives a
rigid spheroid (a:1:1) or triaxial ellipsoid (a:b:1) with the volume of the
sphere of the particle's radius; particle(orientation=...) points its first
axis, generate() turns each one at random, and particle_orientations()
reads the axes back. Physics checks (Jeffery orbits, contact) are in
tests/v30/test_ellipsoids.cpp.
"""
import os
import sys

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import NotAvailableIn3D, Simulation, SoftFlowSimulation  # noqa: E402


def box():
    s = SoftFlowSimulation().domain(24, 24, 24, dim=3)
    s.boundary(x="periodic", y="wall", z="periodic").fluid(tau=0.9, collision="trt")
    return s


def test_spheroid_axes_volume_and_orientation():
    s = box()
    s.particle_type("rod", is_rigid=True, shape="ellipsoid", aspect_ratio=2.0, density=1.5)
    s.particle("rod", center=(12, 12, 12), radius=4.0, orientation=(1, 1, 0))
    s.run(1)
    b = s._fluid3d.spheres.sphere(0)
    assert b.is_ellipsoid
    a = np.array(b.semi_axes)
    assert np.isclose(a.prod(), 64.0)                    # volume of the sphere of radius 4
    assert np.isclose(a[0] / a[1], 2.0) and np.isclose(a[1], a[2])
    e = s.particle_orientations()[0]
    assert np.allclose(np.abs(e), [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-3)


def test_triaxial_and_rotation_matrix():
    s = box()
    s.particle_type("plate", is_rigid=True, shape="ellipsoid", aspect_ratio=(3.0, 2.0))
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)   # first axis along y
    s.particle("plate", center=(12, 12, 12), radius=4.0, orientation=R)
    s.run(1)
    a = np.array(s._fluid3d.spheres.sphere(0).semi_axes)
    assert np.allclose(a / a[2], [3.0, 2.0, 1.0])
    assert np.allclose(s.particle_orientations()[0], [0, 1, 0], atol=1e-6)


def test_generate_turns_each_ellipsoid_at_random():
    s = box()
    s.region("all", x=(2, 22), y=(3, 21), z=(2, 22))
    s.particle_type("rod", is_rigid=True, shape="ellipsoid", aspect_ratio=2.0)
    s.generate("rod", 4, "all", radius=2.5, seed=3)
    s.run(1)
    e = s.particle_orientations()
    assert e.shape == (4, 3)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0)
    assert np.std(e[:, 0]) > 0.05                         # not all along x


def test_facade_rigid_ellipse_maps_to_a_rigid_ellipsoid():
    sim = Simulation(nx=24, ny=24, nz=24, dim=3)
    sim.set_fluid(tau=0.9, collision="trt").add_wall("all")
    sim.add_single_capsule(center=(12, 12, 12), radius=4.0, shape="ellipse", aspect_ratio=2.0, is_rigid=True)
    sim.run(1, progress=False)
    assert sim._s3._fluid3d.spheres.sphere(0).is_ellipsoid


def test_other_rigid_shapes_and_misuse_are_refused():
    s = box()
    with pytest.raises(NotAvailableIn3D, match="spheres and ellipsoids"):
        s.particle_type("rbc", is_rigid=True, shape="rbc")
    s.particle_type("ball", is_rigid=True)
    with pytest.raises(ValueError, match="rotation"):
        s.particle("ball", center=(12, 12, 12), radius=3.0, orientation=np.eye(3) * 2)
    with pytest.raises(ValueError, match="aspect_ratio"):
        s.particle_type("bad", is_rigid=True, shape="ellipsoid", aspect_ratio=(1.0, 2.0, 3.0))


def test_ellipsoid_vtp_has_axes_and_checkpoint_keeps_the_turn(tmp_path):
    def setup():
        s = box().body_force(2e-6, 0, 0)
        s.particle_type("rod", is_rigid=True, shape="ellipsoid", aspect_ratio=2.0, density=1.2)
        s.particle("rod", center=(12, 12, 12), radius=4.0, orientation=(1, 0.3, 0.2))
        return s
    a = setup()
    a.run(120)
    b = setup()
    b.run(60)
    path = b.save_checkpoint(str(tmp_path / "e.sfck"))
    c = setup()
    c.restart(path)
    c.run(60)
    assert np.array_equal(a.particle_orientations(), c.particle_orientations())
    assert np.array_equal(a.particle_positions(), c.particle_positions())
    vtp = a._fluid3d.write_spheres_vtp(str(tmp_path / "s.vtp"))
    text = open(vtp).read()
    assert 'Name="axis"' in text and 'Name="semi_axes"' in text
