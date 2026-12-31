"""fluid_fill(), coupling() and fluid(type='none') act, in 2D and in 3D.

* fluid_fill('region', name): a free surface with liquid in the region and
  gas outside it; the liquid mass is conserved (Koerner et al. 2005).
* coupling('ibm', 'one_way'): the particles move with the fluid, the fluid
  does not feel them, so it is the same, bit for bit, as without particles.
* coupling('none', drag=xi) and fluid(type='none'): no fluid forces; a node
  moves at F / (xi l) in 2D (l its share of the perimeter) and F / (xi A) in
  3D (A its share of the area), and a rigid body at the rigid fit of that.
  A heavy disc then falls at (rho_p - rho_f) R g / (2 xi) and a sphere at
  (rho_p - rho_f) R g / (3 xi), with rho_f = 0 when there is no fluid.
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

from pysoftflow import SoftFlowSimulation, build_info  # noqa: E402

# exactly zero in the strict build; -ffast-math (the default local build) may leave round-off
ZERO = 1e-15 if build_info().get("fast_math") else 0.0

G = 1e-4


def _particle_sim(dim, mode, particle=True):
    s = SoftFlowSimulation()
    if dim == 2:
        s.domain(60, 40).boundary(x="periodic", y="wall")
    else:
        s.domain(24, 24, 24, dim=3).boundary(x="periodic", y="wall", z="periodic")
    s.fluid(type="none" if mode == "nofluid" else "water", tau=0.8)
    if mode == "none":
        s.coupling("none", drag=2.0)
    if mode == "one_way":
        s.coupling("ibm", "one_way")
        s.body_force(1e-6, 0, 0) if dim == 3 else s.body_force(1e-6, 0)
    s.particle_type("ball", is_rigid=True, density=2.0)
    if particle:
        s.particle("ball", center=(30, 25) if dim == 2 else (12, 14, 12), radius=5 if dim == 2 else 4)
    s.gravity(0, -G, apply_to="capsules")
    return s


def _fall_speed(dim, mode, steps=40):
    s = _particle_sim(dim, mode)
    s.run(2)
    c0 = s.particle_positions()[0].copy()
    s.run(steps)
    return s, (s.particle_positions()[0] - c0) / steps


@pytest.mark.parametrize("dim", [2, 3])
def test_without_fluid_a_heavy_body_falls_at_the_dry_speed(dim):
    s, v = _fall_speed(dim, "nofluid")
    R = 5 if dim == 2 else 4
    expected = 2.0 * R * G / (2 if dim == 2 else 3)       # rho_p R g / (2 or 3) xi, xi = 1
    assert v[1] == pytest.approx(-expected, rel=2e-2 if dim == 2 else 1e-9)
    assert abs(v[0]) < 1e-12
    assert np.abs(s.fluid_velocity()).max() <= ZERO         # no fluid is stepped


@pytest.mark.parametrize("dim", [2, 3])
def test_coupling_none_uses_the_drag_and_the_buoyancy(dim):
    _, dry = _fall_speed(dim, "nofluid")
    _, none = _fall_speed(dim, "none")
    # half the weight left after buoyancy (rho_f / rho_p = 1/2) and twice the drag
    assert none[1] == pytest.approx(dry[1] / 4, rel=1e-9)


@pytest.mark.parametrize("dim", [2, 3])
def test_one_way_particles_leave_the_fluid_as_without_them(dim):
    a = _particle_sim(dim, "one_way")
    b = _particle_sim(dim, "one_way", particle=False)
    a.run(30)
    b.run(30)
    assert np.array_equal(a.fluid_velocity(), b.fluid_velocity())
    c0 = a.particle_positions()[0].copy()
    a.run(20)
    assert a.particle_positions()[0][0] > c0[0]             # carried by the flow, gravity ignored
    assert abs(a.particle_positions()[0][1] - c0[1]) < 1e-9


@pytest.mark.parametrize("dim", [2, 3])
def test_fluid_none_runs_without_particles(dim):
    s = SoftFlowSimulation()
    if dim == 2:
        s.domain(16, 12).boundary(x="periodic", y="wall")
    else:
        s.domain(12, 12, 12, dim=3).boundary(x="periodic", y="wall", z="periodic")
    s.fluid(type="none").run(15)
    assert np.abs(s.fluid_velocity()).max() <= ZERO


@pytest.mark.parametrize("dim", [2, 3])
def test_fluid_fill_region_keeps_the_liquid_mass(dim):
    s = SoftFlowSimulation()
    if dim == 2:
        s.domain(42, 22).boundary(x="closed", y="wall").fluid(tau=0.7)
        s.gravity(0, -G, apply_to="fluid")
        s.region("col", x=(0, 11), y=(0, 11))
    else:
        s.domain(42, 4, 22, dim=3).boundary(x="wall", y="periodic", z="wall").fluid(tau=0.7)
        s.gravity(0, 0, apply_to="fluid", gz=-G)
        s.region("col", x=(0, 11), y=(0, 4), z=(0, 11))
    s.fluid_fill("region", "col")
    s.run(1)
    f = s.fill_fraction()
    row = f[1] if dim == 2 else f[1, 1]
    front0 = np.nonzero(row > 0.5)[0].max()
    m0 = s.liquid_mass()
    s.run(800)
    f = s.fill_fraction()
    row = f[1] if dim == 2 else f[1, 1]
    assert np.nonzero(row > 0.5)[0].max() > front0 + 4       # the column spreads along the floor
    assert abs(s.liquid_mass() / m0 - 1.0) < 1e-10


def test_coupling_and_fluid_fill_check_their_arguments():
    s = SoftFlowSimulation().domain(10, 8, 8, dim=3)
    with pytest.raises(ValueError):
        s.coupling("spring")
    with pytest.raises(ValueError):
        s.coupling("none", drag=0.0)
    with pytest.raises(ValueError):
        s.fluid_fill("region")                             # needs a region name
    s.fluid_fill("all").coupling("ibm", "two_way")
    assert s._coupling["method"] == "ibm"
