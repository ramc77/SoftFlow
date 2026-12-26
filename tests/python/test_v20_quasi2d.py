"""v2.0: the quasi-2D mode is one Python call and everything follows."""
import os
import sys

import pytest

sc = pytest.importorskip("softflow_core")
if not hasattr(sc, "Quasi2DParams"):
    pytest.skip("built without the v2.0 quasi-2D mode", allow_module_level=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from pysoftflow.setup import SoftFlowSimulation  # noqa: E402


def test_one_switch_gives_darcy_flow(tmp_path):
    sim = SoftFlowSimulation()
    sim.domain(16, 16)
    sim.boundary(x="periodic", y="periodic")
    sim.fluid(tau=0.8)
    sim.body_force(fx=1e-6)
    sim.quasi2d(gap=6.0)                    # <- the switch
    sim.output(directory=str(tmp_path), interval=0)
    sim.initialize()
    assert sim.core.isQuasi2D()
    for _ in range(600):
        sim.step()
    nu = 0.1
    u_darcy = 1e-6 * 6.0 ** 2 / (12 * nu)
    u = sim.core.field().velocity_x()[5, 5]
    assert abs(u - u_darcy) / u_darcy < 1e-6
    g = sim.groups()
    assert g["gap"] == 6.0
    assert g["brinkman_length"] == pytest.approx(6.0 / 12 ** 0.5)


# ── 3D column particles ──────────────────────────────────────────────────
from pysoftflow import quasi2d as q2  # noqa: E402


def _disc_sim(tmp_path, **ptype):
    sim = SoftFlowSimulation()
    sim.domain(72, 72)
    sim.boundary(x="periodic", y="periodic")
    sim.fluid(tau=1.0)
    sim.body_force(fx=1e-6)
    sim.quasi2d(gap=12.0, gap_inertia=False)
    sim.particle_type("disc", model="hookean", k_stretch=0.02, k_bend=0.05, **ptype)
    sim.particle("disc", center=(35.5, 35.5), radius=11.941643)
    sim.output(directory=str(tmp_path), interval=0)
    sim.initialize()
    return sim


def test_free_disc_speed_matches_3d_reference(tmp_path):
    sim = _disc_sim(tmp_path, thickness=6.0, film=3.0)
    for _ in range(6000):
        sim.step()
    cap = sim.capsules[0]
    U = sum(cap.nodeVelocity(k).x for k in range(cap.numNodes())) / cap.numNodes()
    assert U == pytest.approx(8.8799e-5, rel=0.01)       # slab3d run R12_f3_3
    g = sim.groups()
    assert g["beta"] == pytest.approx(0.5)
    assert g["speed_ratio_theory"] == pytest.approx(q2.disc_speed_ratio(12, 3, 3))
    assert g["depth"] == pytest.approx(q2.column(12, 6)["depth"])
    cov = sim.core.footprintCoverage()
    assert cov.sum() == pytest.approx(cap.area(), rel=1e-3)


def test_particle_type_3d_validation():
    sim = SoftFlowSimulation()
    with pytest.raises(ValueError):
        sim.particle_type("a", film=1.0)                      # films need a thickness
    with pytest.raises(ValueError):
        sim.particle_type("a", thickness=4, film=1, film_top=1)
    with pytest.raises(ValueError):
        sim.particle_type("a", film_model="bretherton")      # needs surface_tension
    with pytest.raises(TypeError):
        sim.quasi2d(gap=8, plate_film=1.0)                    # removed in v2.0
    sim.particle_type("b", thickness=4, film_bottom=1)
    q = sim._particle_types["b"].q2d
    assert q.thickness == 4 and q.film_bottom == 1 and q.film_top < 0


def test_theory_limits():
    assert q2.disc_speed_ratio(12, 6 - 1e-9, 6 - 1e-9) == pytest.approx(1.5)
    assert q2.disc_speed_ratio(12, 1e-5, 1e-5) < 1e-3
    assert q2.disc_dipole(12, 1e-9, 1e-9) == pytest.approx(1.0, abs=1e-6)   # filling the gap: like a post
    c = q2.column(12, 8, h1=1)
    assert c["h2"] == pytest.approx(3) and c["d_eff"] == pytest.approx(10)
    assert q2.bretherton_film(10, 0.1, 1e-3, 0.01) == pytest.approx(0.643 * 5 * (3e-2) ** (2 / 3))
    m = q2.ring_moduli(0.01, 0.1, 12, 9, 10)
    assert m["G_ring"] == pytest.approx(0.01 * 29 / q2.column(12, 9)["depth"])
    # Beatus et al. (2006) longitudinal dispersion for point dipoles, no walls
    r = q2.crystal_frequencies(8, 32.0, 8.0, 0.6, 0.4, 0.01)
    import math
    A = 0.4 * 64 * 0.01
    for k, w in zip(r["k"], r["omega_x"]):
        w_th = -2 * 0.6 * sum(2 * A / (j * 32.0) ** 3 * math.sin(k * j * 32.0) for j in range(1, 3000))
        assert w == pytest.approx(w_th, rel=1e-3, abs=1e-12)
    assert all(abs(g) < 1e-12 for g in r["growth_x"])


# ── external forces and inputs ───────────────────────────────────────────

def test_bond_params_are_3d_values():
    b = q2.bond_params(0.01, 0.002, receptor_density=0.5, H=12.0, b=9.0, site_spacing=2.0)
    n = 0.5 * 9.0 * 2.0
    assert b["bonds_per_site"] == pytest.approx(n)
    assert b["k_bond"] == pytest.approx(n * 0.01)          # the solver divides by D, not this function
    assert b["F_crit"] == pytest.approx(n * 0.002)


@pytest.mark.parametrize("ptype", [dict(thickness=9.0, film=1.5),
                                   dict(film_model="bretherton", surface_tension=0.05)])
def test_thickness_without_quasi2d_is_an_error(tmp_path, ptype):
    def build(**mode):
        sim = SoftFlowSimulation()
        sim.domain(40, 40)
        sim.boundary(x="periodic", y="wall")
        sim.fluid(tau=0.8)
        if mode:
            sim.quasi2d(**mode)
        sim.particle_type("c", **ptype)
        sim.particle("c", center=(20.0, 20.0), radius=6.0)
        sim.output(directory=str(tmp_path), interval=0)
        sim.initialize()
        return sim
    with pytest.raises(ValueError, match="quasi2d"):
        build()
    assert not build(gap=12.0, enabled=False).core.isQuasi2D()     # explicit 2D is allowed
    assert build(gap=12.0).core.isQuasi2D()
