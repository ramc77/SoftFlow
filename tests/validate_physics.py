"""Physics validation suite for SoftFlow.

Usage:
    python tests/validate_physics.py [build-dir]      (default: ./build)
    ctest                                             (from the build dir)

Each test checks a conservation law or an analytic solution. The script
exits with a non-zero status if any test fails. Runtime: about 1-2 minutes.
"""
import math
import os
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "build")
sys.path.insert(0, os.path.join(BUILD, "python"))
import softflow_core as sc  # noqa: E402

OUT = tempfile.mkdtemp(prefix="softflow_validation_")
RESULTS = []


def check(name, value, limit, detail=""):
    ok = bool(np.isfinite(value)) and abs(value) <= limit
    RESULTS.append(ok)
    print("  [%s] %-58s %.3e (limit %.1e) %s" % ("PASS" if ok else "FAIL", name, value, limit, detail))


def base(nx, ny, tag, periodic=True):
    p = sc.SimulationParams()
    p.nx, p.ny = nx, ny
    p.output_dir = os.path.join(OUT, tag)
    p.output_interval = p.vtk_dump_every = p.csv_dump_every = 10**9
    p.probe_dump_every = 0
    p.stats_dump_every = 0
    p.enable_profiling = False
    p.enable_stability_checks = False
    f = p.fluid
    f.tau = 0.8
    f.boundary_type = sc.BoundaryType.PERIODIC if periodic else sc.BoundaryType.INLET_OUTLET
    p.fluid = f
    return p


def run(sim, n):
    for _ in range(n):
        sim.step()


def membrane(**kw):
    mp = sc.MembraneParams()
    mp.k_stretch = 0.0; mp.k_bend = 0.0; mp.k_area = 0.0; mp.k_perimeter = 0.0
    mp.gamma_visc = 0.0; mp.eta_membrane = 0.0
    for k, v in kw.items():
        setattr(mp, k, v)
    return mp


def forces(c):
    X = np.array([[c.nodePosition(k).x, c.nodePosition(k).y] for k in range(c.numNodes())])
    F = np.array([[c.nodeForce(k).x, c.nodeForce(k).y] for k in range(c.numNodes())])
    return X, F


def deform(c, cx=40.0, cy=40.0):
    """Asymmetric (egg-shaped) deformation that changes area and perimeter."""
    for k in range(c.numNodes()):
        q = c.nodePosition(k)
        th = math.atan2(q.y - cy, q.x - cx)
        s = 0.25 * math.cos(th) + 0.1 * math.cos(2 * th)
        c.setNodeVelocity(k, sc.Vec2d((q.x - cx) * s, (q.y - cy) * s))
    c.moveNodes(1.0)
    for k in range(c.numNodes()):
        c.setNodeVelocity(k, sc.Vec2d(0.0, 0.0))


print("1. Fluid solver")
nx, ny, g, nu = 16, 42, 1e-6, 0.1
for name, setter in (("BGK", None), ("MRT", "mrt"), ("regularized", "reg")):
    p = base(nx, ny, "pois_" + name)
    f = p.fluid; f.body_force_x = g
    if setter == "mrt": f.use_mrt = True
    if setter == "reg": f.collision_model = sc.CollisionModel.REGULARIZED
    p.fluid = f
    sim = sc.Simulation(p); sim.initialize()
    m0 = np.array(sim.field().density())[1:-1].sum()
    run(sim, 30000)
    ux = np.array(sim.field().velocity_x())
    y = np.arange(ny, dtype=float)
    ref = g / (2 * nu) * (y - 0.5) * (ny - 1.5 - y)
    check("Poiseuille profile, %s (L2 rel. error)" % name,
          np.linalg.norm(ux[1:-1, 8] - ref[1:-1]) / np.linalg.norm(ref[1:-1]), 2e-3)
    if name == "BGK":
        check("x-uniformity of ux at the wall row (periodic seam)", (ux[1].max() - ux[1].min()) / ref.max(), 1e-8)
        check("mass conservation", (np.array(sim.field().density())[1:-1].sum() - m0) / m0, 1e-6)

p = base(8, 42, "powerlaw")
K, n_ = 1e-3, 0.5
f = p.fluid; f.body_force_x = g; f.non_newtonian_model = sc.NonNewtonianModel.POWER_LAW
f.nn_n = n_; f.nn_K = K; f.nn_tau_max = 5.0; p.fluid = f
sim = sc.Simulation(p); sim.initialize(); run(sim, 150000)
u = np.array(sim.field().velocity_x())[:, 4]
yc = np.arange(42) - 20.5
ref = n_ / (n_ + 1) * (g / K) ** (1 / n_) * (20.0 ** 3 - np.abs(yc) ** 3)
check("power-law (n=0.5) Poiseuille vs analytic (L2 rel. error)",
      np.linalg.norm(u[1:-1] - ref[1:-1]) / np.linalg.norm(ref[1:-1]), 8e-2, "(tau clamp + wall stencil)")

p = base(16, 42, "couette")
f = p.fluid; f.top_wall_velocity = 0.02; p.fluid = f
sim = sc.Simulation(p); sim.initialize(); run(sim, 40000)
ux = np.array(sim.field().velocity_x())
ref = 0.02 * (np.arange(42) - 0.5) / 40.0
check("Couette profile, moving top wall (L2 rel. error)",
      np.linalg.norm(ux[1:-1, 8] - ref[1:-1]) / np.linalg.norm(ref[1:-1]), 2e-3)
check("Couette: x-uniformity at the moving wall row", (ux[40].max() - ux[40].min()) / 0.02, 1e-8)

p = base(60, 32, "inlet", periodic=False)
f = p.fluid; f.inlet_velocity = 0.02; p.fluid = f
sim = sc.Simulation(p); sim.initialize(); run(sim, 5)
ux = np.array(sim.field().velocity_x())
check("Zou-He inlet profile symmetry", (ux[1, 0] - ux[30, 0]) / 0.02, 1e-10)

print("2. Membrane forces (exact gradients: zero net force and torque)")
for label, kw in (("bending (rest-shape reference)", dict(k_bend=0.01)),
                  ("bending (spontaneous curvature)", dict(k_bend=0.01, use_helfrich_bending=True)),
                  ("area constraint", dict(k_area=0.5)),
                  ("perimeter constraint", dict(k_perimeter=0.5)),
                  ("Skalak stretching", dict(model=sc.MembraneModel.SKALAK, G_s=0.05))):
    cs = sc.CapsuleSystem(); cs.addCapsule(sc.Vec2d(40.0, 40.0), 8.0, 64, membrane(**kw), 0)
    c = cs[0]
    cs.clearAllForces(); cs.computeAllMembraneForces()
    X, F = forces(c)
    check("%s: force at rest" % label, np.abs(F).max(), 1e-12 if "spont" not in label else 1e-6)
    deform(c)
    cs.clearAllForces(); cs.computeAllMembraneForces()
    X, F = forces(c); Xc = X - X.mean(0); scale = np.abs(F).sum()
    check("%s: net force / sum|F|" % label, np.abs(F.sum(0)).max() / scale, 1e-10)
    check("%s: net torque / sum|r||F|" % label,
          abs((Xc[:, 0] * F[:, 1] - Xc[:, 1] * F[:, 0]).sum()) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(F, axis=1)).sum(), 1e-10)

# Skalak edge compression must be resisted ever more strongly as the edge
# shortens (otherwise edges collapse and the membrane forms cusps).
push = []
for lam in (0.9, 0.6, 0.4, 0.2, 0.05):
    cs = sc.CapsuleSystem()
    cs.addCapsule(sc.Vec2d(40.0, 40.0), 8.0, 64, membrane(model=sc.MembraneModel.SKALAK, G_s=0.05, C_skalak=5.0), 0)
    c = cs[0]
    p0, p1 = c.nodePosition(0), c.nodePosition(1)
    c.setNodeVelocity(1, sc.Vec2d((p0.x - p1.x) * (1.0 - lam), (p0.y - p1.y) * (1.0 - lam)))
    c.moveNodes(1.0)
    cs.clearAllForces(); cs.computeAllMembraneForces()
    X, F = forces(c)
    e = (X[0] - X[1]) / np.linalg.norm(X[0] - X[1])
    push.append(F[0] @ e)
check("Skalak: compressed edge pushed apart, monotonic in strain",
      max(0.0, -min(push), -min(np.diff(push))), 0.0, "(push at lambda 0.9..0.05: %s)" % " ".join("%.3g" % v for v in push))

cs = sc.CapsuleSystem()
# circular reference shape: kappa_0 = 1/R (kappa_0 = 0 keeps the initial shape stress-free)
mp = membrane(k_bend=0.01, use_helfrich_bending=True, kappa_0=1.0 / 8.0); mp.shape = sc.CapsuleShape.ELLIPSE; mp.aspect_ratio = 0.5
cs.addCapsule(sc.Vec2d(40.0, 40.0), 8.0, 64, mp, 0)
cs.clearAllForces(); cs.computeAllMembraneForces()
X, F = forces(cs[0])
check("bending is restoring: tip of an ellipse pulled inward (Fx<0)", max(F[0, 0], 0.0), 0.0)

# finite-difference check of the bending force against the energy
cs = sc.CapsuleSystem(); cs.addCapsule(sc.Vec2d(40.0, 40.0), 8.0, 32, membrane(k_bend=0.01), 0)
c = cs[0]
th0 = []; ds0 = []
P = np.array([[c.nodePosition(k).x, c.nodePosition(k).y] for k in range(32)])
def angles(P):
    a = P - np.roll(P, 1, axis=0); b = np.roll(P, -1, axis=0) - P
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)), 0.5 * (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))
th0, ds0 = angles(P)
deform(c)
P = np.array([[c.nodePosition(k).x, c.nodePosition(k).y] for k in range(32)])
E = lambda Q: 0.5 * 0.01 * (((angles(Q)[0] - th0) ** 2) / ds0).sum()
cs.clearAllForces(); cs.computeAllMembraneForces()
_, F = forces(c)
err = 0.0
for k in (0, 5, 11):
    for d in (0, 1):
        Qp = P.copy(); Qm = P.copy(); Qp[k, d] += 1e-6; Qm[k, d] -= 1e-6
        err = max(err, abs(-(E(Qp) - E(Qm)) / 2e-6 - F[k, d]))
check("bending force = -dE/dx (finite difference)", err / np.abs(F).max(), 1e-6)

print("3. Fluid-membrane coupling")
for nn in (40, 68, 120):
    p = base(80, 80, "buoy_%d" % nn)
    f = p.fluid; f.gravity_y = -1e-5; f.apply_gravity_to_fluid = False; p.fluid = f
    r = p.repulsion; r.epsilon = 0.0; p.repulsion = r
    sim = sc.Simulation(p)
    mp = sc.MembraneParams(); mp.density = 2.0
    mp.k_stretch = 0.5
    sim.addCapsule(sc.Vec2d(40.0, 40.0), 8.0, nn, mp, 0)
    sim.initialize(); sim.step()
    Fy = np.array(sim.field().force_y()).sum()
    check("force budget, %3d nodes: F_fluid / (d_rho*A*g) - 1" % nn, Fy / (-1e-5 * sim.capsules()[0].area()) - 1.0, 1e-6)

def channel(gamma=None, rigid=False, ibm_it=1, steps=30000):
    p = base(80, 42, "ch_%s_%s_%d" % (gamma, rigid, ibm_it))
    f = p.fluid; f.body_force_x = 2e-6; p.fluid = f
    p.ibm_iterations = ibm_it
    sim = sc.Simulation(p)
    if rigid:
        mp = sc.MembraneParams(); mp.is_rigid = True
        sim.addCapsule(sc.Vec2d(40.0, 20.5), 6.0, 0, mp, 0)
    elif gamma is not None:
        mp = membrane(model=sc.MembraneModel.SKALAK, G_s=0.04, C_skalak=10.0, k_bend=0.003,
                      k_area=0.5, k_perimeter=0.05, gamma_visc=gamma)
        sim.addCapsule(sc.Vec2d(40.0, 20.5), 6.0, 0, mp, 0)
    sim.initialize(); run(sim, steps)
    return sim, np.array(sim.field().velocity_x())[1:-1].mean()
_, Q0 = channel()
_, Qa = channel(gamma=0.0)
_, Qb = channel(gamma=0.02)
_, Qc = channel(gamma=0.0, ibm_it=3)
check("one force-free capsule (3.5% area) lowers the flow rate by < 3%", 1 - Qa / Q0, 0.03)
check("gamma_visc does not change the flow rate", (Qb - Qa) / Q0, 1e-3)
check("ibm iterations do not change deformable capsules", (Qc - Qa) / Q0, 1e-9)
sim, Qr = channel(rigid=True)
c = sim.capsules()[0]
V = np.array([[c.nodeVelocity(k).x, c.nodeVelocity(k).y] for k in range(c.numNodes())])
uxf = np.array(sim.field().velocity_x())
ctr = c.centroid()
check("rigid particle lowers the flow rate by < 3%", 1 - Qr / Q0, 0.03)
check("rigid particle: interior fluid moves with the body", uxf[int(round(ctr.y)), int(round(ctr.x)) % 80] / V[:, 0].mean() - 1, 0.03)
check("rigid particle keeps its area", c.area() / (math.pi * 36) - 1, 0.01)

print("4. Scalar transport")
p = base(40, 42, "scalar")
s = p.scalar; s.enabled = True; s.n_species = 1; s.diffusivity = [0.005]; s.inlet_concentration = [0.0]; p.scalar = s
f = p.fluid; f.body_force_x = 2e-6; p.fluid = f
sim = sc.Simulation(p); sim.initialize()
sim.setScalarRegion(5, 1, 20, 41, 1.0, 0)
ad = sim.advectionDiffusion()
C0 = np.array(ad.concentration(0)).reshape(42, 40)[1:-1].sum()
run(sim, 5000)
C = np.array(ad.concentration(0)).reshape(42, 40)[1:-1]
check("scalar mass conserved with walls and flow (5000 steps)", C.sum() / C0 - 1, 1e-9)
check("no negative concentration", max(-C.min(), 0.0), 1e-3)

# Leaching (finite reservoir) + Langmuir adsorption between two capsules in
# channel flow, the leaching one touching the wall: dissolved + adsorbed +
# reservoir must be conserved to round-off.
p = base(80, 42, "chem")
s = p.scalar; s.enabled = True; s.n_species = 1; s.diffusivity = [0.02]; s.inlet_concentration = [0.0]; p.scalar = s
f = p.fluid; f.body_force_x = 2e-6; p.fluid = f
sim = sc.Simulation(p)
mp = membrane(model=sc.MembraneModel.SKALAK, G_s=0.04, C_skalak=10.0, k_bend=0.003, k_area=0.5)
sim.addCapsule(sc.Vec2d(30.0, 5.0), 3.5, 0, mp, 1)      # leaching carrier next to the wall
sim.addCapsule(sc.Vec2d(55.0, 20.5), 6.0, 0, mp, 0)     # adsorbing cell
sim.setLeachingParams(1, 2e-3, 1.0)
sim.setParticleMass(1, 10.0)
sim.setAdsorptionParams(0, 5e-2, 1e-3, 1.0)
sim.initialize()
ad = sim.advectionDiffusion()


def chem_total():
    dis = float(np.array(ad.concentration(0)).sum())
    return dis, ad.getCapsuleAdsorbed(1), max(ad.getCapsuleMp(0), 0.0)


run(sim, 1)
T0 = sum(chem_total())
run(sim, 4000)
dis, ads, res = chem_total()
check("leaching + adsorption: total scalar conserved (4000 steps)", (dis + ads + res) / T0 - 1, 1e-9,
      "(released %.0f%%, adsorbed %.2f)" % (100 * (1 - res / 10.0), ads))
check("adsorbed amounts non-negative", max(-min(ad.getNodeAdsorbed(1, k) for k in range(sim.capsules()[1].numNodes())), 0.0), 0.0)

print("\n%d / %d checks passed" % (sum(RESULTS), len(RESULTS)))
sys.exit(0 if all(RESULTS) else 1)
