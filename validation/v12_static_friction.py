"""Fix 2: incline test of the contact law (rigid capsule on a wall under a
tilted load, overdamped, no fluid). Displacement after 30000 steps vs
mu / tan(theta) for the v1.2 Cundall-Strack spring and the v1.1 kinetic law.

For mu > tan(theta) the v1.1 law F_t = -mu F_n v_t/|v_t| cannot hold the
capsule: friction outweighs the load, so the velocity reverses every step,
the friction force flips sign with it and averages to zero, and the capsule
slides at the frictionless rate (the grey line). The Cundall-Strack spring
holds it; what remains (~0.05) is the elastic stretch of the spring. The
y axis is logarithmic so that both are visible."""
import json
import math
import numpy as np
from _common import MEDIA, core
from svgplot import Plot

sc = core()


def incline(mu, theta_deg, model, steps=30000):
    rp = sc.RepulsionParams()
    rp.epsilon, rp.sigma, rp.r_cut, rp.power = 0.05, 1.0, 2.0, 4
    rp.friction_coeff = mu
    rp.friction_model = model
    rp.damping_normal = 0.5
    rep = sc.RepulsionForce(rp)
    caps = sc.CapsuleSystem()
    mp = sc.MembraneParams()
    mp.is_rigid = True
    R, N = 6.0, 48
    caps.addCapsule(sc.Vec2d(50.0, 0.5 + R + 1.2), R, N, mp, 0)
    th = math.radians(theta_deg)
    g, gamma = 2e-3, 0.2
    x0 = caps[0].centroid().x
    for _ in range(steps):
        caps.clearAllForces()
        rep.computeAll(caps, 0.5, 200.0)
        cap = caps[0]
        F = np.array([[cap.nodeForce(k).x, cap.nodeForce(k).y] for k in range(N)]).sum(0)
        F += np.array([g * math.sin(th), -g * math.cos(th)]) * N
        v = F / (gamma * N)
        vv = sc.Vec2d(float(v[0]), float(v[1]))
        for k in range(N):
            cap.setNodeVelocity(k, vv)
        caps.moveAllNodes(1.0)
    return caps[0].centroid().x - x0


theta = 10.0
t = math.tan(math.radians(theta))
ratios = [0.25, 0.5, 0.75, 0.9, 0.95, 1.05, 1.1, 1.25, 1.5, 2.0]
cs = [incline(r * t, theta, 1) for r in ratios]
kin = [incline(r * t, theta, 0) for r in ratios]
# Overdamped sliding speed (sin - mu cos) g / gamma times the run length
pred = [max(0.0, (math.sin(math.radians(theta)) - r * t * math.cos(math.radians(theta)))) * 2e-3 / 0.2 * 30000 for r in ratios]
free = math.sin(math.radians(theta)) * 2e-3 / 0.2 * 30000   # no friction at all
json.dump(dict(ratio=ratios, cundall_strack=cs, kinetic=kin, sliding_prediction=pred,
               frictionless=free),
          open(f"{MEDIA}/v12_static_friction.json", "w"), indent=1)
pl = Plot("Incline test: displacement after 30 000 steps (theta = 10 deg)", "mu / tan(theta)",
          "x displacement (lattice units, log scale)", logy=True, w=700, h=440)
pl.ylim = (1e-3, 1e4)
pl.line(ratios, [free] * len(ratios), "no friction", color="#999999", dash="2,3", width=1.2)
pl.line(ratios[:5], pred[:5], "Coulomb sliding (analytic)", color="#000000", dash="5,4", width=1.5)
pl.line(ratios, kin, "v1.1 kinetic law", color="#0072B2").scatter(ratios, kin, color="#0072B2")
pl.line(ratios, cs, "v1.2 Cundall-Strack", color="#D55E00").scatter(ratios, cs, color="#D55E00")
pl.note("Above 1 the v1.1 force flips sign every step, averages to zero,")
pl.note("and the capsule slides freely. Cundall-Strack holds it (spring stretch ~0.05).")
pl.save(f"{MEDIA}/v12_static_friction_incline.svg")
print("CS", [round(x, 3) for x in cs])
print("kin", [round(x, 3) for x in kin])
print("pred", [round(x, 3) for x in pred])
