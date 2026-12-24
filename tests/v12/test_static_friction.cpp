// v1.2 fix 2: static friction (Cundall-Strack tangential spring).
//
// A rigid capsule rests on the bottom wall under a tilted body force
// g = (g sin(theta), -g cos(theta)). With the contact law alone (no fluid)
// and an overdamped rigid-body integrator, the capsule must stay put when
// mu_s > tan(theta) and slide when mu < tan(theta): the textbook incline test.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "membrane/repulsion.h"
#include "membrane/capsule_system.h"
#include <cmath>

using namespace softflow;

namespace {

/// Returns the x displacement of the capsule centroid after `steps`.
Real incline(Real mu, Real theta_deg, int model, int steps = 30000) {
    RepulsionParams rp;
    rp.epsilon = 0.05; rp.sigma = 1.0; rp.r_cut = 2.0; rp.power = 4;
    rp.friction_coeff = mu;
    rp.friction_model = model;
    rp.damping_normal = 0.5;
    RepulsionForce rep(rp);
    rep.setTimeStep(1.0);
    CapsuleSystem caps;
    MembraneParams mp;
    mp.is_rigid = true;
    const Real R = 6.0;
    const int N = 48;
    caps.addCapsule(Vec2d{50.0, 0.5 + R + 1.2}, R, N, mp, 0);
    const Real th = theta_deg * PI / 180.0;
    const Real g = 2e-3;          // per-node load
    const Real gamma = 0.2;       // overdamped drag per node (v = F / gamma)
    const Real x0 = caps[0].centroid().x;
    Vec2d v{0.0, 0.0};
    for (int s = 0; s < steps; ++s) {
        caps.clearAllForces();
        rep.computeAll(caps, 0.5, 200.0);
        Vec2d F{0.0, 0.0};
        for (const auto& f : caps[0].forces()) F += f;
        F += Vec2d{g * std::sin(th), -g * std::cos(th)} * static_cast<Real>(N);
        // Overdamped rigid translation (no rotation: a sliding test).
        v = F / (gamma * N);
        for (int k = 0; k < N; ++k) caps[0].setNodeVelocity(k, v);
        caps.moveAllNodes(1.0);
    }
    return caps[0].centroid().x - x0;
}

}  // namespace

TEST_CASE("static friction: capsule sticks on an incline when mu_s > tan(theta)") {
    const Real theta = 10.0;                  // tan = 0.176
    const Real dx_stick = incline(0.3, theta, 1);
    MESSAGE("mu = 0.3, Cundall-Strack: dx = " << dx_stick);
    CHECK(std::abs(dx_stick) < 0.5);          // only the elastic spring stretch
}

TEST_CASE("static friction: capsule slides when mu < tan(theta)") {
    const Real theta = 10.0;
    const Real dx = incline(0.05, theta, 1);
    MESSAGE("mu = 0.05, Cundall-Strack: dx = " << dx);
    CHECK(dx > 20.0);
}

TEST_CASE("static friction: the stick limit sits at mu = tan(theta)") {
    // Just above and just below the Coulomb limit
    const Real theta = 10.0, t = std::tan(theta * PI / 180.0);
    const Real above = incline(t * 1.15, theta, 1);
    const Real below = incline(t * 0.85, theta, 1);
    MESSAGE("mu = 1.15 tan: dx = " << above << ";  mu = 0.85 tan: dx = " << below);
    CHECK(std::abs(above) < 0.5);
    CHECK(below > 2.0);
}

TEST_CASE("static friction: tangential forces obey Newton's third law") {
    RepulsionParams rp;
    rp.friction_coeff = 0.5;
    rp.r_cut = 2.0;
    RepulsionForce rep(rp);
    CapsuleSystem caps;
    MembraneParams mp;
    caps.addCapsule(Vec2d{20, 20}, 5.0, 40, mp, 0);
    caps.addCapsule(Vec2d{20 + 10.8, 20.3}, 5.0, 40, mp, 0);
    for (int s = 0; s < 20; ++s) {
        caps.clearAllForces();
        for (int k = 0; k < 40; ++k) { caps[0].setNodeVelocity(k, {0.0, 0.01}); caps[1].setNodeVelocity(k, {0.0, -0.01}); }
        rep.computeAll(caps, 0.5, 100.0);
        Vec2d Fa{0, 0}, Fb{0, 0};
        for (const auto& f : caps[0].forces()) Fa += f;
        for (const auto& f : caps[1].forces()) Fb += f;
        CHECK(std::abs(Fa.x + Fb.x) < 1e-12);
        CHECK(std::abs(Fa.y + Fb.y) < 1e-12);
        caps.moveAllNodes(1.0);
    }
    CHECK(rep.numActiveContacts() > 0);
}
