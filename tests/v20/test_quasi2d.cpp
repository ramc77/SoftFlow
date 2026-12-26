// v2.0 quasi-2D (gap-averaged Brinkman / Hele-Shaw) verification.
//  1. Darcy: uniform forcing, no side walls -> u = F h^2 / (12 mu).
//  2. Brinkman channel: profile u(y) = U_D [1 - cosh(k y')/cosh(k W/2)], k = sqrt(12)/h.
//  3. Spin-down: free decay at rate kappa = 12 nu / h^2; stable for kappa >> 1.
//  4. 3D columns: lubrication numbers of Quasi2DColumns::columnFor and their limits.
//  5. A free disc in a periodic box moves at the speed of the full 3D
//     thin-slab reference run (validation/v20_thinslab), within 1 %.
//  6. Moduli and buoyancy mapping; legacy capsules without a thickness.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "engine/simulation.h"
#include "lbm/quasi2d_columns.h"
#include "io/checkpoint.h"
#include "geometry/rect_obstacle.h"
#include "membrane/adhesion.h"
#include "membrane/repulsion.h"
#include <cmath>

using namespace softflow;

namespace {

SimulationParams base(int nx, int ny, Real tau, Real gap, bool periodic_y) {
    SimulationParams p;
    p.nx = nx; p.ny = ny;
    p.fluid.tau = tau;
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.periodic_y = periodic_y;
    p.quasi2d.enabled = true;
    p.quasi2d.gap = gap;
    p.output_dir = "/tmp/sf_v20_q2d";
    p.output_interval = 0; p.probe_dump_every = 0; p.stats_dump_every = 0;
    p.enable_profiling = false;
    p.enable_stability_checks = false;
    p.rng_seed = 1;
    return p;
}

MembraneParams disc(Real H, Real h1, Real h2) {
    MembraneParams mp;
    mp.model = MembraneModel::HOOKEAN;
    mp.k_stretch = 0.02;
    mp.k_bend = 0.05;
    mp.k_area = 0.5;
    mp.q2d.thickness = H - h1 - h2;
    mp.q2d.film_bottom = h1;
    mp.q2d.film_top = h2;
    return mp;
}

// Exact free-disc speed, R >> H (docs/quasi2d.md eq. 8).
Real speedRatio(Real H, Real h1, Real h2) {
    const Real b = H - h1 - h2, z = h1 * h2 / (h1 + h2), d = 0.5 * (H + b);
    return 24.0 * H * z * d / (H * H * H + 12.0 * z * d * d + h1 * h1 * h1 + h2 * h2 * h2);
}

}  // namespace

TEST_CASE("quasi-2D: Darcy flow u = F h^2 / (12 mu) for any tau and collision model") {
    for (int model = 0; model < 2; ++model)
        for (Real tau : {0.7, 1.3})
            for (Real h : {3.0, 8.0}) {
                auto p = base(8, 8, tau, h, true);
                p.fluid.collision_model = model ? CollisionModel::MRT : CollisionModel::BGK;
                p.fluid.body_force_x = 1e-6;
                Simulation sim(p);
                sim.initialize();
                const Real nu = (tau - 0.5) / 3.0;
                const Real kappa = 12.0 * nu / (h * h);
                const int steps = static_cast<int>(40.0 / kappa) + 200;
                for (int t = 0; t < steps; ++t) sim.step();
                const Real u = sim.lbmSolver().field().getUx(3, 3);
                const Real uD = p.fluid.body_force_x / kappa;
                INFO("model " << model << " tau " << tau << " h " << h << " u " << u << " uD " << uD);
                CHECK(std::abs(u - uD) / uD < 1e-6);
            }
}

TEST_CASE("quasi-2D: Brinkman channel profile with side walls") {
    const Real h = 10.0, tau = 0.8;
    const int ny = 42;
    auto p = base(4, ny, tau, h, false);
    p.fluid.collision_model = CollisionModel::MRT;   // magic Lambda: wall exactly half-way
    p.fluid.body_force_x = 1e-6;
    p.quasi2d.gap_inertia = false;
    Simulation sim(p);
    sim.initialize();
    const Real nu = (tau - 0.5) / 3.0;
    const Real kappa = 12.0 * nu / (h * h);
    for (int t = 0; t < 20000; ++t) sim.step();
    const Real uD = p.fluid.body_force_x / kappa;
    const Real k = std::sqrt(12.0) / h;
    const Real W = ny - 2.0, yc = 0.5 + 0.5 * W;
    Real worst = 0.0;
    for (int y = 1; y < ny - 1; ++y) {
        const Real ya = static_cast<Real>(y) - yc;
        const Real ua = uD * (1.0 - std::cosh(k * ya) / std::cosh(0.5 * k * W));
        worst = std::max(worst, std::abs(sim.lbmSolver().field().getUx(1, y) - ua) / uD);
    }
    MESSAGE("Brinkman channel: max |u - u_analytic| / u_Darcy = " << worst);
    CHECK(worst < 0.01);
}

TEST_CASE("quasi-2D: spin-down decays at kappa and stays stable for kappa >> 1") {
    for (Real h : {20.0, 0.8}) {               // kappa = 0.003 and 1.9
        auto p = base(6, 6, 0.8, h, true);
        p.quasi2d.gap_inertia = false;
        Simulation sim(p);
        sim.initialize();
        sim.setFluidRegion(0, 0, 6, 6, 1.0, 0.01, 0.0);
        const Real nu = 0.1, kappa = 12.0 * nu / (h * h);
        const int T = (kappa < 0.1) ? 200 : 20;
        Real prev = 0.01;
        bool monotone = true;
        for (int t = 0; t < T; ++t) {
            sim.step();
            const Real u = sim.lbmSolver().field().getUx(2, 2);
            if (!(u < prev + 1e-15) || u < -1e-12) monotone = false;
            prev = u;
        }
        const Real u = sim.lbmSolver().field().getUx(2, 2);
        INFO("h " << h << " kappa " << kappa << " u(T)/u0 " << u / 0.01 << " exp(-kappa T) " << std::exp(-kappa * T));
        CHECK(monotone);
        if (kappa < 0.1) CHECK(std::abs(u / 0.01 - std::exp(-kappa * T)) < 1e-3);
    }
}

TEST_CASE("quasi-2D columns: lubrication numbers and limits") {
    const Real H = 12.0, nu = 1.0 / 6.0;
    Quasi2DParticleParams q;
    q.thickness = 6.0;                                 // symmetric films of 3
    auto c = Quasi2DColumns::columnFor(q, H, nu, 1.0, 0.0);
    CHECK(c.active);
    CHECK(c.h1 == doctest::Approx(3.0));
    CHECK(c.d_eff == doctest::Approx(9.0));
    // D = d_eff + (h1^3 + h2^3)/(12 z d_eff) = 9 + 54 / (12 * 1.5 * 9)
    CHECK(c.depth == doctest::Approx(9.0 + 54.0 / 162.0));
    CHECK(c.velocity_scale == doctest::Approx(H / c.depth));
    CHECK(c.kappa_in == doctest::Approx(nu * H / (1.5 * 9.0 * c.depth)));
    CHECK(c.buoyancy_scale == doctest::Approx(6.0 / c.depth));
    // Free-disc speed limits: a vanishing sheet at mid-gap moves at 3/2 u_inf.
    CHECK(speedRatio(H, 6.0 - 1e-9, 6.0 - 1e-9) == doctest::Approx(1.5).epsilon(1e-6));
    CHECK(speedRatio(H, 1e-4, 1e-4) < 1e-3);
    // Asymmetric films and errors
    q.film_bottom = 1.0;
    c = Quasi2DColumns::columnFor(q, H, nu, 1.0, 0.0);
    CHECK(c.h2 == doctest::Approx(5.0));
    q.thickness = 13.0;
    CHECK_THROWS(Quasi2DColumns::columnFor(q, H, nu, 1.0, 0.0));
    // Bretherton films
    Quasi2DParticleParams d;
    d.film_model = 1;
    d.surface_tension = 0.01;
    const Real U = 1e-3, mu = nu;
    c = Quasi2DColumns::columnFor(d, H, nu, 1.0, U);
    const Real hB = 0.643 * 0.5 * H * std::pow(3.0 * mu * U / 0.01, 2.0 / 3.0);
    CHECK(c.h1 == doctest::Approx(hB));
    CHECK(c.b == doctest::Approx(H - 2.0 * hB));
    // Legacy: no thickness -> inactive
    CHECK_FALSE(Quasi2DColumns::columnFor(Quasi2DParticleParams{}, H, nu, 1.0, 0.0).active);
}

TEST_CASE("quasi-2D columns: free disc matches the 3D thin-slab reference") {
    // Periodic box L = 72, R_eff = 11.9416 (the voxel disc of the 3D run),
    // H = 12, films 3 / 3, tau = 1, body force 1e-6. 3D reference speed
    // (validation/v20_thinslab, slab3d, run R12_f3_3): 8.8799e-5.
    auto p = base(72, 72, 1.0, 12.0, true);
    p.fluid.collision_model = CollisionModel::MRT;
    p.fluid.body_force_x = 1e-6;
    p.quasi2d.gap_inertia = false;
    Simulation sim(p);
    sim.addCapsule(Vec2d{35.5, 35.5}, 11.941643, 0, disc(12.0, 3.0, 3.0), 0);
    sim.initialize();
    for (int t = 0; t < 6000; ++t) sim.step();
    Real U = 0.0;
    const auto& cap = sim.capsules()[0];
    for (int k = 0; k < cap.numNodes(); ++k) U += cap.nodeVelocity(k).x;
    U /= cap.numNodes();
    MESSAGE("free disc: U = " << U << ", 3D reference 8.8799e-5, R >> H theory "
            << speedRatio(12.0, 3.0, 3.0) * 7.2e-5);
    CHECK(std::abs(U / 8.8799e-5 - 1.0) < 0.01);
    CHECK(sim.capsules()[0].q2dActive());
    const auto g = sim.dimensionlessGroups();
    CHECK(g.q2d_beta == doctest::Approx(0.5));
    CHECK(g.q2d_speed_ratio == doctest::Approx(speedRatio(12.0, 3.0, 3.0)));
}

TEST_CASE("quasi-2D columns: moduli mapping, buoyancy and legacy capsules") {
    auto p = base(64, 64, 1.0, 12.0, true);
    Simulation sim(p);
    auto mp = disc(12.0, 1.5, 1.5);       // b = 9
    mp.q2d.faces = true;
    sim.addCapsule(Vec2d{20.0, 32.0}, 8.0, 0, mp, 0);
    MembraneParams legacy;
    legacy.k_stretch = 0.02;
    sim.addCapsule(Vec2d{46.0, 32.0}, 8.0, 0, legacy, 1);
    sim.initialize();
    sim.step();
    const auto& c0 = sim.capsules()[0];
    const auto& c1 = sim.capsules()[1];
    const Real D = c0.q2dDepth();
    CHECK(c0.kStretch() == doctest::Approx(0.02 * (9.0 + 2.0 * c0.effectiveRadius()) / D));
    CHECK(c0.kBend() == doctest::Approx(0.05 * 9.0 / D));
    CHECK(c0.q2dBuoyancyScale() == doctest::Approx(9.0 / D));
    CHECK_FALSE(c1.q2dActive());
    CHECK(c1.kStretch() == doctest::Approx(0.02));
}

TEST_CASE("quasi-2D off reproduces the 2D solver bit for bit") {
    // Same set-up with the quasi-2D block present but disabled, and with
    // 3D particle parameters that must be ignored in 2D.
    auto mk = [](bool with_q2d_fields) {
        auto p = base(60, 40, 0.8, 8.0, false);
        p.quasi2d.enabled = false;
        p.fluid.body_force_x = 1e-5;
        Simulation sim(p);
        MembraneParams mp;
        mp.k_stretch = 0.05;
        if (with_q2d_fields) { mp.q2d.thickness = 4.0; mp.q2d.film_bottom = 2.0; }
        sim.addCapsule(Vec2d{20.0, 20.0}, 6.0, 0, mp, 0);
        sim.initialize();
        for (int t = 0; t < 500; ++t) sim.step();
        return sim.stateHash();
    };
    CHECK(mk(false) == mk(true));
}

TEST_CASE("quasi-2D columns: checkpoint restart is bit-exact, fixed and Bretherton films") {
    // The column state is rebuilt from the saved capsules at the first step,
    // so a v5 checkpoint restarts a quasi-2D run exactly.
    auto mk = [](Simulation*& out) {
        auto p = base(64, 48, 1.0, 10.0, true);
        p.fluid.body_force_x = 2e-6;
        p.output_dir = "/tmp/sf_v20_q2d_restart";
        out = new Simulation(p);
        auto a = disc(10.0, 1.0, 1.0);
        auto b = disc(10.0, 1.0, 3.0);
        b.density = 1.2;
        out->addCapsule(Vec2d{18.0, 24.0}, 7.0, 0, a, 0);
        out->addCapsule(Vec2d{44.0, 24.0}, 7.0, 0, b, 1);
        auto c = disc(10.0, 1.0, 1.0);
        c.q2d.film_model = 1;
        c.q2d.surface_tension = 0.05;
        out->addCapsule(Vec2d{30.0, 10.0}, 5.0, 0, c, 2);
        out->initialize();
    };
    Simulation* s1 = nullptr;
    mk(s1);
    for (int t = 0; t < 400; ++t) s1->step();
    const std::string ck = "/tmp/sf_v20_q2d_restart.chk";
    REQUIRE(Checkpoint::save(*s1, ck));
    for (int t = 0; t < 400; ++t) s1->step();
    const auto h1 = s1->stateHash();
    const Real k1 = s1->capsules()[0].kStretch();
    Simulation* s2 = nullptr;
    mk(s2);
    REQUIRE(Checkpoint::load(*s2, ck));
    s2->step();
    CHECK(s2->capsules()[1].q2dActive());
    CHECK(s2->capsules()[1].q2dFilmTop() == doctest::Approx(3.0));
    CHECK(s2->capsules()[2].q2dFilmTop() == doctest::Approx(s1->capsules()[2].q2dFilmTop()).epsilon(0.05));
    for (int t = 1; t < 400; ++t) s2->step();
    CHECK(s2->capsules()[0].kStretch() == doctest::Approx(k1));   // moduli not mapped twice
    CHECK(s2->stateHash() == h1);
    delete s1;
    delete s2;
}

TEST_CASE("quasi-2D columns: films raised to film_min keep h1 + b + h2 = H") {
    Quasi2DParticleParams q;
    q.thickness = 12.0;              // fills the gap: films 0 -> film_min
    const auto c = Quasi2DColumns::columnFor(q, 12.0, 0.1, 1.0, 0.0);
    CHECK(c.h1 == doctest::Approx(q.film_min));
    CHECK(c.h2 == doctest::Approx(q.film_min));
    CHECK(c.h1 + c.b + c.h2 == doctest::Approx(12.0));
    q.film_min = 7.0;                // two films of 7 do not fit in 12
    CHECK_THROWS_AS(Quasi2DColumns::columnFor(q, 12.0, 0.1, 1.0, 0.0), std::invalid_argument);
    Quasi2DParticleParams d;
    d.film_model = 1; d.surface_tension = 0.05; d.film_min = 4.0;   // > H/4
    CHECK_THROWS_AS(Quasi2DColumns::columnFor(d, 12.0, 0.1, 1.0, 1e-3), std::invalid_argument);
}

// ── External forces on 3D columns: F_lattice = F_3D / D ─────────────────
namespace {

Vec2d netForce(const Capsule& c) {
    Vec2d F{0.0, 0.0};
    for (int k = 0; k < c.numNodes(); ++k) F += c.nodeForce(k);
    return F;
}

// Two capsules 1.2 apart (in contact) near the bottom wall. The second one
// has other films, so its depth D differs from that of the first.
void addPair(Simulation& sim, bool columns) {
    auto a = disc(12.0, 1.5, 1.5), b = disc(12.0, 3.0, 3.0);
    if (!columns) { a.q2d = Quasi2DParticleParams{}; b.q2d = Quasi2DParticleParams{}; }
    sim.addCapsule(Vec2d{30.0, 8.0}, 6.0, 0, a, 0);
    sim.addCapsule(Vec2d{43.2, 8.0}, 6.0, 0, b, 1);
}

}  // namespace

TEST_CASE("quasi-2D columns: contact forces are 3D forces divided by D") {
    auto p = base(80, 40, 0.8, 12.0, false);
    p.repulsion.epsilon = 0.05;
    p.repulsion.damping_normal = 0.3;
    p.repulsion.friction_coeff = 0.2;
    Simulation sim(p);
    addPair(sim, true);
    sim.initialize();
    sim.step();                                  // configures the columns
    auto& caps = sim.capsules();
    REQUIRE(caps[0].q2dActive());
    REQUIRE(std::abs(caps[0].q2dDepth() - caps[1].q2dDepth()) > 0.5);
    CHECK(caps[0].externalForceScale() == doctest::Approx(1.0 / caps[0].q2dDepth()));

    // The same contacts on plain capsules at the same nodes and velocities.
    CapsuleSystem ref = caps;
    for (int c = 0; c < 2; ++c)
        ref[c].setQ2DColumn(false, 0, 0, 0, 0, 0, 1.0, 0, 0, 1.0);
    for (int c = 0; c < 2; ++c)
        for (int k = 0; k < caps[c].numNodes(); ++k) {
            const Vec2d v{1e-3 * (c == 0 ? 1.0 : -1.0), -2e-3};
            caps[c].setNodeVelocity(k, v); ref[c].setNodeVelocity(k, v);
        }
    auto compare = [&](const char* what) {
        INFO(what);
        for (int c = 0; c < 2; ++c) {
            const Real D = caps[c].q2dDepth();
            Real biggest = 0.0;
            for (int k = 0; k < caps[c].numNodes(); ++k) {
                const Vec2d f = caps[c].nodeForce(k), f3 = ref[c].nodeForce(k);
                CHECK(f.x == doctest::Approx(f3.x / D));
                CHECK(f.y == doctest::Approx(f3.y / D));
                biggest = std::max(biggest, f3.norm());
            }
            CHECK(biggest > 0.0);
        }
    };
    RepulsionForce r1(p.repulsion), r2(p.repulsion);
    caps.clearAllForces(); ref.clearAllForces();
    r1.computeAll(caps, 0.5, 38.5); r2.computeAll(ref, 0.5, 38.5);
    compare("walls and capsule pair");
    // Equal and opposite 3D pair forces: D_a F_a + D_b F_b = 0 along x
    // (the wall friction is removed by comparing without the walls).
    caps.clearAllForces();
    r1.computeAll(caps, -1000.0, 1000.0);
    const Vec2d Fa = netForce(caps[0]) * caps[0].q2dDepth(), Fb = netForce(caps[1]) * caps[1].q2dDepth();
    CHECK(Fa.x < 0.0);
    CHECK(Fa.x + Fb.x == doctest::Approx(0.0).epsilon(1e-9).scale(std::abs(Fa.x)));

    RectObstacle obs(20.0, 15.0, 60.0, 20.0);
    caps.clearAllForces(); ref.clearAllForces();
    r1.computeObstacleRepulsion(caps, obs, 0); r2.computeObstacleRepulsion(ref, obs, 0);
    compare("obstacle");
}

TEST_CASE("quasi-2D columns: bond forces are divided by D, bond kinetics use the 3D force") {
    auto p = base(80, 40, 0.8, 12.0, true);
    p.repulsion.epsilon = 0.0;
    p.adhesion.enabled = true;
    p.adhesion.adhesion_matrix = {{true, true}, {true, true}};
    p.adhesion.k_on = 1e6; p.adhesion.k_off = 0.0;
    p.adhesion.k_bond = 0.02; p.adhesion.d_bond = 3.0;
    Simulation sim(p);
    addPair(sim, true);
    sim.initialize();
    sim.step();
    auto& caps = sim.capsules();
    AdhesionModel* ad = sim.adhesion();
    REQUIRE(ad != nullptr);
    REQUIRE(ad->getNumBonds() > 0);
    for (auto& x : caps[1].positions()) x.x += 0.7;          // stretch the bonds
    caps.clearAllForces();
    ad->update(caps, 1.0, 0.5, 38.5, 80, 80);
    Vec2d F3{0.0, 0.0};
    Real biggest = 0.0;
    for (const auto& b : ad->getBonds()) {
        const Vec2d d = ad->anchorPosition(caps, b.b) - ad->anchorPosition(caps, b.a);
        CHECK(b.current_force == doctest::Approx(std::max(0.0, 0.02 * (d.norm() - b.rest_length))));  // undivided
        F3 += d * (b.current_force / d.norm());
        biggest = std::max(biggest, b.current_force);
    }
    REQUIRE(biggest > 1e-3);
    const Vec2d Fa = netForce(caps[0]) * caps[0].q2dDepth(), Fb = netForce(caps[1]) * caps[1].q2dDepth();
    CHECK(Fa.x == doctest::Approx(F3.x));
    CHECK(Fb.x == doctest::Approx(-F3.x));
}

TEST_CASE("external forces are not scaled in 2D or for capsules without a thickness") {
    for (bool q2d : {false, true}) {
        auto p = base(80, 40, 0.8, 12.0, false);
        p.quasi2d.enabled = q2d;
        Simulation sim(p);
        addPair(sim, false);
        sim.initialize();
        sim.step();
        CHECK(sim.capsules()[0].externalForceScale() == 1.0);
    }
}

// ── Non-Newtonian flow between plates ───────────────────────────────────

TEST_CASE("quasi-2D: power-law flow between plates matches the exact solution") {
    // Exact mean velocity of nu = K gamma^(n-1) between plates H apart:
    //   u = n / (2n + 1) (f / K)^(1/n) (H/2)^((n+1)/n)
    const Real H = 10.0, K = 0.02, u_target = 2e-3;
    for (Real n : {0.5, 0.7, 1.0, 1.3}) {
        const Real f = K * std::pow(u_target * (2.0 * n + 1.0) / n / std::pow(0.5 * H, (n + 1.0) / n), n);
        auto p = base(6, 6, 0.8, H, true);
        p.fluid.non_newtonian_model = NonNewtonianModel::POWER_LAW;
        p.fluid.nn_K = K; p.fluid.nn_n = n;
        p.fluid.nn_tau_min = 0.5001; p.fluid.nn_tau_max = 50.0;
        p.fluid.body_force_x = f;
        Simulation sim(p);
        sim.initialize();
        for (int t = 0; t < 40000; ++t) sim.step();
        const Real u = sim.lbmSolver().field().getUx(3, 3);
        INFO("n " << n << " u " << u << " exact " << u_target);
        CHECK(u == doctest::Approx(u_target).epsilon(1e-4));
    }
    CHECK(LBMSolver::gapShearCoefficient(1.0 + 1.1e-5) == doctest::Approx(LBMSolver::gapShearCoefficient(1.0)).epsilon(1e-4));
    CHECK_THROWS_AS(LBMSolver::gapShearCoefficient(0.0), std::invalid_argument);
}

TEST_CASE("quasi-2D: a Carreau fluid thins with the shear across the gap") {
    // Uniform flow (no in-plane shear): both plateaus must be reached.
    const Real H = 10.0, nu0 = 0.1, nuinf = 0.01;
    auto speed = [&](Real lambda) {
        auto p = base(6, 6, 0.8, H, true);
        p.fluid.non_newtonian_model = NonNewtonianModel::CARREAU;
        p.fluid.nn_nu_0 = nu0; p.fluid.nn_nu_inf = nuinf; p.fluid.nn_lambda = lambda; p.fluid.nn_n = 0.4;
        p.fluid.nn_tau_min = 0.5001; p.fluid.nn_tau_max = 50.0;
        p.fluid.body_force_x = 1e-6;
        Simulation sim(p);
        sim.initialize();
        for (int t = 0; t < 20000; ++t) sim.step();
        return sim.lbmSolver().field().getUx(3, 3) / (1e-6 * H * H / 12.0);   // = 1 / nu
    };
    CHECK(speed(1.0) == doctest::Approx(1.0 / nu0).epsilon(1e-3));
    CHECK(speed(1e12) == doctest::Approx(1.0 / nuinf).epsilon(1e-3));
    // In between, 1 / speed is the Carreau viscosity at the gap shear rate c(n) u / H.
    const Real lam = 1e5, s = speed(lam), u = s * 1e-6 * H * H / 12.0;
    const Real lg = lam * LBMSolver::gapShearCoefficient(0.4) * u / H;
    REQUIRE(lg > 2.0);
    CHECK(1.0 / s == doctest::Approx(nuinf + (nu0 - nuinf) * std::pow(1.0 + lg * lg, (0.4 - 1.0) / 2.0)).epsilon(1e-3));
}
