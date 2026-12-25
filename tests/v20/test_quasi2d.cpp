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
