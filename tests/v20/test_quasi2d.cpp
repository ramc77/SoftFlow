// v2.0 quasi-2D (gap-averaged Brinkman / Hele-Shaw) verification.
//  1. Darcy: uniform forcing, no side walls -> u = F h^2 / (12 mu).
//  2. Brinkman channel: profile u(y) = U_D [1 - cosh(k y')/cosh(k W/2)], k = sqrt(12)/h.
//  3. Spin-down: free decay at rate kappa = 12 nu / h^2; stable for kappa >> 1.
//  4. Particle-plate films slow a capsule down relative to the fluid.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "engine/simulation.h"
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

TEST_CASE("quasi-2D: particle-plate films make a capsule lag the fluid") {
    auto run = [](Real film) {
        auto p = base(120, 40, 0.8, 8.0, true);
        p.fluid.body_force_x = 2e-6;
        p.quasi2d.plate_film = film;
        Simulation sim(p);
        MembraneParams mp;
        mp.model = MembraneModel::SKALAK;
        mp.G_s = 0.05;
        sim.addCapsule(Vec2d{30.0, 20.0}, 6.0, 0, mp, 0);
        sim.initialize();
        for (int t = 0; t < 3000; ++t) sim.step();
        const Real x0 = sim.capsules()[0].centroid().x;
        for (int t = 0; t < 2000; ++t) sim.step();
        const Real dx = sim.capsules()[0].centroid().x - x0;
        const Real uf = sim.lbmSolver().field().getUx(100, 5);
        return std::pair<Real, Real>{dx / 2000.0, uf};
    };
    auto [u0, uf0] = run(0.0);
    auto [u1, uf1] = run(0.5);
    MESSAGE("no film: U_p/U_f = " << u0 / uf0 << "; film 0.5: U_p/U_f = " << u1 / uf1);
    CHECK(std::abs(u0 / uf0 - 1.0) < 0.05);   // force-free disc moves with the Darcy flow
    CHECK(u1 / uf1 < 0.9 * (u0 / uf0));
}
