// V&V: scalar positivity (SoftFlow 2.0.1)
//
// With omega = 1/tau_s > 1 (D < 1/6) the BGK collision of the scalar
// over-relaxes, and at a sharp front a population, and then C, can fall
// below zero (a one-node pulse at D = 0.01 reached about -8 % of its height
// in 2.0).  collideNonNegative limits the update only where it would go
// negative and keeps sum_q g = C, so mass is conserved without clipping.
//
// Checks:
//   1. a unit pulse at D = 0.01 and D = 0.002 stays non-negative and its
//      mass is conserved to round-off;
//   2. the variance of a smooth pulse still grows as 2Dt at small D;
//   3. a pulse advected at cell Peclet number |u|/D = 1.5 stays
//      non-negative.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "engine/simulation.h"
#include "lbm/advection_diffusion.h"
#include "lbm/lattice_field.h"

#include <algorithm>
#include <cmath>
#include <string>

using namespace softflow;

namespace {

SimulationParams baseParams(int nx, int ny, Real D, bool open_x) {
    SimulationParams p;
    p.nx = nx;
    p.ny = ny;
    p.dt = 1.0;
    p.fluid.tau = 0.8;
    p.fluid.boundary_type = open_x ? BoundaryType::INLET_OUTLET : BoundaryType::PERIODIC;
    p.fluid.inlet_velocity = 0.0;
    p.fluid.periodic_y = false;
    p.fluid.collision_model = CollisionModel::BGK;
    p.scalar.enabled = true;
    p.scalar.n_species = 1;
    p.scalar.diffusivity = {D};
    p.scalar.inlet_concentration = {0.0};
    p.scalar.periodic_y = false;
    p.enable_stability_checks = false;
    p.enable_profiling = false;
    p.metrics_interval = 0;
    p.vtk_dump_every = p.csv_dump_every = p.probe_dump_every = p.stats_dump_every = 0;
    p.output_dir = "/tmp/softflow_vv_positivity";
    return p;
}

Real minFluidC(Simulation& sim, int nx, int ny) {
    const auto& f = sim.lbmSolver().field();
    const Real* C = sim.advectionDiffusion()->concentrationData(0);
    Real m = 1e300;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            if (f.cellType(x, y) != CellType::SOLID) m = std::min(m, C[y * nx + x]);
    return m;
}

Real fluidMass(Simulation& sim, int nx, int ny) {
    const auto& f = sim.lbmSolver().field();
    const Real* C = sim.advectionDiffusion()->concentrationData(0);
    Real m = 0.0;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x)
            if (f.cellType(x, y) != CellType::SOLID) m += C[y * nx + x];
    return m;
}

}  // namespace

TEST_CASE("Unit pulse stays non-negative at small diffusivity") {
    for (Real D : {0.01, 0.002}) {
        const int nx = 32, ny = 24;
        SimulationParams p = baseParams(nx, ny, D, false);
        Simulation sim(p);
        sim.initialize();
        auto* ad = sim.advectionDiffusion();
        REQUIRE(ad != nullptr);
        ad->setPoint(16, 12, 1.0, 0);
        const Real m0 = fluidMass(sim, nx, ny);

        Real cmin = 0.0;
        for (int s = 0; s < 100; ++s) {
            sim.step();
            cmin = std::min(cmin, minFluidC(sim, nx, ny));
        }
        const Real m = fluidMass(sim, nx, ny);
        INFO("D = " << D << ", min C over 100 steps = " << cmin << ", mass drift = " << m - m0);
        CHECK(cmin >= -1e-14);
        CHECK(std::abs(m - m0) < 1e-12);
    }
}

TEST_CASE("Small-D variance still grows as 2Dt") {
    const int nx = 256, ny = 8;
    const Real D = 0.005;
    SimulationParams p = baseParams(nx, ny, D, false);
    p.fluid.periodic_y = true;
    p.scalar.periodic_y = true;
    Simulation sim(p);
    sim.initialize();
    auto* ad = sim.advectionDiffusion();
    const Real sigma0 = 6.0, x0 = nx / 2.0;
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            const Real dx = x - x0;
            ad->setPoint(x, y, std::exp(-dx * dx / (2.0 * sigma0 * sigma0)), 0);
        }
    const int n_steps = 4000;
    for (int s = 0; s < n_steps; ++s) sim.step();
    const Real* C = ad->concentrationData(0);
    Real mass = 0, mean = 0, var = 0;
    for (int x = 0; x < nx; ++x) { mass += C[x]; mean += C[x] * x; }
    mean /= mass;
    for (int x = 0; x < nx; ++x) var += C[x] * (x - mean) * (x - mean);
    var /= mass;
    const Real expected = sigma0 * sigma0 + 2.0 * D * n_steps;
    INFO("sigma^2 measured = " << var << ", expected = " << expected);
    CHECK(std::abs(var - expected) / expected < 0.02);
}

TEST_CASE("Advected pulse stays non-negative at cell Peclet <= 2") {
    // Uniform flow by body force in a periodic box (no walls).
    const int nx = 64, ny = 16;
    const Real D = 0.01;
    SimulationParams p = baseParams(nx, ny, D, false);
    p.fluid.periodic_y = true;
    p.scalar.periodic_y = true;
    Simulation sim(p);
    sim.initialize();
    auto* ad = sim.advectionDiffusion();
    // Impose a uniform velocity u = 0.015 (cell Peclet 1.5) on the fluid.
    auto& f = sim.lbmSolver().field();
    const Real u0 = 0.015;
    f.setEquilibrium(1.0, u0, 0.0);
    ad->setPoint(20, 8, 1.0, 0);
    Real cmin = 0.0;
    for (int s = 0; s < 200; ++s) {
        sim.step();
        cmin = std::min(cmin, minFluidC(sim, nx, ny));
    }
    INFO("min C = " << cmin);
    CHECK(cmin >= -1e-14);
    CHECK(std::abs(fluidMass(sim, nx, ny) - 1.0) < 1e-12);
}

