// v2.0.3: interior viscosity contrast with Newtonian and non-Newtonian
// suspending fluids.
//
// A capsule with viscosity ratio lambda = 5 sits in a quiescent periodic
// channel (tau_out = 0.8, nu_out = 0.1). Inside, the relaxation time must be
// tau_in = 3 lambda nu + 0.5 = 2.0, outside 0.8.
//
// Before v2.0.3 the non-Newtonian update rebuilt tau at every fluid node
// after the viscosity field had set the interior values, so with a power-law
// fluid the interior fell back to the outer value (lambda = 1 in practice).
// With n = 1 and K = nu the power law is Newtonian, so both cases must agree;
// a Carreau fluid at rest checks that the ratio multiplies the local viscosity.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "engine/simulation.h"
#include "lbm/lbm_solver.h"
#include "membrane/capsule_system.h"
#include "core/parameters.h"

#include <cmath>

using namespace softflow;

namespace {

struct TauPair { Real inside, outside; };

TauPair runCase(NonNewtonianModel model, Real nn_K, Real nn_n) {
    SimulationParams p;
    p.nx = 80; p.ny = 60;
    p.fluid.tau = 0.8;
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.body_force_x = 0.0;
    p.fluid.viscosity_contrast = true;
    p.fluid.viscosity_update_interval = 1;
    p.fluid.non_newtonian_model = model;
    p.fluid.nn_K = nn_K;
    p.fluid.nn_n = nn_n;
    p.fluid.nn_tau_max = 10.0;
    p.fluid.nn_nu_0 = 0.1;      // Carreau plateaus (used by the Carreau case)
    p.fluid.nn_nu_inf = 0.01;
    p.fluid.nn_lambda = 1.0;
    p.scalar.enabled = false;
    p.enable_stability_checks = false;
    p.metrics_interval = 0;
    p.vtk_dump_every = p.csv_dump_every = p.probe_dump_every = p.stats_dump_every = 0;
    p.rng_seed = 1;
    p.output_dir = "/tmp/softflow_vv_viscosity_contrast";

    Simulation sim(p);
    sim.initialize();
    MembraneParams mp;
    mp.model = MembraneModel::SKALAK;
    mp.G_s = 0.01;
    mp.viscosity_ratio = 5.0;
    sim.capsules().addCapsule(Vec2d{40.0, 30.0}, 8.0, Capsule::computeOptimalNodes(8.0), mp, 0);
    for (int s = 0; s < 3; ++s) sim.step();

    const Real* tau = sim.lbmSolver().tauLocalData();
    REQUIRE(tau != nullptr);
    return {tau[30 * p.nx + 40], tau[5 * p.nx + 5]};
}

} // namespace

TEST_CASE("viscosity contrast: Newtonian suspending fluid") {
    const TauPair t = runCase(NonNewtonianModel::NONE, 0.1, 1.0);
    CHECK(t.inside == doctest::Approx(2.0).epsilon(1e-12));
    CHECK(t.outside == doctest::Approx(0.8).epsilon(1e-12));
}

TEST_CASE("viscosity contrast survives a non-Newtonian suspending fluid") {
    // Power law with n = 1, K = nu: Newtonian, so the same tau as above.
    const TauPair t = runCase(NonNewtonianModel::POWER_LAW, 0.1, 1.0);
    CHECK(t.inside == doctest::Approx(2.0).epsilon(1e-9));
    CHECK(t.outside == doctest::Approx(0.8).epsilon(1e-9));
}

TEST_CASE("Carreau fluid at rest: the ratio multiplies the local viscosity") {
    // Shear-thinning Carreau fluid (n = 0.5) at rest: the local viscosity is
    // the zero-shear plateau nu_0 = 0.1 everywhere, and lambda = 5 inside.
    const TauPair t = runCase(NonNewtonianModel::CARREAU, 0.1, 0.5);
    INFO("tau inside " << t.inside << ", outside " << t.outside);
    CHECK(t.inside == doctest::Approx(2.0).epsilon(1e-4));
    CHECK(t.outside == doctest::Approx(0.8).epsilon(1e-4));
}
