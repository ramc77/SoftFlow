// v1.2 fix 9: with the TRT magic parameter Lambda = 3/16 on the MRT odd
// modes, the half-way bounce-back wall sits exactly half-way for Poiseuille
// flow at ANY tau; with the v1.1 fixed s_q = 1.4 the wall (and hence the
// effective throat width) moves with tau.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "lbm/lbm_solver.h"
#include <cmath>

using namespace softflow;

namespace {
/// Relative error of the centre-line velocity of body-force Poiseuille flow.
Real poiseuilleError(Real tau, Real lambda, int ny = 17) {
    SimulationParams p;
    p.nx = 4; p.ny = ny;
    p.fluid.tau = tau;
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.collision_model = CollisionModel::MRT;
    p.fluid.mrt_lambda = lambda;
    p.fluid.mrt_sq = 1.4;
    const Real g = 1e-6;
    LBMSolver s(p);
    s.initialize();
    const Real nu = (tau - 0.5) / 3.0;
    const Real H = ny - 2.0;                  // walls half-way: y = 0.5 and ny - 1.5
    const Real umax = g * H * H / (8.0 * nu);
    const int steps = static_cast<int>(8.0 * H * H / nu) + 2000;
    for (int t = 0; t < steps; ++t) {
        auto& f = s.field();
        f.clearForces();
        for (int n = 0; n < f.size(); ++n) if (f.cellTypeData()[n] == CellType::FLUID) f.FxData()[n] = g;
        f.computeMacroscopic();
        s.step();
    }
    // Centre line between y = 0.5 and ny - 1.5 -> (ny - 1)/2 (on a node for odd ny)
    const int yc = (ny - 1) / 2;
    return std::abs(s.field().getUx(1, yc) - umax) / umax;
}
}  // namespace

TEST_CASE("MRT: magic Lambda makes the wall position tau-independent") {
    const Real e1 = poiseuilleError(0.6, 3.0 / 16.0);
    const Real e2 = poiseuilleError(1.5, 3.0 / 16.0);
    MESSAGE("Lambda=3/16: err(tau=0.6) = " << e1 << ", err(tau=1.5) = " << e2);
    CHECK(e1 < 2e-3);
    CHECK(e2 < 2e-3);
}

TEST_CASE("MRT: v1.1 fixed s_q gives a tau-dependent error") {
    const Real e1 = poiseuilleError(0.6, 0.0);
    const Real e2 = poiseuilleError(1.5, 0.0);
    MESSAGE("fixed s_q = 1.4: err(tau=0.6) = " << e1 << ", err(tau=1.5) = " << e2);
    CHECK(std::max(e1, e2) > 3.0 * poiseuilleError(1.5, 3.0 / 16.0));
}
