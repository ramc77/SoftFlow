// SoftFlow 3.0 stage 5: options of the 3D fluid.
//
//   1. MRT (orthogonal moments by Gram-Schmidt, d'Humieres et al., Phil.
//      Trans. R. Soc. A 360, 437, 2002): with every rate equal to 1/tau it is
//      BGK to round-off, on D3Q19 and D3Q27.
//   2. MRT with the odd moments at the TRT magic parameter Lambda = 3/16
//      (Ginzburg et al. 2008) puts bounce-back walls exactly half-way for
//      every tau: Poiseuille flow to 1e-6 where BGK is off by up to 2.5%.
//   3. Gravity on the fluid (F = rho g): a closed column settles to the
//      lattice's hydrostatic profile d ln(rho)/dz = g / c_s^2 with no flow;
//      at rho = 1 it drives the same channel flow as a body force.
//   4. A density (pressure) inlet: Poiseuille flow from the pressure drop
//      (rho_in - rho_out) c_s^2 between the two planes.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/fluid.h"

#include <cmath>
#include <cstdio>

using namespace softflow;
using namespace softflow::nd;

namespace {
template <class L>
Real maxDiffMRTvsBGK(Real tau) {
    LBFluidParams p;
    p.nx = 12; p.ny = 10; p.nz = 8; p.tau = tau;
    p.body_force = {1e-5, 2e-6, 0};
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    LBFluidParams q = p;
    q.collision = LBCollision::MRT;
    q.mrt_s_bulk = q.mrt_s_ghost = 1.0 / tau;
    q.mrt_lambda = (tau - 0.5) * (tau - 0.5);   // odd rate 1/tau too
    LBFluid<L> a(p), b(q);
    a.initialize({0.01, 0.0, 0.003});
    b.initialize({0.01, 0.0, 0.003});
    for (int t = 0; t < 200; ++t) { a.step(); b.step(); }
    Real d = 0.0;
    for (size_t i = 0; i < a.distributions().size(); ++i)
        d = std::max(d, std::abs(a.distributions()[i] - b.distributions()[i]));
    return d;
}

template <class L>
Real poiseuilleError(LBCollision col, Real tau) {
    LBFluidParams p;
    p.nx = 2; p.ny = 21; p.nz = 2; p.tau = tau; p.collision = col;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    const Real F = 1e-6, H = 21.0, nu = (tau - 0.5) / 3.0;
    p.body_force = {F, 0, 0};
    LBFluid<L> f(p);
    f.initialize();
    const int steps = static_cast<int>(40.0 * H * H / nu / 21.0) + 2000;
    for (int t = 0; t < steps; ++t) f.step();
    Real err = 0.0;
    for (int y = 0; y < 21; ++y) {
        const Real yy = y + 0.5, ex = F / (2 * nu) * yy * (H - yy);
        err = std::max(err, std::abs(f.velocity(0)[static_cast<size_t>(2 * y)] - ex));
    }
    return err / (F * H * H / (8 * nu));
}
}  // namespace

TEST_CASE("MRT with every rate 1/tau is BGK") {
    const Real d19 = maxDiffMRTvsBGK<D3Q19Lattice>(0.9), d27 = maxDiffMRTvsBGK<D3Q27Lattice>(0.9);
    printf("MRT(all 1/tau) - BGK: D3Q19 %.1e, D3Q27 %.1e\n", d19, d27);
    CHECK(d19 < 1e-14);
    CHECK(d27 < 1e-14);
}

TEST_CASE("MRT puts walls half-way for every tau") {
    for (Real tau : {0.6, 1.0, 2.0}) {
        const Real bgk = poiseuilleError<D3Q19Lattice>(LBCollision::BGK, tau);
        const Real m19 = poiseuilleError<D3Q19Lattice>(LBCollision::MRT, tau);
        const Real m27 = poiseuilleError<D3Q27Lattice>(LBCollision::MRT, tau);
        printf("tau %.1f: Poiseuille error BGK %.2e, MRT D3Q19 %.2e, MRT D3Q27 %.2e\n", tau, bgk, m19, m27);
        CHECK(m19 < 1e-6);
        CHECK(m27 < 1e-6);
    }
    CHECK(poiseuilleError<D3Q19Lattice>(LBCollision::BGK, 2.0) > 1e-2);   // what MRT fixes
}

TEST_CASE("gravity on the fluid: hydrostatic column and channel flow") {
    {
        LBFluidParams p;
        p.nx = 2; p.ny = 2; p.nz = 40; p.tau = 1.0; p.collision = LBCollision::MRT;
        p.gravity = {0, 0, -1e-4};
        p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL};
        LBFluid<D3Q19Lattice> f(p);
        f.initialize();
        for (int t = 0; t < 30000; ++t) f.step();
        Real umax = 0.0;
        for (int a = 0; a < 3; ++a)
            for (Real v : f.velocity(a)) umax = std::max(umax, std::abs(v));
        const auto& r = f.density();
        const Real slope = (std::log(r[4 * 30]) - std::log(r[4 * 10])) / 20.0;
        printf("hydrostatic: d ln(rho)/dz %.8e (g/cs2 = -3e-4), |u| max %.1e\n", slope, umax);
        CHECK(slope == doctest::Approx(-3e-4).epsilon(1e-6));
        CHECK(umax < 1e-12);
        printf("hydrostatic: mass change %.2e\n", f.totalMass() - 160.0);
        CHECK(std::abs(f.totalMass() - 160.0) < 1e-9);
    }
    {
        LBFluidParams p;
        p.nx = 2; p.ny = 21; p.nz = 2; p.tau = 0.8;
        p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
        LBFluidParams q = p;
        p.gravity = {1e-6, 0, 0};
        q.body_force = {1e-6, 0, 0};
        LBFluid<D3Q19Lattice> a(p), b(q);
        a.initialize();
        b.initialize();
        for (int t = 0; t < 20000; ++t) { a.step(); b.step(); }
        Real d = 0.0, m = 0.0;
        for (size_t i = 0; i < a.velocity(0).size(); ++i) {
            d = std::max(d, std::abs(a.velocity(0)[i] - b.velocity(0)[i]));
            m = std::max(m, b.velocity(0)[i]);
        }
        printf("gravity vs body force at rho = 1: %.1e relative\n", d / m);
        CHECK(d / m < 1e-10);
    }
}

TEST_CASE("density inlet drives Poiseuille flow") {
    for (LBCollision col : {LBCollision::BGK, LBCollision::MRT}) {
        LBFluidParams p;
        p.nx = 81; p.ny = 21; p.nz = 2; p.tau = 0.8; p.collision = col;
        p.faces = {LBFace::PRESSURE, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
        p.inlet_density = 1.002;
        p.outlet_density = 1.0;
        LBFluid<D3Q19Lattice> f(p);
        f.initialize();
        for (int t = 0; t < 30000; ++t) f.step();
        const Real nu = 0.1, H = 21.0, G = 0.002 / 3.0 / 80.0, ex = G * H * H / (8 * 1.001 * nu);
        const Real u = f.velocity(0)[static_cast<size_t>(40 + 81 * 10)];
        printf("density inlet (%s): centre velocity / Poiseuille %.5f, flux in / out %.9f\n",
               col == LBCollision::MRT ? "MRT" : "BGK", u / ex, f.massFluxX(1) / f.massFluxX(79));
        CHECK(u / ex == doctest::Approx(1.0).epsilon(col == LBCollision::MRT ? 1e-3 : 3e-3));
        CHECK(f.massFluxX(1) / f.massFluxX(79) == doctest::Approx(1.0).epsilon(1e-9));
        CHECK(f.density()[81 * 10] == doctest::Approx(1.002).epsilon(1e-12));
    }
}
