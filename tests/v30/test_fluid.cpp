// SoftFlow 3.0: verification of the lattice Boltzmann fluid (src/nd/fluid.h),
// one code for 2D and 3D lattices.
//
//   1. Poiseuille flow in a square duct against the series solution
//      (White, Viscous Fluid Flow, eq. 3-48), grid convergence N = 8..64.
//   2. 3D Taylor-Green vortices in all three planes: viscous decay rate.
//   3. Velocity inlet / pressure outlet duct: mass flux equal in every
//      cross-section, developed profile against the series solution.
//   4. Power-law slit flow against the analytic profile; Carreau with
//      lambda = 0 equals the Newtonian solver.
//   5. Couette flow between moving walls (exact for half-way bounce-back).
//   6. Mass conservation, solid mask = face walls, D3Q27 = D3Q19 physics,
//      same bits for any OpenMP thread count.
//   7. The same code on D2Q9: plane Poiseuille is exact with TRT, and a 2D
//      Newtonian channel with an obstacle and open planes gives the same
//      flow on D2Q9 as on a one-node-thick D3Q19 slab (the slab reduces to
//      D2Q9), and a power-law one agrees to 0.1%.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/fluid.h"

#include <cmath>
#include <cstdio>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace softflow;
using namespace softflow::nd;

namespace {

/// Series solution for a square duct of side W (|y|, |z| < W/2), force
/// density g, dynamic viscosity mu.
Real ductExact(Real y, Real z, Real W, Real g, Real mu) {
    const Real a = 0.5 * W;
    Real s = 0.0;
    for (int n = 1; n < 400; n += 2) {
        const Real k = n * PI / (2.0 * a);
        const Real sign = ((n - 1) / 2) % 2 == 0 ? 1.0 : -1.0;
        // cosh(kz)/cosh(ka) written to avoid overflow
        const Real ratio = std::exp(k * (std::abs(z) - a)) * (1.0 + std::exp(-2.0 * k * std::abs(z))) /
                           (1.0 + std::exp(-2.0 * k * a));
        s += sign / (n * n * n) * (1.0 - ratio) * std::cos(k * y);
    }
    return 16.0 * a * a * g / (mu * PI * PI * PI) * s;
}

LBFluidParams ductParams(Index N, Real tau, LBCollision col) {
    LBFluidParams p;
    p.nx = 1; p.ny = N; p.nz = N;
    p.tau = tau;
    p.collision = col;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.body_force = {1e-6, 0.0, 0.0};
    return p;
}

template <class L>
Real runToSteady(LBFluid<L>& f, Index probe, std::int64_t max_steps, Real tol = 1e-10) {
    Real last = 0.0;
    for (std::int64_t s = 0; s < max_steps; s += 200) {
        f.run(200);
        const Real now = f.velocity(0)[probe];
        if (s > 0 && std::abs(now - last) <= tol * std::abs(now)) return now;
        last = now;
    }
    return last;
}

template <class L>
Real ductError(Index N, Real tau, LBCollision col) {
    LBFluid<L> f(ductParams(N, tau, col));
    f.initialize();
    const auto& g = f.grid();
    runToSteady(f, g.index({{0, N / 2, N / 2}}), 400000);
    const Real mu = f.params().rho0 * (tau - 0.5) / 3.0;
    Real e2 = 0.0, r2 = 0.0;
    for (Index z = 0; z < N; ++z)
        for (Index y = 0; y < N; ++y) {
            const Real yy = y + 0.5 - 0.5 * N, zz = z + 0.5 - 0.5 * N;
            const Real ex = ductExact(yy, zz, Real(N), 1e-6, mu);
            const Real d = f.velocity(0)[g.index({{0, y, z}})] - ex;
            e2 += d * d;
            r2 += ex * ex;
        }
    return std::sqrt(e2 / r2);
}

}  // namespace

TEST_CASE("Square-duct Poiseuille converges at second order (D3Q19, TRT)") {
    Real err[4];
    const Index Ns[4] = {8, 16, 32, 64};
    for (int i = 0; i < 4; ++i) {
        err[i] = ductError<D3Q19Lattice>(Ns[i], 0.8, LBCollision::TRT);
        std::printf("duct TRT D3Q19 N=%lld  L2 rel error %.3e\n", (long long)Ns[i], err[i]);
    }
    for (int i = 1; i < 4; ++i) {
        const Real order = std::log2(err[i - 1] / err[i]);
        std::printf("  order %lld->%lld: %.2f\n", (long long)Ns[i - 1], (long long)Ns[i], order);
        CHECK(order > 1.8);
    }
    CHECK(err[2] < 5e-3);   // plan: below 0.5% at 32 nodes across
}

TEST_CASE("Square-duct Poiseuille with BGK, regularised and D3Q27") {
    const Real bgk = ductError<D3Q19Lattice>(32, 0.8, LBCollision::BGK);
    const Real reg = ductError<D3Q19Lattice>(32, 0.8, LBCollision::REGULARIZED);
    const Real q27 = ductError<D3Q27Lattice>(32, 0.8, LBCollision::TRT);
    std::printf("duct N=32: BGK %.3e  regularised %.3e  D3Q27 TRT %.3e\n", bgk, reg, q27);
    CHECK(bgk < 1e-2);
    CHECK(reg < 1e-2);
    CHECK(q27 < 5e-3);
}

namespace {

template <class L>
Real taylorGreenRate(Index N, int plane, LBCollision col) {
    // plane 0: (x, y), 1: (y, z), 2: (x, z). Velocity components a, b in the plane.
    const int ax[3][2] = {{0, 1}, {1, 2}, {0, 2}};
    const int a = ax[plane][0], b = ax[plane][1];
    LBFluidParams p;
    p.nx = p.ny = p.nz = N;
    p.tau = 0.6;
    p.collision = col;
    LBFluid<L> f(p);
    const Real k = 2.0 * PI / N, U = 0.01;
    const Index Nt = f.grid().size();
    std::vector<Real> rho(Nt), u[3] = {std::vector<Real>(Nt, 0.0), std::vector<Real>(Nt, 0.0),
                                       std::vector<Real>(Nt, 0.0)};
    for (Index n = 0; n < Nt; ++n) {
        const auto c = f.grid().coords(n);
        const Real s = k * (c[a] + 0.5), t = k * (c[b] + 0.5);
        u[a][n] = U * std::sin(s) * std::cos(t);
        u[b][n] = -U * std::cos(s) * std::sin(t);
        rho[n] = 1.0 - 3.0 * U * U / 4.0 * (std::cos(2 * s) + std::cos(2 * t));
    }
    f.initializeFields(rho, u[0], u[1], u[2]);
    auto energy = [&]() {
        Real e = 0.0;
        for (Index n = 0; n < Nt; ++n)
            for (int d = 0; d < 3; ++d) e += f.velocity(d)[n] * f.velocity(d)[n];
        return e;
    };
    f.run(50);
    const Real e0 = energy();
    const std::int64_t T = static_cast<std::int64_t>(0.5 / (f.viscosity() * k * k));  // E falls by e^-2
    f.run(T);
    const Real e1 = energy();
    const Real measured = std::log(e0 / e1) / (4.0 * T);   // E ~ exp(-4 nu k^2 t)
    return measured / (f.viscosity() * k * k) - 1.0;       // relative error of the rate
}

}  // namespace

TEST_CASE("3D Taylor-Green vortices decay at the viscous rate in every plane") {
    for (int plane = 0; plane < 3; ++plane) {
        const Real e16 = taylorGreenRate<D3Q19Lattice>(16, plane, LBCollision::BGK);
        const Real e32 = taylorGreenRate<D3Q19Lattice>(32, plane, LBCollision::BGK);
        std::printf("Taylor-Green plane %d: rate error N=16 %.3e, N=32 %.3e, order %.2f\n",
                    plane, e16, e32, std::log2(std::abs(e16) / std::abs(e32)));
        CHECK(std::abs(e32) < 2e-3);
        CHECK(std::abs(e32) < std::abs(e16));
    }
    const Real t16 = taylorGreenRate<D3Q19Lattice>(16, 0, LBCollision::TRT);
    const Real t32 = taylorGreenRate<D3Q19Lattice>(32, 0, LBCollision::TRT);
    const Real t64 = taylorGreenRate<D3Q19Lattice>(64, 0, LBCollision::TRT);
    const Real q27 = taylorGreenRate<D3Q27Lattice>(32, 1, LBCollision::BGK);
    std::printf("Taylor-Green TRT: N=16 %.3e, N=32 %.3e, N=64 %.3e; D3Q27 BGK N=32 %.3e\n", t16, t32, t64, q27);
    CHECK(std::abs(t64) < std::abs(t32));
    CHECK(std::abs(t64) < 2e-3);
    CHECK(std::abs(q27) < 2e-3);
}

namespace {

struct OpenDuct {
    Real section_spread;    // largest relative difference of mass flux between interior sections
    Real delivered;         // delivered / prescribed flux - 1
    Real profile;           // mid-length profile vs inlet profile, L2 relative
    Real dpdx;              // pressure gradient / duct law - 1
};

OpenDuct openDuct(Index N) {
    // Velocity inlet with the developed duct profile (mean 0.01), pressure outlet.
    const Index NX = 6 * N;
    LBFluidParams p;
    p.nx = NX; p.ny = N; p.nz = N;
    p.tau = 0.8;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.outlet_density = 1.0;
    LBFluid<D3Q19Lattice> f(p);
    std::vector<Real> prof(N * N), zero(N * N, 0.0);
    Real mean_unit = 0.0;
    for (Index z = 0; z < N; ++z)
        for (Index y = 0; y < N; ++y) {
            prof[y + N * z] = ductExact(y + 0.5 - 0.5 * N, z + 0.5 - 0.5 * N, Real(N), 1.0, 1.0);
            mean_unit += prof[y + N * z] / (N * N);
        }
    for (auto& v : prof) v *= 0.01 / mean_unit;
    f.setInletProfile(prof, zero, zero);
    f.initialize();
    const auto& g = f.grid();
    runToSteady(f, g.index({{NX / 2, N / 2, N / 2}}), 400000, 1e-12);
    OpenDuct r{};
    const Real q1 = f.massFluxX(1);
    for (Index i = 1; i < NX - 1; ++i)
        r.section_spread = std::max(r.section_spread, std::abs(f.massFluxX(i) - q1) / q1);
    Real prescribed = 0.0, rho_in = 0.0, rho_m = 0.0;
    const Index xm = NX / 2;
    for (Index z = 0; z < N; ++z)
        for (Index y = 0; y < N; ++y) {
            prescribed += f.density()[g.index({{0, y, z}})] * prof[y + N * z];
            rho_in += f.density()[g.index({{1, y, z}})];
            rho_m += f.density()[g.index({{xm, y, z}})];
        }
    r.delivered = q1 / prescribed - 1.0;
    Real e2 = 0.0, r2 = 0.0;
    for (Index z = 0; z < N; ++z)
        for (Index y = 0; y < N; ++y) {
            const Real ex = prof[y + N * z] * rho_in / rho_m;
            const Real d = f.velocity(0)[g.index({{xm, y, z}})] - ex;
            e2 += d * d; r2 += ex * ex;
        }
    r.profile = std::sqrt(e2 / r2);
    // Pressure gradient over the middle half (away from the inlet and outlet
    // planes) against the duct law for the local mean velocity there.
    const Real mu = (0.8 - 0.5) / 3.0;
    const Index xa = NX / 4, xb = 3 * NX / 4;
    Real rho_a = 0.0, rho_b = 0.0, u_mid = 0.0;
    for (Index z = 0; z < N; ++z)
        for (Index y = 0; y < N; ++y) {
            rho_a += f.density()[g.index({{xa, y, z}})] / (N * N);
            rho_b += f.density()[g.index({{xb, y, z}})] / (N * N);
            u_mid += f.velocity(0)[g.index({{xm, y, z}})] / (N * N);
        }
    const Real dpdx = (rho_a - rho_b) / 3.0 / (xb - xa);
    r.dpdx = dpdx / (u_mid * mu / mean_unit) - 1.0;
    return r;
}

}  // namespace

TEST_CASE("Velocity inlet and pressure outlet: mass balance and second-order inlet error") {
    const OpenDuct a = openDuct(8), b = openDuct(16);
    std::printf("open duct N=8:  sections %.1e, delivered-1 %.3e, profile %.3e, dp/dx-1 %.3e\n",
                a.section_spread, a.delivered, a.profile, a.dpdx);
    std::printf("open duct N=16: sections %.1e, delivered-1 %.3e, profile %.3e, dp/dx-1 %.3e\n",
                b.section_spread, b.delivered, b.profile, b.dpdx);
    std::printf("  inlet flux error order %.2f\n", std::log2(a.delivered / b.delivered));
    CHECK(a.section_spread < 1e-9);       // steady: every interior section carries the same flux
    CHECK(b.section_spread < 1e-9);
    CHECK(std::abs(b.delivered) < 1.5e-2);
    CHECK(std::log2(a.delivered / b.delivered) > 1.8);   // the inlet deficit is a second-order error
    CHECK(b.profile < 1.5e-2);
    // The density drop along the duct (weak compressibility) scales as G L ~ 1/N
    // here (fixed mean speed, length 6N), so this error falls at first order.
    CHECK(std::abs(b.dpdx) < 2e-2);
    CHECK(std::abs(b.dpdx) < 0.6 * std::abs(a.dpdx));
}

TEST_CASE("Power-law slit flow matches the analytic profile") {
    const Index N = 32;
    const Real g = 1e-4, K = 0.05, nidx = 0.7, h = 0.5 * N;
    LBFluidParams p;
    p.nx = 1; p.ny = N; p.nz = 1;
    p.tau = 1.0;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    p.body_force = {g, 0.0, 0.0};
    p.rheology = LBRheology::POWER_LAW;
    p.nn_K = K; p.nn_n = nidx;
    p.nn_tau_min = 0.505; p.nn_tau_max = 5.0;
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    runToSteady(f, f.grid().index({{0, N / 2, 0}}), 2000000, 1e-11);
    Real e2 = 0.0, r2 = 0.0;
    for (Index y = 0; y < N; ++y) {
        const Real yy = std::abs(y + 0.5 - h);
        const Real ex = nidx / (nidx + 1.0) * std::pow(g / K, 1.0 / nidx) *
                        (std::pow(h, (nidx + 1.0) / nidx) - std::pow(yy, (nidx + 1.0) / nidx));
        const Real d = f.velocity(0)[f.grid().index({{0, y, 0}})] - ex;
        e2 += d * d; r2 += ex * ex;
    }
    std::printf("power-law slit n=%.1f: L2 rel error %.3e\n", nidx, std::sqrt(e2 / r2));
    CHECK(std::sqrt(e2 / r2) < 2e-2);
}

TEST_CASE("Carreau with lambda = 0 is the Newtonian fluid with nu_0") {
    auto make = [](LBRheology r) {
        LBFluidParams p = ductParams(12, 0.8, LBCollision::TRT);
        p.rheology = r;
        p.nn_nu_0 = (0.8 - 0.5) / 3.0; p.nn_lambda = 0.0; p.nn_n = 0.5;
        return p;
    };
    LBFluid<D3Q19Lattice> a(make(LBRheology::NEWTONIAN)), b(make(LBRheology::CARREAU));
    a.initialize(); b.initialize();
    a.run(3000); b.run(3000);
    Real worst = 0.0;
    for (Index n = 0; n < a.grid().size(); ++n)
        worst = std::max(worst, std::abs(a.velocity(0)[n] - b.velocity(0)[n]));
    CHECK(worst < 1e-15);
}

TEST_CASE("Couette flow between moving walls is linear") {
    const Index N = 20;
    const Real U = 0.02;
    LBFluidParams p;
    p.nx = 1; p.ny = N; p.nz = 3;
    p.tau = 0.9;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    p.wall_velocity[2] = {-U, 0.0, 0.0};
    p.wall_velocity[3] = {U, 0.0, 0.0};
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    runToSteady(f, f.grid().index({{0, N - 1, 1}}), 200000, 1e-13);
    Real worst = 0.0;
    for (Index y = 0; y < N; ++y) {
        const Real ex = -U + 2.0 * U * (y + 0.5) / N;
        worst = std::max(worst, std::abs(f.velocity(0)[f.grid().index({{0, y, 1}})] - ex) / U);
    }
    std::printf("Couette: largest relative error %.2e\n", worst);
    CHECK(worst < 1e-8);
}

TEST_CASE("Mass is conserved; a solid mask gives the same flow as face walls") {
    // closed box, all walls, a body force: mass stays constant
    LBFluidParams p;
    p.nx = 10; p.ny = 12; p.nz = 14;
    p.faces = {LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.body_force = {1e-5, -2e-5, 3e-5};
    LBFluid<D3Q19Lattice> box(p);
    box.initialize();
    const Real m0 = box.totalMass();
    box.run(500);
    CHECK(std::abs(box.totalMass() - m0) / m0 < 1e-13);

    // duct by faces vs duct by a solid frame in a fully periodic domain
    const Index N = 10;
    LBFluid<D3Q19Lattice> faces(ductParams(N, 0.8, LBCollision::TRT));
    LBFluidParams q = ductParams(N + 2, 0.8, LBCollision::TRT);
    q.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC,
               LBFace::PERIODIC, LBFace::PERIODIC};
    LBFluid<D3Q19Lattice> mask(q);
    for (Index z = 0; z < N + 2; ++z)
        for (Index y = 0; y < N + 2; ++y)
            if (y == 0 || z == 0 || y == N + 1 || z == N + 1) mask.setSolid(0, y, z, true);
    faces.initialize(); mask.initialize();
    faces.run(2000); mask.run(2000);
    Real worst = 0.0;
    for (Index z = 0; z < N; ++z)
        for (Index y = 0; y < N; ++y)
            worst = std::max(worst, std::abs(faces.velocity(0)[faces.grid().index({{0, y, z}})] -
                                             mask.velocity(0)[mask.grid().index({{0, y + 1, z + 1}})]));
    CHECK(worst < 1e-15);
}

TEST_CASE("Results do not depend on the OpenMP thread count") {
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    auto run = [](int threads) {
        omp_set_num_threads(threads);
        LBFluidParams p;
        p.nx = 24; p.ny = 12; p.nz = 10;
        p.collision = LBCollision::TRT;
        p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
        p.inlet_velocity = {0.01, 0.0, 0.0};
        p.rheology = LBRheology::POWER_LAW;
        p.nn_K = 0.05; p.nn_n = 0.8;
        LBFluid<D3Q19Lattice> f(p);
        f.setSolid(8, 5, 5, true);
        f.initialize();
        f.run(300);
        return f.distributions();
    };
    const auto a = run(1), b = run(4);
    omp_set_num_threads(saved);
    CHECK(a == b);
#endif
}

TEST_CASE("Invalid setups are refused") {
    LBFluidParams p;
    p.tau = 0.5;
    CHECK_THROWS(LBFluid<D3Q19Lattice>(p));
    p.tau = 0.8;
    p.faces[0] = LBFace::WALL;   // x- wall with x+ periodic
    CHECK_THROWS(LBFluid<D3Q19Lattice>(p));
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL};
    CHECK_THROWS(LBFluid<D3Q19Lattice>(p));
}

namespace {

LBFluidParams channel2D(Index nx, Index ny, LBCollision col) {
    LBFluidParams p;
    p.nx = nx; p.ny = ny; p.nz = 1;
    p.tau = 0.8;
    p.collision = col;
    p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    p.inlet_velocity = {0.01, 0.0, 0.0};
    return p;
}

template <class L>
LBFluid<L> runChannel2D(LBCollision col, LBRheology rh) {
    LBFluidParams p = channel2D(40, 17, col);
    p.rheology = rh;
    p.nn_K = 0.05; p.nn_n = 0.7;
    LBFluid<L> f(p);
    for (Index y = 6; y < 11; ++y)
        for (Index x = 12; x < 16; ++x) f.setSolid(x, y, 0, true);
    f.initialize();
    f.run(1500);
    return f;
}

}  // namespace

TEST_CASE("D2Q9 on the same code: plane Poiseuille is exact with TRT") {
    for (auto col : {LBCollision::TRT, LBCollision::BGK}) {
        LBFluidParams p;
        p.nx = 1; p.ny = 20; p.nz = 1;
        p.tau = 0.8;
        p.collision = col;
        p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
        p.body_force = {1e-6, 0.0, 0.0};
        LBFluid<D2Q9Lattice> f(p);
        f.initialize();
        f.run(30000);
        const Real mu = (p.tau - 0.5) / 3.0, H = 20.0;
        Real worst = 0.0, umax = 0.0;
        for (Index y = 0; y < 20; ++y) {
            const Real yy = y + 0.5;
            const Real ex = 1e-6 / (2.0 * mu) * yy * (H - yy);
            worst = std::max(worst, std::abs(f.velocity(0)[y] - ex));
            umax = std::max(umax, ex);
        }
        std::printf("D2Q9 Poiseuille %s: max error / u_max = %.2e\n",
                    col == LBCollision::TRT ? "TRT" : "BGK", worst / umax);
        CHECK(worst / umax < (col == LBCollision::TRT ? 1e-9 : 5e-3));
    }
}

TEST_CASE("A one-node D3Q19 slab gives the same 2D flow as D2Q9") {
    for (auto col : {LBCollision::BGK, LBCollision::TRT}) {
        for (auto rh : {LBRheology::NEWTONIAN, LBRheology::POWER_LAW}) {
            const auto a = runChannel2D<D2Q9Lattice>(col, rh);
            const auto b = runChannel2D<D3Q19Lattice>(col, rh);
            Real worst = 0.0, umax = 0.0;
            for (int ax = 0; ax < 2; ++ax)
                for (size_t n = 0; n < a.velocity(ax).size(); ++n) {
                    worst = std::max(worst, std::abs(a.velocity(ax)[n] - b.velocity(ax)[n]));
                    umax = std::max(umax, std::abs(a.velocity(ax)[n]));
                }
            Real wz = 0.0;
            for (Real v : b.velocity(2)) wz = std::max(wz, std::abs(v));
            std::printf("D2Q9 vs D3Q19 slab (%s, %s): max |du| / u_max = %.2e, max |u_z| = %.1e\n",
                        col == LBCollision::TRT ? "TRT" : "BGK",
                        rh == LBRheology::NEWTONIAN ? "Newtonian" : "power law", worst / umax, wz);
            // Newtonian: the slab is D2Q9 up to round-off. Power law: the
            // local viscosity comes from the non-equilibrium stress, whose
            // zz part is zero on D2Q9 but not on the slab, so the two agree
            // to the size of that compressibility term only.
            CHECK(worst / umax < (rh == LBRheology::NEWTONIAN ? 1e-11 : 1e-3));
            // exactly zero in the strict build; -ffast-math may leave round-off
            CHECK(wz <= (builtWithFastMath() ? 1e-15 : 0.0));
        }
    }
}

TEST_CASE("A 2D lattice refuses a z extent, z walls and z forces") {
    LBFluidParams p = channel2D(8, 8, LBCollision::BGK);
    p.nz = 2;
    CHECK_THROWS(LBFluid<D2Q9Lattice>(p));
    p.nz = 1;
    p.faces[4] = p.faces[5] = LBFace::WALL;
    CHECK_THROWS(LBFluid<D2Q9Lattice>(p));
    p.faces[4] = p.faces[5] = LBFace::PERIODIC;
    p.body_force = {0.0, 0.0, 1e-6};
    CHECK_THROWS(LBFluid<D2Q9Lattice>(p));
    p.body_force = {0.0, 0.0, 0.0};
    CHECK_NOTHROW(LBFluid<D2Q9Lattice>{p});
}
