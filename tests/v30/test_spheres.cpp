// SoftFlow 3.0 stage 2: verification of the immersed boundary and rigid spheres.
//
//   1. The 4-point kernel: partition of unity and first moment, in the bulk
//      and next to a wall (renormalised); a 2D lattice gets the 2D stencil.
//   2. Drag on a fixed sphere in a periodic array against Hasimoto (1959) in
//      the Sangani and Acrivos (1982) form; the hydrodynamic radius with and
//      without marker retraction.
//   3. A free sphere settling in a periodic box reaches the terminal velocity
//      that the fixed-sphere drag predicts.
//   4. A free sphere in simple shear rotates at half the shear rate.
//   5. A sphere moving midway between two walls against Faxen's wall
//      correction (Happel and Brenner 1965, eq. 7-4.39), after removing the
//      periodic copies of the sphere, whose effect falls as 1 / W^2.
//   6. Momentum balance (force on fluid = force on sphere) and the same bits
//      for any OpenMP thread count.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/spheres.h"

#include <cmath>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace softflow;
using namespace softflow::nd;

namespace {

LBFluidParams periodicBox(Index L, Real tau) {
    LBFluidParams p;
    p.nx = p.ny = p.nz = L;
    p.tau = tau;
    p.collision = LBCollision::TRT;
    return p;
}

/// Sangani & Acrivos (1982) drag factor K for a simple cubic array at volume fraction c:
/// F = 6 pi mu R U K.
Real hasimotoK(Real c) {
    const Real c13 = std::cbrt(c);
    return 1.0 / (1.0 - 1.7601 * c13 + c - 1.5593 * c * c + 3.9799 * std::pow(c13, 8) - 3.0734 * std::pow(c13, 10));
}

Real meanVelocity(const LBFluid<D3Q19Lattice>& f, int axis) {
    Real s = 0.0;
    for (Real v : f.velocity(axis)) s += v;
    return s / static_cast<Real>(f.velocity(axis).size());
}

/// Radius R_h at which 6 pi mu R_h U K(phi(R_h)) equals the drag F (box of side L).
Real hydrodynamicRadius(Real F, Real U, Real mu, Real L) {
    auto drag = [&](Real R) { return 6.0 * PI * mu * R * U * hasimotoK(4.0 / 3.0 * PI * R * R * R / (L * L * L)); };
    Real lo = 0.1, hi = 0.45 * L;
    for (int i = 0; i < 100; ++i) {
        const Real mid = 0.5 * (lo + hi);
        (drag(mid) < F ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

struct DragResult { Real drag, U, Rh, balance; };

DragResult fixedSphereDrag(Index L, Real R, Real retraction, Real g = 1e-6, Real tau = 1.0) {
    LBFluidParams p = periodicBox(L, tau);
    p.body_force = {g, 0.0, 0.0};
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    SphereParams sp;
    sp.retraction = retraction;
    SphereSuspension<D3Q19Lattice> sus(f, sp);
    RigidSphere s;
    s.center = {0.5 * (L - 1), 0.5 * (L - 1), 0.5 * (L - 1)};
    s.radius = R;
    s.fixed = true;
    sus.addSphere(s);
    Real last = 0.0;
    for (int k = 0; k < 400; ++k) {
        sus.run(250);
        const Real U = meanVelocity(f, 0);
        if (k > 4 && std::abs(U - last) < 1e-6 * std::abs(U)) break;
        last = U;
    }
    const Real U = meanVelocity(f, 0);
    const Real mu = (tau - 0.5) / 3.0;
    const Real F = sus.sphere(0).force[0];
    const Real total = g * static_cast<Real>(L * L * L);    // body force on all the fluid
    return {F, U, hydrodynamicRadius(F, U, mu, static_cast<Real>(L)), F / total - 1.0};
}

}  // namespace

TEST_CASE("Peskin kernel: partition of unity, first moment, wall renormalisation") {
    Real s = 0.0, m = 0.0;
    for (int j = -3; j <= 3; ++j) {
        const Real r = 0.37 - j;
        s += peskin4(r);
        m += r * peskin4(r);
    }
    CHECK(std::abs(s - 1.0) < 1e-14);
    CHECK(std::abs(m) < 1e-14);

    // Next to a wall the weights still sum to one: the interpolated velocity of
    // a uniform field is that field.
    LBFluidParams p = periodicBox(12, 0.8);
    p.faces[2] = p.faces[3] = LBFace::WALL;
    LBFluid<D3Q19Lattice> f(p);
    f.initialize({0.01, 0.0, 0.0});
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    for (Real y : {0.0, 0.3, 1.2, 5.5, 10.9, 11.0}) {
        const auto u = sus.interpolateVelocity({4.2, y, 6.7});
        CHECK(std::abs(u[0] - 0.01) < 1e-15);
    }

    // A 2D lattice: the z offsets wrap onto the one layer.
    LBFluidParams q;
    q.nx = 12; q.ny = 12; q.nz = 1;
    LBFluid<D2Q9Lattice> f2(q);
    f2.initialize({0.0, 0.02, 0.0});
    SphereSuspension<D2Q9Lattice> s2(f2, SphereParams{});
    CHECK(std::abs(s2.interpolateVelocity({3.3, 7.8, 0.0})[1] - 0.02) < 1e-15);
}

const DragResult& defaultDragR4() {
    static const DragResult r = fixedSphereDrag(32, 4.0, SphereParams{}.retraction);
    return r;
}

TEST_CASE("Fixed sphere in a periodic array: Hasimoto drag and hydrodynamic radius") {
    const Real R = 4.0;
    const DragResult& d = defaultDragR4();
    const Real K = hasimotoK(4.0 / 3.0 * PI * R * R * R / (32.0 * 32.0 * 32.0));
    const Real ratio = d.drag / (6.0 * PI * (1.0 - 0.5) / 3.0 * R * d.U * K);
    std::printf("Hasimoto R=4 L=32, retraction %.3f: R_h/R = %.4f, drag / Hasimoto = %.4f (force balance %.1e)\n",
                defaultRetraction(R), d.Rh / R, ratio, d.balance);
    CHECK(std::abs(d.balance) < 1e-4);   // the drag carries all the body force at steady state
    CHECK(std::abs(ratio - 1.0) < 0.02); // the plan's target: within 2% after the radius correction
}

TEST_CASE("A free sphere settles at the velocity the fixed-sphere drag predicts") {
    const Index L = 32;
    const Real R = 4.0, rhop = 3.0, tau = 1.0, mu = (tau - 0.5) / 3.0;
    const DragResult& fixed = defaultDragR4();
    const Real g = 2e-5;
    const Real Vp = 4.0 / 3.0 * PI * R * R * R;
    const Real Fg = (rhop - 1.0) * Vp * g;
    LBFluidParams p = periodicBox(L, tau);
    p.body_force = {0.0, 0.0, Fg / static_cast<Real>(L * L * L)};   // no net momentum: the box is a frame at rest
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    SphereParams sp;
    sp.gravity = {0.0, 0.0, -g};
    SphereSuspension<D3Q19Lattice> sus(f, sp);
    RigidSphere s;
    s.center = {15.5, 15.5, 15.5};
    s.radius = R;
    s.density = rhop;
    sus.addSphere(s);
    Real last = 0.0, Urel = 0.0;
    for (int k = 0; k < 400; ++k) {
        sus.run(250);
        Urel = -(sus.sphere(0).velocity[2] - meanVelocity(f, 2));
        if (k > 4 && std::abs(Urel - last) < 1e-6 * std::abs(Urel)) break;
        last = Urel;
    }
    // Drag is linear in U at this Reynolds number: scale the fixed-sphere result.
    const Real Upred = Fg / (fixed.drag / fixed.U);
    const Real Re = 2.0 * R * Urel / mu;
    std::printf("settling R=4 L=32: U = %.4e, predicted %.4e, ratio %.4f (Re %.3f)\n", Urel, Upred, Urel / Upred, Re);
    CHECK(std::abs(Urel / Upred - 1.0) < 0.02);
    CHECK(std::abs(sus.sphere(0).velocity[0]) < 1e-3 * Urel);
    CHECK(std::abs(sus.sphere(0).velocity[1]) < 1e-3 * Urel);
}

TEST_CASE("A free sphere in simple shear rotates at half the shear rate") {
    LBFluidParams p;
    p.nx = 24; p.ny = 32; p.nz = 24;
    p.tau = 1.0;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    const Real Uw = 0.004;
    p.wall_velocity[2] = {-Uw, 0.0, 0.0};
    p.wall_velocity[3] = {Uw, 0.0, 0.0};
    LBFluid<D3Q19Lattice> f(p);
    // start from the linear shear profile
    std::vector<Real> r(f.grid().size(), 1.0), ux(r.size()), z(r.size(), 0.0);
    for (Index n = 0; n < f.grid().size(); ++n) {
        const Index y = (n / p.nx) % p.ny;
        ux[static_cast<size_t>(n)] = Uw * (2.0 * (y + 0.5) / p.ny - 1.0);
    }
    f.initializeFields(r, ux, z, z);
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    RigidSphere s;
    s.center = {11.5, 15.5, 11.5};
    s.radius = 4.0;
    s.density = 3.0;
    sus.addSphere(s);
    sus.run(12000);
    const Real gamma = 2.0 * Uw / p.ny;
    const Real ratio = sus.sphere(0).omega[2] / (-0.5 * gamma);
    std::printf("shear: omega_z / (-gamma/2) = %.4f, drift u = (%.1e, %.1e, %.1e)\n", ratio,
                sus.sphere(0).velocity[0], sus.sphere(0).velocity[1], sus.sphere(0).velocity[2]);
    CHECK(std::abs(ratio - 1.0) < 0.03);
    CHECK(std::abs(sus.sphere(0).velocity[0]) < 1e-3 * Uw);
}

namespace {

/// Drag on a sphere held midway between walls a gap H apart, in a box W x W
/// in x and z, in the sphere's frame (walls and far fluid at -U). Returns
/// F / (6 pi mu R U).
Real wallDrag(Real R, Index H, Index W) {
    const Real U = 0.004, tau = 1.0, mu = (tau - 0.5) / 3.0;
    LBFluidParams p;
    p.nx = W; p.ny = H; p.nz = W;
    p.tau = tau;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    p.wall_velocity[2] = {-U, 0.0, 0.0};
    p.wall_velocity[3] = {-U, 0.0, 0.0};
    LBFluid<D3Q19Lattice> f(p);
    f.initialize({-U, 0.0, 0.0});
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    RigidSphere s;
    s.center = {0.5 * (W - 1), 0.5 * (H - 1), 0.5 * (W - 1)};
    s.radius = R;
    s.fixed = true;
    sus.addSphere(s);
    Real last = 0.0;
    for (int k = 0; k < 200; ++k) {
        sus.run(250);
        const Real F = -sus.sphere(0).force[0];
        if (k > 4 && std::abs(F - last) < 2e-6 * std::abs(F)) break;
        last = F;
    }
    return -sus.sphere(0).force[0] / (6.0 * PI * mu * R * U);
}

}  // namespace

TEST_CASE("A sphere moving midway between two walls follows Faxen's wall correction") {
    const Real R = 4.0;
    const Index H = 24;                      // kappa = R / (H / 2) = 1/3
    const Real k = R / (0.5 * H);
    const Real faxen = 1.0 / (1.0 - 1.004 * k + 0.418 * k * k * k + 0.21 * k * k * k * k - 0.169 * std::pow(k, 5));
    const Real a = wallDrag(R, H, 48), b = wallDrag(R, H, 64);
    // periodic copies: F(W) = F_inf - c / W^2
    const Real c = (b - a) / (1.0 / (48.0 * 48.0) - 1.0 / (64.0 * 64.0));
    const Real inf = b + c / (64.0 * 64.0);
    std::printf("walls kappa=1/3: F/F0 = %.4f (W=48), %.4f (W=64), %.4f (W -> inf); Faxen %.4f; ratio %.4f\n",
                a, b, inf, faxen, inf / faxen);
    CHECK(a < b);                            // the copies lower the drag, less in a wider box
    CHECK(std::abs(inf / faxen - 1.0) < 0.015);
}

TEST_CASE("Spheres: same bits for any OpenMP thread count; invalid setups refused") {
#ifdef _OPENMP
    const int saved = omp_get_max_threads();
    auto run = [](int threads) {
        omp_set_num_threads(threads);
        LBFluidParams p = periodicBox(16, 0.9);
        p.faces[2] = p.faces[3] = LBFace::WALL;
        LBFluid<D3Q19Lattice> f(p);
        f.initialize();
        SphereParams sp;
        sp.gravity = {0.0, -1e-5, 0.0};
        SphereSuspension<D3Q19Lattice> sus(f, sp);
        RigidSphere s;
        s.center = {7.3, 8.1, 7.9};
        s.radius = 3.0;
        s.density = 2.0;
        sus.addSphere(s);
        sus.run(200);
        return std::make_pair(f.distributions(), sus.sphere(0).center);
    };
    const auto a = run(1), b = run(4);
    omp_set_num_threads(saved);
    CHECK(a.first == b.first);
    CHECK(a.second == b.second);
#endif
    LBFluid<D3Q19Lattice> f(periodicBox(8, 0.8));
    f.initialize();
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    RigidSphere s;
    s.density = 0.2;   // a very light free sphere: the explicit update would blow up
    CHECK_THROWS(sus.addSphere(s));
    s.density = 2.0;
    s.radius = 0.7;
    CHECK_THROWS(sus.addSphere(s));
}

TEST_CASE("A sphere started faster than the fluid keeps the total momentum from the first step") {
    // Fluid at rest, a free sphere given a velocity: the momentum of the fluid,
    // plus the sphere's, minus that of the fluid inside it (which the rigid-body
    // approximation counts with the sphere) stays at the sphere's initial value.
    LBFluidParams p = periodicBox(32, 0.8);
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    RigidSphere s;
    s.center = {15.5, 15.5, 15.5};
    s.radius = 5.0;
    s.density = 2.0;
    s.velocity = {0.01, 0.0, 0.0};
    sus.addSphere(s);
    const Real Vp = 4.0 / 3.0 * PI * 125.0;
    const Real P0 = s.density * Vp * s.velocity[0];
    auto total = [&]() {
        Real P = 0.0;
        for (Index n = 0; n < f.grid().size(); ++n)
            P += f.density()[static_cast<size_t>(n)] * f.velocity(0)[static_cast<size_t>(n)];
        const auto& sp = sus.sphere(0);
        return P + sp.density * Vp * sp.velocity[0] - p.rho0 * sp.inner_momentum[0];
    };
    sus.run(1);
    const Real P1 = total();
    sus.run(300);
    const Real P2 = total();
    std::printf("momentum: start %.12f, after 1 step %.12f, after 301 %.12f\n", P0, P1, P2);
    CHECK(std::abs(P1 / P0 - 1.0) < 1e-10);
    CHECK(std::abs(P2 / P0 - 1.0) < 1e-10);
}
