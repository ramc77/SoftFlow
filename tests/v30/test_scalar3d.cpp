// SoftFlow 3.0 stage 5 (first part): scalar transport in 3D (D3Q7).
//
//   1. Pure diffusion of a Gaussian: the variance grows as 2 D t on every
//      axis, and the total amount is conserved to round-off.
//   2. Uniform flow: the centre moves at U and the spread along the flow is
//      2 D_eff t with the scheme's known D_eff = (tau - 1/2)(1/4 - U^2),
//      i.e. D (1 - (tau - 1/2) U^2 / D), the same as the 2D solver.
//   3. Walls and solid nodes: closed boundaries, mass conserved, no negative
//      concentration.
//   4. Inlet front: C_in at a velocity inlet spreads as the exact 1D solution
//      C = 1/2 erfc((x - U t)/sqrt(4 D t)) + 1/2 e^{U x / D} erfc((x + U t)/sqrt(4 D t)).
//   5. Particle sources (the 2D scalar_source options on capsules and
//      spheres): constant release puts exactly rate x area x steps into the
//      fluid; leaching from a finite reservoir conserves fluid + reservoir;
//      Langmuir adsorption reaches its equilibrium coverage and conserves
//      fluid + adsorbed; an absorbing capsule removes mass and never drives C
//      negative.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/scalar3d.h"
#include "nd/spheres.h"

#include <cmath>
#include <cstdio>

using namespace softflow;
using namespace softflow::nd;

namespace {
doctest::Approx rel(double x) { return doctest::Approx(x).scale(0.0); }

struct Moments { Real M, mx, vx, vy; };

Moments moments(const Scalar3D& s, Index nx, Index ny, Index nz, Real yc) {
    const auto& C = s.concentration();
    Real m0 = 0, m1 = 0, m2 = 0, my2 = 0;
    for (Index z = 0; z < nz; ++z)
        for (Index y = 0; y < ny; ++y)
            for (Index x = 0; x < nx; ++x) {
                const Real c = C[static_cast<size_t>(x + nx * (y + ny * z))];
                m0 += c; m1 += c * x; m2 += c * x * x; my2 += c * (y - yc) * (y - yc);
            }
    const Real mx = m1 / m0;
    return {m0, mx, m2 / m0 - mx * mx, my2 / m0};
}

Moments gaussianRun(Real U, Real D) {
    LBFluidParams p;
    p.nx = 96; p.ny = 48; p.nz = 48; p.tau = 1.0;
    LBFluid<D3Q19Lattice> f(p);
    f.initialize({U, 0.0, 0.0});
    ScalarParams3D sp;
    sp.diffusivity = {D};
    Scalar3D s(p, sp);
    s.initialize(0.0);
    auto& C = s.concentrationRW();
    auto& g = s.populationsRW();
    for (Index z = 0; z < 48; ++z)
        for (Index y = 0; y < 48; ++y)
            for (Index x = 0; x < 96; ++x) {
                const size_t n = static_cast<size_t>(x + 96 * (y + 48 * z));
                const Real r2 = (x - 40.0) * (x - 40.0) + (y - 24.0) * (y - 24.0) + (z - 24.0) * (z - 24.0);
                C[n] = std::exp(-r2 / 18.0);
                for (int q = 0; q < Scalar3D::Q; ++q)
                    g[n * Scalar3D::Q + static_cast<size_t>(q)] = Scalar3D::w[q] * C[n] * (1 + 4 * Scalar3D::cx[q] * U);
            }
    for (int t = 0; t < 50; ++t) { f.step(); s.step(f); }   // past the start-up transient
    const Moments a = moments(s, 96, 48, 48, 24.0);
    for (int t = 0; t < 100; ++t) { f.step(); s.step(f); }
    const Moments b = moments(s, 96, 48, 48, 24.0);
    return {b.M / a.M, b.mx - a.mx, (b.vx - a.vx) / (2 * D * 100), (b.vy - a.vy) / (2 * D * 100)};
}
}  // namespace

TEST_CASE("scalar3d: diffusion and advection of a Gaussian") {
    const Real D = 0.05;
    const Moments rest = gaussianRun(0.0, D);
    printf("at rest: mass %.15f, var_x/(2Dt) %.5f, var_y/(2Dt) %.5f\n", rest.M, rest.vx, rest.vy);
    CHECK(rest.M == rel(1.0).epsilon(1e-12));
    CHECK(std::abs(rest.mx) < 1e-9);
    CHECK(rest.vx == rel(1.0).epsilon(2e-3));
    CHECK(rest.vy == rel(1.0).epsilon(2e-3));

    const Real U = 0.05, tau = 4 * D + 0.5;
    const Moments flow = gaussianRun(U, D);
    const Real expect = 1.0 - (tau - 0.5) * U * U / D;
    printf("in flow: drift %.5f (U t = %.5f), var_x/(2Dt) %.5f (scheme %.5f), var_y/(2Dt) %.5f\n", flow.mx, U * 100,
           flow.vx, expect, flow.vy);
    CHECK(flow.M == rel(1.0).epsilon(1e-12));
    CHECK(flow.mx == rel(U * 100).epsilon(2e-3));
    CHECK(flow.vx == rel(expect).epsilon(2e-3));
    CHECK(flow.vy == rel(1.0).epsilon(2e-3));
}

TEST_CASE("scalar3d: walls and solid nodes conserve mass") {
    LBFluidParams p;
    p.nx = 24; p.ny = 24; p.nz = 24; p.tau = 0.8;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.body_force = {1e-5, 0, 0};
    LBFluid<D3Q19Lattice> f(p);
    for (Index z = 8; z < 14; ++z)
        for (Index y = 8; y < 14; ++y)
            for (Index x = 8; x < 14; ++x) f.setSolid(x, y, z, true);
    f.initialize();
    ScalarParams3D sp;
    sp.diffusivity = {0.02};
    Scalar3D s(p, sp);
    s.initialize(0.0);
    s.setRegion({0, 0, 0}, {3, 23, 23}, 1.0);
    const Real M0 = s.totalMass();
    for (int t = 0; t < 1000; ++t) { f.step(); s.step(f); }
    Real cmin = 1e9;
    for (Real c : s.concentration()) cmin = std::min(cmin, c);
    printf("walls + block: relative mass change %.2e, min C %.2e\n", s.totalMass() / M0 - 1, cmin);
    CHECK(std::abs(s.totalMass() / M0 - 1.0) < 1e-12);
    CHECK(cmin >= 0.0);
}

TEST_CASE("scalar3d: an inlet front follows the exact 1D solution") {
    LBFluidParams p;
    p.nx = 200; p.ny = 4; p.nz = 4; p.tau = 0.8;
    p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC};
    const Real U = 0.05, D = 0.1;
    p.inlet_velocity = {U, 0, 0};
    LBFluid<D3Q19Lattice> f(p);
    f.initialize({U, 0, 0});
    ScalarParams3D sp;
    sp.diffusivity = {D};
    sp.inlet_concentration = {1.0};
    Scalar3D s(p, sp);
    s.initialize(0.0);
    const int T = 2000;
    for (int t = 0; t < T; ++t) { f.step(); s.step(f); }
    Real err = 0;
    for (int x = 0; x < 200; x += 5) {
        const Real ex = 0.5 * std::erfc((x - U * T) / std::sqrt(4 * D * T)) +
                        0.5 * std::exp(U * x / D) * std::erfc((x + U * T) / std::sqrt(4 * D * T));
        err = std::max(err, std::abs(s.concentration()[static_cast<size_t>(x)] - ex));
    }
    printf("inlet front: max error %.4f of C_in\n", err);
    CHECK(err < 5e-3);
}

namespace {
struct Box {
    LBFluidParams p;
    LBFluid<D3Q19Lattice> f;
    SphereSuspension<D3Q19Lattice> sus;
    Scalar3D s;
    explicit Box(Real C0, Real D = 0.05)
        : p(params()), f(p), sus((f.initialize(), f), SphereParams{}), s(p, sparams(D)) {
        s.initialize(C0);
    }
    static LBFluidParams params() {
        LBFluidParams q;
        q.nx = 32; q.ny = 32; q.nz = 32; q.tau = 1.0;
        q.faces = {LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
        return q;
    }
    static ScalarParams3D sparams(Real D) { ScalarParams3D q; q.diffusivity = {D}; return q; }
    void addFixedSphere(Real R) {
        RigidSphere b;
        b.center = {15.5, 15.5, 15.5};
        b.radius = R;
        b.fixed = true;
        sus.addSphere(b);
    }
    void run(int steps, const std::vector<int>& ct, const std::vector<int>& st, const std::vector<ScalarSource3D>& src) {
        for (int t = 0; t < steps; ++t) {
            sus.step();
            s.step(sus.fluid());
            s.applySources(sus, ct, st, src);
        }
    }
};
}  // namespace

TEST_CASE("scalar3d: constant release from a sphere") {
    Box b(0.0);
    b.addFixedSphere(5.0);
    ScalarSource3D src;
    src.release_rate = 1e-4;
    b.run(100, {}, {0}, {src});
    const Real A = 4 * PI * 25.0;
    printf("release: fluid %.10f, released %.10f, rate x area x steps %.10f\n", b.s.totalMass(), b.s.released()[0],
           src.release_rate * A * 100);
    CHECK(b.s.totalMass() == rel(src.release_rate * A * 100).epsilon(1e-10));
    CHECK(b.s.released()[0] == rel(b.s.totalMass()).epsilon(1e-12));
}

TEST_CASE("scalar3d: leaching from a finite reservoir conserves mass") {
    Box b(0.0, 0.1);
    b.addFixedSphere(5.0);
    ScalarSource3D src;
    src.k_leach = 0.05;
    src.C_eq = 1.0;
    src.M_p_initial = 50.0;
    b.run(400, {}, {0}, {src});
    const Real fluid = b.s.totalMass(), left = b.s.reservoir()[0];
    printf("leaching: fluid %.8f + reservoir %.8f = %.8f (start 50)\n", fluid, left, fluid + left);
    CHECK(fluid > 1.0);
    CHECK(left < 50.0);
    CHECK(fluid + left == rel(50.0).epsilon(1e-10));
}

TEST_CASE("scalar3d: Langmuir adsorption reaches equilibrium coverage") {
    Box b(0.5, 0.2);
    b.addFixedSphere(5.0);
    ScalarSource3D src;
    src.k_adsorb = 0.02;
    src.k_desorb = 0.01;
    src.Gamma_max = 2.0;
    const Real M0 = b.s.totalMass();
    b.run(3000, {}, {0}, {src});
    const Real ads = b.s.adsorbed()[0];
    const Real A = 4 * PI * 25.0;
    const Real Cs = b.s.sample(b.sus.fluid(), {15.5, 15.5, 15.5 + 5.0}, 0);   // near the surface
    const Real Geq = src.k_adsorb * Cs / (src.k_adsorb * Cs / src.Gamma_max + src.k_desorb);
    printf("Langmuir: Gamma %.5f vs equilibrium %.5f at C_s %.5f; fluid + adsorbed - start %.2e\n", ads / A, Geq, Cs,
           b.s.totalMass() + ads - M0);
    CHECK(ads / A == rel(Geq).epsilon(0.02));
    CHECK(std::abs(b.s.totalMass() + ads - M0) < 1e-9 * M0);
}

TEST_CASE("scalar3d: an absorbing capsule removes mass, never below zero") {
    Box b(0.2, 0.05);
    b.sus.addCapsule(TriMesh::icosphere(3, 5.0, {15.5, 15.5, 15.5}), MembraneParams3D{});
    ScalarSource3D src;
    src.absorption_rate = 0.5;   // far more than the fluid can give: capped
    const Real M0 = b.s.totalMass();
    b.run(300, {0}, {}, {src});
    Real cmin = 1e9;
    for (Real c : b.s.concentration()) cmin = std::min(cmin, c);
    printf("absorbing capsule: fluid %.6f of %.6f, absorbed %.6f, min C %.2e\n", b.s.totalMass(), M0,
           b.s.absorbed()[0], cmin);
    CHECK(b.s.totalMass() < 0.98 * M0);
    CHECK(b.s.totalMass() + b.s.absorbed()[0] == rel(M0).epsilon(1e-11));
    CHECK(cmin >= -1e-14);
}
