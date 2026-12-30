// SoftFlow 3.0: rigid ellipsoids (spheroids and triaxial bodies).
//
//   1. Geometry: quaternion turns, the support and curvature radius of an
//      ellipsoid against closed forms, the distance estimate on and near the
//      surface, and the marker areas summing to the surface area.
//   2. An ellipsoid with three equal semi-axes behaves as the sphere of that
//      radius (free rotation in shear at half the shear rate).
//   3. A prolate spheroid (aspect ratio 2) in simple shear tumbles in a
//      Jeffery orbit (Jeffery, Proc. R. Soc. A 102, 161, 1922): half a turn
//      in pi (r + 1/r) / gamma, with the long axis staying in the shear plane.
//   4. Contact: an ellipsoid pushed onto a wall, and two ellipsoids pushed
//      together, stop short of touching; checkpoints keep the orientation;
//      the same bits for any OpenMP thread count.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/checkpoint_io.h"
#include "nd/spheres.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace softflow;
using namespace softflow::nd;

namespace {

Quat aboutZ(Real th) { return {std::cos(0.5 * th), 0.0, 0.0, std::sin(0.5 * th)}; }

/// Surface area of an ellipsoid by quadrature over the unit sphere.
Real ellipsoidArea(const V3& a) {
    const int n = 400;
    Real A = 0.0;
    for (int i = 0; i < n; ++i) {
        const Real th = PI * (i + 0.5) / n;
        for (int j = 0; j < 2 * n; ++j) {
            const Real ph = PI * (j + 0.5) / n;
            const V3 e{std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)};
            const Real w = std::sqrt(e[0] * e[0] / (a[0] * a[0]) + e[1] * e[1] / (a[1] * a[1]) + e[2] * e[2] / (a[2] * a[2]));
            A += a[0] * a[1] * a[2] * w * std::sin(th) * (PI / n) * (PI / n);
        }
    }
    return A;
}

struct Shear {
    LBFluidParams p;
    Real Uw;
};

Shear shearBox(Index nx, Index ny, Index nz, Real Uw) {
    Shear s;
    s.p.nx = nx; s.p.ny = ny; s.p.nz = nz;
    s.p.tau = 1.0;
    s.p.collision = LBCollision::TRT;
    s.p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    s.p.wall_velocity[2] = {-Uw, 0.0, 0.0};
    s.p.wall_velocity[3] = {Uw, 0.0, 0.0};
    s.Uw = Uw;
    return s;
}

void linearProfile(LBFluid<D3Q19Lattice>& f, const Shear& s) {
    std::vector<Real> r(static_cast<size_t>(f.grid().size()), 1.0), ux(r.size()), z(r.size(), 0.0);
    for (Index n = 0; n < f.grid().size(); ++n) {
        const Index y = (n / s.p.nx) % s.p.ny;
        ux[static_cast<size_t>(n)] = s.Uw * (2.0 * (y + 0.5) / s.p.ny - 1.0);
    }
    f.initializeFields(r, ux, z, z);
}

V3 firstAxis(const RigidSphere& s) { return qRotate(s.orientation, V3{1.0, 0.0, 0.0}); }

}  // namespace

TEST_CASE("Ellipsoid geometry: turns, support, curvature, distance and marker areas") {
    const V3 v{0.3, -1.2, 0.7};
    const Quat q = qNormalize(Quat{0.8, 0.1, -0.4, 0.3});
    const V3 w = qRotateInv(q, qRotate(q, v));
    for (int i = 0; i < 3; ++i) CHECK(w[i] == doctest::Approx(v[i]).epsilon(1e-14));
    // a quarter turn about z sends x to y
    const V3 y = qRotate(aboutZ(0.5 * PI), V3{1, 0, 0});
    CHECK(y[1] == doctest::Approx(1.0).epsilon(1e-14));
    // qTurn by a rotation vector equals the quaternion of that rotation
    const Quat t = qTurn(Quat{1, 0, 0, 0}, V3{0, 0, 0.3});
    CHECK(t[3] == doctest::Approx(std::sin(0.15)).epsilon(1e-14));

    Ellipsoid e;
    e.c = {1.0, 2.0, 3.0};
    e.a = {6.0, 3.0, 2.0};
    e.q = aboutZ(0.3);
    // support along the body x axis is a1, along a lab direction sqrt(sum a^2 nb^2)
    V3 arm;
    const V3 ex = qRotate(e.q, V3{1, 0, 0});
    CHECK(ellipsoidSupport(e, ex, arm) == doctest::Approx(6.0).epsilon(1e-13));
    CHECK(ellipsoidCurvatureRadius(e, arm) == doctest::Approx(3.0 * 2.0 / 6.0).epsilon(1e-12));   // a2 a3 / a1
    const V3 n{std::sqrt(0.5), std::sqrt(0.5), 0.0};
    const V3 nb = qRotateInv(e.q, n);
    CHECK(ellipsoidSupport(e, n, arm) ==
          doctest::Approx(std::sqrt(36.0 * nb[0] * nb[0] + 9.0 * nb[1] * nb[1] + 4.0 * nb[2] * nb[2])).epsilon(1e-13));
    // distance estimate: zero on the surface, exact along the axes, close near the surface elsewhere
    V3 nn, aa;
    const V3 tip = qRotate(e.q, V3{6.5, 0, 0});
    CHECK(ellipsoidDistance(e, V3{e.c[0] + tip[0], e.c[1] + tip[1], e.c[2] + tip[2]}, nn, aa) ==
          doctest::Approx(0.5).epsilon(1e-12));
    {
        const V3 pb{6.0 * std::cos(0.7) * std::cos(0.4), 3.0 * std::sin(0.7) * std::cos(0.4), 2.0 * std::sin(0.4)};
        V3 g{pb[0] / 36.0, pb[1] / 9.0, pb[2] / 4.0};   // outward normal there
        const Real gl = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        for (auto& c : g) c /= gl;
        for (Real d : {0.0, 0.3, 0.8}) {
            const V3 xb{pb[0] + d * g[0], pb[1] + d * g[1], pb[2] + d * g[2]};
            const V3 xl = qRotate(e.q, xb);
            const Real est = ellipsoidDistance(e, V3{e.c[0] + xl[0], e.c[1] + xl[1], e.c[2] + xl[2]}, nn, aa);
            CHECK(std::abs(est - d) < 0.02 + 0.05 * d);   // first-order estimate: ~6% at d = 0.8 here
        }
    }
    // marker areas sum to the surface area
    std::vector<V3> body;
    std::vector<Real> area;
    ellipsoidSurface(fibonacciSphere(4000), e.a, body, area);
    Real A = 0.0;
    for (Real a : area) A += a;
    std::printf("ellipsoid area: markers %.4f, quadrature %.4f\n", A, ellipsoidArea(e.a));
    CHECK(A == doctest::Approx(ellipsoidArea(e.a)).epsilon(2e-3));
}

TEST_CASE("An ellipsoid with equal semi-axes rotates in shear like the sphere") {
    auto run = [](bool asEllipsoid) {
        Shear s = shearBox(24, 32, 24, 0.004);
        LBFluid<D3Q19Lattice> f(s.p);
        linearProfile(f, s);
        SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
        RigidSphere b;
        b.center = {11.5, 15.5, 11.5};
        b.radius = 4.0;
        b.density = 3.0;
        if (asEllipsoid) b.semi_axes = {4.0, 4.0, 4.0};
        sus.addSphere(b);
        sus.run(8000);
        return sus.sphere(0).omega[2] / (-0.5 * 2.0 * s.Uw / s.p.ny);
    };
    const Real rs = run(false), re = run(true);
    std::printf("shear: omega / (gamma / 2): sphere %.4f, ellipsoid 1:1:1 %.4f\n", rs, re);
    CHECK(std::abs(re - 1.0) < 0.03);
    CHECK(std::abs(re - rs) < 0.01);
}

TEST_CASE("A 2:1 prolate spheroid in shear tumbles in a Jeffery orbit") {
    Shear s = shearBox(32, 48, 32, 0.02);
    LBFluid<D3Q19Lattice> f(s.p);
    linearProfile(f, s);
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    RigidSphere b;
    b.center = {15.5, 23.5, 15.5};
    b.semi_axes = {6.0, 3.0, 3.0};
    b.density = 1.0;
    sus.addSphere(b);
    const Real gamma = 2.0 * s.Uw / s.p.ny, r = 2.0;
    const Real half = PI * (r + 1.0 / r) / gamma;   // Jeffery: half a turn
    Real turned = 0.0, prev = 0.0, t_half = 0.0, zmax = 0.0;
    const int chunk = 50;
    for (int t = chunk; t < 2.0 * half; t += chunk) {
        sus.run(chunk);
        const V3 e = firstAxis(sus.sphere(0));
        const Real phi = std::atan2(e[1], e[0]);
        Real d = phi - prev;
        d = std::fmod(d + 1.5 * PI, PI) - 0.5 * PI;
        prev = phi;
        zmax = std::max(zmax, std::abs(e[2]));
        if (std::abs(turned + d) >= PI) {
            t_half = t - chunk + chunk * (PI - std::abs(turned)) / std::abs(d);
            break;
        }
        turned += d;
    }
    std::printf("Jeffery: half turn in %.0f steps, theory %.0f (ratio %.4f), |e_z| <= %.1e, Re_p = %.2f\n", t_half,
                half, t_half / half, zmax, gamma * 36.0 / ((1.0 - 0.5) / 3.0));
    CHECK(t_half > 0.0);
    CHECK(std::abs(t_half / half - 1.0) < 0.02);   // 0.8% here; the thinnest semi-axis should be >= 3 (docs/3d/stage5.md)
    CHECK(zmax < 1e-3);
}

TEST_CASE("Ellipsoids stop short of a wall and of each other under contact") {
    LBFluidParams p;
    p.nx = 32; p.ny = 28; p.nz = 20;
    p.tau = 1.0;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    ContactParams3D c;
    c.enabled = true;
    sus.setContact(c);
    // a tilted spheroid pushed down onto the wall at y = -0.5
    RigidSphere a;
    a.center = {8.0, 7.0, 9.5};
    a.semi_axes = {6.0, 3.0, 3.0};
    a.orientation = aboutZ(-0.4);
    a.density = 2.0;
    a.external_force = {0.0, -0.02, 0.0};
    sus.addSphere(a);
    // two ellipsoids pushed together along x
    RigidSphere b1, b2;
    b1.center = {16.0, 19.0, 9.5};
    b1.semi_axes = {4.0, 2.5, 2.5};
    b1.density = 2.0;
    b1.external_force = {0.01, 0.0, 0.0};
    b2 = b1;
    b2.center = {26.0, 19.0, 9.5};
    b2.semi_axes = {2.5, 4.0, 2.5};
    b2.external_force = {-0.01, 0.0, 0.0};
    sus.addSphere(b1);
    sus.addSphere(b2);
    Real wall_min = 1e9, pair_min = 1e9;
    for (int k = 0; k < 120; ++k) {
        sus.run(50);
        const auto& s0 = sus.sphere(0);
        V3 arm;
        const Real h = s0.center[1] + 0.5 - ellipsoidSupport(rigidGeometry(s0), V3{0, -1, 0}, arm);
        wall_min = std::min(wall_min, h);
        const auto &s1 = sus.sphere(1), &s2 = sus.sphere(2);
        V3 a1, a2;
        const Real g = s2.center[0] - s1.center[0] - ellipsoidSupport(rigidGeometry(s1), V3{1, 0, 0}, a1)
                       - ellipsoidSupport(rigidGeometry(s2), V3{-1, 0, 0}, a2);
        pair_min = std::min(pair_min, g);
    }
    std::printf("contact: smallest wall gap %.3f, smallest gap between ellipsoids %.3f\n", wall_min, pair_min);
    CHECK(wall_min > 0.0);
    CHECK(wall_min < c.r_cut);   // it did reach the wall
    CHECK(pair_min > 0.0);
    CHECK(pair_min < c.r_cut);
    CHECK(std::isfinite(sus.sphere(0).omega[2]));
}

TEST_CASE("Ellipsoids: checkpoints keep the orientation; same bits for any thread count") {
    auto make = [](LBFluid<D3Q19Lattice>& f, SphereSuspension<D3Q19Lattice>& sus) {
        (void)f;
        RigidSphere b;
        b.center = {11.5, 11.5, 11.5};
        b.semi_axes = {5.0, 3.0, 2.5};
        b.orientation = qNormalize(Quat{0.9, 0.2, 0.3, 0.1});
        b.density = 1.5;
        b.external_force = {1e-3, 0.0, 0.0};
        b.external_torque = {0.0, 0.0, 2e-3};
        sus.addSphere(b);
    };
    LBFluidParams p;
    p.nx = p.ny = p.nz = 24;
    p.tau = 0.8;
    p.collision = LBCollision::TRT;
    auto runAll = [&](int steps, std::array<Real, 4>& q, std::array<Real, 3>& w) {
        LBFluid<D3Q19Lattice> f(p);
        f.initialize();
        SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
        make(f, sus);
        sus.run(steps);
        q = sus.sphere(0).orientation;
        w = sus.sphere(0).omega;
    };
    std::array<Real, 4> q1;
    std::array<Real, 3> w1;
    runAll(400, q1, w1);
    // restart halfway
    const std::string path = (std::filesystem::temp_directory_path() / "softflow_test_ellipsoid.ckpt").string();
    {
        LBFluid<D3Q19Lattice> f(p);
        f.initialize();
        SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
        make(f, sus);
        sus.run(200);
        CheckpointWriter w(path);
        sus.save(w);
    }
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    make(f, sus);
    {
        CheckpointReader rd(path);
        sus.load(rd);
    }
    std::filesystem::remove(path);
    sus.run(200);
    for (int i = 0; i < 4; ++i) CHECK(sus.sphere(0).orientation[i] == q1[i]);
    for (int i = 0; i < 3; ++i) CHECK(sus.sphere(0).omega[i] == w1[i]);
    // it did turn
    const Quat q0 = qNormalize(Quat{0.9, 0.2, 0.3, 0.1});
    Real dq = 0.0;
    for (int i = 0; i < 4; ++i) dq += std::abs(q1[i] - q0[i]);
    std::printf("checkpoint: orientation moved by %.3e\n", dq);
    CHECK(dq > 1e-3);
#ifdef _OPENMP
    const int nt = omp_get_max_threads();
    omp_set_num_threads(1);
    std::array<Real, 4> q2;
    std::array<Real, 3> w2;
    runAll(400, q2, w2);
    omp_set_num_threads(nt);
    for (int i = 0; i < 4; ++i) CHECK(q2[i] == q1[i]);
    for (int i = 0; i < 3; ++i) CHECK(w2[i] == w1[i]);
#endif
    // invalid setups refused
    {
        LBFluid<D3Q19Lattice> g(p);
        g.initialize();
        SphereSuspension<D3Q19Lattice> s2(g, SphereParams{});
        RigidSphere bad;
        bad.semi_axes = {4.0, 0.7, 3.0};   // retracted, the short axis is < 0.5
        bad.center = {10, 10, 10};
        CHECK_THROWS(s2.addSphere(bad));
        bad.semi_axes = {4.0, 0.0, 3.0};
        CHECK_THROWS(s2.addSphere(bad));
    }
}
