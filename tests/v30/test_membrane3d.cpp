// SoftFlow 3.0 stage 3: the triangulated membrane on its own (no fluid).
//
//   1. Meshes: icosphere counts, closed and outward, volume and area of a
//      sphere converge; OBJ round trip.
//   2. Forces are the exact gradient of the energy (finite differences) for
//      the neo-Hookean and Skalak laws, bending, area and volume terms; they
//      sum to zero force and zero torque.
//   3. Uniform inflation against the analytic tension of both laws through
//      Laplace's law, T = Gs (1 - lambda^-6) (neo-Hookean) and
//      T = Gs (lambda^2 - 1 + C lambda^2 (lambda^4 - 1)) (Skalak).
//   4. The Taylor parameter of a meshed ellipsoid and its orientation.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/membrane3d.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>

using namespace softflow;
using namespace softflow::nd;

TEST_CASE("Icosphere meshes: counts, closed, outward, volume and area converge") {
    const int nv[5] = {12, 42, 162, 642, 2562};
    Real prev = 1.0;
    for (int l = 0; l <= 4; ++l) {
        const TriMesh m = TriMesh::icosphere(l, 2.0, {1.0, -3.0, 0.5});
        CHECK(static_cast<int>(m.x.size()) == nv[l]);
        CHECK(static_cast<int>(m.f.size()) == 2 * nv[l] - 4);
        CHECK(m.volume() > 0.0);
        const Real ev = std::abs(m.volume() / (4.0 / 3.0 * PI * 8.0) - 1.0);
        if (l > 0) CHECK(ev < prev);   // converges
        prev = ev;
    }
    const TriMesh m = TriMesh::icosphere(4, 2.0);
    CHECK(std::abs(m.area() / (4.0 * PI * 4.0) - 1.0) < 2e-3);
    Membrane3D mem(m, MembraneParams3D{});   // throws if not closed
    CHECK(std::abs(mem.volume() - m.volume()) < 1e-12);

    // OBJ round trip, with faces written inward: readObj turns them outward
    const char* path = "test_membrane3d_tmp.obj";
    {
        std::ofstream out(path);
        const TriMesh s = TriMesh::icosphere(1, 1.0);
        for (const auto& v : s.x) out << "v " << v[0] << " " << v[1] << " " << v[2] << "\n";
        for (const auto& f : s.f) out << "f " << f[0] + 1 << " " << f[2] + 1 << " " << f[1] + 1 << "\n";
    }
    const TriMesh r = TriMesh::readObj(path);
    CHECK(r.x.size() == 42);
    CHECK(r.volume() > 0.0);
    std::remove(path);
}

namespace {

Real gradientError(const MembraneParams3D& p, unsigned seed) {
    const TriMesh ref = TriMesh::icosphere(2, 3.0);
    Membrane3D m(ref, p);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> u(-0.15, 0.15);
    for (auto& v : m.positions()) {
        v[0] = 1.15 * v[0] + u(rng);
        v[1] = 0.9 * v[1] + u(rng);
        v[2] = v[2] + u(rng);
    }
    std::vector<V3> F;
    m.forces(F);
    const Real h = 1e-6;
    Real worst = 0.0, scale = 0.0;
    for (int i = 0; i < m.numVertices(); i += 7)
        for (int a = 0; a < 3; ++a) {
            auto& x = m.positions()[static_cast<size_t>(i)][static_cast<size_t>(a)];
            const Real x0 = x;
            x = x0 + h;
            const Real ep = m.energy();
            x = x0 - h;
            const Real em = m.energy();
            x = x0;
            const Real fd = -(ep - em) / (2.0 * h);
            worst = std::max(worst, std::abs(fd - F[static_cast<size_t>(i)][static_cast<size_t>(a)]));
            scale = std::max(scale, std::abs(fd));
        }
    return worst / scale;
}

}  // namespace

TEST_CASE("Membrane forces are the exact gradient of its energy, and sum to zero force and torque") {
    struct Case { const char* name; MembraneParams3D p; };
    MembraneParams3D nh;          nh.law = MembraneLaw3D::NEO_HOOKEAN; nh.Gs = 0.01;
    MembraneParams3D sk;          sk.law = MembraneLaw3D::SKALAK; sk.Gs = 0.01; sk.C = 10.0;
    MembraneParams3D bend;        bend.Gs = 0.0; bend.kb = 0.05;
    MembraneParams3D av;          av.Gs = 0.0; av.kA = 0.3; av.kV = 0.2;
    MembraneParams3D all = sk;    all.kb = 0.02; all.kA = 0.1; all.kV = 0.1;
    for (const Case& c : {Case{"neo-Hookean", nh}, Case{"Skalak", sk}, Case{"bending", bend},
                          Case{"area+volume", av}, Case{"all", all}}) {
        const Real err = gradientError(c.p, 7);
        std::printf("gradient check %-12s: max |F - (-dE/dx)| / max |F| = %.1e\n", c.name, err);
        CHECK(err < 1e-6);
    }
    const TriMesh ref = TriMesh::icosphere(3, 5.0);
    Membrane3D m(ref, all);
    for (auto& v : m.positions()) { v[0] *= 1.3; v[2] *= 0.8; }
    std::vector<V3> F;
    m.forces(F);
    V3 s{0, 0, 0}, t{0, 0, 0};
    Real fmax = 0.0;
    for (int i = 0; i < m.numVertices(); ++i) {
        const auto& x = m.positions()[static_cast<size_t>(i)];
        const auto& f = F[static_cast<size_t>(i)];
        for (int a = 0; a < 3; ++a) { s[static_cast<size_t>(a)] += f[static_cast<size_t>(a)]; fmax = std::max(fmax, std::abs(f[static_cast<size_t>(a)])); }
        t[0] += x[1] * f[2] - x[2] * f[1];
        t[1] += x[2] * f[0] - x[0] * f[2];
        t[2] += x[0] * f[1] - x[1] * f[0];
    }
    for (int a = 0; a < 3; ++a) {
        CHECK(std::abs(s[static_cast<size_t>(a)]) < 1e-12 * fmax * m.numVertices());
        CHECK(std::abs(t[static_cast<size_t>(a)]) < 1e-11 * fmax * m.numVertices());
    }
}

TEST_CASE("Uniform inflation follows the analytic tension of both laws (Laplace)") {
    const Real R0 = 6.0, Gs = 0.02, C = 2.0;
    for (int level : {3, 4})
        for (auto law : {MembraneLaw3D::NEO_HOOKEAN, MembraneLaw3D::SKALAK})
            for (Real lam : {1.05, 1.2}) {
                MembraneParams3D p;
                p.law = law;
                p.Gs = Gs;
                p.C = C;
                Membrane3D m(TriMesh::icosphere(level, R0), p);
                for (auto& v : m.positions()) v = {lam * v[0], lam * v[1], lam * v[2]};
                std::vector<V3> F;
                m.forces(F);
                // Laplace: the membrane pulls inward with pressure 2 T / R over area 4 pi R^2,
                // so sum_v F_v . r_hat = -8 pi R T.
                Real fr = 0.0;
                for (int i = 0; i < m.numVertices(); ++i) {
                    const auto& x = m.positions()[static_cast<size_t>(i)];
                    const Real r = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                    fr += (F[static_cast<size_t>(i)][0] * x[0] + F[static_cast<size_t>(i)][1] * x[1] + F[static_cast<size_t>(i)][2] * x[2]) / r;
                }
                const Real R = lam * R0;
                const Real T = -fr / (8.0 * PI * R);
                const Real Tex = law == MembraneLaw3D::NEO_HOOKEAN
                                     ? Gs * (1.0 - std::pow(lam, -6))
                                     : Gs * (lam * lam - 1.0 + C * lam * lam * (std::pow(lam, 4) - 1.0));
                std::printf("inflation level %d %-11s lambda %.2f: T / T_exact = %.5f\n", level,
                            law == MembraneLaw3D::NEO_HOOKEAN ? "neo-Hookean" : "Skalak", lam, T / Tex);
                CHECK(std::abs(T / Tex - 1.0) < (level == 3 ? 0.01 : 0.003));
            }
}

TEST_CASE("Taylor parameter and orientation of a meshed ellipsoid") {
    const TriMesh e = TriMesh::ellipsoid(4, {6.0, 4.0, 5.0}, {10.0, 10.0, 10.0});
    Membrane3D m(e, MembraneParams3D{});
    Real ang = 0.0;
    const Real D = m.taylorD(0, 1, &ang);
    std::printf("ellipsoid 6:4:5: D = %.5f (exact 0.2), angle %.2e\n", D, ang);
    CHECK(std::abs(D - 0.2) < 2e-3);
    CHECK(std::abs(ang) < 1e-10);
    const auto c = m.centroid();
    CHECK(std::abs(c[0] - 10.0) < 1e-10);
    // rotate by 30 degrees in the xy plane
    const Real a = PI / 6.0;
    for (auto& v : m.positions()) {
        const Real x = v[0] - 10.0, y = v[1] - 10.0;
        v[0] = 10.0 + std::cos(a) * x - std::sin(a) * y;
        v[1] = 10.0 + std::sin(a) * x + std::cos(a) * y;
    }
    m.taylorD(0, 1, &ang);
    CHECK(std::abs(ang - a) < 1e-10);
}
