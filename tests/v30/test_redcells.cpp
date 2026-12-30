// SoftFlow 3.0 stage 4: red cells, contact, viscosity contrast.
//
//   1. The biconcave red-cell mesh (Evans & Skalak 1980 fit) has the area and
//      volume of a human red cell, 133.8 um^2 and 93.8 um^3 at radius 3.91 um.
//   2. Optical-tweezers stretching (static, no fluid): Yeoh law, G_s = 7.3 uN/m,
//      C3 = G_s / 30, bending 2e-19 J, constant volume, 2 um contact patches
//      pulled at their edges. At 193 pN the axial and transverse diameters
//      match the finite-element model Mills et al. 2004 fitted to their
//      measurements (16.14 and 4.90 um, as tabulated by Siguenza et al. 2017).
//   3. Contact: the force between two meshed spheres does not depend on the
//      vertex count (642 against 2,562 and 10,242), momentum is conserved, and
//      a flat wall face and a layer of solid nodes push the same.
//   4. Viscosity contrast: the nodes inside a capsule fill its volume; in
//      simple shear at small Ca the long axis leans by the theory's
//      phi = pi/4 - 5 (2 lambda + 3) Ca / 12 (arXiv:2602.15626, eq. 104), and D
//      does not depend on lambda at first order.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/spheres.h"

#include <cmath>
#include <cstdio>

using namespace softflow;
using namespace softflow::nd;

TEST_CASE("Red-cell mesh: area and volume of a human red cell, good triangles") {
    const TriMesh m = TriMesh::redCell(4, 3.91);
    std::printf("red cell, 2562 vertices: area %.2f um2, volume %.2f um3, min angle %.1f deg\n", m.area(),
                m.volume(), m.minAngle());
    CHECK(m.x.size() == 2562);
    CHECK(std::abs(m.area() - 133.8) < 1.0);
    CHECK(std::abs(m.volume() - 93.8) < 1.0);
    CHECK(m.minAngle() > 30.0);
    Membrane3D mem(m, MembraneParams3D{});   // closed, outward
    CHECK(mem.volume() > 0.0);
}

TEST_CASE("Yeoh law: forces are the exact gradient of the energy") {
    MembraneParams3D p;
    p.law = MembraneLaw3D::YEOH;
    p.Gs = 0.01;
    p.C = 1.0 / 30.0;
    p.kb = 0.01;
    Membrane3D m(TriMesh::redCell(3, 4.0), p);
    for (auto& v : m.positions()) { v[0] *= 1.3; v[1] *= 0.85; }
    std::vector<V3> F;
    m.forces(F);
    Real worst = 0.0, scale = 0.0;
    for (int i = 0; i < m.numVertices(); i += 5)
        for (int a = 0; a < 3; ++a) {
            auto& x = m.positions()[static_cast<size_t>(i)][static_cast<size_t>(a)];
            const Real x0 = x, h = 1e-6;
            x = x0 + h;
            const Real ep = m.energy();
            x = x0 - h;
            const Real em = m.energy();
            x = x0;
            worst = std::max(worst, std::abs(-(ep - em) / (2 * h) - F[static_cast<size_t>(i)][static_cast<size_t>(a)]));
            scale = std::max(scale, std::abs(F[static_cast<size_t>(i)][static_cast<size_t>(a)]));
        }
    CHECK(worst / scale < 1e-6);
}

TEST_CASE("Optical-tweezers stretching at 193 pN matches Mills et al. 2004 (their model)") {
    // units: um and pN (uN/m = pN/um, J = 1e6 pN um)
    const TriMesh ref = TriMesh::redCell(4, 3.91);
    MembraneParams3D p;
    p.law = MembraneLaw3D::YEOH;
    p.Gs = 7.3;
    p.C = 1.0 / 30.0;
    p.kb = 2.0 * 0.2 / std::sqrt(3.0);   // kappa = 2e-19 J = 0.2 pN um
    p.kV = 2000.0;
    Membrane3D m(ref, p);
    Real xmax = -1e9, xmin = 1e9, h = 0.0;
    for (const auto& v : ref.x) { xmax = std::max(xmax, v[0]); xmin = std::min(xmin, v[0]); }
    for (const auto& f : ref.f)
        h += std::hypot(ref.x[static_cast<size_t>(f[0])][0] - ref.x[static_cast<size_t>(f[1])][0],
                        ref.x[static_cast<size_t>(f[0])][1] - ref.x[static_cast<size_t>(f[1])][1],
                        ref.x[static_cast<size_t>(f[0])][2] - ref.x[static_cast<size_t>(f[1])][2]);
    h /= static_cast<Real>(ref.f.size());
    // the edge of each 2 um contact patch (Siguenza et al. 2017)
    std::vector<int> plus, minus;
    for (size_t i = 0; i < ref.x.size(); ++i) {
        const auto& v = ref.x[i];
        const Real dp = std::hypot(v[0] - xmax, v[1], v[2]), dm = std::hypot(v[0] - xmin, v[1], v[2]);
        if (dp < 1.0 && dp > 1.0 - h) plus.push_back(static_cast<int>(i));
        if (dm < 1.0 && dm > 1.0 - h) minus.push_back(static_cast<int>(i));
    }
    REQUIRE(!plus.empty());
    Real DA = 0.0, DT = 0.0;
    for (Real F : {60.0, 120.0, 193.0}) {   // load in steps, as in the experiment
        std::vector<V3> Fe(ref.x.size(), V3{0, 0, 0});
        for (int i : plus) Fe[static_cast<size_t>(i)][0] = F / static_cast<Real>(plus.size());
        for (int i : minus) Fe[static_cast<size_t>(i)][0] = -F / static_cast<Real>(minus.size());
        const int it = relaxStatic(m, Fe, 1e-4 * F / static_cast<Real>(plus.size()), 400000);
        CHECK(it >= 0);
        Real ax = -1e9, an = 1e9, ty = -1e9, tn = 1e9;
        for (const auto& v : m.positions()) {
            ax = std::max(ax, v[0]); an = std::min(an, v[0]);
            ty = std::max(ty, v[1]); tn = std::min(tn, v[1]);
        }
        DA = ax - an;
        DT = ty - tn;
        std::printf("stretch %3.0f pN: axial %.2f um, transverse %.2f um, volume %.4f, area %.3f\n", F, DA, DT,
                    m.volume() / m.referenceVolume(), m.area() / m.referenceArea());
    }
    CHECK(std::abs(DA / 16.14 - 1.0) < 0.02);
    CHECK(std::abs(DT / 4.90 - 1.0) < 0.03);
    CHECK(std::abs(m.volume() / m.referenceVolume() - 1.0) < 1e-3);
}

TEST_CASE("Contact force does not depend on the vertex count; momentum is conserved") {
    ContactParams3D p;
    p.enabled = true;
    p.epsilon = 1e-3;
    p.r_cut = 1.5;
    for (Real gap : {0.5, 1.0}) {
        Real F[3];
        for (int l = 3; l <= 5; ++l) {
            Membrane3D A(TriMesh::icosphere(l, 6.0), MembraneParams3D{});
            Membrane3D B(TriMesh::icosphere(l, 6.0, {12.0 + gap, 0.3, -0.2}), MembraneParams3D{});
            std::vector<V3> FA(static_cast<size_t>(A.numVertices()), V3{0, 0, 0}),
                FB(static_cast<size_t>(B.numVertices()), V3{0, 0, 0});
            const V3 f = membraneContact(A, B, {0, 0, 0}, p, FA, FB);
            V3 s{0, 0, 0};
            for (const auto& v : FA) for (int a = 0; a < 3; ++a) s[static_cast<size_t>(a)] += v[static_cast<size_t>(a)];
            for (const auto& v : FB) for (int a = 0; a < 3; ++a) s[static_cast<size_t>(a)] += v[static_cast<size_t>(a)];
            CHECK(std::abs(s[0]) < 1e-12 * std::abs(f[0]));
            CHECK(f[0] < 0.0);    // A is pushed away from B
            F[l - 3] = f[0];
        }
        std::printf("contact, gap %.1f: force at 642 / 2562 / 10242 vertices %.4e %.4e %.4e\n", gap, F[0], F[1], F[2]);
        CHECK(std::abs(F[0] / F[2] - 1.0) < 0.02);
        CHECK(std::abs(F[1] / F[2] - 1.0) < 0.01);
    }
    // a wall face and a layer of solid nodes put the surface at the same place
    Membrane3D A(TriMesh::icosphere(4, 6.0, {20.0, 6.2, 20.0}), MembraneParams3D{});
    Membrane3D B(TriMesh::icosphere(4, 6.0, {20.0, 7.2, 20.0}), MembraneParams3D{});
    WallDistance plane({40, 40, 40}, {false, false, true, false, false, false}, [](Index, Index, Index) { return false; });
    WallDistance layer({40, 40, 40}, {false, false, false, false, false, false},
                       [](Index, Index y, Index) { return y == 0; });
    std::vector<V3> F1(static_cast<size_t>(A.numVertices()), V3{0, 0, 0}), F2 = F1;
    const V3 f1 = wallContact(A, plane, p, F1), f2 = wallContact(B, layer, p, F2);
    std::printf("wall push: face %.5e, solid layer %.5e\n", f1[1], f2[1]);
    CHECK(f1[1] > 0.0);
    CHECK(std::abs(f2[1] / f1[1] - 1.0) < 1e-9);
}

namespace {

struct Lean { Real D, angle; };

Lean capsuleInShear(Real lambda) {
    const Real Ca = 0.0125, R = 6.0, gam = 1.25e-4;   // Re = 0.027
    const Index L = 48;
    LBFluidParams p;
    p.nx = p.ny = p.nz = L;
    p.tau = 1.0;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    const Real Uw = gam * L / 2.0;
    p.wall_velocity[2] = {-Uw, 0.0, 0.0};
    p.wall_velocity[3] = {Uw, 0.0, 0.0};
    LBFluid<D3Q19Lattice> f(p);
    std::vector<Real> r(f.grid().size(), 1.0), ux(r.size()), z(r.size(), 0.0);
    for (Index n = 0; n < f.grid().size(); ++n)
        ux[static_cast<size_t>(n)] = Uw * (2.0 * (static_cast<Real>((n / L) % L) + 0.5) / L - 1.0);
    f.initializeFields(r, ux, z, z);
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    MembraneParams3D mp;
    mp.Gs = (1.0 / 6.0) * gam * R / Ca;
    mp.viscosity_ratio = lambda;
    const Real c = (L - 1) / 2.0;
    sus.addCapsule(TriMesh::icosphere(3, R, {c, c, c}), mp);
    sus.run(static_cast<std::int64_t>(1.2 / gam));
    Lean out{};
    out.D = sus.capsule(0).taylorD(0, 1, &out.angle);
    return out;
}

}  // namespace

TEST_CASE("Viscosity contrast: inside nodes fill the capsule; the lean follows the theory") {
    {
        LBFluidParams p;
        p.nx = p.ny = p.nz = 32;
        LBFluid<D3Q19Lattice> f(p);
        SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
        sus.addCapsule(TriMesh::icosphere(4, 7.0, {15.3, 15.6, 15.1}), MembraneParams3D{});
        sus.addCapsule(TriMesh::icosphere(4, 5.0, {29.0, 3.0, 15.5}), MembraneParams3D{});   // across periodic faces
        sus.addCapsule(TriMesh::icosphere(4, 5.0, {13.0, 19.0, 15.5}), MembraneParams3D{});  // the same, not wrapped
        const Real n0 = static_cast<Real>(sus.insideNodes(0).size()), n1 = static_cast<Real>(sus.insideNodes(1).size());
        std::printf("inside nodes: %.0f for volume %.1f, %.0f for volume %.1f (wrapped)\n", n0,
                    sus.capsule(0).volume(), n1, sus.capsule(1).volume());
        CHECK(std::abs(n0 / sus.capsule(0).volume() - 1.0) < 0.03);
        CHECK(sus.insideNodes(1).size() == sus.insideNodes(2).size());   // wrapping loses no node
        CHECK(std::abs(n1 / sus.capsule(1).volume() - 1.0) < 0.06);      // node sampling of a radius-5 sphere
    }
    const Lean a = capsuleInShear(1.0), b = capsuleInShear(5.0);
    const Real Ca = 0.0125;
    const Real shiftA = 0.25 * PI - a.angle, shiftB = 0.25 * PI - b.angle;
    const Real thA = 5.0 * 5.0 / 12.0 * Ca, thB = 5.0 * 13.0 / 12.0 * Ca;
    std::printf("lean from 45 deg: lambda 1 %.4f rad (theory %.4f), lambda 5 %.4f (theory %.4f); D %.4f %.4f\n",
                shiftA, thA, shiftB, thB, a.D, b.D);
    CHECK(std::abs(shiftA / thA - 1.0) < 0.10);
    CHECK(std::abs(shiftB / thB - 1.0) < 0.10);
    CHECK(std::abs((shiftB / shiftA) / (thB / thA) - 1.0) < 0.06);
    CHECK(std::abs(b.D / a.D - 1.0) < 0.04);
}
