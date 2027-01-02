// SoftFlow 3.0 stage 3: deformable capsules in the 3D fluid.
//
//   1. A capsule inflated by 5% and released holds its volume, and the fluid
//      pressure jump across it settles at Laplace's 2 T / R (neo-Hookean T).
//   2. A neo-Hookean capsule in simple shear at small Ca: the Taylor parameter
//      D follows the small-deformation result D = 25 Ca / 12, Ca = mu gamma R / Gs
//      (Barthes-Biesel & Rallison 1981; the same as the often quoted 25 Ca / 4
//      with the modulus E_s = 3 Gs). At radius 6 and 9 lattice units D is
//      larger by the immersed boundary's thickness, (R + delta) / R with
//      delta ~ 0.7 (as for the rigid spheres of stage 2 and in Kruger et al.
//      2011); extrapolated in 1/R it agrees with the theory. The long axis
//      leans close to 45 degrees and the volume drifts less than 0.1%.
//   3. A Skalak capsule (C = 10) deforms less, by the ratio the theory gives,
//      5 (2 + 3C) / (4 (1 + 2C)) / (25 / 12) = 0.914. Its area-stiff membrane
//      converges more slowly with radius (ratio 0.968 at R 6, 0.944 at R 9),
//      so the check is on the value extrapolated in 1/R.
//   4. capsule_retraction: the marker forces are the exact gradient of the
//      membrane energy, the marker surface is the inverse of the offset, a run
//      restarts bit for bit. It corrects the drag, not the deformation: in
//      shear at R 6, D stays about as far above the theory as without it.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/checkpoint_io.h"
#include "nd/spheres.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace softflow;
using namespace softflow::nd;

namespace {

struct ShearResult { Real D, angle, dV; };

ShearResult capsuleInShear(Real Ca, Real R, int level, Index L, Real gammaR, Real gt, MembraneLaw3D law,
                           Real C = 1.0, Real retraction = 0.0) {
    const Real gam = gammaR / R;    // keeps the membrane relaxation time the same in steps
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
    for (Index n = 0; n < f.grid().size(); ++n) {
        const Index y = (n / L) % L;
        ux[static_cast<size_t>(n)] = Uw * (2.0 * (y + 0.5) / L - 1.0);
    }
    f.initializeFields(r, ux, z, z);
    SphereParams sp;
    sp.capsule_retraction = retraction;
    SphereSuspension<D3Q19Lattice> sus(f, sp);
    MembraneParams3D mp;
    mp.law = law;
    mp.C = C;
    mp.Gs = (1.0 / 6.0) * gam * R / Ca;
    const Real c = (L - 1) / 2.0;
    sus.addCapsule(TriMesh::icosphere(level, R, {c, c, c}), mp);
    const Real V0 = sus.capsule(0).volume();
    sus.run(static_cast<std::int64_t>(gt / gam));
    ShearResult out{};
    out.D = sus.capsule(0).taylorD(0, 1, &out.angle);
    out.dV = sus.capsule(0).volume() / V0 - 1.0;
    return out;
}

const ShearResult& neoHookean(int which) {   // 0: radius 6, 1: radius 9; computed once
    static const ShearResult r6 = capsuleInShear(0.0125, 6.0, 3, 48, 0.003, 0.6, MembraneLaw3D::NEO_HOOKEAN);
    static const ShearResult r9 = capsuleInShear(0.0125, 9.0, 4, 72, 0.003, 0.6, MembraneLaw3D::NEO_HOOKEAN);
    return which == 0 ? r6 : r9;
}

Real extrapolate(Real at6, Real at9) { return (9.0 * at9 - 6.0 * at6) / 3.0; }   // a + k / R

}  // namespace

TEST_CASE("An inflated capsule holds its volume and the Laplace pressure jump") {
    const Index L = 32;
    const Real R = 6.0, lam = 1.05, Gs = 0.01;
    LBFluidParams p;
    p.nx = p.ny = p.nz = L;
    p.tau = 1.0;
    LBFluid<D3Q19Lattice> f(p);
    SphereSuspension<D3Q19Lattice> sus(f, SphereParams{});
    MembraneParams3D mp;
    mp.Gs = Gs;
    const Real c = L / 2.0 - 0.5;
    sus.addCapsule(TriMesh::icosphere(4, R, {c, c, c}), mp);
    for (auto& v : sus.capsule(0).positions())
        for (int a = 0; a < 3; ++a) v[static_cast<size_t>(a)] = c + lam * (v[static_cast<size_t>(a)] - c);
    const Real V0 = sus.capsule(0).volume();
    sus.run(3000);
    const auto& rho = f.density();
    Real in = 0.0, out = 0.0;
    int ni = 0, no = 0;
    for (Index n = 0; n < f.grid().size(); ++n) {
        const Real x = static_cast<Real>(n % L) - c, y = static_cast<Real>((n / L) % L) - c,
                   z = static_cast<Real>(n / (L * L)) - c;
        const Real d = std::sqrt(x * x + y * y + z * z);
        if (d < 3.0) { in += rho[static_cast<size_t>(n)]; ++ni; }
        if (d > 11.0) { out += rho[static_cast<size_t>(n)]; ++no; }
    }
    const Real dp = (in / ni - out / no) / 3.0;
    const Real Req = std::cbrt(3.0 * sus.capsule(0).volume() / (4.0 * PI));
    const Real T = Gs * (1.0 - std::pow(Req / R, -6));
    std::printf("inflated capsule: volume change %.2e, dp / (2T/R) = %.4f\n",
                sus.capsule(0).volume() / V0 - 1.0, dp / (2.0 * T / Req));
    CHECK(std::abs(sus.capsule(0).volume() / V0 - 1.0) < 0.01);
    CHECK(std::abs(dp / (2.0 * T / Req) - 1.0) < 0.03);
}

TEST_CASE("Neo-Hookean capsule in shear at small Ca: D = 25 Ca / 12 in the limit of fine resolution") {
    const Real Ca = 0.0125, theory = 25.0 * Ca / 12.0;
    const ShearResult& a = neoHookean(0);
    const ShearResult& b = neoHookean(1);
    const Real ra = a.D / theory, rb = b.D / theory;
    const Real inf = extrapolate(ra, rb);
    std::printf("shear Ca %.4f: D/(25Ca/12) = %.4f (R 6), %.4f (R 9), extrapolated %.4f; "
                "angle/pi %.4f %.4f; volume drift %.1e %.1e\n",
                Ca, ra, rb, inf, a.angle / PI, b.angle / PI, a.dV, b.dV);
    CHECK(ra > rb);                         // converges from above
    CHECK(std::abs(ra - 1.0) < 0.15);
    CHECK(std::abs(rb - 1.0) < 0.10);
    CHECK(std::abs(inf - 1.0) < 0.03);
    CHECK(std::abs(a.angle / PI - 0.25) < 0.01);
    CHECK(std::abs(b.angle / PI - 0.25) < 0.01);
    CHECK(std::abs(a.dV) < 1e-3);
    CHECK(std::abs(b.dV) < 1e-3);
}

TEST_CASE("A Skalak capsule (C = 10) deforms less than a neo-Hookean one, by the theory's ratio") {
    const Real Ca = 0.0125, C = 10.0;
    const ShearResult a = capsuleInShear(Ca, 6.0, 3, 48, 0.003, 0.6, MembraneLaw3D::SKALAK, C);
    const ShearResult b = capsuleInShear(Ca, 9.0, 4, 72, 0.003, 0.6, MembraneLaw3D::SKALAK, C);
    const Real theory = 5.0 * (2.0 + 3.0 * C) / (4.0 * (1.0 + 2.0 * C)) * Ca;
    const Real expect = theory / (25.0 * Ca / 12.0);
    const Real q6 = a.D / neoHookean(0).D, q9 = b.D / neoHookean(1).D, qinf = extrapolate(q6, q9);
    std::printf("Skalak C=10: D/theory %.4f (R 6), %.4f (R 9), extrapolated %.4f; ratio to neo-Hookean "
                "%.4f, %.4f, extrapolated %.4f (theory %.4f); volume drift %.1e %.1e\n",
                a.D / theory, b.D / theory, extrapolate(a.D / theory, b.D / theory), q6, q9, qinf, expect,
                a.dV, b.dV);
    CHECK(q9 < q6);   // the area-stiff law converges more slowly, towards the theory
    CHECK(std::abs(qinf / expect - 1.0) < 0.03);
    CHECK(std::abs(extrapolate(a.D / theory, b.D / theory) - 1.0) < 0.05);
    CHECK(std::abs(b.dV) < 1e-3);
}

namespace {

// A stiff Skalak capsule (C = 300), stretched by 2% and released in fluid at rest.
struct StiffResult { Real volume, area, vmax; };

StiffResult stiffCapsule(int iterations, Real C, int steps) {
    LBFluidParams p;
    p.nx = p.ny = p.nz = 32;
    p.tau = 1.0;
    p.collision = LBCollision::TRT;
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC};
    LBFluid<D3Q19Lattice> f(p);
    f.initialize();
    SphereParams sp;
    sp.membrane_iterations = iterations;
    SphereSuspension<D3Q19Lattice> sus(f, sp);
    MembraneParams3D mp;
    mp.law = MembraneLaw3D::SKALAK;
    mp.Gs = 0.03;
    mp.C = C;
    const Real c = 15.5;
    sus.addCapsule(TriMesh::icosphere(3, 6.0, {c, c, c}), mp);
    const Real V0 = sus.capsule(0).volume(), A0 = sus.capsule(0).area();
    for (auto& x : sus.capsule(0).positions())
        for (auto& v : x) v = c + 1.02 * (v - c);
    sus.run(steps);
    Real vmax = 0.0;
    for (Real u : f.velocity(0)) vmax = std::max(vmax, std::abs(u));
    return {sus.capsule(0).volume() / V0, sus.capsule(0).area() / A0, vmax};
}

}  // namespace

TEST_CASE("A stiff membrane diverges explicitly with an error, and is stable semi-implicitly") {
    CHECK_THROWS_AS(stiffCapsule(0, 300.0, 300), std::runtime_error);
    const StiffResult r = stiffCapsule(4, 300.0, 300);
    std::printf("stiff capsule, semi-implicit: V/V0 %.5f, A/A0 %.5f, max |ux| %.2e\n", r.volume, r.area, r.vmax);
    CHECK(r.vmax < 0.01);
    CHECK(std::abs(r.area - 1.0) < 0.005);
}

TEST_CASE("Where the explicit force is stable, the semi-implicit one gives the same shape") {
    const StiffResult a = stiffCapsule(0, 10.0, 300), b = stiffCapsule(4, 10.0, 300);
    std::printf("C = 10: A/A0 %.6f explicit, %.6f semi-implicit\n", a.area, b.area);
    CHECK(std::abs(a.area - b.area) < 1e-3);
    CHECK(std::abs(a.volume - b.volume) < 1e-3);
}

TEST_CASE("Retracted markers: inverse offset, and forces that are the exact energy gradient") {
    const TriMesh m = TriMesh::redCell(3, 9.0, {3.0, -2.0, 1.0});
    std::vector<Real> d(m.x.size());
    for (size_t i = 0; i < d.size(); ++i) d[i] = 0.5 + 0.1 * std::sin(0.3 * static_cast<Real>(i));
    std::vector<V3> y, x;
    CHECK(insetSurface(m.x, m.f, d, y) < 1e-10);

    MembraneParams3D mp;
    mp.law = MembraneLaw3D::SKALAK;
    mp.Gs = 0.02;
    mp.C = 20.0;
    mp.kb = 0.05;
    mp.kA = mp.kV = 0.1;
    Membrane3D mem(m, mp);
    for (size_t i = 0; i < y.size(); ++i)   // a deformed state
        for (size_t a = 0; a < 3; ++a) y[i][a] = 1.03 * y[i][a] + 0.05 * std::sin(0.7 * y[i][(a + 1) % 3]);
    auto energy = [&](const std::vector<V3>& yy) {
        offsetSurface(yy, m.f, d, x);
        mem.positions() = x;
        return mem.energy();
    };
    energy(y);
    std::vector<V3> F;
    mem.forces(F);
    offsetForces(y, m.f, d, F);
    Real worst = 0.0, fmax = 0.0;
    for (const auto& f : F) for (Real v : f) fmax = std::max(fmax, std::abs(v));
    for (size_t i = 0; i < y.size(); i += 97)
        for (size_t a = 0; a < 3; ++a) {
            const Real h = 1e-5;
            auto yp = y, ym = y;
            yp[i][a] += h;
            ym[i][a] -= h;
            worst = std::max(worst, std::abs(-(energy(yp) - energy(ym)) / (2.0 * h) - F[i][a]));
        }
    V3 sum{0, 0, 0}, torque{0, 0, 0};
    for (size_t i = 0; i < y.size(); ++i) {
        for (size_t a = 0; a < 3; ++a) sum[a] += F[i][a];
        torque[0] += y[i][1] * F[i][2] - y[i][2] * F[i][1];
        torque[1] += y[i][2] * F[i][0] - y[i][0] * F[i][2];
        torque[2] += y[i][0] * F[i][1] - y[i][1] * F[i][0];
    }
    std::printf("retracted markers: gradient error %.1e of %.1e; total force %.1e, torque %.1e\n", worst, fmax,
                std::abs(sum[0]) + std::abs(sum[1]) + std::abs(sum[2]),
                std::abs(torque[0]) + std::abs(torque[1]) + std::abs(torque[2]));
    CHECK(worst < 1e-6 * fmax);
    for (size_t a = 0; a < 3; ++a) {
        CHECK(std::abs(sum[a]) < 1e-12);
        CHECK(std::abs(torque[a]) < 1e-11);
    }
}

TEST_CASE("Retracted markers: the finite-radius error of D in shear is not corrected, only unchanged") {
    const Real Ca = 0.0125, theory = 25.0 * Ca / 12.0;
    const ShearResult a = capsuleInShear(Ca, 6.0, 3, 48, 0.003, 0.6, MembraneLaw3D::NEO_HOOKEAN, 1.0, -1.0);
    const Real off = neoHookean(0).D / theory, on = a.D / theory;
    std::printf("shear, R 6: D/theory %.4f on the membrane, %.4f with retracted markers; volume drift %.1e\n", off, on, a.dV);
    // Known limit: 1.134 without and 1.148 with retraction (theory 1).
    CHECK(std::abs(on - off) < 0.03);
    CHECK(std::abs(a.dV) < 2e-3);
}

TEST_CASE("Retracted markers: thin red cells stay apart, positions can be set, a checkpoint restarts exactly") {
    LBFluidParams p;
    p.nx = p.ny = p.nz = 24;
    p.tau = 1.0;
    p.body_force = {1e-5, 0.0, 0.0};
    SphereParams sp;
    sp.capsule_retraction = -1.0;
    sp.membrane_iterations = 2;
    MembraneParams3D mp;
    mp.Gs = 0.01;
    struct Run {
        LBFluid<D3Q19Lattice> f;
        SphereSuspension<D3Q19Lattice> s;
        Run(const LBFluidParams& q, const SphereParams& r, const MembraneParams3D& m) : f(q), s(f, r) {
            f.initialize();
            s.addCapsule(TriMesh::redCell(3, 6.0, {11.5, 11.5, 11.5}), m);
        }
    };
    Run a(p, sp, mp);
    auto volume = [&](const Run& r) {
        TriMesh m;
        m.x = r.s.capsuleMarkers(0);
        m.f = r.s.capsule(0).faces();
        return m.volume();
    };
    CHECK(volume(a) > 0.2 * a.s.capsule(0).volume());
    CHECK(volume(a) < 0.8 * a.s.capsule(0).volume());
    for (auto& x : a.s.capsule(0).positions()) { x[0] += 2.0; x[1] *= 1.01; }   // set from outside
    const V3 c0 = a.s.capsule(0).centroid();
    a.s.run(5);
    CHECK(std::abs(a.s.capsule(0).centroid()[0] - c0[0]) < 0.01);
    const std::string path = "test_capsule_markers.ckpt";
    { CheckpointWriter w(path); a.s.save(w); }
    a.s.run(10);
    Run b(p, sp, mp);
    { CheckpointReader r(path); b.s.load(r); }
    std::remove(path.c_str());
    b.s.run(10);
    CHECK(a.s.capsule(0).positions() == b.s.capsule(0).positions());
    CHECK(a.f.velocity(0) == b.f.velocity(0));
}
