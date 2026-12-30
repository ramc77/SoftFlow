// SoftFlow 3.0 stage 4 (second part): spring-network membranes, dissipative
// contact, lubrication and adhesion bonds in 3D.
//
//   1. WLC-POW spring network (Fedosov, Caswell & Karniadakis, Biophys. J. 98,
//      2215, 2010): no force at the rest length; on a regular triangular
//      lattice the calibrated springs give the requested shear modulus and an
//      area modulus 2 mu0; forces are the exact gradient of the energy; an
//      inflated sphere mesh gives K = 2 mu0 within 1%.
//   2. Contact damping and Coulomb friction: the dashpot removes normal
//      pressure in proportion to the approach speed and never pulls; sliding
//      friction is mu p_n and opposes the slip; pair forces conserve momentum.
//   3. Lubrication: Brenner's exact factor (Brenner 1961) and the correction's
//      shape; the squeeze force between two membranes opposes the approach and
//      conserves momentum.
//   4. Adhesion (Bell 1978): receptors follow area, not mesh; the bound
//      fraction tends to k_on / (k_on + k_off); a loaded bond lives
//      1 / (k_off exp(F / F_crit)); bonds between cells conserve momentum.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/adhesion3d.h"
#include "nd/contact3d.h"
#include "nd/membrane3d.h"

#include <cmath>
#include <cstdio>
#include <random>

using namespace softflow;
using namespace softflow::nd;

namespace {
V3 sum(const std::vector<V3>& F) {
    V3 s{0, 0, 0};
    for (const auto& f : F)
        for (int a = 0; a < 3; ++a) s[static_cast<size_t>(a)] += f[static_cast<size_t>(a)];
    return s;
}
}  // namespace

TEST_CASE("Spring network: calibrated moduli on a lattice and on a sphere, exact gradient") {
    const Real l0 = 1.0, mu0 = 1.0, x0 = 1.0 / 2.2;
    const int m = 2;
    Real kTp, kp, dU;
    wlcPowCalibrate(l0, x0, m, mu0, kTp, kp);
    wlcPowEnergy(l0, l0 / x0, kTp, kp, m, &dU);
    CHECK(std::abs(dU) < 1e-12);
    const Real Acell = std::sqrt(3.0) / 2.0;
    auto energy = [&](Real Fxx, Real Fyy) {
        Real E = 0;
        const Real U0 = wlcPowEnergy(l0, l0 / x0, kTp, kp, m);
        for (int k = 0; k < 3; ++k) {
            const Real a = k * PI / 3;
            E += wlcPowEnergy(std::hypot(Fxx * std::cos(a), Fyy * std::sin(a)), l0 / x0, kTp, kp, m) - U0;
        }
        return E / Acell;
    };
    const Real e = 1e-4;
    const Real mu = energy(1 + e, 1 - e) / (2 * e * e), K = energy(1 + e, 1 + e) / (2 * e * e);
    std::printf("WLC-POW lattice: mu %.5f (target 1), K %.5f (target 2)\n", mu, K);
    CHECK(mu == doctest::Approx(1.0).epsilon(1e-3));
    CHECK(K == doctest::Approx(2.0).epsilon(1e-3));

    MembraneParams3D p;
    p.law = MembraneLaw3D::SPRING_NETWORK; p.Gs = 0.01; p.kb = 0.01; p.kA = 0.1; p.kV = 0.1;
    Membrane3D mem(TriMesh::redCell(3, 5.0), p);
    std::mt19937 rng(3);
    std::uniform_real_distribution<Real> u(-0.1, 0.1);
    for (auto& v : mem.positions()) { v[0] = 1.1 * v[0] + u(rng); v[1] += u(rng); v[2] += u(rng); }
    std::vector<V3> F;
    mem.forces(F);
    Real worst = 0, sc = 0;
    for (int i = 0; i < mem.numVertices(); i += 7)
        for (int a = 0; a < 3; ++a) {
            auto& x = mem.positions()[static_cast<size_t>(i)][static_cast<size_t>(a)];
            const Real xs = x, h = 1e-6;
            x = xs + h; const Real ep = mem.energy();
            x = xs - h; const Real em = mem.energy();
            x = xs;
            worst = std::max(worst, std::abs(-(ep - em) / (2 * h) - F[static_cast<size_t>(i)][static_cast<size_t>(a)]));
            sc = std::max(sc, std::abs(F[static_cast<size_t>(i)][static_cast<size_t>(a)]));
        }
    std::printf("WLC-POW gradient check %.1e\n", worst / sc);
    CHECK(worst / sc < 1e-5);

    MembraneParams3D q;
    q.law = MembraneLaw3D::SPRING_NETWORK; q.Gs = 0.01;
    Membrane3D s(TriMesh::icosphere(4, 6.0), q);
    const Real lam = 1.002;
    for (auto& v : s.positions()) v = {lam * v[0], lam * v[1], lam * v[2]};
    std::vector<V3> G;
    s.forces(G);
    Real fr = 0;
    for (int i = 0; i < s.numVertices(); ++i) {
        const auto& x = s.positions()[static_cast<size_t>(i)];
        const auto& g = G[static_cast<size_t>(i)];
        fr += (g[0] * x[0] + g[1] * x[1] + g[2] * x[2]) / std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    }
    const Real Kd = -fr / (8 * PI * 6.0 * lam) / (lam * lam - 1);
    std::printf("WLC-POW inflated sphere: K / (2 mu0) = %.4f\n", Kd / (2 * q.Gs));
    CHECK(Kd / (2 * q.Gs) == doctest::Approx(1.0).epsilon(0.01));
}

TEST_CASE("Contact damping and friction: per area, never attractive, opposes slip") {
    ContactParams3D p;
    p.enabled = true; p.epsilon = 1e-3; p.damping_normal = 0.5; p.friction_coeff = 0.3; p.tangential_damping = 10.0;
    const V3 n{0, 1, 0};
    const Real d = 0.8, A = 2.0;
    const Real pn = contactPressure(d, p);
    // at rest: the repulsion alone
    V3 f = contactForce(d, A, n, V3{0, 0, 0}, p);
    CHECK(f[1] == doctest::Approx(pn * A).epsilon(1e-12));
    // approaching (v_n < 0 along n): more push; receding: less, never a pull
    const Real v = 1e-3;
    f = contactForce(d, A, n, V3{0, -v, 0}, p);
    CHECK(f[1] == doctest::Approx((pn + 0.5 * v) * A).epsilon(1e-12));
    f = contactForce(d, A, n, V3{0, 1.0, 0}, p);
    CHECK(f[1] == doctest::Approx(0.0));
    // sliding fast: kinetic friction mu p_n against the slip
    f = contactForce(d, A, n, V3{0.1, 0, 0}, p);
    CHECK(f[0] == doctest::Approx(-0.3 * pn * A).epsilon(1e-12));
    CHECK(f[1] == doctest::Approx(pn * A).epsilon(1e-12));
    // sliding slowly: regularised, gamma_t |v_t|
    f = contactForce(d, A, n, V3{0, 0, 1e-6}, p);
    CHECK(f[2] == doctest::Approx(-10.0 * 1e-6 * A).epsilon(1e-9));
    // two membranes, one sliding past the other: equal and opposite totals
    MembraneParams3D mp;
    Membrane3D a(TriMesh::icosphere(3, 5.0, {10, 16, 16}), mp), b(TriMesh::icosphere(3, 5.0, {20.6, 16, 16}), mp);
    std::vector<V3> FA(a.positions().size(), V3{0, 0, 0}), FB(b.positions().size(), V3{0, 0, 0});
    std::vector<V3> va(a.positions().size(), V3{0, 0, 0}), vb(b.positions().size(), V3{-1e-3, 2e-3, 0});
    membraneContact(a, b, V3{0, 0, 0}, p, FA, FB, &va, &vb);
    const V3 sa = sum(FA), sb = sum(FB);
    std::printf("sliding pair: F_A = (%.3e, %.3e, %.3e), F_A + F_B = (%.1e, %.1e, %.1e)\n", sa[0], sa[1], sa[2],
                sa[0] + sb[0], sa[1] + sb[1], sa[2] + sb[2]);
    CHECK(sa[0] < 0.0);   // pushed apart
    CHECK(sa[1] > 0.0);   // dragged along by B's upward slide
    for (int k = 0; k < 3; ++k)
        CHECK(std::abs(sa[static_cast<size_t>(k)] + sb[static_cast<size_t>(k)]) < 1e-12 * (1 + std::abs(sa[0])));
}

TEST_CASE("Lubrication: Brenner's factor, the correction and a squeeze film between membranes") {
    // Brenner (1961): known values of the exact series
    CHECK(brennerFactor(1.0) == doctest::Approx(2.1255).epsilon(5e-4));
    for (Real h : {0.01, 0.003})   // Cox & Brenner (1967): 1/h + (1/5) ln(1/h) + 0.971
        CHECK(brennerFactor(h) == doctest::Approx(1.0 / h + 0.2 * std::log(1.0 / h) + 0.971).epsilon(0.002));
    LubricationParams3D lp;
    lp.enabled = true;
    const Real mu = 1.0 / 6.0, a = 4.0;
    CHECK(lubricationCoefficient(a, lp.h_c, mu, lp) == doctest::Approx(0.0));
    CHECK(lubricationCoefficient(a, 2.0, mu, lp) == doctest::Approx(0.0));
    // joins with zero slope at h_c, tends to 6 pi mu a^2 / h at small gaps
    const Real e = 1e-4;
    CHECK(lubricationCoefficient(a, lp.h_c - e, mu, lp) < 1e-6);
    CHECK(lubricationCoefficient(a, 0.1, mu, lp) == doctest::Approx(6 * PI * mu * a * a * 0.81 / 0.1).epsilon(1e-12));
    // two spheres closing at V: squeeze force on each, equal and opposite
    MembraneParams3D mp;
    Membrane3D A(TriMesh::icosphere(4, 5.0, {10, 16, 16}), mp), B(TriMesh::icosphere(4, 5.0, {20.4, 16, 16}), mp);
    std::vector<V3> FA(A.positions().size(), V3{0, 0, 0}), FB(B.positions().size(), V3{0, 0, 0});
    std::vector<V3> vA(A.positions().size(), V3{1e-4, 0, 0}), vB(B.positions().size(), V3{-1e-4, 0, 0});
    membraneLubrication(A, B, V3{0, 0, 0}, 2.5, mu, lp, FA, FB, vA, vB);
    const V3 sa = sum(FA), sb = sum(FB);
    const Real xi_expect = lubricationCoefficient(2.5, 0.4, mu, lp);
    std::printf("squeeze film: F_A %.4e, xi V %.4e, F_A + F_B %.1e\n", sa[0], xi_expect * 2e-4, sa[0] + sb[0]);
    CHECK(sa[0] < 0.0);
    CHECK(std::abs(sa[0] + sb[0]) < 1e-12 * std::abs(sa[0]));
    CHECK(-sa[0] == doctest::Approx(xi_expect * 2e-4).epsilon(0.15));   // closest gap 0.4 at one vertex pair
    // receding: the film pulls them back together (lubrication is symmetric)
    for (auto& v : vA) v[0] = -1e-4;
    for (auto& v : vB) v[0] = 1e-4;
    std::fill(FA.begin(), FA.end(), V3{0, 0, 0});
    std::fill(FB.begin(), FB.end(), V3{0, 0, 0});
    membraneLubrication(A, B, V3{0, 0, 0}, 2.5, mu, lp, FA, FB, vA, vB);
    CHECK(sum(FA)[0] > 0.0);
}

TEST_CASE("Adhesion: receptors follow area, Bell kinetics, momentum") {
    MembraneParams3D mp;
    // 1. receptor count does not depend on the mesh
    std::vector<size_t> nrec;
    for (int lev : {3, 4, 5}) {
        AdhesionParams3D a; a.enabled = true;
        Adhesion3D ad(a);
        ad.addMembrane(0, Membrane3D(TriMesh::icosphere(lev, 6.0, {16, 16, 16}), mp));
        nrec.push_back(ad.receptors().size());
    }
    std::printf("receptors at levels 3, 4, 5: %zu %zu %zu (area %.0f)\n", nrec[0], nrec[1], nrec[2], 4 * PI * 36.0);
    CHECK(std::abs(static_cast<double>(nrec[2]) - static_cast<double>(nrec[0])) <= 0.01 * nrec[0]);

    const std::array<Index, 3> n{32, 32, 32};
    const std::array<bool, 6> wall{false, false, true, true, false, false};
    const std::array<bool, 3> per{true, false, true};
    // 2. bound fraction, unloaded bonds: discrete-time stationary value
    {
        AdhesionParams3D a; a.enabled = true; a.receptor_spacing = 0.5; a.wall_adhesion = true; a.cell_cell = false;
        a.wall_ligand_spacing = 0.25; a.d_bond = 1.0; a.wall_k_on = 0.02; a.wall_k_off = 0.01; a.wall_k_bond = 0.0;
        Adhesion3D ad(a);
        std::vector<Membrane3D> caps{Membrane3D(TriMesh::icosphere(4, 6.0, {16, -0.5 + 6.2, 16}), mp)};
        ad.addMembrane(0, caps[0]);
        ad.setWalls(n, wall, {});
        int reach = 0;   // receptors that always have a free ligand in reach
        for (size_t r = 0; r < ad.receptors().size(); ++r)
            if (ad.receptorPosition(caps, static_cast<int>(r))[1] + 0.5 < 0.8) ++reach;
        std::vector<std::vector<V3>> F(1, std::vector<V3>(caps[0].positions().size()));
        double acc = 0; long cnt = 0;
        for (int st = 0; st < 20000; ++st) {
            ad.step(caps, F, n, per);
            if (st > 1000) {
                int b = 0;
                for (const auto& bd : ad.bonds())
                    if (ad.receptorPosition(caps, bd.receptor)[1] + 0.5 < 0.8) ++b;
                acc += b; ++cnt;
            }
        }
        const double pf = 1 - std::exp(-a.wall_k_on), pb = 1 - std::exp(-a.wall_k_off);
        const double frac = acc / cnt / reach, th = pf / (pf + pb * (1 - pf));
        std::printf("bound fraction %.4f, theory %.4f (k_on/(k_on+k_off) = %.4f), %d receptors\n", frac, th,
                    a.wall_k_on / (a.wall_k_on + a.wall_k_off), reach);
        CHECK(frac == doctest::Approx(th).epsilon(0.02));
    }
    // 3. Bell lifetime of loaded bonds
    {
        double meas = 0, expect = 0;
        int nb = 0;
        for (int seed = 1; seed <= 4; ++seed) {
            AdhesionParams3D a; a.enabled = true; a.receptor_spacing = 0.5; a.wall_adhesion = true; a.cell_cell = false;
            a.wall_ligand_spacing = 0.25; a.d_bond = 1.0; a.wall_k_on = 50.0; a.wall_k_off = 0.01; a.wall_k_bond = 0.01;
            a.F_crit = 0.005; a.seed = static_cast<std::uint64_t>(seed);
            Adhesion3D ad(a);
            std::vector<Membrane3D> caps{Membrane3D(TriMesh::icosphere(4, 6.0, {16, -0.5 + 6.2, 16}), mp)};
            ad.addMembrane(0, caps[0]);
            ad.setWalls(n, wall, {});
            std::vector<std::vector<V3>> F(1, std::vector<V3>(caps[0].positions().size()));
            ad.step(caps, F, n, per);   // every receptor in reach binds
            struct Id { int r, l; Real L0; bool alive; };
            std::vector<Id> ids;
            for (const auto& b : ad.bonds()) ids.push_back({b.receptor, b.ligand, b.rest_length, true});
            const Real delta = 1.0;    // F = k delta = 2 F_crit for a bond along the pull
            for (auto& x : caps[0].positions()) x[1] += delta;
            size_t done = 0;
            for (int st = 1; done < ids.size() && st < 100000; ++st) {
                ad.step(caps, F, n, per);
                for (auto& id : ids) {
                    if (!id.alive) continue;
                    bool found = false;
                    for (const auto& b : ad.bonds())
                        if (b.receptor == id.r && b.ligand == id.l && b.rest_length == id.L0) {
                            found = true;
                            if (st == 1) expect += 1.0 / (1.0 - std::exp(-ad.koff(b.force, true)));
                        }
                    if (!found) {
                        id.alive = false; ++done; meas += st;
                        if (st == 1) expect += 1.0 / (1.0 - std::exp(-ad.koff(a.wall_k_bond * delta, true)));
                    }
                }
            }
            nb += static_cast<int>(ids.size());
        }
        std::printf("loaded bonds: mean lifetime %.2f, Bell %.2f, over %d bonds\n", meas / nb, expect / nb, nb);
        CHECK(meas / nb == doctest::Approx(expect / nb).epsilon(0.08));
    }
    // 4. bonds between two cells: equal and opposite, along the pull
    {
        AdhesionParams3D a; a.enabled = true; a.receptor_spacing = 0.5; a.d_bond = 1.5; a.k_on = 5; a.k_off = 0; a.k_bond = 0.01;
        Adhesion3D ad(a);
        std::vector<Membrane3D> caps{Membrane3D(TriMesh::icosphere(4, 5.0, {10, 16, 16}), mp),
                                     Membrane3D(TriMesh::icosphere(4, 5.0, {21, 16, 16}), mp)};
        ad.addMembrane(0, caps[0]);
        ad.addMembrane(1, caps[1]);
        std::vector<std::vector<V3>> F(2);
        for (int i = 0; i < 2; ++i) F[static_cast<size_t>(i)].assign(caps[static_cast<size_t>(i)].positions().size(), V3{0, 0, 0});
        ad.step(caps, F, n, {true, true, true});
        for (auto& x : caps[1].positions()) x[0] += 0.5;
        for (int i = 0; i < 2; ++i) F[static_cast<size_t>(i)].assign(caps[static_cast<size_t>(i)].positions().size(), V3{0, 0, 0});
        ad.step(caps, F, n, {true, true, true});
        const V3 s0 = sum(F[0]), s1 = sum(F[1]);
        std::printf("cell-cell: %zu bonds, F_0 = %.4e, F_0 + F_1 = %.1e\n", ad.bonds().size(), s0[0], s0[0] + s1[0]);
        CHECK(ad.bonds().size() > 10);
        CHECK(s0[0] > 0.0);
        CHECK(std::abs(s0[0] + s1[0]) < 1e-12 * s0[0]);
        CHECK(ad.numBonds(0) == static_cast<int>(ad.bonds().size()));
    }
}
