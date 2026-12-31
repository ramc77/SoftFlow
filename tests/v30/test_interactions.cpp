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
#include <algorithm>
#include <random>

using namespace softflow;
using namespace softflow::nd;

// relative comparisons only (doctest adds an absolute 1 x epsilon by default)
static doctest::Approx rel(double x) { return doctest::Approx(x).scale(0.0); }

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
    CHECK(mu == rel(1.0).epsilon(1e-3));
    CHECK(K == rel(2.0).epsilon(1e-3));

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
    CHECK(Kd / (2 * q.Gs) == rel(1.0).epsilon(0.01));
}

TEST_CASE("Contact damping and friction: per area, never attractive, opposes slip") {
    ContactParams3D p;
    p.enabled = true; p.epsilon = 1e-3; p.damping_normal = 0.5; p.friction_coeff = 0.3; p.slip_regularization = 10.0;
    const V3 n{0, 1, 0};
    const Real d = 0.8, A = 2.0;
    const Real pn = contactPressure(d, p);
    // at rest: the repulsion alone
    V3 f = contactForce(d, A, n, V3{0, 0, 0}, p);
    CHECK(f[1] == rel(pn * A).epsilon(1e-12));
    // approaching (v_n < 0 along n): more push; receding: less, never a pull
    const Real v = 1e-3;
    f = contactForce(d, A, n, V3{0, -v, 0}, p);
    CHECK(f[1] == rel((pn + 0.5 * v) * A).epsilon(1e-12));
    f = contactForce(d, A, n, V3{0, 1.0, 0}, p);
    CHECK(f[1] == 0.0);
    // sliding fast: kinetic friction mu p_n against the slip
    f = contactForce(d, A, n, V3{0.1, 0, 0}, p);
    CHECK(f[0] == rel(-0.3 * pn * A).epsilon(1e-12));
    CHECK(f[1] == rel(pn * A).epsilon(1e-12));
    // sliding slowly: regularised, slip_regularization |v_t|
    f = contactForce(d, A, n, V3{0, 0, 1e-6}, p);
    CHECK(f[2] == rel(-10.0 * 1e-6 * A).epsilon(1e-9));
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

TEST_CASE("Static friction with contact history (Cundall-Strack): sticks, then slides") {
    ContactParams3D p;
    p.enabled = true; p.epsilon = 1e-3; p.friction_model = 1; p.friction_coeff = 0.2;
    p.static_friction_coeff = 0.4;
    const V3 n{0, 1, 0};
    const Real d = 0.8, A = 1.5, v = 4e-3;
    const Real pn = contactPressure(d, p);
    const Real kt = (2.0 / 7.0) * p.power * p.epsilon / p.sigma;
    ContactSpring spr;
    int slip_step = -1;
    for (int st = 1; st <= 400; ++st) {
        const V3 f = contactForce(d, A, n, V3{v, 0, 0}, p, &spr, static_cast<unsigned>(st));
        CHECK(f[1] == rel(pn * A).epsilon(1e-12));
        if (slip_step < 0) {
            if (-f[0] < kt * v * st * A * 0.999) slip_step = st;
            else CHECK(-f[0] == rel(kt * v * st * A).epsilon(1e-9));   // the spring loads linearly
        } else {
            // then stick-slip between the kinetic and the static limits (mu < mu_s)
            CHECK(-f[0] >= 0.2 * pn * A * (1 - 1e-9));
            CHECK(-f[0] <= 0.4 * pn * A * (1 + 1e-9));
        }
    }
    // with mu_s = mu it slides steadily at mu p_n once the spring is loaded
    p.static_friction_coeff = -1.0;
    ContactSpring s1;
    V3 f1{0, 0, 0};
    for (int st = 1; st <= 200; ++st) f1 = contactForce(d, A, n, V3{v, 0, 0}, p, &s1, static_cast<unsigned>(st));
    CHECK(-f1[0] == rel(0.2 * pn * A).epsilon(1e-9));
    p.static_friction_coeff = 0.4;
    // it gave way where the spring reached mu_s p_n
    const int expect = static_cast<int>(std::ceil(0.4 * pn / (kt * v)));
    std::printf("Cundall-Strack: slips at step %d (mu_s p_n / (k_t v) = %d)\n", slip_step, expect);
    CHECK(std::abs(slip_step - expect) <= 1);
    // the spring rotates with the contact normal and keeps its length
    ContactSpring s2;
    s2.xi = {0.01, 0, 0};
    const V3 n2{std::sin(0.3), std::cos(0.3), 0};
    contactForce(d, A, n2, V3{0, 0, 0}, p, &s2, 1);
    CHECK(std::abs(s2.xi[0] * n2[0] + s2.xi[1] * n2[1]) < 1e-15);
    CHECK(std::sqrt(s2.xi[0] * s2.xi[0] + s2.xi[1] * s2.xi[1]) == rel(0.01));
}

TEST_CASE("Lubrication: Brenner's factor, the correction and a squeeze film between membranes") {
    // Brenner (1961): known values of the exact series
    CHECK(brennerFactor(1.0) == rel(2.1255).epsilon(5e-4));
    for (Real h : {0.01, 0.003})   // Cox & Brenner (1967): 1/h + (1/5) ln(1/h) + 0.971
        CHECK(brennerFactor(h) == rel(1.0 / h + 0.2 * std::log(1.0 / h) + 0.971).epsilon(0.002));
    LubricationParams3D lp;
    lp.enabled = true;
    const Real mu = 1.0 / 6.0, a = 4.0;
    CHECK(lubricationCoefficient(a, lp.h_c, mu, lp) == 0.0);
    CHECK(lubricationCoefficient(a, 2.0, mu, lp) == 0.0);
    // joins with zero slope at h_c, tends to 6 pi mu a^2 / h at small gaps
    const Real e = 1e-4;
    CHECK(lubricationCoefficient(a, lp.h_c - e, mu, lp) < 1e-6);
    CHECK(lubricationCoefficient(a, 0.1, mu, lp) == rel(6 * PI * mu * a * a * 0.81 / 0.1).epsilon(1e-12));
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
    CHECK(-sa[0] == rel(xi_expect * 2e-4).epsilon(0.15));   // closest gap 0.4 at one vertex pair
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
        CHECK(frac == rel(th).epsilon(0.02));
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
                            if (st == 1) expect += 1.0 / (1.0 - std::exp(-ad.koff(b.force, Adhesion3D::WALL)));
                        }
                    if (!found) {
                        id.alive = false; ++done; meas += st;
                        if (st == 1) expect += 1.0 / (1.0 - std::exp(-ad.koff(a.wall_k_bond * delta, Adhesion3D::WALL)));
                    }
                }
            }
            nb += static_cast<int>(ids.size());
        }
        std::printf("loaded bonds: mean lifetime %.2f, Bell %.2f, over %d bonds\n", meas / nb, expect / nb, nb);
        CHECK(meas / nb == rel(expect / nb).epsilon(0.08));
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

TEST_CASE("Adhesion rules: types, walls, obstacles, several bonds per site, competing channels") {
    MembraneParams3D mp;
    const std::array<Index, 3> n{40, 32, 32};
    // 1. pair rules: types 0-0 may bond, 0-1 may not
    {
        AdhesionParams3D a; a.enabled = true; a.receptor_spacing = 0.5; a.d_bond = 1.5; a.k_on = 5; a.k_off = 0;
        a.pair_allowed = {{1, 0}, {0, 0}};
        for (int t1 : {0, 1}) {
            Adhesion3D ad(a);
            std::vector<Membrane3D> caps{Membrane3D(TriMesh::icosphere(4, 5.0, {10, 16, 16}), mp),
                                         Membrane3D(TriMesh::icosphere(4, 5.0, {21, 16, 16}), mp)};
            ad.addMembrane(0, caps[0], 0);
            ad.addMembrane(1, caps[1], t1);
            std::vector<std::vector<V3>> F{std::vector<V3>(caps[0].positions().size()), std::vector<V3>(caps[1].positions().size())};
            ad.step(caps, F, n, {true, true, true});
            std::printf("types 0 and %d: %zu bonds\n", t1, ad.bonds().size());
            if (t1 == 0) CHECK(ad.bonds().size() > 10); else CHECK(ad.bonds().empty());
        }
    }
    // 2. wall_types; 3. obstacle ligands with their own rates; 4. several bonds per receptor
    auto sitting = [&](AdhesionParams3D a, int type, std::vector<V3> obstacle, int steps) {
        Adhesion3D ad(a);
        std::vector<Membrane3D> caps{Membrane3D(TriMesh::icosphere(4, 6.0, {16, -0.5 + 6.2, 16}), mp)};
        ad.addMembrane(0, caps[0], type);
        ad.setWalls(n, {false, false, true, true, false, false}, {});
        ad.addLigands(obstacle);
        std::vector<std::vector<V3>> F(1, std::vector<V3>(caps[0].positions().size()));
        double wall = 0, obs = 0; long cnt = 0;
        for (int st = 0; st < steps; ++st) {
            ad.step(caps, F, n, {true, false, true});
            if (st > steps / 10) {
                for (const auto& b : ad.bonds()) (ad.bondKind(b) == Adhesion3D::WALL ? wall : obs) += 1;
                ++cnt;
            }
        }
        // per-receptor and per-ligand counts never exceed the limits
        std::vector<int> nr(ad.receptors().size()), nl(ad.ligands().size());
        for (const auto& b : ad.bonds()) { ++nr[static_cast<size_t>(b.receptor)]; if (b.ligand >= 0) ++nl[static_cast<size_t>(b.ligand)]; }
        CHECK(*std::max_element(nr.begin(), nr.end()) <= a.max_bonds_per_receptor);
        if (!nl.empty()) CHECK(*std::max_element(nl.begin(), nl.end()) <= a.max_bonds_per_ligand);
        return std::array<double, 3>{wall / std::max<long>(cnt, 1), obs / std::max<long>(cnt, 1),
                                     static_cast<double>(*std::max_element(nr.begin(), nr.end()))};
    };
    AdhesionParams3D a; a.enabled = true; a.receptor_spacing = 0.5; a.wall_adhesion = true; a.cell_cell = false;
    a.wall_ligand_spacing = 0.25; a.d_bond = 1.0; a.wall_k_on = 0.02; a.wall_k_off = 0.01; a.wall_k_bond = 0.0;
    a.wall_types = {1};
    CHECK(sitting(a, 0, {}, 200)[0] == 0.0);    // type 0 may not bind walls
    CHECK(sitting(a, 1, {}, 200)[0] > 0.0);
    a.wall_types.clear();
    // a ligand layer just under the wall on an "obstacle", unbinding three times faster
    std::vector<V3> lay;
    for (Real x = 0.125; x < 40; x += 0.25)
        for (Real z = 0.125; z < 32; z += 0.25) lay.push_back({x - 0.5, -0.5, z - 0.5});
    AdhesionParams3D b = a;
    b.wall_adhesion = false; b.obstacle_adhesion = true; b.obstacle_k_off = 0.03;
    const auto ob = sitting(b, 0, lay, 6000);
    const auto wl = sitting(a, 0, {}, 6000);
    std::printf("bonds: wall ligands %.1f, obstacle ligands (k_off x 3) %.1f; ratio %.3f, expected %.3f\n", wl[0], ob[1],
                ob[1] / wl[0], (0.02 / 0.05) / (0.02 / 0.03));
    CHECK(ob[1] / wl[0] == rel((0.02 / 0.05) / (0.02 / 0.03)).epsilon(0.06));
    // competing channels: both kinds in reach, equal off rates, k_on 0.02 against 0.01
    AdhesionParams3D c = a;
    c.obstacle_adhesion = true; c.obstacle_k_on = 0.01; c.obstacle_k_off = 0.01; c.wall_ligand_spacing = 0.25;
    const auto both = sitting(c, 0, lay, 6000);
    std::printf("competing: wall %.1f, obstacle %.1f bonds, ratio %.3f (k_on ratio 2)\n", both[0], both[1], both[0] / both[1]);
    CHECK(both[0] / both[1] == rel(2.0).epsilon(0.08));
    // several bonds per receptor
    AdhesionParams3D m = a;
    m.max_bonds_per_receptor = 3; m.wall_k_on = 0.5; m.wall_k_off = 0.001;
    const auto mb = sitting(m, 0, {}, 300);
    std::printf("max_bonds_per_receptor 3: %.1f bonds, largest per receptor %.0f\n", mb[0], mb[2]);
    CHECK(mb[2] == 3.0);
    // the wall's catch-slip rates
    AdhesionParams3D cs; cs.use_catch_slip = true; cs.wall_k_off_catch = 0.2; cs.wall_k_off_slip = 0.0;
    Adhesion3D adc(cs);
    CHECK(adc.koff(0.0, Adhesion3D::WALL) == rel(0.2));
    CHECK(adc.koff(0.0, Adhesion3D::OBSTACLE) == rel(0.2));
    CHECK(adc.koff(0.0, Adhesion3D::CELL) == rel(cs.k_off_catch + cs.k_off_slip));
}

TEST_CASE("Rigid sphere against a capsule: contact and squeeze film match a meshed sphere, torque") {
    MembraneParams3D mp;
    const Membrane3D cap(TriMesh::icosphere(4, 5.0, {10, 16, 16}), mp);
    const V3 c{20.6, 16, 16};
    const Real R = 5.0;
    const Membrane3D ball(TriMesh::icosphere(5, R, c), mp);   // the same sphere as a fine mesh
    // contact
    ContactParams3D p;
    p.enabled = true;
    std::vector<V3> F1(cap.positions().size(), V3{0, 0, 0}), F2 = F1, Fb(ball.positions().size(), V3{0, 0, 0});
    V3 tq;
    const V3 fs = sphereMembraneContact(cap, c, R, V3{0, 0, 0}, V3{0, 0, 0}, p, F1, nullptr, nullptr, tq);
    const V3 fm = membraneContact(cap, ball, V3{0, 0, 0}, p, F2, Fb);
    std::printf("sphere-capsule contact: analytic sphere %.5e, meshed sphere %.5e; torque %.1e\n", fs[0], fm[0],
                std::abs(tq[0]) + std::abs(tq[1]) + std::abs(tq[2]));
    CHECK(fs[0] < 0.0);
    CHECK(fs[0] == rel(fm[0]).epsilon(0.03));
    CHECK(std::abs(tq[0]) + std::abs(tq[1]) + std::abs(tq[2]) < 1e-12);   // radial forces: no torque
    // sliding friction on the sphere's surface gives it a torque R x f_t
    p.friction_coeff = 0.3;
    std::vector<V3> F3(cap.positions().size(), V3{0, 0, 0});
    std::vector<V3> vcap(cap.positions().size(), V3{0, 1e-3, 0});
    const V3 ff = sphereMembraneContact(cap, c, R, V3{0, 0, 0}, V3{0, 0, 0}, p, F3, &vcap, nullptr, tq);
    std::printf("with friction: force on membrane y %.3e, torque on sphere z %.3e (R F_y %.3e)\n", ff[1], tq[2], R * ff[1]);
    CHECK(ff[1] < 0.0);                                        // the membrane is held back
    CHECK(tq[2] == rel(R * ff[1]).epsilon(0.02));  // the arm is -R x on the sphere's near side
    // squeeze film: the sphere approaching the capsule against two meshes
    LubricationParams3D lp;
    lp.enabled = true;
    const Real mu = 1.0 / 6.0, ac = std::sqrt(cap.area() / (4 * PI)), aeff = R * ac / (R + ac);
    std::vector<V3> G1(cap.positions().size(), V3{0, 0, 0}), G2 = G1, Gb(ball.positions().size(), V3{0, 0, 0});
    const std::vector<V3> vc(cap.positions().size(), V3{1e-4, 0, 0});
    const std::vector<V3> vb(ball.positions().size(), V3{-1e-4, 0, 0});
    const Membrane3D near(TriMesh::icosphere(4, 5.0, {10.0, 16, 16}), mp);
    const V3 cn{20.4, 16, 16};
    const Membrane3D ballN(TriMesh::icosphere(5, R, cn), mp);
    const V3 ls = sphereMembraneLubrication(near, cn, R, V3{-1e-4, 0, 0}, V3{0, 0, 0}, aeff, mu, lp, G1, vc, tq);
    const V3 lm = membraneLubrication(near, ballN, V3{0, 0, 0}, aeff, mu, lp, G2, Gb, vc, vb);
    std::printf("sphere-capsule squeeze film: analytic sphere %.5e, meshed sphere %.5e\n", ls[0], lm[0]);
    CHECK(ls[0] < 0.0);
    CHECK(ls[0] == rel(lm[0]).epsilon(0.15));
}

TEST_CASE("Hookean spring network and membrane viscosity on the mesh edges") {
    // lattice moduli of linear springs k = 4 Gs / sqrt(3): mu = Gs, K = 2 Gs
    const Real k = 4.0 / std::sqrt(3.0), Acell = std::sqrt(3.0) / 2.0, e = 1e-4;
    auto energy = [&](Real Fxx, Real Fyy) {
        Real E = 0;
        for (int j = 0; j < 3; ++j) {
            const Real a = j * PI / 3;
            const Real l = std::hypot(Fxx * std::cos(a), Fyy * std::sin(a));
            E += 0.5 * k * (l - 1.0) * (l - 1.0);
        }
        return E / Acell;
    };
    const Real mu = energy(1 + e, 1 - e) / (2 * e * e), K = energy(1 + e, 1 + e) / (2 * e * e);
    std::printf("Hookean lattice: mu %.5f (target 1), K %.5f (target 2)\n", mu, K);
    CHECK(mu == rel(1.0).epsilon(1e-3));
    CHECK(K == rel(2.0).epsilon(1e-3));
    // the same coefficient for dashpots: a lattice sheared at rate D_xy has shear stress 2 eta D_xy
    {
        const Real eta = 1.0, gam = 4.0 * eta / std::sqrt(3.0), D = 1e-3;
        Real sxy = 0;
        for (int j = 0; j < 3; ++j) {
            const Real a = j * PI / 3, ex = std::cos(a), ey = std::sin(a);
            const Real ldot = 2 * D * ex * ey;           // r . D r for a unit edge, D = [[0, D], [D, 0]]
            sxy += gam * ldot * ex * ey;                  // virial: f (along the edge) x r
        }
        sxy /= Acell;
        std::printf("dashpot lattice: shear stress / (2 eta D) = %.5f\n", sxy / (2 * eta * D));
        CHECK(sxy / (2 * eta * D) == rel(1.0).epsilon(1e-9));
    }
    MembraneParams3D p;
    p.law = MembraneLaw3D::HOOKEAN; p.Gs = 0.01; p.kb = 0.01; p.kA = 0.1; p.kV = 0.1;
    Membrane3D mem(TriMesh::redCell(3, 5.0), p);
    std::mt19937 rng(5);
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
    std::printf("Hookean gradient check %.1e\n", worst / sc);
    CHECK(worst / sc < 1e-5);
    auto radialTension = [](const Membrane3D& s, const std::vector<V3>& G, Real R) {
        Real fr = 0;
        for (int i = 0; i < s.numVertices(); ++i) {
            const auto& x = s.positions()[static_cast<size_t>(i)];
            const auto& g = G[static_cast<size_t>(i)];
            fr += (g[0] * x[0] + g[1] * x[1] + g[2] * x[2]) / std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        }
        return -fr / (8 * PI * R);
    };
    // inflated sphere: K = 2 Gs
    {
        MembraneParams3D q; q.law = MembraneLaw3D::HOOKEAN; q.Gs = 0.01;
        Membrane3D s(TriMesh::icosphere(4, 6.0), q);
        const Real lam = 1.002;
        for (auto& v : s.positions()) v = {lam * v[0], lam * v[1], lam * v[2]};
        std::vector<V3> G;
        s.forces(G);
        const Real Kd = radialTension(s, G, 6.0 * lam) / (lam * lam - 1);
        std::printf("Hookean inflated sphere: K / (2 Gs) = %.4f\n", Kd / (2 * q.Gs));
        CHECK(Kd / (2 * q.Gs) == rel(1.0).epsilon(0.01));
    }
    // inflating at a steady rate: viscous tension 2 eta_m times the area strain rate
    {
        MembraneParams3D q; q.eta_m = 0.5;
        Membrane3D s(TriMesh::icosphere(4, 6.0), q);
        std::vector<V3> G(s.positions().size(), V3{0, 0, 0});
        s.addViscousForces(G);   // records the lengths
        for (auto& g : G) CHECK(g[0] == 0.0);
        const Real lam = 1.0 + 1e-5;
        for (auto& v : s.positions()) v = {lam * v[0], lam * v[1], lam * v[2]};
        s.addViscousForces(G);
        const Real T = radialTension(s, G, 6.0 * lam);
        std::printf("viscous inflation: tension / (2 eta_m dalpha/dt) = %.4f\n", T / (2 * q.eta_m * (lam * lam - 1)));
        CHECK(T / (2 * q.eta_m * (lam * lam - 1)) == rel(1.0).epsilon(0.015));
        const V3 tot = sum(G);
        CHECK(std::abs(tot[0]) + std::abs(tot[1]) + std::abs(tot[2]) < 1e-15);   // no net force
    }
}

TEST_CASE("Rigid sphere contact: the pressure law integrated over the sphere agrees with a meshed sphere") {
    ContactParams3D p;
    p.enabled = true;
    MembraneParams3D mp;
    const Real R = 5.0;
    for (Real h : {0.3, 0.6, 1.0}) {
        // sphere against sphere: the second one meshed finely
        const Membrane3D mesh(TriMesh::icosphere(5, R, {20.0 + 2 * R + h, 16, 16}), mp);
        std::vector<V3> F(mesh.positions().size(), V3{0, 0, 0});
        V3 tq;
        const V3 fm = sphereMembraneContact(mesh, {20, 16, 16}, R, V3{0, 0, 0}, V3{0, 0, 0}, p, F, nullptr, nullptr, tq);
        const V3 fr = rigidContactForce(h, R, R, V3{-1, 0, 0}, V3{0, 0, 0}, p);
        // sphere against a flat wall
        WallDistance w({64, 64, 64}, {false, false, true, false, false, false}, [](Index, Index, Index) { return false; });
        const Membrane3D m2(TriMesh::icosphere(5, R, {32, -0.5 + R + h, 32}), mp);
        std::vector<V3> F2(m2.positions().size(), V3{0, 0, 0});
        const V3 fw = wallContact(m2, w, p, F2);
        const V3 frw = rigidContactForce(h, R, 0.0, V3{0, 1, 0}, V3{0, 0, 0}, p);
        std::printf("gap %.1f: sphere-sphere %.4e (meshed %.4e), sphere-wall %.4e (meshed %.4e)\n", h, fr[0], -fm[0],
                    frw[1], fw[1]);
        CHECK(fr[0] == rel(-fm[0]).epsilon(0.01));
        CHECK(frw[1] == rel(fw[1]).epsilon(0.01));
    }
    // dashpot and friction on the contact area; Cundall-Strack spring
    p.damping_normal = 0.5; p.friction_coeff = 0.3; p.friction_model = 1;
    ContactSpring spr;
    const V3 f0 = rigidContactForce(0.5, 5.0, 5.0, V3{0, 1, 0}, V3{0, 0, 0}, p, &spr, 1);
    const V3 f1 = rigidContactForce(0.5, 5.0, 5.0, V3{0, 1, 0}, V3{1e-3, -1e-4, 0}, p, &spr, 2);
    CHECK(f1[1] == rel(f0[1] + 0.5 * 1e-4 * 2 * PI * 2.5 * 1.0).epsilon(1e-9));   // A = 2 pi R_eff (rc - h)
    CHECK(f1[0] < 0.0);
    CHECK(-f1[0] <= 0.3 * f1[1] * (1 + 1e-12));
}

TEST_CASE("Wall distance to solid nodes wraps across periodic axes") {
    // A post near x = 0 in a box periodic in x: a point just across the seam
    // sees it, and unwrapped positions (capsule vertices a period on) see the
    // same distances as inside the box.
    const std::array<Index, 3> n{40, 20, 20};
    const std::array<bool, 6> walls{false, false, true, true, false, false};
    auto post = [](Index x, Index y, Index) { return x <= 1 && y >= 8 && y <= 11; };
    WallDistance w(n, walls, post, {}, {true, false, false});
    V3 away;
    CHECK(w.distance({38.5, 9.5, 10.0}, away) == doctest::Approx(1.0).epsilon(1e-12));   // across the seam
    CHECK(away[0] < 0.0);                                                                // pushed away from the post
    const Real d0 = w.distance({5.0, 9.5, 10.0}, away);
    CHECK(d0 == doctest::Approx(3.5).epsilon(1e-12));
    CHECK(w.distance({45.0, 9.5, 10.0}, away) == doctest::Approx(d0).epsilon(1e-12));    // one period on
    CHECK(w.distance({-35.0, 9.5, 10.0}, away) == doctest::Approx(d0).epsilon(1e-12));   // one period back
}
