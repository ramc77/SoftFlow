// v1.2 fix 1: adhesion does not depend on the membrane mesh.
//
// A capsule is held at a fixed gap from the bottom wall, which carries ligand
// sites. With formation and breaking running at fixed geometry, the steady
// number of bonds per unit contact length, and the total adhesive pull at a
// fixed stretch, must not change when the membrane is refined (v1.1 formed
// bonds node-to-node, so both grew with the node count).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "membrane/adhesion.h"
#include "membrane/capsule_system.h"
#include <cmath>
#include <vector>

using namespace softflow;

namespace {

struct Result { Real mean_bonds; Real pull; };

Result run(int nodes, uint64_t seed) {
    AdhesionParams ap;
    ap.enabled = true;
    ap.wall_adhesion = true;
    ap.wall_k_on = 0.02;
    ap.wall_k_off = 0.01;
    ap.F_crit = 1e9;              // force-free kinetics: steady state = k_on/(k_on+k_off) per reachable receptor
    ap.wall_k_bond = 0.05;
    ap.d_bond = 1.5;
    ap.receptor_spacing = 1.0;
    ap.wall_receptor_spacing = 0.5;   // ligands in excess: occupancy limited by receptors
    CapsuleSystem caps;
    MembraneParams mp;
    const Real R = 10.0;
    caps.addCapsule(Vec2d{100.0, 0.5 + R + 0.5}, R, nodes, mp, 0);
    AdhesionModel adh(ap, seed);
    double sum = 0.0;
    int count = 0;
    const int steps = 6000;
    for (int s = 0; s < steps; ++s) {
        caps.clearAllForces();
        adh.update(caps, 1.0, 0.5, 60.0, 0, 200);
        if (s > 1000) { sum += adh.getNumBonds(); ++count; }
    }
    // Pull test at fixed stretch: displace the capsule up by delta (frozen
    // bonds: no breaking or formation), measure the total bond force.
    AdhesionParams frozen = ap;
    frozen.wall_k_on = 0.0;
    frozen.wall_k_off = 0.0;
    AdhesionModel pull(frozen, seed + 1);
    pull.getBondsMutable() = adh.getBonds();
    pull.syncAfterExternalChange(caps, 0.5, 60.0, 0, 200);
    for (auto& p : caps[0].positions()) p.y += 0.3;
    caps.clearAllForces();
    pull.update(caps, 1.0, 0.5, 60.0, 0, 200);
    Real Fy = 0.0;
    for (const auto& f : caps[0].forces()) Fy += f.y;
    const Real per_bond = (pull.getNumBonds() > 0) ? -Fy / pull.getNumBonds() : 0.0;
    return {sum / count, per_bond};
}

}  // namespace

TEST_CASE("adhesion: steady bond number is independent of the membrane node count") {
    std::vector<int> N = {48, 96, 192};
    std::vector<Real> mean;
    for (int n : N) {
        // Average a few seeds to keep the stochastic error below ~2 %.
        Real m = 0.0;
        for (uint64_t s = 1; s <= 4; ++s) m += run(n, 1000 * s + n).mean_bonds;
        mean.push_back(m / 4.0);
        MESSAGE("nodes = " << n << "  mean bonds = " << mean.back());
    }
    REQUIRE(mean[0] > 3.0);
    for (size_t i = 1; i < mean.size(); ++i) {
        INFO("nodes " << N[i] << " vs " << N[0]);
        CHECK(std::abs(mean[i] - mean[0]) / mean[0] < 0.06);
    }
}

TEST_CASE("adhesion: force per bond at fixed stretch is independent of the node count") {
    std::vector<Real> f;
    for (int n : {48, 96, 192}) f.push_back(run(n, 77 + n).pull);
    for (size_t i = 1; i < f.size(); ++i) CHECK(std::abs(f[i] - f[0]) / f[0] < 0.05);
}

TEST_CASE("adhesion: receptor count follows receptor_spacing, not nodes") {
    AdhesionParams ap;
    ap.enabled = true;
    ap.receptor_spacing = 2.0;
    MembraneParams mp;
    for (int n : {32, 64, 128}) {
        CapsuleSystem caps;
        caps.addCapsule(Vec2d{50, 50}, 8.0, n, mp, 0);
        AdhesionModel adh(ap, 1);
        const int nr = adh.numReceptors(caps, 0);
        // perimeter of the n-gon ~ 2 pi R -> 25 receptors at spacing 2
        CHECK(std::abs(nr - 25) <= 1);
    }
}

TEST_CASE("adhesion: bonds are tension-only by default") {
    AdhesionParams ap;
    ap.enabled = true;
    ap.wall_adhesion = true;
    ap.wall_k_on = 0.0; ap.wall_k_off = 0.0;
    CapsuleSystem caps;
    MembraneParams mp;
    caps.addCapsule(Vec2d{50, 12}, 8.0, 64, mp, 0);
    AdhesionModel adh(ap, 3);
    // One bond with rest length 3 while the receptor is ~3.5 away, then push
    // the capsule toward the wall: compressed bond must carry no force.
    const auto rp = adh.receptorPositions(caps, 0);
    int r = 0;
    for (int k = 1; k < static_cast<int>(rp.size()); ++k) if (rp[k].y < rp[r].y) r = k;
    adh.update(caps, 1.0, 0.5, 60.0, 0, 200);   // builds the wall sites
    int site = static_cast<int>(std::floor(rp[r].x / ap.wall_receptor_spacing));
    Bond b; b.a = {AnchorKind::Capsule, 0, r}; b.b = {AnchorKind::Wall, 0, site};
    b.rest_length = (adh.wallSites(0)[site] - rp[r]).norm() + 1.0;   // compressed by 1
    adh.getBondsMutable() = {b};
    adh.syncAfterExternalChange(caps, 0.5, 60.0, 0, 200);
    caps.clearAllForces();
    adh.update(caps, 1.0, 0.5, 60.0, 0, 200);
    REQUIRE(adh.getNumBonds() == 1);
    CHECK(adh.getBonds()[0].current_force == 0.0);
    Real fn = 0.0;
    for (const auto& f : caps[0].forces()) fn += std::abs(f.x) + std::abs(f.y);
    CHECK(fn == 0.0);
}

TEST_CASE("adhesion: periodic wall sites close the seam without a duplicate") {
    AdhesionParams ap;
    ap.enabled = true;
    ap.wall_adhesion = true;
    ap.wall_receptor_spacing = 3.0;
    CapsuleSystem caps;
    AdhesionModel adh(ap, 5);
    adh.update(caps, 1.0, 0.5, 40.0, 100, 100);
    const auto& s = adh.wallSites(0);
    REQUIRE(s.size() == 33);                   // round(100/3)
    const Real gap_seam = (s.front().x + 100.0) - s.back().x;
    const Real gap_in = s[1].x - s[0].x;
    CHECK(gap_seam == doctest::Approx(gap_in));
}
