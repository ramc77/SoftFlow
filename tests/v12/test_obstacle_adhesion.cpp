// v1.2 fix 5: capsules bind to ligand sites on obstacles; typed anchors.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "membrane/adhesion.h"
#include "membrane/capsule_system.h"
#include "geometry/circle_obstacle.h"
#include "geometry/rect_obstacle.h"
#include <cmath>
#include <memory>

using namespace softflow;

TEST_CASE("obstacle adhesion: bonds form to a circular pillar and pull toward it") {
    AdhesionParams ap;
    ap.enabled = true;
    ap.obstacle_adhesion = true;
    ap.wall_k_on = 0.05;          // obstacle_k_on < 0 -> uses wall_k_on
    ap.wall_k_off = 0.0;
    ap.d_bond = 1.5;
    ap.obstacle_ligand_spacing = 1.0;
    auto pillar = std::make_shared<CircleObstacle>(100.0, 50.0, 10.0);
    CapsuleSystem caps;
    MembraneParams mp;
    const Real R = 8.0;
    caps.addCapsule(Vec2d{100.0 + 10.0 + R + 0.8, 50.0}, R, 80, mp, 0);
    AdhesionModel adh(ap, 11);
    adh.setObstacles({pillar});
    for (int s = 0; s < 400; ++s) { caps.clearAllForces(); adh.update(caps, 1.0, 0.5, 99.0, 0, 200); }
    REQUIRE(adh.getNumBonds() > 0);
    for (const auto& b : adh.getBonds()) {
        CHECK(b.a.kind == AnchorKind::Capsule);
        CHECK(b.b.kind == AnchorKind::Obstacle);
        CHECK(b.b.index == 0);
        CHECK(b.capsule_j == -3);      // legacy view: -(3 + k)
    }
    // Pull the capsule away from the pillar (+x): bonds stretch, net force -x.
    for (auto& p : caps[0].positions()) p.x += 0.4;
    AdhesionParams frozen = ap; frozen.wall_k_on = 0.0;
    AdhesionModel pull(frozen, 12);
    pull.setObstacles({pillar});
    pull.getBondsMutable() = adh.getBonds();
    pull.syncAfterExternalChange(caps, 0.5, 99.0, 0, 200);
    caps.clearAllForces();
    pull.update(caps, 1.0, 0.5, 99.0, 0, 200);
    Real Fx = 0.0;
    for (const auto& f : caps[0].forces()) Fx += f.x;
    CHECK(Fx < 0.0);
}

TEST_CASE("obstacle adhesion: ligand occupancy is limited to one bond per site") {
    AdhesionParams ap;
    ap.enabled = true;
    ap.obstacle_adhesion = true;
    ap.wall_k_on = 1.0;           // bind as fast as possible
    ap.wall_k_off = 0.0;
    ap.d_bond = 3.0;
    ap.receptor_spacing = 0.25;   // many receptors per ligand
    ap.obstacle_ligand_spacing = 2.0;
    auto block = std::make_shared<RectObstacle>(90.0, 30.0, 110.0, 40.0);
    CapsuleSystem caps;
    MembraneParams mp;
    caps.addCapsule(Vec2d{100.0, 40.0 + 6.0 + 1.0}, 6.0, 120, mp, 0);
    AdhesionModel adh(ap, 2);
    adh.setObstacles({block});
    for (int s = 0; s < 50; ++s) { caps.clearAllForces(); adh.update(caps, 1.0, 0.5, 99.0, 0, 200); }
    std::vector<int> occ(adh.obstacleSites(0).size(), 0);
    for (const auto& b : adh.getBonds()) occ[b.b.site]++;
    for (int o : occ) CHECK(o <= 1);
    CHECK(adh.getNumBonds() > 0);
}

TEST_CASE("catch-slip: wall rates are used for surface bonds") {
    AdhesionParams ap;
    ap.enabled = true;
    ap.wall_adhesion = true;
    ap.use_catch_slip = true;
    ap.k_off_catch = 0.0; ap.k_off_slip = 0.0;       // cell-cell bonds never break
    ap.wall_k_off_catch = 1e6; ap.wall_k_off_slip = 0.0; // wall bonds break at once
    ap.wall_k_on = 0.0;
    CapsuleSystem caps;
    MembraneParams mp;
    caps.addCapsule(Vec2d{50, 9.5}, 8.0, 64, mp, 0);
    AdhesionModel adh(ap, 9);
    adh.update(caps, 1.0, 0.5, 60.0, 0, 200);
    Bond b; b.a = {AnchorKind::Capsule, 0, 0}; b.b = {AnchorKind::Wall, 0, 10}; b.rest_length = 1.0;
    adh.getBondsMutable() = {b};
    adh.syncAfterExternalChange(caps, 0.5, 60.0, 0, 200);
    adh.update(caps, 1.0, 0.5, 60.0, 0, 200);
    CHECK(adh.getNumBonds() == 0);   // v1.1 used k_off_catch/slip (= 0) for wall bonds too
}
