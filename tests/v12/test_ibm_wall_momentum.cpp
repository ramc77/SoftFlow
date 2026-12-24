// v1.2 fix 10/17/4: IBM spreading next to solids conserves momentum, and
// spreading is deterministic.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "coupling/immersed_boundary.h"
#include "lbm/lattice_field.h"
#include "membrane/capsule_system.h"
#include <cmath>

using namespace softflow;

namespace {
Vec2d fluidForce(const LatticeField& f) {
    Vec2d s{0, 0};
    for (int n = 0; n < f.size(); ++n) {
        if (f.cellTypeData()[n] == CellType::SOLID) continue;
        s.x += f.FxData()[n]; s.y += f.FyData()[n];
    }
    return s;
}
}  // namespace

TEST_CASE("IBM: force spread next to a wall reaches the fluid in full") {
    LatticeField field(40, 30);
    for (int x = 0; x < 40; ++x) { field.setCellType(x, 0, CellType::SOLID); field.setCellType(x, 29, CellType::SOLID); }
    CapsuleSystem caps;
    MembraneParams mp;
    caps.addCapsule(Vec2d{20.0, 6.2}, 5.0, 40, mp, 0);   // bottom nodes at y ~ 1.2: stencil reaches y = 0
    Vec2d Ftot{0, 0};
    for (int k = 0; k < caps[0].numNodes(); ++k) {
        caps[0].forces()[k] = Vec2d{0.01 * std::cos(0.3 * k), 0.02};
        Ftot += caps[0].forces()[k];
    }
    ImmersedBoundary ibm;
    ibm.setWallRenormalization(true);
    field.clearForces();
    ibm.spreadForces(caps, field);
    const Vec2d Ff = fluidForce(field);
    CHECK(ibm.lastBalance().renormalized_markers > 0);
    CHECK(std::abs(Ff.x - Ftot.x) < 1e-12);
    CHECK(std::abs(Ff.y - Ftot.y) < 1e-12);

    // v1.1 behaviour: part of the force is deposited on solid nodes and lost.
    ImmersedBoundary old;
    old.setWallRenormalization(false);
    field.clearForces();
    old.spreadForces(caps, field);
    const Vec2d Fo = fluidForce(field);
    CHECK(Fo.y < Ftot.y - 1e-6);
}

TEST_CASE("IBM: away from walls the weights are untouched (partition of unity)") {
    LatticeField field(40, 30);
    CapsuleSystem caps;
    MembraneParams mp;
    caps.addCapsule(Vec2d{20.0, 15.0}, 4.0, 30, mp, 0);
    for (int k = 0; k < 30; ++k) caps[0].forces()[k] = Vec2d{0.0, 1.0};
    ImmersedBoundary ibm;
    field.clearForces();
    ibm.spreadForces(caps, field);
    CHECK(ibm.lastBalance().renormalized_markers == 0);
    CHECK(fluidForce(field).y == doctest::Approx(30.0).epsilon(1e-12));
}
