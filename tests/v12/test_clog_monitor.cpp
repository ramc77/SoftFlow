// v1.2 fix 3: the clog monitor sees arches in the throat and runs one
// declogging protocol.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "analysis/clog_monitor.h"
#include "lbm/lattice_field.h"
#include "membrane/capsule_system.h"
#include "geometry/circle_obstacle.h"
#include <memory>

using namespace softflow;

namespace {
// Throat between a pillar (centre (60, 20), r = 12, top at y = 32) and the
// top wall at y = 49.5: aperture y in [32, 49.5].
std::shared_ptr<Obstacle> pillar() { return std::make_shared<CircleObstacle>(60.0, 20.0, 12.0); }

ClogMonitorParams mp() {
    ClogMonitorParams p;
    p.throat_x = 60.0; p.throat_y0 = 32.0; p.throat_y1 = 49.5;
    p.surface_a = 0; p.surface_b = -2;
    p.contact_tol = 1.5;
    p.baseline_flux = 1.0;
    p.clog_flux_fraction = 0.05;
    p.clog_min_steps = 10;
    p.declog_mode = 1; p.declog_delay_steps = 5; p.declog_steps = 20; p.declog_strength = -1.0;
    p.flux_output_interval = 0;
    p.output_prefix = "test_clog";
    return p;
}
}  // namespace

TEST_CASE("clog monitor: an arch between pillar tip and wall is found") {
    ClogMonitor mon(mp(), 1.5, 0.5, 49.5, 0, "/tmp");
    mon.setObstacles({pillar()});
    CapsuleSystem caps;
    MembraneParams m;
    // Three discs stacked across the 17.5-wide aperture (radius 2.9, touching).
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 6.0}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 12.0}, 2.9, 24, m, 0);
    int nb = 0;
    auto arch = mon.findArch(caps, nullptr, nb);
    CHECK(arch.size() == 3);
}

TEST_CASE("clog monitor: a cluster touching only one surface is not an arch") {
    ClogMonitor mon(mp(), 1.5, 0.5, 49.5, 0, "/tmp");
    mon.setObstacles({pillar()});
    CapsuleSystem caps;
    MembraneParams m;
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 6.0}, 2.9, 24, m, 0);   // gap to wall ~ 5
    int nb = 0;
    CHECK(mon.findArch(caps, nullptr, nb).empty());
}

TEST_CASE("clog monitor: clog -> declog pulse -> recovery, avalanche counted") {
    ClogMonitor mon(mp(), 1.5, 0.5, 49.5, 0, "/tmp");
    mon.setObstacles({pillar()});
    LatticeField field(120, 51);
    for (int y = 0; y < 51; ++y) for (int x = 0; x < 120; ++x) field.setUx(x, y, 0.1);  // Q >> Q0*0.05
    CapsuleSystem caps;
    MembraneParams m;
    // One capsule passes the throat during free flow.
    caps.addCapsule(Vec2d{55.0, 40.0}, 2.9, 24, m, 0);
    int step = 0;
    for (; step < 20; ++step) {
        for (auto& p : caps[0].positions()) p.x += 2.0;
        mon.update(step, caps, field, nullptr);
    }
    CHECK(mon.totalPassages() == 1);
    // Now block: add an arch, kill the flux.
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 6.0}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 12.0}, 2.9, 24, m, 0);
    for (int y = 0; y < 51; ++y) for (int x = 0; x < 120; ++x) field.setUx(x, y, 0.0);
    bool pulsed = false;
    for (int k = 0; k < 60; ++k, ++step) {
        mon.update(step, caps, field, nullptr);
        if (mon.bodyForceScale() < 0.0) pulsed = true;
    }
    REQUIRE(mon.events().size() == 1);
    CHECK(mon.events()[0].avalanche_size == 1);
    CHECK(mon.events()[0].arch_size == 3);
    CHECK(pulsed);
    // Flow comes back: event closes.
    for (int y = 0; y < 51; ++y) for (int x = 0; x < 120; ++x) field.setUx(x, y, 0.1);
    for (int k = 0; k < 5; ++k, ++step) mon.update(step, caps, field, nullptr);
    CHECK(mon.events()[0].end_step > mon.events()[0].start_step);
    CHECK(mon.state() == ClogMonitor::State::Flowing);
}

TEST_CASE("clog monitor: periodic passages use unwrapped centroids") {
    auto p = mp();
    ClogMonitor mon(p, 1.5, 0.5, 49.5, 100, "/tmp");
    LatticeField field(100, 51);
    CapsuleSystem caps;
    caps.setPeriodicX(100);
    MembraneParams m;
    caps.addCapsule(Vec2d{50.0, 40.0}, 2.9, 24, m, 0);
    // Travel 2.5 box lengths: crosses x = 60 three times (60, 160, 260).
    for (int s = 0; s < 500; ++s) {
        caps[0].moveNodes(0.0);
        for (auto& q : caps[0].positions()) { q.x += 0.5; if (q.x >= 100.0) q.x -= 100.0; }
        mon.update(s, caps, field, nullptr);
    }
    CHECK(mon.totalPassages() == 3);
}

TEST_CASE("clog monitor: passage criterion for gravity-driven hoppers (Q0 = 0)") {
    auto p = mp();
    p.baseline_flux = 0.0;          // no fluid driving: auto -> passage criterion
    p.criterion = 0;
    p.declog_mode = 2;              // gravity pulse
    ClogMonitor mon(p, 1.5, 0.5, 49.5, 0, "/tmp");
    mon.setObstacles({pillar()});
    LatticeField field(120, 51);    // fluid at rest
    CapsuleSystem caps;
    MembraneParams m;
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 6.0}, 2.9, 24, m, 0);
    caps.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 12.0}, 2.9, 24, m, 0);
    int step = 0;
    bool pulsed = false;
    for (; step < 40; ++step) {
        mon.update(step, caps, field, nullptr);
        if (mon.gravityScale() < 0.0) pulsed = true;
    }
    REQUIRE(mon.events().size() == 1);
    CHECK(mon.events()[0].arch_size == 3);
    CHECK(pulsed);
    // A non-spanning pair with no passage is never a clog.
    ClogMonitor mon2(p, 1.5, 0.5, 49.5, 0, "/tmp");
    mon2.setObstacles({pillar()});
    CapsuleSystem two;
    two.addCapsule(Vec2d{60.0, 32.0 + 3.3}, 2.9, 24, m, 0);
    two.addCapsule(Vec2d{60.0, 32.0 + 3.3 + 6.0}, 2.9, 24, m, 0);
    for (int k = 0; k < 40; ++k) mon2.update(k, two, field, nullptr);
    CHECK(mon2.events().empty());
}
