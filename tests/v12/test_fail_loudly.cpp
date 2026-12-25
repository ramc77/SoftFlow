// v1.2 fix 18/16: NaN is fatal (checkpoint + dump + exception), and options
// that no solver reads are rejected.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "engine/simulation.h"
#include <cmath>
#include <fstream>
#include <limits>

using namespace softflow;

TEST_CASE("fail loudly: a NaN node aborts the run with a checkpoint and dump") {
    SimulationParams p;
    p.nx = 60; p.ny = 30;
    p.output_dir = "/tmp/sf_v12_nan";
    p.output_interval = 0; p.probe_dump_every = 0; p.stats_dump_every = 0;
    p.stability_check_interval = 1;
    p.rng_seed = 5;
    p.enable_profiling = false;
    Simulation sim(p);
    MembraneParams mp;
    sim.addCapsule(Vec2d{30, 15}, 5.0, 0, mp, 0);
    sim.initialize();
    sim.step();
    sim.capsules()[0].positions()[3].x = std::numeric_limits<Real>::quiet_NaN();
    bool thrown = false;
    try { for (int i = 0; i < 3; ++i) sim.step(); }
    catch (const std::runtime_error&) { thrown = true; }
    CHECK(thrown);
    std::ifstream dump("/tmp/sf_v12_nan/failure_dump_" + std::to_string(sim.currentStep()) + ".txt");
    CHECK(dump.good());
}

TEST_CASE("parameter hygiene: pressure BC options that would be ignored are rejected") {
    SimulationParams p;
    p.output_dir = "/tmp/sf_v12_hyg";
    p.fluid.inlet_pressure = 1.01;          // without use_pressure_bc
    CHECK_THROWS_AS(Simulation{p}, std::invalid_argument);

    SimulationParams q;
    q.output_dir = "/tmp/sf_v12_hyg";
    q.fluid.use_open_boundary = true;       // convective outlet: not implemented
    CHECK_THROWS_AS(Simulation{q}, std::invalid_argument);

    SimulationParams r;
    r.output_dir = "/tmp/sf_v12_hyg";
    r.fluid.boundary_type = BoundaryType::PERIODIC;
    r.fluid.use_pressure_bc = true;          // needs INLET_OUTLET
    CHECK_THROWS_AS(Simulation{r}, std::invalid_argument);
}
