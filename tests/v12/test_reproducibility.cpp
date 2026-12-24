// v1.2 fix 4/14: seeds and reproducibility.
//  * same seed -> identical state, also for a different OpenMP thread count;
//  * different seeds -> different bond histories;
//  * checkpoint -> restore -> N steps == N uninterrupted steps (bit-exact).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "engine/simulation.h"
#include <cstdio>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace softflow;

namespace {

SimulationParams makeParams(uint64_t seed, const std::string& dir) {
    SimulationParams p;
    p.nx = 120; p.ny = 50;
    p.fluid.tau = 0.8;
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.body_force_x = 4e-6;
    p.rng_seed = seed;
    p.output_dir = dir;
    p.output_interval = 0; p.vtk_dump_every = 0; p.csv_dump_every = 0;
    p.probe_dump_every = 0; p.stats_dump_every = 0;
    p.enable_profiling = false;
    p.repulsion.friction_coeff = 0.3;
    p.repulsion.r_cut = 1.5;
    p.adhesion.enabled = true;
    p.adhesion.adhesion_matrix = {{true}};
    p.adhesion.wall_adhesion = true;
    p.adhesion.k_on = 0.05; p.adhesion.k_off = 0.02;
    p.adhesion.wall_k_on = 0.05; p.adhesion.wall_k_off = 0.02;
    p.adhesion.d_bond = 2.5;
    p.adhesion.F_crit = 0.05;
    return p;
}

std::unique_ptr<Simulation> build(uint64_t seed, const std::string& dir) {
    auto sim = std::make_unique<Simulation>(makeParams(seed, dir));
    ChannelBuilder b(120, 50);
    b.addWalls();
    sim->setChannelBuilder(b);
    MembraneParams mp;
    mp.model = MembraneModel::SKALAK;
    mp.G_s = 0.02;
    // Close-packed so contacts and bonds appear quickly.
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j)
            sim->addCapsule(Vec2d{15.0 + 13.5 * i, 9.0 + 13.0 * j + 0.5 * i}, 6.0, 0, mp, 0);
    sim->initialize();
    return sim;
}

uint64_t runFor(Simulation& s, int n) { for (int i = 0; i < n; ++i) s.step(); return s.stateHash(); }

}  // namespace

TEST_CASE("reproducibility: same seed, same state; different seed, different bonds") {
    auto a = build(42, "/tmp/sf_v12_repro_a");
    auto b = build(42, "/tmp/sf_v12_repro_b");
    auto c = build(43, "/tmp/sf_v12_repro_c");
    const uint64_t ha = runFor(*a, 600), hb = runFor(*b, 600), hc = runFor(*c, 600);
    REQUIRE(a->adhesion()->getNumBonds() > 0);
    CHECK(ha == hb);
    CHECK(ha != hc);
}

TEST_CASE("reproducibility: result does not depend on the OpenMP thread count") {
#ifdef _OPENMP
    const int maxt = omp_get_max_threads();
    omp_set_num_threads(1);
    auto a = build(7, "/tmp/sf_v12_thr1");
    const uint64_t h1 = runFor(*a, 400);
    omp_set_num_threads(std::max(2, maxt));
    auto b = build(7, "/tmp/sf_v12_thrN");
    const uint64_t hn = runFor(*b, 400);
    omp_set_num_threads(maxt);
    CHECK(h1 == hn);
#else
    MESSAGE("built without OpenMP: nothing to compare");
#endif
}

TEST_CASE("reproducibility: checkpoint round trip is bit-exact (bonds, RNG, contacts)") {
    auto a = build(99, "/tmp/sf_v12_ck_a");
    runFor(*a, 300);
    REQUIRE(a->saveCheckpoint("/tmp/sf_v12_ck.sfck"));
    const uint64_t h_cont = runFor(*a, 300);

    auto b = build(99, "/tmp/sf_v12_ck_b");
    REQUIRE(b->loadCheckpoint("/tmp/sf_v12_ck.sfck"));
    const uint64_t h_rest = runFor(*b, 300);
    CHECK(h_cont == h_rest);
    std::remove("/tmp/sf_v12_ck.sfck");
}

TEST_CASE("reproducibility: rng_seed = 0 draws and records an entropy seed") {
    auto p = makeParams(0, "/tmp/sf_v12_seed0");
    Simulation s(p);
    CHECK(s.effectiveSeed() != 0);
    CHECK(s.rngRegistry().seedFor("adhesion") != s.rngRegistry().seedFor("insert:default"));
}
