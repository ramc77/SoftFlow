// SoftFlow 3.0 stage 6: the 3D fluid in z slabs over MPI ranks gives the
// same bits as one process (run with 1, 2, 3 and 4 ranks by ctest), for
// periodic and wall z faces with wall velocities, solids that cross slab
// borders, every collision, velocity and pressure planes with an inlet
// profile, non-Newtonian viscosity and gravity; a checkpoint written under
// MPI restarts on any rank count, and one written by one process restarts
// under MPI. Particles (a rigid sphere and a neo-Hookean capsule that cross
// slab borders) move the same as with one process, restarts included.
// Built only with SOFTFLOW_ENABLE_MPI.
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "nd/checkpoint_io.h"
#include "nd/fluid_mpi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>

using namespace softflow;
using namespace softflow::nd;

namespace {

LBFluidParams box(Index nx, Index ny, Index nz, LBCollision c) {
    LBFluidParams p;
    p.nx = nx; p.ny = ny; p.nz = nz;
    p.tau = 0.83;
    p.collision = c;
    p.body_force = {2e-6, -1e-6, 5e-7};
    return p;
}

std::vector<char> fileBytes(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<std::uint8_t> blocks(const LBFluidParams& p) {
    std::vector<std::uint8_t> m(static_cast<size_t>(p.nx * p.ny * p.nz), 0);
    auto set = [&](Index x0, Index x1, Index y0, Index y1, Index z0, Index z1) {
        for (Index z = z0; z <= z1; ++z)
            for (Index y = y0; y <= y1; ++y)
                for (Index x = x0; x <= x1; ++x) m[static_cast<size_t>(x + p.nx * (y + p.ny * z))] = 1;
    };
    set(4, 6, 3, 5, 2, 6);            // crosses slab borders for 2 to 4 ranks
    set(9, 10, 1, 2, 0, p.nz - 1);    // a column through every slab
    return m;
}

std::vector<Real> profile(const LBFluidParams& p) {
    std::vector<Real> ux(static_cast<size_t>(p.ny * p.nz));
    for (size_t i = 0; i < ux.size(); ++i) ux[i] = 0.01 + 0.001 * static_cast<Real>(i % 5);
    return ux;
}

template <class L>
void same(const char* name, const LBFluidParams& p, int steps, bool solids, bool prof) {
    LBFluid<L> one(p);
    MPIFluid<L> many(p);
    const auto m = blocks(p);
    if (solids) { one.setSolidMask(m); many.setSolidMask(m); }
    if (prof) {
        const auto ux = profile(p);
        const std::vector<Real> z(ux.size(), 0.0);
        one.setInletProfile(ux, z, z);
        many.setInletProfile(ux, z, z);
    }
    one.initialize({0.01, 0.0, 0.002});
    many.initialize({0.01, 0.0, 0.002});
    for (int s = 0; s < steps; ++s) { one.step(); many.step(); }
    const auto f = many.distributions();
    size_t diff = 0;
    // The same bits in the strict build (SOFTFLOW_STRICT_FP=ON, as in CI). With
    // -ffast-math the slabs take other code paths near their borders (the
    // 8-node SIMD block or the single node), which round differently, so the
    // default build is checked to 1e-12 instead.
    const bool fast = builtWithFastMath();
    auto ne = [fast](Real a, Real b) {
        return fast ? !(std::abs(a - b) <= 1e-12 * std::max<Real>(1.0, std::abs(a))) : !(a == b);
    };
    for (size_t i = 0; i < f.size(); ++i) diff += ne(f[i], one.distributions()[i]);
    const auto u = many.velocity(0), r = many.density(), g = many.shearRate(), t = many.relaxationTime();
    const auto t1 = one.relaxationTime();
    for (size_t i = 0; i < u.size(); ++i)
        diff += ne(u[i], one.velocity(0)[i]) + ne(r[i], one.density()[i]) + ne(g[i], one.shearRate()[i]) +
                ne(t[i], t1[i]);
    if (many.rank() == 0)
        std::printf("%d rank(s) = one process, %s: %zu values differ; mass %.15f vs %.15f\n", many.size(), name,
                    diff, many.totalMass(), one.totalMass());
    else
        (void)many.totalMass();   // collective
    CHECK(diff == 0);
    CHECK(many.currentStep() == steps);
}

}  // namespace

TEST_CASE("MPI slabs: periodic and wall z, solids across borders, every collision") {
    for (auto c : {LBCollision::BGK, LBCollision::TRT, LBCollision::MRT, LBCollision::REGULARIZED}) {
        LBFluidParams p = box(12, 9, 11, c);
        p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
        p.wall_velocity[3] = {0.02, 0.0, 0.0};
        same<D3Q19Lattice>("D3Q19 periodic z", p, 20, true, false);
        p.faces[4] = p.faces[5] = LBFace::WALL;
        p.wall_velocity[4] = {0.0, 0.01, 0.0};
        p.wall_velocity[5] = {-0.01, 0.0, 0.0};
        same<D3Q19Lattice>("D3Q19 wall z", p, 20, true, false);
        same<D3Q27Lattice>("D3Q27 wall z", p, 20, true, false);
    }
}

TEST_CASE("MPI slabs: inlet profile, pressure outlet, non-Newtonian, gravity") {
    LBFluidParams p = box(16, 10, 9, LBCollision::TRT);
    p.body_force = {0, 0, 0};
    p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    same<D3Q19Lattice>("D3Q19 inlet profile", p, 30, true, true);
    p.faces[0] = LBFace::PRESSURE;
    p.inlet_density = 1.003;
    p.rheology = LBRheology::POWER_LAW;
    p.gravity = {0.0, 0.0, -1e-5};
    same<D3Q19Lattice>("D3Q19 density inlet, power law, gravity", p, 30, true, false);
    p.rheology = LBRheology::CARREAU;
    p.faces[4] = p.faces[5] = LBFace::PERIODIC;
    same<D3Q27Lattice>("D3Q27 Carreau, periodic z", p, 30, false, false);
}

TEST_CASE("MPI checkpoints restart on any rank count") {
    LBFluidParams p = box(10, 8, 9, LBCollision::BGK);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    const auto m = blocks(p);
    LBFluid<D3Q19Lattice> one(p);
    one.setSolidMask(m);
    one.initialize({0.01, 0.0, 0.0});
    for (int s = 0; s < 30; ++s) one.step();
    MPIFluid<D3Q19Lattice> a(p);
    a.setSolidMask(m);
    a.initialize({0.01, 0.0, 0.0});
    for (int s = 0; s < 12; ++s) a.step();
    a.saveCheckpoint("test_v30_mpi.sfck");
    MPIFluid<D3Q19Lattice> b(p);
    b.setSolidMask(m);
    b.initialize();
    b.loadCheckpoint("test_v30_mpi.sfck");
    CHECK(b.currentStep() == 12);
    for (int s = 12; s < 30; ++s) b.step();
    const auto u = b.velocity(0);
    size_t diff = 0;
    for (size_t i = 0; i < u.size(); ++i) diff += !(u[i] == one.velocity(0)[i]);
    CHECK(diff == 0);
    // the file is the one-process format: a one-process fluid restarts from it too
    if (a.rank() == 0) {
        LBFluid<D3Q19Lattice> c(p);
        c.setSolidMask(m);
        c.initialize();
        CheckpointReader r("test_v30_mpi.sfck");
        CHECK(r.pod<std::uint8_t>() == 0);
        c.load(r);
        CHECK(c.currentStep() == 12);
    }
}

TEST_CASE("MPI checkpoints are byte for byte the one-process file") {
    // The MPI writer streams each field slab by slab instead of gathering it,
    // so it spells out the field order that LBFluid::save holds in fluid.cpp.
    // Comparing the bytes pins the two together: change the order in one and
    // this fails, instead of the files quietly drifting apart.
    LBFluidParams p = box(10, 8, 9, LBCollision::BGK);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    const auto m = blocks(p);
    MPIFluid<D3Q19Lattice> a(p);
    a.setSolidMask(m);
    a.initialize({0.01, 0.0, 0.0});
    for (int s = 0; s < 12; ++s) a.step();
    a.saveCheckpoint("test_v30_mpi_bytes_mpi.sfck");
    if (a.rank() == 0) {
        LBFluid<D3Q19Lattice> one(p);
        one.setSolidMask(m);
        one.initialize({0.01, 0.0, 0.0});
        for (int s = 0; s < 12; ++s) one.step();
        CheckpointWriter w("test_v30_mpi_bytes_one.sfck");
        w.pod(static_cast<std::uint8_t>(0));
        one.save(w);
        w.pod(static_cast<std::uint8_t>(0));
        w.close();
        const auto mpi_bytes = fileBytes("test_v30_mpi_bytes_mpi.sfck");
        const auto one_bytes = fileBytes("test_v30_mpi_bytes_one.sfck");
        CHECK(mpi_bytes.size() == one_bytes.size());
        CHECK(mpi_bytes == one_bytes);
        std::remove("test_v30_mpi_bytes_mpi.sfck");
        std::remove("test_v30_mpi_bytes_one.sfck");
    }
}

TEST_CASE("MPI checkpoint load fails on every rank at once") {
    // Each rank reads only its own slab, so a solid mask that differs in one
    // slab is visible to one rank alone. It still has to throw everywhere, or
    // the ranks that succeeded block for good in refreshGhosts. A regression
    // here is a hang, so it shows up as a ctest timeout rather than a failure.
    LBFluidParams p = box(10, 8, 9, LBCollision::BGK);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    const auto m = blocks(p);
    MPIFluid<D3Q19Lattice> a(p);
    a.setSolidMask(m);
    a.initialize({0.01, 0.0, 0.0});
    a.step();
    a.saveCheckpoint("test_v30_mpi_mask.sfck");
    auto other = m;
    const auto mid = static_cast<size_t>(3 + p.nx * (3 + p.ny * 4));   // one node, a middle slab
    other[mid] = other[mid] ? 0 : 1;
    MPIFluid<D3Q19Lattice> b(p);
    b.setSolidMask(other);
    b.initialize();
    CHECK_THROWS(b.loadCheckpoint("test_v30_mpi_mask.sfck"));
    if (a.rank() == 0) std::remove("test_v30_mpi_mask.sfck");
}

TEST_CASE("MPI checkpoint load rejects a rheology that does not match") {
    // The saved relaxation-time field is what says whether a run was
    // Newtonian: it is there for a non-Newtonian run and absent otherwise. On
    // one process load() demands the saved count equal tau_.size(), so neither
    // direction restarts. The MPI path has to agree, or a restart carries on
    // with rheology other than the one it was saved with and quietly reports
    // results for a fluid nobody asked for.
    LBFluidParams newt = box(10, 8, 9, LBCollision::BGK);
    newt.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL,
                  LBFace::WALL,     LBFace::WALL,     LBFace::WALL};
    LBFluidParams shear = newt;
    shear.rheology = LBRheology::POWER_LAW;

    SUBCASE("a Newtonian file does not restart a non-Newtonian run") {
        MPIFluid<D3Q19Lattice> a(newt);
        a.initialize({0.01, 0.0, 0.0});
        a.step();
        a.saveCheckpoint("test_v30_mpi_newt.sfck");
        MPIFluid<D3Q19Lattice> b(shear);
        b.initialize();
        CHECK_THROWS(b.loadCheckpoint("test_v30_mpi_newt.sfck"));
        if (a.rank() == 0) std::remove("test_v30_mpi_newt.sfck");
    }
    SUBCASE("and a non-Newtonian file does not restart a Newtonian run") {
        MPIFluid<D3Q19Lattice> a(shear);
        a.initialize({0.01, 0.0, 0.0});
        a.step();
        a.saveCheckpoint("test_v30_mpi_shear.sfck");
        MPIFluid<D3Q19Lattice> b(newt);
        b.initialize();
        CHECK_THROWS(b.loadCheckpoint("test_v30_mpi_shear.sfck"));
        if (a.rank() == 0) std::remove("test_v30_mpi_shear.sfck");
    }
}

TEST_CASE("MPI particles: all on every rank, the same bits as one process") {
    LBFluidParams p = box(16, 12, 13, LBCollision::TRT);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.body_force = {3e-6, 0.0, 0.0};
    SphereParams sp;
    sp.gravity = {0.0, 0.0, -2e-6};
    auto fill = [](SphereSuspension<D3Q19Lattice>& s) {
        RigidSphere a;
        a.center = {5.0, 6.0, 6.5};   // across the borders of 2 to 4 ranks
        a.radius = 2.5;
        a.density = 1.3;
        s.addSphere(a);
        MembraneParams3D mp;
        mp.Gs = 0.02;
        s.addCapsule(TriMesh::icosphere(2, 3.0, {11.0, 6.0, 7.0}), mp);
    };
    auto pos = [](SphereSuspension<D3Q19Lattice>& s) {
        std::vector<Real> v;
        for (int a = 0; a < 3; ++a) v.push_back(s.sphere(0).center[a]);
        for (int a = 0; a < 3; ++a) v.push_back(s.sphere(0).velocity[a]);
        for (const auto& x : s.capsule(0).positions()) v.insert(v.end(), x.begin(), x.end());
        return v;
    };
    LBFluid<D3Q19Lattice> f1(p);
    f1.initialize({0.0, 0.0, 0.0});
    SphereSuspension<D3Q19Lattice> one(f1, sp);
    fill(one);
    MPIFluid<D3Q19Lattice> fm(p);
    fm.initialize({0.0, 0.0, 0.0});
    MPISuspension<D3Q19Lattice> many(fm, sp);
    fill(many.suspension());
    one.run(30);
    many.run(15);
    const std::string path = "test_v30_mpi_particles_" + std::to_string(fm.size()) + ".sfck";
    many.saveCheckpoint(path);
    MPIFluid<D3Q19Lattice> fr(p);
    fr.initialize({0.0, 0.0, 0.0});
    MPISuspension<D3Q19Lattice> again(fr, sp);
    fill(again.suspension());
    again.loadCheckpoint(path);
    again.run(15);
    const auto a = pos(one), b = pos(again.suspension());
    size_t diff = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) diff += !(a[i] == b[i]);
    const auto u = fr.velocity(0);
    for (size_t i = 0; i < u.size(); ++i) diff += !(u[i] == f1.velocity(0)[i]);
    if (fr.rank() == 0)
        std::printf("%d rank(s) = one process, sphere and capsule, restart at 15: %zu values differ\n", fr.size(), diff);
    CHECK(diff == 0);
    if (fr.rank() == 0) std::remove(path.c_str());
}

TEST_CASE("MPI suspension checkpoints are byte for byte the one-process file") {
    // The populations go through LBFluid::save_f_ while SphereSuspension::save
    // writes all the rest, so the file still has to be the one-process one.
    LBFluidParams p = box(16, 12, 13, LBCollision::TRT);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.body_force = {3e-6, 0.0, 0.0};
    SphereParams sp;
    sp.gravity = {0.0, 0.0, -2e-6};
    auto fill = [](SphereSuspension<D3Q19Lattice>& s) {
        RigidSphere a;
        a.center = {5.0, 6.0, 6.5};
        a.radius = 2.5;
        a.density = 1.3;
        s.addSphere(a);
        MembraneParams3D mp;
        mp.Gs = 0.02;
        s.addCapsule(TriMesh::icosphere(2, 3.0, {11.0, 6.0, 7.0}), mp);
    };
    MPIFluid<D3Q19Lattice> fm(p);
    fm.initialize({0.0, 0.0, 0.0});
    MPISuspension<D3Q19Lattice> many(fm, sp);
    fill(many.suspension());
    many.run(15);
    many.saveCheckpoint("test_v30_mpi_sus_mpi.sfck");
    if (fm.rank() == 0) {
        LBFluid<D3Q19Lattice> f1(p);
        f1.initialize({0.0, 0.0, 0.0});
        SphereSuspension<D3Q19Lattice> one(f1, sp);
        fill(one);
        one.run(15);
        CheckpointWriter w("test_v30_mpi_sus_one.sfck");
        w.pod(static_cast<std::uint8_t>(1));
        one.save(w);
        w.pod(static_cast<std::uint8_t>(0));
        w.close();
        const auto a = fileBytes("test_v30_mpi_sus_mpi.sfck");
        const auto b = fileBytes("test_v30_mpi_sus_one.sfck");
        CHECK(a.size() == b.size());
        CHECK(a == b);
        std::remove("test_v30_mpi_sus_mpi.sfck");
        std::remove("test_v30_mpi_sus_one.sfck");
    }
}

TEST_CASE("MPI refuses what it cannot split") {
    LBFluidParams p = box(8, 8, 2, LBCollision::BGK);
    if (mpiWorldSize() > 2) CHECK_THROWS_AS(MPIFluid<D3Q19Lattice>{p}, std::invalid_argument);
    LBFluidParams q = box(8, 8, 8, LBCollision::BGK);
    q.free_surface = true;
    CHECK_THROWS_AS(MPIFluid<D3Q19Lattice>{q}, std::invalid_argument);
}

int main(int argc, char** argv) {
    mpiEnsureInit();
    doctest::Context ctx(argc, argv);
    if (mpiWorldRank() != 0) ctx.setOption("out", "/dev/null");
    const int r = ctx.run();
    int any = r != 0, all = 0;
    MPI_Allreduce(&any, &all, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    mpiFinalizeIfOurs();
    return all;
}
