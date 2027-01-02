// SoftFlow 3.0 stage 5: the fluid step on Kokkos.
//
// On Kokkos' host execution space the kernels give bit for bit the classic
// code's populations, density, velocity, shear rate and local relaxation
// time in a strict IEEE build (on every lattice, collision and boundary,
// with solids, inlet profiles, force and viscosity fields, non-Newtonian
// rheology and gravity); with -ffast-math the same to rounding. On a GPU
// build the default space (the GPU) is checked to a relative 1e-10, the
// plan's tolerance for FP64 on another device. Switching between the
// classic code and Kokkos in the middle of a run keeps the state.
// Particles on the device (rigid spheres, ellipsoids and capsules, two-way
// and one-way coupling): the marker stencils, interpolation and spreading run
// as kernels and give the classic particles and fields bit for bit.
// Built only with SOFTFLOW_ENABLE_KOKKOS.
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "nd/fluid.h"
#include "nd/spheres.h"

#include <cmath>
#include <cstdio>
#include <functional>

using namespace softflow;
using namespace softflow::nd;

namespace {

template <class L>
using Setup = std::function<void(LBFluid<L>&)>;

template <class L>
std::vector<Real> runCase(const LBFluidParams& p, LBDeviceSpace space, int steps, const Setup<L>& setup,
                          int switch_back_at = -1) {
    LBFluid<L> f(p);
    f.setDevice(space);   // set before the setup: the setup then runs through the host copies
    if (setup) setup(f);
    else f.initialize({0.01, 0.0, 0.0});
    for (int s = 0; s < steps; ++s) {
        if (s == switch_back_at) f.setDevice(LBDeviceSpace::NONE);
        f.collideAndStream();
        if (f.hasForceField()) {   // a changing force field, as an immersed boundary sets one
            f.clearForceField();
            f.updateMacroscopic();
            for (Index n = 0; n < f.grid().size(); n += 7)
                f.forceField(0)[static_cast<size_t>(n)] = 1e-5 * std::sin(0.1 * n + s);
        } else {
            f.updateMacroscopic();
        }
    }
    std::vector<Real> out = f.distributions();
    out.insert(out.end(), f.density().begin(), f.density().end());
    for (int a = 0; a < 3; ++a) out.insert(out.end(), f.velocity(a).begin(), f.velocity(a).end());
    out.insert(out.end(), f.shearRate().begin(), f.shearRate().end());
    const auto t = f.relaxationTime();
    out.insert(out.end(), t.begin(), t.end());
    return out;
}

Real compare(const std::vector<Real>& a, const std::vector<Real>& b, size_t& diff) {
    REQUIRE(a.size() == b.size());
    diff = 0;
    Real worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i] == b[i]) && !(std::isnan(a[i]) && std::isnan(b[i]))) {
            ++diff;
            worst = std::max(worst, std::abs(a[i] - b[i]) / std::max(std::abs(a[i]), Real(1e-3)));
        }
    return worst;
}

template <class L>
void same(const char* name, const LBFluidParams& p, int steps = 25, Setup<L> setup = {}) {
    const auto a = runCase<L>(p, LBDeviceSpace::NONE, steps, setup);
    const auto b = runCase<L>(p, LBDeviceSpace::HOST, steps, setup);
    size_t diff;
    const Real worst = compare(a, b, diff);
    std::printf("Kokkos %s = classic, %s: %zu of %zu values differ (largest %.1e)\n",
                kokkosSpaceName(2).c_str(), name, diff, a.size(), worst);
    if (builtWithFastMath()) CHECK(worst < 1e-12);
    else CHECK(diff == 0);
    if (kokkosHasGPU()) {
        const auto g = runCase<L>(p, LBDeviceSpace::DEFAULT, steps, setup);
        const Real wg = compare(a, g, diff);
        std::printf("Kokkos %s = classic, %s: largest difference %.1e\n", kokkosSpaceName(1).c_str(), name, wg);
        CHECK(wg < 1e-10);
    }
}

LBFluidParams box(Index nx, Index ny, Index nz, LBCollision c) {
    LBFluidParams p;
    p.nx = nx; p.ny = ny; p.nz = nz;
    p.tau = 0.83;
    p.collision = c;
    p.body_force = {2e-6, -1e-6, 5e-7};
    return p;
}

template <class L>
void block(LBFluid<L>& f, Index x0, Index x1, Index y0, Index y1, Index z0, Index z1) {
    for (Index z = z0; z <= z1; ++z)
        for (Index y = y0; y <= y1; ++y)
            for (Index x = x0; x <= x1; ++x) f.setSolid(x, y, z, true);
}

}  // namespace

TEST_CASE("Kokkos: walls with velocities, periodic axes, solids, every collision") {
    for (auto c : {LBCollision::BGK, LBCollision::TRT, LBCollision::MRT, LBCollision::REGULARIZED}) {
        LBFluidParams p = box(14, 11, 9, c);
        p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
        p.wall_velocity[2] = {-0.01, 0.0, 0.002};
        p.wall_velocity[3] = {0.02, 0.0, 0.0};
        p.wall_velocity[5] = {0.0, 0.005, 0.0};
        const Setup<D3Q19Lattice> s19 = [](LBFluid<D3Q19Lattice>& f) { block(f, 4, 6, 3, 5, 2, 4); block(f, 0, 0, 7, 8, 0, 8); f.initialize({0.01, 0.0, 0.0}); };
        const Setup<D3Q27Lattice> s27 = [](LBFluid<D3Q27Lattice>& f) { block(f, 4, 6, 3, 5, 2, 4); block(f, 13, 13, 0, 2, 6, 8); f.initialize({0.01, 0.0, 0.0}); };
        same<D3Q19Lattice>("D3Q19 walls+solids", p, 25, s19);
        same<D3Q27Lattice>("D3Q27 walls+solids", p, 25, s27);
    }
}

TEST_CASE("Kokkos: velocity inlet, pressure outlet, density inlet, inlet profile") {
    LBFluidParams p = box(16, 10, 8, LBCollision::TRT);
    p.body_force = {0, 0, 0};
    p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    p.inlet_velocity = {0.02, 0.0, 0.0};
    const Setup<D3Q19Lattice> s = [](LBFluid<D3Q19Lattice>& f) { block(f, 7, 9, 3, 6, 0, 3); f.initialize(); };
    same<D3Q19Lattice>("D3Q19 velocity inlet", p, 30, s);
    const Setup<D3Q27Lattice> s27 = [](LBFluid<D3Q27Lattice>& f) {
        const auto& g = f.grid();
        std::vector<Real> ux(static_cast<size_t>(g.n[1] * g.n[2])), z(ux.size(), 0.0);
        for (size_t i = 0; i < ux.size(); ++i) ux[i] = 0.01 + 0.001 * static_cast<Real>(i % 5);
        f.setInletProfile(ux, z, z);
        f.initialize();
        f.setInletScale(0.7);
    };
    p.collision = LBCollision::MRT;
    same<D3Q27Lattice>("D3Q27 inlet profile", p, 30, s27);
    p.faces[0] = LBFace::PRESSURE;
    p.inlet_density = 1.003;
    p.collision = LBCollision::BGK;
    same<D3Q19Lattice>("D3Q19 density inlet", p, 30, s);
}

TEST_CASE("Kokkos: force and viscosity fields, non-Newtonian, gravity, 2D lattice") {
    LBFluidParams p = box(12, 12, 10, LBCollision::BGK);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    p.gravity = {0.0, -1e-5, 0.0};
    p.rheology = LBRheology::POWER_LAW;
    const Setup<D3Q19Lattice> s = [](LBFluid<D3Q19Lattice>& f) {
        f.useForceField(true);
        std::vector<Real> m(static_cast<size_t>(f.grid().size()), 1.0);
        for (size_t i = 0; i < m.size(); i += 3) m[i] = 2.5;
        f.setViscosityField(m);
        f.initialize({0.02, 0.0, 0.01});
    };
    same<D3Q19Lattice>("D3Q19 power law + fields", p, 25, s);
    p.rheology = LBRheology::CARREAU;
    p.collision = LBCollision::TRT;
    same<D3Q19Lattice>("D3Q19 Carreau TRT + fields", p, 25, s);

    LBFluidParams q = box(20, 14, 1, LBCollision::BGK);
    q.body_force = {1e-6, 0.0, 0.0};
    q.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    same<D2Q9Lattice>("D2Q9 channel", q, 40);
}

TEST_CASE("Kokkos: switching back to the classic code keeps the state") {
    LBFluidParams p = box(12, 10, 8, LBCollision::TRT);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    const Setup<D3Q19Lattice> s = [](LBFluid<D3Q19Lattice>& f) { block(f, 5, 6, 3, 5, 2, 4); f.initialize({0.01, 0.0, 0.0}); };
    const auto a = runCase<D3Q19Lattice>(p, LBDeviceSpace::NONE, 30, s);
    const auto b = runCase<D3Q19Lattice>(p, LBDeviceSpace::HOST, 30, s, 13);
    size_t diff;
    const Real worst = compare(a, b, diff);
    if (builtWithFastMath()) CHECK(worst < 1e-12);
    else CHECK(diff == 0);
}

TEST_CASE("Kokkos: reading the fields during a run does not change it") {
    LBFluidParams p = box(10, 8, 6, LBCollision::BGK);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    // a: classic; b: device, read every step; c: device, read only at the end
    LBFluid<D3Q19Lattice> a(p), b(p), c(p);
    b.setDevice(LBDeviceSpace::HOST);
    c.setDevice(LBDeviceSpace::HOST);
    a.initialize({0.01, 0.0, 0.0});
    b.initialize({0.01, 0.0, 0.0});
    c.initialize({0.01, 0.0, 0.0});
    Real seen = 0.0;
    for (int s = 0; s < 20; ++s) {
        a.step();
        b.step();
        c.step();
        seen += b.velocity(0)[17] + b.totalMass() * 0.0;   // host copies refreshed on read
    }
    CHECK(std::isfinite(seen));
    CHECK(b.velocity(0) == c.velocity(0));   // reading changed nothing
    CHECK(b.totalMass() == c.totalMass());
    size_t diff;
    const Real worst = compare(a.velocity(0), b.velocity(0), diff);
    if (builtWithFastMath()) CHECK(worst < 1e-12);   // two kernels, equal to rounding
    else CHECK(diff == 0);
    CHECK(b.deviceName() == kokkosSpaceName(2));
}

namespace {

// A sphere, an ellipsoid and a capsule in a duct with a solid post, periodic
// in x, every body near a wall or the post; positions, velocities, vertices
// and the fluid after `steps`.
std::vector<Real> particleCase(LBDeviceSpace space, int coupling, int steps, int membraneIterations = 0,
                               Real capsuleRetraction = 0.0) {
    LBFluidParams p = box(24, 16, 14, LBCollision::TRT);
    p.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.wall_velocity[3] = {0.01, 0.0, 0.0};
    p.body_force = {4e-6, 0.0, 0.0};
    LBFluid<D3Q19Lattice> f(p);
    f.setDevice(space);
    block(f, 11, 12, 6, 8, 0, 3);
    f.initialize({0.0, 0.0, 0.0});
    SphereParams sp;
    sp.gravity = {0.0, 0.0, -2e-6};
    sp.membrane_iterations = membraneIterations;
    sp.capsule_retraction = capsuleRetraction;
    SphereSuspension<D3Q19Lattice> s(f, sp);
    RigidSphere a;
    a.center = {5.0, 7.5, 4.2};
    a.radius = 2.5;
    a.density = 1.3;
    a.velocity = {0.002, 0.0, 0.0};   // faster than the fluid: the inner momentum counts from step 1
    s.addSphere(a);
    RigidSphere e;
    e.center = {17.0, 9.0, 8.0};
    e.semi_axes = {4.0, 2.5, 2.5};
    e.density = 1.1;
    s.addSphere(e);
    MembraneParams3D mp;
    mp.Gs = 0.02;
    mp.viscosity_ratio = 3.0;
    s.addCapsule(TriMesh::icosphere(2, 3.0, {21.5, 5.0, 9.0}), mp);   // across the periodic x border
    if (coupling) s.setCoupling(coupling, 1.0);
    s.run(steps);
    std::vector<Real> out;
    for (int i = 0; i < s.numSpheres(); ++i)
        for (int k = 0; k < 3; ++k) {
            out.push_back(s.sphere(i).center[k]);
            out.push_back(s.sphere(i).velocity[k]);
            out.push_back(s.sphere(i).omega[k]);
            out.push_back(s.sphere(i).force[k]);
        }
    for (const auto& x : s.capsule(0).positions()) out.insert(out.end(), x.begin(), x.end());
    for (int k = 0; k < 3; ++k) out.insert(out.end(), f.velocity(k).begin(), f.velocity(k).end());
    out.insert(out.end(), f.density().begin(), f.density().end());
    for (int k = 0; k < 3; ++k) out.insert(out.end(), f.forceField(k).begin(), f.forceField(k).end());
    return out;
}

}  // namespace

TEST_CASE("Kokkos: particles on the device give the classic particles and fluid") {
    for (int coupling : {0, 1}) {
        const auto a = particleCase(LBDeviceSpace::NONE, coupling, 30);
        const auto b = particleCase(LBDeviceSpace::HOST, coupling, 30);
        size_t diff;
        const Real worst = compare(a, b, diff);
        std::printf("Kokkos %s = classic, sphere, ellipsoid and capsule, %s coupling: %zu of %zu values differ (largest %.1e)\n",
                    kokkosSpaceName(2).c_str(), coupling ? "one-way" : "two-way", diff, a.size(), worst);
        if (builtWithFastMath()) CHECK(worst < 1e-10);
        else CHECK(diff == 0);
        if (kokkosHasGPU()) {
            const auto g = particleCase(LBDeviceSpace::DEFAULT, coupling, 30);
            const Real wg = compare(a, g, diff);
            std::printf("Kokkos %s = classic, particles: largest difference %.1e\n", kokkosSpaceName(1).c_str(), wg);
            CHECK(wg < 1e-9);
        }
    }
}

TEST_CASE("Kokkos: capsules with retracted markers give the classic run") {
    for (int passes : {0, 4}) {
        const auto a = particleCase(LBDeviceSpace::NONE, 0, 20, passes, -1.0);
        const auto b = particleCase(LBDeviceSpace::HOST, 0, 20, passes, -1.0);
        size_t diff;
        CHECK(compare(a, b, diff) < 1e-10);
    }
}

TEST_CASE("Kokkos: Shan-Chen and the free surface stay on the classic code") {
    LBFluidParams p = box(8, 8, 8, LBCollision::BGK);
    p.sc_G = -5.0;
    LBFluid<D3Q19Lattice> f(p);
    CHECK_THROWS_AS(f.setDevice(LBDeviceSpace::HOST), std::invalid_argument);
    LBFluidParams q = box(8, 8, 8, LBCollision::BGK);
    q.free_surface = true;
    LBFluid<D3Q19Lattice> g(q);
    CHECK_THROWS_AS(g.setDevice(LBDeviceSpace::HOST), std::invalid_argument);
    CHECK(g.device() == LBDeviceSpace::NONE);
}

int main(int argc, char** argv) {
    doctest::Context ctx(argc, argv);
    const int r = ctx.run();
    kokkosFinalize();   // before exit: Kokkos cannot be finalized from a static destructor
    return r;
}

TEST_CASE("Kokkos: the semi-implicit membrane force matches the classic one") {
    const auto a = particleCase(LBDeviceSpace::NONE, 0, 30, 4);
    const auto b = particleCase(LBDeviceSpace::HOST, 0, 30, 4);
    size_t diff;
    const Real worst = compare(a, b, diff);
    std::printf("Kokkos %s = classic, semi-implicit membrane: %zu of %zu values differ (largest %.1e)\n",
                kokkosSpaceName(2).c_str(), diff, a.size(), worst);
    if (builtWithFastMath()) CHECK(worst < 1e-10);
    else CHECK(diff == 0);
}
