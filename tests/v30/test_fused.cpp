// SoftFlow 3.0 performance: the one-pass collide-and-stream kernel (push,
// with the collision vectorised over 8 nodes) gives bit for bit the
// populations of the two passes (collide, then pull streaming) in a strict
// IEEE build, on every lattice, collision and boundary, with solids, a force
// field, a viscosity field, non-Newtonian rheology, Shan-Chen and a free
// surface, and the same bits for any OpenMP thread count. With -ffast-math
// the two agree to rounding.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/fluid.h"

#include <cmath>
#include <cstdio>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace softflow;
using namespace softflow::nd;

namespace {

template <class L>
using Setup = std::function<void(LBFluid<L>&)>;

template <class L>
std::vector<Real> runCase(const LBFluidParams& p, bool fused, int steps, const Setup<L>& setup) {
    LBFluid<L> f(p);
    if (setup) setup(f);
    else f.initialize({0.01, 0.0, 0.0});
    f.setFusedStreaming(fused);
    for (int s = 0; s < steps; ++s) {
        f.collideAndStream();
        if (f.hasForceField()) {   // a changing force field, as an immersed boundary sets one
            f.clearForceField();
            f.updateMacroscopic();
            for (Index n = 0; n < f.grid().size(); n += 7) f.forceField(0)[static_cast<size_t>(n)] = 1e-5 * std::sin(0.1 * n + s);
        } else {
            f.updateMacroscopic();
        }
    }
    std::vector<Real> out = f.distributions();
    out.insert(out.end(), f.density().begin(), f.density().end());
    for (int a = 0; a < 3; ++a) out.insert(out.end(), f.velocity(a).begin(), f.velocity(a).end());
    return out;
}

template <class L>
void same(const char* name, const LBFluidParams& p, int steps = 25, Setup<L> setup = {}) {
    const auto a = runCase<L>(p, false, steps, setup);
    const auto b = runCase<L>(p, true, steps, setup);
    REQUIRE(a.size() == b.size());
    size_t diff = 0;
    Real worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i] == b[i]) && !(std::isnan(a[i]) && std::isnan(b[i]))) {
            ++diff;
            worst = std::max(worst, std::abs(a[i] - b[i]) / std::max(std::abs(a[i]), Real(1e-3)));
        }
    std::printf("fused = two passes, %s: %zu of %zu values differ (largest %.1e)\n", name, diff, a.size(), worst);
    if (builtWithFastMath()) {
        // -ffast-math lets the compiler order the sums differently in the
        // vectorised and the per-node collision: the same to rounding only.
        CHECK(worst < 1e-12);
    } else {
        CHECK(diff == 0);   // strict IEEE builds (SOFTFLOW_STRICT_FP, the CI): the same bits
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

TEST_CASE("Fused streaming: walls with velocities, periodic axes, solids, every collision") {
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

TEST_CASE("Fused streaming: velocity inlet, pressure outlet, density inlet, inlet profile") {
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
    };
    p.collision = LBCollision::MRT;
    same<D3Q27Lattice>("D3Q27 inlet profile", p, 30, s27);
    p.faces[0] = LBFace::PRESSURE;
    p.inlet_density = 1.003;
    p.collision = LBCollision::BGK;
    same<D3Q19Lattice>("D3Q19 density inlet", p, 30, s);
}

TEST_CASE("Fused streaming: force and viscosity fields, non-Newtonian, gravity") {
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
}

TEST_CASE("Fused streaming: Shan-Chen, free surface, a 2D lattice") {
    LBFluidParams p = box(16, 12, 8, LBCollision::BGK);
    p.tau = 1.0;
    p.body_force = {0, 0, 0};
    p.sc_G = -5.5;
    const Setup<D3Q19Lattice> drop = [](LBFluid<D3Q19Lattice>& f) {
        const auto& g = f.grid();
        std::vector<Real> r(static_cast<size_t>(g.size())), z(r.size(), 0.0);
        for (Index n = 0; n < g.size(); ++n) {
            const Index x = n % g.n[0], y = (n / g.n[0]) % g.n[1];
            r[static_cast<size_t>(n)] = (x - 8) * (x - 8) + (y - 6) * (y - 6) < 16 ? 2.2 : 0.06;
        }
        f.initializeFields(r, z, z, z);
    };
    same<D3Q19Lattice>("D3Q19 Shan-Chen droplet", p, 25, drop);

    LBFluidParams q = box(16, 12, 8, LBCollision::TRT);
    q.body_force = {0, 0, 0};
    q.faces = {LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    q.gravity = {0.0, -2e-4, 0.0};
    q.free_surface = true;
    const Setup<D3Q19Lattice> dam = [](LBFluid<D3Q19Lattice>& f) {
        const auto& g = f.grid();
        std::vector<std::uint8_t> e(static_cast<size_t>(g.size()), 0);
        for (Index n = 0; n < g.size(); ++n) {
            const Index x = n % g.n[0], y = (n / g.n[0]) % g.n[1];
            e[static_cast<size_t>(n)] = (x > 6 || y > 7) ? 1 : 0;
        }
        f.setEmptyMask(e);
        f.initialize();
    };
    same<D3Q19Lattice>("D3Q19 free surface", q, 40, dam);

    LBFluidParams d = box(20, 14, 1, LBCollision::TRT);
    d.body_force = {1e-6, 0.0, 0.0};
    d.faces = {LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC};
    d.wall_velocity[3] = {0.01, 0.0, 0.0};
    const Setup<D2Q9Lattice> s2 = [](LBFluid<D2Q9Lattice>& f) { block(f, 8, 10, 4, 7, 0, 0); f.initialize(); };
    same<D2Q9Lattice>("D2Q9 walls+solid", d, 30, s2);
}

TEST_CASE("Fused streaming: same bits for any OpenMP thread count") {
#ifdef _OPENMP
    LBFluidParams p = box(18, 13, 11, LBCollision::MRT);
    p.faces = {LBFace::VELOCITY, LBFace::PRESSURE, LBFace::WALL, LBFace::WALL, LBFace::WALL, LBFace::WALL};
    p.inlet_velocity = {0.02, 0.0, 0.0};
    const Setup<D3Q19Lattice> s = [](LBFluid<D3Q19Lattice>& f) { block(f, 7, 9, 3, 6, 2, 5); f.initialize(); };
    const int nt = omp_get_max_threads();
    const auto a = runCase<D3Q19Lattice>(p, true, 30, s);
    omp_set_num_threads(1);
    const auto b = runCase<D3Q19Lattice>(p, true, 30, s);
    omp_set_num_threads(nt > 1 ? nt : 3);
    const auto c = runCase<D3Q19Lattice>(p, true, 30, s);
    omp_set_num_threads(nt);
    CHECK(a == b);
    CHECK(b == c);
#endif
}
