// SoftFlow 3.0 stage 5: Shan-Chen two-phase fluid and free surface in 3D.
//
//   1. A flat interface (Shan & Chen 1993 pseudopotential, psi = 1 - e^-rho,
//      G = -5.5) settles to the same coexistence densities on D2Q9, D3Q19
//      and D3Q27, since the three weight sets are isotropic to the same
//      order; mass is conserved to round-off.
//   2. The Carnahan-Starling pseudopotential (Yuan & Schaefer 2006) gives a
//      larger density ratio at lower temperature.
//   3. Laplace's law in 3D: Delta p = 2 sigma / R, sigma the same within 3%
//      for droplets of radius 10 and 13.
//   4. Free surface (mass-conserving): a dam-break column spreads along
//      the floor, keeps its liquid mass to round-off, and gas holds no fluid.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "nd/fluid.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace softflow;
using namespace softflow::nd;

namespace {
doctest::Approx rel(double x) { return doctest::Approx(x).scale(0.0); }

template <class L>
std::array<Real, 3> slab(int eos, Real G, Real T, Real rl, Real rg, int steps) {
    LBFluidParams p;
    p.nx = 2; p.ny = 128; p.nz = L::D == 2 ? 1 : 2; p.tau = 1.0;
    p.sc_G = G; p.sc_eos = eos; p.sc_T = T;
    LBFluid<L> f(p);
    const size_t N = static_cast<size_t>(p.nx * p.ny * p.nz);
    std::vector<Real> r(N), z(N, 0.0);
    for (size_t n = 0; n < N; ++n) {
        const Real y = static_cast<Real>((static_cast<Index>(n) / p.nx) % p.ny);
        r[n] = rg + 0.5 * (rl - rg) * (std::tanh((y - 32.0) / 3.0) - std::tanh((y - 96.0) / 3.0));
    }
    f.initializeFields(r, z, z, z);
    const Real M0 = f.totalMass();
    for (int t = 0; t < steps; ++t) f.step();
    return {f.density()[static_cast<size_t>(p.nx * 64)], f.density()[0], f.totalMass() / M0 - 1.0};
}

struct Drop { Real R, dp, sigma; };
Drop droplet(Real R0) {
    const int L = 48;
    LBFluidParams p;
    p.nx = p.ny = p.nz = L; p.tau = 1.0; p.sc_G = -5.5;
    LBFluid<D3Q19Lattice> f(p);
    const size_t N = static_cast<size_t>(L) * L * L;
    std::vector<Real> r(N), z(N, 0.0);
    const Real rl = 2.2485, rg = 0.0568, c = (L - 1) / 2.0;
    for (int k = 0; k < L; ++k)
        for (int j = 0; j < L; ++j)
            for (int i = 0; i < L; ++i) {
                const Real d = std::sqrt((i - c) * (i - c) + (j - c) * (j - c) + (k - c) * (k - c));
                r[static_cast<size_t>(i + L * (j + L * k))] = rg + 0.5 * (rl - rg) * (1 - std::tanh((d - R0) / 2.0));
            }
    f.initializeFields(r, z, z, z);
    for (int t = 0; t < 5000; ++t) f.step();
    const auto P = f.pressure();
    const auto& rho = f.density();
    const size_t cen = static_cast<size_t>(L / 2 + L * (L / 2 + L * (L / 2)));
    const Real R = std::cbrt(3.0 / (4 * PI) * (f.totalMass() - rho[0] * N) / (rho[cen] - rho[0]));
    const Real dp = P[cen] - P[0];
    return {R, dp, dp * R / 2.0};
}
}  // namespace

TEST_CASE("Shan-Chen coexistence is the same on D2Q9, D3Q19 and D3Q27") {
    const auto a = slab<D2Q9Lattice>(0, -5.5, 0.06, 2.3, 0.07, 80000);
    const auto b = slab<D3Q19Lattice>(0, -5.5, 0.06, 2.3, 0.07, 80000);
    const auto c = slab<D3Q27Lattice>(0, -5.5, 0.06, 2.3, 0.07, 80000);
    printf("flat interface G = -5.5: D2Q9 %.8f / %.8f, D3Q19 %.8f / %.8f, D3Q27 %.8f / %.8f, mass %.1e\n",
           a[0], a[1], b[0], b[1], c[0], c[1], b[2]);
    CHECK(b[0] == rel(a[0]).epsilon(1e-7));
    CHECK(b[1] == rel(a[1]).epsilon(1e-7));
    CHECK(c[0] == rel(a[0]).epsilon(1e-7));
    CHECK(c[1] == rel(a[1]).epsilon(1e-7));
    CHECK(b[0] / b[1] > 30.0);
    CHECK(std::abs(b[2]) < 1e-11);
}

TEST_CASE("Carnahan-Starling: larger density ratio at lower temperature") {
    const auto hi = slab<D3Q19Lattice>(1, -1.0, 0.085, 0.25, 0.01, 30000);
    const auto lo = slab<D3Q19Lattice>(1, -1.0, 0.075, 0.25, 0.01, 30000);
    printf("Carnahan-Starling: T = 0.085 ratio %.2f, T = 0.075 ratio %.2f\n", hi[0] / hi[1], lo[0] / lo[1]);
    CHECK(hi[0] / hi[1] > 3.0);
    CHECK(lo[0] / lo[1] > 3.0 * hi[0] / hi[1]);
    CHECK(std::isfinite(lo[0]));
}

TEST_CASE("Laplace law for 3D droplets") {
    const Drop a = droplet(10.0), b = droplet(13.0);
    printf("droplets: R %.3f dp %.4e sigma %.5f; R %.3f dp %.4e sigma %.5f\n", a.R, a.dp, a.sigma, b.R, b.dp, b.sigma);
    CHECK(a.dp > b.dp);
    CHECK(a.sigma == rel(b.sigma).epsilon(0.03));   // the interface is ~5 nodes wide
}

TEST_CASE("free surface: a dam-break column spreads and keeps its mass") {
    // mass-conserving free surface (Koerner et al. 2005): the liquid mass
    // is exchanged between interface nodes, never made or lost
    LBFluidParams p;
    p.nx = 60; p.ny = 4; p.nz = 30; p.tau = 0.8;
    p.faces = {LBFace::WALL, LBFace::WALL, LBFace::PERIODIC, LBFace::PERIODIC, LBFace::WALL, LBFace::WALL};
    p.gravity = {0, 0, -1e-4};
    p.free_surface = true;
    LBFluid<D3Q19Lattice> f(p);
    std::vector<std::uint8_t> e(static_cast<size_t>(60 * 4 * 30), 0);
    for (int z = 0; z < 30; ++z)
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 60; ++x)
                if (x >= 15 || z >= 20) e[static_cast<size_t>(x + 60 * (y + 4 * z))] = 1;
    f.setEmptyMask(e);
    f.initialize();
    f.step();
    const Real m0 = f.liquidMass();
    for (int t = 0; t < 1000; ++t) f.step();
    int front = 0;
    for (int x = 0; x < 60; ++x)
        if (f.fillFraction()[static_cast<size_t>(x + 60 * (1 + 4 * 0))] > 0.5) front = x;
    Real rho_empty = 0.0, fill_empty = 0.0;
    for (size_t n = 0; n < e.size(); ++n)
        if (f.emptyAt(static_cast<Index>(n))) {
            rho_empty = std::max(rho_empty, f.density()[n]);
            fill_empty = std::max(fill_empty, f.fillFraction()[n]);
        }
    printf("dam break: front x %d (from 14), mass %.12f (rel %.2e)\n", front, f.liquidMass(),
           f.liquidMass() / m0 - 1.0);
    CHECK(m0 == rel(1200.0).epsilon(1e-3));
    CHECK(front > 25);
    CHECK(std::abs(f.liquidMass() / m0 - 1.0) < 1e-10);
    CHECK(rho_empty == 0.0);
    CHECK(fill_empty == 0.0);
}
