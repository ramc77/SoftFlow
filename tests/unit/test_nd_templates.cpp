// SoftFlow 3.0 stage 0: checks of the dimension templates in src/nd/.
// These headers are not used by the v2.x engine yet; the tests pin down their
// algebra before any 3D solver is built on them.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <algorithm>
#include <doctest/doctest.h>

#include "nd/vec.h"
#include "nd/lattice_descriptor.h"
#include "nd/delta.h"
#include "nd/grid.h"
#include "nd/mode.h"
#include "lbm/lattice.h"
#include "lbm/lattice_field.h"

#include <cmath>
#include <random>
#include <type_traits>

using namespace softflow;
using namespace softflow::nd;

static_assert(std::is_same_v<Vec<2>, Vec2d>, "Vec<2> must be the v2.x Vec2d itself");
static_assert(std::is_same_v<Vec<3>, Vec3d>);
static_assert(stencilSize<2>() == 16 && stencilSize<3>() == 64);

template <class L>
void checkLattice() {
    // zeroth to fourth moments of the weights: sum w = 1, sum w c = 0,
    // sum w c_a c_b = cs2 delta_ab, odd third moment = 0,
    // sum w c_a c_b c_c c_d = cs4 (d_ab d_cd + d_ac d_bd + d_ad d_bc).
    Real s0 = 0.0;
    for (int q = 0; q < L::Q; ++q) s0 += L::w[q];
    CHECK(std::abs(s0 - 1.0) < 1e-15);
    auto kd = [](int a, int b) { return a == b ? 1.0 : 0.0; };
    for (int a = 0; a < L::D; ++a) {
        Real s1 = 0.0;
        for (int q = 0; q < L::Q; ++q) s1 += L::w[q] * L::c[q][a];
        CHECK(std::abs(s1) < 1e-15);
        for (int b = 0; b < L::D; ++b) {
            Real s2 = 0.0;
            for (int q = 0; q < L::Q; ++q) s2 += L::w[q] * L::c[q][a] * L::c[q][b];
            CHECK(std::abs(s2 - cs2 * kd(a, b)) < 1e-15);
            for (int c = 0; c < L::D; ++c) {
                Real s3 = 0.0;
                for (int q = 0; q < L::Q; ++q) s3 += L::w[q] * L::c[q][a] * L::c[q][b] * L::c[q][c];
                CHECK(std::abs(s3) < 1e-15);
                for (int d = 0; d < L::D; ++d) {
                    Real s4 = 0.0;
                    for (int q = 0; q < L::Q; ++q)
                        s4 += L::w[q] * L::c[q][a] * L::c[q][b] * L::c[q][c] * L::c[q][d];
                    const Real want = cs4 * (kd(a, b) * kd(c, d) + kd(a, c) * kd(b, d) + kd(a, d) * kd(b, c));
                    CHECK(std::abs(s4 - want) < 1e-15);
                }
            }
        }
    }
    // opposites, no duplicate velocities, unused axes are zero
    for (int q = 0; q < L::Q; ++q) {
        CHECK(L::opp[L::opp[q]] == q);
        for (int d = 0; d < 3; ++d) CHECK(L::c[L::opp[q]][d] == -L::c[q][d]);
        for (int d = L::D; d < 3; ++d) CHECK(L::c[q][d] == 0);
        CHECK(L::w[L::opp[q]] == L::w[q]);
        for (int p = q + 1; p < L::Q; ++p)
            CHECK_FALSE((L::c[p][0] == L::c[q][0] && L::c[p][1] == L::c[q][1] && L::c[p][2] == L::c[q][2]));
    }
    // equilibrium reproduces density and momentum
    const Real rho = 1.03, u[3] = {0.031, -0.017, 0.022};
    Real m0 = 0.0, m1[3] = {0, 0, 0};
    for (int q = 0; q < L::Q; ++q) {
        const Real f = feq<L>(q, rho, u);
        m0 += f;
        for (int d = 0; d < L::D; ++d) m1[d] += f * L::c[q][d];
    }
    CHECK(std::abs(m0 - rho) < 1e-14);
    for (int d = 0; d < L::D; ++d) CHECK(std::abs(m1[d] - rho * u[d]) < 1e-14);
}

TEST_CASE("lattice descriptors: moments up to fourth order, opposites, equilibrium") {
    checkLattice<D2Q9Lattice>();
    checkLattice<D3Q19Lattice>();
    checkLattice<D3Q27Lattice>();
}

TEST_CASE("D2Q9Lattice matches the v2.x D2Q9 constants and equilibrium") {
    REQUIRE(D2Q9Lattice::Q == D2Q9::Q);
    for (int q = 0; q < D2Q9::Q; ++q) {
        CHECK(D2Q9Lattice::c[q][0] == D2Q9::cx[q]);
        CHECK(D2Q9Lattice::c[q][1] == D2Q9::cy[q]);
        CHECK(D2Q9Lattice::w[q] == D2Q9::w[q]);
        CHECK(D2Q9Lattice::opp[q] == D2Q9::opp[q]);
    }
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<Real> U(-0.1, 0.1), R(0.9, 1.1);
    for (int t = 0; t < 1000; ++t) {
        const Real rho = R(rng), u[2] = {U(rng), U(rng)};
        for (int q = 0; q < 9; ++q) {
            const Real a = D2Q9::feq(q, rho, u[0], u[1]);
            const Real b = feq<D2Q9Lattice>(q, rho, u);
#ifdef __FAST_MATH__
            CHECK(std::abs(a - b) <= 1e-15 * std::abs(a));   // fast-math may contract differently
#else
            CHECK(a == b);                                    // same bits in a strict build
#endif
        }
    }
}

TEST_CASE("Vec3d algebra") {
    const Vec3d a{1.0, 2.0, 3.0}, b{-2.0, 0.5, 4.0};
    const Vec3d c = a.cross(b);
    CHECK(std::abs(c.dot(a)) < 1e-14);
    CHECK(std::abs(c.dot(b)) < 1e-14);
    CHECK(std::abs(c.x - (2.0 * 4.0 - 3.0 * 0.5)) < 1e-15);
    CHECK(std::abs(c.y - (3.0 * -2.0 - 1.0 * 4.0)) < 1e-15);
    CHECK(std::abs(c.z - (1.0 * 0.5 - 2.0 * -2.0)) < 1e-15);
    CHECK(std::abs(a.norm2() - 14.0) < 1e-15);
    CHECK(std::abs((a + b - b).x - a.x) < 1e-15);
    Vec3d v = a; comp(v, 2) = 9.0;
    CHECK(comp(v, 2) == 9.0);
    Vec2d w{1.5, -2.5};
    CHECK(comp(w, 0) == 1.5);
    CHECK(comp(w, 1) == -2.5);
}

template <int D>
void checkDelta() {
    // partition of unity and zero first moment for any marker position
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<Real> U(0.0, 1.0);
    for (int t = 0; t < 50; ++t) {
        Real X[3] = {10.0 + U(rng), 10.0 + U(rng), 10.0 + U(rng)};
        Real sum = 0.0, mom[3] = {0, 0, 0};
        int count = 0;
        int lo[3], hi[3];
        for (int d = 0; d < 3; ++d) { lo[d] = (d < D) ? 7 : 0; hi[d] = (d < D) ? 14 : 0; }
        for (int k = lo[2]; k <= hi[2]; ++k)
            for (int j = lo[1]; j <= hi[1]; ++j)
                for (int i = lo[0]; i <= hi[0]; ++i) {
                    const int node[3] = {i, j, k};
                    Real r[3];
                    for (int d = 0; d < D; ++d) r[d] = X[d] - node[d];
                    const Real w = delta<D>(r);
                    if (w > 0.0) ++count;
                    sum += w;
                    for (int d = 0; d < D; ++d) mom[d] += w * (node[d] - X[d]);
                }
        CHECK(std::abs(sum - 1.0) < 2e-3);           // lookup table, linear interpolation
        for (int d = 0; d < D; ++d) CHECK(std::abs(mom[d]) < 2e-3);
        CHECK(count <= stencilSize<D>());
    }
}

TEST_CASE("D-dimensional Peskin kernel") {
    checkDelta<2>();
    checkDelta<3>();
    const Real r2[2] = {0.3, -1.2};
    CHECK(delta<2>(r2) == PeskinDelta::delta2d(0.3, -1.2));
}

TEST_CASE("Grid uses 64-bit indices and matches the 2D LatticeField index") {
    Grid<2> g2({{37, 23}});
    LatticeField f(37, 23);
    for (Index y = 0; y < 23; ++y)
        for (Index x = 0; x < 37; ++x) {
            CHECK(g2.index({{x, y}}) == f.idx(static_cast<int>(x), static_cast<int>(y)));
            CHECK(g2.coords(g2.index({{x, y}})) == std::array<Index, 2>{{x, y}});
        }
    Grid<3> big({{1024, 1024, 1024}});
    CHECK(big.size() == Index(1) << 30);
    CHECK(big.population(26, big.size() - 1) == Index(27) * (Index(1) << 30) - 1);  // > 2^31
    CHECK(big.index({{1023, 1023, 1023}}) == big.size() - 1);
    Grid<3> g3({{4, 5, 6}});
    const int off[3] = {-1, 1, -1};
    CHECK(g3.neighbourPeriodic({{0, 4, 0}}, off) == g3.index({{3, 0, 5}}));
    CHECK_THROWS(Grid<3>({{4, 0, 6}}));
}

TEST_CASE("Build reports its backends and dimensions") {
    const auto b = compiledBackends();
    // the CPU backends first ("openmp", "serial"), then "kokkos" and "gpu" in Kokkos builds
    const auto serial = std::find(b.begin(), b.end(), std::string("serial"));
    REQUIRE(serial != b.end());
    CHECK((serial == b.end() - 1 || *(serial + 1) == "kokkos"));
    CHECK(kokkosEnabled() == (std::find(b.begin(), b.end(), std::string("kokkos")) != b.end()));
#ifdef _OPENMP
    CHECK(b.front() == "openmp");
#endif
    CHECK(supportedDimensions() == std::vector<int>{2, 3});
}
