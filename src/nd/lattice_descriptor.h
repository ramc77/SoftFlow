#pragma once
// SoftFlow 3.0 groundwork: lattice descriptors as types, so solver code can be
// written once and instantiated for D2Q9, D3Q19 or D3Q27.
//
// D2Q9Lattice copies the direction order, weights and opposites of the v2.x
// D2Q9 namespace (lbm/lattice.h); a unit test checks that they agree entry by
// entry and that feq() gives the same bits. The v2.x engine keeps using the
// D2Q9 namespace directly.
#include "../core/types.h"
#include "../lbm/lattice.h"

namespace softflow::nd {

struct D2Q9Lattice {
    static constexpr int D = 2;
    static constexpr int Q = 9;
    static constexpr int c[Q][3] = {
        { 0,  0, 0}, { 1,  0, 0}, { 0,  1, 0}, {-1,  0, 0}, { 0, -1, 0},
        { 1,  1, 0}, {-1,  1, 0}, {-1, -1, 0}, { 1, -1, 0}};
    static constexpr Real w[Q] = {
        4.0 / 9.0,
        1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};
    static constexpr int opp[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    static constexpr const char* name = "D2Q9";
};

/// D3Q19: rest, 6 faces (w 1/18), 12 edges (w 1/36).
struct D3Q19Lattice {
    static constexpr int D = 3;
    static constexpr int Q = 19;
    static constexpr int c[Q][3] = {
        { 0, 0, 0},
        { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1},
        { 1, 1, 0}, {-1,-1, 0}, { 1,-1, 0}, {-1, 1, 0},
        { 1, 0, 1}, {-1, 0,-1}, { 1, 0,-1}, {-1, 0, 1},
        { 0, 1, 1}, { 0,-1,-1}, { 0, 1,-1}, { 0,-1, 1}};
    static constexpr Real w[Q] = {
        1.0 / 3.0,
        1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
        1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};
    static constexpr int opp[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
    static constexpr const char* name = "D3Q19";
};

/// D3Q27: rest (8/27), 6 faces (2/27), 12 edges (1/54), 8 corners (1/216).
struct D3Q27Lattice {
    static constexpr int D = 3;
    static constexpr int Q = 27;
    static constexpr int c[Q][3] = {
        { 0, 0, 0},
        { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1},
        { 1, 1, 0}, {-1,-1, 0}, { 1,-1, 0}, {-1, 1, 0},
        { 1, 0, 1}, {-1, 0,-1}, { 1, 0,-1}, {-1, 0, 1},
        { 0, 1, 1}, { 0,-1,-1}, { 0, 1,-1}, { 0,-1, 1},
        { 1, 1, 1}, {-1,-1,-1}, { 1, 1,-1}, {-1,-1, 1},
        { 1,-1, 1}, {-1, 1,-1}, {-1, 1, 1}, { 1,-1,-1}};
    static constexpr Real w[Q] = {
        8.0 / 27.0,
        2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0,
        1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0,
        1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0,
        1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0,
        1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0};
    static constexpr int opp[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
                                   20, 19, 22, 21, 24, 23, 26, 25};
    static constexpr const char* name = "D3Q27";
};

/// Speed of sound squared, the same for all three lattices.
constexpr Real cs2 = 1.0 / 3.0;
constexpr Real cs4 = cs2 * cs2;

/// Second-order equilibrium for direction q. u has L::D components.
/// For D2Q9 the sums run in the same order as D2Q9::feq, so the bits agree.
template <class L>
inline Real feq(int q, Real rho, const Real* u) {
    Real eu = 0.0, uu = 0.0;
    for (int d = 0; d < L::D; ++d) {
        eu += static_cast<Real>(L::c[q][d]) * u[d];
        uu += u[d] * u[d];
    }
    return L::w[q] * rho * (1.0 + eu / cs2 + (eu * eu) / (2.0 * cs4) - uu / (2.0 * cs2));
}

}  // namespace softflow::nd
