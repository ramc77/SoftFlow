#pragma once
// SoftFlow 3.0 groundwork: immersed-boundary kernel in D dimensions, the
// product of D one-dimensional Peskin kernels (the same table as the 2D code).
#include "../coupling/delta_function.h"

namespace softflow::nd {

/// Nodes touched by one marker: 4^D for the 4-point kernel (16 in 2D, 64 in 3D).
template <int D>
constexpr int stencilSize() {
    int s = 1;
    for (int d = 0; d < D; ++d) s *= 2 * PeskinDelta::SUPPORT;
    return s;
}

/// delta(r) = prod_d phi(r_d). For D = 2 this is PeskinDelta::delta2d.
template <int D>
inline Real delta(const Real* r) {
    Real w = PeskinDelta::phi(r[0]);
    for (int d = 1; d < D; ++d) w *= PeskinDelta::phi(r[d]);
    return w;
}

}  // namespace softflow::nd
