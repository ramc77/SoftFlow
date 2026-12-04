#pragma once
#include "lattice_field.h"
#include "../core/parameters.h"

namespace softflow {

/// Regularized BGK collision operator (Latt & Chopard, Phys. Rev. E 2006).
/// Projects the non-equilibrium part of the distribution onto the second-order
/// polynomial (stress tensor) form, then relaxes. This eliminates spurious
/// higher-order non-equilibrium modes, improving stability at low viscosity.
class RegularizedBGK {
public:
    explicit RegularizedBGK(Real tau);

    /// Perform regularized collision on the entire lattice field.
    /// Includes Guo forcing term for external forces.
    // tau_local (optional): per-node relaxation time, size N. When given it
    // overrides the constant tau (viscosity contrast / non-Newtonian fluids).
    void collide(LatticeField& field, const Real* tau_local = nullptr);

private:
    Real tau_;
    Real omega_;  // 1/tau
};

} // namespace softflow
