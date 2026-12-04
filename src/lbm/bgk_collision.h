#pragma once
#include "lattice_field.h"
#include "../core/parameters.h"

namespace softflow {

class BGKCollision {
public:
    explicit BGKCollision(Real tau);

    // Set relaxation time
    void setTau(Real tau) { tau_ = tau; omega_ = 1.0 / tau; }
    Real getTau() const { return tau_; }

    // Perform BGK collision with Guo forcing on entire field
    // tau_local (optional): per-node relaxation time, size N. When given it
    // overrides the constant tau (viscosity contrast / non-Newtonian fluids).
    void collide(LatticeField& field, const Real* tau_local = nullptr);

private:
    Real tau_;    // relaxation time
    Real omega_;  // 1/tau
};

} // namespace softflow
