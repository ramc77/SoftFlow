#pragma once
#include "../core/types.h"
#include "../core/parameters.h"

namespace softflow {

class CapsuleSystem;

/// Lubrication correction for near-contact interactions in 2D.
///
/// Two cylinders (radii a1, a2) approaching with normal velocity V_n across a
/// gap h feel, per unit depth (Reynolds lubrication theory),
///     F = 3*sqrt(2)*pi * mu * V_n * (a_eff/h)^(3/2),  a_eff = a1*a2/(a1+a2)
/// (cylinder-wall: a_eff = a). Only the part the lattice cannot resolve is
/// added (Nguyen & Ladd, PRE 66, 2002):
///     xi(h) = 3*sqrt(2)*pi*mu * [ (a_eff/h)^(3/2) - (a_eff/h_c)^(3/2) ],  h < h_c
/// The force is applied once per capsule pair, equal and opposite, at the
/// pair of closest membrane nodes, so momentum is conserved. Because it is
/// integrated explicitly, xi is capped at xi_max.
class LubricationCorrection {
public:
    explicit LubricationCorrection(const LubricationParams& params, Real kinematic_viscosity);

    /// Compute lubrication corrections between all close capsule pairs
    /// and between capsules and walls.
    void computeAll(CapsuleSystem& capsules, int ny, int periodic_nx);

private:
    Real h_threshold_;  // max gap for correction
    Real h_min_;        // regularization cutoff
    Real mu_;           // dynamic viscosity = rho * nu
    Real xi_max_;       // explicit-stability cap on F/V

    Real friction(Real a_eff, Real h) const;

    /// Capsule-capsule lubrication between two close nodes
    void computeCapsulePairLubrication(CapsuleSystem& capsules, int periodic_nx);

    /// Capsule-wall lubrication
    void computeWallLubrication(CapsuleSystem& capsules, int ny);
};

} // namespace softflow
