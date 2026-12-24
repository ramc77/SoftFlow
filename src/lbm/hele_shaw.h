#pragma once
// v2.0 quasi-2D (Hele-Shaw / Brinkman) forcing for the gap-averaged flow.
// See Quasi2DParams in core/parameters.h for the model and references.
#include "../core/types.h"
#include "../core/parameters.h"
#include <vector>

namespace softflow {

class LatticeField;

class HeleShawForcing {
public:
    HeleShawForcing(const Quasi2DParams& p, Real tau);

    /// Plate-friction rate kappa = c_f nu / h^2 for relaxation time tau.
    Real kappa(Real tau) const { return p_.friction_coeff * ((tau - 0.5) / 3.0) / (p_.gap * p_.gap); }
    Real kappa() const { return kappa(tau_); }
    /// Brinkman screening length h / sqrt(c_f).
    Real brinkmanLength() const { return p_.gap / std::sqrt(p_.friction_coeff); }

    /// Add the gap-averaged inertia correction -(1/5) rho (u.grad)u to the
    /// force field (explicit; uses the velocity of the previous step).
    void addGapInertia(LatticeField& field) const;

    /// v2.0 3D columns: per-node footprint coverage phi and footprint
    /// friction kappa_fp = sum phi_c kappa_in,c. The node friction becomes
    /// (1 - phi) c_f nu_loc / H^2 + kappa_fp, and the gap-inertia term is
    /// weighted by (1 - phi) (no Poiseuille profile inside a footprint).
    /// Pass nullptrs to switch the columns off.
    void setColumns(const Real* phi, const Real* kappa_fp) { phi_ = phi; kfp_ = kappa_fp; }

    /// Before collision, after computeMacroscopic(): make the velocity
    /// implicit in the friction and add F = -kappa rho u to the force field.
    void applyImplicitFriction(LatticeField& field, const Real* tau_local);

    /// After the LBM step (computeMacroscopic used F including the friction
    /// of this step): restore the implicit velocity
    /// u = (u_c + kappa u_f / 2) / (1 + kappa / 2).
    void postStepCorrection(LatticeField& field, const Real* tau_local) const;

    const Quasi2DParams& params() const { return p_; }

private:
    Quasi2DParams p_;
    Real tau_;
    std::vector<Real> ufx_, ufy_;   // velocity used in this step's friction
    const Real* phi_ = nullptr;     // footprint coverage (v2.0 columns)
    const Real* kfp_ = nullptr;     // footprint friction
    Real nodeKappa(int n, const Real* tau_local) const {
        const Real k_out = tau_local ? kappa(tau_local[n]) : kappa();
        if (!phi_) return k_out;
        return (1.0 - phi_[n]) * k_out + kfp_[n];
    }
};

} // namespace softflow
