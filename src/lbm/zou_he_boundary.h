#pragma once
#include "lattice_field.h"
#include "../core/parameters.h"
#include <vector>

namespace softflow {

// Open boundaries at the left (x = 0) and right (x = nx-1) columns,
// Zou & He, Phys. Fluids 9, 1591 (1997).
//
// Inlet (left):
//   VELOCITY : parabolic profile u_x(y) = 4 U y'(H - y')/H^2 (peak U), u_y = 0
//   PRESSURE : prescribed density rho_in, u_y = 0, u_x from mass balance
// Outlet (right): prescribed density rho_out.
//
// Under vertical gravity (setHydrostatic) both prescribed densities follow
// the hydrostatic profile rho(y) = rho_ref exp(3 g_y (y - y_c)), the exact
// rest state of dp/dy = rho g_y with p = rho/3.  rho_ref holds at mid-height
// y_c at both ends, so equal references mean no driving pressure difference.
//
// The boundary columns are collided and forced like any fluid node, and the
// Guo-forced velocity is u = (sum f c + F/2)/rho, so the reconstructed
// populations carry the momentum j = rho u - F/2.
class ZouHeBoundary {
public:
    enum class InletMode { VELOCITY, PRESSURE };

    ZouHeBoundary(Real inlet_velocity, Real outlet_density);

    void setInletVelocity(Real ux) { inlet_ux_ = ux; }
    void setOutletDensity(Real rho) { outlet_rho_ = rho; }
    void setInletDensity(Real rho) { inlet_rho_ = rho; }
    void setInletMode(InletMode m) { inlet_mode_ = m; }
    void setHydrostatic(Real gravity_y) { g_y_ = gravity_y; }

    // Apply inlet (left) and outlet (right) conditions
    void apply(LatticeField& field);

    // Same, on precomputed inlet/outlet node lists
    void apply(LatticeField& field,
               const std::vector<int>& inlet_nodes,
               const std::vector<int>& outlet_nodes);

    void applyInletLeft(LatticeField& field);
    void applyOutletRight(LatticeField& field);

    Real getInletVelocity() const { return inlet_ux_; }
    Real getOutletDensity() const { return outlet_rho_; }
    Real getInletDensity() const { return inlet_rho_; }
    InletMode inletMode() const { return inlet_mode_; }

private:
    Real hydrostaticDensity(Real rho_c, int y, int ny) const;
    void inletNode(LatticeField& field, int y);
    void outletNode(LatticeField& field, int y);

    Real inlet_ux_;
    Real outlet_rho_;
    Real inlet_rho_ = 1.0;
    InletMode inlet_mode_ = InletMode::VELOCITY;
    Real g_y_ = 0.0;
};

} // namespace softflow
