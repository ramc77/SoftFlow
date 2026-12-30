#pragma once
#include "lattice_field.h"
#include "lbm_solver.h"
#include <cstdint>
#include <vector>

namespace softflow {

/**
 * Mass-conserving free-surface LBM (volume of fluid on the lattice), after
 * Koerner et al., J. Stat. Phys. (2005), doi:10.1007/s10955-005-8879-8, and
 * Thuerey, PhD thesis, Erlangen (2007).
 *
 * Every node is GAS (CellType::EMPTY), INTERFACE or LIQUID (both
 * CellType::FLUID). Liquid nodes hold mass m = rho; an interface node holds
 * a mass 0 <= m <= rho, its fill fraction is eps = m / rho; gas holds none.
 *
 * Each step, after the LBM step (collide, stream, macroscopic):
 *   1. Mass exchange of each interface node with its neighbours, from the
 *      populations that just crossed the link (post-collision outgoing f_i
 *      against incoming f_opp):
 *        liquid neighbour     dm = f_in - f_out
 *        interface neighbour  dm = (f_in - f_out) (eps_x + eps_n) / 2
 *        gas, solid           dm = 0
 *      Every term has the opposite one at the neighbour, so the total mass
 *      sum(rho over liquid) + sum(m over interface) is conserved to round-off.
 *   2. The populations an interface node pulled from gas are rebuilt with
 *      the gas at rest at rho_atm:  f_i = feq_i(rho_atm, u) + feq_opp(rho_atm, u) - f_opp*
 *      (f_opp* the node's own outgoing population toward the gas).
 *   3. An interface node fills at m > (1 + kappa) rho and turns liquid; its
 *      gas neighbours become interface (equilibrium at the mean density and
 *      velocity of their liquid and interface neighbours, m = 0). It empties
 *      at m < -kappa rho and turns gas; its liquid neighbours become
 *      interface (m = rho). An interface node with no gas neighbour turns
 *      liquid, and one with no liquid or interface neighbour turns gas,
 *      whatever its mass (Thuerey 2007), so no gas is trapped below the
 *      surface. The excess (m - rho, or m) goes in equal parts to the
 *      neighbouring interface nodes, or, if there are none, to all
 *      interface nodes. kappa is `threshold`.
 *
 * Gravity acts on the fluid as rho g (sim.gravity(..., apply_to="fluid")).
 * Liquid never touches gas: an interface layer always separates them.
 */
class FreeSurface {
public:
    enum State : std::uint8_t { GAS = 0, INTERFACE = 1, LIQUID = 2, OTHER = 3 };

    /**
     * @param solver     the LBM solver (its neighbour table and node lists)
     * @param rho_atm    density of the gas, at rest
     * @param threshold  kappa: margin past full or empty before a node converts
     */
    explicit FreeSurface(LBMSolver& solver, Real rho_atm = 1.0, Real threshold = 0.002);

    /// Mark a rectangle [x0, x1] x [y0, y1] (inclusive) as gas. Before apply().
    void markEmpty(int x0, int y0, int x1, int y1);

    /// Set up the gas, interface and liquid nodes. After initialize(), before any step.
    void apply(LatticeField& field);

    /// Mass exchange, gas populations and conversions. After each LBM step.
    void step(LatticeField& field);

    // Query
    int  totalWetted() const { return total_wetted_; }   ///< gas nodes that turned interface
    bool isOriginallyEmpty(int x, int y) const;
    /// Liquid mass: sum of rho over liquid nodes plus m over interface nodes.
    Real totalMass(const LatticeField& field) const;
    /// Fill fraction of node (x, y): 1 liquid, m / rho interface, 0 gas.
    Real fill(int x, int y) const { return fill_[idx(x, y)]; }
    State state(int x, int y) const { return static_cast<State>(state_[idx(x, y)]); }
    const std::vector<Real>& fillField() const { return fill_; }

private:
    LBMSolver& solver_;
    int        nx_, ny_;
    Real       rho_atm_;
    Real       threshold_;
    int        total_wetted_ = 0;
    bool       applied_ = false;

    std::vector<bool>         originally_empty_;
    std::vector<std::uint8_t> state_;
    std::vector<Real>         mass_, fill_, ux_, uy_;   // interface mass, fill, last velocity

    int idx(int x, int y) const { return y * nx_ + x; }
    void refreshMacro(LatticeField& field, int n);
};

} // namespace softflow
