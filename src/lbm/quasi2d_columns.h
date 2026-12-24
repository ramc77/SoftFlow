#pragma once
// v2.0 quasi-2D particles as lubricated 3D columns.
//
// A particle of thickness b between plates H apart, with films h1 (bottom)
// and h2 (top), h1 + b + h2 = H, moving in-plane at U. Lubrication theory of
// the two films (Couette + Poiseuille, pressure p(x, y) uniform across the
// gap) gives, per unit footprint area (docs/quasi2d.md, section 1):
//
//   plate drag on the particle      mu (1/h1 + 1/h2) U
//   pressure force on the particle  -(b + (h1 + h2)/2) grad p = -d_eff grad p,
//                                   d_eff = (H + b)/2
//   column volume flux              d_eff U - ((h1^3 + h2^3)/(12 mu)) grad p
//
// The lattice carries the depth-averaged velocity u_bar = flux / H.
// Eliminating grad p between the flux and the force balance of the particle
// gives, exactly within lubrication theory (docs/quasi2d.md, section 1):
//
//   lattice friction in the footprint  kappa_in = nu H / (z d_eff D),
//   particle forces in lattice units   F_lat = F_3D / D,
//   particle velocity                  U = (H / D) u_bar + (K / d_eff) F_lat / A,
//
// with z = h1 h2 / (h1 + h2), K = (h1^3 + h2^3) / (12 mu) (film leakage) and
// the effective depth D = d_eff + (h1^3 + h2^3) / (12 z d_eff). The last term
// of U is the extra slip that the leakage flow of the films allows under a
// net external force (gravity, contacts, bonds). For a free disc in a
// uniform Darcy flow this reproduces the exact result
//   U / u_inf = 24 H z d_eff / (H^3 + 12 z d_eff^2 + h1^3 + h2^3)      (R >> H)
// and its limits: 3/2 for a vanishing sheet at mid-gap (b -> 0), and
// ~ 12 z / H -> 0 when the films vanish. The input power F_3D . U equals
// H F_lat . u_bar plus the leakage dissipation, so the mapping is
// energy-consistent.
#include "../core/types.h"
#include "../core/parameters.h"
#include <vector>

namespace softflow {

class CapsuleSystem;
class Capsule;
class LatticeField;

class Quasi2DColumns {
public:
    struct Column {
        bool active = false;
        Real b = 0, h1 = 0, h2 = 0;
        Real d_eff = 0;          // (H + b) / 2
        Real depth = 0;          // D = d_eff + (h1^3 + h2^3) / (12 z d_eff): F_lat = F_3D / D
        Real velocity_scale = 1; // H / D
        Real slip_coeff = 0;     // K / d_eff = (h1^3 + h2^3) / (12 mu d_eff)
        Real kappa_in = 0;       // footprint friction rate nu H / (z d_eff D)
        Real buoyancy_scale = 1; // b / D (3D volume A b over the depth D)
    };

    /// Column of a particle with these 3D parameters in a gap H, for the
    /// outer-fluid kinematic viscosity nu and particle speed `speed` (used by
    /// the Bretherton film model). Throws on inconsistent input.
    static Column columnFor(const Quasi2DParticleParams& q, Real gap, Real nu, Real rho0,
                            Real speed);

    /// Bretherton / Park-Homsy film of a pancake droplet:
    /// h = 0.643 (H/2) (3 Ca)^(2/3), Ca = mu U / gamma.
    static Real brethertonFilm(Real gap, Real mu, Real speed, Real gamma);

    /// 3D shell moduli -> ring moduli. Elongation-mode energy equivalence of
    /// a pancake shell (two faces of radius R plus a rim band of height b):
    /// stretch factor (b + 2R)/D with faces, b/D without; bending
    /// (in-plane curvature of the rim band) b/D.
    static Real stretchFactor(Real b, Real R, Real D, bool faces) {
        return (faces ? (b + 2.0 * R) : b) / D;
    }
    static Real bendFactor(Real b, Real D) { return b / D; }

    Quasi2DColumns(const Quasi2DParams& p, int nx, int ny, Real nu_out, Real rho0, bool periodic_x);

    /// Configure capsules not seen before (column state, moduli mapping).
    /// Returns the number of capsules configured in this call.
    int configureNew(CapsuleSystem& caps);
    /// Refresh speed-dependent films (Bretherton) from the current node velocities.
    void updateFilms(CapsuleSystem& caps);
    /// Rasterise the footprints into the coverage phi and the footprint
    /// friction field kappa_fp (= sum_c phi_c kappa_in,c).
    void rasterise(const CapsuleSystem& caps, const LatticeField& field);
    /// Membrane nodes move with the particle: the rigid motion (U, Omega) is
    /// (H / D) times the rigid motion of the depth-averaged velocity of the
    /// footprint interior (plus the leakage slip under the net external
    /// force); the deformation part is (H / D) times the IBM-interpolated
    /// node velocities minus their rigid projection. (The IBM velocity at
    /// the rim itself mixes in the outer fluid, whose tangential speed jumps
    /// across the rim of a confined particle.)
    void setNodeVelocities(CapsuleSystem& caps, const LatticeField& field) const;
    /// Particle-plate Coulomb friction (bottom plate) for heavy particles.
    void applyPlateFriction(CapsuleSystem& caps) const;

    const std::vector<Real>& coverage() const { return phi_; }
    const std::vector<Real>& footprintFriction() const { return kfp_; }
    bool anyActive() const { return any_active_; }
    int warnedLegacy() const { return n_legacy_; }

private:
    struct Cell { int n; Real w; Real x, y; };   // lattice node, coverage, unwrapped centre
    void rasteriseOne(const Capsule& cap, Real kappa_in, const LatticeField& field, std::vector<Cell>& cells);
    std::vector<std::vector<Cell>> cells_;   // per capsule (index), from the last rasterisation
    std::vector<int> cell_ids_;              // capsule id of each list

    Quasi2DParams p_;
    int nx_, ny_;
    Real nu_, rho0_;
    bool periodic_x_;
    std::vector<Real> phi_, kfp_;
    bool any_active_ = false;
    int n_legacy_ = 0;
};

} // namespace softflow
