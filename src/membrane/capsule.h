#pragma once
#include "../core/types.h"
#include "../core/parameters.h"
#include <vector>
#include <cmath>

namespace softflow {

class Capsule {
public:
    /// Compute optimal number of membrane nodes for IBM coupling.
    /// Uses ds ≈ 0.75 Δx  (Peskin, Acta Numerica 2002: ds ≤ Δx for 4-pt delta).
    /// Minimum 12 nodes to maintain polygon quality.
    static int computeOptimalNodes(Real radius, Real target_ds = 0.75) {
        int n = static_cast<int>(std::ceil(2.0 * PI * radius / target_ds));
        return std::max(n, 12);
    }

    /// Point t in [0, 2 pi) on the unit red-cell outline (Evans & Fung 1972).
    static Vec2d rbcProfile(Real t) {
        const Real c = std::cos(t), c2 = c * c;
        return Vec2d{c, 0.5 * std::sin(t) * (0.207161 + 2.002558 * c2 - 1.122762 * c2 * c2)};
    }
    static constexpr Real RBC_PERIMETER = 4.929;   // perimeter / half-length
    static constexpr Real RBC_AREA = 0.8916;       // area / half-length^2

    /// Number of membrane nodes used when num_nodes <= 0 (spacing ~0.75 dx).
    static int defaultNodes(const MembraneParams& params, Real radius, int num_nodes) {
        if (params.shape == CapsuleShape::CUSTOM && params.custom_outline.size() >= 3)
            return static_cast<int>(params.custom_outline.size());
        if (num_nodes > 0) return num_nodes;
        if (params.shape == CapsuleShape::RBC)
            return std::max(static_cast<int>(std::ceil(RBC_PERIMETER * radius / 0.75)), 16);
        if (params.shape == CapsuleShape::ELLIPSE || params.shape == CapsuleShape::FIBER) {
            // Ramanujan's perimeter of an ellipse with semi-axes R and R*aspect
            const Real a = radius, b2 = radius * params.aspect_ratio;
            const Real P = PI * (3.0 * (a + b2) - std::sqrt((3.0 * a + b2) * (a + 3.0 * b2)));
            return std::max(static_cast<int>(std::ceil(P / 0.75)), 12);
        }
        return computeOptimalNodes(radius);
    }

    /// If num_nodes <= 0, automatically computed from radius.
    Capsule(int id, Vec2d center, Real radius, int num_nodes,
            const MembraneParams& params, int type = 0);

    void clearForces();
    void computeMembraneForces();
    Vec2d centroid() const;
    Real area() const;
    Real perimeter() const;
    Real deformationIndex() const;   // equivalent-ellipse Taylor D
    Real inclinationAngle() const;   // major axis vs x, (-pi/2, pi/2]
    Real bendingEnergy() const;      // discrete elastica, 0 if not enabled
    void moveNodes(Real dt);

    /// Enable per-node periodic wrapping in x.
    void setPeriodicX(int nx) { periodic_nx_ = nx; }
    int  getPeriodicX() const { return periodic_nx_; }

    int numNodes() const { return num_nodes_; }
    int getId() const { return id_; }
    int getType() const { return type_id_; }
    int getTypeId() const { return type_id_; }

    // Per-node accessors (used by IBM coupling and I/O)
    Vec2d nodePosition(int k) const { return nodes_[k]; }
    Vec2d nodeVelocity(int k) const { return velocities_[k]; }
    Vec2d nodeForce(int k) const { return forces_[k]; }
    void setNodeVelocity(int k, const Vec2d& v) { velocities_[k] = v; }

    // Effective radius (from rest area: A = pi*r^2)
    Real effectiveRadius() const {
        return std::sqrt(rest_area_ / PI);
    }

    bool isRigid() const { return is_rigid_; }

    // ── v2.0 quasi-2D column state (set by Quasi2DColumns) ──
    const Quasi2DParticleParams& q2dParams() const { return q2d_params_; }
    bool q2dConfigured() const { return q2d_configured_; }
    void setQ2DConfigured(bool v) { q2d_configured_ = v; }
    /// Column active: thickness given, films, effective depth, velocity scale.
    bool q2dActive() const { return q2d_active_; }
    Real q2dThickness() const { return q2d_b_; }
    Real q2dFilmBottom() const { return q2d_h1_; }
    Real q2dFilmTop() const { return q2d_h2_; }
    Real q2dEffectiveDepth() const { return q2d_deff_; }   // (H + b)/2
    Real q2dDepth() const { return q2d_depth_; }           // D: F_lattice = F_3D / D
    Real q2dVelocityScale() const { return q2d_vscale_; }  // H / D
    Real q2dSlipCoeff() const { return q2d_slip_; }        // K / d_eff (leakage slip per lattice force / area)
    Real q2dFrictionRate() const { return q2d_kappa_in_; }
    Real q2dBuoyancyScale() const { return q2d_buoy_; }
    /// Lattice force per unit of external force: 1 / D for a quasi-2D column
    /// (its forces are 3D forces), 1 otherwise (2D forces per unit depth).
    Real externalForceScale() const { return q2d_active_ ? 1.0 / q2d_depth_ : 1.0; }
    /// Add an external force (contact, bond) to node k. Use this, not
    /// forces(), for every force that is a 3D force in quasi-2D.
    void addExternalForce(int k, const Vec2d& F) { forces_[k] += F * externalForceScale(); }
    void setQ2DColumn(bool active, Real b, Real h1, Real h2, Real d_eff, Real depth,
                      Real vscale, Real slip, Real kappa_in, Real buoy) {
        q2d_active_ = active; q2d_b_ = b; q2d_h1_ = h1; q2d_h2_ = h2; q2d_deff_ = d_eff;
        q2d_depth_ = depth; q2d_vscale_ = vscale; q2d_slip_ = slip; q2d_kappa_in_ = kappa_in;
        q2d_buoy_ = buoy;
    }
    /// Multiply the elastic moduli by the 3D -> ring factors (called once).
    void scaleMembraneModuli(Real stretch_factor, Real bend_factor) {
        k_stretch_ *= stretch_factor; G_s_ *= stretch_factor; eta_membrane_ *= stretch_factor;
        k_bend_ *= bend_factor;
        wlc_kBT_p_ *= stretch_factor; wlc_k_pow_ *= stretch_factor;
    }
    Real kStretch() const { return k_stretch_; }
    Real shearModulus() const { return G_s_; }
    Real kBend() const { return k_bend_; }

    // ── v1.2 accessors ──
    Real restEdgeLength(int i) const { return rest_lengths_[i]; }
    Real restPerimeter() const { return rest_perimeter_; }
    Real restArea() const { return rest_area_; }
    /// Relative area error (A - A0) / A0.
    Real areaError() const { return (rest_area_ > 0.0) ? (area() - rest_area_) / rest_area_ : 0.0; }
    /// Largest current edge length (membrane leaks once this exceeds ~1 lattice unit).
    Real maxEdgeLength() const {
        Real m = 0.0;
        for (int i = 0; i < num_nodes_; ++i) m = std::max(m, minImageDiff(nodes_[next(i)], nodes_[i]).norm());
        return m;
    }
    /// Kelvin-Voigt history (saved by the v5 checkpoint for bit-exact restarts).
    const std::vector<Real>& prevLengths() const { return prev_lengths_; }
    bool hasPrevLengths() const { return has_prev_lengths_; }
    void setPrevLengths(const std::vector<Real>& v, bool has) {
        if (static_cast<int>(v.size()) == num_nodes_) prev_lengths_ = v;
        has_prev_lengths_ = has;
    }
    /// Unwrapped node positions (contiguous across the periodic seam).
    std::vector<Vec2d> unwrappedPositions() const {
        std::vector<Vec2d> uw(num_nodes_);
        if (num_nodes_ == 0) return uw;
        uw[0] = nodes_[0];
        for (int k = 1; k < num_nodes_; ++k) uw[k] = uw[k - 1] + minImageDiff(nodes_[k], nodes_[k - 1]);
        return uw;
    }

    // Largest distance of a membrane node from the centroid (overlap tests
    // for non-circular shapes; effectiveRadius() would under-estimate it).
    Real boundingRadius() const {
        Vec2d c = centroid();
        Real r2 = 0.0;
        for (const auto& p : nodes_) r2 = std::max(r2, minImageDiff(p, c).norm2());
        return std::sqrt(r2);
    }

    // Membrane model accessor
    MembraneModel getMembraneModel() const { return model_; }

    // Viscosity ratio for this capsule
    Real getViscosityRatio() const { return viscosity_ratio_; }

    // Density and buoyancy (Feng & Michaelides 2004, Aidun & Clausen 2010)
    void setDensity(Real d) { density_ = d; }
    Real getDensity() const { return density_; }
    Real enclosedArea() const { return area(); }  // Shoelace formula (reuses area())
    Real mass() const { return density_ * area(); }
    void applyBuoyancyForce(Real gx, Real gy, Real rho_fluid);

    // Direct access to node data vectors
    std::vector<Vec2d>& positions() { return nodes_; }
    const std::vector<Vec2d>& positions() const { return nodes_; }
    std::vector<Vec2d>& velocities() { return velocities_; }
    const std::vector<Vec2d>& velocities() const { return velocities_; }
    std::vector<Vec2d>& forces() { return forces_; }
    const std::vector<Vec2d>& forces() const { return forces_; }

private:
    void secondMoments(Real& mxx, Real& myy, Real& mxy) const;

    std::vector<Vec2d> nodes_;
    std::vector<Vec2d> velocities_;
    std::vector<Vec2d> forces_;
    int num_nodes_;
    Real rest_area_;
    Real rest_perimeter_;
    std::vector<Real> rest_lengths_;
    std::vector<Real> rest_angles_;     // rest turning angle at each node (bending reference)
    std::vector<Real> rest_ds_;         // rest arc length attributed to each node

    // Membrane model
    MembraneModel model_;
    Real k_stretch_;       // Hookean spring constant
    Real G_s_;             // surface shear modulus (Neo-Hookean / Skalak)
    Real C_skalak_;        // Skalak area dilation ratio

    // Bending
    Real k_bend_;
    bool use_helfrich_;
    Real kappa_0_;         // spontaneous curvature

    // Conservation / damping
    Real k_area_;
    Real k_perimeter_;
    Real gamma_visc_;       // translational damping
    Real eta_membrane_;     // Kelvin-Voigt membrane viscosity (strain-rate damping)

    // Previous edge lengths for Kelvin-Voigt viscoelastic model
    std::vector<Real> prev_lengths_;
    bool has_prev_lengths_ = false;

    // Viscosity contrast
    Real viscosity_ratio_;

    // Density (1.0 = neutrally buoyant)
    Real density_;

    // Shape
    CapsuleShape shape_;
    Real         aspect_ratio_;
    Real         indent_depth_;
    bool         is_rigid_;

    // v2.0 quasi-2D
    Quasi2DParticleParams q2d_params_;
    bool q2d_configured_ = false, q2d_active_ = false;
    Real q2d_b_ = 0, q2d_h1_ = 0, q2d_h2_ = 0, q2d_deff_ = 0, q2d_depth_ = 0;
    Real q2d_vscale_ = 1.0, q2d_slip_ = 0.0, q2d_kappa_in_ = 0.0, q2d_buoy_ = 1.0;

    int type_id_;
    int id_;
    int periodic_nx_ = 0;  // 0 = no periodic wrapping

    // Helpers for wrapping indices on the closed ring
    int prev(int i) const { return (i - 1 + num_nodes_) % num_nodes_; }
    int next(int i) const { return (i + 1) % num_nodes_; }

    // Minimum-image difference vector in x (for periodic BC)
    Vec2d minImageDiff(const Vec2d& a, const Vec2d& b) const {
        Vec2d d = a - b;
        if (periodic_nx_ > 0) {
            Real Lx = static_cast<Real>(periodic_nx_);
            if (d.x >  0.5 * Lx) d.x -= Lx;
            if (d.x < -0.5 * Lx) d.x += Lx;
        }
        return d;
    }

    // WLC parameters (computed at construction)
    Real wlc_L_max_ratio_;
    Real wlc_kBT_p_;     // kBT / persistence length
    Real wlc_k_pow_;     // repulsive power-law coefficient

    // Force computation methods
    void computeStretchingForces();
    void computeStretchingForcesHookean();
    void computeStretchingForcesNeoHookean();
    void computeStretchingForcesSkalak();
    void computeStretchingForcesWLC();
    void computeBendingForces();
    void computeAreaForces();
    void computePerimeterForces();
    void computeViscousDamping();
    void computeMembraneViscosity();  // Kelvin-Voigt viscoelastic damping
};

} // namespace softflow
