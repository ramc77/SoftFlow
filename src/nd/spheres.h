#pragma once
// SoftFlow 3.0 stage 2: the immersed boundary on the shared fluid, and rigid
// spheres moved by it.
//
// Immersed boundary (Peskin 2002):
//   * the 4-point kernel phi(r) as a product of three 1D kernels, a 4 x 4 x 4
//     = 64-node stencil around each marker;
//   * the stencil wraps across periodic axes; on a wall axis the nodes past
//     the wall are dropped and the remaining weights are renormalised to sum
//     to one (wall renormalisation);
//   * on a 2D lattice (nz = 1) the z offsets wrap onto the one layer, so the
//     same code gives the 16-node 2D stencil.
//
// Rigid spheres (multi-direct forcing, Wang, Fan and Luo 2008; rigid-body
// approximation of the inner fluid, Uhlmann 2005 and Breugem 2012):
//   * markers spread evenly on the sphere (Fibonacci lattice) at radius
//     R - retraction, about one marker per lattice area, each carrying a
//     volume dV = 4 pi R_m^2 / N_m (one lattice spacing thick);
//   * each step: the fluid is collided and streamed with last step's force,
//     the macroscopic velocity is found without it, then `iterations` passes
//     of interpolate -> force F_k = 2 rho (U_k - u_k) -> spread -> correct the
//     node velocity by f / (2 rho) give the force field for the next step;
//   * Newton-Euler with explicit Euler steps, with the momentum of the fluid
//     inside the sphere taken from the lattice (Kempe and Froehlich 2012):
//       rho_p V_p dU/dt     = -sum F_k dV + rho_f d/dt int_Vp u dV + (rho_p - rho_f) V_p g + F_ext
//       I_p dOmega/dt       = -sum r_k x F_k dV + rho_f d/dt int_Vp r x u dV + T_ext
//     The marker force enters as the mean of this step's and the last: with
//     Guo forcing the fluid's momentum (sum c f + F/2) gains half of each, so
//     sphere and fluid exchange exactly the same momentum, and the odd-even
//     oscillation that the one-sided force drives in a free sphere is gone.
//     The integrals use a volume fraction that ramps from 1 to 0 over one
//     lattice spacing at the surface. This stays stable for light spheres
//     (density ratio down to about 0.3), where the rigid-body approximation
//     of the inner fluid fails below about 1.2. A `fixed` sphere keeps its
//     velocity and only reports the force on it.
//
// A marker sphere acts larger than its markers: with this 4-point kernel its
// hydrodynamic radius (from the Hasimoto drag, TRT, tau = 1) is the marker
// radius plus 0.67 lattice units at R = 4, 0.57 at R = 6 and 0.56 at R = 8,
// close to 0.52 + 2.4 / R^2. By default (`retraction` < 0) the markers sit
// that far inside R, so the sphere acts with the radius you give; a value
// >= 0 sets the retraction directly (tests/v30/test_spheres.cpp,
// docs/3d/stage2.md).
#include "fluid.h"
#include "membrane3d.h"
#include "contact3d.h"
#include "adhesion3d.h"
#include "rigid_shape.h"

#include <map>
#include <memory>

#include <array>
#include <vector>

namespace softflow::nd {

struct RigidSphere {
    std::array<Real, 3> center{0.0, 0.0, 0.0};     // lattice coordinates of the fluid nodes
    std::array<Real, 3> velocity{0.0, 0.0, 0.0};
    std::array<Real, 3> omega{0.0, 0.0, 0.0};       // angular velocity
    Real radius = 4.0;
    Real density = 2.0;                              // rho_p (the fluid has rho0)
    bool fixed = false;                              // keep velocity and omega as given
    std::uint8_t pad_fixed_[7]{};                    // checkpoints write the struct whole: no stray bytes
    std::array<Real, 3> external_force{0.0, 0.0, 0.0};
    std::array<Real, 3> external_torque{0.0, 0.0, 0.0};

    // Filled by the solver after each step: hydrodynamic force and torque on
    // the sphere, -sum F_k dV and -sum r_k x F_k dV.
    std::array<Real, 3> force{0.0, 0.0, 0.0};
    std::array<Real, 3> torque{0.0, 0.0, 0.0};

    // Momentum of the fluid inside, int u dV and int r x u dV, at the last step.
    std::array<Real, 3> inner_momentum{0.0, 0.0, 0.0};
    std::array<Real, 3> inner_angular{0.0, 0.0, 0.0};
    bool inner_known = false;
    std::uint8_t pad_inner_[7]{};
    // Marker force and torque of the previous step (see moveSpheres).
    std::array<Real, 3> force_prev{0.0, 0.0, 0.0};
    std::array<Real, 3> torque_prev{0.0, 0.0, 0.0};
    // Lubrication force at the last step (stage 4; zero when lubrication is off).
    std::array<Real, 3> lubrication_force{0.0, 0.0, 0.0};
    // Force and torque from capsules at the last step: contact and squeeze film
    // against membranes (stage 4; applied explicitly in the next velocity update).
    std::array<Real, 3> capsule_force{0.0, 0.0, 0.0};
    std::array<Real, 3> capsule_torque{0.0, 0.0, 0.0};
    // Contact force and torque from other spheres and the walls at the last
    // step (stage 4, with setContact; Derjaguin form of the membrane law).
    std::array<Real, 3> contact_force{0.0, 0.0, 0.0};
    std::array<Real, 3> contact_torque{0.0, 0.0, 0.0};
    // A rigid ellipsoid instead of a sphere: semi-axes along the body axes,
    // all > 0 (zero: a sphere of `radius`). addSphere then sets `radius` to the
    // largest semi-axis (the bounding radius). orientation turns body vectors
    // into lab vectors, a unit quaternion (w, x, y, z).
    std::array<Real, 3> semi_axes{0.0, 0.0, 0.0};
    std::array<Real, 4> orientation{1.0, 0.0, 0.0, 0.0};
};

/// True for a rigid ellipsoid (semi_axes set), false for a sphere.
inline bool isEllipsoid(const RigidSphere& s) { return s.semi_axes[0] > 0.0; }
/// Volume of a rigid sphere or ellipsoid.
inline Real rigidVolume(const RigidSphere& s) {
    return isEllipsoid(s) ? ellipsoidVolume(s.semi_axes) : 4.0 / 3.0 * PI * s.radius * s.radius * s.radius;
}
inline Ellipsoid rigidGeometry(const RigidSphere& s) {
    return Ellipsoid{V3{s.center[0], s.center[1], s.center[2]}, s.orientation,
                     isEllipsoid(s) ? s.semi_axes : V3{s.radius, s.radius, s.radius}};
}

struct SphereParams {
    int iterations = 3;               // multi-direct forcing passes
    Real retraction = -1.0;           // < 0: 0.52 + 2.4 / R^2 (hydrodynamic-radius correction)
    Real marker_spacing = 1.0;        // about one marker per marker_spacing^2 of surface
    std::array<Real, 3> gravity{0.0, 0.0, 0.0};   // acts on spheres as (rho_p - rho_f) V_p g
    /// Capsules: semi-implicit membrane force. 0 (default): explicit, F = F(x).
    /// k > 0: k relaxed fixed-point passes towards F = F(x + u[F]), u[F] the
    /// vertex velocity that F itself produces this step. It raises the stiffness
    /// (Gs, Skalak C) that stays stable; 4 is a good start. Two-way coupling only.
    int membrane_iterations = 0;
    Real membrane_relaxation = 0.5;   // share of each pass's correction taken, in (0, 1]
    /// Capsules: distance d of the fluid markers inside the membrane, so that the
    /// drag on the capsule is that of its mesh size, as `retraction` does for
    /// spheres. 0: markers on the membrane. < 0: defaultCapsuleRetraction().
    /// Two-way coupling only. Experimental: fitted to the drag on a sphere; it does
    /// not reduce the finite-radius error of the deformation in shear, and for
    /// long runs of a stiff capsule the true offset grows beyond it.
    Real capsule_retraction = 0.0;
};

/// Marker retraction for a sphere of radius R (the default correction).
inline Real defaultRetraction(Real R) { return 0.52 + 2.4 / (R * R); }
/// The same for a capsule of volume 4/3 pi R^3. Markers on a sphere of radius r
/// whose shape the membrane holds act like a sphere of radius r + 0.6 + 1.9 / r^2
/// (drag in a periodic box, r = 3 to 6); solved here for r + offset = R.
inline Real defaultCapsuleRetraction(Real R) {
    Real d = 0.6;
    for (int i = 0; i < 50; ++i) {
        const Real r = R - d > 1.5 ? R - d : 1.5;
        d = 0.5 * (d + 0.6 + 1.9 / (r * r));
    }
    return d;
}

/// Markers y and membrane x = y + d n(y), n the area-weighted vertex normals of
/// the marker surface itself (one d per vertex).
void offsetSurface(const std::vector<V3>& y, const std::vector<std::array<int, 3>>& f,
                   const std::vector<Real>& d, std::vector<V3>& x);
/// Chain rule for the forces: with E(x(y)), F = -dE/dx becomes -dE/dy. Total
/// force and total torque (about the markers) are those of an energy that does
/// not change under rigid motion: zero for internal forces.
void offsetForces(const std::vector<V3>& y, const std::vector<std::array<int, 3>>& f,
                  const std::vector<Real>& d, std::vector<V3>& F);
/// The markers y whose offset surface is x. Returns the largest error left.
Real insetSurface(const std::vector<V3>& x, const std::vector<std::array<int, 3>>& f,
                  const std::vector<Real>& d, std::vector<V3>& y);

/// 1D Peskin 4-point kernel.
Real peskin4(Real r);

/// N points spread evenly on the unit sphere (Fibonacci lattice).
std::vector<std::array<Real, 3>> fibonacciSphere(int n);

template <class L>
class SphereSuspension {
public:
    SphereSuspension(LBFluid<L>& fluid, const SphereParams& p);

    int addSphere(const RigidSphere& s);
    RigidSphere& sphere(int i) { return spheres_[static_cast<size_t>(i)]; }
    const RigidSphere& sphere(int i) const { return spheres_[static_cast<size_t>(i)]; }
    int numSpheres() const { return static_cast<int>(spheres_.size()); }
    int numMarkers(int i) const { return static_cast<int>(unit_[static_cast<size_t>(i)].size()); }
    /// Radius of sphere i's markers (its radius minus the retraction; for an
    /// ellipsoid its shortest retracted semi-axis).
    Real markerRadius(int i) const { return marker_r_[static_cast<size_t>(i)]; }

    // ── deformable capsules (stage 3) ──
    /// Add a capsule: the mesh in lattice coordinates is its rest shape. Its
    /// vertices are immersed-boundary markers: membrane forces are spread to
    /// the fluid and the vertices move with the interpolated velocity.
    int addCapsule(const TriMesh& mesh, const MembraneParams3D& p);
    Membrane3D& capsule(int i) { return capsules_[static_cast<size_t>(i)]; }
    const Membrane3D& capsule(int i) const { return capsules_[static_cast<size_t>(i)]; }
    /// Fluid markers of capsule i (its vertices when capsule_retraction = 0).
    const std::vector<V3>& capsuleMarkers(int i) const { return markers(static_cast<size_t>(i)); }
    int numCapsules() const { return static_cast<int>(capsules_.size()); }
    /// Lubrication between close bodies and walls (stage 4); off by default.
    void setLubrication(const LubricationParams3D& l) { lub_ = l; walls_.reset(); }
    /// Adhesion bonds (Bell model) to wall ligands and between capsules.
    /// Receptors are placed on each capsule's shape when it is added (or now,
    /// for capsules already added). Replaces any earlier adhesion state.
    /// types[i]: the type of capsule i, for the pair and wall rules (empty: all 0).
    void setAdhesion(const AdhesionParams3D& a, const std::vector<int>& types = {});
    /// Ligands on obstacle surfaces (lattice coordinates), after setAdhesion.
    void addAdhesionLigands(const std::vector<V3>& x) {
        if (!adh_) throw std::logic_error("addAdhesionLigands: call setAdhesion first");
        adh_->addLigands(x);
    }
    const Adhesion3D* adhesion() const { return adh_.get(); }
    const LubricationParams3D& lubrication() const { return lub_; }
    /// Contact between capsules and with walls (stage 4); off by default.
    void setContact(const ContactParams3D& c) { contact_ = c; walls_.reset(); chist_.clear(); shist_.clear(); }
    const ContactParams3D& contact() const { return contact_; }
    /// Total contact force on capsule i at the last step (from other capsules and walls).
    std::array<Real, 3> contactForce(int i) const {
        return i < static_cast<int>(contact_force_.size()) ? contact_force_[static_cast<size_t>(i)] : V3{0, 0, 0};
    }

    /// Refresh the inner viscosity field every k steps (default 1).
    void setViscosityUpdateInterval(int k) { visc_every_ = k < 1 ? 1 : k; }
    /// Nodes inside capsule i (ray casting along z), as lattice indices.
    std::vector<Index> insideNodes(int i) const;

    /// One coupled step: fluid, immersed boundary, capsules, spheres.
    void step();
    void run(std::int64_t steps) { for (std::int64_t s = 0; s < steps; ++s) step(); }
    /// step() in parts, for a fluid stepped elsewhere (MPI, stage 6): beginStep()
    /// before the fluid's collision (true when it set a new viscosity field),
    /// then the fluid's collision, streaming, cleared force field and
    /// macroscopic update, then endStep() for the particles.
    bool beginStep();
    void endStep();

    LBFluid<L>& fluid() { return fluid_; }
    /// Checkpoint of the fluid, spheres, capsules, contact springs and bonds.
    void save(class CheckpointWriter& w) const;
    void load(class CheckpointReader& r);
    const LBFluid<L>& fluid() const { return fluid_; }
    const SphereParams& params() const { return p_; }
    /// Gravity on the particles during a run (warm-up ramps, declogging pulses).
    void setGravity(const std::array<Real, 3>& g) { p_.gravity = g; }

    /// Fluid-particle coupling: 0 two-way (default), 1 one-way (the fluid
    /// carries the particles, they do not force it: capsule vertices move
    /// with the fluid, spheres and ellipsoids at the rigid-body fit of the
    /// fluid velocity at their markers), 2 none (dry: each capsule vertex
    /// moves at F / (drag A_v), a rigid body at U = F / (drag A),
    /// Omega = J^-1 T / drag, J = sum A (|r|^2 1 - r r) over its surface).
    void setCoupling(int mode, Real drag = 1.0);
    int coupling() const { return coupling_; }
    /// Without a fluid (fluid(type="none")): the fluid is not stepped, the
    /// particles move dry (as coupling 2) and feel their full weight.
    void setFluidEnabled(bool on) { fluid_on_ = on; }
    bool fluidEnabled() const { return fluid_on_; }

    /// Interpolated fluid velocity at a point (immersed-boundary kernel).
    std::array<Real, 3> interpolateVelocity(const std::array<Real, 3>& x) const;

private:
    struct Stencil {
        Index node[64];
        Real w[64];
        int count = 0;
    };
    void stencil(const std::array<Real, 3>& x, Stencil& s) const;
    void forcing();
    void moveSpheres();
    void spreadCapsuleForces();
    void implicitMembraneForces(std::vector<std::vector<V3>>& F);   // SphereParams::membrane_iterations
    bool semiImplicit() const { return p_.membrane_iterations > 0 && !capsules_.empty(); }
    void moveCapsules();
    // Markers of capsule i: the membrane's vertices, or the surface inside it.
    bool inset(size_t i) const { return coupling_ == 0 && i < ib_d_.size() && !ib_d_[i].empty(); }
    const std::vector<V3>& markers(size_t i) const { return inset(i) ? ib_y_[i] : capsules_[i].positions(); }
    void advanceCapsule(size_t i, std::vector<V3>&& u);   // markers by u, then the membrane
    void syncMarkers();                                   // after positions() were changed from outside
    std::vector<std::vector<Real>> ib_d_;                 // per capsule and vertex: inset (empty: none)
    std::vector<std::vector<V3>> ib_y_, ib_x_;            // markers, and the membrane they belong to
    void innerMomentum(const RigidSphere& sp, std::array<Real, 3>& I, std::array<Real, 3>& J) const;
    void innerBox(const RigidSphere& sp, Index lo[3], Index hi[3]) const;   // nodes innerMomentum() reads

    // A fluid on a Kokkos device (GPU): each step the nodes the markers touch
    // are gathered into host copies (drho_, du_), the classic code runs on
    // them, and only the forcing at those nodes goes back (deviceBegin(),
    // applyTmp()). The same arithmetic in the same order as the classic path.
    const std::vector<Real>& velF(int a) const { return dmode_ ? du_[a] : fluid_.velocity(a); }
    const std::vector<Real>& rhoF() const { return dmode_ ? drho_ : fluid_.density(); }
    void deviceBegin();
    void deviceStep();                      // coupling on the device: stencils, interpolation, spreading there
    void gatherBoxes(bool onlyNew);         // inner-fluid boxes of the spheres into the host copies
    bool dib_ = false;                      // marker sets live on the device this step
    std::vector<Real> dX_, dval_, dscale_, dout_;
    void clearTmp();
    void applyTmp();   // tmp_ into the force field, the velocity corrected by tmp_ / (2 rho)
    bool dmode_ = false;
    bool tmp_zero_ = true;                  // tmp_ is zero everywhere
    std::vector<Index> dnodes_;             // nodes the markers touch this step
    std::vector<std::uint32_t> dmark_;      // per node: last stamp it was listed
    std::uint32_t dstamp_ = 0;
    std::vector<Real> drho_, du_[3], dbuf_;

    LBFluid<L>& fluid_;
    SphereParams p_;
    std::vector<RigidSphere> spheres_;
    std::vector<std::vector<std::array<Real, 3>>> unit_;   // marker directions per sphere
    std::vector<Real> marker_dv_;                          // marker volume per sphere
    std::vector<Real> marker_r_;                           // marker radius per sphere
    std::vector<std::vector<V3>> body_;      // ellipsoids: marker positions in the body frame (empty: sphere)
    std::vector<std::vector<Real>> body_dv_; // ellipsoids: marker volume each
    V3 markerArm(size_t s, size_t k) const;  // marker k of body s relative to its centre (lab)
    Real markerVolume(size_t s, size_t k) const {
        return body_[s].empty() ? marker_dv_[s] : body_dv_[s][k];
    }
    // surface of body s facing lab direction dir: support distance, contact point, curvature radius
    Real surfaceToward(const RigidSphere& s, const V3& dir, V3& arm, Real& Rc) const;
    // gap between a rigid body and the walls, the direction away from the wall,
    // the wall velocity, the body's contact point and its curvature radius there
    Real wallGap(const RigidSphere& s, V3& n, V3& vw, V3& arm, Real& Rc);
    std::vector<Real> tmp_[3];
    std::vector<Membrane3D> capsules_;
    std::vector<std::vector<V3>> cap_vel_;   // vertex velocities over the last step
    ContactParams3D contact_;
    LubricationParams3D lub_;
    std::unique_ptr<Adhesion3D> adh_;
    void sphereLubrication();
    void capsuleLubrication(std::vector<std::vector<V3>>& F);
    void sphereCapsuleForces(std::vector<std::vector<V3>>& F, bool contact);
    void sphereContacts();
    void oneWaySpheres();
    void dryStep();
    void advanceSpheres();   // positions and orientations by one step
    std::array<std::array<Real, 3>, 3> surfaceInertia(size_t s, bool markers) const;
    Real fluidDensityForBuoyancy() const { return fluid_on_ ? fluid_.params().rho0 : 0.0; }
    int coupling_ = 0;
    Real dry_drag_ = 1.0;
    bool fluid_on_ = true;
    std::vector<ContactHistory3D> shist_;   // per sphere: springs against other spheres (j) and walls (-1)
    V3 nearestImage(const V3& from, const V3& x) const;
    WallDistance& walls();
    std::unique_ptr<WallDistance> walls_;
    std::vector<V3> contact_force_;
    std::map<std::pair<int, int>, ContactHistory3D> chist_;   // (capsule, partner or -1 = walls)
    int visc_every_ = 1;
    std::int64_t steps_ = 0;
    void capsuleForces(std::vector<std::vector<V3>>& F);
    void updateViscosityField();
    bool needViscosity() const;
    bool periodic_[3];
};

extern template class SphereSuspension<D2Q9Lattice>;
extern template class SphereSuspension<D3Q19Lattice>;
extern template class SphereSuspension<D3Q27Lattice>;

}  // namespace softflow::nd
