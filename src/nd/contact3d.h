#pragma once
// SoftFlow 3.0 stage 4: contact between triangulated membranes and walls.
//
// A short-range repulsive pressure keeps membranes apart:
//
//     p(d) = epsilon [ (sigma / d)^power - (sigma / r_cut)^power ]   for d < r_cut
//
// on the distance d from a vertex to the nearest point of another membrane's
// triangle (or to a wall). It acts on the vertex's share of the surface area,
// A_v = (1/3) of its triangles' areas, so the force on a patch of membrane does
// not depend on how finely it is meshed (the 2D code's node-node law does).
// The reaction goes to the triangle's three vertices with the barycentric
// weights of the nearest point, so momentum is conserved exactly. Each pair is
// evaluated both ways (vertices of A on triangles of B and the reverse) and
// averaged. d is capped below at sigma / 4 as in 2D.
//
// Walls: the faces of the box that are walls (bounce-back half a node outside
// the first and last layers) and solid nodes of the lattice, through a signed
// distance field computed once from the solid mask (exact Euclidean distance
// transform, Felzenszwalb & Huttenlocher 2012), its surface half a node from
// the solid node centres.

#include "grid.h"
#include "membrane3d.h"
#include "rigid_shape.h"

#include <array>
#include <functional>
#include <unordered_map>
#include <vector>

namespace softflow::nd {

struct ContactParams3D {
    bool enabled = false;
    Real epsilon = 1e-3;     // pressure scale (force per area), lattice units
    Real sigma = 1.0;
    Real r_cut = 1.5;        // range, lattice units
    int power = 4;
    bool pairs = true;       // between membranes
    bool walls = true;       // from wall faces and solid nodes
    // Dissipative contact (DEM-style, as the 2D "dem" style), per unit area of
    // membrane like the repulsion: a normal dashpot -damping_normal v_n inside
    // r_cut (the total normal pressure is kept >= 0, so no attraction), and
    // Coulomb friction against the tangential slip. Velocities are the
    // vertices' velocities over the last step; walls move with their wall
    // velocity.
    //   friction_model 0 (KINETIC): sliding friction of magnitude
    //     min(friction_coeff p_n, slip_regularization |v_t|) (smooth at small slip);
    //   friction_model 1 (CUNDALL_STRACK, as the 2D default): each contact
    //     (a vertex against one membrane or the walls) carries a tangential
    //     spring xi, integrated from v_t and rotated into the current tangent
    //     plane; F_t / A = -k_t xi - tangential_damping v_t while
    //     |F_t| <= mu_s p_n A (sticks: static friction), else |F_t| = mu p_n A
    //     with xi reset to the slip surface (Cundall & Strack 1979; Luding,
    //     Granular Matter 10, 235, 2008). k_t defaults to (2/7) k_n with
    //     k_n = power epsilon / sigma (the slope of the repulsion at sigma),
    //     mu_s to friction_coeff, as in 2D.
    Real damping_normal = 0.0;
    Real friction_coeff = 0.0;
    int friction_model = 0;
    Real static_friction_coeff = -1.0;    // < 0: = friction_coeff
    Real tangential_stiffness = -1.0;     // < 0: (2/7) power epsilon / sigma
    Real tangential_damping = 0.0;        // Cundall-Strack tangential dashpot
    Real slip_regularization = 1.0;       // kinetic model only
};

/// One contact's tangential spring (Cundall-Strack).
struct ContactSpring {
    V3 xi{0, 0, 0};
    unsigned stamp = 0;
    unsigned pad_ = 0;   // checkpoints write the struct whole: no stray bytes
};
/// Springs of one membrane's vertices against one partner (a membrane or the
/// walls), keyed by vertex. Contacts not touched in a step are dropped by expire().
struct ContactHistory3D {
    std::unordered_map<int, ContactSpring> s;
    unsigned stamp = 0;
    void expire() {
        for (auto it = s.begin(); it != s.end();) {
            if (it->second.stamp != stamp) it = s.erase(it); else ++it;
        }
        ++stamp;
    }
};

/// Normal and tangential contact force on a vertex of area A at gap d with
/// relative velocity v (vertex minus surface) and unit normal n from the
/// surface to the vertex.
V3 contactForce(Real d, Real A, const V3& n, const V3& v, const ContactParams3D& p,
                ContactSpring* spring = nullptr, unsigned stamp = 0);
/// Integral of the contact pressure from gap h to r_cut.
Real contactPressureIntegral(Real h, const ContactParams3D& p);
/// Contact of a rigid sphere (radius R1) with another sphere (radius R2) or,
/// with R2 = 0, a flat wall, at gap h: the membrane pressure law integrated
/// over the sphere surfaces (for two spheres both ways, averaged, as between
/// membranes; for a wall 2 pi R1 int_h^rc p(d) dd, exact for a plane), the
/// dashpot and friction acting on the area 2 pi R_eff (rc - h) within range.
/// n points from the other surface to this body, v is this body's velocity
/// relative to the other at the contact point.
Real rigidSphereNormalForce(Real R1, Real R2, Real h, const ContactParams3D& p);
V3 rigidContactForce(Real h, Real R1, Real R2, const V3& n, const V3& v, const ContactParams3D& p,
                     ContactSpring* spring = nullptr, unsigned stamp = 0);

// Lubrication: the squeeze-film force the lattice cannot resolve at gaps below
// h_c, after Nguyen & Ladd (PRE 66, 046708, 2002):
//     xi(h) = 6 pi mu a_eff^2 (h_c - h)^2 / (h h_c^2),   F = -xi V_n,  h = max(gap, h_min)
// with a_eff = a1 a2 / (a1 + a2) for two bodies and a for a body and a wall
// (Cox & Brenner 1967: F = 6 pi mu a^2 V / h for a sphere at gap h from a
// plane). It is the leading 1/h - 1/h_c minus its slope at h_c, so it joins
// the resolved force smoothly: the lattice keeps resolving part of the film
// below h_c. With the 4-point kernel the shortfall depends on the gap in
// lattice units only (the same at radius 4 and 6), and h_c = 1 brings a
// sphere approaching a wall within 5% of Brenner's exact drag (1961) at gaps
// 0.08 to 3. Rigid spheres use their radius and get it implicitly (stable at any
// gap); capsules use the radius of the sphere of their area, the force acts
// around the closest approach (vertices within h_c, weighted by area / h^2)
// and is capped at xi_max because it is explicit.
struct LubricationParams3D {
    bool enabled = false;
    Real h_c = 1.0;          // gap below which the lattice under-resolves the film (fit, lattice units)
    Real h_min = 0.1;        // regularisation
    Real xi_max = 20.0;      // capsules: cap on F / V (explicit)
    bool walls = true;
};

/// The unresolved squeeze-film coefficient F/V at gap h (0 for h >= h_c).
Real lubricationCoefficient(Real a_eff, Real h, Real mu, const LubricationParams3D& p);

/// Exact resistance of a sphere moving normally towards a plane (Brenner 1961):
/// F / (6 pi mu a V) as a function of gap / radius.
Real brennerFactor(Real h_over_a, int terms = 200);

/// Repulsive pressure at distance d (zero beyond r_cut).
Real contactPressure(Real d, const ContactParams3D& p);

/// Nearest point of triangle (a, b, c) to p and its barycentric weights.
V3 closestPointOnTriangle(const V3& p, const V3& a, const V3& b, const V3& c, Real w[3]);

/// Area share of each vertex, (1/3) of the areas of its triangles.
std::vector<Real> vertexAreas(const std::vector<V3>& x, const std::vector<std::array<int, 3>>& f);

/// Contact forces between membranes A and B (B shifted by `shift`, a periodic
/// image), added to FA and FB. Returns the force on A.
V3 membraneContact(const Membrane3D& A, const Membrane3D& B, const V3& shift, const ContactParams3D& p,
                   std::vector<V3>& FA, std::vector<V3>& FB, const std::vector<V3>* vA = nullptr,
                   const std::vector<V3>* vB = nullptr, ContactHistory3D* hA = nullptr,
                   ContactHistory3D* hB = nullptr);

/// Distance to the nearest wall: box faces that are walls and solid nodes.
/// On a periodic axis the distance to solid nodes wraps across the box (a
/// post near one face is seen from the other side), and query points may
/// lie outside the box (unwrapped capsule vertices): they are wrapped first.
class WallDistance {
public:
    /// n: lattice size; wall[2a], wall[2a+1]: faces - and + of axis a are walls;
    /// solid(x, y, z) tells solid nodes.
    WallDistance(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                 const std::function<bool(Index, Index, Index)>& solid,
                 const std::array<V3, 6>& wall_velocity = {},
                 const std::array<bool, 3>& periodic = {});
    /// Distance from x to the nearest wall and the unit direction away from it;
    /// with the wall's velocity there if vel is not null (solid nodes: at rest).
    Real distance(const V3& x, V3& away, V3* vel = nullptr) const;
    bool hasSolid() const { return !d_.empty(); }

private:
    std::array<Index, 3> n_;
    std::array<bool, 6> wall_;
    std::array<V3, 6> wv_;
    std::array<bool, 3> per_;   // periodic axes: the solid distance wraps across them
    std::vector<Real> d_;   // distance to the nearest solid surface at nodes (empty: no solid nodes)
    Real nodeDistance(Index x, Index y, Index z) const;
};

/// Lubrication between membranes A and B (B shifted by `shift`) and between a
/// membrane and the walls, added to the force lists. vA, vB, v: vertex
/// velocities. Returns the force on A (on the membrane).
V3 membraneLubrication(const Membrane3D& A, const Membrane3D& B, const V3& shift, Real a_eff, Real mu,
                       const LubricationParams3D& p, std::vector<V3>& FA, std::vector<V3>& FB,
                       const std::vector<V3>& vA, const std::vector<V3>& vB);
class WallDistance;
V3 wallLubrication(const Membrane3D& m, const WallDistance& w, Real a, Real mu, const LubricationParams3D& p,
                   std::vector<V3>& F, const std::vector<V3>& v);

/// A rigid sphere (centre c, radius R, velocity U, spin omega) against a
/// membrane: squeeze film and contact, added to F (forces on the vertices).
/// Each returns the force on the membrane; the sphere takes minus that and
/// the torque given back.
V3 sphereMembraneLubrication(const Membrane3D& m, const V3& c, Real R, const V3& U, const V3& omega, Real a_eff,
                             Real mu, const LubricationParams3D& p, std::vector<V3>& F, const std::vector<V3>& v,
                             V3& torque_on_sphere);
V3 sphereMembraneContact(const Membrane3D& m, const V3& c, Real R, const V3& U, const V3& omega,
                         const ContactParams3D& p, std::vector<V3>& F, const std::vector<V3>* v,
                         ContactHistory3D* h, V3& torque_on_sphere);
/// The same against a rigid ellipsoid e (its distance estimate and normal,
/// see rigid_shape.h); the torque arm is the surface point toward each vertex.
V3 ellipsoidMembraneLubrication(const Membrane3D& m, const Ellipsoid& e, const V3& U, const V3& omega, Real a_eff,
                                Real mu, const LubricationParams3D& p, std::vector<V3>& F, const std::vector<V3>& v,
                                V3& torque_on_body);
V3 ellipsoidMembraneContact(const Membrane3D& m, const Ellipsoid& e, const V3& U, const V3& omega,
                            const ContactParams3D& p, std::vector<V3>& F, const std::vector<V3>* v,
                            ContactHistory3D* h, V3& torque_on_body);

/// Wall contact forces on a membrane, added to F. Returns the total.
V3 wallContact(const Membrane3D& m, const WallDistance& w, const ContactParams3D& p, std::vector<V3>& F,
               const std::vector<V3>* v = nullptr, ContactHistory3D* h = nullptr);

}  // namespace softflow::nd
