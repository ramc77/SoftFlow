#pragma once
// SoftFlow 3.0 stage 3: triangulated membranes for 3D capsules.
//
// Mesh: icosphere by subdivision (level 3: 642 vertices, 1280 faces;
// level 4: 2562, 5120), ellipsoids by scaling it, or any closed mesh read
// from an OBJ file. Faces are oriented with outward normals.
//
// In-plane elasticity: linear finite elements on flat triangles (Charrier,
// Shrivastava and Wu 1989; Krueger, Varnik and Raabe 2011). For each face,
// with edge vectors e_a (current) and E_a (reference), the metric
// g_ab = e_a . e_b and G_ab = E_a . E_b give the strain invariants
//     I1 = tr(G^-1 g) - 2 = lambda1^2 + lambda2^2 - 2
//     I2 = det g / det G - 1 = lambda1^2 lambda2^2 - 1
// and the energy A0 W(I1, I2), with
//     neo-Hookean  W = Gs/2 (I1 + 1/(I2 + 1) - 1)
//     Skalak       W = Gs/4 (I1^2 + 2 I1 - 2 I2 + C I2^2)
// Forces are the exact gradient: dE/de_a = 2 sum_b S_ab e_b with
// S = A0 (W_1 G^-1 + W_2 (I2 + 1) g^-1).
//
// Bending: E = k_b sum_edges (1 - cos(theta - theta0)) over the dihedral
// angles theta, with theta0 from the reference shape (a sphere's own
// curvature is stress-free). For a fine mesh k_b = 2 kappa / sqrt(3) gives
// the Helfrich modulus kappa (Gompper and Kroll 1996).
//
// Constraints: k_A (A - A0)^2 / (2 A0) on the total area and
// k_V (V - V0)^2 / (2 V0) on the volume.
//
// Measures: volume, area, centroid and the second moment of the enclosed
// volume (exact, from tetrahedra), whose principal values give the semi-axes
// of the equivalent ellipsoid and so the Taylor parameter D = (L - B)/(L + B).
#include "../core/types.h"

#include <array>
#include <string>
#include <vector>

namespace softflow::nd {

using V3 = std::array<Real, 3>;

struct TriMesh {
    std::vector<V3> x;                          // vertex positions
    std::vector<std::array<int, 3>> f;          // faces, outward-oriented

    static TriMesh icosphere(int level, Real radius, const V3& center = {0.0, 0.0, 0.0});
    /// Icosphere scaled to semi-axes (a, b, c) along x, y, z.
    static TriMesh ellipsoid(int level, const V3& semi_axes, const V3& center = {0.0, 0.0, 0.0});
    /// Closed triangle mesh from an OBJ file (v and f lines; polygons are fanned).
    static TriMesh readObj(const std::string& path);
    /// Biconcave red cell at rest (Evans & Skalak 1980 fit, as in Li et al.
    /// 2005): x, y = R (u, v), z = +-R sqrt(1 - rho^2)(c0 + c1 rho^2 + c2 rho^4),
    /// with (u, v, w) the unit icosphere and rho^2 = u^2 + v^2; R is the cell's
    /// radius (3.91 um for a human red cell), its axis along z. The rim, where
    /// the map packs vertices, is then smoothed tangentially so the triangles
    /// keep a good shape.
    static TriMesh redCell(int level, Real radius, const V3& center = {0.0, 0.0, 0.0},
                           Real c0 = 0.1035805, Real c1 = 1.001279, Real c2 = -0.561381);
    /// Smallest interior angle over all triangles (degrees): a mesh-quality check.
    Real minAngle() const;
    /// Flip faces so that the enclosed volume is positive (outward normals).
    void orientOutward();
    Real volume() const;
    Real area() const;
};

// NEO_HOOKEAN: W = (Gs/2)(I1 + 1/(I2+1) - 1); SKALAK: W = (Gs/4)(I1^2 + 2 I1 - 2 I2 + C I2^2);
// YEOH (Mills et al. 2004): W = (Gs/2) J + C Gs J^3 with J = I1 + 1/(I2+1) - 1, the
// neo-Hookean term plus a cubic stiffening (Mills: C = 1/30).
// SPRING_NETWORK: the WLC-POW spring network of Fedosov, Caswell & Karniadakis
// (Biophys. J. 98, 2215, 2010) on the mesh edges: each edge a worm-like chain
// (persistence p, contour l_max = l0 / x0) plus a power repulsion k_p / l^m,
// stress-free at its rest length l0; kBT/p is set per edge so that the
// network's linear shear modulus is Gs (Fedosov eq. 13); area and volume by
// kA, kV, bending by kb, as for the other laws.
// HOOKEAN: linear springs on the mesh edges, U = (k/2)(l - l0)^2 with
// k = 4 Gs / sqrt(3), so the network's small-strain shear modulus is Gs and
// its area modulus 2 Gs (Seung & Nelson 1988; Fedosov et al. 2010); the 2D
// default law, here as a surface network.
enum class MembraneLaw3D : int { NEO_HOOKEAN = 0, SKALAK = 1, YEOH = 2, SPRING_NETWORK = 3, HOOKEAN = 4 };

struct MembraneParams3D {
    MembraneLaw3D law = MembraneLaw3D::NEO_HOOKEAN;
    Real Gs = 0.01;          // surface shear modulus
    Real C = 1.0;            // Skalak area-dilation parameter; Yeoh: C3 / Gs
    Real kb = 0.0;           // dihedral bending constant (kappa = sqrt(3)/2 kb)
    Real kA = 0.0;           // global area penalty
    Real kV = 0.0;           // global volume penalty
    Real x0 = 1.0 / 2.2;     // spring network: l0 / l_max (Fedosov 2010: 2.2)
    int pow_m = 2;           // spring network: exponent of the power repulsion
    // Membrane (surface) viscosity, Kelvin-Voigt: a dashpot on every edge,
    // F = gamma dl/dt along it with gamma = 4 eta_m / sqrt(3), so the
    // membrane's shear viscosity is eta_m (Fedosov et al. 2010, the central
    // part of their dissipative force); dl/dt from the length change over
    // the last step. 0: none.
    Real eta_m = 0.0;
    // Used by the suspension, not by the membrane itself (stage 4):
    Real viscosity_ratio = 1.0;   // inner / outer fluid viscosity
    Real density = 1.0;           // capsule density (fluid rho0 = 1): buoyancy (rho_c - rho0) V g
};

class Membrane3D {
public:
    /// The reference (stress-free) shape is the mesh as given.
    Membrane3D(const TriMesh& reference, const MembraneParams3D& p);

    const std::vector<V3>& positions() const { return x_; }
    /// Checkpoint: the evolving state (vertex positions, viscous edge lengths).
    void save(class CheckpointWriter& w) const;
    void load(class CheckpointReader& r);
    std::vector<V3>& positions() { return x_; }
    const std::vector<std::array<int, 3>>& faces() const { return f_; }
    const MembraneParams3D& params() const { return p_; }
    int numVertices() const { return static_cast<int>(x_.size()); }

    /// Membrane force on every vertex, F = -dE/dx; returns the energy.
    Real forces(std::vector<V3>& F) const;
    /// Total energy (for tests).
    Real energy() const;
    /// Membrane viscosity forces from each edge's length change since the
    /// last call (the first call only records the lengths), added to F.
    void addViscousForces(std::vector<V3>& F);

    Real volume() const;
    Real area() const;
    V3 centroid() const;            // volume centroid
    /// Second moment of the enclosed volume about its centroid, row-major 3x3.
    std::array<Real, 9> secondMoment() const;
    /// Taylor parameter in the (i, j) plane, from the equivalent ellipsoid:
    /// D = (L - B)/(L + B); also returns the orientation angle of L to axis i.
    Real taylorD(int i = 0, int j = 1, Real* angle = nullptr) const;

    Real referenceVolume() const { return V0_; }
    Real referenceArea() const { return A0tot_; }

private:
    void build(const TriMesh& ref);

    MembraneParams3D p_;
    std::vector<V3> x_;
    std::vector<std::array<int, 3>> f_;
    std::vector<std::array<Real, 3>> Ginv_;   // per face: G^-1 as (00, 01, 11)
    std::vector<Real> A0_;                    // per face reference area
    struct Edge { int a, b, c, d; Real theta0; Real l0, kTp, kp; };   // shared edge a-b, opposite c (face a,b,c) and d (face b,a,d)
    std::vector<Edge> edges_;
    Real A0tot_ = 0.0, V0_ = 0.0;
    std::vector<Real> l_prev_;                // edge lengths at the last viscous step
};

/// Signed dihedral angle across edge a-b between faces (a, b, c) and (b, a, d),
/// zero when flat, positive when the surface bends away from the normals (a
/// convex body has positive angles); with its gradient if g is not null.
Real dihedral(const V3& a, const V3& b, const V3& c, const V3& d, std::array<V3, 4>* g = nullptr);

/// One WLC-POW spring: energy at length l and dU/dl (Fedosov et al. 2010).
Real wlcPowEnergy(Real l, Real lmax, Real kTp, Real kp, int m, Real* dUdl = nullptr);
/// kBT/p and k_p for a spring of rest length l0 that is stress-free there and
/// gives a network of equilateral triangles the linear shear modulus mu0.
void wlcPowCalibrate(Real l0, Real x0, int m, Real mu0, Real& kTp, Real& kp);

/// Static equilibrium of a membrane under fixed external vertex forces:
/// minimises E_membrane - sum F_ext . x with FIRE (Bitzek et al. 2006) until the
/// largest residual force is below ftol. Returns the number of iterations, or
/// -1 if maxit was reached. For stretching tests (optical tweezers) with no fluid.
/// Vertices in one of the rigid groups move together (a bead glued to the
/// membrane): each gets the group's mean force.
int relaxStatic(Membrane3D& m, const std::vector<V3>& Fext, Real ftol, int maxit = 200000,
                const std::vector<std::vector<int>>& rigid = {});

}  // namespace softflow::nd
