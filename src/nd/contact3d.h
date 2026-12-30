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

#include <array>
#include <functional>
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
};

/// Repulsive pressure at distance d (zero beyond r_cut).
Real contactPressure(Real d, const ContactParams3D& p);

/// Nearest point of triangle (a, b, c) to p and its barycentric weights.
V3 closestPointOnTriangle(const V3& p, const V3& a, const V3& b, const V3& c, Real w[3]);

/// Area share of each vertex, (1/3) of the areas of its triangles.
std::vector<Real> vertexAreas(const std::vector<V3>& x, const std::vector<std::array<int, 3>>& f);

/// Contact forces between membranes A and B (B shifted by `shift`, a periodic
/// image), added to FA and FB. Returns the force on A.
V3 membraneContact(const Membrane3D& A, const Membrane3D& B, const V3& shift, const ContactParams3D& p,
                   std::vector<V3>& FA, std::vector<V3>& FB);

/// Distance to the nearest wall: box faces that are walls and solid nodes.
class WallDistance {
public:
    /// n: lattice size; wall[2a], wall[2a+1]: faces - and + of axis a are walls;
    /// solid(x, y, z) tells solid nodes.
    WallDistance(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                 const std::function<bool(Index, Index, Index)>& solid);
    /// Distance from x to the nearest wall and the unit direction away from it.
    Real distance(const V3& x, V3& away) const;
    bool hasSolid() const { return !d_.empty(); }

private:
    std::array<Index, 3> n_;
    std::array<bool, 6> wall_;
    std::vector<Real> d_;   // distance to the nearest solid surface at nodes (empty: no solid nodes)
    Real nodeDistance(Index x, Index y, Index z) const;
};

/// Wall contact forces on a membrane, added to F. Returns the total.
V3 wallContact(const Membrane3D& m, const WallDistance& w, const ContactParams3D& p, std::vector<V3>& F);

}  // namespace softflow::nd
