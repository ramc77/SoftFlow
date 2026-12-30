#pragma once
// SoftFlow 3.0 stage 4: adhesion bonds between membranes, walls and
// obstacles, the 3D counterpart of the 2D v1.2 receptor model.
//
// Receptors sit on the rest membrane at a set surface density (one per
// receptor_spacing^2 of area, placed at random inside each triangle with a
// fixed seed) and move with the material (barycentric weights of their
// triangle), so the density does not change when the mesh is refined.
// Ligands sit on the wall faces of the box on a square grid of spacing
// wall_ligand_spacing and move with their wall, and on obstacle surfaces at
// points the caller gives (addLigands). A receptor carries at most
// max_bonds_per_receptor bonds and a ligand max_bonds_per_ligand, never two
// to the same partner.
//
// Each step (dt = 1):
//   * a bond breaks with probability 1 - exp(-k_off(F) dt), Bell (1978):
//     k_off(F) = k_off exp(F / F_crit), or the two-pathway catch-slip law
//     k_off(F) = k_c exp(-F / F_c) + k_s exp(F / F_s) (Pereverzev et al. 2005);
//   * a receptor with room for a bond looks for the nearest free partner of
//     each kind (a receptor of another capsule whose types may bond, a wall
//     ligand if its type may bind walls, an obstacle ligand) within d_bond.
//     With K the sum of their k_on it binds with probability 1 - exp(-K dt),
//     to one of them with probability k_on / K (competing first-order
//     channels, as in 2D) (Hammer & Apte 1992);
//   * a bond is a spring of stiffness k_bond and rest length its length at
//     formation, tension-only by default (a compressed bond carries nothing
//     and breaks at the unloaded rate). Its force goes to the three vertices
//     of the receptor's triangle with the barycentric weights, and the
//     reaction to the partner, so momentum is conserved (walls and obstacles
//     take theirs).

#include "grid.h"
#include "membrane3d.h"

#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace softflow::nd {

struct AdhesionParams3D {
    bool enabled = false;
    Real k_on = 0.001, k_off = 0.01, k_bond = 0.05, d_bond = 2.0, F_crit = 0.01;
    Real receptor_spacing = 1.0;
    bool tension_only = true;
    bool use_catch_slip = false;
    Real k_off_catch = 0.05, F_catch = 0.02, k_off_slip = 0.001, F_slip = 0.01;
    bool cell_cell = true;            // bonds between membranes
    bool wall_adhesion = false;       // bonds to ligands on the wall faces
    Real wall_k_on = 0.001, wall_k_off = 0.01, wall_k_bond = 0.05;
    Real wall_ligand_spacing = 2.0;
    Real wall_k_off_catch = -1.0, wall_k_off_slip = -1.0;   // < 0: the cell-cell values
    bool obstacle_adhesion = false;   // bonds to ligands given by addLigands
    Real obstacle_k_on = -1.0, obstacle_k_off = -1.0, obstacle_k_bond = -1.0;   // < 0: the wall values
    int max_bonds_per_receptor = 1, max_bonds_per_ligand = 1;
    // Type rules: pair_allowed[ti][tj] for cell-cell bonds (empty: all pairs);
    // wall_types: capsule types that may bind wall ligands (empty: all).
    std::vector<std::vector<int>> pair_allowed;
    std::vector<int> wall_types;
    std::uint64_t seed = 12345;
};

class Adhesion3D {
public:
    enum Kind : int { CELL = 0, WALL = 1, OBSTACLE = 2 };
    /// Checkpoint: bonds and the random-number state (receptors and ligands
    /// come from the setup).
    void save(class CheckpointWriter& w) const;
    void load(class CheckpointReader& r);
    struct Receptor { int capsule, tri; Real w[3]; };
    struct Ligand { V3 x; int kind; int face; int nb = 0; };   // face: wall face, -1 for an obstacle
    struct Bond {
        int receptor;                 // index into receptors()
        int partner_receptor = -1;    // other membrane's receptor, or -1
        int ligand = -1;              // wall or obstacle ligand, or -1
        int pad_ = 0;                 // checkpoints write the struct whole: no stray bytes
        Real rest_length = 0.0;
        Real force = 0.0;             // tension at the last step
    };

    explicit Adhesion3D(const AdhesionParams3D& p);
    const AdhesionParams3D& params() const { return p_; }

    /// Place receptors on a membrane (its current shape taken as the rest shape).
    void addMembrane(int capsule, const Membrane3D& m, int type = 0);
    /// Ligands on the wall faces: n lattice size, wall[2a], wall[2a+1] the faces
    /// of axis a, wall_velocity their velocities.
    void setWalls(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                  const std::array<V3, 6>& wall_velocity);
    /// Fixed ligands (obstacle surfaces), lattice coordinates.
    void addLigands(const std::vector<V3>& x);
    /// Break, form and apply bonds: forces added to F[capsule][vertex].
    void step(const std::vector<Membrane3D>& caps, std::vector<std::vector<V3>>& F,
              const std::array<Index, 3>& n, const std::array<bool, 3>& periodic, Real dt = 1.0);

    const std::vector<Receptor>& receptors() const { return rec_; }
    const std::vector<Bond>& bonds() const { return bonds_; }
    const std::vector<Ligand>& ligands() const { return lig_; }
    int bondKind(const Bond& b) const { return b.ligand < 0 ? CELL : lig_[static_cast<size_t>(b.ligand)].kind; }
    int numBonds(int capsule) const;
    /// Position of receptor r on the current membranes.
    V3 receptorPosition(const std::vector<Membrane3D>& caps, int r) const;
    /// Unbinding rate at tension F for a bond of the given kind.
    Real koff(Real F, int kind) const;
    Real kon(int kind) const;
    Real kbond(int kind) const;

private:
    bool pairAllowed(int ca, int cb) const;
    bool wallAllowed(int c) const;
    AdhesionParams3D p_;
    std::mt19937_64 rng_;
    std::vector<int> cap_type_;
    std::vector<Receptor> rec_;
    std::vector<std::vector<int>> rec_bonds_;   // bond ids per receptor
    std::vector<Ligand> lig_;
    std::array<V3, 6> wv_{};
    std::vector<Bond> bonds_;
};

}  // namespace softflow::nd
