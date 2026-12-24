#pragma once
#include "../core/types.h"
#include "../core/parameters.h"
#include "../core/rng_registry.h"
#include "../geometry/obstacle.h"
#include <cstdint>
#include <memory>
#include <random>
#include <unordered_set>
#include <vector>

namespace softflow {

class CapsuleSystem;

// ─────────────────────────────────────────────────────────────────────
// Adhesion (v1.2): receptor/ligand surface densities, typed anchors.
//
// v1.1 formed bonds between membrane NODES, so the number of candidate
// pairs (and the bond density) grew as the membrane was refined. v1.2
// places receptors at a fixed arc-length spacing on the rest contour of
// each capsule, independent of the node count, and ligand sites at fixed
// spacing on the walls and obstacles. A receptor is a material point: it
// sits on edge e at fraction t between nodes e and e+1, and its bond force
// is shared (1-t, t) between those two nodes, which is the exact adjoint
// of the linear interpolation used for its position (virtual work).
// ─────────────────────────────────────────────────────────────────────

/// What a bond end is attached to.
enum class AnchorKind : int {
    Capsule  = 0,   ///< receptor `site` of capsule `index`
    Wall     = 1,   ///< ligand `site` on wall `index` (0 = bottom, 1 = top)
    Obstacle = 2    ///< ligand `site` on obstacle `index`
};

struct Anchor {
    AnchorKind kind = AnchorKind::Capsule;
    int index = 0;
    int site = 0;
    bool operator==(const Anchor& o) const {
        return kind == o.kind && index == o.index && site == o.site;
    }
};

/// A single adhesion bond. End `a` is always a capsule receptor.
struct Bond {
    Anchor a;
    Anchor b;
    Real rest_length = 0.0;    ///< length at formation (zero force at formation)
    Real current_force = 0.0;  ///< current tension (>= 0 when tension_only)

    // Legacy (v1.1) view, refreshed every update and kept for scripts that
    // read the old fields: capsule_j = -1 bottom wall, -2 top wall,
    // -(3 + k) obstacle k; node_i/node_j = membrane node nearest to the
    // receptor (or the ligand site index for walls/obstacles).
    int capsule_i = 0;
    int node_i = 0;
    int capsule_j = 0;
    int node_j = 0;
};

/// Receptor layout of one capsule (fixed in the material frame).
struct ReceptorLayout {
    int num_nodes = 0;          ///< node count the layout was built for
    std::vector<int> edge;      ///< edge e (between node e and e+1)
    std::vector<Real> t;        ///< fraction along edge e
};

class AdhesionModel {
public:
    /// The seed is required (v1.1 defaulted to 42, so every run used the
    /// same random stream). Simulation passes rng_registry.seedFor("adhesion").
    AdhesionModel(const AdhesionParams& params, uint64_t seed);

    /// Obstacles that may carry ligand sites (call before the first update).
    void setObstacles(const std::vector<std::shared_ptr<Obstacle>>& obstacles);

    /// Update bonds: break, form, compute forces, detect clusters.
    /// y_bottom / y_top are the wall positions seen by the fluid
    /// (half-way bounce-back), periodic_nx > 0 enables the minimum image,
    /// nx is the domain length (for wall ligand sites).
    void update(CapsuleSystem& capsules, Real dt, Real y_bottom, Real y_top,
                int periodic_nx, int nx);

    /// v1.1 signature (walls at y = 0.5 and ny - 1.5). Kept for old drivers.
    void update(CapsuleSystem& capsules, Real dt, int ny, int periodic_nx) {
        update(capsules, dt, 0.5, static_cast<Real>(ny) - 1.5, periodic_nx, periodic_nx);
    }

    const std::vector<Bond>& getBonds() const { return bonds_; }
    std::vector<Bond>& getBondsMutable() { return bonds_; }
    int getNumBonds() const { return static_cast<int>(bonds_.size()); }

    const std::vector<int>& getClusterIds() const { return cluster_ids_; }
    const std::vector<int>& getClusterSizes() const { return cluster_sizes_; }
    int getNumClusters() const { return num_clusters_; }

    /// Number of bonds with an end on this capsule.
    int getBondsForCapsule(int capsule_id) const;

    /// Receptor count / current receptor positions of capsule c.
    int numReceptors(const CapsuleSystem& capsules, int c);
    std::vector<Vec2d> receptorPositions(const CapsuleSystem& capsules, int c);

    /// Current position of a bond end.
    Vec2d anchorPosition(const CapsuleSystem& capsules, const Anchor& a);

    /// Ligand sites of wall w (0 bottom, 1 top) / obstacle k.
    const std::vector<Vec2d>& wallSites(int w) const { return wall_sites_[w]; }
    const std::vector<Vec2d>& obstacleSites(int k) const { return obstacle_sites_.at(k); }
    int numObstacleSiteSets() const { return static_cast<int>(obstacle_sites_.size()); }

    // RNG state (checkpoint).
    const std::mt19937_64& rng() const { return rng_; }
    void setRng(const std::mt19937_64& r) { rng_ = r; }

    /// Rebuild occupancy counters, the bond key set and the legacy fields
    /// after bonds were set externally (checkpoint restore, tests).
    /// Geometry arguments as in update().
    void syncAfterExternalChange(const CapsuleSystem& capsules, Real y_bottom,
                                 Real y_top, int periodic_nx, int nx);

    const AdhesionParams& params() const { return params_; }

private:
    AdhesionParams params_;
    std::vector<Bond> bonds_;
    std::mt19937_64 rng_;

    std::vector<std::shared_ptr<Obstacle>> obstacles_;

    // Geometry (set in update)
    Real y_wall_bottom_ = 0.5;
    Real y_wall_top_ = 0.5;
    Real Lx_ = 0.0;          // periodic width (0 = none)
    int  nx_ = 0;
    bool sites_built_ = false;

    std::vector<ReceptorLayout> layouts_;
    std::vector<std::vector<Vec2d>> rec_pos_;     // [capsule][receptor]
    std::vector<std::vector<int>>   rec_occ_;     // bonds per receptor
    std::vector<Vec2d> wall_sites_[2];
    std::vector<int>   wall_occ_[2];
    std::vector<std::vector<Vec2d>> obstacle_sites_;
    std::vector<std::vector<int>>   obstacle_occ_;

    // Existing-bond set keyed on the anchor pair (O(1) duplicate check).
    std::unordered_set<uint64_t> bond_keys_;

    std::vector<int> cluster_ids_;
    std::vector<int> cluster_sizes_;
    int num_clusters_ = 0;
    std::vector<int> parent_;

    // ── helpers ──
    void setGeometry(Real y_bottom, Real y_top, int periodic_nx, int nx);
    void ensureLayouts(const CapsuleSystem& capsules);
    void buildSites();
    void computeReceptorPositions(const CapsuleSystem& capsules);
    void rebuildOccupancy();
    void refreshLegacyFields(const CapsuleSystem& capsules);
    static uint64_t anchorCode(const Anchor& a);
    static uint64_t pairKey(const Anchor& a, const Anchor& b);
    Vec2d minImage(Vec2d d) const {
        if (Lx_ > 0.0) {
            if (d.x >  0.5 * Lx_) d.x -= Lx_;
            if (d.x < -0.5 * Lx_) d.x += Lx_;
        }
        return d;
    }
    bool canBond(int type_i, int type_j) const;
    bool typeMayBindWall(int type) const;
    Real kOffFor(const Bond& b, Real F) const;
    Real kBondFor(const Bond& b) const;

    void tryBreakBonds(Real dt);
    void tryFormBonds(const CapsuleSystem& capsules, Real dt);
    void computeBondForces(CapsuleSystem& capsules);
    void applyAnchorForce(CapsuleSystem& capsules, const Anchor& a, const Vec2d& F);
    void detectClusters(int ncaps);
    int find(int x);
    void unite(int x, int y);
};

} // namespace softflow
