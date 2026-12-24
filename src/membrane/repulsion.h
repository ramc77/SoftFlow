#pragma once
#include "../core/parameters.h"
#include "../geometry/obstacle.h"
#include "capsule.h"
#include "capsule_system.h"
#include "cell_list.h"
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace softflow {

/// Friction law of node contacts (RepulsionParams::friction_model).
enum class FrictionModel : int {
    KINETIC = 0,         ///< v1.1: F_t = -mu F_n v_t/|v_t| (no static friction)
    CUNDALL_STRACK = 1   ///< v1.2 default: tangential spring + Coulomb cap
};

/// Contact forces between membrane nodes and between nodes and walls /
/// obstacles: shifted power-law repulsion, optional normal dashpot and
/// tangential friction.
///
/// v1.2 changes
///  * Static friction (Cundall & Strack 1979; Luding 2008): every contact
///    keeps a tangential spring xi in a per-capsule history map. The map of
///    capsule c is written only while computing the forces ON capsule c, so
///    the OpenMP loop over target capsules has no shared writes, and
///    xi(a<-b) = -xi(b<-a) holds exactly (IEEE negation), giving equal and
///    opposite tangential forces.
///  * One code path for every system size, with or without OpenMP: the
///    one-sided cell-list loop. Each node sums its neighbours in cell-list
///    order, so results do not depend on the thread count or schedule.
class RepulsionForce {
public:
    explicit RepulsionForce(const RepulsionParams& params);

    /// Set domain width for periodic minimum-image in x (0 = non-periodic).
    void setPeriodicX(Real Lx) { Lx_ = Lx; }
    void setTimeStep(Real dt) { dt_ = dt; }

    /// Inter-capsule + wall contacts. Call once per step, before the
    /// obstacle contacts of the same step (it also expires contacts that
    /// were not touched in the previous step).
    void computeAll(CapsuleSystem& system, Real y_bottom, Real y_top);
    /// Contacts with obstacle `obstacle_index` (call after computeAll).
    void computeObstacleRepulsion(CapsuleSystem& system, const Obstacle& obs,
                                  int obstacle_index = 0);

    // Legacy entry points (v1.1 API, used by tests and old drivers).
    void computeInterCapsule(Capsule& ci, Capsule& cj);
    void computeWallRepulsion(Capsule& c, Real y_bottom, Real y_top);
    void computeOneSidedRepulsion(Capsule& target, const Capsule& source);

    /// Effective stiffnesses used by the tangential spring.
    Real normalStiffness() const;
    Real tangentialStiffness() const;
    Real staticFrictionCoeff() const;

    // ── contact history (checkpoint) ──
    struct Spring { Vec2d xi; int stamp = 0; };
    using History = std::unordered_map<uint64_t, Spring>;
    const std::vector<History>& history() const { return hist_; }
    std::vector<History>& historyMutable() { return hist_; }
    int stamp() const { return stamp_; }
    void setStamp(int s) { stamp_ = s; }
    size_t numActiveContacts() const;

    // Other-surface codes used in history keys.
    static constexpr int kWallBottom = -1;
    static constexpr int kWallTop = -2;
    static int obstacleCode(int k) { return -3 - k; }

private:
    RepulsionParams params_;
    Real Lx_ = 0.0;
    Real dt_ = 1.0;
    CellList cell_list_;
    std::vector<History> hist_;
    int stamp_ = 0;

    inline Real minImageDx(Real dx) const {
        if (Lx_ > 0.0) {
            if (dx >  0.5 * Lx_) dx -= Lx_;
            if (dx < -0.5 * Lx_) dx += Lx_;
        }
        return dx;
    }

    static uint64_t key(int node_a, int other, int node_b) {
        // node_a, node_b < 2^21; other in [-2^21, 2^21)
        return (static_cast<uint64_t>(node_a & 0x1FFFFF) << 43) |
               (static_cast<uint64_t>((other + (1 << 21)) & 0x3FFFFF) << 21) |
               static_cast<uint64_t>(node_b & 0x1FFFFF);
    }

    /// Normal force magnitude (>= 0) at distance r with approach speed v_n.
    Real normalForce(Real r, Real v_n) const;

    /// Tangential force on a from the contact (history in hist or none).
    Vec2d tangentialForce(History* hist, uint64_t k, const Vec2d& n,
                          const Vec2d& v_rel, Real F_n);

    /// Full contact force on node a from b. `hist` may be null (no history,
    /// e.g. legacy two-sided calls).
    Vec2d pairForce(const Vec2d& pos_a, const Vec2d& vel_a,
                    const Vec2d& pos_b, const Vec2d& vel_b,
                    History* hist, uint64_t k);

    /// Force on a node from a static surface with outward normal n at distance r.
    Vec2d surfaceForce(Real r, const Vec2d& n, const Vec2d& vel,
                       History* hist, uint64_t k);

    void ensureHistory(int ncaps);
};

} // namespace softflow
