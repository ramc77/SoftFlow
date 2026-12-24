#pragma once
#include <cmath>
// ClogMonitor (v1.2): sees the throat, records passages and clog/unclog
// events, and drives one declogging protocol that is applied in the same
// way at every parameter point.
//
// Why a new monitor: the v1.1 Python EmbolizationDetector calls spanning a
// cluster that touches the bottom and top 10 % bands of the CHANNEL, so an
// arch between two obstacle tips near the centre line is usually missed; it
// also switches to the bond graph alone as soon as one bond exists, and it
// takes its flow baseline from the first sample of a run that starts at rest.
//
// Definitions used here
//  * throat plane x = throat_x, open aperture y in [throat_y0, throat_y1];
//  * throat flux Q = sum of u_x over the fluid nodes of that column inside
//    the aperture; Q0 = the same flux in a PARTICLE-FREE run with the same
//    driving (computed automatically unless baseline_flux is given);
//  * passage = a capsule's unwrapped centroid crossing the throat plane
//    (+1 downstream, -1 upstream);
//  * arch = a connected cluster of capsules (contact: closest nodes within
//    contact_tol, or an adhesion bond) that touches BOTH throat surfaces
//    (surface_a, surface_b: obstacle index >= 0, -1 bottom wall, -2 top wall);
//  * clog = Q/Q0 < clog_flux_fraction (and, if require_arch, an arch exists)
//    for at least clog_min_steps consecutive steps; the event starts at the
//    first of those steps;
//  * avalanche size = passages between the end of the previous clog and the
//    start of this one (Zuriguel et al., Sci. Rep. 4, 7324 (2014)).
#include "../core/types.h"
#include <memory>
#include <string>
#include <vector>
#include <fstream>

namespace softflow {

class CapsuleSystem;
class LatticeField;
class Obstacle;
class AdhesionModel;

struct ClogMonitorParams {
    bool enabled = false;
    Real throat_x = 0.0;
    Real throat_y0 = 0.0;
    Real throat_y1 = 0.0;
    int surface_a = -1;          // -1 bottom wall, -2 top wall, k >= 0 obstacle k
    int surface_b = -2;
    Real contact_tol = -1.0;     // < 0: repulsion r_cut
    int interval = 1;            // monitor every N steps

    Real baseline_flux = 0.0;    // Q0; 0 = compute from a particle-free run at initialize()
    int  baseline_max_steps = 200000;
    Real baseline_tol = 1e-8;    // relative change of Q per 1000 steps

    // Clog criterion. 1 = flux: Q/Q0 < clog_flux_fraction (fluid-driven runs).
    // 2 = passages: an arch and no passage for clog_min_steps (gravity-driven
    // hoppers, where the fluid carries no net flux and Q0 = 0; this is the
    // experimental definition "flow stopped for longer than T").
    // 0 = auto: flux when Q0 != 0, passages otherwise.
    int  criterion = 0;
    Real clog_flux_fraction = 0.05;
    int  clog_min_steps = 2000;  // clog lifetime threshold (report sensitivity!)
    bool require_arch = true;
    Real search_radius = -1.0;   // capsules within this distance of the throat
                                 // centre are tested for arches (< 0: 4 mean radii)

    // Declogging protocol. 0 = none (wait for spontaneous unclogging),
    // 1 = scale the fluid body force, 2 = scale gravity, 3 = both.
    int  declog_mode = 1;
    int  declog_delay_steps = 0;   // wait after detection before the pulse
    int  declog_steps = 2000;      // pulse length
    Real declog_strength = -1.0;   // force multiplier during the pulse (-1 = reversed)
    int  max_events = 0;           // > 0: stop counting after this many clogs

    Real upstream_window = -1.0;   // length of the window for the local packing
                                   // fraction (< 0: 4 mean diameters)
    int  flux_output_interval = 100;
    std::string output_prefix = "clog";   // <output_dir>/<prefix>_events.csv etc.
};

struct ClogEvent {
    int id = 0;
    int start_step = 0;
    int detect_step = 0;
    int end_step = -1;
    int avalanche_size = 0;
    int arch_size = 0;
    std::vector<int> arch_capsules;
    int arch_bonds = 0;
    Real phi_local = 0.0;
    Real q_ratio = 0.0;
    bool declogged = false;
};

class ClogMonitor {
public:
    enum class State : int { Flowing = 0, Candidate = 1, Clogged = 2, Declogging = 3, Recovering = 4 };

    ClogMonitor(const ClogMonitorParams& p, Real r_cut, Real y_bottom, Real y_top,
                int periodic_nx, const std::string& output_dir);
    ~ClogMonitor();

    void setObstacles(const std::vector<std::shared_ptr<Obstacle>>& obs) { obstacles_ = obs; }
    void setBaselineFlux(Real q0) { q0_ = q0; }
    Real baselineFlux() const { return q0_; }

    /// Monitor one step (call after the capsules moved).
    void update(int step, const CapsuleSystem& caps, const LatticeField& field,
                const AdhesionModel* adh);

    /// Multipliers for the driving forces this step (declog pulse).
    Real bodyForceScale() const { return (state_ == State::Declogging && (p_.declog_mode & 1)) ? p_.declog_strength : 1.0; }
    Real gravityScale() const { return (state_ == State::Declogging && (p_.declog_mode & 2)) ? p_.declog_strength : 1.0; }

    // Results
    State state() const { return state_; }
    Real lastFlux() const { return q_; }
    Real lastFluxRatio() const { return (q0_ != 0.0) ? q_ / q0_ : 0.0; }
    const std::vector<ClogEvent>& events() const { return events_; }
    int totalPassages() const { return passages_total_; }
    int passagesSinceLastClog() const { return passages_since_; }
    const std::vector<int>& lastArch() const { return last_arch_; }
    Real lastPhiLocal() const { return phi_local_; }
    const ClogMonitorParams& params() const { return p_; }

    /// Throat flux of a field (sum of u_x over the aperture column).
    static Real throatFlux(const LatticeField& field, Real x, Real y0, Real y1);

    /// Arch detection (public for tests): clusters of capsules near the
    /// throat that touch both surfaces. Returns the members of the largest
    /// spanning cluster (empty if none); n_bonds = bonds inside it.
    std::vector<int> findArch(const CapsuleSystem& caps, const AdhesionModel* adh, int& n_bonds) const;

    // Checkpoint support
    std::string serializeState() const;
    bool deserializeState(const std::string& s);

    void flush();
    /// After a checkpoint restore: reopen the CSV files in append mode so the
    /// records written before the checkpoint are kept.
    void reopenForAppend();

private:
    ClogMonitorParams p_;
    Real r_cut_;
    Real y_bot_, y_top_;
    Real Lx_;
    std::vector<std::shared_ptr<Obstacle>> obstacles_;
    std::string out_dir_;

    Real q0_ = 0.0;
    Real q_ = 0.0;
    State state_ = State::Flowing;
    int state_since_ = 0;
    int candidate_start_ = -1;
    int candidate_passages_ = 0;   // passages_total_ when the candidate started
    bool usePassageCriterion() const {
        // |Q0| below round-off (a fluid at rest gives ~1e-16) counts as zero
        return p_.criterion == 2 || (p_.criterion == 0 && std::abs(q0_) < 1e-12);
    }
    int passages_total_ = 0;
    int passages_since_ = 0;
    std::vector<Real> x_unwrapped_;
    std::vector<Real> x_last_;
    std::vector<ClogEvent> events_;
    std::vector<int> last_arch_;
    Real phi_local_ = 0.0;
    bool initialized_ = false;

    std::ofstream f_events_, f_pass_, f_flux_;
    bool files_open_ = false;
    bool restored_ = false;
    void ensureOpen();

    Real distanceToSurface(int surface, const Vec2d& p) const;
    Real localPackingFraction(const CapsuleSystem& caps) const;
    void writeEvent(const ClogEvent& e);
    Real minImageDx(Real dx) const {
        if (Lx_ > 0.0) { if (dx > 0.5 * Lx_) dx -= Lx_; if (dx < -0.5 * Lx_) dx += Lx_; }
        return dx;
    }
};

} // namespace softflow
