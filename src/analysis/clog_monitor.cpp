#include "clog_monitor.h"
#include "../lbm/lattice_field.h"
#include "../membrane/capsule_system.h"
#include "../membrane/adhesion.h"
#include "../geometry/obstacle.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace softflow {

ClogMonitor::ClogMonitor(const ClogMonitorParams& p, Real r_cut, Real y_bottom, Real y_top,
                         int periodic_nx, const std::string& output_dir)
    : p_(p), r_cut_(r_cut), y_bot_(y_bottom), y_top_(y_top),
      Lx_(periodic_nx > 0 ? static_cast<Real>(periodic_nx) : 0.0), out_dir_(output_dir)
{
    if (p_.throat_y1 <= p_.throat_y0)
        throw std::invalid_argument("ClogMonitorParams: throat_y1 must be > throat_y0");
    if (p_.interval < 1) p_.interval = 1;
    q0_ = p_.baseline_flux;
}

void ClogMonitor::ensureOpen() {
    if (files_open_) return;
    files_open_ = true;
    const std::string base = out_dir_ + "/" + p_.output_prefix;
    const auto mode = restored_ ? std::ios::app : std::ios::trunc;
    f_events_.open(base + "_events.csv", std::ios::out | mode);
    f_pass_.open(base + "_passages.csv", std::ios::out | mode);
    f_flux_.open(base + "_flux.csv", std::ios::out | mode);
    if (!restored_) {
        f_events_ << "event,start_step,detect_step,end_step,avalanche_size,arch_size,arch_bonds,"
                     "phi_local,q_ratio_at_detect,declogged,arch_capsules\n";
        f_pass_ << "step,capsule,direction,state\n";
        f_flux_ << "step,Q,Q_over_Q0,state,arch_size,phi_local,passages_total\n";
    }
}

ClogMonitor::~ClogMonitor() { flush(); }

void ClogMonitor::flush() {
    if (f_events_.is_open()) f_events_.flush();
    if (f_pass_.is_open()) f_pass_.flush();
    if (f_flux_.is_open()) f_flux_.flush();
}

void ClogMonitor::reopenForAppend() {
    f_events_.close(); f_pass_.close(); f_flux_.close();
    files_open_ = false;
    restored_ = true;
}

Real ClogMonitor::throatFlux(const LatticeField& field, Real x, Real y0, Real y1) {
    const int nx = field.getNx();
    const int ny = field.getNy();
    int ix = static_cast<int>(std::lround(x));
    ix = ((ix % nx) + nx) % nx;
    Real Q = 0.0;
    for (int y = std::max(0, static_cast<int>(std::ceil(y0)));
         y <= std::min(ny - 1, static_cast<int>(std::floor(y1))); ++y) {
        const CellType ct = field.getCellType(ix, y);
        if (ct == CellType::SOLID || ct == CellType::EMPTY) continue;
        Q += field.getUx(ix, y);
    }
    return Q;
}

Real ClogMonitor::distanceToSurface(int surface, const Vec2d& p) const {
    if (surface == -1) return p.y - y_bot_;
    if (surface == -2) return y_top_ - p.y;
    if (surface >= 0 && surface < static_cast<int>(obstacles_.size()))
        return obstacles_[surface]->signedDistance(p.x, p.y);
    return 1e30;
}

std::vector<int> ClogMonitor::findArch(const CapsuleSystem& caps, const AdhesionModel* adh,
                                       int& n_bonds) const {
    n_bonds = 0;
    const int nc = caps.numCapsules();
    if (nc == 0) return {};
    const Real tol = (p_.contact_tol > 0.0) ? p_.contact_tol : r_cut_;
    Real rmean = 0.0;
    for (int c = 0; c < nc; ++c) rmean += caps[c].effectiveRadius();
    rmean /= nc;
    const Real R = (p_.search_radius > 0.0) ? p_.search_radius : 4.0 * rmean;
    const Vec2d tc{p_.throat_x, 0.5 * (p_.throat_y0 + p_.throat_y1)};
    const Real half_ap = 0.5 * (p_.throat_y1 - p_.throat_y0);

    std::vector<int> near;
    std::vector<Vec2d> cen(nc);
    std::vector<Real> rb(nc);
    for (int c = 0; c < nc; ++c) {
        cen[c] = caps[c].centroid();
        rb[c] = caps[c].boundingRadius();
        Vec2d d{minImageDx(cen[c].x - tc.x), cen[c].y - tc.y};
        if (std::abs(d.x) < R + rb[c] && std::abs(d.y) < half_ap + R + rb[c]) near.push_back(c);
    }
    const int m = static_cast<int>(near.size());
    std::vector<int> parent(m);
    for (int i = 0; i < m; ++i) parent[i] = i;
    auto find = [&](int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
    auto unite = [&](int a, int b) { a = find(a); b = find(b); if (a != b) parent[a] = b; };

    std::vector<int> pos_in(nc, -1);
    for (int i = 0; i < m; ++i) pos_in[near[i]] = i;
    // Contact edges (closest nodes within tol)
    for (int i = 0; i < m; ++i) {
        const auto& A = caps[near[i]];
        for (int j = i + 1; j < m; ++j) {
            const auto& B = caps[near[j]];
            Vec2d dc{minImageDx(cen[near[j]].x - cen[near[i]].x), cen[near[j]].y - cen[near[i]].y};
            if (dc.norm() > rb[near[i]] + rb[near[j]] + tol) continue;
            bool touch = false;
            for (int a = 0; a < A.numNodes() && !touch; ++a) {
                const Vec2d pa = A.nodePosition(a);
                for (int b = 0; b < B.numNodes(); ++b) {
                    const Vec2d pb = B.nodePosition(b);
                    const Vec2d d{minImageDx(pb.x - pa.x), pb.y - pa.y};
                    if (d.norm2() < tol * tol) { touch = true; break; }
                }
            }
            if (touch) unite(i, j);
        }
    }
    // Bond edges (contact and bond graphs are COMBINED; v1.1 used one or the other)
    if (adh) {
        for (const auto& b : adh->getBonds()) {
            if (b.b.kind != AnchorKind::Capsule) continue;
            const int i = pos_in[b.a.index], j = pos_in[b.b.index];
            if (i >= 0 && j >= 0) unite(i, j);
        }
    }
    // Which members touch surface a / b
    std::vector<char> ta(m, 0), tb(m, 0);
    for (int i = 0; i < m; ++i) {
        const auto& C = caps[near[i]];
        for (int k = 0; k < C.numNodes(); ++k) {
            const Vec2d p = C.nodePosition(k);
            if (std::abs(minImageDx(p.x - tc.x)) > R + rb[near[i]]) continue;
            if (!ta[i] && distanceToSurface(p_.surface_a, p) < tol) ta[i] = 1;
            if (!tb[i] && distanceToSurface(p_.surface_b, p) < tol) tb[i] = 1;
            if (ta[i] && tb[i]) break;
        }
    }
    // Spanning clusters
    std::vector<char> ra(m, 0), rbb(m, 0);
    std::vector<int> size(m, 0);
    for (int i = 0; i < m; ++i) {
        const int r = find(i);
        ra[r] |= ta[i]; rbb[r] |= tb[i]; size[r]++;
    }
    int best = -1;
    for (int i = 0; i < m; ++i) {
        if (find(i) != i || !ra[i] || !rbb[i]) continue;
        if (best < 0 || size[i] > size[best]) best = i;
    }
    if (best < 0) return {};
    std::vector<int> members;
    for (int i = 0; i < m; ++i) if (find(i) == best) members.push_back(near[i]);
    if (adh) {
        std::vector<char> in(nc, 0);
        for (int c : members) in[c] = 1;
        for (const auto& b : adh->getBonds()) {
            if (!in[b.a.index]) continue;
            if (b.b.kind == AnchorKind::Capsule && !in[b.b.index]) continue;
            n_bonds++;
        }
    }
    return members;
}

Real ClogMonitor::localPackingFraction(const CapsuleSystem& caps) const {
    const int nc = caps.numCapsules();
    if (nc == 0) return 0.0;
    Real rmean = 0.0;
    for (int c = 0; c < nc; ++c) rmean += caps[c].effectiveRadius();
    rmean /= nc;
    const Real W = (p_.upstream_window > 0.0) ? p_.upstream_window : 8.0 * rmean;
    Real area = 0.0;
    for (int c = 0; c < nc; ++c) {
        const Real dx = minImageDx(caps[c].centroid().x - p_.throat_x);
        if (dx < 0.0 && dx >= -W) area += caps[c].area();
    }
    const Real H = y_top_ - y_bot_;
    return (W * H > 0.0) ? area / (W * H) : 0.0;
}

void ClogMonitor::writeEvent(const ClogEvent& e) {
    f_events_ << e.id << ',' << e.start_step << ',' << e.detect_step << ',' << e.end_step << ','
              << e.avalanche_size << ',' << e.arch_size << ',' << e.arch_bonds << ','
              << std::setprecision(10) << e.phi_local << ',' << e.q_ratio << ','
              << (e.declogged ? 1 : 0) << ',';
    for (size_t i = 0; i < e.arch_capsules.size(); ++i) f_events_ << (i ? ";" : "") << e.arch_capsules[i];
    f_events_ << '\n';
    f_events_.flush();
}

void ClogMonitor::update(int step, const CapsuleSystem& caps, const LatticeField& field,
                         const AdhesionModel* adh) {
    ensureOpen();
    const int nc = caps.numCapsules();
    // Passage tracking runs every step (a capsule must not jump the plane
    // unseen); everything else every `interval` steps.
    if (static_cast<int>(x_last_.size()) < nc) {
        for (int c = static_cast<int>(x_last_.size()); c < nc; ++c) {
            const Real x = caps[c].centroid().x;
            x_last_.push_back(x);
            x_unwrapped_.push_back(x);
        }
    }
    for (int c = 0; c < nc; ++c) {
        const Real x = caps[c].centroid().x;
        const Real dx = (Lx_ > 0.0) ? minImageDx(x - x_last_[c]) : (x - x_last_[c]);
        const Real xu_old = x_unwrapped_[c];
        const Real xu_new = xu_old + dx;
        x_last_[c] = x;
        x_unwrapped_[c] = xu_new;
        // Number of throat planes x_t + m Lx crossed
        int dir = 0;
        if (Lx_ > 0.0) {
            const long m_old = static_cast<long>(std::floor((xu_old - p_.throat_x) / Lx_));
            const long m_new = static_cast<long>(std::floor((xu_new - p_.throat_x) / Lx_));
            dir = static_cast<int>(m_new - m_old);
        } else {
            if (xu_old < p_.throat_x && xu_new >= p_.throat_x) dir = 1;
            else if (xu_old >= p_.throat_x && xu_new < p_.throat_x) dir = -1;
        }
        if (dir != 0) {
            passages_total_ += dir;
            if (state_ == State::Flowing || state_ == State::Candidate) passages_since_ += dir;
            f_pass_ << step << ',' << c << ',' << dir << ',' << static_cast<int>(state_) << '\n';
        }
    }

    if (step % p_.interval != 0) return;

    q_ = throatFlux(field, p_.throat_x, p_.throat_y0, p_.throat_y1);
    const Real ratio = (q0_ != 0.0) ? q_ / q0_ : 1.0;
    int nb = 0;
    last_arch_ = findArch(caps, adh, nb);
    phi_local_ = localPackingFraction(caps);
    // "low" = the throat is blocked. Flux criterion: Q/Q0 below the fraction.
    // Passage criterion: an arch spans the throat (an arch is then always
    // required), and the candidate is dropped if any capsule passes.
    const bool passage_mode = usePassageCriterion();
    const bool low = passage_mode ? !last_arch_.empty()
                                  : ((q0_ != 0.0) && (ratio < p_.clog_flux_fraction));
    const bool clogged_now = low && (passage_mode || !p_.require_arch || !last_arch_.empty());
    const bool counting = (p_.max_events <= 0) || (static_cast<int>(events_.size()) < p_.max_events);

    switch (state_) {
        case State::Flowing:
            if (clogged_now && counting) {
                state_ = State::Candidate; candidate_start_ = step; candidate_passages_ = passages_total_;
            }
            break;
        case State::Candidate:
            if (!clogged_now || (passage_mode && passages_total_ != candidate_passages_)) {
                state_ = State::Flowing; candidate_start_ = -1; break;
            }
            if (step - candidate_start_ >= p_.clog_min_steps) {
                ClogEvent e;
                e.id = static_cast<int>(events_.size());
                e.start_step = candidate_start_;
                e.detect_step = step;
                e.avalanche_size = passages_since_;
                e.arch_capsules = last_arch_;
                e.arch_size = static_cast<int>(last_arch_.size());
                e.arch_bonds = nb;
                e.phi_local = phi_local_;
                e.q_ratio = ratio;
                events_.push_back(e);
                passages_since_ = 0;
                state_ = State::Clogged;
                state_since_ = step;
            }
            break;
        case State::Clogged:
            if (!low) {   // spontaneous unclogging (e.g. bonds broke)
                events_.back().end_step = step;
                writeEvent(events_.back());
                state_ = State::Flowing;
            } else if (p_.declog_mode != 0 && step - state_since_ >= p_.declog_delay_steps) {
                events_.back().declogged = true;
                state_ = State::Declogging;
                state_since_ = step;
            }
            break;
        case State::Declogging:
            if (step - state_since_ >= p_.declog_steps) { state_ = State::Recovering; state_since_ = step; }
            break;
        case State::Recovering:
            if (!low) {
                events_.back().end_step = step;
                writeEvent(events_.back());
                state_ = State::Flowing;
            } else if (step - state_since_ >= 4 * std::max(p_.declog_steps, 1)) {
                // Still blocked long after the pulse: pulse again (same protocol).
                state_ = State::Declogging;
                state_since_ = step;
            }
            break;
    }

    if (p_.flux_output_interval > 0 && step % p_.flux_output_interval == 0) {
        f_flux_ << step << ',' << std::setprecision(10) << q_ << ',' << ratio << ','
                << static_cast<int>(state_) << ',' << last_arch_.size() << ','
                << phi_local_ << ',' << passages_total_ << '\n';
        f_flux_.flush();     // readable while the run goes on (one row per interval)
        f_pass_.flush();
    }
}

std::string ClogMonitor::serializeState() const {
    std::ostringstream os;
    os << std::setprecision(17);
    os << q0_ << ' ' << q_ << ' ' << static_cast<int>(state_) << ' ' << state_since_ << ' '
       << candidate_start_ << ' ' << passages_total_ << ' ' << passages_since_ << ' '
       << candidate_passages_ << '\n';
    os << x_last_.size() << '\n';
    for (size_t i = 0; i < x_last_.size(); ++i) os << x_last_[i] << ' ' << x_unwrapped_[i] << '\n';
    os << events_.size() << '\n';
    for (const auto& e : events_) {
        os << e.id << ' ' << e.start_step << ' ' << e.detect_step << ' ' << e.end_step << ' '
           << e.avalanche_size << ' ' << e.arch_size << ' ' << e.arch_bonds << ' ' << e.phi_local
           << ' ' << e.q_ratio << ' ' << (e.declogged ? 1 : 0) << ' ' << e.arch_capsules.size();
        for (int c : e.arch_capsules) os << ' ' << c;
        os << '\n';
    }
    return os.str();
}

bool ClogMonitor::deserializeState(const std::string& s) {
    std::istringstream is(s);
    int st = 0;
    if (!(is >> q0_ >> q_ >> st >> state_since_ >> candidate_start_ >> passages_total_ >> passages_since_
             >> candidate_passages_)) return false;
    state_ = static_cast<State>(st);
    reopenForAppend();
    size_t n = 0;
    is >> n;
    x_last_.resize(n); x_unwrapped_.resize(n);
    for (size_t i = 0; i < n; ++i) is >> x_last_[i] >> x_unwrapped_[i];
    size_t ne = 0;
    is >> ne;
    events_.resize(ne);
    for (auto& e : events_) {
        int dc = 0; size_t na = 0;
        is >> e.id >> e.start_step >> e.detect_step >> e.end_step >> e.avalanche_size >> e.arch_size
           >> e.arch_bonds >> e.phi_local >> e.q_ratio >> dc >> na;
        e.declogged = dc != 0;
        e.arch_capsules.resize(na);
        for (auto& c : e.arch_capsules) is >> c;
    }
    return static_cast<bool>(is);
}

} // namespace softflow
