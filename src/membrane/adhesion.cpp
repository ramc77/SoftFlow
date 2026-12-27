#include "adhesion.h"
#include "capsule_system.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace softflow {

namespace {

/// Uniform grid over points (receptors or ligand sites) for the pair search.
/// Cell side = search radius, periodic in x when Lx > 0.
struct PointGrid {
    struct Ref { int owner; int site; Vec2d p; };
    Real h = 1.0, Lx = 0.0, x0 = 0.0, y0 = 0.0;
    int ncx = 1, ncy = 1;
    std::vector<std::vector<Ref>> cells;

    void build(const std::vector<Ref>& pts, Real radius, Real Lx_) {
        h = std::max(radius, Real(1e-6));
        Lx = Lx_;
        Real xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
        for (const auto& r : pts) {
            xmin = std::min(xmin, r.p.x); xmax = std::max(xmax, r.p.x);
            ymin = std::min(ymin, r.p.y); ymax = std::max(ymax, r.p.y);
        }
        if (pts.empty()) { xmin = xmax = ymin = ymax = 0.0; }
        if (Lx > 0.0) { x0 = 0.0; ncx = std::max(1, static_cast<int>(std::floor(Lx / h))); }
        else { x0 = xmin - h; ncx = std::max(1, static_cast<int>(std::ceil((xmax - xmin + 2 * h) / h))); }
        y0 = ymin - h;
        ncy = std::max(1, static_cast<int>(std::ceil((ymax - ymin + 2 * h) / h)));
        cells.assign(static_cast<size_t>(ncx) * ncy, {});
        for (const auto& r : pts) cells[cellOf(r.p)].push_back(r);
    }
    int cx(Real x) const {
        Real px = x - x0;
        if (Lx > 0.0) { px = std::fmod(px, Lx); if (px < 0.0) px += Lx; return std::min(ncx - 1, static_cast<int>(px / (Lx / ncx))); }
        return std::clamp(static_cast<int>(std::floor(px / h)), 0, ncx - 1);
    }
    int cy(Real y) const { return std::clamp(static_cast<int>(std::floor((y - y0) / h)), 0, ncy - 1); }
    int cellOf(const Vec2d& p) const { return cy(p.y) * ncx + cx(p.x); }

    template <class F> void forNeighbours(const Vec2d& p, F&& f) const {
        const int ix = cx(p.x), iy = cy(p.y);
        int seen[3] = {-1, -1, -1};
        for (int dy = -1; dy <= 1; ++dy) {
            const int jy = iy + dy;
            if (jy < 0 || jy >= ncy) continue;
            int ns = 0;
            for (int dx = -1; dx <= 1; ++dx) {
                int jx = ix + dx;
                if (Lx > 0.0) jx = (jx % ncx + ncx) % ncx;
                else if (jx < 0 || jx >= ncx) continue;
                bool dup = false;                       // small ncx: avoid visiting a cell twice
                for (int s = 0; s < ns; ++s) dup |= (seen[s] == jx);
                if (dup) continue;
                seen[ns++] = jx;
                for (const auto& r : cells[static_cast<size_t>(jy) * ncx + jx]) f(r);
            }
        }
    }
};

}  // namespace

AdhesionModel::AdhesionModel(const AdhesionParams& params, uint64_t seed)
    : params_(params), rng_(seed)
{
    if (params_.enabled && params_.adhesion_matrix.empty()) {
        std::cerr << "*** AdhesionModel: adhesion is enabled but adhesion_matrix "
                  << "is empty. No capsule-capsule bonds will form. Set "
                  << "AdhesionParams::adhesion_matrix[i][j] = true for each pair "
                  << "(i, j) of capsule types that should be allowed to bond."
                  << std::endl;
    }
    if (params_.max_bonds_per_node != 3) {
        std::cerr << "*** AdhesionModel: max_bonds_per_node is ignored since v1.2 "
                     "(bonds live on receptor sites). Use max_bonds_per_receptor "
                     "and receptor_spacing instead." << std::endl;
    }
    if (params_.receptor_spacing <= 0.0)
        throw std::invalid_argument("AdhesionParams::receptor_spacing must be > 0");
    if (params_.max_bonds_per_receptor < 1 || params_.max_bonds_per_ligand < 1)
        throw std::invalid_argument("max_bonds_per_receptor / max_bonds_per_ligand must be >= 1");
}

void AdhesionModel::setObstacles(const std::vector<std::shared_ptr<Obstacle>>& obstacles) {
    obstacles_ = obstacles;
    sites_built_ = false;
    if (params_.obstacle_adhesion && obstacles_.empty()) {
        std::cerr << "*** AdhesionModel: obstacle_adhesion is on but the channel "
                     "has no obstacles; no obstacle bonds can form." << std::endl;
    }
}

bool AdhesionModel::canBond(int type_i, int type_j) const {
    if (params_.adhesion_matrix.empty()) return false;
    const int n = static_cast<int>(params_.adhesion_matrix.size());
    if (type_i < 0 || type_j < 0 || type_i >= n || type_j >= n) return false;
    if (static_cast<int>(params_.adhesion_matrix[type_i].size()) <= type_j) return false;
    return params_.adhesion_matrix[type_i][type_j];
}

bool AdhesionModel::typeMayBindWall(int type) const {
    return params_.wall_types.empty() ||
           std::find(params_.wall_types.begin(), params_.wall_types.end(), type)
               != params_.wall_types.end();
}

// ── geometry ────────────────────────────────────────────────────────

void AdhesionModel::setGeometry(Real y_bottom, Real y_top, int periodic_nx, int nx) {
    const Real newLx = (periodic_nx > 0) ? static_cast<Real>(periodic_nx) : 0.0;
    const int new_nx = (nx > 0) ? nx : periodic_nx;
    if (!sites_built_ || y_bottom != y_wall_bottom_ || y_top != y_wall_top_ ||
        newLx != Lx_ || new_nx != nx_) {
        y_wall_bottom_ = y_bottom;
        y_wall_top_ = y_top;
        Lx_ = newLx;
        nx_ = new_nx;
        buildSites();
    }
}

void AdhesionModel::buildSites() {
    // Wall ligands. In a periodic box the site count is rounded so that the
    // spacing closes exactly over Lx: the seam has no doubled receptor
    // (v1.1 gave site N and site 0 the same position under two ids).
    for (int w = 0; w < 2; ++w) { wall_sites_[w].clear(); }
    const Real s = std::max(params_.wall_receptor_spacing, Real(1e-6));
    const Real L = (Lx_ > 0.0) ? Lx_ : static_cast<Real>(std::max(nx_, 0));
    if (params_.wall_adhesion && L > 0.0) {
        const int n = std::max(1, static_cast<int>((Lx_ > 0.0) ? std::lround(L / s) : std::floor(L / s)));
        const Real seff = (Lx_ > 0.0) ? L / n : s;
        for (int k = 0; k < n; ++k) {
            const Real x = (static_cast<Real>(k) + 0.5) * seff;
            wall_sites_[0].push_back({x, y_wall_bottom_});
            wall_sites_[1].push_back({x, y_wall_top_});
        }
    }
    for (int w = 0; w < 2; ++w) wall_occ_[w].assign(wall_sites_[w].size(), 0);

    obstacle_sites_.assign(obstacles_.size(), {});
    if (params_.obstacle_adhesion) {
        for (size_t k = 0; k < obstacles_.size(); ++k) {
            const bool on = params_.adhesive_obstacles.empty() ||
                std::find(params_.adhesive_obstacles.begin(), params_.adhesive_obstacles.end(),
                          static_cast<int>(k)) != params_.adhesive_obstacles.end();
            if (!on) continue;
            obstacle_sites_[k] = obstacles_[k]->surfacePoints(params_.obstacle_ligand_spacing);
            if (obstacle_sites_[k].empty()) {
                std::cerr << "*** AdhesionModel: obstacle " << k << " cannot place ligand "
                             "sites (surfacePoints not implemented for its shape)." << std::endl;
            }
        }
    }
    obstacle_occ_.assign(obstacle_sites_.size(), {});
    for (size_t k = 0; k < obstacle_sites_.size(); ++k) obstacle_occ_[k].assign(obstacle_sites_[k].size(), 0);
    sites_built_ = true;
    rebuildOccupancy();
}

void AdhesionModel::ensureLayouts(const CapsuleSystem& capsules) {
    const int ncaps = capsules.numCapsules();
    if (static_cast<int>(layouts_.size()) > ncaps) layouts_.resize(ncaps);
    for (int c = 0; c < ncaps; ++c) {
        const Capsule& cap = capsules[c];
        if (c < static_cast<int>(layouts_.size()) && layouts_[c].num_nodes == cap.numNodes()) continue;
        ReceptorLayout lay;
        lay.num_nodes = cap.numNodes();
        const int N = cap.numNodes();
        std::vector<Real> cum(N + 1, 0.0);
        for (int e = 0; e < N; ++e) cum[e + 1] = cum[e] + cap.restEdgeLength(e);
        const Real P = cum[N];
        const int nr = std::max(1, static_cast<int>(std::lround(P / params_.receptor_spacing)));
        int e = 0;
        for (int r = 0; r < nr; ++r) {
            const Real sarc = P * (static_cast<Real>(r) + 0.5) / nr;
            while (e < N - 1 && cum[e + 1] < sarc) ++e;
            const Real Le = cum[e + 1] - cum[e];
            lay.edge.push_back(e);
            lay.t.push_back(Le > 0.0 ? (sarc - cum[e]) / Le : 0.0);
        }
        if (c < static_cast<int>(layouts_.size())) layouts_[c] = lay;
        else layouts_.push_back(lay);
    }
    rec_occ_.resize(ncaps);
    for (int c = 0; c < ncaps; ++c)
        if (rec_occ_[c].size() != layouts_[c].edge.size()) rec_occ_[c].assign(layouts_[c].edge.size(), 0);
}

void AdhesionModel::computeReceptorPositions(const CapsuleSystem& capsules) {
    const int ncaps = capsules.numCapsules();
    rec_pos_.resize(ncaps);
    for (int c = 0; c < ncaps; ++c) {
        const Capsule& cap = capsules[c];
        const auto& lay = layouts_[c];
        const int N = cap.numNodes();
        auto& out = rec_pos_[c];
        out.resize(lay.edge.size());
        for (size_t r = 0; r < lay.edge.size(); ++r) {
            const int e = lay.edge[r];
            const Vec2d p0 = cap.nodePosition(e);
            const Vec2d d = minImage(cap.nodePosition((e + 1) % N) - p0);
            out[r] = p0 + d * lay.t[r];
        }
    }
}

int AdhesionModel::numReceptors(const CapsuleSystem& capsules, int c) {
    ensureLayouts(capsules);
    return static_cast<int>(layouts_.at(c).edge.size());
}

std::vector<Vec2d> AdhesionModel::receptorPositions(const CapsuleSystem& capsules, int c) {
    ensureLayouts(capsules);
    computeReceptorPositions(capsules);
    return rec_pos_.at(c);
}

Vec2d AdhesionModel::anchorPosition(const CapsuleSystem& capsules, const Anchor& a) {
    switch (a.kind) {
        case AnchorKind::Capsule: {
            const Capsule& cap = capsules[a.index];
            const auto& lay = layouts_.at(a.index);
            const int e = lay.edge.at(a.site);
            const int N = cap.numNodes();
            const Vec2d p0 = cap.nodePosition(e);
            return p0 + minImage(cap.nodePosition((e + 1) % N) - p0) * lay.t[a.site];
        }
        case AnchorKind::Wall: return wall_sites_[a.index].at(a.site);
        case AnchorKind::Obstacle: return obstacle_sites_.at(a.index).at(a.site);
    }
    return {0.0, 0.0};
}

uint64_t AdhesionModel::anchorCode(const Anchor& a) {
    // kind (2 bits) | index (22 bits) | site (24 bits)
    return (static_cast<uint64_t>(a.kind) << 46) |
           (static_cast<uint64_t>(a.index & 0x3FFFFF) << 24) |
           static_cast<uint64_t>(a.site & 0xFFFFFF);
}

uint64_t AdhesionModel::pairKey(const Anchor& a, const Anchor& b) {
    uint64_t ka = anchorCode(a), kb = anchorCode(b);
    if (ka > kb) std::swap(ka, kb);
    // 48-bit codes; mix into one 64-bit key (collisions are harmless for
    // correctness only if improbable: use a strong mix).
    uint64_t h = ka * 0x9E3779B97F4A7C15ull;
    h ^= kb + 0x7F4A7C159E3779B9ull + (h << 6) + (h >> 2);
    return h;
}

void AdhesionModel::rebuildOccupancy() {
    for (auto& v : rec_occ_) std::fill(v.begin(), v.end(), 0);
    for (int w = 0; w < 2; ++w) std::fill(wall_occ_[w].begin(), wall_occ_[w].end(), 0);
    for (auto& v : obstacle_occ_) std::fill(v.begin(), v.end(), 0);
    bond_keys_.clear();
    auto bump = [&](const Anchor& a) {
        switch (a.kind) {
            case AnchorKind::Capsule:
                if (a.index < static_cast<int>(rec_occ_.size()) && a.site < static_cast<int>(rec_occ_[a.index].size()))
                    rec_occ_[a.index][a.site]++;
                break;
            case AnchorKind::Wall:
                if (a.site < static_cast<int>(wall_occ_[a.index].size())) wall_occ_[a.index][a.site]++;
                break;
            case AnchorKind::Obstacle:
                if (a.index < static_cast<int>(obstacle_occ_.size()) && a.site < static_cast<int>(obstacle_occ_[a.index].size()))
                    obstacle_occ_[a.index][a.site]++;
                break;
        }
    };
    for (const auto& b : bonds_) { bump(b.a); bump(b.b); bond_keys_.insert(pairKey(b.a, b.b)); }
}

void AdhesionModel::refreshLegacyFields(const CapsuleSystem& capsules) {
    for (auto& b : bonds_) {
        auto nearestNode = [&](const Anchor& a) {
            const auto& lay = layouts_[a.index];
            const int N = capsules[a.index].numNodes();
            const int e = lay.edge[a.site];
            return (lay.t[a.site] < 0.5) ? e : (e + 1) % N;
        };
        b.capsule_i = b.a.index;
        b.node_i = nearestNode(b.a);
        switch (b.b.kind) {
            case AnchorKind::Capsule:  b.capsule_j = b.b.index; b.node_j = nearestNode(b.b); break;
            case AnchorKind::Wall:     b.capsule_j = (b.b.index == 0) ? -1 : -2; b.node_j = b.b.site; break;
            case AnchorKind::Obstacle: b.capsule_j = -3 - b.b.index; b.node_j = b.b.site; break;
        }
    }
}

void AdhesionModel::syncAfterExternalChange(const CapsuleSystem& capsules, Real y_bottom,
                                            Real y_top, int periodic_nx, int nx) {
    setGeometry(y_bottom, y_top, periodic_nx, nx);
    ensureLayouts(capsules);
    rebuildOccupancy();
    refreshLegacyFields(capsules);
}

// ── kinetics ────────────────────────────────────────────────────────

Real AdhesionModel::kBondFor(const Bond& b) const {
    switch (b.b.kind) {
        case AnchorKind::Capsule:  return params_.k_bond;
        case AnchorKind::Wall:     return params_.wall_k_bond;
        case AnchorKind::Obstacle: return params_.obstacle_k_bond >= 0.0 ? params_.obstacle_k_bond : params_.wall_k_bond;
    }
    return params_.k_bond;
}

Real AdhesionModel::kOffFor(const Bond& b, Real F) const {
    const bool surface = (b.b.kind != AnchorKind::Capsule);
    if (params_.use_catch_slip) {
        // k_off(F) = k_c exp(-F/F_c) + k_s exp(F/F_s)   (two-pathway catch-slip,
        // Pereverzev et al., Biophys. J. 89, 1446 (2005)).
        Real kc = params_.k_off_catch, ks = params_.k_off_slip;
        if (surface) {
            if (params_.wall_k_off_catch >= 0.0) kc = params_.wall_k_off_catch;
            if (params_.wall_k_off_slip  >= 0.0) ks = params_.wall_k_off_slip;
        }
        return kc * std::exp(-F / params_.F_catch) + ks * std::exp(F / params_.F_slip);
    }
    Real k0 = params_.k_off;
    if (b.b.kind == AnchorKind::Wall) k0 = params_.wall_k_off;
    if (b.b.kind == AnchorKind::Obstacle)
        k0 = params_.obstacle_k_off >= 0.0 ? params_.obstacle_k_off : params_.wall_k_off;
    return k0 * std::exp(F / params_.F_crit);   // Bell (1978)
}

void AdhesionModel::update(CapsuleSystem& capsules, Real dt, Real y_bottom, Real y_top,
                           int periodic_nx, int nx) {
    setGeometry(y_bottom, y_top, periodic_nx, nx);
    ensureLayouts(capsules);
    computeReceptorPositions(capsules);

    tryBreakBonds(dt);
    rebuildOccupancy();
    tryFormBonds(capsules, dt);
    computeBondForces(capsules);
    refreshLegacyFields(capsules);
    detectClusters(capsules.numCapsules());
}

void AdhesionModel::tryBreakBonds(Real dt) {
    std::uniform_real_distribution<Real> U(0.0, 1.0);
    // Deterministic order; one draw per bond.
    std::vector<Bond> kept;
    kept.reserve(bonds_.size());
    for (const auto& b : bonds_) {
        const Real F = params_.tension_only ? std::max(b.current_force, Real(0)) : std::abs(b.current_force);
        const Real p_off = 1.0 - std::exp(-kOffFor(b, F) * dt);
        if (U(rng_) >= p_off) kept.push_back(b);
    }
    bonds_.swap(kept);
}

void AdhesionModel::tryFormBonds(const CapsuleSystem& capsules, Real dt) {
    const int ncaps = capsules.numCapsules();
    const Real d_on = params_.d_bond;
    const Real d_on2 = d_on * d_on;
    std::uniform_real_distribution<Real> U(0.0, 1.0);

    const bool cellcell = !params_.adhesion_matrix.empty() && params_.k_on > 0.0;
    const Real k_wall = params_.wall_adhesion ? params_.wall_k_on : 0.0;
    const Real k_obs  = params_.obstacle_adhesion
        ? (params_.obstacle_k_on >= 0.0 ? params_.obstacle_k_on : params_.wall_k_on) : 0.0;

    // Grid of all receptors (cell-cell search) and of obstacle ligands.
    PointGrid rgrid, ogrid;
    if (cellcell) {
        std::vector<PointGrid::Ref> pts;
        for (int c = 0; c < ncaps; ++c)
            for (int r = 0; r < static_cast<int>(rec_pos_[c].size()); ++r)
                pts.push_back({c, r, rec_pos_[c][r]});
        rgrid.build(pts, d_on, Lx_);
    }
    if (k_obs > 0.0) {
        std::vector<PointGrid::Ref> pts;
        for (int k = 0; k < static_cast<int>(obstacle_sites_.size()); ++k)
            for (int s = 0; s < static_cast<int>(obstacle_sites_[k].size()); ++s)
                pts.push_back({k, s, obstacle_sites_[k][s]});
        ogrid.build(pts, d_on, Lx_);
    }

    const int maxR = params_.max_bonds_per_receptor;
    const int maxL = params_.max_bonds_per_ligand;
    const Real wall_s = (wall_sites_[0].size() > 1) ? (wall_sites_[0][1].x - wall_sites_[0][0].x)
                                                    : std::max(params_.wall_receptor_spacing, Real(1e-6));

    for (int ci = 0; ci < ncaps; ++ci) {
        const int type_i = capsules[ci].getType();
        const bool wall_ok = (k_wall > 0.0) && typeMayBindWall(type_i) && !wall_sites_[0].empty();
        for (int r = 0; r < static_cast<int>(rec_pos_[ci].size()); ++r) {
            if (rec_occ_[ci][r] >= maxR) continue;
            const Vec2d p = rec_pos_[ci][r];
            const Anchor self{AnchorKind::Capsule, ci, r};

            // Nearest free partner of each kind within d_on.
            Anchor best[3]; Real bestd2[3] = {d_on2, d_on2, d_on2}; bool have[3] = {false, false, false};
            if (cellcell) {
                rgrid.forNeighbours(p, [&](const PointGrid::Ref& q) {
                    if (q.owner <= ci) return;  // each capsule pair attempted once (from the lower index)
                    if (!canBond(type_i, capsules[q.owner].getType())) return;
                    if (rec_occ_[q.owner][q.site] >= maxR) return;
                    const Real d2 = minImage(q.p - p).norm2();
                    const Anchor cand{AnchorKind::Capsule, q.owner, q.site};
                    if (d2 < bestd2[0] && !bond_keys_.count(pairKey(self, cand))) {
                        bestd2[0] = d2; best[0] = cand; have[0] = true;
                    }
                });
            }
            if (wall_ok) {
                const int n = static_cast<int>(wall_sites_[0].size());
                for (int w = 0; w < 2; ++w) {
                    const Real dy = wall_sites_[w][0].y - p.y;
                    if (dy * dy >= d_on2) continue;
                    const int k0 = static_cast<int>(std::floor(p.x / wall_s - 0.5));
                    const int span = static_cast<int>(std::ceil(d_on / wall_s)) + 1;
                    for (int k = k0 - span; k <= k0 + span + 1; ++k) {
                        int kk = k;
                        if (Lx_ > 0.0) kk = (k % n + n) % n;
                        else if (k < 0 || k >= n) continue;
                        if (wall_occ_[w][kk] >= maxL) continue;
                        const Real d2 = minImage(wall_sites_[w][kk] - p).norm2();
                        const Anchor cand{AnchorKind::Wall, w, kk};
                        if (d2 < bestd2[1] && !bond_keys_.count(pairKey(self, cand))) {
                            bestd2[1] = d2; best[1] = cand; have[1] = true;
                        }
                    }
                }
            }
            if (k_obs > 0.0) {
                ogrid.forNeighbours(p, [&](const PointGrid::Ref& q) {
                    if (obstacle_occ_[q.owner][q.site] >= maxL) return;
                    const Real d2 = minImage(q.p - p).norm2();
                    const Anchor cand{AnchorKind::Obstacle, q.owner, q.site};
                    if (d2 < bestd2[2] && !bond_keys_.count(pairKey(self, cand))) {
                        bestd2[2] = d2; best[2] = cand; have[2] = true;
                    }
                });
            }
            const Real rates[3] = {have[0] ? params_.k_on : 0.0, have[1] ? k_wall : 0.0, have[2] ? k_obs : 0.0};
            const Real K = rates[0] + rates[1] + rates[2];
            if (K <= 0.0) continue;
            // Competing first-order channels: P(any) = 1 - exp(-K dt),
            // channel chosen with probability k_c / K.
            if (U(rng_) >= 1.0 - std::exp(-K * dt)) continue;
            int ch = 0;
            if ((rates[0] > 0) + (rates[1] > 0) + (rates[2] > 0) > 1) {
                const Real u = U(rng_) * K;
                ch = (u < rates[0]) ? 0 : (u < rates[0] + rates[1]) ? 1 : 2;
            } else {
                ch = rates[0] > 0 ? 0 : rates[1] > 0 ? 1 : 2;
            }
            Bond b;
            b.a = self;
            b.b = best[ch];
            b.rest_length = std::sqrt(bestd2[ch]);
            b.current_force = 0.0;
            bonds_.push_back(b);
            bond_keys_.insert(pairKey(b.a, b.b));
            rec_occ_[ci][r]++;
            switch (b.b.kind) {
                case AnchorKind::Capsule:  rec_occ_[b.b.index][b.b.site]++; break;
                case AnchorKind::Wall:     wall_occ_[b.b.index][b.b.site]++; break;
                case AnchorKind::Obstacle: obstacle_occ_[b.b.index][b.b.site]++; break;
            }
        }
    }
}

void AdhesionModel::applyAnchorForce(CapsuleSystem& capsules, const Anchor& a, const Vec2d& F) {
    if (a.kind != AnchorKind::Capsule) return;   // walls and obstacles are fixed
    Capsule& cap = capsules[a.index];
    const auto& lay = layouts_[a.index];
    const int e = lay.edge[a.site];
    const Real t = lay.t[a.site];
    // Quasi-2D: F is the 3D bond force; the lattice gets F / D. The kinetics
    // use Bond::current_force, which stays the undivided force.
    const Vec2d Fl = cap.q2dActive() ? F * cap.externalForceScale() : F;
    auto& f = cap.forces();
    f[e] += Fl * (1.0 - t);
    f[(e + 1) % cap.numNodes()] += Fl * t;
}

void AdhesionModel::computeBondForces(CapsuleSystem& capsules) {
    for (auto& bond : bonds_) {
        const Vec2d pa = anchorPosition(capsules, bond.a);
        const Vec2d pb = anchorPosition(capsules, bond.b);
        const Vec2d d = minImage(pb - pa);
        const Real L = d.norm();
        if (L < 1e-15) { bond.current_force = 0.0; continue; }
        Real F_mag = kBondFor(bond) * (L - bond.rest_length);
        if (params_.tension_only && F_mag < 0.0) F_mag = 0.0;   // ligands do not push
        bond.current_force = F_mag;
        const Vec2d F = (d / L) * F_mag;   // pulls a toward b
        applyAnchorForce(capsules, bond.a, F);
        applyAnchorForce(capsules, bond.b, F * -1.0);
    }
}

int AdhesionModel::getBondsForCapsule(int capsule_id) const {
    int count = 0;
    for (const auto& b : bonds_) {
        const bool ai = b.a.kind == AnchorKind::Capsule && b.a.index == capsule_id;
        const bool bi = b.b.kind == AnchorKind::Capsule && b.b.index == capsule_id;
        if (ai || bi) count++;
    }
    return count;
}

int AdhesionModel::find(int x) {
    while (parent_[x] != x) { parent_[x] = parent_[parent_[x]]; x = parent_[x]; }
    return x;
}

void AdhesionModel::unite(int x, int y) {
    const int rx = find(x), ry = find(y);
    if (rx != ry) parent_[rx] = ry;
}

void AdhesionModel::detectClusters(int ncaps) {
    parent_.resize(ncaps);
    for (int i = 0; i < ncaps; ++i) parent_[i] = i;
    for (const auto& b : bonds_) {
        if (b.b.kind == AnchorKind::Capsule && b.a.index < ncaps && b.b.index < ncaps)
            unite(b.a.index, b.b.index);
    }
    cluster_ids_.assign(ncaps, 0);
    std::vector<int> root_to_cluster(ncaps, -1);
    num_clusters_ = 0;
    for (int i = 0; i < ncaps; ++i) {
        const int root = find(i);
        if (root_to_cluster[root] < 0) root_to_cluster[root] = num_clusters_++;
        cluster_ids_[i] = root_to_cluster[root];
    }
    cluster_sizes_.assign(num_clusters_, 0);
    for (int i = 0; i < ncaps; ++i) cluster_sizes_[cluster_ids_[i]]++;
}

} // namespace softflow
