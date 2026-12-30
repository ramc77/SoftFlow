#include "adhesion3d.h"

#include "checkpoint_io.h"
#include <sstream>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace softflow::nd {

namespace {
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Real dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
}  // namespace

Adhesion3D::Adhesion3D(const AdhesionParams3D& p) : p_(p), rng_(p.seed) {
    if (p_.max_bonds_per_receptor < 1 || p_.max_bonds_per_ligand < 1)
        throw std::invalid_argument("adhesion: max_bonds_per_receptor and max_bonds_per_ligand must be >= 1");
}

void Adhesion3D::addMembrane(int capsule, const Membrane3D& m, int type) {
    if (static_cast<int>(cap_type_.size()) <= capsule) cap_type_.resize(static_cast<size_t>(capsule) + 1, 0);
    cap_type_[static_cast<size_t>(capsule)] = type;
    const auto& x = m.positions();
    const auto& f = m.faces();
    std::uniform_real_distribution<Real> U(0.0, 1.0);
    const Real per = 1.0 / (p_.receptor_spacing * p_.receptor_spacing);   // receptors per unit area
    Real carry = 0.0;   // area not yet given a receptor, carried from face to face
    for (size_t t = 0; t < f.size(); ++t) {
        const V3 c = cross(sub(x[f[t][1]], x[f[t][0]]), sub(x[f[t][2]], x[f[t][0]]));
        carry += 0.5 * std::sqrt(dot(c, c)) * per;
        while (carry >= 1.0) {
            carry -= 1.0;
            Real r1 = U(rng_), r2 = U(rng_);
            if (r1 + r2 > 1.0) { r1 = 1.0 - r1; r2 = 1.0 - r2; }   // uniform in the triangle
            rec_.push_back(Receptor{capsule, static_cast<int>(t), {1.0 - r1 - r2, r1, r2}});
            rec_bonds_.emplace_back();
        }
    }
}

void Adhesion3D::setWalls(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                          const std::array<V3, 6>& wall_velocity) {
    if (!bonds_.empty()) throw std::logic_error("adhesion: set the walls before the first step");
    lig_.erase(std::remove_if(lig_.begin(), lig_.end(), [](const Ligand& l) { return l.kind == WALL; }), lig_.end());
    wv_ = wall_velocity;
    if (!p_.wall_adhesion) return;
    const Real s = p_.wall_ligand_spacing;
    for (int face = 0; face < 6; ++face) {
        if (!wall[static_cast<size_t>(face)]) continue;
        const int a = face / 2;
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        const Real pos = (face % 2 == 0) ? -0.5 : static_cast<Real>(n[static_cast<size_t>(a)]) - 0.5;
        const int nb = std::max<int>(1, static_cast<int>(std::floor(n[static_cast<size_t>(b)] / s)));
        const int ncc = std::max<int>(1, static_cast<int>(std::floor(n[static_cast<size_t>(c)] / s)));
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < ncc; ++j) {
                V3 q{};
                q[static_cast<size_t>(a)] = pos;
                q[static_cast<size_t>(b)] = -0.5 + (i + 0.5) * n[static_cast<size_t>(b)] / nb;
                q[static_cast<size_t>(c)] = -0.5 + (j + 0.5) * n[static_cast<size_t>(c)] / ncc;
                lig_.push_back(Ligand{q, WALL, face});
            }
    }
}

void Adhesion3D::addLigands(const std::vector<V3>& x) {
    if (!bonds_.empty()) throw std::logic_error("adhesion: add ligands before the first step");
    for (const auto& q : x) lig_.push_back(Ligand{q, OBSTACLE, -1});
}

V3 Adhesion3D::receptorPosition(const std::vector<Membrane3D>& caps, int r) const {
    const Receptor& R = rec_[static_cast<size_t>(r)];
    const auto& m = caps[static_cast<size_t>(R.capsule)];
    const auto& tri = m.faces()[static_cast<size_t>(R.tri)];
    const auto& x = m.positions();
    V3 p{0, 0, 0};
    for (int k = 0; k < 3; ++k)
        for (int a = 0; a < 3; ++a)
            p[static_cast<size_t>(a)] += R.w[k] * x[static_cast<size_t>(tri[static_cast<size_t>(k)])][static_cast<size_t>(a)];
    return p;
}

Real Adhesion3D::kon(int kind) const {
    if (kind == CELL) return p_.k_on;
    if (kind == WALL) return p_.wall_k_on;
    return p_.obstacle_k_on >= 0.0 ? p_.obstacle_k_on : p_.wall_k_on;
}

Real Adhesion3D::kbond(int kind) const {
    if (kind == CELL) return p_.k_bond;
    if (kind == WALL) return p_.wall_k_bond;
    return p_.obstacle_k_bond >= 0.0 ? p_.obstacle_k_bond : p_.wall_k_bond;
}

Real Adhesion3D::koff(Real F, int kind) const {
    if (p_.use_catch_slip) {
        // k_off(F) = k_c exp(-F/F_c) + k_s exp(F/F_s) (Pereverzev et al. 2005)
        Real kc = p_.k_off_catch, ks = p_.k_off_slip;
        if (kind != CELL) {
            if (p_.wall_k_off_catch >= 0.0) kc = p_.wall_k_off_catch;
            if (p_.wall_k_off_slip >= 0.0) ks = p_.wall_k_off_slip;
        }
        return kc * std::exp(-F / p_.F_catch) + ks * std::exp(F / p_.F_slip);
    }
    Real k0 = p_.k_off;
    if (kind == WALL) k0 = p_.wall_k_off;
    if (kind == OBSTACLE) k0 = p_.obstacle_k_off >= 0.0 ? p_.obstacle_k_off : p_.wall_k_off;
    return k0 * std::exp(F / p_.F_crit);   // Bell (1978)
}

bool Adhesion3D::pairAllowed(int ca, int cb) const {
    if (p_.pair_allowed.empty()) return true;
    const int ta = cap_type_[static_cast<size_t>(ca)], tb = cap_type_[static_cast<size_t>(cb)];
    if (ta < 0 || tb < 0 || ta >= static_cast<int>(p_.pair_allowed.size())) return false;
    const auto& row = p_.pair_allowed[static_cast<size_t>(ta)];
    return tb < static_cast<int>(row.size()) && row[static_cast<size_t>(tb)] != 0;
}

bool Adhesion3D::wallAllowed(int c) const {
    if (p_.wall_types.empty()) return true;
    return std::find(p_.wall_types.begin(), p_.wall_types.end(), cap_type_[static_cast<size_t>(c)]) != p_.wall_types.end();
}

int Adhesion3D::numBonds(int capsule) const {
    int c = 0;
    for (const auto& b : bonds_) {
        if (rec_[static_cast<size_t>(b.receptor)].capsule == capsule) ++c;
        else if (b.partner_receptor >= 0 && rec_[static_cast<size_t>(b.partner_receptor)].capsule == capsule) ++c;
    }
    return c;
}

void Adhesion3D::step(const std::vector<Membrane3D>& caps, std::vector<std::vector<V3>>& F,
                      const std::array<Index, 3>& n, const std::array<bool, 3>& periodic, Real dt) {
    if (!p_.enabled || rec_.empty()) return;
    std::uniform_real_distribution<Real> U(0.0, 1.0);
    const size_t nr = rec_.size();
    std::vector<V3> rp(nr);
    for (size_t r = 0; r < nr; ++r) rp[r] = receptorPosition(caps, static_cast<int>(r));
    // Wall ligands move with their walls.
    for (auto& l : lig_)
        if (l.kind == WALL)
            for (int a = 0; a < 3; ++a) l.x[static_cast<size_t>(a)] += wv_[static_cast<size_t>(l.face)][static_cast<size_t>(a)] * dt;
    auto wrap = [&](V3 d) {   // nearest periodic image
        for (int a = 0; a < 3; ++a)
            if (periodic[static_cast<size_t>(a)] && n[static_cast<size_t>(a)] > 1) {
                const Real L = static_cast<Real>(n[static_cast<size_t>(a)]);
                d[static_cast<size_t>(a)] -= L * std::round(d[static_cast<size_t>(a)] / L);
            }
        return d;
    };
    auto partnerPos = [&](const Bond& b) {
        return b.ligand >= 0 ? lig_[static_cast<size_t>(b.ligand)].x : rp[static_cast<size_t>(b.partner_receptor)];
    };
    auto tension = [&](const Bond& b, V3* dir) {
        V3 d = wrap(sub(partnerPos(b), rp[static_cast<size_t>(b.receptor)]));
        const Real L = std::sqrt(dot(d, d));
        if (dir) *dir = L > 1e-12 ? V3{d[0] / L, d[1] / L, d[2] / L} : V3{0, 0, 0};
        Real T = kbond(bondKind(b)) * (L - b.rest_length);
        if (p_.tension_only && T < 0.0) T = 0.0;
        return T;
    };
    // 1. Break.
    std::vector<Bond> kept;
    kept.reserve(bonds_.size());
    for (auto& b : bonds_) {
        const Real T = tension(b, nullptr);
        const Real pb = 1.0 - std::exp(-koff(std::max<Real>(T, 0.0), bondKind(b)) * dt);
        if (U(rng_) >= pb) kept.push_back(b);
    }
    bonds_.swap(kept);
    for (auto& v : rec_bonds_) v.clear();
    for (auto& l : lig_) l.nb = 0;
    for (size_t i = 0; i < bonds_.size(); ++i) {
        rec_bonds_[static_cast<size_t>(bonds_[i].receptor)].push_back(static_cast<int>(i));
        if (bonds_[i].partner_receptor >= 0)
            rec_bonds_[static_cast<size_t>(bonds_[i].partner_receptor)].push_back(static_cast<int>(i));
        if (bonds_[i].ligand >= 0) ++lig_[static_cast<size_t>(bonds_[i].ligand)].nb;
    }
    const int maxr = p_.max_bonds_per_receptor, maxl = p_.max_bonds_per_ligand;
    auto bondedTo = [&](size_t r, int partner_rec, int ligand) {
        for (int id : rec_bonds_[r]) {
            const Bond& b = bonds_[static_cast<size_t>(id)];
            if (ligand >= 0 && b.ligand == ligand) return true;
            if (partner_rec >= 0 && (b.partner_receptor == partner_rec || b.receptor == partner_rec)) return true;
        }
        return false;
    };
    // 2. Form, through a grid of cell size d_bond.
    const Real h = p_.d_bond;
    auto cellOf = [&](const V3& q) {
        std::array<long, 3> c;
        for (int k = 0; k < 3; ++k)
            c[static_cast<size_t>(k)] = static_cast<long>(std::floor((q[static_cast<size_t>(k)] + 0.5) / h));
        return c;
    };
    std::array<long, 3> nc;
    for (int k = 0; k < 3; ++k)
        nc[static_cast<size_t>(k)] =
            std::max<long>(1, static_cast<long>(std::ceil(static_cast<Real>(n[static_cast<size_t>(k)]) / h)) + 2);
    auto key = [&](std::array<long, 3> c) {
        for (int k = 0; k < 3; ++k) {
            const long m = nc[static_cast<size_t>(k)];
            if (periodic[static_cast<size_t>(k)]) {
                const long per = static_cast<long>(std::ceil(static_cast<Real>(n[static_cast<size_t>(k)]) / h));
                c[static_cast<size_t>(k)] = ((c[static_cast<size_t>(k)] % per) + per) % per;
            } else {
                c[static_cast<size_t>(k)] = std::clamp<long>(c[static_cast<size_t>(k)] + 1, 0, m - 1);
            }
        }
        return (c[0] * nc[1] + c[1]) * nc[2] + c[2];
    };
    const bool cellcell = p_.cell_cell && p_.k_on > 0.0;
    const bool wallon = p_.wall_adhesion && kon(WALL) > 0.0;
    const bool obson = p_.obstacle_adhesion && kon(OBSTACLE) > 0.0;
    std::unordered_map<long, std::vector<int>> lgrid, rgrid;
    for (size_t l = 0; l < lig_.size(); ++l) {
        const auto& L = lig_[l];
        if (L.nb >= maxl) continue;
        if ((L.kind == WALL && wallon) || (L.kind == OBSTACLE && obson))
            lgrid[key(cellOf(L.x))].push_back(static_cast<int>(l));
    }
    if (cellcell)
        for (size_t q = 0; q < nr; ++q)
            if (static_cast<int>(rec_bonds_[q].size()) < maxr) rgrid[key(cellOf(rp[q]))].push_back(static_cast<int>(q));
    std::vector<size_t> order(nr);
    for (size_t r = 0; r < nr; ++r) order[r] = r;
    std::shuffle(order.begin(), order.end(), rng_);
    const Real d2max = p_.d_bond * p_.d_bond;
    for (size_t r : order) {
        if (static_cast<int>(rec_bonds_[r].size()) >= maxr) continue;
        const int cr = rec_[r].capsule;
        const bool wall_ok = wallon && wallAllowed(cr);
        Real best[3] = {d2max, d2max, d2max};   // nearest free partner of each kind
        int who[3] = {-1, -1, -1};
        const auto c0 = cellOf(rp[r]);
        for (long dx = -1; dx <= 1; ++dx)
            for (long dy = -1; dy <= 1; ++dy)
                for (long dz = -1; dz <= 1; ++dz) {
                    const long kk = key({c0[0] + dx, c0[1] + dy, c0[2] + dz});
                    if (auto it = lgrid.find(kk); it != lgrid.end())
                        for (int l : it->second) {
                            const auto& L = lig_[static_cast<size_t>(l)];
                            if (L.nb >= maxl || (L.kind == WALL && !wall_ok)) continue;
                            const V3 d = wrap(sub(L.x, rp[r]));
                            const Real d2 = dot(d, d);
                            if (d2 < best[L.kind] && !bondedTo(r, -1, l)) { best[L.kind] = d2; who[L.kind] = l; }
                        }
                    if (auto it = rgrid.find(kk); it != rgrid.end())
                        for (int q : it->second) {
                            const size_t qq = static_cast<size_t>(q);
                            if (qq == r || static_cast<int>(rec_bonds_[qq].size()) >= maxr) continue;
                            const int cq = rec_[qq].capsule;
                            if (cq == cr || !pairAllowed(cr, cq)) continue;
                            const V3 d = wrap(sub(rp[qq], rp[r]));
                            const Real d2 = dot(d, d);
                            if (d2 < best[CELL] && !bondedTo(r, q, -1)) { best[CELL] = d2; who[CELL] = q; }
                        }
                }
        // competing first-order channels: P(any) = 1 - exp(-K dt), then by k_on / K
        Real K = 0.0;
        for (int k = 0; k < 3; ++k) if (who[k] >= 0) K += kon(k);
        if (K <= 0.0) continue;
        if (U(rng_) >= 1.0 - std::exp(-K * dt)) continue;
        Real u = U(rng_) * K;
        int ch = -1;
        for (int k = 0; k < 3; ++k) {
            if (who[k] < 0) continue;
            ch = k;
            if (u < kon(k)) break;
            u -= kon(k);
        }
        Bond b;
        b.receptor = static_cast<int>(r);
        if (ch == CELL) b.partner_receptor = who[CELL]; else b.ligand = who[ch];
        b.rest_length = std::sqrt(best[ch]);
        bonds_.push_back(b);
        const int id = static_cast<int>(bonds_.size()) - 1;
        rec_bonds_[r].push_back(id);
        if (ch == CELL) rec_bonds_[static_cast<size_t>(who[CELL])].push_back(id);
        else ++lig_[static_cast<size_t>(who[ch])].nb;
    }
    // 3. Forces: receptor pulled toward its partner, reaction on the partner.
    auto spread = [&](int r, const V3& f) {
        const Receptor& R = rec_[static_cast<size_t>(r)];
        const auto& tri = caps[static_cast<size_t>(R.capsule)].faces()[static_cast<size_t>(R.tri)];
        auto& Fc = F[static_cast<size_t>(R.capsule)];
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a)
                Fc[static_cast<size_t>(tri[static_cast<size_t>(k)])][static_cast<size_t>(a)] += R.w[k] * f[static_cast<size_t>(a)];
    };
    for (auto& b : bonds_) {
        V3 e;
        const Real T = tension(b, &e);
        b.force = T;
        if (T == 0.0) continue;
        const V3 f{T * e[0], T * e[1], T * e[2]};
        spread(b.receptor, f);
        if (b.partner_receptor >= 0) spread(b.partner_receptor, V3{-f[0], -f[1], -f[2]});
    }
}

void Adhesion3D::save(CheckpointWriter& w) const {
    w.tag("adhesion");
    w.pod(static_cast<std::uint64_t>(rec_.size()));
    w.pod(static_cast<std::uint64_t>(lig_.size()));
    w.vec(bonds_);
    std::ostringstream rs;
    rs << rng_;
    w.str(rs.str());
}

void Adhesion3D::load(CheckpointReader& r) {
    r.tag("adhesion");
    r.expectSize(static_cast<std::int64_t>(r.pod<std::uint64_t>()), static_cast<std::int64_t>(rec_.size()), "receptors");
    r.expectSize(static_cast<std::int64_t>(r.pod<std::uint64_t>()), static_cast<std::int64_t>(lig_.size()), "ligands");
    r.vec(bonds_);
    std::istringstream rs(r.str());
    rs >> rng_;
    for (auto& v : rec_bonds_) v.clear();
    for (auto& l : lig_) l.nb = 0;
    for (size_t i = 0; i < bonds_.size(); ++i) {
        const auto& b = bonds_[i];
        if (b.receptor < 0 || static_cast<size_t>(b.receptor) >= rec_.size() ||
            b.partner_receptor >= static_cast<int>(rec_.size()) || b.ligand >= static_cast<int>(lig_.size()))
            throw std::runtime_error("checkpoint: a bond refers to a receptor or ligand this setup does not have");
        rec_bonds_[static_cast<size_t>(b.receptor)].push_back(static_cast<int>(i));
        if (b.partner_receptor >= 0) rec_bonds_[static_cast<size_t>(b.partner_receptor)].push_back(static_cast<int>(i));
        if (b.ligand >= 0) ++lig_[static_cast<size_t>(b.ligand)].nb;
    }
}

}  // namespace softflow::nd
