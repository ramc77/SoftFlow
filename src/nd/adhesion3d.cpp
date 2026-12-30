#include "adhesion3d.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace softflow::nd {

namespace {
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Real dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
}  // namespace

void Adhesion3D::addMembrane(int capsule, const Membrane3D& m) {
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
            Receptor r{capsule, static_cast<int>(t), {1.0 - r1 - r2, r1, r2}};
            rec_.push_back(r);
            rec_bond_.push_back(-1);
        }
    }
}

void Adhesion3D::setWalls(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                          const std::array<V3, 6>& wall_velocity) {
    lig_.clear(); lig_face_.clear(); lig_bond_.clear();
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
                lig_.push_back(q);
                lig_face_.push_back(face);
                lig_bond_.push_back(-1);
            }
    }
}

V3 Adhesion3D::receptorPosition(const std::vector<Membrane3D>& caps, int r) const {
    const Receptor& R = rec_[static_cast<size_t>(r)];
    const auto& m = caps[static_cast<size_t>(R.capsule)];
    const auto& tri = m.faces()[static_cast<size_t>(R.tri)];
    const auto& x = m.positions();
    V3 p{0, 0, 0};
    for (int k = 0; k < 3; ++k)
        for (int a = 0; a < 3; ++a) p[static_cast<size_t>(a)] += R.w[k] * x[static_cast<size_t>(tri[static_cast<size_t>(k)])][static_cast<size_t>(a)];
    return p;
}

Real Adhesion3D::koff(Real F, bool wall) const {
    if (p_.use_catch_slip)
        return p_.k_off_catch * std::exp(-F / p_.F_catch) + p_.k_off_slip * std::exp(F / p_.F_slip);
    return (wall ? p_.wall_k_off : p_.k_off) * std::exp(F / p_.F_crit);   // Bell (1978)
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
    // Ligands move with their walls.
    for (size_t l = 0; l < lig_.size(); ++l)
        for (int a = 0; a < 3; ++a) lig_[l][static_cast<size_t>(a)] += wv_[static_cast<size_t>(lig_face_[l])][static_cast<size_t>(a)] * dt;
    auto wrap = [&](V3 d) {   // nearest periodic image
        for (int a = 0; a < 3; ++a)
            if (periodic[static_cast<size_t>(a)] && n[static_cast<size_t>(a)] > 1) {
                const Real L = static_cast<Real>(n[static_cast<size_t>(a)]);
                d[static_cast<size_t>(a)] -= L * std::round(d[static_cast<size_t>(a)] / L);
            }
        return d;
    };
    auto partnerPos = [&](const Bond& b) { return b.ligand >= 0 ? lig_[static_cast<size_t>(b.ligand)] : rp[static_cast<size_t>(b.partner_receptor)]; };
    auto tension = [&](const Bond& b, V3* dir) {
        V3 d = wrap(sub(partnerPos(b), rp[static_cast<size_t>(b.receptor)]));
        const Real L = std::sqrt(dot(d, d));
        if (dir) *dir = L > 1e-12 ? V3{d[0] / L, d[1] / L, d[2] / L} : V3{0, 0, 0};
        const Real k = b.ligand >= 0 ? p_.wall_k_bond : p_.k_bond;
        Real T = k * (L - b.rest_length);
        if (p_.tension_only && T < 0.0) T = 0.0;
        return T;
    };
    // 1. Break.
    std::vector<Bond> kept;
    kept.reserve(bonds_.size());
    for (auto& b : bonds_) {
        const Real T = tension(b, nullptr);
        const Real pb = 1.0 - std::exp(-koff(std::max<Real>(T, 0.0), b.ligand >= 0) * dt);
        if (U(rng_) < pb) {
            rec_bond_[static_cast<size_t>(b.receptor)] = -1;
            if (b.partner_receptor >= 0) rec_bond_[static_cast<size_t>(b.partner_receptor)] = -1;
            if (b.ligand >= 0) lig_bond_[static_cast<size_t>(b.ligand)] = -1;
        } else {
            kept.push_back(b);
        }
    }
    bonds_.swap(kept);
    for (size_t i = 0; i < bonds_.size(); ++i) {
        rec_bond_[static_cast<size_t>(bonds_[i].receptor)] = static_cast<int>(i);
        if (bonds_[i].partner_receptor >= 0) rec_bond_[static_cast<size_t>(bonds_[i].partner_receptor)] = static_cast<int>(i);
        if (bonds_[i].ligand >= 0) lig_bond_[static_cast<size_t>(bonds_[i].ligand)] = static_cast<int>(i);
    }
    // 2. Form: each free receptor, in random order, binds its nearest free
    // partner within d_bond (found through a grid of cell size d_bond).
    const Real h = p_.d_bond;
    auto cellOf = [&](const V3& q) {
        std::array<long, 3> c;
        for (int k = 0; k < 3; ++k) c[static_cast<size_t>(k)] = static_cast<long>(std::floor((q[static_cast<size_t>(k)] + 0.5) / h));
        return c;
    };
    std::array<long, 3> nc;
    for (int k = 0; k < 3; ++k) nc[static_cast<size_t>(k)] = std::max<long>(1, static_cast<long>(std::ceil(static_cast<Real>(n[static_cast<size_t>(k)]) / h)) + 2);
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
    std::unordered_map<long, std::vector<int>> lgrid, rgrid;
    for (size_t l = 0; l < lig_.size(); ++l) if (lig_bond_[l] < 0) lgrid[key(cellOf(lig_[l]))].push_back(static_cast<int>(l));
    if (p_.cell_cell)
        for (size_t q = 0; q < nr; ++q) if (rec_bond_[q] < 0) rgrid[key(cellOf(rp[q]))].push_back(static_cast<int>(q));
    std::vector<size_t> order(nr);
    for (size_t r = 0; r < nr; ++r) order[r] = r;
    std::shuffle(order.begin(), order.end(), rng_);
    const Real d2max = p_.d_bond * p_.d_bond;
    for (size_t r : order) {
        if (rec_bond_[r] >= 0) continue;
        Real best = d2max; int bl = -1, br = -1;
        const auto c0 = cellOf(rp[r]);
        for (long dx = -1; dx <= 1; ++dx)
            for (long dy = -1; dy <= 1; ++dy)
                for (long dz = -1; dz <= 1; ++dz) {
                    const long kk = key({c0[0] + dx, c0[1] + dy, c0[2] + dz});
                    if (auto it = lgrid.find(kk); it != lgrid.end())
                        for (int l : it->second) {
                            if (lig_bond_[static_cast<size_t>(l)] >= 0) continue;
                            const V3 d = wrap(sub(lig_[static_cast<size_t>(l)], rp[r]));
                            const Real d2 = dot(d, d);
                            if (d2 < best) { best = d2; bl = l; br = -1; }
                        }
                    if (auto it = rgrid.find(kk); it != rgrid.end())
                        for (int q : it->second) {
                            const size_t qq = static_cast<size_t>(q);
                            if (qq == r || rec_bond_[qq] >= 0 || rec_[qq].capsule == rec_[r].capsule) continue;
                            const V3 d = wrap(sub(rp[qq], rp[r]));
                            const Real d2 = dot(d, d);
                            if (d2 < best) { best = d2; br = q; bl = -1; }
                        }
                }
        if (bl < 0 && br < 0) continue;
        const Real kon = bl >= 0 ? p_.wall_k_on : p_.k_on;
        if (U(rng_) >= 1.0 - std::exp(-kon * dt)) continue;
        Bond b;
        b.receptor = static_cast<int>(r);
        b.ligand = bl;
        b.partner_receptor = br;
        b.rest_length = std::sqrt(best);
        bonds_.push_back(b);
        const int id = static_cast<int>(bonds_.size()) - 1;
        rec_bond_[r] = id;
        if (br >= 0) rec_bond_[static_cast<size_t>(br)] = id;
        if (bl >= 0) lig_bond_[static_cast<size_t>(bl)] = id;
    }
    // 3. Forces: receptor pulled toward its partner, reaction on the partner.
    auto spread = [&](int r, const V3& f) {
        const Receptor& R = rec_[static_cast<size_t>(r)];
        const auto& tri = caps[static_cast<size_t>(R.capsule)].faces()[static_cast<size_t>(R.tri)];
        auto& Fc = F[static_cast<size_t>(R.capsule)];
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a) Fc[static_cast<size_t>(tri[static_cast<size_t>(k)])][static_cast<size_t>(a)] += R.w[k] * f[static_cast<size_t>(a)];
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

}  // namespace softflow::nd
