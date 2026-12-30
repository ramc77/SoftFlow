// SoftFlow 3.0 stage 3: triangulated membranes. See membrane3d.h.
// References:
//   Charrier, Shrivastava & Wu, J. Strain Anal. 24, 55 (1989)      linear FEM membranes
//   Krueger, Varnik & Raabe, Comput. Math. Appl. 61, 3485 (2011)     FEM capsules with LBM-IBM
//   Barthes-Biesel, Diaz & Dhenin, J. Fluid Mech. 460, 211 (2002)  neo-Hookean and Skalak laws
//   Bridson, Marino & Fedkiw, SCA 2003                              dihedral-angle gradient
//   Gompper & Kroll, J. Phys. I France 6, 1305 (1996)               k_b = 2 kappa / sqrt(3)
#include "checkpoint_io.h"
#include "membrane3d.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace softflow::nd {

namespace {

inline V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline V3 mul(Real s, const V3& a) { return {s * a[0], s * a[1], s * a[2]}; }
inline Real dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline Real norm(const V3& a) { return std::sqrt(dot(a, a)); }
inline void addTo(V3& a, const V3& b, Real s = 1.0) { a[0] += s * b[0]; a[1] += s * b[1]; a[2] += s * b[2]; }

}  // namespace

// ── mesh ────────────────────────────────────────────────────────────────

TriMesh TriMesh::icosphere(int level, Real radius, const V3& center) {
    if (level < 0 || level > 7) throw std::invalid_argument("icosphere: level must be 0 to 7");
    const Real t = (1.0 + std::sqrt(5.0)) / 2.0;
    TriMesh m;
    m.x = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
           {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    m.f = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
           {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
           {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (auto& v : m.x) v = mul(1.0 / norm(v), v);
    for (int l = 0; l < level; ++l) {
        std::map<std::pair<int, int>, int> mid;
        auto midpoint = [&](int i, int j) {
            const auto key = std::minmax(i, j);
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            V3 p = mul(0.5, add(m.x[static_cast<size_t>(i)], m.x[static_cast<size_t>(j)]));
            p = mul(1.0 / norm(p), p);
            m.x.push_back(p);
            const int k = static_cast<int>(m.x.size()) - 1;
            mid[key] = k;
            return k;
        };
        std::vector<std::array<int, 3>> nf;
        nf.reserve(m.f.size() * 4);
        for (const auto& fc : m.f) {
            const int a = midpoint(fc[0], fc[1]), b = midpoint(fc[1], fc[2]), c = midpoint(fc[2], fc[0]);
            nf.push_back({fc[0], a, c});
            nf.push_back({fc[1], b, a});
            nf.push_back({fc[2], c, b});
            nf.push_back({a, b, c});
        }
        m.f.swap(nf);
    }
    for (auto& v : m.x) v = add(center, mul(radius, v));
    m.orientOutward();
    return m;
}

TriMesh TriMesh::ellipsoid(int level, const V3& s, const V3& center) {
    TriMesh m = icosphere(level, 1.0);
    for (auto& v : m.x) v = {center[0] + s[0] * v[0], center[1] + s[1] * v[1], center[2] + s[2] * v[2]};
    return m;
}

TriMesh TriMesh::readObj(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("readObj: cannot open " + path);
    TriMesh m;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            V3 v{};
            ss >> v[0] >> v[1] >> v[2];
            m.x.push_back(v);
        } else if (tag == "f") {
            std::vector<int> idx;
            std::string tok;
            while (ss >> tok) {
                const int i = std::stoi(tok.substr(0, tok.find('/')));
                idx.push_back(i > 0 ? i - 1 : static_cast<int>(m.x.size()) + i);
            }
            for (size_t k = 1; k + 1 < idx.size(); ++k) m.f.push_back({idx[0], idx[k], idx[k + 1]});
        }
    }
    if (m.x.size() < 4 || m.f.size() < 4) throw std::runtime_error("readObj: not a closed mesh: " + path);
    m.orientOutward();
    return m;
}

namespace {

// Biconcave profile: z = h(rho) on the upper face, rho = r / R.
struct RedCellShape {
    Real R, c0, c1, c2;
    Real h(Real rho2) const {
        const Real q = std::max(0.0, 1.0 - rho2);
        return R * std::sqrt(q) * (c0 + c1 * rho2 + c2 * rho2 * rho2);
    }
    // implicit F = z^2 - h(rho)^2 = 0 and its gradient
    Real F(const V3& p, V3& g) const {
        const Real rho2 = (p[0] * p[0] + p[1] * p[1]) / (R * R);
        const Real P = c0 + c1 * rho2 + c2 * rho2 * rho2, dP = c1 + 2.0 * c2 * rho2;
        const Real q = 1.0 - rho2;
        const Real H2 = R * R * q * P * P;                            // h^2
        const Real dH2 = R * R * (-P * P + 2.0 * q * P * dP);         // d(h^2)/d(rho2)
        const Real k = 2.0 / (R * R) * dH2;                           // d(h^2)/dx = k x
        g = {-k * p[0], -k * p[1], 2.0 * p[2]};
        return p[2] * p[2] - H2;
    }
    void project(V3& p) const {
        for (int it = 0; it < 30; ++it) {
            V3 g;
            const Real f = F(p, g);
            const Real gg = dot(g, g);
            if (gg <= 0.0) break;
            p = sub(p, mul(f / gg, g));
            if (std::abs(f) < 1e-14 * R * R) break;
        }
    }
};

}  // namespace

TriMesh TriMesh::redCell(int level, Real R, const V3& center, Real c0, Real c1, Real c2) {
    TriMesh m = icosphere(level, 1.0);
    const RedCellShape S{R, c0, c1, c2};
    for (auto& v : m.x) {
        const Real rho2 = v[0] * v[0] + v[1] * v[1];
        v = {R * v[0], R * v[1], (v[2] < 0.0 ? -1.0 : 1.0) * S.h(rho2)};
    }
    // neighbours
    std::vector<std::vector<int>> nb(m.x.size());
    for (const auto& f : m.f)
        for (int i = 0; i < 3; ++i) {
            const int a = f[i], b = f[(i + 1) % 3];
            nb[static_cast<size_t>(a)].push_back(b);
            nb[static_cast<size_t>(b)].push_back(a);
        }
    for (auto& n : nb) {
        std::sort(n.begin(), n.end());
        n.erase(std::unique(n.begin(), n.end()), n.end());
    }
    // tangential smoothing: move towards the neighbour mean, then back onto the surface
    for (int it = 0; it < 200; ++it) {
        std::vector<V3> nx = m.x;
        for (size_t i = 0; i < m.x.size(); ++i) {
            V3 c{0, 0, 0};
            for (int j : nb[i]) addTo(c, m.x[static_cast<size_t>(j)]);
            c = mul(1.0 / static_cast<Real>(nb[i].size()), c);
            V3 p = add(m.x[i], mul(0.5, sub(c, m.x[i])));
            S.project(p);
            nx[i] = p;
        }
        m.x.swap(nx);
    }
    for (auto& v : m.x) v = add(v, center);
    m.orientOutward();
    return m;
}

Real TriMesh::minAngle() const {
    Real amin = 180.0;
    for (const auto& fc : f) {
        const V3* p[3] = {&x[static_cast<size_t>(fc[0])], &x[static_cast<size_t>(fc[1])], &x[static_cast<size_t>(fc[2])]};
        for (int i = 0; i < 3; ++i) {
            const V3 a = sub(*p[(i + 1) % 3], *p[i]), b = sub(*p[(i + 2) % 3], *p[i]);
            const Real c = dot(a, b) / (norm(a) * norm(b));
            amin = std::min(amin, std::acos(std::max(-1.0, std::min(1.0, c))) * 180.0 / PI);
        }
    }
    return amin;
}

Real TriMesh::volume() const {
    Real v = 0.0;
    for (const auto& fc : f)
        v += dot(x[static_cast<size_t>(fc[0])], cross(x[static_cast<size_t>(fc[1])], x[static_cast<size_t>(fc[2])]));
    return v / 6.0;
}

Real TriMesh::area() const {
    Real a = 0.0;
    for (const auto& fc : f) {
        const V3& p = x[static_cast<size_t>(fc[0])];
        a += 0.5 * norm(cross(sub(x[static_cast<size_t>(fc[1])], p), sub(x[static_cast<size_t>(fc[2])], p)));
    }
    return a;
}

void TriMesh::orientOutward() {
    if (volume() < 0.0)
        for (auto& fc : f) std::swap(fc[1], fc[2]);
}

// ── dihedral angle ──────────────────────────────────────────────────────

void Membrane3D::save(CheckpointWriter& w) const {
    w.tag("membrane");
    w.vec(x_);
    w.vec(l_prev_);
}

void Membrane3D::load(CheckpointReader& r) {
    r.tag("membrane");
    r.vec(x_, static_cast<std::int64_t>(x_.size()), "capsule vertices");
    r.vec(l_prev_);
}

Real dihedral(const V3& a, const V3& b, const V3& c, const V3& d, std::array<V3, 4>* g) {
    const V3 e = sub(b, a);
    const V3 nA = cross(e, sub(c, a));            // face (a, b, c)
    const V3 nB = cross(sub(a, b), sub(d, b));    // face (b, a, d)
    const Real le = norm(e), lA = norm(nA), lB = norm(nB);
    const V3 uA = mul(1.0 / lA, nA), uB = mul(1.0 / lB, nB);
    const Real cs = std::max(-1.0, std::min(1.0, dot(uA, uB)));
    const Real sn = norm(cross(uA, uB));
    const Real sign = dot(sub(d, a), nA) < 0.0 ? 1.0 : -1.0;   // convex: d below face A
    const Real theta = std::atan2(sign * sn, cs);
    if (g) {
        // Moving c along its face normal by dz turns face A by dz / h_c about the
        // edge; for a convex fold that flattens it, so dtheta/dc = -uA / h_c.
        const Real hc = lA / le, hd = lB / le;
        const V3 gc = mul(-1.0 / hc, uA), gd = mul(-1.0 / hd, uB);
        const Real ac = dot(sub(c, a), e) / (le * le), ad = dot(sub(d, a), e) / (le * le);
        V3 ga{0, 0, 0}, gb{0, 0, 0};
        addTo(ga, gc, -(1.0 - ac));
        addTo(ga, gd, -(1.0 - ad));
        addTo(gb, gc, -ac);
        addTo(gb, gd, -ad);
        *g = {ga, gb, gc, gd};
    }
    return theta;
}

// ── membrane ────────────────────────────────────────────────────────────

Membrane3D::Membrane3D(const TriMesh& ref, const MembraneParams3D& p) : p_(p) {
    if (!(p.Gs >= 0.0) || p.kb < 0.0 || p.kA < 0.0 || p.kV < 0.0)
        throw std::invalid_argument("Membrane3D: moduli must be >= 0");
    build(ref);
}

void Membrane3D::build(const TriMesh& ref) {
    x_ = ref.x;
    f_ = ref.f;
    Ginv_.resize(f_.size());
    A0_.resize(f_.size());
    for (size_t k = 0; k < f_.size(); ++k) {
        const V3& x1 = x_[static_cast<size_t>(f_[k][0])];
        const V3 E1 = sub(x_[static_cast<size_t>(f_[k][1])], x1), E2 = sub(x_[static_cast<size_t>(f_[k][2])], x1);
        const Real G00 = dot(E1, E1), G01 = dot(E1, E2), G11 = dot(E2, E2);
        const Real det = G00 * G11 - G01 * G01;
        if (!(det > 0.0)) throw std::invalid_argument("Membrane3D: degenerate face in the reference mesh");
        Ginv_[k] = {G11 / det, -G01 / det, G00 / det};
        A0_[k] = 0.5 * std::sqrt(det);
    }
    // edges: directed a -> b with opposite c, matched with b -> a
    std::map<std::pair<int, int>, int> opp;
    for (const auto& fc : f_)
        for (int i = 0; i < 3; ++i) opp[{fc[i], fc[(i + 1) % 3]}] = fc[(i + 2) % 3];
    edges_.clear();
    for (const auto& [key, c] : opp) {
        const auto [a, b] = key;
        if (a > b) continue;
        auto it = opp.find({b, a});
        if (it == opp.end()) throw std::invalid_argument("Membrane3D: the mesh is not closed (an edge has one face)");
        Edge ed{a, b, c, it->second, 0.0, 0.0, 0.0, 0.0};
        ed.l0 = norm(sub(x_[static_cast<size_t>(b)], x_[static_cast<size_t>(a)]));
        if (p_.law == MembraneLaw3D::SPRING_NETWORK) wlcPowCalibrate(ed.l0, p_.x0, p_.pow_m, p_.Gs, ed.kTp, ed.kp);
        if (p_.law == MembraneLaw3D::HOOKEAN) ed.kTp = 4.0 * p_.Gs / std::sqrt(3.0);   // spring constant
        ed.theta0 = dihedral(x_[static_cast<size_t>(a)], x_[static_cast<size_t>(b)], x_[static_cast<size_t>(c)],
                             x_[static_cast<size_t>(it->second)]);
        edges_.push_back(ed);
    }
    A0tot_ = area();
    V0_ = volume();
    if (!(V0_ > 0.0)) throw std::invalid_argument("Membrane3D: the mesh encloses no volume");
}

Real Membrane3D::forces(std::vector<V3>& F) const {
    F.assign(x_.size(), {0.0, 0.0, 0.0});
    Real E = 0.0;
    const Real Gs = p_.Gs;
    if (p_.law == MembraneLaw3D::SPRING_NETWORK) {
        for (const auto& ed : edges_) {
            const V3 d = sub(x_[static_cast<size_t>(ed.b)], x_[static_cast<size_t>(ed.a)]);
            const Real l = norm(d);
            Real dU;
            E += wlcPowEnergy(l, ed.l0 / p_.x0, ed.kTp, ed.kp, p_.pow_m, &dU) -
                 wlcPowEnergy(ed.l0, ed.l0 / p_.x0, ed.kTp, ed.kp, p_.pow_m);
            addTo(F[static_cast<size_t>(ed.a)], d, dU / l);
            addTo(F[static_cast<size_t>(ed.b)], d, -dU / l);
        }
    }
    if (p_.law == MembraneLaw3D::HOOKEAN) {
        for (const auto& ed : edges_) {
            const V3 d = sub(x_[static_cast<size_t>(ed.b)], x_[static_cast<size_t>(ed.a)]);
            const Real l = norm(d);
            const Real dU = ed.kTp * (l - ed.l0);
            E += 0.5 * ed.kTp * (l - ed.l0) * (l - ed.l0);
            addTo(F[static_cast<size_t>(ed.a)], d, dU / l);
            addTo(F[static_cast<size_t>(ed.b)], d, -dU / l);
        }
    }
    const bool edge_law = p_.law == MembraneLaw3D::SPRING_NETWORK || p_.law == MembraneLaw3D::HOOKEAN;
    for (size_t k = 0; k < f_.size() && !edge_law; ++k) {
        const int i1 = f_[k][0], i2 = f_[k][1], i3 = f_[k][2];
        const V3& x1 = x_[static_cast<size_t>(i1)];
        const V3 e1 = sub(x_[static_cast<size_t>(i2)], x1), e2 = sub(x_[static_cast<size_t>(i3)], x1);
        const Real g00 = dot(e1, e1), g01 = dot(e1, e2), g11 = dot(e2, e2);
        const Real detg = g00 * g11 - g01 * g01;
        const auto& Gi = Ginv_[k];
        const Real detGi = Gi[0] * Gi[2] - Gi[1] * Gi[1];
        const Real I1 = Gi[0] * g00 + 2.0 * Gi[1] * g01 + Gi[2] * g11 - 2.0;
        const Real J2 = detg * detGi;   // I2 + 1
        const Real I2 = J2 - 1.0;
        Real W, W1, W2;
        if (p_.law == MembraneLaw3D::NEO_HOOKEAN) {
            W = 0.5 * Gs * (I1 + 1.0 / J2 - 1.0);
            W1 = 0.5 * Gs;
            W2 = -0.5 * Gs / (J2 * J2);
        } else if (p_.law == MembraneLaw3D::YEOH) {
            const Real J = I1 + 1.0 / J2 - 1.0;
            const Real dWdJ = 0.5 * Gs + 3.0 * p_.C * Gs * J * J;
            W = 0.5 * Gs * J + p_.C * Gs * J * J * J;
            W1 = dWdJ;
            W2 = -dWdJ / (J2 * J2);
        } else {
            W = 0.25 * Gs * (I1 * I1 + 2.0 * I1 - 2.0 * I2 + p_.C * I2 * I2);
            W1 = 0.5 * Gs * (I1 + 1.0);
            W2 = 0.5 * Gs * (p_.C * I2 - 1.0);
        }
        E += A0_[k] * W;
        const Real gi00 = g11 / detg, gi01 = -g01 / detg, gi11 = g00 / detg;
        const Real s = A0_[k], t = W2 * J2;
        const Real S00 = s * (W1 * Gi[0] + t * gi00), S01 = s * (W1 * Gi[1] + t * gi01), S11 = s * (W1 * Gi[2] + t * gi11);
        // dE/de1 = 2 (S00 e1 + S01 e2), dE/de2 = 2 (S01 e1 + S11 e2)
        const V3 d1 = add(mul(2.0 * S00, e1), mul(2.0 * S01, e2));
        const V3 d2 = add(mul(2.0 * S01, e1), mul(2.0 * S11, e2));
        addTo(F[static_cast<size_t>(i2)], d1, -1.0);
        addTo(F[static_cast<size_t>(i3)], d2, -1.0);
        addTo(F[static_cast<size_t>(i1)], add(d1, d2));
    }
    if (p_.kb > 0.0) {
        std::array<V3, 4> g;
        for (const auto& ed : edges_) {
            const Real th = dihedral(x_[static_cast<size_t>(ed.a)], x_[static_cast<size_t>(ed.b)],
                                     x_[static_cast<size_t>(ed.c)], x_[static_cast<size_t>(ed.d)], &g);
            E += p_.kb * (1.0 - std::cos(th - ed.theta0));
            const Real dE = p_.kb * std::sin(th - ed.theta0);
            const int id[4] = {ed.a, ed.b, ed.c, ed.d};
            for (int q = 0; q < 4; ++q) addTo(F[static_cast<size_t>(id[q])], g[static_cast<size_t>(q)], -dE);
        }
    }
    if (p_.kA > 0.0 || p_.kV > 0.0) {
        const V3 c = centroid();
        Real A = 0.0, V = 0.0;
        std::vector<V3> gA(p_.kA > 0.0 ? x_.size() : 0, V3{0, 0, 0}), gV(p_.kV > 0.0 ? x_.size() : 0, V3{0, 0, 0});
        for (const auto& fc : f_) {
            const V3 p1 = sub(x_[static_cast<size_t>(fc[0])], c), p2 = sub(x_[static_cast<size_t>(fc[1])], c),
                     p3 = sub(x_[static_cast<size_t>(fc[2])], c);
            const V3 n = cross(sub(p2, p1), sub(p3, p1));
            const Real ln = norm(n);
            A += 0.5 * ln;
            V += dot(p1, cross(p2, p3)) / 6.0;
            if (!gA.empty()) {
                const V3 u = mul(1.0 / ln, n);
                addTo(gA[static_cast<size_t>(fc[0])], cross(sub(p2, p3), u), 0.5);
                addTo(gA[static_cast<size_t>(fc[1])], cross(sub(p3, p1), u), 0.5);
                addTo(gA[static_cast<size_t>(fc[2])], cross(sub(p1, p2), u), 0.5);
            }
            if (!gV.empty()) {
                addTo(gV[static_cast<size_t>(fc[0])], cross(p2, p3), 1.0 / 6.0);
                addTo(gV[static_cast<size_t>(fc[1])], cross(p3, p1), 1.0 / 6.0);
                addTo(gV[static_cast<size_t>(fc[2])], cross(p1, p2), 1.0 / 6.0);
            }
        }
        if (p_.kA > 0.0) {
            E += 0.5 * p_.kA * (A - A0tot_) * (A - A0tot_) / A0tot_;
            const Real dE = p_.kA * (A - A0tot_) / A0tot_;
            for (size_t i = 0; i < x_.size(); ++i) addTo(F[i], gA[i], -dE);
        }
        if (p_.kV > 0.0) {
            E += 0.5 * p_.kV * (V - V0_) * (V - V0_) / V0_;
            const Real dE = p_.kV * (V - V0_) / V0_;
            for (size_t i = 0; i < x_.size(); ++i) addTo(F[i], gV[i], -dE);
        }
    }
    return E;
}

Real Membrane3D::energy() const {
    std::vector<V3> F;
    return forces(F);
}

void Membrane3D::addViscousForces(std::vector<V3>& F) {
    if (!(p_.eta_m > 0.0)) return;
    const Real gamma = 4.0 * p_.eta_m / std::sqrt(3.0);
    const bool first = l_prev_.size() != edges_.size();
    if (first) l_prev_.assign(edges_.size(), 0.0);
    for (size_t e = 0; e < edges_.size(); ++e) {
        const auto& ed = edges_[e];
        const V3 d = sub(x_[static_cast<size_t>(ed.b)], x_[static_cast<size_t>(ed.a)]);
        const Real l = norm(d);
        if (!first && l > 1e-15) {
            const Real f = gamma * (l - l_prev_[e]) / l;   // stretching pulls the ends together
            addTo(F[static_cast<size_t>(ed.a)], d, f);
            addTo(F[static_cast<size_t>(ed.b)], d, -f);
        }
        l_prev_[e] = l;
    }
}

Real Membrane3D::volume() const {
    const V3 c = x_[0];
    Real v = 0.0;
    for (const auto& fc : f_)
        v += dot(sub(x_[static_cast<size_t>(fc[0])], c),
                 cross(sub(x_[static_cast<size_t>(fc[1])], c), sub(x_[static_cast<size_t>(fc[2])], c)));
    return v / 6.0;
}

Real Membrane3D::area() const {
    Real a = 0.0;
    for (const auto& fc : f_) {
        const V3& p = x_[static_cast<size_t>(fc[0])];
        a += 0.5 * norm(cross(sub(x_[static_cast<size_t>(fc[1])], p), sub(x_[static_cast<size_t>(fc[2])], p)));
    }
    return a;
}

V3 Membrane3D::centroid() const {
    const V3 o = x_[0];
    Real V = 0.0;
    V3 s{0, 0, 0};
    for (const auto& fc : f_) {
        const V3 p1 = sub(x_[static_cast<size_t>(fc[0])], o), p2 = sub(x_[static_cast<size_t>(fc[1])], o),
                 p3 = sub(x_[static_cast<size_t>(fc[2])], o);
        const Real vt = dot(p1, cross(p2, p3)) / 6.0;
        V += vt;
        addTo(s, add(add(p1, p2), p3), vt / 4.0);
    }
    return add(o, mul(1.0 / V, s));
}

std::array<Real, 9> Membrane3D::secondMoment() const {
    const V3 o = centroid();
    std::array<Real, 9> M{};
    for (const auto& fc : f_) {
        const V3 p[3] = {sub(x_[static_cast<size_t>(fc[0])], o), sub(x_[static_cast<size_t>(fc[1])], o),
                         sub(x_[static_cast<size_t>(fc[2])], o)};
        const Real vt = dot(p[0], cross(p[1], p[2])) / 6.0;
        const V3 s = add(add(p[0], p[1]), p[2]);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                Real q = s[static_cast<size_t>(i)] * s[static_cast<size_t>(j)];
                for (int k = 0; k < 3; ++k) q += p[k][static_cast<size_t>(i)] * p[k][static_cast<size_t>(j)];
                M[static_cast<size_t>(3 * i + j)] += vt / 20.0 * q;
            }
    }
    return M;
}

Real Membrane3D::taylorD(int i, int j, Real* angle) const {
    const auto M = secondMoment();
    const Real a = M[static_cast<size_t>(4 * i)], b = M[static_cast<size_t>(4 * j)],
               c = M[static_cast<size_t>(3 * i + j)];
    const Real mean = 0.5 * (a + b), dev = std::sqrt(0.25 * (a - b) * (a - b) + c * c);
    const Real L = std::sqrt(mean + dev), B = std::sqrt(std::max(0.0, mean - dev));   // common factor 5 / V cancels
    if (angle) *angle = 0.5 * std::atan2(2.0 * c, a - b);
    return (L - B) / (L + B);
}

Real wlcPowEnergy(Real l, Real lmax, Real kTp, Real kp, int m, Real* dUdl) {
    const Real x = l / lmax;
    if (!(x < 1.0)) throw std::runtime_error("spring network: an edge reached its contour length (WLC diverges)");
    // U_WLC = kBT lmax / (4p) (3x^2 - 2x^3) / (1 - x);  F_WLC = kBT/p [1/(4(1-x)^2) - 1/4 + x]
    // U_POW = kp / ((m-1) l^(m-1)) (m > 1), kp ln(1/l) (m = 1);  F_POW = -kp / l^m
    const Real Uw = kTp * lmax / 4.0 * (3.0 * x * x - 2.0 * x * x * x) / (1.0 - x);
    const Real Up = m == 1 ? -kp * std::log(l) : kp / ((m - 1) * std::pow(l, m - 1));
    if (dUdl) *dUdl = kTp * (0.25 / ((1.0 - x) * (1.0 - x)) - 0.25 + x) - kp / std::pow(l, m);
    return Uw + Up;
}

void wlcPowCalibrate(Real l0, Real x0, int m, Real mu0, Real& kTp, Real& kp) {
    const Real A = x0 / (2.0 * std::pow(1.0 - x0, 3)) - 0.25 / ((1.0 - x0) * (1.0 - x0)) + 0.25;
    const Real B = 0.25 / ((1.0 - x0) * (1.0 - x0)) - 0.25 + x0;   // F_WLC(l0) / (kBT/p)
    // Fedosov 2010 eq. 13 with l_max x0 = l0 and kp = l0^m (kBT/p) B (no force at l0):
    //   mu0 = sqrt(3) kBT/p / (4 l0) [A + (m + 1) B]
    kTp = 4.0 * l0 * mu0 / (std::sqrt(3.0) * (A + (m + 1) * B));
    kp = std::pow(l0, m) * kTp * B;
}

int relaxStatic(Membrane3D& m, const std::vector<V3>& Fext, Real ftol, int maxit,
                const std::vector<std::vector<int>>& rigid) {
    auto& x = m.positions();
    const size_t n = x.size();
    if (Fext.size() != n) throw std::invalid_argument("relaxStatic: one external force per vertex");
    std::vector<V3> F, v(n, V3{0, 0, 0});
    // FIRE parameters (Bitzek et al., PRL 97, 170201, 2006); unit mass per vertex
    Real dt = 0.02, alpha = 0.1, dtmax = 0.5;
    const Real finc = 1.1, fdec = 0.5, alpha0 = 0.1, falpha = 0.99;
    std::vector<V3> xsave = x;
    int since_neg = 0;
    // time step scaled to the stiffest term: a dimensionless start, adapted by FIRE
    auto total = [&](std::vector<V3>& out) {
        m.forces(out);
        Real fmax = 0.0;
        for (size_t i = 0; i < n; ++i) {
            addTo(out[i], Fext[i]);
        }
        for (const auto& g : rigid) {
            V3 mean{0, 0, 0};
            for (int i : g) addTo(mean, out[static_cast<size_t>(i)]);
            mean = mul(1.0 / static_cast<Real>(g.size()), mean);
            for (int i : g) out[static_cast<size_t>(i)] = mean;
        }
        for (size_t i = 0; i < n; ++i) fmax = std::max(fmax, norm(out[i]));
        return fmax;
    };
    Real fmax = total(F);
    for (int it = 0; it < maxit; ++it) {
        if (fmax < ftol) return it;
        Real P = 0.0, vv = 0.0, ff = 0.0;
        for (size_t i = 0; i < n; ++i) { P += dot(F[i], v[i]); vv += dot(v[i], v[i]); ff += dot(F[i], F[i]); }
        if (P > 0.0) {
            const Real s = std::sqrt(vv / ff);
            for (size_t i = 0; i < n; ++i) v[i] = add(mul(1.0 - alpha, v[i]), mul(alpha * s, F[i]));
            if (++since_neg > 5) { dt = std::min(dt * finc, dtmax); alpha *= falpha; }
        } else {
            since_neg = 0;
            dt *= fdec;
            alpha = alpha0;
            for (auto& w : v) w = {0, 0, 0};
        }
        for (size_t i = 0; i < n; ++i) { addTo(v[i], F[i], dt); addTo(x[i], v[i], dt); }
        const Real fprev = fmax;
        fmax = total(F);
        if (!(fmax < 1e3 * fprev + 1e-300)) {      // blew up (or NaN): step back with a smaller step
            x = xsave;
            for (auto& w : v) w = {0, 0, 0};
            dtmax *= 0.5;
            dt = 0.1 * dtmax;
            alpha = alpha0;
            fmax = total(F);
            if (dtmax < 1e-8) return -1;
            continue;
        }
        xsave = x;
    }
    return -1;
}

}  // namespace softflow::nd
