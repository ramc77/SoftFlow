// SoftFlow 3.0 stage 4: membrane contact. See contact3d.h.
// References:
//   Ericson, Real-Time Collision Detection (2005), 5.1.5   closest point on a triangle
//   Felzenszwalb & Huttenlocher, Theory Comput. 8, 415 (2012)   exact distance transform
#include "contact3d.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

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

// 1D squared distance transform of f (Felzenszwalb & Huttenlocher)
void edt1d(const std::vector<Real>& f, std::vector<Real>& d, std::vector<int>& v, std::vector<Real>& z) {
    const int n = static_cast<int>(f.size());
    const Real INF = std::numeric_limits<Real>::infinity();
    int k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (int q = 1; q < n; ++q) {
        if (f[static_cast<size_t>(q)] == INF) continue;
        while (true) {
            const int r = v[static_cast<size_t>(k)];
            if (f[static_cast<size_t>(r)] == INF) { v[static_cast<size_t>(k)] = q; z[static_cast<size_t>(k + 1)] = INF; break; }
            const Real s = ((f[static_cast<size_t>(q)] + q * q) - (f[static_cast<size_t>(r)] + r * r)) / (2.0 * (q - r));
            if (s <= z[static_cast<size_t>(k)]) {
                if (k == 0) { v[0] = q; z[1] = INF; break; }
                --k;
                continue;
            }
            ++k;
            v[static_cast<size_t>(k)] = q;
            z[static_cast<size_t>(k)] = s;
            z[static_cast<size_t>(k + 1)] = INF;
            break;
        }
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[static_cast<size_t>(k + 1)] < q) ++k;
        const int r = v[static_cast<size_t>(k)];
        d[static_cast<size_t>(q)] = f[static_cast<size_t>(r)] == INF ? INF : (q - r) * (q - r) + f[static_cast<size_t>(r)];
    }
}

}  // namespace

Real contactPressure(Real d, const ContactParams3D& p) {
    if (d >= p.r_cut) return 0.0;
    const Real dd = std::max(d, 0.25 * p.sigma);
    return p.epsilon * (std::pow(p.sigma / dd, p.power) - std::pow(p.sigma / p.r_cut, p.power));
}

V3 closestPointOnTriangle(const V3& p, const V3& a, const V3& b, const V3& c, Real w[3]) {
    const V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const Real d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { w[0] = 1; w[1] = w[2] = 0; return a; }
    const V3 bp = sub(p, b);
    const Real d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { w[1] = 1; w[0] = w[2] = 0; return b; }
    const Real vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const Real v = d1 / (d1 - d3);
        w[0] = 1 - v; w[1] = v; w[2] = 0;
        return add(a, mul(v, ab));
    }
    const V3 cp = sub(p, c);
    const Real d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { w[2] = 1; w[0] = w[1] = 0; return c; }
    const Real vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const Real t = d2 / (d2 - d6);
        w[0] = 1 - t; w[1] = 0; w[2] = t;
        return add(a, mul(t, ac));
    }
    const Real va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const Real t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        w[0] = 0; w[1] = 1 - t; w[2] = t;
        return add(b, mul(t, sub(c, b)));
    }
    const Real den = 1.0 / (va + vb + vc);
    const Real v = vb * den, t = vc * den;
    w[0] = 1 - v - t; w[1] = v; w[2] = t;
    return add(a, add(mul(v, ab), mul(t, ac)));
}

std::vector<Real> vertexAreas(const std::vector<V3>& x, const std::vector<std::array<int, 3>>& f) {
    std::vector<Real> A(x.size(), 0.0);
    for (const auto& t : f) {
        const V3& p = x[static_cast<size_t>(t[0])];
        const Real a = 0.5 * norm(cross(sub(x[static_cast<size_t>(t[1])], p), sub(x[static_cast<size_t>(t[2])], p)));
        for (int k = 0; k < 3; ++k) A[static_cast<size_t>(t[k])] += a / 3.0;
    }
    return A;
}

namespace {

// vertices of P pressed by the triangles of T (T shifted by sT); half weight
V3 oneWay(const std::vector<V3>& xP, const std::vector<Real>& aP, const std::vector<V3>& xT,
          const std::vector<std::array<int, 3>>& fT, const V3& sT, const ContactParams3D& p,
          std::vector<V3>& FP, std::vector<V3>& FT) {
    V3 total{0, 0, 0};
    // bucket T's triangles by centroid
    Real emax = 0.0;
    for (const auto& t : fT)
        for (int k = 0; k < 3; ++k)
            emax = std::max(emax, norm(sub(xT[static_cast<size_t>(t[k])], xT[static_cast<size_t>(t[(k + 1) % 3])])));
    const Real h = p.r_cut + emax;
    auto key = [h](const V3& c) {
        const long long i = static_cast<long long>(std::floor(c[0] / h)), j = static_cast<long long>(std::floor(c[1] / h)),
                        k = static_cast<long long>(std::floor(c[2] / h));
        return (i * 73856093LL) ^ (j * 19349663LL) ^ (k * 83492791LL);
    };
    auto cell = [h](Real v) { return static_cast<long long>(std::floor(v / h)); };
    // vertex normals of T, for the Phong-curved surface through its vertices
    std::vector<V3> nT(xT.size(), V3{0, 0, 0});
    for (const auto& t : fT) {
        const V3 n = cross(sub(xT[static_cast<size_t>(t[1])], xT[static_cast<size_t>(t[0])]),
                           sub(xT[static_cast<size_t>(t[2])], xT[static_cast<size_t>(t[0])]));
        for (int k = 0; k < 3; ++k) addTo(nT[static_cast<size_t>(t[k])], n);
    }
    for (auto& n : nT) { const Real l = norm(n); if (l > 0.0) n = mul(1.0 / l, n); }
    std::unordered_map<long long, std::vector<int>> grid;
    for (size_t t = 0; t < fT.size(); ++t) {
        V3 c = mul(1.0 / 3.0, add(add(xT[static_cast<size_t>(fT[t][0])], xT[static_cast<size_t>(fT[t][1])]),
                                  xT[static_cast<size_t>(fT[t][2])]));
        c = add(c, sT);
        grid[key(c)].push_back(static_cast<int>(t));
    }
    for (size_t i = 0; i < xP.size(); ++i) {
        const V3& x = xP[i];
        Real best = p.r_cut;
        int bt = -1;
        Real bw[3] = {0, 0, 0};
        V3 bq{0, 0, 0};
        const long long ci = cell(x[0]), cj = cell(x[1]), ck = cell(x[2]);
        for (long long di = -1; di <= 1; ++di)
            for (long long dj = -1; dj <= 1; ++dj)
                for (long long dk = -1; dk <= 1; ++dk) {
                    const long long kk = ((ci + di) * 73856093LL) ^ ((cj + dj) * 19349663LL) ^ ((ck + dk) * 83492791LL);
                    auto it = grid.find(kk);
                    if (it == grid.end()) continue;
                    for (int t : it->second) {
                        Real w[3];
                        const V3 q = closestPointOnTriangle(x, add(xT[static_cast<size_t>(fT[static_cast<size_t>(t)][0])], sT),
                                                            add(xT[static_cast<size_t>(fT[static_cast<size_t>(t)][1])], sT),
                                                            add(xT[static_cast<size_t>(fT[static_cast<size_t>(t)][2])], sT), w);
                        const Real d = norm(sub(x, q));
                        if (d < best) { best = d; bt = t; bq = q; bw[0] = w[0]; bw[1] = w[1]; bw[2] = w[2]; }
                    }
                }
        if (bt < 0) continue;
        // Phong tessellation (Boubekeur & Alexa 2008): the nearest point of the
        // flat triangle, lifted onto the curved surface through the vertices
        // with their normals, so a coarse mesh of a curved membrane sees about
        // the same distance as a fine one (flat triangles sag by h^2 / 8R).
        V3 ps{0, 0, 0};
        for (int k = 0; k < 3; ++k) {
            const size_t vk = static_cast<size_t>(fT[static_cast<size_t>(bt)][k]);
            const V3 xk = add(xT[vk], sT);
            const V3 proj = sub(bq, mul(dot(sub(bq, xk), nT[vk]), nT[vk]));
            addTo(ps, proj, bw[k]);
        }
        // shape factor 1/2: the Phong lift at an edge's midpoint is R theta^2 / 4,
        // twice the sag of a sphere, so half of it puts the point back on the sphere
        ps = add(mul(0.5, bq), mul(0.5, ps));
        const V3 dv = sub(x, ps);
        const Real dc = norm(dv);
        const Real pr = contactPressure(dc, p);
        if (pr == 0.0) continue;
        const V3 n = dc > 1e-12 ? mul(1.0 / dc, dv) : V3{0, 0, 1};
        const V3 f = mul(0.5 * pr * aP[i], n);
        addTo(FP[i], f);
        addTo(total, f);
        for (int k = 0; k < 3; ++k) addTo(FT[static_cast<size_t>(fT[static_cast<size_t>(bt)][k])], f, -bw[k]);
    }
    return total;
}

}  // namespace

V3 membraneContact(const Membrane3D& A, const Membrane3D& B, const V3& shift, const ContactParams3D& p,
                   std::vector<V3>& FA, std::vector<V3>& FB) {
    const auto& xa = A.positions();
    const auto& xb = B.positions();
    // bounding boxes, expanded by r_cut
    V3 la{1e300, 1e300, 1e300}, ha{-1e300, -1e300, -1e300}, lb = la, hb = ha;
    for (const auto& v : xa) for (int k = 0; k < 3; ++k) { la[k] = std::min(la[k], v[k]); ha[k] = std::max(ha[k], v[k]); }
    for (const auto& v : xb) for (int k = 0; k < 3; ++k) { lb[k] = std::min(lb[k], v[k] + shift[k]); hb[k] = std::max(hb[k], v[k] + shift[k]); }
    for (int k = 0; k < 3; ++k)
        if (la[k] > hb[k] + p.r_cut || lb[k] > ha[k] + p.r_cut) return {0, 0, 0};
    const auto aA = vertexAreas(xa, A.faces()), aB = vertexAreas(xb, B.faces());
    std::vector<V3> xbs(xb.size());
    for (size_t i = 0; i < xb.size(); ++i) xbs[i] = add(xb[i], shift);
    V3 onA = oneWay(xa, aA, xb, B.faces(), shift, p, FA, FB);
    const V3 onB = oneWay(xbs, aB, xa, A.faces(), {0, 0, 0}, p, FB, FA);
    addTo(onA, onB, -1.0);
    return onA;
}

// ── walls ───────────────────────────────────────────────────────────────

WallDistance::WallDistance(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                           const std::function<bool(Index, Index, Index)>& solid)
    : n_(n), wall_(wall) {
    const size_t N = static_cast<size_t>(n[0] * n[1] * n[2]);
    const Real INF = std::numeric_limits<Real>::infinity();
    std::vector<Real> g(N, INF);
    bool any = false;
    for (Index z = 0; z < n[2]; ++z)
        for (Index y = 0; y < n[1]; ++y)
            for (Index x = 0; x < n[0]; ++x)
                if (solid(x, y, z)) { g[static_cast<size_t>(x + n[0] * (y + n[1] * z))] = 0.0; any = true; }
    if (!any) return;
    // separable exact squared EDT along x, y, z
    const Index nmax = std::max(n[0], std::max(n[1], n[2]));
    std::vector<Real> f(static_cast<size_t>(nmax)), d(static_cast<size_t>(nmax)), zz(static_cast<size_t>(nmax) + 1);
    std::vector<int> v(static_cast<size_t>(nmax));
    for (int a = 0; a < 3; ++a) {
        const Index la = n[a];
        f.assign(static_cast<size_t>(la), 0.0);
        d.assign(static_cast<size_t>(la), 0.0);
        v.assign(static_cast<size_t>(la), 0);
        zz.assign(static_cast<size_t>(la) + 1, 0.0);
        const Index b = (a + 1) % 3, c = (a + 2) % 3;
        for (Index ic = 0; ic < n[c]; ++ic)
            for (Index ib = 0; ib < n[b]; ++ib) {
                auto idx = [&](Index ia) {
                    Index p[3];
                    p[a] = ia; p[b] = ib; p[c] = ic;
                    return static_cast<size_t>(p[0] + n[0] * (p[1] + n[1] * p[2]));
                };
                for (Index ia = 0; ia < la; ++ia) f[static_cast<size_t>(ia)] = g[idx(ia)];
                edt1d(f, d, v, zz);
                for (Index ia = 0; ia < la; ++ia) g[idx(ia)] = d[static_cast<size_t>(ia)];
            }
    }
    d_.resize(N);
    for (size_t i = 0; i < N; ++i) d_[i] = std::sqrt(g[i]) - 0.5;   // surface half a node from solid centres
}

Real WallDistance::nodeDistance(Index x, Index y, Index z) const {
    x = std::min(std::max<Index>(x, 0), n_[0] - 1);
    y = std::min(std::max<Index>(y, 0), n_[1] - 1);
    z = std::min(std::max<Index>(z, 0), n_[2] - 1);
    return d_[static_cast<size_t>(x + n_[0] * (y + n_[1] * z))];
}

Real WallDistance::distance(const V3& x, V3& away) const {
    Real best = std::numeric_limits<Real>::infinity();
    away = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
        if (wall_[static_cast<size_t>(2 * a)]) {
            const Real d = x[static_cast<size_t>(a)] + 0.5;
            if (d < best) { best = d; away = {0, 0, 0}; away[static_cast<size_t>(a)] = 1.0; }
        }
        if (wall_[static_cast<size_t>(2 * a + 1)]) {
            const Real d = static_cast<Real>(n_[a]) - 0.5 - x[static_cast<size_t>(a)];
            if (d < best) { best = d; away = {0, 0, 0}; away[static_cast<size_t>(a)] = -1.0; }
        }
    }
    if (!d_.empty()) {
        // trilinear interpolation of the node distances and its gradient
        Index i0[3];
        Real t[3];
        for (int a = 0; a < 3; ++a) {
            const Real s = std::min(std::max(x[static_cast<size_t>(a)], 0.0), static_cast<Real>(n_[a] - 1));
            i0[a] = std::min(static_cast<Index>(std::floor(s)), std::max<Index>(n_[a] - 2, 0));
            t[a] = n_[a] > 1 ? s - static_cast<Real>(i0[a]) : 0.0;
        }
        Real val = 0.0;
        V3 grad{0, 0, 0};
        for (int c = 0; c < 8; ++c) {
            const int bx = c & 1, by = (c >> 1) & 1, bz = (c >> 2) & 1;
            const Real dn = nodeDistance(i0[0] + bx, i0[1] + by, i0[2] + bz);
            const Real wx = bx ? t[0] : 1 - t[0], wy = by ? t[1] : 1 - t[1], wz = bz ? t[2] : 1 - t[2];
            val += wx * wy * wz * dn;
            grad[0] += (bx ? 1.0 : -1.0) * wy * wz * dn;
            grad[1] += (by ? 1.0 : -1.0) * wx * wz * dn;
            grad[2] += (bz ? 1.0 : -1.0) * wx * wy * dn;
        }
        if (val < best) {
            const Real gn = norm(grad);
            if (gn > 0.0) { best = val; away = mul(1.0 / gn, grad); }
        }
    }
    return best;
}

V3 wallContact(const Membrane3D& m, const WallDistance& w, const ContactParams3D& p, std::vector<V3>& F) {
    V3 total{0, 0, 0};
    const auto& x = m.positions();
    std::vector<Real> A;
    for (size_t i = 0; i < x.size(); ++i) {
        V3 away;
        const Real d = w.distance(x[i], away);
        if (!(d < p.r_cut)) continue;
        if (A.empty()) A = vertexAreas(x, m.faces());
        const V3 f = mul(contactPressure(d, p) * A[i], away);
        addTo(F[i], f);
        addTo(total, f);
    }
    return total;
}

}  // namespace softflow::nd
