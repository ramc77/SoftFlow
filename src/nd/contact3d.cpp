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

Real lubricationCoefficient(Real a_eff, Real h, Real mu, const LubricationParams3D& p) {
    if (!p.enabled || !(h < p.h_c) || !(a_eff > 0.0)) return 0.0;
    const Real hh = std::max(h, p.h_min);
    // 1/h - 1/h_c - (h_c - h)/h_c^2 = (h_c - h)^2 / (h h_c^2): zero with zero slope at h_c,
    // so it joins the resolved force smoothly (fit to Brenner, see contact3d.h)
    return 6.0 * PI * mu * a_eff * a_eff * (p.h_c - hh) * (p.h_c - hh) / (hh * p.h_c * p.h_c);
}

Real brennerFactor(Real h_over_a, int terms) {
    const Real al = std::acosh(1.0 + h_over_a);
    Real s = 0.0;
    for (int n = 1; n <= terms; ++n) {
        const Real a = (n + 0.5) * al;
        if (2.0 * a > 700.0) break;
        const Real num = 2.0 * std::sinh((2 * n + 1) * al) + (2 * n + 1) * std::sinh(2.0 * al);
        const Real den = 4.0 * std::sinh(a) * std::sinh(a) - (2 * n + 1) * (2 * n + 1) * std::sinh(al) * std::sinh(al);
        s += static_cast<Real>(n) * (n + 1) / ((2.0 * n - 1.0) * (2.0 * n + 3.0)) * (num / den - 1.0);
    }
    return 4.0 / 3.0 * std::sinh(al) * s;
}

Real contactPressure(Real d, const ContactParams3D& p) {
    if (d >= p.r_cut) return 0.0;
    const Real dd = std::max(d, 0.25 * p.sigma);
    return p.epsilon * (std::pow(p.sigma / dd, p.power) - std::pow(p.sigma / p.r_cut, p.power));
}

namespace {
// normal pressure pn (>= 0) on area A plus the friction of the chosen law
V3 forceFromPressure(Real pn, Real A, const V3& n, const V3& v, const ContactParams3D& p, ContactSpring* spring,
                     unsigned stamp) {
    const Real vn = dot(v, n);
    V3 f = mul(pn * A, n);
    const V3 vt = sub(v, mul(vn, n));
    if (p.friction_model == 1 && spring) {
        // Cundall-Strack spring, per unit area (Luding 2008, Sec. 2.3)
        spring->stamp = stamp;
        const Real mag = norm(spring->xi);
        V3 xi = sub(spring->xi, mul(dot(spring->xi, n), n));    // rotate into the tangent plane
        const Real xt = norm(xi);
        if (xt > 1e-15) xi = mul(mag / xt, xi);
        addTo(xi, vt);                                           // dt = 1
        const Real kt = p.tangential_stiffness >= 0.0
                            ? p.tangential_stiffness
                            : (2.0 / 7.0) * static_cast<Real>(p.power) * p.epsilon / std::max(p.sigma, Real(1e-12));
        const Real gt = p.tangential_damping;
        V3 ft = add(mul(-kt, xi), mul(-gt, vt));
        const Real fm = norm(ft);
        const Real mus = p.static_friction_coeff >= 0.0 ? p.static_friction_coeff : p.friction_coeff;
        if (fm > mus * pn) {     // slides: |f_t| = mu p_n, spring set to the slip surface
            ft = fm > 1e-15 ? mul(p.friction_coeff * pn / fm, ft) : V3{0, 0, 0};
            xi = kt > 0.0 ? mul(-1.0 / kt, add(ft, mul(gt, vt))) : V3{0, 0, 0};
        }
        spring->xi = xi;
        addTo(f, ft, A);
        return f;
    }
    if (p.friction_coeff > 0.0) {
        const Real s = norm(vt);
        if (s > 0.0) {
            const Real ft = std::min(p.friction_coeff * pn, p.slip_regularization * s) * A;
            addTo(f, vt, -ft / s);
        }
    }
    return f;
}
}  // namespace

V3 contactForce(Real d, Real A, const V3& n, const V3& v, const ContactParams3D& p, ContactSpring* spring,
                unsigned stamp) {
    if (!(d < p.r_cut)) return {0, 0, 0};
    Real pn = contactPressure(d, p) - p.damping_normal * dot(v, n);
    if (pn < 0.0) pn = 0.0;                   // no attraction
    return forceFromPressure(pn, A, n, v, p, spring, stamp);
}

Real contactPressureIntegral(Real h, const ContactParams3D& p) {
    if (h >= p.r_cut) return 0.0;
    const Real df = 0.25 * p.sigma, P = static_cast<Real>(p.power), rc = p.r_cut;
    auto I = [&](Real x) {   // integral of the pressure from x to r_cut
        return p.epsilon * (std::pow(p.sigma, P) * (std::pow(x, 1.0 - P) - std::pow(rc, 1.0 - P)) / (P - 1.0) -
                            std::pow(p.sigma / rc, P) * (rc - x));
    };
    if (h >= df) return I(h);
    return I(df) + contactPressure(df, p) * (df - h);
}

namespace {
// normal force on sphere A (radius Ra) from the pressure on the surface of
// sphere B (radius Rb) at centre distance r: the pressure of each patch of B
// at its distance d to A's surface, projected on the line of centres
Real sphereOnSphere(Real Ra, Real Rb, Real r, const ContactParams3D& p) {
    auto dist = [&](Real th) {
        const Real x = r - Rb * std::cos(th), rho = Rb * std::sin(th);
        return std::sqrt(x * x + rho * rho) - Ra;
    };
    if (!(dist(0.0) < p.r_cut)) return 0.0;
    Real lo = 0.0, hi = PI / 2;   // the angle where the gap reaches r_cut
    if (dist(hi) < p.r_cut) hi = PI;
    for (int it = 0; it < 60; ++it) {
        const Real m = 0.5 * (lo + hi);
        (dist(m) < p.r_cut ? lo : hi) = m;
    }
    const int N = 400;    // Simpson
    const Real dth = hi / N;
    Real F = 0.0;
    for (int k = 0; k <= N; ++k) {
        const Real th = k * dth;
        const Real x = r - Rb * std::cos(th), rho = Rb * std::sin(th);
        const Real D = std::sqrt(x * x + rho * rho);
        const Real w = (k == 0 || k == N) ? 1.0 : (k % 2 ? 4.0 : 2.0);
        F += w * contactPressure(D - Ra, p) * (x / D) * 2.0 * PI * Rb * Rb * std::sin(th);
    }
    return F * dth / 3.0;
}
}  // namespace

Real rigidSphereNormalForce(Real R1, Real R2, Real h, const ContactParams3D& p) {
    if (R2 <= 0.0) return 2.0 * PI * R1 * contactPressureIntegral(h, p);   // a flat wall: exact
    const Real r = R1 + R2 + h;
    return 0.5 * (sphereOnSphere(R1, R2, r, p) + sphereOnSphere(R2, R1, r, p));
}

V3 rigidContactForce(Real h, Real R1, Real R2, const V3& n, const V3& v, const ContactParams3D& p,
                     ContactSpring* spring, unsigned stamp) {
    if (!(h < p.r_cut)) return {0, 0, 0};
    // the membrane pressure law integrated over the sphere's surface (both
    // ways for two spheres, averaged, as between membranes); the dashpot and
    // friction act on the area within range, 2 pi R_eff (rc - h)
    const Real Reff = R2 > 0.0 ? R1 * R2 / (R1 + R2) : R1;
    const Real A = 2.0 * PI * Reff * (p.r_cut - h);
    Real pn = rigidSphereNormalForce(R1, R2, h, p) / A - p.damping_normal * dot(v, n);
    if (pn < 0.0) pn = 0.0;
    return forceFromPressure(pn, A, n, v, p, spring, stamp);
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
          std::vector<V3>& FP, std::vector<V3>& FT, const std::vector<V3>* vP, const std::vector<V3>* vT,
          ContactHistory3D* hist) {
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
        if (!(dc < p.r_cut)) continue;
        const V3 n = dc > 1e-12 ? mul(1.0 / dc, dv) : V3{0, 0, 1};
        V3 vrel{0, 0, 0};
        if (vP && vT) {
            vrel = (*vP)[i];
            for (int k = 0; k < 3; ++k)
                addTo(vrel, (*vT)[static_cast<size_t>(fT[static_cast<size_t>(bt)][k])], -bw[k]);
        }
        ContactSpring* spr = (hist && p.friction_model == 1) ? &hist->s[static_cast<int>(i)] : nullptr;
        const V3 f = contactForce(dc, 0.5 * aP[i], n, vrel, p, spr, hist ? hist->stamp : 0);
        if (f[0] == 0.0 && f[1] == 0.0 && f[2] == 0.0) continue;
        addTo(FP[i], f);
        addTo(total, f);
        for (int k = 0; k < 3; ++k) addTo(FT[static_cast<size_t>(fT[static_cast<size_t>(bt)][k])], f, -bw[k]);
    }
    return total;
}

}  // namespace

V3 membraneContact(const Membrane3D& A, const Membrane3D& B, const V3& shift, const ContactParams3D& p,
                   std::vector<V3>& FA, std::vector<V3>& FB, const std::vector<V3>* vA,
                   const std::vector<V3>* vB, ContactHistory3D* hA, ContactHistory3D* hB) {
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
    V3 onA = oneWay(xa, aA, xb, B.faces(), shift, p, FA, FB, vA, vB, hA);
    const V3 onB = oneWay(xbs, aB, xa, A.faces(), {0, 0, 0}, p, FB, FA, vB, vA, hB);
    addTo(onA, onB, -1.0);
    return onA;
}

// ── walls ───────────────────────────────────────────────────────────────

WallDistance::WallDistance(const std::array<Index, 3>& n, const std::array<bool, 6>& wall,
                           const std::function<bool(Index, Index, Index)>& solid,
                           const std::array<V3, 6>& wall_velocity, const std::array<bool, 3>& periodic)
    : n_(n), wall_(wall), wv_(wall_velocity), per_(periodic) {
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
        // a periodic axis: the line three times over, the middle copy kept
        const Index rep = per_[static_cast<size_t>(a)] && la > 1 ? 3 : 1;
        const Index lt = rep * la;
        f.assign(static_cast<size_t>(lt), 0.0);
        d.assign(static_cast<size_t>(lt), 0.0);
        v.assign(static_cast<size_t>(lt), 0);
        zz.assign(static_cast<size_t>(lt) + 1, 0.0);
        const Index b = (a + 1) % 3, c = (a + 2) % 3;
        for (Index ic = 0; ic < n[c]; ++ic)
            for (Index ib = 0; ib < n[b]; ++ib) {
                auto idx = [&](Index ia) {
                    Index p[3];
                    p[a] = ia; p[b] = ib; p[c] = ic;
                    return static_cast<size_t>(p[0] + n[0] * (p[1] + n[1] * p[2]));
                };
                for (Index ia = 0; ia < lt; ++ia) f[static_cast<size_t>(ia)] = g[idx(ia % la)];
                edt1d(f, d, v, zz);
                const Index off = rep == 3 ? la : 0;
                for (Index ia = 0; ia < la; ++ia) g[idx(ia)] = d[static_cast<size_t>(ia + off)];
            }
    }
    d_.resize(N);
    for (size_t i = 0; i < N; ++i) d_[i] = std::sqrt(g[i]) - 0.5;   // surface half a node from solid centres
}

Real WallDistance::nodeDistance(Index x, Index y, Index z) const {
    Index p[3] = {x, y, z};
    for (int a = 0; a < 3; ++a)
        p[a] = per_[static_cast<size_t>(a)] ? ((p[a] % n_[a]) + n_[a]) % n_[a]
                                            : std::min(std::max<Index>(p[a], 0), n_[a] - 1);
    return d_[static_cast<size_t>(p[0] + n_[0] * (p[1] + n_[1] * p[2]))];
}

Real WallDistance::distance(const V3& x, V3& away, V3* vel) const {
    Real best = std::numeric_limits<Real>::infinity();
    away = {0, 0, 0};
    if (vel) *vel = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
        if (wall_[static_cast<size_t>(2 * a)]) {
            const Real d = x[static_cast<size_t>(a)] + 0.5;
            if (d < best) {
                best = d; away = {0, 0, 0}; away[static_cast<size_t>(a)] = 1.0;
                if (vel) *vel = wv_[static_cast<size_t>(2 * a)];
            }
        }
        if (wall_[static_cast<size_t>(2 * a + 1)]) {
            const Real d = static_cast<Real>(n_[a]) - 0.5 - x[static_cast<size_t>(a)];
            if (d < best) {
                best = d; away = {0, 0, 0}; away[static_cast<size_t>(a)] = -1.0;
                if (vel) *vel = wv_[static_cast<size_t>(2 * a + 1)];
            }
        }
    }
    if (!d_.empty()) {
        // trilinear interpolation of the node distances and its gradient
        Index i0[3];
        Real t[3];
        for (int a = 0; a < 3; ++a) {
            if (per_[static_cast<size_t>(a)] && n_[a] > 1) {   // wrap; the cell may straddle the seam
                const Real L = static_cast<Real>(n_[a]);
                const Real s = std::fmod(std::fmod(x[static_cast<size_t>(a)], L) + L, L);
                i0[a] = static_cast<Index>(std::floor(s));
                t[a] = s - static_cast<Real>(i0[a]);
                continue;
            }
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
            if (gn > 0.0) {
                best = val; away = mul(1.0 / gn, grad);
                if (vel) *vel = {0, 0, 0};
            }
        }
    }
    return best;
}

V3 wallContact(const Membrane3D& m, const WallDistance& w, const ContactParams3D& p, std::vector<V3>& F,
               const std::vector<V3>* v, ContactHistory3D* h) {
    V3 total{0, 0, 0};
    const auto& x = m.positions();
    std::vector<Real> A;
    for (size_t i = 0; i < x.size(); ++i) {
        V3 away, vw;
        const Real d = w.distance(x[i], away, &vw);
        if (!(d < p.r_cut)) continue;
        if (A.empty()) A = vertexAreas(x, m.faces());
        const V3 vrel = v ? sub((*v)[i], vw) : V3{0, 0, 0};
        ContactSpring* spr = (h && p.friction_model == 1) ? &h->s[static_cast<int>(i)] : nullptr;
        const V3 f = contactForce(d, A[i], away, vrel, p, spr, h ? h->stamp : 0);
        addTo(F[i], f);
        addTo(total, f);
    }
    return total;
}

// ── lubrication ─────────────────────────────────────────────────────────

V3 membraneLubrication(const Membrane3D& A, const Membrane3D& B, const V3& shift, Real a_eff, Real mu,
                       const LubricationParams3D& p, std::vector<V3>& FA, std::vector<V3>& FB,
                       const std::vector<V3>& vA, const std::vector<V3>& vB) {
    if (!p.enabled) return {0, 0, 0};
    const auto& xa = A.positions();
    const auto& xb = B.positions();
    const auto& fb = B.faces();
    V3 la{1e300, 1e300, 1e300}, ha{-1e300, -1e300, -1e300}, lb = la, hb = ha;
    for (const auto& v : xa) for (int k = 0; k < 3; ++k) { la[k] = std::min(la[k], v[k]); ha[k] = std::max(ha[k], v[k]); }
    for (const auto& v : xb) for (int k = 0; k < 3; ++k) { lb[k] = std::min(lb[k], v[k] + shift[k]); hb[k] = std::max(hb[k], v[k] + shift[k]); }
    for (int k = 0; k < 3; ++k)
        if (la[k] > hb[k] + p.h_c || lb[k] > ha[k] + p.h_c) return {0, 0, 0};
    // triangles of B near A's box
    std::vector<int> near;
    for (size_t t = 0; t < fb.size(); ++t) {
        bool in = false;
        for (int k = 0; k < 3 && !in; ++k) {
            const V3 q = add(xb[static_cast<size_t>(fb[t][k])], shift);
            in = q[0] > la[0] - p.h_c - 2 && q[0] < ha[0] + p.h_c + 2 && q[1] > la[1] - p.h_c - 2 &&
                 q[1] < ha[1] + p.h_c + 2 && q[2] > la[2] - p.h_c - 2 && q[2] < ha[2] + p.h_c + 2;
        }
        if (in) near.push_back(static_cast<int>(t));
    }
    if (near.empty()) return {0, 0, 0};
    const auto aA = vertexAreas(xa, A.faces());
    struct Hit { size_t v; int t; Real w[3]; Real h; V3 n; };
    std::vector<Hit> hits;
    for (size_t i = 0; i < xa.size(); ++i) {
        Real best = p.h_c;
        Hit hb2{};
        hb2.t = -1;
        for (int t : near) {
            Real w[3];
            const V3 q = closestPointOnTriangle(xa[i], add(xb[static_cast<size_t>(fb[static_cast<size_t>(t)][0])], shift),
                                                add(xb[static_cast<size_t>(fb[static_cast<size_t>(t)][1])], shift),
                                                add(xb[static_cast<size_t>(fb[static_cast<size_t>(t)][2])], shift), w);
            const Real d = norm(sub(xa[i], q));
            if (d < best) {
                best = d;
                hb2 = {i, t, {w[0], w[1], w[2]}, d, d > 1e-12 ? mul(1.0 / d, sub(xa[i], q)) : V3{0, 0, 1}};
            }
        }
        if (hb2.t >= 0) hits.push_back(hb2);
    }
    if (hits.empty()) return {0, 0, 0};
    Real hmin = p.h_c, wsum = 0.0, vn = 0.0;
    for (const auto& h : hits) {
        hmin = std::min(hmin, h.h);
        const Real w = aA[h.v] / std::pow(std::max(h.h, p.h_min), 2);
        V3 vr = vA[h.v];
        for (int k = 0; k < 3; ++k) addTo(vr, vB[static_cast<size_t>(fb[static_cast<size_t>(h.t)][k])], -h.w[k]);
        vn += w * dot(vr, h.n);
        wsum += w;
    }
    vn /= wsum;
    const Real xi = std::min(lubricationCoefficient(a_eff, hmin, mu, p), p.xi_max);
    const Real Ft = -xi * vn;   // along the normals, pushing apart when approaching (vn < 0)
    V3 total{0, 0, 0};
    for (const auto& h : hits) {
        const Real w = aA[h.v] / std::pow(std::max(h.h, p.h_min), 2) / wsum;
        const V3 f = mul(Ft * w, h.n);
        addTo(FA[h.v], f);
        addTo(total, f);
        for (int k = 0; k < 3; ++k) addTo(FB[static_cast<size_t>(fb[static_cast<size_t>(h.t)][k])], f, -h.w[k]);
    }
    return total;
}

namespace {
// Squeeze film of a membrane against a surface given by dist(x, n, vel): the
// vertices within h_c share one coefficient at the closest gap, weighted by
// A_v / h^2 (the film's pressure scales as 1/h^2), acting on the mean normal
// approach speed.
template <class Dist>
V3 surfaceLubrication(const Membrane3D& m, const Dist& dist, Real a, Real mu, const LubricationParams3D& p,
                      std::vector<V3>& F, const std::vector<V3>& v, std::vector<std::pair<size_t, V3>>* applied) {
    const auto& x = m.positions();
    struct Hit { size_t i; Real h; V3 n, vw; };
    std::vector<Hit> hits;
    for (size_t i = 0; i < x.size(); ++i) {
        V3 n, vw;
        const Real d = dist(x[i], n, vw);
        if (d < p.h_c) hits.push_back({i, d, n, vw});
    }
    if (hits.empty()) return {0, 0, 0};
    const auto A = vertexAreas(x, m.faces());
    Real hmin = p.h_c, wsum = 0.0, vn = 0.0;
    for (const auto& h : hits) {
        hmin = std::min(hmin, h.h);
        const Real wt = A[h.i] / std::pow(std::max(h.h, p.h_min), 2);
        vn += wt * dot(sub(v[h.i], h.vw), h.n);
        wsum += wt;
    }
    vn /= wsum;
    const Real xi = std::min(lubricationCoefficient(a, hmin, mu, p), p.xi_max);
    V3 total{0, 0, 0};
    for (const auto& h : hits) {
        const V3 f = mul(-xi * vn * A[h.i] / std::pow(std::max(h.h, p.h_min), 2) / wsum, h.n);
        addTo(F[h.i], f);
        addTo(total, f);
        if (applied) applied->push_back({h.i, f});
    }
    return total;
}
}  // namespace

V3 wallLubrication(const Membrane3D& m, const WallDistance& w, Real a, Real mu, const LubricationParams3D& p,
                   std::vector<V3>& F, const std::vector<V3>& v) {
    if (!p.enabled || !p.walls) return {0, 0, 0};
    return surfaceLubrication(m, [&](const V3& x, V3& n, V3& vw) { return w.distance(x, n, &vw); }, a, mu, p, F, v,
                              nullptr);
}

namespace {
// distance from x to a sphere's surface, the outward normal and the sphere's
// surface velocity there
Real sphereDistance(const V3& x, const V3& c, Real R, const V3& U, const V3& w, V3& n, V3& vel) {
    const V3 d = sub(x, c);
    const Real r = norm(d);
    n = r > 1e-12 ? mul(1.0 / r, d) : V3{0, 0, 1};
    const V3 arm = mul(R, n);
    vel = add(U, V3{w[1] * arm[2] - w[2] * arm[1], w[2] * arm[0] - w[0] * arm[2], w[0] * arm[1] - w[1] * arm[0]});
    return r - R;
}
V3 armCross(const V3& c, Real R, const V3& x, const V3& f) {   // (q - c) x f, q on the sphere toward x
    V3 d = sub(x, c);
    const Real r = norm(d);
    d = r > 1e-12 ? mul(R / r, d) : V3{0, 0, 0};
    return {d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0]};
}
}  // namespace

V3 sphereMembraneLubrication(const Membrane3D& m, const V3& c, Real R, const V3& U, const V3& omega, Real a_eff,
                             Real mu, const LubricationParams3D& p, std::vector<V3>& F, const std::vector<V3>& v,
                             V3& torque_on_sphere) {
    torque_on_sphere = {0, 0, 0};
    if (!p.enabled) return {0, 0, 0};
    std::vector<std::pair<size_t, V3>> applied;
    const V3 total = surfaceLubrication(
        m, [&](const V3& x, V3& n, V3& vw) { return sphereDistance(x, c, R, U, omega, n, vw); }, a_eff, mu, p, F, v,
        &applied);
    for (const auto& [i, f] : applied) addTo(torque_on_sphere, armCross(c, R, m.positions()[i], mul(-1.0, f)));
    return total;
}

V3 sphereMembraneContact(const Membrane3D& m, const V3& c, Real R, const V3& U, const V3& omega,
                         const ContactParams3D& p, std::vector<V3>& F, const std::vector<V3>* v,
                         ContactHistory3D* h, V3& torque_on_sphere) {
    torque_on_sphere = {0, 0, 0};
    V3 total{0, 0, 0};
    const auto& x = m.positions();
    std::vector<Real> A;
    for (size_t i = 0; i < x.size(); ++i) {
        V3 n, vs;
        const Real d = sphereDistance(x[i], c, R, U, omega, n, vs);
        if (!(d < p.r_cut)) continue;
        if (A.empty()) A = vertexAreas(x, m.faces());
        const V3 vrel = v ? sub((*v)[i], vs) : V3{0, 0, 0};
        ContactSpring* spr = (h && p.friction_model == 1) ? &h->s[static_cast<int>(i)] : nullptr;
        const V3 f = contactForce(d, A[i], n, vrel, p, spr, h ? h->stamp : 0);
        addTo(F[i], f);
        addTo(total, f);
        addTo(torque_on_sphere, armCross(c, R, x[i], mul(-1.0, f)));
    }
    return total;
}

namespace {
Real ellipsoidPointDistance(const Ellipsoid& e, const V3& x, const V3& U, const V3& w, V3& n, V3& vel, V3& arm) {
    const Real d = ellipsoidDistance(e, x, n, arm);
    vel = add(U, V3{w[1] * arm[2] - w[2] * arm[1], w[2] * arm[0] - w[0] * arm[2], w[0] * arm[1] - w[1] * arm[0]});
    return d;
}
V3 crossArm(const V3& a, const V3& f) {
    return {a[1] * f[2] - a[2] * f[1], a[2] * f[0] - a[0] * f[2], a[0] * f[1] - a[1] * f[0]};
}
}  // namespace

V3 ellipsoidMembraneLubrication(const Membrane3D& m, const Ellipsoid& e, const V3& U, const V3& omega, Real a_eff,
                                Real mu, const LubricationParams3D& p, std::vector<V3>& F, const std::vector<V3>& v,
                                V3& torque_on_body) {
    torque_on_body = {0, 0, 0};
    if (!p.enabled) return {0, 0, 0};
    std::vector<std::pair<size_t, V3>> applied;
    const V3 total = surfaceLubrication(
        m, [&](const V3& x, V3& n, V3& vw) { V3 arm; return ellipsoidPointDistance(e, x, U, omega, n, vw, arm); },
        a_eff, mu, p, F, v, &applied);
    for (const auto& [i, f] : applied) {
        V3 n, arm;
        ellipsoidDistance(e, m.positions()[i], n, arm);
        addTo(torque_on_body, crossArm(arm, mul(-1.0, f)));
    }
    return total;
}

V3 ellipsoidMembraneContact(const Membrane3D& m, const Ellipsoid& e, const V3& U, const V3& omega,
                            const ContactParams3D& p, std::vector<V3>& F, const std::vector<V3>* v,
                            ContactHistory3D* h, V3& torque_on_body) {
    torque_on_body = {0, 0, 0};
    V3 total{0, 0, 0};
    const auto& x = m.positions();
    std::vector<Real> A;
    for (size_t i = 0; i < x.size(); ++i) {
        V3 n, vs, arm;
        const Real d = ellipsoidPointDistance(e, x[i], U, omega, n, vs, arm);
        if (!(d < p.r_cut)) continue;
        if (A.empty()) A = vertexAreas(x, m.faces());
        const V3 vrel = v ? sub((*v)[i], vs) : V3{0, 0, 0};
        ContactSpring* spr = (h && p.friction_model == 1) ? &h->s[static_cast<int>(i)] : nullptr;
        const V3 f = contactForce(d, A[i], n, vrel, p, spr, h ? h->stamp : 0);
        addTo(F[i], f);
        addTo(total, f);
        addTo(torque_on_body, crossArm(arm, mul(-1.0, f)));
    }
    return total;
}

}  // namespace softflow::nd
