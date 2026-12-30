#pragma once
// SoftFlow 3.0: geometry of rigid ellipsoids (spheroids and triaxial bodies).
//
// An ellipsoid has its centre c, its semi-axes (a1, a2, a3) along the body
// axes, and its orientation as a unit quaternion q = (w, x, y, z) that turns
// body vectors into lab vectors: v_lab = R(q) v_body.
//
// Distances to the surface are first-order level-set estimates: with
// y = R^T (x - c) and s = |D^-1 y| (D = diag(a)), the surface is s = 1 and
// d = (s - 1) / |grad s|, exact on the surface and for a sphere, and within
// a few per cent of the true distance at the small gaps where contact and
// lubrication act for aspect ratios up to about 4. The support of the body
// along a lab direction n is h(n) = sqrt(sum a_i^2 nb_i^2) (nb = R^T n),
// reached at the surface point D^2 nb / h; the Gaussian radius of curvature
// there is a1 a2 a3 (x^2/a1^4 + y^2/a2^4 + z^2/a3^4) in body coordinates.
#include "membrane3d.h"   // Real, V3

#include <algorithm>
#include <array>
#include <cmath>

namespace softflow::nd {

using Quat = std::array<Real, 4>;   // (w, x, y, z), body -> lab

inline V3 qRotate(const Quat& q, const V3& v) {
    // v + 2 w (u x v) + 2 u x (u x v), u = (x, y, z)
    const V3 u{q[1], q[2], q[3]};
    const V3 t{2.0 * (u[1] * v[2] - u[2] * v[1]), 2.0 * (u[2] * v[0] - u[0] * v[2]), 2.0 * (u[0] * v[1] - u[1] * v[0])};
    return {v[0] + q[0] * t[0] + (u[1] * t[2] - u[2] * t[1]), v[1] + q[0] * t[1] + (u[2] * t[0] - u[0] * t[2]),
            v[2] + q[0] * t[2] + (u[0] * t[1] - u[1] * t[0])};
}
inline V3 qRotateInv(const Quat& q, const V3& v) { return qRotate(Quat{q[0], -q[1], -q[2], -q[3]}, v); }
inline Quat qMul(const Quat& a, const Quat& b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}
inline Quat qNormalize(const Quat& q) {
    const Real n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(n > 0.0)) return {1.0, 0.0, 0.0, 0.0};
    return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}
/// q turned by the lab-frame rotation vector w (angle |w| about w / |w|).
inline Quat qTurn(const Quat& q, const V3& w) {
    const Real th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (th < 1e-300) return q;
    const Real s = std::sin(0.5 * th) / th;
    return qNormalize(qMul(Quat{std::cos(0.5 * th), s * w[0], s * w[1], s * w[2]}, q));
}

struct Ellipsoid {
    V3 c{0.0, 0.0, 0.0};
    Quat q{1.0, 0.0, 0.0, 0.0};
    V3 a{1.0, 1.0, 1.0};
};

/// Signed distance estimate from x to the surface (negative inside), the unit
/// outward normal of the level set through x, and the surface point on the
/// ray from c to x, relative to c (lab frame).
inline Real ellipsoidDistance(const Ellipsoid& e, const V3& x, V3& n, V3& arm) {
    const V3 y = qRotateInv(e.q, V3{x[0] - e.c[0], x[1] - e.c[1], x[2] - e.c[2]});
    const V3 z{y[0] / e.a[0], y[1] / e.a[1], y[2] / e.a[2]};
    const Real s = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
    if (s < 1e-12) {   // at the centre: the shortest axis
        int k = 0;
        for (int i = 1; i < 3; ++i) if (e.a[i] < e.a[k]) k = i;
        V3 nb{0, 0, 0};
        nb[k] = 1.0;
        n = qRotate(e.q, nb);
        arm = {e.a[k] * n[0], e.a[k] * n[1], e.a[k] * n[2]};
        return -e.a[k];
    }
    const V3 g{z[0] / (e.a[0] * s), z[1] / (e.a[1] * s), z[2] / (e.a[2] * s)};   // grad s (body)
    const Real gn = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    n = qRotate(e.q, V3{g[0] / gn, g[1] / gn, g[2] / gn});
    arm = qRotate(e.q, V3{y[0] / s, y[1] / s, y[2] / s});
    return (s - 1.0) / gn;
}

/// Support of the body along the lab direction n: max over the surface of
/// n . (p - c), and the surface point p - c where it is reached (lab).
inline Real ellipsoidSupport(const Ellipsoid& e, const V3& n, V3& arm) {
    const V3 nb = qRotateInv(e.q, n);
    const V3 p{e.a[0] * e.a[0] * nb[0], e.a[1] * e.a[1] * nb[1], e.a[2] * e.a[2] * nb[2]};
    const Real h = std::sqrt(p[0] * nb[0] + p[1] * nb[1] + p[2] * nb[2]);
    arm = qRotate(e.q, V3{p[0] / h, p[1] / h, p[2] / h});
    return h;
}

/// Gaussian radius of curvature at the surface point c + arm (lab).
inline Real ellipsoidCurvatureRadius(const Ellipsoid& e, const V3& arm) {
    const V3 p = qRotateInv(e.q, arm);
    Real s = 0.0;
    for (int i = 0; i < 3; ++i) s += p[i] * p[i] / (e.a[i] * e.a[i] * e.a[i] * e.a[i]);
    return e.a[0] * e.a[1] * e.a[2] * s;
}

/// Volume of an ellipsoid and its principal moments of inertia per unit mass.
inline Real ellipsoidVolume(const V3& a) { return 4.0 / 3.0 * 3.14159265358979323846 * a[0] * a[1] * a[2]; }
inline V3 ellipsoidInertiaPerMass(const V3& a) {
    return {0.2 * (a[1] * a[1] + a[2] * a[2]), 0.2 * (a[0] * a[0] + a[2] * a[2]), 0.2 * (a[0] * a[0] + a[1] * a[1])};
}

/// Points spread over the surface (the unit-sphere points stretched by the
/// axes) with the area each stands for: dA = (4 pi / N) a1 a2 a3 |D^-1 e|.
inline void ellipsoidSurface(const std::vector<std::array<Real, 3>>& unit, const V3& a, std::vector<V3>& body,
                             std::vector<Real>& area) {
    const Real N = static_cast<Real>(unit.size());
    body.resize(unit.size());
    area.resize(unit.size());
    for (size_t k = 0; k < unit.size(); ++k) {
        const auto& e = unit[k];
        body[k] = {a[0] * e[0], a[1] * e[1], a[2] * e[2]};
        const Real w = std::sqrt(e[0] * e[0] / (a[0] * a[0]) + e[1] * e[1] / (a[1] * a[1]) + e[2] * e[2] / (a[2] * a[2]));
        area[k] = 4.0 * 3.14159265358979323846 / N * a[0] * a[1] * a[2] * w;
    }
}

}  // namespace softflow::nd
