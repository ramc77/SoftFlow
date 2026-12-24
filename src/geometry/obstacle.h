#pragma once
#include "../core/types.h"
#include <vector>
#include <algorithm>
#include <cmath>

namespace softflow {

class Obstacle {
public:
    virtual ~Obstacle() = default;
    virtual bool contains(Real x, Real y) const = 0;
    virtual Real signedDistance(Real x, Real y) const = 0;
    virtual Vec2d nearestPoint(Real x, Real y) const = 0;
    virtual Vec2d normalAt(Real x, Real y) const = 0;

    /// Points on the obstacle surface spaced (approximately) `spacing` apart
    /// in arc length, in counter-clockwise order. Used to place adhesion
    /// ligand sites (v1.2). The spacing is adjusted so the sites close the
    /// contour uniformly. The default returns no points (no ligands).
    virtual std::vector<Vec2d> surfacePoints(Real /*spacing*/) const { return {}; }

    /// Perimeter of the obstacle surface (0 if unknown).
    virtual Real perimeter() const { return 0.0; }
};

/// Sample a closed polyline (vertices in order) uniformly in arc length.
inline std::vector<Vec2d> samplePolyline(const std::vector<Vec2d>& v, Real spacing) {
    const int nv = static_cast<int>(v.size());
    if (nv < 2) return {};
    std::vector<Real> cum(nv + 1, 0.0);
    for (int i = 0; i < nv; ++i) cum[i + 1] = cum[i] + (v[(i + 1) % nv] - v[i]).norm();
    const Real P = cum[nv];
    if (P <= 0.0) return {};
    const int n = std::max(3, static_cast<int>(std::lround(P / std::max(spacing, Real(1e-6)))));
    std::vector<Vec2d> pts;
    pts.reserve(n);
    int e = 0;
    for (int k = 0; k < n; ++k) {
        const Real s = P * (static_cast<Real>(k) + 0.5) / n;
        while (e < nv - 1 && cum[e + 1] < s) ++e;
        const Real L = cum[e + 1] - cum[e];
        const Real t = (L > 0.0) ? (s - cum[e]) / L : 0.0;
        pts.push_back(v[e] + (v[(e + 1) % nv] - v[e]) * t);
    }
    return pts;
}

} // namespace softflow
