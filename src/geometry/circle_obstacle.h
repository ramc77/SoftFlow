#pragma once
#include "obstacle.h"
#include <algorithm>
#include <cmath>

namespace softflow {

class CircleObstacle : public Obstacle {
public:
    CircleObstacle(Real cx, Real cy, Real radius)
        : cx_(cx), cy_(cy), radius_(radius) {}

    bool contains(Real x, Real y) const override {
        Real dx = x - cx_;
        Real dy = y - cy_;
        return (dx * dx + dy * dy) <= radius_ * radius_;
    }

    Real signedDistance(Real x, Real y) const override {
        Real dx = x - cx_;
        Real dy = y - cy_;
        return std::sqrt(dx * dx + dy * dy) - radius_;
    }

    Vec2d nearestPoint(Real x, Real y) const override {
        Real dx = x - cx_;
        Real dy = y - cy_;
        Real d = std::sqrt(dx * dx + dy * dy);
        if (d < 1e-15) return {cx_ + radius_, cy_};
        return {cx_ + radius_ * dx / d, cy_ + radius_ * dy / d};
    }

    Vec2d normalAt(Real x, Real y) const override {
        Real dx = x - cx_;
        Real dy = y - cy_;
        Real d = std::sqrt(dx * dx + dy * dy);
        if (d < 1e-15) return {1.0, 0.0};
        return {dx / d, dy / d};
    }

    std::vector<Vec2d> surfacePoints(Real spacing) const override {
        const Real P = perimeter();
        const int n = std::max(3, static_cast<int>(std::lround(P / std::max(spacing, Real(1e-6)))));
        std::vector<Vec2d> pts(n);
        for (int k = 0; k < n; ++k) {
            const Real th = 2.0 * PI * (static_cast<Real>(k) + 0.5) / n;
            pts[k] = {cx_ + radius_ * std::cos(th), cy_ + radius_ * std::sin(th)};
        }
        return pts;
    }
    Real perimeter() const override { return 2.0 * PI * radius_; }

    Real getCx() const { return cx_; }
    Real getCy() const { return cy_; }
    Real getRadius() const { return radius_; }

private:
    Real cx_, cy_, radius_;
};

} // namespace softflow
