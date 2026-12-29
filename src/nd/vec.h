#pragma once
// SoftFlow 3.0 groundwork: vectors templated on the dimension.
//
// Vec<2> is exactly the existing Vec2d (same type, not a copy), so the 2D and
// quasi-2D code paths keep compiling to the same instructions. Vec<3> is new.
// Nothing in the v2.x engine includes this header.
#include "../core/types.h"

namespace softflow {

struct Vec3d {
    Real x = 0.0, y = 0.0, z = 0.0;

    Vec3d() = default;
    Vec3d(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}

    Vec3d operator+(const Vec3d& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3d operator-(const Vec3d& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3d operator*(Real s) const { return {x * s, y * s, z * s}; }
    Vec3d operator/(Real s) const { return {x / s, y / s, z / s}; }
    Vec3d& operator+=(const Vec3d& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3d& operator-=(const Vec3d& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3d& operator*=(Real s) { x *= s; y *= s; z *= s; return *this; }

    Real dot(const Vec3d& o) const { return x * o.x + y * o.y + z * o.z; }
    Vec3d cross(const Vec3d& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    Real norm() const { return std::sqrt(x * x + y * y + z * z); }
    Real norm2() const { return x * x + y * y + z * z; }
    Vec3d normalized() const {
        Real n = norm();
        return n > 1e-15 ? Vec3d{x / n, y / n, z / n} : Vec3d{0, 0, 0};
    }
};

inline Vec3d operator*(Real s, const Vec3d& v) { return {s * v.x, s * v.y, s * v.z}; }

namespace nd {

template <int D> struct VecOf;
template <> struct VecOf<2> { using type = Vec2d; };
template <> struct VecOf<3> { using type = Vec3d; };

/// Vec<2> is Vec2d, Vec<3> is Vec3d.
template <int D> using Vec = typename VecOf<D>::type;

/// Component i (0 = x, 1 = y, 2 = z).
inline Real comp(const Vec2d& v, int i) { return i == 0 ? v.x : v.y; }
inline Real comp(const Vec3d& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
inline Real& comp(Vec2d& v, int i) { return i == 0 ? v.x : v.y; }
inline Real& comp(Vec3d& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

}  // namespace nd
}  // namespace softflow
