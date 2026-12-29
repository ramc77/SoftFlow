#pragma once
// SoftFlow 3.0 groundwork: lattice shape with 64-bit indices.
//
// A D3Q19 lattice of 480^3 nodes already has 19 N > 2^31 population entries,
// so 3D code indexes with int64_t. For D = 2 the node index is y * nx + x,
// the same as LatticeField::idx.
#include <array>
#include <cstdint>
#include <stdexcept>

namespace softflow::nd {

using Index = std::int64_t;

template <int D>
struct Grid {
    std::array<Index, D> n{};

    Grid() = default;
    explicit Grid(const std::array<Index, D>& dims) : n(dims) {
        for (Index v : n)
            if (v < 1) throw std::invalid_argument("Grid: every extent must be at least 1");
    }

    /// Number of nodes.
    Index size() const {
        Index s = 1;
        for (Index v : n) s *= v;
        return s;
    }

    /// Linear node index, x fastest: x + nx (y + ny z).
    Index index(const std::array<Index, D>& p) const {
        Index i = p[D - 1];
        for (int d = D - 2; d >= 0; --d) i = i * n[d] + p[d];
        return i;
    }

    /// Coordinates of a linear node index.
    std::array<Index, D> coords(Index i) const {
        std::array<Index, D> p{};
        for (int d = 0; d < D; ++d) { p[d] = i % n[d]; i /= n[d]; }
        return p;
    }

    /// Index of population q at node i in structure-of-arrays layout: q N + i.
    Index population(int q, Index i) const { return static_cast<Index>(q) * size() + i; }

    /// Node at p + offset with periodic wrapping on every axis.
    Index neighbourPeriodic(const std::array<Index, D>& p, const int* offset) const {
        std::array<Index, D> m{};
        for (int d = 0; d < D; ++d) m[d] = ((p[d] + offset[d]) % n[d] + n[d]) % n[d];
        return index(m);
    }
};

}  // namespace softflow::nd
