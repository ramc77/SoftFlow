#include "viscosity_field.h"
#include "../membrane/capsule_system.h"
#include <cmath>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow {

ViscosityField::ViscosityField(int nx, int ny, Real tau_out)
    : nx_(nx), ny_(ny), tau_out_(tau_out)
{
    tau_local_.resize(nx * ny, tau_out);
    ratio_local_.resize(nx * ny, 1.0);
}

bool ViscosityField::isInsideCapsule(Real x, Real y,
                                      const std::vector<Vec2d>& nodes,
                                      int periodic_nx) const {
    // Ray-casting algorithm for point-in-polygon
    int n = static_cast<int>(nodes.size());
    bool inside = false;

    for (int i = 0, j = n - 1; i < n; j = i++) {
        Vec2d vi = nodes[i];
        Vec2d vj = nodes[j];

        // Handle periodic wrapping
        if (periodic_nx > 0) {
            Real Lx = static_cast<Real>(periodic_nx);
            // Unwrap relative to point
            Real dx_i = vi.x - x;
            if (dx_i >  0.5 * Lx) vi.x -= Lx;
            if (dx_i < -0.5 * Lx) vi.x += Lx;
            Real dx_j = vj.x - x;
            if (dx_j >  0.5 * Lx) vj.x -= Lx;
            if (dx_j < -0.5 * Lx) vj.x += Lx;
        }

        if (((vi.y > y) != (vj.y > y)) &&
            (x < (vj.x - vi.x) * (y - vi.y) / (vj.y - vi.y) + vi.x)) {
            inside = !inside;
        }
    }
    return inside;
}

void ViscosityField::update(const CapsuleSystem& capsules) {
    int ncaps = capsules.numCapsules();

    // Reset to the suspending-fluid relaxation time
    std::fill(tau_local_.begin(), tau_local_.end(), tau_out_);
    std::fill(ratio_local_.begin(), ratio_local_.end(), Real(1));

    if (ncaps == 0) return;

    const Real nu_out = (tau_out_ - 0.5) / 3.0;

    // One pass per capsule over the lattice nodes of its bounding box
    // (cost ~ sum of capsule areas, independent of the domain size).
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < ncaps; ++c) {
        const auto& cap = capsules[c];
        const Real lambda = cap.getViscosityRatio();
        if (lambda == 1.0) continue;
        const Real tau_in = 3.0 * lambda * nu_out + 0.5;

        const int pnx = cap.getPeriodicX();
        const Real Lx = static_cast<Real>(pnx);
        const auto& nodes = cap.positions();
        const Vec2d ctr = cap.centroid();

        // Bounding box of the (periodically unwrapped) outline
        Real xlo = 1e30, xhi = -1e30, ylo = 1e30, yhi = -1e30;
        for (const auto& p : nodes) {
            Real dx = p.x - ctr.x;
            if (pnx > 0) {
                if (dx >  0.5 * Lx) dx -= Lx;
                if (dx < -0.5 * Lx) dx += Lx;
            }
            xlo = std::min(xlo, ctr.x + dx); xhi = std::max(xhi, ctr.x + dx);
            ylo = std::min(ylo, p.y);        yhi = std::max(yhi, p.y);
        }
        const int ix0 = static_cast<int>(std::floor(xlo)), ix1 = static_cast<int>(std::ceil(xhi));
        const int iy0 = std::max(1, static_cast<int>(std::floor(ylo)));
        const int iy1 = std::min(ny_ - 2, static_cast<int>(std::ceil(yhi)));

        for (int y = iy0; y <= iy1; ++y) {
            for (int ix = ix0; ix <= ix1; ++ix) {
                int x = ix;
                if (pnx > 0) x = ((ix % nx_) + nx_) % nx_;
                else if (x < 0 || x >= nx_) continue;
                if (isInsideCapsule(static_cast<Real>(x), static_cast<Real>(y), nodes, pnx)) {
                    tau_local_[y * nx_ + x] = tau_in;
                    ratio_local_[y * nx_ + x] = lambda;
                }
            }
        }
    }
}

} // namespace softflow
