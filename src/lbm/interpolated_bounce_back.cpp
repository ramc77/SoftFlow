#include "interpolated_bounce_back.h"
#include "lattice.h"
#include <cmath>
#include <algorithm>

namespace softflow {

void InterpolatedBounceBack::initialize(
    const LatticeField& field,
    const std::vector<std::shared_ptr<Obstacle>>& obstacles) {

    links_.clear();
    const int nx = field.getNx();
    const int ny = field.getNy();

    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            if (field.cellType(x, y) == CellType::SOLID) continue;

            for (int q = 1; q < D2Q9::Q; ++q) {
                int xn = x + D2Q9::cx[q];
                int yn = y + D2Q9::cy[q];

                if (xn < 0 || xn >= nx || yn < 0 || yn >= ny) continue;
                if (field.cellType(xn, yn) != CellType::SOLID) continue;

                // This fluid node has a link pointing into a solid node.
                // Only links cut by a curved obstacle are interpolated; flat
                // channel walls keep the half-way bounce-back (q = 1/2).
                Real x0 = static_cast<Real>(x);
                Real y0 = static_cast<Real>(y);
                Real dx = static_cast<Real>(D2Q9::cx[q]);
                Real dy = static_cast<Real>(D2Q9::cy[q]);

                Real min_q = 2.0;
                for (const auto& obs : obstacles) {
                    if (obs->contains(x0, y0)) continue;                 // start must be outside
                    if (!obs->contains(x0 + dx, y0 + dy)) continue;      // end must be inside
                    // Bisection for the wall intersection along the link
                    Real lo = 0.0, hi = 1.0;
                    for (int iter = 0; iter < 30; ++iter) {
                        Real mid = 0.5 * (lo + hi);
                        if (obs->contains(x0 + mid * dx, y0 + mid * dy)) hi = mid;
                        else                                             lo = mid;
                    }
                    min_q = std::min(min_q, 0.5 * (lo + hi));
                }
                if (min_q > 1.0) continue;   // not an obstacle link

                links_.push_back({x, y, q, min_q});
            }
        }
    }
}

void InterpolatedBounceBack::apply(LatticeField& field) {
    // Bouzidi, Firdaouss & Lallemand (Phys. Fluids 13, 2001), linear version.
    // With f* = post-collision populations at time t:
    //   q <  1/2: f_opp(x,t+1) = 2q f*_q(x) + (1-2q) f*_q(x - e_q)
    //   q >= 1/2: f_opp(x,t+1) = f*_q(x)/(2q) + (1 - 1/(2q)) f*_opp(x)
    //
    // This routine runs AFTER streaming, where those populations now sit at
    //   f*_q(x)       -> solid node  x + e_q, direction q
    //   f*_q(x - e_q) -> this node   x,       direction q
    //   f*_opp(x)     -> node        x - e_q, direction opp
    const int nx = field.getNx();
    const int ny = field.getNy();

    for (const auto& link : links_) {
        const int x = link.x_fluid, y = link.y_fluid, q = link.q;
        const Real qf = link.q_frac;
        const int opp = D2Q9::opp[q];

        // Periodic x: the solid node and the upstream node may lie across
        // the seam (obstacle touching x = 0 or x = nx - 1); wrap them.
        int xs = x + D2Q9::cx[q];
        const int ys = y + D2Q9::cy[q];                         // solid node
        int xu = x - D2Q9::cx[q];
        const int yu = y - D2Q9::cy[q];                         // upstream node
        if (periodic_nx_ > 0) {
            xs = ((xs % periodic_nx_) + periodic_nx_) % periodic_nx_;
            xu = ((xu % periodic_nx_) + periodic_nx_) % periodic_nx_;
        }
        const Real f_q_x = field.f(xs, ys, q);                  // f*_q(x)

        const bool upstream_ok = xu >= 0 && xu < nx && yu >= 0 && yu < ny &&
                                 field.cellType(xu, yu) == CellType::FLUID;
        if (!upstream_ok) {
            field.f(x, y, opp) = f_q_x;                         // half-way bounce-back
        } else if (qf < 0.5) {
            field.f(x, y, opp) = 2.0 * qf * f_q_x
                               + (1.0 - 2.0 * qf) * field.f(x, y, q);
        } else {
            const Real inv2q = 1.0 / (2.0 * qf);
            field.f(x, y, opp) = inv2q * f_q_x
                               + (1.0 - inv2q) * field.f(xu, yu, opp);
        }
    }
}

} // namespace softflow
