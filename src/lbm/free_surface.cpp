// Mass-conserving free surface (Koerner et al. 2005, Thuerey 2007); see free_surface.h.
#include "free_surface.h"
#include "lattice.h"
#include <algorithm>
#include <cmath>

namespace softflow {

FreeSurface::FreeSurface(LBMSolver& solver, Real rho_atm, Real threshold)
    : solver_(solver),
      nx_(solver.getNx()),
      ny_(solver.getNy()),
      rho_atm_(rho_atm),
      threshold_(threshold)
{
    originally_empty_.assign(static_cast<size_t>(nx_) * ny_, false);
}

void FreeSurface::markEmpty(int x0, int y0, int x1, int y1) {
    x0 = std::max(x0, 0);  x1 = std::min(x1, nx_ - 1);
    y0 = std::max(y0, 0);  y1 = std::min(y1, ny_ - 1);
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
            originally_empty_[idx(x, y)] = true;
}

void FreeSurface::refreshMacro(LatticeField& field, int n) {
    const int N = field.size();
    const Real* f = field.fData();
    Real r = 0.0, vx = 0.0, vy = 0.0;
    for (int q = 0; q < D2Q9::Q; ++q) {
        const Real fq = f[q * N + n];
        r += fq;
        vx += fq * static_cast<Real>(D2Q9::cx[q]);
        vy += fq * static_cast<Real>(D2Q9::cy[q]);
    }
    field.rhoData()[n] = r;
    if (r > 1e-15) {
        field.uxData()[n] = (vx + 0.5 * field.FxData()[n]) / r;
        field.uyData()[n] = (vy + 0.5 * field.FyData()[n]) / r;
    } else {
        field.uxData()[n] = field.uyData()[n] = 0.0;
    }
}

void FreeSurface::apply(LatticeField& field) {
    const int N = field.size();
    state_.assign(static_cast<size_t>(N), OTHER);
    mass_.assign(static_cast<size_t>(N), 0.0);
    fill_.assign(static_cast<size_t>(N), 0.0);
    ux_.assign(static_cast<size_t>(N), 0.0);
    uy_.assign(static_cast<size_t>(N), 0.0);
    for (int n = 0; n < N; ++n) {
        const CellType ct = field.cellTypeData()[n];
        if (ct == CellType::SOLID) continue;
        if (originally_empty_[static_cast<size_t>(n)] && ct == CellType::FLUID) {
            state_[n] = GAS;
            field.cellTypeData()[n] = CellType::EMPTY;
            field.rhoData()[n] = 0.0;
            field.uxData()[n] = field.uyData()[n] = 0.0;
        } else {
            state_[n] = LIQUID;
        }
    }
    // Liquid next to gas becomes interface, full (m = rho): the liquid mass is
    // the mass of the nodes that were not marked empty.
    const int* nb = solver_.neighborIndices();
    for (int n = 0; n < N; ++n) {
        if (state_[n] != LIQUID) continue;
        for (int q = 1; q < D2Q9::Q; ++q) {
            const int t = nb[D2Q9::opp[q] * N + n];
            if (t != n && state_[t] == GAS) { state_[n] = INTERFACE; break; }
        }
    }
    for (int n = 0; n < N; ++n) {
        if (state_[n] == LIQUID || state_[n] == INTERFACE) {
            mass_[n] = field.rhoData()[n];
            fill_[n] = 1.0;
            ux_[n] = field.uxData()[n];
            uy_[n] = field.uyData()[n];
        }
    }
    applied_ = true;
    solver_.rebuildBoundaryNodeLists();
}

void FreeSurface::step(LatticeField& field) {
    if (!applied_) return;
    const int N = field.size();
    const int* nb = solver_.neighborIndices();
    Real* f = field.fData();
    constexpr int Q = D2Q9::Q;

    // 1. Mass exchange across every link of an interface node (the populations
    //    that crossed it in this step's streaming).
    std::vector<Real> dm(static_cast<size_t>(N), 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        if (state_[n] != INTERFACE) continue;
        Real d = 0.0;
        for (int i = 1; i < Q; ++i) {
            const int t = nb[D2Q9::opp[i] * N + n];   // x + c_i
            if (t == n) continue;
            const std::uint8_t st = state_[t];
            if (st != LIQUID && st != INTERFACE) continue;
            const Real ex = f[D2Q9::opp[i] * N + n] - f[i * N + t];   // in from t, out to t
            d += st == LIQUID ? ex : ex * 0.5 * (fill_[n] + fill_[t]);
        }
        dm[n] = d;
    }
    // 2. Populations pulled from gas: the gas at rest at rho_atm.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        if (state_[n] != INTERFACE) continue;
        for (int i = 1; i < Q; ++i) {
            const int s = nb[i * N + n];   // x - c_i
            if (s == n || state_[s] != GAS) continue;
            const int o = D2Q9::opp[i];
            f[i * N + n] = D2Q9::feq(i, rho_atm_, ux_[n], uy_[n]) + D2Q9::feq(o, rho_atm_, ux_[n], uy_[n])
                           - f[o * N + s];
        }
        mass_[n] += dm[n];
        refreshMacro(field, n);
    }

    // 3. Conversions.
    const Real kappa = threshold_;
    const Real* rho = field.rhoData();
    auto neighbours = [&](int n, auto&& fn) {
        for (int i = 1; i < Q; ++i) {
            const int t = nb[D2Q9::opp[i] * N + n];
            if (t != n) fn(t);
        }
    };
    std::vector<int> filled, emptied;
    for (int n = 0; n < N; ++n) {
        if (state_[n] != INTERFACE) continue;
        bool gas_near = false, liquid_near = false;
        neighbours(n, [&](int t) {
            if (state_[t] == GAS) gas_near = true;
            if (state_[t] == LIQUID || state_[t] == INTERFACE) liquid_near = true;
        });
        if (mass_[n] > (1.0 + kappa) * rho[n] || !gas_near)
            filled.push_back(n);
        else if (mass_[n] < -kappa * rho[n] || !liquid_near)
            emptied.push_back(n);
    }
    std::vector<std::uint8_t> mark(static_cast<size_t>(N), 0);   // 1 filled, 2 emptied
    for (int n : filled) mark[n] = 1;
    // An emptied node next to a filled one stays interface (liquid must not touch gas).
    std::vector<int> emptied_ok;
    for (int n : emptied) {
        bool near_filled = false;
        neighbours(n, [&](int t) { if (mark[t] == 1) near_filled = true; });
        if (!near_filled) { emptied_ok.push_back(n); mark[n] = 2; }
    }
    // Gas next to a filled node becomes interface at the mean state of its
    // liquid and interface neighbours, with no mass.
    std::vector<int> wetted;
    for (int n : filled)
        neighbours(n, [&](int g) {
            if (state_[g] != GAS) return;
            state_[g] = INTERFACE;   // reserve; set up below
            wetted.push_back(g);
        });
    for (int g : wetted) {
        Real r = 0.0, vx = 0.0, vy = 0.0;
        int k = 0;
        neighbours(g, [&](int t) {
            if ((state_[t] == LIQUID || state_[t] == INTERFACE) && mark[t] != 2 &&
                field.cellTypeData()[t] != CellType::EMPTY) {
                r += rho[t]; vx += field.uxData()[t]; vy += field.uyData()[t]; ++k;
            }
        });
        const Real r0 = k ? r / k : rho_atm_, ux0 = k ? vx / k : 0.0, uy0 = k ? vy / k : 0.0;
        for (int q = 0; q < Q; ++q) f[q * N + g] = D2Q9::feq(q, r0, ux0, uy0);
        field.cellTypeData()[g] = CellType::FLUID;
        mass_[g] = 0.0;
        fill_[g] = 0.0;
        ux_[g] = ux0;
        uy_[g] = uy0;
        refreshMacro(field, g);
    }
    // Liquid next to an emptied node becomes interface, full.
    for (int n : emptied_ok)
        neighbours(n, [&](int t) {
            if (state_[t] != LIQUID || mark[t] == 1) return;
            state_[t] = INTERFACE;
            mass_[t] = rho[t];
        });
    // The converted nodes, then their excess mass to the interface around them.
    std::vector<std::pair<int, Real>> excess;
    for (int n : filled) {
        excess.emplace_back(n, mass_[n] - rho[n]);
        state_[n] = LIQUID;
        mass_[n] = rho[n];
    }
    for (int n : emptied_ok) {
        excess.emplace_back(n, mass_[n]);
        state_[n] = GAS;
        mass_[n] = 0.0;
        field.cellTypeData()[n] = CellType::EMPTY;
    }
    Real pool = 0.0;
    for (const auto& [n, ex] : excess) {
        int k = 0;
        neighbours(n, [&](int t) { if (state_[t] == INTERFACE) ++k; });
        if (k == 0) { pool += ex; continue; }
        const Real share = ex / k;
        neighbours(n, [&](int t) { if (state_[t] == INTERFACE) mass_[t] += share; });
    }
    if (pool != 0.0) {
        int k = 0;
        for (int n = 0; n < N; ++n) k += state_[n] == INTERFACE;
        if (k > 0)
            for (int n = 0; n < N; ++n)
                if (state_[n] == INTERFACE) mass_[n] += pool / k;
    }

    // 4. Fill fractions and the velocity the gas populations use next step.
    Real* rr = field.rhoData();
    for (int n = 0; n < N; ++n) {
        switch (state_[n]) {
        case GAS:
            fill_[n] = 0.0;
            rr[n] = 0.0;
            field.uxData()[n] = field.uyData()[n] = 0.0;
            break;
        case INTERFACE:
            fill_[n] = rr[n] > 0.0 ? std::min(1.0, std::max(0.0, mass_[n] / rr[n])) : 0.0;
            ux_[n] = field.uxData()[n];
            uy_[n] = field.uyData()[n];
            break;
        case LIQUID:
            fill_[n] = 1.0;
            ux_[n] = field.uxData()[n];
            uy_[n] = field.uyData()[n];
            break;
        default:
            break;
        }
    }
    total_wetted_ += static_cast<int>(wetted.size());
    if (!filled.empty() || !emptied_ok.empty()) solver_.rebuildBoundaryNodeLists();
}

Real FreeSurface::totalMass(const LatticeField& field) const {
    Real s = 0.0;
    const int N = field.size();
    for (int n = 0; n < N; ++n) {
        if (state_.empty()) break;
        if (state_[n] == LIQUID) s += field.rhoData()[n];
        else if (state_[n] == INTERFACE) s += mass_[n];
    }
    return s;
}

bool FreeSurface::isOriginallyEmpty(int x, int y) const {
    return originally_empty_[idx(x, y)];
}

} // namespace softflow
