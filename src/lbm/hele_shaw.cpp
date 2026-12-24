#include "hele_shaw.h"
#include "lattice_field.h"
#include <cmath>

namespace softflow {

HeleShawForcing::HeleShawForcing(const Quasi2DParams& p, Real tau) : p_(p), tau_(tau) {
    if (!(p_.gap > 0.0)) throw std::invalid_argument("Quasi2DParams::gap must be > 0");
    if (!(p_.friction_coeff >= 0.0)) throw std::invalid_argument("Quasi2DParams::friction_coeff must be >= 0");
}

void HeleShawForcing::addGapInertia(LatticeField& field) const {
    if (!p_.gap_inertia) return;
    const int nx = field.getNx(), ny = field.getNy(), N = field.size();
    const Real* ux = field.uxData();
    const Real* uy = field.uyData();
    const Real* rho = field.rhoData();
    const CellType* fl = field.cellTypeData();
    Real* Fx = field.FxData();
    Real* Fy = field.FyData();
    auto fluid = [&](int n) { return fl[n] != CellType::SOLID && fl[n] != CellType::EMPTY; };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        if (fl[n] != CellType::FLUID) continue;
        const int x = n % nx, y = n / nx;
        // Periodic neighbours in x (the solver pins non-periodic ends with
        // INLET/OUTLET/SOLID cells, which the fluid() test excludes).
        const int xm = (x - 1 + nx) % nx, xp = (x + 1) % nx;
        const int nxm = y * nx + xm, nxp = y * nx + xp;
        Real dux_dx = 0.0, duy_dx = 0.0, dux_dy = 0.0, duy_dy = 0.0;
        const bool fm = fluid(nxm), fp = fluid(nxp);
        if (fm && fp)      { dux_dx = 0.5 * (ux[nxp] - ux[nxm]); duy_dx = 0.5 * (uy[nxp] - uy[nxm]); }
        else if (fp)       { dux_dx = ux[nxp] - ux[n];           duy_dx = uy[nxp] - uy[n]; }
        else if (fm)       { dux_dx = ux[n] - ux[nxm];           duy_dx = uy[n] - uy[nxm]; }
        const int ym = y - 1, yp = y + 1;
        const bool gm = (ym >= 0) && fluid(ym * nx + x), gp = (yp < ny) && fluid(yp * nx + x);
        if (gm && gp)      { dux_dy = 0.5 * (ux[yp * nx + x] - ux[ym * nx + x]); duy_dy = 0.5 * (uy[yp * nx + x] - uy[ym * nx + x]); }
        else if (gp)       { dux_dy = ux[yp * nx + x] - ux[n];   duy_dy = uy[yp * nx + x] - uy[n]; }
        else if (gm)       { dux_dy = ux[n] - ux[ym * nx + x];   duy_dy = uy[n] - uy[ym * nx + x]; }
        // The lattice carries (u.grad)u with factor 1; the gap average has 6/5.
        const Real ax = ux[n] * dux_dx + uy[n] * dux_dy;
        const Real ay = ux[n] * duy_dx + uy[n] * duy_dy;
        Fx[n] -= 0.2 * rho[n] * ax;
        Fy[n] -= 0.2 * rho[n] * ay;
    }
}

void HeleShawForcing::applyImplicitFriction(LatticeField& field, const Real* tau_local) {
    const int N = field.size();
    ufx_.assign(N, 0.0);
    ufy_.assign(N, 0.0);
    Real* ux = field.uxData();
    Real* uy = field.uyData();
    const Real* rho = field.rhoData();
    const CellType* fl = field.cellTypeData();
    Real* Fx = field.FxData();
    Real* Fy = field.FyData();
    const Real k0 = kappa();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        if (fl[n] != CellType::FLUID) continue;
        const Real k = tau_local ? kappa(tau_local[n]) : k0;
        // computeMacroscopic gave u* = (sum f c + F_other / 2) / rho.
        // With F = F_other - k rho u:  u = u* / (1 + k/2).
        const Real s = 1.0 / (1.0 + 0.5 * k);
        const Real vx = ux[n] * s, vy = uy[n] * s;
        ux[n] = vx; uy[n] = vy;
        ufx_[n] = vx; ufy_[n] = vy;
        Fx[n] -= k * rho[n] * vx;
        Fy[n] -= k * rho[n] * vy;
    }
}

void HeleShawForcing::postStepCorrection(LatticeField& field, const Real* tau_local) const {
    const int N = field.size();
    if (static_cast<int>(ufx_.size()) != N) return;
    Real* ux = field.uxData();
    Real* uy = field.uyData();
    const CellType* fl = field.cellTypeData();
    const Real k0 = kappa();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        if (fl[n] != CellType::FLUID) continue;
        const Real k = tau_local ? kappa(tau_local[n]) : k0;
        // u_c = (sum f c + F_other/2 - k rho u_f / 2) / rho  ->  implicit u
        ux[n] = (ux[n] + 0.5 * k * ufx_[n]) / (1.0 + 0.5 * k);
        uy[n] = (uy[n] + 0.5 * k * ufy_[n]) / (1.0 + 0.5 * k);
    }
}

} // namespace softflow
