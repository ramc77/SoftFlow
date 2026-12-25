#include "zou_he_boundary.h"
#include "lattice.h"
#include <cmath>

namespace softflow {

ZouHeBoundary::ZouHeBoundary(Real inlet_velocity, Real outlet_density)
    : inlet_ux_(inlet_velocity), outlet_rho_(outlet_density)
{
}

// Density at row y of a fluid at rest under gravity F = rho g_y, with
// density rho_c on the channel centre line.  The lattice equation of state
// p = rho/3 gives dp/dy = rho g_y, so rho = rho_c exp(3 g_y (y - y_c)).
Real ZouHeBoundary::hydrostaticDensity(Real rho_c, int y, int ny) const {
    if (g_y_ == 0.0) return rho_c;
    return rho_c * std::exp(3.0 * g_y_ * (static_cast<Real>(y) - static_cast<Real>(ny - 1) * 0.5));
}

// Inlet node (x = 0). Unknown populations after streaming: 1, 5, 8.
void ZouHeBoundary::inletNode(LatticeField& field, int y) {
    const int ny = field.getNy();
    const int x = 0;

    const Real f0 = field.f(x, y, 0);
    const Real f2 = field.f(x, y, 2);
    const Real f3 = field.f(x, y, 3);
    const Real f4 = field.f(x, y, 4);
    const Real f6 = field.f(x, y, 6);
    const Real f7 = field.f(x, y, 7);
    const Real known = f0 + f2 + f4 + 2.0 * (f3 + f6 + f7);

    const Real Fx = field.Fx(x, y), Fy = field.Fy(x, y);
    Real rho, jx;
    const Real jy = -0.5 * Fy;          // u_y = 0
    if (inlet_mode_ == InletMode::PRESSURE) {
        rho = hydrostaticDensity(inlet_rho_, y, ny);
        jx = rho - known;
    } else {
        // Parabolic profile; half-way bounce-back walls at y = 0.5 and ny-1.5
        const Real y_center = static_cast<Real>(ny - 1) * 0.5;
        const Real H = static_cast<Real>(ny - 2);
        const Real y_norm = (static_cast<Real>(y) - y_center) / (H * 0.5);
        const Real ux = inlet_ux_ * (1.0 - y_norm * y_norm);
        rho = (known - 0.5 * Fx) / (1.0 - ux);
        jx = rho * ux - 0.5 * Fx;
    }

    field.f(x, y, 1) = f3 + (2.0 / 3.0) * jx;
    field.f(x, y, 5) = f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * jx + 0.5 * jy;
    field.f(x, y, 8) = f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * jx - 0.5 * jy;

    field.rho(x, y) = rho;
    field.ux(x, y) = (jx + 0.5 * Fx) / rho;
    field.uy(x, y) = 0.0;
}

// Density outlet node (x = nx-1). Unknown populations: 3, 6, 7.
void ZouHeBoundary::outletNode(LatticeField& field, int y) {
    const int nx = field.getNx();
    const int ny = field.getNy();
    const int x = nx - 1;

    const Real rho = hydrostaticDensity(outlet_rho_, y, ny);

    const Real f0 = field.f(x, y, 0);
    const Real f1 = field.f(x, y, 1);
    const Real f2 = field.f(x, y, 2);
    const Real f4 = field.f(x, y, 4);
    const Real f5 = field.f(x, y, 5);
    const Real f8 = field.f(x, y, 8);

    const Real Fx = field.Fx(x, y), Fy = field.Fy(x, y);
    const Real jx = (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) - rho;
    const Real jy = -0.5 * Fy;          // u_y = 0

    field.f(x, y, 3) = f1 - (2.0 / 3.0) * jx;
    field.f(x, y, 7) = f5 + 0.5 * (f2 - f4) - (1.0 / 6.0) * jx - 0.5 * jy;
    field.f(x, y, 6) = f8 - 0.5 * (f2 - f4) - (1.0 / 6.0) * jx + 0.5 * jy;

    field.rho(x, y) = rho;
    field.ux(x, y) = (jx + 0.5 * Fx) / rho;
    field.uy(x, y) = 0.0;
}

void ZouHeBoundary::apply(LatticeField& field) {
    applyInletLeft(field);
    applyOutletRight(field);
}

void ZouHeBoundary::apply(LatticeField& field,
                          const std::vector<int>& inlet_nodes,
                          const std::vector<int>& outlet_nodes) {
    const int nx = field.getNx();
    for (int idx : inlet_nodes)
        if (idx % nx == 0) inletNode(field, idx / nx);
    for (int idx : outlet_nodes)
        if (idx % nx == nx - 1) outletNode(field, idx / nx);
}

void ZouHeBoundary::applyInletLeft(LatticeField& field) {
    const int ny = field.getNy();
    for (int y = 1; y < ny - 1; ++y)
        if (field.cellType(0, y) != CellType::SOLID) inletNode(field, y);
}

void ZouHeBoundary::applyOutletRight(LatticeField& field) {
    const int nx = field.getNx();
    const int ny = field.getNy();
    for (int y = 1; y < ny - 1; ++y)
        if (field.cellType(nx - 1, y) != CellType::SOLID) outletNode(field, y);
}

} // namespace softflow
