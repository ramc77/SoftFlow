// V&V: open channel at rest under gravity
//
// Fluid in an empty channel with solid walls at the bottom and top and
// gravity g_y applied to the fluid (F = rho g).  At rest the momentum
// balance is c_s^2 d(rho)/dy = rho g_y, so rho(y) = rho_ref exp(3 g_y (y - y_c)).
// With a pressure inlet and a pressure outlet that both reference the same
// density at the same height, no flow should develop.  A uniform inlet
// density would drive a circulation of order 1e-3 here, and a linear
// profile rho_ref + 3 rho0 g_y (y - y_c) still leaves about 1e-7; the exact
// exponential gives |u| < 1e-9 and boundary densities at round-off.
// The same holds with a velocity inlet at zero velocity.
//
// Also checked: the zero-gravity pressure-driven Poiseuille flow between
// the two density boundaries matches the analytic profile.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "engine/simulation.h"
#include "lbm/shan_chen.h"
#include "lbm/lattice_field.h"

#include <algorithm>
#include <cmath>

using namespace softflow;

namespace {

SimulationParams channel(int nx, int ny, Real gy, bool pressure_inlet) {
    SimulationParams p;
    p.nx = nx;
    p.ny = ny;
    p.dt = 1.0;
    p.fluid.tau = 0.8;
    p.fluid.boundary_type = BoundaryType::INLET_OUTLET;
    p.fluid.inlet_velocity = 0.0;
    p.fluid.gravity_y = gy;
    p.fluid.apply_gravity_to_fluid = true;
    p.fluid.use_pressure_bc = pressure_inlet;
    p.fluid.inlet_pressure = 1.0;
    p.fluid.outlet_pressure = 1.0;
    p.fluid.collision_model = CollisionModel::BGK;
    p.enable_stability_checks = false;
    p.enable_profiling = false;
    p.metrics_interval = 0;
    p.vtk_dump_every = p.csv_dump_every = p.probe_dump_every = p.stats_dump_every = 0;
    p.output_dir = "/tmp/softflow_vv_hydrostatic";
    return p;
}

Real maxSpeed(const LatticeField& f) {
    Real m = 0.0;
    for (int y = 0; y < f.getNy(); ++y)
        for (int x = 0; x < f.getNx(); ++x)
            if (f.cellType(x, y) != CellType::SOLID)
                m = std::max(m, std::max(std::abs(f.ux(x, y)), std::abs(f.uy(x, y))));
    return m;
}

}  // namespace

TEST_CASE("Gravity with pressure inlet and outlet: fluid stays at rest") {
    const int nx = 60, ny = 32;
    const Real gy = -1e-5;
    // Speed scale of a gravity-driven flow over the channel height.
    const Real u_scale = std::abs(gy) * (ny - 2) * (ny - 2) / 0.1;

    for (bool pressure_inlet : {false, true}) {
        SimulationParams p = channel(nx, ny, gy, pressure_inlet);
        Simulation sim(p);
        sim.initialize();
        for (int s = 0; s < 10000; ++s) sim.step();
        const auto& f = sim.lbmSolver().field();
        const Real um = maxSpeed(f);

        // Density profile at the inlet and outlet columns against the
        // hydrostatic profile referenced to the channel centre line.
        const Real yc = 0.5 * (ny - 1);
        Real err_in = 0.0, err_out = 0.0;
        for (int y = 1; y < ny - 1; ++y) {
            const Real rho_h = 1.0 * std::exp(3.0 * gy * (y - yc));
            err_in  = std::max(err_in,  std::abs(f.rho(0, y) - rho_h));
            err_out = std::max(err_out, std::abs(f.rho(nx - 1, y) - rho_h));
        }
        INFO("pressure inlet = " << pressure_inlet);
        INFO("max |u| = " << um << "  (" << um / u_scale << " of g H^2 / nu)");
        INFO("max |rho - rho_hydrostatic| inlet = " << err_in << ", outlet = " << err_out);
        CHECK(um / u_scale < 1e-5);
        CHECK(err_out < 1e-9);
        if (pressure_inlet) CHECK(err_in < 1e-9);
    }
}

TEST_CASE("Zero-gravity pressure-driven Poiseuille is unchanged") {
    const int nx = 120, ny = 32;
    SimulationParams p = channel(nx, ny, 0.0, true);
    p.fluid.inlet_pressure = 1.003;
    Simulation sim(p);
    sim.initialize();
    for (int s = 0; s < 30000; ++s) sim.step();
    const auto& f = sim.lbmSolver().field();
    const int xm = nx / 2;
    Real rho_mean = 0.0;
    for (int y = 1; y < ny - 1; ++y) rho_mean += f.rho(xm, y);
    rho_mean /= (ny - 2);
    // dp/dx = c_s^2 (rho_in - rho_out) / (nx - 1); nu = (tau - 1/2)/3.
    const Real H = ny - 2, nu = 0.1;
    const Real G = (0.003 / 3.0) / (nx - 1);
    const Real umax = G * H * H / (8.0 * rho_mean * nu);
    Real num = 0.0, den = 0.0, peak = 0.0;
    for (int y = 1; y < ny - 1; ++y) {
        const Real yy = y - 0.5;
        const Real ua = 4.0 * umax * yy * (H - yy) / (H * H);
        num += (f.ux(xm, y) - ua) * (f.ux(xm, y) - ua);
        den += ua * ua;
        peak = std::max(peak, f.ux(xm, y));
    }
    INFO("u_max measured = " << peak << ", analytic = " << umax);
    INFO("L2 error = " << std::sqrt(num / den));
    CHECK(std::abs(peak / umax - 1.0) < 5e-3);
    CHECK(std::sqrt(num / den) < 5e-3);
}

TEST_CASE("Velocity inlet delivers the prescribed parabolic flow") {
    // Before 2.0.1 the inlet and outlet columns were not collided, so the
    // reconstructed populations never relaxed: a channel driven by
    // inlet_velocity = 0.01 carried 43 % more flow than prescribed and the
    // profile mid-channel was 42 % off the parabola (L2).
    SimulationParams p = channel(120, 32, 0.0, false);
    p.fluid.inlet_velocity = 0.01;
    Simulation sim(p);
    sim.initialize();
    for (int s = 0; s < 20000; ++s) sim.step();
    const auto& f = sim.lbmSolver().field();
    const Real H = 30.0, yc = 15.5;
    Real expected = 0.0;
    for (int y = 1; y < 31; ++y) { const Real eta = (y - yc) / (H / 2); expected += 0.01 * (1 - eta * eta); }
    for (int x : {1, 60, 118}) {
        Real e2 = 0.0, n2 = 0.0, flux = 0.0;
        for (int y = 1; y < 31; ++y) {
            const Real eta = (y - yc) / (H / 2);
            const Real ua = 0.01 * (1 - eta * eta);
            const Real u = f.ux(x, y);
            e2 += (u - ua) * (u - ua); n2 += ua * ua; flux += f.rho(x, y) * u;
        }
        INFO("x = " << x << ": L2 = " << std::sqrt(e2 / n2) << ", flux = " << flux
             << " (expected " << expected << ")");
        CHECK(std::sqrt(e2 / n2) < 5e-3);
        CHECK(std::abs(flux / expected - 1.0) < 5e-3);
    }
}

TEST_CASE("Shan-Chen adds no force at the open columns of a uniform fluid") {
    // The inlet and outlet columns are forced like interior nodes, so their
    // Shan-Chen stencil must be complete: a neighbour outside the domain
    // takes the local pseudopotential.  Uniform density -> zero force.
    const int nx = 16, ny = 12;
    LatticeField f(nx, ny);
    for (int y = 0; y < ny; ++y) {
        f.setCellType(0, y, CellType::INLET);
        f.setCellType(nx - 1, y, CellType::OUTLET);
    }
    for (int x = 0; x < nx; ++x) { f.setCellType(x, 0, CellType::SOLID); f.setCellType(x, ny - 1, CellType::SOLID); }
    f.setEquilibrium(1.0, 0.0, 0.0);
    f.computeMacroscopic();
    f.clearForces();
    ShanChenParams sp;
    sp.enabled = true;
    sp.G = -1.0;
    ShanChen sc(sp, BoundaryType::INLET_OUTLET);
    sc.computeForce(f);
    Real fmax = 0.0;
    for (int y = 1; y < ny - 1; ++y)
        for (int x = 0; x < nx; ++x)
            fmax = std::max(fmax, std::max(std::abs(f.Fx(x, y)), std::abs(f.Fy(x, y))));
    INFO("max |F| = " << fmax);
    CHECK(fmax < 1e-14);
}
