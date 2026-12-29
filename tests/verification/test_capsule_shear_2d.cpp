// V&V (v2.0.3): steady deformation and tilt of a 2D elastic capsule in
// linear shear, the standard 2D benchmark.
//
// SoftFlow capsules are 2D rings, so they must be compared with 2D results,
// not with 3D spherical-capsule results such as D = 25 Ca / 4 or the
// Lac et al. (2004) curves. A ring whose only elasticity is tension along
// the membrane, enclosing a fixed area, can change shape with a uniform
// stretch that is only second order in the deformation, so D is not linear
// in Ca at small Ca (here D = 0.26 at Ca = 0.0125, where 25 Ca / 4 = 0.08).
//
// The 2D references use a ring with the linear tension law T = E (lambda - 1),
// no bending, and Ca = mu gamma_dot R / E:
//   Breyiannis & Pozrikidis, Theor. Comput. Fluid Dyn. 13, 327 (2000);
//   Mendez, Gibaud & Nicoud, J. Comput. Phys. (2014),
//   doi:10.1016/j.jcp.2013.08.061, Fig. 8
//   (Ca = 0.003125, 0.0125, 0.05, 0.125, domain 100 R, Re = 0.001);
//   Di Pietro, Mendez & Spadotto (2026), Ca = 0.0031 to 0.125.
// SoftFlow's HOOKEAN law is that same tension law (k_stretch = E).
//
// Those references give their results only as curves, so the test checks
// what can be checked without reading values off a figure, and writes D and
// the tilt angle to the V&V dump (capsule_shear_2d.csv) for comparison with
// the curves:
//   - steady state reached, area conserved;
//   - resolution: R = 8 and R = 12 at the same Ca, Re_p and confinement
//     agree (D within 2 %, tilt within 1 degree);
//   - D rises and the tilt falls as Ca grows.
// Confinement 2R/H = 0.1 (the references use about 0.02, so expect small
// differences), particle Reynolds number gamma_dot R^2 / nu = 0.16.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "engine/simulation.h"
#include "membrane/capsule_system.h"
#include "core/parameters.h"

#include <cmath>
#include "vv_dump.h"

using namespace softflow;

namespace {

struct Steady { Real D, theta_deg, dD_rel, area_err; };

// R in lattice units; H = 20 R and U_w = 0.02 * 8 / R keep the confinement
// and the particle Reynolds number fixed when R changes.
Steady runCa(Real Ca, Real R) {
    const int L = static_cast<int>(std::lround(20.0 * R));
    SimulationParams p;
    p.nx = L;
    p.ny = L + 2;                                // H = ny - 2 = 20 R
    p.fluid.tau = 0.8;                           // nu = 0.1
    p.fluid.boundary_type = BoundaryType::PERIODIC;
    p.fluid.collision_model = CollisionModel::REGULARIZED;
    const Real U_w = 0.02 * 8.0 / R;
    p.fluid.top_wall_velocity = +U_w;
    p.fluid.bottom_wall_velocity = -U_w;
    p.scalar.enabled = false;
    p.enable_stability_checks = false;
    p.metrics_interval = 0;
    p.vtk_dump_every = p.csv_dump_every = p.probe_dump_every = p.stats_dump_every = 0;
    p.rng_seed = 1;
    p.output_dir = "/tmp/softflow_vv_capsule_shear_2d";

    Simulation sim(p);
    sim.initialize();

    const Real H = static_cast<Real>(p.ny - 2);
    const Real gamma_dot = 2.0 * U_w / H;
    const Real mu = (p.fluid.tau - 0.5) / 3.0;

    MembraneParams mp;
    mp.model = MembraneModel::HOOKEAN;
    mp.k_stretch = mu * gamma_dot * R / Ca;      // E in T = E (lambda - 1)
    mp.k_bend = 0.0;
    mp.k_perimeter = 0.0;
    mp.k_area = 0.05;                             // only curbs IBM area leakage
    mp.gamma_visc = 0.0;
    mp.eta_membrane = 0.0;
    sim.capsules().addCapsule(Vec2d{p.nx / 2.0, p.ny / 2.0}, R,
                              Capsule::computeOptimalNodes(R), mp, 0);
    const Real A0 = sim.capsules()[0].area();

    // 10 shear times (gamma_dot t = 10) to reach the steady shape.
    const int t_shear = static_cast<int>(1.0 / gamma_dot);
    for (int s = 0; s < 9 * t_shear; ++s) sim.step();
    const Real D9 = sim.capsules()[0].deformationIndex();
    for (int s = 0; s < t_shear; ++s) sim.step();
    const auto& c = sim.capsules()[0];
    const Real D = c.deformationIndex();
    return {D, c.inclinationAngle() * 180.0 / M_PI,
            std::abs(D - D9) / D, std::abs(c.area() - A0) / A0};
}

} // namespace

TEST_CASE("2D capsule in shear: steady, resolved, and D rises with Ca") {
    const Real Ca[3] = {0.0125, 0.05, 0.1};
    Steady r[3];
    FILE* out = vv::open("capsule_shear_2d", "Ca,R,D,theta_deg");
    for (int i = 0; i < 3; ++i) {
        r[i] = runCa(Ca[i], 8.0);
        INFO("Ca = " << Ca[i] << ": D = " << r[i].D << ", theta = " << r[i].theta_deg);
        if (out) std::fprintf(out, "%.5f,8,%.6e,%.4f\n", Ca[i], r[i].D, r[i].theta_deg);
        CHECK(r[i].dD_rel < 0.01);        // steady over the last shear time
        CHECK(r[i].area_err < 1e-3);      // area conserved
    }
    const Steady fine = runCa(0.05, 12.0);
    if (out) std::fprintf(out, "0.05000,12,%.6e,%.4f\n", fine.D, fine.theta_deg);
    vv::close(out);

    INFO("Ca = 0.05: D(R=8) = " << r[1].D << ", D(R=12) = " << fine.D
         << "; theta " << r[1].theta_deg << " vs " << fine.theta_deg);
    CHECK(std::abs(fine.D - r[1].D) / fine.D < 0.02);
    CHECK(std::abs(fine.theta_deg - r[1].theta_deg) < 1.0);

    CHECK(r[0].D < r[1].D);
    CHECK(r[1].D < r[2].D);
    CHECK(r[0].theta_deg > r[1].theta_deg);
    CHECK(r[1].theta_deg > r[2].theta_deg);
    CHECK(r[0].theta_deg < 45.0);
}
