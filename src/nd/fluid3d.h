#pragma once
// SoftFlow 3.0 stage 1: three-dimensional lattice Boltzmann fluid.
//
// One solver, templated on the lattice (D3Q19 or D3Q27), with
//   * BGK, TRT (two relaxation times, magic parameter Lambda) and
//     regularised BGK collisions, all with Guo forcing;
//   * Newtonian, power-law and Carreau viscosity (local relaxation time from
//     the non-equilibrium stress, lagged by one step, clamped);
//   * per-face boundaries: periodic, wall (half-way bounce-back, optional
//     wall velocity), and on the x faces velocity or pressure planes
//     (non-equilibrium extrapolation, Guo, Zheng & Shi 2002);
//   * a solid mask for obstacles inside the domain (half-way bounce-back);
//   * a uniform body force density.
// Structure-of-arrays storage, 64-bit indices (Grid<3>), OpenMP over z.
// The 2D engine does not use this file.
#include "../core/types.h"
#include "grid.h"
#include "lattice_descriptor.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace softflow::nd {

enum class Collision3D : int { BGK = 0, TRT = 1, REGULARIZED = 2 };
enum class Rheology3D : int { NEWTONIAN = 0, POWER_LAW = 1, CARREAU = 2 };
enum class Face3D : int { PERIODIC = 0, WALL = 1, VELOCITY = 2, PRESSURE = 3 };

struct Fluid3DParams {
    Index nx = 32, ny = 32, nz = 32;
    Real tau = 0.8;                 // Newtonian relaxation time, nu = (tau - 1/2)/3
    Real rho0 = 1.0;
    Collision3D collision = Collision3D::BGK;
    Real trt_lambda = 3.0 / 16.0;   // TRT magic parameter (3/16: walls exactly half-way for Poiseuille)
    std::array<Real, 3> body_force{0.0, 0.0, 0.0};

    // Faces in order x-, x+, y-, y+, z-, z+. A periodic axis must be periodic on both faces.
    std::array<Face3D, 6> faces{Face3D::PERIODIC, Face3D::PERIODIC, Face3D::PERIODIC,
                                Face3D::PERIODIC, Face3D::PERIODIC, Face3D::PERIODIC};
    std::array<std::array<Real, 3>, 6> wall_velocity{};  // WALL faces: tangential wall velocity
    std::array<Real, 3> inlet_velocity{0.0, 0.0, 0.0};   // VELOCITY face(s)
    Real outlet_density = 1.0;                           // PRESSURE face(s)

    Rheology3D rheology = Rheology3D::NEWTONIAN;
    Real nn_K = 0.1, nn_n = 0.5;                          // power law: nu = K gamma_dot^(n - 1)
    Real nn_nu_0 = 0.1667, nn_nu_inf = 0.0033, nn_lambda = 3.313;  // Carreau
    Real nn_tau_min = 0.505, nn_tau_max = 2.0;
};

template <class L>
class Fluid3D {
    static_assert(L::D == 3, "Fluid3D needs a 3D lattice");

public:
    explicit Fluid3D(const Fluid3DParams& p);

    // ── setup ──
    void setSolid(Index x, Index y, Index z, bool solid);
    bool isSolid(Index x, Index y, Index z) const { return solid_[grid_.index({{x, y, z}})] != 0; }
    void setSolidMask(const std::vector<std::uint8_t>& mask);   // size N, x fastest
    /// Inlet velocity per (y, z) node for a VELOCITY face, each of size ny*nz
    /// (index y + ny z). Overrides inlet_velocity. Empty vectors clear it.
    void setInletProfile(const std::vector<Real>& ux, const std::vector<Real>& uy,
                         const std::vector<Real>& uz);
    /// Equilibrium everywhere at rho0 and velocity u.
    void initialize(const std::array<Real, 3>& u = {0.0, 0.0, 0.0});
    /// Equilibrium from given fields (size N each, x fastest).
    void initializeFields(const std::vector<Real>& rho, const std::vector<Real>& ux,
                          const std::vector<Real>& uy, const std::vector<Real>& uz);

    // ── run ──
    void step();
    void run(std::int64_t steps) { for (std::int64_t s = 0; s < steps; ++s) step(); }
    std::int64_t currentStep() const { return step_; }

    // ── results ──
    const Grid<3>& grid() const { return grid_; }
    const Fluid3DParams& params() const { return p_; }
    const std::vector<Real>& density() const { return rho_; }
    const std::vector<Real>& velocity(int axis) const { return u_[axis]; }
    const std::vector<Real>& distributions() const { return f_; }
    /// Local relaxation time (equals tau everywhere for a Newtonian fluid).
    std::vector<Real> relaxationTime() const;
    /// Shear rate sqrt(2 S:S) from the last collision (0 at solid nodes).
    const std::vector<Real>& shearRate() const { return shear_; }
    /// Mass flux through the plane x = i: sum over fluid nodes of rho u_x.
    Real massFluxX(Index i) const;
    /// Total mass in fluid nodes.
    Real totalMass() const;
    Real viscosity() const { return (p_.tau - 0.5) / 3.0; }

private:
    void collide();
    void stream();
    void openPlanes();
    void macroscopic();
    Real tauFromShear(Real gamma_dot) const;

    Fluid3DParams p_;
    Grid<3> grid_;
    Index N_;
    std::vector<Real> f_, ftmp_;
    std::vector<Real> rho_;
    std::array<std::vector<Real>, 3> u_;
    std::vector<Real> tau_;        // local tau (non-Newtonian only)
    std::vector<Real> shear_;
    std::vector<std::uint8_t> solid_;
    std::array<std::vector<Real>, 3> inlet_profile_;
    std::int64_t step_ = 0;
};

extern template class Fluid3D<D3Q19Lattice>;
extern template class Fluid3D<D3Q27Lattice>;

}  // namespace softflow::nd
