#pragma once
// SoftFlow 3.0: scalar transport in 3D, the counterpart of the 2D
// advection-diffusion solver (lbm/advection_diffusion.h).
//
// Each species is a D3Q7 lattice-Boltzmann field advected by the fluid's
// velocity: populations g_q with weights 1/4 (rest) and 1/8 (the six
// neighbours), c_s^2 = 1/4, linear equilibrium g_q^eq = w_q C (1 + 4 c_q.u),
// BGK with tau = 4 D + 1/2, so D = (tau - 1/2)/4 (e.g. Krueger et al. 2017,
// The Lattice Boltzmann Method, ch. 8). The collision is the 2D code's
// non-negative one: where the plain update would make a population
// negative, only the flux part of the non-equilibrium is kept and, if needed,
// scaled down, so mass is conserved to round-off and nothing is clipped.
//
// Boundaries follow the fluid's faces: periodic faces wrap; walls and solid
// nodes bounce back (zero flux, exact mass conservation); a velocity inlet
// fixes C at the inlet's first layer and sends in equilibrium populations at
// the inlet concentration; the opposite (outlet) face lets the scalar leave
// with a zero-gradient condition.
//
// Sources: amounts spread to the fluid nodes with the 4-point Peskin kernel,
// restricted to fluid nodes (an amount never lands in a wall), and added to
// the populations as w_q dC, which keeps the local fluxes.

#include "fluid.h"
#include "membrane3d.h"   // V3

#include <array>
#include <vector>

namespace softflow::nd {

template <class L> class SphereSuspension;

/// Source and sink of a particle type (the 2D scalar_source options), per
/// unit area of the particle's surface and per step:
///   constant rates: release_rate - min(absorption_rate, C_surface);
///   first-order leaching: k_leach (C_in - C_surface), C_in = C_eq, or
///     C_eq M / M_p_initial for a finite reservoir M (M_p_initial > 0);
///   Langmuir adsorption on the surface: dGamma/dt = k_adsorb C (1 - Gamma /
///     Gamma_max) - k_desorb Gamma, the adsorbed amount taken from the fluid.
/// Every exchange conserves mass (fluid + adsorbed + reservoir).
struct ScalarSource3D {
    Real release_rate = 0.0, absorption_rate = 0.0;
    Real k_leach = 0.0, C_eq = 0.0, M_p_initial = 0.0;
    Real k_adsorb = 0.0, k_desorb = 0.0, Gamma_max = 1.0;
};

struct ScalarParams3D {
    int n_species = 1;
    std::vector<Real> diffusivity{0.01};          // per species
    std::vector<Real> inlet_concentration{0.0};   // per species, at a velocity inlet
};

class Scalar3D {
public:
    static constexpr int Q = 7;
    Scalar3D(const LBFluidParams& fluid, const ScalarParams3D& p);

    void initialize(Real C0 = 0.0);
    /// C = value in the box [x0, x1] x [y0, y1] x [z0, z1] of node indices (inclusive).
    void setRegion(const std::array<Index, 3>& lo, const std::array<Index, 3>& hi, Real C, int species = 0);
    /// One step with the fluid's current velocity and solid nodes.
    template <class L>
    void step(const LBFluid<L>& fluid);

    /// Add `amount` (mass) at point x, spread over fluid nodes; returns what
    /// was added (0 if no fluid node is in reach). A negative amount removes
    /// mass, at most what the kernel's nodes hold.
    template <class L>
    Real addAt(const LBFluid<L>& fluid, const V3& x, Real amount, int species = 0);
    /// Concentration interpolated with the same kernel (fluid nodes only).
    template <class L>
    Real sample(const LBFluid<L>& fluid, const V3& x, int species = 0) const;

    const std::vector<Real>& concentration(int species = 0) const { return C_[static_cast<size_t>(species)]; }
    std::vector<Real>& concentrationRW(int species = 0) { return C_[static_cast<size_t>(species)]; }
    const std::vector<Real>& populations(int species = 0) const { return g_[static_cast<size_t>(species)]; }
    std::vector<Real>& populationsRW(int species = 0) { return g_[static_cast<size_t>(species)]; }
    /// Recompute C from the populations (after loading populations).
    void syncConcentration();
    Real totalMass(int species = 0) const;
    /// Checkpoint: populations, concentrations and the source book-keeping.
    void save(class CheckpointWriter& w) const;
    void load(class CheckpointReader& r);

    /// Sources and sinks on the capsules and spheres of a suspension, by type
    /// (cap_type[i], sphere_type[j] index `sources`; -1 or past the end: none).
    template <class L>
    void applySources(const SphereSuspension<L>& sus, const std::vector<int>& cap_type,
                      const std::vector<int>& sphere_type, const std::vector<ScalarSource3D>& sources);
    /// Per particle (capsules first, then spheres): amount released and absorbed
    /// so far (all species), reservoir left (-1: unlimited), amount adsorbed now.
    const std::vector<Real>& released() const { return released_; }
    const std::vector<Real>& absorbed() const { return absorbed_; }
    const std::vector<Real>& reservoir() const { return reservoir_; }
    std::vector<Real> adsorbed() const;
    int numSpecies() const { return ns_; }
    Real diffusivity(int s) const { return D_[static_cast<size_t>(s)]; }
    const Grid<3>& grid() const { return grid_; }

    static constexpr int cx[Q] = {0, 1, -1, 0, 0, 0, 0};
    static constexpr int cy[Q] = {0, 0, 0, 1, -1, 0, 0};
    static constexpr int cz[Q] = {0, 0, 0, 0, 0, 1, -1};
    static constexpr int opp[Q] = {0, 2, 1, 4, 3, 6, 5};
    static constexpr Real w[Q] = {0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125};

private:
    template <class L>
    void kernel(const LBFluid<L>& fluid, const V3& x, Index* node, Real* wt, int& count) const;

    Grid<3> grid_;
    std::array<LBFace, 6> faces_;
    int ns_;
    std::vector<Real> D_, tau_, Cin_;
    std::vector<std::vector<Real>> g_, post_, C_;
    // source book-keeping, per particle (capsules, then spheres)
    std::vector<Real> released_, absorbed_, reservoir_;
    std::vector<std::vector<std::vector<Real>>> gamma_;   // [particle][species][point]
    bool sources_started_ = false;
};

}  // namespace softflow::nd
