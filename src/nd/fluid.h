#pragma once
// SoftFlow 3.0: the lattice Boltzmann fluid, written once for 2D and 3D.
//
// One solver, templated on the lattice (D2Q9, D3Q19 or D3Q27; the dimension
// comes from L::D), with
//   * BGK, TRT (two relaxation times, magic parameter Lambda), regularised
//     BGK and MRT (orthogonal moments, d'Humieres et al. 2002) collisions,
//     all with Guo forcing;
//   * Newtonian, power-law and Carreau viscosity (local relaxation time from
//     the non-equilibrium stress, lagged by one step, clamped);
//   * per-face boundaries: periodic, wall (half-way bounce-back, optional
//     wall velocity), and on the x faces velocity or pressure planes
//     (non-equilibrium extrapolation, Guo, Zheng & Shi 2002);
//   * a solid mask for obstacles inside the domain (half-way bounce-back);
//   * a uniform body force density, and gravity weighted by the local
//     density (F = rho g).
// Structure-of-arrays storage, 64-bit indices (Grid<3>), OpenMP over z.
// A 2D lattice runs on the same code with nz = 1: its velocities have no z
// component, so the z axis is periodic and never streamed across.
// The v2.x 2D engine (capsules, IBM, quasi-2D) does not use this file, so
// its results stay bit for bit as in v2.0.3.
#include "../core/types.h"
#include "grid.h"
#include "lattice_descriptor.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace softflow::nd {

enum class LBCollision : int { BGK = 0, TRT = 1, REGULARIZED = 2, MRT = 3 };
enum class LBRheology : int { NEWTONIAN = 0, POWER_LAW = 1, CARREAU = 2 };
enum class LBFace : int { PERIODIC = 0, WALL = 1, VELOCITY = 2, PRESSURE = 3 };

struct LBFluidParams {
    Index nx = 32, ny = 32, nz = 32;
    Real tau = 0.8;                 // Newtonian relaxation time, nu = (tau - 1/2)/3
    Real rho0 = 1.0;
    LBCollision collision = LBCollision::BGK;
    Real trt_lambda = 3.0 / 16.0;   // TRT magic parameter (3/16: walls exactly half-way for Poiseuille)
    std::array<Real, 3> body_force{0.0, 0.0, 0.0};
    std::array<Real, 3> gravity{0.0, 0.0, 0.0};   // force density rho g (zero: none, same bits)
    // MRT: shear moments relax at 1/tau, odd moments at the rate set by the
    // magic parameter (as TRT), the energy (bulk) moment at mrt_s_bulk and
    // the other even moments at mrt_s_ghost (d'Humieres et al. 2002 values).
    Real mrt_lambda = 3.0 / 16.0;
    Real mrt_s_bulk = 1.19;
    Real mrt_s_ghost = 1.4;
    // Shan-Chen pseudopotential (single component, two phases; Shan & Chen
    // 1993): F = -G psi(x) sum_q w_q psi(x + c_q) c_q, off when sc_G = 0.
    // sc_eos 0: psi = rho0 (1 - exp(-rho / rho0)); 1: Carnahan-Starling
    // (Yuan & Schaefer 2006), psi = sqrt(2 (p_CS - rho cs2) / (G cs2)).
    // Walls, solid nodes and open planes take the local psi (neutral wetting).
    Real sc_G = 0.0;
    int sc_eos = 0;
    Real sc_rho0 = 1.0;
    Real sc_a = 1.0, sc_b = 4.0, sc_T = 0.06, sc_R = 1.0;
    // Free surface, mass-conserving (volume of fluid on the lattice, Koerner
    // et al. 2005, as the 2D FreeSurface): gas nodes (the empty mask) are not
    // collided; interface nodes carry a mass and exchange it across their
    // links; their populations from gas are rebuilt at fs_rho_atm; an
    // interface node fills or empties past fs_threshold (kappa).
    bool free_surface = false;
    Real fs_rho_atm = 1.0, fs_threshold = 0.002;

    // Faces in order x-, x+, y-, y+, z-, z+. A periodic axis must be periodic on both faces.
    std::array<LBFace, 6> faces{LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC,
                                LBFace::PERIODIC, LBFace::PERIODIC, LBFace::PERIODIC};
    std::array<std::array<Real, 3>, 6> wall_velocity{};  // WALL faces: tangential wall velocity
    std::array<Real, 3> inlet_velocity{0.0, 0.0, 0.0};   // VELOCITY face(s)
    Real outlet_density = 1.0;                           // PRESSURE face at x+
    Real inlet_density = 1.0;                            // PRESSURE face at x- (a density inlet)

    LBRheology rheology = LBRheology::NEWTONIAN;
    Real nn_K = 0.1, nn_n = 0.5;                          // power law: nu = K gamma_dot^(n - 1)
    Real nn_nu_0 = 0.1667, nn_nu_inf = 0.0033, nn_lambda = 3.313;  // Carreau
    Real nn_tau_min = 0.505, nn_tau_max = 2.0;
};

/// True when the library was compiled with -ffast-math: results then agree
/// to rounding (not bit for bit) between code paths that order sums differently.
bool builtWithFastMath();

template <class L> class MPIFluid;        // fluid_mpi.h, builds with SOFTFLOW_ENABLE_MPI
template <class L> class MPISuspension;

// ── Kokkos backend (stage 5): the fluid step on a device ─────────────────────
// With SOFTFLOW_ENABLE_KOKKOS the fluid can run its collision, streaming, open
// planes and macroscopic update on a Kokkos execution space: the GPU (CUDA or
// HIP builds) or the host (OpenMP or serial), the same kernels and the same
// arithmetic in the same order as the classic OpenMP code, so the host space
// gives the same bits in the strict build. The classic code stays the
// default and is not changed by this. Host copies of the fields are kept up
// to date only when they are read.

/// Scalar parameters of one step, copied to the device with each kernel.
struct LBKernelParams {
    Index N = 0;
    Index n[3] = {1, 1, 1};
    int per[3] = {1, 1, 1};
    int faces[6] = {0, 0, 0, 0, 0, 0};
    Real wall_u[6][3] = {};
    Real tau = 0.8, trt_lambda = 0.1875, mrt_lambda = 0.1875, mrt_s_bulk = 1.19, mrt_s_ghost = 1.4;
    int collision = 0, rheology = 0;
    Real nn_K = 0.1, nn_n = 0.5, nn_nu_0 = 0.1667, nn_nu_inf = 0.0033, nn_lambda = 3.313,
         nn_tau_min = 0.505, nn_tau_max = 2.0;
    Real body[3] = {0, 0, 0}, grav[3] = {0, 0, 0};
    int has_gravity = 0, has_force = 0, has_visc = 0, has_profile = 0;
    Real inlet_u[3] = {0, 0, 0};
    Real inlet_density = 1.0, outlet_density = 1.0, inlet_scale = 1.0;
};

/// Host arrays of the fluid, for copies to and from the device (sizes in entries).
struct LBHostArrays {
    Index N = 0;
    Real* f = nullptr;                       // Q N
    Real* rho = nullptr;
    Real* u[3] = {nullptr, nullptr, nullptr};
    Real* tau = nullptr;     size_t ntau = 0;
    Real* shear = nullptr;
    Real* visc = nullptr;    size_t nvisc = 0;
    std::uint8_t* solid = nullptr;
    Real* force[3] = {nullptr, nullptr, nullptr};   size_t nforce = 0;
    Real* prof[3] = {nullptr, nullptr, nullptr};    size_t nprof = 0;
    Real* M = nullptr; Real* Minv = nullptr;        size_t nM = 0;
    int* mclass = nullptr;                          size_t nclass = 0;
};

class LBDevice {
public:
    enum Group : int { POPULATIONS = 1, MACRO = 2, FORCE = 4, SETUP = 8, ALL = 15 };
    virtual ~LBDevice() = default;
    virtual void upload(int groups, const LBHostArrays& h) = 0;
    virtual void download(int groups, const LBHostArrays& h) = 0;
    virtual void collideStream(const LBKernelParams& p) = 0;
    virtual void openPlanes(const LBKernelParams& p) = 0;
    virtual void macroscopic(const LBKernelParams& p) = 0;
    // Immersed-boundary coupling (particles on the GPU): only the nodes that
    // markers touch cross between host and device.
    /// Zero the force field on the device.
    virtual void clearForce() = 0;
    /// rho, ux, uy, uz at nodes[0..n) into out (4 per node).
    virtual void gather(const Index* nodes, size_t n, Real* out) = 0;
    /// For each axis a of each node i: d = add[3i+a]; when d != 0, F_a += d and
    /// u_a += d / (2 rho), the classic immersed-boundary update.
    virtual void addForce(const Index* nodes, size_t n, const Real* add) = 0;
    // Marker sets on the device (set 0 and 1): the 4-point stencils of m
    // markers at X (3 per marker), built as the classic stencil() builds them.
    virtual void ibMarkers(int set, const Real* X, size_t m, const Index n[3], const int per[3]) = 0;
    /// Interpolated velocity at the markers: out 3 per marker, or with rho,
    /// 4 per marker (rho first).
    virtual void ibInterpolate(int set, bool rho, Real* out) = 0;
    /// Spread (val[3i+a] w_c) scale[i] of every marker i and stencil node c,
    /// summed per node in marker and stencil order, into the force field, and
    /// correct the velocity there by the sum / (2 rho), skipping zeros.
    virtual void ibSpread(int set, const Real* val, const Real* scale) = 0;
    virtual std::string name() const = 0;
};

/// Kokkos execution spaces for the fluid: 0 none (classic code), 1 Kokkos'
/// default space (the GPU in a CUDA or HIP build), 2 Kokkos' host space.
enum class LBDeviceSpace : int { NONE = 0, DEFAULT = 1, HOST = 2 };
/// Built with Kokkos (SOFTFLOW_ENABLE_KOKKOS)?
bool kokkosEnabled();
/// Name of Kokkos' default (1) or host (2) execution space, e.g. "Cuda", "OpenMP" ("" without Kokkos).
std::string kokkosSpaceName(int space);
/// Kokkos' default space is a GPU (CUDA, HIP or SYCL)?
bool kokkosHasGPU();
/// Free every device buffer and finalize Kokkos (called at exit from Python).
void kokkosFinalize();
template <class L>
std::unique_ptr<LBDevice> makeLBDevice(int space);

template <class L>
class LBFluid {
    static_assert(L::D == 2 || L::D == 3, "LBFluid needs a 2D or 3D lattice");

public:
    explicit LBFluid(const LBFluidParams& p);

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
    /// Collision, streaming and open planes, without the macroscopic update:
    /// with a force field, a coupled solver clears the field, calls
    /// updateMacroscopic() and then sets the new field (see spheres.h).
    void collideAndStream();
    void updateMacroscopic() { macroscopic(); }
    /// One-pass collision and streaming (default; the same bits as the two
    /// passes, which stay for checks and benchmarks).
    void setFusedStreaming(bool on) { fused_ = on; }
    bool fusedStreaming() const { return fused_; }
    /// Driving forces during a run (warm-up ramps, declogging pulses). The
    /// inlet scale multiplies the inlet velocity or profile (1: as set).
    void setBodyForce(const std::array<Real, 3>& F) { p_.body_force = F; }
    void setGravity(const std::array<Real, 3>& g) {
        p_.gravity = g;
        has_gravity_ = g[0] != 0.0 || g[1] != 0.0 || g[2] != 0.0;
    }
    void setInletScale(Real s) { inlet_scale_ = s; }
    Real inletScale() const { return inlet_scale_; }
    /// Checkpoint: populations, fields, local tau, force field and step.
    void save(class CheckpointWriter& w) const;
    void load(class CheckpointReader& r);

    // ── per-node force field (immersed boundary), added to the body force ──
    /// Allocate (and zero) or free the per-node force density field.
    void useForceField(bool on);
    bool hasForceField() const { return !force_[0].empty(); }
    void clearForceField();
    /// Per-node viscosity multiplier (stage 4: the inner fluid of capsules):
    /// tau_local = 1/2 + (tau - 1/2) m(n). Empty (the default): no multiplier,
    /// the same bits as before.
    void setViscosityField(std::vector<Real> m);
    void clearViscosityField() { dev_ok_ &= ~LBDevice::SETUP; visc_.clear(); }
    const std::vector<Real>& viscosityField() const { return visc_; }
    std::vector<Real>& forceField(int axis) { syncHost(LBDevice::FORCE); dev_ok_ &= ~LBDevice::FORCE; return force_[axis]; }
    const std::vector<Real>& forceField(int axis) const { syncHost(LBDevice::FORCE); return force_[axis]; }
    /// On a Kokkos device (setDevice)? Then a coupled solver can move only the
    /// nodes it needs with the two calls below instead of whole fields.
    bool onDevice() const { return dev_ != nullptr; }
    /// Device runs: rho, ux, uy, uz at the given nodes into out (4 per node).
    void gatherNodes(const std::vector<Index>& nodes, std::vector<Real>& out);
    /// Device runs: add[3i+a] to the force field of axis a at nodes[i] and
    /// correct the velocity there by add / (2 rho), skipping zeros (the
    /// immersed-boundary update the classic code does on the host).
    void addForceAtNodes(const std::vector<Index>& nodes, const std::vector<Real>& add);
    /// Device runs: immersed-boundary marker sets (particles on the GPU). See LBDevice.
    void ibMarkers(int set, const std::vector<Real>& X, const bool periodic[3]);
    void ibInterpolate(int set, bool rho, std::vector<Real>& out);
    void ibSpread(int set, const std::vector<Real>& val, const std::vector<Real>& scale);
    /// Velocity field, writable: an immersed-boundary step corrects it by f / (2 rho).
    std::vector<Real>& velocityRW(int axis) { syncHost(LBDevice::MACRO); dev_ok_ &= ~LBDevice::MACRO; return u_[axis]; }
    bool solidAt(Index n) const { return solid_[n] != 0; }
    /// Free surface: mark empty nodes (size N, x fastest) before the first step.
    void setEmptyMask(const std::vector<std::uint8_t>& mask);
    bool emptyAt(Index n) const { return !empty_.empty() && empty_[n] != 0; }
    const std::vector<std::uint8_t>& emptyMask() const { return empty_; }
    std::int64_t totalWetted() const { return wetted_; }
    /// Free surface: liquid mass, sum of rho over liquid nodes and of the
    /// mass over interface nodes (conserved to round-off).
    Real liquidMass() const;
    /// Free surface: fill fraction per node (1 liquid, m / rho interface, 0 gas).
    const std::vector<Real>& fillFraction() const { return fsFill_; }
    /// Shan-Chen pressure p = rho cs2 + G cs2 psi^2 / 2 (zero at solid and empty nodes).
    std::vector<Real> pressure() const;
    void run(std::int64_t steps) { for (std::int64_t s = 0; s < steps; ++s) step(); }
    std::int64_t currentStep() const { return step_; }
    /// Count a step without moving the fluid (runs with fluid(type="none")).
    void skipStep() { ++step_; }
    /// Run the step on a Kokkos execution space (stage 5), or on the classic
    /// code with NONE (the default). Shan-Chen and the free surface run on
    /// the classic code only.
    void setDevice(LBDeviceSpace space);
    LBDeviceSpace device() const { return dev_space_; }
    std::string deviceName() const { return dev_ ? dev_->name() : std::string("classic"); }

    // ── results ──
    const Grid<3>& grid() const { return grid_; }
    const LBFluidParams& params() const { return p_; }
    const std::vector<Real>& density() const { syncHost(LBDevice::MACRO); return rho_; }
    const std::vector<Real>& velocity(int axis) const { syncHost(LBDevice::MACRO); return u_[axis]; }
    const std::vector<Real>& distributions() const { syncHost(LBDevice::POPULATIONS); return f_; }
    /// Local relaxation time (equals tau everywhere for a Newtonian fluid).
    std::vector<Real> relaxationTime() const;
    /// Shear rate sqrt(2 S:S) from the last collision (0 at solid nodes).
    const std::vector<Real>& shearRate() const { syncHost(LBDevice::MACRO); return shear_; }
    /// Mass flux through the plane x = i: sum over fluid nodes of rho u_x.
    Real massFluxX(Index i) const;
    /// Total mass in fluid nodes.
    Real totalMass() const;
    Real viscosity() const { return (p_.tau - 0.5) / 3.0; }

private:
    template <class> friend class MPIFluid;        // stage 6: slabs and their ghost layers
    template <class> friend class MPISuspension;   // stage 6: the whole-domain mirror
    // Kokkos device (stage 5): host copies are refreshed when read
    void syncHost(int groups = LBDevice::ALL) const;   // device -> host, of what the device changed
    void hostWrite();               // the host is about to change setup or state
    void devPrepare();              // host -> device for what the host changed
    LBKernelParams kernelParams() const;
    LBHostArrays hostArrays() const;
    void macroscopicHost();
    std::unique_ptr<LBDevice> dev_;
    LBDeviceSpace dev_space_ = LBDeviceSpace::NONE;
    mutable int host_stale_ = 0;    // groups the device changed since the host copy
    int dev_ok_ = 0;                // groups the device holds up to date
    void collide();
    void collideNode(Index n, Real* out);   // post-collision populations of node n
    static constexpr int kBlock = 8;
    void collideBlock(Index n0, Real (*out)[kBlock]);   // collideNode() for 8 consecutive nodes
    void stream();
    void collideStream();                   // collide() then stream() in one pass
    bool fused_ = true;
    void openPlanes();
    void macroscopic();
    void shanChenForces();
    Real psi(Real rho) const;
    void freeSurfaceStep();
    void fsInit();
    void fsExchange();
    Index fsNeighbour(Index n, int q) const;
    Real tauFromShear(Real gamma_dot) const;
    /// Total force density at node n: the body force plus the force field.
    /// Without a field this is the body force alone, the same bits as before.
    void nodeForce(Index n, Real F[3]) const { nodeForce(n, rho_[n], F); }
    /// The same with gravity weighted by the given density.
    void nodeForce(Index n, Real rho, Real F[3]) const {
        if (force_[0].empty()) {
            F[0] = p_.body_force[0]; F[1] = p_.body_force[1]; F[2] = p_.body_force[2];
        } else {
            for (int a = 0; a < 3; ++a) F[a] = p_.body_force[a] + force_[a][static_cast<size_t>(n)];
        }
        if (has_gravity_)
            for (int a = 0; a < 3; ++a) F[a] += rho * p_.gravity[a];
        if (!scF_[0].empty())
            for (int a = 0; a < 3; ++a) F[a] += scF_[a][static_cast<size_t>(n)];
    }
    void buildMRT();

    LBFluidParams p_;
    Grid<3> grid_;
    Index N_;
    std::vector<Real> f_, ftmp_;
    std::vector<Real> rho_;
    std::array<std::vector<Real>, 3> u_;
    std::vector<Real> tau_;        // local tau (non-Newtonian only)
    std::vector<Real> visc_;       // viscosity multiplier per node (empty: none)
    std::vector<Real> shear_;
    std::vector<std::uint8_t> solid_;
    std::array<std::vector<Real>, 3> inlet_profile_;
    std::array<std::vector<Real>, 3> force_;   // per-node force density (empty: none)
    std::array<std::vector<Real>, 3> scF_;     // Shan-Chen force (empty: off)
    std::vector<std::uint8_t> empty_;          // free surface: 1 = gas node
    enum : std::uint8_t { FS_GAS = 0, FS_INTERFACE = 1, FS_LIQUID = 2, FS_OTHER = 3 };
    std::vector<std::uint8_t> fsState_;        // gas, interface, liquid (solid: other)
    std::vector<Real> fsMass_, fsFill_;        // interface mass and fill fraction
    bool fs_ready_ = false, fs_pending_ = false;
    std::int64_t wetted_ = 0;
    std::int64_t step_ = 0;
    // Set only while an MPI run writes or reads a checkpoint: the populations
    // go through these, slab by slab, instead of being held whole in f_. A
    // one-process run leaves them null and writes and reads f_ directly. They
    // exist because the populations are the one field an MPI rank must not
    // hold for the whole box. See fluid_mpi.cpp.
    std::function<void(CheckpointWriter&)> save_f_;
    std::function<void(CheckpointReader&)> load_f_;
    bool has_gravity_ = false;
    Real inlet_scale_ = 1.0;
    // MRT: orthonormal-row moment matrix (Q x Q, row-major), its inverse, and
    // the class of each moment (0 conserved, 1 shear, 2 bulk, 3 odd, 4 ghost)
    std::vector<Real> mrtM_, mrtMinv_;
    std::vector<int> mrtClass_;
};

extern template class LBFluid<D2Q9Lattice>;
extern template class LBFluid<D3Q19Lattice>;
extern template class LBFluid<D3Q27Lattice>;

}  // namespace softflow::nd
