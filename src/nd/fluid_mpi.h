#pragma once
// SoftFlow 3.0 stage 6: the 3D fluid split across MPI processes.
//
// The domain is cut into slabs along z, one per process (rank), as even as
// the node count allows. Each rank runs the classic LBFluid on its slab
// plus one ghost layer on each side that has a neighbouring rank. After
// every step a rank copies its first and last owned layers (populations,
// density, velocity, local relaxation time, shear rate) into the ghost
// layers of its neighbours. A ghost layer then holds exactly its
// neighbour's state, so in the next step it collides as the neighbour
// does and streams the same populations into the owned layer: every owned
// node sees the same inputs as in one process and the results are the same
// bits for any number of ranks. A z wall stays a wall on the first and last
// rank; inside, a ghost side is a local wall that only the ghost layer
// touches. Fields come back as whole-domain arrays on every rank.
//
// Particles (MPISuspension): every rank keeps all particles and runs them
// the same way against a whole-domain copy of the fluid's density and
// velocity (a "mirror" without populations), gathered after the fluid step;
// the immersed-boundary force and the velocity it corrects go back to each
// slab. The particle work is repeated on every rank, the fluid work is
// split, and the results are again the same bits as one process.
//
// Not yet under MPI: scalars, Shan-Chen, the free surface, the Kokkos
// backend, and 2D lattices (no z axis to cut).
#include "fluid.h"
#include "spheres.h"

#include <mpi.h>

#include <memory>
#include <string>
#include <vector>

namespace softflow::nd {

/// Start MPI if it is not running yet (MPI_THREAD_FUNNELED, for OpenMP inside a rank).
void mpiEnsureInit();
/// Finalize MPI if this library started it (called at exit from Python).
void mpiFinalizeIfOurs();
int mpiWorldRank();
int mpiWorldSize();

template <class L> class MPISuspension;

template <class L>
class MPIFluid {
    static_assert(L::D == 3, "MPIFluid: the slabs are cut along z, so the lattice must be 3D");

public:
    /// p describes the whole domain; every rank passes the same p.
    explicit MPIFluid(const LBFluidParams& p, MPI_Comm comm = MPI_COMM_WORLD);

    int rank() const { return rank_; }
    int size() const { return size_; }
    /// First owned global z layer and number of owned layers of this rank.
    Index zBegin() const { return z0_; }
    Index zCount() const { return nzl_; }

    // ── setup, with whole-domain arrays (x fastest), the same on every rank ──
    void setSolidMask(const std::vector<std::uint8_t>& mask);
    void setInletProfile(const std::vector<Real>& ux, const std::vector<Real>& uy, const std::vector<Real>& uz);
    void initialize(const std::array<Real, 3>& u = {0.0, 0.0, 0.0});
    void initializeFields(const std::vector<Real>& rho, const std::vector<Real>& ux,
                          const std::vector<Real>& uy, const std::vector<Real>& uz);
    void setBodyForce(const std::array<Real, 3>& F) { local_->setBodyForce(F); }
    void setGravity(const std::array<Real, 3>& g) { local_->setGravity(g); }
    void setInletScale(Real s) { local_->setInletScale(s); }

    // ── run ──
    void step();
    void run(std::int64_t steps) { for (std::int64_t s = 0; s < steps; ++s) step(); }
    std::int64_t currentStep() const { return local_->currentStep(); }

    // ── whole-domain results on every rank (collective calls) ──
    std::vector<Real> density() const { return gather(local_->rho_); }
    std::vector<Real> velocity(int axis) const { return gather(local_->u_[axis]); }
    std::vector<Real> shearRate() const { return gather(local_->shear_); }
    std::vector<Real> relaxationTime() const;
    std::vector<Real> distributions() const;
    /// Sums over ranks: the same to rounding as one process (the order of the sum differs).
    Real massFluxX(Index i) const;
    Real totalMass() const;

    /// Checkpoint in the one-process format, written and read by rank 0, so a
    /// run can restart on any number of ranks (or on one).
    void saveCheckpoint(const std::string& path) const;
    void loadCheckpoint(const std::string& path);

    const LBFluidParams& params() const { return p_; }
    const LBFluid<L>& local() const { return *local_; }

private:
    friend class MPISuspension<L>;
    Index localZ(Index zl) const;
    template <class T>
    std::vector<T> sliceOf(const std::vector<T>& global) const;                 // global z of local layer zl
    std::vector<Real> slice(const std::vector<Real>& global) const;   // incl. ghost layers
    std::vector<Real> gather(const std::vector<Real>& local) const;   // owned layers of all ranks
    void refreshGhosts();
    void readOwnSlab(const std::string& path);   // loadCheckpoint's non-collective part
    int layerValues() const;

    LBFluidParams p_;
    MPI_Comm comm_;
    int rank_ = 0, size_ = 1;
    Index nx_ = 0, ny_ = 0, nz_ = 0, nxy_ = 0;
    Index z0_ = 0, nzl_ = 0;
    int lo_ = 0, hi_ = 0;                         // ghost layer below / above
    int below_ = MPI_PROC_NULL, above_ = MPI_PROC_NULL;
    std::vector<int> counts_, displs_;            // owned nodes per rank, for gathers
    std::vector<std::uint8_t> solid_full_;        // the whole-domain solid mask
    std::unique_ptr<LBFluid<L>> local_;
};

/// Particles in an MPI run: every rank holds all of them (see the top of this file).
template <class L>
class MPISuspension {
public:
    MPISuspension(MPIFluid<L>& fluid, const SphereParams& p);
    /// The particles, for setup and results: the same on every rank.
    SphereSuspension<L>& suspension() { return *sus_; }
    void step();
    void run(std::int64_t steps) { for (std::int64_t s = 0; s < steps; ++s) step(); }
    /// One-process checkpoint format (suspension and fluid), written by rank 0.
    void saveCheckpoint(const std::string& path);
    void loadCheckpoint(const std::string& path);

private:
    void toMirror();       // gathered density and velocity
    void fromMirror();     // force field and corrected velocity back to the slab
    MPIFluid<L>& f_;
    std::unique_ptr<LBFluid<L>> mirror_;
    std::unique_ptr<SphereSuspension<L>> sus_;
};

}  // namespace softflow::nd
