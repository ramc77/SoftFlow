// SoftFlow 3.0 stage 6: the 3D fluid in z slabs over MPI ranks. See fluid_mpi.h.
#include "fluid_mpi.h"

#include "checkpoint_io.h"

#include <algorithm>
#include <stdexcept>

namespace softflow::nd {

namespace {
bool g_we_started_mpi = false;
}

void mpiEnsureInit() {
    int on = 0;
    MPI_Initialized(&on);
    if (on) return;
    int provided = 0;
    MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
    g_we_started_mpi = true;
}

void mpiFinalizeIfOurs() {
    int on = 0, off = 0;
    MPI_Initialized(&on);
    MPI_Finalized(&off);
    if (on && !off && g_we_started_mpi) MPI_Finalize();
}

int mpiWorldRank() {
    mpiEnsureInit();
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

int mpiWorldSize() {
    mpiEnsureInit();
    int s = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

template <class L>
MPIFluid<L>::MPIFluid(const LBFluidParams& p, MPI_Comm comm) : p_(p), comm_(comm) {
    mpiEnsureInit();
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);
    nx_ = p.nx; ny_ = p.ny; nz_ = p.nz; nxy_ = nx_ * ny_;
    if (p.sc_G != 0.0 || p.free_surface)
        throw std::invalid_argument("MPI: Shan-Chen and the free surface run on one process only so far");
    if (nz_ < size_)
        throw std::invalid_argument("MPI: nz = " + std::to_string(nz_) + " is less than the " +
                                    std::to_string(size_) + " ranks; each rank needs at least one z layer");
    const Index base = nz_ / size_, rem = nz_ % size_;
    nzl_ = base + (rank_ < rem ? 1 : 0);
    z0_ = rank_ * base + std::min<Index>(rank_, rem);
    const bool zper = p.faces[4] == LBFace::PERIODIC;
    if (size_ > 1) {
        lo_ = (zper || rank_ > 0) ? 1 : 0;
        hi_ = (zper || rank_ < size_ - 1) ? 1 : 0;
        if (lo_) below_ = (rank_ - 1 + size_) % size_;
        if (hi_) above_ = (rank_ + 1) % size_;
    }
    LBFluidParams lp = p;
    lp.nz = nzl_ + lo_ + hi_;
    if (lo_) { lp.faces[4] = LBFace::WALL; lp.wall_velocity[4] = {0.0, 0.0, 0.0}; }
    if (hi_) { lp.faces[5] = LBFace::WALL; lp.wall_velocity[5] = {0.0, 0.0, 0.0}; }
    if (size_ > 1 && zper && !(lo_ && hi_)) throw std::logic_error("MPI: periodic z needs ghosts on both sides");
    if (size_ == 1) lp = p;                       // one rank: the whole domain, as without MPI
    local_ = std::make_unique<LBFluid<L>>(lp);
    counts_.assign(static_cast<size_t>(size_), 0);
    displs_.assign(static_cast<size_t>(size_), 0);
    for (int r = 0; r < size_; ++r) {
        const Index nl = base + (r < rem ? 1 : 0), z0 = r * base + std::min<Index>(r, rem);
        if (nl * nxy_ > static_cast<Index>(0x7fffffff))
            throw std::invalid_argument("MPI: a slab of more than 2^31 nodes; use more ranks");
        counts_[static_cast<size_t>(r)] = static_cast<int>(nl * nxy_);
        displs_[static_cast<size_t>(r)] = static_cast<int>(z0 * nxy_);
    }
}

template <class L>
Index MPIFluid<L>::localZ(Index zl) const {
    return ((z0_ - lo_ + zl) % nz_ + nz_) % nz_;
}

template <class L>
template <class T>
std::vector<T> MPIFluid<L>::sliceOf(const std::vector<T>& g) const {
    if (static_cast<Index>(g.size()) != nxy_ * nz_) throw std::invalid_argument("MPI: field size != nx*ny*nz");
    const Index nzloc = local_->grid().n[2];
    std::vector<T> out(static_cast<size_t>(nxy_ * nzloc));
    for (Index zl = 0; zl < nzloc; ++zl) {
        const Index zg = localZ(zl);
        std::copy(g.begin() + zg * nxy_, g.begin() + (zg + 1) * nxy_, out.begin() + zl * nxy_);
    }
    return out;
}

template <class L>
std::vector<Real> MPIFluid<L>::slice(const std::vector<Real>& g) const {
    if (static_cast<Index>(g.size()) != nxy_ * nz_) throw std::invalid_argument("MPI: field size != nx*ny*nz");
    const Index nzloc = local_->grid().n[2];
    std::vector<Real> out(static_cast<size_t>(nxy_ * nzloc));
    for (Index zl = 0; zl < nzloc; ++zl) {
        const Index zg = localZ(zl);
        std::copy(g.begin() + zg * nxy_, g.begin() + (zg + 1) * nxy_, out.begin() + zl * nxy_);
    }
    return out;
}

template <class L>
std::vector<Real> MPIFluid<L>::gather(const std::vector<Real>& v) const {
    std::vector<Real> out(static_cast<size_t>(nxy_ * nz_));
    if (v.empty()) return std::vector<Real>();
    MPI_Allgatherv(v.data() + lo_ * nxy_, static_cast<int>(nzl_ * nxy_), MPI_DOUBLE, out.data(), counts_.data(),
                   displs_.data(), MPI_DOUBLE, comm_);
    return out;
}

template <class L>
void MPIFluid<L>::setSolidMask(const std::vector<std::uint8_t>& mask) {
    if (static_cast<Index>(mask.size()) != nxy_ * nz_) throw std::invalid_argument("MPI: mask size != nx*ny*nz");
    const Index nzloc = local_->grid().n[2];
    std::vector<std::uint8_t> m(static_cast<size_t>(nxy_ * nzloc));
    for (Index zl = 0; zl < nzloc; ++zl) {
        const Index zg = localZ(zl);
        std::copy(mask.begin() + zg * nxy_, mask.begin() + (zg + 1) * nxy_, m.begin() + zl * nxy_);
    }
    local_->setSolidMask(m);
    solid_full_ = mask;
}

template <class L>
void MPIFluid<L>::setInletProfile(const std::vector<Real>& ux, const std::vector<Real>& uy,
                                  const std::vector<Real>& uz) {
    if (ux.empty() && uy.empty() && uz.empty()) { local_->setInletProfile({}, {}, {}); return; }
    const size_t m = static_cast<size_t>(ny_ * nz_);
    if (ux.size() != m || uy.size() != m || uz.size() != m)
        throw std::invalid_argument("MPI: inlet profile size != ny*nz");
    const Index nzloc = local_->grid().n[2];
    std::array<std::vector<Real>, 3> loc;
    const std::vector<Real>* src[3] = {&ux, &uy, &uz};
    for (int a = 0; a < 3; ++a) {
        loc[a].resize(static_cast<size_t>(ny_ * nzloc));
        for (Index zl = 0; zl < nzloc; ++zl) {
            const Index zg = localZ(zl);
            std::copy(src[a]->begin() + zg * ny_, src[a]->begin() + (zg + 1) * ny_, loc[a].begin() + zl * ny_);
        }
    }
    local_->setInletProfile(loc[0], loc[1], loc[2]);
}

template <class L>
void MPIFluid<L>::initialize(const std::array<Real, 3>& u) {
    local_->initialize(u);
    // the ghosts already hold the neighbours' state: equilibrium at rho0, u
}

template <class L>
void MPIFluid<L>::initializeFields(const std::vector<Real>& rho, const std::vector<Real>& ux,
                                   const std::vector<Real>& uy, const std::vector<Real>& uz) {
    local_->initializeFields(slice(rho), slice(ux), slice(uy), slice(uz));
}

template <class L>
int MPIFluid<L>::layerValues() const {
    return L::Q + 4 + 1 + (local_->tau_.empty() ? 0 : 1);   // f, rho, u, shear, local tau
}

template <class L>
void MPIFluid<L>::refreshGhosts() {
    if (size_ == 1) return;
    LBFluid<L>& f = *local_;
    const Index N = f.N_;
    const int nv = layerValues();
    const size_t layer = static_cast<size_t>(nxy_ * nv);
    std::vector<Real> sendbuf(layer), recvbuf(layer);
    auto pack = [&](Index zl) {
        const Index o = zl * nxy_;
        size_t k = 0;
        for (int q = 0; q < L::Q; ++q)
            for (Index i = 0; i < nxy_; ++i) sendbuf[k++] = f.f_[static_cast<size_t>(q * N + o + i)];
        for (Index i = 0; i < nxy_; ++i) sendbuf[k++] = f.rho_[static_cast<size_t>(o + i)];
        for (int a = 0; a < 3; ++a)
            for (Index i = 0; i < nxy_; ++i) sendbuf[k++] = f.u_[a][static_cast<size_t>(o + i)];
        for (Index i = 0; i < nxy_; ++i) sendbuf[k++] = f.shear_[static_cast<size_t>(o + i)];
        if (!f.tau_.empty())
            for (Index i = 0; i < nxy_; ++i) sendbuf[k++] = f.tau_[static_cast<size_t>(o + i)];
    };
    auto unpack = [&](Index zl) {
        const Index o = zl * nxy_;
        size_t k = 0;
        for (int q = 0; q < L::Q; ++q)
            for (Index i = 0; i < nxy_; ++i) f.f_[static_cast<size_t>(q * N + o + i)] = recvbuf[k++];
        for (Index i = 0; i < nxy_; ++i) f.rho_[static_cast<size_t>(o + i)] = recvbuf[k++];
        for (int a = 0; a < 3; ++a)
            for (Index i = 0; i < nxy_; ++i) f.u_[a][static_cast<size_t>(o + i)] = recvbuf[k++];
        for (Index i = 0; i < nxy_; ++i) f.shear_[static_cast<size_t>(o + i)] = recvbuf[k++];
        if (!f.tau_.empty())
            for (Index i = 0; i < nxy_; ++i) f.tau_[static_cast<size_t>(o + i)] = recvbuf[k++];
    };
    const int n = static_cast<int>(layer);
    // my last owned layer up, into the ghost below the next rank; theirs into mine
    pack(lo_ + nzl_ - 1);
    MPI_Sendrecv(sendbuf.data(), n, MPI_DOUBLE, above_, 61, recvbuf.data(), n, MPI_DOUBLE, below_, 61, comm_,
                 MPI_STATUS_IGNORE);
    if (lo_) unpack(0);
    // my first owned layer down, into the ghost above the previous rank
    pack(lo_);
    MPI_Sendrecv(sendbuf.data(), n, MPI_DOUBLE, below_, 62, recvbuf.data(), n, MPI_DOUBLE, above_, 62, comm_,
                 MPI_STATUS_IGNORE);
    if (hi_) unpack(lo_ + nzl_);
}

template <class L>
void MPIFluid<L>::step() {
    local_->collideAndStream();
    local_->updateMacroscopic();
    refreshGhosts();
}

template <class L>
std::vector<Real> MPIFluid<L>::relaxationTime() const {
    if (local_->tau_.empty()) return std::vector<Real>(static_cast<size_t>(nxy_ * nz_), p_.tau);
    return gather(local_->tau_);
}

template <class L>
std::vector<Real> MPIFluid<L>::distributions() const {
    const Index N = local_->N_, Ng = nxy_ * nz_;
    std::vector<Real> out(static_cast<size_t>(L::Q * Ng));
    for (int q = 0; q < L::Q; ++q)
        MPI_Allgatherv(local_->f_.data() + q * N + lo_ * nxy_, static_cast<int>(nzl_ * nxy_), MPI_DOUBLE,
                       out.data() + q * Ng, counts_.data(), displs_.data(), MPI_DOUBLE, comm_);
    return out;
}

template <class L>
Real MPIFluid<L>::massFluxX(Index i) const {
    Real s = 0.0;
    const auto& f = *local_;
    for (Index zl = lo_; zl < lo_ + nzl_; ++zl)
        for (Index y = 0; y < ny_; ++y) {
            const Index n = i + nx_ * (y + ny_ * zl);
            if (!f.solid_[static_cast<size_t>(n)]) s += f.rho_[static_cast<size_t>(n)] * f.u_[0][static_cast<size_t>(n)];
        }
    Real t = 0.0;
    MPI_Allreduce(&s, &t, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return t;
}

template <class L>
Real MPIFluid<L>::totalMass() const {
    Real s = 0.0;
    const auto& f = *local_;
    for (Index n = lo_ * nxy_; n < (lo_ + nzl_) * nxy_; ++n)
        if (!f.solid_[static_cast<size_t>(n)]) s += f.rho_[static_cast<size_t>(n)];
    Real t = 0.0;
    MPI_Allreduce(&s, &t, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return t;
}

template <class L>
void MPIFluid<L>::saveCheckpoint(const std::string& path) const {
    // gather everything into a one-process fluid on rank 0 and write it as one process does
    const auto& f = *local_;
    if (!f.visc_.empty() || !f.force_[0].empty())
        throw std::runtime_error("MPI checkpoint: viscosity and force fields are not gathered yet");
    auto F = distributions();
    auto rho = gather(f.rho_);
    std::array<std::vector<Real>, 3> u{gather(f.u_[0]), gather(f.u_[1]), gather(f.u_[2])};
    auto shear = gather(f.shear_);
    auto tau = f.tau_.empty() ? std::vector<Real>() : gather(f.tau_);
    std::vector<std::uint8_t> solid(static_cast<size_t>(nxy_ * nz_));
    MPI_Allgatherv(f.solid_.data() + lo_ * nxy_, static_cast<int>(nzl_ * nxy_), MPI_UINT8_T, solid.data(),
                   counts_.data(), displs_.data(), MPI_UINT8_T, comm_);
    if (rank_ == 0) {
        LBFluid<L> g(p_);
        g.f_ = std::move(F);
        g.rho_ = std::move(rho);
        g.u_ = std::move(u);
        g.shear_ = std::move(shear);
        if (!tau.empty()) g.tau_ = std::move(tau);
        g.solid_ = std::move(solid);
        g.inlet_profile_ = {};
        g.step_ = f.step_;
        CheckpointWriter w(path);
        w.pod(static_cast<std::uint8_t>(0));   // no suspension (save_checkpoint_3d's layout)
        g.save(w);
        w.pod(static_cast<std::uint8_t>(0));   // no scalar
        w.close();
    }
    MPI_Barrier(comm_);
}

template <class L>
void MPIFluid<L>::loadCheckpoint(const std::string& path) {
    // every rank reads the one-process file and keeps its slab (and ghost layers)
    LBFluid<L> g(p_);
    std::vector<std::uint8_t> solid_full(static_cast<size_t>(nxy_ * nz_));
    MPI_Allgatherv(local_->solid_.data() + lo_ * nxy_, static_cast<int>(nzl_ * nxy_), MPI_UINT8_T,
                   solid_full.data(), counts_.data(), displs_.data(), MPI_UINT8_T, comm_);
    g.solid_ = solid_full;
    {
        CheckpointReader r(path);
        if (r.pod<std::uint8_t>() != 0) throw std::runtime_error("MPI checkpoint: the saved run had particles");
        g.load(r);
        if (r.pod<std::uint8_t>() != 0) throw std::runtime_error("MPI checkpoint: the saved run had a scalar");
    }
    LBFluid<L>& f = *local_;
    const Index Nl = f.N_, Ng = nxy_ * nz_, nzloc = f.grid().n[2];
    for (Index zl = 0; zl < nzloc; ++zl) {
        const Index zg = localZ(zl);
        for (int q = 0; q < L::Q; ++q)
            std::copy(g.f_.begin() + q * Ng + zg * nxy_, g.f_.begin() + q * Ng + (zg + 1) * nxy_,
                      f.f_.begin() + q * Nl + zl * nxy_);
    }
    f.rho_ = slice(g.rho_);
    for (int a = 0; a < 3; ++a) f.u_[a] = slice(g.u_[a]);
    f.shear_ = slice(g.shear_);
    if (!f.tau_.empty()) f.tau_ = slice(g.tau_);
    f.step_ = g.step_;
}

// ── particles: all on every rank, against a whole-domain mirror ────────────

template <class L>
MPISuspension<L>::MPISuspension(MPIFluid<L>& fluid, const SphereParams& p) : f_(fluid) {
    mirror_ = std::make_unique<LBFluid<L>>(f_.p_);
    LBFluid<L>& m = *mirror_;
    m.f_.clear(); m.f_.shrink_to_fit();        // the mirror holds fields, not populations
    m.ftmp_.clear(); m.ftmp_.shrink_to_fit();
    if (!f_.solid_full_.empty()) m.solid_ = f_.solid_full_;
    sus_ = std::make_unique<SphereSuspension<L>>(m, p);
    if (!f_.local_->hasForceField()) f_.local_->useForceField(true);
    toMirror();
    m.step_ = f_.local_->step_;
}

template <class L>
void MPISuspension<L>::toMirror() {
    LBFluid<L>& m = *mirror_;
    const LBFluid<L>& l = *f_.local_;
    m.rho_ = f_.gather(l.rho_);
    for (int a = 0; a < 3; ++a) m.u_[a] = f_.gather(l.u_[a]);
}

template <class L>
void MPISuspension<L>::fromMirror() {
    LBFluid<L>& m = *mirror_;
    LBFluid<L>& l = *f_.local_;
    for (int a = 0; a < 3; ++a) {
        l.force_[a] = f_.slice(m.force_[a]);
        l.u_[a] = f_.slice(m.u_[a]);
    }
}

template <class L>
void MPISuspension<L>::step() {
    LBFluid<L>& m = *mirror_;
    LBFluid<L>& l = *f_.local_;
    if (!sus_->fluidEnabled()) throw std::logic_error("MPI: particles without a fluid run on one process");
    sus_->beginStep();                        // may set the inner fluid's viscosity on the mirror
    if (!m.visc_.empty()) l.visc_ = f_.slice(m.visc_);
    else if (!l.visc_.empty()) l.visc_.clear();
    l.collideAndStream();
    l.clearForceField();
    l.updateMacroscopic();
    f_.refreshGhosts();                       // populations, density, velocity before the particles
    m.clearForceField();
    toMirror();
    m.skipStep();
    sus_->endStep();                          // the same on every rank: identical inputs
    fromMirror();                             // the force field and corrected velocity, ghosts included
}

template <class L>
void MPISuspension<L>::saveCheckpoint(const std::string& path) {
    LBFluid<L>& m = *mirror_;
    const LBFluid<L>& l = *f_.local_;
    auto F = f_.distributions();
    auto shear = f_.gather(l.shear_);
    auto tau = l.tau_.empty() ? std::vector<Real>() : f_.gather(l.tau_);
    if (f_.rank_ == 0) {
        m.f_ = std::move(F);
        m.shear_ = std::move(shear);
        if (!tau.empty()) m.tau_ = std::move(tau);
        m.step_ = l.step_;
        CheckpointWriter w(path);
        w.pod(static_cast<std::uint8_t>(1));   // a suspension, with its fluid (save_checkpoint_3d's layout)
        sus_->save(w);
        w.pod(static_cast<std::uint8_t>(0));   // no scalar
        w.close();
        m.f_.clear(); m.f_.shrink_to_fit();
    }
    MPI_Barrier(f_.comm_);
}

template <class L>
void MPISuspension<L>::loadCheckpoint(const std::string& path) {
    LBFluid<L>& m = *mirror_;
    LBFluid<L>& l = *f_.local_;
    m.f_.assign(static_cast<size_t>(L::Q * m.N_), 0.0);
    {
        CheckpointReader r(path);
        if (r.pod<std::uint8_t>() != 1) throw std::runtime_error("MPI checkpoint: the saved run had no particles");
        sus_->load(r);
        if (r.pod<std::uint8_t>() != 0) throw std::runtime_error("MPI checkpoint: the saved run had a scalar");
    }
    const Index Nl = l.N_, Ng = m.N_, nxy = f_.nxy_, nzloc = l.grid().n[2];
    for (Index zl = 0; zl < nzloc; ++zl) {
        const Index zg = f_.localZ(zl);
        for (int q = 0; q < L::Q; ++q)
            std::copy(m.f_.begin() + q * Ng + zg * nxy, m.f_.begin() + q * Ng + (zg + 1) * nxy,
                      l.f_.begin() + q * Nl + zl * nxy);
    }
    l.rho_ = f_.slice(m.rho_);
    for (int a = 0; a < 3; ++a) { l.u_[a] = f_.slice(m.u_[a]); l.force_[a] = f_.slice(m.force_[a]); }
    l.shear_ = f_.slice(m.shear_);
    if (!l.tau_.empty()) l.tau_ = f_.slice(m.tau_);
    if (!m.visc_.empty()) l.setViscosityField(f_.slice(m.visc_));
    else l.visc_.clear();
    l.step_ = m.step_;
    m.f_.clear(); m.f_.shrink_to_fit();
}

template class MPIFluid<D3Q19Lattice>;
template class MPIFluid<D3Q27Lattice>;
template class MPISuspension<D3Q19Lattice>;
template class MPISuspension<D3Q27Lattice>;

}  // namespace softflow::nd
