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

namespace {

// One whole-domain array straight to the file, in rank order: rank 0 writes its
// own owned layers, then takes each other rank's in turn and writes it out at
// once, so no rank ever holds the array whole. The bytes are exactly what
// CheckpointWriter::vec writes for the assembled array, without the count: the
// caller writes that, because the populations are one array of Q blocks. w is
// null on every rank but 0.
template <class T>
void streamOut(CheckpointWriter* w, const T* owned, int mine, const std::vector<int>& counts, int rank,
               int size, MPI_Comm comm, MPI_Datatype dt, int tag) {
    if (rank != 0) {
        MPI_Send(const_cast<T*>(owned), mine, dt, 0, tag, comm);
        return;
    }
    w->raw(owned, static_cast<size_t>(mine) * sizeof(T));
    std::vector<T> buf;
    for (int r = 1; r < size; ++r) {
        buf.resize(static_cast<size_t>(counts[static_cast<size_t>(r)]));
        MPI_Recv(buf.data(), static_cast<int>(buf.size()), dt, r, tag, comm, MPI_STATUS_IGNORE);
        w->raw(buf.data(), buf.size() * sizeof(T));
    }
}

// The matching read: every rank opens the file and takes only its own layers,
// stepping over the ones before and after, so no rank holds the array whole
// either.
template <class T>
void streamIn(CheckpointReader& r, T* owned, int mine, std::int64_t before, std::int64_t after) {
    r.skip(static_cast<size_t>(before) * sizeof(T));
    r.raw(owned, static_cast<size_t>(mine) * sizeof(T));
    r.skip(static_cast<size_t>(after) * sizeof(T));
}

}  // namespace

// The file stays the one-process format, so a run still restarts on any number
// of ranks, but no rank holds a whole-domain array to make or read it: rank 0
// streams each field slab by slab and every rank reads back only its own slab.
// The peak cost is one slab, not the whole box, which is what docs/3d/mpi.md
// promises; gathering the populations needed Q * nx * ny * nz doubles on EVERY
// rank, so saving a run that fitted comfortably could not fit at all.
//
// The field order below has to stay in step with LBFluid::save and
// LBFluid::load in fluid.cpp. The test "MPI checkpoints are byte for byte the
// one-process file" pins it, so a change there fails here loudly.
template <class L>
void MPIFluid<L>::saveCheckpoint(const std::string& path) const {
    const auto& f = *local_;
    if (!f.visc_.empty() || !f.force_[0].empty())
        throw std::runtime_error("MPI checkpoint: viscosity and force fields are not gathered yet");
    const Index Nl = f.N_, Ng = nxy_ * nz_, off = static_cast<Index>(lo_) * nxy_;
    const int mine = static_cast<int>(nzl_ * nxy_);
    const bool have_tau = !f.tau_.empty();
    const auto ng = static_cast<std::uint64_t>(Ng);

    // Open before anyone sends: if rank 0 cannot write the file, every rank has
    // to fail with it, or they block in the sends while rank 0 alone throws.
    std::unique_ptr<CheckpointWriter> w;
    int ok = 1;
    if (rank_ == 0) {
        try {
            w = std::make_unique<CheckpointWriter>(path);
        } catch (const std::exception&) {
            ok = 0;
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm_);
    if (!ok) throw std::runtime_error("MPI checkpoint: cannot write " + path);

    if (rank_ == 0) {
        w->pod(static_cast<std::uint8_t>(0));   // no suspension (save_checkpoint_3d's layout)
        w->tag("fluid");
        w->pod(static_cast<std::int32_t>(L::Q));
        w->pod(nx_);
        w->pod(ny_);
        w->pod(nz_);
        w->pod(f.step_);
        w->pod(static_cast<std::uint64_t>(L::Q) * ng);   // populations: one array, q major
    }
    for (int q = 0; q < L::Q; ++q)
        streamOut(w.get(), f.f_.data() + q * Nl + off, mine, counts_, rank_, size_, comm_, MPI_DOUBLE, 70);
    if (rank_ == 0) w->pod(ng);
    streamOut(w.get(), f.rho_.data() + off, mine, counts_, rank_, size_, comm_, MPI_DOUBLE, 71);
    for (int a = 0; a < 3; ++a) {
        if (rank_ == 0) w->pod(ng);
        streamOut(w.get(), f.u_[a].data() + off, mine, counts_, rank_, size_, comm_, MPI_DOUBLE, 72 + a);
    }
    if (rank_ == 0) w->pod(have_tau ? ng : std::uint64_t{0});
    if (have_tau) streamOut(w.get(), f.tau_.data() + off, mine, counts_, rank_, size_, comm_, MPI_DOUBLE, 75);
    if (rank_ == 0) w->pod(ng);
    streamOut(w.get(), f.shear_.data() + off, mine, counts_, rank_, size_, comm_, MPI_DOUBLE, 76);
    if (rank_ == 0) {
        w->pod(std::uint64_t{0});                              // visc_, refused above
        for (int a = 0; a < 3; ++a) w->pod(std::uint64_t{0});   // force_, refused above
        w->pod(ng);
    }
    streamOut(w.get(), f.solid_.data() + off, mine, counts_, rank_, size_, comm_, MPI_UINT8_T, 77);
    if (rank_ == 0) {
        for (int a = 0; a < 3; ++a) w->pod(std::uint64_t{0});   // scF_: no Shan-Chen under MPI
        w->pod(std::uint64_t{0});                              // empty_: no free surface under MPI
        w->pod(static_cast<std::uint8_t>(0));                  // fs_ready_
        w->pod(std::uint64_t{0});                              // fsState_
        w->pod(std::uint64_t{0});                              // fsMass_
        w->pod(std::uint64_t{0});                              // fsFill_
        w->pod(static_cast<std::int64_t>(0));                  // wetted_
        w->pod(static_cast<std::uint8_t>(0));                  // no scalar
        w->close();
    }
    MPI_Barrier(comm_);
}

template <class L>
void MPIFluid<L>::loadCheckpoint(const std::string& path) {
    // Each rank reads only its own slab, so a bad file can fail on one rank and
    // not another: a truncated file is short for whoever reads last, and a solid
    // mask can differ in one slab alone. Were that rank to throw on its own, the
    // ranks that succeeded would block for good in refreshGhosts. So the failure
    // is made collective here, with one reduction for every case -- note that two
    // different reductions, one per case, would instead match each other across
    // ranks and give a wrong answer rather than a hang.
    std::string err;
    try {
        readOwnSlab(path);
    } catch (const std::exception& e) {
        err = e.what();
    }
    int bad = !err.empty(), any = 0;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm_);
    if (any)
        throw std::runtime_error(err.empty() ? "MPI checkpoint: another process could not read " + path
                                             : err);
    refreshGhosts();   // the ghost layers are not in the file
}

template <class L>
void MPIFluid<L>::readOwnSlab(const std::string& path) {
    LBFluid<L>& f = *local_;
    const Index Nl = f.N_, Ng = nxy_ * nz_, off = static_cast<Index>(lo_) * nxy_;
    const int mine = static_cast<int>(nzl_ * nxy_);
    const auto before = static_cast<std::int64_t>(z0_) * nxy_;
    const auto after = static_cast<std::int64_t>(nz_ - z0_ - nzl_) * nxy_;

    CheckpointReader r(path);
    auto count = [&r](std::int64_t want, const char* what) {
        r.expectSize(static_cast<std::int64_t>(r.pod<std::uint64_t>()), want, what);
    };
    if (r.pod<std::uint8_t>() != 0) throw std::runtime_error("MPI checkpoint: the saved run had particles");
    r.tag("fluid");
    r.expectSize(r.pod<std::int32_t>(), L::Q, "lattice velocities");
    r.expectSize(r.pod<Index>(), nx_, "lattice size");
    r.expectSize(r.pod<Index>(), ny_, "lattice size");
    r.expectSize(r.pod<Index>(), nz_, "lattice size");
    r.pod(f.step_);
    count(static_cast<std::int64_t>(L::Q) * Ng, "populations");
    for (int q = 0; q < L::Q; ++q) streamIn(r, f.f_.data() + q * Nl + off, mine, before, after);
    count(Ng, "density");
    streamIn(r, f.rho_.data() + off, mine, before, after);
    for (int a = 0; a < 3; ++a) {
        count(Ng, "velocity");
        streamIn(r, f.u_[a].data() + off, mine, before, after);
    }
    {
        // As in one process, the saved field has to match this setup: a file
        // from a Newtonian run cannot restart a non-Newtonian one, nor the
        // other way round. Letting either through would carry the run on with
        // rheology other than the one it was saved with.
        const auto n = static_cast<std::int64_t>(r.pod<std::uint64_t>());
        r.expectSize(n, f.tau_.empty() ? 0 : Ng, "local relaxation times");
        if (n) streamIn(r, f.tau_.data() + off, mine, before, after);
    }
    count(Ng, "shear rate");
    streamIn(r, f.shear_.data() + off, mine, before, after);
    count(0, "viscosity field");
    for (int a = 0; a < 3; ++a) count(0, "force field");
    count(Ng, "solid mask");
    {
        std::vector<std::uint8_t> saved(static_cast<size_t>(mine));
        streamIn(r, saved.data(), mine, before, after);
        // Only this rank's slab is checked here; loadCheckpoint turns a failure
        // on any rank into a failure on all of them.
        if (!std::equal(saved.begin(), saved.end(), f.solid_.begin() + off))
            throw std::runtime_error("checkpoint: the solid nodes differ from this setup");
    }
    for (int a = 0; a < 3; ++a) count(0, "Shan-Chen force");
    count(0, "free-surface cells");
    r.pod<std::uint8_t>();                 // fs_ready_: the free surface does not run under MPI
    count(0, "free-surface state");
    count(0, "free-surface mass");
    count(0, "free-surface fill");
    r.pod<std::int64_t>();                 // wetted_
    if (r.pod<std::uint8_t>() != 0) throw std::runtime_error("MPI checkpoint: the saved run had a scalar");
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

// Everything the particles need is whole-domain on every rank already, by the
// design at the top of this file: density, velocity, force and shear rate, the
// "about 70 bytes per node" docs/3d/mpi.md quotes. The populations are not part
// of that, and gathering them for a checkpoint cost Q doubles per node of the
// whole box on every rank -- more than twice everything else together. They are
// streamed instead, through LBFluid::save_f_ / load_f_, so the rest of the file
// is still written and read by SphereSuspension::save and load unchanged.
template <class L>
void MPISuspension<L>::saveCheckpoint(const std::string& path) {
    LBFluid<L>& m = *mirror_;
    const LBFluid<L>& l = *f_.local_;
    auto shear = f_.gather(l.shear_);
    auto tau = l.tau_.empty() ? std::vector<Real>() : f_.gather(l.tau_);
    const Index Nl = l.N_, Ng = m.N_, off = static_cast<Index>(f_.lo_) * f_.nxy_;
    const int mine = static_cast<int>(f_.nzl_ * f_.nxy_);

    // Open before anyone sends: if rank 0 cannot write the file, every rank has
    // to fail with it, or they block in the sends while rank 0 alone throws.
    std::unique_ptr<CheckpointWriter> w;
    int ok = 1;
    if (f_.rank_ == 0) {
        try {
            w = std::make_unique<CheckpointWriter>(path);
        } catch (const std::exception&) {
            ok = 0;
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, f_.comm_);
    if (!ok) throw std::runtime_error("MPI checkpoint: cannot write " + path);

    if (f_.rank_ == 0) {
        m.shear_ = std::move(shear);
        if (!tau.empty()) m.tau_ = std::move(tau);
        m.step_ = l.step_;
        // called from inside SphereSuspension::save, where the fluid is written
        m.save_f_ = [&](CheckpointWriter& ww) {
            ww.pod(static_cast<std::uint64_t>(L::Q) * static_cast<std::uint64_t>(Ng));
            for (int q = 0; q < L::Q; ++q)
                streamOut(&ww, l.f_.data() + q * Nl + off, mine, f_.counts_, 0, f_.size_, f_.comm_,
                          MPI_DOUBLE, 80);
        };
        w->pod(static_cast<std::uint8_t>(1));   // a suspension, with its fluid (save_checkpoint_3d's layout)
        sus_->save(*w);
        w->pod(static_cast<std::uint8_t>(0));   // no scalar
        w->close();
        m.save_f_ = nullptr;
    } else {
        for (int q = 0; q < L::Q; ++q)   // the matching sends, in the writer's order
            streamOut<Real>(nullptr, l.f_.data() + q * Nl + off, mine, f_.counts_, f_.rank_, f_.size_,
                            f_.comm_, MPI_DOUBLE, 80);
    }
    MPI_Barrier(f_.comm_);
}

template <class L>
void MPISuspension<L>::loadCheckpoint(const std::string& path) {
    LBFluid<L>& m = *mirror_;
    LBFluid<L>& l = *f_.local_;
    const Index Nl = l.N_, Ng = m.N_, off = static_cast<Index>(f_.lo_) * f_.nxy_;
    const int mine = static_cast<int>(f_.nzl_ * f_.nxy_);
    const auto before = static_cast<std::int64_t>(f_.z0_) * f_.nxy_;
    const auto after = static_cast<std::int64_t>(f_.nz_ - f_.z0_ - f_.nzl_) * f_.nxy_;

    // Every rank reads the file; only its own slab of the populations is kept.
    // As in MPIFluid::loadCheckpoint, a rank that fails must not fail alone.
    std::string err;
    try {
        m.load_f_ = [&](CheckpointReader& rr) {
            rr.expectSize(static_cast<std::int64_t>(rr.pod<std::uint64_t>()),
                          static_cast<std::int64_t>(L::Q) * Ng, "populations");
            for (int q = 0; q < L::Q; ++q) streamIn(rr, l.f_.data() + q * Nl + off, mine, before, after);
        };
        CheckpointReader r(path);
        if (r.pod<std::uint8_t>() != 1) throw std::runtime_error("MPI checkpoint: the saved run had no particles");
        sus_->load(r);
        if (r.pod<std::uint8_t>() != 0) throw std::runtime_error("MPI checkpoint: the saved run had a scalar");
    } catch (const std::exception& e) {
        err = e.what();
    }
    m.load_f_ = nullptr;
    int bad = !err.empty(), any = 0;
    MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, f_.comm_);
    if (any)
        throw std::runtime_error(err.empty() ? "MPI checkpoint: another process could not read " + path
                                             : err);
    l.rho_ = f_.slice(m.rho_);
    for (int a = 0; a < 3; ++a) { l.u_[a] = f_.slice(m.u_[a]); l.force_[a] = f_.slice(m.force_[a]); }
    l.shear_ = f_.slice(m.shear_);
    if (!l.tau_.empty()) l.tau_ = f_.slice(m.tau_);
    if (!m.visc_.empty()) l.setViscosityField(f_.slice(m.visc_));
    else l.visc_.clear();
    l.step_ = m.step_;
    f_.refreshGhosts();   // only the owned layers of the populations were read
}

template class MPIFluid<D3Q19Lattice>;
template class MPIFluid<D3Q27Lattice>;
template class MPISuspension<D3Q19Lattice>;
template class MPISuspension<D3Q27Lattice>;

}  // namespace softflow::nd
