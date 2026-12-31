// SoftFlow 3.0 stage 5: the lattice Boltzmann step on a Kokkos execution space.
//
// Built only with SOFTFLOW_ENABLE_KOKKOS. The kernels repeat the classic
// code of fluid.cpp (collide() then stream(), openPlanes(), macroscopic())
// operation for operation and in the same order, so on a host space they
// give the same bits as the classic code in the strict floating-point build
// (tests/v30/test_kokkos.cpp), and on a GPU the same results to rounding.
// Shan-Chen and the free surface stay on the classic code.
//
// Kokkos: Trott et al., IEEE TPDS 33, 805 (2022).
#include "fluid.h"

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

namespace softflow::nd {

namespace {

// Every device object that holds Kokkos memory, so that kokkosFinalize()
// can free their buffers before Kokkos::finalize().
class Releasable {
public:
    virtual ~Releasable() = default;
    virtual void release() = 0;
};
// never destroyed, so kokkosFinalize() can run from any exit handler
std::mutex& registryMutex() { static auto* m = new std::mutex; return *m; }
std::set<Releasable*>& registry() { static auto* r = new std::set<Releasable*>; return *r; }

void ensureKokkos() {
    // Kokkos starts once per process; when it cannot (a GPU build on a
    // machine with no GPU) the reason is kept and given again on every
    // later call, since Kokkos cannot be started a second time.
    static std::string failed;
    if (!failed.empty()) throw std::runtime_error(failed);
    if (Kokkos::is_finalized())
        throw std::runtime_error("Kokkos was finalized; restart Python to use the Kokkos backend again");
    if (Kokkos::is_initialized()) return;
    try {
        Kokkos::InitializationSettings s;
        s.set_disable_warnings(true);
        Kokkos::initialize(s);
    } catch (const std::exception& e) {
        failed = std::string("Kokkos could not start (") + Kokkos::DefaultExecutionSpace::name() +
                 " build): " + e.what() + " Use the openmp backend on this machine.";
        throw std::runtime_error(failed);
    }
}

// Lattice constants as plain values: device code reads them from the kernel
// arguments (no host static arrays on the device).
template <class L>
struct Lat {
    int c[L::Q][3];
    Real w[L::Q];
    int opp[L::Q];
    Lat() {
        for (int q = 0; q < L::Q; ++q) {
            for (int a = 0; a < 3; ++a) c[q][a] = L::c[q][a];
            w[q] = L::w[q];
            opp[q] = L::opp[q];
        }
    }
};

constexpr Real kcs2 = 1.0 / 3.0;
constexpr Real kcs4 = kcs2 * kcs2;

template <class L>
KOKKOS_INLINE_FUNCTION Real kfeq(const Lat<L>& lt, int q, Real rho, const Real* u) {
    Real eu = 0.0, uu = 0.0;
    for (int d = 0; d < L::D; ++d) {
        eu += static_cast<Real>(lt.c[q][d]) * u[d];
        uu += u[d] * u[d];
    }
    return lt.w[q] * rho * (1.0 + eu / kcs2 + (eu * eu) / (2.0 * kcs4) - uu / (2.0 * kcs2));
}

// std::max(a, b) and std::min(a, b), written out as the standard defines them
KOKKOS_INLINE_FUNCTION Real kmax(Real a, Real b) { return (a < b) ? b : a; }
KOKKOS_INLINE_FUNCTION Real kmin(Real a, Real b) { return (b < a) ? b : a; }

template <class L, class Mem>
struct Fields {
    Kokkos::View<Real*, Mem> f, ftmp, rho, u0, u1, u2, tau, shear, visc, F0, F1, F2, p0, p1, p2, M, Minv;
    Kokkos::View<std::uint8_t*, Mem> solid;
    Kokkos::View<int*, Mem> mclass;
};

template <class L, class Mem>
struct Kernels {
    Fields<L, Mem> d;
    LBKernelParams p;
    Lat<L> lt;

    KOKKOS_INLINE_FUNCTION void nodeForce(Index n, Real rho, Real F[3]) const {
        if (!p.has_force) {
            F[0] = p.body[0]; F[1] = p.body[1]; F[2] = p.body[2];
        } else {
            F[0] = p.body[0] + d.F0(n); F[1] = p.body[1] + d.F1(n); F[2] = p.body[2] + d.F2(n);
        }
        if (p.has_gravity)
            for (int a = 0; a < 3; ++a) F[a] += rho * p.grav[a];
    }

    KOKKOS_INLINE_FUNCTION Real tauFromShear(Real g) const {
        Real nu;
        if (p.rheology == static_cast<int>(LBRheology::POWER_LAW)) {
            nu = p.nn_K * Kokkos::pow(kmax(g, 1e-14), p.nn_n - 1.0);
        } else {
            const Real lg = p.nn_lambda * g;
            nu = p.nn_nu_inf + (p.nn_nu_0 - p.nn_nu_inf) * Kokkos::pow(1.0 + lg * lg, 0.5 * (p.nn_n - 1.0));
        }
        const Real t = 3.0 * nu + 0.5;
        return kmin(kmax(t, p.nn_tau_min), p.nn_tau_max);
    }

    // LBFluid::collideNode(), the same operations in the same order
    KOKKOS_INLINE_FUNCTION void collideNode(Index n, Real* out) const {
        const Index N = p.N;
        const bool newtonian = p.rheology == static_cast<int>(LBRheology::NEWTONIAN);
        const bool need_pi = !newtonian || p.collision == static_cast<int>(LBCollision::REGULARIZED);
        Real F[3];
        nodeForce(n, d.rho(n), F);
        const Real r = d.rho(n);
        const Real u[3] = {d.u0(n), d.u1(n), d.u2(n)};
        Real tau = newtonian ? p.tau : d.tau(n);
        if (p.has_visc) tau = 0.5 + (tau - 0.5) * d.visc(n);
        const Real om = 1.0 / tau;
        Real f[L::Q], fe[L::Q], S[L::Q];
        const Real uF = u[0] * F[0] + u[1] * F[1] + u[2] * F[2];
        for (int q = 0; q < L::Q; ++q) {
            f[q] = d.f(q * N + n);
            fe[q] = kfeq<L>(lt, q, r, u);
            const Real cu = lt.c[q][0] * u[0] + lt.c[q][1] * u[1] + lt.c[q][2] * u[2];
            const Real cF = lt.c[q][0] * F[0] + lt.c[q][1] * F[1] + lt.c[q][2] * F[2];
            S[q] = lt.w[q] * ((cF - uF) / kcs2 + cu * cF / kcs4);
        }
        Real Pi[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        if (need_pi) {
            for (int q = 0; q < L::Q; ++q) {
                const Real dd = f[q] - fe[q];
                for (int a = 0; a < 3; ++a)
                    for (int b = a; b < 3; ++b) Pi[a][b] += lt.c[q][a] * lt.c[q][b] * dd;
            }
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < a; ++b) Pi[a][b] = Pi[b][a];
            Real ss = 0.0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    const Real s = -(Pi[a][b] + 0.5 * (F[a] * u[b] + u[a] * F[b])) / (2.0 * r * kcs2 * tau);
                    ss += s * s;
                }
            const Real g = Kokkos::sqrt(2.0 * ss);
            d.shear(n) = g;
            if (!newtonian) d.tau(n) = tauFromShear(g);
        }
        switch (p.collision) {
        case static_cast<int>(LBCollision::BGK):
            for (int q = 0; q < L::Q; ++q)
                out[q] = f[q] - om * (f[q] - fe[q]) + (1.0 - 0.5 * om) * S[q];
            break;
        case static_cast<int>(LBCollision::TRT): {
            const Real omm = 1.0 / (p.trt_lambda / (tau - 0.5) + 0.5);
            for (int q = 0; q < L::Q; ++q) {
                const int o = lt.opp[q];
                const Real fp = 0.5 * (f[q] + f[o]), fm = 0.5 * (f[q] - f[o]);
                const Real ep = 0.5 * (fe[q] + fe[o]), em = 0.5 * (fe[q] - fe[o]);
                const Real sp = 0.5 * (S[q] + S[o]), sm = 0.5 * (S[q] - S[o]);
                out[q] = f[q] - om * (fp - ep) - omm * (fm - em)
                                 + (1.0 - 0.5 * om) * sp + (1.0 - 0.5 * omm) * sm;
            }
            break;
        }
        case static_cast<int>(LBCollision::MRT): {
            constexpr int Q = L::Q;
            const Real sq = 1.0 / (p.mrt_lambda / (tau - 0.5) + 0.5);
            Real dm[Q];
            for (int k = 0; k < Q; ++k) {
                Real mk = 0.0, sk = 0.0;
                for (int q = 0; q < Q; ++q) {
                    const Real Mkq = d.M(k * Q + q);
                    mk += Mkq * (f[q] - fe[q]);
                    sk += Mkq * S[q];
                }
                Real rate;
                switch (d.mclass(k)) {
                case 2: rate = p.mrt_s_bulk; break;
                case 3: rate = sq; break;
                case 4: rate = p.mrt_s_ghost; break;
                default: rate = om; break;
                }
                dm[k] = -rate * mk + (1.0 - 0.5 * rate) * sk;
            }
            for (int q = 0; q < Q; ++q) {
                Real dd = 0.0;
                for (int k = 0; k < Q; ++k) dd += d.Minv(q * Q + k) * dm[k];
                out[q] = f[q] + dd;
            }
            break;
        }
        default: {   // REGULARIZED
            Real G[3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) G[a][b] = Pi[a][b] + 0.5 * (F[a] * u[b] + u[a] * F[b]);
            for (int q = 0; q < L::Q; ++q) {
                Real QG = 0.0;
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                        QG += (lt.c[q][a] * lt.c[q][b] - (a == b ? kcs2 : 0.0)) * G[a][b];
                const Real g1 = lt.w[q] / (2.0 * kcs4) * QG;
                out[q] = fe[q] + (1.0 - om) * g1 + 0.5 * S[q];
            }
            break;
        }
        }
    }
};

template <class L, class Mem>
struct CollideF : Kernels<L, Mem> {
    KOKKOS_INLINE_FUNCTION void operator()(const Index n) const {
        if (this->d.solid(n)) return;
        Real out[L::Q];
        this->collideNode(n, out);
        for (int q = 0; q < L::Q; ++q) this->d.f(q * this->p.N + n) = out[q];
    }
};

// LBFluid::stream(): pull from f into ftmp
template <class L, class Mem>
struct StreamF : Kernels<L, Mem> {
    KOKKOS_INLINE_FUNCTION void operator()(const Index n) const {
        const auto& p = this->p;
        const auto& d = this->d;
        const auto& lt = this->lt;
        const Index N = p.N;
        const Index x = n % p.n[0], y = (n / p.n[0]) % p.n[1], z = n / (p.n[0] * p.n[1]);
        if (d.solid(n)) {
            for (int q = 0; q < L::Q; ++q) d.ftmp(q * N + n) = 0.0;
            return;
        }
        const Index pp[3] = {x, y, z};
        for (int q = 0; q < L::Q; ++q) {
            Index s[3];
            int wall_face = -1;
            bool open = false;
            for (int a = 0; a < 3; ++a) {
                s[a] = pp[a] - lt.c[q][a];
                if (s[a] < 0 || s[a] >= p.n[a]) {
                    if (p.per[a]) {
                        s[a] = (s[a] + p.n[a]) % p.n[a];
                    } else {
                        const int face = 2 * a + (s[a] < 0 ? 0 : 1);
                        if (p.faces[face] == static_cast<int>(LBFace::WALL)) { if (wall_face < 0) wall_face = face; }
                        else open = true;
                    }
                }
            }
            const int o = lt.opp[q];
            if (wall_face >= 0) {
                const Real* uw = p.wall_u[wall_face];
                const Real cu = lt.c[q][0] * uw[0] + lt.c[q][1] * uw[1] + lt.c[q][2] * uw[2];
                d.ftmp(q * N + n) = d.f(o * N + n) + 2.0 * lt.w[q] * d.rho(n) * cu / kcs2;
            } else if (open) {
                d.ftmp(q * N + n) = d.f(q * N + n);
            } else {
                const Index sn = s[0] + p.n[0] * (s[1] + p.n[1] * s[2]);
                d.ftmp(q * N + n) = d.solid(sn) ? d.f(o * N + n) : d.f(q * N + sn);
            }
        }
    }
};

// LBFluid::openPlanes() for one face, over (y, z)
template <class L, class Mem>
struct OpenPlaneF : Kernels<L, Mem> {
    int side = 0;
    KOKKOS_INLINE_FUNCTION void operator()(const Index yz) const {
        const auto& p = this->p;
        const auto& d = this->d;
        const auto& lt = this->lt;
        const Index N = p.N, nx = p.n[0], ny = p.n[1];
        const Index y = yz % ny, z = yz / ny;
        const int face = p.faces[side];
        const Index xb = side == 0 ? 0 : nx - 1, xn = side == 0 ? 1 : nx - 2;
        const Index b = xb + nx * (y + ny * z), m = xn + nx * (y + ny * z);
        if (d.solid(b) || d.solid(m)) return;
        Real rn = 0.0, mn[3] = {0, 0, 0};
        for (int q = 0; q < L::Q; ++q) {
            const Real fq = d.f(q * N + m);
            rn += fq;
            for (int a = 0; a < 3; ++a) mn[a] += fq * lt.c[q][a];
        }
        Real F[3], Fb[3];
        this->nodeForce(m, rn, F);
        const Real un[3] = {(mn[0] + 0.5 * F[0]) / rn, (mn[1] + 0.5 * F[1]) / rn, (mn[2] + 0.5 * F[2]) / rn};
        Real rb, ub[3];
        if (face == static_cast<int>(LBFace::VELOCITY)) {
            rb = rn;
            const Real pr[3] = {p.has_profile ? d.p0(y + ny * z) : 0.0, p.has_profile ? d.p1(y + ny * z) : 0.0,
                                p.has_profile ? d.p2(y + ny * z) : 0.0};
            for (int a = 0; a < 3; ++a) ub[a] = p.inlet_scale * (p.has_profile ? pr[a] : p.inlet_u[a]);
        } else {
            rb = side == 0 ? p.inlet_density : p.outlet_density;
            for (int a = 0; a < 3; ++a) ub[a] = un[a];
        }
        this->nodeForce(b, rb, Fb);
        const Real ubs[3] = {ub[0] - Fb[0] / (2.0 * rb), ub[1] - Fb[1] / (2.0 * rb), ub[2] - Fb[2] / (2.0 * rb)};
        const Real uns[3] = {un[0] - F[0] / (2.0 * rn), un[1] - F[1] / (2.0 * rn), un[2] - F[2] / (2.0 * rn)};
        for (int q = 0; q < L::Q; ++q)
            d.f(q * N + b) = kfeq<L>(lt, q, rb, ubs) + (d.f(q * N + m) - kfeq<L>(lt, q, rn, uns));
    }
};

// LBFluid::macroscopic() without Shan-Chen and free surface
template <class L, class Mem>
struct MacroF : Kernels<L, Mem> {
    KOKKOS_INLINE_FUNCTION void operator()(const Index n) const {
        const auto& d = this->d;
        const auto& lt = this->lt;
        const Index N = this->p.N;
        if (d.solid(n)) { d.rho(n) = 0.0; d.u0(n) = 0.0; d.u1(n) = 0.0; d.u2(n) = 0.0; return; }
        Real r = 0.0, m[3] = {0.0, 0.0, 0.0};
        for (int q = 0; q < L::Q; ++q) {
            const Real fq = d.f(q * N + n);
            r += fq;
            m[0] += fq * lt.c[q][0];
            m[1] += fq * lt.c[q][1];
            m[2] += fq * lt.c[q][2];
        }
        Real F[3];
        this->nodeForce(n, r, F);
        d.rho(n) = r;
        d.u0(n) = (m[0] + 0.5 * F[0]) / r;
        d.u1(n) = (m[1] + 0.5 * F[1]) / r;
        d.u2(n) = (m[2] + 0.5 * F[2]) / r;
    }
};

// Immersed-boundary coupling: only the nodes that markers touch.
template <class L, class Mem>
struct GatherF {
    Fields<L, Mem> d;
    Kokkos::View<Index*, Mem> idx;
    Kokkos::View<Real*, Mem> buf;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const {
        const Index k = idx(i);
        buf(4 * i) = d.rho(k);
        buf(4 * i + 1) = d.u0(k);
        buf(4 * i + 2) = d.u1(k);
        buf(4 * i + 3) = d.u2(k);
    }
};

template <class L, class Mem>
struct AddForceF {
    Fields<L, Mem> d;
    Kokkos::View<Index*, Mem> idx;
    Kokkos::View<Real*, Mem> buf;
    // the classic update, axis by axis: f += v; u += v / (2 rho)
    KOKKOS_INLINE_FUNCTION void one(const Kokkos::View<Real*, Mem>& F, const Kokkos::View<Real*, Mem>& u,
                                    Index k, Real v) const {
        if (v == 0.0) return;
        F(k) += v;
        u(k) += v / (2.0 * d.rho(k));
    }
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const {
        const Index k = idx(i);
        one(d.F0, d.u0, k, buf(3 * i));
        one(d.F1, d.u1, k, buf(3 * i + 1));
        one(d.F2, d.u2, k, buf(3 * i + 2));
    }
};

// ── marker sets (particles on the GPU) ───────────────────────────────────
// The classic stencil(), interpolation and spreading of spheres.cpp, with the
// same arithmetic in the same order. Spreading sums each node's
// contributions in marker and stencil order (bins per node, each sorted by
// marker and slot), so the sums are those of the classic serial loop.
constexpr int kSlots = 64;

KOKKOS_INLINE_FUNCTION Real kpeskin4(Real r) {
    const Real a = Kokkos::fabs(r);
    if (a < 1.0) return (3.0 - 2.0 * a + Kokkos::sqrt(1.0 + 4.0 * a - 4.0 * a * a)) / 8.0;
    if (a < 2.0) return (5.0 - 2.0 * a - Kokkos::sqrt(-7.0 + 12.0 * a - 4.0 * a * a)) / 8.0;
    return 0.0;
}

template <class Mem>
struct IBSet {
    size_t m = 0;
    Kokkos::View<Real*, Mem> X;           // 3 m
    Kokkos::View<Index*, Mem> node;       // kSlots m
    Kokkos::View<Real*, Mem> w;           // kSlots m
    Kokkos::View<int*, Mem> cnt;          // m
    Kokkos::View<int*, Mem> pos;          // kSlots m: place of the slot in its node's bin
    Kokkos::View<std::uint32_t*, Mem> order;   // used slots, grouped by node, each group in slot order
    Kokkos::View<Index*, Mem> seg;        // group starts, S + 1
    Kokkos::View<Index*, Mem> segNode;    // node of each group
    size_t S = 0;
    Kokkos::View<Real*, Mem> val, scale, out;
};

template <class Mem>
struct StencilF {
    Kokkos::View<Real*, Mem> X;
    Kokkos::View<Index*, Mem> node;
    Kokkos::View<Real*, Mem> w;
    Kokkos::View<int*, Mem> cnt;
    Kokkos::View<std::uint8_t*, Mem> solid;
    Index n[3];
    int per[3];
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const {
        Index idx[3][4];
        Real wa[3][4];
        for (int a = 0; a < 3; ++a) {
            const Real x = X(3 * i + static_cast<size_t>(a));
            const Index base = static_cast<Index>(Kokkos::floor(x)) - 1;
            for (int q = 0; q < 4; ++q) {
                Index j = base + q;
                Real wt = kpeskin4(x - static_cast<Real>(j));
                if (per[a]) {
                    j = ((j % n[a]) + n[a]) % n[a];
                } else if (j < 0 || j >= n[a]) {
                    wt = 0.0;
                    j = 0;
                }
                idx[a][q] = j;
                wa[a][q] = wt;
            }
        }
        const size_t o = static_cast<size_t>(kSlots) * i;
        int c = 0;
        Real sum = 0.0;
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 4; ++j)
                for (int q = 0; q < 4; ++q) {
                    const Real wt = wa[0][q] * wa[1][j] * wa[2][k];
                    if (wt == 0.0) continue;
                    const Index nd = idx[0][q] + n[0] * (idx[1][j] + n[1] * idx[2][k]);
                    if (solid(nd) != 0) continue;
                    node(o + static_cast<size_t>(c)) = nd;
                    w(o + static_cast<size_t>(c)) = wt;
                    ++c;
                    sum += wt;
                }
        if (sum > 0.0 && sum != 1.0)
            for (int q = 0; q < c; ++q) w(o + static_cast<size_t>(q)) /= sum;
        cnt(i) = c;
    }
};

template <class Mem>
struct BinCountF {   // each used slot takes a place in its node's bin (any order; sorted below)
    Kokkos::View<Index*, Mem> node;
    Kokkos::View<int*, Mem> cnt, pos, count;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t e) const {
        const size_t i = e / static_cast<size_t>(kSlots);
        if (static_cast<int>(e % static_cast<size_t>(kSlots)) >= cnt(i)) return;
        pos(e) = Kokkos::atomic_fetch_add(&count(node(e)), 1);
    }
};

template <class Mem>
struct BinOffsetScan {   // exclusive offsets of the bins, and the list of non-empty bins
    Kokkos::View<int*, Mem> count;
    Kokkos::View<Index*, Mem> offset;
    KOKKOS_INLINE_FUNCTION void operator()(const Index n, Index& upd, const bool final) const {
        if (final) offset(n) = upd;
        upd += count(n);
    }
};

template <class Mem>
struct BinListScan {
    Kokkos::View<int*, Mem> count;
    Kokkos::View<Index*, Mem> offset, seg, segNode;
    KOKKOS_INLINE_FUNCTION void operator()(const Index n, size_t& upd, const bool final) const {
        if (count(n) == 0) return;
        if (final) { seg(upd) = offset(n); segNode(upd) = n; }
        ++upd;
    }
};

template <class Mem>
struct BinPlaceF {
    Kokkos::View<Index*, Mem> node, offset;
    Kokkos::View<int*, Mem> cnt, pos;
    Kokkos::View<std::uint32_t*, Mem> order;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t e) const {
        const size_t i = e / static_cast<size_t>(kSlots);
        if (static_cast<int>(e % static_cast<size_t>(kSlots)) >= cnt(i)) return;
        order(static_cast<size_t>(offset(node(e)) + pos(e))) = static_cast<std::uint32_t>(e);
    }
};

template <class Mem>
struct BinSortF {   // each bin in slot order: marker, then stencil position (insertion sort; bins are short)
    Kokkos::View<Index*, Mem> seg;
    Kokkos::View<std::uint32_t*, Mem> order;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t s) const {
        const Index b = seg(s), e = seg(s + 1);
        for (Index j = b + 1; j < e; ++j) {
            const std::uint32_t v = order(static_cast<size_t>(j));
            Index k = j - 1;
            while (k >= b && order(static_cast<size_t>(k)) > v) {
                order(static_cast<size_t>(k + 1)) = order(static_cast<size_t>(k));
                --k;
            }
            order(static_cast<size_t>(k + 1)) = v;
        }
    }
};

template <class L, class Mem>
struct InterpF {
    Fields<L, Mem> d;
    Kokkos::View<Index*, Mem> node;
    Kokkos::View<Real*, Mem> w, out;
    Kokkos::View<int*, Mem> cnt;
    int withRho;
    KOKKOS_INLINE_FUNCTION void operator()(const size_t i) const {
        const size_t o = static_cast<size_t>(kSlots) * i;
        Real u0 = 0.0, u1 = 0.0, u2 = 0.0, r = 0.0;
        for (int c = 0; c < cnt(i); ++c) {
            const Index k = node(o + static_cast<size_t>(c));
            const Real wc = w(o + static_cast<size_t>(c));
            u0 += wc * d.u0(k);
            u1 += wc * d.u1(k);
            u2 += wc * d.u2(k);
            if (withRho) r += wc * d.rho(k);
        }
        if (withRho) {
            out(4 * i) = r; out(4 * i + 1) = u0; out(4 * i + 2) = u1; out(4 * i + 3) = u2;
        } else {
            out(3 * i) = u0; out(3 * i + 1) = u1; out(3 * i + 2) = u2;
        }
    }
};

template <class L, class Mem>
struct SpreadF {
    Fields<L, Mem> d;
    Kokkos::View<std::uint32_t*, Mem> order;
    Kokkos::View<Index*, Mem> seg, segNode;
    Kokkos::View<Real*, Mem> w, val, scale;
    KOKKOS_INLINE_FUNCTION void one(const Kokkos::View<Real*, Mem>& F, const Kokkos::View<Real*, Mem>& u,
                                    Index k, Real t) const {
        if (t == 0.0) return;
        F(k) += t;
        u(k) += t / (2.0 * d.rho(k));
    }
    KOKKOS_INLINE_FUNCTION void operator()(const size_t s) const {
        const Index b = seg(s), e = seg(s + 1);
        const Index k = segNode(s);
        Real t0 = 0.0, t1 = 0.0, t2 = 0.0;
        for (Index j = b; j < e; ++j) {
            const size_t slot = order(static_cast<size_t>(j));
            const size_t i = slot / static_cast<size_t>(kSlots);
            const Real wc = w(slot), sc = scale(i);
            t0 += val(3 * i) * wc * sc;
            t1 += val(3 * i + 1) * wc * sc;
            t2 += val(3 * i + 2) * wc * sc;
        }
        one(d.F0, d.u0, k, t0);
        one(d.F1, d.u1, k, t1);
        one(d.F2, d.u2, k, t2);
    }
};

template <class L, class Exec>
class KokkosLBDevice final : public LBDevice, public Releasable {
    using Mem = typename Exec::memory_space;
    using HostReal = Kokkos::View<Real*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using HostByte = Kokkos::View<std::uint8_t*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using HostInt = Kokkos::View<int*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

public:
    KokkosLBDevice() {
        std::lock_guard<std::mutex> g(registryMutex());
        registry().insert(this);
    }
    ~KokkosLBDevice() override {
        release();
        std::lock_guard<std::mutex> g(registryMutex());
        registry().erase(this);
    }
    void release() override { d_ = Fields<L, Mem>{}; idx_ = {}; buf_ = {}; ib_[0] = {}; ib_[1] = {}; binCount_ = {}; binOffset_ = {}; }

    std::string name() const override { return Exec::name(); }

    void upload(int g, const LBHostArrays& h) override {
        if (g & POPULATIONS) {
            put(d_.f, h.f, static_cast<size_t>(L::Q * h.N), "f");
            if (d_.ftmp.extent(0) != d_.f.extent(0)) d_.ftmp = Kokkos::View<Real*, Mem>("ftmp", d_.f.extent(0));
        }
        if (g & MACRO) {
            put(d_.rho, h.rho, static_cast<size_t>(h.N), "rho");
            put(d_.u0, h.u[0], static_cast<size_t>(h.N), "u0");
            put(d_.u1, h.u[1], static_cast<size_t>(h.N), "u1");
            put(d_.u2, h.u[2], static_cast<size_t>(h.N), "u2");
            put(d_.tau, h.tau, h.ntau, "tau");
            put(d_.shear, h.shear, static_cast<size_t>(h.N), "shear");
        }
        if (g & FORCE) {
            put(d_.F0, h.force[0], h.nforce, "F0");
            put(d_.F1, h.force[1], h.nforce, "F1");
            put(d_.F2, h.force[2], h.nforce, "F2");
        }
        if (g & SETUP) {
            if (d_.solid.extent(0) != static_cast<size_t>(h.N))
                d_.solid = Kokkos::View<std::uint8_t*, Mem>("solid", static_cast<size_t>(h.N));
            Kokkos::deep_copy(d_.solid, HostByte(h.solid, static_cast<size_t>(h.N)));
            put(d_.visc, h.visc, h.nvisc, "visc");
            put(d_.p0, h.prof[0], h.nprof, "p0");
            put(d_.p1, h.prof[1], h.nprof, "p1");
            put(d_.p2, h.prof[2], h.nprof, "p2");
            put(d_.M, h.M, h.nM, "M");
            put(d_.Minv, h.Minv, h.nM, "Minv");
            if (d_.mclass.extent(0) != h.nclass) d_.mclass = Kokkos::View<int*, Mem>("mclass", h.nclass);
            if (h.nclass) Kokkos::deep_copy(d_.mclass, HostInt(h.mclass, h.nclass));
        }
        Kokkos::fence();
    }

    void download(int g, const LBHostArrays& h) override {
        if (g & POPULATIONS) get(h.f, d_.f);
        if (g & MACRO) {
            get(h.rho, d_.rho); get(h.u[0], d_.u0); get(h.u[1], d_.u1); get(h.u[2], d_.u2);
            if (h.ntau) get(h.tau, d_.tau);
            get(h.shear, d_.shear);
        }
        if ((g & FORCE) && h.nforce) {
            get(h.force[0], d_.F0); get(h.force[1], d_.F1); get(h.force[2], d_.F2);
        }
        Kokkos::fence();
    }

    void clearForce() override {
        if (d_.F0.extent(0)) {
            Kokkos::deep_copy(d_.F0, 0.0); Kokkos::deep_copy(d_.F1, 0.0); Kokkos::deep_copy(d_.F2, 0.0);
        }
        Kokkos::fence();
    }

    void gather(const Index* nodes, size_t n, Real* out) override {
        putNodes(nodes, n);
        if (buf_.extent(0) < 4 * n) buf_ = Kokkos::View<Real*, Mem>("ib_buf", 4 * n);
        GatherF<L, Mem> gf{d_, idx_, buf_};
        Kokkos::parallel_for("softflow_ib_gather", Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>(0, n), gf);
        Kokkos::fence();
        Kokkos::deep_copy(HostReal(out, 4 * n), Kokkos::subview(buf_, Kokkos::make_pair(size_t(0), 4 * n)));
    }

    void ibMarkers(int set, const Real* X, size_t m, const Index n[3], const int per[3]) override {
        IBSet<Mem>& b = ib_[set];
        b.m = m;
        b.S = 0;
        if (m == 0) return;
        const size_t E = static_cast<size_t>(kSlots) * m;
        if (E > static_cast<size_t>(UINT32_MAX)) throw std::runtime_error("too many immersed-boundary markers for one set");
        if (b.X.extent(0) < 3 * m) {
            b.X = Kokkos::View<Real*, Mem>("ib_X", 3 * m);
            b.cnt = Kokkos::View<int*, Mem>("ib_cnt", m);
            b.val = Kokkos::View<Real*, Mem>("ib_val", 3 * m);
            b.scale = Kokkos::View<Real*, Mem>("ib_scale", m);
            b.out = Kokkos::View<Real*, Mem>("ib_out", 4 * m);
            b.node = Kokkos::View<Index*, Mem>("ib_node", E);
            b.w = Kokkos::View<Real*, Mem>("ib_w", E);
            b.pos = Kokkos::View<int*, Mem>("ib_pos", E);
            b.order = Kokkos::View<std::uint32_t*, Mem>("ib_order", E);
            b.seg = Kokkos::View<Index*, Mem>("ib_seg", E + 1);
            b.segNode = Kokkos::View<Index*, Mem>("ib_segnode", E);
        }
        const Index N = n[0] * n[1] * n[2];
        if (binCount_.extent(0) != static_cast<size_t>(N)) {
            binCount_ = Kokkos::View<int*, Mem>("ib_bincount", static_cast<size_t>(N));
            binOffset_ = Kokkos::View<Index*, Mem>("ib_binoffset", static_cast<size_t>(N));
        } else {
            Kokkos::deep_copy(binCount_, 0);
        }
        Kokkos::deep_copy(Kokkos::subview(b.X, Kokkos::make_pair(size_t(0), 3 * m)), HostReal(const_cast<Real*>(X), 3 * m));
        using RE = Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>;
        using RN = Kokkos::RangePolicy<Exec, Kokkos::IndexType<Index>>;
        StencilF<Mem> sf{b.X, b.node, b.w, b.cnt, d_.solid, {n[0], n[1], n[2]}, {per[0], per[1], per[2]}};
        Kokkos::parallel_for("softflow_ib_stencil", RE(0, m), sf);
        Kokkos::parallel_for("softflow_ib_bins", RE(0, E), BinCountF<Mem>{b.node, b.cnt, b.pos, binCount_});
        Index used = 0;
        Kokkos::parallel_scan("softflow_ib_offsets", RN(0, N), BinOffsetScan<Mem>{binCount_, binOffset_}, used);
        size_t S = 0;
        Kokkos::parallel_scan("softflow_ib_list", RN(0, N), BinListScan<Mem>{binCount_, binOffset_, b.seg, b.segNode}, S);
        Kokkos::parallel_for("softflow_ib_place", RE(0, E), BinPlaceF<Mem>{b.node, binOffset_, b.cnt, b.pos, b.order});
        Kokkos::deep_copy(Kokkos::subview(b.seg, S), used);
        Kokkos::fence();
        Kokkos::parallel_for("softflow_ib_sort", RE(0, S), BinSortF<Mem>{b.seg, b.order});
        Kokkos::fence();
        b.S = S;
    }

    void ibInterpolate(int set, bool rho, Real* out) override {
        IBSet<Mem>& b = ib_[set];
        if (b.m == 0) return;
        InterpF<L, Mem> f{d_, b.node, b.w, b.out, b.cnt, rho ? 1 : 0};
        Kokkos::parallel_for("softflow_ib_interp", Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>(0, b.m), f);
        Kokkos::fence();
        const size_t k = (rho ? 4 : 3) * b.m;
        Kokkos::deep_copy(HostReal(out, k), Kokkos::subview(b.out, Kokkos::make_pair(size_t(0), k)));
    }

    void ibSpread(int set, const Real* val, const Real* scale) override {
        IBSet<Mem>& b = ib_[set];
        if (b.m == 0 || b.S == 0) return;
        Kokkos::deep_copy(Kokkos::subview(b.val, Kokkos::make_pair(size_t(0), 3 * b.m)), HostReal(const_cast<Real*>(val), 3 * b.m));
        Kokkos::deep_copy(Kokkos::subview(b.scale, Kokkos::make_pair(size_t(0), b.m)), HostReal(const_cast<Real*>(scale), b.m));
        SpreadF<L, Mem> f{d_, b.order, b.seg, b.segNode, b.w, b.val, b.scale};
        Kokkos::parallel_for("softflow_ib_spread", Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>(0, b.S), f);
        Kokkos::fence();
    }

    void addForce(const Index* nodes, size_t n, const Real* add) override {
        putNodes(nodes, n);
        if (buf_.extent(0) < 4 * n) buf_ = Kokkos::View<Real*, Mem>("ib_buf", 4 * n);
        Kokkos::deep_copy(Kokkos::subview(buf_, Kokkos::make_pair(size_t(0), 3 * n)),
                          HostReal(const_cast<Real*>(add), 3 * n));
        AddForceF<L, Mem> af{d_, idx_, buf_};
        Kokkos::parallel_for("softflow_ib_add", Kokkos::RangePolicy<Exec, Kokkos::IndexType<size_t>>(0, n), af);
        Kokkos::fence();
    }

    void collideStream(const LBKernelParams& p) override {
        Kokkos::RangePolicy<Exec, Kokkos::IndexType<Index>> all(0, p.N);
        CollideF<L, Mem> c;
        c.d = d_; c.p = p;
        Kokkos::parallel_for("softflow_collide", all, c);
        StreamF<L, Mem> s;
        s.d = d_; s.p = p;
        Kokkos::parallel_for("softflow_stream", all, s);
        Kokkos::fence();
        std::swap(d_.f, d_.ftmp);
    }

    void openPlanes(const LBKernelParams& p) override {
        for (int side = 0; side < 2; ++side) {
            const int face = p.faces[side];
            if (face != static_cast<int>(LBFace::VELOCITY) && face != static_cast<int>(LBFace::PRESSURE)) continue;
            OpenPlaneF<L, Mem> o;
            o.d = d_; o.p = p; o.side = side;
            Kokkos::parallel_for("softflow_open_plane",
                                 Kokkos::RangePolicy<Exec, Kokkos::IndexType<Index>>(0, p.n[1] * p.n[2]), o);
            Kokkos::fence();
        }
    }

    void macroscopic(const LBKernelParams& p) override {
        MacroF<L, Mem> m;
        m.d = d_; m.p = p;
        Kokkos::parallel_for("softflow_macroscopic", Kokkos::RangePolicy<Exec, Kokkos::IndexType<Index>>(0, p.N), m);
        Kokkos::fence();
    }

private:
    void put(Kokkos::View<Real*, Mem>& v, const Real* src, size_t n, const char* label) {
        if (v.extent(0) != n) v = Kokkos::View<Real*, Mem>(std::string(label), n);
        if (n) Kokkos::deep_copy(v, HostReal(const_cast<Real*>(src), n));
    }
    static void get(Real* dst, const Kokkos::View<Real*, Mem>& v) {
        if (v.extent(0)) Kokkos::deep_copy(HostReal(dst, v.extent(0)), v);
    }
    void putNodes(const Index* nodes, size_t n) {
        using HostIdx = Kokkos::View<Index*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        if (idx_.extent(0) < n) idx_ = Kokkos::View<Index*, Mem>("ib_nodes", n);
        Kokkos::deep_copy(Kokkos::subview(idx_, Kokkos::make_pair(size_t(0), n)), HostIdx(const_cast<Index*>(nodes), n));
    }
    Fields<L, Mem> d_;
    IBSet<Mem> ib_[2];                // marker sets
    Kokkos::View<int*, Mem> binCount_;     // per node, for the spreading plan
    Kokkos::View<Index*, Mem> binOffset_;
    Kokkos::View<Index*, Mem> idx_;   // immersed-boundary nodes of the last call
    Kokkos::View<Real*, Mem> buf_;    // their values
};

}  // namespace

bool kokkosEnabled() { return true; }

std::string kokkosSpaceName(int space) {
    return space == static_cast<int>(LBDeviceSpace::HOST) ? Kokkos::DefaultHostExecutionSpace::name()
                                                          : Kokkos::DefaultExecutionSpace::name();
}

bool kokkosHasGPU() {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    return true;
#else
    return false;
#endif
}

void kokkosFinalize() {
    {
        std::lock_guard<std::mutex> g(registryMutex());
        for (Releasable* r : registry()) r->release();
    }
    if (Kokkos::is_initialized() && !Kokkos::is_finalized()) Kokkos::finalize();
}

template <class L>
std::unique_ptr<LBDevice> makeLBDevice(int space) {
    ensureKokkos();
    if (space == static_cast<int>(LBDeviceSpace::HOST))
        return std::make_unique<KokkosLBDevice<L, Kokkos::DefaultHostExecutionSpace>>();
    return std::make_unique<KokkosLBDevice<L, Kokkos::DefaultExecutionSpace>>();
}

template std::unique_ptr<LBDevice> makeLBDevice<D2Q9Lattice>(int);
template std::unique_ptr<LBDevice> makeLBDevice<D3Q19Lattice>(int);
template std::unique_ptr<LBDevice> makeLBDevice<D3Q27Lattice>(int);

}  // namespace softflow::nd
