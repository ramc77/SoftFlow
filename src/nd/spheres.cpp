// SoftFlow 3.0 stage 2: immersed boundary and rigid spheres. See spheres.h.
// References:
//   Peskin, Acta Numerica 11, 479 (2002)                        4-point kernel
//   Wang, Fan & Luo, J. Comput. Phys. 227, 8902 (2008)            multi-direct forcing
//   Uhlmann, J. Comput. Phys. 209, 448 (2005); Breugem, ibid. 231, 4469 (2012)
//                                                                 rigid-body inner fluid, retraction
//   Krueger et al., The Lattice Boltzmann Method (Springer 2017), ch. 11
#include "spheres.h"
#include "checkpoint_io.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace softflow::nd {

Real peskin4(Real r) {
    const Real a = std::abs(r);
    if (a < 1.0) return (3.0 - 2.0 * a + std::sqrt(1.0 + 4.0 * a - 4.0 * a * a)) / 8.0;
    if (a < 2.0) return (5.0 - 2.0 * a - std::sqrt(-7.0 + 12.0 * a - 4.0 * a * a)) / 8.0;
    return 0.0;
}

namespace {
inline V3 faceNormal(const std::vector<V3>& y, const std::array<int, 3>& f) {   // 2 x area
    const V3 &a = y[static_cast<size_t>(f[0])], &b = y[static_cast<size_t>(f[1])], &c = y[static_cast<size_t>(f[2])];
    const V3 u{b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}
std::vector<V3> vertexNormalSums(const std::vector<V3>& y, const std::vector<std::array<int, 3>>& f) {
    std::vector<V3> N(y.size(), V3{0, 0, 0});
    for (const auto& t : f) {
        const V3 n = faceNormal(y, t);
        for (int i : t)
            for (size_t a = 0; a < 3; ++a) N[static_cast<size_t>(i)][a] += n[a];
    }
    return N;
}
inline Real length(const V3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
}  // namespace

void offsetSurface(const std::vector<V3>& y, const std::vector<std::array<int, 3>>& f,
                   const std::vector<Real>& d, std::vector<V3>& x) {
    const auto N = vertexNormalSums(y, f);
    x.resize(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        const Real l = length(N[i]), s = l > 0.0 ? d[i] / l : 0.0;
        for (size_t a = 0; a < 3; ++a) x[i][a] = y[i][a] + s * N[i][a];
    }
}

void offsetForces(const std::vector<V3>& y, const std::vector<std::array<int, 3>>& f,
                  const std::vector<Real>& d, std::vector<V3>& F) {
    // F_i . d(d_i n_i) with n = N / |N|: G_i = d_i (1 - n n) F_i / |N_i| against
    // dN_i, and N_i sums (b - a) x (c - a) over the faces around i.
    const auto N = vertexNormalSums(y, f);
    std::vector<V3> G(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        const Real l = length(N[i]);
        if (!(l > 0.0)) { G[i] = {0, 0, 0}; continue; }
        const Real fn = (F[i][0] * N[i][0] + F[i][1] * N[i][1] + F[i][2] * N[i][2]) / (l * l);
        for (size_t a = 0; a < 3; ++a) G[i][a] = d[i] / l * (F[i][a] - fn * N[i][a]);
    }
    for (const auto& t : f) {
        V3 g{0, 0, 0};
        for (int i : t)
            for (size_t a = 0; a < 3; ++a) g[a] += G[static_cast<size_t>(i)][a];
        for (size_t k = 0; k < 3; ++k) {   // d(N . g) / d(vertex k) = (next - after next) x g
            const V3 &p = y[static_cast<size_t>(t[(k + 1) % 3])], &q = y[static_cast<size_t>(t[(k + 2) % 3])];
            const V3 e{p[0] - q[0], p[1] - q[1], p[2] - q[2]};
            V3& o = F[static_cast<size_t>(t[k])];
            o[0] += e[1] * g[2] - e[2] * g[1];
            o[1] += e[2] * g[0] - e[0] * g[2];
            o[2] += e[0] * g[1] - e[1] * g[0];
        }
    }
}

Real insetSurface(const std::vector<V3>& x, const std::vector<std::array<int, 3>>& f,
                  const std::vector<Real>& d, std::vector<V3>& y) {
    if (y.size() != x.size()) y = x;
    std::vector<V3> z;
    Real err = 0.0;
    for (int it = 0; it < 2000; ++it) {   // relaxed fixed point y <- x - d n(y)
        offsetSurface(y, f, d, z);
        err = 0.0;
        for (size_t i = 0; i < x.size(); ++i)
            for (size_t a = 0; a < 3; ++a) {
                const Real r = x[i][a] - z[i][a];
                err = std::max(err, std::abs(r));
                y[i][a] += 0.5 * r;
            }
        if (err < 1e-12) break;
    }
    return err;
}

std::vector<std::array<Real, 3>> fibonacciSphere(int n) {
    std::vector<std::array<Real, 3>> p(static_cast<size_t>(n));
    const Real golden = PI * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < n; ++i) {
        const Real z = 1.0 - (2.0 * i + 1.0) / n;
        const Real r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const Real t = golden * i;
        p[static_cast<size_t>(i)] = {r * std::cos(t), r * std::sin(t), z};
    }
    return p;
}

template <class L>
SphereSuspension<L>::SphereSuspension(LBFluid<L>& fluid, const SphereParams& p) : fluid_(fluid), p_(p) {
    if (p.iterations < 1) throw std::invalid_argument("SphereSuspension: iterations must be >= 1");
    if (!(p.marker_spacing > 0.0)) throw std::invalid_argument("SphereSuspension: marker_spacing must be > 0");
    if (p.membrane_iterations < 0) throw std::invalid_argument("SphereSuspension: membrane_iterations must be >= 0");
    if (!(p.membrane_relaxation > 0.0 && p.membrane_relaxation <= 1.0))
        throw std::invalid_argument("SphereSuspension: membrane_relaxation must be in (0, 1]");
    if (!fluid_.hasForceField()) fluid_.useForceField(true);
    const auto& faces = fluid_.params().faces;
    for (int a = 0; a < 3; ++a) periodic_[a] = faces[2 * a] == LBFace::PERIODIC;
    const Index N = fluid_.grid().size();
    for (auto& t : tmp_) t.assign(static_cast<size_t>(N), 0.0);
}

template <class L>
int SphereSuspension<L>::addSphere(const RigidSphere& s0) {
    RigidSphere s = s0;
    if (isEllipsoid(s)) {
        // A rigid ellipsoid: markers on the ellipsoid scaled by (R - t) / R,
        // R the radius of the sphere of the same volume and t its retraction,
        // at most marker_spacing apart where they are sparsest, each with its
        // own area.
        if (fluid_.grid().n[2] == 1) throw std::invalid_argument("SphereSuspension: rigid ellipsoids need a 3D lattice");
        const V3 a = s.semi_axes;
        if (!(a[1] > 0.0 && a[2] > 0.0)) throw std::invalid_argument("SphereSuspension: an ellipsoid needs three semi-axes > 0");
        const Real Req = std::cbrt(a[0] * a[1] * a[2]);
        const Real t = p_.retraction < 0.0 ? defaultRetraction(Req) : p_.retraction;
        // Retract by scaling: the markers keep the aspect ratio. (Taking t off
        // every axis made a 6:3:3 spheroid tumble as a 2.2:1 one; scaled, its
        // Jeffery half-period is within 1% of the 2:1 value, docs/3d/stage5.md.)
        const Real k = (Req - t) / Req;
        const V3 ra{k * a[0], k * a[1], k * a[2]};
        if (!(std::min({ra[0], ra[1], ra[2]}) > 0.5))
            throw std::invalid_argument("SphereSuspension: each retracted semi-axis must be > 0.5");
        if (!s.fixed && !(s.density >= 0.3 * fluid_.params().rho0))
            throw std::invalid_argument("SphereSuspension: a free ellipsoid needs density >= 0.3 x the fluid density");
        s.orientation = qNormalize(s.orientation);
        s.radius = std::max({a[0], a[1], a[2]});
        std::array<Real, 3> srt = ra;
        std::sort(srt.begin(), srt.end());
        const Real sp2 = p_.marker_spacing * p_.marker_spacing;
        const int n = std::max(12, static_cast<int>(std::ceil(4.0 * PI * srt[1] * srt[2] / sp2)));
        unit_.push_back(fibonacciSphere(n));
        std::vector<V3> body;
        std::vector<Real> area;
        ellipsoidSurface(unit_.back(), ra, body, area);
        for (auto& v : area) v *= p_.marker_spacing;
        spheres_.push_back(s);
        body_.push_back(std::move(body));
        body_dv_.push_back(std::move(area));
        marker_dv_.push_back(0.0);
        marker_r_.push_back(srt[0]);
        return static_cast<int>(spheres_.size()) - 1;
    }
    const Real rm = s.radius - (p_.retraction < 0.0 ? defaultRetraction(s.radius) : p_.retraction);
    if (!(rm > 0.5)) throw std::invalid_argument("SphereSuspension: radius - retraction must be > 0.5");
    if (!s.fixed && !(s.density >= 0.3 * fluid_.params().rho0))
        throw std::invalid_argument("SphereSuspension: a free sphere needs density >= 0.3 x the fluid density "
                                    "(the explicit update is unstable for lighter spheres)");
    const Real area = 4.0 * PI * rm * rm;
    const int n = std::max(12, static_cast<int>(std::lround(area / (p_.marker_spacing * p_.marker_spacing))));
    spheres_.push_back(s);
    unit_.push_back(fibonacciSphere(n));
    marker_dv_.push_back(area / n * p_.marker_spacing);
    marker_r_.push_back(rm);
    body_.emplace_back();
    body_dv_.emplace_back();
    return static_cast<int>(spheres_.size()) - 1;
}

template <class L>
V3 SphereSuspension<L>::markerArm(size_t s, size_t k) const {
    if (body_[s].empty()) {
        const Real rm = marker_r_[s];
        const auto& e = unit_[s][k];
        return {rm * e[0], rm * e[1], rm * e[2]};
    }
    return qRotate(spheres_[s].orientation, body_[s][k]);
}

template <class L>
Real SphereSuspension<L>::surfaceToward(const RigidSphere& s, const V3& dir, V3& arm, Real& Rc) const {
    if (!isEllipsoid(s)) {
        arm = {s.radius * dir[0], s.radius * dir[1], s.radius * dir[2]};
        Rc = s.radius;
        return s.radius;
    }
    const Ellipsoid e = rigidGeometry(s);
    const Real h = ellipsoidSupport(e, dir, arm);
    Rc = ellipsoidCurvatureRadius(e, arm);
    return h;
}

template <class L>
Real SphereSuspension<L>::wallGap(const RigidSphere& s, V3& n, V3& vw, V3& arm, Real& Rc) {
    const V3 c{s.center[0], s.center[1], s.center[2]};
    const Real dc = walls().distance(c, n, &vw);
    if (!isEllipsoid(s)) {
        Rc = s.radius;
        arm = {-s.radius * n[0], -s.radius * n[1], -s.radius * n[2]};
        return dc - s.radius;
    }
    // The wall plane nearest the centre and nearest each axis tip; the body's
    // gap to each plane is its distance along the plane normal minus its
    // support, and the smallest gap wins.
    const Ellipsoid e = rigidGeometry(s);
    Real best = 1e300;
    auto tryPoint = [&](const V3& x) {
        V3 nk, vk;
        const Real dk = walls().distance(x, nk, &vk);
        const Real along = (c[0] - x[0]) * nk[0] + (c[1] - x[1]) * nk[1] + (c[2] - x[2]) * nk[2] + dk;
        V3 ak;
        const Real h = ellipsoidSupport(e, V3{-nk[0], -nk[1], -nk[2]}, ak);
        const Real gap = along - h;
        if (gap < best) { best = gap; n = nk; vw = vk; arm = ak; }
    };
    tryPoint(c);
    for (int i = 0; i < 3; ++i)
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            V3 ax{0, 0, 0};
            ax[static_cast<size_t>(i)] = sgn * e.a[static_cast<size_t>(i)];
            const V3 tip = qRotate(e.q, ax);
            tryPoint(V3{c[0] + tip[0], c[1] + tip[1], c[2] + tip[2]});
        }
    Rc = ellipsoidCurvatureRadius(e, arm);
    return best;
}

template <class L>
void SphereSuspension<L>::stencil(const std::array<Real, 3>& x, Stencil& s) const {
    const auto& g = fluid_.grid();
    Index idx[3][4];
    Real w[3][4];
    for (int a = 0; a < 3; ++a) {
        const Index n = g.n[a];
        const Index base = static_cast<Index>(std::floor(x[a])) - 1;
        for (int i = 0; i < 4; ++i) {
            Index j = base + i;
            Real wt = peskin4(x[a] - static_cast<Real>(j));
            if (periodic_[a]) {
                j = ((j % n) + n) % n;
            } else if (j < 0 || j >= n) {
                wt = 0.0;   // past a wall or an open plane: dropped, renormalised below
                j = 0;
            }
            idx[a][i] = j;
            w[a][i] = wt;
        }
    }
    s.count = 0;
    Real sum = 0.0;
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                const Real wt = w[0][i] * w[1][j] * w[2][k];
                if (wt == 0.0) continue;
                const Index node = idx[0][i] + g.n[0] * (idx[1][j] + g.n[1] * idx[2][k]);
                if (fluid_.solidAt(node)) continue;
                s.node[s.count] = node;
                s.w[s.count] = wt;
                ++s.count;
                sum += wt;
            }
    if (sum > 0.0 && sum != 1.0)
        for (int c = 0; c < s.count; ++c) s.w[c] /= sum;
}

template <class L>
std::array<Real, 3> SphereSuspension<L>::interpolateVelocity(const std::array<Real, 3>& x) const {
    Stencil st;
    stencil(x, st);
    std::array<Real, 3> u{0.0, 0.0, 0.0};
    for (int c = 0; c < st.count; ++c)
        for (int a = 0; a < 3; ++a) u[a] += st.w[c] * velF(a)[static_cast<size_t>(st.node[c])];
    return u;
}

template <class L>
void SphereSuspension<L>::forcing() {
    std::vector<std::vector<std::array<Real, 3>>> fk(spheres_.size());
    for (size_t s = 0; s < spheres_.size(); ++s)
        fk[s].assign(unit_[s].size(), {0.0, 0.0, 0.0});
    if (dib_) {   // the same passes with the stencils, sums and spreading on the device
        size_t M = 0;
        for (const auto& u : unit_) M += u.size();
        std::vector<Real> U(3 * M);
        dval_.resize(3 * M);
        dscale_.resize(M);
        dout_.resize(4 * M);
        for (size_t s = 0, i = 0; s < spheres_.size(); ++s) {
            const RigidSphere& sp = spheres_[s];
            for (size_t k = 0; k < unit_[s].size(); ++k, ++i) {
                const std::array<Real, 3> r = markerArm(s, k);
                U[3 * i] = sp.velocity[0] + sp.omega[1] * r[2] - sp.omega[2] * r[1];
                U[3 * i + 1] = sp.velocity[1] + sp.omega[2] * r[0] - sp.omega[0] * r[2];
                U[3 * i + 2] = sp.velocity[2] + sp.omega[0] * r[1] - sp.omega[1] * r[0];
                dscale_[i] = markerVolume(s, k);
            }
        }
        for (int it = 0; it < p_.iterations && M > 0; ++it) {
            fluid_.ibInterpolate(1, true, dout_);
            for (size_t s = 0, i = 0; s < spheres_.size(); ++s)
                for (size_t k = 0; k < unit_[s].size(); ++k, ++i) {
                    const Real rk = dout_[4 * i];
                    for (int a = 0; a < 3; ++a) {
                        const Real dF = 2.0 * rk * (U[3 * i + static_cast<size_t>(a)] - dout_[4 * i + 1 + static_cast<size_t>(a)]);
                        fk[s][k][a] += dF;
                        dval_[3 * i + static_cast<size_t>(a)] = dF;
                    }
                }
            fluid_.ibSpread(1, dval_, dscale_);
        }
    }
    const auto& rho = rhoF();
    Stencil st;
    for (int it = 0; it < p_.iterations && !dib_; ++it) {
        clearTmp();
        for (size_t s = 0; s < spheres_.size(); ++s) {
            const RigidSphere& sp = spheres_[s];
            for (size_t k = 0; k < unit_[s].size(); ++k) {
                const Real dv = markerVolume(s, k);
                const std::array<Real, 3> r = markerArm(s, k);
                const std::array<Real, 3> X = {sp.center[0] + r[0], sp.center[1] + r[1], sp.center[2] + r[2]};
                const std::array<Real, 3> U = {sp.velocity[0] + sp.omega[1] * r[2] - sp.omega[2] * r[1],
                                               sp.velocity[1] + sp.omega[2] * r[0] - sp.omega[0] * r[2],
                                               sp.velocity[2] + sp.omega[0] * r[1] - sp.omega[1] * r[0]};
                stencil(X, st);
                Real u[3] = {0.0, 0.0, 0.0}, rk = 0.0;
                for (int c = 0; c < st.count; ++c) {
                    const size_t n = static_cast<size_t>(st.node[c]);
                    for (int a = 0; a < 3; ++a) u[a] += st.w[c] * velF(a)[n];
                    rk += st.w[c] * rho[n];
                }
                for (int a = 0; a < 3; ++a) {
                    const Real dF = 2.0 * rk * (U[a] - u[a]);   // force density at the marker
                    fk[s][k][a] += dF;
                    for (int c = 0; c < st.count; ++c)
                        tmp_[a][static_cast<size_t>(st.node[c])] += dF * st.w[c] * dv;
                }
            }
        }
        applyTmp();   // add this pass to the force field and correct the velocity it moves
    }
    // Force and torque of the fluid on each sphere.
    for (size_t s = 0; s < spheres_.size(); ++s) {
        RigidSphere& sp = spheres_[s];
        std::array<Real, 3> F{0.0, 0.0, 0.0}, T{0.0, 0.0, 0.0};
        for (size_t k = 0; k < unit_[s].size(); ++k) {
            const Real dv = markerVolume(s, k);
            const V3 r = markerArm(s, k);
            const auto& f = fk[s][k];
            for (int a = 0; a < 3; ++a) F[a] -= f[a] * dv;
            T[0] -= (r[1] * f[2] - r[2] * f[1]) * dv;
            T[1] -= (r[2] * f[0] - r[0] * f[2]) * dv;
            T[2] -= (r[0] * f[1] - r[1] * f[0]) * dv;
        }
        sp.force = F;
        sp.torque = T;
    }
}

template <class L>
void SphereSuspension<L>::innerBox(const RigidSphere& sp, Index lo[3], Index hi[3]) const {
    const auto& g = fluid_.grid();
    for (int a = 0; a < 3; ++a) {
        lo[a] = static_cast<Index>(std::floor(sp.center[a] - sp.radius - 1.0));
        hi[a] = static_cast<Index>(std::ceil(sp.center[a] + sp.radius + 1.0));
        if (!periodic_[a]) { lo[a] = std::max<Index>(lo[a], 0); hi[a] = std::min<Index>(hi[a], g.n[a] - 1); }
        if (g.n[a] == 1) { lo[a] = hi[a] = 0; }
    }
}

template <class L>
void SphereSuspension<L>::deviceBegin() {
    const auto& g = fluid_.grid();
    const size_t N = static_cast<size_t>(g.size());
    if (drho_.size() != N) {
        drho_.assign(N, 0.0);
        for (auto& v : du_) v.assign(N, 0.0);
        dmark_.assign(N, 0);
        dstamp_ = 0;
    }
    if (++dstamp_ == 0) { std::fill(dmark_.begin(), dmark_.end(), 0u); dstamp_ = 1; }
    dnodes_.clear();
    auto add = [&](Index n) {
        auto& m = dmark_[static_cast<size_t>(n)];
        if (m != dstamp_) { m = dstamp_; dnodes_.push_back(n); }
    };
    Stencil st;
    for (size_t ci = 0; ci < capsules_.size(); ++ci)
        for (const auto& x : markers(ci)) {
            stencil(x, st);
            for (int k = 0; k < st.count; ++k) add(st.node[k]);
        }
    for (size_t s = 0; s < spheres_.size(); ++s) {
        const RigidSphere& sp = spheres_[s];
        for (size_t k = 0; k < unit_[s].size(); ++k) {
            const std::array<Real, 3> r = markerArm(s, k);
            const std::array<Real, 3> X = {sp.center[0] + r[0], sp.center[1] + r[1], sp.center[2] + r[2]};
            stencil(X, st);
            for (int c = 0; c < st.count; ++c) add(st.node[c]);
        }
        if (coupling_ != 0) continue;
        Index lo[3], hi[3];
        innerBox(sp, lo, hi);
        for (Index kz = lo[2]; kz <= hi[2]; ++kz)
            for (Index jy = lo[1]; jy <= hi[1]; ++jy)
                for (Index ix = lo[0]; ix <= hi[0]; ++ix) {
                    const Index c[3] = {ix, jy, kz};
                    Index w[3];
                    for (int a = 0; a < 3; ++a) w[a] = periodic_[a] ? ((c[a] % g.n[a]) + g.n[a]) % g.n[a] : c[a];
                    add(w[0] + g.n[0] * (w[1] + g.n[1] * w[2]));
                }
    }
    fluid_.gatherNodes(dnodes_, dbuf_);
    for (size_t i = 0; i < dnodes_.size(); ++i) {
        const size_t n = static_cast<size_t>(dnodes_[i]);
        drho_[n] = dbuf_[4 * i];
        for (int a = 0; a < 3; ++a) du_[a][n] = dbuf_[4 * i + 1 + static_cast<size_t>(a)];
    }
    dmode_ = true;
}

template <class L>
void SphereSuspension<L>::gatherBoxes(bool onlyNew) {
    const auto& g = fluid_.grid();
    const size_t N = static_cast<size_t>(g.size());
    if (drho_.size() != N) {
        drho_.assign(N, 0.0);
        for (auto& v : du_) v.assign(N, 0.0);
        dmark_.assign(N, 0);
        dstamp_ = 0;
    }
    if (++dstamp_ == 0) { std::fill(dmark_.begin(), dmark_.end(), 0u); dstamp_ = 1; }
    dnodes_.clear();
    for (const auto& sp : spheres_) {
        if (onlyNew && sp.inner_known) continue;
        Index lo[3], hi[3];
        innerBox(sp, lo, hi);
        for (Index kz = lo[2]; kz <= hi[2]; ++kz)
            for (Index jy = lo[1]; jy <= hi[1]; ++jy)
                for (Index ix = lo[0]; ix <= hi[0]; ++ix) {
                    const Index c[3] = {ix, jy, kz};
                    Index w[3];
                    for (int a = 0; a < 3; ++a) w[a] = periodic_[a] ? ((c[a] % g.n[a]) + g.n[a]) % g.n[a] : c[a];
                    const Index n = w[0] + g.n[0] * (w[1] + g.n[1] * w[2]);
                    auto& m = dmark_[static_cast<size_t>(n)];
                    if (m != dstamp_) { m = dstamp_; dnodes_.push_back(n); }
                }
    }
    if (dnodes_.empty()) return;
    fluid_.gatherNodes(dnodes_, dbuf_);
    for (size_t i = 0; i < dnodes_.size(); ++i) {
        const size_t n = static_cast<size_t>(dnodes_[i]);
        drho_[n] = dbuf_[4 * i];
        for (int a = 0; a < 3; ++a) du_[a][n] = dbuf_[4 * i + 1 + static_cast<size_t>(a)];
    }
}

template <class L>
void SphereSuspension<L>::deviceStep() {
    struct Off { bool& a; bool& b; ~Off() { a = false; b = false; } } off{dmode_, dib_};
    dmode_ = true;   // innerMomentum() reads the gathered boxes
    // a new body's inner fluid momentum is taken before this step's forcing (see endStep)
    bool fresh = false;
    for (const auto& sp : spheres_) fresh |= !sp.inner_known;
    if (fresh) {
        gatherBoxes(true);
        for (auto& sp : spheres_)
            if (!sp.inner_known) {
                innerMomentum(sp, sp.inner_momentum, sp.inner_angular);
                sp.inner_known = true;
            }
    }
    dib_ = true;
    dX_.clear();
    for (size_t ci = 0; ci < capsules_.size(); ++ci)
        for (const auto& x : markers(ci)) dX_.insert(dX_.end(), x.begin(), x.end());
    fluid_.ibMarkers(0, dX_, periodic_);
    dX_.clear();
    for (size_t s = 0; s < spheres_.size(); ++s) {
        const RigidSphere& sp = spheres_[s];
        for (size_t k = 0; k < unit_[s].size(); ++k) {
            const std::array<Real, 3> r = markerArm(s, k);
            dX_.push_back(sp.center[0] + r[0]);
            dX_.push_back(sp.center[1] + r[1]);
            dX_.push_back(sp.center[2] + r[2]);
        }
    }
    fluid_.ibMarkers(1, dX_, periodic_);
    spreadCapsuleForces();
    forcing();
    moveCapsules();
    gatherBoxes(false);   // the corrected velocity inside the bodies
    moveSpheres();
}

template <class L>
void SphereSuspension<L>::clearTmp() {
    if (dmode_ && tmp_zero_) return;   // only listed nodes were written, and applyTmp() zeroed them
    for (auto& t : tmp_) std::fill(t.begin(), t.end(), 0.0);
    tmp_zero_ = true;
}

template <class L>
void SphereSuspension<L>::applyTmp() {
    if (dmode_) {
        dbuf_.resize(3 * dnodes_.size());
        for (size_t i = 0; i < dnodes_.size(); ++i) {
            const size_t n = static_cast<size_t>(dnodes_[i]);
            for (int a = 0; a < 3; ++a) {
                const Real d = tmp_[a][n];
                dbuf_[3 * i + static_cast<size_t>(a)] = d;
                tmp_[a][n] = 0.0;
                if (d == 0.0) continue;
                du_[a][n] += d / (2.0 * drho_[n]);   // the host copy follows the device
            }
        }
        fluid_.addForceAtNodes(dnodes_, dbuf_);
        tmp_zero_ = true;
        return;
    }
    tmp_zero_ = false;
    const size_t N = static_cast<size_t>(fluid_.grid().size());
    const auto& rho = fluid_.density();
    for (int a = 0; a < 3; ++a) {
        auto& f = fluid_.forceField(a);
        auto& u = fluid_.velocityRW(a);
        const auto& t = tmp_[a];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index n = 0; n < static_cast<Index>(N); ++n) {
            const Real d = t[static_cast<size_t>(n)];
            if (d == 0.0) continue;
            f[static_cast<size_t>(n)] += d;
            u[static_cast<size_t>(n)] += d / (2.0 * rho[static_cast<size_t>(n)]);
        }
    }
}

template <class L>
void SphereSuspension<L>::innerMomentum(const RigidSphere& sp, std::array<Real, 3>& I,
                                        std::array<Real, 3>& J) const {
    const auto& g = fluid_.grid();
    I = {0.0, 0.0, 0.0};
    J = {0.0, 0.0, 0.0};
    const bool ell = isEllipsoid(sp);
    const Ellipsoid e = rigidGeometry(sp);   // centre at the unwrapped position: c below is unwrapped too
    Index lo[3], hi[3];
    innerBox(sp, lo, hi);
    for (Index k = lo[2]; k <= hi[2]; ++k)
        for (Index j = lo[1]; j <= hi[1]; ++j)
            for (Index i = lo[0]; i <= hi[0]; ++i) {
                const Index c[3] = {i, j, k};
                Real r[3], d2 = 0.0;
                Index w[3];
                for (int a = 0; a < 3; ++a) {
                    r[a] = static_cast<Real>(c[a]) - sp.center[a];
                    if (g.n[a] == 1) r[a] = 0.0;
                    d2 += r[a] * r[a];
                    w[a] = periodic_[a] ? ((c[a] % g.n[a]) + g.n[a]) % g.n[a] : c[a];
                }
                Real phi;
                if (ell) {
                    V3 nn, arm;
                    const Real d = ellipsoidDistance(e, V3{static_cast<Real>(c[0]), static_cast<Real>(c[1]),
                                                           static_cast<Real>(c[2])}, nn, arm);
                    phi = std::min(1.0, std::max(0.0, 0.5 - d));
                } else {
                    phi = std::min(1.0, std::max(0.0, sp.radius + 0.5 - std::sqrt(d2)));
                }
                if (phi == 0.0) continue;
                const Index n = w[0] + g.n[0] * (w[1] + g.n[1] * w[2]);
                if (fluid_.solidAt(n)) continue;
                const Real u[3] = {velF(0)[static_cast<size_t>(n)], velF(1)[static_cast<size_t>(n)],
                                   velF(2)[static_cast<size_t>(n)]};
                for (int a = 0; a < 3; ++a) I[a] += phi * u[a];
                J[0] += phi * (r[1] * u[2] - r[2] * u[1]);
                J[1] += phi * (r[2] * u[0] - r[0] * u[2]);
                J[2] += phi * (r[0] * u[1] - r[1] * u[0]);
            }
}

template <class L>
void SphereSuspension<L>::sphereContacts() {
    for (auto& sp : spheres_) { sp.contact_force = {0, 0, 0}; sp.contact_torque = {0, 0, 0}; }
    if (!contact_.enabled || spheres_.empty()) return;
    const auto& g = fluid_.grid();
    const bool cs = contact_.friction_model == 1;
    if (cs) {
        shist_.resize(spheres_.size());
        for (auto& h : shist_) h.expire();
    }
    auto crossv = [](const V3& a, const V3& b) {
        return V3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    };
    auto add = [](std::array<Real, 3>& to, const V3& f, Real s) {
        for (int a = 0; a < 3; ++a) to[static_cast<size_t>(a)] += s * f[static_cast<size_t>(a)];
    };
    auto vec = [](const std::array<Real, 3>& a) { return V3{a[0], a[1], a[2]}; };
    if (contact_.pairs)
        for (size_t i = 0; i < spheres_.size(); ++i)
            for (size_t j = i + 1; j < spheres_.size(); ++j) {
                auto& s1 = spheres_[i];
                auto& s2 = spheres_[j];
                V3 d;
                for (int a = 0; a < 3; ++a) {
                    d[static_cast<size_t>(a)] = s1.center[static_cast<size_t>(a)] - s2.center[static_cast<size_t>(a)];
                    if (periodic_[a] && g.n[a] > 1) {
                        const Real Lx = static_cast<Real>(g.n[a]);
                        d[static_cast<size_t>(a)] -= Lx * std::round(d[static_cast<size_t>(a)] / Lx);
                    }
                }
                const Real r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if (r < 1e-12) continue;
                if (!(r - s1.radius - s2.radius < contact_.r_cut)) continue;   // bounding spheres apart
                const V3 n{d[0] / r, d[1] / r, d[2] / r};             // from 2 to 1
                // the surfaces facing each other along the line of centres (for
                // ellipsoids the gap along it, a lower bound of the distance)
                V3 a1, a2;
                Real R1, R2;
                const Real h1 = surfaceToward(s1, V3{-n[0], -n[1], -n[2]}, a1, R1);
                const Real h2 = surfaceToward(s2, n, a2, R2);
                const Real h = r - h1 - h2;
                if (!(h < contact_.r_cut)) continue;
                const V3 w1 = crossv(vec(s1.omega), a1), w2 = crossv(vec(s2.omega), a2);
                const V3 v{s1.velocity[0] + w1[0] - s2.velocity[0] - w2[0], s1.velocity[1] + w1[1] - s2.velocity[1] - w2[1],
                           s1.velocity[2] + w1[2] - s2.velocity[2] - w2[2]};
                ContactSpring* spr = cs ? &shist_[i].s[static_cast<int>(j)] : nullptr;
                const V3 f = rigidContactForce(h, R1, R2, n, v, contact_, spr, cs ? shist_[i].stamp : 0);
                add(s1.contact_force, f, 1.0);
                add(s2.contact_force, f, -1.0);
                add(s1.contact_torque, crossv(a1, f), 1.0);
                add(s2.contact_torque, crossv(a2, f), -1.0);
            }
    if (contact_.walls)
        for (size_t i = 0; i < spheres_.size(); ++i) {
            auto& sp = spheres_[i];
            V3 n, vw, a1;
            Real R1;
            const Real h = wallGap(sp, n, vw, a1, R1);
            if (!(h < contact_.r_cut)) continue;
            const V3 w1 = crossv(vec(sp.omega), a1);
            const V3 v{sp.velocity[0] + w1[0] - vw[0], sp.velocity[1] + w1[1] - vw[1], sp.velocity[2] + w1[2] - vw[2]};
            ContactSpring* spr = cs ? &shist_[i].s[-1] : nullptr;
            const V3 f = rigidContactForce(h, R1, 0.0, n, v, contact_, spr, cs ? shist_[i].stamp : 0);
            add(sp.contact_force, f, 1.0);
            add(sp.contact_torque, crossv(a1, f), 1.0);
        }
}

template <class L>
void SphereSuspension<L>::moveSpheres() {
    const Real rhof = fluid_.params().rho0;
    sphereContacts();   // sphere-sphere and sphere-wall contact (no-op without setContact)
    for (auto& sp : spheres_) {
        std::array<Real, 3> I, J;
        innerMomentum(sp, I, J);
        if (!sp.inner_known) { sp.inner_momentum = I; sp.inner_angular = J; sp.inner_known = true; }
        if (!sp.fixed && isEllipsoid(sp)) {
            // Newton-Euler for an ellipsoid: the angular momentum in the body
            // frame, L_b = I_b omega_b, takes the torque; the orientation turns
            // with the new omega below.
            const Real Vp = ellipsoidVolume(sp.semi_axes);
            const Real mp = sp.density * Vp;
            const V3 Ib = ellipsoidInertiaPerMass(sp.semi_axes);
            V3 T;
            for (int a = 0; a < 3; ++a) {
                const Real F = 0.5 * (sp.force[a] + sp.force_prev[a]);
                sp.velocity[a] += (F + rhof * (I[a] - sp.inner_momentum[a])
                                   + (sp.density - rhof) * Vp * p_.gravity[a] + sp.external_force[a]
                                   + sp.capsule_force[a] + sp.contact_force[a]) / mp;
                T[static_cast<size_t>(a)] = 0.5 * (sp.torque[a] + sp.torque_prev[a]) + rhof * (J[a] - sp.inner_angular[a])
                                            + sp.external_torque[a] + sp.capsule_torque[a] + sp.contact_torque[a];
            }
            const V3 wb = qRotateInv(sp.orientation, V3{sp.omega[0], sp.omega[1], sp.omega[2]});
            const V3 Tb = qRotateInv(sp.orientation, T);
            // Euler's equations in the body frame: I dw/dt = T - w x (I w)
            const V3 Lb{mp * Ib[0] * wb[0], mp * Ib[1] * wb[1], mp * Ib[2] * wb[2]};
            const V3 gyro{wb[1] * Lb[2] - wb[2] * Lb[1], wb[2] * Lb[0] - wb[0] * Lb[2], wb[0] * Lb[1] - wb[1] * Lb[0]};
            V3 wn;
            for (int a = 0; a < 3; ++a)
                wn[static_cast<size_t>(a)] = wb[static_cast<size_t>(a)]
                                             + (Tb[static_cast<size_t>(a)] - gyro[static_cast<size_t>(a)]) / (mp * Ib[static_cast<size_t>(a)]);
            const V3 w = qRotate(sp.orientation, wn);
            sp.omega = {w[0], w[1], w[2]};
        } else if (!sp.fixed) {
            const Real Vp = 4.0 / 3.0 * PI * sp.radius * sp.radius * sp.radius;
            const Real mp = sp.density * Vp;
            const Real Ip = 0.4 * mp * sp.radius * sp.radius;
            for (int a = 0; a < 3; ++a) {
                const Real F = 0.5 * (sp.force[a] + sp.force_prev[a]);
                const Real T = 0.5 * (sp.torque[a] + sp.torque_prev[a]);
                sp.velocity[a] += (F + rhof * (I[a] - sp.inner_momentum[a])
                                   + (sp.density - rhof) * Vp * p_.gravity[a] + sp.external_force[a]
                                   + sp.capsule_force[a] + sp.contact_force[a]) / mp;
                sp.omega[a] += (T + rhof * (J[a] - sp.inner_angular[a]) + sp.external_torque[a]
                                + sp.capsule_torque[a] + sp.contact_torque[a]) / Ip;
            }
            if (L::D == 2) { sp.velocity[2] = 0.0; sp.omega[0] = sp.omega[1] = 0.0; }
        }
        sp.inner_momentum = I;
        sp.inner_angular = J;
        sp.force_prev = sp.force;
        sp.torque_prev = sp.torque;
    }
    sphereLubrication();   // implicit squeeze films (no-op when off)
    advanceSpheres();
}

template <class L>
void SphereSuspension<L>::step() {
    beginStep();
    if (fluid_on_) {
        fluid_.collideAndStream();     // with last step's force field
        fluid_.clearForceField();
        fluid_.updateMacroscopic();    // velocity without the immersed-boundary force
    } else {
        fluid_.skipStep();             // no fluid: the clock still runs
    }
    endStep();
}

template <class L>
bool SphereSuspension<L>::beginStep() {
    if (fluid_on_ && steps_ % visc_every_ == 0 && needViscosity()) {
        updateViscosityField();        // inner fluid (stage 4)
        return true;
    }
    return false;
}

template <class L>
void SphereSuspension<L>::endStep() {
    ++steps_;
    syncMarkers();
    // A device fluid couples on the device, except where the classic code has to
    // run on host copies of the marker nodes: one-way, and semi-implicit membranes.
    if (fluid_on_ && coupling_ == 0 && fluid_.onDevice() && !semiImplicit()) { deviceStep(); return; }
    if (fluid_on_ && coupling_ < 2 && fluid_.onDevice()) deviceBegin();
    struct Off { bool& m; ~Off() { m = false; } } off{dmode_};   // host copies are valid this step only
    if (fluid_on_ && coupling_ == 0) {
        // A new body's inner fluid momentum is taken before this step's forcing
        // accelerates that fluid, so the change is credited to the body and the
        // total momentum (fluid + bodies - inner fluid) is conserved from the
        // first step on (a sphere started faster than the fluid around it).
        for (auto& sp : spheres_)
            if (!sp.inner_known) {
                innerMomentum(sp, sp.inner_momentum, sp.inner_angular);
                sp.inner_known = true;
            }
        spreadCapsuleForces();         // membrane forces into the field; velocity corrected
        forcing();                     // sphere forcing on top; velocity corrected to match
        moveCapsules();                // vertices move with the corrected velocity
        moveSpheres();
    } else if (fluid_on_ && coupling_ == 1) {
        moveCapsules();                // one-way: vertices with the fluid, which feels nothing
        oneWaySpheres();
    } else {
        dryStep();
    }
}

template <class L>
void SphereSuspension<L>::setCoupling(int mode, Real drag) {
    if (mode < 0 || mode > 2) throw std::invalid_argument("setCoupling: mode is 0 (two-way), 1 (one-way) or 2 (none)");
    if (!(drag > 0.0)) throw std::invalid_argument("setCoupling: drag must be > 0");
    coupling_ = mode;
    dry_drag_ = drag;
}

template <class L>
std::array<std::array<Real, 3>, 3> SphereSuspension<L>::surfaceInertia(size_t s, bool markers) const {
    // J = sum w (|r|^2 1 - r r) over the surface, in the lab frame: w the
    // marker volumes (markers = true) or the areas of the true surface
    const RigidSphere& sp = spheres_[s];
    std::array<std::array<Real, 3>, 3> J{};
    auto add = [&](const V3& r, Real w) {
        const Real r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) J[a][b] += w * ((a == b ? r2 : 0.0) - r[a] * r[b]);
    };
    if (markers) {
        for (size_t k = 0; k < unit_[s].size(); ++k) add(markerArm(s, k), markerVolume(s, k));
        return J;
    }
    if (!isEllipsoid(sp)) {
        const Real v = 2.0 / 3.0 * 4.0 * PI * sp.radius * sp.radius * sp.radius * sp.radius;
        J[0][0] = J[1][1] = J[2][2] = v;
        return J;
    }
    std::vector<V3> body;
    std::vector<Real> area;
    ellipsoidSurface(unit_[s], sp.semi_axes, body, area);
    for (size_t k = 0; k < body.size(); ++k) add(qRotate(sp.orientation, body[k]), area[k]);
    return J;
}

namespace {
V3 solve3(const std::array<std::array<Real, 3>, 3>& A, const V3& b) {
    const Real det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                     + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    if (!(std::abs(det) > 0.0)) return {0, 0, 0};
    V3 x;
    for (int c = 0; c < 3; ++c) {
        auto M = A;
        for (int r = 0; r < 3; ++r) M[r][c] = b[static_cast<size_t>(r)];
        x[static_cast<size_t>(c)] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
    }
    return x;
}
}  // namespace

template <class L>
void SphereSuspension<L>::advanceSpheres() {
    const auto& g = fluid_.grid();
    for (auto& sp : spheres_) {
        if (isEllipsoid(sp)) sp.orientation = qTurn(sp.orientation, V3{sp.omega[0], sp.omega[1], sp.omega[2]});
        for (int a = 0; a < 3; ++a) {
            sp.center[a] += sp.velocity[a];
            if (periodic_[a]) {
                const Real n = static_cast<Real>(g.n[a]);
                sp.center[a] = std::fmod(std::fmod(sp.center[a] + 0.5, n) + n, n) - 0.5;
            }
        }
    }
}

template <class L>
void SphereSuspension<L>::oneWaySpheres() {
    // the rigid-body fit of the fluid velocity at the markers, weighted by
    // the marker volumes: U = sum w u / sum w, Omega = J^-1 sum w r x u
    for (size_t s = 0; s < spheres_.size(); ++s) {
        RigidSphere& sp = spheres_[s];
        sp.force = sp.torque = {0.0, 0.0, 0.0};
        if (sp.fixed) continue;
        V3 P{0, 0, 0}, Lm{0, 0, 0};
        Real W = 0.0;
        for (size_t k = 0; k < unit_[s].size(); ++k) {
            const V3 r = markerArm(s, k);
            const Real w = markerVolume(s, k);
            const V3 u = interpolateVelocity({sp.center[0] + r[0], sp.center[1] + r[1], sp.center[2] + r[2]});
            for (int a = 0; a < 3; ++a) P[static_cast<size_t>(a)] += w * u[static_cast<size_t>(a)];
            Lm[0] += w * (r[1] * u[2] - r[2] * u[1]);
            Lm[1] += w * (r[2] * u[0] - r[0] * u[2]);
            Lm[2] += w * (r[0] * u[1] - r[1] * u[0]);
            W += w;
        }
        const V3 Om = solve3(surfaceInertia(s, true), Lm);
        for (int a = 0; a < 3; ++a) {
            sp.velocity[a] = P[static_cast<size_t>(a)] / W;
            sp.omega[a] = Om[static_cast<size_t>(a)];
        }
        if (L::D == 2) { sp.velocity[2] = 0.0; sp.omega[0] = sp.omega[1] = 0.0; }
    }
    advanceSpheres();
}

template <class L>
void SphereSuspension<L>::dryStep() {
    // Particles in an overdamped medium, without hydrodynamics.
    if (!capsules_.empty()) {
        std::vector<std::vector<V3>> F;
        capsuleForces(F);   // membrane, viscosity, adhesion, weight, contact (with walls, capsules, spheres)
        for (size_t ci = 0; ci < capsules_.size(); ++ci) {
            auto& x = capsules_[ci].positions();
            const auto A = vertexAreas(x, capsules_[ci].faces());
            std::vector<V3> u(x.size());
            for (size_t v = 0; v < x.size(); ++v)
                for (int a = 0; a < 3; ++a)
                    u[v][static_cast<size_t>(a)] = F[ci][v][static_cast<size_t>(a)] / (dry_drag_ * std::max(A[v], Real(1e-12)));
            for (size_t v = 0; v < x.size(); ++v)
                for (int a = 0; a < 3; ++a) x[v][static_cast<size_t>(a)] += u[v][static_cast<size_t>(a)];
            cap_vel_[ci] = std::move(u);
        }
    }
    sphereContacts();
    const Real rhof = fluidDensityForBuoyancy();
    for (size_t s = 0; s < spheres_.size(); ++s) {
        RigidSphere& sp = spheres_[s];
        sp.force = sp.torque = {0.0, 0.0, 0.0};
        if (sp.fixed) continue;
        const Real Vp = rigidVolume(sp);
        Real A;
        if (isEllipsoid(sp)) {
            std::vector<V3> body;
            std::vector<Real> area;
            ellipsoidSurface(unit_[s], sp.semi_axes, body, area);
            A = 0.0;
            for (Real a : area) A += a;
        } else {
            A = 4.0 * PI * sp.radius * sp.radius;
        }
        V3 F, T;
        for (int a = 0; a < 3; ++a) {
            F[static_cast<size_t>(a)] = (sp.density - rhof) * Vp * p_.gravity[a] + sp.external_force[a]
                                        + sp.capsule_force[a] + sp.contact_force[a];
            T[static_cast<size_t>(a)] = sp.external_torque[a] + sp.capsule_torque[a] + sp.contact_torque[a];
        }
        const V3 Om = solve3(surfaceInertia(s, false), T);
        for (int a = 0; a < 3; ++a) {
            sp.velocity[a] = F[static_cast<size_t>(a)] / (dry_drag_ * A);
            sp.omega[a] = Om[static_cast<size_t>(a)] / dry_drag_;
        }
        if (L::D == 2) { sp.velocity[2] = 0.0; sp.omega[0] = sp.omega[1] = 0.0; }
    }
    advanceSpheres();
}

namespace {
/// Distance through the body from each vertex, along its inward normal.
std::vector<Real> wallThickness(const std::vector<V3>& x, const std::vector<std::array<int, 3>>& f) {
    const auto N = vertexNormalSums(x, f);
    std::vector<Real> t(x.size());
    const Index nv = static_cast<Index>(x.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index iv = 0; iv < nv; ++iv) {
        const size_t i = static_cast<size_t>(iv);
        const Real l = length(N[i]);
        Real best = 1e30;
        for (const auto& tri : f) {
            if (tri[0] == iv || tri[1] == iv || tri[2] == iv) continue;
            const V3 n = faceNormal(x, tri);
            const V3 u{-N[i][0] / l, -N[i][1] / l, -N[i][2] / l};
            const Real un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
            if (!(un > 0.0)) continue;   // leaving through this face
            const V3& a = x[static_cast<size_t>(tri[0])];
            const Real s = ((a[0] - x[i][0]) * n[0] + (a[1] - x[i][1]) * n[1] + (a[2] - x[i][2]) * n[2]) / un;
            if (!(s > 1e-9) || s >= best) continue;
            const V3 q{x[i][0] + s * u[0], x[i][1] + s * u[1], x[i][2] + s * u[2]};
            bool in = true;
            for (size_t k = 0; k < 3 && in; ++k) {
                const V3 &b = x[static_cast<size_t>(tri[k])], &c = x[static_cast<size_t>(tri[(k + 1) % 3])];
                const V3 e{c[0] - b[0], c[1] - b[1], c[2] - b[2]}, w{q[0] - b[0], q[1] - b[1], q[2] - b[2]};
                in = (e[1] * w[2] - e[2] * w[1]) * n[0] + (e[2] * w[0] - e[0] * w[2]) * n[1] +
                     (e[0] * w[1] - e[1] * w[0]) * n[2] >= -1e-9 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            }
            if (in) best = s;
        }
        t[i] = best;
    }
    return t;
}
}  // namespace

template <class L>
int SphereSuspension<L>::addCapsule(const TriMesh& mesh, const MembraneParams3D& p) {
    if (fluid_.grid().n[2] == 1) throw std::invalid_argument("addCapsule: capsules need a 3D lattice");
    capsules_.emplace_back(mesh, p);
    cap_vel_.emplace_back(mesh.x.size(), V3{0, 0, 0});
    const auto& x = capsules_.back().positions();
    const auto& f = capsules_.back().faces();
    Real d = p_.capsule_retraction;
    if (d < 0.0) d = defaultCapsuleRetraction(std::cbrt(0.75 / PI * capsules_.back().volume()));
    std::vector<Real> di;
    std::vector<V3> y;
    if (d > 0.0) {
        // Where the capsule is thin (a red cell's dimple) the two sides would
        // meet: keep 20 % of the thickness between them.
        di = wallThickness(x, f);
        for (auto& t : di) t = std::min(d, 0.4 * t);
        const Real err = insetSurface(x, f, di, y);
        if (!(err < 1e-6))
            throw std::invalid_argument("addCapsule: the mesh is too coarse or too sharp for capsule_retraction " +
                                        std::to_string(d) + "; use a larger capsule or capsule_retraction = 0");
    }
    ib_d_.push_back(std::move(di));
    ib_y_.push_back(std::move(y));
    ib_x_.push_back(x);
    if (adh_) adh_->addMembrane(static_cast<int>(capsules_.size()) - 1, capsules_.back());
    return static_cast<int>(capsules_.size()) - 1;
}

template <class L>
void SphereSuspension<L>::setAdhesion(const AdhesionParams3D& a, const std::vector<int>& types) {
    adh_.reset();
    if (!a.enabled) return;
    if (!types.empty() && types.size() != capsules_.size())
        throw std::invalid_argument("setAdhesion: one type per capsule");
    adh_ = std::make_unique<Adhesion3D>(a);
    for (size_t i = 0; i < capsules_.size(); ++i)
        adh_->addMembrane(static_cast<int>(i), capsules_[i], types.empty() ? 0 : types[i]);
    const auto& g = fluid_.grid();
    std::array<bool, 6> w{};
    std::array<V3, 6> wv{};
    for (int k = 0; k < 6; ++k) {
        w[static_cast<size_t>(k)] = fluid_.params().faces[static_cast<size_t>(k)] == LBFace::WALL;
        wv[static_cast<size_t>(k)] = fluid_.params().wall_velocity[static_cast<size_t>(k)];
    }
    adh_->setWalls({g.n[0], g.n[1], g.n[2]}, w, wv);
}

template <class L>
void SphereSuspension<L>::spreadCapsuleForces() {
    if (capsules_.empty()) return;
    std::vector<std::vector<V3>> Fall;
    capsuleForces(Fall);
    if (semiImplicit()) implicitMembraneForces(Fall);
    for (size_t ci = 0; ci < capsules_.size(); ++ci)   // forces on the membrane to forces on its markers
        if (inset(ci)) offsetForces(ib_y_[ci], capsules_[ci].faces(), ib_d_[ci], Fall[ci]);
    if (dib_) {   // F w at each vertex's stencil, summed on the device
        dval_.clear();
        for (const auto& F : Fall)
            for (const auto& f : F) dval_.insert(dval_.end(), f.begin(), f.end());
        dscale_.assign(dval_.size() / 3, 1.0);
        fluid_.ibSpread(0, dval_, dscale_);
        return;
    }
    clearTmp();
    Stencil st;
    for (size_t ci = 0; ci < capsules_.size(); ++ci) {
        const auto& F = Fall[ci];
        const auto& x = markers(ci);
        for (size_t v = 0; v < x.size(); ++v) {
            stencil(x[v], st);
            for (int k = 0; k < st.count; ++k)
                for (int a = 0; a < 3; ++a)
                    tmp_[a][static_cast<size_t>(st.node[k])] += F[v][static_cast<size_t>(a)] * st.w[k];
        }
    }
    applyTmp();
}

template <class L>
bool SphereSuspension<L>::needViscosity() const {
    for (const auto& c : capsules_)
        if (c.params().viscosity_ratio != 1.0) return true;
    return false;
}

template <class L>
std::vector<Index> SphereSuspension<L>::insideNodes(int ci) const {
    // Cast a ray along +z through every lattice column (x, y) under the
    // capsule; a node is inside where an odd number of crossings lie below
    // it. Columns are shifted by a tiny irrational offset so that no ray
    // runs exactly through a vertex or an edge.
    const auto& g = fluid_.grid();
    const auto& x = capsules_[static_cast<size_t>(ci)].positions();
    const auto& f = capsules_[static_cast<size_t>(ci)].faces();
    const Real ex = 1.234567e-7, ey = 2.345678e-7;
    std::map<std::pair<long long, long long>, std::vector<Real>> cols;
    for (const auto& t : f) {
        const V3& a = x[static_cast<size_t>(t[0])];
        const V3& b = x[static_cast<size_t>(t[1])];
        const V3& c = x[static_cast<size_t>(t[2])];
        const Real xl = std::min({a[0], b[0], c[0]}), xh = std::max({a[0], b[0], c[0]});
        const Real yl = std::min({a[1], b[1], c[1]}), yh = std::max({a[1], b[1], c[1]});
        const Real det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if (std::abs(det) < 1e-300) continue;
        for (long long i = static_cast<long long>(std::ceil(xl - ex)); i + ex <= xh; ++i)
            for (long long j = static_cast<long long>(std::ceil(yl - ey)); j + ey <= yh; ++j) {
                const Real px = i + ex, py = j + ey;
                const Real l1 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / det;
                const Real l2 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / det;
                const Real l3 = 1.0 - l1 - l2;
                if (l1 < 0.0 || l2 < 0.0 || l3 < 0.0) continue;
                cols[{i, j}].push_back(l1 * a[2] + l2 * b[2] + l3 * c[2]);
            }
    }
    std::vector<Index> out;
    auto wrap = [](long long v, Index n) { const long long m = v % n; return static_cast<Index>(m < 0 ? m + n : m); };
    for (auto& [ij, zs] : cols) {
        std::sort(zs.begin(), zs.end());
        for (size_t k = 0; k + 1 < zs.size(); k += 2)
            for (long long z = static_cast<long long>(std::ceil(zs[k])); z <= zs[k + 1]; ++z) {
                Index p[3] = {static_cast<Index>(ij.first), static_cast<Index>(ij.second), static_cast<Index>(z)};
                bool ok = true;
                for (int a = 0; a < 3; ++a) {
                    if (periodic_[a]) p[a] = wrap(p[a], g.n[a]);
                    else if (p[a] < 0 || p[a] >= g.n[a]) ok = false;
                }
                if (ok) out.push_back(g.index({{p[0], p[1], p[2]}}));
            }
    }
    return out;
}

template <class L>
void SphereSuspension<L>::updateViscosityField() {
    std::vector<Real> m(static_cast<size_t>(fluid_.grid().size()), 1.0);
    for (int i = 0; i < numCapsules(); ++i) {
        const Real r = capsules_[static_cast<size_t>(i)].params().viscosity_ratio;
        if (r == 1.0) continue;
        for (Index n : insideNodes(i)) m[static_cast<size_t>(n)] = r;
    }
    fluid_.setViscosityField(std::move(m));
}

template <class L>
void SphereSuspension<L>::capsuleForces(std::vector<std::vector<V3>>& F) {
    const size_t nc = capsules_.size();
    F.resize(nc);
    for (size_t i = 0; i < nc; ++i) {
        capsules_[i].forces(F[i]);
        capsules_[i].addViscousForces(F[i]);   // membrane viscosity (stage 4; none when eta_m = 0)
    }
    if (adh_) {
        const auto& g = fluid_.grid();
        adh_->step(capsules_, F, {g.n[0], g.n[1], g.n[2]}, {periodic_[0], periodic_[1], periodic_[2]});
    }
    // buoyancy of heavy (or light) capsules, spread by area
    if (p_.gravity[0] != 0.0 || p_.gravity[1] != 0.0 || p_.gravity[2] != 0.0)
        for (size_t i = 0; i < nc; ++i) {
            const Real drho = capsules_[i].params().density - fluidDensityForBuoyancy();
            if (drho == 0.0) continue;
            const auto A = vertexAreas(capsules_[i].positions(), capsules_[i].faces());
            Real At = 0.0;
            for (Real a : A) At += a;
            const Real W = drho * capsules_[i].volume();
            for (size_t v = 0; v < A.size(); ++v)
                for (int a = 0; a < 3; ++a) F[i][v][static_cast<size_t>(a)] += W * p_.gravity[static_cast<size_t>(a)] * A[v] / At;
        }
    contact_force_.assign(nc, V3{0, 0, 0});
    capsuleLubrication(F);
    sphereCapsuleForces(F, false);   // squeeze films between spheres and capsules
    if (!contact_.enabled) return;
    // Cundall-Strack springs: drop contacts not touched last step, open a new step
    for (auto it = chist_.begin(); it != chist_.end();) {
        it->second.expire();
        if (it->second.s.empty()) it = chist_.erase(it); else ++it;
    }
    const auto& g = fluid_.grid();
    std::vector<V3> cen(nc);
    for (size_t i = 0; i < nc; ++i) cen[i] = capsules_[i].centroid();
    for (size_t i = 0; i < nc && contact_.pairs; ++i)
        for (size_t j = i + 1; j < nc; ++j) {
            V3 shift{0, 0, 0};   // nearest periodic image of j
            for (int a = 0; a < 3; ++a)
                if (periodic_[a] && g.n[a] > 1) {
                    const Real Lx = static_cast<Real>(g.n[a]);
                    shift[static_cast<size_t>(a)] = Lx * std::round((cen[i][static_cast<size_t>(a)] - cen[j][static_cast<size_t>(a)]) / Lx);
                }
            ContactHistory3D* hij = nullptr;
            ContactHistory3D* hji = nullptr;
            if (contact_.friction_model == 1) {
                hij = &chist_[{static_cast<int>(i), static_cast<int>(j)}];
                hji = &chist_[{static_cast<int>(j), static_cast<int>(i)}];
            }
            const V3 f = membraneContact(capsules_[i], capsules_[j], shift, contact_, F[i], F[j], &cap_vel_[i],
                                         &cap_vel_[j], hij, hji);
            for (int a = 0; a < 3; ++a) {
                contact_force_[i][static_cast<size_t>(a)] += f[static_cast<size_t>(a)];
                contact_force_[j][static_cast<size_t>(a)] -= f[static_cast<size_t>(a)];
            }
        }
    if (contact_.walls) {
        for (size_t i = 0; i < nc; ++i) {
            ContactHistory3D* hw = contact_.friction_model == 1 ? &chist_[{static_cast<int>(i), -1}] : nullptr;
            const V3 f = wallContact(capsules_[i], walls(), contact_, F[i], &cap_vel_[i], hw);
            for (int a = 0; a < 3; ++a) contact_force_[i][static_cast<size_t>(a)] += f[static_cast<size_t>(a)];
        }
    }
    sphereCapsuleForces(F, true);   // contact between spheres and capsules
}

template <class L>
V3 SphereSuspension<L>::nearestImage(const V3& from, const V3& x) const {
    V3 y = x;
    const auto& g = fluid_.grid();
    for (int k = 0; k < 3; ++k)
        if (periodic_[k] && g.n[k] > 1) {
            const Real Lx = static_cast<Real>(g.n[k]);
            y[static_cast<size_t>(k)] -= Lx * std::round((x[static_cast<size_t>(k)] - from[static_cast<size_t>(k)]) / Lx);
        }
    return y;
}

template <class L>
void SphereSuspension<L>::sphereCapsuleForces(std::vector<std::vector<V3>>& F, bool contact) {
    // contact (and Cundall-Strack history) or lubrication between each sphere
    // and each capsule; the sphere takes the reaction and its torque
    if (!contact)
        for (auto& sp : spheres_) { sp.capsule_force = {0, 0, 0}; sp.capsule_torque = {0, 0, 0}; }
    if (spheres_.empty() || capsules_.empty()) return;
    if (!contact && !lub_.enabled) return;
    if (contact && !(contact_.enabled && contact_.pairs)) return;
    const Real mu = fluid_.params().rho0 * (fluid_.params().tau - 0.5) / 3.0;
    for (size_t i = 0; i < capsules_.size(); ++i) {
        const V3 cen = capsules_[i].centroid();
        const Real ac = std::sqrt(capsules_[i].area() / (4.0 * PI));
        for (size_t s = 0; s < spheres_.size(); ++s) {
            auto& sp = spheres_[s];
            const V3 c = nearestImage(cen, V3{sp.center[0], sp.center[1], sp.center[2]});
            const V3 U{sp.velocity[0], sp.velocity[1], sp.velocity[2]}, w{sp.omega[0], sp.omega[1], sp.omega[2]};
            V3 tq, f;
            Ellipsoid eg;
            Real aR = 0.0;   // ellipsoid: curvature radius facing the capsule
            if (isEllipsoid(sp)) {
                eg = rigidGeometry(sp);
                eg.c = c;
                const V3 dc{cen[0] - c[0], cen[1] - c[1], cen[2] - c[2]};
                const Real dl = std::sqrt(dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]);
                V3 arm;
                surfaceToward(sp, dl > 1e-12 ? V3{dc[0] / dl, dc[1] / dl, dc[2] / dl} : V3{0, 0, 1}, arm, aR);
            }
            if (contact) {
                ContactHistory3D* h = contact_.friction_model == 1
                                          ? &chist_[{static_cast<int>(i), -2 - static_cast<int>(s)}] : nullptr;
                f = isEllipsoid(sp) ? ellipsoidMembraneContact(capsules_[i], eg, U, w, contact_, F[i], &cap_vel_[i], h, tq)
                                    : sphereMembraneContact(capsules_[i], c, sp.radius, U, w, contact_, F[i], &cap_vel_[i], h, tq);
                for (int a = 0; a < 3; ++a) contact_force_[i][static_cast<size_t>(a)] += f[static_cast<size_t>(a)];
            } else if (isEllipsoid(sp)) {
                f = ellipsoidMembraneLubrication(capsules_[i], eg, U, w, aR * ac / (aR + ac), mu, lub_, F[i],
                                                 cap_vel_[i], tq);
            } else {
                f = sphereMembraneLubrication(capsules_[i], c, sp.radius, U, w, sp.radius * ac / (sp.radius + ac), mu,
                                              lub_, F[i], cap_vel_[i], tq);
            }
            for (int a = 0; a < 3; ++a) {
                sp.capsule_force[static_cast<size_t>(a)] -= f[static_cast<size_t>(a)];
                sp.capsule_torque[static_cast<size_t>(a)] += tq[static_cast<size_t>(a)];
            }
        }
    }
}

template <class L>
void SphereSuspension<L>::capsuleLubrication(std::vector<std::vector<V3>>& F) {
    if (!lub_.enabled) return;
    const size_t nc = capsules_.size();
    const auto& g = fluid_.grid();
    const Real mu = fluid_.params().rho0 * (fluid_.params().tau - 0.5) / 3.0;
    std::vector<Real> a(nc);
    std::vector<V3> cen(nc);
    for (size_t i = 0; i < nc; ++i) {
        a[i] = std::sqrt(capsules_[i].area() / (4.0 * PI));
        cen[i] = capsules_[i].centroid();
    }
    for (size_t i = 0; i < nc; ++i)
        for (size_t j = i + 1; j < nc; ++j) {
            V3 shift{0, 0, 0};
            for (int k = 0; k < 3; ++k)
                if (periodic_[k] && g.n[k] > 1) {
                    const Real Lx = static_cast<Real>(g.n[k]);
                    shift[static_cast<size_t>(k)] = Lx * std::round((cen[i][static_cast<size_t>(k)] - cen[j][static_cast<size_t>(k)]) / Lx);
                }
            membraneLubrication(capsules_[i], capsules_[j], shift, a[i] * a[j] / (a[i] + a[j]), mu, lub_, F[i], F[j],
                                cap_vel_[i], cap_vel_[j]);
        }
    if (lub_.walls)
        for (size_t i = 0; i < nc; ++i) wallLubrication(capsules_[i], walls(), a[i], mu, lub_, F[i], cap_vel_[i]);
}

template <class L>
WallDistance& SphereSuspension<L>::walls() {
    if (!walls_) {
        const auto& g = fluid_.grid();
        std::array<bool, 6> w{};
        const auto& faces = fluid_.params().faces;
        for (int k = 0; k < 6; ++k) w[static_cast<size_t>(k)] = faces[static_cast<size_t>(k)] == LBFace::WALL;
        std::array<V3, 6> wv{};
        for (int k = 0; k < 6; ++k) wv[static_cast<size_t>(k)] = fluid_.params().wall_velocity[static_cast<size_t>(k)];
        walls_ = std::make_unique<WallDistance>(
            std::array<Index, 3>{g.n[0], g.n[1], g.n[2]}, w,
            [this](Index x, Index y, Index z) { return fluid_.isSolid(x, y, z); }, wv,
            std::array<bool, 3>{periodic_[0], periodic_[1], periodic_[2]});
    }
    return *walls_;
}

template <class L>
void SphereSuspension<L>::sphereLubrication() {
    // Implicit squeeze-film friction on the normal relative velocity, after the
    // explicit update: v_rel' = v_rel / (1 + xi (1/m1 + 1/m2)); the impulse it
    // takes is the lubrication force. A fixed sphere has infinite mass.
    for (auto& sp : spheres_) sp.lubrication_force = {0.0, 0.0, 0.0};
    if (!lub_.enabled) return;
    const Real mu = fluid_.params().rho0 * (fluid_.params().tau - 0.5) / 3.0;
    const auto& g = fluid_.grid();
    auto invMass = [](const RigidSphere& s) {
        return s.fixed ? 0.0 : 1.0 / (s.density * rigidVolume(s));
    };
    auto apply = [&](RigidSphere& s1, RigidSphere* s2, const V3& n, Real xi, const V3& v2) {
        // n points from body 2 to body 1
        const Real i1 = invMass(s1), i2 = s2 ? invMass(*s2) : 0.0;
        const Real vrel = (s1.velocity[0] - v2[0]) * n[0] + (s1.velocity[1] - v2[1]) * n[1] + (s1.velocity[2] - v2[2]) * n[2];
        Real J;   // impulse along n on body 1
        if (i1 + i2 > 0.0) {
            const Real vnew = vrel / (1.0 + xi * (i1 + i2));
            J = -(vrel - vnew) / (i1 + i2);
        } else {
            J = -xi * vrel;   // both fixed: the force they would feel
        }
        for (int a = 0; a < 3; ++a) {
            s1.velocity[static_cast<size_t>(a)] += J * i1 * n[static_cast<size_t>(a)];
            s1.lubrication_force[static_cast<size_t>(a)] += J * n[static_cast<size_t>(a)];
            if (s2) {
                s2->velocity[static_cast<size_t>(a)] -= J * i2 * n[static_cast<size_t>(a)];
                s2->lubrication_force[static_cast<size_t>(a)] -= J * n[static_cast<size_t>(a)];
            }
        }
    };
    for (size_t i = 0; i < spheres_.size(); ++i)
        for (size_t j = i + 1; j < spheres_.size(); ++j) {
            V3 d;
            for (int a = 0; a < 3; ++a) {
                d[static_cast<size_t>(a)] = spheres_[i].center[static_cast<size_t>(a)] - spheres_[j].center[static_cast<size_t>(a)];
                if (periodic_[a] && g.n[a] > 1) {
                    const Real Lx = static_cast<Real>(g.n[a]);
                    d[static_cast<size_t>(a)] -= Lx * std::round(d[static_cast<size_t>(a)] / Lx);
                }
            }
            const Real r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (!(r - spheres_[i].radius - spheres_[j].radius < lub_.h_c)) continue;
            const V3 n{d[0] / r, d[1] / r, d[2] / r};
            V3 arm1, arm2;
            Real a1, a2;   // curvature radii at the facing points
            const Real h1 = surfaceToward(spheres_[i], V3{-n[0], -n[1], -n[2]}, arm1, a1);
            const Real h2 = surfaceToward(spheres_[j], n, arm2, a2);
            const Real xi = lubricationCoefficient(a1 * a2 / (a1 + a2), r - h1 - h2, mu, lub_);
            if (xi > 0.0) apply(spheres_[i], &spheres_[j], {d[0] / r, d[1] / r, d[2] / r}, xi, spheres_[j].velocity);
        }
    if (lub_.walls)
        for (auto& sp : spheres_) {
            V3 n, vw, arm;
            Real Rc;
            const Real gap = wallGap(sp, n, vw, arm, Rc);
            const Real xi = lubricationCoefficient(Rc, gap, mu, lub_);
            if (xi > 0.0) apply(sp, nullptr, n, xi, vw);
        }
}

template <class L>
void SphereSuspension<L>::implicitMembraneForces(std::vector<std::vector<V3>>& F) {
    // Backward-Euler-like coupling: the elastic force is taken at the position
    // the vertex reaches with the velocity that the force itself produces,
    // u + S F / (2 rho) (S: spreading and interpolation). Relaxed fixed-point
    // passes; every other force (viscous, contact, ...) stays at its value at x.
    const size_t nc = capsules_.size();
    std::vector<std::vector<V3>> Fx(nc), Fk = F;
    for (size_t i = 0; i < nc; ++i) capsules_[i].forces(Fx[i]);
    const auto& rho = rhoF();
    const Real theta = p_.membrane_relaxation;
    Stencil st;
    clearTmp();
    for (int it = 0; it < p_.membrane_iterations; ++it) {
        tmp_zero_ = false;
        for (size_t ci = 0; ci < nc; ++ci) {
            const auto& x = markers(ci);
            std::vector<V3> Fy = Fk[ci];
            if (inset(ci)) offsetForces(x, capsules_[ci].faces(), ib_d_[ci], Fy);
            for (size_t v = 0; v < x.size(); ++v) {
                stencil(x[v], st);
                for (int k = 0; k < st.count; ++k)
                    for (int a = 0; a < 3; ++a) tmp_[a][static_cast<size_t>(st.node[k])] += Fy[v][static_cast<size_t>(a)] * st.w[k];
            }
        }
        // positions the vertices would reach (all capsules see the same trial field)
        std::vector<std::vector<V3>> trial(nc);
        for (size_t ci = 0; ci < nc; ++ci) {
            const auto& x = markers(ci);
            trial[ci] = x;
            const Index nv = static_cast<Index>(x.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (Index v = 0; v < nv; ++v) {
                Stencil s;
                stencil(x[static_cast<size_t>(v)], s);
                for (int k = 0; k < s.count; ++k) {
                    const size_t n = static_cast<size_t>(s.node[k]);
                    if (!(rho[n] > 0.0)) continue;   // solid: no velocity there
                    for (int a = 0; a < 3; ++a)
                        trial[ci][static_cast<size_t>(v)][static_cast<size_t>(a)] += s.w[k] * (velF(a)[n] + tmp_[a][n] / (2.0 * rho[n]));
                }
            }
            if (inset(ci)) {   // the membrane those markers carry
                std::vector<V3> X;
                offsetSurface(trial[ci], capsules_[ci].faces(), ib_d_[ci], X);
                trial[ci].swap(X);
            }
        }
        // leave tmp_ zero again, node by node (a device fluid only lists these)
        for (size_t ci = 0; ci < nc; ++ci)
            for (const auto& x : markers(ci)) {
                stencil(x, st);
                for (int k = 0; k < st.count; ++k)
                    for (int a = 0; a < 3; ++a) tmp_[a][static_cast<size_t>(st.node[k])] = 0.0;
            }
        tmp_zero_ = true;
        for (size_t ci = 0; ci < nc; ++ci) {
            std::vector<V3> Ft;
            capsules_[ci].positions().swap(trial[ci]);
            capsules_[ci].forces(Ft);
            capsules_[ci].positions().swap(trial[ci]);
            for (size_t v = 0; v < Ft.size(); ++v)
                for (int a = 0; a < 3; ++a) {
                    const size_t b = static_cast<size_t>(a);
                    Fk[ci][v][b] += theta * (F[ci][v][b] + Ft[v][b] - Fx[ci][v][b] - Fk[ci][v][b]);
                }
        }
    }
    F.swap(Fk);
}

namespace {
/// A vertex that moves more than one spacing per step (or to NaN) is past
/// anything the lattice can resolve; going on would exhaust memory.
void checkVertexSpeed(const std::vector<V3>& u) {
    for (const auto& v : u)
        for (int a = 0; a < 3; ++a)
            if (!(std::abs(v[static_cast<size_t>(a)]) <= 1.0))
                throw std::runtime_error(
                    "capsule run diverged: a membrane vertex would move more than one lattice spacing in a step. "
                    "For stiff membranes (large Gs or Skalak C) set membrane_iterations = 4 "
                    "(Python: sim.ibm(membrane_iterations=4)) or use a smaller time step.");
}
}  // namespace

template <class L>
void SphereSuspension<L>::moveCapsules() {
    if (dib_) {   // the corrected velocity at the vertices, interpolated on the device
        size_t V = 0;
        for (const auto& c : capsules_) V += c.positions().size();
        dout_.resize(3 * V);
        if (V) fluid_.ibInterpolate(0, false, dout_);
        size_t i = 0;
        for (size_t ci = 0; ci < capsules_.size(); ++ci) {
            std::vector<V3> u(capsules_[ci].positions().size());
            for (size_t v = 0; v < u.size(); ++v, ++i)
                u[v] = {dout_[3 * i], dout_[3 * i + 1], dout_[3 * i + 2]};
            advanceCapsule(ci, std::move(u));
        }
        return;
    }
    for (size_t ci = 0; ci < capsules_.size(); ++ci) {
        const auto& x = markers(ci);
        const Index nv = static_cast<Index>(x.size());
        std::vector<V3> u(x.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (Index v = 0; v < nv; ++v) u[static_cast<size_t>(v)] = interpolateVelocity(x[static_cast<size_t>(v)]);
        advanceCapsule(ci, std::move(u));
    }
}

template <class L>
void SphereSuspension<L>::advanceCapsule(size_t i, std::vector<V3>&& u) {
    checkVertexSpeed(u);
    auto& x = capsules_[i].positions();
    auto& y = inset(i) ? ib_y_[i] : x;
    for (size_t v = 0; v < y.size(); ++v)
        for (size_t a = 0; a < 3; ++a) y[v][a] += u[v][a];
    if (inset(i)) {
        offsetSurface(y, capsules_[i].faces(), ib_d_[i], x);
        for (size_t v = 0; v < x.size(); ++v)   // the membrane's own velocity
            for (size_t a = 0; a < 3; ++a) u[v][a] = x[v][a] - ib_x_[i][v][a];
        ib_x_[i] = x;
    }
    cap_vel_[i] = std::move(u);
}

template <class L>
void SphereSuspension<L>::syncMarkers() {
    for (size_t i = 0; i < capsules_.size(); ++i) {
        if (!inset(i) || capsules_[i].positions() == ib_x_[i]) continue;
        const auto& x = capsules_[i].positions();
        // start from the old markers moved with their vertices
        for (size_t v = 0; v < x.size(); ++v)
            for (size_t a = 0; a < 3; ++a) ib_y_[i][v][a] += x[v][a] - ib_x_[i][v][a];
        if (!(insetSurface(x, capsules_[i].faces(), ib_d_[i], ib_y_[i]) < 1e-6))
            throw std::runtime_error("capsule " + std::to_string(i) +
                                     ": no marker surface for the positions set; use capsule_retraction = 0");
        ib_x_[i] = x;
    }
}

namespace {
void saveHistory(CheckpointWriter& w, const ContactHistory3D& h) {
    w.pod(h.stamp);
    w.pod(static_cast<std::uint64_t>(h.s.size()));
    for (const auto& [k, v] : h.s) { w.pod(k); w.pod(v); }
}
void loadHistory(CheckpointReader& r, ContactHistory3D& h) {
    r.pod(h.stamp);
    const auto n = r.pod<std::uint64_t>();
    h.s.clear();
    for (std::uint64_t i = 0; i < n; ++i) {
        const int k = r.pod<int>();
        h.s[k] = r.pod<ContactSpring>();
    }
}
}  // namespace

template <class L>
void SphereSuspension<L>::save(CheckpointWriter& w) const {
    fluid_.save(w);
    w.tag("suspension");
    w.pod(steps_);
    w.vec(spheres_);
    w.pod(static_cast<std::uint64_t>(capsules_.size()));
    for (const auto& c : capsules_) c.save(w);
    for (size_t i = 0; i < capsules_.size(); ++i)
        if (!ib_d_[i].empty()) { w.tag("markers"); w.vec(ib_y_[i]); w.vec(ib_x_[i]); }
    w.vec2(cap_vel_);
    w.vec(contact_force_);
    w.pod(static_cast<std::uint64_t>(shist_.size()));
    for (const auto& h : shist_) saveHistory(w, h);
    w.pod(static_cast<std::uint64_t>(chist_.size()));
    for (const auto& [k, h] : chist_) { w.pod(k.first); w.pod(k.second); saveHistory(w, h); }
    w.pod(static_cast<std::uint8_t>(adh_ != nullptr));
    if (adh_) adh_->save(w);
}

template <class L>
void SphereSuspension<L>::load(CheckpointReader& r) {
    fluid_.load(r);
    r.tag("suspension");
    r.pod(steps_);
    std::vector<RigidSphere> sp;
    r.vec(sp, static_cast<std::int64_t>(spheres_.size()), "rigid spheres");
    for (size_t i = 0; i < sp.size(); ++i)
        if (sp[i].radius != spheres_[i].radius || sp[i].semi_axes != spheres_[i].semi_axes)
            throw std::runtime_error("checkpoint: sphere " + std::to_string(i) + " has another size or shape in this setup");
    spheres_ = sp;
    r.expectSize(static_cast<std::int64_t>(r.pod<std::uint64_t>()), static_cast<std::int64_t>(capsules_.size()), "capsules");
    for (auto& c : capsules_) c.load(r);
    for (size_t i = 0; i < capsules_.size(); ++i)
        if (!ib_d_[i].empty()) {
            const auto n = static_cast<std::int64_t>(ib_x_[i].size());
            r.tag("markers");
            r.vec(ib_y_[i], n, "capsule markers");
            r.vec(ib_x_[i], n, "capsule vertices");
        }
    r.vec2(cap_vel_);
    r.vec(contact_force_);
    shist_.resize(r.pod<std::uint64_t>());
    for (auto& h : shist_) loadHistory(r, h);
    chist_.clear();
    const auto nc = r.pod<std::uint64_t>();
    for (std::uint64_t i = 0; i < nc; ++i) {
        const int a = r.pod<int>(), b = r.pod<int>();
        loadHistory(r, chist_[{a, b}]);
    }
    const bool had = r.pod<std::uint8_t>() != 0;
    if (had != (adh_ != nullptr))
        throw std::runtime_error(std::string("checkpoint: adhesion was ") + (had ? "on" : "off") +
                                 " in the saved run and is " + (adh_ ? "on" : "off") + " in this setup");
    if (adh_) adh_->load(r);
}

template class SphereSuspension<D2Q9Lattice>;
template class SphereSuspension<D3Q19Lattice>;
template class SphereSuspension<D3Q27Lattice>;

}  // namespace softflow::nd
