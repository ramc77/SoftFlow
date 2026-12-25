#include "quasi2d_columns.h"
#include "lattice_field.h"
#include "../membrane/capsule_system.h"
#include "../membrane/capsule.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace softflow {

Real Quasi2DColumns::brethertonFilm(Real gap, Real mu, Real speed, Real gamma) {
    if (!(gamma > 0.0)) throw std::invalid_argument("quasi-2D Bretherton film: surface_tension must be > 0");
    const Real Ca = mu * std::abs(speed) / gamma;
    return 0.643 * 0.5 * gap * std::pow(3.0 * Ca, 2.0 / 3.0);
}

Quasi2DColumns::Column Quasi2DColumns::columnFor(const Quasi2DParticleParams& q, Real H, Real nu,
                                                 Real rho0, Real speed) {
    Column c;
    if (q.film_model == 0 && !(q.thickness > 0.0)) return c;   // legacy capsule
    if (!(H > 0.0)) throw std::invalid_argument("quasi-2D: gap must be > 0");
    const Real hmin = std::max(q.film_min, Real(1e-6));
    Real b, h1, h2;
    if (q.film_model == 1) {
        if (hmin > 0.25 * H)
            throw std::invalid_argument("quasi-2D particle: film_min " + std::to_string(hmin) +
                                        " is more than a quarter of the gap " + std::to_string(H));
        const Real h = std::clamp(brethertonFilm(H, nu * rho0, speed, q.surface_tension), hmin, 0.25 * H);
        h1 = h2 = h;
        b = H - 2.0 * h;
    } else if (q.film_model == 0) {
        b = q.thickness;
        if (b > H) throw std::invalid_argument("quasi-2D particle: thickness " + std::to_string(b) +
                                               " exceeds the gap " + std::to_string(H));
        const Real free = H - b;
        if (q.film_bottom >= 0.0 && q.film_top >= 0.0) {
            h1 = q.film_bottom; h2 = q.film_top;
            if (std::abs(h1 + h2 + b - H) > 1e-6 * H)
                throw std::invalid_argument("quasi-2D particle: film_bottom + thickness + film_top must equal the gap");
        } else if (q.film_bottom >= 0.0) { h1 = q.film_bottom; h2 = free - h1; }
        else if (q.film_top >= 0.0)      { h2 = q.film_top;    h1 = free - h2; }
        else                             { h1 = h2 = 0.5 * free; }
        if (h1 < 0.0 || h2 < 0.0) throw std::invalid_argument("quasi-2D particle: negative film thickness");
        if (2.0 * hmin >= H)
            throw std::invalid_argument("quasi-2D particle: two films of film_min " + std::to_string(hmin) +
                                        " do not fit in the gap " + std::to_string(H));
        // Films thinner than film_min are raised to film_min; the particle
        // gets thinner by the same amount, so that h1 + b + h2 = H still holds.
        h1 = std::max(h1, hmin);
        h2 = std::max(h2, hmin);
        b = H - h1 - h2;
    } else {
        throw std::invalid_argument("quasi-2D particle: film_model must be 0 (fixed) or 1 (Bretherton)");
    }
    c.active = true;
    c.b = b; c.h1 = h1; c.h2 = h2;
    const Real z = h1 * h2 / (h1 + h2);
    const Real leak = (h1 * h1 * h1 + h2 * h2 * h2) / 12.0;   // mu K
    c.d_eff = 0.5 * (H + b);
    c.depth = c.d_eff + leak / (z * c.d_eff);
    c.velocity_scale = H / c.depth;
    c.slip_coeff = leak / (nu * rho0 * c.d_eff);
    c.kappa_in = nu * H / (z * c.d_eff * c.depth);
    c.buoyancy_scale = b / c.depth;
    return c;
}

Quasi2DColumns::Quasi2DColumns(const Quasi2DParams& p, int nx, int ny, Real nu_out, Real rho0, bool periodic_x)
    : p_(p), nx_(nx), ny_(ny), nu_(nu_out), rho0_(rho0), periodic_x_(periodic_x),
      phi_(static_cast<size_t>(nx) * ny, 0.0), kfp_(static_cast<size_t>(nx) * ny, 0.0) {}

static Real meanSpeed(const Capsule& cap) {
    Vec2d v{0.0, 0.0};
    for (int k = 0; k < cap.numNodes(); ++k) v += cap.nodeVelocity(k);
    v *= 1.0 / std::max(1, cap.numNodes());
    return v.norm();
}

int Quasi2DColumns::configureNew(CapsuleSystem& caps) {
    int n = 0;
    for (int i = 0; i < caps.numCapsules(); ++i) {
        Capsule& cap = caps[i];
        if (cap.q2dConfigured()) continue;
        const auto& q = cap.q2dParams();
        const Column c = columnFor(q, p_.gap, nu_, rho0_, 0.0);
        cap.setQ2DColumn(c.active, c.b, c.h1, c.h2, c.d_eff, c.depth, c.velocity_scale, c.slip_coeff,
                         c.kappa_in, c.active ? c.buoyancy_scale : 1.0);
        if (c.active) {
            // 3D shell moduli -> ring moduli (with the rest radius and the
            // rest column of this particle).
            const Real R = cap.effectiveRadius();
            cap.scaleMembraneModuli(stretchFactor(c.b, R, c.depth, q.faces), bendFactor(c.b, c.depth));
            any_active_ = true;
        } else if (n_legacy_++ == 0) {
            std::cerr << "*** Quasi-2D: particle type " << cap.getType()
                      << " has no 3D thickness; it is treated as a depth-averaged capsule with 2D "
                         "(per unit depth) inputs. Give particle_type(..., thickness=b) for the 3D "
                         "column model (docs/quasi2d.md)." << std::endl;
        }
        cap.setQ2DConfigured(true);
        ++n;
    }
    return n;
}

void Quasi2DColumns::updateFilms(CapsuleSystem& caps) {
    for (int i = 0; i < caps.numCapsules(); ++i) {
        Capsule& cap = caps[i];
        if (!cap.q2dActive() || cap.q2dParams().film_model != 1) continue;
        const Column c = columnFor(cap.q2dParams(), p_.gap, nu_, rho0_, meanSpeed(cap));
        cap.setQ2DColumn(true, c.b, c.h1, c.h2, c.d_eff, c.depth, c.velocity_scale, c.slip_coeff,
                         c.kappa_in, c.buoyancy_scale);
    }
}

void Quasi2DColumns::rasteriseOne(const Capsule& cap, Real kappa_in, const LatticeField& field,
                                  std::vector<Cell>& cells) {
    cells.clear();
    const std::vector<Vec2d> P = cap.unwrappedPositions();
    const int N = static_cast<int>(P.size());
    if (N < 3) return;
    Real xmin = P[0].x, xmax = P[0].x, ymin = P[0].y, ymax = P[0].y;
    for (const auto& q : P) {
        xmin = std::min(xmin, q.x); xmax = std::max(xmax, q.x);
        ymin = std::min(ymin, q.y); ymax = std::max(ymax, q.y);
    }
    const int S = std::max(1, p_.footprint_subrows);
    const int i0 = static_cast<int>(std::floor(xmin + 0.5)), i1 = static_cast<int>(std::floor(xmax + 0.5));
    const int j0 = std::max(0, static_cast<int>(std::floor(ymin + 0.5)));
    const int j1 = std::min(ny_ - 1, static_cast<int>(std::floor(ymax + 0.5)));
    if (j1 < j0) return;
    const int bw = i1 - i0 + 1;
    std::vector<Real> cov(static_cast<size_t>(bw) * (j1 - j0 + 1), 0.0);
    std::vector<Real> xs;
    xs.reserve(16);
    for (int j = j0; j <= j1; ++j) {
        for (int k = 0; k < S; ++k) {
            const Real ys = static_cast<Real>(j) - 0.5 + (static_cast<Real>(k) + 0.5) / S;
            xs.clear();
            for (int e = 0; e < N; ++e) {
                const Vec2d& a = P[e];
                const Vec2d& b = P[(e + 1) % N];
                if ((a.y <= ys && ys < b.y) || (b.y <= ys && ys < a.y))
                    xs.push_back(a.x + (ys - a.y) * (b.x - a.x) / (b.y - a.y));
            }
            std::sort(xs.begin(), xs.end());
            for (size_t m = 0; m + 1 < xs.size(); m += 2) {
                const Real xa = xs[m], xb = xs[m + 1];
                const int ia = std::max(i0, static_cast<int>(std::floor(xa + 0.5)));
                const int ib = std::min(i1, static_cast<int>(std::floor(xb + 0.5)));
                for (int i = ia; i <= ib; ++i) {
                    const Real lo = std::max(xa, static_cast<Real>(i) - 0.5);
                    const Real hi = std::min(xb, static_cast<Real>(i) + 0.5);
                    if (hi > lo) cov[static_cast<size_t>(j - j0) * bw + (i - i0)] += (hi - lo) / S;
                }
            }
        }
    }
    const CellType* fl = field.cellTypeData();
    for (int j = j0; j <= j1; ++j)
        for (int i = i0; i <= i1; ++i) {
            const Real w = cov[static_cast<size_t>(j - j0) * bw + (i - i0)];
            if (w <= 0.0) continue;
            int ix = i;
            if (periodic_x_) ix = ((ix % nx_) + nx_) % nx_;
            else if (ix < 0 || ix >= nx_) continue;
            const size_t n = static_cast<size_t>(j) * nx_ + ix;
            if (fl[n] == CellType::SOLID || fl[n] == CellType::EMPTY) continue;
            phi_[n] += w;
            kfp_[n] += w * kappa_in;
            cells.push_back(Cell{static_cast<int>(n), w, static_cast<Real>(i), static_cast<Real>(j)});
        }
}

void Quasi2DColumns::rasterise(const CapsuleSystem& caps, const LatticeField& field) {
    std::fill(phi_.begin(), phi_.end(), 0.0);
    std::fill(kfp_.begin(), kfp_.end(), 0.0);
    cells_.resize(caps.numCapsules());
    cell_ids_.assign(caps.numCapsules(), -1);
    for (int i = 0; i < caps.numCapsules(); ++i) {
        const Capsule& cap = caps[i];
        cells_[i].clear();
        if (!cap.q2dActive()) continue;
        rasteriseOne(cap, cap.q2dFrictionRate(), field, cells_[i]);
        cell_ids_[i] = cap.getId();
    }
    // Overlapping footprints (contacts): keep the coverage <= 1 and the
    // friction at the coverage-weighted mean of the overlapping columns.
    for (size_t n = 0; n < phi_.size(); ++n)
        if (phi_[n] > 1.0) { kfp_[n] /= phi_[n]; phi_[n] = 1.0; }
}

void Quasi2DColumns::setNodeVelocities(CapsuleSystem& caps, const LatticeField& field) const {
    const Real* ux = field.uxData();
    const Real* uy = field.uyData();
    for (int i = 0; i < caps.numCapsules(); ++i) {
        Capsule& cap = caps[i];
        if (!cap.q2dActive()) continue;
        const Real s = cap.q2dVelocityScale();
        const int Nn = cap.numNodes();
        const std::vector<Vec2d> P = cap.unwrappedPositions();
        Vec2d ctr{0.0, 0.0};
        for (const auto& q : P) ctr += q;
        ctr *= 1.0 / Nn;
        auto& v = cap.velocities();
        // Rigid projection of the IBM node velocities (equal node weights).
        Vec2d vn{0.0, 0.0};
        for (const auto& vk : v) vn += vk;
        vn *= 1.0 / Nn;
        Real on = 0.0, od = 0.0;
        for (int k = 0; k < Nn; ++k) {
            const Vec2d r = P[k] - ctr;
            on += r.cross(v[k] - vn);
            od += r.norm2();
        }
        const Real omn = (od > 1e-12) ? on / od : 0.0;
        // Rigid motion of the footprint interior (cells fully covered by
        // this footprint; all its cells, weighted, if there are too few).
        Vec2d Uin = vn;
        Real omin = omn;
        if (i < static_cast<int>(cells_.size()) && cell_ids_[i] == cap.getId() && !cells_[i].empty()) {
            const auto& C = cells_[i];
            int nfull = 0;
            for (const auto& c : C) if (c.w > 0.999) ++nfull;
            const Real wmin = (nfull >= 3) ? 0.999 : 0.0;
            Real ws = 0.0;
            Vec2d us{0.0, 0.0}, xsum{0.0, 0.0};
            for (const auto& c : C) {
                if (c.w < wmin) continue;
                ws += c.w;
                us += Vec2d{ux[c.n], uy[c.n]} * c.w;
                xsum += Vec2d{c.x, c.y} * c.w;
            }
            if (ws > 0.0) {
                Uin = us * (1.0 / ws);
                const Vec2d xc = xsum * (1.0 / ws);
                Real num = 0.0, den = 0.0;
                for (const auto& c : C) {
                    if (c.w < wmin) continue;
                    const Vec2d r{c.x - xc.x, c.y - xc.y};
                    num += c.w * r.cross(Vec2d{ux[c.n], uy[c.n]} - Uin);
                    den += c.w * r.norm2();
                }
                omin = (den > 1e-12) ? num / den : omn;
                // rigid velocity of the interior evaluated about the node centroid
                Uin += Vec2d{-omin * (ctr.y - xc.y), omin * (ctr.x - xc.x)};
            }
        }
        // Leakage slip under the net external force (membrane forces sum to zero).
        Vec2d Fnet{0.0, 0.0};
        for (int k = 0; k < Nn; ++k) Fnet += cap.nodeForce(k);
        const Real A = std::abs(cap.area());
        const Vec2d slip = (A > 0.0) ? Fnet * (cap.q2dSlipCoeff() / A) : Vec2d{0.0, 0.0};
        for (int k = 0; k < Nn; ++k) {
            const Vec2d r = P[k] - ctr;
            const Vec2d rig_n{vn.x - omn * r.y, vn.y + omn * r.x};
            const Vec2d rig_i{Uin.x - omin * r.y, Uin.y + omin * r.x};
            v[k] = (rig_i + (v[k] - rig_n)) * s + slip;
        }
    }
}

void Quasi2DColumns::applyPlateFriction(CapsuleSystem& caps) const {
    const Real gn = p_.gravity_normal;
    if (gn == 0.0) return;
    const Real vreg = std::max(p_.plate_friction_velocity, Real(1e-12));
    for (int i = 0; i < caps.numCapsules(); ++i) {
        Capsule& cap = caps[i];
        const Real mu_p = cap.q2dParams().plate_friction;
        if (!cap.q2dActive() || mu_p <= 0.0) continue;
        const Real drho = cap.getDensity() - rho0_;
        // 3D normal load |drho g_n| A b, divided by the depth D (lattice units).
        const Real load = std::abs(drho * gn) * std::abs(cap.area()) * cap.q2dThickness() / cap.q2dDepth();
        Vec2d v{0.0, 0.0};
        for (int k = 0; k < cap.numNodes(); ++k) v += cap.nodeVelocity(k);
        v *= 1.0 / cap.numNodes();
        const Real sp = v.norm();
        // Regularised Coulomb law F = -mu_p N v / sqrt(|v|^2 + v_reg^2); the
        // drag coefficient of the regularised branch is capped at 0.5 rho A
        // (explicit-stability limit of a per-step drag on the column).
        Real c = mu_p * load / std::sqrt(sp * sp + vreg * vreg);
        c = std::min(c, 0.5 * rho0_ * std::abs(cap.area()));
        const Vec2d F = v * (-c);
        const Vec2d Fk = F * (1.0 / cap.numNodes());
        for (int k = 0; k < cap.numNodes(); ++k) cap.forces()[k] += Fk;
    }
}

} // namespace softflow
