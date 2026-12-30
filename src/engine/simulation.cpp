#include "simulation.h"
#include "../io/checkpoint.h"
#include <softflow/build_info.h>     // CMake-generated: git SHA, compiler, flags
#include <iostream>
#include <random>
#include <cmath>
#include <algorithm>
#include <sys/stat.h>
#include <fstream>
#include <sstream>
#include <chrono>
#include <ctime>
#include <iomanip>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Enum-to-string helpers used by the manifest writer.
// Recording string names (rather than integer enum values) keeps the
// manifest interpretable even if the enum order ever changes.
const char* boundaryTypeName(softflow::BoundaryType bt) {
    using BT = softflow::BoundaryType;
    switch (bt) {
        case BT::PERIODIC:     return "PERIODIC";
        case BT::INLET_OUTLET: return "INLET_OUTLET";
        case BT::CLOSED:       return "CLOSED";
    }
    return "UNKNOWN";
}

const char* collisionModelName(softflow::CollisionModel cm) {
    using CM = softflow::CollisionModel;
    switch (cm) {
        case CM::BGK:         return "BGK";
        case CM::MRT:         return "MRT";
        case CM::REGULARIZED: return "REGULARIZED";
    }
    return "UNKNOWN";
}

const char* membraneModelName(softflow::MembraneModel mm) {
    using MM = softflow::MembraneModel;
    switch (mm) {
        case MM::HOOKEAN:     return "HOOKEAN";
        case MM::NEO_HOOKEAN: return "NEO_HOOKEAN";
        case MM::SKALAK:      return "SKALAK";
        case MM::WLC:         return "WLC";
    }
    return "UNKNOWN";
}

const char* nonNewtonianModelName(softflow::NonNewtonianModel nm) {
    using NN = softflow::NonNewtonianModel;
    switch (nm) {
        case NN::NONE:      return "NONE";
        case NN::POWER_LAW: return "POWER_LAW";
        case NN::CARREAU:   return "CARREAU";
    }
    return "UNKNOWN";
}

const char* capsuleShapeName(softflow::CapsuleShape cs) {
    using CS = softflow::CapsuleShape;
    switch (cs) {
        case CS::CIRCLE:    return "CIRCLE";
        case CS::ELLIPSE:   return "ELLIPSE";
        case CS::BICONCAVE: return "BICONCAVE";
        case CS::FIBER:     return "FIBER";
        case CS::CUSTOM:    return "CUSTOM";
        case CS::RBC:       return "RBC";
    }
    return "UNKNOWN";
}

// Minimal JSON helpers — keeps the writer self-contained (no third-party
// JSON library) at the cost of writing each field by hand. This is fine
// because the manifest schema is small and stable; if it grows beyond a
// few hundred lines we should pull in nlohmann/json.
std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;
        }
    }
    return out;
}

std::string isoTimestamp() {
    auto now    = std::chrono::system_clock::now();
    auto t      = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    std::ostringstream os;
    os << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
    return os.str();
}

template <typename T>
std::string vec2json(const std::vector<T>& v) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ", ";
        os << v[i];
    }
    os << "]";
    return os.str();
}

}  // anonymous namespace

namespace softflow {

Simulation::Simulation(const SimulationParams& params)
    : params_(params), repulsion_(params.repulsion) {
    validateParams();

    // v1.2: one canonical seed for every random stream. rng_seed = 0 means
    // "not set": draw one from the OS once, use it, and record it in the
    // manifest so the run can still be repeated.
    if (params_.rng_seed == 0) {
        std::random_device rd;
        params_.rng_seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        if (params_.rng_seed == 0) params_.rng_seed = 0x9e3779b97f4a7c15ull;
        seed_from_entropy_ = true;
        std::cout << "rng_seed was 0: using entropy seed " << params_.rng_seed
                  << " (recorded in run_manifest.json)" << std::endl;
    }
    rng_.setMasterSeed(params_.rng_seed);

    repulsion_.setTimeStep(params.dt);
    ibm_.setWallRenormalization(params.ibm_wall_renormalization);

    lbm_solver_ = std::make_unique<LBMSolver>(params);

    // Enable periodic minimum-image for inter-capsule repulsion
    if (params.fluid.boundary_type == BoundaryType::PERIODIC) {
        repulsion_.setPeriodicX(static_cast<Real>(params.nx));
        capsules_.setPeriodicX(params.nx);
    }

    if (params.shan_chen.enabled) {
        shan_chen_ = std::make_unique<ShanChen>(params.shan_chen,
                                                 params.fluid.boundary_type);
    }

    // v2.0 quasi-2D (Hele-Shaw) mode
    if (params.quasi2d.enabled) {
        hele_shaw_ = std::make_unique<HeleShawForcing>(params.quasi2d, params.fluid.tau);
        q2d_columns_ = std::make_unique<Quasi2DColumns>(
            params.quasi2d, params.nx, params.ny, params.kinematicViscosity(), params.fluid.rho0,
            params.fluid.boundary_type == BoundaryType::PERIODIC);
        std::cout << "Quasi-2D mode: gap H = " << params.quasi2d.gap
                  << ", plate friction kappa = c_f nu/H^2 = " << hele_shaw_->kappa()
                  << ", Brinkman length H/sqrt(c_f) = " << hele_shaw_->brinkmanLength()
                  << (params.quasi2d.gap_inertia ? ", gap inertia 6/5 on" : "")
                  << "; particles with a 3D thickness are lubricated columns" << std::endl;
        if (hele_shaw_->brinkmanLength() < 1.0)
            std::cerr << "*** Quasi-2D: Brinkman length " << hele_shaw_->brinkmanLength()
                      << " < 1 lattice unit: side-wall layers are not resolved (refine the lattice "
                         "or this is the Darcy limit)." << std::endl;
        if (params.lubrication.enabled && !params.quasi2d.keep_2d_lubrication)
            std::cout << "Quasi-2D mode: 2D-cylinder lubrication correction switched off "
                         "(set quasi2d.keep_2d_lubrication to keep it)." << std::endl;
    }

    // Lubrication corrections
    if (params.lubrication.enabled &&
        (!params.quasi2d.enabled || params.quasi2d.keep_2d_lubrication)) {
        lubrication_ = std::make_unique<LubricationCorrection>(
            params.lubrication, params.kinematicViscosity());
    }

    // Cell adhesion
    if (params.adhesion.enabled) {
        adhesion_ = std::make_unique<AdhesionModel>(params.adhesion, rng_.seedFor("adhesion"));
    }

    // Advection-diffusion (scalar transport)
    if (params.scalar.enabled) {
        advection_diffusion_ = std::make_unique<AdvectionDiffusion>(
            params.nx, params.ny, params.scalar);
    }

    // Viscosity contrast
    if (params.fluid.viscosity_contrast) {
        viscosity_field_ = std::make_unique<ViscosityField>(
            params.nx, params.ny, params.fluid.tau);
    }

    // Segregation metrics
    if (params.metrics_interval > 0) {
        seg_metrics_ = std::make_unique<SegregationMetrics>(params.ny);
        seg_metrics_->setDomainLength(
            params.nx, params.fluid.boundary_type == BoundaryType::PERIODIC);
    }

    if (params.ml.enabled) {
        ml_model_ = std::make_unique<SimpleNN>(params.ml);
        ml_data_ = std::make_unique<TrainingData>(params.ml.buffer_size);
    }

    // ── Create output directory structure ──
    mkdir(params.output_dir.c_str(), 0755);

    // I/O writers
    vtk_writer_ = std::make_unique<VTKWriter>(params.output_dir);
    if (params.fluid.boundary_type == BoundaryType::PERIODIC) {
        vtk_writer_->setPeriodicX(params.nx);
    }
    vtk_writer_->setFormat(params.vtk_format);
    if (params.vtk_format == "legacy") {
        vtk_writer_->setLegacyMode(true);
    }
    if (advection_diffusion_) {
        vtk_writer_->setAdvectionDiffusion(advection_diffusion_.get());
    }

    csv_writer_ = std::make_unique<CSVWriter>(params.output_dir);
    probe_writer_ = std::make_unique<FluidProbeWriter>(params.output_dir);
    stats_writer_ = std::make_unique<GlobalStatsWriter>(params.output_dir);

    // ── Initialize profiler timers ──
    if (params.enable_profiling) {
        timer_membrane_      = profiler_.addTimer("Membrane forces");
        timer_repulsion_     = profiler_.addTimer("Repulsion forces");
        timer_lubrication_   = profiler_.addTimer("Lubrication");
        timer_adhesion_      = profiler_.addTimer("Adhesion");
        timer_ibm_spread_    = profiler_.addTimer("IBM spread");
        timer_ibm_interp_    = profiler_.addTimer("IBM interpolate");
        timer_lbm_           = profiler_.addTimer("LBM step");
        timer_body_force_    = profiler_.addTimer("Body/external force");
        timer_shan_chen_     = profiler_.addTimer("Shan-Chen");
        timer_viscosity_     = profiler_.addTimer("Viscosity update");
        timer_scalar_        = profiler_.addTimer("Scalar transport");
        timer_output_        = profiler_.addTimer("Output I/O");
        timer_non_newtonian_ = profiler_.addTimer("Non-Newtonian tau");
    }
}

void Simulation::setChannelBuilder(const ChannelBuilder& builder) {
    channel_builder_ = std::make_unique<ChannelBuilder>(builder);
}

void Simulation::addCapsule(Vec2d center, Real radius, int num_nodes,
                             const MembraneParams& mparams, int type) {
    capsules_.addCapsule(center, radius, num_nodes, mparams, type);
}

void Simulation::addCapsuleRandom(int count, Real x0, Real y0, Real x1, Real y1,
                                   Real radius_min, Real radius_max, int num_nodes,
                                   const MembraneParams& mparams, int type,
                                   int seed, Real min_gap, int max_attempts_in) {
    std::mt19937 rng(static_cast<unsigned>(seed));
    std::uniform_real_distribution<Real> dist_x(x0, x1);
    std::uniform_real_distribution<Real> dist_y(y0, y1);
    std::uniform_real_distribution<Real> dist_r(radius_min, radius_max);

    int placed = 0;
    int total_max = (max_attempts_in > 0) ? max_attempts_in : count * 500;
    int attempts = 0;

    // Shape-aware overlap test. Two outlines are accepted when their bounding
    // boxes (inflated by min_gap) are disjoint, or when no node of one lies
    // within min_gap of / inside the other.
    auto extents = [](const Capsule& c, Vec2d& lo, Vec2d& hi) {
        lo = Vec2d{1e30, 1e30}; hi = Vec2d{-1e30, -1e30};
        for (const auto& p : c.positions()) {
            lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
            hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
        }
    };
    auto inside = [](const Vec2d& q, const std::vector<Vec2d>& poly) {
        bool in = false;
        const int n = static_cast<int>(poly.size());
        for (int a = 0, b = n - 1; a < n; b = a++) {
            if (((poly[a].y > q.y) != (poly[b].y > q.y)) &&
                (q.x < (poly[b].x - poly[a].x) * (q.y - poly[a].y) /
                           (poly[b].y - poly[a].y) + poly[a].x)) in = !in;
        }
        return in;
    };
    auto outlinesOverlap = [&](const Capsule& a, const Capsule& b, Real gap) {
        const auto& pa = a.positions();
        const auto& pb = b.positions();
        for (const auto& p : pa) {
            if (inside(p, pb)) return true;
            for (const auto& q : pb) if ((p - q).norm2() < gap * gap) return true;
        }
        for (const auto& q : pb) if (inside(q, pa)) return true;
        return false;
    };

    while (placed < count && attempts < total_max) {
        Real cx = dist_x(rng);
        Real cy = dist_y(rng);
        Real r = dist_r(rng);
        int nn = (num_nodes > 0) ? num_nodes : 0;   // 0 = automatic for the shape

        // Trial capsule at the candidate position (gives its true outline)
        Capsule trial(-1, Vec2d{cx, cy}, r, nn, mparams, type);
        Vec2d tlo, thi;
        extents(trial, tlo, thi);

        bool overlap = false;
        for (int c = 0; c < capsules_.numCapsules() && !overlap; ++c) {
            Vec2d lo, hi;
            extents(capsules_[c], lo, hi);
            if (tlo.x > hi.x + min_gap || thi.x < lo.x - min_gap ||
                tlo.y > hi.y + min_gap || thi.y < lo.y - min_gap) continue;
            overlap = outlinesOverlap(trial, capsules_[c], min_gap);
        }

        // Check wall distance
        if (channel_builder_ && !overlap) {
            if (tlo.y < channel_builder_->wallBottom() + 0.5 + min_gap ||
                thi.y > channel_builder_->wallTop() - 0.5 - min_gap) {
                overlap = true;
            }
            for (const auto& obs : channel_builder_->getObstacles()) {
                if (overlap) break;
                for (const auto& p : trial.positions()) {
                    if (obs->signedDistance(p.x, p.y) < min_gap) { overlap = true; break; }
                }
            }
        }

        if (!overlap) {
            capsules_.addCapsule({cx, cy}, r, nn, mparams, type);
            placed++;
        }
        attempts++;
    }

    std::cout << "Placed " << placed << "/" << count << " capsules ("
              << attempts << " attempts)" << std::endl;
}

// fnv1a64() now lives in core/rng_registry.h (v1.2).

int Simulation::insertCapsules(insertion::IInserter& inserter,
                               const MembraneParams& mparams,
                               int type,
                               Real min_gap,
                               int num_nodes,
                               const std::string& seed_tag)
{
    // Build the context from the current channel + existing capsules.
    // The rest of the engine (capsule.cpp, repulsion.cpp) treats walls
    // as the lattice rows y=0 and y=ny-1; the *fluid* extent stops half
    // a lattice unit before the wall row centres, matching the y-clamp
    // in simulation.cpp:392 and the y-bot/y-top used in repulsion.
    insertion::InsertionContext ctx;
    ctx.nx           = params_.nx;
    ctx.ny           = params_.ny;
    ctx.wall_y_bottom = 0.5;
    ctx.wall_y_top    = static_cast<Real>(params_.ny) - 1.5;
    if (channel_builder_) {
        ctx.wall_y_bottom = channel_builder_->wallBottom() + 0.5;
        ctx.wall_y_top    = channel_builder_->wallTop()    - 0.5;
        ctx.obstacles     = channel_builder_->getObstacles();
    }
    ctx.periodic_nx = (params_.fluid.boundary_type == BoundaryType::PERIODIC)
                      ? params_.nx : 0;
    ctx.min_gap     = min_gap;

    const int n_existing = capsules_.numCapsules();
    ctx.existing_centers.reserve(n_existing);
    ctx.existing_radii.reserve(n_existing);
    for (int c = 0; c < n_existing; ++c) {
        ctx.existing_centers.push_back(capsules_[c].centroid());
        ctx.existing_radii.push_back(capsules_[c].effectiveRadius());
    }

    // Derive a stable seed from the canonical params_.rng_seed and the
    // user-supplied tag. Seed 0 in params_ falls back to a fixed
    // entropy source (the tag's hash alone) so runs are still
    // reproducible — but the user is on the hook for setting
    // params_.rng_seed if they want cross-tag independence.
    std::mt19937_64 rng(rng_.seedFor("insert:" + seed_tag));

    auto placements = inserter.generate(ctx, rng);

    int n_placed = 0;
    for (const auto& p : placements) {
        const int nn = (num_nodes > 0)
                       ? num_nodes
                       : Capsule::computeOptimalNodes(p.radius);
        capsules_.addCapsule(p.center, p.radius, nn, mparams, type);
        ++n_placed;
    }

    std::cout << "insertCapsules[" << seed_tag << "]: placed "
              << n_placed << " of " << placements.size()
              << " requested (existing capsules: " << n_existing << ")"
              << std::endl;

    return n_placed;
}

void Simulation::registerDynamicInserter(
    std::shared_ptr<insertion::IDynamicInserter> inserter,
    const MembraneParams& mparams,
    int type,
    Real min_gap,
    int num_nodes,
    const std::string& seed_tag)
{
    if (!inserter) {
        throw std::invalid_argument(
            "Simulation::registerDynamicInserter: inserter must not be null");
    }
    DynamicInserterEntry entry{
        std::move(inserter),
        mparams,
        type,
        min_gap,
        num_nodes,
        seed_tag,
        std::mt19937_64(rng_.seedFor("dynamic:" + seed_tag)),
    };
    dynamic_inserters_.push_back(std::move(entry));
}

// Drain every registered dynamic inserter, adding placements as
// capsules immediately. Called from step() after the y-clamp
// (post-step 10) and before ML/metrics so freshly added capsules see
// full physics on the next step. The InsertionContext is rebuilt per
// inserter so later inserters see capsules placed by earlier ones in
// the same drain.
void Simulation::runDynamicInserters() {
    if (dynamic_inserters_.empty()) return;

    insertion::InsertionContext base_ctx;
    base_ctx.nx           = params_.nx;
    base_ctx.ny           = params_.ny;
    base_ctx.wall_y_bottom = 0.5;
    base_ctx.wall_y_top    = static_cast<Real>(params_.ny) - 1.5;
    if (channel_builder_) {
        base_ctx.wall_y_bottom = channel_builder_->wallBottom() + 0.5;
        base_ctx.wall_y_top    = channel_builder_->wallTop()    - 0.5;
        base_ctx.obstacles     = channel_builder_->getObstacles();
    }
    base_ctx.periodic_nx = (params_.fluid.boundary_type == BoundaryType::PERIODIC)
                           ? params_.nx : 0;

    for (auto& entry : dynamic_inserters_) {
        // Refresh the existing-capsule field from the *current* state
        // (including capsules placed earlier in this same drain).
        insertion::InsertionContext ctx = base_ctx;
        ctx.min_gap = entry.min_gap;
        const int n_existing = capsules_.numCapsules();
        ctx.existing_centers.reserve(n_existing);
        ctx.existing_radii.reserve(n_existing);
        for (int c = 0; c < n_existing; ++c) {
            ctx.existing_centers.push_back(capsules_[c].centroid());
            ctx.existing_radii.push_back(capsules_[c].effectiveRadius());
        }

        auto placements = entry.inserter->step(ctx, params_.dt, entry.rng);
        for (const auto& p : placements) {
            const int nn = (entry.num_nodes > 0)
                           ? entry.num_nodes
                           : Capsule::computeOptimalNodes(p.radius);
            capsules_.addCapsule(p.center, p.radius, nn, entry.mparams, entry.type);
            // Critical: the new capsule must be visible to subsequent
            // inserters in this same drain. Re-extending ctx is cheap
            // for the small per-step counts we expect.
            ctx.existing_centers.push_back(p.center);
            ctx.existing_radii.push_back(p.radius);
        }
    }
}

void Simulation::initialize() {
    // Apply channel geometry to lattice
    if (channel_builder_) {
        channel_builder_->setBoundaryType(params_.fluid.boundary_type);
        channel_builder_->applyToField(lbm_solver_->field());
    }

    // Initialize LBM to equilibrium
    lbm_solver_->initialize();

    // Set obstacles for interpolated bounce-back (if enabled)
    if (channel_builder_ && params_.fluid.use_interpolated_bb) {
        lbm_solver_->setObstacles(channel_builder_->getObstacles());
    }

    // Initialize advection-diffusion
    if (advection_diffusion_) {
        advection_diffusion_->initialize(0.0);
    }

    // Apply free-surface empty regions (must come after lbm_solver_->initialize()
    // so that wall SOLID cells are already set and won't be overwritten by EMPTY)
    if (free_surface_) {
        free_surface_->apply(lbm_solver_->field());
    }

    // Set periodic wrapping on capsules for per-node minimum-image forces
    if (params_.fluid.boundary_type == BoundaryType::PERIODIC) {
        capsules_.setPeriodicX(params_.nx);   // also applies to capsules added later
    }

    // v1.2: obstacle ligand sites, clog monitor and its particle-free baseline
    if (lubrication_ && channel_builder_) {
        lubrication_->setObstacles(channel_builder_->getObstacles(),
                                   params_.lubrication.obstacle_lubrication);
    }
    if (adhesion_) {
        adhesion_->setObstacles(channel_builder_ ? channel_builder_->getObstacles()
                                                 : std::vector<std::shared_ptr<Obstacle>>{});
    }
    if (clog_requested_) {
        clog_monitor_ = std::make_unique<ClogMonitor>(clog_params_, params_.repulsion.r_cut,
                                                      wallYBottom(), wallYTop(), periodicNx(),
                                                      params_.output_dir);
        if (channel_builder_) clog_monitor_->setObstacles(channel_builder_->getObstacles());
        if (clog_params_.baseline_flux == 0.0) {
            const Real q0 = computeParticleFreeFlux(clog_params_.throat_x, clog_params_.throat_y0,
                                                    clog_params_.throat_y1,
                                                    clog_params_.baseline_max_steps,
                                                    clog_params_.baseline_tol);
            clog_monitor_->setBaselineFlux(q0);
            std::cout << "ClogMonitor: particle-free baseline throat flux Q0 = " << q0 << std::endl;
            if (std::abs(q0) < 1e-12 && clog_params_.criterion == 1)
                std::cerr << "*** ClogMonitor: Q0 = 0 (no fluid driving) but criterion = flux; "
                             "use criterion = passages (or auto) for gravity-driven runs." << std::endl;
            else if (std::abs(q0) < 1e-12)
                std::cout << "ClogMonitor: no net fluid flux; using the passage criterion "
                             "(arch and no passage for clog_min_steps)." << std::endl;
        }
    }

    step_count_ = 0;

    // Write simulation config JSON for reproducibility
    writeSimulationConfig();

    std::cout << "Simulation initialized: " << params_.nx << "x" << params_.ny
              << " lattice, " << capsules_.numCapsules() << " capsules ("
              << capsules_.totalNodes() << " membrane nodes)" << std::endl;
}

// Node velocities of the rigid capsules replaced by their rigid-body fit
// (dry = false: of the velocities they have; dry = true: of F / (drag l)).
// The fit weights each node by its length share l: U = sum l u / sum l,
// Omega = sum l r x u / sum l |r|^2.
void Simulation::rigidProjection(bool dry) {
    for (int c = 0; c < capsules_.numCapsules(); ++c) {
        Capsule& cap = capsules_[c];
        if (!cap.isRigid() && !dry) continue;
        auto& x = cap.positions();
        auto& u = cap.velocities();
        const auto& F = cap.forces();
        const int n = static_cast<int>(x.size());
        if (n == 0) continue;
        std::vector<Real> l(static_cast<size_t>(n));
        Vec2d xc{0.0, 0.0};
        for (int k = 0; k < n; ++k) {
            const Vec2d& a = x[static_cast<size_t>((k + n - 1) % n)];
            const Vec2d& b = x[static_cast<size_t>((k + 1) % n)];
            const Vec2d& p = x[static_cast<size_t>(k)];
            l[static_cast<size_t>(k)] = 0.5 * ((p - a).norm() + (b - p).norm());
            xc = xc + p;
        }
        xc = (1.0 / n) * xc;
        const Real xi = params_.dry_drag;
        if (dry && !cap.isRigid()) {   // a deformable capsule: each node on its own
            for (int k = 0; k < n; ++k) {
                const Real lk = std::max(l[static_cast<size_t>(k)], Real(1e-12));
                u[static_cast<size_t>(k)] = (1.0 / (xi * lk)) * F[static_cast<size_t>(k)];
            }
            continue;
        }
        Real L = 0.0, J = 0.0, T = 0.0;
        Vec2d P{0.0, 0.0};
        for (int k = 0; k < n; ++k) {
            const Vec2d r = x[static_cast<size_t>(k)] - xc;
            const Real lk = l[static_cast<size_t>(k)];
            L += lk;
            J += lk * (r.x * r.x + r.y * r.y);
            if (dry) {   // velocities from the forces: the sums of F and r x F
                P = P + F[static_cast<size_t>(k)];
                T += r.x * F[static_cast<size_t>(k)].y - r.y * F[static_cast<size_t>(k)].x;
            } else {
                P = P + lk * u[static_cast<size_t>(k)];
                T += lk * (r.x * u[static_cast<size_t>(k)].y - r.y * u[static_cast<size_t>(k)].x);
            }
        }
        const Vec2d U = dry ? (1.0 / (xi * L)) * P : (1.0 / L) * P;
        const Real W = J > 0.0 ? (dry ? T / (xi * J) : T / J) : 0.0;
        for (int k = 0; k < n; ++k) {
            const Vec2d r = x[static_cast<size_t>(k)] - xc;
            u[static_cast<size_t>(k)] = Vec2d{U.x - W * r.y, U.y + W * r.x};
        }
    }
}

// Particles without fluid: every node moves at F / (dry_drag l), l its length
// share (an overdamped medium); a rigid capsule at the rigid-body fit.
void Simulation::dryVelocities() { rigidProjection(true); }

void Simulation::step() {
    const bool profiling = params_.enable_profiling;

    // 0. Clear fluid lattice forces from previous step
    lbm_solver_->field().clearForces();

    // 1. Clear all forces on membrane nodes
    capsules_.clearAllForces();

    // 1b. v2.0 quasi-2D columns (new particles, films, footprints)
    if (q2d_columns_) updateQuasi2DColumns();

    // 2. Compute membrane internal forces (stretch, bend, area, perimeter, viscous)
    if (profiling) profiler_.start(timer_membrane_);
    capsules_.computeAllMembraneForces();
    if (profiling) profiler_.stop(timer_membrane_);

    // 3. Compute repulsion forces (inter-capsule + wall)
    if (profiling) profiler_.start(timer_repulsion_);
    Real y_bot = 0.5, y_top = static_cast<Real>(params_.ny) - 1.5;
    if (channel_builder_) {
        y_bot = channel_builder_->wallBottom() + 0.5;
        y_top = channel_builder_->wallTop() - 0.5;
    }
    repulsion_.computeAll(capsules_, y_bot, y_top);

    if (channel_builder_) {
        const auto& obstacles = channel_builder_->getObstacles();
        for (size_t k = 0; k < obstacles.size(); ++k) {
            repulsion_.computeObstacleRepulsion(capsules_, *obstacles[k], static_cast<int>(k));
        }
    }
    if (profiling) profiler_.stop(timer_repulsion_);

    // 3b. Lubrication corrections
    if (lubrication_) {
        if (profiling) profiler_.start(timer_lubrication_);
        int periodic_nx = (params_.fluid.boundary_type == BoundaryType::PERIODIC)
                          ? params_.nx : 0;
        lubrication_->computeAll(capsules_, params_.ny, periodic_nx);
        if (profiling) profiler_.stop(timer_lubrication_);
    }

    // 3c. Adhesion
    if (adhesion_) {
        if (profiling) profiler_.start(timer_adhesion_);
        int periodic_nx = (params_.fluid.boundary_type == BoundaryType::PERIODIC)
                          ? params_.nx : 0;
        adhesion_->update(capsules_, params_.dt, y_bot, y_top, periodic_nx, params_.nx);
        if (profiling) profiler_.stop(timer_adhesion_);
    }

    // 3d. Capsule buoyancy (density != rho0 → net gravity on capsule)
    if (params_.fluid.apply_gravity_to_capsules) {
        const Real gs = clog_monitor_ ? clog_monitor_->gravityScale() : 1.0;
        const Real gx = params_.fluid.gravity_x * gs;
        const Real gy = params_.fluid.gravity_y * gs;
        if (gx != 0.0 || gy != 0.0) {
            // without a fluid (fluid(type="none")) the particles feel their full weight
            const Real rho0 = params_.fluid_enabled ? params_.fluid.rho0 : 0.0;
            for (int c = 0; c < capsules_.numCapsules(); ++c) {
                capsules_[c].applyBuoyancyForce(gx, gy, rho0);
            }
        }
    }

    // 3e. v2.0 quasi-2D particle-plate Coulomb friction (heavy particles)
    if (q2d_columns_) q2d_columns_->applyPlateFriction(capsules_);

    // 4. Apply external forces to fluid (scaled during a declog pulse)
    if (profiling) profiler_.start(timer_body_force_);
    applyFluidDrive(*lbm_solver_,
                    clog_monitor_ ? clog_monitor_->bodyForceScale() : 1.0,
                    clog_monitor_ ? clog_monitor_->gravityScale() : 1.0);
    if (profiling) profiler_.stop(timer_body_force_);

    // 5. IBM: spread nodal forces to the lattice; rigid capsules additionally
    //    receive the rigid-body constraint forcing (done after the body force
    //    so that the constraint sees every other force acting on the fluid).
    //    One-way and dry coupling (coupling()) and runs without a fluid spread nothing.
    const bool two_way = params_.fluid_enabled && params_.coupling_mode == 0;
    const bool fluid_moves_particles = params_.fluid_enabled && params_.coupling_mode != 2;
    if (two_way) {
        if (profiling) profiler_.start(timer_ibm_spread_);
        ibm_.multiDirectForcing(capsules_, lbm_solver_->field(),
                                params_.ibm_iterations);
        if (profiling) profiler_.stop(timer_ibm_spread_);
    }

    // 6. Optional: Shan-Chen surface tension forces
    if (shan_chen_) {
        if (profiling) profiler_.start(timer_shan_chen_);
        shan_chen_->computeForce(lbm_solver_->field());
        if (profiling) profiler_.stop(timer_shan_chen_);
    }

    // 6b. Optional force limiter, OFF by default (max_lattice_force = 0).
    //
    // Clipping |F_lattice| breaks momentum conservation and silently alters
    // the physics, so since v1.1 it is only a debugging aid: set
    // params_.max_lattice_force > 0 to enable it. The number of clipped
    // nodes is stored in last_capped_nodes_ and reported by checkStability().
    last_capped_nodes_ = 0;
    if (params_.max_lattice_force > 0.0) {
        const Real Fxy_max = params_.max_lattice_force;
        const Real Fxy_max2 = Fxy_max * Fxy_max;
        auto& field = lbm_solver_->field();
        const int N = field.size();
        int capped = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:capped)
#endif
        for (int n = 0; n < N; ++n) {
            Real fx = field.FxData()[n];
            Real fy = field.FyData()[n];
            Real fmag2 = fx * fx + fy * fy;
            if (fmag2 > Fxy_max2) {
                Real scale = Fxy_max / std::sqrt(fmag2);
                field.FxData()[n] *= scale;
                field.FyData()[n] *= scale;
                ++capped;
            }
        }
        last_capped_nodes_ = capped;
    }

    // 6c. Update viscosity field (spatially varying tau)
    if (viscosity_field_ && step_count_ % params_.fluid.viscosity_update_interval == 0) {
        if (profiling) profiler_.start(timer_viscosity_);
        viscosity_field_->update(capsules_);
        // With a non-Newtonian fluid the tau field is rebuilt below from the
        // rheology times the viscosity ratio, so it is not copied here.
        if (params_.fluid.non_newtonian_model == NonNewtonianModel::NONE)
            lbm_solver_->setTauLocal(viscosity_field_->tauLocalData());
        if (profiling) profiler_.stop(timer_viscosity_);
    }

    // 6d. Non-Newtonian viscosity update
    if (params_.fluid.non_newtonian_model != NonNewtonianModel::NONE) {
        if (profiling) profiler_.start(timer_non_newtonian_);
        const bool cols = q2d_columns_ && q2d_columns_->anyActive();
        lbm_solver_->updateNonNewtonianTau(cols ? q2d_columns_->coverage().data() : nullptr,
                                           viscosity_field_ ? viscosity_field_->ratioData() : nullptr);
        if (profiling) profiler_.stop(timer_non_newtonian_);
    }

    // 7. LBM step (collision → stream → BCs → macroscopic)
    //    Refresh the macroscopic velocity first so that the collision uses
    //    u = (sum f c + F/2)/rho with the force of THIS step (Guo et al. 2002).
    if (params_.fluid_enabled) {
        if (profiling) profiler_.start(timer_lbm_);
        lbmStepWithForcing(*lbm_solver_, hele_shaw_.get());
        if (profiling) profiler_.stop(timer_lbm_);

        // 7b. Free surface: mass exchange and interface conversions
        if (free_surface_) {
            free_surface_->step(lbm_solver_->field());
        }
    }

    // 7c. Advection-diffusion step (scalar transport)
    if (advection_diffusion_) {
        if (profiling) profiler_.start(timer_scalar_);
        advection_diffusion_->step(lbm_solver_->field());

        // Use physics-based chemistry when any kinetic param is set;
        // otherwise fall back to constant-rate for backward compatibility.
        bool has_physics = !scalar_params_cache_.k_leach.empty()
                        || !scalar_params_cache_.k_adsorb.empty();
        if (has_physics) {
            advection_diffusion_->applyChemistry(
                capsules_, lbm_solver_->field(), scalar_release_rates_, scalar_absorption_rates_,
                scalar_params_cache_);
        } else if (!scalar_release_rates_.empty() || !scalar_absorption_rates_.empty()) {
            advection_diffusion_->applySourceSink(
                capsules_, lbm_solver_->field(), scalar_release_rates_, scalar_absorption_rates_);
        }
        if (profiling) profiler_.stop(timer_scalar_);
    }

    // 7d. v1.2 fail loudly: a non-finite marker must stop the run before it
    // reaches the interpolation (cheap O(N_nodes) check every step).
    for (int c = 0; c < capsules_.numCapsules(); ++c)
        for (const auto& p : capsules_[c].positions())
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
                failOnNonFinite("membrane node position");
                c = capsules_.numCapsules();
                break;
            }

    // 8. IBM: Interpolate fluid velocity to membrane nodes
    if (fluid_moves_particles) {
        if (profiling) profiler_.start(timer_ibm_interp_);
        ibm_.interpolateVelocity(lbm_solver_->field(), capsules_);
        // v2.0 quasi-2D: the lattice carries the column-averaged velocity; the
        // particle itself moves at U = (H / D) u_bar (plus leakage slip).
        if (q2d_columns_) q2d_columns_->setNodeVelocities(capsules_, lbm_solver_->field());
        if (profiling) profiler_.stop(timer_ibm_interp_);
        // One-way: no constraint forcing held the rigid capsules rigid, so
        // they take the rigid-body fit of the fluid velocity at their nodes.
        if (!two_way) rigidProjection(false);
    } else {
        dryVelocities();   // no fluid, or coupling(method="none")
    }

    // 9. Move membrane nodes with interpolated velocity
    capsules_.moveAllNodes(params_.dt);

    // 10. Clamp capsule nodes within the y-wall boundaries
    if (!params_.fluid.periodic_y) {
        // Safety net only (the wall repulsion keeps nodes off the walls):
        // walls are at y = 0.5 and y = ny - 1.5 (half-way bounce-back).
        Real y_min = 0.5 + 0.05;
        Real y_max = static_cast<Real>(params_.ny) - 1.5 - 0.05;
        for (int c = 0; c < capsules_.numCapsules(); ++c) {
            auto& nodes = capsules_[c].positions();
            for (auto& p : nodes) {
                if (p.y < y_min) p.y = y_min;
                if (p.y > y_max) p.y = y_max;
            }
        }
    }

    // 10a. Periodic-x recirculation of capsules, decoupled from the fluid BC.
    // A capsule whose centroid leaves [0, nx) is rigidly translated by +-nx so
    // it re-enters at the opposite end (conveyor recirculation). This lets a
    // finite suspension recirculate at sustained concentration while the fluid
    // keeps its own BC (e.g. velocity-driven inlet/outlet). Inter-capsule and
    // IBM forces remain non-periodic, consistent with the non-periodic fluid;
    // the seam crossing is a one-step teleport (valid for capsules small
    // relative to nx). When the fluid itself is PERIODIC this is redundant
    // (the standard periodic path already wraps), so it is only needed for the
    // periodic-capsules + non-periodic-fluid combination.
    if (params_.fluid.capsule_periodic_x &&
        params_.fluid.boundary_type != BoundaryType::PERIODIC) {
        const Real Lx = static_cast<Real>(params_.nx);
        for (int c = 0; c < capsules_.numCapsules(); ++c) {
            const Vec2d cen = capsules_[c].centroid();
            Real shift = 0.0;
            if (cen.x >= Lx)      shift = -Lx;
            else if (cen.x < 0.0) shift =  Lx;
            if (shift != 0.0) {
                auto& nodes = capsules_[c].positions();
                for (auto& p : nodes) p.x += shift;
            }
        }
    }

    // 10b. Drain registered dynamic inserters. Placed here so that
    // (a) freshly added capsules see full physics on the *next* step,
    // (b) they are visible to ML data collection and segregation
    //     metrics on this step, and
    // (c) capsule motion has settled before any insertion considers
    //     where the existing field is.
    runDynamicInserters();

    // 10c. v1.2 clog / passage monitor
    if (clog_monitor_) {
        clog_monitor_->update(step_count_, capsules_, lbm_solver_->field(), adhesion_.get());
    }

    // 11. ML data collection and surrogate training
    if (ml_data_ && ml_model_) {
        collectMLData();
        if (step_count_ > 0 && step_count_ % params_.ml.retrain_interval == 0) {
            trainMLModel();
        }
    }

    // 12. Segregation metrics
    if (seg_metrics_ && params_.metrics_interval > 0 &&
        step_count_ % params_.metrics_interval == 0) {
        last_seg_results_ = seg_metrics_->compute(capsules_, adhesion_.get());
        std::string metrics_file = params_.output_dir + "/metrics_" +
                                   std::to_string(step_count_) + ".csv";
        seg_metrics_->writeCSV(metrics_file, last_seg_results_,
                               step_count_,
                               static_cast<Real>(step_count_) * params_.dt);
    }

    // 13. Stability checks
    if (params_.enable_stability_checks && params_.stability_check_interval > 0 &&
        step_count_ % params_.stability_check_interval == 0) {
        checkStability();
    }

    // 14. Output
    if (profiling) profiler_.start(timer_output_);
    {
        Real time = static_cast<Real>(step_count_) * params_.dt;
        int vtk_interval = (params_.vtk_dump_every > 0) ? params_.vtk_dump_every : params_.output_interval;
        int csv_interval = (params_.csv_dump_every > 0) ? params_.csv_dump_every : params_.output_interval;

        // VTK output
        if (vtk_interval > 0 && step_count_ % vtk_interval == 0) {
            vtk_writer_->writeFluidField(lbm_solver_->field(), step_count_);
            vtk_writer_->writeCapsules(capsules_, step_count_);
            vtk_writer_->recordTimestep(step_count_, time);
        }

        // CSV particle output
        if (csv_interval > 0 && step_count_ % csv_interval == 0) {
            csv_writer_->writeTimestep(capsules_, step_count_, time);

            // Extra CSV writers
            for (auto& ecw : extra_csv_writers_) {
                ecw->writeTimestep(capsules_, step_count_, time);
            }
        }

        // Fluid probe output
        if (params_.probe_dump_every > 0 && step_count_ % params_.probe_dump_every == 0) {
            probe_writer_->writeTimestep(lbm_solver_->field(), step_count_, time);
        }

        // Global statistics
        if (params_.stats_dump_every > 0 && step_count_ % params_.stats_dump_every == 0) {
            stats_writer_->writeTimestep(lbm_solver_->field(), capsules_,
                                          step_count_, time,
                                          advection_diffusion_.get());
        }
    }
    if (profiling) profiler_.stop(timer_output_);

    // 15. Custom callback
    if (step_callback_) {
        step_callback_(*this, step_count_);
    }

    step_count_++;

    // 16. Checkpoint, after the step is complete (callback included): the
    // file name and the step stored in it are the number of completed
    // steps, so a restart continues with the same step index as the
    // uninterrupted run. (Before v2.0.1 the file was written one step
    // early and labelled with the index of the step in progress.)
    if (params_.checkpoint_interval > 0 && step_count_ % params_.checkpoint_interval == 0) {
        std::string cp_file = params_.output_dir + "/checkpoint_" +
                              std::to_string(step_count_) + ".sfck";
        Checkpoint::save(*this, cp_file);
    }
}

void Simulation::run(int num_steps) {
    std::cout << "Running " << num_steps << " timesteps..." << std::endl;
    for (int s = 0; s < num_steps; ++s) {
        step();
        if (s % 1000 == 0 && s > 0) {
            std::cout << "  Step " << step_count_ << "/" << num_steps << std::endl;
        }
    }

    finalize();

    std::cout << "Simulation complete. " << step_count_ << " total steps." << std::endl;
}

void Simulation::finalize() {
    // Write PVD collection files for ParaView time-series
    if (vtk_writer_) vtk_writer_->writePVDFiles();

    // Close CSV writers
    if (csv_writer_) csv_writer_->close();
    for (auto& ecw : extra_csv_writers_) ecw->close();
    if (probe_writer_) probe_writer_->close();
    if (stats_writer_) stats_writer_->close();

    // Print profiling report
    if (params_.enable_profiling) {
        profiler_.printReport(step_count_);
    }
}

// ── v1.2 helpers ─────────────────────────────────────────────────────

Real Simulation::wallYBottom() const {
    return channel_builder_ ? channel_builder_->wallBottom() + 0.5 : 0.5;
}
Real Simulation::wallYTop() const {
    return channel_builder_ ? channel_builder_->wallTop() - 0.5 : static_cast<Real>(params_.ny) - 1.5;
}

void Simulation::validateParams() const {
    const auto& fl = params_.fluid;
    // Parameter hygiene: options that no solver reads must not be set silently.
    if (!fl.use_pressure_bc && (fl.inlet_pressure != 1.0 || fl.outlet_pressure != 1.0)) {
        throw std::invalid_argument(
            "FluidParams::inlet_pressure / outlet_pressure are read only with "
            "use_pressure_bc = true (density inlet and density outlet).");
    }
    if (fl.use_pressure_bc && fl.boundary_type != BoundaryType::INLET_OUTLET) {
        throw std::invalid_argument(
            "FluidParams::use_pressure_bc needs boundary_type = INLET_OUTLET.");
    }
    if (fl.use_open_boundary) {
        throw std::invalid_argument(
            "FluidParams::use_open_boundary (convective outlet) is not implemented "
            "in SoftFlow 2.0. Use the density outlet (outlet_density, or "
            "outlet_pressure with use_pressure_bc).");
    }
    if (!(fl.tau > 0.5) || !std::isfinite(fl.tau))   // also rejects NaN
        throw std::invalid_argument("FluidParams::tau must be a finite number > 0.5");
    if (!(params_.dt > 0.0) || !std::isfinite(params_.dt))
        throw std::invalid_argument("SimulationParams::dt must be a finite number > 0");
    // Intervals used as a divisor (step % interval) must be positive when the
    // feature that reads them is on.
    if (fl.viscosity_contrast && fl.viscosity_update_interval <= 0)
        throw std::invalid_argument("FluidParams::viscosity_update_interval must be > 0");
    if (params_.ml.enabled && params_.ml.retrain_interval <= 0)
        throw std::invalid_argument("MLParams::retrain_interval must be > 0");
    if (params_.enable_stability_checks && params_.stability_check_interval < 0)
        throw std::invalid_argument("SimulationParams::stability_check_interval must be >= 0");
    for (int v : {params_.output_interval, params_.checkpoint_interval, params_.metrics_interval,
                  params_.vtk_dump_every, params_.csv_dump_every, params_.probe_dump_every,
                  params_.stats_dump_every})
        if (v < 0) throw std::invalid_argument("output and checkpoint intervals must be >= 0 (0 = off)");
    const auto& adh = params_.adhesion;
    if (adh.enabled) {
        if (adh.obstacle_adhesion && adh.obstacle_ligand_spacing <= 0.0)
            throw std::invalid_argument("AdhesionParams::obstacle_ligand_spacing must be > 0");
        if (adh.wall_adhesion && adh.wall_receptor_spacing <= 0.0)
            throw std::invalid_argument("AdhesionParams::wall_receptor_spacing must be > 0");
        // Repulsion holds membranes roughly r_cut apart under light loads, so a
        // capture distance shorter than that lets almost no bonds form.
        if (adh.d_bond < 0.8 * params_.repulsion.r_cut)
            std::cerr << "*** Simulation: adhesion d_bond = " << adh.d_bond << " is shorter than the "
                         "contact repulsion range r_cut = " << params_.repulsion.r_cut
                      << ". Membranes rest about r_cut apart, so few bonds can form; use "
                         "d_bond >= r_cut or a shorter r_cut." << std::endl;
        if (!adh.wall_adhesion && !adh.obstacle_adhesion && adh.adhesion_matrix.empty())
            std::cerr << "*** Simulation: adhesion is enabled but no bond type is possible "
                         "(no adhesion_matrix, wall_adhesion and obstacle_adhesion are off)." << std::endl;
    } else if (adh.obstacle_adhesion || adh.wall_adhesion) {
        std::cerr << "*** Simulation: wall/obstacle adhesion is set but AdhesionParams::enabled "
                     "is false; no bonds will form." << std::endl;
    }
    const auto& rep = params_.repulsion;
    if (rep.static_friction_coeff >= 0.0 && rep.static_friction_coeff < rep.friction_coeff)
        std::cerr << "*** Simulation: static_friction_coeff < friction_coeff (mu_s < mu) is "
                     "unphysical; contacts will slide at mu_s." << std::endl;
    if (params_.max_lattice_force > 0.0)
        std::cerr << "*** Simulation: max_lattice_force > 0 clips forces and breaks momentum "
                     "conservation (debugging only)." << std::endl;
}

void Simulation::applyFluidDrive(LBMSolver& solver, Real body_scale, Real gravity_scale) const {
    const Real bfx = params_.fluid.body_force_x * body_scale;
    const Real bfy = params_.fluid.body_force_y * body_scale;
    const Real gx  = params_.fluid.gravity_x * gravity_scale;
    const Real gy  = params_.fluid.gravity_y * gravity_scale;
    const bool has_body_force = (bfx != 0.0 || bfy != 0.0);
    const bool has_gravity    = params_.fluid.apply_gravity_to_fluid && (gx != 0.0 || gy != 0.0);
    if (!has_body_force && !has_gravity) return;
    auto& field = solver.field();
    const int N = field.size();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int n = 0; n < N; ++n) {
        if (!isFluidNode(field.cellTypeData()[n])) continue;
        if (has_body_force) { field.FxData()[n] += bfx; field.FyData()[n] += bfy; }
        if (has_gravity) {
            const Real rho = field.rhoData()[n];
            field.FxData()[n] += rho * gx;
            field.FyData()[n] += rho * gy;
        }
    }
}

void Simulation::enableClogMonitor(const ClogMonitorParams& p) {
    clog_params_ = p;
    clog_params_.enabled = true;
    clog_requested_ = true;
}

Real Simulation::computeParticleFreeFlux(Real x, Real y0, Real y1, int max_steps, Real tol) const {
    // Same geometry, same collision model and driving, no capsules.
    LBMSolver solver(params_);
    if (channel_builder_) {
        ChannelBuilder cb(*channel_builder_);
        cb.setBoundaryType(params_.fluid.boundary_type);
        cb.applyToField(solver.field());
    }
    solver.initialize();
    if (channel_builder_ && params_.fluid.use_interpolated_bb)
        solver.setObstacles(channel_builder_->getObstacles());
    std::unique_ptr<HeleShawForcing> hs;
    if (hele_shaw_) hs = std::make_unique<HeleShawForcing>(params_.quasi2d, params_.fluid.tau);
    Real q_prev = 0.0, q = 0.0;
    for (int s = 1; s <= max_steps; ++s) {
        solver.field().clearForces();
        applyFluidDrive(solver, 1.0, 1.0);
        if (params_.fluid.non_newtonian_model != NonNewtonianModel::NONE) solver.updateNonNewtonianTau();
        lbmStepWithForcing(solver, hs ? hs.get() : nullptr);
        if (s % 1000 == 0) {
            q = ClogMonitor::throatFlux(solver.field(), x, y0, y1);
            if (std::abs(q - q_prev) <= tol * std::max(std::abs(q), Real(1e-300))) break;
            q_prev = q;
        }
    }
    return ClogMonitor::throatFlux(solver.field(), x, y0, y1);
}

void Simulation::lbmStepWithForcing(LBMSolver& solver, const HeleShawForcing* hs_in) const {
    // Gap inertia uses the velocity of the previous step (explicit), the
    // plate friction is implicit (see HeleShawForcing).
    HeleShawForcing* hs = const_cast<HeleShawForcing*>(hs_in);
    if (hs) hs->addGapInertia(solver.field());
    solver.field().computeMacroscopic();
    if (hs) hs->applyImplicitFriction(solver.field(), solver.tauLocalData());
    solver.step();
    if (hs) hs->postStepCorrection(solver.field(), solver.tauLocalData());
}

void Simulation::updateQuasi2DColumns() {
    const int added = q2d_columns_->configureNew(capsules_);
    q2d_columns_->updateFilms(capsules_);
    if (!q2d_columns_->anyActive()) { hele_shaw_->setColumns(nullptr, nullptr); return; }
    const int every = std::max(1, params_.quasi2d.footprint_update_interval);
    if (added > 0 || step_count_ % every == 0 || !footprint_ready_) {
        q2d_columns_->rasterise(capsules_, lbm_solver_->field());
        footprint_ready_ = true;
    }
    hele_shaw_->setColumns(q2d_columns_->coverage().data(), q2d_columns_->footprintFriction().data());
}

Simulation::Groups Simulation::dimensionlessGroups() const {
    Groups g;
    g.nu = params_.kinematicViscosity();
    g.mu = g.nu * params_.fluid.rho0;
    const auto& field = lbm_solver_->field();
    const int nx = field.getNx(), ny = field.getNy();
    Real sum = 0.0; int nf = 0; Real umax = 0.0;
    for (int y = 0; y < ny; ++y)
        for (int xi = 0; xi < nx; ++xi) {
            const CellType ct = field.getCellType(xi, y);
            if (ct == CellType::SOLID || ct == CellType::EMPTY) continue;
            const Real ux = field.getUx(xi, y), uy = field.getUy(xi, y);
            sum += ux; ++nf;
            umax = std::max(umax, std::sqrt(ux * ux + uy * uy));
        }
    g.U_channel = nf ? sum / nf : 0.0;
    g.Ma_max = umax * std::sqrt(3.0);
    const Real F = std::sqrt(params_.fluid.body_force_x * params_.fluid.body_force_x +
                             params_.fluid.body_force_y * params_.fluid.body_force_y);
    const Real G = std::sqrt(params_.fluid.gravity_x * params_.fluid.gravity_x +
                             params_.fluid.gravity_y * params_.fluid.gravity_y);
    g.compressibility = 3.0 * (F + (params_.fluid.apply_gravity_to_fluid ? params_.fluid.rho0 * G : 0.0))
                        * static_cast<Real>(params_.nx) / params_.fluid.rho0;
    Real dsum = 0.0;
    for (int c = 0; c < capsules_.numCapsules(); ++c) dsum += 2.0 * capsules_[c].effectiveRadius();
    g.d_particle = capsules_.numCapsules() ? dsum / capsules_.numCapsules() : 0.0;
    if (clog_monitor_) {
        const auto& cp = clog_monitor_->params();
        int ix = static_cast<int>(std::lround(cp.throat_x));
        ix = ((ix % nx) + nx) % nx;
        Real ut = 0.0;
        for (int y = 0; y < ny; ++y) ut = std::max(ut, std::abs(field.getUx(ix, y)));
        g.U_throat = ut;
        const Real w = cp.throat_y1 - cp.throat_y0;
        if (g.d_particle > 0.0) {
            g.w_over_d = w / g.d_particle;
            g.w_over_d_eff = w / (g.d_particle + params_.repulsion.r_cut);
        }
    }
    // Fluid still at rest (e.g. right after initialize()): use the mean throat
    // speed of the particle-free baseline, Q0 / w, when the clog monitor has one.
    if (clog_monitor_ && g.U_throat < 1e-9 && clog_monitor_->baselineFlux() > 0.0) {
        const auto& cp = clog_monitor_->params();
        const Real w = cp.throat_y1 - cp.throat_y0;
        if (w > 0.0) g.U_throat = clog_monitor_->baselineFlux() / w;
    }
    const Real U = (g.U_throat > 0.0) ? g.U_throat : g.U_channel;
    if (g.nu > 0.0) {
        g.Re_channel = g.U_channel * g.d_particle / g.nu;
        g.Re_throat = g.U_throat * g.d_particle / g.nu;
    }
    if (params_.membrane.G_s > 0.0) g.Ca = g.mu * U * 0.5 * g.d_particle / params_.membrane.G_s;
    if (U > 1e-9) g.Da = params_.adhesion.k_on * g.d_particle / U;
    if (params_.adhesion.F_crit > 0.0) g.bell_ratio = g.mu * U / params_.adhesion.F_crit;
    if (hele_shaw_) {
        g.gap = params_.quasi2d.gap;
        g.brinkman_length = hele_shaw_->brinkmanLength();
        g.kappa = hele_shaw_->kappa();
        if (g.d_particle > 0.0) {
            g.gap_over_d = g.gap / g.d_particle;
            if (g.nu > 0.0) g.Re_gap = U * g.gap * g.gap / (g.nu * g.d_particle);
        }
        for (int c = 0; c < capsules_.numCapsules(); ++c) {
            const auto& cap = capsules_[c];
            Quasi2DColumns::Column col;
            if (cap.q2dConfigured()) {
                col.active = cap.q2dActive(); col.b = cap.q2dThickness(); col.h1 = cap.q2dFilmBottom();
                col.h2 = cap.q2dFilmTop(); col.d_eff = cap.q2dEffectiveDepth(); col.depth = cap.q2dDepth();
                col.velocity_scale = cap.q2dVelocityScale(); col.kappa_in = cap.q2dFrictionRate();
            } else {
                col = Quasi2DColumns::columnFor(cap.q2dParams(), g.gap, g.nu, params_.fluid.rho0, 0.0);
            }
            if (!col.active) continue;
            g.q2d_thickness = col.b; g.q2d_beta = col.b / g.gap;
            g.q2d_film_bottom = col.h1; g.q2d_film_top = col.h2; g.q2d_d_eff = col.d_eff; g.q2d_depth = col.depth;
            g.q2d_velocity_scale = col.velocity_scale; g.q2d_kappa_in = col.kappa_in;
            // Free disc in a uniform Darcy flow, R >> H (lubrication + Darcy,
            // docs/quasi2d.md eq. (8)):
            //   U / u_inf = 24 H z d_eff / (H^3 + 12 z d_eff^2 + h1^3 + h2^3),  z = h1 h2 / (h1 + h2).
            const Real z = 1.0 / (1.0 / col.h1 + 1.0 / col.h2);
            const Real H = g.gap;
            g.q2d_speed_ratio = 24.0 * H * z * col.d_eff /
                (H * H * H + 12.0 * z * col.d_eff * col.d_eff + col.h1 * col.h1 * col.h1 + col.h2 * col.h2 * col.h2);
            break;
        }
    }
    return g;
}

uint64_t Simulation::stateHash() const {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&h](const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    };
    const auto& field = lbm_solver_->field();
    mix(field.fData(), sizeof(Real) * static_cast<size_t>(field.size()) * D2Q9::Q);
    for (int c = 0; c < capsules_.numCapsules(); ++c) {
        const auto& pos = capsules_[c].positions();
        mix(pos.data(), sizeof(Vec2d) * pos.size());
    }
    if (adhesion_) {
        for (const auto& b : adhesion_->getBonds()) {
            mix(&b.a, sizeof(Anchor)); mix(&b.b, sizeof(Anchor)); mix(&b.rest_length, sizeof(Real));
        }
    }
    return h;
}

std::vector<std::mt19937_64*> Simulation::dynamicInserterRngs() {
    std::vector<std::mt19937_64*> v;
    for (auto& e : dynamic_inserters_) v.push_back(&e.rng);
    return v;
}

void Simulation::failOnNonFinite(const std::string& where) {
    std::cerr << "*** FATAL: non-finite value (" << where << ") at step " << step_count_ << std::endl;
    if (!params_.abort_on_nan) return;
    const std::string cp = params_.output_dir + "/checkpoint_failed_" + std::to_string(step_count_) + ".sfck";
    Checkpoint::save(*this, cp);
    const std::string dump = params_.output_dir + "/failure_dump_" + std::to_string(step_count_) + ".txt";
    std::ofstream d(dump);
    d << "step " << step_count_ << "\nwhere " << where << "\n";
    for (int c = 0; c < capsules_.numCapsules(); ++c) {
        const auto& cap = capsules_[c];
        bool bad = false;
        for (int k = 0; k < cap.numNodes(); ++k) {
            const Vec2d p = cap.nodePosition(k), f = cap.nodeForce(k);
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(f.x) || !std::isfinite(f.y)) bad = true;
        }
        d << "capsule " << c << " area_error " << cap.areaError() << " max_edge " << cap.maxEdgeLength()
          << (bad ? " NONFINITE" : "") << "\n";
    }
    throw std::runtime_error("SoftFlow: non-finite value (" + where + ") at step " +
                             std::to_string(step_count_) + "; wrote " + cp + " and " + dump);
}

// ── Stability monitoring ──────────────────────────────────────────
void Simulation::checkStability() {
    const auto& field = lbm_solver_->field();
    int nx = field.getNx();
    int ny = field.getNy();
    Real rho0 = params_.fluid.rho0;
    Real max_dev = params_.max_density_deviation;
    Real max_vel = params_.max_velocity;

    bool nan_detected = false;
    bool density_warning = false;
    bool velocity_warning = false;
    Real worst_rho = rho0, worst_vel = 0.0;

    for (int y = 0; y < ny && !nan_detected; ++y) {
        for (int x = 0; x < nx; ++x) {
            CellType ct = field.getCellType(x, y);
            if (ct == CellType::SOLID || ct == CellType::EMPTY) continue;
            Real rho = field.getRho(x, y);
            Real ux = field.getUx(x, y);
            Real uy = field.getUy(x, y);

            // NaN/Inf check
            if (std::isnan(rho) || std::isinf(rho) ||
                std::isnan(ux) || std::isinf(ux) ||
                std::isnan(uy) || std::isinf(uy)) {
                std::cerr << "*** STABILITY WARNING: NaN/Inf detected at step "
                          << step_count_ << " at (" << x << "," << y << ")" << std::endl;
                nan_detected = true;
                break;
            }

            // Density deviation check
            Real dev = std::abs(rho - rho0) / rho0;
            if (dev > max_dev) {
                if (!density_warning || std::abs(rho - rho0) > std::abs(worst_rho - rho0)) {
                    worst_rho = rho;
                }
                density_warning = true;
            }

            // Velocity check
            Real vel = std::sqrt(ux * ux + uy * uy);
            if (vel > max_vel) {
                if (vel > worst_vel) worst_vel = vel;
                velocity_warning = true;
            }
        }
    }

    if (nan_detected) failOnNonFinite("fluid density/velocity");
    // Membrane markers
    Real worst_area_err = 0.0, worst_edge = 0.0;
    for (int c = 0; c < capsules_.numCapsules(); ++c) {
        const auto& cap = capsules_[c];
        for (int k = 0; k < cap.numNodes(); ++k) {
            const Vec2d p = cap.nodePosition(k);
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) failOnNonFinite("membrane node position");
        }
        if (cap.isRigid()) continue;
        worst_area_err = std::max(worst_area_err, std::abs(cap.areaError()));
        worst_edge = std::max(worst_edge, cap.maxEdgeLength());
    }
    if (worst_area_err > 0.01)
        std::cerr << "*** STABILITY WARNING: capsule area error " << worst_area_err * 100.0
                  << "% at step " << step_count_ << " (target < 1%; raise k_area)" << std::endl;
    if (worst_edge > 1.0)
        std::cerr << "*** STABILITY WARNING: largest membrane edge " << worst_edge
                  << " lattice units at step " << step_count_
                  << " (> 1: fluid leaks through the membrane; use more nodes)" << std::endl;
    // Compressibility of the driving and Mach number
    {
        const Groups g = dimensionlessGroups();
        if (g.compressibility > params_.max_compressibility)
            std::cerr << "*** STABILITY WARNING: 3|F|Lx/rho0 = " << g.compressibility
                      << " > " << params_.max_compressibility
                      << " (density varies along the box during a clog; lower the body force)" << std::endl;
        if (g.Ma_max > params_.max_mach)
            std::cerr << "*** STABILITY WARNING: Ma = " << g.Ma_max << " > " << params_.max_mach
                      << " at step " << step_count_ << std::endl;
    }
    // IBM momentum book-keeping
    {
        const auto& b = ibm_.lastBalance();
        const Real lag = std::sqrt(b.lagrangian.norm2()), eul = std::sqrt(b.eulerian.norm2());
        if (b.lost_markers > 0 || std::abs(lag - eul) > 1e-9 * std::max(lag, Real(1e-300)) + 1e-14)
            std::cerr << "*** STABILITY NOTICE: IBM spread lost force: |F_lag| = " << lag
                      << ", |F_fluid| = " << eul << ", markers with no fluid node: "
                      << b.lost_markers << std::endl;
    }

    if (density_warning) {
        std::cerr << "*** STABILITY WARNING: density deviation at step " << step_count_
                  << " — rho = " << worst_rho << " (rho0 = " << rho0
                  << ", deviation = " << std::abs(worst_rho - rho0) / rho0 * 100.0
                  << "%)" << std::endl;
    }

    if (velocity_warning) {
        std::cerr << "*** STABILITY WARNING: high velocity at step " << step_count_
                  << " — |u| = " << worst_vel << " (limit = " << max_vel
                  << ", Ma = " << worst_vel / std::sqrt(1.0 / 3.0) << ")" << std::endl;
    }

    // Surface the IBM-LBM force-cap activity. A non-zero count means
    // params_.max_lattice_force is silently rescaling forces — the user
    // should know whether that is acceptable for their physics.
    if (last_capped_nodes_ > 0) {
        std::cerr << "*** STABILITY NOTICE: max_lattice_force cap rescaled "
                  << last_capped_nodes_ << " fluid nodes at step " << step_count_
                  << " (cap = " << params_.max_lattice_force << ")" << std::endl;
    }
}

Real Simulation::getMaxSpeed() const {
    const auto& field = lbm_solver_->field();
    int nx = field.getNx();
    int ny = field.getNy();
    Real maxSp = 0.0;
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            if (field.getCellType(x, y) == CellType::SOLID) continue;
            Real vx = field.getUx(x, y);
            Real vy = field.getUy(x, y);
            Real sp = vx * vx + vy * vy;
            if (sp > maxSp) maxSp = sp;
        }
    }
    return std::sqrt(maxSp);
}

void Simulation::setFluidRegion(int x0, int y0, int x1, int y1,
                                 Real rho, Real ux, Real uy) {
    lbm_solver_->setFluidRegion(x0, y0, x1, y1, rho, ux, uy);
}

void Simulation::enableFreeSurface(Real rho_atm, Real threshold) {
    free_surface_ = std::make_unique<FreeSurface>(*lbm_solver_, rho_atm, threshold);
}

void Simulation::setEmptyRegion(int x0, int y0, int x1, int y1) {
    if (free_surface_)
        free_surface_->markEmpty(x0, y0, x1, y1);
}

void Simulation::setScalarRegion(int x0, int y0, int x1, int y1,
                                  Real concentration, int species) {
    if (advection_diffusion_) {
        advection_diffusion_->setRegion(x0, y0, x1, y1, concentration, species);
    }
}

void Simulation::setScalarReleaseRate(int capsule_type, Real rate) {
    if (capsule_type >= static_cast<int>(scalar_release_rates_.size())) {
        scalar_release_rates_.resize(capsule_type + 1, 0.0);
    }
    scalar_release_rates_[capsule_type] = rate;
}

void Simulation::setScalarAbsorptionRate(int capsule_type, Real rate) {
    if (capsule_type >= static_cast<int>(scalar_absorption_rates_.size())) {
        scalar_absorption_rates_.resize(capsule_type + 1, 0.0);
    }
    scalar_absorption_rates_[capsule_type] = rate;
}

void Simulation::setLeachingParams(int capsule_type, Real k_leach, Real C_eq) {
    if (capsule_type >= static_cast<int>(scalar_params_cache_.k_leach.size())) {
        scalar_params_cache_.k_leach.resize(capsule_type + 1, 0.0);
        scalar_params_cache_.C_eq.resize(capsule_type + 1, 0.0);
    }
    scalar_params_cache_.k_leach[capsule_type] = k_leach;
    scalar_params_cache_.C_eq[capsule_type]    = C_eq;
}

void Simulation::setAdsorptionParams(int capsule_type, Real k_a, Real k_d, Real Gamma_max) {
    if (capsule_type >= static_cast<int>(scalar_params_cache_.k_adsorb.size())) {
        scalar_params_cache_.k_adsorb.resize(capsule_type + 1, 0.0);
        scalar_params_cache_.k_desorb.resize(capsule_type + 1, 0.0);
        scalar_params_cache_.Gamma_max.resize(capsule_type + 1, 1.0);
    }
    scalar_params_cache_.k_adsorb[capsule_type]  = k_a;
    scalar_params_cache_.k_desorb[capsule_type]  = k_d;
    scalar_params_cache_.Gamma_max[capsule_type] = Gamma_max;
}

void Simulation::setParticleMass(int capsule_type, Real Mp0) {
    if (capsule_type >= static_cast<int>(scalar_params_cache_.M_p_initial.size()))
        scalar_params_cache_.M_p_initial.resize(capsule_type + 1, 0.0);
    scalar_params_cache_.M_p_initial[capsule_type] = Mp0;
}

// ── Output configuration ──────────────────────────────────────────

void Simulation::setOutputConfig(const OutputConfig& config) {
    output_config_ = config;
    vtk_writer_->setFluidFields(config.fluid_fields);
    vtk_writer_->setParticleFields(config.particle_vtk_fields);
    vtk_writer_->setFormat(config.vtk_format);
    csv_writer_->setFields(config.csv_fields);
    csv_writer_->setFilter(config.csv_filter);

    // Create extra CSV writers
    extra_csv_writers_.clear();
    for (const auto& ec : config.extra_csv) {
        auto w = std::make_unique<CSVWriter>(params_.output_dir, ec.filename,
                                              "csv", ec.append);
        w->setFields(ec.fields);
        w->setFilter(ec.filter);
        extra_csv_writers_.push_back(std::move(w));
    }

    // Add probes
    for (const auto& p : config.probes) {
        probe_writer_->addProbe(p.i, p.j, p.label);
    }
}

void Simulation::setVTKOutput(int dump_every, const std::string& format,
                               const FluidOutputFields& fluid_fields,
                               const ParticleVTKFields& particle_fields) {
    params_.vtk_dump_every = dump_every;
    vtk_writer_->setFormat(format);
    vtk_writer_->setFluidFields(fluid_fields);
    vtk_writer_->setParticleFields(particle_fields);
}

void Simulation::setCSVOutput(int dump_every, const std::string& format,
                               const ParticleOutputFields& fields,
                               const ParticleFilter& filter, bool append) {
    params_.csv_dump_every = dump_every;
    csv_writer_ = std::make_unique<CSVWriter>(params_.output_dir, "particle_data.csv",
                                               format, append);
    csv_writer_->setFields(fields);
    csv_writer_->setFilter(filter);
}

void Simulation::addExtraCSVOutput(const std::string& filename, int dump_every,
                                    const ParticleOutputFields& fields,
                                    const ParticleFilter& filter) {
    (void)dump_every; // stored in ExtraCSVConfig if needed
    auto w = std::make_unique<CSVWriter>(params_.output_dir, filename, "csv", true);
    w->setFields(fields);
    w->setFilter(filter);
    extra_csv_writers_.push_back(std::move(w));
}

void Simulation::addFluidProbe(int i, int j, const std::string& label) {
    probe_writer_->addProbe(i, j, label);
}

void Simulation::writeOutput() {
    vtk_writer_->writeFluidField(lbm_solver_->field(), step_count_);
    vtk_writer_->writeCapsules(capsules_, step_count_);
    csv_writer_->writeTimestep(capsules_, step_count_,
                                static_cast<Real>(step_count_) * params_.dt);
}

// Write run_manifest.json — the canonical reproducibility record.
//
// The manifest captures everything needed to re-run, audit, or debug a
// simulation post-mortem: the source revision (git SHA + dirty flag),
// the compiler ID/version/flags, the OpenMP thread count, the wall-clock
// timestamp, the canonical RNG seed, and the *full* resolved
// SimulationParams tree (every nested struct, every field). Enums are
// serialized as string names so the manifest stays meaningful if enum
// values are reordered later. See the project specification / §9.
//
// The hand-rolled JSON keeps the engine free of a third-party JSON
// dependency. If the schema grows past ~300 lines we should switch to
// nlohmann/json or a similar header-only library.
void Simulation::writeSimulationConfig() const {
    // Place the manifest under output_dir/config/ for the modern VTK
    // layout (which uses sub-directories for fluid/, particles/) and
    // directly under output_dir/ for the legacy flat layout.
    std::string path;
    if (params_.vtk_format == "legacy") {
        path = params_.output_dir + "/run_manifest.json";
    } else {
        std::string config_dir = params_.output_dir + "/config";
        mkdir(config_dir.c_str(), 0755);
        path = config_dir + "/run_manifest.json";
    }

    std::ofstream f(path);
    if (!f) {
        std::cerr << "WARNING: failed to open " << path
                  << " for writing run_manifest.json" << std::endl;
        return;
    }

    // OpenMP thread count is captured at runtime, not build-time, because
    // it depends on OMP_NUM_THREADS / process-level affinity. We sample
    // it here once.
    int omp_threads = 1;
#ifdef _OPENMP
    #pragma omp parallel
    {
        #pragma omp single
        omp_threads = omp_get_num_threads();
    }
#endif

    const auto& fl  = params_.fluid;
    const auto& mb  = params_.membrane;
    const auto& rep = params_.repulsion;
    const auto& lub = params_.lubrication;
    const auto& adh = params_.adhesion;
    const auto& sc  = params_.scalar;
    const auto& shc = params_.shan_chen;
    const auto& mll = params_.ml;

    f << std::setprecision(17);  // round-trip-safe doubles
    f << "{\n";
    f << "  \"manifest_schema_version\": 2,\n";
    f << "  \"timestamp_utc\": \"" << isoTimestamp() << "\",\n";

    // ── Build provenance ──
    f << "  \"build\": {\n";
    f << "    \"softflow_version\": \"" << build_info::version       << "\",\n";
    f << "    \"git_sha\":          \"" << build_info::git_sha       << "\",\n";
    f << "    \"git_branch\":       \"" << build_info::git_branch    << "\",\n";
    f << "    \"git_dirty\":        " << (build_info::git_dirty ? "true" : "false") << ",\n";
    f << "    \"build_type\":       \"" << build_info::build_type    << "\",\n";
    f << "    \"compiler_id\":      \"" << build_info::compiler_id   << "\",\n";
    f << "    \"compiler_version\": \"" << build_info::compiler_ver  << "\",\n";
    f << "    \"cxx_standard\":     \"" << build_info::cxx_standard  << "\",\n";
    f << "    \"cxx_flags\":        \"" << jsonEscape(build_info::cxx_flags) << "\",\n";
    f << "    \"system_name\":      \"" << build_info::system_name   << "\",\n";
    f << "    \"system_processor\": \"" << build_info::system_proc   << "\",\n";
    f << "    \"openmp\":           " << (build_info::openmp ? "true" : "false") << ",\n";
    f << "    \"openmp_threads\":   " << omp_threads << "\n";
    f << "  },\n";

    // ── Reproducibility seed ──
    f << "  \"rng_seed\": " << params_.rng_seed << ",\n";
    f << "  \"rng_seed_from_entropy\": " << (seed_from_entropy_ ? "true" : "false") << ",\n";
    f << "  \"rng_streams\": { \"adhesion\": " << rng_.seedFor("adhesion") << " },\n";
    f << "  \"omp_num_threads_env\": \"" << (std::getenv("OMP_NUM_THREADS") ? std::getenv("OMP_NUM_THREADS") : "") << "\",\n";

    // ── Domain & timing ──
    f << "  \"domain\": { \"nx\": " << params_.nx
      <<              ", \"ny\": " << params_.ny << " },\n";
    f << "  \"timing\": { \"dt\": " << params_.dt
      <<              ", \"num_steps\": " << params_.num_steps
      <<              ", \"output_interval\": " << params_.output_interval << " },\n";
    f << "  \"ibm_iterations\": " << params_.ibm_iterations << ",\n";
    f << "  \"max_lattice_force\": " << params_.max_lattice_force << ",\n";

    // ── FluidParams ──
    f << "  \"fluid\": {\n";
    f << "    \"tau\": " << fl.tau << ",\n";
    f << "    \"mrt_lambda\": " << fl.mrt_lambda << ",\n";
    f << "    \"kinematic_viscosity\": " << params_.kinematicViscosity() << ",\n";
    f << "    \"rho0\": " << fl.rho0 << ",\n";
    f << "    \"inlet_velocity\": " << fl.inlet_velocity << ",\n";
    f << "    \"outlet_density\": " << fl.outlet_density << ",\n";
    f << "    \"boundary_type\": \"" << boundaryTypeName(fl.boundary_type) << "\",\n";
    f << "    \"body_force_x\": " << fl.body_force_x << ",\n";
    f << "    \"body_force_y\": " << fl.body_force_y << ",\n";
    f << "    \"gravity_x\": " << fl.gravity_x << ",\n";
    f << "    \"gravity_y\": " << fl.gravity_y << ",\n";
    f << "    \"apply_gravity_to_fluid\": " << (fl.apply_gravity_to_fluid ? "true" : "false") << ",\n";
    f << "    \"apply_gravity_to_capsules\": " << (fl.apply_gravity_to_capsules ? "true" : "false") << ",\n";
    f << "    \"collision_model\": \"" << collisionModelName(fl.collision_model) << "\",\n";
    f << "    \"mrt\": { \"se\": " << fl.mrt_se
      <<           ", \"s_eps\": " << fl.mrt_s_eps
      <<           ", \"sq\": " << fl.mrt_sq << " },\n";
    f << "    \"viscosity_contrast\": " << (fl.viscosity_contrast ? "true" : "false") << ",\n";
    f << "    \"viscosity_update_interval\": " << fl.viscosity_update_interval << ",\n";
    f << "    \"non_newtonian\": {\n";
    f << "      \"model\": \"" << nonNewtonianModelName(fl.non_newtonian_model) << "\",\n";
    f << "      \"K\": " << fl.nn_K << ", \"n\": " << fl.nn_n << ",\n";
    f << "      \"nu_0\": " << fl.nn_nu_0 << ", \"nu_inf\": " << fl.nn_nu_inf << ",\n";
    f << "      \"lambda\": " << fl.nn_lambda << ",\n";
    f << "      \"tau_min\": " << fl.nn_tau_min << ", \"tau_max\": " << fl.nn_tau_max << "\n";
    f << "    },\n";
    f << "    \"periodic_y\": " << (fl.periodic_y ? "true" : "false") << ",\n";
    f << "    \"top_wall_velocity\": " << fl.top_wall_velocity << ",\n";
    f << "    \"bottom_wall_velocity\": " << fl.bottom_wall_velocity << ",\n";
    f << "    \"use_interpolated_bb\": " << (fl.use_interpolated_bb ? "true" : "false") << ",\n";
    f << "    \"use_pressure_bc\": " << (fl.use_pressure_bc ? "true" : "false") << ",\n";
    f << "    \"inlet_pressure\": " << fl.inlet_pressure << ",\n";
    f << "    \"outlet_pressure\": " << fl.outlet_pressure << ",\n";
    f << "    \"use_open_boundary\": " << (fl.use_open_boundary ? "true" : "false") << "\n";
    f << "  },\n";

    // ── MembraneParams ──
    f << "  \"membrane\": {\n";
    f << "    \"model\": \"" << membraneModelName(mb.model) << "\",\n";
    f << "    \"k_stretch\": " << mb.k_stretch << ",\n";
    f << "    \"G_s\": " << mb.G_s << ", \"C_skalak\": " << mb.C_skalak << ",\n";
    f << "    \"wlc\": { \"L_max_ratio\": " << mb.wlc_L_max_ratio
      <<           ", \"kBT_p\": " << mb.wlc_kBT_p
      <<           ", \"k_pow\": " << mb.wlc_k_pow << " },\n";
    f << "    \"k_bend\": " << mb.k_bend << ",\n";
    f << "    \"use_helfrich_bending\": " << (mb.use_helfrich_bending ? "true" : "false") << ",\n";
    f << "    \"kappa_0\": " << mb.kappa_0 << ",\n";
    f << "    \"k_area\": " << mb.k_area << ", \"k_perimeter\": " << mb.k_perimeter << ",\n";
    f << "    \"gamma_visc\": " << mb.gamma_visc << ", \"eta_membrane\": " << mb.eta_membrane << ",\n";
    f << "    \"viscosity_ratio\": " << mb.viscosity_ratio << ",\n";
    f << "    \"density\": " << mb.density << ",\n";
    f << "    \"shape\": \"" << capsuleShapeName(mb.shape) << "\",\n";
    f << "    \"aspect_ratio\": " << mb.aspect_ratio << ",\n";
    f << "    \"indent_depth\": " << mb.indent_depth << ",\n";
    f << "    \"is_rigid\": " << (mb.is_rigid ? "true" : "false") << "\n";
    f << "  },\n";

    // ── RepulsionParams ──
    f << "  \"repulsion\": {\n";
    f << "    \"epsilon\": " << rep.epsilon << ", \"sigma\": " << rep.sigma << ",\n";
    f << "    \"r_cut\": " << rep.r_cut << ", \"power\": " << rep.power << ",\n";
    f << "    \"damping_normal\": " << rep.damping_normal << ", \"friction_coeff\": " << rep.friction_coeff << ",\n";
    f << "    \"friction_model\": \"" << (rep.friction_model == 1 ? "CUNDALL_STRACK" : "KINETIC") << "\",\n";
    f << "    \"static_friction_coeff\": " << repulsion_.staticFrictionCoeff()
      << ", \"tangential_stiffness\": " << repulsion_.tangentialStiffness()
      << ", \"tangential_damping\": " << rep.tangential_damping << "\n";
    f << "  },\n";

    // ── LubricationParams ──
    f << "  \"lubrication\": { \"enabled\": " << (lub.enabled ? "true" : "false")
      <<                  ", \"h_threshold\": " << lub.h_threshold
      <<                  ", \"h_min\": " << lub.h_min << " },\n";

    // ── AdhesionParams ──
    f << "  \"adhesion\": {\n";
    f << "    \"enabled\": " << (adh.enabled ? "true" : "false") << ",\n";
    f << "    \"k_on\": " << adh.k_on << ", \"k_off\": " << adh.k_off << ",\n";
    f << "    \"k_bond\": " << adh.k_bond << ", \"d_bond\": " << adh.d_bond << ",\n";
    f << "    \"F_crit\": " << adh.F_crit << ",\n";
    f << "    \"max_bonds_per_node\": " << adh.max_bonds_per_node << ",\n";
    f << "    \"use_catch_slip\": " << (adh.use_catch_slip ? "true" : "false") << ",\n";
    f << "    \"k_off_catch\": " << adh.k_off_catch << ", \"F_catch\": " << adh.F_catch << ",\n";
    f << "    \"k_off_slip\": " << adh.k_off_slip << ", \"F_slip\": " << adh.F_slip << ",\n";
    f << "    \"wall_adhesion\": " << (adh.wall_adhesion ? "true" : "false") << ",\n";
    f << "    \"wall_k_on\": " << adh.wall_k_on << ", \"wall_k_off\": " << adh.wall_k_off << ",\n";
    f << "    \"wall_k_bond\": " << adh.wall_k_bond << ",\n";
    f << "    \"wall_receptor_spacing\": " << adh.wall_receptor_spacing << ",\n";
    f << "    \"adhesion_matrix_set\": " << (adh.adhesion_matrix.empty() ? "false" : "true") << ",\n";
    f << "    \"receptor_spacing\": " << adh.receptor_spacing
      << ", \"max_bonds_per_receptor\": " << adh.max_bonds_per_receptor
      << ", \"max_bonds_per_ligand\": " << adh.max_bonds_per_ligand << ",\n";
    f << "    \"tension_only\": " << (adh.tension_only ? "true" : "false") << ",\n";
    f << "    \"wall_k_off_catch\": " << adh.wall_k_off_catch << ", \"wall_k_off_slip\": " << adh.wall_k_off_slip << ",\n";
    f << "    \"obstacle_adhesion\": " << (adh.obstacle_adhesion ? "true" : "false")
      << ", \"obstacle_ligand_spacing\": " << adh.obstacle_ligand_spacing
      << ", \"obstacle_k_on\": " << adh.obstacle_k_on << ", \"obstacle_k_off\": " << adh.obstacle_k_off
      << ", \"obstacle_k_bond\": " << adh.obstacle_k_bond << "\n";
    f << "  },\n";

    // ── ScalarParams ──
    f << "  \"scalar\": {\n";
    f << "    \"enabled\": " << (sc.enabled ? "true" : "false") << ",\n";
    f << "    \"n_species\": " << sc.n_species << ",\n";
    f << "    \"diffusivity\": "          << vec2json(sc.diffusivity)          << ",\n";
    f << "    \"inlet_concentration\": "  << vec2json(sc.inlet_concentration)  << ",\n";
    f << "    \"periodic_y\": " << (sc.periodic_y ? "true" : "false") << ",\n";
    f << "    \"k_leach\": "               << vec2json(sc.k_leach)              << ",\n";
    f << "    \"C_eq\": "                  << vec2json(sc.C_eq)                 << ",\n";
    f << "    \"M_p_initial\": "           << vec2json(sc.M_p_initial)          << ",\n";
    f << "    \"k_adsorb\": "              << vec2json(sc.k_adsorb)             << ",\n";
    f << "    \"k_desorb\": "              << vec2json(sc.k_desorb)             << ",\n";
    f << "    \"Gamma_max\": "             << vec2json(sc.Gamma_max)            << "\n";
    f << "  },\n";

    // ── ShanChenParams ──
    f << "  \"shan_chen\": {\n";
    f << "    \"enabled\": " << (shc.enabled ? "true" : "false") << ",\n";
    f << "    \"G\": " << shc.G << ", \"rho0_sc\": " << shc.rho0_sc << ",\n";
    f << "    \"eos_type\": " << shc.eos_type << ",\n";
    f << "    \"cs_a\": " << shc.cs_a << ", \"cs_b\": " << shc.cs_b
      << ", \"cs_T\": " << shc.cs_T << ", \"cs_R\": " << shc.cs_R << ",\n";
    f << "    \"wetting_angle_deg\": " << shc.wetting_angle << ",\n";
    f << "    \"n_components\": " << shc.n_components << ",\n";
    f << "    \"G_12\": " << shc.G_12 << ", \"tau_2\": " << shc.tau_2 << "\n";
    f << "  },\n";

    // ── MLParams ──
    f << "  \"ml\": {\n";
    f << "    \"enabled\": " << (mll.enabled ? "true" : "false") << ",\n";
    f << "    \"warmup_steps\": " << mll.warmup_steps << ",\n";
    f << "    \"retrain_interval\": " << mll.retrain_interval << ",\n";
    f << "    \"error_threshold\": " << mll.error_threshold << ",\n";
    f << "    \"hidden_size\": " << mll.hidden_size << ",\n";
    f << "    \"learning_rate\": " << mll.learning_rate << ",\n";
    f << "    \"training_epochs\": " << mll.training_epochs << ",\n";
    f << "    \"buffer_size\": " << mll.buffer_size << ",\n";
    f << "    \"adam_beta1\": " << mll.adam_beta1 << ", \"adam_beta2\": " << mll.adam_beta2 << ",\n";
    f << "    \"use_pinn\": " << (mll.use_pinn ? "true" : "false")
      << ", \"pinn_lambda\": " << mll.pinn_lambda << ",\n";
    f << "    \"use_gnn\": " << (mll.use_gnn ? "true" : "false")
      << ", \"gnn_cutoff\": " << mll.gnn_cutoff
      << ", \"gnn_layers\": " << mll.gnn_layers << ",\n";
    f << "    \"adaptive_switching\": " << (mll.adaptive_switching ? "true" : "false")
      << ", \"validation_interval\": " << mll.validation_interval << "\n";
    f << "  },\n";

    // ── Output / monitoring ──
    f << "  \"output\": {\n";
    f << "    \"output_dir\": \""    << jsonEscape(params_.output_dir)    << "\",\n";
    f << "    \"output_format\": \"" << jsonEscape(params_.output_format) << "\",\n";
    f << "    \"checkpoint_interval\": " << params_.checkpoint_interval << ",\n";
    f << "    \"metrics_interval\": "    << params_.metrics_interval    << ",\n";
    f << "    \"vtk_dump_every\": "      << params_.vtk_dump_every      << ",\n";
    f << "    \"csv_dump_every\": "      << params_.csv_dump_every      << ",\n";
    f << "    \"probe_dump_every\": "    << params_.probe_dump_every    << ",\n";
    f << "    \"stats_dump_every\": "    << params_.stats_dump_every    << ",\n";
    f << "    \"vtk_format\": \"" << jsonEscape(params_.vtk_format) << "\"\n";
    f << "  },\n";
    f << "  \"stability\": {\n";
    f << "    \"enable_stability_checks\": " << (params_.enable_stability_checks ? "true" : "false") << ",\n";
    f << "    \"max_density_deviation\": " << params_.max_density_deviation << ",\n";
    f << "    \"max_velocity\": " << params_.max_velocity << ",\n";
    f << "    \"stability_check_interval\": " << params_.stability_check_interval << ",\n";
    f << "    \"max_compressibility\": " << params_.max_compressibility << ",\n";
    f << "    \"max_mach\": " << params_.max_mach << ",\n";
    f << "    \"abort_on_nan\": " << (params_.abort_on_nan ? "true" : "false") << ",\n";
    f << "    \"ibm_wall_renormalization\": " << (params_.ibm_wall_renormalization ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"quasi2d\": { \"enabled\": " << (params_.quasi2d.enabled ? "true" : "false")
      << ", \"gap\": " << params_.quasi2d.gap << ", \"friction_coeff\": " << params_.quasi2d.friction_coeff
      << ", \"gap_inertia\": " << (params_.quasi2d.gap_inertia ? "true" : "false")
      << ", \"footprint_update_interval\": " << params_.quasi2d.footprint_update_interval
      << ", \"footprint_subrows\": " << params_.quasi2d.footprint_subrows
      << ", \"gravity_normal\": " << params_.quasi2d.gravity_normal
      << ", \"keep_2d_lubrication\": " << (params_.quasi2d.keep_2d_lubrication ? "true" : "false") << " },\n";
    // ── v1.2 derived groups at t = 0 (Re/Ma from the particle-free baseline
    //    are not known yet; the batch runner adds measured values) ──
    {
        const Groups g = dimensionlessGroups();
        f << "  \"derived\": { \"nu\": " << g.nu << ", \"compressibility\": " << g.compressibility
          << ", \"d_particle\": " << g.d_particle << ", \"w_over_d\": " << g.w_over_d
          << ", \"w_over_d_eff\": " << g.w_over_d_eff
          << ", \"baseline_flux\": " << (clog_monitor_ ? clog_monitor_->baselineFlux() : 0.0) << " },\n";
    }
    f << "  \"enable_profiling\": " << (params_.enable_profiling ? "true" : "false") << ",\n";

    // ── Setup-time counts ──
    f << "  \"setup\": { \"n_capsules\": " << capsules_.numCapsules()
      <<              ", \"total_membrane_nodes\": " << capsules_.totalNodes() << " }\n";
    f << "}\n";
}

void Simulation::collectMLData() {
    const auto& field = lbm_solver_->field();
    int nx = field.getNx();
    int ny = field.getNy();
    Real nu = params_.kinematicViscosity();
    Real channel_width = static_cast<Real>(ny);

    for (int c = 0; c < capsules_.numCapsules(); ++c) {
        const Capsule& cap = capsules_[c];
        Vec2d cen = cap.centroid();
        Real r = cap.effectiveRadius();

        int ix = std::clamp(static_cast<int>(cen.x), 0, nx - 1);
        int iy = std::clamp(static_cast<int>(cen.y), 0, ny - 1);
        Real uf_x = field.getUx(ix, iy);
        Real uf_y = field.getUy(ix, iy);

        Vec2d cap_vel{0, 0};
        for (int k = 0; k < cap.numNodes(); ++k) {
            cap_vel += cap.nodeVelocity(k);
        }
        cap_vel = cap_vel / static_cast<Real>(cap.numNodes());

        Real rel_vx = cap_vel.x - uf_x;
        Real rel_vy = cap_vel.y - uf_y;
        Real rel_v = std::sqrt(rel_vx * rel_vx + rel_vy * rel_vy);

        MLFeatures feat;
        feat.rel_vel_x = rel_vx;
        feat.rel_vel_y = rel_vy;
        feat.Re_p = (nu > 1e-15) ? rel_v * 2.0 * r / nu : 0.0;
        feat.local_rho = field.getRho(ix, iy);

        int ixp = std::min(ix + 1, nx - 1), ixm = std::max(ix - 1, 0);
        int iyp = std::min(iy + 1, ny - 1), iym = std::max(iy - 1, 0);
        feat.grad_rho_x = 0.5 * (field.getRho(ixp, iy) - field.getRho(ixm, iy));
        feat.grad_rho_y = 0.5 * (field.getRho(ix, iyp) - field.getRho(ix, iym));

        Real y_bot = 0.5, y_top = static_cast<Real>(ny) - 1.5;
        feat.wall_distance = std::min(cen.y - y_bot, y_top - cen.y);
        feat.radius_normalized = r / channel_width;
        feat.local_solid_fraction = 0.0;

        Vec2d F_hydro{0, 0};
        for (int k = 0; k < cap.numNodes(); ++k) {
            F_hydro += cap.nodeForce(k);
        }

        ml_data_->addSample(feat, F_hydro);
    }
}

void Simulation::trainMLModel() {
    if (ml_data_->size() < 100) return;
    std::cout << "Training ML surrogate model..." << std::endl;
    ml_model_->train(ml_data_->getInputs(), ml_data_->getTargets());
}

bool Simulation::saveCheckpoint(const std::string& filename) const {
    return Checkpoint::save(*this, filename);
}

bool Simulation::loadCheckpoint(const std::string& filename) {
    return Checkpoint::load(*this, filename);
}

} // namespace softflow
