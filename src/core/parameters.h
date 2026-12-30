#pragma once
#include "types.h"
#include <vector>
#include <string>

namespace softflow {

// ── Membrane constitutive model enum ─────────────────────────────────
enum class MembraneModel : int {
    HOOKEAN     = 0,   // Linear spring: F = k*(L/L0 - 1)
    NEO_HOOKEAN = 1,   // Neo-Hookean: F = G_s*(lambda - 1/lambda^3)
    SKALAK      = 2,   // Skalak (1973): strain-hardening RBC membrane
    WLC         = 3    // Worm-Like Chain (Fedosov et al., Biophys J 2010)
};

// ── Capsule rest shape enum ───────────────────────────────────────────
enum class CapsuleShape : int {
    CIRCLE    = 0,   // default: x=R*cos, y=R*sin
    ELLIPSE   = 1,   // x=R*cos, y=R*aspect_ratio*sin  (aspect_ratio = b/a)
    BICONCAVE = 2,   // r(θ)=R*(1-indent_depth*sin²θ)  (RBC cross-section)
    FIBER     = 3,   // alias for ELLIPSE with high aspect_ratio
    CUSTOM    = 4,   // outline supplied by the user (MembraneParams::custom_outline)
    RBC       = 5    // red-blood-cell profile (Evans & Fung, Microvasc. Res. 1972):
                     //   x = R cos t,  y = (R/2) sin t (C0 + C1 cos^2 t + C2 cos^4 t)
                     // R = half-length; thickness 0.66 R (max) and 0.21 R (centre);
                     // area 0.892 R^2, perimeter 4.93 R, reduced area 0.46
};

// ── Collision operator model enum ────────────────────────────────────
enum class CollisionModel : int {
    BGK         = 0,
    MRT         = 1,
    REGULARIZED = 2    // Latt & Chopard (2006) regularized BGK
};

// ── Boundary type extensions ─────────────────────────────────────────
// (BoundaryType already in types.h: PERIODIC, INLET_OUTLET, CLOSED)

// ── Non-Newtonian viscosity model enum ──────────────────────────
enum class NonNewtonianModel : int {
    NONE       = 0,   // Newtonian (constant viscosity)
    POWER_LAW  = 1,   // Power-law: nu = K * |gamma_dot|^(n-1)
    CARREAU    = 2    // Carreau: nu = nu_inf + (nu_0 - nu_inf) * [1 + (lambda*gamma_dot)^2]^((n-1)/2)
};

struct FluidParams {
    Real tau = 0.8;          // BGK relaxation time (> 0.5 for stability)
    Real rho0 = 1.0;         // reference density
    Real inlet_velocity = 0.02; // inlet velocity (lattice units)
    Real outlet_density = 1.0;  // outlet density (lattice units)
    BoundaryType boundary_type = BoundaryType::INLET_OUTLET;
    Real body_force_x = 0.0; // constant body force (pressure gradient driving)
    Real body_force_y = 0.0;
    Real gravity_x = 0.0;    // gravity acceleration (density-dependent: F = rho * g)
    Real gravity_y = 0.0;
    bool apply_gravity_to_fluid = true;     // apply F=rho*g to fluid lattice nodes
    bool apply_gravity_to_capsules = true;  // apply buoyancy F=(rho_cap-rho_fluid)*A*g

    // Collision model selection
    CollisionModel collision_model = CollisionModel::BGK;
    bool use_mrt = false;    // legacy flag (prefer collision_model)

    // MRT collision (Lallemand & Luo, Phys. Rev. E 61, 2000)
    Real mrt_se = 1.4;       // energy mode relaxation rate
    Real mrt_s_eps = 1.4;    // energy-squared mode relaxation rate
    Real mrt_sq = 1.4;       // energy-flux mode relaxation rate (used only if mrt_lambda <= 0)
    // v1.2: TRT "magic" parameter for the odd (energy-flux) MRT modes,
    //   Lambda = (1/s_nu - 1/2)(1/s_q - 1/2).
    // With Lambda fixed, the steady solution (and therefore the effective
    // wall position of bounce-back, half-way or Bouzidi) no longer depends
    // on tau (Ginzburg, Verhaeghe & d'Humieres, Commun. Comput. Phys. 3,
    // 427 (2008)). Lambda = 3/16 places the half-way bounce-back wall exactly
    // for Poiseuille flow. s_q is computed per node (also for local tau).
    // Set mrt_lambda <= 0 to restore the v1.1 behaviour (fixed mrt_sq).
    Real mrt_lambda = 3.0 / 16.0;

    // Viscosity contrast (spatially varying tau)
    bool viscosity_contrast = false;
    int viscosity_update_interval = 10; // update inside/outside map every N steps

    // Non-Newtonian viscosity
    NonNewtonianModel non_newtonian_model = NonNewtonianModel::NONE;
    // Power-law: nu = K * |gamma_dot|^(n-1)
    Real nn_K = 0.1;             // consistency index
    Real nn_n = 0.5;             // flow behavior index (n<1 shear-thinning, n>1 shear-thickening)
    // Carreau: nu = nu_inf + (nu_0 - nu_inf) * [1 + (lambda*gamma_dot)^2]^((n-1)/2)
    Real nn_nu_0 = 0.1667;       // zero-shear-rate viscosity (tau=1.0 equivalent)
    Real nn_nu_inf = 0.0033;     // infinite-shear-rate viscosity (tau=0.51)
    Real nn_lambda = 3.313;      // relaxation time (Carreau parameter)
    Real nn_tau_min = 0.505;     // minimum tau (stability limit)
    Real nn_tau_max = 2.0;       // maximum tau

    // Extended boundary conditions
    bool periodic_y = false;  // periodic also in y-direction
    // Recirculate capsules in x independently of the fluid BC: a capsule whose
    // centroid leaves [0, nx) is translated by +-nx so it re-enters at the
    // opposite end. Lets a finite suspension recirculate (sustained
    // concentration) while the fluid uses, e.g., inlet/outlet driving. Forces
    // and IBM stay non-periodic to match the (non-periodic) fluid.
    bool capsule_periodic_x = false;
    Real top_wall_velocity = 0.0;    // moving top wall (Couette)
    Real bottom_wall_velocity = 0.0; // moving bottom wall
    bool use_interpolated_bb = false; // Bouzidi interpolated bounce-back
    // Pressure-driven channel (INLET_OUTLET only): a density inlet
    // rho = inlet_pressure and a density outlet rho = outlet_pressure in
    // place of the velocity inlet and outlet_density.  Lattice pressure is
    // p = rho/3, so the driving pressure difference is
    // (inlet_pressure - outlet_pressure)/3.  Under vertical gravity both
    // densities follow rho_ref exp(3 g_y (y - y_c)) along the boundary.
    bool use_pressure_bc = false;
    Real inlet_pressure = 1.0;
    Real outlet_pressure = 1.0;
    // Convective outlet: NOT implemented in 2.0; Simulation throws if set.
    bool use_open_boundary = false;
};

// ── v2.0: 3D description of a particle in a quasi-2D (Hele-Shaw) cell ──
// The particle is a disc-like body (cylinder, pancake, squeezed droplet or
// gel) of thickness `thickness` = b between plates a distance H apart,
// separated from the bottom and top plates by lubricating films h1, h2
// (h1 + b + h2 = H). All particle inputs are 3D:
//   - membrane moduli (k_stretch, G_s, eta_membrane: N/m-like surface
//     moduli; k_bend: bending modulus) are those of the 3D shell and are
//     mapped to the in-plane ring (see Quasi2DColumns::mapModuli);
//   - density is the 3D density (buoyancy uses the volume A b);
//   - forces on the particle (contacts, bonds, gravity) are 3D forces; the
//     lattice gets them divided by the effective depth D (docs/quasi2d.md).
// thickness = 0 keeps the v2.0-beta "depth-averaged capsule" (no films,
// 2D per-depth inputs), with a warning.
struct Quasi2DParticleParams {
    Real thickness = 0.0;     // b (lattice units); 0 = not set
    Real film_bottom = -1.0;  // h1 (< 0: symmetric, (H - b)/2)
    Real film_top = -1.0;     // h2 (< 0: H - b - h1)
    // Film model: 0 = fixed films (above), 1 = Bretherton/Park-Homsy films of
    // a pancake droplet, h = 0.643 (H/2) (3 Ca)^(2/3), Ca = mu |U| / gamma,
    // symmetric, recomputed from the particle speed (b = H - 2h).
    int  film_model = 0;
    Real surface_tension = 0.0;  // gamma for film_model = 1
    Real film_min = 0.02;        // lower bound on a film (lattice units)
    // Membrane moduli are those of a closed 3D shell (both faces and the
    // rim). false: rim band only (open ring, e.g. a cell cortex modelled as
    // a band, or a 2D-like membrane).
    bool faces = true;
    // Coulomb friction coefficient against the bottom plate, with the
    // normal load (rho_p - rho_f) g_normal V (Quasi2DParams::gravity_normal);
    // for heavy particles resting on the bottom plate.
    Real plate_friction = 0.0;
};

struct MembraneParams {
    // Model selection
    MembraneModel model = MembraneModel::HOOKEAN;

    // Hookean spring constant (used when model == HOOKEAN)
    Real k_stretch = 0.1;    // stretching stiffness

    // Neo-Hookean / Skalak surface shear modulus
    Real G_s = 0.1;          // surface shear elastic modulus
    Real C_skalak = 1.0;     // Skalak area dilation ratio (C >> 1 for area conservation)

    // WLC parameters (Fedosov et al., Biophys J 2010)
    Real wlc_L_max_ratio = 2.2;  // L_max / L0 ratio (max extensibility, typically 2.0-3.0)
    Real wlc_kBT_p = 0.0;        // kBT/p (thermal energy / persistence length)
                                  // If 0, auto-computed from G_s to match shear modulus
    Real wlc_k_pow = 0.0;        // repulsive power-law coefficient (area conservation)
                                  // If 0, auto-computed to balance WLC at rest

    // Bending
    // Bending energy E = (k_bend/2) * sum_i (theta_i - theta0_i)^2 / ds0_i
    //   (discrete form of (k_bend/2) * int (kappa - kappa0)^2 ds; forces are its exact gradient)
    Real k_bend = 0.005;     // bending modulus
    bool use_helfrich_bending = false; // false: reference = initial (rest) shape
                                       // true : uniform spontaneous curvature kappa_0
    Real kappa_0 = 0.0;      // spontaneous curvature (Helfrich); 0 -> 1/radius

    // Conservation penalties
    Real k_area = 0.5;       // area conservation stiffness
    Real k_perimeter = 0.1;  // perimeter conservation stiffness
    Real gamma_visc = 0.01;  // damping of the DEFORMATION velocity of the nodes
                             // (rigid translation + rotation removed: no net force/torque)
    Real eta_membrane = 0.05; // Kelvin-Voigt membrane viscosity (strain-rate damping)
                              // Resists rapid deformation while allowing slow deformation

    // Viscosity contrast
    Real viscosity_ratio = 1.0; // lambda = mu_in / mu_out (RBCs: ~5)

    // Density (lattice units, 1.0 = neutrally buoyant with fluid rho0)
    // When density != rho0, a net buoyancy force is applied: F = (rho_cap - rho_fluid) * A * g
    // Default 1.0 = massless IBM (standard Peskin 2002 approach, no gravity on capsule)
    Real density = 1.0;

    // Shape (rest configuration)
    CapsuleShape shape        = CapsuleShape::CIRCLE;
    Real         aspect_ratio = 1.0;   // b/a for ELLIPSE/FIBER; a = radius
    Real         indent_depth = 0.4;   // BICONCAVE: r(θ)=R*(1-d*sin²θ), d∈[0,1]
    // CUSTOM: closed outline relative to the centre, in units of the capsule
    // radius (node k sits at centre + radius * custom_outline[k]). The number
    // of membrane nodes equals the number of outline points.
    std::vector<Vec2d> custom_outline;

    // Rigid body: no membrane deformation; IBM velocities projected to translation + rotation
    bool is_rigid = false;

    // v2.0 quasi-2D: 3D thickness, films and material mapping (ignored in 2D)
    Quasi2DParticleParams q2d;
};

// Contact repulsion between membrane nodes (and node-wall):
//   F(r) = epsilon * [ (sigma/r)^power - (sigma/r_cut)^power ]   for r < r_cut
// continuous at r_cut and bounded for r < sigma/4. Keep r_cut ~ 1 lattice unit
// so that the cell-free layer is set by hydrodynamics, not by this potential.
struct RepulsionParams {
    Real epsilon = 0.05;     // repulsion strength (prevents capsule overlap)
    Real sigma = 1.0;        // repulsion range parameter
    Real r_cut = 3.5;        // cutoff distance (lattice units)
    int power = 4;           // repulsion power law exponent (4 = softer, longer range)

    // --- DEM-style dissipative/frictional contact (Path A) ---------------
    // Both default to 0 => pure conservative repulsion (legacy behaviour).
    // Normal viscoelastic damping coefficient gamma_n: adds a dashpot force
    // -gamma_n * v_n along the contact normal (cohesionless: the total normal
    // force is clamped >= 0, so there is no spurious attraction). Dissipates
    // energy on approach => coefficient of restitution < 1.
    //   Refs: Cundall & Strack, Geotechnique 29, 47 (1979);
    //         Brilliantov et al., Phys. Rev. E 53, 5382 (1996).
    Real damping_normal = 0.0;
    // Coulomb friction coefficient mu: adds a tangential force opposing the
    // tangential relative velocity, with magnitude mu * |F_normal| (kinetic
    // Coulomb friction, regularised by the sliding direction).
    //   Ref: Cundall & Strack (1979); Coulomb friction.
    Real friction_coeff = 0.0;

    // --- v1.2: static friction (tangential spring with contact history) ---
    // friction_model = CUNDALL_STRACK (default): each contact carries a
    // tangential spring xi, integrated from the tangential relative velocity
    // and rotated into the current tangent plane; F_t = -k_t xi - gamma_t v_t,
    // capped by the Coulomb limit. While |F_t| < mu_s F_n the contact sticks
    // (static friction, holds arches at rest); once exceeded it slides with
    // |F_t| = mu F_n and xi is reset to the slip surface.
    //   Refs: Cundall & Strack, Geotechnique 29, 47 (1979);
    //         Luding, Granular Matter 10, 235 (2008).
    // friction_model = KINETIC restores the v1.1 velocity-only friction.
    int  friction_model = 1;          // 0 = KINETIC (v1.1), 1 = CUNDALL_STRACK
    Real static_friction_coeff = -1.0; // mu_s; < 0 means mu_s = friction_coeff
    Real tangential_stiffness = -1.0;  // k_t; < 0 means k_t = (2/7) k_n,
                                       // k_n = power*epsilon/sigma (slope of the
                                       // repulsion at r = sigma)
    Real tangential_damping = 0.0;     // gamma_t (tangential dashpot)
};

struct LubricationParams {
    bool enabled = false;    // must be explicitly enabled (O(N²) — slow with many capsules)
    Real h_threshold = 2.0;  // apply when gap < threshold (lattice units)
    Real h_min = 0.1;        // regularization cutoff (avoid singularity)
    Real xi_max = 1.0;       // cap on the friction coefficient F/V (lattice units).
                             // The force is integrated explicitly, so F/V must stay
                             // below ~2 for stability; this is a numerical limit.
    bool obstacle_lubrication = true;  // v1.2: also capsule-obstacle gaps
                                       // (closest node per obstacle, via signedDistance)
};

struct AdhesionParams {
    bool enabled = false;

    // Cell-cell adhesion (Bell model, Bell 1978)
    Real k_on = 0.001;       // bond formation rate
    Real k_off = 0.01;       // bond dissociation rate (base)
    Real k_bond = 0.05;      // bond spring constant
    Real d_bond = 2.0;       // max distance for bond formation
    Real F_crit = 0.01;      // critical force for slip bond
    int max_bonds_per_node = 3;  // DEPRECATED in v1.2 (ignored, warns if changed):
                                 // bonds now live on receptor sites, see below.

    // --- v1.2: surface-density adhesion (independent of membrane mesh) ---
    // Receptors sit at fixed arc-length spacing on the REST membrane contour
    // (they move with the material, interpolated linearly between the two
    // nodes of their edge), so the receptor density 1/receptor_spacing does
    // not change when the membrane is refined. Each receptor carries at most
    // max_bonds_per_receptor bonds; each wall/obstacle ligand site carries at
    // most max_bonds_per_ligand. A free receptor with a free partner within
    // d_bond binds at rate k_on (nearest partner; adhesive-dynamics rule of
    // Hammer & Apte, Biophys. J. 63, 35 (1992)); bonds break at the Bell or
    // catch-slip rate of their current tension.
    Real receptor_spacing = 1.0;
    int  max_bonds_per_receptor = 1;
    int  max_bonds_per_ligand = 1;
    // Bonds are tension-only springs (v1.2 default): a compressed bond
    // carries no force and its Bell rate uses F = 0. Set false to keep the
    // v1.1 two-sided spring.
    bool tension_only = true;

    // Catch-slip bond model (Thomas et al., 2008; Pereverzev et al., 2005)
    // Extends Bell model with catch behavior: force initially DECREASES
    // dissociation rate before slip regime takes over.
    //   k_off(F) = k_off_catch * exp(-F/F_catch) + k_off_slip * exp(F/F_slip)
    // When use_catch_slip = false, uses standard Bell: k_off * exp(F/F_crit)
    bool use_catch_slip = false;
    Real k_off_catch = 0.05;  // catch pathway dissociation rate
    Real F_catch = 0.02;      // catch force scale (bond strengthens under force)
    Real k_off_slip = 0.001;  // slip pathway dissociation rate
    Real F_slip = 0.01;       // slip force scale (bond weakens under force)

    // Cell-wall adhesion
    bool wall_adhesion = false;
    Real wall_k_on = 0.001;
    Real wall_k_off = 0.01;
    Real wall_k_bond = 0.05;
    Real wall_receptor_spacing = 2.0; // spacing between wall ligand sites
    // Catch-slip rates for wall (and obstacle) bonds. < 0 = use the
    // cell-cell values (k_off_catch, k_off_slip). v1.1 ignored the wall
    // rates in the catch-slip branch.
    Real wall_k_off_catch = -1.0;
    Real wall_k_off_slip = -1.0;

    // --- v1.2: obstacle adhesion (ligand sites on obstacle surfaces) ---
    bool obstacle_adhesion = false;
    Real obstacle_ligand_spacing = 2.0;
    Real obstacle_k_on = -1.0;       // < 0 = wall_k_on
    Real obstacle_k_off = -1.0;      // < 0 = wall_k_off
    Real obstacle_k_bond = -1.0;     // < 0 = wall_k_bond
    std::vector<int> adhesive_obstacles; // obstacle indices with ligands (empty = all)

    // Capsule types allowed to bind to the wall (empty = all types)
    std::vector<int> wall_types;

    // Type-dependent: adhesion_matrix[i][j] = true means types i,j can bond
    // Empty = no capsule-capsule bonds (the C++ code warns). The Python
    // sim.adhesion(...) helper fills this from its pairs argument.
    std::vector<std::vector<bool>> adhesion_matrix;
};

struct ScalarParams {
    bool enabled = false;
    int n_species = 1;                     // number of scalar species
    std::vector<Real> diffusivity = {0.01}; // diffusivity per species
    std::vector<Real> inlet_concentration = {0.0};  // fixed at inlet
    bool periodic_y = false;               // periodic scalar BC in y (default: no-flux)
    // Per capsule-type source/sink rates (set via Python)
    // release_rate[type] = concentration added at capsule nodes per step
    // absorption_rate[type] = concentration removed per step

    // --- Physics-based leaching kinetics (Gap A + C) ---
    // J_leach = k_leach[type] * (C_eq[type] - C_surface)
    // Empty = physics-based leaching disabled for that type (constant rate used instead)
    std::vector<Real> k_leach     = {};   // mass transfer coefficient per capsule type
    std::vector<Real> C_eq        = {};   // equilibrium/saturation concentration per type
    std::vector<Real> M_p_initial = {};   // initial chemical mass per capsule (0 = infinite)

    // --- Langmuir adsorption/desorption kinetics (Gap B) ---
    // dΓ/dt = k_adsorb * C_surface * (1 - Γ/Γ_max) - k_desorb * Γ
    std::vector<Real> k_adsorb    = {};   // adsorption rate k_a per capsule type
    std::vector<Real> k_desorb    = {};   // desorption rate k_d per capsule type
    std::vector<Real> Gamma_max   = {};   // max surface coverage Γ_max per capsule type
};

struct ShanChenParams {
    bool enabled = false;
    Real G = -5.0;           // interaction strength (negative = attraction → phase separation)
    Real rho0_sc = 1.0;      // reference density for psi function

    // Equation of State: 0 = exponential (original Shan-Chen)
    //                     1 = Carnahan-Starling (Yuan & Schaefer 2006)
    int eos_type = 0;
    Real cs_a = 1.0;         // C-S attractive parameter
    Real cs_b = 4.0;         // C-S covolume parameter
    Real cs_T = 0.06;        // C-S temperature
    Real cs_R = 1.0;         // C-S gas constant

    // Wetting / contact angle control
    Real wetting_angle = 90.0; // contact angle in degrees (90 = neutral)

    // Multi-component
    int n_components = 1;      // 1 = single component, 2 = binary mixture
    Real G_12 = -5.0;         // inter-component interaction strength
    Real tau_2 = 0.8;         // second component relaxation time
};

// ── v2.0: quasi-2D (Hele-Shaw) mode ──────────────────────────────────
// The lattice solves the GAP-AVERAGED flow between two parallel plates a
// distance `gap` = H apart (Brinkman-Hele-Shaw / depth-averaged model):
//
//   rho (du/dt + (6/5)(u.grad)u) = -grad p + mu lap u - (12 mu / H^2) u + f
//
// (Gondret & Rabaud, Phys. Fluids 9, 3267 (1997); Nagel et al., J. Fluid
// Mech. 835, 444 (2018) for confined particles). Far from walls the flow obeys
// Darcy's law u = -(H^2/12 mu) grad p; side walls have a Brinkman layer of
// width H/sqrt(12).
//
// Particles are 3D columns (Quasi2DParticleParams): inside the footprint of
// a particle the lattice carries the depth-averaged velocity of the column
// (particle + two lubricating films). Lubrication theory of the films gives
// (docs/quasi2d.md, section 1):
//   - plate drag per area mu (1/h1 + 1/h2) U on the particle,
//   - pressure acting over the effective depth d_eff = (H + b)/2,
//   - column flux d_eff U plus the leakage through the films.
// In lattice units, with z = h1 h2 / (h1 + h2) and the effective depth
// D = d_eff + (h1^3 + h2^3) / (12 z d_eff): footprint friction rate
// kappa_in = nu H / (z d_eff D), particle forces F_3D / D, and the particle
// moves at U = (H / D) u_bar plus a leakage slip under a net force.
//
// Numerics: the friction is implicit in the Guo forcing (stable for any
// kappa); the footprint is rasterised from the membrane polygon with
// sub-cell coverage every `footprint_update_interval` steps.
struct Quasi2DParams {
    bool enabled = false;
    Real gap = 0.0;               // plate separation H (lattice units), > 0 when enabled
    Real friction_coeff = 12.0;   // c_f: 12 = parabolic gap profile (Hele-Shaw)
    bool gap_inertia = true;      // add the (6/5) profile factor of u.grad u (outside footprints)
    int  footprint_update_interval = 1;   // steps between footprint rasterisations
    int  footprint_subrows = 4;           // sub-rows per lattice row for the coverage
    // Gravity component normal to the plates (towards the bottom plate),
    // lattice units. Sets the load of the particle-plate Coulomb friction
    // (Quasi2DParticleParams::plate_friction); tilted_gravity() sets it.
    Real gravity_normal = 0.0;
    Real plate_friction_velocity = 1e-5;  // regularisation speed of the Coulomb law
    // The 2D-cylinder squeeze-film law of LubricationParams does not hold
    // between plates (the gap flow screens the in-plane singularity); it is
    // switched off in quasi-2D unless this is set to true.
    bool keep_2d_lubrication = false;
};

struct MLParams {
    bool enabled = false;
    int warmup_steps = 5000;       // full IBM steps before ML kicks in
    int retrain_interval = 2000;   // retrain every N steps
    Real error_threshold = 0.05;   // relative error threshold for validation
    int hidden_size = 64;          // hidden layer size
    Real learning_rate = 0.001;
    int training_epochs = 50;
    int buffer_size = 10000;       // training data buffer

    // Adam optimizer (Kingma & Ba 2015)
    Real adam_beta1 = 0.9;
    Real adam_beta2 = 0.999;

    // Physics-Informed Neural Network (PINN)
    bool use_pinn = false;
    Real pinn_lambda = 0.1;  // physics loss weight

    // Graph Neural Network
    bool use_gnn = false;
    Real gnn_cutoff = 10.0;  // neighbor cutoff for graph edges
    int gnn_layers = 2;      // message-passing rounds

    // Adaptive switching
    bool adaptive_switching = false;
    int validation_interval = 100; // validate ML vs full IBM every N steps
};

struct SimulationParams {
    // Domain
    int nx = 200;            // lattice width
    int ny = 50;             // lattice height

    // Timing
    Real dt = 1.0;           // timestep (lattice units, typically 1.0 for LBM)
    int num_steps = 10000;
    int output_interval = 100;

    // IBM coupling
    int ibm_iterations = 1;  // rigid-body constraint passes per step (rigid capsules only)
    // Fluid-particle coupling (coupling()): 0 two-way (default), 1 one-way
    // (the fluid moves the particles, the particles do not force the fluid),
    // 2 none (dry: nodes move at F / (dry_drag * length share), rigid capsules
    // at the rigid-body fit of that). fluid_enabled = false (fluid(type="none"))
    // skips the fluid step and moves the particles dry, without buoyancy.
    int  coupling_mode = 0;
    bool fluid_enabled = true;
    Real dry_drag = 1.0;

    // Sub-components
    FluidParams fluid;
    MembraneParams membrane;
    RepulsionParams repulsion;
    LubricationParams lubrication;
    AdhesionParams adhesion;
    ScalarParams scalar;
    ShanChenParams shan_chen;
    MLParams ml;
    Quasi2DParams quasi2d;   // v2.0

    // Output
    std::string output_dir = "output";
    std::string output_format = "vtk"; // "vtk" or "csv"
    int checkpoint_interval = 0;       // 0 = disabled, N = save every N steps
    int metrics_interval = 0;          // 0 = disabled, N = compute metrics every N steps

    // Advanced output configuration
    int vtk_dump_every = 0;            // 0 = use output_interval
    int csv_dump_every = 0;            // 0 = use output_interval
    int probe_dump_every = 10;         // fluid probe dump interval
    int stats_dump_every = 100;        // global stats dump interval
    std::string vtk_format = "ascii";  // "ascii" or "binary"

    // Stability monitoring
    bool enable_stability_checks = true;
    Real max_density_deviation = 0.1;  // warn if |rho - rho0| / rho0 > this
    Real max_velocity = 0.1;           // warn if |u| > this (Mach number limit)
    int stability_check_interval = 1000;

    // v1.2 compressibility / Mach checks (checkStability and the manifest):
    // density change across the box carried by the body force,
    // drho/rho ~ 3 |F| Lx / rho0, and the throat Mach number when a clog
    // monitor defines a throat.
    Real max_compressibility = 0.01;
    Real max_mach = 0.05;
    // v1.2: fail loudly. On NaN/Inf the run writes a final checkpoint and a
    // diagnostic dump and throws std::runtime_error (exit code != 0 in C++
    // drivers, an exception in Python) instead of carrying on.
    bool abort_on_nan = true;

    // v1.2: IBM next to solids. When true, the Peskin weights of a marker
    // whose stencil reaches SOLID nodes are renormalised over the fluid nodes
    // when spreading, so no force is lost into solids (momentum conserved).
    bool ibm_wall_renormalization = true;

    // Profiling
    bool enable_profiling = true;

    // Reproducibility: a single canonical seed from which every stochastic
    // sub-stream (random capsule placement, adhesion stochastics, ML init,
    // future insertion module) derives its own seed. See deriveSeed() in
    // run_manifest.cpp. Setting this to 0 is treated as "no seed set" and
    // the manifest will record a one-time entropy-derived seed instead.
    uint64_t rng_seed = 0;

    // Optional cap on |F_lattice| applied just before the LBM collision
    // (simulation.cpp). 0 = OFF (default since v1.1; v1.0 used 0.01).
    // Clipping breaks momentum conservation, so use it only for debugging;
    // checkStability() reports the number of clipped nodes.
    Real max_lattice_force = 0.0;

    Real kinematicViscosity() const {
        return (fluid.tau - 0.5) / 3.0;
    }
};

} // namespace softflow
