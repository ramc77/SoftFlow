# Changelog

## v3.0.0

The 3D mode. 2D and quasi-2D results are as in v2.0.3. The notes below are in
reverse order of development.

### 3D capsules: stiff membranes

**No result changes** with the default settings.

#### Added
- `SphereParams::membrane_iterations` and `membrane_relaxation`
  (`sim.ibm(membrane_iterations=4)`, or on the `Simulation` class
  `set_ibm_iterations(membrane_iterations=4)`): a semi-implicit membrane force that
  stays stable for stiffer membranes. See docs/3d/stage3.md.
- `SphereParams::capsule_retraction` (`sim.ibm(capsule_retraction="auto")`),
  experimental: fluid markers inside the membrane, so that a capsule's drag is
  that of its own size. In a dense red-cell tube at 6 nodes per cell radius the
  relative viscosity falls from about 5.6 to 2.2 (experimental fit 1.34). It does
  not improve the deformation in shear. Checkpoints of such runs also store the
  markers.

#### Fixed
- A diverging capsule run now stops with an error. Before, vertex positions
  grew without bound and the search for nodes inside the capsules exhausted
  the memory.

### v3.0 stage 6: particles on the GPU

**No result changes**: `"openmp"` and `"serial"` runs are unchanged bit for
bit; `"kokkos"` still gives the same bits as `"openmp"`.

#### Added
- With `backend("gpu")` or `"kokkos"`, the immersed-boundary coupling of
  rigid spheres and ellipsoids, capsules and red cells runs as Kokkos
  kernels: marker stencils, velocity interpolation and force spreading, with
  each node's sum in the CPU code's order. Only per-marker values cross
  between host and device each step, not the whole velocity and force
  fields. Membrane forces, rigid-body motion, contact, lubrication and
  adhesion stay on the CPU.
- A capsule's inner-fluid viscosity field no longer sends the whole fluid
  state to the device again when it changes, only the setup.
- Checked: `tests/v30/test_kokkos.cpp` (sphere, ellipsoid and capsule,
  two-way and one-way coupling: 0 of 38,142 values differ) and
  `tests/python/test_v30_backends.py`. The CUDA 12.0 build compiles; not
  run on a GPU. See docs/3d/backends.md.

### v3.0 review fixes

#### Changed
- **The 3D fluid now uses TRT by default** (two relaxation times, Lambda =
  3/16; Ginzburg, Verhaeghe and d'Humieres 2008). With BGK the half-way
  bounce-back wall moves with tau, so walls and particle surfaces sat at a
  slightly different place for each viscosity: plane Poiseuille was 2.3% off
  at tau 1.5 and 5.9% at tau 2, and a sphere of radius 5 acted as radius
  4.79 at tau 1.5. With TRT both are within about 1% for tau 0.6 to 2.
  `fluid(collision="bgk")` gives the old behaviour. Only 3D runs that did
  not name a collision change; 2D and quasi-2D keep BGK and their results.
  Very low tau: in a duct with a post at u = 0.06, TRT ran stably down to
  tau = 0.53 but not at 0.51 or 0.52, where BGK and regularised BGK still
  ran; there use `collision="regularized"`, or a larger tau.

#### Fixed
- **MPI checkpoints no longer gather the whole domain onto every process.**
  Saving ran `MPI_Allgatherv` over the populations, so every process built a
  buffer of Q x nx x ny x nz doubles, and restarting built a whole-domain
  `LBFluid` on every process, which allocates the populations twice. A D3Q19
  512^3 run on 64 processes holds 0.64 GB of populations per process but
  needed about 20 GB to save and 41 GB to restart, so a run that fitted
  comfortably could not be checkpointed at all, and failed hours into a
  cluster job. Rank 0 now streams each field slab by slab and every process
  reads back only its own slab, so the cost is one slab. The file is
  unchanged -- byte for byte the one-process format, pinned by a new test --
  so a run still restarts on any number of processes, or on one. A checkpoint
  with particles is streamed the same way, through a pair of hooks on
  `LBFluid` that route the populations past `f_`, so `SphereSuspension::save`
  and `load` still write and read everything else unchanged.
- An MPI checkpoint that fails now fails on every process. A file that is
  truncated is short only for whoever reads last, and a solid mask can differ
  in one slab alone, so the rank that noticed used to throw by itself and
  leave the others blocked for good in the ghost-layer exchange. The same
  applies to saving: rank 0 opens the file before any process sends, so an
  unwritable path is an error everywhere instead of a hang.
- Capsule contact and lubrication with solid nodes in periodic channels:
  vertices that had crossed the box (their positions are not wrapped) were
  measured at the box edge, and posts across the periodic seam were not
  seen. The wall distance now wraps periodic axes.
- A rigid sphere or ellipsoid started faster than the fluid around it lost
  the momentum given to its inner fluid on the first step. Total momentum is
  now conserved from step 1.
- Exact-zero and same-bits test checks allow round-off in -ffast-math
  builds (the default local build); the strict build still checks bits.

### v3.0 stage 6: MPI, one 3D domain over many processes

**No result changes**: MPI is a build option, off by default; without it, and
without `mpi=True`, every 2D, quasi-2D and 3D result is the same as before.
With it, a 3D run on any number of processes gives the same bits as on one.

#### Added
- **`-DSOFTFLOW_ENABLE_MPI=ON`** and **`backend("openmp", mpi=True)`**, run
  with `mpirun -n N python run.py`: the 3D fluid is cut into z slabs with
  ghost layers (every collision, walls, solids, open planes, non-Newtonian
  fluids, gravity; D3Q19 and D3Q27).
- Particles under MPI (rigid spheres and ellipsoids, capsules, red cells,
  contact, friction, lubrication, adhesion, viscosity contrast): every process
  keeps them all against the gathered fluid, so none is handed over at slab
  borders.
- Checkpoints in the one-process format, written by process 0, restart on any
  process count; VTK output written by process 0.
- `MPIFluid`, `MPISuspension` (C++ and Python), `mpi_enabled()`,
  `mpi_rank()`, `mpi_size()`; `tests/v30/test_mpi.cpp` on 1 to 4 processes,
  `tests/python/test_v30_mpi.py`, and a CI job with Open MPI.
- Not yet under MPI: scalars, Shan-Chen, the free surface, fluid-free runs,
  GPU backends, 2D; data files, clogging and metrics output. See
  docs/3d/mpi.md.

#### Fixed
- 3D checkpoints wrote the unused padding bytes of three structures (rigid
  particles, friction springs, adhesion bonds), so two identical runs could
  give files that differ in those bytes. They are now zero. The file layout
  and the results are unchanged; older files still load.

### v3.0 stage 5: Kokkos backend, the 3D fluid on a GPU

**No result changes**: the Kokkos backend is a build option, off by default;
without it, and with `backend("openmp")` or `"serial"`, every 2D, quasi-2D
and 3D result is the same as before.

#### Added
- **`-DSOFTFLOW_ENABLE_KOKKOS=ON`** builds the 3D fluid step on Kokkos
  (Kokkos 4.7.04 is downloaded when none is installed): collision, streaming,
  walls, solids, open planes, non-Newtonian viscosity, viscosity and force
  fields, on D3Q19, D3Q27 and D2Q9.
- **`backend("gpu")`** runs it on one NVIDIA or AMD GPU in a Kokkos build for
  CUDA or HIP; **`backend("kokkos")`** runs the same kernels on the CPU, for
  checks: the same bits as `"openmp"` in a strict build, with particles,
  capsules, adhesion, scalars and checkpoints. `fallback=` takes a CPU
  backend with a warning where the GPU cannot be used.
- Particles, Shan-Chen, the free surface and the 2D engine stay on the CPU;
  2D runs refuse `"gpu"` and `"kokkos"` or take the fallback.
- `LBFluid.setDevice()`, `kokkos_enabled()`, `kokkos_space_name()`;
  `tools/bench/bench_fluid3d` takes a device argument; a CI job checks the
  Kokkos kernels against the classic fluid.
- Checked here: Kokkos on the CPU bit for bit (`tests/v30/test_kokkos.cpp`,
  `tests/python/test_v30_backends.py`), and a CUDA 12.0 build compiles and
  links. Not yet run on a GPU. See docs/3d/backends.md.

### v3.0: free surface keeps its mass; fluid_fill(), coupling() and fluid(type="none") act

**2D result changes, only for runs that use these features** (approved by
Dr. Ram): a free surface (`enable_free_surface()`, `set_empty_region()`),
`fluid_fill("region", ...)`, `coupling("ibm", "one_way")`,
`coupling("none")` or `fluid(type="none")`. Every other 2D and quasi-2D run
is unchanged bit for bit (none of the 11 fingerprint cases uses them).

#### Changed
- **Free surface, 2D and 3D**: the wet-dry rule, which gained about 24% of
  the liquid in a dam break, is replaced by the mass-conserving free surface
  of Koerner et al. (J. Stat. Phys. 2005, doi:10.1007/s10955-005-8879-8):
  gas, interface and liquid nodes, mass exchanged through the populations
  crossing each link, the populations from the gas rebuilt with the gas at
  rest at `rho_atm`, interface nodes turning liquid or gas (`threshold` is
  kappa). The liquid mass is conserved to round-off; the 2D and 3D dam
  breaks agree. New `liquid_mass()` and `fill_fraction()`.
- **`fluid_fill("region", name)`** now fills only the region: it turns on
  the free surface with gas outside the region. Before, it was stored for
  the setup summary only.
- **`coupling()`** now acts: `mode="one_way"` lets the fluid carry the
  particles without feeling them (the fluid is the same, bit for bit, as
  without particles); `method="none"` moves them dry and overdamped, with
  the new `drag` argument. Before, both were stored for the setup summary
  only.
- **`fluid(type="none")`** now runs without a fluid, in 2D and 3D: the fluid
  is not stepped, the particles move dry, with no buoyancy. Before, in 2D it
  ran the fluid at the default tau, and 3D refused it.
- The 2D run no longer stops as "unstable" when the fluid is at rest with
  `fluid(type="none")` or without two-way coupling.

### v3.0 performance: one-pass 3D fluid kernel

**No result changes**: the same bits in the strict build (2D, quasi-2D and
3D), the same to rounding with `-ffast-math`.

- The 3D fluid collides and streams in one pass (push), with the collision
  vectorised over 8 nodes: D3Q19 BGK about 2.2x, TRT 1.7x to 2.3x, MRT and
  D3Q27 1.3x to 1.7x faster on 4 cores; `LBFluid::setFusedStreaming(false)`
  keeps the two passes for checks.
- `tools/bench/bench_fluid3d` (MLUPS per lattice and collision) and
  `nd::builtWithFastMath()`.

See docs/3d/performance.md.

### v3.0 stage 5: 3D scalars, fluid options, data files, checkpoints, monitoring, two phases, rigid ellipsoids

**No 2D or quasi-2D result changes** (bit for bit against 53e2341 in the
strict build); stage 1 to 4 3D results unchanged too.

#### Added
- **3D scalar transport**: `scalar_transport()`, `scalar_source()` and
  `get_concentration()` in 3D (D3Q7, several species, sources and sinks on
  capsules and rigid spheres: constant rates, leaching from a finite
  reservoir, Langmuir adsorption); `get_scalar_exchange()` per particle.
- **3D MRT**: `fluid(collision="mrt")` on D3Q19 and D3Q27, walls half-way for
  every tau.
- **Gravity on the 3D fluid**: `gravity(apply_to="fluid" or "all")`, started
  in the hydrostatic profile.
- **3D density inlet**: `fluid(inlet_density=...)`.
- **3D data files**: `data_output()` writes the 2D files with x, y, z columns.
- **3D checkpoints**: `save_checkpoint()`, `restart()`, `checkpoint(interval)`;
  a restart continues bit for bit.
- **3D monitoring**: `clog_monitor()` (with `throat_z`), `clog_events()`,
  `groups()`, `metrics()`, `get_segregation_results()`, `stability()`,
  `warmup()`; `fluid_fill()` and `coupling()` accepted as in 2D.
- **3D two-phase fluid**: `fluid_phases(2, ...)` (Shan-Chen, exponential or
  Carnahan-Starling), `initial_density()`, `fluid_pressure()`.
- **3D free surface**: `enable_free_surface()`, `set_empty_region(x, y, z)`.
- **3D rigid ellipsoids**: `particle_type(is_rigid=True, shape="ellipsoid",
  aspect_ratio=a or (a, b))` (prolate, oblate and triaxial), with contact and
  lubrication against walls, spheres, ellipsoids and capsules;
  `particle(orientation=...)`, random orientations from `generate()`,
  `particle_orientations()`; the facade's rigid ellipses map to them.
- **3D tilted gravity**: `tilted_gravity()` tilts the gravity vector (plates
  normal to z).
- Facade: `add_capsules()` and `add_single_capsule()` in 3D (region
  `(x0, y0, z0, x1, y1, z1)`), `enable_clog_monitor`, `enable_metrics`,
  `enable_checkpoint`, `save_checkpoint`/`load_checkpoint`,
  `enable_surface_tension`, `set_gravity(apply_to=...)` in 3D.

#### Notes
- In 2D, `fluid_fill()` and `coupling()` store their settings for the setup
  summary only; they do not change a run (the same in 3D).
- The free-surface wet-dry rule is not mass-conserving, in 2D as in 3D: a
  dam-break column gains about a quarter of its mass as it spreads.
- In 2D, `fluid(type="none")` only changes the setup summary; the fluid still
  runs at tau = 0.8. 3D refuses it.
- 3D checkpoints are format 2 (rigid ellipsoids); format-1 files are refused
  with a message.

See docs/3d/stage5.md.

### v3.0 stage 4: 3D red cells, contact, viscosity contrast, spring networks, lubrication, adhesion

**No 2D or quasi-2D result changes** (bit for bit against 53e2341 in the
strict build); stage 1 to 3 3D results unchanged too.

#### Added
- **3D red cells**: `particle_type(..., shape="rbc")` (biconcave rest shape of
  Evans & Skalak, area 133.8 um^2 and volume 93.8 um^3 at radius 3.91 um),
  `model="yeoh"` (Mills et al. 2004, `C_yeoh`), Skalak with large
  `C_skalak` for a nearly fixed area.
- **3D viscosity contrast**: `viscosity_ratio` with `viscosity_contrast()`,
  as in 2D; a per-node viscosity multiplier in the shared fluid, nodes inside
  a capsule found by ray casting.
- **Heavy 3D capsules**: `density` with `gravity(..., apply_to="particles")`.
- **3D contact**: `interaction("particle-particle" | "particle-wall" |
  "particle-obstacle", epsilon, sigma, r_cut, power)`, a repulsive pressure
  per membrane area between membranes (vertex to Phong-lifted triangle, both
  ways) and from wall faces and solid nodes (exact distance transform).
- **3D spring-network membranes**: `model="wlc"` is the WLC-POW network of
  Fedosov et al. 2010 on the mesh edges, calibrated edge by edge to the
  requested `G_s` (`wlc_L_max_ratio` sets the maximum extension).
- **3D dissipative contact**: `interaction(style="dem", damping_normal,
  friction_coeff)`, a normal dashpot and Coulomb friction per membrane area,
  with moving walls.
- **3D lubrication**: `lubrication()`, the squeeze-film force below
  `h_threshold` (default 1 in 3D) for spheres (implicit) and capsules, against
  each other and walls; within 5% of Brenner's exact drag for a sphere
  approaching a wall down to gaps of 0.03 radii.
- **3D adhesion bonds**: `adhesion()`, receptors at a set surface density on
  each capsule, ligands on the wall faces, Bell or catch-slip kinetics,
  capsule-capsule and capsule-wall bonds; `get_adhesion_bonds()` in 3D.
- **3D static friction**: `friction_model="cundall_strack"` (the default, as
  in 2D) with `static_friction_coeff`, `tangential_stiffness`,
  `tangential_damping`; contact history per vertex and partner.
- **3D adhesion options as in 2D**: `pairs`, `adhesion_matrix`, `wall_types`,
  `obstacle_adhesion` (ligands on obstacle surfaces, `adhesive_obstacles`),
  `max_bonds_per_receptor`, `max_bonds_per_ligand`, `wall_k_off_catch`,
  `wall_k_off_slip`; competing bond channels as in 2D.
- **Rigid spheres against capsules in 3D**: contact (with friction and its
  torque on the sphere) and lubrication.
- **3D Hookean springs and membrane viscosity**: `model="hookean"` (the 2D
  default; `k_stretch` is the network's shear modulus) and `eta_membrane`
  (surface shear viscosity, default 0 in 3D).
- **3D contact of rigid spheres** with spheres and walls, with friction and
  torque.
- **3D random insertion**: `region(name, x, y, z)` and `generate(...)`, with
  `volume_fraction` for a haematocrit, random orientations for red cells.
- C++ `TriMesh::redCell`, `relaxStatic` (FIRE), `nd::contact3d`, `nd::adhesion3d`,
  `MembraneLaw3D::SPRING_NETWORK`, `LubricationParams3D`, `brennerFactor`,
  `LBFluid::setViscosityField`, `SphereSuspension::setContact`,
  `insideNodes`; Python `fluid.viscosityField()`, `relax_static`.
- Test `test_v30_interactions` (WLC-POW moduli and gradients, dashpot and
  friction, Brenner and the squeeze film, receptor density, Bell kinetics,
  momentum of bonds).
- Tests `test_v30_redcells` (mesh, Yeoh gradients, optical tweezers at
  193 pN against the model of Mills et al., contact against vertex count,
  wall faces against solid nodes, inside nodes, inclination against
  viscosity ratio); docs/3d/stage4.md; examples/3d/red_cell_shear.py.

### v3.0 stage 3: 3D deformable capsules

**No 2D or quasi-2D result changes** (bit for bit against 53e2341 in the
strict build); stage 1 and 2 3D results unchanged too.

#### Added
- **Deformable capsules in 3D on the shared commands**: `particle_type(name,
  model="neo_hookean" | "skalak", G_s=, C_skalak=, k_bend=, k_area=,
  k_perimeter=, shape="sphere" | "ellipsoid", aspect_ratio=, mesh="file.obj")`
  and `particle(name, center=(x, y, z), radius, num_nodes=)`; results
  `capsule_deformation(plane)`, `capsule_vertices(i)`, `capsule_faces(i)`,
  `capsule_volumes()`; `particle_positions()`, `particle_velocities()` and
  `particle_angular_velocities()` cover capsules; VTK output writes
  `capsules_*.vtp` surfaces. `Simulation(dim=3).add_capsule(...)`.
- C++ `nd::TriMesh` (icosphere, ellipsoid, OBJ), `nd::Membrane3D` (linear
  FEM neo-Hookean and Skalak laws via metric invariants, dihedral bending,
  area and volume penalties, Taylor parameter from the volume's second
  moment), `SphereSuspension::addCapsule`; capsules and rigid spheres mix.
- Tests `test_v30_membrane3d` (exact gradients, inflation against the
  analytic tension, meshes, ellipsoid D) and `test_v30_capsules` (Laplace
  jump, small-Ca shear against D = 25 Ca / 12 with radius extrapolation,
  Skalak C = 10 ratio); docs/3d/stage3.md.

#### Corrected
- The 3D plan's small-Ca target "D = 25 Ca / 4" holds for Ca built with
  E_s = 3 G_s; with SoftFlow's Ca = mu gamma R / G_s it is D = 25 Ca / 12.

### v3.0 stage 2: 3D immersed boundary and rigid spheres

**No 2D or quasi-2D result changes** (bit for bit against 53e2341 in the
strict build); stage 1 3D fluid results unchanged too.

#### Added
- **Rigid spheres in 3D on the shared commands**: `particle_type(name,
  is_rigid=True, density=...)`, `particle(name, center=(x, y, z), radius,
  velocity, fixed=False)`, `gravity(gx, gy, gz=..., apply_to="particles")`,
  `ibm(iterations)`; results `particle_positions()`, `particle_velocities()`,
  `particle_angular_velocities()`, `particle_forces()`; `output("vtk")` also
  writes `spheres_XXXXXXXX.vtp`. `Simulation` gains `add_sphere` and
  `set_gravity` in 3D. Deformable 3D capsules raise `NotAvailableIn3D`
  (stage 3).
- **`softflow::nd::SphereSuspension<L>`** (`src/nd/spheres.{h,cpp}`):
  Peskin 4-point kernel as a 64-node product stencil with periodic wrap and
  wall renormalisation; multi-direct forcing; Newton-Euler with the inner
  fluid's momentum from the lattice and a two-step mean of the marker force
  (exact momentum exchange, stable to density ratio 0.3); hydrodynamic-radius
  correction 0.52 + 2.4 / R^2. `LBFluid` gains a per-node force field.
- **Verification** `test_v30_spheres`: kernel moments and wall
  renormalisation; Hasimoto drag 0.9996 at R = 4; free settling at 1.0001 of
  the drag prediction; rotation in shear 0.98 of gamma / 2; a sphere moving
  midway between two walls at 1.002 of Faxen's correction (periodic copies
  removed); thread-count independence. `docs/3d/stage2.md`.

### v3.0 stage 1: 3D fluid on the same commands as 2D

A 3D lattice Boltzmann fluid, chosen once with `domain(..., dim=3)` or
`Simulation(..., nz=..., dim=3)`, as in LAMMPS's `dimension` command.
**No 2D or quasi-2D result changes** (bit for bit against 53e2341 in the
strict build).

#### Added
- **One front end for 2D and 3D**: `boundary` (with `z=`), `fluid`
  (`collision="trt"` in 3D), `body_force` and `pressure_gradient` (with
  `fz`, `dp_dz`), `moving_wall`, `obstacle` (sphere, box, cylinder; 2D shapes
  extruded in z), `polygon_domain`, `output("vtk")`, `thermo`, `run`, `info`
  act in the dimension set by `domain()`. New in both: `rheology()` (power law,
  Carreau), `wall_velocity(face, velocity)`, `fluid_velocity()`,
  `fluid_density()`, `dimension`, `nz`. 3D only for now: `solid_mask`,
  `inlet_profile`, `shear_rate`, `mass_flux`, `total_mass`, `write_vtk`.
  `Simulation` gains `nz`, `dim`/`dimension`, `lattice`, `quasi2d=`,
  `set_body_force`, `set_rheology`, and `add_wall("z" | "all")` in 3D.
- **`NotAvailableIn3D`** (a `NotImplementedError`): 2D-only commands
  (particles, contact, IBM, quasi-2D, scalars, multiphase, gravity,
  checkpoints, data files) raise it in a 3D run and name the plan stage that
  brings them; settings made before `domain(..., dim=3)` are checked at
  `initialize()`.
- **One fluid code** `softflow::nd::LBFluid<D2Q9|D3Q19|D3Q27>`
  (`src/nd/fluid.{h,cpp}`): BGK, TRT and regularised collisions with Guo
  forcing; Newtonian, power-law and Carreau viscosity; half-way bounce-back
  walls with wall velocity; solid masks; velocity inlet (uniform or profile)
  and pressure outlet on the x faces; body force; OpenMP. Bindings
  `LBFluid_D2Q9`, `LBFluid_D3Q19`, `LBFluid_D3Q27` in
  `python/bindings_fluid.cpp`.
- **Verification** `test_v30_fluid`: square-duct Poiseuille at second order
  (2.1e-4 at 32 nodes across), 3D Taylor-Green decay in all three planes,
  mass balance with open planes, power-law slit, Carreau limit, Couette,
  mass conservation, mask vs face walls, thread-count independence, D2Q9
  Poiseuille, D2Q9 = one-node D3Q19 slab. Python:
  `tests/python/test_v30_dimension.py` (the same script in 2D and 3D,
  2D-only commands in 3D, both front ends).
- `docs/3d/stage1.md`, `examples/3d/duct_flow.py`.

### v3.0 groundwork (stage 0 of the 3D plan)

Preparation for a 3D mode beside 2D and quasi-2D. **No result changes:**
2D and quasi-2D runs give the same bits as 53e2341 (v2.0.2 plus the v2.0.3
fixes) in a strict floating-point build, checked in CI.

#### Added
- **2D result fingerprints** (`tools/golden/fingerprint.py`): 11 small cases
  covering BGK, MRT and regularised collisions, inlet/outlet and periodic
  channels, a pillar, power-law viscosity with viscosity contrast, the four
  membrane laws, red-cell, ellipse and rigid shapes, DEM contact, adhesion
  and the clog monitor, scalar transport, moving walls, quasi-2D Darcy flow
  and quasi-2D columns. Each run records a SHA-256 of every field plus
  exact sums, norms and samples. The v2.0.3 baseline is in
  `tests/golden/v2.0.3-baseline.json`.
- **CI workflow `regression-2d`**: builds 53e2341 and the current commit
  the same way and compares the fingerprints, bit for bit with
  `SOFTFLOW_STRICT_FP=ON` and to 1e-12 with fast-math; also runs the new
  template tests in a strict build. Run it locally with
  `tools/golden/compare_with_ref.sh 53e2341 strict`.
- **Dimension templates** in `src/nd/` (not used by the 2D engine yet):
  `Vec<D>` (`Vec<2>` is `Vec2d` itself, `Vec3d` is new), lattice
  descriptors D2Q9, D3Q19 and D3Q27 with a generic equilibrium, the
  D-dimensional Peskin kernel (16 nodes in 2D, 64 in 3D), and a `Grid<D>`
  with 64-bit indices. Test: `test_nd_templates` (moments to fourth order,
  opposites, D2Q9 agreement with the v2.x constants bit for bit, partition
  of unity, index overflow).
- **Mode and backend settings in Python** (`pysoftflow.backends`):
  `domain(nx, ny, nz=None, dim=None)`, `backend("openmp" | "serial" |
  "gpu", fallback=None, threads=None)` on `SoftFlowSimulation`, and the same
  keywords on `Simulation`. `pysoftflow.available_backends()`,
  `build_info()` and `supported_dimensions()` report what the build has.
  `dim=3` and `backend="gpu"` raise a clear error until their stages land;
  `fallback="openmp"` runs on the CPU with a warning instead. `"serial"`
  gives the same bits as `"openmp"`. Defaults are the v2.x behaviour.
  Tests: `tests/python/test_v30_groundwork.py`.

## v2.0.3

Fixes from the December 29 review. **Results change for non-Newtonian runs
with viscosity contrast and for WLC membranes with automatic parameters.**
Newtonian runs and the other membrane laws are unchanged.

### Fixed
- **Viscosity contrast with a non-Newtonian fluid.** The power-law or
  Carreau update rebuilt the relaxation time at every fluid node after the
  viscosity field had set the interior values, so inside capsules the
  viscosity fell back to the outer value (lambda = 1 in practice). The
  interior viscosity is now the local rheological viscosity times
  `viscosity_ratio`. Test: `test_viscosity_contrast`.
- **Python `viscosity_contrast()` no longer warns that it has no effect.**
  The contrast has always reached the collision operators; the warning and
  docstring said otherwise.
- **WLC stiffness.** With `wlc_kBT_p = 0`, WLC rings now have the same
  small-strain edge stiffness as neo-Hookean rings with the same `G_s`
  (4 G_s, power term included). They were about 2.5 times softer. To repeat
  an older WLC run, set `wlc_kBT_p` and `wlc_k_pow` explicitly. Test: new
  case in `test_membrane_constitutive`.

### Added
- **2D capsule-in-shear benchmark** (`test_capsule_shear_2d`): the linear
  tension ring of Breyiannis & Pozrikidis (2000) and Mendez et al. (2014),
  with steadiness, area and resolution checks and a CSV of D and the tilt
  angle. `docs/theory/membrane.md` explains why 2D capsules must not be
  compared with 3D results such as D = 25 Ca / 4, and states the
  plane-strain form and small-strain stiffness of every law.

## v2.0.2

Quasi-2D fixes. **Quasi-2D runs with contacts, bonds or a non-Newtonian
fluid change.** Plain 2D runs are bit-for-bit unchanged
(checked with the default build and with `SOFTFLOW_STRICT_FP=ON`).

### Fixed
- **Contact and bond forces are divided by the depth D**, as documented.
  They were applied undivided, so a 3D contact or bond force acted D times
  too strongly (10.6 times for gap 12, thickness 9). Bond kinetics use the
  undivided 3D force. To repeat an older run, multiply the contact and bond
  force inputs by D (docs/quasi2d.md, section 1.3); this is exact when all
  particles have the same fixed films, and approximate with mixed
  thicknesses or Bretherton films (D differs between particles or in time).
- `pysoftflow.quasi2d.bond_params` returns 3D values; it divided by D
  itself, which would now count D twice.
- **Shear-thinning feels the shear across the gap.** The viscosity used the
  in-plane shear only, so an open channel kept the zero-shear viscosity at
  any speed. Power-law flow between plates now matches the exact solution
  within 0.01 % for n = 0.5 to 1.3.
- `particle_type(thickness=...)` or a Bretherton film without `quasi2d()`
  raises an error; the run was silently plain 2D.
- Comments in `parameters.h` and `quasi2d_columns.h` describe the current
  column model.

### Added
- `Capsule::addExternalForce(k, F)`: the one entry point for 3D forces.
- Tests for contacts, bonds, rheology and inputs in quasi-2D.

## v2.0.1

Fixes open channels, scalar transport and the wheel, and seven defects
found in an independent review of v2.0. Results change for runs with an
inlet/outlet channel and for scalar transport at small diffusivity;
periodic and closed flows without a scalar are unchanged (the review fixes
change no results). Also includes the corrected static-friction incline
plot, the front-page gallery and architecture diagram, and the README
upgrade command (documentation and media only).

### Fixed
- **Inlet and outlet columns are collided and forced.** They were skipped
  by every collision operator and by the body force, so the Zou-He
  reconstruction worked on populations that never relaxed. A channel with
  `inlet_velocity = 0.01` (120 × 32, tau = 0.8) carried 43 % more flow than
  prescribed and its mid-channel profile was 42 % off the parabola (L2);
  the pressure drop was 2.3 times the Poiseuille value. Now the flow rate is
  within 0.4 %, the mid-channel profile within 0.2 % and the pressure drop
  within 0.4 %. The reconstructed populations carry the Guo-forced momentum
  ρu − F/2, so a body force at the boundary columns is consistent too.
  The Shan–Chen stencil at these columns gives a neighbour outside the
  domain the local pseudopotential, so a uniform fluid feels no force there.
- **Concentrations stay non-negative at small diffusivity.** For D < 1/6
  the scalar BGK collision over-relaxes, and a one-node pulse at D = 0.01
  reached −8.5 % of its height (−11 % at D = 0.002; −8.6 % for a pulse
  advected at cell Péclet 1.5). The collision now limits the update only
  at nodes where it would go negative and keeps Σ g = C, so mass is
  conserved to round-off and nothing is clipped. Smooth fields change by
  about 1e-4 of their peak (where the far tails were negative), and the
  variance of a diffusing pulse still follows 2Dt.
- **Packaging:** the wheel did not contain the native module, so
  `import softflow_core` (and every simulation) failed after
  `pip install .` or `pip install -e .` unless PYTHONPATH pointed at a
  build folder. CMake now installs `softflow_core` at the wheel root.
- **Wheels are portable.** Release builds used `-march=native`, so a wheel
  could stop with "illegal instruction" on another CPU. New option
  `SOFTFLOW_NATIVE_ARCH`: ON for local CMake builds (unchanged), OFF for
  pip / scikit-build-core builds.
- `run_manifest.json` names the `RBC` and `CUSTOM` capsule shapes (they
  were written as `UNKNOWN`); two build warnings removed.
- Automatic checkpoints are written after the step is complete and named
  by the number of completed steps (they were written one step early and
  labelled with the step in progress, so a restart continued one step off).
- Quasi-2D: films raised to `film_min` now make the particle thinner, so
  h1 + b + h2 = H still holds; `film_min` above H/4 (Bretherton films) or
  two films that do not fit in the gap are rejected.
- Parameter checks reject NaN `tau`, `dt <= 0`, zero viscosity or ML
  update intervals and negative output intervals.
- `pysoftflow.ml`: ROC AUC uses mid-ranks for tied scores (new
  `pysoftflow.ml.metrics.roc_auc`).
- `pysoftflow.batch.run_sweep` refuses two points that map to the same run
  folder instead of overwriting one with the other.
- `sim.interaction(...)`: a warning when particle-particle, particle-wall
  and particle-obstacle set different values, since one contact law
  applies to all surfaces.
- Column theory text: the thin-film limit of the free-disc speed is
  24 z / H (was printed as 12 z / H), and 0 <= zeta <= 1 for every column
  (zeta = 1 - U/u_inf is a special case).

### Added
- **Pressure-driven channels**: `use_pressure_bc` with `inlet_pressure` and
  `outlet_pressure` (Python: `fluid(inlet_density=..., outlet_density=...)`)
  give a density inlet and a density outlet; the driving pressure difference
  is (ρ_in − ρ_out)/3. Under vertical gravity both densities follow the
  hydrostatic profile ρ_ref exp(3 g_y (y − y_c)), so a channel at rest stays
  at rest (|u| < 1e-9). Before, these options raised an error.
- `tests/python/test_v201_fixes.py` and a film-limit case in
  `tests/v20/test_quasi2d.cpp`.
- `docs/known_limitations.md`.
- `tests/wheel_smoke.py`: checks an installed copy from outside the
  repository with PYTHONPATH unset (imports both modules, runs the
  quasi-2D Darcy benchmark).
- `.github/workflows/install-check.yml`: on Linux and macOS, builds the
  wheel, installs it and an editable copy into fresh environments, and
  runs the smoke check.
- `tests/verification/test_hydrostatic_open.cpp` (rest state under gravity
  with a pressure or velocity inlet, pressure-driven Poiseuille, velocity
  inlet flow rate and profile) and `test_scalar_positivity.cpp`.

### Changed
- `use_open_boundary` (convective outlet) raises an error: no solver
  implements it, and it was ignored silently. `inlet_pressure` /
  `outlet_pressure` without `use_pressure_bc` still raise an error.

## v2.0

Adds the quasi-2D (Hele-Shaw) mode. With the mode off, results are those
of v1.2.

### Added
- `sim.quasi2d(gap, ...)` (and `Simulation.enable_quasi2d`): gap-averaged
  Brinkman-Hele-Shaw flow with plate friction c_f mu u / H^2 (c_f = 12),
  applied implicitly in the Guo forcing; the 6/5 gap-inertia factor.
- 3D particles in the gap (`particle_type(..., thickness, film,
  film_bottom, film_top, film_model, surface_tension, faces,
  plate_friction)`, `MembraneParams.q2d`): each particle is a lubricated
  column. Footprints are rasterised every step; inside them the plate
  friction is that of the two films, particle forces are 3D forces divided
  by the effective depth D, and the particle moves at H/D times the
  depth-averaged footprint velocity plus the film-leakage slip. Exact
  within lubrication theory for R >> H (free-disc speed, eq. 8 of
  docs/quasi2d.md; limits 3/2 and 0).
- 3D material inputs: shell moduli mapped to the ring ((b + 2R)/D with the
  faces, b/D without; bending b/D), 3D buoyancy, Bretherton films for
  pancake droplets, Coulomb friction against a plate
  (`quasi2d(gravity_normal=...)`, set by `tilted_gravity`).
- `pysoftflow.quasi2d`: lubrication theory (column numbers, free-disc speed,
  dipole strength, mobility, Bretherton film, moduli and bond conversion)
  and the point-dipole theory of confined-particle crystals.
- `validation/v20_thinslab/`: independent D3Q19 TRT solver for full 3D
  thin-slab reference runs, SoftFlow drivers, `run_all.sh`, `analyse.py`.
- `Simulation.footprintCoverage()`; `groups()` adds the column numbers.

### Changed
- The clog monitor baseline, `groups()` (gap, Brinkman length, kappa,
  gap/d, Re_gap) and the manifest (`quasi2d` block) include the mode; the
  2D-cylinder lubrication law is switched off unless
  `keep_2d_lubrication=True`.
- `sim.tilted_gravity(g, tilt_deg, direction)` for tilted cells.
- Particle types without a thickness in quasi-2D mode are treated as
  depth-averaged capsules and print a warning.
- Tests, validation and docs: `tests/v20/test_quasi2d.cpp` (including a
  bit-exact restart of a quasi-2D run), `validation/v20_quasi2d.py`,
  `docs/quasi2d.md`, tutorial 5.

### Fixed
- `AdhesionParams::adhesion_matrix` comment: an empty matrix means no
  capsule-capsule bonds (the Python `sim.adhesion(...)` helper fills it).

## v1.2

Implements the 20 fixes of the clogging code review. Results with adhesion,
friction, MRT, or contacts next to walls and obstacles differ from v1.1.
See `docs/clogging.md` for models, options and tests.

### Added
- Clog monitor (`src/analysis/clog_monitor.*`, `sim.clog_monitor()`):
  throat flux against a particle-free baseline, passages from unwrapped
  centroids, arches between two named surfaces, local packing fraction,
  one declog protocol (body force and/or gravity pulse), event, passage and
  flux logs. A passage criterion handles gravity-driven hoppers (no net
  fluid flux).
- Clogging statistics (`pysoftflow.analysis.clogging`): MLE clogging
  probability with bootstrap CI, discrete KS test of the geometric law,
  lifetime-threshold sensitivity, run summaries rebuilt from the logs.
- Parameter sweeps (`pysoftflow.batch`): grid, process pool, manifest
  `sweep` block, `rebuild_summary`.
- Static friction: Cundall-Strack tangential springs with contact history
  (`static_friction_coeff`, `tangential_stiffness`, `tangential_damping`,
  `friction_model`).
- Obstacle adhesion with ligand sites and occupancy; catch-slip rates for
  wall and obstacle bonds (`wall_k_off_catch`, `wall_k_off_slip`).
- `RngRegistry`: one master seed (`sim.seed()`), one stream per tag; seed 0
  draws and records an entropy seed.
- `sim.groups()`: Re and Ma at channel and throat, compressibility,
  Ca, Damkoehler number, Bell ratio, w/d and effective w/d; also in the
  manifest (`derived`).
- `sim.stability()`: Mach and compressibility limits, abort on NaN, IBM
  renormalisation switch. `fluid(mrt_lambda=...)`,
  `lubrication(obstacle_lubrication=...)`.
- Capsule-obstacle lubrication.
- `pysoftflow.quicklook`: PNG frames, MP4 and GIF without matplotlib.
- Validation scripts (`validation/`) and the plots and movies in
  `docs/media/`; beginner tutorials (`docs/tutorials/`).
- 8 new CTest programs (`tests/v12/`) and Python tests.
- CMake option `SOFTFLOW_STRICT_FP` for portable IEEE floating point.

### Changed
- Adhesion uses receptor and ligand surface densities (`receptor_spacing`,
  `max_bonds_per_receptor`, `max_bonds_per_ligand`); bond numbers no
  longer depend on the membrane mesh. `max_bonds_per_node` is ignored.
- Bonds carry typed anchors (capsule, wall, obstacle) and are tension-only
  by default. Periodic walls have no duplicate site at the seam.
- MRT odd-mode rate follows the TRT magic parameter Lambda = 3/16, so
  bounce-back walls sit at the same place for every tau.
- IBM spreading renormalises the kernel over fluid nodes next to solids and
  is deterministic for any thread count; all force loops use static
  OpenMP schedules.
- Polygon obstacles are real obstacles (contact, lubrication, adhesion,
  interpolated bounce-back, clog-monitor surfaces), numbered in call order.
- Checkpoint version 5: Kelvin-Voigt history, typed bonds, every RNG state,
  contact histories, clog monitor state; restarts are bit-exact. Older
  checkpoints cannot restart adhesion runs.
- `AdhesionModel` requires a seed.
- `Simulation.initialize()` (low-level API) fills an all-True adhesion
  matrix when adhesion is on and no matrix is given.

### Fixed
- The adhesion seed was always 42 (constructor default).
- `-ffast-math` removed every NaN check; the build adds
  `-fno-finite-math-only`, and a non-finite value now writes a checkpoint
  and a dump and stops the run.
- Stale bonds survived a restore from a checkpoint with no bonds.
- `inlet_pressure`, `outlet_pressure` and `use_pressure_bc` were never used
  by a solver; setting them now raises an error.
- Drug-delivery sinks could add a tiny negative amount of mass.
- Warnings for settings that do nothing (e.g. obstacle adhesion with no
  obstacles, a bond capture distance shorter than the contact range).

## v1.1

Results differ from v1.0.

### Fixed
- Immersed boundary: nodal membrane forces are spread with unit weight.
- Velocity-correction forcing is applied to rigid capsules only.
- `gamma_visc` damps deformation, not the motion of the whole capsule.
- Skalak membranes keep their stiffness under strong compression.
- Contact repulsion is continuous at the cutoff and finite at contact.
- Lubrication uses the 2-D cylinder law.
- Curved obstacles: interpolated bounce-back acts on obstacle links only.
- Wall positions used in the cell-free-layer and segregation metrics.

### Changed
- `max_lattice_force` is off by default (it was 0.01).
- Capsule insertion checks the real outlines for overlap, not only radii.

- Example 02 uses a smaller body force, because the capsules are no longer
  slowed by a spurious drag.

### Known issues
- Examples 02 and 05 can print density warnings (10-19 %) where capsules are
  tightly packed. The v1.0 force cap hid these variations.

### Added
- Collision operators accept a local relaxation time (viscosity contrast).
- `tests/validate_physics.py`.

## v1.0

First public release.
