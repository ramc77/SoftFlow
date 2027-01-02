# SoftFlow Python API reference

This is the full reference for the `SoftFlowSimulation` wrapper —
the LAMMPS-style declarative API that drives the C++ engine.

```python
from pysoftflow import SoftFlowSimulation

sim = SoftFlowSimulation()
# … chain configuration calls …
sim.run(50000)
```

## The three modes

| Mode | How to choose it | What it solves | Particles |
|---|---|---|---|
| 2D | `domain(nx, ny)` | D2Q9 plane flow | membrane rings (a cross-section, infinitely long) |
| Quasi-2D | `domain(nx, ny)` + `quasi2d(gap=H)` | gap-averaged flow between two plates | 3D columns with lubricating films, on 2D rings |
| 3D | `domain(nx, ny, nz, dim=3)` | D3Q19 or D3Q27 | triangulated capsules and red cells, rigid spheres and ellipsoids |

The same commands act in every mode, chosen once in `domain()` (as in
LAMMPS's `dimension`). Below, **3D:** marks what differs in 3D. A command
with no 3D version raises `NotAvailableIn3D`: `quasi2d()`, the ML surrogate,
rigid shapes other than spheres and ellipsoids, and the accessors of 2D
engine objects (`core`, `field`, `capsules`, `lbm_solver`, `params`). Commands
that set up a particle or gravity must come **after** `domain(..., dim=3)`.
3D is new in v3.0. See [theory](../theory/README.md) and
[tutorials](../tutorials/README.md).

Every configuration method returns `self`, so calls can chain. The
canonical setup order is:

1. **Geometry**: `domain()` → `boundary()` → `obstacle()` / `polygon_domain()`
2. **Fluid**: `fluid()` → optional `fluid_fill()`, `fluid_phases()`
3. **Forces**: `gravity()` / `body_force()` / `pressure_gradient()` / `moving_wall()`
4. **Coupling**: `coupling()` → optional `ibm()`
5. **Particle types**: `particle_type()` (one per species)
6. **Advanced physics**: `lubrication()`, `adhesion()`, `scalar_transport()`, `scalar_source()`, `viscosity_contrast()`, `metrics()`
7. **Regions & particles**: `region()` → `generate()` / `particle()`
8. **Units (optional)**: `units()`
9. **Output**: `output()`, `thermo()`, `data_output()`, `checkpoint()`
10. **Lifecycle**: `initialize()` (optional) → `warmup()` (optional) → `run()`

`initialize()` is called automatically by `run()` if you skip it.
`warmup()` is only needed for densely packed seedings.

---

## Quick reference

| Category | Method | Purpose |
|---|---|---|
| Geometry | [`domain`](#domain) | Set grid size |
|  | [`backend`](#backend) | Where to run: OpenMP, serial, GPU |
|  | [`boundary`](#boundary) | x / y boundary conditions |
|  | [`obstacle`](#obstacle) | Solid obstacle (circle, rect, polygon) |
|  | [`polygon_domain`](#polygon_domain) | Confine flow to a polygon interior |
| Fluid | [`fluid`](#fluid) | LBM solver, viscosity, collision operator |
|  | [`fluid_fill`](#fluid_fill) | Restrict initial fluid to a region |
|  | [`fluid_phases`](#fluid_phases) | Shan-Chen multiphase |
| Forces | [`gravity`](#gravity) | Gravitational acceleration |
|  | [`body_force`](#body_force) | Constant body force on fluid |
|  | [`pressure_gradient`](#pressure_gradient) | Driving pressure gradient |
|  | [`moving_wall`](#moving_wall) | Couette-flow boundaries |
| Coupling | [`coupling`](#coupling) | Fluid-particle coupling |
|  | [`ibm`](#ibm) | IBM iterations (rigid) and semi-implicit membrane force (3D) |
| Mode | [`quasi2d`](#quasi2d) / [`tilted_gravity`](#tilted_gravity) | Flow between plates |
| Results | [getters](#results) | Fields, particles, capsule shape |
| Other class | [`Simulation`](#the-simulation-class) | Imperative interface |
| Particles | [`particle_type`](#particle_type) | Define a capsule species |
|  | [`region`](#region) | Named rectangular region |
|  | [`generate`](#generate) | Seed N particles into a region |
|  | [`particle`](#particle) | Place one particle at an exact position |
| Interactions | [`interaction`](#interaction) | Pairwise repulsion (LAMMPS-style) |
|  | [`lubrication`](#lubrication) | Close-contact lubrication |
|  | [`adhesion`](#adhesion) | Bell / catch-slip bonds |
| Chemistry | [`scalar_transport`](#scalar_transport) | Advection-diffusion solver |
|  | [`scalar_source`](#scalar_source) | Per-type leaching / Langmuir uptake |
| Free surface | [`enable_free_surface`](#enable_free_surface) | Mass-conserving free surface |
|  | [`set_empty_region`](#set_empty_region) | Mark air region |
| Diagnostics | [`metrics`](#metrics) | Segregation/margination metrics |
|  | [`viscosity_contrast`](#viscosity_contrast) | Spatially-varying tau |
|  | [`dimensionless_numbers`](#dimensionless_numbers) | Re, Ca, Ma report |
| Units | [`units`](#units) | Map lattice ↔ SI |
|  | `to_physical_*` / `to_lattice_*` | Conversion helpers |
| Time | [`timestep`](#timestep) | Set dt (default 1.0) |
| Output | [`output`](#output) | VTK / CSV writer |
|  | [`thermo`](#thermo) | Console reporting |
|  | [`data_output`](#data_output) | CSV trajectory / fields for ML |
|  | [`checkpoint`](#checkpoint) | Periodic checkpoint cadence |
| Lifecycle | [`initialize`](#initialize) | Build the C++ simulation |
|  | [`warmup`](#warmup) | Equilibrate dense suspensions |
|  | [`run`](#run) | Run N steps |
|  | [`step`](#step) | Advance one step |
|  | [`save_checkpoint`](#save_checkpoint) / [`restart`](#restart) | Save/load state |

---

## Geometry

### `domain`

```python
sim.domain(nx: int, ny: int, nz: int | None = None, dim: int | None = None, *,
           dimension: int | None = None, lattice: str | None = None) -> SoftFlowSimulation
```

Set the lattice grid size in lattice units. Must be the **first**
call after creating the simulation.

| Parameter | Type | Description |
|---|---|---|
| `nx` | int | Number of columns (x extent). |
| `ny` | int | Number of rows (y extent). |
| `nz` | int | 3D depth. `dim` defaults to 3 when given. |
| `dim`, `dimension` | int | 2 (default) or 3. |
| `lattice` | str | 3D: `"D3Q19"` (default) or `"D3Q27"`. |

A wall is a layer of solid nodes in every mode, so `n` nodes across a walled
axis hold `n - 2` fluid nodes.

```python
sim.domain(nx=400, ny=80)        # narrow channel
sim.domain(nx=200, ny=200)       # square box
sim.domain(120, 42, 42, dim=3)   # 3D duct
```

---

### `backend`

```python
sim.backend(name: str = "openmp", fallback: str | None = None,
            threads: int | None = None, mpi: bool = False) -> SoftFlowSimulation
```

Where the simulation runs. `"openmp"` (default, all cores) and `"serial"`
(one core, the same bits) run everything. In a SoftFlow built with
`-DSOFTFLOW_ENABLE_KOKKOS=ON`, 3D runs also take `"gpu"` (the fluid on one
NVIDIA or AMD GPU, in a Kokkos build for CUDA or HIP) and `"kokkos"` (the
GPU's kernels on the CPU, for checks). Particles, Shan-Chen, the free surface
and 2D runs stay on the CPU (rigid particles and capsules are coupled on the
device; their mechanics run on the CPU). `mpi=True` (3D, build with
`-DSOFTFLOW_ENABLE_MPI=ON`, start with `mpirun`) splits the fluid over
processes with the same results as one; not yet with scalars, Shan-Chen, the
free surface, data files or a GPU backend (docs/3d/mpi.md). `fallback` names a CPU backend to use, with a
warning, where the chosen one cannot run. `pysoftflow.available_backends()`
lists what this build has. See docs/3d/backends.md.

```python
sim.backend("gpu", fallback="openmp")
```

---

### `boundary`

```python
sim.boundary(x: str = "inlet_outlet", y: str = "wall", capsules: str = "follow", *,
             z: str | None = None) -> SoftFlowSimulation
```

Set boundary conditions on each axis.

| Parameter | Allowed values | Default | Description |
|---|---|---|---|
| `x` | `"periodic"`, `"inlet_outlet"`, `"closed"` | `"inlet_outlet"` | x-direction BC |
| `y` | `"wall"`, `"periodic"`, `"open"` (2D) | `"wall"` | y-direction BC |
| `z` | `"wall"`, `"periodic"` | `"wall"` | 3D only |
| `capsules` | `"follow"`, `"periodic"` | `"follow"` | 2D: `"periodic"` recirculates capsules in x while the fluid is inlet/outlet |

`"closed"` makes all four sides solid walls. `"open"` removes the
y-walls (useful for free surface / dam break).

```python
sim.boundary(x="periodic", y="wall")     # Poiseuille channel
sim.boundary(x="inlet_outlet", y="wall") # driven by inlet velocity
```

---

### `obstacle`

```python
sim.obstacle(shape: str, **kwargs) -> SoftFlowSimulation
```

Add a solid obstacle inside the domain. The fluid sees it as a
no-slip wall (interpolated bounce-back for circles).

| `shape` | Required kwargs | Example |
|---|---|---|
| `"circle"` | `center=(cx, cy)`, `radius=r` | `sim.obstacle("circle", center=(100, 40), radius=8)` |
| `"rect"` | `p1=(x0, y0)`, `p2=(x1, y1)` | `sim.obstacle("rect", p1=(80, 30), p2=(120, 50))` |
| `"polygon"` | `vertices=[(x0,y0), ...]` (≥3) | `sim.obstacle("polygon", vertices=[(0,0),(10,0),(5,8)])` |
| `"sphere"` (3D) | `center=(x, y, z)`, `radius=r` | `sim.obstacle("sphere", center=(40, 20, 20), radius=6)` |
| `"box"` (3D) | `p1=(x0, y0, z0)`, `p2=(x1, y1, z1)` | |
| `"cylinder"` (3D) | `center=(a, b)`, `radius=r`, `axis="z"` | |

**3D:** circles, rectangles and polygons are extruded through z. For any
other geometry use `solid_mask(mask)` with a boolean (nz, ny, nx) array.
3D walls are half-way bounce-back (staircase on curved surfaces).

Call multiple times to build a pillar array, stenosis, etc.

```python
# DLD pillar array
for col in range(8):
    for row in range(4):
        cx = 50 + col * 35
        cy = 40 + (row - 1.5) * 14 + col * 3.5
        sim.obstacle("circle", center=(cx, cy), radius=4.0)
```

---

### `polygon_domain`

```python
sim.polygon_domain(vertices) -> SoftFlowSimulation
```

Confine the flow to the **interior** of a polygon — every lattice
cell outside the polygon is marked SOLID. Used for stenotic vessels,
bifurcations, organ-on-chip geometries.

```python
sim.polygon_domain(vertices=[(0,10),(80,10),(120,5),(180,10),(200,10),
                              (200,30),(180,30),(120,35),(80,30),(0,30)])
```

---

## Fluid

### `fluid`

```python
sim.fluid(
    type: str = "custom",
    method: str = "lbm",
    tau: float | None = None,
    density: float | None = None,
    viscosity: float | None = None,
    inlet_velocity: float | None = None,
    outlet_density: float | None = None,
    inlet_density: float | None = None,
    pressure: float | None = None,
    use_mrt: bool = False,
    collision: str | None = None,
    max_lattice_force: float | None = None,
    mrt_lambda: float | None = None,
    trt_lambda: float | None = None,
) -> SoftFlowSimulation
```

Configure the LBM fluid solver. **Either** `tau` **or** `viscosity`
(not both) — they're related by `tau = 3·ν + 0.5`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `type` | str | `"custom"` | Preset: `"water"`, `"air"`, `"custom"`, `"none"` (no fluid: it is not stepped, the particles move dry as with `coupling("none")`, with no buoyancy). |
| `tau` | float | from preset | BGK relaxation time. |
| `density` | float | from preset | Initial fluid density ρ₀ (lattice). |
| `viscosity` | float | derived from `tau` | Kinematic ν (lattice). |
| `inlet_velocity` | float | None | Inlet u for `inlet_outlet` BC. |
| `outlet_density` | float | None | Outlet ρ for `inlet_outlet` BC. |
| `inlet_density` | float | None | Density (pressure) inlet instead of a velocity inlet. |
| `collision` | str | 2D `"bgk"`, 3D `"trt"` | 2D: `"bgk"`, `"mrt"`, `"regularized"`. 3D: also `"trt"`. |
| `mrt_lambda`, `trt_lambda` | float | 3/16 | Magic parameter of the odd modes (wall position independent of tau). |
| `max_lattice_force` | float | 0 (off) | Optional per-cell force cap. A cap that is reached changes the physics. |

```python
sim.fluid(tau=0.8)
sim.fluid(tau=0.7, collision="regularized", max_lattice_force=0.04)
sim.fluid(viscosity=1e-3, inlet_velocity=0.02)
```

**Stability cheat sheet:**
- `tau ≥ 0.6` recommended (BGK becomes unstable below ~0.55).
- `u_max ≤ 0.1` for `Ma < 0.17` (LBM compressibility).
- `regularized` collision is more stable than `bgk` at `tau` close to 0.5.

---

### `fluid_fill`

```python
sim.fluid_fill(mode: str = "all", name: str | None = None) -> SoftFlowSimulation
```

(3D: the same, with z.) Restrict where the initial fluid is placed. Default fills the whole
domain. `"region"` turns on the free surface (`enable_free_surface()`) with
liquid in the named region and gas outside it, for dam-break and
partial-fill setups, in 2D and 3D. A node is in the region when
x0 <= x < x1 (and the same for y, z).

```python
sim.region("reservoir", x=(0, 100), y=(0, 60))
sim.fluid_fill(mode="region", name="reservoir")
```

---

### `fluid_phases`

```python
sim.fluid_phases(
    n: int = 1, G: float = -1.0, eos: str = "carnahan_starling",
    T: float = 0.06, a: float = 1.0, b: float = 4.0, R: float = 1.0,
) -> SoftFlowSimulation
```

Configure single-phase (default) or **Shan-Chen two-phase** fluid.
Two-phase enables droplet/bubble dynamics with a diffuse interface a few
nodes wide. **3D:** start a droplet with `initial_density()`.

```python
sim.fluid_phases(n=2, G=-5.5, eos="carnahan_starling")
```

---

## Forces

### `gravity`

```python
sim.gravity(gx: float = 0.0, gy: float = 0.0, apply_to: str = "all", *, gz: float = 0.0)
```

Gravitational acceleration in lattice units. With non-unit capsule
density, applies buoyancy `F = (ρ_cap − ρ_fluid) · A · g`.

| `apply_to` | Effect |
|---|---|
| `"fluid"` | Density-weighted body force on fluid only (`F = ρ·g`). |
| `"capsules"` | Buoyancy on capsules only. |
| `"all"` | Both (default). |

`"particles"` is the same as `"capsules"`. **3D:** buoyancy is
(ρ_p − ρ_fluid) V_p g; `gz` is the third component.

```python
sim.gravity(gy=-1e-4, apply_to="all")    # dam break
sim.gravity(gy=-5e-6, apply_to="capsules") # sedimentation
```

---

### `body_force`

```python
sim.body_force(fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> SoftFlowSimulation
```

Constant uniform body force on the fluid (NOT density-weighted —
unlike `gravity`). The standard way to drive flow in a periodic
channel (Poiseuille).

```python
sim.body_force(fx=5e-6, fy=0)    # rightward Poiseuille drive
```

For a given target centerline velocity `U`, channel height `H`, and
viscosity `ν`: `fx = 8·ν·U / H²`.

---

### `pressure_gradient`

```python
sim.pressure_gradient(dp_dx: float = 0.0, dp_dy: float = 0.0, dp_dz: float = 0.0) -> SoftFlowSimulation
```

Specify a pressure gradient; internally converted to an equivalent
body force `F = −∇p / (ρ·cs²)`.

---

### `moving_wall`

```python
sim.moving_wall(top_velocity: float = 0.0, bottom_velocity: float = 0.0) -> SoftFlowSimulation
```

Couette-style moving walls. Use with `boundary(y="wall")` and zero
body force for plane Couette shear.

```python
sim.moving_wall(top_velocity=0.01, bottom_velocity=-0.01)
```

### `wall_velocity`

```python
sim.wall_velocity(face: str, velocity) -> SoftFlowSimulation
```

Velocity of one wall, tangential to it. 2D: `face` `"y-"` or `"y+"`,
`velocity=(u, 0)`. 3D: `"x-"`, `"x+"`, `"y-"`, `"y+"`, `"z-"`, `"z+"`, with
three components.

### `rheology`

```python
sim.rheology(model="newtonian", *, K=0.1, n=0.5, nu_0=0.1667, nu_inf=0.0033,
             lam=3.313, tau_min=0.505, tau_max=2.0) -> SoftFlowSimulation
```

`"power_law"`: ν = K γ̇^(n−1). `"carreau"`: ν = ν∞ + (ν0 − ν∞)(1 + (λγ̇)²)^((n−1)/2).
`tau_min` and `tau_max` bound the local relaxation time. All modes.

### `inlet_profile`, `initial_density`, `solid_mask` (3D only)

| Call | Argument |
|---|---|
| `inlet_profile(u)` | Inlet velocity per node: (nz, ny) for u_x or (3, nz, ny) |
| `initial_density(rho)` | Array (nz, ny, nx) or a function `rho(x, y, z)` |
| `solid_mask(mask)` | Boolean (nz, ny, nx); added to the obstacles |

---

## Coupling

### `coupling`

```python
sim.coupling(method: str = "ibm", mode: str = "two_way",
             delta_function: str = "peskin_4pt", drag: float = 1.0) -> SoftFlowSimulation
```

Configure how the fluid talks to the particles.

| Parameter | Allowed | Default | Description |
|---|---|---|---|
| `method` | `"ibm"`, `"none"` | `"ibm"` | `"none"`: the particles move dry (below); the fluid still runs, without them. |
| `mode` | `"two_way"`, `"one_way"` | `"two_way"` | `"one_way"`: the fluid carries the particles and feels nothing from them (deformable capsules move with the fluid as tracers, rigid particles at the rigid-body fit of the fluid velocity at their nodes). |
| `delta_function` | `"peskin_4pt"` | `"peskin_4pt"` | IBM regularised delta. |
| `drag` | > 0 | `1.0` | Dry particles (`method="none"` or `fluid(type="none")`): a node moves at F / (drag l), l its perimeter share (2D) or area share (3D); a rigid particle at U = F / (drag L), Omega = J^-1 T / drag. |

The same in 2D and 3D.

---

### `ibm`

```python
sim.ibm(iterations: int | None = None, membrane_iterations: int = 0,
        membrane_relaxation: float = 0.5,
        capsule_retraction: float | "auto" = 0.0) -> SoftFlowSimulation
```

| Parameter | Meaning |
|---|---|
| `iterations` | Constraint-forcing passes for **rigid** particles (Luo et al. 2007). A bare `ibm()` means 2. In a 3D run without `ibm()` the engine uses 3. 2D: keep 1 if you have deformable capsules (more passes act as a drag on them). |
| `membrane_iterations` | **3D only.** 0 (default): explicit membrane force. k > 0: k passes of the semi-implicit force, for stiff membranes (large `G_s` or Skalak `C_skalak`) that make a run diverge. 4 is a good start; about 44% more time in a dense case. |
| `membrane_relaxation` | Share of each pass's correction taken, in (0, 1]. |
| `capsule_retraction` | **3D only, experimental.** Distance (lattice units) of the fluid markers inside the membrane. 0 (default): on it. `"auto"`: about 0.7, so that a spherical capsule has the drag of its own radius. Lowers the excess flow resistance of coarse red cells; does not improve the deformation in shear. Thin cells lose volume faster with it, so set a volume stiffness (`k_area`) too. |

```python
sim.ibm(iterations=2)                 # rigid particles
sim.ibm(membrane_iterations=4)        # 3D, stiff membranes
sim.ibm(membrane_iterations=4, capsule_retraction="auto")   # 3D, red cells in a tube
```

A 3D capsule run stops with `RuntimeError` when a vertex would move more than
one lattice spacing in a step. See [the theory](../theory/3d.md#membrane-coupling).

---

## Particle types

### `particle_type`

```python
sim.particle_type(
    name: str,
    model: str = "hookean",
    k_stretch: float = 0.1,
    G_s: float | None = None,
    C_skalak: float = 10.0,
    C_yeoh: float = 1/30,
    k_bend: float = 0.005,
    k_area: float = 0.5,
    k_perimeter: float = 0.1,
    gamma_visc: float = 0.01,
    eta_membrane: float | None = None,
    use_helfrich: bool = False,
    kappa_0: float = 0.0,
    viscosity_ratio: float = 1.0,
    wlc_L_max_ratio: float = 2.2,
    wlc_kBT_p: float = 0.0,
    wlc_k_pow: float = 0.0,
    density: float = 1.0,
    shape: str = "circle",
    aspect_ratio: float = 1.0,
    indent_depth: float = 0.4,
    is_rigid: bool = False,
    outline=None,
    thickness: float | None = None,      # quasi-2D, see below
    film: float | None = None,
    film_bottom: float | None = None,
    film_top: float | None = None,
    film_model: str = "fixed",
    surface_tension: float = 0.0,
    film_min: float = 0.02,
    faces: bool = True,
    plate_friction: float = 0.0,
    mesh: str | None = None,             # 3D
) -> SoftFlowSimulation
```

Define a named capsule species and its membrane mechanics. Call once
per species *before* `generate()`. The species `name` is used later
when generating particles or attaching scalar sources.

#### Membrane models

| `model` | Constitutive law | Best for |
|---|---|---|
| `"hookean"` | Linear springs | Generic soft particle, smoke tests |
| `"neo_hookean"` | Barthes-Biesel hyperelastic | Polymer membranes |
| `"skalak"` | Area-dilatation resistant (Skalak 1973) | Red blood cells |
| `"wlc"` | Worm-Like Chain (Fedosov et al. 2010) | Cytoskeletal networks |

#### Common parameters

| Parameter | Used by | Description |
|---|---|---|
| `k_stretch` | hookean | Stretching stiffness (linear spring). |
| `G_s` | neo_hookean, skalak, wlc | Surface shear modulus. |
| `C_skalak` | skalak | Area-dilatation parameter C. |
| `k_bend` | all | Bending stiffness. |
| `k_area` | all | Area conservation. |
| `k_perimeter` | all | Perimeter conservation. |
| `gamma_visc` | all | Damping of the deformation velocity (no net drag). |
| `eta_membrane` | all | Kelvin-Voigt strain-rate damping. |
| `density` | all | Capsule density (1.0 = neutrally buoyant). |

```python
# RBC-like (soft, area-conserving)
sim.particle_type("rbc",
    model="skalak", G_s=0.03, C_skalak=10.0,
    k_bend=0.003, k_area=0.5, k_perimeter=0.05)

# Tumor cell-like (stiffer)
sim.particle_type("tumor",
    model="skalak", G_s=0.3, C_skalak=10.0,
    k_bend=0.02, k_area=1.0, k_perimeter=0.1)

# Sedimenting denser particle
sim.particle_type("dense_bead",
    model="hookean", k_stretch=0.5,
    density=1.5)
```

#### 3D particle types

| Input | 3D meaning |
|---|---|
| `model` | `"neo_hookean"`, `"skalak"`, `"yeoh"` (`C_yeoh`), `"wlc"` (spring network calibrated from `G_s`), `"hookean"` (`k_stretch` is the shear modulus) |
| `k_bend`, `k_area`, `k_perimeter` | Bending modulus; penalties on enclosed volume and surface area. **Default 0 in 3D** |
| `shape` | `"sphere"`, `"ellipsoid"` with `aspect_ratio` a or (a, b), `"rbc"` (biconcave; `radius` is the cell radius), or `mesh="file.obj"` |
| `eta_membrane` | Membrane surface shear viscosity; default 0 |
| `viscosity_ratio` | Inner / outer viscosity; needs `viscosity_contrast()` |
| `density` | Capsule: any > 0. Rigid: >= 0.3 |
| `is_rigid=True` | A rigid sphere or ellipsoid, two-way coupled (2D rigid rings are passive tracers) |

`gamma_visc`, `use_helfrich`, `kappa_0`, `indent_depth` and `outline` are 2D
only.

#### Quasi-2D particle types

`thickness` b turns on the 3D column model; then the moduli and `density` are
3D values. `film` (both) or `film_bottom` / `film_top` give the films
(h1 + b + h2 = gap). See [quasi2d.md](../quasi2d.md).

---

## Regions & particle generation

### `region`

```python
sim.region(name: str, x: tuple[float, float] = None,
           y: tuple[float, float] = None,
           z: tuple[float, float] = None) -> SoftFlowSimulation
```

Define a named rectangular region. Used as a target for `generate()`
and `fluid_fill()`. Coordinates default to the whole domain.

```python
sim.region("inlet", x=(5, 50), y=(8, 72))
sim.region("downstream", x=(300, 380), y=(0, 80))
```

---

### `generate`

```python
sim.generate(
    type_name: str,
    count: int,
    region: str,
    radius: float | tuple[float, float] = 5.0,
    num_nodes: int | None = None,
    method: str = "random",
    spacing: float | None = None,
    velocity: tuple[float, float] = (0.0, 0.0),
    seed: int = 12345,
    min_gap: float = 1.0,
    packing: str = "hex",
    jitter: float = 0.0,
    volume_fraction: float | None = None,
) -> SoftFlowSimulation
```

Generate `count` particles of the named type into a region.

| Parameter | Description |
|---|---|
| `type_name` | Must match a previous `particle_type(name=...)`. |
| `count` | Number to attempt to place. |
| `region` | Named region from `region()`. |
| `radius` | Float for fixed; `(rmin, rmax)` for polydisperse. |
| `num_nodes` | Membrane nodes per capsule (auto if `None` — gives `ds≈0.75·dx`). |
| `method` | `"fill"` (close packing; best for dense fills, `packing="hex"` or `"square"`, optional `jitter`), `"random"` (RSA), `"hexagonal"`, or `"lattice"`. |
| `spacing` | Required for `"lattice"`; default for `"hexagonal"`. |
| `velocity` | Initial velocity per particle. |
| `seed` | RNG seed (reproducible). |
| `min_gap` | Minimum surface-to-surface gap in lattice units. |
| `volume_fraction` | 3D: give `count=None` and this (e.g. a haematocrit) to set the count. |

**3D:** enclosing spheres keep `min_gap` apart; red cells and ellipsoids get
random orientations; `"fill"` uses an FCC or cubic lattice. A warning reports
how many were placed if fewer than asked.

```python
# Random monodisperse
sim.generate("rbc", count=40, region="inlet",
             radius=3.0, method="random", seed=42, min_gap=1.5)

# Polydisperse with size range
sim.generate("rbc", count=60, region="all",
             radius=(2.0, 4.0), method="random", seed=11)

# Dense hexagonal pack
sim.generate("tumor", count=80, region="cluster",
             radius=2.5, method="hexagonal")
```

**RSA jamming.** Random placement saturates around φ ≈ 0.55 in 2D.
If `count` exceeds that, late placements will fail (you'll see
`Placed 0/1 capsules (500 attempts)`). Lower `min_gap`, enlarge the
region, or switch to `"hexagonal"`.

---

### `particle`

```python
sim.particle(type_name: str, center: tuple[float, float],
             radius: float = 5.0, num_nodes: int | None = None,
             velocity: tuple[float, float] = (0.0, 0.0), *,
             fixed: bool = False, orientation=None) -> SoftFlowSimulation
```

Place a single capsule at an exact position. Useful for tests and
single-capsule benchmarks (tank-treading, parachute shape).

```python
sim.particle("rbc", center=(100, 40), radius=5.0)
```

**3D:** `center` and `velocity` take three components. `fixed=True` holds a
rigid sphere and measures the force on it. `orientation` is the first body
axis or a 3x3 rotation matrix (ellipsoids). `num_nodes` picks the icosphere
with the nearest vertex count (12, 42, 162, 642, 2562, ...).

---

## Pairwise interactions

### `interaction`

```python
sim.interaction(pair: str, style: str = "morse", **kwargs) -> SoftFlowSimulation
```

Define LAMMPS-style pairwise repulsion.

| `pair` | Between |
|---|---|
| `"particle-particle"` | Capsule ↔ capsule |
| `"particle-wall"` | Capsule ↔ channel wall |
| `"particle-obstacle"` | Capsule ↔ obstacle |

For `style="morse"`, supply `epsilon`, `sigma`, `r_cut`, `power`.
`style="dem"` adds `damping_normal` and `friction_coeff` (see the friction
keywords under [v1.2 additions](#v12-additions)).

**3D:** `epsilon` is a pressure (force per membrane area), not a force per
node; defaults epsilon 1e-3, sigma 1, r_cut 1.5, power 4. One contact law
applies to all pairs.

```python
sim.interaction("particle-particle", style="morse",
                epsilon=0.01, sigma=2.0, r_cut=4.0, power=2)
```

---

### `lubrication`

```python
sim.lubrication(enabled: bool = True, h_threshold: float | None = None,
                h_min: float = 0.1, obstacle_lubrication: bool = True,
                xi_max: float | None = None) -> SoftFlowSimulation
```

Sub-grid lubrication correction for close (h < `h_threshold`)
capsule pairs. Prevents unphysical overlap when the LBM grid is too
coarse to resolve the squeeze film.

```python
sim.lubrication(enabled=True, h_threshold=1.5, h_min=0.1)
```

`h_threshold` defaults to 1.5 in 2D and 1.0 in 3D. `xi_max` (3D, default 20)
caps the capsule friction coefficient.

---

### `adhesion`

```python
sim.adhesion(
    enabled: bool = True,
    k_on: float = 0.001, k_off: float = 0.01,
    k_bond: float = 0.05, d_bond: float = 2.0,
    F_crit: float = 0.01, max_bonds_per_node: int = 3,
    wall_adhesion: bool = False,
    wall_k_on: float = 0.001, wall_k_off: float = 0.01,
    wall_k_bond: float = 0.05,
    bond_model: str = "bell",
    k_off_catch: float = 0.05, F_catch: float = 0.02,
    k_off_slip: float = 0.001, F_slip: float = 0.01,
    wall_receptor_spacing: float = 2.0,
    adhesion_matrix=None,
) -> SoftFlowSimulation
```

Reversible force-dependent bonds between membrane nodes.

#### Bond models

- **Bell model** (default): pure slip bond. Force always weakens the
  bond. `k_off(F) = k_off · exp(F/F_crit)`.
- **Catch-slip** (Thomas et al. 2008): biphasic. Low force
  *strengthens* the bond; high force breaks it. Biological examples:
  P-selectin/PSGL-1, FimH/mannose.
  `k_off(F) = k_off_catch·exp(−F/F_catch) + k_off_slip·exp(F/F_slip)`.

| Key parameter | Description |
|---|---|
| `k_on` | Bond formation rate. |
| `k_off` | Spontaneous dissociation (Bell). |
| `k_bond` | Spring stiffness of an active bond. |
| `d_bond` | Maximum distance for new bond formation. |
| `F_crit` | Bell-model critical force. |
| `max_bonds_per_node` | Cap on simultaneous bonds per node. |
| `bond_model` | `"bell"` or `"catch_slip"`. |
| `wall_adhesion` | Enable capsule-wall bonds. |
| `adhesion_matrix` | N×N bool matrix of which pairs can bond (None = all-pairs True). |

```python
# Simple homophilic adhesion (Bell)
sim.adhesion(enabled=True, k_on=0.05, k_off=0.001,
             k_bond=0.05, d_bond=2.0, F_crit=0.01,
             max_bonds_per_node=3, bond_model="bell")

# Catch-slip bonds (CTC cluster paper, Aceto 2014)
sim.adhesion(enabled=True, bond_model="catch_slip",
             k_on=0.05, k_off_catch=0.05, F_catch=0.02,
             k_off_slip=0.001, F_slip=0.01,
             k_bond=0.05, d_bond=6.0)
```

---

## Chemistry

### `scalar_transport`

```python
sim.scalar_transport(
    enabled: bool = True,
    diffusivity: float = 0.01,
    n_species: int = 1,
    initial_concentration: float = 0.0,
    inlet_concentration: float | None = None,
    periodic_y: bool = False,
) -> SoftFlowSimulation
```

Enable the advection-diffusion solver (3D: D3Q7; per-species lists allowed). Concentration is advected by
the LBM velocity field and diffuses with `D = diffusivity`.

```python
sim.scalar_transport(enabled=True, diffusivity=0.05,
                     n_species=1, initial_concentration=0.0,
                     inlet_concentration=1.0)
```

Stability: `D ≤ 1/6` (or the equivalent CFL). In 3D the scalar uses the
fluid's boundaries, and source rates are per unit area (2D: per node).

---

### `scalar_source`

```python
sim.scalar_source(
    type_name: str,
    release_rate: float = 0.0,
    absorption_rate: float = 0.0,
    k_leach: float = 0.0, C_eq: float = 0.0, M_p_initial: float = 0.0,
    k_adsorb: float = 0.0, k_desorb: float = 0.0, Gamma_max: float = 1.0,
) -> SoftFlowSimulation
```

Attach a chemical source / sink to a particle type. Three coexisting
mechanisms:

| Mechanism | Activate by | Effect |
|---|---|---|
| Constant rate | `release_rate>0` or `absorption_rate>0` | Per-node constant flux. |
| Fick leaching | `k_leach>0` | `J = k_leach·(C_eq − C_surface)`; finite payload via `M_p_initial`. |
| Langmuir adsorption | `k_adsorb>0` and/or `k_desorb>0` | Surface coverage Γ with saturation `Γ_max`. |

```python
# Microplastic that leaches a contaminant
sim.scalar_source("mp", k_leach=0.005, C_eq=1.0, M_p_initial=100.0)

# RBC that adsorbs a biomarker
sim.scalar_source("rbc", k_adsorb=0.01, k_desorb=0.001, Gamma_max=1.0)
```

---

### `viscosity_contrast`

```python
sim.viscosity_contrast(enabled: bool = True, update_interval: int = 10) -> SoftFlowSimulation
```

Use a different `tau` inside vs outside capsules
(`τ_in = 3·λ·ν_out + 0.5`, with λ from each type's `viscosity_ratio`).
Adds a per-step ray-cast cost; refresh every `update_interval` steps.

```python
sim.particle_type("rbc", model="skalak", G_s=0.06, viscosity_ratio=5.0)
sim.viscosity_contrast(enabled=True, update_interval=10)
```

---

## Free-surface flow

### `enable_free_surface`

```python
sim.enable_free_surface(rho_atm: float = 1.0, threshold: float = 0.002) -> SoftFlowSimulation
```

Mass-conserving free surface (Koerner et al., J. Stat. Phys. 2005,
doi:10.1007/s10955-005-8879-8), in 2D and 3D: gas, interface and liquid
nodes. Interface nodes exchange mass through the populations crossing each
link and turn liquid when full or gas when empty, `threshold` past
(kappa). The gas is at rest at `rho_atm`. `liquid_mass()` (conserved to
round-off) and `fill_fraction()` give the state. Checkpoints keep the free
surface in 3D only.

### `set_empty_region`

```python
sim.set_empty_region(x: tuple, y: tuple, z: tuple | None = None) -> SoftFlowSimulation
```

Mark a rectangular region as initially empty (air). Call after
`enable_free_surface()`.

```python
sim.enable_free_surface(rho_atm=1.0, threshold=0.002)
sim.set_empty_region(x=(100, 200), y=(0, 60))   # air column
sim.gravity(gy=-1e-4)
```

---

## Diagnostics

### `metrics`

```python
sim.metrics(interval: int = 5000) -> SoftFlowSimulation
```

Enable in-situ segregation diagnostics: margination, mixing entropy,
cell-free-layer thickness, RDF, deformation. Results accessed via
`sim.get_segregation_results()`.

### `dimensionless_numbers`

```python
result = sim.dimensionless_numbers() -> dict
```

Prints Re, Ma, Ca (per particle type), and physical-unit equivalents
if `units()` was set. Returns the same values as a dict.

---

## Results

| Call | Returns | Modes |
|---|---|---|
| `fluid_velocity()` | (2, ny, nx); 3D (3, nz, ny, nx) | all |
| `fluid_density()` | (ny, nx); 3D (nz, ny, nx) | all |
| `particle_positions()` | (N, 2); 3D (N, 3) | all |
| `particle_velocities()`, `particle_forces()` | (N, 3); a free capsule's force is 0 | 3D |
| `particle_angular_velocities()`, `particle_orientations()` | (N, 3) | 3D |
| `capsule_deformation(plane="xy")` | [D, inclination] per capsule | 3D |
| `capsule_volumes()` | volume / rest volume | 3D |
| `capsule_vertices(i)`, `capsule_faces(i)` | mesh of capsule i | 3D |
| `fluid_pressure()`, `shear_rate()` | (nz, ny, nx) | 3D |
| `total_mass()`, `mass_flux(x)` | scalar | 3D |
| `write_vtk(path)` | writes a `.vti` now | 3D |
| `get_scalar_exchange()` | released, absorbed, reservoir, adsorbed per particle | 3D |
| `liquid_mass()`, `fill_fraction()` | free surface | all |
| `info()` | text summary | all |

---

## Units and conversion

### `units`

```python
sim.units(
    dx: float | None = None,
    dt_phys: float | None = None,
    rho_phys: float | None = None,
    length_ref: float | None = None,
    velocity_ref: float | None = None,
) -> SoftFlowSimulation
```

Map lattice units to SI. Pick **one** method:

- **Direct scales**: `sim.units(dx=0.5e-6, dt_phys=1e-7, rho_phys=1000)`
- **Reference length + velocity**: `sim.units(length_ref=10e-6, velocity_ref=1e-3, rho_phys=1000)`

After `units()`, these helpers become available:

```python
sim.to_physical_length(L_lattice)       # → metres
sim.to_physical_time(steps)             # → seconds
sim.to_physical_velocity(u_lattice)     # → m/s
sim.to_physical_force(F_lattice)        # → N/m^3
sim.to_physical_viscosity(nu_lattice)   # → m^2/s
sim.to_lattice_length(L_phys)
sim.to_lattice_velocity(u_phys)
```

---

## Time

### `timestep`

```python
sim.timestep(dt: float = 1.0) -> SoftFlowSimulation
```

Set the lattice timestep. In LBM dt is essentially fixed at 1.0;
this is kept for backward compatibility.

---

## Output

### `output`

```python
sim.output(format: str = "vtk", directory: str = "output",
           interval: int = 100) -> SoftFlowSimulation
```

Add an output writer. Can be called multiple times for different
formats / directories.

| `format` | Files written |
|---|---|
| `"vtk"` | `fluid/*.vti`, `particles/*.vtp`, `*.pvd` time-series — open in ParaView. |
| `"vtk_legacy"` | Legacy `.vtk` ASCII files. |
| `"csv"` | Per-step CSV snapshots. |

```python
sim.output(format="vtk", directory="output/run01", interval=200)
```

---

### `thermo`

```python
sim.thermo(interval: int = 1000) -> SoftFlowSimulation
```

Print a one-line per-step status (step, %, u_max, deformation, ETA)
every `interval` steps. LAMMPS-style.

---

### `data_output`

```python
sim.data_output(
    enabled: bool = True,
    interval: int = 0,
    trajectory: bool = True,
    timeseries: bool = True,
    positions: bool = True,
    bonds: bool = True,
    node_positions: bool = False,
    velocity_field: bool = False,
    format: str = "csv",
    directory: str | None = None,
) -> SoftFlowSimulation
```

Write incremental CSV files for downstream ML / analysis. `interval=0`
inherits the thermo interval. **Warning:** `node_positions` and
`velocity_field` produce large files.

```python
sim.data_output(trajectory=True, node_positions=False,
                velocity_field=False, interval=2000)
```

Files written (in the VTK output dir unless `directory` is set):
`trajectory.csv`, `timeseries.csv`, `bond_timeseries.csv`,
`concentration_timeseries.csv`, `nodes_########.csv`,
`field_########.csv`. **3D:** the same files with x, y, z columns.

---

### `checkpoint`

```python
sim.checkpoint(interval: int = 10000) -> SoftFlowSimulation
```

Enable periodic binary checkpoint dumps (full simulation state). The
files are written to the VTK output directory and named
`checkpoint_<step>.sfck`. See `save_checkpoint` / `restart` below for
manual control.

---

## Simulation lifecycle

### `initialize`

```python
sim.initialize() -> SoftFlowSimulation
```

Build the C++ `Simulation` from the declared configuration. Called
automatically by `run()`. Call it manually if you need access to
`sim.core` (the underlying C++ object) before running, e.g. to set
a step callback:

```python
sim.initialize()
sim.core.setStepCallback(my_callback)
sim.run(50000)
```

---

### `step`

```python
sim.step() -> None
```

Advance one timestep. Useful inside custom Python loops; `run()` is
preferred for normal use because it handles all the I/O and reporting.

---

### `warmup`

```python
sim.warmup(steps: int = 2000, ramp_steps: int = 1000) -> None
```

Two-phase equilibration for densely packed seedings:

1. **Phase 1 (`steps`):** zero body force, no inlet velocity.
   Repulsion + membrane forces relax overlapping capsules.
2. **Phase 2 (`ramp_steps`):** linearly ramp the body force / inlet
   velocity from 0 to its configured target.

```python
sim.warmup(steps=2000, ramp_steps=1000)
sim.run(50000)
```

---

### `run`

```python
sim.run(num_steps: int) -> None
```

Run `num_steps` timesteps with all configured output. This is the
normal entry point.

```python
sim = SoftFlowSimulation()
sim.domain(nx=400, ny=80)
sim.boundary(x="periodic", y="wall")
sim.fluid(tau=0.8)
sim.body_force(fx=5e-6, fy=0)
sim.particle_type("rbc", model="skalak", G_s=0.06)
sim.region("all", x=(10, 390), y=(10, 70))
sim.generate("rbc", count=20, region="all", radius=5.0)
sim.output(format="vtk", directory="out", interval=1000)
sim.thermo(interval=1000)
sim.run(50000)
```

---

### `save_checkpoint` / `restart`

```python
sim.save_checkpoint(filename: str | None = None) -> str
sim.restart(filename: str) -> None
```

Save and restore full simulation state (LBM distributions, capsule
positions/velocities, adhesion bonds, step counter).

```python
# Run 1: save
sim.run(50000)
sim.save_checkpoint("ckpt_50k.sfck")

# Run 2 (later, fresh process): restart and continue
sim2 = SoftFlowSimulation()
sim2.domain(nx=400, ny=100)             # same setup as before
# ... (all the same configuration calls) ...
sim2.restart("ckpt_50k.sfck")
sim2.run(50000)                          # continues from step 50000
```

---

## Property accessors

After `initialize()` or `run()`, the underlying C++ object is
exposed for advanced use:

| Property | Returns |
|---|---|
| `sim.core` | The C++ `Simulation` object (full power). |
| `sim.field` | LBM lattice field (densities, velocities). |
| `sim.capsules` | Capsule system. |
| `sim.lbm_solver` | LBM solver. |
| `sim.params` | Resolved parameter struct. |
| `sim.current_step` | Current timestep number. |
| `sim.nx`, `sim.ny` | Domain dimensions. |

```python
sim.initialize()
sim.core.setStepCallback(my_callback)      # called every step

# After run:
print("Final step:", sim.current_step)
u = sim.field.velocity()                   # numpy array (NY, NX, 2)
```

#### Result extraction

```python
sim.get_segregation_results()    # margination, mixing entropy, etc.
sim.get_concentration(species=0) # scalar field as numpy array
sim.get_adhesion_bonds()         # list of active bonds
```

---

## Common patterns

### Periodic Poiseuille channel with RBCs

```python
sim = SoftFlowSimulation()
sim.domain(nx=400, ny=80)
sim.boundary(x="periodic", y="wall")
sim.fluid(tau=0.8, collision="regularized")
sim.body_force(fx=3e-5, fy=0)
sim.coupling(method="ibm", mode="two_way")
sim.ibm(iterations=2)
sim.particle_type("rbc", model="skalak", G_s=0.06)
sim.region("seed", x=(20, 380), y=(8, 72))
sim.generate("rbc", count=30, region="seed", radius=3.0,
             method="random", seed=42, min_gap=1.5)
sim.output(format="vtk", directory="out", interval=500)
sim.thermo(interval=500)
sim.run(50000)
```

### Inlet-outlet channel with an obstacle

```python
sim = SoftFlowSimulation()
sim.domain(nx=600, ny=120)
sim.boundary(x="inlet_outlet", y="wall")
sim.fluid(tau=0.7, inlet_velocity=0.02, outlet_density=1.0)
sim.obstacle("circle", center=(200, 60), radius=15)
sim.particle_type("bead", model="hookean", k_stretch=0.5)
sim.region("inlet_band", x=(10, 50), y=(20, 100))
sim.generate("bead", count=40, region="inlet_band", radius=3.0)
sim.output(format="vtk", directory="out_obstacle", interval=200)
sim.run(20000)
```

### Two species with catch-slip adhesion (CTC clusters)

```python
sim = SoftFlowSimulation()
sim.domain(nx=400, ny=80)
sim.boundary(x="periodic", y="wall")
sim.fluid(tau=0.7, max_lattice_force=0.04, collision="regularized")
sim.body_force(fx=2e-5, fy=0)
sim.ibm(iterations=2)
sim.lubrication(enabled=True)

sim.particle_type("ctc", model="skalak", G_s=0.06,
                   k_bend=0.01, k_area=0.5, k_perimeter=0.075)

sim.adhesion(enabled=True, bond_model="catch_slip",
             k_on=0.05, k_off_catch=0.05, F_catch=0.02,
             k_off_slip=0.001, F_slip=0.01,
             k_bond=0.05, d_bond=6.0, max_bonds_per_node=3)

sim.region("seed", x=(20, 380), y=(8, 72))
sim.generate("ctc", count=9, region="seed",
             radius=4.0, method="hexagonal", seed=11)

sim.output(format="vtk", directory="out_ctc", interval=200)
sim.warmup(steps=1000, ramp_steps=1000)
sim.run(30000)
```

### Stenotic vessel with leaching microplastics

```python
sim = SoftFlowSimulation()
sim.domain(nx=600, ny=80)
sim.boundary(x="periodic", y="wall")
sim.fluid(tau=0.7, collision="regularized", max_lattice_force=0.04)
sim.body_force(fx=2e-5, fy=0)
sim.ibm(iterations=2)

# Stenosis (narrowing) — confine flow to a constricted region
sim.polygon_domain(vertices=[
    (0, 10), (250, 10), (300, 25), (350, 10), (600, 10),
    (600, 70), (350, 70), (300, 55), (250, 70), (0, 70),
])

sim.particle_type("mp",  model="skalak", G_s=0.1, density=1.05)
sim.particle_type("rbc", model="skalak", G_s=0.03)

sim.scalar_transport(enabled=True, diffusivity=0.05,
                     initial_concentration=0.0)
sim.scalar_source("mp", k_leach=0.005, C_eq=1.0, M_p_initial=100.0)
sim.scalar_source("rbc", k_adsorb=0.01, k_desorb=0.001)

sim.region("seed_rbc", x=(10, 240), y=(15, 65))
sim.region("seed_mp",  x=(10, 240), y=(15, 65))
sim.generate("rbc", count=30, region="seed_rbc", radius=3.0, seed=42)
sim.generate("mp",  count=5,  region="seed_mp",  radius=2.0, seed=43)

sim.output(format="vtk", directory="out_steno", interval=500)
sim.thermo(interval=500)
sim.warmup(steps=500, ramp_steps=1000)
sim.run(30000)
```

---

## See also

- [`examples/`](../../examples/) — five canonical demos (Poiseuille,
  segregation, diagnostics, drug delivery, tumour growth).
- [`docs/theory/`](../theory/) — discretisation and constitutive
  derivations referenced by each module.

---

## v1.2 additions

### seed

```python
sim.seed(value: int)
```
Master seed for every random stream (adhesion, insertion, ...). Same seed and
build: same result, for any number of threads. Without it an entropy seed is
drawn and written to the manifest.

### interaction (new keywords)

| Keyword | Default | Meaning |
|---|---|---|
| `friction_model` | `"cundall_strack"` | or `"kinetic"` (v1.1 law) |
| `static_friction_coeff` | = `friction_coeff` | mu_s, stick limit |
| `tangential_stiffness` | auto (2/7 k_n) | k_t of the contact spring |
| `tangential_damping` | 0 | gamma_t |

### adhesion (new keywords)

| Keyword | Default | Meaning |
|---|---|---|
| `receptor_spacing` | 1.0 | Arc length per receptor |
| `max_bonds_per_receptor`, `max_bonds_per_ligand` | 1, 1 | Occupancy |
| `tension_only` | True | Bonds pull only |
| `obstacle_adhesion` | False | Ligands on obstacles |
| `adhesive_obstacles` | all | Obstacle indices with ligands |
| `obstacle_ligand_spacing` | 2.0 | Ligand spacing on obstacles |
| `obstacle_k_on`, `obstacle_k_off`, `obstacle_k_bond` | -1 | -1 = wall values |
| `wall_k_off_catch`, `wall_k_off_slip` | -1 | Catch-slip rates of surface bonds |

`d_bond` must be at least the contact repulsion range `r_cut` (3.5 by
default), or few bonds can form. `max_bonds_per_node` is ignored.

### fluid, lubrication (new keywords)

- `fluid(..., mrt_lambda=3/16)`: MRT odd-mode rate from the TRT magic
  parameter (tau-independent wall position). `<= 0` gives the v1.1 rate.
- `lubrication(..., obstacle_lubrication=True)`: capsule-obstacle gaps too.

### stability

```python
sim.stability(max_mach=0.05, max_compressibility=0.01,
              abort_on_nan=True, ibm_wall_renormalization=True)
```

### clog_monitor, clog_events, groups

```python
sim.clog_monitor(throat_x, throat_y=(y0, y1), surfaces=(a, b), *,
                 baseline_flux=0.0, clog_flux_fraction=0.05, criterion="auto",
                 clog_min_steps=2000, require_arch=True, contact_tol=-1.0,
                 declog="body_force", declog_strength=-1.0, declog_steps=2000,
                 declog_delay_steps=0, max_events=0, interval=1,
                 flux_output_interval=100, upstream_window=-1.0,
                 output_prefix="clog")
sim.clog_events()      # list of dicts
sim.groups()           # dict of dimensionless groups
```

`surfaces`: obstacle index k >= 0, -1 bottom wall, -2 top wall. `criterion`:
`"flux"`, `"passages"` or `"auto"`. `declog`: `"none"`, `"body_force"`,
`"gravity"`, `"both"`. See [clogging.md](../clogging.md).

### Analysis and sweeps

- `pysoftflow.analysis.clogging`: `read_events`, `read_passages`,
  `read_flux`, `avalanche_sizes`, `clog_probability`, `exponential_check`,
  `events_with_threshold`, `summarize_run`, `summarize_runs`,
  `write_summary_csv`.
- `pysoftflow.batch`: `grid`, `run_point`, `run_sweep`, `rebuild_summary`.
- `pysoftflow.quicklook`: `render_frame`, `write_png`, `frames_to_movie`.

### Low-level additions (`sim.core`)

`stateHash()`, `effectiveSeed()`, `seedFor(tag)`, `numActiveContacts()`,
`ibmSpreadBalance()`, `clogMonitor()`, `computeParticleFreeFlux(...)`,
`dimensionlessGroups()`; `adhesion().anchorPosition(capsules, anchor)`,
`obstacleSites(k)`, `wallSites(w)`, `receptorPositions(capsules, c)`.

---

## v2.0 additions

### quasi2d

2D only. One call switches on the gap-averaged (Hele-Shaw) flow.

```python
sim.quasi2d(gap, *, enabled=True, friction_coeff=12.0, gap_inertia=True,
            gravity_normal=0.0, footprint_update_interval=1,
            footprint_subrows=4, keep_2d_lubrication=False)
```
Gap-averaged (Hele-Shaw / Brinkman) flow between plates `gap` apart, with
particles as 3D lubricated columns. See [quasi2d.md](../quasi2d.md).
`sim.core.isQuasi2D()` tells whether it is on;
`sim.core.footprintCoverage()` returns the (ny, nx) footprint coverage.

### particle_type: 3D description (quasi-2D)

```python
sim.particle_type(name, ..., thickness=None, film=None, film_bottom=None,
                  film_top=None, film_model="fixed", surface_tension=0.0,
                  film_min=0.02, faces=True, plate_friction=0.0)
```
`thickness` b turns on the column model for the type; then `k_stretch`,
`G_s`, `eta_membrane`, `k_bend` are 3D shell moduli and `density` is the 3D
density. Films: `film` (both) or `film_bottom` / `film_top`
(h1 + b + h2 = gap); `film_model="bretherton"` with `surface_tension` for
pancake droplets. `plate_friction`: Coulomb coefficient against a plate
(load from `gravity_normal`).

### tilted_gravity

```python
sim.tilted_gravity(g, tilt_deg, direction="-y", target="capsules")
```
In-plane gravity g sin(tilt) of a tilted cell; `direction` is one of
`"-y"`, `"+y"`, `"-x"`, `"+x"`. In quasi-2D it also sets
`gravity_normal = g cos(tilt)`.

### pysoftflow.quasi2d

Lubrication theory used by the model: `column(H, b, h1, h2)`,
`disc_speed_ratio(H, h1, h2)`, `disc_dipole(H, h1, h2)`,
`disc_mobility(H, h1, h2, R, mu)`, `bretherton_film(H, mu, U, gamma)`,
`ring_moduli(...)`, `bond_params(...)`, and the point-dipole theory of
confined-particle crystals `dipole_velocity`, `crystal_velocities`,
`crystal_frequencies`.

---

## The `Simulation` class

An imperative interface to the same engine: `Simulation(nx, ny, dx=1.0, *,
nz=None, dim=None, lattice=None, quasi2d=None, backend="openmp",
fallback=None, threads=None)`. Leave out `nz` and `dim` for 2D. Capsules can
be added directly, without naming a type.

| Group | Methods |
|---|---|
| Fluid and boundaries | `set_fluid(viscosity, density, inlet_velocity, outlet_density, tau, collision)`, `set_periodic_x(body_force_x, body_force_y)`, `set_periodic_y()`, `set_body_force(fx, fy, fz)`, `set_moving_wall(top, bottom)`, `set_rheology(model, ...)`, `enable_surface_tension(G)`, `add_wall(which)` |
| Obstacles | `add_circle_obstacle`, `add_rect_obstacle`, `add_polygon_obstacle`, `add_obstacle` |
| Particles, 2D | `add_single_capsule(center, radius, ...)`, `add_capsules(count, region, radius_range, ...)` |
| Particles, 3D | `add_capsule(center, radius, model=, G_s=, C_skalak=, k_bend=, k_area=, k_perimeter=, shape=, aspect_ratio=, mesh=, num_nodes=)`, `add_sphere(center, radius, density=, velocity=, fixed=)`, `set_gravity(gx, gy, gz, apply_to)` |
| Physics | `set_contact(friction, ...)`, `enable_adhesion`, `enable_lubrication`, `enable_scalar_transport`, `enable_viscosity_contrast`, `set_ibm_iterations(iterations, membrane_iterations, membrane_relaxation, capsule_retraction)`, `enable_quasi2d(gap, ...)` (2D), `enable_ml_surrogate` (2D) |
| Monitoring and files | `enable_metrics`, `enable_clog_monitor`, `groups()`, `set_output(directory, format, interval)`, `enable_checkpoint`, `save_checkpoint(path)`, `load_checkpoint(path)`, `set_seed` |
| Run and read | `initialize`, `step`, `run(num_steps, progress=True)`, `particle_positions`, `particle_velocities` (3D), `particle_forces` (3D), `capsule_deformation` (3D), `capsule_volumes` (3D), `fluid_velocity` (a tuple of components), `fluid_density`, `get_concentration`, `get_segregation_results` |

One difference from `SoftFlowSimulation`: 3D `Simulation` boundaries start as
x inlet/outlet with y and z periodic. For stiff 3D membranes call
`set_ibm_iterations(membrane_iterations=4)` (see [`ibm`](#ibm)).

```python
from pysoftflow import Simulation

sim = Simulation(nx=48, ny=26, nz=26, dim=3)
sim.set_fluid(tau=0.8, collision="trt")
sim.add_wall("all")
sim.set_periodic_x(body_force_x=2e-6)
sim.add_capsule((12, 12.5, 12.5), 4, G_s=0.02)
sim.run(2000, progress=False)
print(sim.capsule_deformation("xy"))
```
