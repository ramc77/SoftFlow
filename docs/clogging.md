# Clogging of soft, sticky particles (SoftFlow v1.2)

SoftFlow v1.2 adds what a clogging study needs: adhesion that does not depend
on the membrane mesh, static friction that can hold an arch, a clog monitor
with a declogging protocol, exact reproducibility, and controls for the
numerics in the throat. This page explains each feature, how to switch it on,
what was tested, and what is still open.

| | |
|:---:|:---:|
| ![2D clog demo](media/v12_clog.gif) | ![Flux and clog events](media/v12_clog_flux.svg) |
| Soft sticky capsules at a two-post throat (w/d = 1.7) | Throat flux Q/Q0; red lines mark detected clogs |

Run the demo yourself:

```bash
PYTHONPATH=build/python OMP_NUM_THREADS=4 python validation/v12_clog_demo.py
```

---

## 1. Quick start

```python
from pysoftflow import SoftFlowSimulation

R, NX, NY = 6.0, 320, 96
w = 1.7 * 2 * R                     # throat aperture
y0, y1 = (NY - w) / 2, (NY + w) / 2

sim = SoftFlowSimulation()
sim.domain(NX, NY)
sim.boundary(x="periodic", y="wall")
sim.obstacle("rect", p1=(195, 0), p2=(205, y0))     # obstacle 0
sim.obstacle("rect", p1=(195, y1), p2=(205, NY))    # obstacle 1
sim.fluid(tau=0.8)
sim.body_force(fx=4e-6)
sim.particle_type("cell", model="skalak", G_s=0.03)
sim.region("feed", x=(8, 185), y=(8, 88))
sim.generate("cell", count=44, region="feed", radius=R, seed=7)

# static friction (Cundall-Strack spring, Coulomb cap)
sim.interaction("particle-particle", style="dem", damping_normal=0.2,
                friction_coeff=0.4, static_friction_coeff=0.5)
sim.interaction("particle-obstacle", style="dem", damping_normal=0.2,
                friction_coeff=0.4, static_friction_coeff=0.5)

# receptor/ligand adhesion, also to the posts
# d_bond must reach across the contact gap held by repulsion (r_cut = 3.5)
sim.adhesion(k_on=0.002, k_off=0.002, k_bond=0.006, d_bond=4.0, F_crit=0.005,
             receptor_spacing=1.0, obstacle_adhesion=True,
             obstacle_k_on=0.002, obstacle_k_off=0.002)

# clog monitor with a reversed-force declog pulse
sim.clog_monitor(throat_x=200, throat_y=(y0, y1), surfaces=(0, 1),
                 clog_flux_fraction=0.35, clog_min_steps=1500,
                 declog="body_force", declog_strength=-1.5, declog_steps=1500)

sim.seed(7)                          # one master seed for every random stream
sim.output(directory="out_clog", interval=0)
sim.initialize()
print(sim.groups())                  # Re, Ma, Ca, Da, Bell ratio, w/d at the throat
sim.run(80000)

from pysoftflow.analysis import clogging as cl
ev = cl.read_events("out_clog/clog_events.csv")
print(cl.clog_probability(cl.avalanche_sizes(ev)))
```

---

## 2. Features

### 2.1 Adhesion by surface densities (fix 1, 5, 13, 15)

**v1.1 problem.** Every pair of membrane nodes within `d_bond` could bond,
with a cap per node. Refining the membrane made particles stickier: the bond
count of one capsule on a wall went from 3.4 to 24.9 between 32 and 256 nodes.

**v1.2 model.** Receptors sit at a fixed arc-length spacing
`receptor_spacing` on the rest membrane, independent of the nodes. Each
receptor lives on one membrane edge at a fraction t along it, and its bond
force is shared (1 - t, t) between the two edge nodes. Ligand sites sit every
`wall_receptor_spacing` on walls and every `obstacle_ligand_spacing` on
obstacles. Every receptor and ligand holds at most `max_bonds_per_receptor` /
`max_bonds_per_ligand` bonds (1 by default), in the spirit of the adhesive
dynamics of Hammer & Apte (Biophys. J. 63, 35, 1992). Competing channels
(capsule-capsule, wall, obstacle) form with probability 1 - exp(-K dt) and
are chosen in proportion to their rates.

![Bond number vs node count](media/v12_adhesion_mesh.svg)

| Option (`sim.adhesion(...)`) | Default | Meaning |
|---|---|---|
| `receptor_spacing` | 1.0 | Arc length between receptors |
| `max_bonds_per_receptor` / `max_bonds_per_ligand` | 1 / 1 | Occupancy limits |
| `tension_only` | True | Compressed bonds carry no force (and Bell uses tension only) |
| `obstacle_adhesion` | False | Ligands on obstacles (`adhesive_obstacles` = list of indices, or all) |
| `obstacle_ligand_spacing` | 2.0 | Ligand spacing on obstacle surfaces |
| `obstacle_k_on`, `_k_off`, `_k_bond` | -1 | -1 means use the wall values |
| `wall_k_off_catch`, `wall_k_off_slip` | -1 | Catch-slip rates for surface bonds (-1 = cell values) |
| `max_bonds_per_node` | (ignored) | Kept so old scripts run; prints a warning |

Bonds carry a typed anchor (`AnchorKind.Capsule`, `Wall` or `Obstacle`, an
index and a site) instead of the negative "magic" capsule ids of v1.1. Pair
search uses a cell list and a hash set of existing anchor pairs. On a
periodic wall the number of sites is round(Lx / spacing), so the seam has no
duplicate site.

### 2.2 Static friction (fix 2)

**v1.1 problem.** Friction was purely kinetic, `F_t = -mu F_n v_t/|v_t|`.
A contact at rest had no friction, so friction could never hold an arch.
On a slope with mu > tan(theta), where a capsule should stay put, the v1.1
force reverses with the velocity every step, averages to zero, and the
capsule slides as if there were no friction (blue curve below).

**v1.2 model.** The Cundall-Strack tangential spring (Luding, Granular Matter
10, 235, 2008): every contact keeps its tangential displacement xi in a
history map, the trial force is -k_t xi - gamma_t v_t, and it is capped at
mu_s |F_n| (sliding at mu |F_n|). Contacts that are not touched in a step are
dropped. The default k_t is 2/7 of the normal contact stiffness.

![Incline test](media/v12_static_friction_incline.svg)

| Option (`sim.interaction(..., style="dem")`) | Default | Meaning |
|---|---|---|
| `friction_coeff` | 0 | Sliding coefficient mu |
| `static_friction_coeff` | = mu | Static coefficient mu_s |
| `friction_model` | `"cundall_strack"` | or `"kinetic"` (v1.1 law) |
| `tangential_stiffness` | auto (2/7 k_n) | k_t |
| `tangential_damping` | 0 | gamma_t |

### 2.3 Clog monitor and declogging (fix 3, 12, 20)

`ClogMonitor` (C++, `src/analysis/clog_monitor.*`) watches one throat plane
every step:

- **Flux:** Q through the throat, compared with Q0 from a particle-free solve
  of the same geometry and driving, done automatically at `initialize()`.
- **Passages:** every capsule crossing, from unwrapped centroids, so periodic
  boxes count correctly.
- **Arches:** the combined contact and bond graph near the throat; an arch
  must touch both named surfaces (obstacle index k >= 0, -1 bottom wall,
  -2 top wall), using `Obstacle::signedDistance`.
- **Local packing fraction** upstream of the throat (the control variable,
  not the global area fraction).

States: Flowing, Candidate, Clogged, Declogging, Recovering. A clog is
Q/Q0 < `clog_flux_fraction` (with an arch, if `require_arch`) for
`clog_min_steps`. In a gravity-driven hopper the fluid carries no net flux
(Q0 = 0); there a clog is an arch with no passage for `clog_min_steps`
(`criterion="passages"`, chosen automatically when Q0 = 0). The same declog
pulse is then applied at every parameter
point: the body force and/or gravity is multiplied by `declog_strength` for
`declog_steps`. If the throat is still blocked after 4 pulse lengths, it
pulses again.

Output files: `clog_events.csv`, `clog_passages.csv`, `clog_flux.csv`.

Statistics (`pysoftflow.analysis.clogging`):

| Function | What it does |
|---|---|
| `read_events/passages/flux` | Load the CSV files |
| `avalanche_sizes(ev, discard_first=1)` | Sizes, dropping the start-up avalanche |
| `clog_probability(s)` | MLE p = 1/(<s>+1) for a geometric law, bootstrap CI |
| `exponential_check(s)` | Discrete Kolmogorov-Smirnov test of the geometric law |
| `events_with_threshold(ev, passages, min_lifetime)` | Re-apply a longer clog-lifetime threshold to logged events (threshold sensitivity, no rerun) |
| `summarize_run`, `summarize_runs`, `write_summary_csv` | One row per run, rebuilt from event logs |

`pysoftflow.batch` runs sweeps in a process pool (`grid`, `run_sweep`,
`rebuild_summary`) and writes a `sweep` block into each run manifest.

### 2.4 Reproducibility (fix 4, 14)

- One master seed (`sim.seed(n)`); every random stream gets its own seed
  from `fnv1a64(tag, seed)` in an `RngRegistry` (tags `adhesion`,
  `insert:<name>`, `dynamic:<name>`). `seed = 0` draws an entropy seed and
  writes it to the manifest.
- All force loops use static OpenMP schedules, and IBM spreading builds
  per-marker stencils in parallel and sums them serially, so results do not
  depend on the number of threads.
- Checkpoint version 5 stores Kelvin-Voigt history, typed bonds, every RNG
  state, contact histories and the clog monitor state. A restart is
  bit-exact. Older checkpoints are rejected for adhesion runs.
- `sim.core.stateHash()` gives a 64-bit hash of the full state for tests.

### 2.5 Numerics in the throat (fix 8, 9, 10, 11, 16, 17, 18)

| Fix | What changed |
|---|---|
| Mach, Re, compressibility | `groups()` and the manifest report Re and Ma at the throat and 3 F Lx / rho0; `checkStability` warns above `max_mach` (0.05) and `max_compressibility` (0.01); change them with `sim.stability(...)` |
| MRT wall position | q-mode rate from the TRT magic parameter Lambda = 3/16 (Ginzburg et al. 2008), also with a local tau, so the Bouzidi wall sits at the same place for any tau (`fluid(mrt_lambda=...)`, <= 0 = v1.1) |
| IBM next to solids | Kernel weights renormalised over fluid nodes (`ibm_wall_renormalization`), so no force is lost into solids; the spread balance is logged |
| Capsule-obstacle lubrication | `lubrication(obstacle_lubrication=True)` via the obstacle signed distance |
| Membrane integrity | Warnings when the area error exceeds 1 % or an edge exceeds 1 lattice unit; `w_over_d_eff` uses d + r_cut |
| Parameter hygiene | `inlet_pressure` and `outlet_pressure` without `use_pressure_bc` raise an error (2.0.1 implements the pressure inlet/outlet); settings that do nothing print warnings |
| Performance | IBM stencil buffers are members, reused every step |
| Polygon obstacles | Now real obstacles (contact, lubrication, adhesion, interpolated bounce-back, clog-monitor surfaces); v1.1 only marked their cells solid |
| Fail loudly | A non-finite value writes a final checkpoint and `failure_dump_*.txt`, then raises (`sim.stability(abort_on_nan=True)`, the default). `-ffast-math` had removed every NaN check in v1.1; the build now adds `-fno-finite-math-only` |

![MRT wall error vs tau](media/v12_mrt_wall.svg)

### 2.6 Dimensionless groups (fix 7)

`sim.groups()` returns: `U_channel`, `U_throat` (from the baseline flux
before the flow starts), `Re_channel`, `Re_throat`, `Ma_max`,
`compressibility`, `Ca = mu U a / G_s`, `Da = k_on d / U`,
`bell_ratio = mu U / F_crit`, `w_over_d`, `w_over_d_eff`. The same values go
into `config/run_manifest.json` under `derived`.

---

## 3. The 20 review items and where they are

| # | Item | Status | Code | Test |
|---|---|---|---|---|
| 1 | Mesh-independent adhesion | Done (bond number and force per bond). Pull-off energy calibration not yet done | `membrane/adhesion.*` | `test_v12_adhesion_resolution`, `validation/v12_adhesion_mesh.py` |
| 2 | Static friction | Done | `membrane/repulsion.*` | `test_v12_static_friction`, `validation/v12_static_friction.py` |
| 3 | Clog monitor + declog protocol | Done | `analysis/clog_monitor.*` | `test_v12_clog_monitor` |
| 4 | Seeding and reproducibility | Done | `core/rng_registry.h`, `io/checkpoint.cpp` | `test_v12_reproducibility` |
| 5 | Obstacle adhesion, catch-slip wall rates, tension-only bonds | Done | `membrane/adhesion.*` | `test_v12_obstacle_adhesion`, `test_v12_adhesion_resolution` |
| 6 | Re-pick validation cases | Partly: 2D quantitative checks added (items 1, 2, 9, 10); hopper and single-capsule passage are example set-ups, not yet validation runs | `examples/` | |
| 7 | Dimensionless groups | Done (Da, Bell ratio). Adhesion number from a measured energy needs item 1's calibration | `engine/simulation.cpp` | `tests/python/test_v12_api.py` |
| 8 | Mach, Re, compressibility at the throat | Done | `engine/simulation.cpp` | `test_v12_api.py` |
| 9 | tau-independent wall position | Done | `lbm/mrt_collision.*` | `test_v12_mrt_wall_position` |
| 10 | IBM near solids, obstacle lubrication | Done (spreading). Interpolation is not renormalised | `coupling/immersed_boundary.*`, `membrane/lubrication.*` | `test_v12_ibm_wall_momentum` |
| 11 | Membrane integrity | Done (warnings, w/d_eff). No remeshing | `engine/simulation.cpp` | |
| 12 | Periodic-box statistics | Done (local packing, KS check, threshold sensitivity). Quasi-2D drag is SoftFlow v2.0 | `analysis/clogging.py` | `test_v12_clogging_stats.py` |
| 13 | Typed anchors | Done | `membrane/adhesion.h` | |
| 14 | RNG registry | Done | `core/rng_registry.h` | `test_v12_reproducibility` |
| 15 | Adhesion pair search | Done | `membrane/adhesion.cpp` | |
| 16 | Parameter hygiene | Done | `core/parameters.h`, `engine/simulation.cpp` | `test_v12_fail_loudly` |
| 17 | IBM buffers | Done | `coupling/immersed_boundary.*` | |
| 18 | Polygon obstacles | Now real obstacles (contact, lubrication, adhesion, interpolated bounce-back, clog-monitor surfaces); v1.1 only marked their cells solid |
| Fail loudly | Done | `engine/simulation.cpp`, `cmake/CompilerFlags.cmake` | `test_v12_fail_loudly` |
| 19 | CTest cases | Done (8 new test programs, 25 cases) | `tests/v12/` | |
| 20 | Batch runner and data layout | Done | `python/pysoftflow/batch.py` | `test_v12_clogging_stats.py` |

---

## 4. Upgrading from v1.1

Results change wherever adhesion, friction, MRT or contacts near walls play a
role. State the version you used.

- `AdhesionModel(params)` now needs a seed: `AdhesionModel(params, seed)`.
- `max_bonds_per_node` is ignored. Bond density is set by
  `receptor_spacing` and the ligand spacings. To match an old run, calibrate
  `k_on` so that the bond number agrees at one resolution.
- `simulation.Simulation.initialize()` now fills an all-True adhesion matrix
  when adhesion is on and none is given (v1.1 formed no capsule-capsule
  bonds in that case).
- Setting `inlet_pressure` or `outlet_pressure` without `use_pressure_bc`
  raises an error. (In v1.2 and v2.0 any of the three did, because no solver
  used them; 2.0.1 implements the pressure inlet/outlet.)
- Checkpoints from v1.1 (version <= 4) cannot restart adhesion runs.
- For a bit-identical result on another machine, build with
  `-DSOFTFLOW_STRICT_FP=ON` (no fast-math, no `-march=native`, no FMA
  contraction). The default build is reproducible on the same machine and
  build, for any thread count.

## 5. Known limits

- 2D: capsules are rings (cylinders). For quasi-2D experiments (droplets
  or hydrogel discs between plates) use the quasi-2D mode of SoftFlow v2.0.
- The adhesion energy per contact length (pull-off calibration) is not yet
  measured, so an adhesion number based on it is not reported.
- IBM interpolation near solids is not renormalised (spreading is).
- The Moore et al. slit experiment (cited in the plan as PRL 2023, not
  confirmed) and Bielinski et al. (PRE 2021) are 3D; compare 2D results with
  them for trends only.

## References

- D. A. Hammer, S. M. Apte, Biophys. J. 63, 35 (1992), adhesive dynamics.
- G. I. Bell, Science 200, 618 (1978); Y. V. Pereverzev et al., Biophys. J. 89, 1446 (2005), catch-slip bonds.
- P. A. Cundall, O. D. L. Strack, Geotechnique 29, 47 (1979); S. Luding, Granular Matter 10, 235 (2008).
- I. Ginzburg, F. Verhaeghe, D. d'Humieres, Commun. Comput. Phys. 3, 427 (2008), TRT magic parameter.
- I. Zuriguel et al., Sci. Rep. 4, 7324 (2014), clogging statistics.
- J. Hoggarth et al., arXiv:2512.21410 (2025), cohesive hopper clogging.
- M. Bielinski et al., Phys. Rev. E 104, 065101 (2021), 3D capsule clogging.
