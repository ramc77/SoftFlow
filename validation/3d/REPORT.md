# SoftFlow 3D: validation and performance

Developed by Prof. Ram.

Code: SoftFlow `main` at ed2a1a3 (3D mode, unreleased). All results below were obtained with that solver, except the run marked
semi-implicit, which uses the membrane-stiffness fix made afterwards (section 6).
With the fix switched off (the default) results are unchanged.
Machine: cloud VM, 4 cores (Intel Xeon 2.30 GHz, AVX-512, one thread per core),
15 GB RAM, no GPU. **The GPU path is untested.** The repository's own test suites
were not re-run here.

## 1. Summary

| Area | Verdict |
|---|---|
| Fluid solver (duct, Beltrami) | Agrees with theory; second order or better |
| Rigid sphere drag | Within 0.1% at R >= 4, but the marker correction was calibrated on this case |
| Rigid spheroids (Jeffery) | Within 2% |
| Capsule in shear | 2-8% above published values at R = 9; 13% above small-deformation theory at R = 6 |
| Red cell regimes in shear | Qualitative agreement with a single-membrane model |
| Red cell stretching | Axial diameter agrees; transverse too large at low and middle forces |
| Tank-treading frequency | Agrees at 62 and 122 1/s; 29% high at 250 1/s |
| Segre-Silberberg | **Disagrees**: 0.76 R, published about 0.67-0.68 |
| Red cells in tubes | **Disagrees**: resistance too high, Fahraeus effect too weak, not grid converged; an experimental option removes most of the excess at R_c 6, not all |
| Robustness | Red cell tube runs could diverge and exhaust memory: **fixed** (section 6) |
| Speed | 10 MLUPS (D3Q19 TRT, 4 threads, portable build); poor thread scaling |

## 2. Model

Lattice Boltzmann (D3Q19 or D3Q27; BGK, TRT or MRT), half-way bounce-back walls,
immersed boundary coupling with the 4-point kernel, triangulated membranes.
Lattice units: dx = dt = rho = 1, nu = (tau - 1/2)/3.

- Membrane laws: neo-Hookean, Skalak (area constant C), Yeoh (C3), plus bending
  (kappa) and an area constraint. Viscosity contrast lambda = inner/outer.
- Ca = mu gamma a / G_s. The capsule references use E_s = 3 G_s, so
  Ca(here) = 3 Ca(reference).
- Taylor deformation D = (L - B)/(L + B) in the shear plane.

Closed-form references:

- Square duct: series solution. Beltrami (ABC) flow: exact decaying solution.
- Periodic cubic array of spheres (Hasimoto 1959 with the Sangani and Acrivos
  1982 terms, as coded in `tests/v30/test_spheres.cpp`), c = volume fraction:
  F / (6 pi mu R U) = 1 / (1 - 1.7601 c^(1/3) + c - 1.5593 c^2 + 3.9799 c^(8/3) - 3.0734 c^(10/3)).
- Jeffery 1922, aspect ratio r, starting along the flow:
  tan(phi) = tan(gamma t / (r + 1/r)) / r; half-turn time pi (r + 1/r) / gamma.
- Small-deformation capsule: D = 25 Ca / 12 (Ca as defined here).

## 3. Tier 1: analytic cases

Figures `t1_*.png`.

**Fluid** (tau = 0.8), relative L2 error:

| Case | N = 16 | N = 32 | N = 64 | Order |
|---|---|---|---|---|
| Duct, D3Q19 TRT | 8.8e-4 | 2.1e-4 | 5.2e-5 | 2.09 |
| Duct, D3Q19 BGK | 3.7e-3 | 9.3e-4 | 2.3e-4 | 2.00 |
| Duct, D3Q27 TRT | 2.2e-4 | 3.3e-5 | 4.7e-6 | 2.78 |
| Beltrami, D3Q19 TRT | 7.0e-3 | 1.8e-3 | 4.4e-4 | 2.00 |
| Beltrami, D3Q19 BGK | 1.4e-2 | 3.5e-3 | 8.7e-4 | 2.00 |

**Sphere drag**, R/L = 1/8, tau = 1, drag / theory:

| R (nodes) | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| Markers at R | 1.640 | 1.387 | 1.260 | 1.151 | 1.106 |
| Default retraction | 0.712 | 0.963 | 1.000 | 1.001 | 1.000 |

Default markers at other settings: volume fractions 0.001 to 0.065 give 0.973 to
1.002; tau = 0.7 gives 1.012 and tau = 1.5 gives 0.983. The retraction
(0.52 + 2.4/R^2) was calibrated against Hasimoto drag, so the default row is not
independent evidence. At R = 2 it overcorrects badly.

**Jeffery half turn**, simulated / theory (particle Re 0.18): 2:1 prolate 0.992,
1.011, 1.012 (short semi-axis 3, 4, 5), settling about 1.2% above 1; 1:2 oblate
0.988; 3:1 prolate 0.981.

**Capsule**, Ca = 0.0125, D / (25 Ca/12): 1.134, 1.088, 1.071 at R = 6, 9, 12. A
fit linear in 1/R extrapolates to 1.005 (three points, not a computed limit).
D overshoots its final value during start-up (by 18% at R = 9); at one third of
the Reynolds number the overshoot is 1% and the final D changes by under 1%, so
it appears to be inertial.

## 4. Tier 2: published numerical results

**Capsule in shear** (neo-Hookean, lambda = 1, walls 8 radii apart, Re = 0.05;
reference Re 0.01), D at gamma t = 5:

| Ca (ref.) | R = 6 | R = 9 | Doddi and Bagchi 2008 | Ramanujan and Pozrikidis 1998 |
|---|---|---|---|---|
| 0.0125 | 0.088 | 0.084 | 0.082 (+3%) | - |
| 0.025 | 0.172 | 0.166 | 0.160 (+4%) | - |
| 0.05 | 0.288 | 0.284 | 0.274 (+4%) | 0.263 (+8%) |
| 0.1 | 0.404 | 0.406 | 0.391 (+4%) | 0.387 (+5%) |
| 0.2 | 0.510 | 0.518 | 0.496 (+4%) | 0.506 (+2%) |

Percentages are R = 9 against the reference. At Ca = 0.2, D is still drifting down
slightly at gamma t = 5. Pozrikidis 1995 histories stop before a steady value and
are only plotted. Reference points are second hand: digitised from Fig. 5 of
arXiv:2211.15814 (vector graphics).

**Red cell in shear** against arXiv:2209.02328 (qualitative; its curves were not
digitised; R = 8 nodes, Skalak C = 100, biconcave rest shape):

| lambda, Ca | SoftFlow | Paper |
|---|---|---|
| 6.67, 0.005 | tumbling | tumbling |
| 0.417, 0.113 | tumbling | single membrane: tumbling; two-layer models: tank-treading |
| 0.4, 0.5 | tank-treading, oscillating inclination | tank-treading |

**Not compared:** Lac et al. 2004 was not read, so there is no comparison with
it. HemoCell and Palabos cases were not run.

## 5. Tier 3: experiments

**Optical tweezers** (static relaxation, radius 3.91 um, level-4 mesh, kappa =
2e-19 J, 2 um contact patches), against Mills et al. 2004 (13 forces, 16-193 pN).
With the Yeoh law (G_s = 7.3 uN/m, C3 = G_s/30, the parameters of Mills' own fit,
so not an independent prediction) the axial diameter follows the data. The
transverse diameter is too large at low and middle forces (at 67.5 pN: 6.08 um
against 4.66 +- 0.78). Neo-Hookean has no strain hardening and overshoots the
axial diameter (21.3 um at 193 pN against 16.3); Skalak C = 100 is too stiff
(14.0 um). Mesh: 2562 and 10242 vertices differ by about 1%.

**Tank-treading** (lambda = 10/28.9, no membrane viscosity), against Fischer 2007:

| Shear rate (1/s) | 61.8 | 122.3 | 249.9 |
|---|---|---|---|
| SoftFlow frequency (1/s) | 2.06 | 3.91 | 8.78 |
| Mean of data points at that rate | 2.04 | 4.20 | 6.82 |

The difference at 122.3 1/s is -7% (data near 126 1/s, which are lower, excluded);
at 250 1/s it is +29%. Missing membrane viscosity is a plausible cause, not tested.

**Segre-Silberberg** (a/R = 0.1, a = 3 nodes, Re = u0 R/nu = 99, tau = 0.58).
Releases at 0.3 and 0.8 meet at r/R = 0.760, so the equilibrium is well defined,
but S and S 1961 (interpolated to Re 100: about 0.68) and a published simulation
(0.670) are closer to the axis. A tube twice as long gives 0.757, so periodic
length is not the cause. Particle resolution is the main untested candidate. The
two L = 64 runs were stopped at their plateau.

**Red cells in tubes** (H_T = 0.30, Skalak, Ca 0.34 nominal, cell radius R_c
nodes), against the Pries fits (H_D = computed H_T / (H_T/H_D)):

| Run | Rel. viscosity (Pries) | H_T/H_D (Pries) | Cell-free layer (um) |
|---|---|---|---|
| D 12 um, R_c 6, lambda 1 | 1.72 (1.26) | 0.81 (0.67) | 2.2 |
| D 12 um, R_c 6, lambda 5, semi-implicit | 1.67 (1.26) | 0.80 (0.67) | 2.3 |
| D 20 um, R_c 6, lambda 5 | 5.58 (1.34) | 0.93 (0.67) | 1.8 |
| D 20 um, R_c 9, lambda 5 | 2.38 (1.38) | 0.86 (0.69) | 2.1 |

DPD (Lei et al. 2013) gives a 2.74 um layer at D = 20 um, H_T = 0.3.
Controls at D = 20 um, R_c = 6: empty tube 1.014 (forcing and walls are right);
lambda = 1 and contact off leave the viscosity at 5.2-5.3 (short runs);
H_T = 0.15 gives 1.76. Going from R_c 6 to 9 more than halves the viscosity, so
the result is **not grid converged** and is no prediction of blood rheology at
these resolutions. Runs cover about 5 tube diameters of travel, averages are over
one tube, and the lower flow rate means the actual Ca is well below nominal.
D = 30 um and above were not run.

**Follow-up: do cells act larger than they are?** An immersed boundary acts
outside the marker surface (about 0.7 nodes for spherical capsules).

- One cell on the axis of a D = 12 um tube (`t3_diag.py`, lambda 1, the same
  physical time at each resolution). Excess resistance over the empty tube,
  mean of the last 8 of 16 samples (last sample in brackets):

  | R_c | mesh vertices (spacing, nodes) | excess resistance |
  |---|---|---|
  | 6  | 642 (0.75)    | 0.31 (0.29) |
  | 9  | 2562 (0.56)   | 0.29 (0.27) |
  | 12 | 2562 (0.75)   | 0.20 (0.20) |
  | 12 | 10242 (0.38)  | 0.24 (0.20) |
  | 15 | 2562 (0.94)   | 0.15 (0.15) |
  | 15 | 10242 (0.47)  | 0.20 (0.19) |

  The 2562-vertex mesh was too coarse at R_c 15, and refining the mesh also
  changes R_c 12. With the finest mesh run at each R_c the means are 0.31,
  0.29, 0.24, 0.20: a coarse cell obstructs the flow too much, about 1.5
  times more at R_c 6 than at R_c 15. The value is still falling, so no
  converged value can be given. The flow is not exactly steady: over the
  second half the excess varies over 0.29-0.35 at R_c 6, and over 0.20-0.26
  (R_c 12) and 0.19-0.21 (R_c 15) on the fine mesh, where the cell also moves
  up to 0.08 R_c off axis and its axial length oscillates. The cause of that
  motion has not been examined. R_c 6 and 9 were not rerun with 10242 vertices.
  This replaces the earlier figures (0.29 to 0.155, ratio at least 1.9), which
  overstated the resolution error.
- D = 20 um, R_c 6, H_T 0.18 (apparent H_T about 0.29 if volume scales by
  1.66): relative viscosity 2.16 and H_T/H_D 0.855, against Pries fits of 1.51
  and 0.72 at H_T 0.30. That volume estimate does not account for all of the
  disagreement.

**Partial fix: fluid markers inside the membrane** (`capsule_retraction`, off by
default, experimental). Rigid spheres always had their markers inside the surface
so that their drag is right; capsules did not. The option puts the markers Y a
distance d inside the membrane, X = Y + d n(Y), and applies the exact gradient of
the membrane energy with respect to Y. d was fitted to the drag on a sphere only
(`t1_capsule_drag.py`), never to the tube data.

- *Drag:* a spherical capsule (642 vertices) acts 0.64, 0.71, 0.79 nodes too large
  at R 6, 4, 3; with the option 0.00, 0.02, -0.03 early in the run (rigid sphere
  control 0.02-0.03). The offset is not one number: it grows slowly for a stiff
  capsule, and is larger on a finer mesh (R 4, 2562 vertices: 0.16 early, 0.30
  late, with the option). In longer runs at R 4 it reached about 1.1 nodes without
  and 0.4 with the option.
- *Deformation in shear is not improved:* D is 1.134 times small-deformation theory
  without and 1.148 times with the option (R 6, Ca 0.0125).
- *One cell, D = 12 um* (`t3_diag.py`, volume held with kV = 10 G_s, mean of the
  last 3 of 5 samples, so shorter than the runs above and not comparable with them):

  | R_c | markers on the membrane | markers inside |
  |---|---|---|
  | 6  | 0.41 | 0.21 |
  | 9  | 0.31 | 0.18 |
  | 12 | 0.19 | 0.13 |

  Neither column is converged. Without volume control R_c 6 loses 3.5 % of its
  volume, which hid part of the error in the table further up. With the option
  R_c 6 still loses 2.6 %.
- *Dense tube, D = 20 um, H_T 0.30*, lambda 5, semi-implicit, volume held, averages
  over the last 2000 steps (`t3_tube.py 20 steps volume|retract|retractRc9`):

  | Run | Rel. viscosity (Pries) | H_T/H_D (Pries) |
  |---|---|---|
  | R_c 6, markers on the membrane | 5.6, drifting (1.34) | 0.91 (0.67) |
  | R_c 6, markers inside | 2.22 (1.34) | 0.85 (0.67) |
  | R_c 9, markers on the membrane (explicit, no volume control) | 2.38 (1.38) | 0.86 (0.69) |
  | R_c 9, markers inside | 1.95 (1.38) | 0.84 (0.69) |

  The Pries values are those of the table above. The apparent size explains most of
  the excess viscosity at R_c 6, not all of it. **The tube still disagrees with the
  experiment** and still changes with resolution. Runs cover 2 to 6 tube diameters
  of travel, and the R_c 9 cells use 642 vertices, about 1.1 nodes apart, which may leak.

![Dense tube with and without the correction](figures/t3_retraction.png)

## 6. Problems found

1. **Divergence and memory exhaustion (fixed).** `python t3_tube.py 12 1000`
   (lambda = 5) diverged around step 200 and then used up the memory.
   *Cause:* the membrane force was explicit (taken at the current vertex
   positions), which is only stable up to a stiffness. With Skalak C = 100 the
   resistance to area change is large. A single uncrowded capsule also diverges
   at C = 300; crowding and viscosity contrast lower the limit. D = 12 um failed
   where D = 20 um did not because its G_s is 1.7 times higher in this setup.
   The memory went to `SphereSuspension::insideNodes`, which loops over each
   triangle's extent, once the positions had grown without bound.
   *Fix:* `membrane_iterations` (`sim.ibm(membrane_iterations=4)`), a
   semi-implicit force, off by default (docs/3d/stage3.md); and a run now stops
   with an error when a vertex would move more than one spacing in a step. With
   4 passes D = 12 um runs 25000 steps at lambda = 5
   (`python t3_tube.py 12 25000 semi`). It raises the limit, it does not remove
   it. Tested on the CPU and on Kokkos' OpenMP space, not on a GPU.
2. `jeffery_orbit.py` (existing script): its comment / formula `tan(phi) = r tan(...)`
   is the wrong convention for a particle starting along the flow. The half-turn
   time is unaffected.
3. `pip install` reports version 2.0.2 while the README announces 2.0.3. (Since fixed: the version is now 3.0.0.)

## 7. Speed

`tools/bench/bench_fluid3d`, 96^3, 30 steps, median of 3 (repeats scatter by up to
a factor of 2, typically 10-30%). MLUPS at 1 / 2 / 3 / 4 threads:

| Case | Portable build (pip default) | `SOFTFLOW_NATIVE_ARCH=ON` |
|---|---|---|
| D3Q19 BGK | 7.1 / 10.6 / 8.3 / 10.9 | 10.1 / 12.2 / 13.0 / 17.8 |
| D3Q19 TRT | 7.5 / 5.1 / 8.3 / 9.8 | 8.9 / 7.1 / 9.2 / 12.2 |
| D3Q19 MRT | 2.8 / 3.9 / 4.9 / 6.1 | 4.4 / 6.6 / 7.0 / 9.3 |
| D3Q27 TRT | 4.1 / 3.7 / 5.8 / 7.2 | 5.8 / 5.7 / 6.0 / 7.8 |
| 40 capsules + fluid (pip build, D3Q19 TRT) | 3.5 / 4.6 / 5.4 / 6.5 | - |

Speed-up on 4 threads: about 1.3 (fluid, TRT) and 1.9 (coupled).

## 8. Sources

- arXiv:2211.15814, Fig. 5: capsule D(t) of Pozrikidis 1995, Ramanujan and
  Pozrikidis 1998, Doddi and Bagchi 2008 (digitised; original papers not read).
- arXiv:2209.02328: red cell regimes; Fig. 20 holds the Fischer 2007 data
  (digitised, about +-1 1/s and +-0.03 1/s; overlapping points may be lost).
- arXiv:1903.06479, Fig. 3: Mills et al. 2004 data (digitised, about +-0.1 um and
  +-1 pN; error bars as plotted). That figure labels them Suresh 2005.
- arXiv:2207.09586, Fig. 3: Segre and Silberberg 1961 points and a sphere
  simulation (digitised, about +-2 in Re and +-0.005 in r/R).
- PMC4958049, eqs. 71-73: Pries et al. 1992 viscosity fit (the web text lost the
  fraction bars; the form was reconstructed as coded in `plot.py: pries`).
- arXiv:2511.18202, eq. 39: Pries et al. 1990 Fahraeus fit.
- PMC3866138: Lei et al. 2013, DPD cell-free layer.

## 9. Usage

```bash
pip install -e ".[dev,viz]"
cd validation/3d
export OMP_NUM_THREADS=1
python t1_fluid.py
python t1_particles.py          # some hours on 2 cores
python t2_capsule.py
python t3_stretch.py
sh run_queue.sh                 # Segre-Silberberg, red cells, tubes: several hours
python t3_segre.py long         # periodic-length control
python plot.py                  # figures/ and summary CSVs
```

`python t3_tube.py D_um steps [lam1|semi|empty|nocontact|H15|Rc9|volume|retract|retractRc9]` runs one tube case.
`python perf.py <bench_fluid3d portable> <bench_fluid3d native>` needs the two
benchmark builds (`cmake --build <dir> --target bench_fluid3d`, `BUILD_TESTS=ON`).
Raw results are in `results/`, digitised reference data and the extraction scripts
in `reference/`.
