# Known limitations

The list below is about the 2D and quasi-2D engine. For 3D see the
[README](../README.md#limitations) and the
[validation report](../validation/3d/REPORT.md).

**3D red cells in tubes are not grid converged.** At 6 to 12 lattice nodes per
cell radius the flow resistance is too high and the Fahraeus effect too weak
compared with experiments, also with the experimental
`ibm(capsule_retraction="auto")`. Do not use these runs to predict blood
viscosity. Capsule deformation in shear is also too large at small radius (13 %
at 6 nodes). Numbers are in the validation report.

An independent review of v2.0 (December 2026) reproduced the issues below.
The ones under "Fixed in v2.0.1" have a regression test. The others are
still open: fixing them changes existing results, or needs a larger change,
so they are listed here until a later version. Check this
page before you use SoftFlow for quantitative work in these areas.

## Fixed in v2.0.1

| Issue | What was wrong | Test |
|---|---|---|
| Wheel packaging | The wheel did not contain `softflow_core` | `tests/wheel_smoke.py`, CI `install-check` |
| Negative concentrations | The scalar BGK collision over-relaxed for D < 1/6, so a sharp pulse went negative | `test_scalar_positivity` |
| Automatic checkpoints | Written one step early and labelled with the step in progress | `test_auto_checkpoint_holds_the_completed_step` |
| Film limit (quasi-2D) | Films raised to `film_min` made h1 + b + h2 exceed the gap | `films raised to film_min keep h1 + b + h2 = H` |
| Parameter checks | NaN `tau`, `dt <= 0` and zero update intervals were accepted | `test_nan_tau_is_rejected` |
| ROC AUC with ties (`pysoftflow.ml`) | Tied scores gave AUC 0 or 1 instead of 0.5 | `test_auc_handles_ties` |
| Sweep folder names (`pysoftflow.batch`) | Two points within 6 significant digits shared a folder | `test_sweep_refuses_points_with_the_same_folder` |
| Contact settings | Different values for particle-particle, -wall and -obstacle silently overwrote each other; now a warning says that one contact law applies to all | `test_conflicting_contact_settings_warn` |
| Column theory text | Limit is 24 z / H (not 12 z / H); zeta >= 0 for every column | `test_column_theory_limits` |

## Open: fixing these changes existing results

- **Open inlet/outlet and IBM.** The immersed-boundary stencil wraps in x
  even when x has an inlet and an outlet, so a capsule within two lattice
  units of one end spreads force to the other end. Keep capsules at least
  three lattice units from open ends.
- **Periodic y.** Wall repulsion, wall adhesion and wall lubrication act at
  y = 0.5 and y = ny - 1.5 even when y is periodic, and the IBM stencil and
  contacts do not wrap in y. Keep capsules away from the y seam, or use
  walls in y.
- **Scalar transport boundaries and sources.** An inlet concentration is
  set through the collision equilibrium, not as a boundary value, and the
  scalar x direction wraps even with an inlet and an outlet (one step with
  an inlet value of 1 gives 1.26 at the inlet and 0.31 at the far outlet).
  Concentrations changed directly in Python (drug-delivery release and
  absorbers) are not added to the distributions, so the next step scales
  the change by 1/tau_s (a unit injection at D = 0.01 becomes 1.89). Use
  periodic domains for scalars, and check mass balances.
- **Contact forces depend on the membrane resolution.** Repulsion acts per
  marker pair, so the same parameters give a larger force with more
  markers (8 times at the wall and about 50 times between two capsules
  from 24 to 192 markers). Calibrate contact parameters at the resolution
  you use, and do not compare runs at different marker counts without
  recalibrating.

## Open: model scope and larger changes

- Near walls, IBM spreading is renormalised over fluid nodes but
  interpolation is not, so force and power are not exactly adjoint there.
- Quasi-2D contact uses one force law for all particles, whatever their
  thickness (the 3D pair forces are equal and opposite since v2.0.2).
- Quasi-2D solute transport ignores the gap: no Taylor-Aris dispersion, no
  exclusion under particles, no uptake by faces or plates.
- Bonds attach to particles, side walls and obstacles, not to the plates.
- Shear-thinning acts in the open gap, not in the films under a particle.
- Bretherton films change the thickness b with speed, but the area penalty
  and the mapped moduli do not keep the droplet volume A b constant.
- Membrane damping is per marker; Skalak and neo-Hookean laws are ring
  analogues, not full shell laws.
- Several chemical species share one capsule reservoir and surface state;
  use one species for quantitative work.
- Restart files check sizes but not the full configuration; dynamic
  insertion and some cached fields are not restored exactly; `stateHash()`
  does not cover the step, scalars, velocities or RNG states.
- The run manifest does not record initial positions or per-type values.
- The ML surrogate hooks do not change solver predictions; clogging
  statistics treat clogs still open at the end of a run as infinite and
  assume independent events.
