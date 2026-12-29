# Verification and validation

A non-negotiable test suite (see [`tests/verification/`](../tests/verification/)):

| Case | Expected result | Tolerance |
|---|---|---|
| Poiseuille flow (no particles) | Analytical parabolic profile | < 1 % L2 |
| Taylor–Green vortex decay | Exponential decay rate | < 2 % |
| Single capsule in shear | Tank-treading frequency vs Ca | < 5 % vs published |
| Rigid disk in Poiseuille | Segré–Silberberg radial focusing | < 10 % radial position |
| Pure diffusion of scalar | `σ² = 2Dt` | < 2 % |
| Advection–diffusion | `D_eff = D + Pe²·D/210` (Taylor dispersion) | < 5 % |
| Adhesion vs membrane mesh (v1.2) | Same bond number at 48, 96, 192 nodes | < 5 % |
| Static friction on an incline (v1.2) | Sticks for mu_s > tan(theta), slides as predicted below | ±0.1 lattice units |
| MRT wall position (v1.2) | Poiseuille error independent of tau | < 1e-7 |
| IBM force next to a wall (v1.2) | All spread force reaches the fluid | < 1e-12 |
| Reproducibility (v1.2) | Same hash for 1 and N threads, bit-exact restart | exact |
| Quasi-2D Darcy flow (v2.0) | u = f h^2 / (12 mu) for BGK and MRT | < 1e-10 |
| Quasi-2D Brinkman profile (v2.0) | Analytic side-wall profile | < 0.1 % for h >= 10 |
| Quasi-2D free disc (v2.0) | Full 3D thin-slab runs, R = H and 2H | 0.1-6 % |
| Quasi-2D post array (v2.0) | Full 3D thin-slab runs, R/H = 0.5-2 | 0.6-3 % |
| 2D capsule in shear (v2.0.3) | Steady D and tilt of a ring (Breyiannis & Pozrikidis 2000); same at R = 8 and 12 | D within 2 %, tilt within 1° |
| 2D results vs v2.0.3 (3D stage 0) | Fingerprints of 11 2D and quasi-2D cases, `regression-2d` in CI | bit for bit (strict build) |
| 3D square-duct Poiseuille (3D stage 1) | Series solution | 2.1e-4 at 32 nodes, second order |

Run with `ctest --test-dir build --output-on-failure` or
`pytest tests/ -q`. The plots on the README are made by [`validation/*.py`](../validation/)
(no matplotlib needed).

## Reproducibility

Every `sim.run()` writes a `config/run_manifest.json` into the
output directory containing:

- Git SHA + branch + dirty flag
- Compiler ID, version, full resolved CXX flags
- OpenMP on/off and thread count
- All declared parameters (units, geometry, fluid, particles, …)
- All RNG seeds

Since v1.2 a run with the same seed and the same build gives the same
result for any number of OpenMP threads, and a checkpoint restart is
bit-exact. For identical results on another machine, build with
`-DSOFTFLOW_STRICT_FP=ON`.
