# SoftFlow 3D, stage 1: the 3D fluid

Stage 1 adds a three-dimensional lattice Boltzmann fluid,
`pysoftflow.Fluid3D` in Python and `softflow::nd::Fluid3D<L>` in C++
(`src/nd/fluid3d.h`). Particles in 3D come in stages 2 to 4. The 2D and
quasi-2D code is not touched, and its results stay bit for bit those of
v2.0.3 (checked by `regression-2d` in CI).

## What it does

| Part | Choice |
| --- | --- |
| Lattice | D3Q19 (default) or D3Q27 |
| Collision | BGK, TRT (magic parameter Lambda = 3/16 by default) or regularised BGK; Guo forcing in all three |
| Viscosity | Newtonian, power law, Carreau; local relaxation time from the non-equilibrium stress, one step behind, clamped to `[tau_min, tau_max]` |
| Walls | half-way bounce-back on any face, half a lattice spacing outside the first and last node layers, with an optional wall velocity |
| Obstacles | any solid mask, half-way bounce-back |
| Open planes | velocity inlet (uniform or a profile over y and z) at x = 0 and pressure outlet at x = nx - 1, non-equilibrium extrapolation (Guo, Zheng and Shi 2002) |
| Forcing | uniform body force density |
| Storage | structure of arrays, 64-bit indices, OpenMP over z; results are the same bits for any thread count |
| Output | NumPy arrays of shape (nz, ny, nx); `write_vti()` for ParaView |

```python
import pysoftflow as sf
fl = sf.Fluid3D(1, 32, 32, tau=0.8, collision="trt")
fl.boundary(x="periodic", y="wall", z="wall")
fl.body_force(1e-6)
fl.run(30000)
fl.write_vti("duct.vti")
```

`examples/3d/duct_flow.py` runs this case and compares it with the series
solution.

## Verification (`tests/v30/test_fluid3d.cpp`)

| Case | Result |
| --- | --- |
| Square duct, TRT D3Q19, N = 8, 16, 32, 64 nodes across | L2 error 4.0e-3, 8.8e-4, 2.1e-4, 5.2e-5; order 2.19, 2.07, 2.02 |
| Square duct, N = 32, other operators | BGK 9.3e-4, regularised 4.5e-4, D3Q27 TRT 3.2e-5 |
| 3D Taylor-Green vortex in the xy, yz and xz planes, BGK | decay-rate error 1.6e-4 at N = 32, the same in all three planes |
| Taylor-Green, TRT, N = 16, 32, 64 | 8.6e-3, 2.1e-3, 5.0e-4 (order 2) |
| Velocity inlet and pressure outlet duct | flux equal in every interior section to 2e-11; delivered flux 3.9% (N = 8) and 1.0% (N = 16) below the prescribed profile, a second-order inlet error (order 1.9); pressure gradient within 1.8% of the duct law at N = 16 |
| Power-law slit, n = 0.7 | L2 error 6.8e-4 against the analytic profile |
| Carreau with lambda = 0 | identical to the Newtonian solver |
| Couette between moving walls | exact to 2e-14 |
| Closed box with a body force | mass conserved to 1e-13 |
| Duct built from a solid mask | identical to the duct built from face walls |
| OpenMP 1 and 4 threads | same bits |

Notes:

- With BGK the half-way wall position depends on tau; TRT with
  Lambda = 3/16 makes Poiseuille flow exact on walls at any tau. Use TRT
  for walled flows.
- A velocity inlet loses a little flux next to the walls (1% at 16 nodes
  across, falling as N^-2). Use 16 or more nodes across, or give a
  slightly larger inlet velocity.
- Over long open ducts the weakly compressible fluid's density falls along
  the duct (about 3 G L), so a pressure drop read from density is a few
  percent off at coarse resolution and improves with N.

## Next: stage 2

The immersed boundary in 3D (64-node stencil, wall renormalisation) and
rigid spheres, checked against Stokes drag with the Hasimoto correction and
settling between plates.
