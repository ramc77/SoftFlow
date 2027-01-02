# Immersed boundary method — Peskin 4-pt direct forcing

This page is the 2D engine. For 3D, including the semi-implicit membrane
force, see [3d.md](3d.md#immersed-boundary).

## Coupling

A capsule is represented by a closed loop of Lagrangian nodes
`X_k(t)`. The internal membrane forces `f_k = −∂E/∂X_k` (springs,
bending, area, perimeter, viscosity) are already integrated over the
membrane element of node `k`, so since v1.1 they are spread with unit
weight (v1.0 multiplied them by the arc length `Δs_k`) to
the Eulerian lattice as a body force, and the lattice velocity is
interpolated back to advect the nodes:

```
F(x) = Σ_k δ(x − X_k) f_k               (spread)
U(X_k) = Σ_x δ(x − X_k) u(x) Δx²        (interpolate)
dX_k / dt = U(X_k).                      (move)
```

(`src/coupling/immersed_boundary.cpp:25–189`.) The body force `F`
enters the LBM via Guo forcing (see [lbm.md](lbm.md)).

## Regularized δ

We use Peskin's 4-point regularized delta (Peskin 2002):

```
φ(r) = ⅛ [ 3 − 2|r| + √(1 + 4|r| − 4r²) ],          0 ≤ |r| ≤ 1,
       ⅛ [ 5 − 2|r| − √(−7 + 12|r| − 4r²) ],        1 ≤ |r| ≤ 2,
       0,                                            |r| > 2,
δ_2D(x, y) = φ(x) φ(y).
```

(`src/coupling/delta_function.h:18–58`.) The same kernel is used for
spreading and interpolation, so momentum exchange is symmetric.

A 1024-bin lookup table avoids the `sqrt` in the inner loop with
< 0.1 % relative interpolation error.

## Deformable and rigid capsules

Deformable membranes are coupled by the spread membrane force alone;
they move with the interpolated fluid velocity.

Rigid capsules also receive a constraint force (multi-direct forcing,
Luo et al. 2007; Uhlmann 2005): the interpolated velocity is projected
onto a rigid-body motion, and `ΔF_k = 2ρ (U_k − u_k) Δs_k` is spread for
`params.ibm_iterations` passes. v1.0 also applied a velocity correction
to deformable capsules when `ibm_iterations > 1`, which acted as a
spurious drag.

## Periodic-x minimum-image

Both arc-length differences (`minImageDs`) and the spread/interpolate
loops wrap the x coordinate through `params.nx`. Y is **not** wrapped
(channel walls are at y=0 and y=ny−1). (`immersed_boundary.cpp:16–23,
119–121`.)

## Known limitations (to revisit)

- **δ-stencil clipping at y-walls.** When a capsule node sits within
  2 lattice units of a wall, the part of the 4×4 stencil that would
  fall in `y < 0` or `y ≥ ny` is silently dropped, breaking momentum
  conservation. Soft wall repulsion ordinarily keeps nodes off the
  wall; a Phase-2 fix should add a wall-image extension or report the
  closest-approach distance per step.
- **No Guo correction inside IBM.** The IBM spread uses the standard
  direct-forcing formulation, not the modified scheme of
  Guo et al. (Eur. J. Mech. B/Fluids 2008) which includes a
  sub-lattice viscous correction. Acceptable for qualitative work;
  expect a few-percent under-prediction of viscous drag at low
  Reynolds.
- **Forward-Euler node integration.** `capsules.moveAllNodes(dt)`
  advances `X_k += U(X_k) Δt` without any velocity-Verlet or
  symplectic step. Adequate for the soft-spring time scales used here
  but fragile for stiff Skalak coefficients.

## V&V cases

`tests/verification/test_ibm_momentum_conservation.cpp`, and the capsule
shear cases `test_capsule_shear_2d.cpp` and
`test_capsule_shear_convergence.cpp`.

## References

- C. S. Peskin, *Acta Numerica* **11**, 479 (2002).
- M. Uhlmann, *J. Comput. Phys.* **209**, 448 (2005).
- K. Luo, Z. Wang, J. Fan, K. Cen, *Phys. Rev. E* **76**, 066709 (2007).
- T. Krüger, PhD thesis, RWTH Aachen (2012).
