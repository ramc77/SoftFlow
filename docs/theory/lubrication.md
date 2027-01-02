# Lubrication — 2-D squeeze-film correction

This page is the 2D law. The 3D sphere law is in
[3d.md](3d.md#contact-lubrication-adhesion).

## Why lubrication?

The IBM cannot resolve the diverging hydrodynamic stress in the thin
fluid film between two close-approaching surfaces, because the film
drops below the lattice resolution Δx. Without an explicit
correction, capsules can spuriously interpenetrate or merge in the
streaming step. The textbook fix is a sub-lattice closure — a
short-range correction force that recovers the analytical
lubrication divergence as the gap `h` shrinks (Brenner 1961; Aidun
& Clausen, *Annu. Rev. Fluid Mech.* 2010).

## Force law (since v1.1)

For surfaces approaching with normal velocity `v_n` at gap `h`:

```
F   = − ξ(h) v_n
ξ   = 3√2 π μ [ (a/h)^(3/2) − (a/h_threshold)^(3/2) ],   h ≥ h_min,   ξ ≤ ξ_max
a   = r_i r_j / (r_i + r_j)      (two capsules)
a   = r                          (capsule and channel wall)
```

The subtracted term makes the correction vanish continuously at
`h_threshold`, where the lattice resolves the film. `ξ_max` (default 1)
keeps the explicit time integration stable. v1.0 used the 3-D sphere law
`6πμ a v_n / h`, which does not apply to 2-D capsules.

Implemented in `src/membrane/lubrication.cpp`; checked by
`tests/verification/test_lubrication_brenner.cpp`.

## References

- H. Brenner, *Chem. Eng. Sci.* **16**, 242 (1961).
- C. K. Aidun, J. R. Clausen, *Annu. Rev. Fluid Mech.* **42**, 439
  (2010).
- J. Kromkamp, D. T. M. van den Ende, D. Kandhai, R. G. M. van der
  Sman, R. M. Boom, *J. Fluid Mech.* **529**, 253 (2005).
