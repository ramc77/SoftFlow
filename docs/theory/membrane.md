# Membrane mechanics — spring network with selectable constitutive law

This page is the 2D ring of the 2D and quasi-2D modes. 3D triangulated
membranes are described in [3d.md](3d.md#membranes).

## Discretization

A capsule is a closed loop of `N` Lagrangian nodes
`X_k = (x_k, y_k)`, connected by edges. Forces are accumulated on
each node from four sources:

1. **Stretching** (selectable model)
2. **Bending** (Laplacian or Helfrich curvature)
3. **Area conservation**
4. **Perimeter conservation** (optional)
5. **Membrane viscosity** (Kelvin–Voigt strain-rate damping)

(`src/membrane/capsule.h:`, `src/membrane/capsule.cpp`.)

All force computations use a **periodic-x minimum-image** convention
(`Capsule::minImageDiff`, `capsule.h:124–132`) so capsules straddling
the periodic seam still see consistent geometry.

## Stretching laws (`MembraneParams::model`)

Let `λ = L / L₀` for an edge with current length `L` and rest length
`L₀`. The implemented force-along-edge laws are:

| Model         | Force                                            | Reference                        |
| ------------- | ------------------------------------------------ | -------------------------------- |
| `HOOKEAN`     | `F = k_stretch (L/L₀ − 1)`                       | linear, default                   |
| `NEO_HOOKEAN` | `F = G_s (λ − 1/λ³)`                             | Barthes-Biesel 2016              |
| `SKALAK`, λ ≥ 1 | `F = G_s λ (λ² − 1) (1 + C_skalak)`            | Skalak, Tozeren, Zarda, Chien 1973 |
| `SKALAK`, λ < 1 | `F = ½ G_s (1 + C_skalak) (λ − λ⁻³)`           | since v1.1, see below |
| `WLC`         | `F = (k_BT/p) [ 1/(4(1−x)²) − ¼ + x ] − k_pow / L`, `x = L/L_max` | Fedosov, Caswell, Karniadakis 2010 |

(`capsule.cpp:286, 312–313, 350, 396–400`.) For biological capsules
(red blood cells, drug carriers) **Skalak** is the recommended
default: it is strain-hardening and area-stiff, matching the RBC
membrane response observed in single-cell stretch experiments.

All laws are the plane-strain restriction of the surface law to one edge
(stretch `λ₁ = λ` along the edge, transverse stretch `λ₂ = 1`; Barthès-Biesel,
Diaz & Dhenin, JFM 460, 2002). Their small-strain edge stiffness
`dF/dλ` at `λ = 1` is `k_stretch` (Hookean), `4 G_s` (neo-Hookean) and
`2 G_s (1 + C_skalak)` (Skalak, so `4 G_s` for `C = 1`). When `wlc_kBT_p`
is left at 0, WLC sets it so that its small-strain stiffness is also `4 G_s`,
counting the power term (since v2.0.3; before, WLC rings were about 2.5
times softer than neo-Hookean rings with the same `G_s`).

## Benchmarks for 2D capsules

A SoftFlow capsule is a 2D ring, so compare it with 2D results, not with
3D spherical-capsule results such as `D = 25 Ca / 4` or Lac et al. (2004).
A ring whose only elasticity is tension along the membrane and that encloses
a fixed area can change shape with a uniform stretch that is only second
order in the deformation, so `D` is not linear in `Ca` at small `Ca`.
The standard 2D case is a circular ring with the linear tension law
`T = E (λ − 1)` (SoftFlow's `HOOKEAN` law with `k_stretch = E`), no bending,
in unbounded shear, with `Ca = μ γ̇ R / E`: Breyiannis & Pozrikidis,
Theor. Comput. Fluid Dyn. 13, 327 (2000), and Mendez, Gibaud & Nicoud,
J. Comput. Phys. (2014), doi:10.1016/j.jcp.2013.08.061 (Fig. 8, Ca = 0.003125
to 0.125). `tests/verification/test_capsule_shear_2d.cpp` runs this case at
2R/H = 0.1, checks steadiness, area and resolution (R = 8 and 12), and writes
`D` and the tilt angle to `capsule_shear_2d.csv` for comparison with those
curves (at Ca = 0.05: D = 0.40, tilt 29.5 degrees).

The reduced Skalak law loses stiffness below `λ = 1/√3`, so a strongly
compressed edge could collapse. The compression branch has the same
value and slope at `λ = 1` and diverges as `λ → 0`.

## Bending

`E_b = (k_bend / 2) Σ_i (θ_i − θ0_i)² / Δs0_i`, with `θ_i` the turning angle
at node `i`. The nodal forces are the exact gradient, so they exert no net
force or torque. The initial shape is stress-free, unless `use_helfrich`
is set with a spontaneous curvature `κ₀ ≠ 0`; then `θ0_i = κ₀ Δs0_i`.

## Area & perimeter conservation

Reference area `A₀` and perimeter `P₀` are computed at construction
(Shoelace formula with periodic-x unwrap). Penalties:

```
F_area      = − k_area      (A − A₀) / A₀ · n̂_node ds_node,
F_perimeter = − k_perimeter (P − P₀) / P₀ · t̂_node.
```

(`capsule.cpp:489–533`.)

## Membrane viscosity (Kelvin–Voigt)

A strain-rate damping along each edge:

```
F_visc = η_membrane (L − L_prev) / L₀.
```

`L_prev` is initialized on the first call (no impulse on init).
(`capsule.cpp:583–600`.)

## Deformation damping

`gamma_visc` damps only the deformation part of the node velocities
(translation and rotation are removed first), so it exerts no net force
or torque. In v1.0 it damped the full velocity and slowed the capsule.

## Time integration

Forward-Euler: `X_k(t+Δt) = X_k(t) + U_k(t) Δt`, where `U_k` is
interpolated from the lattice via the IBM. (`capsule.cpp:245`,
called from `simulation.cpp:389`.) Adequate for the soft-spring time
scales and the IBM-LBM Δt = 1; a velocity-Verlet upgrade is on the
Phase-2 list for stiff-membrane / drug-delivery cases.

## Wall clamping

After each step, `simulation.cpp:392–402` clamps node y-positions
to `[1.5, ny−1.5]` when `periodic_y` is off. This silently masks
LBM-IBM blow-ups; a future fix should log occurrences and prefer
soft wall repulsion (already available via `RepulsionForce`).

## V&V cases

`tests/verification/test_membrane_constitutive.cpp` (the laws),
`test_capsule_shear_2d.cpp` and `test_capsule_shear_convergence.cpp`.

## References

- R. Skalak, A. Tozeren, R. P. Zarda, S. Chien, *Biophys. J.* **13**,
  245 (1973).
- D. Barthès-Biesel, *Annu. Rev. Fluid Mech.* **48**, 25 (2016).
- D. A. Fedosov, B. Caswell, G. E. Karniadakis, *Biophys. J.* **98**,
  2215 (2010).
- W. Helfrich, *Z. Naturforsch.* **28c**, 693 (1973).
- C. Pozrikidis, *Modeling and Simulation of Capsules and Biological
  Cells* (Chapman & Hall, 2003).
