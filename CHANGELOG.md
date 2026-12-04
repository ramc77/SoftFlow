# Changelog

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
