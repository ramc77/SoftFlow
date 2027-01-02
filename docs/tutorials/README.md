# SoftFlow tutorials

Short, runnable lessons for new users. Each takes 5-15 minutes on a laptop.
Run them in order the first time.

| # | Tutorial | You learn | Version |
|---|---|---|---|
| 0 | [Install and check](00_install.md) | Build, run the tests, find the outputs | all |
| 1 | [Your first channel](01_first_channel.md) | Domain, fluid, capsules, running, pictures and a movie | v1.2 |
| 2 | [Sticky, frictional particles](02_adhesion_and_friction.md) | Receptor adhesion, obstacle adhesion, static friction | v1.2 |
| 3 | [A clogging experiment](03_clogging.md) | Throat, clog monitor, declog pulse, avalanche statistics | v1.2 |
| 4 | [Parameter sweeps](04_sweeps.md) | Batch runner, seeds, summary tables, threshold checks | v1.2 |
| 5 | [Quasi-2D (Hele-Shaw) mode](05_quasi2d.md) | One switch for flow between plates; tilted hopper | v2.0 |
| 6 | [3D flow and particles](06_3d_flow_and_particles.md) | `dim=3`, duct flow, rigid spheres and ellipsoids | 3.0 (unreleased) |
| 7 | [Capsules and red cells in 3D](07_3d_capsules.md) | Deformable membranes, red cells, stiff-membrane setting | 3.0 (unreleased) |

Reference pages: [Python API](../api/python_api.md),
[clogging features](../clogging.md), [quasi-2D model](../quasi2d.md),
[theory notes](../theory/README.md).

SoftFlow has three modes: **2D** (tutorials 1-4), **quasi-2D**, flow between
two plates (tutorial 5), and **3D** (tutorials 6 and 7).

All tutorials use lattice units (dx = dt = 1). Use `sim.units(...)` to
convert to SI (see the API reference).
