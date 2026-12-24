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

Reference pages: [Python API](../api/python_api.md),
[clogging features](../clogging.md), [quasi-2D model](../quasi2d.md),
[theory notes](../theory/).

All tutorials use lattice units (dx = dt = 1). Use `sim.units(...)` to
convert to SI (see the API reference).
