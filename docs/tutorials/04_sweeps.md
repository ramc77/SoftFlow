# Tutorial 4: parameter sweeps

`pysoftflow.batch` runs a grid of parameter points, several seeds each, in
parallel processes, and builds the summary table from the per-run event logs.

Script: [`scripts/t04_sweep.py`](scripts/t04_sweep.py).

```python
from pysoftflow.batch import grid, run_sweep, rebuild_summary

def build(point, out_dir, seed):      # module-level, so worker processes can import it
    sim = make_throat_sim(w_over_d=point["w"], G_s=point["Gs"])   # your set-up
    sim.clog_monitor(...)
    sim.seed(seed)
    sim.output(directory=out_dir, interval=0)
    return sim

points = grid(w=[1.5, 1.8], Gs=[0.01, 0.05])
rows = run_sweep(build, points, root="sweep1", steps=200000,
                 seeds=[1, 2, 3], target_events=80, workers=4)
```

Layout:

```
sweep1/
  sweep.json                      grid, seeds, steps
  runs/w1.5_Gs0.01_s1/            one folder per point and seed
     config/run_manifest.json     + "sweep" block: point, seed, threads, Re, Ma, Da
     clog_events.csv  clog_passages.csv  clog_flux.csv
  summary.csv                     one row per run, rebuilt from the event logs
```

Change the clog definition later without rerunning:

```python
rebuild_summary("sweep1", thresholds=[3000, 6000])
```

Tips:

- Give each worker one thread (`OMP_NUM_THREADS=1`); results do not depend
  on the thread count.
- Seeds make runs repeatable; different seeds give independent samples.
- Vary softness through `G_s` at fixed driving, so Re and Ma stay fixed.
