# Tutorial 3: a clogging experiment

Soft, sticky capsules are driven through a constriction between two posts.
Arches form and block the throat; the clog monitor detects each clog, applies
the same short reversed-force pulse to clear it, and logs everything needed
for clogging statistics.

![Clogging demo](../media/v12_clog.gif)

The full script is [`validation/v12_clog_demo.py`](../../validation/v12_clog_demo.py):

```bash
PYTHONPATH=build/python OMP_NUM_THREADS=4 python validation/v12_clog_demo.py --steps 80000
```

## 1. Geometry and the throat

```python
R, NX, NY = 6.0, 320, 96
W = 1.7 * 2 * R                         # aperture: w/d = 1.7
y0, y1 = (NY - W) / 2, (NY + W) / 2
sim.obstacle("rect", p1=(195, 0),  p2=(205, y0))   # obstacle 0
sim.obstacle("rect", p1=(195, y1), p2=(205, NY))   # obstacle 1
```

Obstacles are numbered in the order you add them. The walls are -1 (bottom)
and -2 (top).

## 2. The clog monitor

```python
sim.clog_monitor(throat_x=200, throat_y=(y0, y1), surfaces=(0, 1),
                 clog_flux_fraction=0.35, clog_min_steps=1500,
                 declog="body_force", declog_strength=-1.5, declog_steps=1500)
```

- At `initialize()` it solves the flow **without particles** to get the
  baseline flux Q0 through the throat.
- A clog is: Q/Q0 < `clog_flux_fraction`, an arch of touching or bonded
  capsules spanning the two `surfaces`, for at least `clog_min_steps`.
- Then the body force is multiplied by `declog_strength` (here reversed at
  1.5 times) for `declog_steps`. Use the same pulse at every parameter point.
- For a gravity-driven hopper (no net fluid flux, Q0 = 0) the monitor uses
  the passage rule instead: an arch and no passage for `clog_min_steps`
  (`criterion="passages"`, chosen automatically when Q0 = 0).

Files in the output directory:

| File | One row per |
|---|---|
| `clog_events.csv` | clog: start, detection and end step, avalanche size, arch size and members, bonds in the arch, local packing fraction |
| `clog_passages.csv` | capsule crossing (+1 forward, -1 back) |
| `clog_flux.csv` | `flux_output_interval` steps: Q, Q/Q0, state, arch size, local packing, passages so far |

![Flux and clogs](../media/v12_clog_flux.svg)

## 3. Statistics

```python
from pysoftflow.analysis import clogging as cl

ev = cl.read_events("out/clog_events.csv")
s = cl.avalanche_sizes(ev, discard_first=1)    # drop the start-up avalanche
print(cl.clog_probability(s))                  # p = 1/(<s>+1), bootstrap 95 % CI
print(cl.exponential_check(s))                 # is the distribution geometric?

# Does the answer depend on the clog-lifetime threshold?
pas = cl.read_passages("out/clog_passages.csv")
for T in (1500, 3000, 6000):
    print(T, cl.clog_probability(cl.avalanche_sizes(cl.events_with_threshold(ev, pas, T))))
```

Quote p only when `exponential_check` passes and you have 50-100 clogs per
point; the demo's handful of clogs is for illustration only.

## 4. Before a production run

- Check `sim.groups()`: `Ma_max < 0.05`, `compressibility < 0.01`, and
  report `Re_throat`, `Ca`, `Da`, `bell_ratio`, `w_over_d_eff`.
- Use the local packing fraction (in the events file), not the global one.
- Repeat with membrane radius 6, 9 and 12 to check resolution.
- Keep the manifest of every run.
