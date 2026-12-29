#!/usr/bin/env python3
"""Fingerprints of 2D and quasi-2D results, to prove that later work leaves them unchanged.

SoftFlow 3.0 adds a 3D mode beside the 2D and quasi-2D modes. The 2D and
quasi-2D results must stay those of v2.0.3 (main at 53e2341). This script
runs a fixed set of small cases that touch every 2D feature and records,
for every field it can read through the public Python API:

  * a SHA-256 of the raw float64 bytes (bit-for-bit check), and
  * the sum, the L2 norm and up to 48 strided values, written as exact
    hexadecimal floats (tolerance check for fast-math builds).

The script uses only API that exists at 53e2341, so the same file runs on
the reference commit and on any later commit.

    python tools/golden/fingerprint.py run  -o out.json [--cases a,b]
    python tools/golden/fingerprint.py compare ref.json new.json --exact
    python tools/golden/fingerprint.py compare ref.json new.json --rtol 1e-12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile

import numpy as np

SAMPLES = 48


# ── cases ─────────────────────────────────────────────────────────────────

def _sim():
    from pysoftflow.setup import SoftFlowSimulation
    return SoftFlowSimulation()


def _finish(sim, out):
    if getattr(sim, "_seed", None) is None:
        sim.seed(20261229)   # fixed seed: no entropy seeding
    sim.output(directory=out, interval=0)
    sim.initialize()
    return sim


def case_channel_bgk(out):
    """Inlet/outlet channel with walls, BGK, a circular pillar."""
    s = _sim()
    s.domain(64, 24)
    s.boundary(x="inlet_outlet", y="wall")
    s.fluid(tau=0.8, inlet_velocity=0.01)
    s.obstacle("circle", center=(32, 12), radius=4)
    return _finish(s, out), 300


def case_periodic_mrt(out):
    """Body-force channel, MRT collision with the TRT wall parameter."""
    s = _sim()
    s.domain(48, 20)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.9, collision="mrt")
    s.body_force(fx=1e-5)
    return _finish(s, out), 300


def case_regularized(out):
    """Body-force channel, regularised BGK."""
    s = _sim()
    s.domain(48, 20)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.7, collision="regularized")
    s.body_force(fx=1e-5)
    return _finish(s, out), 300


def _with_fluid_params(sim, out, **fluid):
    """Build, change FluidParams fields that have no keyword yet, then create the core."""
    sim.seed(20261229)
    sim.output(directory=out, interval=0)
    sim._validate_config()
    sim._build_params()
    fp = sim._params.fluid
    for k, v in fluid.items():
        setattr(fp, k, v)
    sim._params.fluid = fp
    sim._build_simulation()
    sim._initialized = True
    return sim


def case_power_law(out):
    """Shear-thinning power-law fluid with one capsule (viscosity contrast)."""
    import softflow_core as sc
    s = _sim()
    s.domain(60, 30)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.8)
    s.body_force(fx=5e-6)
    s.particle_type("cap", model="neo_hookean", G_s=0.01, viscosity_ratio=2.0)
    s.particle("cap", center=(30.0, 15.0), radius=6.0)
    s.viscosity_contrast(enabled=True, update_interval=5)
    return _with_fluid_params(s, out, non_newtonian_model=sc.NonNewtonianModel.POWER_LAW,
                              nn_K=0.05, nn_n=0.7), 300


def case_capsule_laws(out):
    """Four capsules with the Hookean, neo-Hookean, Skalak and WLC laws, DEM contact."""
    s = _sim()
    s.domain(96, 40)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.8)
    s.body_force(fx=4e-6)
    s.particle_type("h", model="hookean", k_stretch=0.05)
    s.particle_type("nh", model="neo_hookean", G_s=0.01)
    s.particle_type("sk", model="skalak", G_s=0.01, use_helfrich=True)
    s.particle_type("wlc", model="wlc", G_s=0.01)
    s.particle("h", center=(15.0, 12.0), radius=5.0)
    s.particle("nh", center=(39.0, 27.0), radius=5.0)
    s.particle("sk", center=(63.0, 12.0), radius=5.0)
    s.particle("wlc", center=(85.0, 27.0), radius=5.0)
    s.interaction("particle-particle", style="dem", friction_coeff=0.3)
    return _finish(s, out), 300


def case_shapes(out):
    """Red-cell, ellipse and rigid particles."""
    s = _sim()
    s.domain(80, 36)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.8)
    s.body_force(fx=4e-6)
    s.particle_type("rbc", model="skalak", G_s=0.01, shape="rbc")
    s.particle_type("ell", model="neo_hookean", G_s=0.01, shape="ellipse", aspect_ratio=0.6)
    s.particle_type("rig", is_rigid=True)
    s.particle("rbc", center=(16.0, 18.0), radius=7.0)
    s.particle("ell", center=(40.0, 18.0), radius=6.0)
    s.particle("rig", center=(64.0, 18.0), radius=5.0)
    return _finish(s, out), 300


def case_adhesion_clog(out):
    """The v1.2 API test: obstacle, generated Skalak cells, adhesion, clog monitor."""
    s = _sim()
    s.domain(160, 60)
    s.boundary(x="periodic", y="wall")
    s.obstacle("circle", center=(80, 22), radius=16)
    s.fluid(tau=0.8)
    s.body_force(fx=2e-6)
    s.particle_type("cell", model="skalak", G_s=0.02)
    s.region("up", x=(10, 60), y=(5, 55))
    s.generate("cell", count=6, region="up", radius=5.0)
    s.interaction("particle-particle", style="dem", friction_coeff=0.3,
                  static_friction_coeff=0.4)
    s.adhesion(k_on=0.01, k_off=0.005, d_bond=3.0, obstacle_adhesion=True,
               receptor_spacing=1.0)
    s.clog_monitor(throat_x=80, throat_y=(38.5, 58.5), surfaces=(0, -2),
                   clog_min_steps=500, declog="body_force")
    s.seed(11)
    return _finish(s, out), 300


def case_scalar(out):
    """Scalar transport in a periodic channel with one capsule."""
    s = _sim()
    s.domain(60, 24)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.8)
    s.body_force(fx=5e-6)
    s.scalar_transport(enabled=True, diffusivity=0.05, initial_concentration=0.2)
    s.particle_type("cap", model="neo_hookean", G_s=0.01)
    s.particle("cap", center=(30.0, 12.0), radius=5.0)
    return _finish(s, out), 300


def case_moving_wall(out):
    """Couette flow between moving walls with a capsule (capsule in shear)."""
    s = _sim()
    s.domain(48, 32)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.9)
    s.moving_wall(top_velocity=0.01, bottom_velocity=-0.01)
    s.particle_type("cap", model="neo_hookean", G_s=0.01)
    s.particle("cap", center=(24.0, 16.0), radius=6.0)
    return _finish(s, out), 300


def case_quasi2d_darcy(out):
    """Quasi-2D (Hele-Shaw) flow around a pillar."""
    s = _sim()
    s.domain(40, 24)
    s.boundary(x="periodic", y="wall")
    s.fluid(tau=0.8)
    s.body_force(fx=1e-6)
    s.obstacle("circle", center=(20, 12), radius=4)
    s.quasi2d(gap=6.0)
    return _finish(s, out), 300


def case_quasi2d_columns(out):
    """Quasi-2D lubricated columns: two discs with thickness and films."""
    s = _sim()
    s.domain(64, 40)
    s.boundary(x="periodic", y="periodic")
    s.fluid(tau=1.0)
    s.body_force(fx=1e-6)
    s.quasi2d(gap=12.0, gap_inertia=False)
    s.particle_type("disc", model="hookean", k_stretch=0.02, k_bend=0.05,
                    thickness=6.0, film=3.0)
    s.particle("disc", center=(20.5, 20.5), radius=8.0)
    s.particle("disc", center=(44.5, 20.5), radius=8.0)
    return _finish(s, out), 300


CASES = {name[5:]: fn for name, fn in sorted(globals().items()) if name.startswith("case_")}


# ── fingerprints ──────────────────────────────────────────────────────────

def _hex(v):
    return float(v).hex()


def _print_array(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    flat = a.ravel()
    n = flat.size
    stride = max(1, n // SAMPLES)
    idx = list(range(0, n, stride))[:SAMPLES]
    return {
        "shape": list(a.shape),
        "sha256": hashlib.sha256(flat.tobytes()).hexdigest(),
        "sum": _hex(flat.sum()) if n else _hex(0.0),
        "l2": _hex(math.sqrt(float(np.dot(flat, flat)))) if n else _hex(0.0),
        "sample_index": idx,
        "sample": [_hex(flat[i]) for i in idx],
    }


def fingerprint(sim):
    core = sim.core
    f = core.field()
    arrays = {
        "density": f.density(),
        "velocity_x": f.velocity_x(),
        "velocity_y": f.velocity_y(),
        "distributions": f.distributions(),
    }
    caps = core.capsules()
    pos, vel = [], []
    for c in range(caps.numCapsules()):
        cap = caps[c]
        pos.append(np.asarray(cap.node_positions_array(), dtype=np.float64).reshape(-1))
        vel.append(np.array([[cap.nodeVelocity(k).x, cap.nodeVelocity(k).y]
                             for k in range(cap.numNodes())], dtype=np.float64).reshape(-1))
    if pos:
        arrays["node_positions"] = np.concatenate(pos)
        arrays["node_velocities"] = np.concatenate(vel)
    if sim._scalar_config.get("enabled") if isinstance(getattr(sim, "_scalar_config", None), dict) else False:
        arrays["concentration"] = sim.get_concentration(0)
    return {
        "step": int(sim.current_step),
        "num_capsules": int(caps.numCapsules()),
        "state_hash": str(core.stateHash()),
        "arrays": {k: _print_array(v) for k, v in arrays.items()},
    }


def run(names, threads):
    if threads:
        os.environ["OMP_NUM_THREADS"] = str(threads)
    import softflow_core  # noqa: F401  (fail early if the module is missing)
    import pysoftflow
    result = {
        "softflow_version": getattr(pysoftflow, "__version__", "?"),
        "platform": f"{sys.platform}-{platform.machine()}",
        "python": platform.python_version(),
        "cases": {},
    }
    core = sys.modules["softflow_core"]
    if hasattr(core, "build_info"):          # v3.0 stage 0 and later
        info = core.build_info()
        result["compiler"] = info["compiler"]
        result["fast_math"] = bool(info["fast_math"])
        result["cxx_flags"] = info["cxx_flags"]
    for name in names:
        with tempfile.TemporaryDirectory() as out:
            sim, steps = CASES[name](out)
            for _ in range(steps):
                sim.step()
            result["cases"][name] = fingerprint(sim)
        print(f"  {name}: {result['cases'][name]['step']} steps", file=sys.stderr)
    return result


# ── comparison ────────────────────────────────────────────────────────────

def compare(ref, new, exact, rtol):
    bad = []
    for name, rc in ref["cases"].items():
        nc = new["cases"].get(name)
        if nc is None:
            bad.append(f"{name}: missing")
            continue
        for key in ("step", "num_capsules"):
            if rc[key] != nc[key]:
                bad.append(f"{name}: {key} {rc[key]} != {nc[key]}")
        # Velocity components that are zero in the physics (v_y in a channel)
        # hold only round-off; judge them on the case's velocity scale.
        vscale = max([float.fromhex(a["l2"]) / math.sqrt(max(1, math.prod(a["shape"])))
                      for k, a in rc["arrays"].items() if k.startswith("velocity")] or [0.0])
        for an, ra in rc["arrays"].items():
            na = nc["arrays"].get(an)
            if na is None:
                bad.append(f"{name}/{an}: missing")
                continue
            if ra["shape"] != na["shape"]:
                bad.append(f"{name}/{an}: shape {ra['shape']} != {na['shape']}")
                continue
            if exact:
                if ra["sha256"] != na["sha256"]:
                    bad.append(f"{name}/{an}: bytes differ")
                continue
            scale = float.fromhex(ra["l2"]) / math.sqrt(max(1, math.prod(ra["shape"])))
            if an.startswith("velocity"):
                scale = max(scale, vscale)
            pairs = [("sum", ra["sum"], na["sum"]), ("l2", ra["l2"], na["l2"])]
            pairs += [(f"[{i}]", a, b) for i, a, b in zip(ra["sample_index"], ra["sample"], na["sample"])]
            for label, a, b in pairs:
                a, b = float.fromhex(a), float.fromhex(b)
                ref_mag = max(abs(a), scale)
                if label == "sum":
                    ref_mag = max(abs(a), scale * math.sqrt(max(1, math.prod(ra["shape"]))))
                if not (abs(a - b) <= rtol * ref_mag) and not (math.isnan(a) and math.isnan(b)):
                    bad.append(f"{name}/{an}{label}: {a!r} vs {b!r}")
                    break
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the cases and write fingerprints")
    r.add_argument("-o", "--output", required=True)
    r.add_argument("--cases", default="all")
    r.add_argument("--threads", type=int, default=0, help="OMP_NUM_THREADS (0 = leave as is)")
    c = sub.add_parser("compare", help="compare two fingerprint files")
    c.add_argument("ref")
    c.add_argument("new")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--exact", action="store_true", help="bit for bit (strict floating-point builds)")
    g.add_argument("--rtol", type=float, help="relative tolerance (fast-math builds)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        names = list(CASES) if a.cases == "all" else a.cases.split(",")
        data = run(names, a.threads)
        with open(a.output, "w") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
            fh.write("\n")
        return 0
    with open(a.ref) as fh:
        ref = json.load(fh)
    with open(a.new) as fh:
        new = json.load(fh)
    bad = compare(ref, new, a.exact, a.rtol)
    mode = "bit for bit" if a.exact else f"rtol {a.rtol:g}"
    if bad:
        print(f"2D results CHANGED ({mode}), {len(bad)} difference(s):")
        for b in bad[:50]:
            print("  " + b)
        return 1
    print(f"2D and quasi-2D results unchanged ({mode}): {len(ref['cases'])} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
