"""Clogging statistics from the v1.2 ClogMonitor logs (numpy only).

The C++ monitor writes, per run,

    <prefix>_events.csv    one row per clog event
    <prefix>_passages.csv  one row per throat crossing
    <prefix>_flux.csv      throat flux time series

Everything here is computed FROM THESE LOGS, so the statistics can be
recomputed after changing a definition (e.g. the clog-lifetime threshold)
without rerunning the simulation.

Framework: in the Zuriguel picture the number s of particles that pass
between two clogs (the avalanche size) is geometrically distributed,
P(s) = p (1 - p)^s, so the clogging probability per particle is
p = 1 / (<s> + 1) and <s> is its maximum-likelihood estimator.
(Zuriguel et al., Sci. Rep. 4, 7324 (2014); Souzy & Marin, J. Fluid Mech.
953, A40 (2022) for suspensions.)
"""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

__all__ = [
    "read_events", "read_passages", "read_flux",
    "avalanche_sizes", "clog_probability", "exponential_check",
    "events_with_threshold", "summarize_run", "summarize_runs", "write_summary_csv",
    "ClogProbability",
]


def _read_csv(path: str) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_events(path: str) -> List[dict]:
    """Rows of ``*_events.csv`` with numeric fields converted."""
    out = []
    for r in _read_csv(path):
        out.append(dict(
            event=int(r["event"]), start_step=int(r["start_step"]),
            detect_step=int(r["detect_step"]), end_step=int(r["end_step"]),
            avalanche_size=int(r["avalanche_size"]), arch_size=int(r["arch_size"]),
            arch_bonds=int(r["arch_bonds"]), phi_local=float(r["phi_local"]),
            q_ratio=float(r["q_ratio_at_detect"]), declogged=int(r["declogged"]) == 1,
            arch_capsules=[int(x) for x in r["arch_capsules"].split(";") if x != ""],
        ))
    return out


def read_passages(path: str) -> np.ndarray:
    """``(n, 4)`` int array: step, capsule, direction, monitor state."""
    rows = _read_csv(path)
    if not rows:
        return np.zeros((0, 4), dtype=int)
    return np.array([[int(r["step"]), int(r["capsule"]), int(r["direction"]), int(r["state"])]
                     for r in rows], dtype=int)


def read_flux(path: str) -> Dict[str, np.ndarray]:
    rows = _read_csv(path)
    keys = ["step", "Q", "Q_over_Q0", "state", "arch_size", "phi_local", "passages_total"]
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def avalanche_sizes(events: Sequence[dict], discard_first: int = 1) -> np.ndarray:
    """Avalanche sizes, dropping the first ``discard_first`` events (the
    first avalanche starts from the initial transient, not from a clog)."""
    s = np.array([e["avalanche_size"] for e in events], dtype=float)
    return s[discard_first:]


@dataclass
class ClogProbability:
    p: float
    ci_low: float
    ci_high: float
    mean_s: float
    n_events: int
    method: str = "MLE (geometric), percentile bootstrap"


def clog_probability(sizes: Sequence[float], n_boot: int = 2000, ci: float = 0.95,
                     seed: Optional[int] = 0) -> ClogProbability:
    """Maximum-likelihood clogging probability per particle with a
    percentile-bootstrap confidence interval.

    For P(s) = p (1-p)^s the MLE is p = 1 / (<s> + 1)."""
    s = np.asarray(sizes, dtype=float)
    if s.size == 0:
        return ClogProbability(float("nan"), float("nan"), float("nan"), float("nan"), 0)
    if np.any(s < 0):
        raise ValueError("avalanche sizes must be >= 0")
    p_hat = 1.0 / (s.mean() + 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, s.size, size=(n_boot, s.size))
    boot = 1.0 / (s[idx].mean(axis=1) + 1.0)
    lo, hi = np.quantile(boot, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return ClogProbability(float(p_hat), float(lo), float(hi), float(s.mean()), int(s.size))


def exponential_check(sizes: Sequence[float]) -> Dict[str, float]:
    """Is the avalanche distribution geometric (exponential tail)?

    Returns the Kolmogorov-Smirnov distance between the empirical CDF and
    the fitted geometric CDF, the approximate 5 % critical value
    1.36 / sqrt(n) (conservative for an estimated parameter), and the
    coefficient of variation (sqrt(1-p) for a geometric law, ~1 for large
    <s>). Quote p = 1/<s> only when ``passes`` is True.
    """
    s = np.sort(np.asarray(sizes, dtype=float))
    n = s.size
    if n < 5:
        return dict(n=n, ks=float("nan"), ks_crit=float("nan"), cv=float("nan"),
                    cv_expected=float("nan"), passes=False)
    p = 1.0 / (s.mean() + 1.0)
    # Discrete KS: compare at every support value v both F(v) and F(v-).
    vals = np.unique(s)
    F_emp = np.searchsorted(s, vals, side="right") / n
    F_emp_lo = np.searchsorted(s, vals, side="left") / n
    F_fit = 1.0 - (1.0 - p) ** (vals + 1.0)
    F_fit_lo = 1.0 - (1.0 - p) ** vals
    ks = float(max(np.max(np.abs(F_emp - F_fit)), np.max(np.abs(F_emp_lo - F_fit_lo))))
    crit = 1.36 / math.sqrt(n)
    cv = float(s.std(ddof=1) / s.mean()) if s.mean() > 0 else float("nan")
    return dict(n=n, ks=ks, ks_crit=crit, cv=cv, cv_expected=math.sqrt(1.0 - p), passes=ks < crit)


def events_with_threshold(events: Sequence[dict], passages: np.ndarray,
                          min_lifetime: int) -> List[dict]:
    """Re-apply a LONGER clog-lifetime threshold to logged events.

    Events shorter than ``min_lifetime`` (end - start) are dropped and the
    passages that happened during them are added to the next avalanche.
    Use this to report how p changes with the threshold (only thresholds
    >= the one used in the run can be applied after the fact)."""
    kept: List[dict] = []
    carry = 0
    for e in events:
        life = (e["end_step"] - e["start_step"]) if e["end_step"] >= 0 else math.inf
        if life >= min_lifetime:
            ee = dict(e)
            ee["avalanche_size"] = e["avalanche_size"] + carry
            kept.append(ee)
            carry = 0
        else:
            # passages counted during the dropped clog and its recovery
            if passages.size:
                end = e["end_step"] if e["end_step"] >= 0 else np.inf
                m = (passages[:, 0] >= e["start_step"]) & (passages[:, 0] <= end)
                carry += int(passages[m, 2].sum())
            carry += e["avalanche_size"]
    return kept


def summarize_run(run_dir: str, prefix: str = "clog", discard_first: int = 1,
                  thresholds: Iterable[int] = ()) -> dict:
    """One summary row for a run directory (computed from the event logs)."""
    ev = read_events(os.path.join(run_dir, f"{prefix}_events.csv"))
    pas_path = os.path.join(run_dir, f"{prefix}_passages.csv")
    pas = read_passages(pas_path) if os.path.exists(pas_path) else np.zeros((0, 4), int)
    sizes = avalanche_sizes(ev, discard_first)
    cp = clog_probability(sizes)
    ex = exponential_check(sizes)
    row = dict(run=os.path.basename(os.path.normpath(run_dir)), n_events=len(ev),
               mean_s=cp.mean_s, p=cp.p, p_ci_low=cp.ci_low, p_ci_high=cp.ci_high,
               ks=ex["ks"], ks_crit=ex["ks_crit"], geometric_ok=ex["passes"],
               phi_local_mean=float(np.mean([e["phi_local"] for e in ev])) if ev else float("nan"),
               bonded_arch_fraction=float(np.mean([e["arch_bonds"] > 0 for e in ev])) if ev else float("nan"))
    for T in thresholds:
        cpt = clog_probability(avalanche_sizes(events_with_threshold(ev, pas, T), discard_first))
        row[f"p_T{T}"] = cpt.p
    manifest = os.path.join(run_dir, "config", "run_manifest.json")
    if os.path.exists(manifest):
        import json
        with open(manifest) as f:
            m = json.load(f)
        row["rng_seed"] = m.get("rng_seed")
        row["git_sha"] = m.get("build", {}).get("git_sha")
        for k, v in m.get("derived", {}).items():
            row[k] = v
    return row


def summarize_runs(run_dirs: Iterable[str], **kw) -> List[dict]:
    return [summarize_run(d, **kw) for d in run_dirs]


def write_summary_csv(rows: Sequence[dict], path: str) -> None:
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
