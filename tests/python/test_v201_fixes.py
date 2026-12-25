"""v2.0.1: regression tests for the defects fixed after the v2.0 review."""
import math
import os
import sys
import warnings

import numpy as np
import pytest

sc = pytest.importorskip("softflow_core")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from pysoftflow import quasi2d as q2  # noqa: E402
from pysoftflow.setup import SoftFlowSimulation  # noqa: E402


def _quiet(tmp_path):
    p = sc.SimulationParams()
    p.nx = p.ny = 16
    p.output_dir = str(tmp_path)
    p.output_interval = 0
    p.stats_dump_every = 0
    p.probe_dump_every = 0
    p.rng_seed = 42
    p.enable_profiling = False
    return p


def test_auto_checkpoint_holds_the_completed_step(tmp_path):
    p = _quiet(tmp_path)
    p.checkpoint_interval = 2
    s = sc.Simulation(p)
    s.initialize()
    for _ in range(2):
        s.step()
    files = sorted(f for f in os.listdir(tmp_path) if f.endswith(".sfck"))
    assert files == ["checkpoint_2.sfck"]          # written after 2 completed steps
    p2 = _quiet(tmp_path)
    t = sc.Simulation(p2)
    t.initialize()
    assert t.loadCheckpoint(os.path.join(str(tmp_path), "checkpoint_2.sfck"))
    assert t.currentStep() == s.currentStep() == 2
    assert t.stateHash() == s.stateHash()
    for _ in range(3):
        s.step()
        t.step()
    assert t.stateHash() == s.stateHash()


def test_nan_tau_is_rejected(tmp_path):
    p = _quiet(tmp_path)
    p.fluid.tau = float("nan")
    with pytest.raises(Exception, match="tau"):
        sc.Simulation(p)


def test_auc_handles_ties():
    from pysoftflow.ml.metrics import roc_auc as _auc
    assert _auc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5
    assert _auc(np.array([1, 0]), np.array([0.5, 0.5])) == 0.5
    assert _auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)


def test_sweep_refuses_points_with_the_same_folder(tmp_path):
    from pysoftflow import batch
    pts = [dict(phi=0.12345641), dict(phi=0.12345649)]
    with pytest.raises(ValueError, match="same|both map"):
        batch.run_sweep(lambda *a, **k: None, pts, str(tmp_path), steps=1, seeds=[1])


def test_conflicting_contact_settings_warn():
    sim = SoftFlowSimulation()
    sim.domain(40, 20)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8)
    sim.interaction("particle-particle", style="dem", epsilon=1e-3, friction_coeff=0.4)
    sim.interaction("particle-wall", style="dem", epsilon=2e-3, friction_coeff=0.4)
    with pytest.warns(UserWarning, match="one contact law"):
        sim.initialize()


def test_same_contact_settings_do_not_warn():
    sim = SoftFlowSimulation()
    sim.domain(40, 20)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8)
    for pair in ("particle-particle", "particle-obstacle"):
        sim.interaction(pair, style="dem", damping_normal=0.2, friction_coeff=0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sim.initialize()


def test_column_theory_limits():
    H = 12.0
    for h in (1e-3, 1e-4):                       # films vanish: U/u_inf -> 24 z / H
        z = h * h / (2 * h)
        assert q2.disc_speed_ratio(H, h, h) == pytest.approx(24 * z / H, rel=1e-2)
    for h in (H / 2 - 1e-4, H / 2 - 1e-6):       # vanishing sheet at mid-gap: 3/2
        assert q2.disc_speed_ratio(H, h, h) == pytest.approx(1.5, rel=1e-3)
    assert q2.disc_speed_ratio(H, 3.0, 3.0) == pytest.approx(1.2)
    assert q2.disc_dipole(H, 3.0, 3.0) == pytest.approx(1 / 15)
    for b in np.linspace(0.5, 11.5, 12):         # 0 <= zeta <= 1 for any closed column
        for f in (0.05, 0.3, 0.5, 0.8):
            h1 = (H - b) * f
            assert 0.0 <= q2.disc_dipole(H, h1, H - b - h1) <= 1.0
