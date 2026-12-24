"""v1.2: clogging statistics from event logs (pure numpy, no C++ needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from pysoftflow.analysis import clogging  # noqa: E402


def test_mle_recovers_geometric_p():
    rng = np.random.default_rng(3)
    p_true = 0.04
    s = rng.geometric(p_true, size=4000) - 1          # support 0, 1, 2, ...
    cp = clogging.clog_probability(s, n_boot=500, seed=1)
    assert cp.ci_low < p_true < cp.ci_high
    assert abs(cp.p - p_true) / p_true < 0.05


def test_exponential_check_accepts_geometric_rejects_constant():
    rng = np.random.default_rng(5)
    assert clogging.exponential_check(rng.geometric(0.05, 300) - 1)["passes"]
    assert not clogging.exponential_check(np.full(300, 20.0))["passes"]


def test_threshold_merges_short_clogs():
    ev = [dict(event=0, start_step=0, end_step=100, avalanche_size=5),
          dict(event=1, start_step=200, end_step=210, avalanche_size=3),   # short
          dict(event=2, start_step=400, end_step=900, avalanche_size=4)]
    pas = np.array([[205, 1, 1, 2]])
    kept = clogging.events_with_threshold(ev, pas, min_lifetime=50)
    assert [e["event"] for e in kept] == [0, 2]
    assert kept[1]["avalanche_size"] == 4 + 3 + 1


def test_summary_from_logs(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "clog_events.csv").write_text(
        "event,start_step,detect_step,end_step,avalanche_size,arch_size,arch_bonds,"
        "phi_local,q_ratio_at_detect,declogged,arch_capsules\n"
        "0,10,20,50,7,3,0,0.3,0.01,1,1;2;3\n1,100,110,150,9,4,2,0.35,0.02,1,4;5;6;7\n"
        "2,200,210,260,11,3,1,0.32,0.0,1,1;2;8\n")
    (d / "clog_passages.csv").write_text("step,capsule,direction,state\n")
    row = clogging.summarize_run(str(d))
    assert row["n_events"] == 3
    assert row["mean_s"] == pytest.approx(10.0)            # first avalanche discarded
    assert row["p"] == pytest.approx(1 / 11)
    assert row["bonded_arch_fraction"] == pytest.approx(2 / 3)
