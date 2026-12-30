"""v3.0 stage 0: mode and backend settings, and 2D results kept as in v2.0.3."""
import json
import os
import platform
import sys
import warnings

import pytest

sc = pytest.importorskip("softflow_core")
HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools", "golden"))

if not hasattr(sc, "compiled_backends"):
    pytest.skip("softflow_core built before v3.0 stage 0", allow_module_level=True)

import pysoftflow as sf  # noqa: E402
from pysoftflow import backends  # noqa: E402
from pysoftflow.setup import SoftFlowSimulation  # noqa: E402
import fingerprint as fp  # noqa: E402

GOLDEN = os.path.join(ROOT, "tests", "golden", "v2.0.3-baseline.json")


@pytest.fixture
def restore_threads():
    n = sc.max_threads()
    yield
    sc.set_num_threads(n)


def test_build_reports_backends_and_dimensions():
    have = sf.available_backends()
    assert "serial" in have                       # the CPU backends come first,
    assert have.index("serial") <= 1               # then "kokkos" and "gpu" in Kokkos builds
    info = sf.build_info()
    assert info["openmp"] == ("openmp" in have)
    assert isinstance(info["fast_math"], bool)
    assert sf.supported_dimensions() == [2, 3]


def test_dimension_checks():
    assert backends.resolve_dimension() == 2
    assert backends.resolve_dimension(2, None) == 2
    assert backends.resolve_dimension(None, 1) == 2
    with pytest.raises(ValueError):
        backends.resolve_dimension(4)
    with pytest.raises(ValueError):
        backends.resolve_dimension(2, 16)             # 2D takes no nz
    with pytest.raises(ValueError):
        backends.resolve_dimension(3, None)           # 3D needs nz
    assert SoftFlowSimulation().domain(32, 32, nz=32)._dim == 3   # nz given: 3D
    assert sf.Simulation(32, 32, nz=32).dim == 3


def test_backend_checks():
    assert backends.resolve_backend("serial") == "serial"
    with pytest.raises(ValueError):
        backends.resolve_backend("cuda")
    with pytest.raises(RuntimeError, match="not in this build"):
        SoftFlowSimulation().backend("gpu")
    with pytest.warns(RuntimeWarning, match="running on 'serial'"):
        assert backends.resolve_backend("gpu", fallback="serial") == "serial"
    with pytest.raises(ValueError):
        SoftFlowSimulation().backend("openmp", threads=0)


def test_defaults_leave_v2_behaviour(tmp_path):
    sim = SoftFlowSimulation()
    sim.domain(24, 12)
    assert sim._dim == 2 and sim._backend == "openmp" and sim._threads is None
    s2 = sf.Simulation(24, 12)
    assert s2.dim == 2 and s2.backend == "openmp"


def test_serial_and_openmp_give_the_same_bits(tmp_path, restore_threads):
    out = {}
    for name, threads in (("serial", None), ("openmp", 4)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = fp._sim()
            s.domain(96, 40)
            s.backend(name, threads=threads)
            s.boundary(x="periodic", y="wall")
            s.fluid(tau=0.8)
            s.body_force(fx=4e-6)
            s.particle_type("nh", model="neo_hookean", G_s=0.01)
            s.particle("nh", center=(40.0, 20.0), radius=6.0)
            fp._finish(s, str(tmp_path / name))
        if name == "serial":
            assert sc.max_threads() == 1
        for _ in range(100):
            s.step()
        out[name] = fp.fingerprint(s)
    bad = fp.compare({"cases": {"c": out["serial"]}}, {"cases": {"c": out["openmp"]}},
                     exact=True, rtol=None)
    assert bad == []


def test_2d_results_match_v2_0_3_baseline(restore_threads):
    """Every 2D and quasi-2D fingerprint case against the stored v2.0.3 baseline.

    Bit for bit when this is a strict floating-point build on the platform the
    baseline was recorded on; otherwise to a relative 1e-9 on the same
    platform (fast-math changes the last bits; measured 1e-10) and 1e-6 on
    other platforms (other compilers and maths libraries). CI also builds 53e2341 and this
    commit side by side and compares them (tools/golden/compare_with_ref.sh).
    """
    with open(GOLDEN) as fh:
        ref = json.load(fh)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = fp.run(list(fp.CASES), threads=0)
    same_platform = ref["platform"] == f"{sys.platform}-{platform.machine()}"
    strict = not sf.build_info()["fast_math"] and same_platform \
        and ref.get("compiler") == sf.build_info()["compiler"]
    rtol = None if strict else (1e-9 if same_platform else 1e-6)
    bad = fp.compare(ref, new, exact=strict, rtol=rtol)
    assert bad == [], "\n".join(bad[:20])
