"""SoftFlow 3.0 stage 6: backend(mpi=True) splits the 3D fluid over MPI processes.

Without an MPI build only the refusals are checked. With one (and mpirun on
the path), a 3D run with a rigid sphere and a capsule on 2 and 3 processes
gives the same fluid, the same particles and the same checkpoint bytes as one
process.
"""
import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import softflow_core as sc
from pysoftflow import SoftFlowSimulation

HAVE_MPI = sc.mpi_enabled()
MPIRUN = shutil.which("mpirun") or shutil.which("mpiexec")


def _mpirun_args(n):
    """mpirun -n n, letting Open MPI start more processes than the machine has cores."""
    args = [MPIRUN, "-n", str(n)]
    try:
        v = subprocess.run([MPIRUN, "--version"], capture_output=True, text=True, timeout=30)
        text = v.stdout + v.stderr
        if any(k in text for k in ("Open MPI", "OpenRTE", "PRRTE", "prterun")) or shutil.which("ompi_info"):
            args.append("--oversubscribe")
    except (OSError, subprocess.SubprocessError):
        pass
    return args

SCRIPT = textwrap.dedent('''
    import sys, numpy as np
    from pysoftflow import SoftFlowSimulation
    mpi, out = sys.argv[1] == "mpi", sys.argv[2]
    s = SoftFlowSimulation().domain(24, 14, 14, dim=3).backend("openmp", mpi=mpi)
    s.boundary(x="periodic", y="wall", z="wall").fluid(tau=0.9, collision="trt").body_force(4e-6, 0, 0)
    s.particle_type("drug", is_rigid=True, density=1.2)
    s.particle_type("cell", model="neo_hookean", G_s=0.02)
    s.particle("drug", center=(6, 7, 7), radius=2.5)
    s.particle("cell", center=(16, 7, 6), radius=3)
    s.gravity(0, 0, apply_to="all", gz=-4e-6)
    s.run(20)
    s.save_checkpoint(out + ".sfck")
    import softflow_core as sc
    u, r = s.fluid_velocity(), s.fluid_density()   # gathers: every rank takes part
    x = np.asarray(s.particle_positions(), float)
    if not mpi or sc.mpi_rank() == 0:
        np.savez(out + ".npz", u=u, r=r, x=x)
''')


def test_mpi_refused_without_an_mpi_build_or_with_a_gpu_backend():
    s = SoftFlowSimulation().domain(10, 8, 8, dim=3)
    if not HAVE_MPI:
        with pytest.raises(RuntimeError, match="ENABLE_MPI"):
            s.backend("openmp", mpi=True)
    else:
        with pytest.raises(RuntimeError, match="CPU backends|not in this build"):
            s.backend("kokkos", mpi=True)


@pytest.mark.skipif(not HAVE_MPI, reason="SoftFlow built without MPI")
def test_mpi_refuses_2d():
    s = SoftFlowSimulation().domain(20, 10).backend("openmp", mpi=True)
    s.fluid(tau=0.9)
    with pytest.raises(NotImplementedError, match="MPI"):
        s.run(1)


@pytest.mark.skipif(not (HAVE_MPI and MPIRUN), reason="needs an MPI build and mpirun")
@pytest.mark.parametrize("ranks", [2, 3])
def test_mpi_matches_one_process(tmp_path, ranks):
    script = tmp_path / "run.py"
    script.write_text(SCRIPT)
    # A test above may have started MPI in this process, which sets OMPI_ and
    # PMIX_ variables that would tie mpirun's processes to it: leave them out.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
    env.update(OMP_NUM_THREADS="1", OMPI_ALLOW_RUN_AS_ROOT="1",
               OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", OMPI_MCA_rmaps_base_oversubscribe="1",
               PRTE_MCA_rmaps_default_mapping_policy=":oversubscribe")   # Open MPI 5
    one = str(tmp_path / "one")
    many = str(tmp_path / "many")
    subprocess.run([sys.executable, str(script), "serial", one], check=True, env=env, timeout=600)
    subprocess.run(_mpirun_args(ranks) + [sys.executable, str(script), "mpi", many],
                   check=True, env=env, timeout=600)
    a, b = np.load(one + ".npz"), np.load(many + ".npz")
    for k in ("u", "r", "x"):
        assert np.array_equal(a[k], b[k]), k
    with open(one + ".sfck", "rb") as f1, open(many + ".sfck", "rb") as f2:
        assert f1.read() == f2.read()
