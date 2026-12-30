"""Simulation mode (2D or 3D) and compute backend, chosen from Python.

SoftFlow 3.0 runs in 2D, quasi-2D or 3D, on OpenMP, a GPU or MPI. This
module is the single place that checks those choices.

    import pysoftflow as sf
    sf.available_backends()        # e.g. ['openmp', 'serial'] or [..., 'kokkos', 'gpu']
    sf.build_info()                # compiler, flags, OpenMP, fast-math

Backends:

* ``"openmp"``: all cores of one machine (the default, as in v2.x).
* ``"serial"``: one core. Results are the same bits as ``"openmp"``.
* ``"gpu"``: the 3D fluid on one GPU (NVIDIA through CUDA, AMD through HIP),
  in a SoftFlow built with ``-DSOFTFLOW_ENABLE_KOKKOS=ON`` and Kokkos for
  CUDA or HIP. Results agree with ``"openmp"`` to rounding.
* ``"kokkos"``: the same Kokkos kernels as ``"gpu"`` on the CPU cores, in
  any Kokkos build: the GPU code path on a machine without a GPU, for
  checks. The same bits as ``"openmp"`` in a strict build, and usually
  slower than it.

On ``"gpu"`` and ``"kokkos"`` the 3D fluid step runs on Kokkos; the
particles, Shan-Chen, the free surface and the whole 2D engine stay on the
CPU. With particles the velocity and force fields are copied between the
CPU and the GPU every step. See docs/3d/backends.md.

MPI (stage 6) splits the 3D fluid into z slabs over processes: build with
``-DSOFTFLOW_ENABLE_MPI=ON``, call ``backend("openmp", mpi=True)`` and start
the script with ``mpirun -n 4 python run.py``. Each process runs the whole
script; the results are the same bits as one process, and only rank 0
writes files and prints. Particles and scalars under MPI come later.
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

KNOWN_BACKENDS = ("openmp", "serial", "gpu", "kokkos")
# Kokkos execution space of the backends that run the fluid on Kokkos
# (LBFluid.setDevice: 1 the default space, the GPU; 2 the host space)
DEVICE_SPACE = {"gpu": 1, "kokkos": 2}
KNOWN_DIMENSIONS = (2, 3)

_PLANNED = {
    "gpu": "the GPU backend is not in this build: it needs SoftFlow built with "
           "-DSOFTFLOW_ENABLE_KOKKOS=ON and Kokkos for CUDA or HIP (docs/3d/backends.md)",
    "kokkos": "the Kokkos backend is not in this build: it needs SoftFlow built with "
              "-DSOFTFLOW_ENABLE_KOKKOS=ON (docs/3d/backends.md)",
}


def _core():
    import softflow_core
    return softflow_core


def build_info() -> dict:
    """Facts about the installed C++ core: version, compiler, flags, OpenMP."""
    core = _core()
    if hasattr(core, "build_info"):
        return dict(core.build_info())
    return {"version": "unknown", "openmp": None, "fast_math": None}


def available_backends() -> list:
    """Backends this build can run, preferred first (e.g. ``['openmp', 'serial']``)."""
    core = _core()
    if hasattr(core, "compiled_backends"):
        return list(core.compiled_backends())
    return ["openmp", "serial"]


def supported_dimensions() -> list:
    """Dimensions this build can run (``[2, 3]`` from stage 1 on)."""
    core = _core()
    if hasattr(core, "supported_dimensions"):
        return list(core.supported_dimensions())
    return [2]


def resolve_dimension(dim: Optional[int] = None, nz: Optional[int] = None) -> int:
    """Check the requested dimension and return it.

    ``dim`` defaults to 3 when ``nz`` is given and to 2 otherwise. A 2D run
    takes no ``nz`` (or ``nz=1``).
    """
    if dim is None:
        dim = 3 if (nz is not None and nz != 1) else 2
    if dim not in KNOWN_DIMENSIONS:
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    if dim == 2 and nz not in (None, 1):
        raise ValueError(f"a 2D domain takes no nz (got nz={nz!r}); use dim=3 for 3D")
    if dim == 3:
        if nz is None or int(nz) < 3:
            raise ValueError("a 3D domain needs nz >= 3")
        if 3 not in supported_dimensions():
            raise NotImplementedError("this SoftFlow build has no 3D solver; "
                                      "2D and quasi-2D run as before.")
    return dim


def resolve_backend(backend: str = "openmp", fallback: Optional[str] = None) -> str:
    """Check the requested backend and return the one that will run.

    If ``backend`` is not in this build, raise ``RuntimeError`` naming the
    backends that are, or, when ``fallback`` is given and available, warn
    and return the fallback.
    """
    name = str(backend).lower()
    if name not in KNOWN_BACKENDS:
        raise ValueError(f"backend must be one of {KNOWN_BACKENDS}, got {backend!r}")
    have = available_backends()
    if name in have:
        return name
    why = _PLANNED.get(name, f"backend {name!r} is not compiled into this build")
    if fallback is not None:
        fb = str(fallback).lower()
        if fb not in have:
            raise RuntimeError(f"{why}, and the fallback {fallback!r} is not available "
                               f"either; this build has {have}")
        warnings.warn(f"{why}; running on {fb!r} instead", RuntimeWarning, stacklevel=3)
        return fb
    raise RuntimeError(f"{why}. This build has {have}. Pass fallback='openmp' to run "
                       f"on the CPU instead.")


def apply_backend(name: str, threads: Optional[int] = None) -> None:
    """Set up the process for a resolved backend (thread count for the CPU backends)."""
    core = _core()
    if not hasattr(core, "set_num_threads"):
        return
    if name == "serial":
        core.set_num_threads(1)
    elif threads is not None:
        core.set_num_threads(int(threads))


def describe(dim: int, backend: str) -> Tuple[str, str]:
    """Short labels for summaries: ('2D', 'openmp, 4 threads')."""
    core = _core()
    n = core.max_threads() if hasattr(core, "max_threads") else None
    label = backend if backend != "openmp" or n is None else f"openmp, {n} threads"
    return f"{dim}D", label


def device_backend(name: str, fallback: Optional[str], what: Optional[str]) -> str:
    """The backend to use when ``what`` (a feature, or None) does not run on Kokkos.

    For ``"gpu"`` and ``"kokkos"`` with such a feature: the fallback, with a
    warning, or ``RuntimeError`` without one. Otherwise ``name`` itself.
    """
    if name not in DEVICE_SPACE or what is None:
        return name
    why = f"{what} runs on the CPU backends only (not on {name!r})"
    if fallback is None:
        raise RuntimeError(f"{why}. Use backend('openmp'), or pass fallback='openmp'.")
    fb = str(fallback).lower()
    if fb in DEVICE_SPACE:
        raise RuntimeError(f"{why}, and the fallback {fallback!r} is not a CPU backend")
    warnings.warn(f"{why}; running on {fb!r} instead", RuntimeWarning, stacklevel=3)
    return fb


_finalize_registered = False


def use_device(core_fluid, name: str, fallback: Optional[str] = None) -> str:
    """Move a C++ LBFluid onto the Kokkos space of a ``"gpu"`` or ``"kokkos"``
    backend and return the backend that runs. When Kokkos cannot start (a GPU
    build on a machine without a GPU), use the CPU fallback with a warning,
    or raise ``RuntimeError`` without one."""
    global _finalize_registered
    space = DEVICE_SPACE.get(name)
    if space is None:
        return name
    try:
        core_fluid.setDevice(space)
    except RuntimeError as e:
        fb = None if fallback is None else str(fallback).lower()
        if fb is None or fb in DEVICE_SPACE:
            raise
        warnings.warn(f"{e}; running on {fb!r} instead", RuntimeWarning, stacklevel=3)
        return fb
    if not _finalize_registered:
        import atexit
        atexit.register(_core().kokkos_finalize)
        _finalize_registered = True
    return name


def mpi_available() -> bool:
    """Built with MPI (``-DSOFTFLOW_ENABLE_MPI=ON``)?"""
    return bool(getattr(_core(), "mpi_enabled", lambda: False)())


def check_mpi(mpi: bool, backend: str) -> bool:
    """Check an ``mpi=True`` request and return it."""
    if not mpi:
        return False
    if not mpi_available():
        raise RuntimeError("MPI is not in this build: it needs SoftFlow built with -DSOFTFLOW_ENABLE_MPI=ON "
                           "(docs/3d/mpi.md)")
    if backend in DEVICE_SPACE:
        raise RuntimeError(f"MPI runs with the CPU backends so far, not with {backend!r}")
    return True


_mpi_finalize_registered = False


def mpi_started() -> None:
    """Finalize MPI at exit, once (after the fluid objects are gone)."""
    global _mpi_finalize_registered
    if not _mpi_finalize_registered:
        import atexit
        atexit.register(_core().mpi_finalize)
        _mpi_finalize_registered = True


def mpi_rank() -> int:
    """This process's MPI rank (0 without MPI)."""
    core = _core()
    return int(core.mpi_rank()) if getattr(core, "mpi_enabled", lambda: False)() else 0
