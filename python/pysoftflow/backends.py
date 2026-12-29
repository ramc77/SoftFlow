"""Simulation mode (2D or 3D) and compute backend, chosen from Python.

SoftFlow 3.0 will run in 2D, quasi-2D or 3D, on OpenMP, a GPU or MPI.
This module is the single place that checks those choices. In the current
build (stage 0 of the 3D plan) only 2D and quasi-2D run, on OpenMP or on one
core; asking for 3D or a GPU gives a clear error, or, for the backend, a
warning and the fallback you name.

    import pysoftflow as sf
    sf.available_backends()        # e.g. ['openmp', 'serial']
    sf.build_info()                # compiler, flags, OpenMP, fast-math

Backends:

* ``"openmp"``: all cores of one machine (the default, as in v2.x).
* ``"serial"``: one core. Results are the same bits as ``"openmp"``.
* ``"gpu"``: planned (stage 5); not in this build.

MPI is chosen when a run is started with ``mpirun`` (stage 6), not here.
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

KNOWN_BACKENDS = ("openmp", "serial", "gpu")
KNOWN_DIMENSIONS = (2, 3)

_PLANNED = {
    "gpu": "the GPU backend is planned for SoftFlow 3.0 (stage 5 of the 3D plan) "
           "and is not in this build",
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
    """Dimensions this build can run (``[2]`` until the 3D solver lands)."""
    core = _core()
    if hasattr(core, "supported_dimensions"):
        return list(core.supported_dimensions())
    return [2]


def resolve_dimension(dim: Optional[int] = None, nz: Optional[int] = None) -> int:
    """Check the requested dimension and return it.

    ``dim`` defaults to 3 when ``nz`` is given and to 2 otherwise. A 2D run
    takes no ``nz`` (or ``nz=1``). 3D raises ``NotImplementedError`` until the
    3D solver is in the build.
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
            raise NotImplementedError(
                "3D runs with particles are not in this build yet (stages 2 to 4 of "
                "the SoftFlow 3D plan). Fluid-only 3D runs use pysoftflow.Fluid3D. "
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
