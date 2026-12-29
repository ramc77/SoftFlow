"""Three-dimensional fluid (SoftFlow 3.0, stage 1 of the 3D plan).

A lattice Boltzmann fluid on D3Q19 (default) or D3Q27 with BGK, TRT or
regularised collisions, Newtonian, power-law or Carreau viscosity, walls,
periodic axes, a body force, velocity or pressure planes on the x faces and
solid obstacles. Particles come in later stages; 2D and quasi-2D runs keep
using :class:`pysoftflow.SoftFlowSimulation` and are unchanged.

    import pysoftflow as sf
    fl = sf.Fluid3D(1, 32, 32, tau=0.8, collision="trt")
    fl.boundary(x="periodic", y="wall", z="wall")
    fl.body_force(1e-6)
    fl.run(20000)
    u = fl.velocity()            # shape (3, nz, ny, nx)
    fl.write_vti("duct.vti")     # open in ParaView

All arrays use the shape (nz, ny, nx), index [z, y, x], in lattice units.
"""
from __future__ import annotations

import base64
import os
import struct
from typing import Optional, Sequence

import numpy as np

_COLLISIONS = ("bgk", "trt", "regularized")
_RHEOLOGY = ("newtonian", "power_law", "carreau")


def _core():
    import softflow_core
    return softflow_core


class Fluid3D:
    """A 3D lattice Boltzmann fluid of nx x ny x nz nodes.

    Parameters
    ----------
    nx, ny, nz : int
        Lattice size.
    tau : float, optional
        Relaxation time (nu = (tau - 1/2) / 3). Default 0.8.
    viscosity : float, optional
        Kinematic viscosity instead of tau.
    lattice : str
        ``"D3Q19"`` (default) or ``"D3Q27"``.
    collision : str
        ``"bgk"`` (default), ``"trt"`` (two relaxation times, walls exactly
        half-way for any tau) or ``"regularized"``.
    density : float
        Initial and reference density (default 1).
    backend, fallback, threads :
        Where to run, as in :meth:`SoftFlowSimulation.backend`:
        ``"openmp"`` (default) or ``"serial"``; ``"gpu"`` is planned.
    """

    def __init__(self, nx: int, ny: int, nz: int, *, tau: Optional[float] = None,
                 viscosity: Optional[float] = None, lattice: str = "D3Q19",
                 collision: str = "bgk", density: float = 1.0,
                 backend: str = "openmp", fallback: Optional[str] = None,
                 threads: Optional[int] = None):
        from .backends import resolve_backend, apply_backend
        for name, v in (("nx", nx), ("ny", ny), ("nz", nz)):
            if int(v) < 1:
                raise ValueError(f"{name} must be at least 1")
        lattice = lattice.upper()
        if lattice not in ("D3Q19", "D3Q27"):
            raise ValueError("lattice must be 'D3Q19' or 'D3Q27'")
        if collision.lower() not in _COLLISIONS:
            raise ValueError(f"collision must be one of {_COLLISIONS}")
        if tau is not None and viscosity is not None:
            raise ValueError("give tau or viscosity, not both")
        sc = _core()
        self.backend = resolve_backend(backend, fallback)
        apply_backend(self.backend, threads)
        p = sc.Fluid3DParams()
        p.nx, p.ny, p.nz = int(nx), int(ny), int(nz)
        p.tau = float(tau) if tau is not None else (
            3.0 * float(viscosity) + 0.5 if viscosity is not None else 0.8)
        p.rho0 = float(density)
        p.collision = {"bgk": sc.Collision3D.BGK, "trt": sc.Collision3D.TRT,
                       "regularized": sc.Collision3D.REGULARIZED}[collision.lower()]
        self.lattice = lattice
        self._p = p
        self._solid: Optional[np.ndarray] = None
        self._inlet_profile = None
        self._core = None
        self._initial = None

    # ── setup (before the first step) ─────────────────────────────────────

    def _setup(self):
        if self._core is not None:
            raise RuntimeError("change the setup before the first step")

    def boundary(self, x: str = "periodic", y: str = "periodic", z: str = "periodic") -> "Fluid3D":
        """Boundaries per axis.

        ``"periodic"`` or ``"wall"`` on any axis; on x also ``"inlet_outlet"``
        (velocity plane at x = 0, pressure plane at x = nx - 1). Walls sit
        half a lattice spacing outside the first and last node layers, so a
        channel of n nodes is n lattice units wide.
        """
        self._setup()
        sc = _core()
        F = sc.Face3D
        faces = []
        for axis, kind in (("x", x), ("y", y), ("z", z)):
            kind = kind.lower()
            if kind == "periodic":
                faces += [F.PERIODIC, F.PERIODIC]
            elif kind == "wall":
                faces += [F.WALL, F.WALL]
            elif kind == "inlet_outlet" and axis == "x":
                faces += [F.VELOCITY, F.PRESSURE]
            else:
                raise ValueError(f"{axis} boundary {kind!r}: use 'periodic', 'wall'"
                                 + (" or 'inlet_outlet'" if axis == "x" else ""))
        self._p.faces = faces
        return self

    def wall_velocity(self, face: str, velocity: Sequence[float]) -> "Fluid3D":
        """Velocity of one wall face (``"x-"``, ``"x+"``, ``"y-"``, ``"y+"``, ``"z-"``, ``"z+"``)."""
        self._setup()
        names = ["x-", "x+", "y-", "y+", "z-", "z+"]
        if face not in names:
            raise ValueError(f"face must be one of {names}")
        wv = list(self._p.wall_velocity)
        wv[names.index(face)] = [float(v) for v in velocity]
        self._p.wall_velocity = wv
        return self

    def inlet(self, velocity: Sequence[float] = (0.01, 0.0, 0.0), *, profile=None,
              outlet_density: float = 1.0) -> "Fluid3D":
        """Inlet velocity (uniform, or ``profile`` = array of shape (3, nz, ny)
        or (nz, ny) for u_x only) and outlet density for ``x="inlet_outlet"``."""
        self._setup()
        self._p.inlet_velocity = [float(v) for v in velocity]
        self._p.outlet_density = float(outlet_density)
        if profile is not None:
            prof = np.asarray(profile, dtype=float)
            if prof.ndim == 2:
                prof = np.stack([prof, np.zeros_like(prof), np.zeros_like(prof)])
            if prof.shape != (3, self._p.nz, self._p.ny):
                raise ValueError(f"profile must have shape (nz, ny) or (3, nz, ny) = "
                                 f"(3, {self._p.nz}, {self._p.ny})")
            self._inlet_profile = prof
        return self

    def body_force(self, fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> "Fluid3D":
        """Uniform body force density (lattice units), e.g. a pressure gradient."""
        self._setup()
        self._p.body_force = [float(fx), float(fy), float(fz)]
        return self

    def rheology(self, model: str = "newtonian", *, K: float = 0.1, n: float = 0.5,
                 nu_0: float = 0.1667, nu_inf: float = 0.0033, lam: float = 3.313,
                 tau_min: float = 0.505, tau_max: float = 2.0) -> "Fluid3D":
        """Power law (nu = K gamma_dot^(n-1)) or Carreau viscosity, with tau clamped."""
        self._setup()
        sc = _core()
        model = model.lower()
        if model not in _RHEOLOGY:
            raise ValueError(f"model must be one of {_RHEOLOGY}")
        p = self._p
        p.rheology = {"newtonian": sc.Rheology3D.NEWTONIAN, "power_law": sc.Rheology3D.POWER_LAW,
                      "carreau": sc.Rheology3D.CARREAU}[model]
        p.nn_K, p.nn_n, p.nn_nu_0, p.nn_nu_inf, p.nn_lambda = K, n, nu_0, nu_inf, lam
        p.nn_tau_min, p.nn_tau_max = tau_min, tau_max
        return self

    def solid(self, mask) -> "Fluid3D":
        """Solid nodes from a boolean array of shape (nz, ny, nx); half-way bounce-back."""
        self._setup()
        m = np.asarray(mask, dtype=bool)
        if m.shape != (self._p.nz, self._p.ny, self._p.nx):
            raise ValueError(f"mask must have shape (nz, ny, nx) = {(self._p.nz, self._p.ny, self._p.nx)}")
        self._solid = m.astype(np.uint8)
        return self

    def initial(self, density=None, velocity=None) -> "Fluid3D":
        """Initial fields: density (nz, ny, nx) and velocity (3, nz, ny, nx); default rest."""
        self._setup()
        self._initial = (density, velocity)
        return self

    # ── run ───────────────────────────────────────────────────────────────

    @property
    def core(self):
        if self._core is None:
            sc = _core()
            cls = sc.Fluid3D_D3Q19 if self.lattice == "D3Q19" else sc.Fluid3D_D3Q27
            c = cls(self._p)
            if self._solid is not None:
                c.setSolidMask(self._solid)
            if self._inlet_profile is not None:
                c.setInletProfile(*self._inlet_profile)
            rho, vel = self._initial if self._initial is not None else (None, None)
            if rho is None and vel is None:
                c.initialize()
            else:
                shape = (self._p.nz, self._p.ny, self._p.nx)
                r = np.full(shape, self._p.rho0) if rho is None else np.asarray(rho, float)
                v = np.zeros((3,) + shape) if vel is None else np.asarray(vel, float)
                c.initializeFields(r, v[0], v[1], v[2])
            self._core = c
        return self._core

    def step(self) -> None:
        self.core.step()

    def run(self, steps: int) -> None:
        self.core.run(int(steps))

    @property
    def current_step(self) -> int:
        return self.core.currentStep()

    # ── results ───────────────────────────────────────────────────────────

    def density(self) -> np.ndarray:
        return self.core.density()

    def velocity(self) -> np.ndarray:
        """Velocity, shape (3, nz, ny, nx)."""
        c = self.core
        return np.stack([c.velocity(0), c.velocity(1), c.velocity(2)])

    def shear_rate(self) -> np.ndarray:
        return self.core.shearRate()

    def relaxation_time(self) -> np.ndarray:
        return self.core.relaxationTime()

    def mass_flux_x(self, i: int) -> float:
        """Mass flux through the plane x = i (sum of rho u_x over fluid nodes)."""
        return self.core.massFluxX(int(i))

    def total_mass(self) -> float:
        return self.core.totalMass()

    @property
    def viscosity(self) -> float:
        return (self._p.tau - 0.5) / 3.0

    # ── output ────────────────────────────────────────────────────────────

    def write_vti(self, path: str) -> str:
        """Write density, velocity, shear rate and the solid mask as VTK ImageData.

        Binary (base64) XML that ParaView and VisIt read directly.
        """
        c = self.core
        nx, ny, nz = self._p.nx, self._p.ny, self._p.nz
        arrays = [("density", 1, c.density()), ("velocity", 3, self.velocity()),
                  ("shear_rate", 1, c.shearRate())]
        if self._solid is not None:
            arrays.append(("solid", 1, self._solid.astype(np.float64)))

        def encode(a, comps):
            if comps == 3:
                data = np.ascontiguousarray(np.moveaxis(a, 0, -1), dtype="<f8")  # (nz,ny,nx,3)
            else:
                data = np.ascontiguousarray(a, dtype="<f8")
            raw = data.tobytes()
            return base64.b64encode(struct.pack("<Q", len(raw)) + raw).decode("ascii")

        lines = ['<?xml version="1.0"?>',
                 '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
                 f'  <ImageData WholeExtent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}" Origin="0 0 0" Spacing="1 1 1">',
                 f'    <Piece Extent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}">',
                 '      <PointData Scalars="density" Vectors="velocity">']
        for name, comps, arr in arrays:
            lines.append(f'        <DataArray type="Float64" Name="{name}" NumberOfComponents="{comps}" '
                         f'format="binary">{encode(arr, comps)}</DataArray>')
        lines += ['      </PointData>', '    </Piece>', '  </ImageData>', '</VTKFile>', '']
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(lines))
        return path
