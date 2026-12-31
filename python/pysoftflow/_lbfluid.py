"""Internal: the lattice Boltzmann fluid shared by 2D and 3D (src/nd/fluid.h).

One C++ code, instantiated for D2Q9, D3Q19 and D3Q27. Users do not call
this module; they write

    sim = SoftFlowSimulation()
    sim.domain(64, 32, 32, dim=3)       # or Simulation(..., nz=32, dim=3)

and SoftFlowSimulation sends 3D runs here. 2D runs with capsules, IBM and
quasi-2D keep the v2.x engine, whose results stay bit for bit as in v2.0.3.

All arrays use the shape (nz, ny, nx), index [z, y, x], in lattice units
(nz = 1 for D2Q9).
"""
from __future__ import annotations

import base64
import os
import struct
from typing import Optional, Sequence

import numpy as np

_COLLISIONS = ("bgk", "trt", "regularized", "mrt")
_RHEOLOGY = ("newtonian", "power_law", "carreau")
_LATTICES = ("D3Q19", "D3Q27", "D2Q9")


def _core():
    import softflow_core
    return softflow_core


class LBFluid:
    """A lattice Boltzmann fluid of nx x ny x nz nodes (nz = 1 on D2Q9).

    Parameters
    ----------
    nx, ny, nz : int
        Lattice size.
    tau : float, optional
        Relaxation time (nu = (tau - 1/2) / 3). Default 0.8.
    viscosity : float, optional
        Kinematic viscosity instead of tau.
    lattice : str
        ``"D3Q19"`` (default), ``"D3Q27"`` or ``"D2Q9"`` (needs nz = 1).
    collision : str
        ``"trt"`` (two relaxation times, walls exactly half-way for any tau;
        the default on D3Q19 and D3Q27), ``"bgk"`` (the default on D2Q9),
        ``"mrt"`` or ``"regularized"``.
    density : float
        Initial and reference density (default 1).
    backend, fallback, threads :
        Where to run, as in :meth:`SoftFlowSimulation.backend`:
        ``"openmp"`` (default), ``"serial"``, ``"gpu"`` (a Kokkos build for
        CUDA or HIP) or ``"kokkos"`` (the GPU kernels on the CPU). Shan-Chen
        and the free surface run on the CPU backends only.
    """

    def __init__(self, nx: int, ny: int, nz: int, *, tau: Optional[float] = None,
                 viscosity: Optional[float] = None, lattice: str = "D3Q19",
                 collision: Optional[str] = None, density: float = 1.0,
                 backend: str = "openmp", fallback: Optional[str] = None,
                 threads: Optional[int] = None, mpi: bool = False):
        from .backends import resolve_backend, apply_backend, check_mpi
        for name, v in (("nx", nx), ("ny", ny), ("nz", nz)):
            if int(v) < 1:
                raise ValueError(f"{name} must be at least 1")
        lattice = lattice.upper()
        if lattice not in _LATTICES:
            raise ValueError(f"lattice must be one of {_LATTICES}")
        if lattice == "D2Q9" and int(nz) != 1:
            raise ValueError("the D2Q9 lattice needs nz = 1")
        if collision is None:
            collision = "bgk" if lattice == "D2Q9" else "trt"
        if collision.lower() not in _COLLISIONS:
            raise ValueError(f"collision must be one of {_COLLISIONS}")
        if tau is not None and viscosity is not None:
            raise ValueError("give tau or viscosity, not both")
        sc = _core()
        self.backend = resolve_backend(backend, fallback)
        self._fallback = fallback
        self._mpi = check_mpi(bool(mpi), self.backend)
        if self._mpi and lattice == "D2Q9":
            raise ValueError("MPI cuts the domain into z slabs, so it needs a 3D lattice")
        apply_backend(self.backend, threads)
        p = sc.LBFluidParams()
        p.nx, p.ny, p.nz = int(nx), int(ny), int(nz)
        p.tau = float(tau) if tau is not None else (
            3.0 * float(viscosity) + 0.5 if viscosity is not None else 0.8)
        p.rho0 = float(density)
        p.collision = {"bgk": sc.LBCollision.BGK, "trt": sc.LBCollision.TRT,
                       "regularized": sc.LBCollision.REGULARIZED,
                       "mrt": sc.LBCollision.MRT}[collision.lower()]
        self.lattice = lattice
        self._p = p
        self._solid: Optional[np.ndarray] = None
        self._inlet_profile = None
        self._empty: Optional[np.ndarray] = None
        self._core = None
        self._initial = None

    # ── setup (before the first step) ─────────────────────────────────────

    def _setup(self):
        if self._core is not None:
            raise RuntimeError("change the setup before the first step")

    def boundary(self, x: str = "periodic", y: str = "periodic", z: str = "periodic") -> "LBFluid":
        """Boundaries per axis.

        ``"periodic"`` or ``"wall"`` on any axis; on x also ``"inlet_outlet"``
        (velocity plane at x = 0, pressure plane at x = nx - 1). Walls sit
        half a lattice spacing outside the first and last node layers, so a
        channel of n nodes is n lattice units wide.
        """
        self._setup()
        sc = _core()
        F = sc.LBFace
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

    def wall_velocity(self, face: str, velocity: Sequence[float]) -> "LBFluid":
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
              outlet_density: float = 1.0, inlet_density: Optional[float] = None) -> "LBFluid":
        """Inlet velocity (uniform, or ``profile`` = array of shape (3, nz, ny)
        or (nz, ny) for u_x only) and outlet density for ``x="inlet_outlet"``.

        ``inlet_density`` makes x = 0 a density (pressure) plane instead of
        a velocity plane: the flow is driven by the pressure difference
        ``(inlet_density - outlet_density) / 3``."""
        self._setup()
        if inlet_density is not None:
            if profile is not None:
                raise ValueError("a density inlet takes no velocity profile")
            if not float(inlet_density) > 0.0:
                raise ValueError("inlet_density must be > 0")
            sc = _core()
            faces = list(self._p.faces)
            if faces[0] != sc.LBFace.VELOCITY:
                raise ValueError("inlet(inlet_density=...) needs boundary(x='inlet_outlet') first")
            faces[0] = sc.LBFace.PRESSURE
            self._p.faces = faces
            self._p.inlet_density = float(inlet_density)
            self._p.outlet_density = float(outlet_density)
            return self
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

    def body_force(self, fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> "LBFluid":
        """Uniform body force density (lattice units), e.g. a pressure gradient."""
        self._setup()
        self._p.body_force = [float(fx), float(fy), float(fz)]
        return self

    def gravity(self, gx: float = 0.0, gy: float = 0.0, gz: float = 0.0) -> "LBFluid":
        """Gravity on the fluid: a force density rho g at each node."""
        self._setup()
        self._p.gravity = [float(gx), float(gy), float(gz)]
        return self

    def mrt(self, *, lam: float = 3.0 / 16.0, s_bulk: float = 1.19, s_ghost: float = 1.4) -> "LBFluid":
        """MRT rates: the magic parameter for the odd moments, the bulk and the other even rates."""
        self._setup()
        self._p.mrt_lambda, self._p.mrt_s_bulk, self._p.mrt_s_ghost = float(lam), float(s_bulk), float(s_ghost)
        return self

    def rheology(self, model: str = "newtonian", *, K: float = 0.1, n: float = 0.5,
                 nu_0: float = 0.1667, nu_inf: float = 0.0033, lam: float = 3.313,
                 tau_min: float = 0.505, tau_max: float = 2.0) -> "LBFluid":
        """Power law (nu = K gamma_dot^(n-1)) or Carreau viscosity, with tau clamped."""
        self._setup()
        sc = _core()
        model = model.lower()
        if model not in _RHEOLOGY:
            raise ValueError(f"model must be one of {_RHEOLOGY}")
        p = self._p
        p.rheology = {"newtonian": sc.LBRheology.NEWTONIAN, "power_law": sc.LBRheology.POWER_LAW,
                      "carreau": sc.LBRheology.CARREAU}[model]
        p.nn_K, p.nn_n, p.nn_nu_0, p.nn_nu_inf, p.nn_lambda = K, n, nu_0, nu_inf, lam
        p.nn_tau_min, p.nn_tau_max = tau_min, tau_max
        return self

    def solid(self, mask) -> "LBFluid":
        """Solid nodes from a boolean array of shape (nz, ny, nx); half-way bounce-back."""
        self._setup()
        m = np.asarray(mask, dtype=bool)
        if m.shape != (self._p.nz, self._p.ny, self._p.nx):
            raise ValueError(f"mask must have shape (nz, ny, nx) = {(self._p.nz, self._p.ny, self._p.nx)}")
        self._solid = m.astype(np.uint8)
        return self

    def shan_chen(self, G: float, *, eos: str = "exponential", rho0: float = 1.0, a: float = 1.0,
                  b: float = 4.0, T: float = 0.06, R: float = 1.0) -> "LBFluid":
        """Shan-Chen pseudopotential force (single component, two phases)."""
        self._setup()
        if eos not in ("exponential", "carnahan_starling"):
            raise ValueError("eos must be 'exponential' or 'carnahan_starling'")
        p = self._p
        p.sc_G, p.sc_eos, p.sc_rho0 = float(G), 0 if eos == "exponential" else 1, float(rho0)
        p.sc_a, p.sc_b, p.sc_T, p.sc_R = float(a), float(b), float(T), float(R)
        return self

    def free_surface(self, empty, *, rho_atm: float = 1.0, threshold: float = 0.002) -> "LBFluid":
        """Wet-dry free surface: ``empty`` (nz, ny, nx) marks the empty (air) nodes."""
        self._setup()
        m = np.asarray(empty, dtype=bool)
        if m.shape != (self._p.nz, self._p.ny, self._p.nx):
            raise ValueError(f"empty must have shape (nz, ny, nx) = {(self._p.nz, self._p.ny, self._p.nx)}")
        self._p.free_surface, self._p.fs_rho_atm, self._p.fs_threshold = True, float(rho_atm), float(threshold)
        self._empty = m.astype(np.uint8)
        return self

    def pressure(self) -> np.ndarray:
        """p = rho cs^2 (+ G cs^2 psi^2 / 2 with Shan-Chen), shape (nz, ny, nx)."""
        return np.asarray(self.core.pressure())

    def initial(self, density=None, velocity=None) -> "LBFluid":
        """Initial fields: density (nz, ny, nx) and velocity (3, nz, ny, nx); default rest."""
        self._setup()
        self._initial = (density, velocity)
        return self

    # ── run ───────────────────────────────────────────────────────────────

    @property
    def core(self):
        if self._core is None:
            sc = _core()
            if self._mpi:
                if self._p.sc_G != 0.0 or self._p.free_surface:
                    raise RuntimeError("Shan-Chen and the free surface run on one process only so far")
                from .backends import mpi_started
                c = getattr(sc, "MPIFluid_" + self.lattice)(self._p)
                mpi_started()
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
                return c
            cls = getattr(sc, "LBFluid_" + self.lattice)
            c = cls(self._p)
            if self._solid is not None:
                c.setSolidMask(self._solid)
            if self._empty is not None:
                c.setEmptyMask(self._empty)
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
            from .backends import device_backend, use_device
            what = ("Shan-Chen" if self._p.sc_G != 0.0 else
                    "the free surface" if self._p.free_surface else None)
            self.backend = device_backend(self.backend, self._fallback, what)
            self.backend = use_device(c, self.backend, self._fallback)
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
    def is_root(self) -> bool:
        """True on the process that writes files: always without MPI, rank 0 with it."""
        return not self._mpi or self.core.rank() == 0

    @property
    def viscosity(self) -> float:
        return (self._p.tau - 0.5) / 3.0

    # ── output ────────────────────────────────────────────────────────────

    def write_vti(self, path: str) -> str:
        """Write density, velocity, shear rate and the solid mask as VTK ImageData."""
        c = self.core
        arrays = [("density", 1, c.density()), ("velocity", 3, self.velocity()),
                  ("shear_rate", 1, c.shearRate())]
        if self._solid is not None:
            arrays.append(("solid", 1, self._solid.astype(np.float64)))
        if not self.is_root:   # every rank gathers the fields; rank 0 writes
            return path
        return write_vti(path, arrays)


def _encode(a) -> str:
    """Base64 of a little-endian array with its UInt64 byte count, for VTK XML."""
    raw = np.ascontiguousarray(a).astype(np.asarray(a).dtype.newbyteorder("<"), copy=False).tobytes()
    return base64.b64encode(struct.pack("<Q", len(raw)) + raw).decode("ascii")


def write_vti(path: str, arrays) -> str:
    """Write point arrays as VTK ImageData: binary (base64) XML that ParaView and
    VisIt read directly. ``arrays`` holds (name, components, array) with arrays
    of shape (nz, ny, nx) or (3, nz, ny, nx)."""
    first = arrays[0][2] if arrays[0][1] == 1 else arrays[0][2][0]
    nz, ny, nx = first.shape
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
