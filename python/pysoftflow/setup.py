"""
LAMMPS/LMGC90-style simulation setup interface for SoftFlow.

Provides a declarative, sequential API for configuring and running
LBM-IBM capsule simulations. Commands are issued in order:

    domain → boundary → obstacles → fluid → particle types →
    physics → coupling → interactions → regions → generate →
    timestep → output → run

Example (basic)
---------------
    from pysoftflow import SoftFlowSimulation

    sim = SoftFlowSimulation()
    sim.domain(nx=400, ny=80)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8)
    sim.body_force(5e-6)
    sim.particle_type("rbc", model="skalak", G_s=0.06, C_skalak=10.0,
                      k_bend=0.003, k_area=0.8, k_perimeter=0.08)
    sim.region("inlet", x=(20, 150), y=(10, 70))
    sim.generate("rbc", count=20, region="inlet", radius=(4.0, 6.0))
    sim.output(format="vtk", directory="output", interval=200)
    sim.run(20000)

Example (biomedical with adhesion + scalar transport)
-----------------------------------------------------
    sim = SoftFlowSimulation()
    sim.domain(nx=400, ny=80)
    sim.boundary(x="periodic", y="wall")
    sim.fluid(tau=0.8, collision="regularized")
    sim.body_force(5e-6)
    sim.ibm(iterations=2)
    sim.lubrication(enabled=True)
    sim.adhesion(enabled=True, k_on=0.001, k_off=0.01, k_bond=0.05)
    sim.scalar_transport(enabled=True, diffusivity=0.01)
    sim.viscosity_contrast(enabled=True, update_interval=10)
    sim.metrics(interval=5000)
    sim.checkpoint(interval=10000)
    sim.particle_type("rbc", model="skalak", G_s=0.06, viscosity_ratio=5.0)
    sim.particle_type("tumor", model="neo_hookean", G_s=0.15)
    sim.region("channel", x=(10, 390), y=(10, 70))
    sim.generate("rbc", count=20, region="channel", radius=(4, 6))
    sim.generate("tumor", count=5, region="channel", radius=(3, 5))
    sim.run(50000)
"""

from __future__ import annotations

import os
import sys
import math
import warnings
from typing import Optional, Tuple, Union, List

import numpy as np
import softflow_core as _sc

from ._dim3 import NotAvailableIn3D, two_d_only, not_in_3d
from . import _dim3


def _fmt_time(seconds: float) -> str:
    """Format seconds into a human-readable string (e.g. '1m 23s')."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s:02d}s"
    else:
        h, rem = divmod(int(seconds), 3600)
        m, s = divmod(rem, 60)
        return f"{h}h {m:02d}m"


# ═══════════════════════════════════════════════════════════════
# Fluid type presets
# ═══════════════════════════════════════════════════════════════

def _coupling_mode(c) -> int:
    """0 two-way, 1 one-way, 2 none (dry particles), from coupling()'s settings."""
    if c.get("method") == "none":
        return 2
    return 1 if c.get("mode") == "one_way" else 0


_FLUID_PRESETS = {
    "water":  {"tau": 0.8,  "rho0": 1.0},
    "air":    {"tau": 0.55, "rho0": 1.0},
    "custom": {},
    "none":   {},
}

# Membrane model name → enum mapping
_MEMBRANE_MODELS = {
    "hookean": _sc.MembraneModel.HOOKEAN,
    "neo_hookean": _sc.MembraneModel.NEO_HOOKEAN,
    "skalak": _sc.MembraneModel.SKALAK,
    "wlc": _sc.MembraneModel.WLC,
}

# Capsule shape name → enum mapping
_CAPSULE_SHAPES = {
    "circle":    _sc.CapsuleShape.CIRCLE,
    "ellipse":   _sc.CapsuleShape.ELLIPSE,
    "biconcave": _sc.CapsuleShape.BICONCAVE,
    "fiber":     _sc.CapsuleShape.FIBER,
    "rbc":       _sc.CapsuleShape.RBC,
}

# Collision model name → enum mapping
_COLLISION_MODELS = {
    "bgk": _sc.CollisionModel.BGK,
    "mrt": _sc.CollisionModel.MRT,
    "regularized": _sc.CollisionModel.REGULARIZED,
}


class SoftFlowSimulation:
    """LAMMPS/LMGC90-style declarative simulation setup.

    Commands must follow a logical ordering (domain first, run last).
    The simulation is not built until ``initialize()`` or ``run()``
    is called.
    """

    def __init__(self):
        # Domain
        self._domain: Optional[dict] = None
        self._boundary: dict = {"x": "inlet_outlet", "y": "wall"}

        # Geometry
        self._obstacles: list = []
        self._polygon_obstacles: list = []
        self._polygon_domains: list = []   # exterior → SOLID

        # Fluid
        self._fluid_config: dict = {}
        self._fluid_fill_mode: str = "all"
        self._fluid_fill_region: Optional[str] = None
        self._fluid_phases: int = 1
        self._shan_chen_G: float = -5.0
        self._shan_chen_eos: int = 0       # 0=exponential, 1=Carnahan-Starling
        self._shan_chen_cs: dict = {}      # C-S EOS parameters

        # Particle types (named registry)
        self._particle_types: dict = {}
        self._particle_type_ids: dict = {}  # name → int id
        self._next_type_id: int = 0

        # Regions (named registry)
        self._regions: dict = {}

        # Particle generation commands (deferred)
        self._particle_specs: list = []

        # Physics
        self._gravity: Tuple[float, float] = (0.0, 0.0)
        self._gravity_target: str = "fluid"
        self._body_force: Tuple[float, float] = (0.0, 0.0)

        # Coupling
        self._coupling: dict = {
            "method": "ibm",
            "mode": "two_way",
            "delta_function": "peskin_4pt",
        }

        # New physics configuration (stored as dicts, applied in _build_params)
        self._ibm_config: dict = {}
        self._lubrication_config: dict = {}
        self._stability_config: dict = {}
        self._adhesion_config: dict = {}
        self._scalar_config: dict = {}
        self._viscosity_contrast_config: dict = {}
        self._metrics_config: dict = {}
        self._checkpoint_config: dict = {}
        self._moving_wall_config: dict = {}
        self._scalar_sources: list = []  # (type_name, release, absorption)

        # Data output configuration (disabled by default; use data_output() to enable)
        self._data_output_config: dict = {
            "enabled": False,         # master switch — only generate when asked
            "interval": 0,            # 0 = use thermo interval
            "trajectory": True,       # per-capsule (step, id, type, x, y, D, R)
            "timeseries": True,       # global metrics (u_max, D_large, D_small, bonds)
            "positions": True,        # final capsule positions
            "bonds": True,            # final adhesion bonds
            "node_positions": False,  # full membrane node coordinates (large files!)
            "velocity_field": False,  # fluid velocity field snapshots (very large!)
            "format": "csv",          # "csv" or "dat"
            "directory": None,        # separate dir for data files (None = vtk dir)
        }

        # Interactions
        self._interactions: dict = {}

        # v1.2: seed, clog monitor
        self._seed: Optional[int] = None
        self._quasi2d: dict = {}
        self._clog_config: dict = {}

        # Timestep
        self._dt: float = 1.0

        # v3.0 groundwork: mode and compute backend (see pysoftflow.backends)
        self._dim: int = 2
        self._backend: str = "openmp"
        self._backend_fallback: Optional[str] = None
        self._mpi: bool = False
        self._threads: Optional[int] = None

        # v3.0: settings shared by 2D and 3D, and the 3D-only ones
        self._lattice: str = "D2Q9"
        self._rheology: dict = {}
        self._body_force3: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._wall_velocities: dict = {}
        self._inlet_profile = None
        self._solid_mask = None
        self._fluid3d = None
        self._gravity3: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        # Unit conversion (set by units())
        # _unit_dx, _unit_dt, _unit_rho are created only when units() is called

        # Output
        self._outputs: list = []
        self._thermo_interval: int = 0

        # Runtime
        self._initialized: bool = False
        self._core: Optional[_sc.Simulation] = None
        self._params: Optional[_sc.SimulationParams] = None

    # ══════════════════════════════════════════════════════════
    # 1. Domain & geometry
    # ══════════════════════════════════════════════════════════

    def domain(self, nx: int, ny: int, nz: Optional[int] = None,
               dim: Optional[int] = None, *, dimension: Optional[int] = None,
               lattice: Optional[str] = None) -> "SoftFlowSimulation":
        """Define the simulation domain size and dimension, in lattice units.

        As with LAMMPS's ``dimension`` command, this one choice sets the
        dimension for every later command: ``boundary``, ``fluid``,
        ``rheology``, ``body_force``, ``obstacle``, ``moving_wall``,
        ``output``, ``thermo`` and ``run`` then act in 2D or 3D. Commands that
        have no 3D version yet (particles, contact, quasi-2D, scalars) raise
        ``NotAvailableIn3D`` in a 3D run, naming the stage that brings them.

        Parameters
        ----------
        nx : int
            Domain width (number of columns).
        ny : int
            Domain height (number of rows).
        nz : int, optional
            Domain depth for a 3D run. Leave out for 2D and quasi-2D.
        dim, dimension : int, optional
            2 (default) or 3 (``dimension`` is the same, LAMMPS spelling).
            Defaults to 3 when ``nz`` is given.
        lattice : str, optional
            3D only: ``"D3Q19"`` (default) or ``"D3Q27"``. 2D runs use D2Q9.
        """
        from .backends import resolve_dimension
        if dimension is not None:
            if dim is not None and dim != dimension:
                raise ValueError("give dim or dimension, not both")
            dim = dimension
        self._dim = resolve_dimension(dim, nz)
        if nx < 3 or ny < 3:
            raise ValueError("Domain must be at least 3x3")
        if self._dim == 3:
            lat = (lattice or "D3Q19").upper()
            if lat not in ("D3Q19", "D3Q27"):
                raise ValueError("a 3D lattice is 'D3Q19' or 'D3Q27'")
            self._lattice = lat
            self._domain = {"nx": nx, "ny": ny, "nz": int(nz)}
            self._boundary = {"x": "inlet_outlet", "y": "wall", "z": "wall", "capsules": "follow"}
        else:
            if lattice not in (None, "D2Q9", "d2q9"):
                raise ValueError("2D runs use the D2Q9 lattice; D3Q19 and D3Q27 need dim=3")
            self._lattice = "D2Q9"
            self._domain = {"nx": nx, "ny": ny}
        return self

    def backend(self, name: str = "openmp", fallback: Optional[str] = None,
                threads: Optional[int] = None, mpi: bool = False) -> "SoftFlowSimulation":
        """Choose where the simulation runs.

        Parameters
        ----------
        name : str
            ``"openmp"`` (default, all cores), ``"serial"`` (one core, the
            same results bit for bit), ``"gpu"`` (3D: the fluid on one GPU,
            in a SoftFlow built with Kokkos for CUDA or HIP) or ``"kokkos"``
            (3D: the GPU's kernels on the CPU cores, the same bits as
            ``"openmp"`` in a strict build). ``pysoftflow.available_backends()``
            lists what this build has. On ``"gpu"`` and ``"kokkos"`` the
            particles, Shan-Chen, the free surface and 2D runs stay on the
            CPU (docs/3d/backends.md).
        fallback : str, optional
            Backend to use, with a warning, when ``name`` is not in this
            build. Without it an unavailable backend raises ``RuntimeError``.
        threads : int, optional
            OpenMP threads for ``"openmp"`` (default: ``OMP_NUM_THREADS`` or
            all cores).
        mpi : bool
            3D: split the fluid into z slabs over MPI processes, in a
            SoftFlow built with ``-DSOFTFLOW_ENABLE_MPI=ON``; start the script
            with ``mpirun -n 4 python run.py``. Each process runs the whole
            script, the results are the same bits as one process, and only
            rank 0 writes files and prints (docs/3d/mpi.md). Particles and
            scalars under MPI come later.
        """
        from .backends import resolve_backend, check_mpi
        self._backend = resolve_backend(name, fallback)
        self._backend_fallback = fallback
        self._mpi = check_mpi(bool(mpi), self._backend)
        if threads is not None and int(threads) < 1:
            raise ValueError("threads must be at least 1")
        self._threads = None if threads is None else int(threads)
        return self

    def boundary(self, x: str = "inlet_outlet", y: str = "wall",
                 capsules: str = "follow", *, z: Optional[str] = None) -> "SoftFlowSimulation":
        """Set boundary conditions.

        Parameters
        ----------
        x : str
            X-direction: ``"periodic"``, ``"inlet_outlet"`` (default),
            or ``"closed"`` (solid walls on all 4 sides; in 3D, walls at both
            x ends, ``"wall"`` is the same).
        y : str
            Y-direction: ``"wall"`` (default), ``"periodic"``, or ``"open"``
            (2D only).
        z : str, optional
            3D only: ``"wall"`` (default) or ``"periodic"``.
        capsules : str
            Capsule streamwise behaviour: ``"follow"`` (default) uses the same
            x-BC as the fluid; ``"periodic"`` recirculates capsules in x
            *independently* of the fluid. Use ``capsules="periodic"`` with
            ``x="inlet_outlet"`` for a finite suspension that recirculates at
            sustained concentration while the fluid is velocity/pressure-driven.
        """
        self._require_domain("boundary")
        if self._dim == 3:
            self._boundary = _dim3.check_boundary_3d(x, y, z or "wall", capsules)
            return self
        if z is not None:
            raise ValueError("boundary(z=...) needs a 3D domain: domain(nx, ny, nz, dim=3)")
        valid_x = ("periodic", "inlet_outlet", "closed")
        valid_y = ("wall", "periodic", "open")
        valid_caps = ("follow", "periodic")
        if x not in valid_x:
            raise ValueError(f"x boundary must be one of {valid_x}, got {x!r}")
        if y not in valid_y:
            raise ValueError(f"y boundary must be one of {valid_y}, got {y!r}")
        if capsules not in valid_caps:
            raise ValueError(f"capsules must be one of {valid_caps}, got {capsules!r}")
        self._boundary = {"x": x, "y": y, "capsules": capsules}
        return self

    def obstacle(self, shape: str, **kwargs) -> "SoftFlowSimulation":
        """Add a solid obstacle to the domain.

        Parameters
        ----------
        shape : str
            ``"circle"``, ``"rect"``, or ``"polygon"``. In 3D also
            ``"sphere"``, ``"box"`` and ``"cylinder"``; the 2D shapes are then
            extruded through the whole depth in z.
        **kwargs
            For circle: ``center=(cx, cy)``, ``radius=r``.
            For rect: ``p1=(x0, y0)``, ``p2=(x1, y1)``.
            For polygon: ``vertices=[(x0,y0), (x1,y1), ...]``.
            For sphere: ``center=(x, y, z)``, ``radius=r``.
            For box: ``p1=(x0, y0, z0)``, ``p2=(x1, y1, z1)``.
            For cylinder: ``center=(a, b)``, ``radius=r``, ``axis="z"``
            (``"x"`` or ``"y"`` also; ``center`` is in the other two axes).
        """
        self._require_domain("obstacle")
        if self._dim == 3:
            self._obstacles.append(_dim3.check_obstacle_3d(shape, kwargs))
            return self
        if shape in ("sphere", "box", "cylinder"):
            raise ValueError(f"a {shape!r} obstacle needs a 3D domain; in 2D use 'circle', 'rect' or 'polygon'")
        if shape == "circle":
            center = kwargs.get("center")
            radius = kwargs.get("radius")
            if center is None or radius is None:
                raise ValueError("Circle obstacle requires center=(cx,cy) and radius=r")
            self._obstacles.append({"shape": "circle", "cx": center[0],
                                     "cy": center[1], "radius": radius})
        elif shape == "rect":
            p1 = kwargs.get("p1")
            p2 = kwargs.get("p2")
            if p1 is None or p2 is None:
                raise ValueError("Rect obstacle requires p1=(x0,y0) and p2=(x1,y1)")
            self._obstacles.append({"shape": "rect", "x0": p1[0], "y0": p1[1],
                                     "x1": p2[0], "y1": p2[1]})
        elif shape == "polygon":
            vertices = kwargs.get("vertices")
            if vertices is None or len(vertices) < 3:
                raise ValueError("Polygon obstacle requires vertices=[(x0,y0), ...] with at least 3 vertices")
            # v1.2: a real obstacle (contact, adhesion, clog-monitor surface),
            # indexed in the order of obstacle() calls like circles and rects.
            self._obstacles.append({"shape": "polygon",
                                    "vertices": [(float(v[0]), float(v[1])) for v in vertices]})
            self._polygon_obstacles.append(vertices)
        else:
            raise ValueError(f"Unknown obstacle shape: {shape!r}. Use 'circle', 'rect', or 'polygon'.")
        return self

    def polygon_domain(self, vertices) -> "SoftFlowSimulation":
        """Confine flow to the interior of a polygon — exterior cells become SOLID.

        Parameters
        ----------
        vertices : list of (x, y) tuples
            Convex or concave polygon (≥3 vertices) in lattice units.
            Cells outside the polygon (ray-cast test) are marked SOLID.
        """
        self._require_domain("polygon_domain")
        if len(vertices) < 3:
            raise ValueError("polygon_domain requires at least 3 vertices")
        self._polygon_domains.append(list(vertices))
        return self

    # ══════════════════════════════════════════════════════════
    # 2. Fluid definition
    # ══════════════════════════════════════════════════════════

    def fluid(
        self,
        type: str = "custom",
        method: str = "lbm",
        tau: Optional[float] = None,
        density: Optional[float] = None,
        viscosity: Optional[float] = None,
        inlet_velocity: Optional[float] = None,
        outlet_density: Optional[float] = None,
        inlet_density: Optional[float] = None,
        pressure: Optional[float] = None,
        use_mrt: bool = False,
        collision: Optional[str] = None,
        max_lattice_force: Optional[float] = None,
        mrt_lambda: Optional[float] = None,
        trt_lambda: Optional[float] = None,
    ) -> "SoftFlowSimulation":
        """Configure the fluid solver (the same command in 2D and 3D).

        Parameters
        ----------
        type : str
            Fluid preset: ``"water"``, ``"air"``, ``"custom"``, or ``"none"``.
        method : str
            Solver method (currently only ``"lbm"``).
        tau : float, optional
            BGK relaxation time. Overrides preset value if given.
        density : float, optional
            Initial fluid density. Overrides preset value if given.
        viscosity : float, optional
            Kinematic viscosity (alternative to tau: tau = 3*nu + 0.5).
        inlet_velocity : float, optional
            Inlet velocity for inlet/outlet BCs.
        outlet_density : float, optional
            Outlet density for inlet/outlet BCs.
        inlet_density : float, optional
            Pressure-driven channel (inlet/outlet BCs): a density inlet in
            place of the velocity inlet. The driving pressure difference is
            ``(inlet_density - outlet_density) / 3`` in lattice units. Under
            vertical gravity both densities follow the hydrostatic profile.
        pressure : float, optional
            Reference pressure (stored for future use).
        use_mrt : bool
            Use MRT collision instead of BGK. Deprecated; use ``collision="mrt"``.
        collision : str
            Collision operator. 2D: ``"bgk"`` (default), ``"mrt"``, or ``"regularized"``.
            Regularized BGK (Latt & Chopard 2006) gives better stability at low tau.
            3D: ``"trt"`` (default; two relaxation times, Lambda = 3/16, so
            bounce-back walls and particle surfaces sit at the same place for
            every tau), ``"bgk"``, ``"mrt"`` or ``"regularized"``. Below tau
            ~ 0.53 with fast flow, ``"regularized"`` is the more stable choice.
        max_lattice_force : float, optional
            IBM/body-force per-cell magnitude cap (default 0.01). Membrane
            forces during dense collisions can exceed the default cap and
            cause silent truncation; raise to 0.02–0.05 for higher Reynolds
            or denser suspensions, or to a very large number to disable.
            Phase-1 ``checkStability`` will report how many nodes hit the
            cap each step.
        mrt_lambda : float, optional
            v1.2, MRT only: the odd-mode rate follows the TRT magic parameter
            Lambda = (1/s_nu - 1/2)(1/s_q - 1/2) (default 3/16), which puts
            bounce-back walls at the same place for every tau. ``<= 0``
            restores the v1.1 fixed ``s_q = 1.4``.
        trt_lambda : float, optional
            3D, TRT only: the magic parameter (default 3/16, walls exactly
            half-way).

        In 3D, ``inlet_velocity`` may be a number (along x) or (ux, uy, uz).
        """
        self._require_domain("fluid")
        if self._dim == 3:
            return self._fluid_3d(type, tau, density, viscosity, inlet_velocity, outlet_density,
                                  inlet_density, use_mrt, collision, max_lattice_force,
                                  mrt_lambda, trt_lambda)
        if collision is None:
            collision = "bgk"   # the 2D default (the v2.x engine has no TRT)
        if trt_lambda is not None or collision == "trt":
            raise ValueError("collision='trt' is the 3D fluid's operator; in 2D use collision='mrt', "
                             "whose mrt_lambda (default 3/16) gives the same wall placement")
        if type not in _FLUID_PRESETS:
            raise ValueError(f"Unknown fluid type: {type!r}. "
                             f"Choose from {list(_FLUID_PRESETS.keys())}")
        if collision not in _COLLISION_MODELS:
            raise ValueError(f"Unknown collision model: {collision!r}. "
                             f"Choose from {list(_COLLISION_MODELS.keys())}")

        config = {"type": type, "method": method}

        # Start from preset defaults
        preset = _FLUID_PRESETS[type]
        config["tau"] = preset.get("tau", 0.8)
        config["rho0"] = preset.get("rho0", 1.0)

        # Override with explicit values
        if viscosity is not None:
            config["tau"] = 3.0 * viscosity + 0.5
        if tau is not None:
            config["tau"] = tau
        if density is not None:
            config["rho0"] = density
        if inlet_velocity is not None:
            config["inlet_velocity"] = inlet_velocity
        if outlet_density is not None:
            config["outlet_density"] = outlet_density
        if inlet_density is not None:
            if inlet_velocity is not None:
                raise ValueError("fluid(): give inlet_velocity or inlet_density, not both")
            config["inlet_density"] = float(inlet_density)
        if pressure is not None:
            config["pressure"] = pressure

        # Collision model
        if use_mrt:
            config["collision"] = "mrt"
        else:
            config["collision"] = collision

        # Phase-1 IBM force cap. None → leave default (0.01) untouched.
        if max_lattice_force is not None:
            config["max_lattice_force"] = float(max_lattice_force)

        if mrt_lambda is not None:
            config["mrt_lambda"] = float(mrt_lambda)

        self._fluid_config = config
        return self

    def _fluid_3d(self, type, tau, density, viscosity, inlet_velocity, outlet_density,
                  inlet_density, use_mrt, collision, max_lattice_force, mrt_lambda, trt_lambda):
        if type not in _FLUID_PRESETS:
            raise ValueError(f"Unknown fluid type: {type!r}. Choose from {list(_FLUID_PRESETS.keys())}")
        if use_mrt:
            collision = "mrt"
        if collision is None:
            collision = "trt"   # the 3D default (v3.0): walls half-way for every tau
        if collision not in ("bgk", "trt", "regularized", "mrt"):
            raise ValueError(f"3D collision must be 'bgk', 'trt', 'regularized' or 'mrt', got {collision!r}")
        if mrt_lambda is not None and collision != "mrt":
            raise ValueError("mrt_lambda is for collision='mrt'")
        if mrt_lambda is not None and not mrt_lambda > 0.0:
            raise ValueError("3D MRT needs mrt_lambda > 0 (3/16 puts walls half-way for every tau)")
        if inlet_density is not None:
            if inlet_velocity is not None:
                raise ValueError("fluid(): give inlet_velocity or inlet_density, not both")
            if not float(inlet_density) > 0.0:
                raise ValueError("inlet_density must be > 0")
        preset = _FLUID_PRESETS[type]
        config = {"type": type, "method": "lbm", "tau": preset.get("tau", 0.8),
                  "rho0": preset.get("rho0", 1.0), "collision": collision, "dim3": True}
        if mrt_lambda is not None:
            config["mrt_lambda"] = float(mrt_lambda)
        if inlet_density is not None:
            config["inlet_density"] = float(inlet_density)
        if viscosity is not None:
            config["tau"] = 3.0 * viscosity + 0.5
        if tau is not None:
            config["tau"] = tau
        if density is not None:
            config["rho0"] = density
        if inlet_velocity is not None:
            config["inlet_velocity"] = (float(inlet_velocity) if np.isscalar(inlet_velocity)
                                        else _dim3.as_vec3(inlet_velocity, "inlet_velocity"))
        if outlet_density is not None:
            config["outlet_density"] = outlet_density
        if trt_lambda is not None:
            config["trt_lambda"] = float(trt_lambda)
        if max_lattice_force is not None:
            config["max_lattice_force"] = float(max_lattice_force)   # used with particles
        self._fluid_config = config
        return self

    def rheology(self, model: str = "newtonian", *, K: float = 0.1, n: float = 0.5,
                 nu_0: float = 0.1667, nu_inf: float = 0.0033, lam: float = 3.313,
                 tau_min: float = 0.505, tau_max: float = 2.0) -> "SoftFlowSimulation":
        """Viscosity model of the suspending fluid, the same in 2D and 3D.

        Parameters
        ----------
        model : str
            ``"newtonian"`` (default, viscosity from ``fluid(tau=...)``),
            ``"power_law"`` (nu = K * gamma_dot**(n - 1)) or ``"carreau"``
            (nu = nu_inf + (nu_0 - nu_inf) * (1 + (lam gamma_dot)**2)**((n - 1)/2)).
        K, n : float
            Power-law consistency and index (n < 1 shear-thinning); ``n`` is
            also the Carreau index.
        nu_0, nu_inf, lam : float
            Carreau zero- and infinite-shear viscosity and time constant.
        tau_min, tau_max : float
            Bounds on the local relaxation time, for stability.
        """
        models = ("newtonian", "power_law", "carreau")
        if model not in models:
            raise ValueError(f"model must be one of {models}, got {model!r}")
        if not (0.5 < tau_min < tau_max):
            raise ValueError("need 0.5 < tau_min < tau_max")
        if model == "newtonian":
            self._rheology = {}
        else:
            self._rheology = {"model": model, "K": float(K), "n": float(n), "nu_0": float(nu_0),
                              "nu_inf": float(nu_inf), "lam": float(lam),
                              "tau_min": float(tau_min), "tau_max": float(tau_max)}
        return self

    def solid_mask(self, mask) -> "SoftFlowSimulation":
        """3D: mark solid nodes from a boolean array of shape (nz, ny, nx), e.g. a
        voxelised porous medium. Added to the obstacles; half-way bounce-back."""
        self._require_domain("solid_mask")
        if self._dim != 3:
            raise ValueError("solid_mask() is for 3D domains; in 2D use obstacle() or polygon_domain()")
        d = self._domain
        m = np.asarray(mask, dtype=bool)
        if m.shape != (d["nz"], d["ny"], d["nx"]):
            raise ValueError(f"mask must have shape (nz, ny, nx) = {(d['nz'], d['ny'], d['nx'])}")
        self._solid_mask = m
        return self

    def inlet_profile(self, profile) -> "SoftFlowSimulation":
        """3D, ``x="inlet_outlet"``: inlet velocity per (z, y) node, an array of
        shape (nz, ny) for u_x or (3, nz, ny) for all three components."""
        self._require_domain("inlet_profile")
        if self._dim != 3:
            raise ValueError("inlet_profile() is for 3D domains; 2D inlets take fluid(inlet_velocity=...)")
        d = self._domain
        prof = np.asarray(profile, dtype=float)
        if prof.ndim == 2:
            prof = np.stack([prof, np.zeros_like(prof), np.zeros_like(prof)])
        if prof.shape != (3, d["nz"], d["ny"]):
            raise ValueError(f"profile must have shape (nz, ny) or (3, nz, ny) = (3, {d['nz']}, {d['ny']})")
        self._inlet_profile = prof
        return self

    def fluid_fill(self, mode: str = "all", name: Optional[str] = None) -> "SoftFlowSimulation":
        """Define the area to fill with fluid.

        Parameters
        ----------
        mode : str
            ``"all"`` fills entire domain (default).
            ``"region"`` fills only a named region: the rest of the domain
            starts as gas of a free surface (``enable_free_surface()`` is
            switched on with its defaults if it is not on yet; call it first
            to set ``rho_atm`` and ``threshold``). Nodes with centres inside
            the region (x0 <= x < x1, and so on) start as liquid.
        name : str, optional
            Region name (required if mode is ``"region"``).
        """
        if mode not in ("all", "region"):
            raise ValueError("fluid_fill mode must be 'all' or 'region'")
        if mode == "region" and name is None:
            raise ValueError("fluid_fill('region') requires name='region_name'")
        if mode == "region" and name not in self._regions:
            raise ValueError(f"fluid_fill: region {name!r} is not defined; call region() first")
        self._fluid_fill_mode = mode
        self._fluid_fill_region = name
        if mode == "region" and not getattr(self, "_free_surface_config", {}).get("enabled"):
            self.enable_free_surface()   # the rest of the domain starts as gas
        return self

    def fluid_phases(self, n: int = 1, G: float = -1.0,
                     eos: str = "carnahan_starling",
                     T: float = 0.06, a: float = 1.0,
                     b: float = 4.0, R: float = 1.0) -> "SoftFlowSimulation":
        """Configure single or two-phase fluid (Shan-Chen multiphase).

        Parameters
        ----------
        n : int
            Number of phases: 1 (default) or 2.
        G : float
            Shan-Chen interaction strength.
        eos : str
            Equation of state: ``"exponential"`` or ``"carnahan_starling"``.
        T, a, b, R : float
            Carnahan-Starling parameters.

        3D: the same model on D3Q19 or D3Q27 (the same coexistence densities
        as on D2Q9, since the weights are isotropic to the same order).
        Start the two phases with ``initial_density()``; a uniform start
        only separates through round-off, as in 2D.
        """
        if n not in (1, 2):
            raise ValueError("Number of fluid phases must be 1 or 2")
        self._fluid_phases = n
        self._shan_chen_G = G
        if eos == "carnahan_starling":
            self._shan_chen_eos = 1
            self._shan_chen_cs = {"a": a, "b": b, "T": T, "R": R}
        elif eos == "exponential":
            self._shan_chen_eos = 0
            self._shan_chen_cs = {}
        else:
            raise ValueError(f"Unknown EOS: {eos!r}. Use 'exponential' or 'carnahan_starling'")
        return self

    # ══════════════════════════════════════════════════════════
    # 3. Particle types (extended with membrane models)
    # ══════════════════════════════════════════════════════════

    def _particle_type_3d(self, name, is_rigid, density, shape, model, *, G_s=None, k_stretch=0.1,
                          C_skalak=10.0, C_yeoh=1.0 / 30.0, k_bend=0.0, k_area=0.0, k_perimeter=0.0,
                          viscosity_ratio=1.0, aspect_ratio=1.0, mesh=None, wlc_L_max_ratio=2.2,
                          wlc_kBT_p=0.0, wlc_k_pow=0.0, eta_membrane=None):
        if not is_rigid:
            if model == "wlc" and (wlc_kBT_p or wlc_k_pow):
                raise ValueError("in 3D the WLC-POW springs are calibrated edge by edge from G_s "
                                 "(Fedosov et al. 2010); leave wlc_kBT_p and wlc_k_pow at 0 and set "
                                 "G_s and wlc_L_max_ratio")
            if model == "hookean" and G_s is not None:
                raise ValueError("particle_type(model='hookean'): G_s is not used by the Hookean law; set its "
                                 "stiffness with k_stretch (in 3D the network's shear modulus), or use "
                                 "model='neo_hookean'/'skalak' for a G_s-based law.")
            self._capsule_type_3d(name, density, shape, model, G_s, k_stretch, C_skalak, C_yeoh,
                                  k_bend, k_area, k_perimeter, viscosity_ratio, aspect_ratio, mesh,
                                  wlc_L_max_ratio)
            eta = 0.0 if eta_membrane is None else float(eta_membrane)
            if not eta >= 0.0:
                raise ValueError("eta_membrane must be >= 0")
            self._particle_types[name]["eta_m"] = eta
            return self
        if mesh is not None:
            raise ValueError("mesh= is for deformable 3D capsules (is_rigid=False)")
        if shape not in ("circle", "sphere", "ellipse", "ellipsoid"):
            raise not_in_3d(f"particle_type(shape={shape!r}, is_rigid=True)", "rigid_shapes")
        if not density >= 0.3:
            raise ValueError("a free 3D rigid particle needs density >= 0.3 (fluid density 1)")
        axes = (1.0, 1.0, 1.0)
        if shape in ("ellipse", "ellipsoid"):
            a = np.atleast_1d(np.asarray(aspect_ratio, dtype=float))
            if a.size not in (1, 2) or not np.all(a > 0):
                raise ValueError("a rigid 3D ellipsoid needs aspect_ratio a (a:1:1) or (a, b) (a:b:1) > 0")
            axes = (float(a[0]), float(a[1]) if a.size == 2 else 1.0, 1.0)
        self._particle_types[name] = {"dim": 3, "rigid": True, "density": float(density), "axes": axes}
        self._particle_type_ids[name] = self._next_type_id
        self._next_type_id += 1
        return self

    def _capsule_type_3d(self, name, density, shape, model, G_s, k_stretch, C_skalak, C_yeoh, k_bend,
                         k_area, k_perimeter, viscosity_ratio, aspect_ratio, mesh, wlc_L_max_ratio=2.2):
        if model not in ("neo_hookean", "skalak", "yeoh", "wlc", "hookean"):
            raise not_in_3d(f"particle_type({name!r}, model={model!r})", "membrane_law")
        if not viscosity_ratio > 0.0:
            raise ValueError("viscosity_ratio must be > 0")
        if not density > 0.0:
            raise ValueError("density must be > 0")
        if model == "wlc" and not wlc_L_max_ratio > 1.0:
            raise ValueError("wlc_L_max_ratio must be > 1")
        if shape not in ("circle", "sphere", "ellipse", "ellipsoid", "rbc", "biconcave"):
            raise ValueError(f"3D capsule shape {shape!r}: use 'sphere', 'ellipsoid', 'rbc' or mesh='file.obj'")
        Gs = float(k_stretch if G_s is None else G_s)
        for label, v in (("G_s", Gs), ("C_skalak", C_skalak), ("C_yeoh", C_yeoh), ("k_bend", k_bend),
                         ("k_area", k_area), ("k_perimeter", k_perimeter)):
            if not v >= 0.0:
                raise ValueError(f"{label} must be >= 0")
        if shape in ("ellipse", "ellipsoid"):
            a = np.atleast_1d(np.asarray(aspect_ratio, dtype=float))
            if a.size not in (1, 2) or not np.all(a > 0):
                raise ValueError("a 3D ellipsoid needs aspect_ratio a (a:1:1) or (a, b) (a:b:1) > 0")
            axes = (float(a[0]), float(a[1]) if a.size == 2 else 1.0, 1.0)
        elif shape in ("rbc", "biconcave"):
            axes = "rbc"
        else:
            axes = (1.0, 1.0, 1.0)
        if mesh is not None and not os.path.isfile(str(mesh)):
            raise ValueError(f"mesh file not found: {mesh!r}")
        self._particle_types[name] = {
            "dim": 3, "rigid": False, "law": model, "Gs": Gs,
            "C": float(C_yeoh if model == "yeoh" else C_skalak),
            "viscosity_ratio": float(viscosity_ratio), "density": float(density),
            # dihedral bending: k_b = 2 kappa / sqrt(3) (Gompper & Kroll 1996)
            "kb": 2.0 * float(k_bend) / np.sqrt(3.0), "k_bend": float(k_bend),
            "kV": float(k_area), "kA": float(k_perimeter), "axes": axes,
            "mesh": None if mesh is None else str(mesh),
            "x0": 1.0 / float(wlc_L_max_ratio)}
        self._particle_type_ids[name] = self._next_type_id
        self._next_type_id += 1
        return self

    def particle_type(
        self,
        name: str,
        model: str = "hookean",
        k_stretch: float = 0.1,
        G_s: Optional[float] = None,
        C_skalak: float = 10.0,
        C_yeoh: float = 1.0 / 30.0,
        k_bend: float = 0.005,
        k_area: float = 0.5,
        k_perimeter: float = 0.1,
        gamma_visc: float = 0.01,
        eta_membrane: Optional[float] = None,
        use_helfrich: bool = False,
        kappa_0: float = 0.0,
        viscosity_ratio: float = 1.0,
        wlc_L_max_ratio: float = 2.2,
        wlc_kBT_p: float = 0.0,
        wlc_k_pow: float = 0.0,
        density: float = 1.0,
        shape: str = "circle",
        aspect_ratio: float = 1.0,
        indent_depth: float = 0.4,
        is_rigid: bool = False,
        outline=None,
        thickness: Optional[float] = None,
        film: Optional[float] = None,
        film_bottom: Optional[float] = None,
        film_top: Optional[float] = None,
        film_model: str = "fixed",
        surface_tension: float = 0.0,
        film_min: float = 0.02,
        faces: bool = True,
        plate_friction: float = 0.0,
        mesh: Optional[str] = None,
    ) -> "SoftFlowSimulation":
        """Define a named particle (capsule) type with membrane properties.

        **Quasi-2D (v2.0) 3D description.** With ``quasi2d()`` on, give the
        particle's 3D thickness ``thickness`` = b (lattice units) and its
        lubricating films to the plates: ``film`` (both films, symmetric),
        or ``film_bottom`` / ``film_top`` (h1 + b + h2 = gap; one of them is
        enough). ``film_model="bretherton"`` uses the Bretherton/Park-Homsy
        film of a pancake droplet, h = 0.643 (gap/2) (3 Ca)^(2/3) with
        Ca = mu U / ``surface_tension``, recomputed from the particle speed
        (then b = gap - 2h and ``thickness`` is not needed).
        With a thickness, every material input of this type is 3D:
        ``k_stretch``/``G_s``/``eta_membrane`` are surface moduli of the
        closed shell (``faces=True``: two faces and the rim band; ``False``:
        rim band only), ``k_bend`` is the shell bending modulus, and
        ``density`` is the 3D density (buoyancy uses the volume area x b).
        ``plate_friction`` is a Coulomb coefficient against the plate the
        particle rests on (load from ``quasi2d(gravity_normal=...)`` or
        ``tilted_gravity``). See docs/quasi2d.md.

        ``outline`` (optional): closed rest outline as an (N, 2) array of
        points relative to the cell centre, in units of the particle radius
        (the radius given to ``generate``/``particle`` scales it). Use it to
        supply any rest shape from Python, e.g. a red-cell profile; N is the
        number of membrane nodes, so space the points ~0.75/radius apart.

        Parameters
        ----------
        name : str
            Type name (e.g. ``"rbc"``, ``"cancer_cell"``, ``"platelet"``).
        model : str
            Membrane constitutive model:

            - ``"hookean"`` — linear springs (default)
            - ``"neo_hookean"`` — nonlinear hyperelastic (Barthes-Biesel)
            - ``"skalak"`` — area-dilatation resistant (Skalak 1973, for RBCs)
            - ``"wlc"`` — Worm-Like Chain (Fedosov et al., Biophys J 2010,
              nonlinear polymer chain model for cytoskeletal networks)

            In 3D: ``"neo_hookean"``, ``"skalak"`` and ``"yeoh"`` (the
            neo-Hookean term plus ``C_yeoh * G_s * J^3``, Mills et al. 2004,
            ``C_yeoh = 1/30``) on a triangulated membrane. A 3D red cell is
            ``shape="rbc"`` (the biconcave rest shape of Evans & Skalak, radius
            = the cell's radius) with ``model="skalak"`` and a large
            ``C_skalak`` (about 100: area nearly fixed), ``k_bend`` and
            ``viscosity_ratio=5`` (needs ``viscosity_contrast()``, as in 2D).
            3D ``density`` != 1 makes the capsule heavy under
            ``gravity(..., apply_to="particles")``. See docs/3d/stage4.md.

        k_stretch : float
            Stretching stiffness (used only for ``"hookean"`` model).
        G_s : float, optional
            Surface shear modulus (used for ``"neo_hookean"``, ``"skalak"``,
            and ``"wlc"`` models). If not given, defaults to ``k_stretch``.
        C_skalak : float
            Skalak area dilatation parameter C (only for ``"skalak"`` model).
        k_bend : float
            Bending modulus of E_b = (k_bend/2) * integral (kappa-kappa_ref)^2 ds.
            Forces are the exact gradient of the discrete energy. The
            reference is the initial (rest) shape unless ``use_helfrich``.
        k_area : float
            Area conservation stiffness.
        k_perimeter : float
            Perimeter conservation stiffness.
        gamma_visc : float
            Damping of the deformation velocity of the membrane nodes
            (rigid translation and rotation are removed, so it exerts no
            net force or torque and does not slow the capsule down).
        eta_membrane : float
            Kelvin-Voigt membrane viscosity (strain-rate damping).
            Resists rapid deformation while allowing slow deformation.
            Higher values = more viscous response. Default 0.05 in 2D. In 3D
            it is the membrane's surface shear viscosity eta_m (a dashpot on
            every mesh edge, Fedosov et al. 2010), default 0 (none).
        use_helfrich : bool
            Use a uniform spontaneous curvature ``kappa_0`` as bending
            reference instead of the rest shape.
        kappa_0 : float
            Spontaneous curvature for Helfrich bending (0 -> 1/radius).
        viscosity_ratio : float
            Interior/exterior viscosity ratio (RBCs: ~5).
        wlc_L_max_ratio : float
            WLC maximum extension ratio L_max/L0 (default 2.2).
            Controls how much the membrane can stretch before diverging.
            Typical: 2.0-3.0.  Only used for ``"wlc"`` model.
        wlc_kBT_p : float
            WLC thermal energy / persistence length.  If 0 (default),
            auto-computed from G_s to match shear modulus at small strain.
            Only used for ``"wlc"`` model.
        wlc_k_pow : float
            WLC repulsive power-law coefficient.  If 0 (default),
            auto-computed to balance WLC force at rest length.
            Only used for ``"wlc"`` model.
        density : float
            Capsule density in lattice units (default 1.0 = neutrally buoyant).
            When ``density != 1.0`` and gravity is set, a net buoyancy force
            ``F = (rho_cap - rho_fluid) * A * g`` is applied to each capsule.
            Use physical density values (e.g. 1090 for RBC) when ``units()``
            mapping is configured.
        """
        if self._dim == 3:
            return self._particle_type_3d(name, is_rigid, density, shape, model, G_s=G_s,
                                          k_stretch=k_stretch, C_skalak=C_skalak, C_yeoh=C_yeoh,
                                          k_bend=k_bend,
                                          k_area=k_area, k_perimeter=k_perimeter,
                                          viscosity_ratio=viscosity_ratio,
                                          aspect_ratio=aspect_ratio, mesh=mesh,
                                          wlc_L_max_ratio=wlc_L_max_ratio, wlc_kBT_p=wlc_kBT_p,
                                          wlc_k_pow=wlc_k_pow, eta_membrane=eta_membrane)
        if mesh is not None:
            raise ValueError("particle_type(mesh=...) is for 3D capsules")
        if model == "yeoh":
            raise ValueError("model='yeoh' is a 3D capsule option; in 2D use model='skalak' or 'wlc'")
        if model not in _MEMBRANE_MODELS:
            raise ValueError(f"Unknown membrane model: {model!r}. "
                             f"Choose from {list(_MEMBRANE_MODELS.keys())}")

        mp = _sc.MembraneParams()
        mp.model = _MEMBRANE_MODELS[model]

        # Stretching parameters
        if model == "hookean":
            if G_s is not None:
                raise ValueError(
                    "particle_type(model='hookean'): G_s is not used by the "
                    "Hookean law; set its stiffness with k_stretch, or use "
                    "model='neo_hookean'/'skalak' for a G_s-based law.")
            mp.k_stretch = k_stretch
        else:
            mp.G_s = G_s if G_s is not None else k_stretch
            if model == "skalak":
                mp.C_skalak = C_skalak
            elif model == "wlc":
                mp.wlc_L_max_ratio = wlc_L_max_ratio
                mp.wlc_kBT_p = wlc_kBT_p
                mp.wlc_k_pow = wlc_k_pow

        # Bending
        mp.k_bend = k_bend
        if use_helfrich:
            mp.use_helfrich_bending = True
            mp.kappa_0 = kappa_0

        # Conservation
        mp.k_area = k_area
        mp.k_perimeter = k_perimeter
        mp.gamma_visc = gamma_visc
        mp.eta_membrane = 0.05 if eta_membrane is None else eta_membrane

        # Viscosity contrast
        mp.viscosity_ratio = viscosity_ratio

        # Density (1.0 = neutrally buoyant / massless IBM)
        mp.density = density

        # Shape
        mp.shape = _CAPSULE_SHAPES.get(shape, _sc.CapsuleShape.CIRCLE)
        mp.aspect_ratio = aspect_ratio
        mp.indent_depth = indent_depth
        if is_rigid:
            warnings.warn(
                "particle_type(is_rigid=True): node velocities are projected "
                "onto a rigid-body motion, but no force is spread to the fluid, "
                "so the particle is a passive tracer (it does not disturb the "
                "flow or migrate laterally).  For a hydrodynamically active "
                "near-rigid particle use a stiff elastic capsule (e.g. "
                "model='hookean' with large k_stretch and use_helfrich=True).",
                stacklevel=2)
        mp.is_rigid = is_rigid
        if outline is not None:
            pts = [(float(x), float(y)) for x, y in outline]
            if len(pts) < 3:
                raise ValueError("outline needs at least 3 points")
            mp.shape = _sc.CapsuleShape.CUSTOM
            mp.custom_outline = [_sc.Vec2d(x, y) for x, y in pts]

        # v2.0 quasi-2D 3D description
        if film_model not in ("fixed", "bretherton"):
            raise ValueError("film_model must be 'fixed' or 'bretherton'")
        if hasattr(_sc, "Quasi2DParticleParams"):
            q = _sc.Quasi2DParticleParams()
            if film is not None and (film_bottom is not None or film_top is not None):
                raise ValueError("give either film (symmetric) or film_bottom/film_top")
            if film_model == "bretherton":
                if not surface_tension > 0:
                    raise ValueError("film_model='bretherton' needs surface_tension > 0")
                q.film_model = 1
                q.surface_tension = float(surface_tension)
            elif thickness is not None:
                if not thickness > 0:
                    raise ValueError("thickness must be > 0")
                q.thickness = float(thickness)
                if film is not None:
                    q.film_bottom = q.film_top = float(film)
                if film_bottom is not None:
                    q.film_bottom = float(film_bottom)
                if film_top is not None:
                    q.film_top = float(film_top)
            elif any(v is not None for v in (film, film_bottom, film_top)):
                raise ValueError("films need a particle thickness (thickness=...)")
            q.film_min = float(film_min)
            q.faces = bool(faces)
            q.plate_friction = float(plate_friction)
            mp.q2d = q

        self._particle_types[name] = mp
        if name not in self._particle_type_ids:
            self._particle_type_ids[name] = self._next_type_id
            self._next_type_id += 1
        return self

    # ══════════════════════════════════════════════════════════
    # 4. Physical parameters
    # ══════════════════════════════════════════════════════════

    def gravity(self, gx: float = 0.0, gy: float = 0.0,
                apply_to: str = "all", *, gz: float = 0.0) -> "SoftFlowSimulation":
        """Set gravitational acceleration (lattice units).

        Parameters
        ----------
        gx, gy : float
            Gravitational acceleration components (lattice units).
        apply_to : str
            ``"fluid"`` — density-weighted body force on fluid only
            (standard LBM gravity: F = rho * g).
            ``"capsules"`` — buoyancy force on capsules only
            (F = (rho_cap - rho_fluid) * A * g on each capsule).
            ``"all"`` — both fluid gravity and capsule buoyancy (default).
            Capsules with ``density=1.0`` are unaffected by buoyancy.
            3D: the same three choices (``"particles"`` is ``"capsules"``);
            spheres and capsules feel (rho_p - rho_f) V_p g, and with
            ``"fluid"`` or ``"all"`` the fluid feels rho g at every node (a
            closed box settles to the hydrostatic profile).
        gz : float
            3D: z component.
        """
        if self._dim == 3:
            if apply_to not in ("fluid", "capsules", "particles", "all"):
                raise ValueError(f"apply_to must be 'fluid', 'particles' ('capsules') or 'all', got {apply_to!r}")
            g = (float(gx), float(gy), float(gz))
            self._gravity3 = g if apply_to != "fluid" else (0.0, 0.0, 0.0)
            self._gravity3_fluid = g if apply_to in ("fluid", "all") else (0.0, 0.0, 0.0)
            return self
        if gz != 0.0:
            raise ValueError("gravity(gz=...) needs a 3D domain")
        if apply_to not in ("fluid", "capsules", "all"):
            raise ValueError(f"apply_to must be 'fluid', 'capsules', or 'all', got {apply_to!r}")
        self._gravity = (gx, gy)
        self._gravity_target = apply_to
        return self

    def body_force(self, fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> "SoftFlowSimulation":
        """Set a constant uniform body force on the fluid (lattice units).

        Used to drive flow in periodic channels (Poiseuille).
        Unlike gravity, this is NOT multiplied by density.
        ``fz`` is for 3D domains.
        """
        if fz != 0.0 and self._dim != 3:
            raise ValueError("body_force(fz=...) needs a 3D domain")
        self._body_force = (fx, fy)
        self._body_force3 = (float(fx), float(fy), float(fz))
        return self

    def pressure_gradient(self, dp_dx: float = 0.0, dp_dy: float = 0.0,
                          dp_dz: float = 0.0) -> "SoftFlowSimulation":
        """Set a pressure gradient (converted to equivalent body force).

        In LBM: F = -dp/dx / (rho * cs^2), where cs^2 = 1/3.
        ``dp_dz`` is for 3D domains.
        """
        if dp_dz != 0.0 and self._dim != 3:
            raise ValueError("pressure_gradient(dp_dz=...) needs a 3D domain")
        rho0 = self._fluid_config.get("rho0", 1.0)
        cs2 = 1.0 / 3.0
        self._body_force = (-dp_dx / (rho0 * cs2), -dp_dy / (rho0 * cs2))
        self._body_force3 = self._body_force + (-dp_dz / (rho0 * cs2),)
        return self

    # ══════════════════════════════════════════════════════════
    # 5. Coupling (extended with IBM iterations)
    # ══════════════════════════════════════════════════════════

    def _fluid_fill_complement_2d(self):
        """Rectangles (inclusive node ranges) outside the fluid_fill region."""
        if self._fluid_fill_mode != "region":
            return []
        x0, y0, x1, y1 = self._regions[self._fluid_fill_region]
        nx, ny = self._domain["nx"], self._domain["ny"]
        ix0, ix1 = int(np.ceil(x0)), int(np.ceil(x1)) - 1   # nodes with x0 <= i < x1
        iy0, iy1 = int(np.ceil(y0)), int(np.ceil(y1)) - 1
        out = [(0, 0, ix0 - 1, ny - 1), (ix1 + 1, 0, nx - 1, ny - 1),
               (ix0, 0, ix1, iy0 - 1), (ix0, iy1 + 1, ix1, ny - 1)]
        return [r for r in out if r[2] >= r[0] and r[3] >= r[1]]

    def coupling(
        self,
        method: str = "ibm",
        mode: str = "two_way",
        delta_function: str = "peskin_4pt",
        drag: float = 1.0,
    ) -> "SoftFlowSimulation":
        """Configure fluid-particle coupling (the same in 2D and 3D).

        Parameters
        ----------
        method : str
            ``"ibm"`` (immersed boundary, default) or ``"none"``: the
            particles do not interact with the fluid and move dry, as in
            ``fluid(type="none")`` (the fluid still runs, without them).
        mode : str
            With ``"ibm"``: ``"two_way"`` (default), the particles force the
            fluid and move with it; ``"one_way"``, the fluid carries the
            particles and feels nothing from them: deformable capsules move
            with the fluid as passive tracers (their membrane forces then act
            on nothing), rigid particles at the rigid-body fit of the fluid
            velocity at their nodes or markers.
        delta_function : str
            IBM delta function: ``"peskin_4pt"`` (the only one).
        drag : float
            Dry particles (``method="none"`` or ``fluid(type="none")``): an
            overdamped medium, each membrane node moving at F / (drag l) with
            l its length (2D) or area (3D) share, a rigid particle at
            U = F / (drag L) and Omega = J^-1 T / drag, L its perimeter or
            area and J = sum l (|r|^2 1 - r r) over its surface. Lattice units.
        """
        valid_methods = ("ibm", "none")
        valid_modes = ("two_way", "one_way")
        if method not in valid_methods:
            raise ValueError(f"Coupling method must be one of {valid_methods}")
        if mode not in valid_modes:
            raise ValueError(f"Coupling mode must be one of {valid_modes}")
        if delta_function != "peskin_4pt":
            raise ValueError("delta_function: only 'peskin_4pt' is implemented")
        if not float(drag) > 0.0:
            raise ValueError("coupling(drag=...) must be > 0")
        self._coupling = {
            "method": method,
            "mode": mode,
            "delta_function": delta_function,
            "drag": float(drag),
        }
        return self

    def ibm(self, iterations: Optional[int] = None, membrane_iterations: int = 0,
            membrane_relaxation: float = 0.5,
            capsule_retraction: Union[float, str] = 0.0) -> "SoftFlowSimulation":
        """Configure the rigid-body constraint forcing (Luo et al. 2007).

        Deformable capsules are always coupled by standard force spreading
        (nodal elastic forces, no velocity correction). Capsule types with
        ``is_rigid=True`` additionally receive a multi-direct-forcing
        constraint that makes the fluid at their boundary move as a rigid
        body (force- and torque-free).

        Parameters
        ----------
        iterations : int, optional
            Number of constraint passes per step for rigid capsules (>= 1).
            1 already gives ~1-2 % slip; 2-3 tightens it further. Not given:
            2, except in a 3D call that sets membrane_iterations or
            capsule_retraction, which leaves the rigid-body passes as they were.
        membrane_iterations : int
            3D deformable capsules: passes of the semi-implicit membrane force
            (0, the default: explicit). Use 4 when a stiff membrane (large
            shear modulus or Skalak C) makes a run diverge.
        membrane_relaxation : float
            Share of each pass's correction taken, in (0, 1].
        capsule_retraction : float or "auto"
            3D deformable capsules, experimental: distance (lattice units) of
            the fluid markers inside the membrane. 0, the default: on it.
            "auto": the value that gives a spherical capsule the drag of its
            own radius (about 0.7). It lowers the excess flow resistance of
            coarse red cells; it does not reduce the finite-radius error of
            the deformation in shear. Give the particle type a volume
            stiffness (``k_area``) with it: thin cells lose volume faster.
        """
        if self._dim == 3:
            if iterations is not None and int(iterations) < 1:
                raise ValueError("ibm iterations must be >= 1")
            if int(membrane_iterations) < 0:
                raise ValueError("ibm membrane_iterations must be >= 0")
            if not 0.0 < membrane_relaxation <= 1.0:
                raise ValueError("ibm membrane_relaxation must be in (0, 1]")
            if isinstance(capsule_retraction, str):
                if capsule_retraction != "auto":
                    raise ValueError('ibm capsule_retraction must be a number >= 0 or "auto"')
                retraction = -1.0
            else:
                retraction = float(capsule_retraction)
                if not 0.0 <= retraction < float("inf"):
                    raise ValueError('ibm capsule_retraction must be a number >= 0 or "auto"')
            if iterations is None and not membrane_iterations and not retraction:
                iterations = 2   # a bare ibm() keeps its earlier meaning
            self._ibm_config = {"membrane_iterations": int(membrane_iterations),
                                "membrane_relaxation": float(membrane_relaxation),
                                "capsule_retraction": retraction}
            if iterations is not None:
                self._ibm_config["iterations"] = int(iterations)
            return self
        if membrane_iterations:
            raise ValueError("ibm membrane_iterations is for 3D capsules only")
        if capsule_retraction:
            raise ValueError("ibm capsule_retraction is for 3D capsules only")
        iterations = 2 if iterations is None else iterations
        if iterations > 1:
            warnings.warn(
                "ibm(iterations>1): multi-direct forcing targets the previous-"
                "step node velocity and acts as a drag on deformable capsules "
                "in driven flows; use iterations=1 for deformable membranes.",
                stacklevel=2)
        self._ibm_config = {"iterations": iterations}
        return self

    # ══════════════════════════════════════════════════════════
    # 6. Interactions
    # ══════════════════════════════════════════════════════════

    def interaction(
        self,
        pair: str,
        style: str = "morse",
        **kwargs,
    ) -> "SoftFlowSimulation":
        """Define a pairwise interaction (like LAMMPS pair_style).

        Parameters
        ----------
        pair : str
            Interaction pair: ``"particle-particle"``,
            ``"particle-wall"``, ``"particle-obstacle"``.
        style : str
            ``"morse"`` — conservative power-law repulsion only (legacy).
            ``"dem"`` — DEM-style contact: the same repulsion *plus* optional
            normal viscoelastic damping (restitution < 1) and tangential
            Coulomb friction. Both styles share the repulsion parameters; the
            DEM terms are off unless ``damping_normal`` / ``friction_coeff`` > 0.
        **kwargs
            Repulsion: ``epsilon``, ``sigma``, ``r_cut``, ``power``.
            DEM contact: ``damping_normal`` (normal dashpot coefficient,
            gives restitution < 1) and ``friction_coeff`` (Coulomb mu;
            tangential force capped at mu*|F_normal|). Applied to inter-capsule,
            wall, and obstacle contacts.
            v1.2 static friction: ``friction_model`` (``"cundall_strack"``,
            default, tangential spring with contact history, or ``"kinetic"``,
            the v1.1 law), ``static_friction_coeff`` (mu_s, default = mu),
            ``tangential_stiffness`` (k_t, default 2/7 of the normal
            stiffness) and ``tangential_damping``.
            In 3D (stage 4) ``"dem"`` takes the same settings per unit
            membrane area (``tangential_stiffness`` default (2/7) power
            epsilon / sigma), for capsules against capsules, walls, obstacles
            and rigid spheres; ``friction_model="kinetic"`` there is smoothed
            at small slip by ``slip_regularization`` (default 1).
        """
        valid_pairs = ("particle-particle", "particle-wall", "particle-obstacle")
        if pair not in valid_pairs:
            raise ValueError(f"Interaction pair must be one of {valid_pairs}")
        self._interactions[pair] = {"style": style, **kwargs}
        return self

    # ══════════════════════════════════════════════════════════
    # 7. Advanced physics modules
    # ══════════════════════════════════════════════════════════

    @two_d_only("quasi2d")
    def quasi2d(
        self,
        gap: float,
        *,
        enabled: bool = True,
        friction_coeff: float = 12.0,
        gap_inertia: bool = True,
        gravity_normal: float = 0.0,
        footprint_update_interval: int = 1,
        footprint_subrows: int = 4,
        keep_2d_lubrication: bool = False,
        plate_film=None,
    ) -> "SoftFlowSimulation":
        """Switch on the quasi-2D (Hele-Shaw) mode (v2.0) with ONE call.

        The lattice then solves the gap-averaged flow between two plates a
        distance ``gap`` = H (lattice units) apart:

            rho (du/dt + 6/5 (u.grad)u) = -grad p + mu lap u - 12 mu/H^2 u + f

        Particles are 3D columns: give each particle type its 3D thickness
        and films (``particle_type(..., thickness=b, film=h)``). Inside a
        particle's footprint the plate friction is that of the two
        lubricating films, every particle force is a 3D force divided by
        the effective depth D (~ (H + b)/2), and the particle moves at
        (H/D) times the depth-averaged velocity, which reproduces
        lubrication theory exactly (docs/quasi2d.md). ``groups()`` reports
        the column (beta = b/H, films, D) and the predicted free-disc speed.

        ``gravity_normal``: gravity component normal to the plates (towards
        the bottom plate), the load of ``plate_friction``. The 2D-cylinder
        lubrication law is switched off unless ``keep_2d_lubrication``.
        Fluid forces stay per unit depth (multiply by H for 3D forces).
        """
        if plate_film is not None:
            raise TypeError("quasi2d(plate_film=...) was replaced in v2.0 by the 3D column model: "
                            "give particle_type(..., thickness=b, film=h) instead (docs/quasi2d.md)")
        if enabled and not gap > 0:
            raise ValueError("quasi2d: gap must be > 0")
        self._quasi2d = dict(enabled=enabled, gap=float(gap), friction_coeff=friction_coeff,
                             gap_inertia=gap_inertia, gravity_normal=float(gravity_normal),
                             footprint_update_interval=int(footprint_update_interval),
                             footprint_subrows=int(footprint_subrows),
                             keep_2d_lubrication=keep_2d_lubrication)
        return self

    def tilted_gravity(self, g: float, tilt_deg: float, direction: str = "-y",
                       target: str = "capsules") -> "SoftFlowSimulation":  # apply_to of gravity()
        """Gravity of a quasi-2D cell tilted by ``tilt_deg`` from horizontal.

        In-plane component |g| sin(tilt) along ``direction`` (``"-y"``,
        ``"+y"``, ``"-x"``, ``"+x"``), acting on (rho_p - rho_f) A b (3D
        volume); the normal component g cos(tilt) loads the particle-plate
        Coulomb friction (``particle_type(plate_friction=...)``).
        Call after ``quasi2d()``.

        3D: the same tilted cell with its plates normal to z: gravity is
        |g| sin(tilt) along ``direction`` in the xy plane and -|g| cos(tilt)
        along z, so particles rest on the z- plate (walls in z, with contact
        and friction from ``interaction()``) and slide down the slope.
        """
        import math
        if direction not in ("-y", "+y", "-x", "+x"):
            raise ValueError("direction must be '-y', '+y', '-x' or '+x'")
        gp = g * math.sin(math.radians(tilt_deg))
        vec = {"-y": (0.0, -gp), "+y": (0.0, gp), "-x": (-gp, 0.0), "+x": (gp, 0.0)}[direction]
        if self._dim == 3:
            return self.gravity(gx=vec[0], gy=vec[1], gz=-g * math.cos(math.radians(tilt_deg)), apply_to=target)
        if self._quasi2d:
            self._quasi2d["gravity_normal"] = g * math.cos(math.radians(tilt_deg))
        return self.gravity(gx=vec[0], gy=vec[1], apply_to=target)

    def seed(self, value: int) -> "SoftFlowSimulation":
        """Set the master random seed (v1.2).

        Every random stream (adhesion, insertion, ...) derives from this one
        seed, and its state is saved in checkpoints, so a run with the same
        seed and the same build reproduces exactly (also for a different
        number of OpenMP threads). Without a seed SoftFlow draws one from the
        operating system and records it in ``config/run_manifest.json``.
        """
        if int(value) <= 0:
            raise ValueError("seed must be a positive integer")
        self._seed = int(value)
        return self

    def clog_monitor(
        self,
        throat_x: float,
        throat_y: tuple,
        surfaces: tuple = (-1, -2),
        *,
        baseline_flux: float = 0.0,
        clog_flux_fraction: float = 0.05,
        criterion: str = "auto",
        clog_min_steps: int = 2000,
        require_arch: bool = True,
        contact_tol: float = -1.0,
        declog: str = "body_force",
        declog_strength: float = -1.0,
        declog_steps: int = 2000,
        declog_delay_steps: int = 0,
        max_events: int = 0,
        interval: int = 1,
        flux_output_interval: int = 100,
        upstream_window: float = -1.0,
        output_prefix: str = "clog",
        throat_z: Optional[tuple] = None,
    ) -> "SoftFlowSimulation":
        """Watch a throat for clogs and passages (v1.2, C++ ``ClogMonitor``).

        Parameters
        ----------
        throat_x : float
            x position of the throat plane.
        throat_y : (float, float)
            Open aperture of the throat, ``(y0, y1)``.
        surfaces : (int, int)
            The two surfaces an arch must touch: obstacle index ``k >= 0``,
            ``-1`` bottom wall, ``-2`` top wall. Obstacle indices follow the
            order of ``obstacle()`` calls.
        baseline_flux : float
            Q0. ``0`` (default) runs a particle-free fluid solve with the same
            geometry and driving at ``initialize()``.
        clog_flux_fraction, clog_min_steps : float, int
            A clog is ``Q/Q0 < clog_flux_fraction`` (plus an arch, if
            ``require_arch``) for at least ``clog_min_steps`` steps.
        criterion : str
            ``"flux"`` (Q/Q0 below ``clog_flux_fraction``), ``"passages"``
            (an arch and no passage for ``clog_min_steps``; use it for
            gravity-driven hoppers, where the fluid carries no net flux), or
            ``"auto"`` (default: flux when the baseline Q0 is non-zero).
        declog : str
            ``"none"`` (wait for spontaneous unclogging), ``"body_force"``,
            ``"gravity"`` or ``"both"``: which driving force is multiplied by
            ``declog_strength`` for ``declog_steps`` steps after each clog.
            The same pulse is used at every parameter point.

        Output: ``<output>/<prefix>_events.csv``, ``_passages.csv``,
        ``_flux.csv``. Analyse with :mod:`pysoftflow.analysis.clogging`.

        3D: the same monitor. The aperture is ``throat_y`` by ``throat_z``
        (default: the whole fluid depth in z) in the plane x = throat_x, Q is
        the sum of u_x over it, surfaces are ``-1``/``-2`` the y walls,
        ``-3``/``-4`` the z walls, ``k >= 0`` obstacle k (its distance from the
        obstacle's own mask); rigid spheres take part in arches and passages,
        and ``phi_local`` is a volume fraction. Passages are counted every
        ``interval`` steps (exact while a particle moves less than half the
        box between two counts). See pysoftflow/_monitor3d.py.
        """
        modes = {"none": 0, "body_force": 1, "gravity": 2, "both": 3}
        if declog not in modes:
            raise ValueError(f"declog must be one of {list(modes)}")
        self._clog_config = dict(
            throat_x=float(throat_x), throat_y0=float(throat_y[0]), throat_y1=float(throat_y[1]),
            surface_a=int(surfaces[0]), surface_b=int(surfaces[1]),
            baseline_flux=baseline_flux, clog_flux_fraction=clog_flux_fraction,
            criterion={"auto": 0, "flux": 1, "passages": 2}[criterion],
            clog_min_steps=clog_min_steps, require_arch=require_arch, contact_tol=contact_tol,
            declog_mode=modes[declog], declog_strength=declog_strength, declog_steps=declog_steps,
            declog_delay_steps=declog_delay_steps, max_events=max_events, interval=interval,
            flux_output_interval=flux_output_interval, upstream_window=upstream_window,
            output_prefix=output_prefix,
        )
        if throat_z is not None:
            if self._dim != 3:
                raise ValueError("clog_monitor(throat_z=...) needs a 3D domain")
            self._clog_config.update(throat_z0=float(throat_z[0]), throat_z1=float(throat_z[1]))
        return self

    def clog_events(self) -> list:
        """Clog events recorded so far (list of dicts)."""
        self._ensure_initialized()
        if self._dim == 3:
            mon = getattr(self, "_clog3d", None)
            return [] if mon is None else [dict(e) for e in mon.events]
        mon = self._core.clogMonitor()
        if mon is None:
            return []
        out = []
        for e in mon.events():
            out.append(dict(id=e.id, start_step=e.start_step, detect_step=e.detect_step,
                            end_step=e.end_step, avalanche_size=e.avalanche_size,
                            arch_size=e.arch_size, arch_capsules=list(e.arch_capsules),
                            arch_bonds=e.arch_bonds, phi_local=e.phi_local,
                            q_ratio=e.q_ratio, declogged=e.declogged))
        return out

    def groups(self) -> dict:
        """Dimensionless groups of the running set-up (v1.2, from C++):
        Re and Ma at channel and throat, compressibility 3|F|Lx/rho0, Ca,
        Damkoehler Da = k_on d / U, Bell ratio mu U / F_crit, w/d."""
        self._ensure_initialized()
        if self._dim == 3:
            from . import _monitor3d
            return _monitor3d.groups(self)
        return dict(self._core.dimensionlessGroups())

    def lubrication(
        self,
        enabled: bool = True,
        h_threshold: Optional[float] = None,
        h_min: float = 0.1,
        obstacle_lubrication: bool = True,
        xi_max: Optional[float] = None,
    ) -> "SoftFlowSimulation":
        """Enable lubrication corrections for close capsule interactions.

        Adds the unresolved part of the 2D squeeze-film force between close
        capsules (and capsule-wall),
        ``F = 3*sqrt(2)*pi*mu*V_n*[(a/h)^1.5 - (a/h_threshold)^1.5]``,
        once per pair at the closest membrane nodes. The friction coefficient
        is capped (``LubricationParams.xi_max``) for explicit stability.

        Parameters
        ----------
        enabled : bool
            Enable lubrication corrections.
        h_threshold : float
            Gap distance below which lubrication force is applied (lattice
            units). Default 1.5 in 2D and 1.0 in 3D.
        h_min : float
            Minimum gap distance for regularization (prevents singularity).
        obstacle_lubrication : bool
            v1.2: also correct capsule-obstacle gaps (via the obstacle signed
            distance), e.g. in a constriction.
        xi_max : float, optional
            Cap on the capsule friction coefficient F / V for explicit
            stability (3D only; default 20). 2D keeps its own cap.

        In 3D (stage 4) the correction is the squeeze-film law of Nguyen &
        Ladd (2002) for spheres and capsules, joined smoothly to the resolved
        force at ``h_threshold``:
        ``xi = 6 pi mu a_eff^2 (h_c - h)^2 / (h h_c^2)``, ``F = -xi V_n``,
        with ``a_eff = a1 a2 / (a1 + a2)`` (``a`` against a wall; a capsule's
        ``a`` is the radius of the sphere of its area). With the default
        ``h_threshold=1`` a sphere approaching a wall keeps within 5% of
        Brenner's exact drag (1961) at gaps from 0.03 to 0.75 radii. Spheres
        get it implicitly (stable at any gap); capsules explicitly, capped at
        ``xi_max``, against capsules, walls, solid obstacles and rigid
        spheres. See docs/3d/stage4.md.
        """
        self._lubrication_config = {
            "enabled": enabled,
            "h_threshold": h_threshold,
            "h_min": h_min,
            "obstacle_lubrication": obstacle_lubrication,
            "xi_max": xi_max,
        }
        return self

    def stability(
        self,
        max_mach: float = 0.05,
        max_compressibility: float = 0.01,
        abort_on_nan: bool = True,
        ibm_wall_renormalization: bool = True,
    ) -> "SoftFlowSimulation":
        """Stability limits and safety switches (v1.2).

        ``checkStability`` warns when the Mach number exceeds ``max_mach`` or
        the density variation across a clogged box, 3|F|Lx/rho0, exceeds
        ``max_compressibility``. ``abort_on_nan`` writes a final checkpoint
        and ``failure_dump_*.txt`` and raises on the first non-finite value
        (recommended for unattended sweeps). ``ibm_wall_renormalization``
        renormalises the IBM spreading weights over fluid nodes next to
        solids, so no force is lost into walls or obstacles.
        """
        self._stability_config = dict(max_mach=float(max_mach),
                                      max_compressibility=float(max_compressibility),
                                      abort_on_nan=bool(abort_on_nan),
                                      ibm_wall_renormalization=bool(ibm_wall_renormalization))
        return self

    def adhesion(
        self,
        enabled: bool = True,
        k_on: float = 0.001,
        k_off: float = 0.01,
        k_bond: float = 0.05,
        d_bond: float = 2.0,
        F_crit: float = 0.01,
        max_bonds_per_node: int = 3,
        wall_adhesion: bool = False,
        wall_k_on: float = 0.001,
        wall_k_off: float = 0.01,
        wall_k_bond: float = 0.05,
        bond_model: str = "bell",
        k_off_catch: float = 0.05,
        F_catch: float = 0.02,
        k_off_slip: float = 0.001,
        F_slip: float = 0.01,
        wall_receptor_spacing: float = 2.0,
        adhesion_matrix=None,
        pairs: Optional[list] = None,
        wall_types: Optional[list] = None,
        receptor_spacing: float = 1.0,
        max_bonds_per_receptor: int = 1,
        max_bonds_per_ligand: int = 1,
        tension_only: bool = True,
        obstacle_adhesion: bool = False,
        obstacle_ligand_spacing: float = 2.0,
        obstacle_k_on: float = -1.0,
        obstacle_k_off: float = -1.0,
        obstacle_k_bond: float = -1.0,
        adhesive_obstacles: Optional[list] = None,
        wall_k_off_catch: float = -1.0,
        wall_k_off_slip: float = -1.0,
    ) -> "SoftFlowSimulation":
        """Enable cell adhesion model.

        In 3D (stage 4): receptors on each capsule (``receptor_spacing``),
        ligands on the wall faces of the box (``wall_adhesion``,
        ``wall_receptor_spacing``) and on obstacle surfaces
        (``obstacle_adhesion``, ``obstacle_ligand_spacing``), with the same
        type rules, rates and limits as 2D (docs/3d/stage4.md).

        **v1.2: surface densities.** Receptors sit every ``receptor_spacing``
        (arc length) on the rest membrane, ligands every
        ``wall_receptor_spacing`` on walls and ``obstacle_ligand_spacing``
        on obstacles; each receptor / ligand holds at most
        ``max_bonds_per_receptor`` / ``max_bonds_per_ligand`` bonds. Bond
        density no longer depends on the number of membrane nodes.
        ``max_bonds_per_node`` is ignored (kept for old scripts). Bonds are
        tension-only unless ``tension_only=False``. ``obstacle_adhesion``
        adds ligands on obstacles (all, or the indices in
        ``adhesive_obstacles``); ``obstacle_k_*`` < 0 use the wall values.

        ``pairs`` restricts cell-cell bonds to the listed type-name pairs,
        e.g. ``pairs=[("ctc", "ctc"), ("ctc", "platelet")]`` (default: every
        type bonds with every type). ``wall_types`` lists the type names
        that may bind to wall receptors (default: all types). Wall bonds are
        anchored to fixed receptor sites spaced ``wall_receptor_spacing``
        apart, so they resist tangential as well as normal motion.

        Supports two bond dissociation models:

        **Bell model** (default): ``k_off(F) = k_off * exp(F/F_crit)``
            Pure slip bonds — force always weakens the bond.

        **Catch-slip model** (Thomas et al. 2008):
            ``k_off(F) = k_catch * exp(-F/F_catch) + k_slip * exp(F/F_slip)``
            At low force, catch pathway dominates → bond is STRENGTHENED.
            At high force, slip pathway dominates → bond breaks.
            Creates biphasic lifetime with optimal force for strongest bonds.
            Biological examples: P-selectin/PSGL-1, FimH/mannose.

        Parameters
        ----------
        enabled : bool
            Enable adhesion model.
        k_on : float
            Bond formation rate constant.
        k_off : float
            Bond dissociation rate constant (Bell model only).
        k_bond : float
            Bond spring stiffness.
        d_bond : float
            Maximum distance for bond formation.
        F_crit : float
            Critical force for Bell model slip dissociation.
        max_bonds_per_node : int
            Maximum bonds per membrane node.
        wall_adhesion : bool
            Enable capsule-wall adhesion.
        wall_k_on, wall_k_off, wall_k_bond : float
            Wall adhesion parameters.
        bond_model : str
            ``"bell"`` (default) or ``"catch_slip"``.
        k_off_catch : float
            Catch pathway dissociation rate (catch-slip model).
        F_catch : float
            Catch force scale — bond strengthens under this force.
        k_off_slip : float
            Slip pathway dissociation rate (catch-slip model).
        F_slip : float
            Slip force scale — bond weakens above this force.
        """
        self._adhesion_config = {
            "enabled": enabled,
            "k_on": k_on,
            "k_off": k_off,
            "k_bond": k_bond,
            "d_bond": d_bond,
            "F_crit": F_crit,
            "max_bonds_per_node": max_bonds_per_node,
            "wall_adhesion": wall_adhesion,
            "wall_k_on": wall_k_on,
            "wall_k_off": wall_k_off,
            "wall_k_bond": wall_k_bond,
            "bond_model": bond_model,
            "k_off_catch": k_off_catch,
            "F_catch": F_catch,
            "k_off_slip": k_off_slip,
            "F_slip": F_slip,
            "wall_receptor_spacing": wall_receptor_spacing,
            # Phase-1 contract: empty adhesion_matrix means no bonds. Many
            # users will never need cross-type pair gating, so when
            # adhesion is enabled and no matrix is supplied, default to
            # an all-pairs True matrix sized to the registered particle
            # types. Pass an explicit matrix to restrict.
            "adhesion_matrix": adhesion_matrix,
            "pairs": pairs,
            "wall_types": wall_types,
            "receptor_spacing": receptor_spacing,
            "max_bonds_per_receptor": max_bonds_per_receptor,
            "max_bonds_per_ligand": max_bonds_per_ligand,
            "tension_only": tension_only,
            "obstacle_adhesion": obstacle_adhesion,
            "obstacle_ligand_spacing": obstacle_ligand_spacing,
            "obstacle_k_on": obstacle_k_on,
            "obstacle_k_off": obstacle_k_off,
            "obstacle_k_bond": obstacle_k_bond,
            "adhesive_obstacles": adhesive_obstacles,
            "wall_k_off_catch": wall_k_off_catch,
            "wall_k_off_slip": wall_k_off_slip,
        }
        return self

    def scalar_transport(
        self,
        enabled: bool = True,
        diffusivity: float = 0.01,
        n_species: int = 1,
        initial_concentration: float = 0.0,
        inlet_concentration: float = None,
        periodic_y: bool = False,
    ) -> "SoftFlowSimulation":
        """Enable advection-diffusion solver for scalar transport.

        Models transport of dissolved species (drugs, glucose, biomarkers)
        advected by the fluid velocity field.

        Parameters
        ----------
        enabled : bool
            Enable scalar transport.
        diffusivity : float
            Diffusion coefficient (lattice units).
        n_species : int
            Number of scalar species to transport (default 1).
        initial_concentration : float
            Initial uniform concentration everywhere in the domain (default 0).
        inlet_concentration : float, optional
            Concentration imposed at the left inlet each step (inlet_outlet BC).
            Defaults to same as initial_concentration if not set.
        periodic_y : bool
            Use periodic scalar BC in y (default: no-flux walls).

        3D: a D3Q7 lattice on the fluid's grid, with the fluid's boundaries
        (periodic faces wrap, walls and obstacles are no-flux, the x inlet
        holds ``inlet_concentration`` and the outlet lets the scalar leave);
        ``periodic_y`` must then match the fluid's y boundary. Species can
        take their own ``diffusivity``, ``initial_concentration`` and
        ``inlet_concentration`` as lists.
        """
        self._scalar_config = {
            "enabled": enabled,
            "diffusivity": diffusivity,
            "n_species": n_species,
            "initial_concentration": initial_concentration,
            "inlet_concentration": inlet_concentration,
            "periodic_y": periodic_y,
        }
        return self

    def scalar_source(
        self,
        type_name: str,
        release_rate: float = 0.0,
        absorption_rate: float = 0.0,
        # ── Physics-based leaching (Fick, Gap A + C) ──────────────────────────
        k_leach: float = 0.0,
        C_eq: float = 0.0,
        M_p_initial: float = 0.0,
        # ── Langmuir adsorption/desorption (Gap B) ────────────────────────────
        k_adsorb: float = 0.0,
        k_desorb: float = 0.0,
        Gamma_max: float = 1.0,
    ) -> "SoftFlowSimulation":
        """Set scalar source/sink parameters for a capsule type.

        Parameters
        ----------
        type_name : str
            Particle type name (must be defined with ``particle_type()``).
        release_rate : float
            Constant scalar release rate per node per step (backward-compatible).
        absorption_rate : float
            Constant scalar absorption rate per node per step (backward-compatible).
        k_leach : float
            Mass transfer coefficient h (first-order, film-type leaching):
            J = k_leach * (C_in - C_surface) per unit membrane length.
            Activates physics-based mode.
        C_eq : float
            Interior concentration C_in of a freshly loaded particle. With a
            finite reservoir the carrier is well mixed, C_in = C_eq * M_p/M_p0,
            so release is first order: M_p ~ exp(-k_leach P C_eq t / M_p0).
        M_p_initial : float
            Initial chemical mass M_p0 in each particle of this type
            (0 = infinite reservoir, C_in = C_eq constant).
        k_adsorb : float
            Langmuir adsorption rate k_a:  dΓ/dt += k_a * C_surface * (1 - Γ/Γ_max).
        k_desorb : float
            Langmuir desorption rate k_d:  dΓ/dt -= k_d * Γ.
        Gamma_max : float
            Maximum surface coverage Γ_max (default 1.0). The adsorbed amount
            Γ·ds is stored per node, so membrane stretching dilutes Γ while
            conserving mass. Exchange takes place with fluid nodes only.

        Notes
        -----
        Physics-based mode (k_leach / k_adsorb) is activated when those params > 0.
        Constant-rate (release_rate / absorption_rate) is the backward-compatible fallback.
        Both can coexist: constant-rate is used for types without physics params.

        3D: works on capsules and rigid spheres alike. Rates are per unit
        surface area (in 2D, per membrane node), so they do not change with
        mesh refinement; ``M_p_initial`` is per particle. A rigid sphere's
        surface is sampled with about one point per unit area.
        ``get_scalar_exchange()`` reports each particle's totals.
        """
        src = {
            "type_name":       type_name,
            "release_rate":    release_rate,
            "absorption_rate": absorption_rate,
            "k_leach":         k_leach,
            "C_eq":            C_eq,
            "M_p_initial":     M_p_initial,
            "k_adsorb":        k_adsorb,
            "k_desorb":        k_desorb,
            "Gamma_max":       Gamma_max,
        }
        # Update existing entry for same type (e.g. called again between phase runs)
        for i, existing in enumerate(self._scalar_sources):
            if existing["type_name"] == type_name:
                self._scalar_sources[i] = src
                break
        else:
            self._scalar_sources.append(src)

        if self._initialized and self._dim == 3:   # takes effect from the next step
            view = self._fluid3d
            if view.scalar is not None:
                _dim3.build_sources(self, view)
            return self
        # If the C++ core is already running (called between two sim.run() calls),
        # push the params directly so they take effect immediately.
        if self._initialized and self._core is not None:
            tid = self._particle_type_ids.get(type_name)
            if tid is not None:
                if release_rate > 0:
                    self._core.setScalarReleaseRate(tid, release_rate)
                if absorption_rate > 0:
                    self._core.setScalarAbsorptionRate(tid, absorption_rate)
                if k_leach > 0:
                    self._core.setLeachingParams(tid, k_leach, C_eq)
                if M_p_initial > 0:
                    self._core.setParticleMass(tid, M_p_initial)
                if k_adsorb > 0 or k_desorb > 0:
                    self._core.setAdsorptionParams(tid, k_adsorb, k_desorb, Gamma_max)
        return self

    def viscosity_contrast(
        self,
        enabled: bool = True,
        update_interval: int = 10,
    ) -> "SoftFlowSimulation":
        """Enable spatially varying viscosity (interior vs exterior fluid).

        Uses ray-casting to classify lattice nodes inside/outside capsules,
        then sets local tau accordingly: tau_in = 3 * lambda * nu_out + 0.5.
        Each capsule type's ``viscosity_ratio`` controls its internal viscosity.

        Parameters
        ----------
        enabled : bool
            Enable viscosity contrast.
        update_interval : int
            Re-compute viscosity field every N steps (default 10).

        Notes
        -----
        All three collision operators (BGK, MRT, regularised) read the local
        relaxation time, so the interior fluid of each capsule has the
        viscosity ``viscosity_ratio * mu_out``. With a non-Newtonian
        suspending fluid (power law or Carreau), the interior viscosity is
        the local rheological viscosity times ``viscosity_ratio`` (since
        v2.0.3). The indicator is sharp (node inside or outside the
        membrane) and is refreshed every ``update_interval`` steps; use
        ``update_interval=1`` for quantitative work, and MRT or regularised
        collision when the interior tau exceeds about 1.5.
        """
        self._viscosity_contrast_config = {
            "enabled": enabled,
            "update_interval": update_interval,
        }
        return self

    def metrics(self, interval: int = 5000) -> "SoftFlowSimulation":
        """Enable segregation metrics computation.

        Computes margination parameter, mixing entropy, cell-free layer
        thickness, radial distribution function, and deformation statistics
        at regular intervals.

        Parameters
        ----------
        interval : int
            Compute metrics every N steps.
        """
        self._metrics_config = {"interval": interval}
        return self

    def checkpoint(self, interval: int = 10000) -> "SoftFlowSimulation":
        """Enable periodic checkpoint saving for restart capability.

        Parameters
        ----------
        interval : int
            Save checkpoint every N steps.
        """
        self._checkpoint_config = {"interval": interval}
        return self

    def enable_free_surface(
        self,
        rho_atm: float = 1.0,
        threshold: float = 0.002,
    ) -> "SoftFlowSimulation":
        """Enable free-surface (wet-dry) LBM for dam-break / gravity-driven flows.

        Mass-conserving volume-of-fluid free surface (Koerner et al.,
        J. Stat. Phys. 2005, doi:10.1007/s10955-005-8879-8; Thuerey 2007): gas
        nodes, interface nodes that hold a fill fraction, and liquid. An
        interface node exchanges mass with its neighbours through the
        populations that cross each link, its populations coming from the gas
        are rebuilt with the gas at rest at ``rho_atm``, and it turns liquid
        when full (gas neighbours then join the interface) or gas when empty.
        The liquid's mass (``liquid_mass()``) is conserved to round-off.

        Call set_empty_region() after this to mark the "air" side of the dam,
        or fluid_fill("region", name) to fill only a region.

        Parameters
        ----------
        rho_atm : float
            Density of the gas, at rest. Default 1.0.
        threshold : float
            kappa: how far past full (m > (1 + kappa) rho) or empty
            (m < -kappa rho) an interface node goes before it converts.

        Note on gravity units
        ---------------------
        In LBM, gravity is in LATTICE UNITS, not 9.81 m/s².
        Conversion:  g_lat = g_SI × dt² / dx
        For dx=1 mm and water (nu=1e-6 m²/s), tau=1.0:
            dt = sqrt(g_lat × dx / g_SI)
            For g_lat = 1e-4:  dt ≈ 3.2 µs/ts,  Ma ≈ 0.17  ✓
        So use sim.gravity(gy=-1e-4) for a realistic dam-break demo.

        3D: the same method on D3Q19 or D3Q27, with gravity
        (``apply_to="fluid"``) along any axis. ``fill_fraction()`` gives the
        fill per node. 2D checkpoints do not keep the free surface.
        """
        self._free_surface_config = {
            "enabled": True,
            "rho_atm": rho_atm,
            "threshold": threshold,
            "empty_regions": [],
        }
        return self

    def set_empty_region(
        self,
        x: tuple,
        y: tuple,
        z: Optional[tuple] = None,
    ) -> "SoftFlowSimulation":
        """Mark a rectangular region as 'empty' (air side of the dam).

        Must call enable_free_surface() first.

        Parameters
        ----------
        x : (x0, x1)  inclusive x range in lattice units
        y : (y0, y1)  inclusive y range in lattice units
        """
        if not hasattr(self, "_free_surface_config"):
            self.enable_free_surface()
        if z is not None and self._dim != 3:
            raise ValueError("set_empty_region(z=...) needs a 3D domain")
        reg = {"x0": int(x[0]), "x1": int(x[1]), "y0": int(y[0]), "y1": int(y[1])}
        if z is not None:
            reg.update(z0=int(z[0]), z1=int(z[1]))
        self._free_surface_config["empty_regions"].append(reg)
        return self

    def initial_density(self, density) -> "SoftFlowSimulation":
        """3D: the fluid's starting density, an array of shape (nz, ny, nx) on
        the user's grid or a function ``density(x, y, z)`` of node coordinates
        (NumPy arrays). For two phases, e.g. a droplet::

            sim.initial_density(lambda x, y, z: 0.07 + 1.12 * (1 - np.tanh(
                (np.sqrt((x - 24)**2 + (y - 24)**2 + (z - 24)**2) - 10) / 2)))
        """
        if self._dim != 3:
            raise ValueError("initial_density() is for 3D domains")
        self._initial_density3 = density
        return self

    def fluid_pressure(self) -> np.ndarray:
        """3D: pressure rho/3, plus the Shan-Chen part G psi^2 / 6 with two
        phases, shape (nz, ny, nx); zero in walls, solids and empty cells."""
        self._ensure_ready()
        if self._dim != 3:
            return np.array(self._core.field().density()) / 3.0
        return self._fluid3d._full(self._fluid3d.fl.pressure())

    def moving_wall(
        self,
        top_velocity: float = 0.0,
        bottom_velocity: float = 0.0,
    ) -> "SoftFlowSimulation":
        """Set moving wall boundary conditions (Couette flow).

        Modified bounce-back with wall velocity term:
        f_opp = f_q + 2*w_q*rho*(e_q . u_wall) / cs^2

        Parameters
        ----------
        top_velocity : float
            Top wall velocity in x-direction.
        bottom_velocity : float
            Bottom wall velocity in x-direction.
        """
        self._moving_wall_config = {
            "top_velocity": top_velocity,
            "bottom_velocity": bottom_velocity,
        }
        self._wall_velocities = {"y+": (float(top_velocity), 0.0, 0.0),
                                 "y-": (float(bottom_velocity), 0.0, 0.0)}
        return self

    def wall_velocity(self, face: str, velocity) -> "SoftFlowSimulation":
        """Velocity of one wall, the same command in 2D and 3D.

        ``face`` is ``"y-"`` or ``"y+"`` (bottom, top) in 2D, where the wall
        moves along x, so ``velocity=(u, 0)``; in 3D any of ``"x-"``, ``"x+"``,
        ``"y-"``, ``"y+"``, ``"z-"``, ``"z+"`` with ``velocity=(ux, uy, uz)``
        tangential to it. ``moving_wall(top, bottom)`` is the 2D shortcut.
        """
        v = _dim3.as_vec3(velocity, "wall_velocity")
        if self._dim == 3:
            if face not in _dim3.FACES:
                raise ValueError(f"face must be one of {_dim3.FACES}")
            self._wall_velocities[face] = v
            return self
        if face not in ("y-", "y+"):
            raise ValueError("2D walls that move are 'y-' (bottom) and 'y+' (top)")
        if v[1] != 0.0 or v[2] != 0.0:
            raise ValueError("a 2D wall moves along x only: velocity=(u, 0)")
        mw = dict(self._moving_wall_config) or {"top_velocity": 0.0, "bottom_velocity": 0.0}
        mw["top_velocity" if face == "y+" else "bottom_velocity"] = v[0]
        return self.moving_wall(mw["top_velocity"], mw["bottom_velocity"])

    # ══════════════════════════════════════════════════════════
    # 8. Regions & particle generation
    # ══════════════════════════════════════════════════════════

    def region(
        self,
        name: str,
        x: Tuple[float, float] = None,
        y: Tuple[float, float] = None,
        z: Tuple[float, float] = None,
    ) -> "SoftFlowSimulation":
        """Define a named rectangular region.

        Parameters
        ----------
        name : str
            Region name for later reference.
        x : (x0, x1)
            X-range of the region.
        y : (y0, y1)
            Y-range of the region.
        z : (z0, z1)
            3D: z-range of the region (default: the whole domain).
        """
        self._require_domain("region")
        if self._dim == 3:
            d = self._domain
            rng = []
            for ax, v, nmax in (("x", x, d["nx"]), ("y", y, d["ny"]), ("z", z, d["nz"])):
                a0, a1 = (0.0, float(nmax)) if v is None else (float(v[0]), float(v[1]))
                if not a1 > a0:
                    raise ValueError(f"region {ax}-range must have {ax}1 > {ax}0")
                rng.append((a0, a1))
            self._regions[name] = tuple(r[0] for r in rng) + tuple(r[1] for r in rng)
            return self
        if z is not None:
            raise ValueError("region(z=...) needs a 3D domain")
        nx = self._domain["nx"]
        ny = self._domain["ny"]
        x0, x1 = x if x is not None else (0, nx)
        y0, y1 = y if y is not None else (0, ny)
        self._regions[name] = (x0, y0, x1, y1)
        return self

    def generate(
        self,
        type_name: str,
        count: Optional[int],
        region: str,
        radius: Union[float, Tuple[float, float]] = 5.0,
        num_nodes: Optional[int] = None,
        method: str = "random",
        spacing: Optional[float] = None,
        velocity: Tuple[float, float] = (0.0, 0.0),
        seed: int = 12345,
        min_gap: float = 1.0,
        packing: str = "hex",
        jitter: float = 0.0,
        volume_fraction: Optional[float] = None,
    ) -> "SoftFlowSimulation":
        """Generate particles in a named region.

        Parameters
        ----------
        type_name : str
            Particle type name (must be defined with ``particle_type()``).
        count : int
            Number of particles to generate.
        region : str
            Named region (defined with ``region()``).
        radius : float or (min, max)
            Particle radius. Float for fixed, tuple for polydisperse.
        num_nodes : int, optional
            Number of membrane nodes per capsule.  If ``None`` (default),
            automatically computed so that node spacing ds ~ 0.75 dx.
        method : str
            ``"fill"`` (a.k.a. ``"dense"``) — **recommended for dense
            suspensions.** Deterministic close-packing onto a grid whose
            spacing guarantees the minimum gap by construction, so it packs to
            the region's geometric capacity with no stochastic rejection. Use
            ``packing`` to pick ``"hex"`` (default) or ``"square"``.
            ``"random"`` — random placement with overlap rejection. Fine for
            dilute fills; severely under-fills dense regions.
            ``"hexagonal"`` — hex grid with jitter + overlap rejection (the
            jitter can reject many near-threshold sites; prefer ``"fill"``).
            ``"lattice"`` — simple regular grid placement.
        spacing : float, optional
            Grid spacing (centre-to-centre) for ``"fill"``, ``"lattice"`` or
            ``"hexagonal"``. Defaults to ``2 * r_max + min_gap``.
        packing : str
            For ``method="fill"``: ``"hex"`` (default, denser) or ``"square"``.
        jitter : float
            For ``method="fill"``: per-capsule random displacement (LU). The
            grid spacing is enlarged by ``2*jitter`` so packing stays dense and
            non-overlapping, while different ``seed`` values give DISTINCT
            configurations (the base fill grid is otherwise deterministic).
        velocity : (vx, vy)
            Initial velocity of generated particles.
        seed : int
            Random seed for reproducible placement (default 12345).
        min_gap : float
            Minimum gap between capsule surfaces in lattice units
            (default 1.0).  Smaller values → denser packing.
        volume_fraction : float, optional
            3D: the share of the region's volume the particles fill (a
            haematocrit for red cells); sets ``count`` (pass ``count=None``).

        In 3D (stage 4) the region is a box (``region(name, x, y, z)``) and
        ``velocity`` has three components. Particles are kept apart by
        ``min_gap`` between the spheres that enclose them (also across
        periodic faces and from particles placed before), clear of the walls
        and solid nodes; red cells and ellipsoids get random orientations.
        ``"random"`` is random sequential addition (up to about 0.3 volume
        fraction of enclosing spheres); ``"fill"`` takes the sites of an FCC
        lattice (``packing="hex"``, up to 0.74) or a cubic one
        (``"square"``) with spacing ``2 r_max + min_gap``. A warning tells
        when fewer fit than asked.
        """
        if self._dim == 3:
            if type_name not in self._particle_types:
                raise ValueError(f"Unknown particle type {type_name!r}. Define it first with particle_type()")
            if region not in self._regions or len(self._regions[region]) != 6:
                raise ValueError(f"Unknown 3D region {region!r}. Define it first with region(name, x, y, z)")
            if (count is None) == (volume_fraction is None):
                raise ValueError("generate() in 3D takes count or volume_fraction (with count=None)")
            if volume_fraction is not None and not 0.0 < volume_fraction < 0.74:
                raise ValueError("volume_fraction must be between 0 and 0.74")
            if count is not None and int(count) < 0:
                raise ValueError("count must be >= 0")
            if method not in ("random", "fill", "dense", "lattice", "hexagonal"):
                raise ValueError(f"Unknown generation method: {method!r}")
            rr = (float(radius), float(radius)) if isinstance(radius, (int, float)) else tuple(map(float, radius))
            if not 0 < rr[0] <= rr[1]:
                raise ValueError("radius must be > 0 (or (rmin, rmax) with 0 < rmin <= rmax)")
            t = self._particle_types[type_name]
            v = _dim3.as_vec3(velocity, "generate velocity")
            if not t["rigid"] and any(c != 0.0 for c in v):
                raise ValueError("a 3D capsule starts at the fluid velocity: no velocity=")
            r6 = self._regions[region]
            self._particle_specs.append({
                "mode": "generate3d", "type_name": type_name, "region": region,
                "box": (r6[:3], r6[3:]), "count": None if count is None else int(count),
                "volume_fraction": volume_fraction, "rmin": rr[0], "rmax": rr[1], "num_nodes": num_nodes,
                "method": method, "spacing": spacing, "velocity": v, "seed": int(seed),
                "min_gap": float(min_gap), "packing": packing, "jitter": float(jitter)})
            return self
        if volume_fraction is not None:
            raise ValueError("generate(volume_fraction=...) is 3D only so far; in 2D give count")
        if count is None:
            raise ValueError("generate() needs count")
        if type_name not in self._particle_types:
            raise ValueError(
                f"Unknown particle type {type_name!r}. "
                f"Define it first with particle_type()")
        if region not in self._regions:
            raise ValueError(
                f"Unknown region {region!r}. "
                f"Define it first with region()")

        if isinstance(radius, (int, float)):
            rmin = rmax = float(radius)
        else:
            rmin, rmax = float(radius[0]), float(radius[1])

        self._particle_specs.append({
            "mode": "generate",
            "type_name": type_name,
            "count": count,
            "region": region,
            "rmin": rmin,
            "rmax": rmax,
            "num_nodes": num_nodes if num_nodes is not None else 0,  # 0 = auto
            "method": method,
            "spacing": spacing,
            "velocity": velocity,
            "seed": seed,
            "min_gap": min_gap,
            "packing": packing,
            "jitter": jitter,
        })
        return self

    def particle(
        self,
        type_name: str,
        center: Tuple[float, float],
        radius: float = 5.0,
        num_nodes: Optional[int] = None,
        velocity: Tuple[float, float] = (0.0, 0.0),
        *,
        fixed: bool = False,
        orientation=None,
    ) -> "SoftFlowSimulation":
        """Place a single particle at an exact position.

        Parameters
        ----------
        type_name : str
            Particle type name (must be defined with ``particle_type()``).
        center : (x, y)
            Center position.
        radius : float
            Particle radius.
        num_nodes : int, optional
            Number of membrane nodes.  If ``None`` (default), auto-computed
            from radius (ds ~ 0.75 dx).
        velocity : (vx, vy)
            Initial velocity.
        fixed : bool
            3D: hold the sphere at ``velocity`` (zero: at rest) and only
            measure the force and torque on it, e.g. for drag.
        orientation : 3-vector or 3x3 matrix, optional
            3D ellipsoids (rigid or capsule): the direction of the first body
            axis (the one ``aspect_ratio`` stretches), or a rotation matrix
            whose columns are the body axes in the lab frame. Default: the
            body axes along x, y and z.

        In 3D, ``center`` and ``velocity`` take three components. The type is
        a rigid sphere (``particle_type(..., is_rigid=True)``) or a deformable
        capsule (``model="neo_hookean"`` or ``"skalak"``): a capsule is an
        icosphere (or ellipsoid, or the type's ``mesh`` scaled by ``radius``)
        with edges of about one lattice unit; ``num_nodes`` picks the
        icosphere with the nearest vertex count (12, 42, 162, 642, 2562,
        10242, ...). A capsule starts at the fluid velocity.
        """
        if self._dim == 3:
            if type_name not in self._particle_types:
                raise ValueError(f"Unknown particle type {type_name!r}. Define it first with particle_type()")
            c = _dim3.as_vec3(center, "particle center")
            if len(tuple(center)) != 3:
                raise ValueError("a 3D particle center needs (x, y, z)")
            rot = None if orientation is None else _dim3.rotation_matrix(orientation).tolist()
            if not self._particle_types[type_name]["rigid"]:
                if fixed or any(v != 0.0 for v in _dim3.as_vec3(velocity, "particle velocity")):
                    raise ValueError("a 3D capsule starts at the fluid velocity: no velocity= or fixed=")
                if not radius > 0:
                    raise ValueError("particle radius must be > 0")
                self._particle_specs.append({"mode": "capsule3d", "type_name": type_name, "center": c,
                                             "radius": float(radius),
                                             "level": _dim3.icosphere_level(radius, num_nodes),
                                             "rotation": rot})
                return self
            self._particle_specs.append({"mode": "sphere3d", "type_name": type_name, "center": c,
                                         "radius": float(radius),
                                         "velocity": _dim3.as_vec3(velocity, "particle velocity"),
                                         "fixed": bool(fixed), "rotation": rot})
            return self
        if orientation is not None:
            raise ValueError("particle(orientation=...) is for 3D ellipsoids")
        if fixed:
            raise ValueError("particle(fixed=True) is 3D only so far")
        if type_name not in self._particle_types:
            raise ValueError(
                f"Unknown particle type {type_name!r}. "
                f"Define it first with particle_type()")

        self._particle_specs.append({
            "mode": "single",
            "type_name": type_name,
            "center": center,
            "radius": radius,
            "num_nodes": num_nodes if num_nodes is not None else 0,  # 0 = auto
            "velocity": velocity,
        })
        return self

    # ══════════════════════════════════════════════════════════
    # 9. Timestep & Unit Conversion
    # ══════════════════════════════════════════════════════════

    def timestep(self, dt: float = 1.0) -> "SoftFlowSimulation":
        """Set the timestep size (lattice units, default 1.0).

        In LBM the lattice timestep is always dt=1.  This is kept for
        backward compatibility but rarely needs to be changed.
        """
        if dt <= 0:
            raise ValueError("Timestep must be positive")
        self._dt = dt
        return self

    def units(
        self,
        dx: Optional[float] = None,
        dt_phys: Optional[float] = None,
        rho_phys: Optional[float] = None,
        length_ref: Optional[float] = None,
        velocity_ref: Optional[float] = None,
    ) -> "SoftFlowSimulation":
        """Define the mapping between lattice units and physical (SI) units.

        In LBM every simulation uses lattice units (dx=1, dt=1, rho0=1).
        To interpret results in SI, you define three independent scales.

        Two ways to set the mapping (pick **one**):

        **Method A – direct scales** (most common):

        .. code-block:: python

            sim.units(dx=0.5e-6, dt_phys=1e-7, rho_phys=1000)
              # dx      = physical length of one lattice spacing [m]
              # dt_phys = physical time of one lattice step     [s]
              # rho_phys = physical density for rho0=1           [kg/m^3]

        **Method B – match a reference length and velocity**:

        .. code-block:: python

            sim.units(length_ref=10e-6, velocity_ref=0.001, rho_phys=1000)
              # length_ref   = physical channel height (maps to NY) [m]
              # velocity_ref = physical reference velocity          [m/s]
              # rho_phys     = physical density                     [kg/m^3]

        After calling ``units()`` the conversion factors are stored and
        ``dimensionless_numbers()`` prints physical values alongside
        lattice values.

        Returns self for chaining.
        """
        if rho_phys is None:
            rho_phys = 1000.0  # default to water

        if dx is not None and dt_phys is not None:
            # Method A: direct scales
            self._unit_dx = dx
            self._unit_dt = dt_phys
            self._unit_rho = rho_phys
        elif length_ref is not None and velocity_ref is not None:
            # Method B: derive dx and dt from reference length/velocity
            ny = self._domain["ny"] if self._domain else 61
            dx_val = length_ref / ny
            # u_lattice = characteristic lattice velocity
            tau = self._fluid_config.get("tau", 0.8)
            u_inlet = self._fluid_config.get("inlet_velocity", None)
            if u_inlet is not None:
                u_lattice = u_inlet
            elif self._body_force[0] != 0:
                nu_l = (tau - 0.5) / 3.0
                H = ny - 2
                u_lattice = self._body_force[0] * H**2 / (8.0 * nu_l)
            else:
                u_lattice = 0.01  # fallback
            dt_val = dx_val * u_lattice / velocity_ref
            self._unit_dx = dx_val
            self._unit_dt = dt_val
            self._unit_rho = rho_phys
        else:
            raise ValueError(
                "Provide either (dx, dt_phys) or (length_ref, velocity_ref), "
                "plus optionally rho_phys.")
        return self

    # -- Conversion helpers (available after units() is called) --

    def to_physical_length(self, lattice_length: float) -> float:
        """Convert a length from lattice units to physical units [m]."""
        self._require_units()
        return lattice_length * self._unit_dx

    def to_physical_time(self, lattice_steps: float) -> float:
        """Convert a time (or step count) to physical time [s]."""
        self._require_units()
        return lattice_steps * self._unit_dt

    def to_physical_velocity(self, lattice_vel: float) -> float:
        """Convert a velocity from lattice units to physical [m/s]."""
        self._require_units()
        return lattice_vel * self._unit_dx / self._unit_dt

    def to_physical_force(self, lattice_force: float) -> float:
        """Convert a force density from lattice to physical [N/m^3]."""
        self._require_units()
        return lattice_force * self._unit_rho * self._unit_dx / self._unit_dt**2

    def to_physical_viscosity(self, nu_lattice: float) -> float:
        """Convert kinematic viscosity to physical [m^2/s]."""
        self._require_units()
        return nu_lattice * self._unit_dx**2 / self._unit_dt

    def to_lattice_length(self, phys_length: float) -> float:
        """Convert a physical length [m] to lattice units."""
        self._require_units()
        return phys_length / self._unit_dx

    def to_lattice_velocity(self, phys_vel: float) -> float:
        """Convert a physical velocity [m/s] to lattice units."""
        self._require_units()
        return phys_vel * self._unit_dt / self._unit_dx

    def _require_units(self):
        if not hasattr(self, "_unit_dx"):
            raise RuntimeError(
                "Unit conversion not set. Call sim.units(...) first.")

    # -- Dimensionless numbers --

    def dimensionless_numbers(self) -> dict:
        """Compute and print key dimensionless numbers for the simulation.

        Works in lattice units (always available).  If ``units()`` was
        called the physical equivalents are also shown.

        Returns a dict with the computed values.
        """
        if self._domain is None or not self._fluid_config:
            raise RuntimeError("Set domain and fluid before calling "
                               "dimensionless_numbers().")

        nx = self._domain["nx"]
        ny = self._domain["ny"]
        tau = self._fluid_config.get("tau", 0.8)
        rho0 = self._fluid_config.get("rho0", 1.0)
        nu_l = (tau - 0.5) / 3.0         # lattice kinematic viscosity
        mu_l = rho0 * nu_l                # lattice dynamic viscosity
        H = ny - 2                        # channel height (without walls)

        # --- Characteristic velocity ---
        u_inlet = self._fluid_config.get("inlet_velocity", None)
        fx = self._body_force[0]
        if u_inlet is not None:
            u_char = u_inlet
            u_source = "inlet"
        elif fx != 0:
            u_char = fx * H**2 / (8.0 * nu_l)   # Poiseuille centerline
            u_source = "Poiseuille centerline"
        else:
            u_char = 0.0
            u_source = "none (no driving force)"

        # --- Reynolds number ---
        Re = u_char * H / nu_l if nu_l > 0 else 0.0

        # --- Capillary number (per particle type) ---
        Ca_dict = {}
        for tname, mp in self._particle_types.items():
            G_s = getattr(mp, "G_s", 0.0)
            if G_s <= 0:
                G_s = getattr(mp, "k_stretch", 0.0)
            # Average radius from specs
            radii = []
            for spec in self._particle_specs:
                if spec["type_name"] == tname:
                    if spec["mode"] == "generate":
                        r_lo, r_hi = spec["radius_range"]
                        radii.append(0.5 * (r_lo + r_hi))
                    else:
                        radii.append(spec["radius"])
            R_avg = sum(radii) / len(radii) if radii else 5.0
            # shear rate ~ u_char / (H/2) for Poiseuille
            gamma_dot = u_char / (H / 2.0) if H > 0 else 0.0
            Ca = mu_l * gamma_dot * R_avg / G_s if G_s > 0 else 0.0
            confinement = 2.0 * R_avg / H if H > 0 else 0.0
            Ca_dict[tname] = {"Ca": Ca, "R": R_avg, "G_s": G_s,
                              "confinement": confinement}

        # --- Mach number (compressibility check) ---
        cs = 1.0 / 3.0**0.5  # lattice speed of sound
        Ma = u_char / cs

        # --- Build result dict ---
        result = {
            "Re": Re,
            "Ma": Ma,
            "u_char": u_char,
            "u_source": u_source,
            "nu": nu_l,
            "tau": tau,
            "H": H,
            "nx": nx,
            "ny": ny,
            "capsules": Ca_dict,
        }

        # --- Print ---
        print(f"\n{'='*60}")
        print("Dimensionless Numbers (Lattice Units)")
        print(f"{'='*60}")
        print(f"  Domain:             {nx} x {ny}  (H = {H})")
        print(f"  tau = {tau:.4f},  nu = {nu_l:.6f}")
        print(f"  Characteristic U:   {u_char:.6f}  ({u_source})")
        print(f"  Reynolds number:    Re = {Re:.4f}")
        print(f"  Mach number:        Ma = {Ma:.4f}  "
              f"({'OK' if Ma < 0.1 else 'WARNING: Ma > 0.1, compressibility errors'})")

        if Ca_dict:
            print(f"\n  {'Type':<12s} {'Ca':>10s} {'R':>6s} {'G_s':>8s} {'2R/H':>6s}")
            print(f"  {'-'*44}")
            for tname, cd in Ca_dict.items():
                print(f"  {tname:<12s} {cd['Ca']:>10.4f} {cd['R']:>6.1f} "
                      f"{cd['G_s']:>8.4f} {cd['confinement']:>6.3f}")

        # --- Physical units (if set) ---
        has_units = hasattr(self, "_unit_dx")
        if has_units:
            dx = self._unit_dx
            dt = self._unit_dt
            rho = self._unit_rho
            L_phys = H * dx
            U_phys = u_char * dx / dt
            nu_phys = nu_l * dx**2 / dt
            mu_phys = rho * nu_phys

            print(f"\n{'='*60}")
            print("Physical Units")
            print(f"{'='*60}")
            print(f"  dx = {dx:.3e} m,  dt = {dt:.3e} s,  rho = {rho:.1f} kg/m^3")
            print(f"  Channel height:     {L_phys:.3e} m  ({L_phys*1e6:.1f} um)")
            print(f"  Velocity:           {U_phys:.3e} m/s")
            print(f"  Viscosity:          nu = {nu_phys:.3e} m^2/s,  "
                  f"mu = {mu_phys:.3e} Pa.s")
            print(f"  Reynolds number:    Re = {Re:.4f}  (same in both units)")

            if Ca_dict:
                print(f"\n  {'Type':<12s} {'R_phys':>12s} {'G_s_phys':>12s}")
                print(f"  {'-'*36}")
                for tname, cd in Ca_dict.items():
                    R_phys = cd["R"] * dx
                    # G_s has dimensions of force/length in 2D
                    G_s_phys = cd["G_s"] * rho * dx**3 / dt**2
                    print(f"  {tname:<12s} {R_phys:.3e} m  {G_s_phys:.3e} N/m")

            # Total physical simulation time
            total_specs = sum(s.get("count", 1) for s in self._particle_specs)
            result["dx"] = dx
            result["dt"] = dt
            result["rho"] = rho
            result["L_phys"] = L_phys
            result["U_phys"] = U_phys
            result["nu_phys"] = nu_phys
            result["mu_phys"] = mu_phys

        print(f"{'='*60}\n")
        return result

    # ══════════════════════════════════════════════════════════
    # 10. Output
    # ══════════════════════════════════════════════════════════

    def output(
        self,
        format: str = "vtk",
        directory: str = "output",
        interval: int = 100,
    ) -> "SoftFlowSimulation":
        """Add an output writer (can be called multiple times).

        Parameters
        ----------
        format : str
            Output format: ``"vtk"`` or ``"csv"``.
        directory : str
            Output directory path.
        interval : int
            Write every *interval* timesteps.
        """
        valid_formats = ("vtk", "vtk_legacy", "csv")
        if format not in valid_formats:
            raise ValueError(f"Output format must be one of {valid_formats}")
        if self._dim == 3 and format != "vtk":
            raise ValueError("3D output is 'vtk' (fluid_XXXXXXXX.vti, for ParaView)")
        self._outputs.append({
            "format": format,
            "directory": directory,
            "interval": interval,
        })
        return self

    def thermo(self, interval: int = 1000) -> "SoftFlowSimulation":
        """Enable LAMMPS-style console output at regular intervals.

        Parameters
        ----------
        interval : int
            Print simulation statistics every *interval* steps.
        """
        self._thermo_interval = interval
        return self

    def data_output(self,
                    enabled: bool = True,
                    interval: int = 0,
                    trajectory: bool = True,
                    timeseries: bool = True,
                    positions: bool = True,
                    bonds: bool = True,
                    node_positions: bool = False,
                    velocity_field: bool = False,
                    format: str = "csv",
                    directory: Optional[str] = None,
                    ) -> "SoftFlowSimulation":
        """Configure data output for ML analysis.

        Controls what simulation data is saved to disk and how often.
        All files are saved to the VTK output directory.

        Parameters
        ----------
        enabled : bool
            Master switch — if ``False``, no data files are written.
        interval : int
            Save data every *interval* steps.  If ``0`` (default),
            uses the thermo interval.
        trajectory : bool
            Save per-capsule trajectory: ``trajectory.csv``
            Columns: step, capsule_id, type_id, x, y, D, R.
            This is the key file for ML (positions + deformation over time).
        timeseries : bool
            Save global metrics: ``capsule_data.dat``
            Columns: step, u_max, max_D, D_per_type, bonds.
        positions : bool
            Save final capsule snapshot: ``final_positions.dat``
        bonds : bool
            Save final adhesion bonds: ``bonds_final.csv``
        node_positions : bool
            Save full membrane node coordinates at each interval:
            ``nodes_XXXXXXXX.csv``.  **Warning: large files!**
            Columns: step, capsule_id, node_id, x, y.
        velocity_field : bool
            Save fluid velocity field snapshots: ``field_XXXXXXXX.csv``.
            **Warning: very large files** (NX × NY × 2 values per snapshot).
        format : str
            File format: ``"csv"`` (comma-separated) or ``"dat"`` (space-separated).

        3D: the same switches, with x, y, z columns, rigid spheres among the
        particles, and three Taylor deformations (``D_xy``, ``D_xz``,
        ``D_yz``); see ``pysoftflow/_data3d.py`` for the columns. Files go to
        ``directory``, else the first ``output()`` directory, else ".".

        Examples
        --------
        ::

            # Save everything for ML analysis
            sim.data_output(trajectory=True, node_positions=True, interval=2000)

            # Minimal output (just timeseries)
            sim.data_output(trajectory=False, bonds=False, positions=False)

            # Disable all data output
            sim.data_output(enabled=False)

            # Save fluid velocity field every 5000 steps (large!)
            sim.data_output(velocity_field=True, interval=5000)
        """
        self._data_output_config.update({
            "enabled": enabled,
            "interval": interval,
            "trajectory": trajectory,
            "timeseries": timeseries,
            "positions": positions,
            "bonds": bonds,
            "node_positions": node_positions,
            "velocity_field": velocity_field,
            "format": format,
            "directory": directory,
        })
        if enabled:
            parts = []
            if trajectory: parts.append("trajectory")
            if timeseries: parts.append("timeseries")
            if positions: parts.append("positions")
            if node_positions: parts.append("node_positions")
            if velocity_field: parts.append("velocity_field")
            dest = directory or "<vtk output dir>"
            print(f"Data output enabled: [{', '.join(parts)}] "
                  f"every {interval} steps → {dest} ({format})")
        return self

    # ══════════════════════════════════════════════════════════
    # 11. Simulation lifecycle
    # ══════════════════════════════════════════════════════════

    def initialize(self) -> "SoftFlowSimulation":
        """Build the C++ simulation from the declared configuration.

        This is called automatically by ``run()`` if not called explicitly.
        """
        if self._initialized:
            return self
        if self._dim == 3:
            self._validate_3d()
            self._fluid3d = _dim3.build(self)
            self._initialized = True
            return self

        self._validate_config()
        if self._mpi:
            raise NotImplementedError("MPI splits the 3D fluid; the 2D engine runs on one process")
        from .backends import apply_backend, device_backend
        self._backend = device_backend(self._backend, self._backend_fallback,
                                       "the 2D engine")
        apply_backend(self._backend, self._threads)
        self._build_params()
        self._build_simulation()
        self._initialized = True
        return self

    def step(self) -> None:
        """Advance one timestep."""
        if not self._initialized:
            self.initialize()
        if self._dim == 3:
            self._fluid3d.step()
            return
        self._core.step()

    def save_checkpoint(self, filename: Optional[str] = None) -> str:
        """Save full simulation state to a binary checkpoint file.

        Saves LBM distributions, capsule positions/velocities, adhesion bonds,
        and the current step counter.  The simulation can be restarted from
        this checkpoint later with ``restart()``.

        Parameters
        ----------
        filename : str, optional
            Path to checkpoint file.  If ``None``, auto-generates a name
            based on the output directory and current step:
            ``<output_dir>/checkpoint_<step>.sfck``

        Returns
        -------
        str
            The path to the saved checkpoint file.
        """
        if not self._initialized:
            raise RuntimeError("Simulation not initialized. Call run() first.")
        if self._dim == 3:
            return _dim3.save_checkpoint(self, filename)

        if filename is None:
            out_dir = self._outputs[0].get("directory", ".") if self._outputs else "."
            step = self._core.currentStep()
            filename = os.path.join(out_dir, f"checkpoint_{step:08d}.sfck")

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        ok = self._core.saveCheckpoint(filename)
        if not ok:
            raise RuntimeError(f"Failed to save checkpoint: {filename}")
        return filename

    def restart(self, filename: str) -> None:
        """Restart simulation from a checkpoint file.

        Loads LBM distributions, capsule positions/velocities, adhesion bonds,
        and the step counter from a previously saved ``.sfck`` file.

        The simulation must already be set up with the same domain, capsule
        count, and particle types as when the checkpoint was saved.

        Parameters
        ----------
        filename : str
            Path to a ``.sfck`` checkpoint file.

        Example
        -------
        ::

            # First run — save checkpoint at end
            sim = SoftFlowSimulation()
            sim.domain(nx=400, ny=100)
            # ... setup ...
            sim.run(50000)
            sim.save_checkpoint("my_checkpoint.sfck")

            # Later — restart and continue
            sim2 = SoftFlowSimulation()
            sim2.domain(nx=400, ny=100)
            # ... same setup as before ...
            sim2.restart("my_checkpoint.sfck")
            sim2.run(50000)   # continues from step 50000
        """
        if not self._initialized:
            self.initialize()
        if self._dim == 3:
            _dim3.load_checkpoint(self, filename)
            return

        ok = self._core.loadCheckpoint(filename)
        if not ok:
            raise RuntimeError(f"Failed to load checkpoint: {filename}")

    def warmup(self, steps: int = 2000, ramp_steps: int = 1000) -> None:
        """Run a warm-up phase to equilibrate densely packed capsules.

        Phase 1 (``steps``): Run with ZERO body force / inlet velocity.
                 Repulsion and membrane forces push overlapping capsules apart.
        Phase 2 (``ramp_steps``): Linearly ramp body force from 0 to target.
                 Avoids sudden pressure shock.

        Call this BEFORE ``run()`` when capsules are densely packed.

        Example::

            sim.warmup(steps=3000, ramp_steps=1000)
            sim.run(200000)
        """
        if not self._initialized:
            self.initialize()
        if self._dim == 3:
            from . import _monitor3d
            _monitor3d.warmup(self, steps, ramp_steps)
            return

        # Save original forces
        fp = self._core.params().fluid
        orig_bfx = fp.body_force_x
        orig_bfy = fp.body_force_y
        orig_uin = fp.inlet_velocity

        def _run_phase(label, total, step_fn):
            """Run steps with progress bar."""
            bar_w = 30
            update_every = max(1, total // bar_w)  # update ~30 times
            for s in range(total):
                step_fn(s)
                if (s + 1) % update_every == 0 or s + 1 == total:
                    done = (s + 1) / total
                    filled = int(bar_w * done)
                    bar = "█" * filled + "░" * (bar_w - filled)
                    print(f"\r  {label:12s} |{bar}| {100*done:5.1f}%  ({s+1}/{total})",
                          end="", flush=True)
            print()

        # Phase 1: zero-force equilibration
        if steps > 0:
            fp.body_force_x = 0.0
            fp.body_force_y = 0.0
            fp.inlet_velocity = 0.0
            print(f"Warm-up ({steps} + {ramp_steps} steps)")
            _run_phase("Equilibrate", steps, lambda s: self._core.step())

        # Phase 2: ramp up body force gradually
        if ramp_steps > 0:
            def _ramp_step(s):
                frac = (s + 1) / ramp_steps
                fp.body_force_x = orig_bfx * frac
                fp.body_force_y = orig_bfy * frac
                fp.inlet_velocity = orig_uin * frac
                self._core.step()
            _run_phase("Ramp flow", ramp_steps, _ramp_step)

        # Restore original values
        fp.body_force_x = orig_bfx
        fp.body_force_y = orig_bfy
        fp.inlet_velocity = orig_uin

    def run(self, num_steps: int) -> None:
        """Run the simulation for *num_steps* timesteps.

        Everything is automatic:
          - Prints progress to screen (step, %, u_max, max_D, etc.)
          - Writes VTK/CSV files if ``output()`` was configured
          - Saves capsule data to ``<output_dir>/capsule_data.dat``
          - Saves final positions to ``<output_dir>/final_positions.dat``

        Parameters
        ----------
        num_steps : int
            Number of timesteps to run.

        Example
        -------
        ::
            sim = SoftFlowSimulation()
            sim.domain(nx=400, ny=80)
            sim.boundary(x="periodic", y="wall")
            sim.fluid(tau=0.8)
            sim.body_force(5e-6)
            sim.particle_type("rbc", model="skalak", G_s=0.06)
            sim.region("all", x=(10, 390), y=(10, 70))
            sim.generate("rbc", count=20, region="all", radius=5.0)
            sim.timestep(dt=1.0)
            sim.output(format="vtk", directory="output", interval=1000)
            sim.run(50000)
        """
        import time as _time

        if not self._initialized:
            self.initialize()
        if self._dim == 3:
            _dim3.run(self, num_steps)
            return

        # Determine print interval
        if self._thermo_interval > 0:
            thermo = self._thermo_interval
        else:
            thermo = max(1, num_steps // 20)

        # Determine output directory for data files
        out_dir = None
        for out in self._outputs:
            out_dir = out["directory"]
            break

        caps = self._core.capsules()
        ncaps = caps.numCapsules()

        # Identify capsule types for per-type reporting
        type_names = list(self._particle_type_ids.keys())
        type_ids = self._particle_type_ids
        n_types = len(type_names)

        # Print header
        print(f"\nRunning {num_steps} steps  (capsules={ncaps}, "
              f"print every {thermo})")

        header = f"{'Step':>10s}  {'%':>6s}  {'u_max':>8s}  {'max_D':>8s}"
        if n_types > 1:
            for tname in type_names:
                header += f"  {'D_'+tname:>10s}"
        if self._adhesion_config.get("enabled"):
            header += f"  {'bonds':>6s}"
        header += f"  {'elapsed':>9s}  {'ETA':>9s}"
        print(header, flush=True)
        print("-" * len(header), flush=True)

        # Data collection for automatic file output
        import csv as _csv
        run_data = []
        node_snapshots = []    # full membrane node positions (kept in-memory: node_positions files)
        segregation_ts = []    # segregation metrics time-series
        dconf = self._data_output_config
        data_interval = dconf.get("interval", 0) or thermo
        t_start = _time.time()

        # ── Open incremental CSV files before the run loop ─────────────────────
        # Written every data_interval steps; flush after each write so data is
        # safe even if the simulation is interrupted mid-run.
        _inc_files = {}       # name → file handle
        _inc_writers = {}     # name → csv.writer
        _headers_done = set() # names whose header row has been written

        def _open_inc(name, data_dir):
            path = os.path.join(data_dir, f"{name}.csv")
            fh = open(path, "a", newline="")
            _inc_files[name] = fh
            _inc_writers[name] = _csv.writer(fh)

        def _write_inc(name, cols, row_dict):
            if name not in _headers_done:
                _inc_writers[name].writerow(cols)
                _headers_done.add(name)
            _inc_writers[name].writerow([row_dict.get(c, "") for c in cols])

        def _flush_all():
            for fh in _inc_files.values():
                fh.flush()

        if dconf.get("enabled"):
            _data_dir_inc = dconf.get("directory") or out_dir
            os.makedirs(_data_dir_inc, exist_ok=True)
            if dconf.get("trajectory"):
                _open_inc("trajectory", _data_dir_inc)
            if dconf.get("timeseries"):
                _open_inc("timeseries", _data_dir_inc)
            if self._scalar_config.get("enabled"):
                _open_inc("concentration_timeseries", _data_dir_inc)
            if self._adhesion_config.get("enabled"):
                _open_inc("bond_timeseries", _data_dir_inc)
        # ───────────────────────────────────────────────────────────────────────

        import sys as _sys
        _sys.stdout.flush()

        for i in range(num_steps):
            _t0 = _time.time()
            self._core.step()
            _dt = _time.time() - _t0
            step_num = i + 1
            if _dt > 2.0:
                print(f"  [WARNING] step {step_num} took {_dt:.1f}s!", flush=True)
            step_total = self._core.currentStep()

            # Print + collect data at thermo interval
            if step_num % thermo == 0 or step_num == num_steps:
                pct = 100.0 * step_num / num_steps
                max_speed = self._core.getMaxSpeed()

                max_D = 0.0
                D_by_type = {tname: [] for tname in type_names}
                for c in range(ncaps):
                    cap = caps[c]
                    D = cap.deformationIndex()
                    if D > max_D:
                        max_D = D
                    # Collect per-type deformation
                    tid = cap.getTypeId()
                    for tname, expected_tid in type_ids.items():
                        if tid == expected_tid:
                            D_by_type[tname].append(D)
                            break

                line = (f"{step_total:>10d}  {pct:>5.1f}%  "
                        f"{max_speed:>8.5f}  {max_D:>8.5f}")

                row = {"step": step_total, "u_max": max_speed, "max_D": max_D}

                if n_types > 1:
                    for tname in type_names:
                        D_arr = D_by_type[tname]
                        D_mean = sum(D_arr) / len(D_arr) if D_arr else 0.0
                        line += f"  {D_mean:>10.5f}"
                        row[f"D_{tname}"] = D_mean

                if self._adhesion_config.get("enabled"):
                    try:
                        bonds = self._core.adhesion().getBonds()
                        line += f"  {len(bonds):>6d}"
                        row["bonds"] = len(bonds)
                    except Exception:
                        line += f"  {'?':>6s}"

                # Elapsed time and ETA
                elapsed = _time.time() - t_start
                if step_num < num_steps:
                    eta = elapsed * (num_steps - step_num) / step_num
                else:
                    eta = 0.0
                line += f"  {_fmt_time(elapsed):>9s}  {_fmt_time(eta):>9s}"

                print(line, flush=True)
                run_data.append(row)
                if "timeseries" in _inc_writers:
                    TS_COLS = list(row.keys())
                    _write_inc("timeseries", TS_COLS, row)
                    _inc_files["timeseries"].flush()

                # ── Collect concentration time-series ──
                if self._scalar_config.get("enabled"):
                    try:
                        ad = self._core.advectionDiffusion()
                        import numpy as _np
                        conc = _np.asarray(ad.concentration(0))
                        conc_row = {
                            "step": step_total,
                            "conc_max": float(conc.max()),
                            "conc_mean": float(conc.mean()),
                            "conc_total": float(conc.sum()),
                        }
                        # Per-capsule cumulative scalar
                        n_tracked = ad.numTrackedCapsules()
                        total_released = sum(ad.getCapsuleReleased(c)
                                             for c in range(min(n_tracked, ncaps)))
                        total_absorbed = sum(ad.getCapsuleAbsorbed(c)
                                             for c in range(min(n_tracked, ncaps)))
                        conc_row["total_released"] = total_released
                        conc_row["total_absorbed"] = total_absorbed
                        if "concentration_timeseries" in _inc_writers:
                            CONC_COLS = list(conc_row.keys())
                            _write_inc("concentration_timeseries", CONC_COLS, conc_row)
                            _inc_files["concentration_timeseries"].flush()
                    except Exception:
                        pass

                # ── Collect bond/contact statistics ──
                if self._adhesion_config.get("enabled"):
                    try:
                        all_bonds = self._core.adhesion().getBonds()
                        n_wall = sum(1 for b in all_bonds if b.capsule_j < 0)
                        n_cell = len(all_bonds) - n_wall
                        avg_force = (sum(b.force for b in all_bonds) / len(all_bonds)
                                     if all_bonds else 0.0)
                        avg_len = (sum(b.length for b in all_bonds) / len(all_bonds)
                                   if all_bonds else 0.0)
                        bond_row = {
                            "step": step_total,
                            "total_bonds": len(all_bonds),
                            "wall_bonds": n_wall,
                            "cell_bonds": n_cell,
                            "avg_force": avg_force,
                            "avg_length": avg_len,
                        }
                        if "bond_timeseries" in _inc_writers:
                            BOND_COLS = list(bond_row.keys())
                            _write_inc("bond_timeseries", BOND_COLS, bond_row)
                            _inc_files["bond_timeseries"].flush()
                    except Exception:
                        pass

                # ── Collect segregation metrics (at metrics_interval) ──
                try:
                    seg = self._core.lastSegregationResults()
                    if seg is not None:
                        segregation_ts.append({
                            "step": step_total,
                            "margination": seg.margination_parameter,
                            "mixing_entropy": seg.mixing_entropy,
                            "cfl_top": seg.cfl_top,
                            "cfl_bottom": seg.cfl_bottom,
                            "mean_deformation": seg.mean_deformation,
                            "separation_efficiency": seg.separation_efficiency,
                        })
                except Exception:
                    pass

                # ── Auto-stop on blow-up ──
                # (a fluid at rest is normal without a fluid or without coupling)
                still_ok = self._fluid_config.get("type") == "none" or _coupling_mode(self._coupling) != 0
                if max_speed > 1.0 or (max_speed == 0.0 and step_num > thermo and not still_ok):
                    print(f"\n  *** SIMULATION UNSTABLE at step {step_total} ***")
                    if max_speed > 1.0:
                        print(f"  *** u_max = {max_speed:.2f} (threshold: 1.0) ***")
                    else:
                        print(f"  *** u_max = 0.0 (fluid solver crashed) ***")
                    print(f"  *** Stopping early to avoid wasting compute ***")
                    print(f"  *** Check: capsule overlap, body_force too high,")
                    print(f"  ***        gap too narrow, or too many capsules ***\n")
                    # Save checkpoint before stopping
                    try:
                        ckpt_file = self.save_checkpoint()
                    except Exception:
                        pass
                    break

            # ── Collect per-capsule data (independent of thermo) ──
            if dconf["enabled"] and step_num % data_interval == 0:
                if dconf["trajectory"]:
                    for c in range(ncaps):
                        cap = caps[c]
                        cent = cap.centroid()
                        tid = cap.getTypeId()
                        tname = "unknown"
                        for tn, ti in type_ids.items():
                            if ti == tid:
                                tname = tn
                                break
                        vx_sum, vy_sum = 0.0, 0.0
                        nn = cap.numNodes()
                        for k in range(nn):
                            nv = cap.nodeVelocity(k)
                            vx_sum += nv.x
                            vy_sum += nv.y
                        r_eff = cap.effectiveRadius()
                        traj_row = {
                            "step": step_total,
                            "capsule_id": c,
                            "type_id": tid,
                            "type_name": tname,
                            "x": cent.x,
                            "y": cent.y,
                            "vx": vx_sum / nn,
                            "vy": vy_sum / nn,
                            "D": cap.deformationIndex(),
                            "R": r_eff,
                            "diameter": 2.0 * r_eff,
                            "area": cap.area(),
                            "perimeter": cap.perimeter(),
                            "scalar_released": 0.0,
                            "scalar_absorbed": 0.0,
                        }
                        # Per-capsule scalar tracking
                        try:
                            _ad = self._core.advectionDiffusion()
                            if _ad and c < _ad.numTrackedCapsules():
                                traj_row["scalar_released"] = _ad.getCapsuleReleased(c)
                                traj_row["scalar_absorbed"] = _ad.getCapsuleAbsorbed(c)
                        except Exception:
                            pass
                        if "trajectory" in _inc_writers:
                            TRAJ_COLS = ["step","capsule_id","type_id","type_name",
                                         "x","y","vx","vy","D","R","diameter",
                                         "area","perimeter","scalar_released","scalar_absorbed"]
                            _write_inc("trajectory", TRAJ_COLS, traj_row)
                    if "trajectory" in _inc_files:
                        _inc_files["trajectory"].flush()

                if dconf["node_positions"]:
                    for c in range(ncaps):
                        cap = caps[c]
                        pos = cap.node_positions_array()
                        for ni in range(cap.numNodes()):
                            node_snapshots.append({
                                "step": step_total,
                                "capsule_id": c,
                                "node_id": ni,
                                "x": pos[ni, 0],
                                "y": pos[ni, 1],
                            })

                if dconf["velocity_field"]:
                    field = self._core.field()
                    vel_dir = dconf.get("directory") or out_dir
                    os.makedirs(vel_dir, exist_ok=True)
                    vel_path = os.path.join(vel_dir, f"field_{step_total:08d}.csv")
                    rho_arr = field.density()
                    ux_arr = field.velocity_x()
                    uy_arr = field.velocity_y()
                    fx_arr = field.force_x()
                    fy_arr = field.force_y()
                    with open(vel_path, "w") as vf:
                        vf.write("x,y,ux,uy,rho,pressure,Fx,Fy\n")
                        for iy in range(rho_arr.shape[0]):
                            for ix in range(rho_arr.shape[1]):
                                rho = rho_arr[iy, ix]
                                pressure = rho / 3.0
                                vf.write(
                                    f"{ix},{iy},"
                                    f"{ux_arr[iy,ix]:.8f},"
                                    f"{uy_arr[iy,ix]:.8f},"
                                    f"{rho:.8f},"
                                    f"{pressure:.8f},"
                                    f"{fx_arr[iy,ix]:.8f},"
                                    f"{fy_arr[iy,ix]:.8f}\n"
                                )

            # Auto-checkpoint if configured
            ckpt_interval = self._checkpoint_config.get("interval", 0)
            if ckpt_interval > 0 and step_num % ckpt_interval == 0:
                try:
                    ckpt_file = self.save_checkpoint()
                except Exception as e:
                    print(f"  [checkpoint failed: {e}]")

        total_elapsed = _time.time() - t_start
        steps_per_sec = num_steps / total_elapsed if total_elapsed > 0 else 0
        print(f"Run complete.  {self._core.currentStep()} steps in "
              f"{_fmt_time(total_elapsed)}  ({steps_per_sec:.0f} steps/s)")

        # ── Close incremental files ─────────────────────────────────────────
        for _name, _fh in _inc_files.items():
            _fh.close()
            if _inc_files:
                _dir = dconf.get("directory") or out_dir or "."
                print(f"Data saved: {os.path.join(_dir, _name + '.csv')}")
        # ───────────────────────────────────────────────────────────────────

        # ── Auto-save end-of-run snapshot files ──────────────────────────────
        # Timeseries/trajectory/concentration/bond files are written
        # incrementally above.  Only truly end-of-run snapshots go here.
        if out_dir is not None and dconf["enabled"]:
            data_dir = dconf.get("directory") or out_dir
            os.makedirs(data_dir, exist_ok=True)
            sep = "," if dconf["format"] == "csv" else "  "
            ext = ".csv" if dconf["format"] == "csv" else ".dat"

            # Final capsule positions snapshot
            if dconf["positions"]:
                pos_path = os.path.join(data_dir, f"positions_final{ext}")
                with open(pos_path, "w") as f:
                    f.write(sep.join(["id", "type", "x", "y", "D", "R"]) + "\n")
                    for c in range(ncaps):
                        cap = caps[c]
                        cent = cap.centroid()
                        D = cap.deformationIndex()
                        tid = cap.getTypeId()
                        tname = "unknown"
                        for tn, ti in type_ids.items():
                            if ti == tid:
                                tname = tn
                                break
                        f.write(sep.join([
                            str(c), tname, f"{cent.x:.4f}", f"{cent.y:.4f}",
                            f"{D:.6f}", f"{cap.effectiveRadius():.4f}"
                        ]) + "\n")
                print(f"Positions saved to {pos_path}")

            # Membrane node positions (accumulated in memory, written here)
            if dconf["node_positions"] and node_snapshots:
                node_path = os.path.join(data_dir, f"node_positions{ext}")
                cols = ["step", "capsule_id", "node_id", "x", "y"]
                with open(node_path, "w") as f:
                    f.write(sep.join(cols) + "\n")
                    for row in node_snapshots:
                        vals = [f"{row[c]}" for c in cols]
                        f.write(sep.join(vals) + "\n")
                print(f"Node positions saved to {node_path} "
                      f"({len(node_snapshots)} records)")

            # Final adhesion bonds snapshot
            if dconf["bonds"] and self._adhesion_config.get("enabled"):
                try:
                    bonds = self._core.adhesion().getBonds()
                    bond_path = os.path.join(data_dir, f"bonds_final{ext}")
                    with open(bond_path, "w") as f:
                        f.write(sep.join([
                            "capsule_i", "node_i", "capsule_j", "node_j",
                            "length", "force"
                        ]) + "\n")
                        for b in bonds:
                            f.write(sep.join([
                                str(b.capsule_i), str(b.node_i),
                                str(b.capsule_j), str(b.node_j),
                                f"{b.length:.6f}", f"{b.force:.6f}"
                            ]) + "\n")
                    print(f"Bonds saved to {bond_path} ({len(bonds)} bonds)")
                except Exception:
                    pass

            # Segregation time-series (kept in memory — typically small)
            if segregation_ts:
                seg_ts_path = os.path.join(data_dir, f"segregation_timeseries{ext}")
                cols = list(segregation_ts[0].keys())
                with open(seg_ts_path, "w") as f:
                    f.write(sep.join(cols) + "\n")
                    for row in segregation_ts:
                        vals = [f"{row[c]}" for c in cols]
                        f.write(sep.join(vals) + "\n")
                print(f"Segregation time-series saved to {seg_ts_path} "
                      f"({len(segregation_ts)} records)")

        # Write PVD collection files for ParaView time-series
        try:
            self._core.finalize()
        except Exception:
            pass

        print(f"VTK files in {out_dir}/" if out_dir else "No output directory configured.")

    # ══════════════════════════════════════════════════════════
    # Data access properties
    # ══════════════════════════════════════════════════════════

    @property
    @two_d_only("engine2d")
    def field(self) -> _sc.LatticeField:
        """Access the fluid lattice field."""
        self._ensure_initialized()
        return self._core.field()

    @property
    @two_d_only("engine2d")
    def capsules(self) -> _sc.CapsuleSystem:
        """Access the capsule system."""
        self._ensure_initialized()
        return self._core.capsules()

    @property
    @two_d_only("engine2d")
    def lbm_solver(self) -> _sc.LBMSolver:
        """Access the LBM solver."""
        self._ensure_initialized()
        return self._core.lbmSolver()

    @property
    def current_step(self) -> int:
        """Current simulation timestep."""
        self._ensure_initialized()
        if self._dim == 3:
            return self._fluid3d.fl.current_step
        return self._core.currentStep()

    @property
    @two_d_only("engine2d")
    def params(self) -> _sc.SimulationParams:
        """The simulation parameters struct."""
        return self._params

    @property
    @two_d_only("engine2d")
    def core(self) -> _sc.Simulation:
        """Direct access to the underlying C++ Simulation object."""
        self._ensure_initialized()
        return self._core

    @property
    def nx(self) -> int:
        return self._domain["nx"] if self._domain else 0

    @property
    def ny(self) -> int:
        return self._domain["ny"] if self._domain else 0

    @property
    def nz(self) -> int:
        """Depth in z: 1 for a 2D domain."""
        return self._domain.get("nz", 1) if self._domain else 0

    @property
    def dimension(self) -> int:
        """2 or 3, as set by ``domain()``."""
        return self._dim

    # ── fluid results, the same calls in 2D and 3D ──

    def fluid_density(self) -> np.ndarray:
        """Density, shape (ny, nx) in 2D and (nz, ny, nx) in 3D (a copy)."""
        self._ensure_ready()
        if self._dim == 3:
            return self._fluid3d.density()
        return np.array(self._core.field().density())

    def liquid_mass(self) -> float:
        """Free surface: the liquid's mass, sum of rho over liquid nodes plus
        the mass held by interface nodes (conserved to round-off)."""
        self._ensure_ready()
        if self._dim == 3:
            return float(self._fluid3d.fl.core.liquidMass())
        fs = self._core.freeSurface()
        if fs is None:
            raise RuntimeError("liquid_mass() needs enable_free_surface()")
        return float(fs.total_mass(self._core.field()))

    def fill_fraction(self) -> np.ndarray:
        """Free surface: fill fraction per node (1 liquid, m / rho at the
        interface, 0 gas), shape (ny, nx) in 2D and (nz, ny, nx) in 3D."""
        self._ensure_ready()
        if self._dim == 3:
            return self._fluid3d._full(self._fluid3d.fl.core.fillFraction())
        fs = self._core.freeSurface()
        if fs is None:
            raise RuntimeError("fill_fraction() needs enable_free_surface()")
        return np.array(fs.fill_field(), dtype=float).reshape(self._domain["ny"], self._domain["nx"])

    def fluid_velocity(self) -> np.ndarray:
        """Velocity, shape (2, ny, nx) in 2D and (3, nz, ny, nx) in 3D (a copy)."""
        self._ensure_ready()
        if self._dim == 3:
            return self._fluid3d.velocity()
        f = self._core.field()
        return np.stack([np.array(f.velocity_x()), np.array(f.velocity_y())])

    def particle_positions(self) -> np.ndarray:
        """Particle centres, shape (N, 2) in 2D and (N, 3) in 3D."""
        self._ensure_ready()
        if self._dim == 3:
            return self._fluid3d.particle_array("center")
        cs = self._core.capsules()
        out = np.empty((cs.numCapsules(), 2))
        for i in range(cs.numCapsules()):
            c = cs[i].centroid()
            out[i] = (c.x, c.y)
        return out

    def particle_velocities(self) -> np.ndarray:
        """3D: particle velocities, shape (N, 3), in the order placed; for a
        capsule the mean velocity of its vertices."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("particle_velocities() is for 3D runs so far")
        return self._fluid3d.particle_array("velocity")

    def particle_forces(self) -> np.ndarray:
        """3D: hydrodynamic force on each particle at the last step, shape (N, 3);
        zero for a free capsule, whose membrane balances it."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("particle_forces() is for 3D runs so far")
        return self._fluid3d.particle_array("force")

    def _capsule_indices(self):
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("capsule_deformation(), capsule_vertices() and capsule_volumes() are for "
                             "3D capsules; in 2D use taylor_deformation() and capsule_shape()")
        return [i for kind, i in self._fluid3d.order if kind == "c"]

    def capsule_deformation(self, plane: str = "xy") -> np.ndarray:
        """3D: Taylor deformation D = (L - B) / (L + B) of each capsule in a plane
        through its centroid, and the inclination of its long axis to the first
        axis of the plane (radians), shape (N, 2). L and B come from the second
        moment of the enclosed volume, as for an ellipsoid of the same inertia
        (Ramanujan & Pozrikidis 1998); ``plane`` is "xy", "xz" or "yz"."""
        axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
        if plane not in axes:
            raise ValueError("plane must be 'xy', 'xz' or 'yz'")
        a, b = axes[plane]
        out = [self._fluid3d.spheres.capsule(i).taylorD(a, b) for i in self._capsule_indices()]
        return np.array(out, dtype=float).reshape(-1, 2)

    def capsule_vertices(self, i: int = 0) -> np.ndarray:
        """3D: vertex positions of capsule i (counted among capsules), shape (n, 3)."""
        idx = self._capsule_indices()
        return self._fluid3d.capsule_vertices(idx[i])

    def capsule_faces(self, i: int = 0) -> np.ndarray:
        """3D: triangles of capsule i as vertex indices, shape (m, 3)."""
        idx = self._capsule_indices()
        return np.array(self._fluid3d.spheres.capsule(idx[i]).faces, dtype=int).reshape(-1, 3)

    def capsule_volumes(self) -> np.ndarray:
        """3D: enclosed volume of each capsule divided by its rest volume."""
        c = self._fluid3d.spheres.capsule if self._dim == 3 else None
        return np.array([c(i).volume() / c(i).referenceVolume() for i in self._capsule_indices()])

    def particle_orientations(self) -> np.ndarray:
        """3D: the direction of each particle's first body axis, shape (N, 3),
        in the order placed: for a rigid ellipsoid the axis that
        ``aspect_ratio`` stretches (for a sphere it turns with the sphere's
        spin), for a capsule the longest principal axis of its vertices
        (its sign is arbitrary)."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("particle_orientations() is for 3D runs so far")
        return self._fluid3d.orientations()

    def particle_angular_velocities(self) -> np.ndarray:
        """3D: sphere angular velocities, shape (N, 3)."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("particle_angular_velocities() is for 3D runs so far")
        return self._fluid3d.particle_array("omega")

    def shear_rate(self) -> np.ndarray:
        """3D: local shear rate sqrt(2 S:S), shape (nz, ny, nx)."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("shear_rate() is for 3D runs so far")
        return self._fluid3d.shear_rate()

    def mass_flux(self, x: int) -> float:
        """3D: mass flux through the plane at node column x (sum of rho u_x; 0 in a wall layer)."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("mass_flux() is for 3D runs so far")
        return self._fluid3d.mass_flux(int(x))

    def total_mass(self) -> float:
        """3D: total fluid mass."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("total_mass() is for 3D runs so far")
        return self._fluid3d.fl.total_mass()

    def write_vtk(self, path: str) -> str:
        """3D: write the fluid now as a .vti file (density, velocity, shear rate, solid)."""
        self._ensure_ready()
        if self._dim != 3:
            raise ValueError("write_vtk() is for 3D runs; 2D runs write with output()")
        return self._fluid3d.write_vti(path)

    def _ensure_ready(self):
        if not self._initialized:
            self.initialize()

    def get_segregation_results(self):
        """Get latest segregation metrics results.

        Returns the SegregationResults object with fields:
        margination_parameter, mixing_entropy, cfl_bottom, cfl_top,
        mean_deformation, lateral_distribution, separation_efficiency,
        rdf_r, rdf_g.

        3D: the same fields (from the last metrics() step, or computed now).
        """
        self._ensure_initialized()
        if self._dim == 3:
            r = getattr(self, "_metrics3d_last", None)
            if r is None:
                from . import _monitor3d
                r = _monitor3d.segregation_metrics(self)
            return r
        return self._core.lastSegregationResults()

    def get_concentration(self, species: int = 0) -> np.ndarray:
        """Get scalar concentration field as numpy array.

        Parameters
        ----------
        species : int
            Species index (default 0).

        3D: shape (nz, ny, nx) on the user's grid, zero in wall layers.
        """
        self._ensure_initialized()
        if self._dim == 3:
            return self._fluid3d.concentration(species)
        ad = self._core.advectionDiffusion()
        return np.asarray(ad.concentration(species))

    def get_scalar_exchange(self) -> dict:
        """3D: each particle's scalar totals, in particle() order.

        Returns ``{"released", "absorbed", "reservoir", "adsorbed"}``, lists
        with one value per particle: the amount it has put into and taken out
        of the fluid (all species), what is left of its reservoir (-1 for an
        unlimited one) and what is adsorbed on its surface now. Fluid plus
        reservoirs plus adsorbed amounts is conserved.
        """
        if self._dim != 3:
            raise RuntimeError("get_scalar_exchange() is for 3D runs; in 2D use "
                               "get_concentration() and the core's advectionDiffusion()")
        self._ensure_initialized()
        return _dim3.scalar_report(self._fluid3d)

    def get_adhesion_bonds(self) -> list:
        """Get list of active adhesion bonds.

        3D: one dict per bond, ``{"capsule", "partner", "rest_length",
        "force"}``, with ``partner`` the other capsule's index or ``-1`` for
        a wall ligand and ``force`` the tension at the last step."""
        self._ensure_initialized()
        if self._dim == 3:
            return _dim3.adhesion_bonds(self._fluid3d)
        adh = self._core.adhesion()
        return adh.getBonds()

    # ══════════════════════════════════════════════════════════
    # Info / summary
    # ══════════════════════════════════════════════════════════

    def info(self) -> str:
        """Return a LAMMPS-style simulation summary string."""
        lines = []
        lines.append("=" * 60)
        lines.append("SoftFlow Simulation Summary")
        lines.append("=" * 60)

        # Thread info
        try:
            import multiprocessing
            omp_threads = os.environ.get("OMP_NUM_THREADS", "")
            n_cpu = multiprocessing.cpu_count()
            if omp_threads:
                lines.append(f"  Threads:      {omp_threads} (OMP_NUM_THREADS)")
            else:
                lines.append(f"  Threads:      {n_cpu} (auto, {n_cpu} cores)")
        except Exception:
            pass

        if self._dim == 3 and self._domain:
            lines += _dim3.info_lines(self)
            lines.append("=" * 60)
            return "\n".join(lines)
        if self._domain:
            lines.append(f"  Domain:       {self._domain['nx']} x {self._domain['ny']}")
        if self._backend != "openmp" or self._threads is not None:
            lines.append(f"  Backend:      {self._backend}"
                         + (f", {self._threads} threads" if self._threads else ""))
        lines.append(f"  Boundary:     x={self._boundary['x']}, y={self._boundary['y']}")

        if self._fluid_config:
            fc = self._fluid_config
            tau = fc.get("tau", 0.8)
            rho = fc.get("rho0", 1.0)
            nu = (tau - 0.5) / 3.0
            ftype = fc.get("type", "custom")
            coll = fc.get("collision", "bgk")
            if ftype == "none":
                lines.append("  Fluid:        NONE (dry particles)")
            else:
                lines.append(f"  Fluid:        {fc.get('method','lbm').upper()} "
                             f"(tau={tau:.3f}, nu={nu:.4f}, collision={coll})")
            if "inlet_velocity" in fc:
                lines.append(f"                inlet_velocity={fc['inlet_velocity']}")
            if "inlet_density" in fc:
                lines.append(f"                inlet_density={fc['inlet_density']}, "
                             f"outlet_density={fc.get('outlet_density', 1.0)}")
            if self._fluid_phases > 1:
                lines.append(f"  Phases:       {self._fluid_phases} (Shan-Chen G={self._shan_chen_G})")
        else:
            lines.append("  Fluid:        NOT CONFIGURED")

        # IBM
        ibm_iter = self._ibm_config.get("iterations", 1)
        lines.append(f"  Coupling:     {self._coupling['method']} "
                     f"{self._coupling['mode']} (IBM iter={ibm_iter})")

        if self._body_force != (0.0, 0.0):
            lines.append(f"  Body force:   ({self._body_force[0]}, {self._body_force[1]})")
        if self._gravity != (0.0, 0.0):
            lines.append(f"  Gravity:      ({self._gravity[0]}, {self._gravity[1]})")

        # Moving wall
        if self._moving_wall_config:
            top_v = self._moving_wall_config.get("top_velocity", 0)
            bot_v = self._moving_wall_config.get("bottom_velocity", 0)
            lines.append(f"  Moving wall:  top={top_v}, bottom={bot_v}")

        # Advanced physics
        if self._lubrication_config.get("enabled"):
            _h = self._lubrication_config.get("h_threshold")
            lines.append(f"  Lubrication:  h_threshold={(1.0 if self._dim == 3 else 1.5) if _h is None else _h}")
        if self._adhesion_config.get("enabled"):
            lines.append(f"  Adhesion:     k_on={self._adhesion_config['k_on']}, "
                         f"k_off={self._adhesion_config['k_off']}")
        if self._scalar_config.get("enabled"):
            lines.append(f"  Scalar:       D={self._scalar_config['diffusivity']}, "
                         f"n_species={self._scalar_config['n_species']}")
        if self._viscosity_contrast_config.get("enabled"):
            lines.append(f"  Visc contrast: update every {self._viscosity_contrast_config['update_interval']} steps")
        if self._metrics_config:
            lines.append(f"  Metrics:      every {self._metrics_config['interval']} steps")
        if self._checkpoint_config:
            lines.append(f"  Checkpoint:   every {self._checkpoint_config['interval']} steps")

        # Count particles by type
        counts = {}
        total = 0
        for spec in self._particle_specs:
            tname = spec["type_name"]
            n = spec.get("count", 1)
            counts[tname] = counts.get(tname, 0) + n
            total += n
        if total > 0:
            detail = " + ".join(f"{v} {k}" for k, v in counts.items())
            lines.append(f"  Particles:    {total} total ({detail})")
            # Show model info per type
            for tname, mp in self._particle_types.items():
                model_name = [k for k, v in _MEMBRANE_MODELS.items() if v == mp.model][0]
                lines.append(f"    {tname}: model={model_name}")
        else:
            lines.append("  Particles:    0")

        n_obs = len(self._obstacles)
        if n_obs > 0:
            n_circle = sum(1 for o in self._obstacles if o["shape"] == "circle")
            n_rect = sum(1 for o in self._obstacles if o["shape"] == "rect")
            n_poly = len(self._polygon_obstacles)
            lines.append(f"  Obstacles:    {n_obs} "
                         f"({n_circle} circle, {n_rect} rect, {n_poly} polygon)")

        if self._interactions:
            pairs = ", ".join(f"{k} ({v['style']})" for k, v in self._interactions.items())
            lines.append(f"  Interactions: {pairs}")

        if self._outputs:
            for out in self._outputs:
                lines.append(f"  Output:       {out['format']} every {out['interval']} "
                             f"steps -> {out['directory']}/")
        if self._thermo_interval > 0:
            lines.append(f"  Thermo:       every {self._thermo_interval} steps")

        lines.append(f"  Timestep:     {self._dt}")
        lines.append("=" * 60)
        return "\n".join(lines)

    # ══════════════════════════════════════════════════════════
    # Internal: validation
    # ══════════════════════════════════════════════════════════

    def _require_domain(self, command: str):
        if self._domain is None:
            raise RuntimeError(
                f"'{command}()' requires domain to be set first. "
                f"Call sim.domain(nx, ny) before sim.{command}().")

    def _ensure_initialized(self):
        if self._dim == 3 and self._initialized:
            return
        if not self._initialized or self._core is None:
            raise RuntimeError(
                "Simulation not initialized. Call sim.initialize() or sim.run() first.")

    def _validate_3d(self):
        """A 3D run: refuse 2D-only settings made before domain(..., dim=3)."""
        if not self._fluid_config:
            raise RuntimeError("Fluid not configured. Call sim.fluid(...).")
        checks = [
            (any(not (isinstance(t, dict) and t.get("dim") == 3) for t in self._particle_types.values()),
             "particle_type() set before domain(..., dim=3)", "particles"),
            (any(sp.get("mode") not in ("sphere3d", "capsule3d", "generate3d") for sp in self._particle_specs),
             "particle() or generate() set before domain(..., dim=3)", "particles"),
            (self._gravity != (0.0, 0.0), "gravity() before domain(..., dim=3)", "particles"),
            (self._quasi2d, "quasi2d()", "quasi2d"),
            (any(v.get("style", "morse") not in ("morse", "dem") for v in self._interactions.values()),
             "interaction() styles other than 'morse' and 'dem'", "contact"),
        ]
        for bad, name, feature in checks:
            if bad:
                raise not_in_3d(name, feature)
        for v in self._interactions.values():
            if v.get("friction_model", "cundall_strack") not in ("cundall_strack", "kinetic"):
                raise ValueError("friction_model must be 'cundall_strack' or 'kinetic'")
        fc = self._fluid_config
        if not fc.get("dim3") and (fc.get("collision") == "mrt" or fc.get("type") == "none"
                                   or "inlet_density" in fc or "mrt_lambda" in fc):
            raise RuntimeError("fluid() was set for 2D; call it again after domain(..., dim=3)")
        for ob in self._obstacles:
            if "cx" in ob or "x0" in ob or ob["shape"] == "polygon":
                raise RuntimeError("obstacle() was called before domain(..., dim=3); call it after")

    def _validate_config(self):
        """Check that all required configuration is present."""
        if self._domain is None:
            raise RuntimeError("Domain not set. Call sim.domain(nx, ny).")

        # Fluid is required unless "none"
        if not self._fluid_config:
            raise RuntimeError("Fluid not configured. Call sim.fluid(...).")

        # A 3D thickness only acts in quasi-2D: without the mode the run would
        # silently be plain 2D. quasi2d(..., enabled=False) is an explicit choice.
        if not self._quasi2d:
            for tname, mp in self._particle_types.items():
                q = getattr(mp, "q2d", None)
                if q is not None and (q.thickness > 0 or q.film_model == 1):
                    raise ValueError(
                        f"particle_type {tname!r} has a 3D thickness or film model, but quasi2d(gap=...) "
                        "was not called, so the run would be plain 2D. Call sim.quasi2d(gap=...), or "
                        "sim.quasi2d(gap=..., enabled=False) to run it in 2D on purpose.")

        # Check particle types referenced in specs
        for spec in self._particle_specs:
            tname = spec["type_name"]
            if tname not in self._particle_types:
                raise RuntimeError(
                    f"Particle type {tname!r} used in generate/particle "
                    f"but never defined with particle_type().")

        # Check regions referenced in specs
        for spec in self._particle_specs:
            if spec["mode"] == "generate":
                rname = spec["region"]
                if rname not in self._regions:
                    raise RuntimeError(
                        f"Region {rname!r} used in generate() "
                        f"but never defined with region().")

        # Check scalar sources reference valid types
        for src in self._scalar_sources:
            if src["type_name"] not in self._particle_types:
                raise RuntimeError(
                    f"Scalar source references unknown particle type {src['type_name']!r}.")

    # ══════════════════════════════════════════════════════════
    # Internal: build C++ simulation
    # ══════════════════════════════════════════════════════════

    def _build_params(self):
        """Create SimulationParams from stored configuration."""
        p = _sc.SimulationParams()
        p.nx = self._domain["nx"]
        p.ny = self._domain["ny"]
        p.dt = self._dt
        if self._seed is not None:
            p.rng_seed = self._seed
        for k, v in getattr(self, "_stability_config", {}).items():
            setattr(p, k, v)
        if self._quasi2d:
            q = p.quasi2d
            for k, v in self._quasi2d.items():
                setattr(q, k, v)
            p.quasi2d = q

        # Fluid parameters
        fc = self._fluid_config
        fp = p.fluid
        if fc.get("type") != "none":
            fp.tau = fc.get("tau", 0.8)
            fp.rho0 = fc.get("rho0", 1.0)
            if "inlet_velocity" in fc:
                fp.inlet_velocity = fc["inlet_velocity"]
            if "outlet_density" in fc:
                fp.outlet_density = fc["outlet_density"]
            if "inlet_density" in fc:
                fp.use_pressure_bc = True
                fp.inlet_pressure = fc["inlet_density"]
                fp.outlet_pressure = fc.get("outlet_density", 1.0)

        # Collision model
        coll = fc.get("collision", "bgk")
        if coll == "mrt":
            fp.use_mrt = True
            fp.mrt_se = fc.get("mrt_se", 1.4)
            fp.mrt_s_eps = fc.get("mrt_s_eps", 1.4)
            fp.mrt_sq = fc.get("mrt_sq", 1.4)
        if "mrt_lambda" in fc:
            fp.mrt_lambda = fc["mrt_lambda"]
        elif coll == "regularized":
            fp.collision_model = _sc.CollisionModel.REGULARIZED

        # Body force
        fp.body_force_x = self._body_force[0]
        fp.body_force_y = self._body_force[1]

        # Gravity
        fp.gravity_x = self._gravity[0]
        fp.gravity_y = self._gravity[1]
        fp.apply_gravity_to_fluid = self._gravity_target in ("fluid", "all")
        fp.apply_gravity_to_capsules = self._gravity_target in ("capsules", "all")

        # Boundary type
        if self._boundary["x"] == "periodic":
            fp.boundary_type = _sc.BoundaryType.PERIODIC
        elif self._boundary["x"] == "closed":
            fp.boundary_type = _sc.BoundaryType.CLOSED
        else:
            fp.boundary_type = _sc.BoundaryType.INLET_OUTLET

        # Periodic Y
        if self._boundary["y"] == "periodic":
            fp.periodic_y = True

        # Independent capsule recirculation in x (periodic capsules while the
        # fluid uses a non-periodic, e.g. inlet/outlet, BC).
        if self._boundary.get("capsules") == "periodic":
            fp.capsule_periodic_x = True

        # Moving walls
        if self._moving_wall_config:
            fp.top_wall_velocity = self._moving_wall_config.get("top_velocity", 0.0)
            fp.bottom_wall_velocity = self._moving_wall_config.get("bottom_velocity", 0.0)

        # Viscosity model (rheology(); untouched when never called)
        if self._rheology:
            r = self._rheology
            fp.non_newtonian_model = (_sc.NonNewtonianModel.POWER_LAW if r["model"] == "power_law"
                                      else _sc.NonNewtonianModel.CARREAU)
            fp.nn_K, fp.nn_n = r["K"], r["n"]
            fp.nn_nu_0, fp.nn_nu_inf, fp.nn_lambda = r["nu_0"], r["nu_inf"], r["lam"]
            fp.nn_tau_min, fp.nn_tau_max = r["tau_min"], r["tau_max"]

        # Viscosity contrast
        if self._viscosity_contrast_config.get("enabled"):
            fp.viscosity_contrast = True
            fp.viscosity_update_interval = self._viscosity_contrast_config.get("update_interval", 10)

        p.fluid = fp

        # Phase-1 IBM/body-force per-cell magnitude cap. The user-supplied
        # value (via sim.fluid(max_lattice_force=...)) overrides the C++
        # default (0.01) directly on the SimulationParams struct, since
        # max_lattice_force lives at the top level (not under .fluid).
        if "max_lattice_force" in self._fluid_config:
            p.max_lattice_force = self._fluid_config["max_lattice_force"]

        # IBM iterations (multi-direct forcing)
        if self._ibm_config:
            p.ibm_iterations = self._ibm_config.get("iterations", 1)

        # Coupling and runs without fluid (coupling(), fluid(type="none"))
        p.coupling_mode = _coupling_mode(self._coupling)
        p.dry_drag = float(self._coupling.get("drag", 1.0))
        p.fluid_enabled = self._fluid_config.get("type") != "none"

        # Repulsion from interactions. The engine has one contact law
        # (RepulsionParams) for every surface: when the interactions set
        # different values, the last one listed below wins, so say so.
        _seen = {}
        for pair_name in ("particle-particle", "particle-wall", "particle-obstacle"):
            inter = self._interactions.get(pair_name)
            if not inter or inter.get("style") not in ("morse", "dem"):
                continue
            for key, val in inter.items():
                if key == "style":
                    continue
                if key in _seen and _seen[key][1] != val:
                    import warnings
                    warnings.warn(
                        f"interaction '{pair_name}' sets {key}={val!r}, but "
                        f"'{_seen[key][0]}' set {key}={_seen[key][1]!r}: SoftFlow uses one "
                        f"contact law for all surfaces, so {key}={val!r} applies to all of them",
                        UserWarning, stacklevel=3)
                _seen[key] = (pair_name, val)
        rp = p.repulsion
        for pair_name in ("particle-particle", "particle-wall", "particle-obstacle"):
            if pair_name in self._interactions:
                inter = self._interactions[pair_name]
                if inter["style"] in ("morse", "dem"):
                    rp.epsilon = inter.get("epsilon", rp.epsilon)
                    rp.sigma = inter.get("sigma", rp.sigma)
                    rp.r_cut = inter.get("r_cut", rp.r_cut)
                    rp.power = inter.get("power", rp.power)
                    # DEM-style dissipative/frictional contact (Path A).
                    rp.damping_normal = inter.get("damping_normal", rp.damping_normal)
                    rp.friction_coeff = inter.get("friction_coeff", rp.friction_coeff)
                    fm = inter.get("friction_model", "cundall_strack")
                    if fm not in ("cundall_strack", "kinetic"):
                        raise ValueError("friction_model must be 'cundall_strack' or 'kinetic'")
                    rp.friction_model = 1 if fm == "cundall_strack" else 0
                    rp.static_friction_coeff = inter.get("static_friction_coeff", rp.static_friction_coeff)
                    rp.tangential_stiffness = inter.get("tangential_stiffness", rp.tangential_stiffness)
                    rp.tangential_damping = inter.get("tangential_damping", rp.tangential_damping)
        p.repulsion = rp

        # Lubrication
        lp = p.lubrication
        if self._lubrication_config.get("enabled"):
            lp.enabled = True
            _h = self._lubrication_config.get("h_threshold")
            lp.h_threshold = 1.5 if _h is None else _h
            lp.h_min = self._lubrication_config.get("h_min", 0.1)
            lp.obstacle_lubrication = self._lubrication_config.get("obstacle_lubrication", True)
        else:
            lp.enabled = False
        p.lubrication = lp

        # Adhesion
        if self._adhesion_config.get("enabled"):
            ap = p.adhesion
            ap.enabled = True
            ap.k_on = self._adhesion_config.get("k_on", 0.001)
            ap.k_off = self._adhesion_config.get("k_off", 0.01)
            ap.k_bond = self._adhesion_config.get("k_bond", 0.05)
            ap.d_bond = self._adhesion_config.get("d_bond", 2.0)
            ap.F_crit = self._adhesion_config.get("F_crit", 0.01)
            ac = self._adhesion_config
            ap.receptor_spacing = ac.get("receptor_spacing", 1.0)
            ap.max_bonds_per_receptor = ac.get("max_bonds_per_receptor", 1)
            ap.max_bonds_per_ligand = ac.get("max_bonds_per_ligand", 1)
            ap.tension_only = ac.get("tension_only", True)
            ap.obstacle_adhesion = ac.get("obstacle_adhesion", False)
            ap.obstacle_ligand_spacing = ac.get("obstacle_ligand_spacing", 2.0)
            ap.obstacle_k_on = ac.get("obstacle_k_on", -1.0)
            ap.obstacle_k_off = ac.get("obstacle_k_off", -1.0)
            ap.obstacle_k_bond = ac.get("obstacle_k_bond", -1.0)
            if ac.get("adhesive_obstacles") is not None:
                ap.adhesive_obstacles = list(ac["adhesive_obstacles"])
            ap.wall_k_off_catch = ac.get("wall_k_off_catch", -1.0)
            ap.wall_k_off_slip = ac.get("wall_k_off_slip", -1.0)
            # Wall adhesion
            ap.wall_adhesion = self._adhesion_config.get("wall_adhesion", False)
            ap.wall_k_on = self._adhesion_config.get("wall_k_on", 0.001)
            ap.wall_k_off = self._adhesion_config.get("wall_k_off", 0.01)
            ap.wall_k_bond = self._adhesion_config.get("wall_k_bond", 0.05)
            ap.wall_receptor_spacing = self._adhesion_config.get("wall_receptor_spacing", 2.0)
            # Type selectivity
            ids = self._particle_type_ids
            pairs = self._adhesion_config.get("pairs")
            if pairs is not None:
                n = max(ids.values()) + 1 if ids else 0
                mat = [[False] * n for _ in range(n)]
                for a_name, b_name in pairs:
                    i, j = ids[a_name], ids[b_name]
                    mat[i][j] = mat[j][i] = True
                ap.adhesion_matrix = mat
            wall_types = self._adhesion_config.get("wall_types")
            if wall_types is not None:
                ap.wall_types = [ids[t] for t in wall_types]
            # Catch-slip bond model
            if self._adhesion_config.get("bond_model") == "catch_slip":
                ap.use_catch_slip = True
                ap.k_off_catch = self._adhesion_config.get("k_off_catch", 0.05)
                ap.F_catch = self._adhesion_config.get("F_catch", 0.02)
                ap.k_off_slip = self._adhesion_config.get("k_off_slip", 0.001)
                ap.F_slip = self._adhesion_config.get("F_slip", 0.01)
            # Adhesion-matrix auto-fill. Phase-1 contract is "empty
            # matrix means no adhesion"; the friendly wrapper restores
            # the ergonomic default by filling an all-pairs True matrix
            # sized to the number of registered particle types when no
            # explicit matrix is provided.
            user_matrix = self._adhesion_config.get("adhesion_matrix")
            if pairs is not None:
                pass                      # matrix already built from `pairs`
            elif user_matrix is None:
                T = max(1, len(self._particle_types))
                ap.adhesion_matrix = [[True] * T for _ in range(T)]
            else:
                ap.adhesion_matrix = [list(map(bool, row))
                                       for row in user_matrix]
            p.adhesion = ap

        # Scalar transport
        if self._scalar_config.get("enabled"):
            sp = p.scalar
            sp.enabled = True
            n_sp = self._scalar_config.get("n_species", 1)
            diff_val = self._scalar_config.get("diffusivity", 0.01)
            # diffusivity is a list (one per species)
            if isinstance(diff_val, (list, tuple)):
                sp.diffusivity = list(diff_val)
            else:
                sp.diffusivity = [float(diff_val)] * n_sp
            sp.n_species = n_sp
            # inlet_concentration: concentration imposed at the left inlet BC
            # Falls back to initial_concentration if not explicitly set
            init_conc  = self._scalar_config.get("initial_concentration", 0.0)
            inlet_conc = self._scalar_config.get("inlet_concentration", None)
            if inlet_conc is None:
                inlet_conc = init_conc   # backward-compatible default
            if isinstance(inlet_conc, (list, tuple)):
                sp.inlet_concentration = [float(c) for c in inlet_conc]
            else:
                sp.inlet_concentration = [float(inlet_conc)] * n_sp
            sp.periodic_y = self._scalar_config.get("periodic_y", False)
            p.scalar = sp

        # Metrics
        if self._metrics_config:
            p.metrics_interval = self._metrics_config.get("interval", 5000)

        # Checkpoint — handled by Python run() loop, disable C++ checkpoint
        # to avoid double-saving
        p.checkpoint_interval = 0

        # Shan-Chen multiphase
        if self._fluid_phases > 1:
            sc = p.shan_chen
            sc.enabled = True
            sc.G = self._shan_chen_G
            if self._shan_chen_eos == 1:
                sc.eos_type = 1
                if self._shan_chen_cs:
                    sc.cs_a = self._shan_chen_cs.get("a", 0.25)
                    sc.cs_b = self._shan_chen_cs.get("b", 4.0)
                    sc.cs_T = self._shan_chen_cs.get("T", 0.04)
                    sc.cs_R = self._shan_chen_cs.get("R", 1.0)
            p.shan_chen = sc
            # Shan-Chen multiphase: density deviations from rho0 are expected
            # (liquid ~2x, vapor ~0.3x). Relax the checker to avoid false warnings.
            p.max_density_deviation = 10.0  # effectively disabled for multiphase

        # Output — use the first VTK output as primary
        for out in self._outputs:
            if out["format"] in ("vtk", "vtk_legacy"):
                p.output_dir = out["directory"]
                p.output_interval = out["interval"]
                p.output_format = "vtk"
                if out["format"] == "vtk_legacy":
                    p.vtk_format = "legacy"
                break
        else:
            for out in self._outputs:
                p.output_dir = out["directory"]
                p.output_interval = out["interval"]
                p.output_format = out["format"]
                break

        if not self._outputs:
            p.output_interval = 0  # disable output

        self._params = p

    def _build_simulation(self):
        """Create and initialize the C++ Simulation object."""
        p = self._params

        # Channel builder
        builder = _sc.ChannelBuilder(p.nx, p.ny)

        # Walls
        if self._boundary["y"] == "wall":
            builder.addWalls()

        # Boundary type
        if self._boundary["x"] == "periodic":
            builder.setBoundaryType(_sc.BoundaryType.PERIODIC)
        elif self._boundary["x"] == "closed":
            builder.setBoundaryType(_sc.BoundaryType.CLOSED)

        # Standard obstacles
        for obs in self._obstacles:
            if obs["shape"] == "circle":
                builder.addCirclePillar(obs["cx"], obs["cy"], obs["radius"])
            elif obs["shape"] == "rect":
                builder.addRectPillar(obs["x0"], obs["y0"], obs["x1"], obs["y1"])
            elif obs["shape"] == "polygon":
                builder.addPolygonPillar([_sc.Vec2d(x, y) for x, y in obs["vertices"]])

        # Create simulation
        self._core = _sc.Simulation(p)
        self._core.setChannelBuilder(builder)

        # Apply polygon obstacles to lattice field after builder
        # (polygons need the field to be created first, so we do this after init)

        # Add particles
        for spec in self._particle_specs:
            tname = spec["type_name"]
            mp = self._particle_types[tname]
            tid = self._particle_type_ids[tname]

            if spec["mode"] == "single":
                cx, cy = spec["center"]
                self._core.addCapsule(
                    _sc.Vec2d(cx, cy),
                    spec["radius"],
                    spec["num_nodes"],
                    mp, tid,
                )
            elif spec["mode"] == "generate":
                x0, y0, x1, y1 = self._regions[spec["region"]]

                if spec["method"] == "random":
                    self._core.addCapsuleRandom(
                        spec["count"],
                        x0, y0, x1, y1,
                        spec["rmin"], spec["rmax"],
                        spec["num_nodes"],
                        mp, tid,
                        spec.get("seed", 12345),
                        spec.get("min_gap", 1.0),
                    )
                elif spec["method"] == "hexagonal":
                    self._generate_hexagonal(spec, mp, tid, x0, y0, x1, y1)
                elif spec["method"] == "lattice":
                    self._generate_lattice(spec, mp, tid, x0, y0, x1, y1)
                elif spec["method"] in ("fill", "dense"):
                    self._generate_fill(spec, mp, tid, x0, y0, x1, y1)
                elif spec["method"] == "pour":
                    self._generate_pour(spec, mp, tid, x0, y0, x1, y1)
                else:
                    raise ValueError(f"Unknown generation method: {spec['method']!r}")

        # Enable free-surface BEFORE initialize() so empty regions are applied
        # inside initialize() after the LBM is set up
        if hasattr(self, "_free_surface_config") and self._free_surface_config.get("enabled"):
            fsc = self._free_surface_config
            self._core.enableFreeSurface(fsc["rho_atm"], fsc["threshold"])
            for reg in fsc["empty_regions"]:
                self._core.setEmptyRegion(
                    reg["x0"], reg["y0"], reg["x1"], reg["y1"]
                )
            for x0, y0, x1, y1 in self._fluid_fill_complement_2d():
                self._core.setEmptyRegion(x0, y0, x1, y1)

        # v1.2 clog monitor (before initialize: it needs the particle-free baseline)
        if self._clog_config:
            cm = _sc.ClogMonitorParams()
            for k, v in self._clog_config.items():
                setattr(cm, k, v)
            self._core.enableClogMonitor(cm)

        # Initialize the C++ simulation
        self._core.initialize()

        # Re-initialize scalar domain to initial_concentration (may differ from
        # inlet_concentration which is stored in sp.inlet_concentration for BC use)
        if self._scalar_config.get("enabled"):
            _ad = self._core.advectionDiffusion()
            if _ad is not None:
                _init = self._scalar_config.get("initial_concentration", 0.0)
                if isinstance(_init, (list, tuple)):
                    _init = float(_init[0])
                _ad.initialize(float(_init))

        # Polygon obstacles are part of the channel builder since v1.2 (the
        # builder marks their cells SOLID and registers them as obstacles).

        # Apply polygon domain (mark cells OUTSIDE polygon as SOLID)
        if self._polygon_domains:
            field = self._core.lbmSolver().field()
            for verts in self._polygon_domains:
                vec2d_verts = [_sc.Vec2d(v[0], v[1]) for v in verts]
                poly = _sc.PolygonObstacle(vec2d_verts)
                for y in range(p.ny):
                    for x in range(p.nx):
                        if not poly.contains(x, y):
                            field.setCellType(x, y, _sc.CellType.SOLID)

        # Set scalar source/sink rates (constant-rate + physics-based)
        for src in self._scalar_sources:
            tname = src["type_name"]
            tid = self._particle_type_ids[tname]
            # Constant-rate (backward-compatible)
            if src.get("release_rate", 0) > 0:
                self._core.setScalarReleaseRate(tid, src["release_rate"])
            if src.get("absorption_rate", 0) > 0:
                self._core.setScalarAbsorptionRate(tid, src["absorption_rate"])
            # Physics-based leaching (Fick, activates applyChemistry path)
            if src.get("k_leach", 0) > 0:
                self._core.setLeachingParams(tid, src["k_leach"], src.get("C_eq", 0.0))
            if src.get("M_p_initial", 0) > 0:
                self._core.setParticleMass(tid, src["M_p_initial"])
            # Langmuir adsorption/desorption
            if src.get("k_adsorb", 0) > 0 or src.get("k_desorb", 0) > 0:
                self._core.setAdsorptionParams(
                    tid,
                    src.get("k_adsorb", 0.0),
                    src.get("k_desorb", 0.0),
                    src.get("Gamma_max", 1.0),
                )

        # Set initial velocities for particles if specified
        caps = self._core.capsules()
        cap_idx = 0
        for spec in self._particle_specs:
            vx, vy = spec.get("velocity", (0.0, 0.0))
            count = spec.get("count", 1)
            if vx != 0.0 or vy != 0.0:
                for i in range(count):
                    if cap_idx + i < caps.numCapsules():
                        cap = caps[cap_idx + i]
                        for n in range(cap.numNodes()):
                            cap.setNodeVelocity(n, _sc.Vec2d(vx, vy))
            cap_idx += count

        # Print info
        print(self.info())

    def _generate_lattice(self, spec, mp, tid, x0, y0, x1, y1):
        """Generate particles on a regular lattice grid."""
        count = spec["count"]
        r = spec["rmin"]  # fixed radius for lattice
        spacing = spec.get("spacing")

        if spacing is None:
            width = x1 - x0
            height = y1 - y0
            aspect = width / max(height, 1e-10)
            ny_grid = max(1, int(math.sqrt(count / aspect)))
            nx_grid = max(1, int(math.ceil(count / ny_grid)))
            spacing_x = width / (nx_grid + 1)
            spacing_y = height / (ny_grid + 1)
        else:
            spacing_x = spacing_y = spacing
            nx_grid = max(1, int((x1 - x0) / spacing))
            ny_grid = max(1, int((y1 - y0) / spacing))

        placed = 0
        for iy in range(ny_grid):
            for ix in range(nx_grid):
                if placed >= count:
                    break
                cx = x0 + (ix + 1) * spacing_x
                cy = y0 + (iy + 1) * spacing_y
                if x0 + r < cx < x1 - r and y0 + r < cy < y1 - r:
                    self._core.addCapsule(
                        _sc.Vec2d(cx, cy), r,
                        spec["num_nodes"], mp, tid)
                    placed += 1
            if placed >= count:
                break

    def _generate_hexagonal(self, spec, mp, tid, x0, y0, x1, y1):
        """Generate particles on a hexagonal close-packed grid with jitter.

        Hexagonal packing gives ~15% higher density than square lattice.
        Odd rows are offset by half the spacing for close-packing.
        Small random jitter is added for polydisperse radii.
        """
        import random as _rnd

        count = spec["count"]
        rmin = spec["rmin"]
        rmax = spec["rmax"]
        r_avg = (rmin + rmax) / 2.0
        min_gap = spec.get("min_gap", 1.0)
        seed = spec.get("seed", 12345)
        spacing = spec.get("spacing")

        _rnd.seed(seed)

        if spacing is None:
            spacing = 2.0 * rmax + min_gap

        # Hexagonal: row spacing = spacing * sqrt(3)/2
        row_spacing = spacing * math.sqrt(3.0) / 2.0

        # Generate all candidate positions
        candidates = []
        margin = rmax + min_gap
        iy = 0
        cy = y0 + margin
        while cy < y1 - margin:
            offset = spacing / 2.0 if (iy % 2 == 1) else 0.0
            cx = x0 + margin + offset
            while cx < x1 - margin:
                candidates.append((cx, cy))
                cx += spacing
            cy += row_spacing
            iy += 1

        # Shuffle and pick 'count' positions (seeded)
        _rnd.shuffle(candidates)

        placed = 0
        placed_positions = []  # (cx, cy, r)
        for cx, cy in candidates:
            if placed >= count:
                break

            # Polydisperse radius
            r = _rnd.uniform(rmin, rmax)

            # Add small jitter (up to 20% of gap)
            jitter = min_gap * 0.2
            cx += _rnd.uniform(-jitter, jitter)
            cy += _rnd.uniform(-jitter, jitter)

            # Verify no overlap with already placed capsules (including
            # capsules from previous generate() calls)
            overlap = False
            for px, py, pr in placed_positions:
                dist = math.sqrt((cx - px)**2 + (cy - py)**2)
                if dist < r + pr + min_gap:
                    overlap = True
                    break

            # Also check existing capsules in the system
            if not overlap:
                ncaps = self._core.capsules().numCapsules()
                for c in range(ncaps):
                    cap = self._core.capsules()[c]
                    oc = cap.centroid()
                    or_ = cap.effectiveRadius()
                    dist = math.sqrt((cx - oc.x)**2 + (cy - oc.y)**2)
                    if dist < r + or_ + min_gap:
                        overlap = True
                        break

            if not overlap:
                nn = spec["num_nodes"]
                self._core.addCapsule(
                    _sc.Vec2d(cx, cy), r, nn, mp, tid)
                placed_positions.append((cx, cy, r))
                placed += 1

        print(f"Placed {placed}/{count} capsules "
              f"(hexagonal, {len(candidates)} sites available)")

    def _generate_fill(self, spec, mp, tid, x0, y0, x1, y1):
        """Deterministically fill a region with a dense, non-overlapping packing.

        This is the robust dense-packing method. Unlike ``random`` and
        ``hexagonal`` — which place candidates and then *reject* on overlap
        (the stochastic rejection, compounded by jitter, severely under-fills
        dense regions) — ``fill`` lays capsules on a regular grid whose spacing
        ``s = 2*rmax + min_gap`` guarantees the minimum surface gap *by
        construction*. No overlap test is needed, so the region packs to its
        geometric capacity every time.

        Packing (``spec["packing"]``):
          ``"hex"`` (default) — hexagonal close packing (rows offset by s/2,
              row pitch s*sqrt(3)/2); ~15 % denser than square.
          ``"square"`` — square lattice (row pitch s).

        Placement order is row-major (bottom-up), i.e. the region fills "part by
        part" from the inlet wall outward. If ``count`` exceeds the region
        capacity, the region is filled and a warning is logged; if ``count`` is
        smaller, the first ``count`` grid sites are used.

        Centres are kept at least ``rmax`` from the region edges so the membrane
        stays inside the region. For polydisperse radii the placed radius is
        ``rmin`` while the spacing uses ``rmax`` (conservative — never overlaps).
        """
        import logging
        import random as _rnd

        count = spec["count"]
        rmin = spec["rmin"]
        rmax = spec["rmax"]
        min_gap = spec.get("min_gap", 1.0)
        packing = spec.get("packing", "hex")
        # Optional seed-dependent jitter: displaces each capsule by up to
        # +-jitter (uniform) so different seeds give DISTINCT dense packings
        # (the base grid is otherwise deterministic). The base spacing already
        # carries ``min_gap`` of surface slack, so a jitter up to ``min_gap/2``
        # is absorbed by that slack and stays non-overlapping WITHOUT enlarging
        # the grid -- crucial, because enlarging the spacing would lower the
        # packing density and destroy the very contacts the clog study needs.
        jitter = min(float(spec.get("jitter", 0.0)), 0.5 * min_gap)
        spacing = spec.get("spacing") or (2.0 * rmax + min_gap)
        row_pitch = spacing * (math.sqrt(3.0) / 2.0) if packing == "hex" else spacing
        margin = rmax  # base grid; a +-jitter nudge past the seeding bound is harmless
        rng = _rnd.Random(spec.get("seed", 12345))

        # Build the full grid of valid centres (capacity), row-major.
        sites: list[tuple[float, float]] = []
        iy = 0
        cy = y0 + margin
        while cy <= y1 - margin + 1e-9:
            offset = (spacing / 2.0) if (packing == "hex" and iy % 2 == 1) else 0.0
            cx = x0 + margin + offset
            while cx <= x1 - margin + 1e-9:
                sites.append((cx, cy))
                cx += spacing
            cy += row_pitch
            iy += 1

        capacity = len(sites)
        n_place = min(count, capacity)
        for cx, cy in sites[:n_place]:
            if jitter > 0.0:
                cx += rng.uniform(-jitter, jitter)
                cy += rng.uniform(-jitter, jitter)
            self._core.addCapsule(_sc.Vec2d(cx, cy), rmin, spec["num_nodes"], mp, tid)

        if count > capacity:
            logging.getLogger("pysoftflow").warning(
                "fill: region capacity is %d capsules (%s packing, spacing=%.2f, "
                "jitter=%.2f); requested %d — placed %d (region saturated).",
                capacity, packing, spacing, jitter, count, n_place,
            )
        print(f"Placed {n_place}/{count} capsules "
              f"(fill/{packing}, jitter={jitter:.2f}, capacity {capacity})")

    def _generate_pour(self, spec, mp, tid, x0, y0, x1, y1):
        """Stack ALL requested capsules in a dense column for a gravity pour.

        Unlike ``fill`` (which caps at the region's single-layer capacity),
        ``pour`` uses the region only as the column *footprint* (its x-extent
        and floor ``y0``) and stacks hex-packed rows **upward as tall as needed**
        to hold all ``count`` capsules. Combined with ``sim.gravity(0, -g)`` the
        column then settles/flows downward — the hopper/silo "pour" used for
        granular-style filling and jamming studies.

        This guarantees every requested capsule is placed (the column simply
        grows taller), whereas ``fill`` saturates at the region area. If the
        column would rise above the domain top, only the rows that fit are
        placed and a warning is logged.
        """
        import logging

        count = spec["count"]
        rmin = spec["rmin"]
        rmax = spec["rmax"]
        min_gap = spec.get("min_gap", 1.0)
        spacing = spec.get("spacing") or (2.0 * rmax + min_gap)
        row_pitch = spacing * (math.sqrt(3.0) / 2.0)
        margin = rmax
        ny_domain = self._domain["ny"] if self._domain else y1

        # Number of columns that fit across the footprint width.
        usable_w = (x1 - x0) - 2.0 * margin
        n_cols = max(1, int(usable_w // spacing) + 1)

        placed = 0
        iy = 0
        cy = y0 + margin
        y_ceiling = ny_domain - margin
        while placed < count and cy <= y_ceiling + 1e-9:
            offset = (spacing / 2.0) if (iy % 2 == 1) else 0.0
            for ix in range(n_cols):
                if placed >= count:
                    break
                cx = x0 + margin + offset + ix * spacing
                if cx > x1 - margin + 1e-9:
                    break
                self._core.addCapsule(_sc.Vec2d(cx, cy), rmin, spec["num_nodes"], mp, tid)
                placed += 1
            cy += row_pitch
            iy += 1

        if placed < count:
            logging.getLogger("pysoftflow").warning(
                "pour: column reached the domain top after %d of %d capsules "
                "(widen the footprint or raise the domain).", placed, count,
            )
        print(f"Placed {placed}/{count} capsules "
              f"(pour, {n_cols}-wide column, {iy} rows)")

    # ══════════════════════════════════════════════════════════
    # Internal: thermo output
    # ══════════════════════════════════════════════════════════

    def _print_thermo(self, step_num: int):
        """Print LAMMPS-style thermo output."""
        caps = self._core.capsules()
        max_speed = self._core.getMaxSpeed()

        max_D = 0.0
        for c in range(caps.numCapsules()):
            D = caps[c].deformationIndex()
            if D > max_D:
                max_D = D

        line = (f"  Step {step_num:>8d} | max_speed={max_speed:.5f} | "
                f"capsules={caps.numCapsules()} | max_D={max_D:.4f}")

        # Add adhesion bond count if enabled
        if self._adhesion_config.get("enabled"):
            try:
                bonds = self._core.adhesion().getBonds()
                line += f" | bonds={len(bonds)}"
            except Exception:
                pass

        print(line)
