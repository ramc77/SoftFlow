"""
High-level Pythonic wrapper around the C++ SoftFlow Simulation.

Example
-------
    from pysoftflow import Simulation

    sim = Simulation(nx=400, ny=80)
    sim.set_fluid(tau=0.8, inlet_velocity=0.02)
    sim.add_wall("both")
    sim.add_capsules(10, region=(50, 10, 350, 70), radius_range=(4, 6),
                     model="skalak", G_s=0.06, C_skalak=10.0)
    sim.enable_lubrication()
    sim.set_output(directory="results", interval=200)
    sim.initialize()
    sim.run(20000, progress=True)

The same class runs 3D when given a depth, as LAMMPS does after
``dimension 3``: the fluid calls below then act in 3D.

    sim = Simulation(nx=120, ny=40, nz=40, dim=3)   # D3Q19
    sim.set_fluid(tau=0.8, inlet_velocity=0.01, collision="trt")
    sim.add_wall("all")                               # walls in y and z: a duct
    sim.run(20000)
    ux, uy, uz = sim.fluid_velocity()                 # each (nz, ny, nx)

Particles in 3D come in later stages; their calls raise ``NotAvailableIn3D``.
"""

from __future__ import annotations

import sys
from typing import Optional, Tuple, Union, List

import numpy as np

import softflow_core as _sc

from ._dim3 import two_d_only, not_in_3d


# Membrane model name → enum mapping
_MEMBRANE_MODELS = {
    "hookean": _sc.MembraneModel.HOOKEAN,
    "neo_hookean": _sc.MembraneModel.NEO_HOOKEAN,
    "skalak": _sc.MembraneModel.SKALAK,
}

# Capsule shape name → enum mapping
_CAPSULE_SHAPES = {
    "circle":    _sc.CapsuleShape.CIRCLE,
    "ellipse":   _sc.CapsuleShape.ELLIPSE,
    "biconcave": _sc.CapsuleShape.BICONCAVE,
    "fiber":     _sc.CapsuleShape.FIBER,
}


class Simulation:
    """Pythonic facade over the C++ ``Simulation`` class."""

    def __init__(self, nx: int = 200, ny: int = 50, dx: float = 1.0, *,
                 nz: Optional[int] = None, dim: Optional[int] = None,
                 dimension: Optional[int] = None, lattice: Optional[str] = None,
                 quasi2d=None,
                 backend: str = "openmp", fallback: Optional[str] = None,
                 threads: Optional[int] = None):
        """Create a new simulation domain.

        Parameters
        ----------
        nx : int
            Lattice width (number of columns).
        ny : int
            Lattice height (number of rows).
        dx : float
            Lattice spacing (default 1.0 in lattice units).
        nz, dim : int, optional
            3D depth and dimension (``dimension`` is the same as ``dim``).
            ``dim=2`` (the default) is the v2.x behaviour; ``dim=3`` (the
            default when ``nz`` is given) runs the 3D fluid on the same calls.
        lattice : str, optional
            3D: ``"D3Q19"`` (default) or ``"D3Q27"``.
        quasi2d : float or dict, optional
            2D only: the gap thickness, or the keyword arguments of
            :meth:`enable_quasi2d`; the same as calling it.
        backend, fallback, threads :
            Where to run: ``"openmp"`` (default), ``"serial"``, and in 3D
            ``"gpu"`` or ``"kokkos"`` in a Kokkos build. See
            ``SoftFlowSimulation.backend``.
        """
        from .backends import resolve_dimension, resolve_backend, apply_backend
        if dimension is not None:
            if dim is not None and dim != dimension:
                raise ValueError("give dim or dimension, not both")
            dim = dimension
        self.dim = resolve_dimension(dim, nz)
        self._dim = self.dim
        self.backend = resolve_backend(backend, fallback)
        if self.dim == 2:
            from .backends import device_backend
            self.backend = device_backend(self.backend, fallback, "the 2D engine")
        apply_backend(self.backend, threads)
        self._initialized = False
        if self.dim == 3:
            if quasi2d is not None:
                raise not_in_3d("quasi2d", "quasi2d")
            from .setup import SoftFlowSimulation
            self._s3 = SoftFlowSimulation().domain(nx, ny, nz, dim=3, lattice=lattice)
            self._capsule_types = {}
            self._s3.backend(self.backend, fallback=fallback, threads=threads)
            self._b3 = {"x": "inlet_outlet", "y": "periodic", "z": "periodic"}
            self._fluid3 = {}
            return
        if lattice not in (None, "D2Q9", "d2q9"):
            raise ValueError("2D runs use the D2Q9 lattice; D3Q19 and D3Q27 need dim=3")
        self._params = _sc.SimulationParams()
        self._params.nx = nx
        self._params.ny = ny
        self._params.dt = dx
        self._builder = _sc.ChannelBuilder(nx, ny)
        self._capsule_specs: list[dict] = []
        self._polygon_obstacles: list = []
        self._scalar_sources: list = []
        self._initialized = False
        self._core: Optional[_sc.Simulation] = None
        if quasi2d is not None:
            if isinstance(quasi2d, dict):
                self.enable_quasi2d(**quasi2d)
            else:
                self.enable_quasi2d(float(quasi2d))

    # -- Fluid configuration --

    def set_fluid(
        self,
        viscosity: Optional[float] = None,
        density: Optional[float] = None,
        inlet_velocity: Optional[float] = None,
        outlet_density: Optional[float] = None,
        tau: Optional[float] = None,
        collision: Optional[str] = None,
    ) -> "Simulation":
        """Configure fluid parameters.

        Parameters
        ----------
        viscosity : float, optional
            Kinematic viscosity (sets tau = 3*viscosity + 0.5).
        density : float, optional
            Initial fluid density.
        inlet_velocity : float, optional
            Inlet velocity for inlet/outlet BCs.
        outlet_density : float, optional
            Outlet density for inlet/outlet BCs.
        tau : float, optional
            BGK relaxation time (overrides viscosity if both given).
        collision : str
            Collision operator: ``"bgk"`` (2D default), ``"mrt"``, or
            ``"regularized"``; in 3D also ``"trt"`` (the 3D default).
        """
        if self.dim == 3:
            kw = {k: v for k, v in dict(viscosity=viscosity, density=density,
                                        inlet_velocity=inlet_velocity,
                                        outlet_density=outlet_density, tau=tau).items()
                  if v is not None}
            self._fluid3 = dict(kw, collision=collision) if collision is not None else dict(kw)
            self._s3.fluid(**self._fluid3)
            return self
        fp = self._params.fluid
        if viscosity is not None:
            fp.tau = 3.0 * viscosity + 0.5
        if tau is not None:
            fp.tau = tau
        if density is not None:
            fp.rho0 = density
        if inlet_velocity is not None:
            fp.inlet_velocity = inlet_velocity
        if outlet_density is not None:
            fp.outlet_density = outlet_density
        if collision == "mrt":
            fp.use_mrt = True
        elif collision == "regularized":
            fp.collision_model = _sc.CollisionModel.REGULARIZED
        self._params.fluid = fp
        return self

    # -- Geometry helpers --

    def add_wall(self, which: str = "both") -> "Simulation":
        """Add solid walls (``"top"``, ``"bottom"``, or ``"both"``).

        In 3D, ``"both"`` (also ``"y"``) puts walls at the y faces, ``"z"`` at
        the z faces and ``"all"`` at both pairs, which makes a duct.
        """
        if self.dim == 3:
            axes = {"both": "y", "top": "y", "bottom": "y", "y": "y", "z": "z", "all": "yz"}
            if which not in axes:
                raise ValueError(f"3D walls: one of {tuple(axes)}, got {which!r}")
            for a in axes[which]:
                self._b3[a] = "wall"
            return self
        if which in ("both", "top", "bottom"):
            self._builder.addWalls()
        else:
            raise ValueError(f"Unknown wall specification: {which!r}")
        return self

    def add_obstacle(
        self, obstacle: Union[_sc.CircleObstacle, _sc.RectObstacle, dict]
    ) -> "Simulation":
        """Add a solid obstacle to the channel (3D: extruded through z, or a
        dict with ``type`` ``"sphere"``, ``"box"`` or ``"cylinder"`` and the
        arguments of ``SoftFlowSimulation.obstacle``)."""
        if self.dim == 3:
            if isinstance(obstacle, _sc.CircleObstacle):
                return self.add_circle_obstacle(obstacle.getCx(), obstacle.getCy(), obstacle.getRadius())
            if isinstance(obstacle, _sc.RectObstacle):
                return self.add_rect_obstacle(obstacle.getX0(), obstacle.getY0(),
                                              obstacle.getX1(), obstacle.getY1())
            if isinstance(obstacle, dict):
                d = dict(obstacle)
                t = d.pop("type", "")
                if t == "circle":
                    return self.add_circle_obstacle(d["cx"], d["cy"], d["radius"])
                if t == "rect":
                    return self.add_rect_obstacle(d["x0"], d["y0"], d["x1"], d["y1"])
                self._s3.obstacle(t, **d)
                return self
            raise TypeError(f"Unsupported obstacle type: {type(obstacle)}")
        if isinstance(obstacle, _sc.CircleObstacle):
            self._builder.addCirclePillar(
                obstacle.getCx(), obstacle.getCy(), obstacle.getRadius()
            )
        elif isinstance(obstacle, _sc.RectObstacle):
            self._builder.addRectPillar(
                obstacle.getX0(), obstacle.getY0(),
                obstacle.getX1(), obstacle.getY1()
            )
        elif isinstance(obstacle, dict):
            otype = obstacle.get("type", "")
            if otype == "circle":
                self._builder.addCirclePillar(
                    obstacle["cx"], obstacle["cy"], obstacle["radius"]
                )
            elif otype == "rect":
                self._builder.addRectPillar(
                    obstacle["x0"], obstacle["y0"],
                    obstacle["x1"], obstacle["y1"],
                )
            else:
                raise ValueError(f"Unknown obstacle type: {otype!r}")
        else:
            raise TypeError(f"Unsupported obstacle type: {type(obstacle)}")
        return self

    def add_circle_obstacle(
        self, cx: float, cy: float, radius: float
    ) -> "Simulation":
        """Shortcut: add a circular pillar (3D: a cylinder along z)."""
        if self.dim == 3:
            self._s3.obstacle("circle", center=(cx, cy), radius=radius)
            return self
        self._builder.addCirclePillar(cx, cy, radius)
        return self

    def add_rect_obstacle(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> "Simulation":
        """Shortcut: add a rectangular pillar (3D: extruded along z)."""
        if self.dim == 3:
            self._s3.obstacle("rect", p1=(x0, y0), p2=(x1, y1))
            return self
        self._builder.addRectPillar(x0, y0, x1, y1)
        return self

    def add_polygon_obstacle(self, vertices: List[Tuple[float, float]]) -> "Simulation":
        """Add a polygon obstacle defined by a list of (x, y) vertices (3D: a prism along z)."""
        if self.dim == 3:
            self._s3.obstacle("polygon", vertices=vertices)
            return self
        self._polygon_obstacles.append(vertices)
        return self

    # -- Capsule (deformable particle) placement --

    def add_capsules(
        self,
        count: int,
        region: Tuple[float, float, float, float],
        radius_range: Union[Tuple[float, float], float] = 5.0,
        num_nodes: Optional[int] = None,
        *,
        model: str = "hookean",
        k_stretch: float = 0.1,
        G_s: Optional[float] = None,
        C_skalak: float = 10.0,
        k_bend: float = 0.005,
        k_area: float = 0.5,
        k_perimeter: float = 0.1,
        gamma_visc: float = 0.01,
        use_helfrich: bool = False,
        kappa_0: float = 0.0,
        viscosity_ratio: float = 1.0,
        capsule_type: int = 0,
        shape: str = "circle",
        aspect_ratio: float = 1.0,
        indent_depth: float = 0.4,
        is_rigid: bool = False,
    ) -> "Simulation":
        """Queue capsules for random placement inside *region*.

        Parameters
        ----------
        count : int
            Number of capsules.
        region : (x0, y0, x1, y1)
            Bounding box for random placement.
        radius_range : float or (min, max)
            Fixed radius or (min_radius, max_radius).
        num_nodes : int, optional
            Nodes per capsule membrane.
        model : str
            Membrane model: ``"hookean"``, ``"neo_hookean"``, or ``"skalak"``.
        k_stretch : float
            Stretching stiffness (hookean only).
        G_s : float, optional
            Surface shear modulus (neo_hookean/skalak).
        C_skalak : float
            Skalak area dilatation parameter.
        k_bend, k_area, k_perimeter, gamma_visc
            Membrane material parameters.
        use_helfrich : bool
            Use Helfrich curvature bending.
        kappa_0 : float
            Spontaneous curvature.
        viscosity_ratio : float
            Interior/exterior viscosity ratio.
        capsule_type : int
            Type tag for analysis.

        3D: ``region`` is (x0, y0, z0, x1, y1, z1); the capsules are placed
        without overlap by ``generate()`` (random sequential addition with a
        random orientation each), with the same membrane options; the 2D
        ``gamma_visc`` damping has no 3D counterpart (use the membrane
        viscosity ``eta_membrane`` of ``particle_type``).
        """
        if self.dim == 3:
            if len(region) != 6:
                raise ValueError("3D: region is (x0, y0, z0, x1, y1, z1)")
            name = self._type3d(model, k_stretch, G_s, C_skalak, k_bend, k_area, k_perimeter, viscosity_ratio,
                                shape, aspect_ratio, is_rigid, use_helfrich, kappa_0)
            rn = f"_region{len(self._s3._regions)}"
            x0, y0, z0, x1, y1, z1 = region
            self._s3.region(rn, x=(x0, x1), y=(y0, y1), z=(z0, z1))
            rr = radius_range if isinstance(radius_range, (int, float)) else tuple(radius_range)
            self._s3.generate(name, int(count), rn, radius=rr, num_nodes=num_nodes,
                              seed=12345 + len(self._s3._particle_specs))
            return self
        if isinstance(radius_range, (int, float)):
            rmin = rmax = float(radius_range)
        else:
            rmin, rmax = radius_range

        self._capsule_specs.append(dict(
            count=count,
            region=region,
            rmin=rmin,
            rmax=rmax,
            num_nodes=num_nodes if num_nodes is not None else 0,
            model=model,
            k_stretch=k_stretch,
            G_s=G_s,
            C_skalak=C_skalak,
            k_bend=k_bend,
            k_area=k_area,
            k_perimeter=k_perimeter,
            gamma_visc=gamma_visc,
            use_helfrich=use_helfrich,
            kappa_0=kappa_0,
            viscosity_ratio=viscosity_ratio,
            capsule_type=capsule_type,
            shape=shape,
            aspect_ratio=aspect_ratio,
            indent_depth=indent_depth,
            is_rigid=is_rigid,
        ))
        return self

    def add_single_capsule(
        self,
        center: Tuple[float, float],
        radius: float,
        num_nodes: Optional[int] = None,
        *,
        model: str = "hookean",
        k_stretch: float = 0.1,
        G_s: Optional[float] = None,
        C_skalak: float = 10.0,
        k_bend: float = 0.005,
        k_area: float = 0.5,
        k_perimeter: float = 0.1,
        gamma_visc: float = 0.01,
        use_helfrich: bool = False,
        kappa_0: float = 0.0,
        viscosity_ratio: float = 1.0,
        capsule_type: int = 0,
        shape: str = "circle",
        aspect_ratio: float = 1.0,
        indent_depth: float = 0.4,
        is_rigid: bool = False,
    ) -> "Simulation":
        """Add a single capsule at an exact position (3D: center (x, y, z))."""
        if self.dim == 3:
            name = self._type3d(model, k_stretch, G_s, C_skalak, k_bend, k_area, k_perimeter, viscosity_ratio,
                                shape, aspect_ratio, is_rigid, use_helfrich, kappa_0)
            if is_rigid:
                self._s3.particle(name, center=center, radius=radius)
            else:
                self._s3.particle(name, center=center, radius=radius, num_nodes=num_nodes)
            return self
        self._capsule_specs.append(dict(
            count=1,
            center=center,
            radius=radius,
            num_nodes=num_nodes if num_nodes is not None else 0,
            model=model,
            k_stretch=k_stretch,
            G_s=G_s,
            C_skalak=C_skalak,
            k_bend=k_bend,
            k_area=k_area,
            k_perimeter=k_perimeter,
            gamma_visc=gamma_visc,
            use_helfrich=use_helfrich,
            kappa_0=kappa_0,
            viscosity_ratio=viscosity_ratio,
            capsule_type=capsule_type,
            shape=shape,
            aspect_ratio=aspect_ratio,
            indent_depth=indent_depth,
            is_rigid=is_rigid,
        ))
        return self

    # -- Output configuration --

    def set_output(
        self,
        directory: str = "output",
        format: str = "vtk",
        interval: int = 100,
    ) -> "Simulation":
        """Configure file output (3D: ``.vti`` files for ParaView)."""
        if self.dim == 3:
            if format != "vtk":
                raise ValueError("3D output is 'vtk'")
            self._s3._outputs = []
            self._s3.output("vtk", directory=directory, interval=interval)
            return self
        self._params.output_dir = directory
        self._params.output_format = format
        self._params.output_interval = interval
        return self

    # -- Optional physics modules --

    def enable_lubrication(
        self,
        h_threshold: Optional[float] = None,
        h_min: float = 0.1,
    ) -> "Simulation":
        """Enable lubrication corrections for close capsule interactions
        (``h_threshold`` default 1.5 in 2D, 1.0 in 3D; see
        ``SoftFlowSimulation.lubrication``)."""
        if self.dim == 3:
            self._s3.lubrication(enabled=True, h_threshold=h_threshold, h_min=h_min)
            return self
        if h_threshold is None:
            h_threshold = 1.5
        lp = self._params.lubrication
        lp.enabled = True
        lp.h_threshold = h_threshold
        lp.h_min = h_min
        self._params.lubrication = lp
        return self

    def enable_adhesion(
        self,
        k_on: float = 0.001,
        k_off: float = 0.01,
        k_bond: float = 0.05,
        d_bond: float = 2.0,
        F_crit: float = 0.01,
        max_bonds_per_node: int = 3,
        *,
        receptor_spacing: float = 1.0,
        max_bonds_per_receptor: int = 1,
        tension_only: bool = True,
        wall: bool = False,
        wall_k_on: Optional[float] = None,
        wall_k_off: Optional[float] = None,
        wall_ligand_spacing: float = 2.0,
        obstacles: bool = False,
        obstacle_ligand_spacing: float = 2.0,
        adhesion_matrix: Optional[list] = None,
    ) -> "Simulation":
        """Enable adhesion (Bell kinetics on receptor/ligand sites, v1.2).

        Receptors are spaced ``receptor_spacing`` apart on each membrane, so
        the bond density does not depend on the node count. ``wall`` and
        ``obstacles`` add ligand sites on the walls / obstacle surfaces.
        Without ``adhesion_matrix`` every capsule type may bond with every
        type (v1.1 silently formed no capsule-capsule bonds here).
        ``max_bonds_per_node`` is ignored since v1.2.

        3D (stage 4): receptors on each capsule, ligands on the wall faces of
        the box and on obstacle surfaces, the same options as 2D.
        """
        if self.dim == 3:
            self._s3.adhesion(enabled=True, k_on=k_on, k_off=k_off, k_bond=k_bond, d_bond=d_bond,
                              F_crit=F_crit, receptor_spacing=receptor_spacing,
                              max_bonds_per_receptor=max_bonds_per_receptor, tension_only=tension_only,
                              wall_adhesion=wall, wall_k_on=k_on if wall_k_on is None else wall_k_on,
                              wall_k_off=k_off if wall_k_off is None else wall_k_off,
                              wall_receptor_spacing=wall_ligand_spacing, obstacle_adhesion=obstacles,
                              adhesion_matrix=adhesion_matrix)
            return self
        ap = self._params.adhesion
        ap.enabled = True
        ap.k_on = k_on
        ap.k_off = k_off
        ap.k_bond = k_bond
        ap.d_bond = d_bond
        ap.F_crit = F_crit
        ap.max_bonds_per_node = max_bonds_per_node
        ap.receptor_spacing = receptor_spacing
        ap.max_bonds_per_receptor = max_bonds_per_receptor
        ap.tension_only = tension_only
        ap.wall_adhesion = wall
        ap.wall_k_on = k_on if wall_k_on is None else wall_k_on
        ap.wall_k_off = k_off if wall_k_off is None else wall_k_off
        ap.wall_receptor_spacing = wall_ligand_spacing
        ap.obstacle_adhesion = obstacles
        ap.obstacle_ligand_spacing = obstacle_ligand_spacing
        self._adhesion_matrix = adhesion_matrix
        self._params.adhesion = ap
        return self

    def set_contact(
        self,
        friction: float = 0.0,
        static_friction: Optional[float] = None,
        tangential_stiffness: Optional[float] = None,
        damping_normal: float = 0.0,
        model: str = "cundall_strack",
        epsilon: Optional[float] = None,
        r_cut: Optional[float] = None,
    ) -> "Simulation":
        """Contact law between capsules, walls and obstacles (v1.2).

        ``model="cundall_strack"`` (default) gives static friction through a
        tangential spring with contact history; ``"kinetic"`` is the v1.1
        sliding-only law.

        3D (stage 4): the same laws per unit membrane area, for capsules
        against capsules, walls, obstacles and rigid spheres (see
        docs/3d/stage4.md).
        """
        if self.dim == 3:
            if model not in ("cundall_strack", "kinetic"):
                raise ValueError("model must be 'cundall_strack' or 'kinetic'")
            kw = dict(damping_normal=damping_normal, friction_coeff=friction, friction_model=model)
            if static_friction is not None:
                kw["static_friction_coeff"] = static_friction
            if tangential_stiffness is not None:
                kw["tangential_stiffness"] = tangential_stiffness
            if epsilon is not None:
                kw["epsilon"] = epsilon
            if r_cut is not None:
                kw["r_cut"] = r_cut
            for pair in ("particle-particle", "particle-wall"):
                old = dict(self._s3._interactions.get(pair, {}))
                old.pop("style", None)
                old.update(kw)
                self._s3.interaction(pair, style="dem", **old)
            return self
        rp = self._params.repulsion
        rp.friction_coeff = friction
        rp.static_friction_coeff = -1.0 if static_friction is None else static_friction
        rp.tangential_stiffness = -1.0 if tangential_stiffness is None else tangential_stiffness
        rp.damping_normal = damping_normal
        rp.friction_model = {"cundall_strack": 1, "kinetic": 0}[model]
        if epsilon is not None:
            rp.epsilon = epsilon
        if r_cut is not None:
            rp.r_cut = r_cut
        self._params.repulsion = rp
        return self

    @two_d_only("quasi2d")
    def enable_quasi2d(self, gap: float, **kwargs) -> "Simulation":
        """Quasi-2D (Hele-Shaw) mode in one call (v2.0); keyword arguments
        are the fields of ``Quasi2DParams`` (friction_coeff, gap_inertia,
        gravity_normal, footprint_update_interval, footprint_subrows,
        keep_2d_lubrication). Particles get their 3D thickness and films in
        ``MembraneParams.q2d`` (``Quasi2DParticleParams``)."""
        q = self._params.quasi2d
        q.enabled = True
        q.gap = float(gap)
        for k, v in kwargs.items():
            if not hasattr(q, k):
                raise AttributeError(f"Quasi2DParams has no field {k!r}")
            setattr(q, k, v)
        self._params.quasi2d = q
        return self

    def set_seed(self, seed: int) -> "Simulation":
        if self.dim == 3:
            self._s3.seed(seed)
            return self
        return self._set_seed_2d(seed)

    def _set_seed_2d(self, seed: int) -> "Simulation":
        """Master random seed (every random stream derives from it)."""
        self._params.rng_seed = int(seed)
        return self

    def enable_clog_monitor(self, throat_x: float, throat_y: Tuple[float, float],
                            surfaces: Tuple[int, int] = (-1, -2), **kwargs) -> "Simulation":
        """C++ clog/passage monitor; keyword arguments are the fields of
        ``ClogMonitorParams`` (see ``SoftFlowSimulation.clog_monitor``).
        3D: the same fields, run by the 3D monitor."""
        if self.dim == 3:
            self._s3.clog_monitor(throat_x, throat_y, surfaces)
            cfg = self._s3._clog_config
            for k, v in kwargs.items():
                if k not in cfg:
                    raise AttributeError(f"ClogMonitorParams has no field {k!r}")
                cfg[k] = v
            return self
        cm = _sc.ClogMonitorParams()
        cm.throat_x = throat_x
        cm.throat_y0, cm.throat_y1 = throat_y
        cm.surface_a, cm.surface_b = surfaces
        for k, v in kwargs.items():
            if not hasattr(cm, k):
                raise AttributeError(f"ClogMonitorParams has no field {k!r}")
            setattr(cm, k, v)
        self._clog_params = cm
        return self

    def groups(self) -> dict:
        """Dimensionless groups (Re, Ma, Da, Ca, compressibility, w/d)."""
        if self.dim == 3:
            if not self._initialized:
                self.initialize()
            return self._s3.groups()
        self._ensure_initialized()
        return dict(self._core.dimensionlessGroups())

    def enable_scalar_transport(
        self,
        diffusivity: float = 0.01,
        n_species: int = 1,
        initial_concentration: float = 0.0,
    ) -> "Simulation":
        """Enable advection-diffusion scalar transport (3D: D3Q7)."""
        if self._dim == 3:
            self._s3.scalar_transport(diffusivity=diffusivity, n_species=n_species,
                                      initial_concentration=initial_concentration)
            return self
        sp = self._params.scalar
        sp.enabled = True
        sp.diffusivity = diffusivity
        sp.n_species = n_species
        sp.initial_concentration = initial_concentration
        self._params.scalar = sp
        return self

    def enable_viscosity_contrast(
        self,
        update_interval: int = 10,
    ) -> "Simulation":
        """Enable spatially varying viscosity (interior vs exterior)."""
        if self.dim == 3:
            self._s3.viscosity_contrast(update_interval=update_interval)
            return self
        fp = self._params.fluid
        fp.viscosity_contrast = True
        fp.viscosity_update_interval = update_interval
        self._params.fluid = fp
        return self

    def enable_metrics(self, interval: int = 5000) -> "Simulation":
        """Enable segregation metrics computation."""
        if self.dim == 3:
            self._s3.metrics(interval)
            return self
        self._params.metrics_interval = interval
        return self

    def set_ibm_iterations(self, iterations: Optional[int] = None, membrane_iterations: int = 0,
                           membrane_relaxation: float = 0.5,
                           capsule_retraction: Union[float, str] = 0.0) -> "Simulation":
        """Set multi-direct forcing IBM iterations and, in 3D, the
        semi-implicit membrane force (``membrane_iterations`` > 0, for stiff
        membranes) and the experimental marker retraction of capsules
        (``capsule_retraction="auto"``). See ``SoftFlowSimulation.ibm`` for the arguments. Each
        call replaces the earlier settings."""
        if self.dim == 3:
            self._s3.ibm(iterations, membrane_iterations=membrane_iterations,
                         membrane_relaxation=membrane_relaxation,
                         capsule_retraction=capsule_retraction)
            return self
        if membrane_iterations:
            raise ValueError("membrane_iterations is for 3D capsules only")
        if capsule_retraction:
            raise ValueError("capsule_retraction is for 3D capsules only")
        self._params.ibm_iterations = 2 if iterations is None else iterations
        return self

    def set_moving_wall(
        self,
        top_velocity: float = 0.0,
        bottom_velocity: float = 0.0,
    ) -> "Simulation":
        """Set moving wall velocities for Couette flow (the y walls, moving along x)."""
        if self.dim == 3:
            self._b3["y"] = "wall"
            self._s3.moving_wall(top_velocity, bottom_velocity)
            return self
        fp = self._params.fluid
        fp.top_wall_velocity = top_velocity
        fp.bottom_wall_velocity = bottom_velocity
        self._params.fluid = fp
        return self

    @two_d_only("ml_surrogate")
    def enable_ml_surrogate(
        self,
        warmup: int = 5000,
        retrain_interval: int = 2000,
        error_threshold: float = 0.05,
        hidden_size: int = 64,
        learning_rate: float = 0.001,
        training_epochs: int = 50,
        buffer_size: int = 10000,
    ) -> "Simulation":
        """Enable the ML-accelerated IBM surrogate."""
        ml = self._params.ml
        ml.enabled = True
        ml.warmup_steps = warmup
        ml.retrain_interval = retrain_interval
        ml.error_threshold = error_threshold
        ml.hidden_size = hidden_size
        ml.learning_rate = learning_rate
        ml.training_epochs = training_epochs
        ml.buffer_size = buffer_size
        self._params.ml = ml
        return self

    def enable_surface_tension(self, G: float = -5.0) -> "Simulation":
        """Enable Shan-Chen multiphase surface tension."""
        if self.dim == 3:
            self._s3.fluid_phases(2, G=G, eos="exponential")
            return self
        sc = self._params.shan_chen
        sc.enabled = True
        sc.G = G
        self._params.shan_chen = sc
        return self

    def set_periodic_x(
        self,
        body_force_x: float = 0.0,
        body_force_y: float = 0.0,
    ) -> "Simulation":
        """Use periodic boundary conditions in x-direction."""
        if self.dim == 3:
            self._b3["x"] = "periodic"
            self._s3.body_force(body_force_x, body_force_y)
            return self
        fp = self._params.fluid
        fp.boundary_type = _sc.BoundaryType.PERIODIC
        fp.body_force_x = body_force_x
        fp.body_force_y = body_force_y
        self._params.fluid = fp
        return self

    def _type3d(self, model, k_stretch, G_s, C_skalak, k_bend, k_area, k_perimeter, viscosity_ratio,
                shape, aspect_ratio, is_rigid, use_helfrich, kappa_0):
        """3D particle type for the 2D-style capsule calls (add_capsules, add_single_capsule)."""
        if use_helfrich or kappa_0:
            raise ValueError("use_helfrich and kappa_0 are the 2D bending model; in 3D set k_bend "
                             "(discrete bending of the triangulated membrane)")
        shape = {"circle": "sphere", "ellipse": "ellipsoid"}.get(shape, shape)
        if is_rigid:
            if shape == "sphere":
                name = "_sphere_rho2.0"
                if name not in self._s3._particle_types:
                    self._s3.particle_type(name, is_rigid=True, density=2.0)
                return name
            name = f"_rigid_{shape}_{aspect_ratio!r}_rho2.0"
            if name not in self._s3._particle_types:
                self._s3.particle_type(name, is_rigid=True, density=2.0, shape=shape, aspect_ratio=aspect_ratio)
            return name
        key = ("2d-style", model, float(k_stretch), None if G_s is None else float(G_s), float(C_skalak),
               float(k_bend), float(k_area), float(k_perimeter), float(viscosity_ratio), shape, repr(aspect_ratio))
        name = self._capsule_types.get(key)
        if name is None:
            name = f"_capsule{len(self._capsule_types)}"
            kw = dict(model=model, C_skalak=C_skalak, k_bend=k_bend, k_area=k_area, k_perimeter=k_perimeter,
                      shape=shape, aspect_ratio=aspect_ratio, viscosity_ratio=viscosity_ratio)
            if model == "hookean":
                kw["k_stretch"] = k_stretch
            else:
                kw["G_s"] = 0.01 if G_s is None else G_s
            self._s3.particle_type(name, **kw)
            self._capsule_types[key] = name
        return name

    def add_sphere(self, center, radius: float, *, density: float = 2.0, velocity=(0.0, 0.0, 0.0),
                   fixed: bool = False) -> "Simulation":
        """3D: a rigid sphere (immersed boundary). ``fixed=True`` holds it at
        ``velocity`` and measures the force on it. In 2D a rigid particle is
        ``add_single_capsule(..., is_rigid=True)``."""
        if self.dim != 3:
            raise ValueError("add_sphere() is for 3D; in 2D use add_single_capsule(..., is_rigid=True)")
        name = f"_sphere_rho{float(density)!r}"
        if name not in self._s3._particle_types:
            self._s3.particle_type(name, is_rigid=True, density=density)
        self._s3.particle(name, center=center, radius=radius, velocity=velocity, fixed=fixed)
        return self

    def add_capsule(self, center, radius: float, *, model: str = "neo_hookean", G_s: float = 0.01,
                    C_skalak: float = 1.0, k_bend: float = 0.0, k_area: float = 0.0,
                    k_perimeter: float = 0.0, shape: str = "sphere", aspect_ratio=1.0,
                    mesh=None, num_nodes=None, wlc_L_max_ratio: float = 2.2) -> "Simulation":
        """3D: a deformable capsule, a triangulated membrane (neo-Hookean,
        Skalak, Yeoh, or the WLC-POW spring network with ``model="wlc"``) coupled to the fluid by the immersed boundary. ``k_bend`` is
        the bending modulus, ``k_area`` holds the enclosed volume and
        ``k_perimeter`` the surface area (the 3D counterparts of the 2D
        area and perimeter). See ``SoftFlowSimulation.particle_type``. In 2D
        a capsule is ``add_single_capsule``."""
        if self.dim != 3:
            raise ValueError("add_capsule() is for 3D; in 2D use add_single_capsule()")
        key = (model, float(G_s), float(C_skalak), float(k_bend), float(k_area), float(k_perimeter),
               shape, repr(aspect_ratio), mesh, float(wlc_L_max_ratio))
        name = self._capsule_types.get(key)
        if name is None:
            name = f"_capsule{len(self._capsule_types)}"
            self._s3.particle_type(name, model=model, G_s=G_s, C_skalak=C_skalak, k_bend=k_bend,
                                   k_area=k_area, k_perimeter=k_perimeter, shape=shape,
                                   aspect_ratio=aspect_ratio, mesh=mesh, wlc_L_max_ratio=wlc_L_max_ratio)
            self._capsule_types[key] = name
        self._s3.particle(name, center=center, radius=radius, num_nodes=num_nodes)
        return self

    def capsule_deformation(self, plane: str = "xy") -> np.ndarray:
        """3D: Taylor deformation and inclination of each capsule, shape (N, 2)."""
        self._ensure_initialized()
        return self._s3.capsule_deformation(plane)

    def capsule_volumes(self) -> np.ndarray:
        """3D: enclosed volume of each capsule over its rest volume."""
        self._ensure_initialized()
        return self._s3.capsule_volumes()

    def set_gravity(self, gx: float = 0.0, gy: float = 0.0, gz: float = 0.0,
                    apply_to: str = "particles") -> "Simulation":
        """3D: gravity on the particles, (rho_p - rho_f) V_p g; with
        ``apply_to="fluid"`` or ``"all"`` also rho g on the fluid."""
        if self.dim != 3:
            raise ValueError("set_gravity() is for 3D so far; in 2D set params.fluid.gravity_x/y")
        self._s3.gravity(gx, gy, apply_to=apply_to, gz=gz)
        return self

    def particle_velocities(self) -> np.ndarray:
        """3D: sphere velocities, shape (N, 3)."""
        self._ensure_initialized()
        return self._s3.particle_velocities()

    def particle_forces(self) -> np.ndarray:
        """3D: hydrodynamic force on each sphere, shape (N, 3)."""
        self._ensure_initialized()
        return self._s3.particle_forces()

    def set_body_force(self, fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> "Simulation":
        """Uniform body force on the fluid, in 2D and 3D (``fz`` in 3D only)."""
        if self.dim == 3:
            self._s3.body_force(fx, fy, fz)
            return self
        if fz != 0.0:
            raise ValueError("set_body_force(fz=...) needs a 3D simulation")
        fp = self._params.fluid
        fp.body_force_x = fx
        fp.body_force_y = fy
        self._params.fluid = fp
        return self

    def set_rheology(self, model: str = "newtonian", **kwargs) -> "Simulation":
        """Power-law or Carreau viscosity, in 2D and 3D; see
        ``SoftFlowSimulation.rheology`` for the arguments."""
        if self.dim == 3:
            self._s3.rheology(model, **kwargs)
            return self
        from .setup import SoftFlowSimulation
        r = SoftFlowSimulation().rheology(model, **kwargs)._rheology
        fp = self._params.fluid
        if not r:
            fp.non_newtonian_model = _sc.NonNewtonianModel.NONE
        else:
            fp.non_newtonian_model = (_sc.NonNewtonianModel.POWER_LAW if r["model"] == "power_law"
                                      else _sc.NonNewtonianModel.CARREAU)
            fp.nn_K, fp.nn_n = r["K"], r["n"]
            fp.nn_nu_0, fp.nn_nu_inf, fp.nn_lambda = r["nu_0"], r["nu_inf"], r["lam"]
            fp.nn_tau_min, fp.nn_tau_max = r["tau_min"], r["tau_max"]
        self._params.fluid = fp
        return self

    def set_periodic_y(self) -> "Simulation":
        """Enable periodic boundaries in y-direction."""
        if self.dim == 3:
            self._b3["y"] = "periodic"
            return self
        fp = self._params.fluid
        fp.periodic_y = True
        self._params.fluid = fp
        return self

    def enable_checkpoint(self, interval: int = 10000) -> "Simulation":
        """Enable periodic checkpoint saving."""
        if self.dim == 3:
            self._s3.checkpoint(interval)
            return self
        self._params.checkpoint_interval = interval
        return self

    # -- Simulation lifecycle --

    def _make_membrane_params(self, spec: dict) -> _sc.MembraneParams:
        """Create MembraneParams from a capsule spec dict."""
        mp = _sc.MembraneParams()
        model = spec.get("model", "hookean")
        if model in _MEMBRANE_MODELS:
            mp.model = _MEMBRANE_MODELS[model]
        if model == "hookean":
            mp.k_stretch = spec["k_stretch"]
        else:
            mp.G_s = spec["G_s"] if spec.get("G_s") is not None else spec["k_stretch"]
            if model == "skalak":
                mp.C_skalak = spec.get("C_skalak", 10.0)
        mp.k_bend = spec["k_bend"]
        mp.k_area = spec["k_area"]
        mp.k_perimeter = spec["k_perimeter"]
        mp.gamma_visc = spec["gamma_visc"]
        if spec.get("use_helfrich"):
            mp.use_helfrich_bending = True
            mp.kappa_0 = spec.get("kappa_0", 0.0)
        mp.viscosity_ratio = spec.get("viscosity_ratio", 1.0)
        shape = spec.get("shape", "circle")
        mp.shape = _CAPSULE_SHAPES.get(shape, _sc.CapsuleShape.CIRCLE)
        mp.aspect_ratio = spec.get("aspect_ratio", 1.0)
        mp.indent_depth = spec.get("indent_depth", 0.4)
        mp.is_rigid = spec.get("is_rigid", False)
        return mp

    def initialize(self) -> "Simulation":
        """Build the C++ simulation and initialize all subsystems."""
        if self.dim == 3:
            if not self._fluid3:
                self._s3.fluid(tau=0.8)
            elif self._s3._fluid_config == {}:
                self._s3.fluid(**self._fluid3)
            self._s3.boundary(x=self._b3["x"], y=self._b3["y"], z=self._b3["z"])
            self._s3.initialize()
            self._initialized = True
            return self
        ap = self._params.adhesion
        if ap.enabled and len(ap.adhesion_matrix) == 0:
            mat = getattr(self, "_adhesion_matrix", None)
            if mat is None:
                ntypes = 1 + max([s.get("capsule_type", 0) for s in self._capsule_specs] or [0])
                mat = [[True] * ntypes for _ in range(ntypes)]
            ap.adhesion_matrix = mat
            self._params.adhesion = ap
        self._core = _sc.Simulation(self._params)
        self._core.setChannelBuilder(self._builder)

        # Register capsules
        for spec in self._capsule_specs:
            mp = self._make_membrane_params(spec)

            if "center" in spec:
                cx, cy = spec["center"]
                self._core.addCapsule(
                    _sc.Vec2d(cx, cy),
                    spec["radius"],
                    spec["num_nodes"],
                    mp,
                    spec["capsule_type"],
                )
            else:
                x0, y0, x1, y1 = spec["region"]
                self._core.addCapsuleRandom(
                    spec["count"],
                    x0, y0, x1, y1,
                    spec["rmin"], spec["rmax"],
                    spec["num_nodes"],
                    mp,
                    spec["capsule_type"],
                )

        if getattr(self, "_clog_params", None) is not None:
            self._core.enableClogMonitor(self._clog_params)
        self._core.initialize()

        # Apply polygon obstacles
        if self._polygon_obstacles:
            field = self._core.lbmSolver().field()
            nx, ny = self._params.nx, self._params.ny
            for verts in self._polygon_obstacles:
                vec2d_verts = [_sc.Vec2d(v[0], v[1]) for v in verts]
                poly = _sc.PolygonObstacle(vec2d_verts)
                for y in range(ny):
                    for x in range(nx):
                        if poly.contains(x, y):
                            field.setCellType(x, y, _sc.CellType.SOLID)

        # Set scalar source/sink rates
        for src in self._scalar_sources:
            self._core.setScalarReleaseRate(src["type_id"], src["release_rate"])
            self._core.setScalarAbsorptionRate(src["type_id"], src["absorption_rate"])

        self._initialized = True
        return self

    def step(self) -> None:
        """Advance one timestep."""
        self._ensure_initialized()
        if self.dim == 3:
            self._s3.step()
            return
        self._core.step()

    def run(self, num_steps: int, progress: bool = True) -> None:
        """Run *num_steps* timesteps."""
        if self.dim == 3:
            if not self._initialized:
                self.initialize()
            from . import _dim3
            chunks = 100 if progress else 1
            done = 0
            for k in range(chunks):
                n = (num_steps * (k + 1)) // chunks - done
                if n:
                    _dim3.run(self._s3, n)
                    done += n
                if progress:
                    sys.stderr.write(f"\r  step {self._s3.current_step:>8d}  ({100.0 * done / num_steps:5.1f}%)")
                    sys.stderr.flush()
            if progress:
                sys.stderr.write("\n")
            return
        self._ensure_initialized()

        if not progress:
            self._core.run(num_steps)
            return

        report_every = max(1, num_steps // 100)
        for i in range(num_steps):
            self._core.step()
            if (i + 1) % report_every == 0 or (i + 1) == num_steps:
                pct = 100.0 * (i + 1) / num_steps
                sys.stderr.write(
                    f"\r  step {self._core.currentStep():>8d}  "
                    f"({pct:5.1f}%)"
                )
                sys.stderr.flush()
        sys.stderr.write("\n")

    # -- Data access --

    @property
    def current_step(self) -> int:
        self._ensure_initialized()
        if self.dim == 3:
            return self._s3.current_step
        return self._core.currentStep()

    def particle_positions(self) -> np.ndarray:
        """Return capsule centroids as an (N, 2) numpy array ((N, 3) sphere centres in 3D)."""
        self._ensure_initialized()
        if self.dim == 3:
            return self._s3.particle_positions()
        cs = self._core.capsules()
        n = cs.numCapsules()
        out = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            c = cs[i].centroid()
            out[i, 0] = c.x
            out[i, 1] = c.y
        return out

    def fluid_density(self) -> np.ndarray:
        """Return the fluid density field as a (ny, nx) numpy array view
        ((nz, ny, nx) copy in 3D)."""
        self._ensure_initialized()
        if self.dim == 3:
            return self._s3.fluid_density()
        return np.asarray(self._core.field().density())

    def fluid_velocity(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ux, uy) fluid velocity fields as numpy array views
        ((ux, uy, uz), each (nz, ny, nx), in 3D)."""
        self._ensure_initialized()
        if self.dim == 3:
            return tuple(self._s3.fluid_velocity())
        field = self._core.field()
        return np.asarray(field.velocity_x()), np.asarray(field.velocity_y())

    def get_segregation_results(self):
        """Get latest segregation metrics results."""
        self._ensure_initialized()
        if self.dim == 3:
            return self._s3.get_segregation_results()
        return self._core.lastSegregationResults()

    def get_concentration(self, species: int = 0) -> np.ndarray:
        """Get scalar concentration field as numpy array; 3D: shape (nz, ny, nx)."""
        self._ensure_initialized()
        if self._dim == 3:
            return self._s3.get_concentration(species)
        ad = self._core.advectionDiffusion()
        return np.asarray(ad.concentration(species))

    def save_checkpoint(self, path: str) -> None:
        """Save simulation state to file."""
        if self.dim == 3:
            self._s3.save_checkpoint(path)
            return
        self._ensure_initialized()
        self._core.saveCheckpoint(path)

    def load_checkpoint(self, path: str) -> None:
        """Load simulation state from checkpoint (3D: after the same setup)."""
        if self.dim == 3:
            if not self._initialized:
                self.initialize()
            self._s3.restart(path)
            return
        self._ensure_initialized()
        self._core.loadCheckpoint(path)

    @property
    @two_d_only("engine2d")
    def core(self) -> _sc.Simulation:
        """Direct access to the underlying C++ ``Simulation`` object."""
        self._ensure_initialized()
        return self._core

    @property
    @two_d_only("engine2d")
    def params(self) -> _sc.SimulationParams:
        return self._params

    @property
    def nx(self) -> int:
        return self._s3.nx if self.dim == 3 else self._params.nx

    @property
    def ny(self) -> int:
        return self._s3.ny if self.dim == 3 else self._params.ny

    @property
    def nz(self) -> int:
        return self._s3.nz if self.dim == 3 else 1

    def _ensure_initialized(self) -> None:
        if self.dim == 3 and self._initialized:
            return
        if not self._initialized or self._core is None:
            raise RuntimeError(
                "Simulation has not been initialized. Call .initialize() first."
            )
