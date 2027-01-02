"""Internal: how SoftFlowSimulation runs when ``domain(..., dim=3)``.

The user-facing commands are the same in 2D and 3D, as in LAMMPS, where
``dimension 3`` switches every command to its 3D form:

    sim = SoftFlowSimulation()
    sim.domain(120, 40, 40, dim=3)
    sim.boundary(x="inlet_outlet", y="wall", z="wall")
    sim.fluid(tau=0.8, inlet_velocity=0.01, collision="trt")
    sim.rheology("power_law", K=0.05, n=0.7)
    sim.obstacle("sphere", center=(40, 20, 20), radius=6)
    sim.output("vtk", directory="out", interval=1000)
    sim.run(20000)

This module holds what is specific to 3D: turning the stored commands into
the shared lattice Boltzmann fluid (``_lbfluid.LBFluid``), rasterising 3D
obstacles, the 3D output and the console lines. Commands that have no 3D
version yet raise :class:`NotAvailableIn3D`, which names the plan stage
that brings them.
"""
from __future__ import annotations

import functools
import os
from typing import Optional, Sequence

import numpy as np


class NotAvailableIn3D(NotImplementedError):
    """A command or feature that SoftFlow has in 2D but not yet in 3D."""


# Which stage of the SoftFlow 3D plan brings each missing feature.
_STAGES = {
    "particles": "this particle command is 2D only so far; 3D particles are placed with "
                 "particle() or generate() in a region()",
    "engine2d": "this returns an object of the 2D engine; in 3D use fluid_velocity(), fluid_density(), "
                "particle_positions() and the other getters",
    "capsules": "3D capsules take shape='sphere', 'ellipsoid' or 'rbc', or particle_type(mesh='file.obj')",
    "membrane_law": "3D capsules have model='hookean', 'neo_hookean', 'skalak', 'yeoh' and "
                    "'wlc'",
    "contact": "3D contact has the repulsion, a normal dashpot and Coulomb friction, "
               "Cundall-Strack (default) or kinetic, for capsules against capsules, walls, "
               "obstacles and rigid spheres, and rigid spheres against each other and walls",
    "adhesion": "3D adhesion has the 2D options except bonds on obstacles given as a "
                "polygon domain or a solid mask",
    "ibm": "the 3D immersed boundary has its own setup (ibm() and particle())",
    "rigid_shapes": "3D rigid particles are spheres and ellipsoids (shape='sphere' or 'ellipsoid' with "
                    "aspect_ratio); other rigid shapes are 2D only, a deformable capsule takes "
                    "shape='rbc' or mesh='file.obj'",
    "ml_surrogate": "the ML surrogate learns the 2D engine's immersed-boundary forces; the 3D immersed "
                    "boundary computes them directly",
    "quasi2d": "quasi-2D is a 2D mode by design: it models a thin 3D gap with a 2D lattice",
    "analysis": "this analysis works on 2D capsules; for 3D capsules use capsule_deformation(), "
                "capsule_vertices() and capsule_volumes()",
}


def icosphere_level(radius: float, num_nodes=None) -> int:
    """Icosphere refinement for a capsule: edges of about one lattice unit,
    or the level whose vertex count (10 4^l + 2) is nearest num_nodes."""
    if num_nodes is not None:
        counts = [10 * 4 ** l + 2 for l in range(8)]
        return int(np.argmin([abs(c - int(num_nodes)) for c in counts]))
    level = 0
    while 1.0515 * float(radius) / 2 ** level > 1.0 and level < 7:   # level-l edge ~ 1.05 R / 2^l
        level += 1
    return level


def two_d_only(feature: str):
    """Decorator for SoftFlowSimulation commands that exist only in 2D so far.

    In a 2D run the command is called unchanged. In a 3D run it raises
    :class:`NotAvailableIn3D` with the reason and the stage that brings it.
    """
    why = _STAGES[feature]

    def deco(fn):
        name = fn.__name__

        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            if getattr(self, "_dim", 2) == 3:
                raise NotAvailableIn3D(f"{name}() is not in 3D yet: {why}. "
                                       f"2D and quasi-2D runs have it.")
            return fn(self, *args, **kwargs)
        return wrapper
    return deco


def not_in_3d(name: str, feature: str) -> NotAvailableIn3D:
    return NotAvailableIn3D(f"{name} is not in 3D yet: {_STAGES[feature]}. "
                            f"2D and quasi-2D runs have it.")


# ── 3D boundary names → per-face kinds ────────────────────────────────────

_X_KINDS = ("periodic", "inlet_outlet", "wall", "closed")
_YZ_KINDS = ("wall", "periodic")
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")


def check_boundary_3d(x: str, y: str, z: str, capsules: str) -> dict:
    if x not in _X_KINDS:
        raise ValueError(f"x boundary in 3D must be one of {_X_KINDS}, got {x!r}")
    for axis, kind in (("y", y), ("z", z)):
        if kind not in _YZ_KINDS:
            extra = " ('open' is 2D only)" if kind == "open" else ""
            raise ValueError(f"{axis} boundary in 3D must be one of {_YZ_KINDS}, got {kind!r}{extra}")
    if capsules != "follow":
        raise not_in_3d("boundary(capsules=...)", "particles")
    return {"x": "wall" if x == "closed" else x, "y": y, "z": z, "capsules": "follow"}


# ── geometry ─────────────────────────────────────────────────────────────

def _point_in_polygon(px, py, verts):
    """Even-odd ray cast, vectorised over px, py."""
    inside = np.zeros(np.shape(px), dtype=bool)
    n = len(verts)
    for i in range(n):
        x0, y0 = verts[i]
        x1, y1 = verts[(i + 1) % n]
        cond = (y0 > py) != (y1 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cond & (px < xc)
    return inside


def check_obstacle_3d(shape: str, kwargs: dict) -> dict:
    """Validate a 3D obstacle and return its stored form.

    3D shapes: ``"sphere"`` (center=(x, y, z), radius), ``"box"``
    (p1=(x0, y0, z0), p2=(x1, y1, z1)), ``"cylinder"`` (center, radius,
    axis="x"|"y"|"z", and for the default axis z, center=(cx, cy)). The 2D
    shapes ``"circle"``, ``"rect"`` and ``"polygon"`` are extruded through the
    whole depth in z, so a 2D pillar layout becomes a 3D one unchanged.
    """
    if shape == "sphere":
        c, r = kwargs.get("center"), kwargs.get("radius")
        if c is None or r is None or len(c) != 3:
            raise ValueError("sphere obstacle needs center=(x, y, z) and radius=r")
        return {"shape": "sphere", "center": tuple(map(float, c)), "radius": float(r)}
    if shape == "box":
        p1, p2 = kwargs.get("p1"), kwargs.get("p2")
        if p1 is None or p2 is None or len(p1) != 3 or len(p2) != 3:
            raise ValueError("box obstacle needs p1=(x0, y0, z0) and p2=(x1, y1, z1)")
        return {"shape": "box", "p1": tuple(map(float, p1)), "p2": tuple(map(float, p2))}
    if shape in ("cylinder", "circle"):
        axis = kwargs.get("axis", "z") if shape == "cylinder" else "z"
        if axis not in ("x", "y", "z"):
            raise ValueError("cylinder axis must be 'x', 'y' or 'z'")
        c, r = kwargs.get("center"), kwargs.get("radius")
        if c is None or r is None or len(c) != 2:
            raise ValueError(f"{shape} obstacle needs center=(a, b) across the {axis} axis and radius=r")
        return {"shape": "cylinder", "axis": axis, "center": tuple(map(float, c)), "radius": float(r)}
    if shape == "rect":
        p1, p2 = kwargs.get("p1"), kwargs.get("p2")
        if p1 is None or p2 is None:
            raise ValueError("rect obstacle requires p1=(x0,y0) and p2=(x1,y1)")
        return {"shape": "box", "p1": (float(p1[0]), float(p1[1]), -np.inf),
                "p2": (float(p2[0]), float(p2[1]), np.inf)}
    if shape == "polygon":
        v = kwargs.get("vertices")
        if v is None or len(v) < 3:
            raise ValueError("polygon obstacle requires vertices=[(x0,y0), ...] with at least 3 vertices")
        return {"shape": "prism", "vertices": [(float(a), float(b)) for a, b in v]}
    raise ValueError(f"Unknown obstacle shape {shape!r}. In 3D use 'sphere', 'box', 'cylinder', "
                     f"or the 2D shapes 'circle', 'rect', 'polygon', which are extruded in z.")


def solid_mask(nx, ny, nz, obstacles, polygon_domains, extra_mask=None) -> Optional[np.ndarray]:
    """Boolean (nz, ny, nx) mask of solid nodes; node centres at integer coordinates."""
    if not obstacles and not polygon_domains and extra_mask is None:
        return None
    z, y, x = np.meshgrid(np.arange(nz, dtype=float), np.arange(ny, dtype=float),
                          np.arange(nx, dtype=float), indexing="ij")
    m = np.zeros((nz, ny, nx), dtype=bool)
    for ob in obstacles:
        s = ob["shape"]
        if s == "sphere":
            cx, cy, cz = ob["center"]
            m |= (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= ob["radius"] ** 2
        elif s == "box":
            (x0, y0, z0), (x1, y1, z1) = ob["p1"], ob["p2"]
            m |= ((x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= min(y0, y1)) & (y <= max(y0, y1))
                  & (z >= min(z0, z1)) & (z <= max(z0, z1)))
        elif s == "cylinder":
            a, b = ob["center"]
            u, v = {"z": (x, y), "y": (x, z), "x": (y, z)}[ob["axis"]]
            m |= (u - a) ** 2 + (v - b) ** 2 <= ob["radius"] ** 2
        elif s == "prism":
            m |= _point_in_polygon(x, y, ob["vertices"])
    for verts in polygon_domains:
        m |= ~_point_in_polygon(x, y, verts)
    if extra_mask is not None:
        m |= extra_mask
    return m


# ── build and run ────────────────────────────────────────────────────────

class Fluid3DView:
    """The 3D fluid seen on the user's grid, laid out as in 2D.

    In the 2D engine a wall is a layer of solid nodes: ``domain(nx, ny)`` with
    y walls has fluid rows 1 to ny - 2 and the bounce-back walls half a node
    inside the first and last rows. The 3D front end keeps that layout, so a
    script means the same channel in 2D and 3D: on each wall axis the solid
    layers are left out of the lattice (whose own walls sit half a node
    outside its first and last layers) and added back as zeros in the
    returned arrays. Coordinates (obstacles, profiles, flux planes) are on
    the user's grid.
    """

    def __init__(self, fl, shape, pad):
        self.fl, self.shape, self.pad = fl, shape, pad   # shape (nz, ny, nx), pad (pz, py, px)
        self.spheres = None                              # SphereSuspension when there are particles
        self.driver = None                               # MPISuspension under MPI (steps the particles)
        self.order = []                                  # ("s" | "c", index) per particle()
        self.scalar = None                               # Scalar3D when scalar_transport() is on
        self.scalar_src = ([], [], [])                   # capsule types, sphere types, sources
        self.type_names = []                             # particle type per entry of order
        nz, ny, nx = shape
        pz, py, px = pad
        self.inner = (slice(pz, nz - pz), slice(py, ny - py), slice(px, nx - px))

    def _full(self, a, comps=1):
        out = np.zeros(((comps,) if comps > 1 else ()) + self.shape)
        out[(slice(None),) * (comps > 1) + self.inner] = a
        return out

    def velocity(self):
        return self._full(self.fl.velocity(), 3)

    def density(self):
        return self._full(self.fl.density())

    def shear_rate(self):
        return self._full(self.fl.shear_rate())

    def relaxation_time(self):
        return self._full(self.fl.relaxation_time())

    def solid(self):
        s = np.ones(self.shape)
        s[self.inner] = 0.0 if self.fl._solid is None else self.fl._solid
        return s

    def step(self):
        self.run(1)

    def run(self, n: int):
        if self.scalar is not None:
            if self.spheres is not None:
                ct, st, src = self.scalar_src
                self.scalar.runSuspension(self.spheres, int(n), ct, st, src)
            else:
                self.scalar.runFluid(self.fl.core, int(n))
        elif self.driver is not None:
            self.driver.run(int(n))
        elif self.spheres is not None:
            self.spheres.run(int(n))
        else:
            self.fl.run(int(n))

    def concentration(self, species: int = 0) -> np.ndarray:
        """Concentration on the user's grid, shape (nz, ny, nx); zero in wall layers."""
        if self.scalar is None:
            raise RuntimeError("scalar transport is off; call scalar_transport() before run()")
        if not 0 <= int(species) < self.scalar.numSpecies():
            raise IndexError(f"species {species}: this run has {self.scalar.numSpecies()}")
        return self._full(self.scalar.concentration(int(species)))

    def sphere_array(self, what: str) -> np.ndarray:
        """Per-sphere vectors, shape (N, 3); centres on the user's grid."""
        if self.spheres is None:
            return np.zeros((0, 3))
        out = np.array([getattr(self.spheres.sphere(i), what) for i in range(self.spheres.numSpheres())],
                       dtype=float).reshape(-1, 3)
        if what == "center":
            out += np.array(self.pad[::-1], dtype=float)
        return out

    def capsule_vertices(self, i: int) -> np.ndarray:
        x = np.array(self.spheres.capsule(i).positions, dtype=float).reshape(-1, 3)
        return x + np.array(self.pad[::-1], dtype=float)

    def capsule_velocity(self, i: int) -> np.ndarray:
        """Mean velocity of capsule i's vertices (they move with the fluid)."""
        x = self.spheres.capsule(i).positions
        return np.array([self.spheres.interpolateVelocity(v) for v in x], dtype=float).mean(axis=0)

    def particle_array(self, what: str) -> np.ndarray:
        """Per particle (spheres and capsules in the order placed), shape (N, 3)."""
        out = []
        for kind, i in self.order:
            if kind == "s":
                v = np.array(getattr(self.spheres.sphere(i), what), dtype=float)
                out.append(v + np.array(self.pad[::-1], dtype=float) if what == "center" else v)
            elif what == "center":
                out.append(np.array(self.spheres.capsule(i).centroid(), dtype=float)
                           + np.array(self.pad[::-1], dtype=float))
            elif what == "velocity":
                out.append(self.capsule_velocity(i))
            elif what == "force":     # a free capsule: the fluid force balances the membrane, net zero
                out.append(np.zeros(3))
            else:                     # omega: the vertices' mean rotation about the centroid
                x = self.capsule_vertices(i) - out_c(self, i)
                u = np.array([self.spheres.interpolateVelocity(v) for v in self.spheres.capsule(i).positions])
                L = np.cross(x, u).sum(axis=0)
                I = (x * x).sum() * np.eye(3) - x.T @ x
                out.append(np.linalg.solve(I, L))
        return np.array(out, dtype=float).reshape(-1, 3)

    def orientations(self) -> np.ndarray:
        """First body axis of each particle (rigid: the stretched axis;
        capsule: the longest principal axis of its vertices)."""
        out = []
        for kind, i in self.order:
            if kind == "s":
                out.append(np.array(self.spheres.sphere(i).axis[0], dtype=float))
            else:
                x = np.array(self.spheres.capsule(i).positions, dtype=float).reshape(-1, 3)
                x = x - x.mean(axis=0)
                w, v = np.linalg.eigh(x.T @ x)
                out.append(v[:, -1])
        return np.array(out, dtype=float).reshape(-1, 3)

    def write_capsules_vtp(self, path):
        """Capsule surfaces as VTK PolyData triangles, with a capsule id per vertex."""
        from ._lbfluid import _encode
        pts, tris, ids, off = [], [], [], 0
        for i in range(self.spheres.numCapsules()):
            x = self.capsule_vertices(i)
            f = np.array(self.spheres.capsule(i).faces, dtype="<i8").reshape(-1, 3)
            pts.append(x)
            tris.append(f + off)
            ids.append(np.full(len(x), float(i)))
            off += len(x)
        x = np.concatenate(pts) if pts else np.zeros((0, 3))
        f = np.concatenate(tris) if tris else np.zeros((0, 3), dtype="<i8")
        cid = np.concatenate(ids) if ids else np.zeros(0)
        lines = ['<?xml version="1.0"?>',
                 '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
                 '  <PolyData>',
                 f'    <Piece NumberOfPoints="{len(x)}" NumberOfPolys="{len(f)}">',
                 '      <PointData Scalars="capsule">',
                 f'        <DataArray type="Float64" Name="capsule" NumberOfComponents="1" '
                 f'format="binary">{_encode(cid)}</DataArray>',
                 '      </PointData>', '      <Points>',
                 f'        <DataArray type="Float64" NumberOfComponents="3" format="binary">{_encode(x)}</DataArray>',
                 '      </Points>', '      <Polys>',
                 f'        <DataArray type="Int64" Name="connectivity" format="binary">'
                 f'{_encode(f.reshape(-1).astype("<i8"))}</DataArray>',
                 f'        <DataArray type="Int64" Name="offsets" format="binary">'
                 f'{_encode(np.arange(3, 3 * len(f) + 1, 3, dtype="<i8"))}</DataArray>',
                 '      </Polys>', '    </Piece>', '  </PolyData>', '</VTKFile>', '']
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(lines))
        return path

    def write_spheres_vtp(self, path):
        """Sphere centres as VTK PolyData points with radius, velocity and force."""
        from ._lbfluid import _encode
        c = self.sphere_array("center")
        n = len(c)
        r = np.array([self.spheres.sphere(i).radius for i in range(n)]) if n else np.zeros(0)
        arrays = [("radius", 1, r), ("velocity", 3, self.sphere_array("velocity")),
                  ("force", 3, self.sphere_array("force"))]
        if n and any(self.spheres.sphere(i).is_ellipsoid for i in range(n)):   # glyph data for ParaView
            ax = np.array([self.spheres.sphere(i).axis[0] for i in range(n)], dtype=float)
            sa = np.array([self.spheres.sphere(i).semi_axes if self.spheres.sphere(i).is_ellipsoid
                           else [r[i]] * 3 for i in range(n)], dtype=float)
            arrays += [("axis", 3, ax), ("semi_axes", 3, sa)]
        lines = ['<?xml version="1.0"?>',
                 '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
                 '  <PolyData>',
                 f'    <Piece NumberOfPoints="{n}" NumberOfVerts="{n}">',
                 '      <PointData Scalars="radius" Vectors="velocity">']
        for name, comps, a in arrays:
            lines.append(f'        <DataArray type="Float64" Name="{name}" NumberOfComponents="{comps}" '
                         f'format="binary">{_encode(a)}</DataArray>')
        lines += ['      </PointData>', '      <Points>',
                  f'        <DataArray type="Float64" NumberOfComponents="3" format="binary">{_encode(c)}</DataArray>',
                  '      </Points>', '      <Verts>',
                  f'        <DataArray type="Int64" Name="connectivity" format="binary">'
                  f'{_encode(np.arange(n, dtype="<i8"))}</DataArray>',
                  f'        <DataArray type="Int64" Name="offsets" format="binary">'
                  f'{_encode(np.arange(1, n + 1, dtype="<i8"))}</DataArray>',
                  '      </Verts>', '    </Piece>', '  </PolyData>', '</VTKFile>', '']
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("\n".join(lines))
        return path

    def mass_flux(self, x: int) -> float:
        px = self.pad[2]
        if not px <= x < self.shape[2] - px:
            return 0.0
        return self.fl.mass_flux_x(int(x) - px)

    def write_vti(self, path):
        from ._lbfluid import write_vti
        arrays = [("density", 1, self.density()), ("velocity", 3, self.velocity()),
                  ("shear_rate", 1, self.shear_rate()), ("solid", 1, self.solid())]
        if not self.fl.is_root:   # under MPI every rank gathers; rank 0 writes
            return path
        return write_vti(path, arrays)


def build(sim):
    """Make the shared lattice Boltzmann fluid from a 3D SoftFlowSimulation."""
    from ._lbfluid import LBFluid
    d = sim._domain
    nx, ny, nz = d["nx"], d["ny"], d["nz"]
    b = sim._boundary
    pad = tuple(1 if b[a] == "wall" else 0 for a in ("z", "y", "x"))
    inner = (nz - 2 * pad[0], ny - 2 * pad[1], nx - 2 * pad[2])
    if min(inner) < 1:
        raise ValueError("each wall axis needs at least 3 nodes (two wall layers and one fluid layer)")
    fc = sim._fluid_config
    fl = LBFluid(inner[2], inner[1], inner[0], tau=fc.get("tau", 0.8), lattice=sim._lattice,
                 collision=fc.get("collision", "trt"), density=fc.get("rho0", 1.0),
                 backend=sim._backend, fallback=sim._backend_fallback, threads=sim._threads,
                 mpi=getattr(sim, "_mpi", False))
    if "trt_lambda" in fc:
        fl._p.trt_lambda = float(fc["trt_lambda"])
    if fc.get("collision") == "mrt":
        fl.mrt(lam=fc.get("mrt_lambda", 3.0 / 16.0))
    fl.boundary(x=b["x"], y=b["y"], z=b["z"])
    fx, fy, fz = sim._body_force3
    fl.body_force(fx, fy, fz)
    fl.gravity(*getattr(sim, "_gravity3_fluid", (0.0, 0.0, 0.0)))
    if "inlet_density" in fc and b["x"] != "inlet_outlet":
        raise ValueError("fluid(inlet_density=...) needs boundary(x='inlet_outlet')")
    if b["x"] == "inlet_outlet":
        if "inlet_density" in fc:
            if sim._inlet_profile is not None:
                raise ValueError("a density inlet takes no inlet velocity profile")
            fl.inlet(inlet_density=fc["inlet_density"], outlet_density=fc.get("outlet_density", 1.0))
        else:
            u = fc.get("inlet_velocity", 0.0)
            u = (float(u), 0.0, 0.0) if np.isscalar(u) else tuple(map(float, u))
            prof = sim._inlet_profile
            if prof is not None:
                prof = prof[:, pad[0]:nz - pad[0], pad[1]:ny - pad[1]]
            fl.inlet(u, profile=prof, outlet_density=fc.get("outlet_density", 1.0))
    for face, vel in sim._wall_velocities.items():
        fl.wall_velocity(face, vel)
    if sim._rheology:
        r = dict(sim._rheology)
        fl.rheology(r.pop("model"), **r)
    mask = solid_mask(nx, ny, nz, sim._obstacles, sim._polygon_domains, sim._solid_mask)
    view = Fluid3DView(fl, (nz, ny, nx), pad)
    if mask is not None:
        fl.solid(mask[view.inner])
    if sim._fluid_phases > 1:
        cs = sim._shan_chen_cs or {}
        fl.shan_chen(sim._shan_chen_G, eos="carnahan_starling" if sim._shan_chen_eos == 1 else "exponential",
                     rho0=1.0, a=cs.get("a", 1.0), b=cs.get("b", 4.0), T=cs.get("T", 0.06), R=cs.get("R", 1.0))
    fsc = getattr(sim, "_free_surface_config", None)
    if fsc and fsc.get("enabled"):
        empty = np.zeros((nz, ny, nx), bool)
        for r in fsc["empty_regions"]:
            z0, z1 = r.get("z0", 0), r.get("z1", nz - 1)
            empty[max(z0, 0):z1 + 1, max(r["y0"], 0):r["y1"] + 1, max(r["x0"], 0):r["x1"] + 1] = True
        if sim._fluid_fill_mode == "region":   # fluid_fill(): liquid only in the region
            rx0, ry0, rz0, rx1, ry1, rz1 = sim._regions[sim._fluid_fill_region]
            zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
            inside = (xx >= rx0) & (xx < rx1) & (yy >= ry0) & (yy < ry1) & (zz >= rz0) & (zz < rz1)
            empty |= ~inside
        if mask is not None:
            empty &= ~mask
        fl.free_surface(empty[view.inner], rho_atm=fsc["rho_atm"], threshold=fsc["threshold"])
    rho_init = getattr(sim, "_initial_density3", None)
    gf = getattr(sim, "_gravity3_fluid", (0.0, 0.0, 0.0))
    if rho_init is not None:
        if callable(rho_init):
            zz, yy, xx = np.meshgrid(np.arange(nz, dtype=float), np.arange(ny, dtype=float),
                                     np.arange(nx, dtype=float), indexing="ij")
            rho_init = rho_init(xx, yy, zz)
        rho_init = np.asarray(rho_init, dtype=float)
        if rho_init.shape != (nz, ny, nx):
            raise ValueError(f"initial_density: need shape (nz, ny, nx) = {(nz, ny, nx)}")
        r = rho_init[view.inner]
        if not (np.isfinite(r).all() and (r > 0).all()):
            raise ValueError("initial_density: densities must be finite and > 0 in the fluid")
        fl.initial(density=r)
    elif any(gf):
        # start at rest in the hydrostatic profile rho ~ exp(g . x / cs^2) along
        # the walled axes (the lattice's own steady state), mean density rho0
        nzi, nyi, nxi = inner
        zz, yy, xx = np.meshgrid(np.arange(nzi), np.arange(nyi), np.arange(nxi), indexing="ij")
        phi = np.zeros(inner)
        for g, c, axis in ((gf[0], xx, "x"), (gf[1], yy, "y"), (gf[2], zz, "z")):
            if g and b[axis] != "periodic":
                phi += 3.0 * g * (c - c.mean())
        if phi.any():
            rho = np.exp(phi)
            fluid = np.ones(inner, bool) if mask is None else ~mask[view.inner].astype(bool)
            rho *= fc.get("rho0", 1.0) / rho[fluid].mean()
            fl.initial(density=rho)
    core = fl.core   # build the C++ object and set the initial state now
    specs = expand_specs(sim, mask, pad)
    fluid_on = sim._fluid_config.get("type") != "none"
    mpi = getattr(sim, "_mpi", False)
    if mpi and (not fluid_on or sim._scalar_config.get("enabled")):
        raise NotImplementedError("under MPI, scalars and runs without a fluid run on one process so far")
    if specs or not fluid_on:   # without a fluid the suspension steps (and skips the fluid)
        import softflow_core as sc
        sp = sc.SphereParams()
        if sim._ibm_config:
            if "iterations" in sim._ibm_config:
                sp.iterations = sim._ibm_config["iterations"]
            sp.membrane_iterations = sim._ibm_config.get("membrane_iterations", 0)
            sp.membrane_relaxation = sim._ibm_config.get("membrane_relaxation", 0.5)
            sp.capsule_retraction = sim._ibm_config.get("capsule_retraction", 0.0)
        sp.gravity = list(sim._gravity3)
        if mpi:   # every rank keeps all particles; the fluid is split (docs/3d/mpi.md)
            view.driver = getattr(sc, "MPISuspension_" + fl.lattice)(core, sp)
            sus = view.driver.suspension()
        else:
            sus = getattr(sc, "SphereSuspension_" + fl.lattice)(core, sp)
        off = np.array(pad[::-1], dtype=float)      # user grid -> lattice: subtract wall layers
        for spec in specs:
            t = sim._particle_types[spec["type_name"]]
            view.type_names.append(spec["type_name"])
            if spec["mode"] == "capsule3d":
                vc = bool(sim._viscosity_contrast_config.get("enabled"))
                view.order.append(("c", sus.addCapsule(capsule_mesh(sc, t, spec, off),
                                                       membrane_params(sc, t, vc))))
                continue
            s = sc.RigidSphere()
            s.center = list(np.array(spec["center"]) - off)
            s.radius = spec["radius"]
            ax = t.get("axes", (1.0, 1.0, 1.0))
            if ax != (1.0, 1.0, 1.0):   # an ellipsoid with the volume of the sphere of this radius
                k = spec["radius"] / (ax[0] * ax[1] * ax[2]) ** (1.0 / 3.0)
                s.semi_axes = [k * ax[0], k * ax[1], k * ax[2]]
            if spec.get("rotation") is not None:
                s.orientation = quaternion(spec["rotation"])
            s.velocity = list(spec["velocity"])
            s.density = t["density"]
            s.fixed = spec["fixed"]
            view.order.append(("s", sus.addSphere(s)))
        from .setup import _coupling_mode
        sus.setCoupling(_coupling_mode(sim._coupling), float(sim._coupling.get("drag", 1.0)))
        sus.setFluidEnabled(fluid_on)
        sus.setContact(contact_params(sc, sim._interactions))
        sus.setLubrication(lubrication_params(sc, sim._lubrication_config))
        acfg = sim._adhesion_config
        if acfg.get("enabled"):
            types = [sim._particle_type_ids[spec["type_name"]] for spec in specs if spec["mode"] == "capsule3d"]
            sus.setAdhesion(adhesion_params(sc, acfg, getattr(sim, "_seed", None), sim._particle_type_ids), types)
            if acfg.get("obstacle_adhesion") and sim._obstacles:
                which = acfg.get("adhesive_obstacles")
                idx = range(len(sim._obstacles)) if which is None else which
                solid = mask[view.inner] if mask is not None else None
                pts = []
                for k in idx:
                    if not 0 <= int(k) < len(sim._obstacles):
                        raise ValueError(f"adhesive_obstacles: no obstacle {k}")
                    ob = sim._obstacles[int(k)]
                    own = solid_mask(nx, ny, nz, [ob], [])[view.inner]
                    seed = (getattr(sim, "_seed", None) or 12345) + 7919 * int(k)
                    p = obstacle_ligands(own, solid, float(acfg.get("obstacle_ligand_spacing", 2.0)), seed=seed,
                                         normal=shape_normal(ob, off))
                    pts.extend(p.tolist())
                if pts:
                    sus.addAdhesionLigands(pts)
        if sim._viscosity_contrast_config.get("enabled"):
            sus.setViscosityUpdateInterval(int(sim._viscosity_contrast_config.get("update_interval", 10)))
        view.spheres = sus
    if sim._scalar_config.get("enabled"):
        build_scalar(sim, view)
    return view


def _per_species(v, n, what):
    v = list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v] * n
    if len(v) != n:
        raise ValueError(f"scalar_transport: {what} needs {n} values (one per species)")
    return [float(a) for a in v]


def build_scalar(sim, view):
    """D3Q7 scalar transport on the fluid's lattice, and the particle sources."""
    import softflow_core as sc
    cfg, b = sim._scalar_config, sim._boundary
    if cfg.get("periodic_y") and b["y"] != "periodic":
        raise ValueError("scalar_transport(periodic_y=True): in 3D the scalar uses the fluid's boundaries; "
                         "make y periodic with boundary(y='periodic')")
    n = int(cfg.get("n_species", 1))
    if n < 1:
        raise ValueError("scalar_transport: n_species must be >= 1")
    D = _per_species(cfg.get("diffusivity", 0.01), n, "diffusivity")
    if any(d <= 0.0 for d in D):
        raise ValueError("scalar_transport: diffusivity must be > 0")
    c0 = cfg.get("initial_concentration", 0.0)
    cin = cfg.get("inlet_concentration")
    p = sc.ScalarParams3D()
    p.n_species = n
    p.diffusivity = D
    p.inlet_concentration = _per_species(c0 if cin is None else cin, n, "inlet_concentration")
    s = sc.Scalar3D(view.fl.core, p)
    c0 = _per_species(c0, n, "initial_concentration")
    s.initialize(0.0)
    lo, hi = [0, 0, 0], [int(a) - 1 for a in view.fl.core.shape]
    for k, c in enumerate(c0):
        if c:
            s.setRegion(lo, hi, c, k)
    view.scalar = s
    build_sources(sim, view)


def build_sources(sim, view):
    """One ScalarSource3D per particle type that has scalar_source(), by particle."""
    import softflow_core as sc
    ids, srcs = {}, []
    for d in sim._scalar_sources:
        if d["type_name"] not in sim._particle_types:
            raise ValueError(f"scalar_source: no particle type {d['type_name']!r}")
        q = sc.ScalarSource3D()
        for k in ("release_rate", "absorption_rate", "k_leach", "C_eq", "M_p_initial", "k_adsorb",
                  "k_desorb", "Gamma_max"):
            setattr(q, k, float(d[k]))
        if q.Gamma_max <= 0.0:
            raise ValueError("scalar_source: Gamma_max must be > 0")
        ids[d["type_name"]] = len(srcs)
        srcs.append(q)
    if srcs and view.spheres is not None:
        ct = [-1] * view.spheres.numCapsules()
        st = [-1] * view.spheres.numSpheres()
        for name, (kind, i) in zip(view.type_names, view.order):
            (ct if kind == "c" else st)[i] = ids.get(name, -1)
        view.scalar_src = (ct, st, srcs)
    else:
        view.scalar_src = ([], [], [])


def scalar_report(view) -> dict:
    """Per particle (in particle() order): released, absorbed, reservoir left, adsorbed now."""
    s = view.scalar
    if s is None:
        raise RuntimeError("scalar transport is off; call scalar_transport() before run()")
    rel, ab, res, ads = s.released(), s.absorbed(), s.reservoir(), s.adsorbed()
    nc = view.spheres.numCapsules() if view.spheres is not None else 0
    out = {"released": [], "absorbed": [], "reservoir": [], "adsorbed": []}
    for kind, i in view.order:
        k = i if kind == "c" else nc + i
        for name, a in (("released", rel), ("absorbed", ab), ("reservoir", res), ("adsorbed", ads)):
            out[name].append(float(a[k]) if k < len(a) else (-1.0 if name == "reservoir" else 0.0))
    return out


def out_c(view, i):
    return np.array(view.spheres.capsule(i).centroid(), dtype=float) + np.array(view.pad[::-1], dtype=float)


def capsule_mesh(sc, t, spec, off):
    """The rest mesh of one capsule in lattice coordinates."""
    c = list(np.array(spec["center"]) - off)
    R = spec["radius"]
    if t["mesh"] is not None:
        m = sc.TriMesh.readObj(t["mesh"])
        x = np.array(m.x, dtype=float)
        x -= x.mean(axis=0)
        x *= R / np.sqrt((x * x).sum(axis=1)).max()   # scale: farthest vertex at radius
        m.x = [list(v + np.array(c)) for v in x]
        return m
    a = t["axes"]
    if a == "rbc":       # biconcave rest shape, axis along z; radius = the cell's radius
        m = sc.TriMesh.redCell(spec["level"], R, c)
    elif a == (1.0, 1.0, 1.0):
        return sc.TriMesh.icosphere(spec["level"], R, c)
    else:                # equal volume to the sphere of the given radius
        s = R / (a[0] * a[1] * a[2]) ** (1.0 / 3.0)
        m = sc.TriMesh.ellipsoid(spec["level"], [s * a[0], s * a[1], s * a[2]], c)
    rot = spec.get("rotation")
    if rot is not None:   # a random orientation from generate()
        x = np.array(m.x, dtype=float)
        cc = np.array(c, dtype=float)
        m.x = [list(v) for v in (x - cc) @ np.asarray(rot, dtype=float).T + cc]
    return m


def bounding_radius(t, R):
    """Radius of the sphere that holds a particle of this type and radius."""
    if t.get("mesh") is not None:
        return float(R)
    a = t.get("axes", (1.0, 1.0, 1.0))
    if a in ("rbc", (1.0, 1.0, 1.0)):
        return float(R)
    s = R / (a[0] * a[1] * a[2]) ** (1.0 / 3.0)
    return float(s * max(a))


def particle_volume(sc, t, R):
    if t.get("rigid") or t["axes"] == (1.0, 1.0, 1.0):   # rigid ellipsoids keep the sphere's volume
        return 4.0 / 3.0 * np.pi * R ** 3
    if t["axes"] == "rbc":
        return float(sc.TriMesh.redCell(4, float(R)).volume())
    if t.get("mesh") is not None:
        m = sc.TriMesh.readObj(t["mesh"])
        x = np.array(m.x, dtype=float)
        x -= x.mean(axis=0)
        k = R / np.sqrt((x * x).sum(axis=1)).max()
        return float(m.volume()) * k ** 3
    return 4.0 / 3.0 * np.pi * R ** 3   # ellipsoids keep the sphere's volume


def rotation_matrix(orientation) -> np.ndarray:
    """A rotation (columns: the body axes in the lab frame) from a 3x3 matrix
    or from the direction of the first body axis (the shortest turn from x)."""
    a = np.asarray(orientation, dtype=float)
    if a.shape == (3, 3):
        if not (np.allclose(a.T @ a, np.eye(3), atol=1e-6) and np.linalg.det(a) > 0):
            raise ValueError("orientation: a 3x3 matrix must be a rotation (orthonormal, det +1)")
        return a
    if a.shape != (3,) or not np.linalg.norm(a) > 0:
        raise ValueError("orientation: give the first body axis as (x, y, z) or a 3x3 rotation matrix")
    v = a / np.linalg.norm(a)
    ex = np.array([1.0, 0.0, 0.0])
    c = float(ex @ v)
    if c < -1.0 + 1e-12:   # half a turn about z
        return np.diag([-1.0, -1.0, 1.0])
    k = np.cross(ex, v)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def quaternion(R) -> list:
    """Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(1.0 + t)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return list(q / np.linalg.norm(q))


def random_rotation(rng):
    """A uniformly random rotation matrix (QR of a Gaussian matrix)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def expand_specs(sim, mask, pad):
    """The particles of a 3D run: those placed one by one, then those of
    generate(), placed without overlap (their enclosing spheres keep min_gap
    apart, also across periodic faces), clear of walls and solid nodes."""
    import softflow_core as sc
    d = sim._domain
    n = np.array([d["nx"], d["ny"], d["nz"]], dtype=float)
    per = [sim._boundary.get(ax) == "periodic" for ax in ("x", "y", "z")]
    padv = np.array(pad[::-1], dtype=float)   # wall layers per axis (x, y, z)
    out = [sp for sp in sim._particle_specs if sp.get("mode") in ("sphere3d", "capsule3d")]
    placed = [(np.array(sp["center"], dtype=float),
               bounding_radius(sim._particle_types[sp["type_name"]], sp["radius"])) for sp in out]

    def clear(c, rb, gap):
        for k in range(3):   # inside the fluid box, clear of the wall faces
            if padv[k] > 0 and not (padv[k] - 0.5 + rb + gap <= c[k] <= n[k] - padv[k] - 0.5 - rb - gap):
                return False
        for q, rq in placed:
            dd = c - q
            for k in range(3):
                if per[k]:
                    dd[k] -= n[k] * np.round(dd[k] / n[k])
            if np.linalg.norm(dd) < rb + rq + gap:
                return False
        if mask is not None:   # no solid node within rb + gap / 2 of the centre
            lo = np.maximum(np.floor(c - rb - gap).astype(int), 0)
            hi = np.minimum(np.ceil(c + rb + gap).astype(int) + 1, n.astype(int))
            z, y, x = np.meshgrid(np.arange(lo[2], hi[2]), np.arange(lo[1], hi[1]), np.arange(lo[0], hi[0]),
                                  indexing="ij")
            near = (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= (rb + 0.5 * gap + 0.5) ** 2
            if np.any(mask[z[near], y[near], x[near]]):
                return False
        return True

    for spec in sim._particle_specs:
        if spec.get("mode") != "generate3d":
            continue
        t = sim._particle_types[spec["type_name"]]
        rng = np.random.default_rng(spec["seed"])
        (x0, y0, z0), (x1, y1, z1) = spec["box"]
        lo, hi = np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)
        rmin, rmax, gap = spec["rmin"], spec["rmax"], spec["min_gap"]
        count = spec["count"]
        if count is None:   # from the volume fraction of the region
            vbox = float(np.prod(hi - lo))
            vmean = np.mean([particle_volume(sc, t, r) for r in np.linspace(rmin, rmax, 5)])
            count = int(round(spec["volume_fraction"] * vbox / vmean))
        made = 0

        def add(c, R):
            nonlocal made
            rot = random_rotation(rng) if t.get("axes", (1.0, 1.0, 1.0)) != (1.0, 1.0, 1.0) else None
            if t.get("rigid"):
                out.append({"mode": "sphere3d", "type_name": spec["type_name"], "center": tuple(c), "radius": R,
                            "velocity": spec["velocity"], "fixed": False,
                            "rotation": None if rot is None else rot.tolist()})
            else:
                out.append({"mode": "capsule3d", "type_name": spec["type_name"], "center": tuple(c), "radius": R,
                            "level": icosphere_level(R, spec["num_nodes"]),
                            "rotation": None if rot is None else rot.tolist()})
            placed.append((np.array(c, dtype=float), bounding_radius(t, R)))
            made += 1

        if spec["method"] == "random":
            tries = 0
            while made < count and tries < 2000 * max(count, 1):
                tries += 1
                R = float(rng.uniform(rmin, rmax)) if rmax > rmin else rmin
                rb = bounding_radius(t, R)
                c = lo + rng.random(3) * (hi - lo)   # centres anywhere in the region
                if clear(c, rb, gap):
                    add(c, R)
        else:   # "fill" / "dense" / "lattice" / "hexagonal": sites of an FCC ("hex") or cubic lattice
            rb = bounding_radius(t, rmax)
            jit = float(spec.get("jitter", 0.0))
            a0 = spec["spacing"] or (2.0 * rb + gap + 2.0 * jit)
            fcc = spec["method"] in ("fill", "dense", "hexagonal") and spec.get("packing", "hex") == "hex"
            a = a0 * np.sqrt(2.0) if fcc else a0    # FCC: nearest neighbours a / sqrt(2) apart
            basis = [np.zeros(3)] + ([np.array([0.5, 0.5, 0]), np.array([0.5, 0, 0.5]), np.array([0, 0.5, 0.5])]
                                     if fcc else [])
            # sites from one face of the region
            av = np.full(3, a)
            start = lo + rb + 0.5 * gap
            m = np.maximum(np.floor((hi - lo) / a).astype(int) + 1, 1)
            for ax in range(3):
                if per[ax] and lo[ax] <= 0.0 and hi[ax] >= n[ax]:
                    start[ax] = lo[ax]   # across a periodic box: the overlap check takes care of the seam
            for i in range(m[0]):
                for j in range(m[1]):
                    for k in range(m[2]):
                        for b in basis:
                            if made >= count:
                                break
                            c = start + av * (np.array([i, j, k]) + b)
                            if jit > 0:
                                c = c + rng.uniform(-jit, jit, 3)
                            if any(c[q] + rb > hi[q] + 0.5 * gap + 1e-9 for q in range(3)
                                   if not (per[q] and lo[q] <= 0.0 and hi[q] >= n[q])):
                                continue
                            R = float(rng.uniform(rmin, rmax)) if rmax > rmin else rmin
                            if clear(c, bounding_radius(t, R), gap):
                                add(c, R)
        if made < count:
            import warnings
            warnings.warn(f"generate({spec['type_name']!r}): placed {made} of {count} particles in region "
                          f"{spec['region']!r} (no more room with min_gap={gap}); use method='fill' for dense "
                          f"packings", stacklevel=2)
        spec["placed"] = made
    return out


def membrane_params(sc, t, viscosity_contrast=False):
    p = sc.MembraneParams3D()
    p.law = {"neo_hookean": sc.MembraneLaw3D.NEO_HOOKEAN, "skalak": sc.MembraneLaw3D.SKALAK,
             "yeoh": sc.MembraneLaw3D.YEOH, "wlc": sc.MembraneLaw3D.SPRING_NETWORK,
             "hookean": sc.MembraneLaw3D.HOOKEAN}[t["law"]]
    p.eta_m = float(t.get("eta_m", 0.0))
    p.x0 = t.get("x0", 1.0 / 2.2)
    p.Gs, p.C, p.kb, p.kA, p.kV = t["Gs"], t["C"], t["kb"], t["kA"], t["kV"]
    p.viscosity_ratio = t["viscosity_ratio"] if viscosity_contrast else 1.0   # as in 2D
    p.density = t["density"]
    return p


def contact_params(sc, interactions):
    """3D contact from interaction(): a repulsive pressure per membrane area."""
    c = sc.ContactParams3D()
    if not interactions:
        return c
    pp = interactions.get("particle-particle") or next(iter(interactions.values()))
    c.enabled = True
    c.pairs = "particle-particle" in interactions
    c.walls = "particle-wall" in interactions or "particle-obstacle" in interactions
    c.epsilon = float(pp.get("epsilon", 1e-3))
    c.sigma = float(pp.get("sigma", 1.0))
    c.r_cut = float(pp.get("r_cut", 1.5))
    c.power = int(pp.get("power", 4))
    if pp.get("style", "morse") == "dem":
        # per unit membrane area in 3D (the 2D values are per node); the
        # friction law defaults to Cundall-Strack, as in 2D
        c.damping_normal = float(pp.get("damping_normal", 0.0))
        c.friction_coeff = float(pp.get("friction_coeff", 0.0))
        fm = pp.get("friction_model", "cundall_strack")
        if fm not in ("cundall_strack", "kinetic"):
            raise ValueError("friction_model must be 'cundall_strack' or 'kinetic'")
        c.friction_model = 1 if fm == "cundall_strack" else 0
        if pp.get("static_friction_coeff") is not None:
            c.static_friction_coeff = float(pp["static_friction_coeff"])
        if pp.get("tangential_stiffness") is not None:
            c.tangential_stiffness = float(pp["tangential_stiffness"])
        c.tangential_damping = float(pp.get("tangential_damping", 0.0))
        c.slip_regularization = float(pp.get("slip_regularization", 1.0))
    return c


def lubrication_params(sc, cfg):
    lp = sc.LubricationParams3D()
    if not cfg.get("enabled"):
        return lp
    lp.enabled = True
    if cfg.get("h_threshold") is not None:
        lp.h_c = float(cfg["h_threshold"])
    lp.h_min = float(cfg.get("h_min", 0.1))
    if cfg.get("xi_max") is not None:
        lp.xi_max = float(cfg["xi_max"])
    if not lp.h_c > lp.h_min > 0.0:
        raise ValueError("lubrication needs h_threshold > h_min > 0")
    return lp


def adhesion_params(sc, cfg, seed, type_ids=None):
    a = sc.AdhesionParams3D()
    if not cfg.get("enabled"):
        return a
    a.enabled = True
    for k in ("k_on", "k_off", "k_bond", "d_bond", "F_crit", "receptor_spacing", "k_off_catch", "F_catch",
              "k_off_slip", "F_slip", "wall_k_on", "wall_k_off", "wall_k_bond"):
        if cfg.get(k) is not None:
            setattr(a, k, float(cfg[k]))
    a.wall_ligand_spacing = float(cfg.get("wall_receptor_spacing", 2.0))
    a.tension_only = bool(cfg.get("tension_only", True))
    a.wall_adhesion = bool(cfg.get("wall_adhesion", False))
    bm = cfg.get("bond_model", "bell")
    if bm not in ("bell", "catch_slip"):
        raise ValueError("bond_model must be 'bell' or 'catch_slip'")
    a.use_catch_slip = bm == "catch_slip"
    for k in ("wall_k_off_catch", "wall_k_off_slip", "obstacle_k_on", "obstacle_k_off", "obstacle_k_bond"):
        if cfg.get(k) is not None:
            setattr(a, k, float(cfg[k]))
    a.obstacle_adhesion = bool(cfg.get("obstacle_adhesion", False))
    a.max_bonds_per_receptor = int(cfg.get("max_bonds_per_receptor", 1))
    a.max_bonds_per_ligand = int(cfg.get("max_bonds_per_ligand", 1))
    if a.max_bonds_per_receptor < 1 or a.max_bonds_per_ligand < 1:
        raise ValueError("max_bonds_per_receptor and max_bonds_per_ligand must be >= 1")
    ids = type_ids or {}
    pairs, mat = cfg.get("pairs"), cfg.get("adhesion_matrix")
    if pairs is not None:                 # the listed type pairs only, as in 2D
        nt = max(ids.values()) + 1 if ids else 0
        m = [[0] * nt for _ in range(nt)]
        for an, bn in pairs:
            if an not in ids or bn not in ids:
                raise ValueError(f"adhesion pairs: unknown particle type in {(an, bn)!r}")
            m[ids[an]][ids[bn]] = m[ids[bn]][ids[an]] = 1
        a.pair_allowed = m
    elif mat is not None:                 # by type id, as in 2D
        a.pair_allowed = [[int(bool(v)) for v in row] for row in mat]
    wt = cfg.get("wall_types")
    if wt is not None:
        for t in wt:
            if t not in ids:
                raise ValueError(f"adhesion wall_types: unknown particle type {t!r}")
        a.wall_types = [ids[t] for t in wt]
    if seed is not None:
        a.seed = int(seed)
    for k in ("receptor_spacing", "wall_ligand_spacing", "d_bond", "F_crit"):
        if not getattr(a, k) > 0.0:
            raise ValueError(f"adhesion {k} must be > 0")
    return a


def obstacle_ligands(own, solid, spacing, seed=12345, smooth=0, normal=None):
    """Ligand sites on the surface of one obstacle, in lattice coordinates.

    ``own`` is the obstacle's solid mask and ``solid`` all solid nodes, both
    (nz, ny, nx) over the fluid nodes. Candidates are the midpoints of the
    faces between the obstacle's nodes and fluid nodes (the surface the
    walls' distance uses). A staircase face stands for 1 / (|n_x| + |n_y| +
    |n_z|) of the true surface, n the local surface normal (from the gradient
    of the smoothed mask), so each face is kept with probability
    1 / (spacing^2 (|n_x| + |n_y| + |n_z|)): about one ligand per spacing^2 of
    surface whatever the shape's orientation (within 2.5% on spheres and
    cylinders of radius 5 to 9, exact on boxes). ``normal(points)`` gives the
    shape's own unit normals where it is known (``shape_normal``); otherwise
    they come from the mask. Seeded, so repeatable."""
    own = np.asarray(own, dtype=bool)
    solid = np.asarray(solid, dtype=bool)
    sm = own.astype(float)
    for _ in range(int(smooth)):   # box smoothing (edge values repeated)
        for ax in range(3):
            pad = np.pad(sm, [(1, 1) if a == ax else (0, 0) for a in range(3)], mode="edge")
            sl = [slice(None)] * 3
            acc = 0.0
            for k in range(3):
                sl[ax] = slice(k, k + sm.shape[ax])
                acc = acc + pad[tuple(sl)]
            sm = acc / 3.0
    gz, gy, gx = np.gradient(sm)
    rng = np.random.default_rng(seed)
    pts = []
    nz, ny, nx = own.shape
    for dz, dy, dx in ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)):
        nb = np.zeros_like(own)
        # neighbour index = node + (dz, dy, dx); faces to fluid inside the box only
        zs = slice(max(0, -dz), nz - max(0, dz)); ys = slice(max(0, -dy), ny - max(0, dy))
        xs = slice(max(0, -dx), nx - max(0, dx))
        zt = slice(max(0, dz), nz - max(0, -dz)); yt = slice(max(0, dy), ny - max(0, -dy))
        xt = slice(max(0, dx), nx - max(0, -dx))
        nb[zs, ys, xs] = ~solid[zt, yt, xt]
        face = own & nb
        k, j, i = np.nonzero(face)
        if k.size == 0:
            continue
        mid0 = np.stack([i + 0.5 * dx, j + 0.5 * dy, k + 0.5 * dz], axis=1).astype(float)
        if normal is not None:     # the shape's own normal at the face (lattice coordinates)
            g = np.asarray(normal(mid0), dtype=float)
        else:                      # from the gradient of the mask, averaged over the face's two nodes
            g = -np.stack([0.5 * (gx[k, j, i] + gx[k + dz, j + dy, i + dx]),
                           0.5 * (gy[k, j, i] + gy[k + dz, j + dy, i + dx]),
                           0.5 * (gz[k, j, i] + gz[k + dz, j + dy, i + dx])], axis=1)
        gn = np.linalg.norm(g, axis=1)
        nrm = np.where(gn[:, None] > 1e-12, g / np.maximum(gn, 1e-12)[:, None], 0.0)
        l1 = np.abs(nrm).sum(axis=1)
        l1 = np.where(l1 > 0.0, l1, 1.0)
        # expected ligands on this face; several per face when spacing < 1,
        # spread at random over the face
        lam = 1.0 / (spacing * spacing * l1)
        cnt = np.floor(lam).astype(int) + (rng.random(k.size) < lam - np.floor(lam))
        rep = np.repeat(np.arange(k.size), cnt)
        if rep.size == 0:
            continue
        mid = np.stack([i[rep] + 0.5 * dx, j[rep] + 0.5 * dy, k[rep] + 0.5 * dz], axis=1).astype(float)
        jit = rng.random((rep.size, 3)) - 0.5
        jit[:, 0 if dx else (1 if dy else 2)] = 0.0   # stay on the face
        pts.append(mid + jit)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def shape_normal(ob, off):
    """The outward normal of an obstacle at points given in lattice
    coordinates (user coordinates minus ``off``, (x, y, z)), or None."""
    sh = ob["shape"]
    o = np.asarray(off, dtype=float)
    if sh == "sphere":
        c = np.asarray(ob["center"], dtype=float) - o
        return lambda p: p - c
    if sh == "cylinder":
        ax = "xyz".index(ob["axis"])
        u, v = [a for a in range(3) if a != ax]
        a, b = ob["center"]
        def f(p):
            n = np.zeros_like(p)
            n[:, u] = p[:, u] - (a - o[u])
            n[:, v] = p[:, v] - (b - o[v])
            return n
        return f
    if sh == "box":
        lo = np.minimum(ob["p1"], ob["p2"]) - o - 0.5
        hi = np.maximum(ob["p1"], ob["p2"]) - o + 0.5
        def f(p):   # the face of the node box the point lies on
            d = np.stack([np.abs(p - lo), np.abs(p - hi)], axis=0)   # (2, N, 3)
            n = np.zeros_like(p)
            dd = d.min(axis=0)
            ax = np.argmin(dd, axis=1)
            sgn = np.where(d[1, np.arange(len(p)), ax] < d[0, np.arange(len(p)), ax], 1.0, -1.0)
            n[np.arange(len(p)), ax] = sgn
            return n
        return f
    if sh == "prism":
        V = np.asarray(ob["vertices"], dtype=float) - o[:2]
        def f(p):   # normal of the nearest polygon edge, in the xy plane
            n = np.zeros_like(p)
            best = np.full(len(p), np.inf)
            for q0, q1 in zip(V, np.roll(V, -1, axis=0)):
                e = q1 - q0
                t = np.clip(((p[:, :2] - q0) @ e) / max(e @ e, 1e-12), 0.0, 1.0)
                c = q0 + t[:, None] * e
                dist = np.linalg.norm(p[:, :2] - c, axis=1)
                upd = dist < best
                best = np.where(upd, dist, best)
                en = np.array([e[1], -e[0]])
                n[upd, 0], n[upd, 1] = en[0], en[1]
            return n   # orientation does not matter: only |n| components are used
        return f
    return None


def adhesion_bonds(view):
    sus = view.spheres
    if sus is None:
        return []
    cap_index = {}   # suspension capsule index -> the user's capsule order
    k = 0
    for kind, i in view.order:
        if kind == "c":
            cap_index[i] = k
            k += 1
    kinds = ("cell", "wall", "obstacle")
    return [{"capsule": cap_index.get(c, c), "partner": -1 if d < 0 else cap_index.get(d, d), "kind": kinds[k],
             "rest_length": L0, "force": T} for c, d, k, L0, T in sus.bonds()]


def write_outputs(sim, step: int) -> None:
    for out in sim._outputs:
        if out["interval"] > 0 and step % out["interval"] == 0:
            os.makedirs(out["directory"], exist_ok=True)
            sim._fluid3d.write_vti(os.path.join(out["directory"], f"fluid_{step:08d}.vti"))
            if sim._fluid3d.spheres is not None and sim._fluid3d.fl.is_root:
                if sim._fluid3d.spheres.numSpheres():
                    sim._fluid3d.write_spheres_vtp(os.path.join(out["directory"], f"spheres_{step:08d}.vtp"))
                if sim._fluid3d.spheres.numCapsules():
                    sim._fluid3d.write_capsules_vtp(os.path.join(out["directory"], f"capsules_{step:08d}.vtp"))


def thermo_header() -> str:
    return f"{'Step':>10} {'u_max':>12} {'<u_x>':>12} {'mass':>14}"


def thermo_line(view) -> str:
    fl = view.fl
    u = fl.velocity()
    speed = np.sqrt((u * u).sum(axis=0))
    fluid = fl._solid == 0 if fl._solid is not None else np.ones(speed.shape, bool)
    return (f"{fl.current_step:>10d} {speed.max():>12.4e} {u[0][fluid].mean():>12.4e} "
            f"{fl.total_mass():>14.6f}")


def save_checkpoint(sim, filename=None) -> str:
    """Everything that evolves: fluid, particles, contact springs, bonds, scalars."""
    import softflow_core as sc
    view = sim._fluid3d
    if filename is None:
        out_dir = sim._outputs[0]["directory"] if sim._outputs else "."
        filename = os.path.join(out_dir, f"checkpoint_{view.fl.current_step:08d}.sfck")
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    if view.fl._mpi:   # one file in the one-process format, written by rank 0
        (view.driver or view.fl.core).saveCheckpoint(filename)
        return filename
    sc.save_checkpoint_3d(filename, view.fl.core, view.spheres, view.scalar)
    mon = getattr(sim, "_clog3d", None)
    if mon is not None:
        import json
        with open(filename + ".clog.json", "w") as f:
            json.dump(mon.state_dict(), f)
    return filename


def load_checkpoint(sim, filename) -> int:
    import softflow_core as sc
    view = sim._fluid3d
    if not os.path.exists(filename):
        raise FileNotFoundError(filename)
    if view.fl._mpi:
        if view.driver is not None:
            view.driver.loadCheckpoint(filename)
            return view.fl.current_step
        return view.fl.core.loadCheckpoint(filename)
    step = sc.load_checkpoint_3d(filename, view.fl.core, view.spheres, view.scalar)
    side = filename + ".clog.json"
    if sim._clog_config and os.path.exists(side):
        import json
        from . import _monitor3d
        out_dir = sim._outputs[0]["directory"] if sim._outputs else "."
        if getattr(sim, "_clog3d", None) is None:
            cfg = dict(sim._clog_config)
            with open(side) as f:
                st = json.load(f)
            sim._clog_config["baseline_flux"] = st["q0"] or cfg["baseline_flux"]   # no second baseline run
            try:
                sim._clog3d = _monitor3d.ClogMonitor3D(sim, out_dir)
            finally:
                sim._clog_config = cfg
            sim._clog3d.load_state(st)
            sim._clog3d._drive(view)
    return step


def run(sim, num_steps: int) -> None:
    view = sim._fluid3d
    fl = view.fl
    if fl._mpi and (sim._data_output_config.get("enabled") or sim._clog_config or sim._metrics_config):
        raise NotImplementedError("under MPI, data files, the clog monitor and metrics come with the "
                                  "particles in the next part of stage 6; VTK output and checkpoints work")
    dconf = sim._data_output_config
    every_c = int(sim._checkpoint_config.get("interval", 0) or 0)
    from . import _monitor3d
    out_dir = sim._outputs[0]["directory"] if sim._outputs else "."
    if sim._clog_config and getattr(sim, "_clog3d", None) is None:
        sim._clog3d = _monitor3d.ClogMonitor3D(sim, out_dir)
    mon = getattr(sim, "_clog3d", None) if sim._clog_config else None
    every_m = int(sim._metrics_config.get("interval", 0) or 0) if sim._metrics_config else 0
    stab = None
    if sim._stability_config:
        if getattr(sim, "_stab3d", None) is None:
            sim._stab3d = _monitor3d.Stability3D(sim)
        stab = sim._stab3d
    every_s = 100 if stab is not None else 0
    data = None
    if dconf.get("enabled"):
        from ._data3d import DataWriter3D
        every_d = int(dconf.get("interval", 0) or sim._thermo_interval or max(1, int(num_steps) // 20))
        d = dconf.get("directory") or (sim._outputs[0]["directory"] if sim._outputs else ".")
        data = DataWriter3D(sim, d)
    every = [o["interval"] for o in sim._outputs if o["interval"] > 0]
    stops = sorted(set(every + ([sim._thermo_interval] if sim._thermo_interval > 0 else [])
                       + ([every_d] if data is not None else []) + ([every_c] if every_c > 0 else [])
                       + ([mon.p["interval"]] if mon is not None else []) + ([every_m] if every_m > 0 else [])
                       + ([every_s] if every_s > 0 else [])))
    root = fl.is_root
    if sim._thermo_interval > 0 and fl.current_step == 0:
        line = thermo_line(view)   # collective under MPI
        if root:
            print(thermo_header())
            print(line)
    if fl.current_step == 0:
        write_outputs(sim, 0)
    end = fl.current_step + int(num_steps)
    try:
        while fl.current_step < end:
            now = fl.current_step
            nxt = end
            for k in stops:
                nxt = min(nxt, (now // k + 1) * k)
            view.run(nxt - now)
            s = fl.current_step
            if sim._thermo_interval > 0 and s % sim._thermo_interval == 0:
                line = thermo_line(view)
                if root:
                    print(line)
            write_outputs(sim, s)
            if data is not None and s % every_d == 0:
                data.write(s)
            if stab is not None and s % every_s == 0:
                stab.check(s)
            if mon is not None:
                mon.update(s, view)
            if every_m > 0 and s % every_m == 0:
                sim._metrics3d_last = r = _monitor3d.segregation_metrics(sim)
                os.makedirs(out_dir, exist_ok=True)
                _monitor3d.write_metrics(os.path.join(out_dir, f"metrics_{s}.csv"), r, s)
            if every_c > 0 and s % every_c == 0:
                save_checkpoint(sim)
    finally:
        if data is not None:
            data.close(fl.current_step)
        if mon is not None and mon.files:
            for f in mon.files.values():
                f.flush()


def info_lines(sim) -> list:
    d, b, fc = sim._domain, sim._boundary, sim._fluid_config
    lines = [f"  Domain: {d['nx']} x {d['ny']} x {d['nz']} (3D, {sim._lattice})",
             f"  Boundaries: x={b['x']}, y={b['y']}, z={b['z']}",
             f"  Fluid: tau={fc.get('tau', 0.8)}, collision={fc.get('collision', 'trt')}, "
             f"rho0={fc.get('rho0', 1.0)}"]
    if sim._rheology:
        lines.append(f"  Rheology: {sim._rheology['model']}")
    if any(sim._body_force3):
        lines.append(f"  Body force: {sim._body_force3}")
    if sim._obstacles:
        lines.append(f"  Obstacles: {len(sim._obstacles)}")
    n = sum(1 for sp in sim._particle_specs if sp.get("mode") == "sphere3d")
    if n:
        lines.append(f"  Rigid spheres: {n}")
    n = sum(1 for sp in sim._particle_specs if sp.get("mode") == "capsule3d")
    if n:
        lines.append(f"  Capsules: {n}")
    return lines


def as_vec3(v: Sequence[float], what: str):
    v = tuple(float(a) for a in v)
    if len(v) == 2:
        v = v + (0.0,)
    if len(v) != 3:
        raise ValueError(f"{what} needs 2 or 3 components")
    return v
