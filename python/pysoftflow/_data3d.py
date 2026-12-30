"""SoftFlow 3D: the data files of ``data_output()`` (the same files as in 2D).

Incremental files (appended every ``interval`` steps, flushed each time):
  trajectory.csv             one row per particle: step, particle_id, kind,
                             type_name, x, y, z, vx, vy, vz, D_xy, D_xz, D_yz,
                             R, volume, area, scalar_released, scalar_absorbed
  timeseries.csv             step, u_max, mean_ux, mass, max_D, bonds
  concentration_timeseries.csv  step, then total, mean and max per species
  bond_timeseries.csv        step, bonds, cell, wall, obstacle, mean_force,
                             max_force
End-of-run snapshots (``positions``, ``node_positions``, ``bonds``):
  positions_final.csv|.dat   id, kind, type, x, y, z, D_xy, R
  node_positions.csv|.dat    step, capsule_id, node_id, x, y, z
  bonds_final.csv|.dat       capsule, partner, kind, rest_length, force
Velocity field snapshots (``velocity_field``):
  field_XXXXXXXX.csv         x, y, z, ux, uy, uz, rho, pressure on the user's grid
Coordinates are on the user's grid, as everywhere in the 3D front end.
"""
from __future__ import annotations

import csv
import os

import numpy as np

TRAJ_COLS = ["step", "particle_id", "kind", "type_name", "x", "y", "z", "vx", "vy", "vz",
             "D_xy", "D_xz", "D_yz", "R", "volume", "area", "scalar_released", "scalar_absorbed"]
TS_COLS = ["step", "u_max", "mean_ux", "mass", "max_D", "bonds"]
BOND_COLS = ["step", "bonds", "cell", "wall", "obstacle", "mean_force", "max_force"]


class DataWriter3D:
    def __init__(self, sim, directory):
        self.sim, self.view, self.cfg = sim, sim._fluid3d, sim._data_output_config
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.files, self.writers = {}, {}
        self.nodes = []
        c = self.cfg
        if c.get("trajectory") and self.view.order:
            self._open("trajectory", TRAJ_COLS)
        if c.get("timeseries"):
            self._open("timeseries", TS_COLS)
        if self.view.scalar is not None:
            cols = ["step"]
            for k in range(self.view.scalar.numSpecies()):
                cols += [f"total_{k}", f"mean_{k}", f"max_{k}"]
            self._open("concentration_timeseries", cols)
        if sim._adhesion_config.get("enabled") and self.view.spheres is not None:
            self._open("bond_timeseries", BOND_COLS)

    def _open(self, name, cols):
        path = os.path.join(self.dir, f"{name}.csv")
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        fh = open(path, "a", newline="")
        w = csv.writer(fh)
        if new:
            w.writerow(cols)
        self.files[name], self.writers[name] = fh, (w, cols)

    def _row(self, name, d):
        w, cols = self.writers[name]
        w.writerow([d.get(c, "") for c in cols])

    # ── per particle ──────────────────────────────────────────────────────
    def _particles(self):
        v = self.view
        if not v.order:
            return []
        c, u = v.particle_array("center"), v.particle_array("velocity")
        ex = None
        if v.scalar is not None:
            from ._dim3 import scalar_report
            ex = scalar_report(v)
        out = []
        for k, ((kind, i), name) in enumerate(zip(v.order, v.type_names)):
            d = {"particle_id": k, "kind": "capsule" if kind == "c" else "sphere", "type_name": name,
                 "x": c[k, 0], "y": c[k, 1], "z": c[k, 2], "vx": u[k, 0], "vy": u[k, 1], "vz": u[k, 2]}
            if kind == "c":
                cap = v.spheres.capsule(i)
                for key, (a, b) in (("D_xy", (0, 1)), ("D_xz", (0, 2)), ("D_yz", (1, 2))):
                    d[key] = float(cap.taylorD(a, b)[0])
                vol = float(cap.volume())
                d.update(R=(3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0), volume=vol, area=float(cap.area()))
            else:
                R = float(v.spheres.sphere(i).radius)
                d.update(D_xy=0.0, D_xz=0.0, D_yz=0.0, R=R, volume=4.0 / 3.0 * np.pi * R ** 3,
                         area=4.0 * np.pi * R * R)
            if ex is not None:
                d["scalar_released"], d["scalar_absorbed"] = ex["released"][k], ex["absorbed"][k]
            else:
                d["scalar_released"] = d["scalar_absorbed"] = 0.0
            out.append(d)
        return out

    def _bonds(self):
        from ._dim3 import adhesion_bonds
        return adhesion_bonds(self.view)

    # ── every interval ────────────────────────────────────────────────────
    def write(self, step):
        v, fl = self.view, self.view.fl
        parts = self._particles() if ("trajectory" in self.writers or "timeseries" in self.writers) else []
        if "trajectory" in self.writers:
            for d in parts:
                self._row("trajectory", dict(d, step=step))
        if "timeseries" in self.writers:
            u = fl.velocity()
            speed = np.sqrt((u * u).sum(axis=0))
            fluid = fl._solid == 0 if fl._solid is not None else np.ones(speed.shape, bool)
            caps = [max(d["D_xy"], d["D_xz"], d["D_yz"]) for d in parts if d["kind"] == "capsule"]
            nb = len(self._bonds()) if self.sim._adhesion_config.get("enabled") else 0
            self._row("timeseries", {"step": step, "u_max": float(speed.max()), "mean_ux": float(u[0][fluid].mean()),
                                     "mass": float(fl.total_mass()), "max_D": max(caps) if caps else 0.0,
                                     "bonds": nb})
        if "concentration_timeseries" in self.writers:
            d = {"step": step}
            fluid = v.solid() == 0
            for k in range(v.scalar.numSpecies()):
                C = v.concentration(k)
                d.update({f"total_{k}": float(C.sum()), f"mean_{k}": float(C[fluid].mean()),
                          f"max_{k}": float(C.max())})
            self._row("concentration_timeseries", d)
        if "bond_timeseries" in self.writers:
            b = self._bonds()
            f = np.array([x["force"] for x in b]) if b else np.zeros(0)
            self._row("bond_timeseries", {
                "step": step, "bonds": len(b), "cell": sum(x["kind"] == "cell" for x in b),
                "wall": sum(x["kind"] == "wall" for x in b), "obstacle": sum(x["kind"] == "obstacle" for x in b),
                "mean_force": float(f.mean()) if len(f) else 0.0, "max_force": float(f.max()) if len(f) else 0.0})
        for fh in self.files.values():
            fh.flush()
        if self.cfg.get("node_positions") and v.spheres is not None:
            k = 0
            for kind, i in v.order:
                if kind == "c":
                    for n, x in enumerate(v.capsule_vertices(i)):
                        self.nodes.append((step, k, n, x[0], x[1], x[2]))
                    k += 1
        if self.cfg.get("velocity_field"):
            self.write_field(step)

    def write_field(self, step):
        v = self.view
        u, r = v.velocity(), v.density()
        nz, ny, nx = r.shape
        zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        a = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel(), u[0].ravel(), u[1].ravel(), u[2].ravel(),
                             r.ravel(), r.ravel() / 3.0])
        path = os.path.join(self.dir, f"field_{step:08d}.csv")
        np.savetxt(path, a, delimiter=",", header="x,y,z,ux,uy,uz,rho,pressure", comments="",
                   fmt=["%d", "%d", "%d", "%.8e", "%.8e", "%.8e", "%.8e", "%.8e"])

    # ── end of a run ──────────────────────────────────────────────────────
    def close(self, step):
        for fh in self.files.values():
            fh.close()
        self.files.clear()
        c = self.cfg
        sep = "," if c.get("format", "csv") == "csv" else "  "
        ext = ".csv" if c.get("format", "csv") == "csv" else ".dat"
        if c.get("positions") and self.view.order:
            with open(os.path.join(self.dir, f"positions_final{ext}"), "w") as f:
                f.write(sep.join(["id", "kind", "type", "x", "y", "z", "D_xy", "R"]) + "\n")
                for d in self._particles():
                    f.write(sep.join([str(d["particle_id"]), d["kind"], d["type_name"], f"{d['x']:.6f}",
                                      f"{d['y']:.6f}", f"{d['z']:.6f}", f"{d['D_xy']:.6f}", f"{d['R']:.6f}"]) + "\n")
        if c.get("node_positions") and self.nodes:
            with open(os.path.join(self.dir, f"node_positions{ext}"), "a") as f:
                if f.tell() == 0:
                    f.write(sep.join(["step", "capsule_id", "node_id", "x", "y", "z"]) + "\n")
                for s, k, n, x, y, z in self.nodes:
                    f.write(sep.join([str(s), str(k), str(n), f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"]) + "\n")
            self.nodes = []
        if c.get("bonds") and self.sim._adhesion_config.get("enabled"):
            with open(os.path.join(self.dir, f"bonds_final{ext}"), "w") as f:
                f.write(sep.join(["capsule", "partner", "kind", "rest_length", "force"]) + "\n")
                for b in self._bonds():
                    f.write(sep.join([str(b["capsule"]), str(b["partner"]), b["kind"], f"{b['rest_length']:.6f}",
                                      f"{b['force']:.6e}"]) + "\n")
