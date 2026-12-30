"""SoftFlow 3D: monitoring commands (groups, metrics, stability, warmup, clogs).

The same commands as in 2D, with the same definitions, on the 3D front end.
Coordinates are on the user's grid (walls at 0.5 and n - 1.5 on a walled
axis, as in 2D).

groups()        dimensionless groups of the running set-up (as 2D, with the
                throat flux taken over the aperture area).
metrics()       segregation metrics every N steps, written to
                metrics_<step>.csv: lateral distribution across the
                wall-normal axis (y if y is walled, else z), margination and
                separation efficiency (15% of H next to each wall), mixing
                entropy, cell-free layer from the membrane, deformation per
                type, velocity profiles, g(r) with 3D shells, bonded clusters.
stability()     Mach and compressibility warnings; on the first non-finite
                value a checkpoint and failure_dump_<step>.txt, then an error.
warmup()        zero driving, then a linear ramp of the body force and inlet.
clog_monitor()  throat flux, passages, arches spanning two surfaces (contact
                within contact_tol or a cell-cell bond), clog events with the
                2D state machine and declogging pulses; the 2D output files.
"""
from __future__ import annotations

import json
import math
import os
import warnings

import numpy as np


# ── helpers ────────────────────────────────────────────────────────────────

def _fluid_mask(view):
    return view.solid() == 0


def _particles(view, sim):
    """(kind, index in suspension, user order id, type name, type id, radius) per particle."""
    out = []
    for k, ((kind, i), name) in enumerate(zip(view.order, view.type_names)):
        if kind == "s":
            R = float(view.spheres.sphere(i).radius)
        else:
            R = (3.0 * float(view.spheres.capsule(i).volume()) / (4.0 * np.pi)) ** (1.0 / 3.0)
        out.append((kind, i, k, name, int(sim._particle_type_ids.get(name, 0)), R))
    return out


def _wall_axis(sim):
    b = sim._boundary
    if b["y"] == "wall":
        return 1
    if b["z"] == "wall":
        return 2
    return None


def _taylor(view, kind, i, ax):
    if kind != "c":
        return 0.0
    return float(view.spheres.capsule(i).taylorD(0, ax)[0])


# ── groups ─────────────────────────────────────────────────────────────────

def groups(sim) -> dict:
    view = sim._fluid3d
    fc = sim._fluid_config
    tau, rho0 = fc.get("tau", 0.8), fc.get("rho0", 1.0)
    g = {}
    g["nu"] = (tau - 0.5) / 3.0
    g["mu"] = g["nu"] * rho0
    u = view.velocity()
    fluid = _fluid_mask(view)
    g["U_channel"] = float(u[0][fluid].mean()) if fluid.any() else 0.0
    g["Ma_max"] = float(np.sqrt((u * u).sum(axis=0)).max() * np.sqrt(3.0))
    F = float(np.linalg.norm(sim._body_force3))
    G = float(np.linalg.norm(getattr(sim, "_gravity3_fluid", (0.0, 0.0, 0.0))))
    g["compressibility"] = 3.0 * (F + rho0 * G) * sim._domain["nx"] / rho0
    parts = _particles(view, sim) if view.spheres is not None else []
    g["d_particle"] = float(np.mean([2.0 * p[5] for p in parts])) if parts else 0.0
    g["U_throat"] = 0.0
    g["w_over_d"] = g["w_over_d_eff"] = 0.0
    mon = getattr(sim, "_clog3d", None)
    cfg = sim._clog_config
    if cfg:
        ix = int(round(cfg["throat_x"])) % sim._domain["nx"]
        y0, y1, z0, z1 = _aperture(sim, cfg)
        plane = u[0][:, :, ix]
        g["U_throat"] = float(np.abs(plane).max())
        w = cfg["throat_y1"] - cfg["throat_y0"]
        if g["d_particle"] > 0:
            g["w_over_d"] = w / g["d_particle"]
            g["w_over_d_eff"] = w / (g["d_particle"] + _r_cut(sim))
        if g["U_throat"] < 1e-9 and mon is not None and mon.q0 > 0.0:
            g["U_throat"] = mon.q0 / max(1.0, (y1 - y0 + 1) * (z1 - z0 + 1))
    U = g["U_throat"] if g["U_throat"] > 0 else g["U_channel"]
    g["Re_channel"] = g["U_channel"] * g["d_particle"] / g["nu"] if g["nu"] > 0 else 0.0
    g["Re_throat"] = g["U_throat"] * g["d_particle"] / g["nu"] if g["nu"] > 0 else 0.0
    gs = [t.get("Gs", 0.0) for n, t in sim._particle_types.items()
          if not t.get("rigid") and any(p[3] == n for p in parts)]
    gs = [x for x in gs if x]
    g["Ca"] = g["mu"] * U * 0.5 * g["d_particle"] / float(np.mean(gs)) if gs else 0.0
    ad = sim._adhesion_config
    g["Da"] = ad.get("k_on", 0.001) * g["d_particle"] / U if (ad.get("enabled") and U > 1e-9) else 0.0
    g["bell_ratio"] = g["mu"] * U / ad["F_crit"] if (ad.get("enabled") and ad.get("F_crit", 0) > 0) else 0.0
    return g


# ── segregation metrics ────────────────────────────────────────────────────

class SegregationResults3D:
    """The 2D SegregationResults fields, computed in 3D."""

    def __init__(self):
        self.lateral_distribution, self.margination_parameter, self.separation_efficiency = [], [], []
        self.mixing_entropy = self.cfl_bottom = self.cfl_top = 0.0
        self.num_clusters, self.mean_cluster_size, self.max_cluster_size = 0, 0.0, 0
        self.mean_deformation, self.std_deformation, self.velocity_profile = [], [], []
        self.rdf_r, self.rdf_g = [], []

    def as_dict(self):
        return dict(self.__dict__)


def segregation_metrics(sim, n_bins=20, cfl_threshold=0.15) -> SegregationResults3D:
    view = sim._fluid3d
    r = SegregationResults3D()
    if view.spheres is None or not view.order:
        return r
    parts = _particles(view, sim)
    ax = _wall_axis(sim)
    n = (sim._domain["nx"], sim._domain["ny"], sim._domain["nz"])
    c = view.particle_array("center")
    v = view.particle_array("velocity")
    ntypes = max(p[4] for p in parts) + 1
    if ax is not None:
        H = float(n[ax] - 2)
        dy = H / n_bins
        lat = np.zeros((ntypes, n_bins))
        vel, cnt = np.zeros((ntypes, n_bins)), np.zeros((ntypes, n_bins))
        near, tot = np.zeros(ntypes), np.zeros(ntypes)
        for p, x, u in zip(parts, c, v):
            t = p[4]
            yr = x[ax] - 0.5
            b = min(n_bins - 1, max(0, int(yr / H * n_bins)))
            lat[t, b] += 1.0
            vel[t, b] += u[0]
            cnt[t, b] += 1
            tot[t] += 1
            if yr < cfl_threshold * H or yr > H - cfl_threshold * H:
                near[t] += 1
        s = lat.sum(axis=1, keepdims=True)
        lat = np.where(s > 0, lat / np.where(s > 0, s, 1) / dy, 0.0)
        r.lateral_distribution = lat.tolist()
        r.velocity_profile = np.where(cnt > 0, vel / np.where(cnt > 0, cnt, 1), 0.0).tolist()
        Mr = 2.0 * cfl_threshold
        M = np.where(tot > 0, near / np.where(tot > 0, tot, 1), 0.0)
        r.margination_parameter = M.tolist()
        r.separation_efficiency = np.where(tot > 0, (M - Mr) / (1.0 - Mr), 0.0).tolist()
        S = 0.0
        for b in range(n_bins):
            tb = lat[:, b].sum()
            if tb < 1e-15:
                continue
            for t in range(ntypes):
                q = lat[t, b] / tb
                if q > 1e-15:
                    S -= q * math.log(q)
        r.mixing_entropy = S / n_bins
        lo, hi = 1e30, -1e30
        for (kind, i, k, *_), x in zip(parts, c):
            if kind == "c":
                w = view.capsule_vertices(i)[:, ax]
                lo, hi = min(lo, w.min()), max(hi, w.max())
            else:
                R = parts[k][5]
                lo, hi = min(lo, x[ax] - R), max(hi, x[ax] + R)
        r.cfl_bottom = (lo - 0.5) / H
        r.cfl_top = (n[ax] - 1.5 - hi) / H
    D = [[] for _ in range(ntypes)]
    for p in parts:
        if p[0] == "c":
            D[p[4]].append(_taylor(view, p[0], p[1], ax if ax is not None else 1))
    r.mean_deformation = [float(np.mean(d)) if d else 0.0 for d in D]
    r.std_deformation = [float(np.std(d)) if d else 0.0 for d in D]
    N = len(parts)
    if N >= 2:
        nb_r = 50
        rmax = 0.5 * n[ax if ax is not None else 1]
        dr = rmax / nb_r
        L = np.array(n, dtype=float)
        per = [sim._boundary[a] == "periodic" for a in "xyz"]
        d = c[None, :, :] - c[:, None, :]
        for a in range(3):
            if per[a]:
                d[:, :, a] -= L[a] * np.round(d[:, :, a] / L[a])
        rr = np.sqrt((d * d).sum(axis=2))[np.triu_indices(N, 1)]
        counts, _ = np.histogram(rr, bins=nb_r, range=(0.0, rmax))
        vol = float(_fluid_mask(view).sum())
        rho = N / vol
        rc = (np.arange(nb_r) + 0.5) * dr
        exp = 0.5 * N * rho * 4.0 * np.pi * rc * rc * dr
        r.rdf_r, r.rdf_g = rc.tolist(), np.where(exp > 1e-15, counts / exp, 0.0).tolist()
    if sim._adhesion_config.get("enabled"):
        from ._dim3 import adhesion_bonds
        caps = [p[2] for p in parts if p[0] == "c"]
        par = {k: k for k in caps}

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        cap_ids = [p[2] for p in parts if p[0] == "c"]
        for bnd in adhesion_bonds(view):
            if bnd["kind"] == "cell" and bnd["partner"] >= 0:
                a, b = find(cap_ids[bnd["capsule"]]), find(cap_ids[bnd["partner"]])
                if a != b:
                    par[a] = b
        sizes = {}
        for k in caps:
            sizes[find(k)] = sizes.get(find(k), 0) + 1
        cl = [s for s in sizes.values() if s >= 2]
        r.num_clusters = len(cl)
        r.mean_cluster_size = float(np.mean(cl)) if cl else 0.0
        r.max_cluster_size = int(max(cl)) if cl else 0
    return r


def write_metrics(path, r: SegregationResults3D, step):
    with open(path, "w") as f:
        f.write("step,time,mixing_entropy,cfl_bottom,cfl_top,num_clusters,mean_cluster_size,max_cluster_size\n")
        f.write(f"{step},{float(step)},{r.mixing_entropy},{r.cfl_bottom},{r.cfl_top},{r.num_clusters},"
                f"{r.mean_cluster_size},{r.max_cluster_size}\n")
        f.write("\ntype,margination,separation_efficiency,mean_D,std_D\n")
        for t in range(len(r.mean_deformation)):
            m = r.margination_parameter[t] if t < len(r.margination_parameter) else 0.0
            e = r.separation_efficiency[t] if t < len(r.separation_efficiency) else 0.0
            f.write(f"{t},{m},{e},{r.mean_deformation[t]},{r.std_deformation[t]}\n")


# ── stability ──────────────────────────────────────────────────────────────

class Stability3D:
    def __init__(self, sim):
        self.sim, self.cfg = sim, sim._stability_config
        if not self.cfg.get("ibm_wall_renormalization", True):
            raise ValueError("stability(ibm_wall_renormalization=False): the 3D immersed boundary always "
                             "renormalises its weights over fluid nodes next to walls and obstacles")
        self.warned_mach = False
        g = groups(sim)
        if g["compressibility"] > self.cfg.get("max_compressibility", 0.01):
            warnings.warn(f"compressibility 3|F|Lx/rho0 = {g['compressibility']:.3g} is above "
                          f"{self.cfg.get('max_compressibility', 0.01)}: density varies by that much along x")

    def check(self, step):
        view = self.sim._fluid3d
        u = view.fl.core.velocity(0), view.fl.core.velocity(1), view.fl.core.velocity(2)
        rho = view.fl.core.density()
        bad = not (np.isfinite(rho).all() and all(np.isfinite(a).all() for a in u))
        if bad:
            if self.cfg.get("abort_on_nan", True):
                out = self.sim._outputs[0]["directory"] if self.sim._outputs else "."
                os.makedirs(out, exist_ok=True)
                path = os.path.join(out, f"failure_dump_{step:08d}.txt")
                with open(path, "w") as f:
                    f.write(f"step {step}: non-finite value in the fluid\n")
                    f.write(f"non-finite density nodes: {int((~np.isfinite(rho)).sum())}\n")
                    for a, name in zip(u, "xyz"):
                        f.write(f"non-finite u_{name} nodes: {int((~np.isfinite(a)).sum())}\n")
                try:
                    from ._dim3 import save_checkpoint
                    save_checkpoint(self.sim, os.path.join(out, f"failure_{step:08d}.sfck"))
                except Exception as e:   # the dump is the record; the checkpoint is a bonus
                    with open(path, "a") as f:
                        f.write(f"checkpoint failed: {e}\n")
                raise FloatingPointError(f"non-finite value in the fluid at step {step}; see {path}")
            return
        umax = float(np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2).max())
        ma = umax * np.sqrt(3.0)
        if ma > self.cfg.get("max_mach", 0.05) and not self.warned_mach:
            self.warned_mach = True
            warnings.warn(f"step {step}: Mach number {ma:.3g} is above {self.cfg.get('max_mach', 0.05)}; "
                          "lower the driving or the lattice velocity")


# ── warm-up ────────────────────────────────────────────────────────────────

def warmup(sim, steps=2000, ramp_steps=1000):
    view = sim._fluid3d
    core = view.fl.core
    F0 = list(sim._body_force3)
    print(f"Warm-up ({steps} + {ramp_steps} steps)")

    def phase(label, total, fn):
        bar_w = 30
        every = max(1, total // bar_w)
        for s in range(total):
            fn(s)
            if (s + 1) % every == 0 or s + 1 == total:
                done = (s + 1) / total
                fill = int(bar_w * done)
                print(f"\r  {label:12s} |{'█' * fill}{'░' * (bar_w - fill)}| {100 * done:5.1f}%  ({s + 1}/{total})",
                      end="", flush=True)
        print()
    try:
        if steps > 0:
            core.setBodyForce([0.0, 0.0, 0.0])
            core.setInletScale(0.0)
            phase("Equilibrate", int(steps), lambda s: view.run(1))
        if ramp_steps > 0:
            def ramp(s):
                f = (s + 1) / ramp_steps
                core.setBodyForce([a * f for a in F0])
                core.setInletScale(f)
                view.run(1)
            phase("Ramp flow", int(ramp_steps), ramp)
    finally:
        core.setBodyForce(F0)
        core.setInletScale(1.0)


# ── clog monitor ───────────────────────────────────────────────────────────

def _r_cut(sim):
    it = sim._interactions
    for key in ("particle-particle", "particle-wall", "particle-obstacle"):
        if key in it and it[key].get("r_cut") is not None:
            return float(it[key]["r_cut"])
    return 1.5


def _aperture(sim, cfg):
    """Aperture node range on the user's grid: y0, y1, z0, z1 (inclusive)."""
    d, b = sim._domain, sim._boundary
    y0, y1 = int(math.ceil(cfg["throat_y0"])), int(math.floor(cfg["throat_y1"]))
    if cfg.get("throat_z0") is not None:
        z0, z1 = int(math.ceil(cfg["throat_z0"])), int(math.floor(cfg["throat_z1"]))
    else:
        z0, z1 = (1, d["nz"] - 2) if b["z"] == "wall" else (0, d["nz"] - 1)
    return y0, y1, z0, z1


class ClogMonitor3D:
    FLOWING, CANDIDATE, CLOGGED, DECLOGGING, RECOVERING = range(5)

    def __init__(self, sim, out_dir):
        self.sim, self.p = sim, dict(sim._clog_config)
        p = self.p
        if p["throat_y1"] <= p["throat_y0"]:
            raise ValueError("clog_monitor: throat_y[1] must be > throat_y[0]")
        p["interval"] = max(1, int(p["interval"]))
        self.out_dir = out_dir
        self.tol = p["contact_tol"] if p["contact_tol"] > 0 else _r_cut(sim)
        d = sim._domain
        self.Lx = float(d["nx"]) if sim._boundary["x"] == "periodic" else 0.0
        self.q0, self.q = float(p["baseline_flux"]), 0.0
        self.state, self.state_since, self.cand_start, self.cand_pass = self.FLOWING, 0, -1, 0
        self.passages_total = self.passages_since = 0
        self.x_last, self.x_unw = [], []
        self.events, self.last_arch, self.phi = [], [], 0.0
        self.restored = False
        self.files = None
        self.F0 = list(sim._body_force3)
        self.Gp0 = list(sim._gravity3)
        self.Gf0 = list(getattr(sim, "_gravity3_fluid", (0.0, 0.0, 0.0)))
        self.scaled = False
        self._dist = {}
        if self.q0 == 0.0:
            self.q0 = self._baseline()
            print(f"ClogMonitor: particle-free baseline throat flux Q0 = {self.q0:.6g}")
            if p["criterion"] == 0 and abs(self.q0) < 1e-12:
                print("ClogMonitor: no net fluid flux; using the passage criterion "
                      "(an arch and no passage for clog_min_steps)")
            elif p["criterion"] == 1 and abs(self.q0) < 1e-12:
                print("*** ClogMonitor: Q0 = 0 (no fluid driving) but criterion = flux; no clog can be detected")

    @property
    def passage_mode(self):
        return self.p["criterion"] == 2 or (self.p["criterion"] == 0 and abs(self.q0) < 1e-12)

    # flux on the lattice
    def flux(self, view):
        y0, y1, z0, z1 = _aperture(self.sim, self.p)
        pz, py, px = view.pad
        ix = int(round(self.p["throat_x"])) - px
        return float(view.fl.core.throatFlux(ix, y0 - py, y1 - py, z0 - pz, z1 - pz))

    def _baseline(self):
        from . import _dim3
        sim = self.sim
        saved = (sim._particle_specs, sim._scalar_config, sim._adhesion_config)
        sim._particle_specs, sim._scalar_config = [], {}
        sim._adhesion_config = dict(sim._adhesion_config, enabled=False)
        try:
            view = _dim3.build(sim)
        finally:
            sim._particle_specs, sim._scalar_config, sim._adhesion_config = saved
        last = None
        bmax, tol = 200000, 1e-8
        for k in range(bmax // 1000):
            view.run(1000)
            q = self.flux(view)
            if last is not None and abs(q - last) <= tol * max(abs(q), 1e-30):
                break
            last = q
        return q

    # distance from user-grid points to a surface
    def _surface_dist(self, surface, pts):
        d, b = self.sim._domain, self.sim._boundary
        if surface in (-1, -2):
            if b["y"] != "wall":
                return np.full(len(pts), 1e30)
            return pts[:, 1] - 0.5 if surface == -1 else d["ny"] - 1.5 - pts[:, 1]
        if surface in (-3, -4):
            if b["z"] != "wall":
                return np.full(len(pts), 1e30)
            return pts[:, 2] - 0.5 if surface == -3 else d["nz"] - 1.5 - pts[:, 2]
        obs = self.sim._obstacles
        if 0 <= surface < len(obs):
            if surface not in self._dist:
                from scipy.ndimage import distance_transform_edt, map_coordinates
                from ._dim3 import solid_mask
                own = solid_mask(d["nx"], d["ny"], d["nz"], [obs[surface]], [])
                edt = distance_transform_edt(~own) - 0.5     # the bounce-back surface is half-way
                self._dist[surface] = (edt, map_coordinates)
            edt, mc = self._dist[surface]
            return mc(edt, [pts[:, 2], pts[:, 1], pts[:, 0]], order=1, mode="nearest")
        return np.full(len(pts), 1e30)

    def _min_dx(self, dx):
        if self.Lx > 0:
            dx = dx - self.Lx * np.round(dx / self.Lx)
        return dx

    def find_arch(self, view):
        from scipy.spatial import cKDTree
        sim, p = self.sim, self.p
        parts = _particles(view, sim)
        if not parts:
            return [], 0
        c = view.particle_array("center")
        Rm = float(np.mean([q[5] for q in parts]))
        R = 4.0 * Rm
        tc = np.array([p["throat_x"], 0.5 * (p["throat_y0"] + p["throat_y1"])])
        half = 0.5 * (p["throat_y1"] - p["throat_y0"])
        near, surf = [], []
        for q, x in zip(parts, c):
            rb = q[5] if q[0] == "s" else float(np.sqrt(((view.capsule_vertices(q[1]) - x) ** 2).sum(axis=1)).max())
            dx = self._min_dx(x[0] - tc[0])
            if abs(dx) < R + rb and abs(x[1] - tc[1]) < half + R + rb:
                if q[0] == "c":
                    pts = view.capsule_vertices(q[1]).copy()
                else:   # sample the sphere surface
                    k = max(12, int(4 * np.pi * q[5] ** 2))
                    ga = np.pi * (3 - np.sqrt(5))
                    zz = 1 - (2 * np.arange(k) + 1) / k
                    rr = np.sqrt(1 - zz * zz)
                    pts = x + q[5] * np.column_stack([rr * np.cos(ga * np.arange(k)), rr * np.sin(ga * np.arange(k)), zz])
                pts[:, 0] = tc[0] + self._min_dx(pts[:, 0] - tc[0])
                near.append((q, pts, rb))
        m = len(near)
        if m == 0:
            return [], 0
        par = list(range(m))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        trees = [cKDTree(n[1]) for n in near]
        for i in range(m):
            for j in range(i + 1, m):
                ci, cj = near[i][1].mean(axis=0), near[j][1].mean(axis=0)
                if np.linalg.norm(ci - cj) > near[i][2] + near[j][2] + self.tol:
                    continue
                dmin, _ = trees[i].query(near[j][1], k=1, distance_upper_bound=self.tol)
                if np.isfinite(dmin).any():
                    a, b = find(i), find(j)
                    if a != b:
                        par[a] = b
        nb_in = 0
        bonds = []
        if sim._adhesion_config.get("enabled"):
            from ._dim3 import adhesion_bonds
            cap_ids = [q[2] for q in parts if q[0] == "c"]
            pos = {n[0][2]: i for i, n in enumerate(near)}
            for bnd in adhesion_bonds(view):
                if bnd["kind"] == "cell" and bnd["partner"] >= 0:
                    a, b = cap_ids[bnd["capsule"]], cap_ids[bnd["partner"]]
                    bonds.append((a, b))
                    if a in pos and b in pos:
                        ra, rb_ = find(pos[a]), find(pos[b])
                        if ra != rb_:
                            par[ra] = rb_
                else:
                    bonds.append((cap_ids[bnd["capsule"]], None))
        ta = [bool((self._surface_dist(p["surface_a"], n[1]) < self.tol).any()) for n in near]
        tb = [bool((self._surface_dist(p["surface_b"], n[1]) < self.tol).any()) for n in near]
        groups_ = {}
        for i in range(m):
            g = groups_.setdefault(find(i), [False, False, []])
            g[0] |= ta[i]
            g[1] |= tb[i]
            g[2].append(near[i][0][2])
        best = None
        for g in groups_.values():
            if g[0] and g[1] and (best is None or len(g[2]) > len(best)):
                best = g[2]
        if best is None:
            return [], 0
        inside = set(best)
        for a, b in bonds:
            if a in inside and (b is None or b in inside):
                nb_in += 1
        return sorted(best), nb_in

    def packing(self, view):
        sim = self.sim
        parts = _particles(view, sim)
        if not parts:
            return 0.0
        c = view.particle_array("center")
        Rm = float(np.mean([q[5] for q in parts]))
        W = self.p["upstream_window"] if self.p["upstream_window"] > 0 else 8.0 * Rm
        vol = 0.0
        for q, x in zip(parts, c):
            dx = self._min_dx(x[0] - self.p["throat_x"])
            if -W <= dx < 0:
                vol += 4.0 / 3.0 * np.pi * q[5] ** 3
        d, b = sim._domain, sim._boundary
        H = d["ny"] - 2 if b["y"] == "wall" else d["ny"]
        Z = d["nz"] - 2 if b["z"] == "wall" else d["nz"]
        return vol / (W * H * Z) if W * H * Z > 0 else 0.0

    def _open(self):
        if self.files is not None:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        base = os.path.join(self.out_dir, self.p["output_prefix"])
        mode = "a" if self.restored else "w"
        self.files = {k: open(f"{base}_{k}.csv", mode) for k in ("events", "passages", "flux")}
        if not self.restored:
            self.files["events"].write("event,start_step,detect_step,end_step,avalanche_size,arch_size,arch_bonds,"
                                       "phi_local,q_ratio_at_detect,declogged,arch_capsules\n")
            self.files["passages"].write("step,capsule,direction,state\n")
            self.files["flux"].write("step,Q,Q_over_Q0,state,arch_size,phi_local,passages_total\n")

    def close(self):
        if self.files:
            for f in self.files.values():
                f.close()
        self.files = None
        self.restored = True

    def _write_event(self, e):
        self.files["events"].write(
            f"{e['id']},{e['start_step']},{e['detect_step']},{e['end_step']},{e['avalanche_size']},"
            f"{e['arch_size']},{e['arch_bonds']},{e['phi_local']:.10g},{e['q_ratio']:.10g},"
            f"{1 if e['declogged'] else 0},{';'.join(map(str, e['arch_capsules']))}\n")
        self.files["events"].flush()

    def _drive(self, view):
        """Driving forces for the current state (the declogging pulse)."""
        mode, s = self.p["declog_mode"], self.p["declog_strength"]
        pulse = self.state == self.DECLOGGING
        fb = s if (pulse and mode & 1) else 1.0
        fg = s if (pulse and mode & 2) else 1.0
        if not pulse and not self.scaled:
            return
        core = view.fl.core
        core.setBodyForce([a * fb for a in self.F0])
        core.setGravity([a * fg for a in self.Gf0])
        if view.spheres is not None:
            view.spheres.setGravity([a * fg for a in self.Gp0])
        self.scaled = pulse

    def update(self, step, view):
        self._open()
        p = self.p
        c = view.particle_array("center") if view.order else np.zeros((0, 3))
        while len(self.x_last) < len(c):
            self.x_last.append(float(c[len(self.x_last), 0]))
            self.x_unw.append(self.x_last[-1])
        for k in range(len(c)):
            x = float(c[k, 0])
            dx = float(self._min_dx(x - self.x_last[k])) if self.Lx > 0 else x - self.x_last[k]
            old, new = self.x_unw[k], self.x_unw[k] + dx
            self.x_last[k], self.x_unw[k] = x, new
            if self.Lx > 0:
                dirn = int(math.floor((new - p["throat_x"]) / self.Lx) - math.floor((old - p["throat_x"]) / self.Lx))
            else:
                dirn = 1 if (old < p["throat_x"] <= new) else (-1 if (old >= p["throat_x"] > new) else 0)
            if dirn:
                self.passages_total += dirn
                if self.state in (self.FLOWING, self.CANDIDATE):
                    self.passages_since += dirn
                self.files["passages"].write(f"{step},{k},{dirn},{self.state}\n")
        if step % p["interval"] != 0:
            return
        self.q = self.flux(view)
        ratio = self.q / self.q0 if self.q0 != 0 else 1.0
        self.last_arch, nb = self.find_arch(view)
        self.phi = self.packing(view)
        pm = self.passage_mode
        low = bool(self.last_arch) if pm else (self.q0 != 0 and ratio < p["clog_flux_fraction"])
        clogged_now = low and (pm or not p["require_arch"] or bool(self.last_arch))
        counting = p["max_events"] <= 0 or len(self.events) < p["max_events"]
        st = self.state
        if st == self.FLOWING:
            if clogged_now and counting:
                self.state, self.cand_start, self.cand_pass = self.CANDIDATE, step, self.passages_total
        elif st == self.CANDIDATE:
            if not clogged_now or (pm and self.passages_total != self.cand_pass):
                self.state, self.cand_start = self.FLOWING, -1
            elif step - self.cand_start >= p["clog_min_steps"]:
                self.events.append(dict(id=len(self.events), start_step=self.cand_start, detect_step=step,
                                        end_step=-1, avalanche_size=self.passages_since,
                                        arch_size=len(self.last_arch), arch_capsules=list(self.last_arch),
                                        arch_bonds=nb, phi_local=self.phi, q_ratio=ratio, declogged=False))
                self.passages_since = 0
                self.state, self.state_since = self.CLOGGED, step
        elif st == self.CLOGGED:
            if not low:
                self.events[-1]["end_step"] = step
                self._write_event(self.events[-1])
                self.state = self.FLOWING
            elif p["declog_mode"] != 0 and step - self.state_since >= p["declog_delay_steps"]:
                self.events[-1]["declogged"] = True
                self.state, self.state_since = self.DECLOGGING, step
        elif st == self.DECLOGGING:
            if step - self.state_since >= p["declog_steps"]:
                self.state, self.state_since = self.RECOVERING, step
        elif st == self.RECOVERING:
            if not low:
                self.events[-1]["end_step"] = step
                self._write_event(self.events[-1])
                self.state = self.FLOWING
            elif step - self.state_since >= 4 * max(p["declog_steps"], 1):
                self.state, self.state_since = self.DECLOGGING, step
        self._drive(view)
        if p["flux_output_interval"] > 0 and step % p["flux_output_interval"] == 0:
            self.files["flux"].write(f"{step},{self.q:.10g},{ratio:.10g},{self.state},{len(self.last_arch)},"
                                     f"{self.phi:.10g},{self.passages_total}\n")
            self.files["flux"].flush()
            self.files["passages"].flush()

    # state for checkpoints
    def state_dict(self):
        keys = ("q0", "q", "state", "state_since", "cand_start", "cand_pass", "passages_total", "passages_since",
                "x_last", "x_unw", "events", "last_arch", "phi", "scaled")
        return {k: getattr(self, k) for k in keys}

    def load_state(self, d):
        for k, v in d.items():
            setattr(self, k, v)
        self.close()
        self.restored = True
