"""Quick-look images and movies without matplotlib (numpy + ffmpeg).

    from pysoftflow.quicklook import render_frame, write_png, frames_to_movie
    img = render_frame(sim.core)                  # (H, W, 3) uint8
    write_png(img, "snap.png")
    frames_to_movie("frames/frame_%05d.png", "movie.mp4", fps=20)

The fluid speed |u| is drawn with a perceptual blue-yellow ramp, solids in
grey, capsule membranes as dark outlines (filled with a type colour), and
adhesion bonds as red lines. PNG is written by a tiny pure-Python encoder
(zlib), so no imaging library is needed.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import zlib
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = ["render_frame", "write_png", "frames_to_movie", "TYPE_COLOURS"]

# Colour-blind-safe qualitative colours for capsule types
TYPE_COLOURS = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115],
                         [240, 228, 66], [204, 121, 167], [213, 94, 0]], dtype=np.uint8)

# 5-stop ramp (dark blue -> teal -> yellow), approximately perceptually even
_RAMP = np.array([[13, 8, 135], [33, 102, 172], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)


def _ramp(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0) * (len(_RAMP) - 1)
    i = np.minimum(v.astype(int), len(_RAMP) - 2)
    t = (v - i)[..., None]
    return (_RAMP[i] * (1 - t) + _RAMP[i + 1] * t).astype(np.uint8)


def _fill_polygon(img, poly, colour, scale):
    H, W, _ = img.shape
    xs, ys = poly[:, 0] * scale, (H - 1) - poly[:, 1] * scale
    x0, x1 = int(max(0, np.floor(xs.min()))), int(min(W - 1, np.ceil(xs.max())))
    y0, y1 = int(max(0, np.floor(ys.min()))), int(min(H - 1, np.ceil(ys.max())))
    if x1 < x0 or y1 < y0:
        return
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    inside = np.zeros(gx.shape, bool)
    n = len(xs)
    j = n - 1
    for i in range(n):
        cond = ((ys[i] > gy) != (ys[j] > gy)) & \
               (gx < (xs[j] - xs[i]) * (gy - ys[i]) / (ys[j] - ys[i] + 1e-300) + xs[i])
        inside ^= cond
        j = i
    sub = img[y0:y1 + 1, x0:x1 + 1]
    sub[inside] = colour


def _draw_line(img, p0, p1, colour, scale, width=1):
    H, W, _ = img.shape
    a = np.array([p0[0] * scale, (H - 1) - p0[1] * scale])
    b = np.array([p1[0] * scale, (H - 1) - p1[1] * scale])
    n = int(max(2, np.ceil(np.abs(b - a).max() * 2)))
    t = np.linspace(0, 1, n)[:, None]
    pts = a * (1 - t) + b * t
    for dx in range(-(width // 2), width // 2 + 1):
        for dy in range(-(width // 2), width // 2 + 1):
            x = np.clip((pts[:, 0] + dx).astype(int), 0, W - 1)
            y = np.clip((pts[:, 1] + dy).astype(int), 0, H - 1)
            img[y, x] = colour


def render_frame(core, scale: int = 3, vmax: Optional[float] = None,
                 periodic_x: Optional[int] = None, draw_bonds: bool = True) -> np.ndarray:
    """Render the current state of a ``softflow_core.Simulation``."""
    f = core.field()
    ux = np.array(f.velocity_x(), copy=True)
    uy = np.array(f.velocity_y(), copy=True)
    ny, nx = ux.shape
    speed = np.hypot(ux, uy)
    vm = vmax if vmax else max(float(speed.max()), 1e-30)
    rgb = _ramp(speed / vm)
    # computeMacroscopic() sets rho = 0 on SOLID/EMPTY nodes
    solid = np.array(f.density(), copy=True) <= 0.0
    rgb[solid] = (140, 140, 140)
    img = np.repeat(np.repeat(rgb[::-1], scale, 0), scale, 1)   # y up
    caps = core.capsules()
    Lx = periodic_x
    for c in range(len(caps)):
        cap = caps[c]
        pts = np.array([[cap.nodePosition(k).x, cap.nodePosition(k).y] for k in range(cap.numNodes())])
        if Lx:   # unwrap, then draw at both images if it straddles the seam
            for k in range(1, len(pts)):
                d = pts[k, 0] - pts[k - 1, 0]
                pts[k, 0] -= Lx * np.round(d / Lx)
        shifts = [0.0]
        if Lx and (pts[:, 0].min() < 0 or pts[:, 0].max() >= Lx):
            shifts = [0.0, Lx if pts[:, 0].min() < 0 else -Lx]
        col = TYPE_COLOURS[cap.getTypeId() % len(TYPE_COLOURS)]
        for s in shifts:
            q = pts + np.array([s, 0.0])
            _fill_polygon(img, q, col, scale)
            for k in range(len(q)):
                _draw_line(img, q[k], q[(k + 1) % len(q)], (25, 25, 25), scale)
    adh = core.adhesion()
    if draw_bonds and adh is not None:
        for b in adh.getBonds():
            if hasattr(adh, "anchorPosition"):          # v1.2: receptor/ligand anchors
                p0 = adh.anchorPosition(caps, b.a)
                p1 = adh.anchorPosition(caps, b.b)
            else:                                       # v1.1 node bonds
                if b.capsule_j < 0:
                    continue
                p0 = caps[b.capsule_i].nodePosition(b.node_i)
                p1 = caps[b.capsule_j].nodePosition(b.node_j)
            if Lx:
                p0x = p0.x % Lx
                p1x = p0x + (p1.x - p0.x) - Lx * np.round((p1.x - p0.x) / Lx)
                _draw_line(img, (p0x, p0.y), (p1x, p1.y), (200, 30, 30), scale, 2)
                continue
            if False:
                continue
            _draw_line(img, (p0.x, p0.y), (p1.x, p1.y), (200, 30, 30), scale, 2)
    return img


def write_png(img: np.ndarray, path: str) -> None:
    """Write an (H, W, 3) uint8 array as PNG (pure Python, zlib)."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    H, W, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(H))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


def frames_to_movie(pattern: str, out: str, fps: int = 20, gif_width: Optional[int] = None) -> bool:
    """Encode numbered PNG frames with ffmpeg (mp4, or gif when ``out``
    ends in .gif). Returns False if ffmpeg is not installed."""
    ff = shutil.which("ffmpeg")
    if ff is None:
        return False
    if out.endswith(".gif"):
        vf = f"fps={fps}" + (f",scale={gif_width}:-1:flags=lanczos" if gif_width else "") + \
             ",split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer"
        cmd = [ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern, "-vf", vf, out]
    else:
        cmd = [ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "23", out]
    return subprocess.run(cmd).returncode == 0
