"""Minimal dependency-free SVG line/scatter plots for the validation pages.

Colours follow a colour-blind-safe palette; PNG copies are made with
ImageMagick (`convert`) when available."""
from __future__ import annotations

import math
import shutil
import subprocess
from typing import List, Optional, Sequence

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def _ticks(lo, hi, n=5, log=False):
    if log:
        a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        return [10.0 ** k for k in range(a, b + 1)]
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-12 * span:
        out.append(round(v, 12))
        v += step
    return out


def _fmt(v):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        e = int(math.floor(math.log10(a)))
        m = v / 10 ** e
        return (f"{m:g}×10" if abs(m - 1) > 1e-9 else "10") + f"<tspan dy='-6' font-size='10'>{e}</tspan><tspan dy='6'></tspan>"
    return f"{v:g}"


class Plot:
    def __init__(self, title="", xlabel="", ylabel="", logx=False, logy=False, w=640, h=420):
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.logx, self.logy, self.w, self.h = logx, logy, w, h
        self.series: List[dict] = []
        self.notes: List[str] = []
        self.xlim = self.ylim = None

    def line(self, x, y, label=None, color=None, dash=None, width=2.0):
        self.series.append(dict(kind="line", x=list(x), y=list(y), label=label, color=color, dash=dash, width=width))
        return self

    def scatter(self, x, y, label=None, color=None, marker="o", size=4.5):
        self.series.append(dict(kind="scatter", x=list(x), y=list(y), label=label, color=color, marker=marker, size=size))
        return self

    def note(self, text):
        self.notes.append(text)
        return self

    def _range(self, axis):
        vals = [v for s in self.series for v in s[axis] if v is not None and math.isfinite(v)]
        log = self.logx if axis == "x" else self.logy
        if log:
            vals = [v for v in vals if v > 0]
        lo, hi = min(vals), max(vals)
        if log:
            return 10 ** math.floor(math.log10(lo)), 10 ** math.ceil(math.log10(hi))
        pad = 0.05 * (hi - lo if hi > lo else abs(hi) + 1)
        return lo - pad, hi + pad

    def svg(self) -> str:
        L, R, T, B = 78, 24, 40, 58
        W, H = self.w, self.h
        pw, ph = W - L - R, H - T - B
        xlo, xhi = self.xlim or self._range("x")
        ylo, yhi = self.ylim or self._range("y")
        def X(v):
            if self.logx:
                return L + pw * (math.log10(v) - math.log10(xlo)) / (math.log10(xhi) - math.log10(xlo))
            return L + pw * (v - xlo) / (xhi - xlo)
        def Y(v):
            if self.logy:
                return T + ph * (1 - (math.log10(v) - math.log10(ylo)) / (math.log10(yhi) - math.log10(ylo)))
            return T + ph * (1 - (v - ylo) / (yhi - ylo))
        o = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}' "
             "font-family='Helvetica, Arial, sans-serif' font-size='13'>",
             f"<rect width='{W}' height='{H}' fill='white'/>"]
        for t in _ticks(xlo, xhi, log=self.logx):
            if t < xlo or t > xhi:
                continue
            x = X(t)
            o.append(f"<line x1='{x:.1f}' y1='{T}' x2='{x:.1f}' y2='{T+ph}' stroke='#e6e6e6'/>")
            o.append(f"<text x='{x:.1f}' y='{T+ph+18}' text-anchor='middle' fill='#333'>{_fmt(t)}</text>")
        for t in _ticks(ylo, yhi, log=self.logy):
            if t < ylo or t > yhi:
                continue
            y = Y(t)
            o.append(f"<line x1='{L}' y1='{y:.1f}' x2='{L+pw}' y2='{y:.1f}' stroke='#e6e6e6'/>")
            o.append(f"<text x='{L-8}' y='{y+4:.1f}' text-anchor='end' fill='#333'>{_fmt(t)}</text>")
        o.append(f"<rect x='{L}' y='{T}' width='{pw}' height='{ph}' fill='none' stroke='#444'/>")
        for k, s in enumerate(self.series):
            col = s["color"] or PALETTE[k % len(PALETTE)]
            pts = [(X(a), Y(b)) for a, b in zip(s["x"], s["y"])
                   if b is not None and math.isfinite(b) and (not self.logy or b > 0) and (not self.logx or a > 0)]
            if s["kind"] == "line" and len(pts) > 1:
                d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
                dash = f" stroke-dasharray='{s['dash']}'" if s["dash"] else ""
                o.append(f"<polyline points='{d}' fill='none' stroke='{col}' stroke-width='{s['width']}'{dash}/>")
            elif s["kind"] == "scatter":
                for x, y in pts:
                    if s["marker"] == "s":
                        r = s["size"]
                        o.append(f"<rect x='{x-r:.1f}' y='{y-r:.1f}' width='{2*r}' height='{2*r}' fill='{col}'/>")
                    else:
                        o.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{s['size']}' fill='{col}'/>")
        # legend
        ly = T + 12
        for k, s in enumerate(self.series):
            if not s["label"]:
                continue
            col = s["color"] or PALETTE[k % len(PALETTE)]
            if s["kind"] == "line":
                dash = f" stroke-dasharray='{s['dash']}'" if s["dash"] else ""
                o.append(f"<line x1='{L+pw-200}' y1='{ly}' x2='{L+pw-176}' y2='{ly}' stroke='{col}' stroke-width='2.5'{dash}/>")
            else:
                o.append(f"<circle cx='{L+pw-188}' cy='{ly}' r='4.5' fill='{col}'/>")
            o.append(f"<text x='{L+pw-168}' y='{ly+4}' fill='#222'>{s['label']}</text>")
            ly += 19
        for i, n in enumerate(self.notes):
            o.append(f"<text x='{L+10}' y='{T+ph-12-19*(len(self.notes)-1-i)}' fill='#333' font-size='12'>{n}</text>")
        o.append(f"<text x='{W/2}' y='24' text-anchor='middle' font-size='15' font-weight='bold' fill='#111'>{self.title}</text>")
        o.append(f"<text x='{L+pw/2}' y='{H-14}' text-anchor='middle' fill='#111'>{self.xlabel}</text>")
        o.append(f"<text transform='translate(18,{T+ph/2}) rotate(-90)' text-anchor='middle' fill='#111'>{self.ylabel}</text>")
        o.append("</svg>")
        return "\n".join(o)

    def save(self, path_svg: str, png: bool = False) -> None:
        with open(path_svg, "w") as f:
            f.write(self.svg())
        if png and shutil.which("convert"):
            subprocess.run(["convert", "-density", "150", path_svg, path_svg[:-4] + ".png"],
                           check=False, capture_output=True)
