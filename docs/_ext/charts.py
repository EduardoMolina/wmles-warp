"""Inline SVG charts of the manuals, drawn at build time from the result files.

No chart holds a number of its own: the series come from verification/results/*.csv|json and from the
tables of verification/README.md. Every chart has a hover read-out (_static/charts.js) and a data table.
Colours are CSS classes (_static/custom.css), so they follow the light and dark themes.
"""

import csv
import html
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

W, H = 720, 380
L, R, T, B = 78, 150, 16, 52  # margins; the right one holds the line-end labels


@dataclass
class Series:
    name: str
    x: list
    y: list
    marks: bool = True  # markers on the points (off for dense curves)
    slot: int = 1  # colour


@dataclass
class Chart:
    title: str
    xlabel: str
    ylabel: str
    series: list
    source: str
    files: list
    xlog: bool = False
    ylog: bool = False
    yfmt: str = "{:.4g}"
    xfmt: str = "{:g}"
    reference: tuple | None = None  # (value, name): horizontal line
    point: tuple | None = None  # (x, y, name): single reference point
    ticks: list | None = None  # x ticks
    table_rows: int = 40
    notes: str = ""
    extra: dict = field(default_factory=dict)


# ---- data sources ---------------------------------------------------------------------------

def number(text: str) -> float:
    return float(re.sub(r"[\s*%]", "", text).replace("−", "-"))


def markdown_table(path: Path, first_headers: tuple) -> list[list[str]]:
    """Rows of the table of a Markdown file whose header starts with ``first_headers``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    split = lambda s: [c.strip() for c in s.strip().strip("|").split("|")]
    for i, line in enumerate(lines):
        if line.startswith("|") and tuple(split(line)[: len(first_headers)]) == first_headers:
            rows = []
            for r in lines[i + 2:]:
                if not r.startswith("|"):
                    return rows
                rows.append(split(r))
            return rows
    raise ValueError(f"no table {first_headers} in {path.name}")


def tgv(root: Path) -> Chart:
    files = [root / f"verification/results/tgv_re1600_n64_{m}_roe.csv" for m in ("none", "vreman", "wale")]
    series = []
    for slot, (f, name) in enumerate(zip(files, ("no SGS", "Vreman", "WALE")), 1):
        rows = list(csv.DictReader(f.open()))
        series.append(Series(name, [float(r["t"]) for r in rows], [1e3 * float(r["eps"]) for r in rows], False, slot))
    src = (root / "verification/tgv.py").read_text()
    t = float(re.search(r"DNS_PEAK_T\s*(?:,\s*DNS_PEAK_EPS)?\s*=\s*([\d.]+)", src)[1])
    eps = re.search(r"DNS_PEAK_EPS\s*=\s*([\d.e-]+)", src) or re.search(r"DNS_PEAK_T, DNS_PEAK_EPS = [\d.]+, ([\d.e-]+)", src)
    return Chart("Dissipation rate of the Taylor–Green vortex, Re = 1600, 64³ cells", "t", "−dk/dt × 10³", series,
                 "verification/results/tgv_re1600_n64_*.csv", [*files, root / "verification/tgv.py"],
                 point=(t, 1e3 * float(eps[1]), "DNS peak"), ticks=[0, 5, 10, 15, 20], yfmt="{:.2f}")


def exchange(root: Path) -> Chart:
    f = root / "verification/README.md"
    m = re.search(r"exchange cell 1/2/3/4/5 \(h = ([\d./]+), .*?\*\*(.+?)\*\*", f.read_text(encoding="utf-8"))
    if not m:
        raise ValueError("exchange-location sweep not found in verification/README.md")
    h = [float(v) for v in m[1].split("/")]
    err = [number(v) for v in m[2].split(" / ")]
    if len(h) != len(err):
        raise ValueError("exchange-location sweep: h and error counts differ")
    return Chart("Friction velocity error against the exchange height, channel at Re_τ = 5200", "exchange height h / δ",
                 "u_τ error vs DNS [%]", [Series("WMLES, ar1 grid", h, err)], "verification/README.md", [f],
                 reference=(0.0, "DNS"), yfmt="{:.2f}", ticks=[0, 0.05, 0.1, 0.15])


def flatplate(root: Path) -> Chart:
    f = root / "verification/README.md"
    rows = markdown_table(f, ("N cells", "iterations", "C_f(0.97)"))
    n = [number(r[0]) for r in rows]
    cols = {"this solver": 2, "CFL3D": 3, "FUN3D": 4}
    return Chart("Skin friction of the TMR flat plate at x = 0.97, SA", "cells", "C_f × 10³",
                 [Series(k, n, [1e3 * number(r[c]) for r in rows], True, i) for i, (k, c) in enumerate(cols.items(), 1)],
                 "verification/README.md", [f], xlog=True, yfmt="{:.4f}", xfmt="{:,.0f}", ticks=n)


def temporal(root: Path) -> Chart:
    f = root / "verification/README.md"
    rows = markdown_table(f, ("Δt", "BDF1"))
    dt = [number(r[0]) for r in rows]
    return Chart("Time error of dual time stepping, isentropic vortex", "Δt", "rms error of ρv",
                 [Series("BDF1", dt, [number(r[1]) for r in rows], True, 1),
                  Series("BDF2", dt, [number(r[3]) for r in rows], True, 2)],
                 "verification/README.md", [f], xlog=True, ylog=True, yfmt="{:.2e}", ticks=sorted(dt))


def lfd_sweep(root: Path) -> Chart:
    f = root / "verification/results/lfd_naca0012_II6_M0.15_sweep.json"
    sweep = json.loads(f.read_text())["sweep"]
    k = sorted(float(key.split("_")[1]) for key in sweep if key.startswith("pitch_"))
    mag = lambda who: [math.hypot(*sweep[f"pitch_{v:g}"][who][0]) for v in k]
    return Chart("Lift amplitude of a pitching NACA 0012, M = 0.15 (per radian)", "reduced frequency k = ωc/2U", "|C_L|",
                 [Series("LFD (SA)", k, mag("lfd"), True, 1), Series("Theodorsen", k, mag("theodorsen"), True, 2)],
                 "verification/results/" + f.name, [f], yfmt="{:.3f}", ticks=[0, 0.2, 0.4, 0.6, 0.8])


CHARTS = {"tgv": tgv, "exchange": exchange, "flatplate": flatplate, "temporal": temporal, "lfd-sweep": lfd_sweep}


# ---- drawing --------------------------------------------------------------------------------

def nice_ticks(lo, hi, n=5):
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw * 0.999)
    k0 = math.ceil(lo / step - 1e-9)
    return [round(k * step, 12) for k in range(k0, math.floor(hi / step + 1e-9) + 1)]


def log_ticks(lo, hi):
    return [10.0**e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)]


def sub_svg(text: str) -> str:
    """Escaped text with X_y as a subscript."""
    return re.sub(r"(?<=\w)_(\w)", r'<tspan dy="4" font-size="10">\1</tspan><tspan dy="-4">&#8203;</tspan>', html.escape(text))


def sub_html(text: str) -> str:
    return re.sub(r"(?<=\w)_(\w)", r"<sub>\1</sub>", html.escape(text))


def svg(c: Chart) -> str:
    esc = html.escape
    xs = [v for s in c.series for v in s.x] + ([c.point[0]] if c.point else [])
    ys = [v for s in c.series for v in s.y] + ([c.point[1]] if c.point else []) + ([c.reference[0]] if c.reference else [])
    if c.xlog:
        x0, x1 = min(xs) / 1.25, max(xs) * 1.25
    else:
        x0, x1 = min(0, min(xs)), max([*xs, *(c.ticks or [])])
    if c.ylog:
        yt = log_ticks(min(ys), max(ys))
        y0, y1 = yt[0], yt[-1]
    else:
        pad = 0.06 * (max(ys) - min(ys))
        yt = nice_ticks(min(ys) - pad, max(ys) + pad)
        y0, y1 = min(min(ys) - pad, yt[0]), max(max(ys) + pad, yt[-1])
        if min(ys) >= 0 and min(ys) < 0.35 * max(ys):
            y0, yt = 0.0, nice_ticks(0, y1)
    f = lambda v, log: math.log10(v) if log else v
    px = lambda v: L + (W - L - R) * (f(v, c.xlog) - f(x0, c.xlog)) / (f(x1, c.xlog) - f(x0, c.xlog))
    py = lambda v: H - B - (H - T - B) * (f(v, c.ylog) - f(y0, c.ylog)) / (f(y1, c.ylog) - f(y0, c.ylog))
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(c.title)}">']
    for v in yt:
        label = f"1e{round(math.log10(v))}" if c.ylog else f"{v:g}".replace("-", "−")
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{py(v):.1f}" y2="{py(v):.1f}"/>'
                   f'<text class="tick" text-anchor="end" x="{L - 8}" y="{py(v) + 4:.1f}">{label}</text>')
    for v in c.ticks or nice_ticks(x0, x1):
        out.append(f'<text class="tick" text-anchor="middle" x="{px(v):.1f}" y="{H - B + 18}">{c.xfmt.format(v)}</text>')
    out.append(f'<line class="axis" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}"/>')
    out.append(f'<text class="label" text-anchor="middle" x="{(L + W - R) / 2}" y="{H - 10}">{sub_svg(c.xlabel)}</text>')
    out.append(f'<text class="label" text-anchor="middle" transform="translate(16 {(T + H - B) / 2}) rotate(-90)">{sub_svg(c.ylabel)}</text>')
    ends = []
    if c.reference:
        y = py(c.reference[0])
        out.append(f'<line class="refline" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>')
        ends.append([y, c.reference[1], None, W - R])
    data = []
    for s in c.series:
        pts = [(px(a), py(b)) for a, b in zip(s.x, s.y)]
        out.append(f'<polyline class="line s{s.slot}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        if s.marks:
            out += [f'<circle class="dot s{s.slot}" cx="{a:.1f}" cy="{b:.1f}" r="4.5"/>' for a, b in pts]
        last = max(pts)
        if len(c.series) + bool(c.reference) > 1:
            ends.append([last[1], s.name, s.slot, last[0]])
        data.append({"name": s.name, "slot": s.slot,
                     "pts": [[round(a, 1), round(b, 1), c.xfmt.format(x), c.yfmt.format(y)]
                             for (a, b), x, y in zip(pts, s.x, s.y)]})
    if c.point:
        a, b = px(c.point[0]), py(c.point[1])
        out.append(f'<path class="refpoint" d="M{a - 6:.1f} {b:.1f}L{a:.1f} {b - 6:.1f}L{a + 6:.1f} {b:.1f}L{a:.1f} {b + 6:.1f}Z"/>'
                   f'<text class="name" x="{a + 11:.1f}" y="{b + 4:.1f}">{esc(c.point[2])}</text>')
    # line-end labels: pushed apart vertically, joined to their line by a leader when moved
    ends.sort(key=lambda e: e[0])
    y = -1e9
    placed = []
    for e in ends:
        y = max(e[0], y + 17)
        placed.append(y)
    over = placed[-1] - (H - B) if placed else 0
    placed = [p - max(over, 0) for p in placed]
    for (y, name, slot, x), p in zip(ends, placed):
        tx = W - R + 26
        cls = f"s{slot}" if slot else "ref"
        out.append(f'<path class="leader" d="M{x + 7:.1f} {y:.1f}L{tx - 14} {p:.1f}"/>'
                   f'<circle class="key {cls}" cx="{tx - 8}" cy="{p:.1f}" r="4"/>'
                   f'<text class="name" x="{tx}" y="{p + 4:.1f}">{esc(name)}</text>')
    out.append(f'<line class="cross" y1="{T}" y2="{H - B}" x1="0" x2="0" visibility="hidden"/></svg>')
    payload = esc(json.dumps({"series": data, "x": c.xlabel, "w": W, "box": [L, W - R]}, ensure_ascii=False))
    return f'<div class="chart-plot" data-chart="{payload}">{"".join(out)}<div class="chart-tip" hidden></div></div>'


def data_table(c: Chart) -> str:
    esc = html.escape
    xs = sorted({x for s in c.series for x in s.x})
    step = max(1, math.ceil(len(xs) / c.table_rows))
    maps = [dict(zip(s.x, s.y)) for s in c.series]
    head = "".join(f"<th>{esc(h)}</th>" for h in [c.xlabel, *(s.name for s in c.series)])
    rows = "".join("<tr><td>" + c.xfmt.format(x) + "</td>"
                   + "".join(f"<td>{c.yfmt.format(m[x]) if x in m else '–'}</td>" for m in maps) + "</tr>" for x in xs[::step])
    more = f" Every {step}th point is listed." if step > 1 else ""
    ref = ""
    if c.reference:
        ref = f" Reference line: {esc(c.reference[1])} = {c.yfmt.format(c.reference[0])}."
    if c.point:
        ref = f" {esc(c.point[2])}: {c.yfmt.format(c.point[1])} at {c.xfmt.format(c.point[0])}."
    return (f'<details><summary>Data</summary><p>{sub_html(c.ylabel)}.{ref}{more}</p>'
            f'<table class="table"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></details>')


def render(name: str, root: Path) -> tuple[str, list[Path]]:
    c = CHARTS[name](root)
    return (f'<figure class="chart"><figcaption>{sub_html(c.title)}</figcaption>{svg(c)}{data_table(c)}'
            f'<p class="chart-source">Drawn from <code>{html.escape(c.source)}</code></p></figure>'), c.files
