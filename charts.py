"""Tiny server-side SVG charts (no JavaScript or internet needed)."""
from __future__ import annotations

import math
from html import escape

PALETTE = ["#0b6e99", "#e07a1f", "#2e9e4f", "#8e44ad", "#d64545", "#667085", "#0e9384"]
LEVEL_COLOURS = {"Low": "#2e9e4f", "Moderate": "#c99a00", "High": "#e07a1f", "Very high": "#d64545"}
BANDS = [(0, 100, "Low"), (100, 300, "Moderate"), (300, 600, "High"), (600, 10**9, "Very high")]


def _nice_max(v: float) -> float:
    if v <= 0:
        return 1
    e = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= v:
            return m * e
    return 10 * e


def _fmt(v: float) -> str:
    return f"{v/1000:.1f}k".replace(".0k", "k") if abs(v) >= 1000 else f"{v:.0f}"


def line_chart(labels, series, width=760, height=260, ymax=None, bands=False, label_every=None, dashed=()):
    """series: list of (name, values) ; values may contain None."""
    l, r, t, b = 46, 12, 14, 30
    W, H = width - l - r, height - t - b
    vals = [v for _, s in series for v in s if v is not None]
    top = _nice_max(ymax or (max(vals) if vals else 1))
    n = max(len(labels), 2)
    x = lambda i: l + W * i / (n - 1)
    y = lambda v: t + H * (1 - v / top)
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    if bands:
        for lo, hi, name in BANDS:
            if lo >= top:
                continue
            hi = min(hi, top)
            out.append(f'<rect x="{l}" y="{y(hi):.1f}" width="{W}" height="{y(lo)-y(hi):.1f}" fill="{LEVEL_COLOURS[name]}" opacity=".07"/>')
    for k in range(5):
        v = top * k / 4
        out.append(f'<line class="grid" x1="{l}" x2="{l+W}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="ax" x="{l-6}" y="{y(v)+3:.1f}" text-anchor="end">{_fmt(v)}</text>')
    every = label_every or max(1, math.ceil(n / 12))
    for i, lab in enumerate(labels):
        if i % every == 0:
            out.append(f'<text class="ax" x="{x(i):.1f}" y="{t+H+16}" text-anchor="middle">{escape(str(lab))}</text>')
    for si, (name, s) in enumerate(series):
        col = PALETTE[si % len(PALETTE)]
        dash = ' stroke-dasharray="5 4"' if name in dashed else ""
        segs, cur = [], []
        for i, v in enumerate(s):
            if v is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{x(i):.1f},{y(v):.1f}")
        if cur:
            segs.append(cur)
        for seg in segs:
            if len(seg) == 1:
                cx, cy = seg[0].split(",")
                out.append(f'<circle cx="{cx}" cy="{cy}" r="2" fill="{col}"/>')
            else:
                out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2"{dash} points="{" ".join(seg)}"/>')
    out.append("</svg>")
    legend = "".join(f'<span><i style="background:{PALETTE[i % len(PALETTE)]}"></i>{escape(n)}</span>'
                     for i, (n, _) in enumerate(series))
    return '<div class="legend">' + legend + "</div>" + "".join(out) if len(series) > 1 else "".join(out)


def bar_chart(labels, values, width=760, height=240, colours=None, fmt=_fmt, horizontal=False, left=150):
    if horizontal:
        rowh = 24
        height = 10 + rowh * len(labels)
        l, r = left, 60
        W = width - l - r
        top = _nice_max(max(values) if values else 1)
        out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
        for i, (lab, v) in enumerate(zip(labels, values)):
            yy = 5 + i * rowh
            w = max(0, W * v / top)
            col = (colours[i] if colours else PALETTE[0])
            out.append(f'<text class="ax lab" x="{l-8}" y="{yy+15}" text-anchor="end">{escape(str(lab))}</text>'
                       f'<rect x="{l}" y="{yy+3}" width="{w:.1f}" height="{rowh-8}" rx="3" fill="{col}"/>'
                       f'<text class="ax" x="{l+w+6:.1f}" y="{yy+15}">{fmt(v)}</text>')
        out.append("</svg>")
        return "".join(out)
    l, r, t, b = 46, 10, 14, 30
    W, H = width - l - r, height - t - b
    top = _nice_max(max(values) if values else 1)
    n = len(values)
    bw = W / max(n, 1)
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for k in range(5):
        v = top * k / 4
        yy = t + H * (1 - v / top)
        out.append(f'<line class="grid" x1="{l}" x2="{l+W}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
                   f'<text class="ax" x="{l-6}" y="{yy+3:.1f}" text-anchor="end">{fmt(v)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        h = H * v / top
        col = colours[i] if colours else PALETTE[0]
        out.append(f'<rect x="{l+i*bw+bw*0.15:.1f}" y="{t+H-h:.1f}" width="{bw*0.7:.1f}" height="{h:.1f}" rx="2" fill="{col}">'
                   f'<title>{escape(str(lab))}: {fmt(v)}</title></rect>')
        out.append(f'<text class="ax" x="{l+i*bw+bw/2:.1f}" y="{t+H+16}" text-anchor="middle">{escape(str(lab))}</text>')
    out.append("</svg>")
    return "".join(out)


def heatmap(rows, cols, matrix, width=760, cell_h=22, unit="cases", left=40, colour="#0b6e99", label_every=2):
    l, t = left, 18
    cw = (width - l - 6) / len(cols)
    height = t + cell_h * len(rows) + 6
    flat = [v for r in matrix for v in r if v is not None]
    vmax = max(flat) if flat else 1
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for j, c in enumerate(cols):
        if j % label_every == 0:
            out.append(f'<text class="ax" x="{l+j*cw+cw/2:.1f}" y="{t-6}" text-anchor="middle">{c}</text>')
    for i, rlab in enumerate(rows):
        out.append(f'<text class="ax lab" x="{l-6}" y="{t+i*cell_h+cell_h/2+3:.1f}" text-anchor="end">{escape(str(rlab))}</text>')
        for j, v in enumerate(matrix[i]):
            a = 0.06 + 0.94 * (v / vmax) if v else 0.03
            out.append(f'<rect x="{l+j*cw:.1f}" y="{t+i*cell_h:.1f}" width="{cw-1.5:.1f}" height="{cell_h-2}" rx="2" '
                       f'fill="{colour}" opacity="{a:.2f}"><title>{escape(str(rlab))} {cols[j]}: {v:,.1f} {unit}</title></rect>')
    out.append("</svg>")
    return "".join(out)


def scatter(xs, ys, width=380, height=320, maxv=7500, xlabel="actual cases"):
    l, r, t, b = 46, 12, 12, 34
    W, H = width - l - r, height - t - b
    top = _nice_max(maxv)
    X = lambda v: l + W * v / top
    Y = lambda v: t + H * (1 - v / top)
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    for k in range(5):
        v = top * k / 4
        out.append(f'<line class="grid" x1="{l}" x2="{l+W}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                   f'<text class="ax" x="{l-6}" y="{Y(v)+3:.1f}" text-anchor="end">{_fmt(v)}</text>'
                   f'<text class="ax" x="{X(v):.1f}" y="{t+H+14}" text-anchor="middle">{_fmt(v)}</text>')
    out.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(top)}" y2="{Y(top)}" stroke="#d64545" stroke-dasharray="4 4"/>')
    for a, p in zip(xs, ys):
        out.append(f'<circle cx="{X(a):.1f}" cy="{Y(p):.1f}" r="1.6" fill="#0b6e99" opacity=".35"/>')
    out.append(f'<text class="ax" x="{l+W/2}" y="{height-4}" text-anchor="middle">{escape(xlabel)}</text>')
    out.append(f'<text class="ax" transform="translate(11 {t+H/2}) rotate(-90)" text-anchor="middle">predicted</text>')
    out.append("</svg>")
    return "".join(out)


def dot_map(points, width=520, height=560, r=1.6, legend=None, fit=False):
    """points: (lon, lat, colour, title). Plain equirectangular map of India drawn from the wells themselves.
    fit=True zooms to the points (one state)."""
    lon0, lon1, lat0, lat1 = 67.5, 97.8, 6.5, 37.5
    if fit and points:
        lons = sorted(p[0] for p in points)
        lats = sorted(p[1] for p in points)
        k = max(0, int(len(lons) * 0.005))
        lon0, lon1 = lons[k] - 0.3, lons[-1 - k] + 0.3
        lat0, lat1 = lats[k] - 0.3, lats[-1 - k] + 0.3
    sx = (width - 10) / (lon1 - lon0)
    sy = (height - 10) / (lat1 - lat0)
    s = min(sx, sy)
    X = lambda lon: 5 + (lon - lon0) * s
    Y = lambda lat: 5 + (lat1 - lat) * s
    out = [f'<svg class="chart map" viewBox="0 0 {width} {height}" role="img">']
    for lon, lat, col, title in points:
        t = f"<title>{escape(title)}</title>" if title else ""
        out.append(f'<circle cx="{X(lon):.1f}" cy="{Y(lat):.1f}" r="{r}" fill="{col}" opacity=".75">{t}</circle>')
    out.append("</svg>")
    lg = ""
    if legend:
        lg = '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{escape(n)}</span>' for n, c in legend) + "</div>"
    return lg + "".join(out)
