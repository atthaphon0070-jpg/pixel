"""Reusable BioPixel 2.0 cell characters.

Cells keep their biological structure (membrane, nucleus shape, size,
colour); faces are a small, consistent artistic overlay.  Everything is
drawn as crisp polygons on the native pixel canvas (no anti-aliasing).
"""
import numpy as np
from PIL import ImageDraw

TYPES = {
    # body, shade(outline), highlight, nucleus
    'kera': ((240, 138, 126), (150, 62, 74), (255, 196, 172), (128, 52, 104)),
    'kera_basal': ((228, 116, 112), (140, 52, 70), (250, 170, 150), (110, 40, 96)),
    'damaged': ((176, 140, 138), (104, 78, 86), (206, 180, 172), (110, 90, 100)),
    'neut': ((246, 234, 212), (158, 136, 128), (255, 252, 240), (142, 106, 196)),
    'macro': ((160, 176, 238), (78, 84, 160), (222, 230, 255), (92, 72, 162)),
    'rbc': ((222, 52, 60), (128, 20, 40), (255, 120, 104), (176, 34, 48)),
    'fibro': ((236, 178, 146), (150, 96, 90), (255, 214, 186), (150, 86, 110)),
    'corneo': ((236, 200, 176), (160, 120, 112), (250, 224, 204), None),
    'endo': ((214, 120, 132), (130, 56, 80), (240, 164, 168), (120, 50, 96)),
}

EXPR = {
    #            open  brow  mouth  o    happy  blush
    'calm':     (1.0, 0.0, 0.35, 0.0, 0.0, 0.0),
    'sleep':    (0.0, 0.0, 0.10, 0.0, 0.0, 0.0),
    'shock':    (1.45, 0.9, 0.0, 1.0, 0.0, 0.0),
    'worried':  (1.0, 0.7, -0.45, 0.0, 0.0, 0.0),
    'distress': (0.55, 1.0, -0.8, 0.35, 0.0, 0.0),
    'determined': (0.8, -0.85, -0.1, 0.0, 0.0, 0.0),
    'relief':   (0.0, 0.3, 0.7, 0.0, 1.0, 0.25),
    'happy':    (0.0, 0.0, 1.0, 0.0, 1.0, 0.6),
    'curious':  (1.2, 0.4, 0.1, 0.25, 0.0, 0.0),
}


def mix_expr(a, b, u):
    ea, eb = np.array(EXPR[a]), np.array(EXPR[b])
    return tuple(ea * (1 - u) + eb * u)


def blob(cx, cy, r, phase, t, n=None, wob=0.07, sx=1.0, sy=1.0, ang=0.0, lumps=()):
    """Organic membrane outline points (screen space)."""
    if n is None:
        n = int(np.clip(r * 1.6, 10, 56))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = 1 + wob * np.sin(2 * th + phase + t * 1.3) + wob * 0.6 * np.sin(3 * th - phase * 1.7 + t * 0.9) \
        + 0.03 * np.sin(t * 2.2 + phase)
    for (la, lw, lh) in lumps:        # pseudopods: (angle, width, height)
        dd = np.angle(np.exp(1j * (th - la)))
        rr = rr + lh * np.exp(-(dd / lw) ** 2)
    x = np.cos(th) * r * rr * sx
    y = np.sin(th) * r * rr * sy
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], 1)


def _poly(d, pts, fill):
    d.polygon([tuple(map(float, p)) for p in pts], fill=fill)


def _ell(d, cx, cy, rx, ry, fill):
    rx = max(rx, 0.5)
    ry = max(ry, 0.5)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)


def draw_face(d, cx, cy, r, expr, t, phase, look=(0.0, 0.0), ang=0.0, blink=True, squash=1.0):
    """Face centred at (cx,cy) for a cell of screen radius r."""
    if r < 4.5:
        return
    op, brow, mouth, mo, happy, blush = expr
    if blink and happy < 0.5:
        bl = (t * 0.37 + phase * 0.13) % 1.0
        if bl < 0.035:
            op = op * 0.1
    er = max(1.3, r * 0.19)
    sep = r * 0.34
    ey = cy - r * 0.05
    dark = (34, 18, 40)
    for side in (-1, 1):
        ex = cx + side * sep
        if happy > 0.5:
            # closed happy arcs  ^ ^
            pts = [(ex - er, ey + er * 0.3), (ex, ey - er * 0.6), (ex + er, ey + er * 0.3)]
            d.line(pts, fill=dark, width=max(1, int(er * 0.5)))
        elif op < 0.2:
            d.line([(ex - er, ey), (ex + er, ey)], fill=dark, width=max(1, int(er * 0.45)))
        else:
            h = er * min(op, 1.5)
            _ell(d, ex, ey, er * (1.0 + 0.1 * (op > 1.2)), h, (255, 255, 250))
            pr = er * (0.62 if op < 1.3 else 0.42)
            px = ex + look[0] * er * 0.35
            py = ey + look[1] * er * 0.35
            _ell(d, px, py, pr, min(pr, h * 0.9), dark)
            if er >= 2.2:
                d.point((px - pr * 0.35, py - pr * 0.4), fill=(255, 255, 255))
        # eyebrow: brow>0 worried (inner up), brow<0 determined (inner down)
        if r >= 7:
            by = ey - er * 2.0 - (0.4 * er if op > 1.2 else 0)
            inner = by - brow * er * 0.45
            outer = by + brow * er * 0.25
            x_in = ex - side * er * 0.15
            x_out = ex + side * er * 1.15
            d.line([(x_in, inner), (x_out, outer)], fill=dark, width=max(1, int(er * 0.42)))
    # blush
    if blush > 0.1 and r >= 8:
        for side in (-1, 1):
            _ell(d, cx + side * sep * 1.35, ey + er * 1.2, er * 0.8, er * 0.4, (255, 120, 140, int(150 * blush)))
    # mouth
    my = cy + r * 0.33
    mw = r * 0.22
    if mo > 0.5:
        _ell(d, cx, my, mw * 0.55, mw * 0.7 * mo, dark)
    else:
        xs = np.linspace(-mw, mw, 7)
        ys = my + mouth * mw * 0.6 * (1 - (xs / mw) ** 2) - mouth * mw * 0.15
        d.line(list(zip(cx + xs, ys)), fill=dark, width=max(1, int(r * 0.07)))


def draw_cell(d, kind, cx, cy, r, t, phase=0.0, expr=None, look=(0, 0), sx=1.0, sy=1.0, ang=0.0,
              alpha=255, face=True, lumps=(), tint=None, crack=False, light=(-0.5, -0.6)):
    body, shade, hi, nuc = TYPES[kind]
    if tint is not None:
        body = tuple(int(b * (1 - tint[3]) + tint[i] * tint[3]) for i, b in enumerate(body))
    A = lambda c: tuple(c[:3]) + (alpha,)
    if r < 1.2:
        _ell(d, cx, cy, 1, 1, A(body))
        return
    if kind == 'rbc':
        # biconcave disc: rim + pale dimpled centre
        pts = blob(cx, cy, r + 0.8, phase, t, wob=0.03, sx=sx, sy=sy, ang=ang)
        _poly(d, pts, A(shade))
        pts = blob(cx, cy, r, phase, t, wob=0.03, sx=sx, sy=sy, ang=ang)
        _poly(d, pts, A(body))
        ca, sa = np.cos(ang), np.sin(ang)
        ox, oy = -0.14 * r * sx, -0.18 * r * sy
        pts = blob(cx + ca * ox - sa * oy, cy + sa * ox + ca * oy, r * 0.74, phase, t, wob=0.02, sx=sx, sy=sy, ang=ang)
        _poly(d, pts, A(hi))
        pts = blob(cx, cy, r * 0.5, phase, t, wob=0.02, sx=sx, sy=sy, ang=ang)
        _poly(d, pts, A((200, 44, 56)))
        if face and expr is not None and r * min(sx, sy) >= 5:
            draw_face(d, cx, cy - r * 0.05, r * min(sx, sy) * 0.95, expr, t, phase, look)
        return
    wob = {'macro': 0.10, 'neut': 0.09, 'corneo': 0.02, 'fibro': 0.04}.get(kind, 0.06)
    out = blob(cx, cy, r + max(1.0, r * 0.07), phase, t, wob=wob, sx=sx, sy=sy, ang=ang, lumps=lumps)
    _poly(d, out, A(shade))
    pts = blob(cx, cy, r, phase, t, wob=wob, sx=sx, sy=sy, ang=ang, lumps=lumps)
    _poly(d, pts, A(body))
    # soft volume: highlight lens toward the light
    hpts = blob(cx + light[0] * r * 0.22, cy + light[1] * r * 0.22, r * 0.66, phase + 1, t, wob=wob,
                sx=sx, sy=sy, ang=ang)
    _poly(d, hpts, A(tuple(int(0.55 * h + 0.45 * b) for h, b in zip(hi, body))))
    if r >= 5:
        _ell(d, cx + light[0] * r * 0.45, cy + light[1] * r * 0.5, max(1, r * 0.12), max(1, r * 0.08), A(hi))
    # nuclei
    if nuc is not None and r >= 3:
        nc = tuple(nuc[:3]) + (int(alpha * 0.55),)
        if kind == 'neut':
            lob = ((0.30, 0.10), (0.52, 0.34), (0.40, 0.60), (0.12, 0.62))
            for k in range(3):
                (ax_, ay_), (bx_, by_) = lob[k], lob[k + 1]
                d.line([(cx + ax_ * r * sx, cy + ay_ * r * sy), (cx + bx_ * r * sx, cy + by_ * r * sy)],
                       fill=nc, width=max(1, int(r * 0.09)))
            for (ox, oy) in lob[::1]:
                _ell(d, cx + ox * r * sx, cy + oy * r * sy, r * 0.14, r * 0.11, nc)
            # granules
            for k in range(5):
                a = phase * 3 + k * 1.3
                _ell(d, cx + np.cos(a) * r * 0.55 * sx, cy + np.sin(a) * r * 0.5 * sy - r * 0.1, 0.6, 0.6,
                     A((214, 190, 230)))
        elif kind == 'macro':
            pts = blob(cx + r * 0.45, cy + r * 0.45, r * 0.24, phase, t, wob=0.15, sx=1.3 * sx, sy=0.8 * sy, ang=ang)
            _poly(d, pts, nc)
            for k in range(7):
                a = phase * 2 + k * 0.9
                _ell(d, cx + np.cos(a) * r * 0.62 * sx, cy + np.sin(a) * r * 0.55 * sy, max(0.7, r * 0.05),
                     max(0.7, r * 0.05), A((250, 236, 200)))
        elif kind == 'fibro':
            _ell(d, cx, cy, r * 0.42 * sx, r * 0.22 * sy, nc)
        elif kind == 'endo':
            _ell(d, cx, cy, r * 0.5 * sx, r * 0.25 * sy, nc)
        else:
            # keratinocyte: nucleus low so the face reads above it
            _ell(d, cx + r * 0.42 * sx, cy + r * 0.44 * sy, r * 0.2, r * 0.15, nc)
    if crack and r >= 5:
        dk = A((80, 50, 60))
        d.line([(cx - r * 0.6, cy - r * 0.6), (cx - r * 0.2, cy - r * 0.1), (cx - r * 0.4, cy + r * 0.3)],
               fill=dk, width=1)
        d.line([(cx + r * 0.7, cy - r * 0.2), (cx + r * 0.35, cy + r * 0.05)], fill=dk, width=1)
    if face and expr is not None:
        rr = r * min(sx, sy)
        fy = cy - r * 0.12 * sy
        draw_face(d, cx, fy, rr, expr, t, phase, look)


def draw_bacterium(d, cx, cy, L, ang, t, phase, alpha=255):
    c, s = np.cos(ang), np.sin(ang)
    w = L * 0.36
    th = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    x = np.cos(th) * L * 0.5
    y = np.sin(th) * w * 0.5 * (1 + 0.1 * np.sin(t * 6 + phase))
    pts_o = [(cx + c * (xx * 1.1) - s * (yy * 1.25), cy + s * (xx * 1.1) + c * (yy * 1.25)) for xx, yy in zip(x, y)]
    pts = [(cx + c * xx - s * yy, cy + s * xx + c * yy) for xx, yy in zip(x, y)]
    d.polygon(pts_o, fill=(30, 96, 60, alpha))
    d.polygon(pts, fill=(120, 214, 110, alpha))
    d.line([(cx - c * L * 0.25, cy - s * L * 0.25), (cx + c * L * 0.2, cy + s * L * 0.2)],
           fill=(190, 250, 160, alpha), width=max(1, int(w * 0.25)))
    # flagellum
    fl = [(cx - c * L * (0.5 + k * 0.12) + -s * np.sin(t * 9 + k + phase) * w * 0.4,
           cy - s * L * (0.5 + k * 0.12) + c * np.sin(t * 9 + k + phase) * w * 0.4) for k in range(5)]
    d.line(fl, fill=(60, 150, 80, alpha), width=1)


def draw_debris(d, cx, cy, r, phase, alpha=255):
    pts = blob(cx, cy, r, phase, 0, n=6, wob=0.25)
    d.polygon([tuple(p) for p in pts], fill=(128, 98, 112, alpha))
    pts = blob(cx - r * 0.2, cy - r * 0.2, r * 0.5, phase, 0, n=5, wob=0.2)
    d.polygon([tuple(p) for p in pts], fill=(170, 140, 150, alpha))
