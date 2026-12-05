"""Microscopic environments: ocular surface (tear film + epithelium + nerves),
conjunctival blood vessels, pathogen comparison."""
import math
import numpy as np
from PIL import Image, ImageDraw
from pixlib import *

# ------------------------------------------------------------ ocular surface
_r = np.random.default_rng(42)
CELL_ROWS = []
for row, (h, wmin, wmax) in enumerate([(12, 40, 58), (18, 28, 38), (22, 18, 26), (24, 16, 22)]):
    cells = []
    x = 0
    while x < W * 2:
        w = _r.uniform(wmin, wmax)
        cells.append((x, w, _r.uniform(-2, 2), _r.uniform(0, 1)))
        x += w
    CELL_ROWS.append((h, cells))
PARTICLES = [(_r.uniform(0, W * 2), _r.uniform(0, 1), _r.uniform(0.3, 1.6), _r.integers(0, 3)) for _ in range(70)]
NERVES = []
for k in range(5):
    x0 = 30 + k * 75 + _r.uniform(-15, 15)
    pts = [(x0 + _r.uniform(-25, 25), 200)]
    for j in range(6):
        px, py = pts[-1]
        pts.append((px + _r.uniform(-14, 14), py - 30))
    NERVES.append(pts[::-1])   # from ending (top) to root (bottom)
FLUID = [(_r.uniform(0, W * 2), _r.uniform(0.25, 0.85), _r.uniform(14, 30), _r.uniform(0, 6.28)) for _ in range(12)]


def draw_surface(img, t, surf_y=400, scroll=0.0, flood=0.0, fluid=0.0, irritate=0.0, pulses=0.0, pal='B',
                 nerves_vis=0.0, calm=False):
    """Ocular surface cross-section.  surf_y: screen y of epithelium top."""
    P = PAL[pal]
    # tear film (aqueous) gradient: deep at top -> bright near surface
    v = np.clip((YY - (surf_y - 420)) / 420, 0, 1) * 2.0 + 0.6
    arr = dither_ramp(v, [P[0], P[1], P[2], P[3]], 3.0)
    img.paste(to_img(arr))
    d = ImageDraw.Draw(img)
    # lipid layer: shimmering band near the top of the tear film
    ly = surf_y - 330
    if ly > -10:
        pts = [(x, ly + 3 * math.sin(x * 0.04 + t * 2)) for x in range(0, W + 6, 6)]
        d.line(pts, fill=hexc('#F6E7A8'), width=3)
        d.line([(x, y - 2) for x, y in pts], fill=hexc('#FFF6D0'), width=1)
    # current streaks for flood
    if flood > 0:
        n = int(50 * flood)
        for k in range(n):
            y = (hash01(k, 3) * (surf_y - 10))
            L = 10 + 40 * hash01(k, 5)
            sp = 300 + 500 * hash01(k, 9)
            x = (hash01(k, 7) * (W + 200) - (t * sp * flood) ) % (W + 200) - 100
            col = P[3] if k % 3 == 0 else P[2]
            d.line([(x, y), (x + L, y + 2 * math.sin(t * 6 + k))], fill=col, width=1 + (k % 4 == 0))
    # suspended particles (parallax)
    for (px, py, depth, kind) in PARTICLES:
        x = (px - scroll * depth - t * (12 + 260 * flood) * depth) % (W + 40) - 20
        y = 30 + py * (surf_y - 60) + 4 * math.sin(t * 1.3 + px)
        s = 1 if depth < 0.8 else 2 if depth < 1.3 else 3
        col = [P[3], hexc('#F3D6E6'), P[2]][kind]
        rect(d, x, y, x + s - 1, y + s - 1, col)
    # seminal fluid clouds mixing into the tear film (pearly-pink dithered blobs)
    if fluid > 0:
        lay = img.copy()
        dl = ImageDraw.Draw(lay)
        for (fx, fy, fr, ph) in FLUID:
            x = (fx - scroll * 0.9 - t * (8 + 200 * flood)) % (W + 80) - 40
            y = fy * (surf_y - 40) + 6 * math.sin(t + ph)
            r = fr * (0.8 + 0.2 * math.sin(t * 2 + ph))
            ell(dl, x, y, r * 1.4, r, fill=hexc('#F2DCEB'))
            ell(dl, x + r * 0.3, y + r * 0.2, r * 0.8, r * 0.55, fill=hexc('#E6C3DD'))
        m = BAY4_FULL < 0.62 * fluid
        img.paste(to_img(np.where(m[..., None], np.asarray(lay), np.asarray(img))))
        d = ImageDraw.Draw(img)
    # mucin / glycocalyx layer
    for x in range(0, W, 3):
        hh = 3 + int(2 * math.sin(x * 0.3 + t * 3))
        d.line([(x, surf_y - hh), (x, surf_y)], fill=P[3] if pal != 'C' else PAL['C'][3])
    # epithelium rows
    y = surf_y
    base_cols = [hexc('#F6E3E6'), hexc('#EFD2DA'), hexc('#E6C2CF'), hexc('#DDB3C6')]
    for ri, (h, cells) in enumerate(CELL_ROWS):
        off = scroll * (1.0 - ri * 0.04)
        for (cx, cw, jit, ph) in cells:
            x0 = (cx - off) % (W * 2) - 20
            if x0 > W + 5 or x0 + cw < -5:
                continue
            col = base_cols[ri]
            if irritate > 0 and ri < 2:
                k = irritate * (0.5 + 0.5 * math.sin(t * 7 + ph * 9))
                col = mix(col, PAL['C'][2], k * 0.7)
            d.rounded_rectangle([x0, y + jit * 0.3, x0 + cw - 1, y + h + jit * 0.3], radius=4 if ri == 0 else 3,
                                fill=col, outline=hexc('#8A5A78'))
            ncol = hexc('#9A6AA0')
            ell(d, x0 + cw / 2, y + h / 2 + jit * 0.3, max(2, cw * 0.16), max(2, h * 0.25), fill=ncol)
            if ri == 0:  # microvilli
                for mx in range(int(x0) + 2, int(x0 + cw) - 2, 3):
                    d.point((mx, y - 1 + jit * 0.3), fill=hexc('#8A5A78'))
        y += h
    # basement membrane + stroma
    d.line([(0, y + 1), (W, y + 1)], fill=hexc('#8A5A78'), width=2)
    sy = y + 3
    rect(d, 0, sy, W, H, hexc('#E9D8C8'))
    for k in range(16):
        yy = sy + 6 + k * 9
        pts = [(x, yy + 2 * math.sin(x * 0.05 + k)) for x in range(-((int(scroll) % 12)), W + 12, 12)]
        d.line(pts, fill=hexc('#D4BBA8'), width=1)
    # sensory nerve fibres (yellow) entering the epithelium
    if nerves_vis > 0:
        for i, pts in enumerate(NERVES):
            P2 = [((x - scroll) % (W + 60) - 30, surf_y + 8 + (y - 20)) for x, y in pts]
            # make the base of the fibre long (go down to the bottom)
            P2 = P2 + [(P2[-1][0] + 10, H + 20)]
            col = mix(hexc('#C9A03A'), hexc('#FFE16B'), nerves_vis)
            d.line(P2, fill=hexc('#6E4A10'), width=4)
            d.line(P2, fill=col, width=2)
            ex, ey = P2[0]
            for a in (-0.6, 0.0, 0.6):
                d.line([(ex, ey), (ex + 6 * math.sin(a), ey - 7 * math.cos(a))], fill=col, width=1)
            if pulses > 0:
                # orange signal pulses travelling down the fibre
                for j in range(3):
                    u = ((t * 0.9 + j / 3 + i * 0.13) % 1)
                    L = len(P2) - 1
                    f = u * L
                    a = int(f)
                    b = min(L, a + 1)
                    fx = lerp(P2[a][0], P2[b][0], f - a)
                    fy = lerp(P2[a][1], P2[b][1], f - a)
                    rect(d, fx - 2, fy - 2, fx + 2, fy + 2, PAL['C'][3])
                    rect(d, fx - 1, fy - 1, fx + 1, fy + 1, WHITE)
                if hash01(int(t * 10), i) > 0.5:
                    sparkle(d, ex, ey - 2, 3, PAL['C'][3])
    # irritation sparks at the surface
    if irritate > 0:
        for k in range(int(10 * irritate)):
            x = (hash01(k, int(t * 6)) * W)
            yy = surf_y - 2 - hash01(k, int(t * 6) + 1) * 8
            sparkle(d, x, yy, 2, PAL['C'][2])
    return surf_y


# ------------------------------------------------------------ blood vessels
def _vessel_net():
    r = np.random.default_rng(9)
    nets = []
    def branch(x, y, ang, w, depth):
        pts = [(x, y)]
        L = r.uniform(70, 140) if depth == 0 else r.uniform(40, 90)
        n = 8
        for i in range(n):
            ang += r.uniform(-0.25, 0.25)
            x += math.cos(ang) * L / n
            y += math.sin(ang) * L / n
            pts.append((x, y))
        nets.append((pts, w))
        if depth < 3:
            for _ in range(2):
                k = int(r.integers(3, n))
                bx, by = pts[k]
                branch(bx, by, ang + r.choice([-1, 1]) * r.uniform(0.5, 1.0), w * 0.68, depth + 1)
    branch(-30, 120, 0.35, 16, 0)
    branch(390, 300, math.pi - 0.2, 14, 0)
    branch(-20, 400, -0.15, 13, 0)
    branch(200, -30, 1.7, 12, 0)
    return nets


VNET = _vessel_net()


def draw_vessels(img, t, dil=0.0, zoom=1.0):
    v = radial([PAL['C'][3], hexc('#F7C1A8'), PAL['C'][2]], 180, 260, 420, 3.0, 1.2)
    img.paste(to_img(v))
    d = ImageDraw.Draw(img)
    # tissue fibres
    for k in range(22):
        y = k * 30 + 8
        d.line([(x, y + 4 * math.sin(x * 0.03 + k)) for x in range(0, W + 8, 8)], fill=hexc('#F4B79F'))
    c = (180, 260)
    def Z(p):
        return (c[0] + (p[0] - c[0]) * zoom, c[1] + (p[1] - c[1]) * zoom)
    for pts, w in VNET:
        ww = w * (1 + 0.75 * dil) * zoom
        P = [Z(p) for p in pts]
        d.line(P, fill=PAL['C'][0], width=int(ww + 4), joint='curve')
    for pts, w in VNET:
        ww = w * (1 + 0.75 * dil) * zoom
        P = [Z(p) for p in pts]
        d.line(P, fill=mix(hexc('#E86A70'), PAL['C'][1], 0.3), width=int(ww), joint='curve')
        d.line([(x - ww * 0.2, y - ww * 0.25) for x, y in P], fill=PAL['C'][2], width=max(1, int(ww * 0.2)))
    # red blood cells flowing
    for i, (pts, w) in enumerate(VNET):
        ww = w * (1 + 0.75 * dil) * zoom
        if ww < 5:
            continue
        P = [Z(p) for p in pts]
        L = len(P) - 1
        nrbc = 2 + int(ww / 10)
        for j in range(nrbc):
            u = (t * (0.18 + 0.05 * (i % 3)) + j / nrbc + hash01(i, j) * 0.1) % 1
            f = u * L
            a = int(f)
            b = min(L, a + 1)
            x = lerp(P[a][0], P[b][0], f - a)
            y = lerp(P[a][1], P[b][1], f - a) + (hash01(i, j, 3) - 0.5) * ww * 0.4
            r = max(2, min(ww * 0.36, 6 * zoom))
            ell(d, x, y, r + 1, r * 0.8 + 1, fill=PAL['C'][0])
            ell(d, x, y, r, r * 0.8, fill=hexc('#D8364A'))
            ell(d, x, y, r * 0.45, r * 0.35, fill=hexc('#A82038'))
            d.point((round(x - r * 0.5), round(y - r * 0.4)), fill=PAL['C'][3])


# ------------------------------------------------------------ pathogens
def draw_bacterium(d, x, y, ang, L, col, out):
    dx, dy = math.cos(ang) * L / 2, math.sin(ang) * L / 2
    d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=out, width=8)
    d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=col, width=6)
    d.point((round(x - dx * 0.5), round(y - dy * 0.5 - 1)), fill=WHITE)


def draw_virus(d, x, y, r, col, out, t):
    pts = [(x + r * math.cos(a + t * 0.5), y + r * math.sin(a + t * 0.5)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    for (px, py) in pts:
        d.line([(x, y), (px + (px - x) * 0.45, py + (py - y) * 0.45)], fill=out)
        rect(d, px + (px - x) * 0.45 - 1, py + (py - y) * 0.45 - 1, px + (px - x) * 0.45 + 1, py + (py - y) * 0.45 + 1,
             col)
    d.polygon(pts, fill=col, outline=out)
