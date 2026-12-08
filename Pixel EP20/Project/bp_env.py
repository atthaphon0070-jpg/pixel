"""BioPixel 4.2 - EP.20 environments (procedural, cached)."""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from bp_gfx import *

# ------------------------------------------------------------------ palettes
PAL_B = dict(
    sky=[(0, C('#0E1712')), (0.45, C('#1F2C24')), (0.8, C('#566B4A')), (1, C('#8C8A58'))],
    far=(C('#2F3B2C'), C('#222B20'), C('#46553C')),
    mid=(C('#2E221F'), C('#140E0C'), C('#5E4333')), rim=C('#C9A15D'),
    fg=(C('#17110F'), C('#0A0706'), C('#2E221F')),
    ground=[(0, C('#6F5240')), (0.35, C('#5E4333')), (1, C('#3A2920'))],
    flake=(C('#8C6C53'), C('#C9A15D'), C('#4A3428')), pond=(C('#3F6A72'), C('#9FD0D6')),
    dust=C('#C9A15D'), shaft=C('#C9A15D'))
PAL_C = dict(
    sky=[(0, C('#140A0E')), (0.5, C('#40252D')), (0.85, C('#7B4B3A')), (1, C('#A8594A'))],
    far=(C('#4A2A2E'), C('#2E1A1E'), C('#663A36')),
    mid=(C('#2A1716'), C('#110909'), C('#7B4B3A')), rim=C('#E9A34C'),
    fg=(C('#150B0B'), C('#070404'), C('#2A1716')),
    ground=[(0, C('#7B4B3A')), (0.35, C('#5A352C')), (1, C('#2E1A1A'))],
    flake=(C('#8E5A45'), C('#E9A34C'), C('#40252D')), pond=(C('#5D3C45'), C('#C98B6A')),
    dust=C('#E9A34C'), shaft=C('#E9A34C'))
PAL_DARK = dict(PAL_B)
PAL_DARK.update(
    sky=[(0, C('#080B0A')), (0.5, C('#141A17')), (0.85, C('#2C3326')), (1, C('#40252D'))],
    far=(C('#1E241D'), C('#121611'), C('#2E3528')), dust=C('#7B4B3A'))

GROUND_Y = 432


def hair_points(bx, by, h, lean, curl, ph, freq=3.0, step=1.3):
    n = max(8, int(h / step))
    u = np.linspace(0, 1, n)
    xs = bx + lean * h * u ** 1.4 + curl * np.sin(u * freq * math.pi + ph) * u ** 0.7
    ys = by - h * u + abs(curl) * 0.25 * np.sin(u * freq * math.pi * 0.5 + ph) * u
    return list(zip(xs, ys))


def draw_hair(d, pts, w, pal, rim=None, ticks=True, follicle=False, rim_side=-1):
    base, dark, light = pal
    n = len(pts)
    shade = mix(base, dark, 0.55)
    tickc = mix(base, dark, 0.7)
    norms = []
    for i in range(n):
        a = pts[max(0, i - 1)]
        b = pts[min(n - 1, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1
        norms.append((-dy / L, dx / L))
    if follicle:
        x0, y0 = pts[0]
        ell(d, x0, y0 + 1, w * 1.1, w * 0.32, dark)
        ell(d, x0, y0 - 1, w * 0.9, w * 0.24, shade)
    for (x, y) in pts:
        ell(d, x, y, w / 2 + 1, w / 2 + 1, dark)
    for (x, y) in pts:
        ell(d, x, y, w / 2, w / 2, base)
    for (x, y), (nx, ny) in zip(pts, norms):
        ell(d, x - nx * w * 0.24 * rim_side, y - ny * w * 0.24 * rim_side, w * 0.22, w * 0.22, shade)
    for (x, y), (nx, ny) in zip(pts, norms):
        ell(d, x + nx * w * 0.2 * rim_side, y + ny * w * 0.2 * rim_side, max(0.5, w * 0.09), max(0.5, w * 0.09), light)
    if rim is not None:
        for (x, y), (nx, ny) in zip(pts, norms):
            px, py = x + nx * (w / 2) * rim_side, y + ny * (w / 2) * rim_side
            d.point((round(px), round(py)), fill=rim)
    if ticks and w >= 8:
        step = max(3, int(w * 0.7))
        for i in range(0, n, step):
            (x, y), (nx, ny) = pts[i], norms[i]
            tx, ty = -ny, nx
            a = (x + nx * w * 0.38 * rim_side - tx * w * 0.12, y + ny * w * 0.38 * rim_side - ty * w * 0.12)
            b = (x - nx * w * 0.1 * rim_side + tx * w * 0.1, y - ny * w * 0.1 * rim_side + ty * w * 0.1)
            d.line([(round(a[0]), round(a[1])), (round(b[0]), round(b[1]))], fill=tickc, width=1)


def ground_layer(width, pal, seed, top=GROUND_Y - 6, h=H):
    img = new(width, h)
    gh = h - top
    g = dither_gradient(width, gh, pal['ground'], steps=8)
    img.paste(g, (0, top))
    d = ImageDraw.Draw(img)
    r = rng(seed)
    # irregular horizon edge
    for x in range(0, width, 2):
        hh = int(2 + 2 * math.sin(x * 0.05 + seed) + r.integers(0, 2))
        d.rectangle([x, top - hh, x + 1, top], fill=pal['ground'][0][1])
    # skin flakes (squames) - flat plates with lit edges
    fbase, fedge, fshadow = pal['flake']
    for k in range(int(width / 9)):
        y = top + gh * (r.uniform(0.02, 1) ** 1.6)
        persp = 0.35 + 0.65 * (y - top) / gh
        x = r.uniform(-10, width + 10)
        rw = r.uniform(5, 16) * persp * 1.6
        rh = rw * r.uniform(0.25, 0.4)
        ang = r.uniform(0, 6.28)
        npts = 6
        poly = []
        for j in range(npts):
            a = ang + j * 2 * math.pi / npts + r.uniform(-0.3, 0.3)
            rr = r.uniform(0.7, 1.1)
            poly.append((x + math.cos(a) * rw * rr, y + math.sin(a) * rh * rr))
        d.polygon([(round(a), round(b) + 1) for a, b in poly], fill=fshadow)
        d.polygon([(round(a), round(b)) for a, b in poly], fill=fbase)
        top_edge = sorted(poly, key=lambda p: p[1])[:3]
        top_edge.sort()
        d.line([(round(a), round(b)) for a, b in top_edge], fill=fedge, width=1)
    # sweat ponds
    pw, phl = pal['pond']
    for k in range(max(1, int(width / 260))):
        y = top + gh * r.uniform(0.25, 0.7)
        persp = 0.35 + 0.65 * (y - top) / gh
        x = r.uniform(30, width - 30)
        rw = r.uniform(18, 34) * persp * 1.4
        ell(d, x, y + 1, rw + 1, rw * 0.22 + 1, fshadow)
        ell(d, x, y, rw, rw * 0.22, pw)
        d.line([(round(x - rw * 0.5), round(y - rw * 0.08)), (round(x + rw * 0.1), round(y - rw * 0.08))], fill=phl)
        d.point((round(x + rw * 0.3), round(y - rw * 0.05)), fill=phl)
    # pebbles / particles
    for k in range(int(width / 3)):
        y = top + gh * r.uniform(0, 1) ** 1.3
        x = r.uniform(0, width)
        c = fedge if r.uniform() < 0.25 else fshadow
        d.point((round(x), round(y)), fill=c)
    return img


@lru_cache(maxsize=None)
def jungle(width=1400, which='B', seed=7):
    """Returns dict of parallax layers for the hair jungle."""
    pal = {'B': PAL_B, 'C': PAL_C, 'K': PAL_DARK}[which]
    r = rng(seed)
    sky = dither_gradient(W, H, pal['sky'], steps=9)
    sd = ImageDraw.Draw(sky)
    # light shafts
    sh = np.zeros((H, W))
    yy, xx = np.mgrid[0:H, 0:W]
    for k in range(3):
        c0 = r.uniform(0, W)
        band = np.exp(-((xx - c0 - (yy) * 0.35) / 18.0) ** 2) * np.clip(1 - yy / 520, 0, 1) * 0.28
        sh = np.maximum(sh, band)
    sky.alpha_composite(dither_alpha_layer(sh, pal['shaft']))
    far = new(width, H)
    fd = ImageDraw.Draw(far)
    for k in range(int(width / 26)):
        bx = r.uniform(-20, width + 20)
        h = r.uniform(380, 520)
        pts = hair_points(bx, GROUND_Y - 30 + r.uniform(-6, 6), h, r.uniform(-0.25, 0.25), r.uniform(6, 18), r.uniform(0, 6.28), freq=r.uniform(1.5, 3), step=2)
        draw_hair(fd, pts, r.uniform(4, 8), pal['far'], ticks=False)
    mid = new(width, H)
    md = ImageDraw.Draw(mid)
    xs = np.sort(r.uniform(0, width, int(width / 55)))
    for bx in xs:
        h = r.uniform(430, 620)
        w = r.uniform(12, 22)
        pts = hair_points(bx, GROUND_Y + r.uniform(-2, 6), h, r.uniform(-0.35, 0.35), r.uniform(14, 34), r.uniform(0, 6.28), freq=r.uniform(1.2, 2.4), step=1.3)
        draw_hair(md, pts, w, pal['mid'], rim=pal['rim'], follicle=True, rim_side=-1)
    gnd = ground_layer(width, pal, seed + 1)
    fg = new(width, H)
    gd = ImageDraw.Draw(fg)
    for k in range(int(width / 260)):
        bx = r.uniform(0, width)
        side = r.choice([-1, 1])
        pts = hair_points(bx, H + 40, r.uniform(500, 760), r.uniform(-0.4, 0.4), r.uniform(30, 60), r.uniform(0, 6.28), freq=1.4, step=1.6)
        draw_hair(gd, pts, r.uniform(34, 52), pal['fg'], rim=pal['rim'], ticks=True)
    return dict(sky=sky, far=far, mid=mid, ground=gnd, fg=fg, pal=pal, width=width)


def compose_jungle(cam_x, which='B', seed=7, width=1400, fg=True, mid=True, ground_extra=None, cam_y=0):
    L = jungle(width, which, seed)
    img = L['sky'].copy()
    paste(img, L['far'], -cam_x * 0.35, cam_y * 0.3)
    if mid:
        paste(img, L['mid'], -cam_x * 0.7, cam_y * 0.6)
    paste(img, L['ground'], -cam_x * 0.85, cam_y)
    return img


def overlay_fg(img, cam_x, which='B', seed=7, width=1400, cam_y=0):
    L = jungle(width, which, seed)
    paste(img, L['fg'], -cam_x * 1.35, cam_y * 1.2)


# ------------------------------------------------------------------ zone A: skin landing
SKIN = C('#D7A085')
SKIN_SH = C('#8E6455')
SKIN_HI = C('#E8BDA0')
HAIR_D = C('#2E221F')
HAIR_L = C('#5A4034')
IMPACT = (196, 470)


@lru_cache(maxsize=None)
def skin_closeup():
    """Neutral, tightly cropped lower abdomen / upper mons pubis: navel at top
    for orientation, hair-bearing skin in the lower part; the frame ends well
    above any genital anatomy."""
    r = rng(20)
    yy, xx = np.mgrid[0:H, 0:W]
    # soft body curvature: darker towards the sides and lower edge
    shade = 0.55 * ((xx - 180) / 230.0) ** 2 + 0.12 * (yy / H) + 0.08 * np.sin(yy / 90.0)
    hi = np.exp(-(((xx - 150) / 120.0) ** 2 + ((yy - 220) / 160.0) ** 2))
    v = np.clip(0.18 + shade - 0.25 * hi, 0, 1)
    q = np.floor(v * 7 + bayer(H, W)) / 7
    cols = np.array([SKIN_HI[:3], SKIN[:3], mix(SKIN, SKIN_SH, 0.45)[:3], SKIN_SH[:3]], float)
    stops = [0, 0.25, 0.55, 1.0]
    arr = np.zeros((H, W, 3))
    for c in range(3):
        arr[..., c] = np.interp(q, stops, cols[:, c])
    img = Image.fromarray(np.concatenate([arr, np.full((H, W, 1), 255.0)], 2).astype(np.uint8), 'RGBA')
    d = ImageDraw.Draw(img)
    # navel (orientation landmark)
    nx, ny = 182, 92
    ell(d, nx, ny + 3, 13, 9, mix(SKIN, SKIN_SH, 0.35))
    ell(d, nx, ny, 9, 7, SKIN_SH)
    ell(d, nx, ny - 1, 6, 4, C('#6B4538'))
    d.arc([nx - 13, ny - 10, nx + 13, ny + 6], 200, 340, fill=SKIN_HI, width=1)
    # pores + fine vellus hairs
    for k in range(260):
        x, y = r.uniform(0, W), r.uniform(0, H)
        d.point((round(x), round(y)), fill=mix(SKIN, SKIN_SH, 0.6))
    for k in range(90):
        x, y = r.uniform(0, W), r.uniform(0, 330)
        a = r.uniform(1.2, 2.0)
        d.line([(round(x), round(y)), (round(x + math.cos(a) * 3), round(y + math.sin(a) * 3))], fill=mix(SKIN, SKIN_SH, 0.35))
    # hairline: density increases downward from ~y=330; curly pubic hairs
    hd = ImageDraw.Draw(img)
    for k in range(430):
        y = 330 + (H - 330 + 40) * (r.uniform() ** 0.75)
        x = r.uniform(-20, W + 20)
        if y < 380 and abs(x - 180) > 120 + (380 - y) * 1.5:
            continue
        L = r.uniform(26, 58)
        ang = -math.pi / 2 + r.uniform(-1.1, 1.1)
        curl = r.uniform(0.05, 0.11) * r.choice([-1, 1])
        pts = []
        px, py = x, y
        for j in range(int(L)):
            pts.append((round(px), round(py)))
            ang += curl * (0.4 + 1.6 * math.sin(j * 0.16 + L))
            px += math.cos(ang) * 1.0
            py += math.sin(ang) * 1.0
        col = HAIR_D if r.uniform() < 0.8 else HAIR_L
        hd.line(pts, fill=col, width=2 if r.uniform() < 0.55 else 1)
        if len(pts) > 6:
            hd.point(pts[3], fill=C('#7A5A48'))
    return img


# ------------------------------------------------------------------ low-angle towering hairs
@lru_cache(maxsize=None)
def lowangle(which='B'):
    pal = PAL_B if which == 'B' else PAL_DARK
    img = dither_gradient(W, H, [(0, C('#C9A15D')), (0.18, C('#566B4A')), (0.55, C('#1F2C24')), (1, C('#0E1712'))], steps=9)
    d = ImageDraw.Draw(img)
    r = rng(33)
    # hairs rising from the bottom and converging toward a bright opening at top
    vx, vy = 180, -120
    for layer, (wr, pl, cnt) in enumerate(((10, pal['far'], 10), (26, pal['mid'], 7))):
        for k in range(cnt):
            bx = r.uniform(-60, W + 60) if layer == 0 else [-30, 40, 110, 250, 320, 390, 170][k]
            by = H + 30
            pts = []
            n = 260
            ph = r.uniform(0, 6.28)
            for j in range(n):
                u = j / (n - 1)
                x = bx + (vx - bx) * u * 0.75 + 22 * math.sin(u * 5 + ph) * u
                y = by + (vy - by) * u
                pts.append((x, y))
            w = wr * r.uniform(0.8, 1.3)
            ws = [(w * (1 - 0.65 * j / (n - 1))) for j in range(n)]
            dark = pl[1]
            for (x, y), ww in zip(pts, ws):
                ell(d, x, y, ww / 2 + 1, ww / 2 + 1, dark)
            for (x, y), ww in zip(pts, ws):
                ell(d, x, y, ww / 2, ww / 2, pl[0])
            for (x, y), ww in zip(pts, ws):
                ell(d, x - ww * 0.22, y, max(0.5, ww * 0.08), max(0.5, ww * 0.08), pl[2])
            if layer == 1:
                for j, ((x, y), ww) in enumerate(zip(pts, ws)):
                    if j % 9 == 0 and ww > 8:
                        d.line([(round(x - ww * 0.35), round(y)), (round(x + ww * 0.1), round(y - 2))], fill=mix(pl[0], dark, 0.7))
                    if j % 2 == 0:
                        d.point((round(x - ww / 2), round(y)), fill=PAL_B['rim'])
    g = ground_layer(W, PAL_B, 44, top=575)
    paste(img, g.crop((0, 560, W, H)), 0, 560)
    return img


# ------------------------------------------------------------------ live (bendable) hairs for the clearing
def live_hairs(img, hairs, bend=0.0, t=0.0, pal=PAL_B, wind=0.0):
    d = ImageDraw.Draw(img)
    for (bx, h, w, lean, curl, ph) in hairs:
        sway = 0.02 * math.sin(t * 1.3 + ph) + bend + wind * 0.04 * math.sin(t * 13 + ph * 3)
        pts = hair_points(bx, GROUND_Y + 2, h, lean + sway, curl, ph, freq=1.8, step=1.7)
        draw_hair(d, pts, w, pal['mid'], rim=pal['rim'], follicle=True)


CLEARING_HAIRS = [(-10, 560, 22, 0.25, 20, 0.3), (60, 520, 16, -0.1, 18, 1.9), (300, 540, 18, -0.15, 22, 2.5),
                  (372, 600, 24, -0.3, 16, 4.1), (130, 470, 10, 0.05, 12, 5.0), (235, 480, 11, 0.1, 14, 0.8)]


# ------------------------------------------------------------------ sticky swamp
def swamp_patch(img, x0, x1, y0, t, cam_x=0, stuck=None):
    """Amber sticky residue (sebum/sweat film) drawn over the ground."""
    d = ImageDraw.Draw(img)
    AM, AM_D, AM_H, AM_S = C('#C9822F'), C('#7A4A1E'), C('#F4C46A'), C('#E9A34C')
    xa, xb = x0 - cam_x, x1 - cam_x
    cx = (xa + xb) / 2
    rw = (xb - xa) / 2
    ell(d, cx, y0 + 3, rw + 2, 30, AM_D)
    ell(d, cx, y0, rw, 27, AM)
    ell(d, cx - rw * 0.15, y0 - 6, rw * 0.75, 15, AM_S)
    for k in range(6):
        bx = cx - rw * 0.8 + k * rw * 0.32
        by = y0 - 4 + 8 * math.sin(k * 1.7)
        d.line([(round(bx), round(by)), (round(bx + 10 + 3 * math.sin(t * 2 + k)), round(by))], fill=AM_H)
    # slow bubbles
    for k in range(5):
        ph = (t * 0.6 + k * 0.37) % 1.0
        bx = cx - rw * 0.7 + (k * 53 % int(max(rw * 1.4, 1)))
        by = y0 + 10 - ph * 12
        rr = 1 + ph * 2.5
        if ph < 0.9:
            ell(d, bx, by, rr, rr, AM_D)
            ell(d, bx - 0.4, by - 0.4, max(0.5, rr - 1), max(0.5, rr - 1), AM_H)


# ------------------------------------------------------------------ tissue
TIS = C('#F4F4EF')
TIS_G = C('#CFCFC7')
TIS_S = C('#6E7584')
TIS_H = C('#FFFFFF')


@lru_cache(maxsize=None)
def tissue_texture(w=W, h=H, scale=1.0, seed=5):
    """Quilted/embossed facial-tissue surface with loose fibres."""
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    p = 26 * scale
    u = (xx + yy) / p
    v = (xx - yy) / p
    emb = np.cos(u * math.pi * 2) * np.cos(v * math.pi * 2)
    val = 0.5 + 0.28 * emb
    noise = rng(seed).uniform(-0.12, 0.12, (h, w))
    val = np.clip(val + noise, 0, 1)
    q = np.floor(val * 5 + bayer(h, w) - 0.5) / 4
    q = np.clip(q, 0, 1)
    cols = np.array([TIS_G[:3], mix(TIS, TIS_G, 0.4)[:3], TIS[:3], TIS_H[:3]], float)
    arr = np.zeros((h, w, 3))
    for c in range(3):
        arr[..., c] = np.interp(q, [0, 0.35, 0.7, 1], cols[:, c])
    img = Image.fromarray(np.concatenate([arr, np.full((h, w, 1), 255.0)], 2).astype(np.uint8), 'RGBA')
    d = ImageDraw.Draw(img)
    r = rng(seed + 1)
    for k in range(int(w * h / 900)):
        x, y = r.uniform(0, w), r.uniform(0, h)
        a = r.uniform(0, 6.28)
        L = r.uniform(5, 16) * scale
        pts = []
        for j in range(int(L)):
            pts.append((round(x), round(y)))
            a += r.uniform(-0.3, 0.3)
            x += math.cos(a)
            y += math.sin(a)
        d.line(pts, fill=TIS_G if r.uniform() < 0.6 else TIS_H)
    return img


def tissue_edge_layer(t, edge_y, seed=9):
    """Full-width tissue surface whose ragged lower edge sits at edge_y."""
    tex = tissue_texture()
    lay = new()
    lay.paste(tex.crop((0, int(max(0, H - edge_y)) % 40, W, int(max(0, H - edge_y)) % 40 + H)), (0, int(edge_y) - H))
    d = ImageDraw.Draw(lay)
    r = rng(seed)
    offs = r.uniform(-1, 1, 40)
    pts = []
    for x in range(-4, W + 8, 4):
        k = (x // 4) % 40
        yy = edge_y + 4 * math.sin(x * 0.07 + t * 3) + 3 * offs[k]
        pts.append((x, yy))
    # shadow band and frayed fibres along the edge
    for (x, y) in pts:
        d.rectangle([x, round(y) - 6, x + 3, round(y)], fill=TIS_G)
        d.rectangle([x, round(y) - 2, x + 3, round(y)], fill=TIS_S)
        if r.uniform() < 0.35:
            L = r.uniform(3, 9)
            d.line([(x + 1, round(y)), (x + 1 + r.uniform(-3, 3), round(y + L))], fill=TIS_G)
    poly = [(0, H + 50), (0, round(pts[0][1]))] + [(x, round(y) + 1) for x, y in pts] + [(W, H + 50)]
    d.polygon(poly, fill=(0, 0, 0, 0))
    return lay


# ------------------------------------------------------------------ trash can
@lru_cache(maxsize=None)
def trash_room():
    img = dither_gradient(W, H, [(0, C('#3E444D')), (0.55, C('#5E6670')), (0.75, C('#7F8FA0')), (1, C('#4C535C'))], steps=8)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 470, W, H], fill=C('#4F5660'))
    for x in range(0, W, 2):
        if (x // 2) % 3 == 0:
            d.point((x, 470 + (x * 7) % 60), fill=C('#5E6670'))
    d.line([(0, 470), (W, 470)], fill=C('#A7A399'))
    return img


def draw_can(img, cx, top, wob=0.0):
    d = ImageDraw.Draw(img)
    w_top, w_bot, hgt = 120, 98, 210
    k = wob
    poly = [(cx - w_top / 2 + k, top), (cx + w_top / 2 + k, top), (cx + w_bot / 2, top + hgt), (cx - w_bot / 2, top + hgt)]
    ell(d, cx, top + hgt + 2, w_bot / 2 + 12, 8, C('#30353C'))
    d.polygon([(round(a), round(b)) for a, b in poly], fill=C('#2A2F36'))
    inner = [(cx - w_top / 2 + 3 + k, top + 2), (cx + w_top / 2 - 3 + k, top + 2), (cx + w_bot / 2 - 3, top + hgt - 3), (cx - w_bot / 2 + 3, top + hgt - 3)]
    d.polygon([(round(a), round(b)) for a, b in inner], fill=C('#6E7682'))
    for i in range(7):
        u = (i + 0.5) / 7
        xa = lerp(cx - w_top / 2 + k, cx + w_top / 2 + k, u)
        xb = lerp(cx - w_bot / 2, cx + w_bot / 2, u)
        d.line([(round(xa), top + 10), (round(xb), top + hgt - 10)], fill=C('#5E6670'), width=3)
        d.line([(round(xa) - 2, top + 10), (round(xb) - 2, top + hgt - 10)], fill=C('#9AA4B0'), width=1)
    ell(d, cx + k, top, w_top / 2 + 5, 13, C('#2A2F36'))
    ell(d, cx + k, top, w_top / 2 + 3, 11, C('#A7AFB9'))
    ell(d, cx + k, top + 1, w_top / 2 - 3, 8, C('#1E2228'))


def tissue_ball(img, cx, cy, r, ang=0.0, seed=3):
    d = ImageDraw.Draw(img)
    rr = rng(seed)
    n = 11
    n = 15
    rad = rr.uniform(0.72, 1.18, n)
    poly = []
    for j in range(n):
        a = ang + j * 2 * math.pi / n
        poly.append((cx + math.cos(a) * r * rad[j], cy + math.sin(a) * r * rad[j]))
    d.polygon([(round(a) + 1, round(b) + 2) for a, b in poly], fill=TIS_S)
    d.polygon([(round(a), round(b)) for a, b in poly], fill=TIS_G)
    inner = [(cx + (a - cx) * 0.85 - r * 0.08, cy + (b - cy) * 0.85 - r * 0.1) for a, b in poly]
    d.polygon([(round(a), round(b)) for a, b in inner], fill=TIS)
    for j in range(0, n, 2):
        a = ang + j * 2 * math.pi / n
        d.line([(round(cx + math.cos(a) * r * 0.15), round(cy + math.sin(a) * r * 0.15)),
                (round(cx + math.cos(a + 0.3) * r * 0.8), round(cy + math.sin(a + 0.3) * r * 0.8))], fill=TIS_G)
    ell(d, cx - r * 0.35, cy - r * 0.4, r * 0.18, r * 0.12, TIS_H)


@lru_cache(maxsize=None)
def can_interior():
    img = dither_gradient(W, H, [(0, C('#A7A399')), (0.12, C('#7F8FA0')), (0.5, C('#5E6670')), (1, C('#2C3138'))], steps=9)
    d = ImageDraw.Draw(img)
    # curved metal ribs
    for i in range(9):
        x = 20 + i * 40
        d.arc([x - 200, -100, x + 200, 900], 250, 290, fill=C('#4A515A'), width=4)
        d.arc([x - 198, -100, x + 202, 900], 250, 290, fill=C('#8C99A8'), width=1)
    # opening light at top
    ell(d, 180, 20, 200, 60, C('#ECE9E1'))
    ell(d, 180, 26, 186, 50, C('#CFCFC7'))
    # floor of trash: crumpled tissue and paper scraps
    r = rng(77)
    for k in range(14):
        tissue_ball(img, r.uniform(-20, W + 20), r.uniform(520, 660), r.uniform(26, 48), r.uniform(0, 6), seed=k + 10)
    for k in range(4):
        x, y = r.uniform(0, W), r.uniform(500, 640)
        d.polygon([(x, y), (x + 18, y - 4), (x + 22, y + 8), (x + 3, y + 10)], fill=C('#7F8FA0'))
        d.line([(x + 2, y + 3), (x + 18, y)], fill=C('#A7A399'))
    return img
