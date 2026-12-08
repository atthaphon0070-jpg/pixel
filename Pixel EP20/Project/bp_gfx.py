"""BioPixel 4.2 - procedural pixel-art graphics core.

Everything is drawn at the internal working resolution (360x640) with
aliased (non-antialiased) primitives so the final 3x nearest-neighbour
upscale to 1080x1920 keeps crisp square pixels.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 360, 640


def C(h, a=255):
    h = h.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def mix(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(3)) + (255,)


def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def ease_out(u):
    u = clamp(u)
    return 1 - (1 - u) ** 3


def ease_in(u):
    u = clamp(u)
    return u ** 3


def ease_io(u):
    u = clamp(u)
    return u * u * (3 - 2 * u)


def lerp(a, b, u):
    return a + (b - a) * u


def new(w=W, h=H, col=(0, 0, 0, 0)):
    return Image.new('RGBA', (w, h), col)


def paste(base, spr, x, y):
    """Alpha composite spr onto base with top-left at (x,y), clipping safely."""
    x, y = int(round(x)), int(round(y))
    sw, sh = spr.size
    bw, bh = base.size
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(bw, x + sw), min(bh, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    crop = spr.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    base.alpha_composite(crop, dest=(x0, y0))


def ell(d, cx, cy, rx, ry, fill):
    if rx < 0.5 and ry < 0.5:
        d.point((round(cx), round(cy)), fill=fill)
        return
    d.ellipse([round(cx - rx), round(cy - ry), round(cx + rx), round(cy + ry)], fill=fill)


def seg(d, p, q, w1, w2, fill):
    """Tapered thick segment with round caps."""
    (x1, y1), (x2, y2) = p, q
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1e-6
    nx, ny = -dy / L, dx / L
    poly = [(x1 + nx * w1 / 2, y1 + ny * w1 / 2), (x2 + nx * w2 / 2, y2 + ny * w2 / 2),
            (x2 - nx * w2 / 2, y2 - ny * w2 / 2), (x1 - nx * w1 / 2, y1 - ny * w1 / 2)]
    d.polygon([(round(a), round(b)) for a, b in poly], fill=fill)
    ell(d, x1, y1, w1 / 2, w1 / 2, fill)
    ell(d, x2, y2, w2 / 2, w2 / 2, fill)


BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0


def bayer(h, w):
    return np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]


def dither_gradient(w, h, stops, steps=7, horizontal=False):
    """Vertical (or horizontal) gradient through colour stops, ordered-dithered
    into a limited number of bands (pixel-art look)."""
    n = w if horizontal else h
    pos = np.linspace(0, 1, n)
    xs = [s[0] for s in stops]
    cols = np.array([s[1][:3] for s in stops], dtype=float)
    out = np.zeros((h, w, 3))
    B = bayer(h, w)
    v = pos[None, :] if horizontal else pos[:, None]
    v = np.broadcast_to(v, (h, w))
    q = np.floor(v * steps + B) / steps
    q = np.clip(q, 0, 1)
    for c in range(3):
        out[..., c] = np.interp(q, xs, cols[:, c])
    a = np.full((h, w, 1), 255.0)
    return Image.fromarray(np.concatenate([out, a], axis=2).astype(np.uint8), 'RGBA')


def dither_alpha_layer(mask_alpha, color):
    """mask_alpha: HxW float in [0,1]; returns RGBA layer whose pixels are fully
    on/off according to an ordered dither of the alpha (keeps pixel crispness)."""
    h, w = mask_alpha.shape
    on = mask_alpha > bayer(h, w)
    arr = np.zeros((h, w, 4), np.uint8)
    arr[on] = color[:3] + (255,)
    return Image.fromarray(arr, 'RGBA')


def darken(img, amount, tint=(0, 0, 0)):
    a = np.asarray(img).astype(np.float32)
    rgb = a[..., :3] * (1 - amount) + np.array(tint, np.float32) * amount
    a = a.copy()
    a[..., :3] = rgb
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')


def grade(img, mul=(1, 1, 1), add=(0, 0, 0)):
    a = np.asarray(img).astype(np.float32).copy()
    a[..., :3] = a[..., :3] * np.array(mul, np.float32) + np.array(add, np.float32)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA')


def zoom_nearest(img, z, cx, cy):
    """Nearest-neighbour zoom about (cx,cy) keeping frame size."""
    if abs(z - 1) < 1e-3:
        return img
    w, h = img.size
    sw, sh = w / z, h / z
    x0 = clamp(cx - sw / 2, 0, w - sw)
    y0 = clamp(cy - sh / 2, 0, h - sh)
    if z > 1:
        return img.resize((w, h), Image.NEAREST, box=(x0, y0, x0 + sw, y0 + sh))
    small = img.resize((max(1, int(w * z)), max(1, int(h * z))), Image.NEAREST)
    out = new(w, h, (0, 0, 0, 255))
    paste(out, small, cx - small.size[0] / 2, cy - small.size[1] / 2)
    return out


_FONT_CACHE = {}


def font(size, bold=True):
    key = (size, bold)
    if key not in _FONT_CACHE:
        path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def pixel_text(img, x, y, text, size, fill, outline=None, anchor='mm'):
    d = ImageDraw.Draw(img)
    d.fontmode = '1'
    f = font(size)
    if outline:
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            d.text((x + ox, y + oy), text, font=f, fill=outline, anchor=anchor)
    d.text((x, y), text, font=f, fill=fill, anchor=anchor)


def rng(seed):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- particles
def particles(d, t, seed, n, origin, speed, life, color, grav=0.0, spread=(0, 2 * math.pi),
              size=(1, 2), drag=0.0, colors=None):
    """Deterministic burst of n particles emitted at t=0 from origin."""
    if t < 0 or t > life:
        return
    r = rng(seed)
    ang = r.uniform(spread[0], spread[1], n)
    sp = r.uniform(speed * 0.35, speed, n)
    sz = r.integers(size[0], size[1] + 1, n)
    lf = r.uniform(life * 0.5, life, n)
    ci = r.integers(0, len(colors) if colors else 1, n)
    for i in range(n):
        if t > lf[i]:
            continue
        k = t if drag <= 0 else (1 - math.exp(-drag * t)) / drag
        x = origin[0] + math.cos(ang[i]) * sp[i] * k
        y = origin[1] + math.sin(ang[i]) * sp[i] * k + 0.5 * grav * t * t
        c = colors[ci[i]] if colors else color
        s = int(sz[i])
        if t > lf[i] * 0.7 and s > 1:
            s -= 1
        d.rectangle([round(x), round(y), round(x) + s - 1, round(y) + s - 1], fill=c)


def dust_motes(d, t, seed, n, box, color, drift=(3, -2), size=1, twinkle=True):
    r = rng(seed)
    x0, y0, x1, y1 = box
    xs = r.uniform(x0, x1, n)
    ys = r.uniform(y0, y1, n)
    ph = r.uniform(0, 6.28, n)
    sp = r.uniform(0.5, 1.5, n)
    for i in range(n):
        x = x0 + (xs[i] - x0 + drift[0] * t * sp[i] + 4 * math.sin(t * 0.7 + ph[i])) % (x1 - x0)
        y = y0 + (ys[i] - y0 + drift[1] * t * sp[i] + 3 * math.cos(t * 0.9 + ph[i])) % (y1 - y0)
        if twinkle and math.sin(t * 2.3 + ph[i] * 3) < -0.6:
            continue
        d.rectangle([round(x), round(y), round(x) + size - 1, round(y) + size - 1], fill=color)


def speed_lines(d, t, seed, n, box, color, direction=(-1, 0), length=(8, 26), speed=900):
    r = rng(seed)
    x0, y0, x1, y1 = box
    ys = r.uniform(y0, y1, n)
    xs = r.uniform(0, 1, n)
    ls = r.uniform(length[0], length[1], n)
    w = x1 - x0
    for i in range(n):
        x = x0 + ((xs[i] * (w + 60) + direction[0] * speed * t) % (w + 60)) - 30
        y = ys[i]
        d.line([(round(x), round(y)), (round(x - direction[0] * ls[i]), round(y))], fill=color, width=1)


# ---------------------------------------------------------------- hero
PEARL = C('#F3F0E8')
P_SHADE = C('#B6C0CE')
P_SHADE2 = C('#8E9AAE')
P_OUT = C('#2B3446')
P_HI = C('#FFFFFF')
PUPIL = C('#151924')
MOUTH_IN = C('#5A2432')
TONGUE = C('#D86A6E')
SWEAT = C('#9FD4F0')

EXPR = {
    #          lid  pupil  brow_ang brow_raise mouth
    'neutral':  (0.0, 1.0, 0.0, 0.0, 'smile_s'),
    'confused': (0.0, 1.0, 0.0, 0.0, 'wavy'),
    'curious':  (0.0, 1.05, 0.0, 0.25, 'o'),
    'awkward':  (0.42, 0.9, -0.25, -0.1, 'flat'),
    'worried':  (0.0, 0.85, 0.55, 0.15, 'wavy'),
    'scared':   (0.0, 0.55, 0.7, 0.45, 'open'),
    'panic':    (0.0, 0.45, 0.8, 0.55, 'open'),
    'determined': (0.12, 1.0, -0.6, -0.1, 'flat'),
    'happy':    (0.0, 1.1, 0.35, 0.35, 'open_smile'),
    'relief':   (0.35, 1.0, 0.3, 0.0, 'smile'),
    'defeated': (0.55, 0.9, 0.5, -0.15, 'frown'),
    'dizzy':    (0.0, 1.0, 0.0, 0.0, 'wavy'),
    'shock':    (0.0, 0.5, 0.6, 0.6, 'o'),
}


def hero_sprite(s, facing=1, expr='neutral', look=(0.0, 0.0), mouth=None, blink=0.0,
                tail_phase=0.0, tail_amp=1.0, tail_len=1.0, sweat=False, squash=1.0,
                dizzy_t=None, tail_on=True):
    """Return (sprite, (ax, ay)) where (ax, ay) is the head centre in sprite coords."""
    rx, ry = 8.0 * s / squash ** 0.5, 6.2 * s * squash
    L = 30.0 * s * tail_len
    pad = int(6 * s + 8)
    wdt = int(2 * (rx + L) + 2 * pad)
    hgt = int(2 * max(ry, 6 * s) + 2 * pad + 8 * s)
    img = new(wdt, hgt)
    d = ImageDraw.Draw(img)
    x, y = wdt / 2, hgt / 2
    o = max(1.0, round(s * 0.55))
    f = facing

    # tail
    if tail_on:
        N = max(16, int(L / 1.2))
        pts = []
        for i in range(N):
            u = i / (N - 1)
            px = x - f * (rx * 0.85 + u * L)
            py = y + 0.6 * s + tail_amp * 4.2 * s * u ** 0.9 * math.sin(tail_phase - u * 7.0)
            wd = (2.9 * s) * (1 - u) ** 0.8 + 0.9
            pts.append((px, py, wd))
        for (px, py, wd) in pts:
            ell(d, px, py, wd / 2 + o, wd / 2 + o, P_OUT)
        for (px, py, wd) in pts:
            ell(d, px, py, wd / 2, wd / 2, P_SHADE)
        for (px, py, wd) in pts:
            ell(d, px, py - wd * 0.12, wd * 0.32, wd * 0.32, PEARL)
        # midpiece collar
        ell(d, x - f * rx * 0.9, y + 0.3 * s, 2.4 * s + o, 2.8 * s + o, P_OUT)
        ell(d, x - f * rx * 0.9, y + 0.3 * s, 2.4 * s, 2.8 * s, P_SHADE)
        ell(d, x - f * rx * 0.9, y - 0.3 * s, 1.5 * s, 1.7 * s, PEARL)

    # head
    ell(d, x, y, rx + o, ry + o, P_OUT)
    ell(d, x, y, rx, ry, P_SHADE2)
    ell(d, x - 0.06 * rx * f, y - 0.07 * ry, rx * 0.93, ry * 0.92, P_SHADE)
    ell(d, x - 0.13 * rx * f, y - 0.15 * ry, rx * 0.84, ry * 0.8, PEARL)
    ell(d, x - 0.42 * rx * f, y - 0.5 * ry, rx * 0.2, ry * 0.13, P_HI)

    lid, pscale, bang, braise, mtype = EXPR.get(expr, EXPR['neutral'])
    lid = max(lid, blink)
    # eyes
    ecx = x + f * 0.2 * rx
    ey = y - 0.12 * ry
    erx, ery = 0.25 * rx, 0.44 * ry
    if expr in ('panic', 'shock', 'scared'):
        erx *= 1.12
        ery *= 1.12
    for side in (-1, 1):
        ex = ecx + side * 0.34 * rx
        ell(d, ex, ey, erx + o, ery + o, P_OUT)
        ell(d, ex, ey, erx, ery, P_HI)
        if dizzy_t is not None:
            # spiral eyes
            for k in range(10):
                a = dizzy_t * 9 + k * 0.9
                rr = (k / 10) * erx * 0.9
                d.point((round(ex + math.cos(a) * rr), round(ey + math.sin(a) * rr * ery / erx)), fill=PUPIL)
        else:
            pr = erx * 0.58 * pscale
            prx = ex + look[0] * (erx - pr) * 0.9
            pry = ey + look[1] * (ery - pr) * 0.8 + 0.1 * ery
            ell(d, prx, pry, pr, pr * 1.12, PUPIL)
            if pr >= 1.6:
                ell(d, prx - pr * 0.35, pry - pr * 0.4, max(0.5, pr * 0.28), max(0.5, pr * 0.28), P_HI)
        if lid > 0.02:
            c = clamp(lid, 0, 1)
            if c >= 0.97:
                ell(d, ex, ey, erx + o, ery + o, P_OUT)
                ell(d, ex, ey, erx, ery, PEARL)
                d.line([(round(ex - erx), round(ey + ery * 0.2)), (round(ex + erx), round(ey + ery * 0.2))], fill=P_OUT, width=int(o))
            else:
                y0 = 2 * c - 1
                a1 = math.degrees(math.asin(y0))
                bb = [round(ex - erx), round(ey - ery), round(ex + erx), round(ey + ery)]
                d.chord(bb, 180 - a1, 360 + a1, fill=PEARL)
                ly = ey - ery + 2 * ery * c
                half = erx * math.sqrt(max(0.0, 1 - y0 * y0))
                d.line([(round(ex - half), round(ly)), (round(ex + half), round(ly))], fill=P_OUT, width=int(o))
        # brows
        inner = -side * f  # direction toward the face centre
        bx = ex
        by = ey - ery - o - 0.18 * ry - braise * 0.22 * ry
        bl = erx * 1.05
        tilt = bang * 0.22 * ry
        p_in = (bx - side * bl * 0.15 + (-side) * bl * 0.55, by + tilt)
        p_out = (bx + side * bl * 0.9, by - tilt * 0.6)
        if s >= 1.4:
            d.line([(round(p_in[0]), round(p_in[1])), (round(p_out[0]), round(p_out[1]))], fill=P_OUT,
                   width=max(1, int(round(o * 1.2))))

    # mouth
    mx = x + f * 0.22 * rx
    my = y + 0.5 * ry
    mw = 0.3 * rx
    mt = mtype
    openv = 0.0
    if mouth is not None:
        openv = mouth
    lw = max(1, int(round(o)))
    if mt in ('open', 'open_smile') and mouth is None:
        openv = 0.8
    if openv > 0.08 or mt in ('open', 'open_smile'):
        oh = max(1.0, ry * (0.1 + 0.42 * openv))
        ow = mw * (0.85 + 0.25 * openv) if mt != 'o' else mw * 0.6
        if mt == 'open_smile':
            bb = [round(mx - ow - o), round(my - oh * 0.5 - o), round(mx + ow + o), round(my + oh + o)]
            d.chord(bb, 0, 180, fill=P_OUT)
            bb2 = [round(mx - ow), round(my - oh * 0.5), round(mx + ow), round(my + oh)]
            d.chord(bb2, 0, 180, fill=MOUTH_IN)
            ell(d, mx, my + oh * 0.6, ow * 0.45, oh * 0.25, TONGUE)
        else:
            ell(d, mx, my + oh * 0.3, ow + o, oh + o, P_OUT)
            ell(d, mx, my + oh * 0.3, ow, oh, MOUTH_IN)
            if oh > 2.5:
                ell(d, mx, my + oh * 0.3 + oh * 0.5, ow * 0.55, oh * 0.35, TONGUE)
    else:
        bb = [round(mx - mw), round(my - mw * 0.6), round(mx + mw), round(my + mw * 0.6)]
        if mt in ('smile', 'smile_s'):
            d.arc(bb, 20, 160, fill=P_OUT, width=lw)
        elif mt == 'frown':
            bb = [round(mx - mw), round(my), round(mx + mw), round(my + mw * 1.1)]
            d.arc(bb, 200, 340, fill=P_OUT, width=lw)
        elif mt == 'o':
            ell(d, mx, my + 0.5, mw * 0.35 + o, mw * 0.45 + o, P_OUT)
            ell(d, mx, my + 0.5, mw * 0.35, mw * 0.45, MOUTH_IN)
        elif mt == 'wavy':
            pts = []
            for k in range(9):
                u = k / 8
                pts.append((round(mx - mw + 2 * mw * u), round(my + math.sin(u * 2 * math.pi * 1.5) * max(1, mw * 0.15))))
            d.line(pts, fill=P_OUT, width=lw)
        else:  # flat
            d.line([(round(mx - mw * 0.8), round(my)), (round(mx + mw * 0.8), round(my))], fill=P_OUT, width=lw)
    if sweat:
        sx, sy = x - f * 0.75 * rx, y - 0.7 * ry
        ell(d, sx, sy, 1.3 * s + 1, 1.8 * s + 1, P_OUT)
        ell(d, sx, sy, 1.3 * s, 1.8 * s, SWEAT)
        d.polygon([(round(sx - 1.1 * s), round(sy - 0.5 * s)), (round(sx + 1.1 * s), round(sy - 0.5 * s)), (round(sx), round(sy - 3 * s))], fill=SWEAT)
    return img, (x, y)


def draw_hero(base, x, y, s, angle=0.0, **kw):
    spr, (ax, ay) = hero_sprite(s, **kw)
    if abs(angle) > 0.5:
        w, h = spr.size
        spr = spr.rotate(angle, resample=Image.NEAREST, expand=False, center=(ax, ay))
    paste(base, spr, x - ax, y - ay)


# ---------------------------------------------------------------- bacteria
ROD = (C('#79C35E'), C('#4C8E3E'), C('#1D3A22'), C('#BDEB8E'))
COC = (C('#E6B94E'), C('#B0822F'), C('#3B2A14'), C('#FFE6A0'))
VIO = (C('#A487D6'), C('#6E55A0'), C('#2A2040'), C('#D8C8F5'))


def _face(d, x, y, s, look=(0, 0), expr='happy', mouth=None, out=None):
    erx, ery = 1.6 * s, 2.0 * s
    if expr in ('scared', 'shock'):
        erx, ery = 1.9 * s, 2.4 * s
    o = max(1, round(s * 0.45))
    for side in (-1, 1):
        ex = x + side * 2.1 * s
        ell(d, ex, y, erx + o, ery + o, out)
        ell(d, ex, y, erx, ery, P_HI)
        pr = erx * (0.45 if expr in ('scared', 'shock') else 0.62)
        ell(d, ex + look[0] * (erx - pr) * 0.8, y + look[1] * (ery - pr) * 0.7, pr, pr * 1.1, PUPIL)
        if expr in ('scared',) and s >= 1.5:
            d.line([(round(ex - erx), round(y - ery - o - 1 - side * 0.0)), (round(ex + erx * 0.6), round(y - ery - o - 1 - side * s * 0.6))], fill=out, width=o)
    my = y + 3.2 * s
    mw = 1.8 * s
    if mouth is not None and mouth > 0.08:
        oh = s * (0.5 + 1.8 * mouth)
        ell(d, x, my, mw + o, oh + o, out)
        ell(d, x, my, mw, oh, MOUTH_IN)
    elif expr in ('scared', 'shock'):
        ell(d, x, my, mw * 0.6 + o, mw * 0.8 + o, out)
        ell(d, x, my, mw * 0.6, mw * 0.8, MOUTH_IN)
    else:
        d.arc([round(x - mw), round(my - mw), round(x + mw), round(my + mw * 0.5)], 20, 160, fill=out, width=o)


def draw_rod(base, x, y, s, t=0.0, look=(0, 0), expr='happy', mouth=None, lean=0.0, squash=1.0):
    """Club-shaped (Corynebacterium-like) rod bacterium standing upright.
    (x, y) = bottom centre."""
    base_c, shade, out, hi = ROD
    d = ImageDraw.Draw(base)
    h = 15 * s * squash
    w_top, w_bot = 4.4 * s / squash ** 0.5, 3.4 * s / squash ** 0.5
    o = max(1, round(s * 0.5))
    N = 14
    pts = []
    for i in range(N):
        u = i / (N - 1)
        cx = x + lean * u * h * 0.35
        cy = y - w_bot - u * (h - w_bot - w_top)
        r = lerp(w_bot, w_top, u ** 1.3)
        pts.append((cx, cy, r))
    for cx, cy, r in pts:
        ell(d, cx, cy, r + o, r + o, out)
    for cx, cy, r in pts:
        ell(d, cx, cy, r, r, shade)
    for cx, cy, r in pts:
        ell(d, cx - r * 0.18, cy - r * 0.1, r * 0.8, r * 0.82, base_c)
    cx, cy, r = pts[-3]
    ell(d, cx - r * 0.45, cy - r * 0.5, r * 0.22, r * 0.3, hi)
    # granules (metachromatic granules, stylised)
    for k, u in enumerate((0.15, 0.4)):
        gx, gy, gr = pts[int(u * (N - 1))]
        ell(d, gx + gr * 0.3, gy, max(0.6, s * 0.5), max(0.6, s * 0.5), shade)
    fx, fy, _ = pts[int(0.7 * (N - 1))]
    _face(d, fx, fy - s, s * 0.8, look, expr, mouth, out)


def draw_coccus(base, x, y, s, t=0.0, look=(0, 0), expr='happy', pal=COC, n=4, mouth=None):
    """Grape-like cluster (Staphylococcus-like). (x,y)=bottom centre."""
    base_c, shade, out, hi = pal
    d = ImageDraw.Draw(base)
    r = 3.6 * s
    o = max(1, round(s * 0.5))
    offs = [(-0.9, -0.6), (0.9, -0.6), (0.0, -1.55), (0.0, 0.0), (-1.7, 0.2), (1.7, 0.25)][:max(n, 1)]
    offs = sorted(offs, key=lambda p: p[1])
    spheres = [(x + ox * r, y - r - 0.05 * s - (-oy) * r * 0.0 + oy * r * 1.0) for ox, oy in offs]
    for sx, sy in spheres:
        ell(d, sx, sy, r + o, r + o, out)
    for sx, sy in spheres:
        ell(d, sx, sy, r, r, shade)
        ell(d, sx - r * 0.15, sy - r * 0.15, r * 0.8, r * 0.8, base_c)
        ell(d, sx - r * 0.4, sy - r * 0.45, max(0.6, r * 0.2), max(0.6, r * 0.2), hi)
    fx, fy = x, y - r
    _face(d, fx, fy - 0.8 * s, s * 0.7, look, expr, mouth, out)


# ---------------------------------------------------------------- pubic louse
L_OUT = C('#1E1015')
L_BASE = C('#7B4B3A')
L_SHADE = C('#40252D')
L_MID = C('#5E3A33')
L_HI = C('#A8594A')
L_HI2 = C('#C98B6A')
L_LEG = C('#6A4034')
L_EYE = C('#E9A34C')
L_EYE2 = C('#FFD98A')


def _ik(a, t, l1, l2, bend):
    dx, dy = t[0] - a[0], t[1] - a[1]
    dist = math.hypot(dx, dy)
    dist = clamp(dist, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
    base_ang = math.atan2(dy, dx)
    cosk = (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)
    k = math.acos(clamp(cosk, -1, 1))
    ang = base_ang + bend * k
    knee = (a[0] + l1 * math.cos(ang), a[1] + l1 * math.sin(ang))
    dx2, dy2 = t[0] - knee[0], t[1] - knee[1]
    dd = math.hypot(dx2, dy2) or 1
    foot = (knee[0] + dx2 / dd * l2, knee[1] + dy2 / dd * l2)
    return knee, foot


def _claw(d, p, ang, size, openv, col_out, col, col_hi, o):
    """Crab-like grasping claw: a long curved sickle hook plus an opposing thumb."""
    tip = C('#E8CFA6')
    ell(d, p[0], p[1], size * 0.5 + o, size * 0.5 + o, col_out)
    ell(d, p[0], p[1], size * 0.5, size * 0.5, col)
    for jaw, sign in ((1.0, 1), (0.55, -1)):
        a2 = ang + sign * (0.55 + 0.9 * openv)
        pts = []
        for k in range(16):
            u = k / 15
            bend = a2 - sign * u * 2.0
            px = p[0] + math.cos(bend) * size * jaw * u * 2.1
            py = p[1] + math.sin(bend) * size * jaw * u * 2.1
            pts.append((px, py, (1 - u) ** 0.8 * size * 0.42 * jaw + 0.5, u))
        for a_, b_ in zip(pts[:-1], pts[1:]):
            seg(d, a_[:2], b_[:2], 2 * a_[2] + 2 * o, 2 * b_[2] + 2 * o, col_out)
        for a_, b_ in zip(pts[:-1], pts[1:]):
            seg(d, a_[:2], b_[:2], 2 * a_[2], 2 * b_[2], tip if a_[3] > 0.55 else col)
        px, py, r, u = pts[2]
        ell(d, px - 0.3 * r, py - 0.3 * r, max(0.5, r * 0.4), max(0.5, r * 0.4), col_hi)


def louse_default_feet(x, y, s, t, walk=0.0):
    feet = []
    for side in (-1, 1):
        for i, (fx, fy) in enumerate(((27, -16), (33, 6), (30, 26))):
            ph = t * 9 + i * 2.1 + (0 if side > 0 else 3.14)
            lift = walk * max(0, math.sin(ph)) * 6
            sw = walk * math.cos(ph) * 5
            feet.append((x + side * (fx + sw) * s, y + (fy - lift) * s))
    return feet


def draw_louse(base, x, y, s, t=0.0, feet=None, claw_open=None, eye_glow=1.0, eyes_open=1.0,
               roar=0.0, walk=0.0, rim=None, look=(0, 0), body_only=False):
    """Front/top view crab-like louse. (x,y) = body centre. Body ~40*s wide."""
    d = ImageDraw.Draw(base)
    o = max(1, round(s * 0.7))
    if feet is None:
        feet = louse_default_feet(x, y, s, t, walk)
    if claw_open is None:
        claw_open = [0.25 + 0.15 * math.sin(t * 3 + i) for i in range(6)]
    elif not isinstance(claw_open, (list, tuple)):
        claw_open = [claw_open] * 6
    anchors = []
    for side in (-1, 1):
        for i, (axo, ayo) in enumerate(((12, -9), (16, 1), (15, 10))):
            anchors.append((x + side * axo * s, y + ayo * s, side, i))
    # legs (drawn back to front: hind legs first)
    order = sorted(range(6), key=lambda k: -anchors[k][3])
    for k in order:
        ax, ay, side, i = anchors[k]
        fx, fy = feet[k]
        front = (i == 0)
        l1 = (14 if front else 17) * s
        l2 = (15 if front else 17) * s
        bend = -side  # knees upward/outward
        knee, foot = _ik((ax, ay), (fx, fy), l1, l2, bend)
        w1 = (3.2 if front else 5.6) * s
        w2 = (2.4 if front else 4.4) * s
        seg(d, (ax, ay), knee, w1 + 2 * o, w1 * 0.9 + 2 * o, L_OUT)
        seg(d, knee, foot, w2 + 2 * o, w2 * 0.8 + 2 * o, L_OUT)
        seg(d, (ax, ay), knee, w1, w1 * 0.9, L_LEG)
        seg(d, knee, foot, w2, w2 * 0.8, L_LEG)
        # leg highlight
        seg(d, (ax, ay - w1 * 0.2), (knee[0], knee[1] - w1 * 0.25), max(1, w1 * 0.25), max(1, w1 * 0.2), L_HI)
        ell(d, knee[0], knee[1], w1 * 0.55, w1 * 0.55, L_MID)
        # bristles
        if s >= 1.5:
            for u in (0.3, 0.6):
                bx = knee[0] + (foot[0] - knee[0]) * u
                by = knee[1] + (foot[1] - knee[1]) * u
                d.line([(round(bx), round(by)), (round(bx + side * 2 * s), round(by - 2.5 * s))], fill=L_OUT, width=max(1, int(s * 0.5)))
        ang = math.atan2(foot[1] - knee[1], foot[0] - knee[0])
        _claw(d, foot, ang, (3.4 if front else 6.4) * s, claw_open[k], L_OUT, L_BASE, L_HI2, o)
    if rim:
        rx_, ry_ = 21 * s, 16.5 * s
        ell(d, x + rim[0] * 2 * s, y + rim[1] * 2 * s, rx_ + o + 1, ry_ + o + 1, rim[2])
    # body
    rx, ry = 22 * s, 15 * s
    ell(d, x, y, rx + o, ry + o, L_OUT)
    ell(d, x, y, rx, ry, L_SHADE)
    ell(d, x, y - 1.5 * s, rx * 0.95, ry * 0.88, L_MID)
    ell(d, x - 1 * s, y - 3 * s, rx * 0.86, ry * 0.72, L_BASE)
    # segment lines on abdomen
    for k in range(3):
        yy = y + (2 + k * 4.2) * s
        ww = rx * (0.8 - k * 0.15)
        d.arc([round(x - ww), round(yy - 4 * s), round(x + ww), round(yy + 3 * s)], 25, 155, fill=L_SHADE, width=max(1, int(s * 0.6)))
    # spiracle dots / bristles
    for side in (-1, 1):
        for k in range(3):
            ell(d, x + side * (14 - k * 1.5) * s, y + (k * 4 + 1) * s, max(0.6, 0.8 * s), max(0.6, 0.8 * s), L_SHADE)
        if s >= 1.5:
            for k in range(4):
                bx = x + side * (rx * 0.92)
                by = y + (-6 + k * 5) * s
                d.line([(round(bx), round(by)), (round(bx + side * 2.2 * s), round(by - 1.5 * s))], fill=L_OUT, width=max(1, int(s * 0.5)))
    # highlight sheen
    ell(d, x - 8 * s, y - 8 * s, 5 * s, 2.4 * s, L_HI)
    ell(d, x - 9 * s, y - 8.8 * s, 2.2 * s, 1 * s, L_HI2)
    if body_only:
        return
    # head
    hx, hy = x, y - 15 * s
    # antennae
    for side in (-1, 1):
        a0 = (hx + side * 4 * s, hy - 4 * s)
        a1 = (hx + side * 8 * s, hy - 10 * s + math.sin(t * 4 + side) * s)
        a2 = (hx + side * 11 * s, hy - 12 * s + math.sin(t * 4 + side + 1) * 1.5 * s)
        seg(d, a0, a1, 1.6 * s + 2 * o, 1.4 * s + 2 * o, L_OUT)
        seg(d, a1, a2, 1.4 * s + 2 * o, 1.0 * s + 2 * o, L_OUT)
        seg(d, a0, a1, 1.6 * s, 1.4 * s, L_LEG)
        seg(d, a1, a2, 1.4 * s, 1.0 * s, L_LEG)
    ell(d, hx, hy, 10 * s + o, 7.5 * s + o, L_OUT)
    ell(d, hx, hy, 10 * s, 7.5 * s, L_SHADE)
    ell(d, hx - 0.5 * s, hy - 1 * s, 9 * s, 6.3 * s, L_BASE)
    ell(d, hx - 4 * s, hy - 4.2 * s, 3 * s, 1.2 * s, L_HI)
    # eyes - large, menacing, glowing
    for side in (-1, 1):
        ex, ey = hx + side * 5 * s, hy - 0.5 * s
        er = 3.8 * s
        glow = mix(L_SHADE, L_EYE, eye_glow)
        glow2 = mix(L_SHADE, L_EYE2, eye_glow)
        ell(d, ex, ey, er + o, er * 0.9 * max(0.15, eyes_open) + o, L_OUT)
        ell(d, ex, ey, er, er * 0.9 * max(0.12, eyes_open), glow)
        if eyes_open > 0.3:
            ell(d, ex - er * 0.25, ey - er * 0.25, er * 0.45, er * 0.35 * eyes_open, glow2)
            # slit pupil
            px = ex + look[0] * er * 0.35
            py = ey + look[1] * er * 0.3
            d.rectangle([round(px - max(0.5, 0.45 * s)), round(py - er * 0.75 * eyes_open), round(px + max(0.5, 0.45 * s)), round(py + er * 0.75 * eyes_open)], fill=L_OUT)
        # angry brow plate
        b_in = (ex - side * er * 1.0, ey - er * 0.55)
        b_out = (ex + side * er * 1.3, ey - er * 1.45)
        seg(d, b_in, b_out, 2.4 * s, 1.6 * s, L_OUT)
    # mouthparts
    mx, my = hx, hy + 5 * s
    if roar > 0.05:
        mh = 1.5 * s + roar * 3.5 * s
        ell(d, mx, my + mh * 0.4, 3.5 * s + o, mh + o, L_OUT)
        ell(d, mx, my + mh * 0.4, 3.5 * s, mh, C('#2A0F17'))
        for k in (-1, 1):
            d.polygon([(round(mx + k * 3 * s), round(my)), (round(mx + k * 1.2 * s), round(my)), (round(mx + k * 2.2 * s), round(my + 2.5 * s))], fill=L_EYE2)
    else:
        d.line([(round(mx - 2.5 * s), round(my)), (round(mx + 2.5 * s), round(my))], fill=L_OUT, width=max(1, int(s * 0.7)))
