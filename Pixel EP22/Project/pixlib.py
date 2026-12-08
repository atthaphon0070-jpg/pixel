"""BioPixel 4.4 pixel-art toolkit (EP.22).
Everything is drawn natively on a 360x640 virtual canvas (aliased, no smoothing)
and later integer-scaled x3 to 1080x1920.
"""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 360, 640
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0

# ---------------------------------------------------------------- colours
def hx(s, a=255):
    s = s.lstrip('#')
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), a)

PAL = dict(
    # Phase A  VIP party
    midnight=hx('1B102D'), violet=hx('7134BB'), pink=hx('F34CA9'), cyan=hx('43D9FF'),
    # Phase B golden ocean
    amber=hx('673716'), bronze=hx('B87516'), gold=hx('F5BB37'), champ=hx('FFF1AF'),
    # Phase C yeast
    beige=hx('D9BF8E'), honey=hx('DBA84B'), cream=hx('FFF0CA'), ambsh=hx('825120'),
    # Phase D disaster
    dbronze=hx('43231E'), burnt=hx('D36627'), gorange=hx('FFAA32'), foam=hx('FFF0C2'),
    # Phase E digestive
    burg=hx('39202D'), rose=hx('9B4C58'), tissue=hx('D98B83'), liquid=hx('E8B45D'),
    # hero
    pearl=hx('F3F5FA'), hshade=hx('B4BFD3'), hdeep=hx('8C98B2'), hout=hx('2A3250'),
    white=hx('FFFFFF'), pupil=hx('12162A'), mouth=hx('5B1F2E'), tongue=hx('E07A8A'),
    blush=hx('F59AB4'), sweat=hx('8FE3FF'),
)

def rgb(c):
    return c[:3]

def mix(c1, c2, t):
    return tuple(int(round(c1[i] + (c2[i] - c1[i]) * t)) for i in range(len(c1)))

def with_a(c, a):
    return (c[0], c[1], c[2], int(a))

# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x

def lin(t, t0, t1):
    return clamp((t - t0) / (t1 - t0)) if t1 != t0 else 1.0

def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)

def eout(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3

def ein(x):
    x = clamp(x)
    return x ** 3

def back_out(x, s=1.7):
    x = clamp(x) - 1
    return x * x * ((s + 1) * x + s) + 1

def keyframes(t, keys, f=ease):
    """keys: list of (time, value or tuple). Smoothly interpolated."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            u = f((t - t0) / (t1 - t0)) if t1 > t0 else 1
            if isinstance(v0, tuple):
                return tuple(a + (b - a) * u for a, b in zip(v0, v1))
            return v0 + (v1 - v0) * u
    return keys[-1][1]

# ---------------------------------------------------------------- dithered gradients
def dither_rows(colors_top_to_bottom_fn, h, w, xoff=0, yoff=0):
    """colors fn: returns (c0[h,3], c1[h,3], frac[h]) ; output uint8 [h,w,3] using Bayer."""
    c0, c1, fr = colors_top_to_bottom_fn
    ys = (np.arange(h)[:, None] + yoff) % 4
    xs = (np.arange(w)[None, :] + xoff) % 4
    thr = BAYER4[ys, xs]
    pick = fr[:, None] > thr
    out = np.where(pick[..., None], c1[:, None, :], c0[:, None, :])
    return out.astype(np.uint8)

def grad_stops(vals, stops):
    """vals: array of positions in [0,1]; stops: list of (pos, colour). Returns c0,c1,frac (banded)."""
    pos = np.array([s[0] for s in stops])
    cols = np.array([rgb(s[1]) for s in stops], dtype=np.float32)
    v = np.clip(vals, 0, 1)
    idx = np.clip(np.searchsorted(pos, v, side='right') - 1, 0, len(stops) - 2)
    p0, p1 = pos[idx], pos[idx + 1]
    f = np.where(p1 > p0, (v - p0) / np.maximum(p1 - p0, 1e-6), 0)
    # 3 sub-bands between stops for a stepped retro look, dithered between bands
    bands = 4
    fb = f * bands
    k = np.floor(fb)
    sub = fb - k
    ca = cols[idx] + (cols[idx + 1] - cols[idx]) * (k / bands)[:, None]
    cb = cols[idx] + (cols[idx + 1] - cols[idx]) * (np.minimum(k + 1, bands) / bands)[:, None]
    return ca, cb, sub

# ---------------------------------------------------------------- fonts / text
@lru_cache(maxsize=64)
def font(size, path=FONT_BOLD):
    return ImageFont.truetype(path, max(4, int(size)))

def ptext(d, xy, text, size, fill, anchor='la', outline=None, path=FONT_BOLD):
    """Aliased pixel text on the virtual canvas."""
    d.fontmode = '1'
    f = font(size, path)
    x, y = int(round(xy[0])), int(round(xy[1]))
    if outline is not None:
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            d.text((x + dx, y + dy), text, font=f, fill=outline, anchor=anchor)
    d.text((x, y), text, font=f, fill=fill, anchor=anchor)

# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, cx, cy, z, sx=W / 2, sy=H / 2):
        self.cx, self.cy, self.z, self.sx, self.sy = cx, cy, z, sx, sy

    def p(self, x, y):
        return ((x - self.cx) * self.z + self.sx, (y - self.cy) * self.z + self.sy)

    def pi(self, x, y):
        a, b = self.p(x, y)
        return (int(round(a)), int(round(b)))

    def s(self, v):
        return v * self.z

    def w(self, v):
        return max(1, int(round(v * self.z)))

    def rect(self, d, x0, y0, x1, y1, fill=None, outline=None, width=1):
        a = self.pi(x0, y0); b = self.pi(x1, y1)
        if b[0] < a[0] or b[1] < a[1]:
            return
        d.rectangle([a, (b[0] - 1 if b[0] > a[0] else b[0], b[1] - 1 if b[1] > a[1] else b[1])],
                    fill=fill, outline=outline, width=self.w(width) if outline else 0)

    def ell(self, d, x, y, rx, ry, fill=None, outline=None, width=1):
        a = self.p(x - rx, y - ry); b = self.p(x + rx, y + ry)
        if b[0] < -50 or a[0] > W + 50 or b[1] < -50 or a[1] > H + 50:
            return
        if b[0] - a[0] < 0.6 and b[1] - a[1] < 0.6:
            return
        d.ellipse([round(a[0]), round(a[1]), round(b[0]), round(b[1])], fill=fill, outline=outline,
                  width=self.w(width) if outline else 0)

    def poly(self, d, pts, fill=None, outline=None):
        d.polygon([self.pi(*p) for p in pts], fill=fill, outline=outline)

    def line(self, d, pts, fill, width=1.0):
        d.line([self.pi(*p) for p in pts], fill=fill, width=self.w(width))

# ---------------------------------------------------------------- sprite pasting
def paste(canvas, spr, anchor, pos, angle=0.0, flip=False):
    ax, ay = anchor
    if flip:
        spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
        ax = spr.width - 1 - ax
    if abs(angle) > 0.01:
        w0, h0 = spr.size
        dx, dy = ax - w0 / 2, ay - h0 / 2
        th = math.radians(angle)
        spr = spr.rotate(angle, resample=Image.NEAREST, expand=True)
        ndx = dx * math.cos(th) + dy * math.sin(th)
        ndy = -dx * math.sin(th) + dy * math.cos(th)
        ax, ay = spr.width / 2 + ndx, spr.height / 2 + ndy
    x = int(round(pos[0] - ax)); y = int(round(pos[1] - ay))
    sx0 = max(0, -x); sy0 = max(0, -y)
    sx1 = min(spr.width, canvas.width - x); sy1 = min(spr.height, canvas.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if sx0 or sy0 or sx1 < spr.width or sy1 < spr.height:
        spr = spr.crop((sx0, sy0, sx1, sy1))
    canvas.alpha_composite(spr, dest=(x + sx0, y + sy0))

# ---------------------------------------------------------------- HERO
DEFAULT_EXPR = dict(open=1.0, look=(0.0, 0.0), lid=0.0, lidb=0.0, brow=0.0, brow1=None, brow2=None,
                    raise_=0.0, mouth='smile', talk=0.0, pupil=1.0, sweat=False, blush=False,
                    anger=False, sx=1.0, sy=1.0, happy_eyes=False, spiral=False)

def E(**kw):
    e = dict(DEFAULT_EXPR)
    e.update(kw)
    return e

def _eye(d, im, cx, cy, ew, eh, e, rx, inner_right, which):
    OUT = PAL['hout']
    op = e['open']
    hh = max(1.0, eh * op)
    if e['happy_eyes']:
        w = max(1, int(round(rx / 11)))
        d.line([(cx - ew, cy + hh * 0.3), (cx, cy - hh * 0.5), (cx + ew, cy + hh * 0.3)], fill=OUT, width=w)
        return
    if op < 0.18:
        w = max(1, int(round(rx / 11)))
        d.line([(cx - ew, cy), (cx + ew, cy + 0.5)], fill=OUT, width=w)
        return
    box = [cx - ew - 1, cy - hh - 1, cx + ew + 1, cy + hh + 1]
    d.ellipse([round(v) for v in box], fill=OUT)
    # eye layer, masked to sclera
    x0, y0 = int(math.floor(cx - ew)), int(math.floor(cy - hh))
    ewi, ehi = int(math.ceil(2 * ew)) + 1, int(math.ceil(2 * hh)) + 1
    layer = Image.new('RGBA', (ewi, ehi), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    mask = Image.new('L', (ewi, ehi), 0)
    ImageDraw.Draw(mask).ellipse([round(cx - ew - x0), round(cy - hh - y0), round(cx + ew - x0), round(cy + hh - y0)], fill=255)
    ld.rectangle([0, 0, ewi, ehi], fill=PAL['white'])
    if e['spiral']:
        n = 14
        pts = []
        for i in range(n):
            a = i * 0.9 + which * 1.3
            r = (i / n) * min(ew, hh) * 0.95
            pts.append((cx - x0 + r * math.cos(a), cy - y0 + r * math.sin(a)))
        ld.line(pts, fill=PAL['pupil'], width=1)
    else:
        lx, ly = e['look']
        pr = max(1.0, ew * 0.70 * e['pupil'])
        px = cx - x0 + lx * ew * 0.48
        py = cy - y0 + ly * hh * 0.42
        ld.ellipse([round(px - pr), round(py - pr * 1.1), round(px + pr), round(py + pr * 1.1)], fill=PAL['pupil'])
        hl = max(1, int(round(pr * 0.38)))
        ld.rectangle([round(px - pr * 0.45), round(py - pr * 0.7), round(px - pr * 0.45) + hl - 1, round(py - pr * 0.7) + hl - 1], fill=PAL['white'])
        if pr >= 4:
            ld.point((round(px + pr * 0.35), round(py + pr * 0.45)), fill=PAL['white'])
    lid = e['lid']
    if lid > 0.01:
        ly_ = round(lid * ehi)
        ld.rectangle([0, 0, ewi, ly_], fill=PAL['pearl'])
        ld.line([(0, ly_), (ewi, ly_ + (1 if inner_right else -1) * 0)], fill=OUT, width=max(1, int(rx / 12)))
    lidb = e['lidb']
    if lidb > 0.01:
        ly_ = round((1 - lidb) * ehi)
        ld.rectangle([0, ly_, ewi, ehi], fill=PAL['pearl'])
        ld.line([(0, ly_), (ewi, ly_)], fill=OUT, width=1)
    layer.putalpha(mask)
    im.alpha_composite(layer, dest=(x0, y0))


def hero_sprite(rx, e=None, phase=0.0, tail_f=3.1, amp_f=0.36):
    """Iconic white swimmer facing RIGHT. Returns (RGBA image, anchor=head centre)."""
    e = e or DEFAULT_EXPR
    rx = max(3.0, float(rx))
    rxs = rx * e['sx']
    ry = rx * 0.80 * e['sy']
    tl = rx * tail_f
    amp = max(1.0, rx * amp_f)
    pad = int(rx * 1.2) + 6
    Wd = int(tl + 2 * rxs + 2 * pad)
    Hd = int(2 * max(ry, amp + rx * 0.4) + 2 * pad)
    hx_, hy_ = tl + rxs + pad, Hd / 2
    im = Image.new('RGBA', (Wd, Hd), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    OUT, PEARL, SH = PAL['hout'], PAL['pearl'], PAL['hshade']
    n = max(14, int(tl))
    pts = []
    for i in range(n + 1):
        u = i / n
        x = hx_ - rxs * 0.8 - u * tl
        a = amp * (0.12 + 0.88 * u)
        y = hy_ + a * math.sin(2 * math.pi * u * 1.25 - phase)
        wdt = rx * 0.30 * (1 - u) ** 0.85 + 0.55
        pts.append((x, y, wdt))
    for x, y, w in pts:
        d.ellipse([round(x - w - 1), round(y - w - 1), round(x + w + 1), round(y + w + 1)], fill=OUT)
    d.ellipse([round(hx_ - rxs - 1), round(hy_ - ry - 1), round(hx_ + rxs + 1), round(hy_ + ry + 1)], fill=OUT)
    for x, y, w in pts:
        d.ellipse([round(x - w), round(y - w), round(x + w), round(y + w)], fill=PEARL)
    # subtle tail underside shade
    for x, y, w in pts[: n // 2]:
        if w > 1.6:
            d.point((round(x), round(y + w - 0.5)), fill=SH)
    # head with lower-left blue-grey shading
    d.ellipse([round(hx_ - rxs), round(hy_ - ry), round(hx_ + rxs), round(hy_ + ry)], fill=SH)
    s = max(1.0, rx * 0.2)
    d.ellipse([round(hx_ - rxs + s), round(hy_ - ry), round(hx_ + rxs - 1), round(hy_ + ry - s)], fill=PEARL)
    if rx >= 7:
        s2 = s * 0.5
        d.arc([round(hx_ - rxs + 1), round(hy_ - ry + 1), round(hx_ + rxs - 1), round(hy_ + ry - 1)], 120, 200, fill=PAL['hdeep'], width=max(1, int(s2)))
    # specular highlight (top-back)
    d.ellipse([round(hx_ - rxs * 0.62), round(hy_ - ry * 0.78), round(hx_ - rxs * 0.12), round(hy_ - ry * 0.45)], fill=PAL['white'])
    # eyes
    ew = max(1.6, rx * 0.25)
    eh = max(2.0, rx * 0.33)
    e1 = (hx_ + rxs * 0.06, hy_ - ry * 0.12)
    e2 = (hx_ + rxs * 0.56, hy_ - ry * 0.16)
    if rx < 9:
        lx, ly = e['look']
        for (ex, ey) in (e1, e2):
            if e['open'] < 0.2 or e['happy_eyes']:
                d.line([(round(ex - 1), round(ey)), (round(ex + 1), round(ey))], fill=OUT)
            else:
                d.rectangle([round(ex + lx), round(ey - 1 + ly), round(ex + lx) + 1, round(ey + ly) + max(1, int(e['open']))], fill=PAL['pupil'])
        return im, (hx_, hy_)
    _eye(d, im, e1[0], e1[1], ew, eh, e, rx, True, 0)
    _eye(d, im, e2[0], e2[1], ew * 0.88, eh * 0.95, e, rx, False, 1)
    # brows
    bw = max(1, int(round(rx / 9)))
    for (ex, ey), inner_sign, key in ((e1, 1, 'brow1'), (e2, -1, 'brow2')):
        b = e[key] if e[key] is not None else e['brow']
        by = ey - eh * max(0.6, e['open']) - rx * 0.17 - e['raise_'] * rx * 0.14
        L = ew * 1.05
        xin, xout = ex + inner_sign * L * 0.9, ex - inner_sign * L
        yin = by - b * rx * 0.15
        yout = by + b * rx * 0.08
        d.line([(round(xout), round(yout)), (round(xin), round(yin))], fill=OUT, width=bw)
    # mouth
    mx, my = hx_ + rxs * 0.42, hy_ + ry * 0.47
    mw = max(1.5, rx * 0.30)
    lw = max(1, int(round(rx / 11)))
    talk = e['talk']
    shape = e['mouth']
    if talk > 0.12 or shape == 'open':
        o = max(talk, 0.55 if shape == 'open' else 0)
        hh = max(1.0, mw * 0.95 * o)
        ww = mw * (0.65 + 0.35 * o)
        d.ellipse([round(mx - ww - 1), round(my - hh - 1), round(mx + ww + 1), round(my + hh + 1)], fill=OUT)
        d.ellipse([round(mx - ww), round(my - hh), round(mx + ww), round(my + hh)], fill=PAL['mouth'])
        if hh >= 2.5:
            d.ellipse([round(mx - ww * 0.6), round(my + hh * 0.15), round(mx + ww * 0.6), round(my + hh)], fill=PAL['tongue'])
        if shape == 'grin' and hh >= 2:
            d.rectangle([round(mx - ww * 0.7), round(my - hh), round(mx + ww * 0.7), round(my - hh + max(1, hh * 0.3))], fill=PAL['white'])
    elif shape == 'smile':
        d.arc([round(mx - mw), round(my - mw * 0.9), round(mx + mw), round(my + mw * 0.5)], 20, 160, fill=OUT, width=lw)
    elif shape == 'grin':
        d.chord([round(mx - mw * 1.1), round(my - mw * 0.8), round(mx + mw * 1.1), round(my + mw * 0.9)], 0, 180, fill=OUT)
        d.chord([round(mx - mw * 1.1) + 1, round(my - mw * 0.8) + 1, round(mx + mw * 1.1) - 1, round(my + mw * 0.9) - 1], 0, 180, fill=PAL['mouth'])
        d.rectangle([round(mx - mw * 0.9), round(my + mw * 0.05), round(mx + mw * 0.9), round(my + mw * 0.05 + max(1, mw * 0.25))], fill=PAL['white'])
    elif shape == 'frown':
        d.arc([round(mx - mw), round(my - mw * 0.1), round(mx + mw), round(my + mw * 1.2)], 200, 340, fill=OUT, width=lw)
    elif shape == 'flat':
        d.line([(round(mx - mw * 0.8), round(my)), (round(mx + mw * 0.8), round(my))], fill=OUT, width=lw)
    elif shape == 'smirk':
        d.line([(round(mx - mw * 0.8), round(my + mw * 0.15)), (round(mx + mw * 0.5), round(my)), (round(mx + mw * 0.95), round(my - mw * 0.35))], fill=OUT, width=lw)
    elif shape == 'wavy':
        pts = [(mx - mw + i * mw / 3, my + (1 if i % 2 else -1) * max(1, mw * 0.18)) for i in range(7)]
        d.line([(round(a), round(b)) for a, b in pts], fill=OUT, width=lw)
    elif shape == 'o':
        r = max(1.5, mw * 0.45)
        d.ellipse([round(mx - r - 1), round(my - r * 1.2 - 1), round(mx + r + 1), round(my + r * 1.2 + 1)], fill=OUT)
        d.ellipse([round(mx - r), round(my - r * 1.2), round(mx + r), round(my + r * 1.2)], fill=PAL['mouth'])
    if e['blush']:
        for ex, ey in (e1, e2):
            by = ey + eh * 0.9 + 1
            bwid = max(1, ew * 0.7)
            d.rectangle([round(ex - bwid), round(by), round(ex + bwid), round(by + max(1, rx * 0.06))], fill=PAL['blush'])
    if e['sweat']:
        sx_, sy_ = hx_ - rxs * 0.35, hy_ - ry - rx * 0.18
        r = max(1.5, rx * 0.14)
        d.polygon([(sx_, sy_ - r * 2.2), (sx_ - r, sy_), (sx_ + r, sy_)], fill=PAL['sweat'])
        d.ellipse([round(sx_ - r), round(sy_ - r), round(sx_ + r), round(sy_ + r)], fill=PAL['sweat'])
        d.point((round(sx_ - r * 0.3), round(sy_ - r * 0.3)), fill=PAL['white'])
    if e['anger']:
        ax_, ay_ = hx_ - rxs * 0.45, hy_ - ry * 0.75
        r = max(2, rx * 0.16)
        red = hx('FF3B4E')
        for sgn in (-1, 1):
            d.line([(ax_ - r, ay_ + sgn * r * 0.3), (ax_ - r * 0.3, ay_ + sgn * r * 0.3), (ax_ - r * 0.3, ay_ + sgn * r)], fill=red, width=max(1, int(r / 3)))
            d.line([(ax_ + r, ay_ + sgn * r * 0.3), (ax_ + r * 0.3, ay_ + sgn * r * 0.3), (ax_ + r * 0.3, ay_ + sgn * r)], fill=red, width=max(1, int(r / 3)))
    return im, (hx_, hy_)


def draw_hero(canvas, x, y, rx, e=None, phase=0.0, angle=0.0, flip=False, **kw):
    spr, anc = hero_sprite(rx, e, phase, **kw)
    paste(canvas, spr, anc, (x, y), angle, flip)

# ---------------------------------------------------------------- YEAST (Saccharomyces cerevisiae inspired)
def yeast_sprite(r, mood='neutral', look=(0, 0), t=0.0, talk=0.0):
    r = float(r)
    pad = int(r * 0.9) + 4
    Wd = int(2 * r + 2 * pad + r * 0.8)
    Hd = int(2 * r + 2 * pad)
    cx, cy = pad + r, Hd / 2 + r * 0.12
    ry = r * 0.88
    im = Image.new('RGBA', (Wd, Hd), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    OUT = PAL['ambsh']
    wall = max(1, int(round(r / 10)))
    # bud (daughter cell) upper-right
    br = r * 0.40
    bx, by = cx + r * 0.78, cy - ry * 0.70
    d.ellipse([round(bx - br - wall - 1), round(by - br - wall - 1), round(bx + br + wall + 1), round(by + br + wall + 1)], fill=OUT)
    d.ellipse([round(cx - r - wall - 1), round(cy - ry - wall - 1), round(cx + r + wall + 1), round(cy + ry + wall + 1)], fill=OUT)
    # cell wall ring (honey) then cytoplasm (beige)
    d.ellipse([round(bx - br - wall), round(by - br - wall), round(bx + br + wall), round(by + br + wall)], fill=PAL['honey'])
    d.ellipse([round(cx - r - wall), round(cy - ry - wall), round(cx + r + wall), round(cy + ry + wall)], fill=PAL['honey'])
    d.ellipse([round(bx - br), round(by - br), round(bx + br), round(by + br)], fill=PAL['beige'])
    d.ellipse([round(cx - r), round(cy - ry), round(cx + r), round(cy + ry)], fill=PAL['beige'])
    # neck between mother & bud
    d.ellipse([round(cx + r * 0.55 - br * 0.5), round(cy - ry * 0.55 - br * 0.5), round(cx + r * 0.55 + br * 0.5), round(cy - ry * 0.55 + br * 0.5)], fill=PAL['beige'])
    # dithered lower shading
    arr = np.array(im)
    yy, xx = np.mgrid[0:Hd, 0:Wd]
    inside = ((xx - cx) / r) ** 2 + ((yy - cy) / ry) ** 2 < 0.92
    shade = inside & ((yy - cy) / ry - (xx - cx) / r * 0.3 > 0.35)
    thr = BAYER4[yy % 4, xx % 4]
    dmask = shade & (thr < 0.55)
    arr[dmask, :3] = rgb(hx('C4A472'))
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    # vacuole + granules
    d.ellipse([round(cx - r * 0.62), round(cy + ry * 0.05), round(cx - r * 0.22), round(cy + ry * 0.45)], fill=PAL['cream'], outline=hx('C9A86E'))
    rng = np.random.default_rng(7)
    for _ in range(int(6 + r / 3)):
        a = rng.uniform(0, 2 * math.pi); rr = rng.uniform(0.2, 0.8)
        gx, gy = cx + math.cos(a) * r * rr * 0.9, cy + math.sin(a) * ry * rr * 0.9
        if gy < cy - ry * 0.05 and abs(gx - cx) < r * 0.6:
            continue
        s = max(1, int(r / 14))
        d.rectangle([round(gx), round(gy), round(gx) + s - 1, round(gy) + s - 1], fill=hx('B38E55'))
    # bud scar ring on bud
    d.arc([round(bx - br * 0.5), round(by - br * 0.5), round(bx + br * 0.5), round(by + br * 0.5)], 0, 360, fill=hx('C9A86E'))
    # highlight
    d.arc([round(cx - r * 0.85), round(cy - ry * 0.85), round(cx + r * 0.3), round(cy + ry * 0.2)], 200, 250, fill=PAL['cream'], width=max(1, int(r / 9)))
    # face
    ew, eh = max(1.5, r * 0.13), max(2, r * 0.19)
    lx, ly = look
    for ex in (cx - r * 0.28, cx + r * 0.22):
        ey = cy - ry * 0.12
        if mood == 'happy':
            d.arc([round(ex - ew), round(ey - eh * 0.6), round(ex + ew), round(ey + eh * 0.8)], 200, 340, fill=hx('3B2412'), width=max(1, int(r / 12)))
            continue
        d.ellipse([round(ex - ew), round(ey - eh), round(ex + ew), round(ey + eh)], fill=hx('3B2412'))
        px, py = ex + lx * ew * 0.4 - ew * 0.3, ey + ly * eh * 0.3 - eh * 0.4
        s = max(1, int(round(ew * 0.55)))
        d.rectangle([round(px), round(py), round(px) + s - 1, round(py) + s - 1], fill=PAL['white'])
    # brows / mouth by mood
    mx, my = cx - r * 0.03, cy + ry * 0.3
    lw = max(1, int(r / 12))
    if mood == 'confused':
        d.line([(cx - r * 0.42, cy - ry * 0.42), (cx - r * 0.15, cy - ry * 0.38)], fill=OUT, width=lw)
        d.line([(cx + r * 0.08, cy - ry * 0.52), (cx + r * 0.36, cy - ry * 0.62)], fill=OUT, width=lw)
        d.ellipse([round(mx - r * 0.06), round(my - r * 0.05), round(mx + r * 0.06), round(my + r * 0.09)], fill=hx('5B2A1A'))
    elif mood == 'awkward':
        pts = [(mx - r * 0.2 + i * r * 0.08, my + (1 if i % 2 else -1) * max(1, r * 0.03)) for i in range(6)]
        d.line(pts, fill=hx('5B2A1A'), width=lw)
        d.line([(cx - r * 0.42, cy - ry * 0.40), (cx - r * 0.16, cy - ry * 0.46)], fill=OUT, width=lw)
        d.line([(cx + r * 0.08, cy - ry * 0.46), (cx + r * 0.34, cy - ry * 0.40)], fill=OUT, width=lw)
        # sweat drop
        sx_, sy_ = cx + r * 0.62, cy - ry * 0.05
        rr = max(1.5, r * 0.09)
        d.polygon([(sx_, sy_ - rr * 2.2), (sx_ - rr, sy_), (sx_ + rr, sy_)], fill=PAL['sweat'])
        d.ellipse([round(sx_ - rr), round(sy_ - rr), round(sx_ + rr), round(sy_ + rr)], fill=PAL['sweat'])
        for ex in (cx - r * 0.28, cx + r * 0.22):
            d.rectangle([round(ex - ew), round(cy + ry * 0.08), round(ex + ew), round(cy + ry * 0.08 + max(1, r * 0.04))], fill=PAL['blush'])
    elif mood == 'shock':
        d.ellipse([round(mx - r * 0.1), round(my - r * 0.1), round(mx + r * 0.1), round(my + r * 0.14)], fill=hx('5B2A1A'))
    else:  # neutral / happy
        if talk > 0.1:
            d.ellipse([round(mx - r * 0.1), round(my - r * 0.05), round(mx + r * 0.1), round(my + r * 0.05 + talk * r * 0.1)], fill=hx('5B2A1A'))
        else:
            d.arc([round(mx - r * 0.14), round(my - r * 0.12), round(mx + r * 0.14), round(my + r * 0.06)], 20, 160, fill=hx('5B2A1A'), width=lw)
        if mood == 'happy':
            for ex in (cx - r * 0.28, cx + r * 0.22):
                d.rectangle([round(ex - ew), round(cy + ry * 0.06), round(ex + ew), round(cy + ry * 0.06 + max(1, r * 0.04))], fill=PAL['blush'])
    return im, (cx, cy)


def draw_yeast(canvas, x, y, r, mood='neutral', look=(0, 0), angle=0.0, t=0.0):
    spr, anc = yeast_sprite(r, mood, look, t)
    paste(canvas, spr, anc, (x, y), angle)

# ---------------------------------------------------------------- generic pixel shapes
def star_pts(x, y, r, rot=-90):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = math.radians(rot + i * 36)
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    return pts


def draw_star(d, x, y, r, fill, outline=None):
    pts = [(round(a), round(b)) for a, b in star_pts(x, y, r)]
    if outline is not None:
        d.polygon([(round(a), round(b)) for a, b in star_pts(x, y, r + 1.5)], fill=outline)
    d.polygon(pts, fill=fill)


def bubble(d, x, y, r, base=None, a_fill=40, a_line=210, hl=True):
    base = base or PAL['champ']
    if r < 1.2:
        d.point((round(x), round(y)), fill=with_a(base, a_line))
        return
    box = [round(x - r), round(y - r), round(x + r), round(y + r)]
    w = 1 if r < 14 else 2
    d.ellipse(box, fill=with_a(base, a_fill), outline=with_a(base, a_line), width=w)
    if hl and r >= 2.5:
        d.arc([round(x - r * 0.72), round(y - r * 0.72), round(x + r * 0.72), round(y + r * 0.72)], 200, 255, fill=(255, 255, 255, 235), width=max(1, int(r / 9)))
        hs = max(1, int(r / 7))
        d.rectangle([round(x + r * 0.35), round(y + r * 0.35), round(x + r * 0.35) + hs - 1, round(y + r * 0.35) + hs - 1], fill=(255, 255, 255, 150))
