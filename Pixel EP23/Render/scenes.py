"""EP23 scene direction: environments, camera and acting, one function per frame time."""
import math
import numpy as np
from pxlib import *  # noqa

# ======================================================================= envelope (lip sync)
ENV = None
HERO_LINES = []


def set_envelope(env, lines):
    global ENV, HERO_LINES
    ENV = env
    HERO_LINES = [(a, b) for a, b, _, k in lines if k == 'H']


def talk_amt(t):
    if ENV is None:
        return 0.0
    if not any(a - 0.05 <= t <= b + 0.05 for a, b in HERO_LINES):
        return 0.0
    i = int(t * 30)
    if i < 0 or i >= len(ENV):
        return 0.0
    return float(np.clip(ENV[i] * 1.25, 0, 1))


# ======================================================================= palettes
WALL = P('#5e584c', '#7d7566', '#9c9381', '#bdb4a1', '#d6cfbf', '#e7e2d6', '#f4f1ea')
WATER_B = P('#151b17', '#1f2820', '#2b362b', '#3a4636', '#4a5a47', '#556a5b', '#61745c', '#73866b')
WATER_C = P('#17190f', '#262817', '#363a22', '#4a4f2e', '#5e6a42', '#6d7a4c', '#7d8656')
WATER_D = P('#0b1416', '#12232a', '#1c3439', '#284549', '#395b60', '#4d7378', '#74959b')
STAIN = C('#a28d6c')
RING = C('#7a6448')
FOAM = C('#d9ddd6')
FOAM2 = C('#b8c0b0')

rng = np.random.default_rng(23)
PART_X = rng.uniform(-500, 900, 700).astype(np.float32)
PART_Y = rng.uniform(4, 620, 700).astype(np.float32)
PART_K = rng.integers(0, 3, 700)
PART_PH = rng.uniform(0, 6.28, 700).astype(np.float32)

# bacteria population living under the surface (world coords)
BACS = []
_kinds = ['rod', 'rod', 'cocci', 'spiral', 'rod']
_cols = ['olive', 'teal', 'amber', 'violet', 'olive', 'teal']
_moods = ['curious', 'blank', 'curious', 'rude', 'blank']
for i in range(70):
    BACS.append(dict(x=float(rng.uniform(-150, 520)), y=float(rng.uniform(35, 420)),
                     kind=_kinds[i % 5], col=_cols[i % 6], s=float(rng.uniform(4, 9)),
                     ang=float(rng.uniform(-0.6, 0.6)), mood=_moods[i % 5], seed=float(i * 1.7),
                     vx=float(rng.uniform(-6, 6))))
ECOLI = dict(x=200.0, y=150.0, kind='rod', col='pink', s=10.0, ang=-0.25, mood='curious', seed=3.3, vx=0.0)


def surf_w(x, t, tilt=0.0, surge=0.0, camx=0.0):
    return (2.4 * np.sin(0.045 * x + 1.7 * t) + 1.3 * np.sin(0.13 * x - 2.6 * t)
            + tilt * (x - camx) + surge * (np.sin(0.03 * x - 7 * t) * 6 + np.sin(0.09 * x + 9 * t) * 3))


# ======================================================================= swamp (micro scale)
class Cam:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

    def s(self, wx, wy):
        return (wx - self.x) * self.z + 180, (wy - self.y) * self.z + 320


def swamp_bg(t, cam, spin=0.0, surge=0.0, tilt=0.0, phase='B'):
    z = cam.z
    wx = (XX + 0.5 - 180) / z + cam.x
    wy = (YY + 0.5 - 320) / z + cam.y
    xcol = (np.arange(W, dtype=np.float32) + 0.5 - 180) / z + cam.x
    sw = surf_w(xcol, t, tilt, surge, cam.x)
    sy = (sw - cam.y) * z + 320
    above = YY < sy[None, :]
    hgt = sw[None, :] - wy
    # ---- ceramic wall
    val = 0.5 + 0.32 * np.clip(hgt / 200, 0, 1) + 0.08 * np.sin(wx * 0.012 + 0.5)
    band = np.abs(((wx * 0.7 + wy * 0.45 + 4000) % 340) - 170)
    val = val + 0.22 * (band < 9) + 0.1 * ((band >= 9) & (band < 15))
    n1 = np.sin(wx * 0.13) * np.sin(wx * 0.051 + 1.3) + 0.55 * np.sin(wx * 0.31 + 2)
    streak = (n1 > 0.9) & (hgt < 8 + 34 * (0.5 + 0.5 * np.sin(wx * 0.07)))
    under_rim = hgt > 230
    val = val - 0.35 * np.clip((hgt - 230) / 40, 0, 1)
    wall = qramp(np.clip(val, 0, 1), WALL, BY)
    wall[streak & (BY < 0.75)] = STAIN
    ringm = (hgt > 1.5) & (hgt < 9 + 3 * np.sin(wx * 0.05)) & (BY < 0.8)
    wall[ringm] = RING
    # rim jet holes
    holes = ((((wx + 1000) % 46) - 23) / 6) ** 2 + ((hgt - 250) / 4) ** 2 < 1
    wall[holes] = C('#2a2620')
    # ---- water
    pal = {'B': WATER_B, 'C': WATER_C, 'D': WATER_D}[phase]
    depth = wy - sw[None, :]
    v = 0.86 - depth / 380
    rays = np.sin(0.04 * (wx + 0.55 * wy) + 0.4 * t + spin * t * 3)
    v = v + 0.07 * (rays > 0.75) * (depth < 260)
    v = v - 0.05 * np.sin(wx * 0.02 + wy * 0.03)
    if spin > 0:
        flow = np.sin(0.05 * wy + 0.012 * wx * 0 + (wx * 0.08 + t * 25 * spin))
        v = v + 0.09 * spin * (flow > 0.8)
    water = qramp(np.clip(v, 0, 1), pal, BY)
    cv = np.where(above[..., None], wall, water).astype(np.float32)
    # surface line
    syi = np.round(sy).astype(int)
    cols = np.arange(W)
    for o, col in ((0, FOAM), (1, FOAM2), (2, pal[3])):
        yy = syi + o
        m = (yy >= 0) & (yy < H)
        if o == 0:
            m &= (BY[np.clip(yy, 0, H - 1), cols] < 0.85)
        cv[yy[m], cols[m]] = col
    return cv, sy


def particles(cv, t, cam, sy, spin=0.0, dens=1.0):
    n = int(len(PART_X) * dens)
    x = PART_X[:n] + 7 * np.sin(t * 0.4 + PART_PH[:n]) - spin * spin * t * 60
    y = PART_Y[:n] + 4 * np.sin(t * 0.7 + PART_PH[:n] * 1.3)
    x = (x - cam.x + 1400) % 1400 - 500 + cam.x
    sx, syy = cam.s(x, y)
    m = (sx >= 0) & (sx < W) & (syy >= 0) & (syy < H)
    sx, syy, k = sx[m], syy[m], PART_K[:n][m]
    below = syy > sy[np.clip(sx.astype(int), 0, W - 1)] + 2
    sx, syy, k = sx[below], syy[below], k[below]
    w = 2 if cam.z > 2.2 else 1
    cols = [C('#8a9a72'), C('#2a2a1c'), C('#a28d6c')]
    for kk in range(3):
        mm = k == kk
        pts(cv, sx[mm], syy[mm], cols[kk], w, 0.8)
        if spin > 0.3:
            for j in range(1, int(spin * 5)):
                pts(cv, sx[mm] + j * cam.z, syy[mm], cols[kk], 1, 0.5 / j)


def submerge(cv, bg, sy, phase='B', amt=0.45):
    """Tint pixels drawn over the background that lie below the water line."""
    below = YY > sy[None, :] + 1
    drawn = np.any(np.abs(cv - bg) > 1, axis=2)
    m = below & drawn
    col = {'B': C('#3a4a38'), 'C': C('#3d4126'), 'D': C('#1f3a3f')}[phase]
    cv[m] = cv[m] * (1 - amt) + col * amt


# --------------------------------------------------------------- floating set pieces (world coords)
FLOATS = [
    ('paper', -95, 13), ('chili', -60, 9), ('corn', -150, 9), ('debris', -210, 10),
    ('chili', 75, 20), ('basil', 160, 56), ('corn', 240, 16), ('debris', 300, 15),
    ('basil', 410, 26), ('chili', 470, 12), ('debris', 520, 11), ('corn', 30, 7), ('basil', -30, 14),
]


def float_pose(i, t, spin, tilt, surge, camx):
    kind, x, s = FLOATS[i]
    x = x + 3 * math.sin(t * 0.35 + i)
    ang = 0.06 * math.sin(t * 1.3 + i * 2)
    if spin > 0:
        x = x - spin * spin * (t - 39.4) * 55 * (0.6 + 0.4 * hash1(i))
        ang += spin * (t - 39.4) * (1.5 + hash1(i + 3)) * (1 if i % 2 else -1)
    y = float(surf_w(x, t, tilt, surge, camx))
    return kind, x, y, s, ang


def draw_float(cv, kind, sx, sy, s, ang, z, t, i=0, shine=False):
    if kind == 'basil':
        basil(cv, sx, sy - s * 0.12 * z, s * z, s * 0.28 * z, ang, shine=shine)
    elif kind == 'corn':
        corn(cv, sx, sy - s * 0.3 * z, s * z, ang)
    elif kind == 'chili':
        chili(cv, sx, sy - s * 0.1 * z, s * z, ang + 0.25, stem=(i % 2 == 0))
    elif kind == 'debris':
        debris(cv, sx, sy, s * z, seed=i * 1.3, ang=ang)
    elif kind == 'paper':
        paper(cv, sx, sy, s * z, ang)


def bubbles(cv, t, cam, sy, n=40, spin=0.0, seed=0):
    for i in range(n):
        h = hash1(i * 3.1 + seed)
        bx = -200 + 900 * h
        speed = 14 + 20 * hash1(i + 9.2)
        y0 = 420 - ((t * speed + 500 * hash1(i + 1.3)) % 420)
        bx += 3 * math.sin(t * 3 + i)
        if spin > 0:
            a = t * 4 * spin + i
            bx += math.cos(a) * 30 * spin
            y0 += math.sin(a) * 15 * spin
        x, y = cam.s(bx, y0)
        if 0 <= x < W and 0 <= y < H and y > sy[int(clamp(x, 0, W - 1))] + 2:
            r = (1.0 + 2.5 * hash1(i + 5.5)) * cam.z * 0.7
            ring(cv, x, y, r, C('#c8d4c0'), 0.75, hi=WHITE)


# --------------------------------------------------------------- splash particles
def splash(cv, t, t0, x, y, z, n=46, power=1.0, col=None):
    dt = t - t0
    if dt < 0 or dt > 1.3:
        return
    cols = [C('#d9ddd6'), C('#9aa88c'), C('#61745c'), C('#a28d6c')]
    for i in range(n):
        a = -math.pi / 2 + (hash1(i + 0.3) - 0.5) * 2.4
        sp = (50 + 140 * hash1(i + 7.7)) * power
        px = x + math.cos(a) * sp * dt * z
        py = y + (math.sin(a) * sp * dt + 260 * dt * dt) * z
        r = (0.8 + 2.2 * hash1(i + 2.2)) * z * 0.6 * (1 - dt / 1.3)
        disc(cv, px, py, max(r, 0.7), cols[i % 4] if col is None else col)


# ======================================================================= overview (macro scale)
CERAMIC = P('#6d665a', '#8f8676', '#b3aa98', '#cfc8b8', '#e7e2d6', '#f7f5ef')
TILE = P('#9c9584', '#c4bdaa', '#d8d2c2', '#e4dfd2')


def overview(t, camx, camy, z):
    wx = (XX + 0.5 - 180) / z + camx
    wy = (YY + 0.5 - 320) / z + camy
    # wall tiles + floor
    tx = (wx % 34)
    ty = (wy % 34)
    grout = (tx < 1.6) | (ty < 1.6)
    v = 0.75 - 0.25 * np.clip((wy - 0) / 500, 0, 1) + 0.05 * np.sin(wx * 0.03)
    cv = qramp(np.clip(v, 0, 1), TILE, BY)
    cv[grout] = C('#8a8372')
    floor = wy > 520
    fv = 0.45 + 0.1 * np.sin(wx * 0.05 + wy * 0.05)
    fl = qramp(np.clip(fv, 0, 1), P('#5e4a3e', '#7a6450', '#a28d6c', '#bba585'), BY)
    fg = ((np.abs(((wx + wy) % 44) - 22) < 1.2) | (np.abs(((wx - wy) % 44) - 22) < 1.2))
    fl[fg] = C('#4a3a2e')
    cv = np.where(floor[..., None], fl, cv).astype(np.float32)
    cv[floor & (wy < 523)] = C('#3a2e26')

    def S(x, y):
        return (x - camx) * z + 180, (y - camy) * z + 320
    # pedestal + floor shadow
    x, y = S(180, 548)
    shape(cv, x, y, 92 * z, 16 * z, 0, P('#2e241e', '#3a2e26'), None, alpha=0.7)
    x, y = S(180, 450)
    shape(cv, x, y, 66 * z, 108 * z, 0, CERAMIC, C('#3a352d'), kind='super', p=3.2, spec=WHITE)
    # tank
    x, y = S(180, 128)
    shape(cv, x, y, 92 * z, 62 * z, 0, CERAMIC, C('#3a352d'), kind='super', p=6, spec=WHITE)
    x, y = S(180, 70)
    shape(cv, x, y, 100 * z, 14 * z, 0, CERAMIC, C('#3a352d'), kind='super', p=5, spec=WHITE)
    x, y = S(214, 70)
    shape(cv, x, y, 9 * z, 4 * z, 0, P('#8f8676', '#cfc8b8', '#f7f5ef'), C('#3a352d'))
    # seat outer
    x, y = S(180, 300)
    shape(cv, x, y, 152 * z, 94 * z, 0, CERAMIC, C('#3a352d'), spec=WHITE, light=(-0.3, -0.9))
    # bowl opening (interior)
    shape(cv, x, y, 122 * z, 70 * z, 0, P('#7d7566', '#9c9381', '#bdb4a1', '#d6cfbf'), C('#4a443a'),
          light=(0.3, 0.9))
    # waterline ring + water
    x, y = S(180, 322)
    shape(cv, x, y, 84 * z, 39 * z, 0, P('#6d5a3f', '#8a7556', '#a28d6c'), None)
    xw, yw = S(180, 324)
    shape(cv, xw, yw, 78 * z, 35 * z, 0, WATER_B[2:7], C('#2b362b'), light=(0.2, -0.9))
    # floating specks in the bowl water
    for i in range(26):
        a = hash1(i) * 6.28 + t * 0.25
        rr = 0.75 * math.sqrt(hash1(i + 4))
        px, py = S(180 + math.cos(a) * 74 * rr, 324 + math.sin(a) * 31 * rr)
        col = [CHILI_T[2], BASIL_T[2], CORN_T[2], DEBRIS_T[2], CORN_T[3]][i % 5]
        r = (1.2 + 1.5 * hash1(i + 8)) * z
        if i % 5 == 1:
            basil(cv, px, py, r * 2.2, r * 0.8, a)
        elif i % 5 == 2:
            corn(cv, px, py, r * 1.1)
        else:
            disc(cv, px, py, r, col)
    # glints
    for i in range(6):
        px, py = S(130 + i * 17, 312 + 3 * math.sin(i * 2 + t * 2))
        pts(cv, [px], [py], WHITE, max(1, int(z)))
    return cv


# ======================================================================= vortex (flush scale)
def vortex_bg(t, cx, cy, z, rot, strength=1.0, hole=14.0, bowl=True):
    dx = (XX + 0.5 - cx) / z
    dy = (YY + 0.5 - cy) / z / 0.8
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    th = np.arctan2(dy, dx)
    ph = th * 3 + 7.5 * np.log(r + 1) * strength - t * 7 * strength - rot
    b = np.sin(ph)
    f = np.sin(th * 9 + 18 * np.log(r + 1) - t * 13)
    shade = np.clip((r - hole) / 160, 0, 1) ** 0.55
    v = 0.1 + 0.62 * shade + 0.17 * b + 0.06 * f
    cv = qramp(np.clip(v, 0, 1), WATER_D, BY)
    foam = (b > 0.9) & (r > hole + 8) & (BY < 0.8)
    cv[foam] = FOAM
    foam2 = (f > 0.93) & (r > hole + 20) & (BY < 0.5)
    cv[foam2] = C('#74959b')
    sl = (b > 0.55) & (b < 0.7) & (BY < 0.35) & (r > 40)
    cv[sl] = C('#6a4f41')
    cv[r < hole] = C('#050a0b')
    cv[(r >= hole) & (r < hole + 2.5)] = C('#0f1c1f')
    if bowl:
        R0 = 172
        rb = r - R0
        cer = rb > 0
        cvv = 0.48 + 0.42 * np.clip(rb / 90, 0, 1) - 0.2 * np.clip((rb - 95) / 20, 0, 1)
        hl = np.abs(np.sin(th - 2.3)) > 0.97
        cvv = cvv + 0.18 * hl
        cerc = qramp(np.clip(cvv, 0, 1), WALL, BY)
        ringm = (rb > 0) & (rb < 7) & (BY < 0.8)
        cerc[ringm] = RING
        cv = np.where(cer[..., None], cerc, cv)
        edge = (rb > -2) & (rb <= 0)
        cv[edge] = FOAM
    return cv.astype(np.float32)


# ======================================================================= science panel
def tube_path(p):
    x = 52 + 256 * p
    y = 255 + 46 * math.sin(p * 2 * math.pi * 1.25 + 0.3)
    return x, y


def science_panel(cv, t, t0, t1):
    k_in = ease(t, t0, t0 + 0.35)
    k_out = ease(t, t1 - 0.3, t1)
    off = (1 - k_in) * -420 + k_out * 420
    if k_in <= 0 or k_out >= 1:
        return
    # dim the world
    cv *= 1 - 0.45 * (k_in - k_out)
    ox = off
    x0, x1, y0, y1 = 18 + ox, 342 + ox, 118, 402
    polyfill(cv, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], C('#16201c'), alpha=0.9)
    for d, col in ((0, C('#d9ddd6')), (2, C('#5e6a42'))):
        polyline(cv, [x0 + d, x1 - d, x1 - d, x0 + d, x0 + d], [y0 + d, y0 + d, y1 - d, y1 - d, y0 + d], col)
    ptext(cv, "DIGESTION", 180 + ox, 132, C('#e7e2d6'), 2, center=True)
    # tube
    ps = np.linspace(0, 1, 140)
    for rad, col in ((17, C('#3a1a1e')), (15, C('#8a4a52')), (11, C('#b8686c')), (5, C('#d48a86'))):
        for p in ps:
            x, y = tube_path(p)
            disc(cv, x + ox, y - (rad == 5) * 4, rad, col)
    # food items: (kind, enter time)
    items = [('corn', t0 + 0.2), ('soft', t0 + 0.75), ('fiber', t0 + 1.25)]
    dur = 3.4
    for kind, te in items:
        p = (t - te) / dur
        if p < -0.08:
            continue
        pp = clamp(p, 0, 1)
        x, y = tube_path(pp)
        if p < 0:
            x, y = 52 + p * 300, 255
        if p > 1:
            x, y = item_slot(kind, p)
        x += ox
        if kind == 'corn':
            hollow = ease(p, 0.15, 0.6)
            corn(cv, x, y, 11, 0.6 * math.sin(t * 3), hollow=hollow * 0.85)
            if 0.12 < p < 0.62:
                for j in range(5):
                    a = t * 5 + j * 1.3
                    pts(cv, [x + math.cos(a) * 14], [y + math.sin(a) * 10], CORN_T[4], 1, 0.8)
        elif kind == 'soft':
            r = 9 * (1 - ease(p, 0.1, 0.55))
            if r > 0.6:
                shape(cv, x, y, r, r * 0.8, 0, P('#7a5a3a', '#a8865a', '#d4b484', '#f0dcb0'), C('#3a2614'), kind='blob', seed=3)
            if 0.1 < p < 0.75:
                for j in range(8):
                    a = j * 0.8 + p * 9
                    d = (p - 0.1) * 60
                    pts(cv, [x - d * 0.6 + math.cos(a) * d * 0.4], [y + math.sin(a) * d * 0.3], C('#d4b484'), 1,
                        max(0, 1 - (p - 0.1) / 0.65))
        elif kind == 'fiber':
            basil(cv, x, y, 14, 3.5, 0.35 * math.sin(t * 4) - 0.2)
    # labels
    def label(txt, kind, item_te, t_show, dy):
        if t < t_show:
            return
        p = (t - item_te) / dur
        if p > 1:
            x, y = item_slot(kind, p)
            dy = 20
        else:
            x, y = tube_path(clamp(p, 0, 1))
        x += ox
        ly = y + dy
        if dy < 0:
            line(cv, x, y - 11, x, ly + 16, C('#e7e2d6'))
        tw = text_width(txt, 2)
        lx = clamp(x, 26 + tw / 2 + ox, 334 - tw / 2 + ox)
        ptext(cv, txt, lx, ly, C('#f0d872') if 'CORN' in txt else C('#9cc47a'), 2, center=True)
    label("CORN HULL", 'corn', t0 + 0.2, t0 + 0.95, -32)
    label("PLANT FIBER", 'fiber', t0 + 1.25, t0 + 1.95, 18)
    if t > t0 + 3.0:
        ptext(cv, "NOT FULLY BROKEN DOWN", 180 + ox, 154, C('#e7e2d6'), 1, center=True)


def item_slot(kind, p):
    ex, ey = tube_path(1)
    tx, ty = {'corn': (250, 348), 'fiber': (110, 348), 'soft': (200, 348)}[kind]
    k = smooth((p - 1) / 0.12)
    return lerp(ex, tx, k), lerp(ey, ty, k) - 20 * math.sin(math.pi * k)
