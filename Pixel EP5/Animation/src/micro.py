"""Cellular-scale world: skin cross-section, splinter, vessels, nerves,
immune response and repair.  Every state is a pure function of time so
frames can be rendered in any order / in parallel.

World units ~ 1 micrometre-ish "cell pixels".  Surface of the skin at y=0,
y grows downward into the body.
"""
import numpy as np
from PIL import Image, ImageDraw
from common import (clamp, sstep, ease_io, ease_out, ease_in, lerp, fbm, vnoise, hexpal, ramp, bayer,
                    blur, keyframes)
from cells import draw_cell, draw_bacterium, draw_debris, EXPR, mix_expr
from timeline import PW, PH, EXTRACT_T

RNG = np.random.default_rng(5)

# ------------------------------------------------------------------ anatomy constants
SPL_S = np.array([200.0, 0.0])                 # entry point on the surface
AX = np.array([0.42, 1.0]); AX = AX / np.linalg.norm(AX)
NRM = np.array([AX[1], -AX[0]])                # perpendicular
DEPTH_FULL = 330.0
HW_MAX = 30.0
CORN_BOT = 26.0
CAP_Y, CAP_R = 352.0, 12.0
VEN_Y, VEN_R = 700.0, 54.0
INJ = SPL_S + AX * 170                          # injury centre (for swelling)


def bm_y(x):
    return 212 + 20 * np.sin(x / 52.0 + 0.6)


def cap_y(x):
    return CAP_Y + 12 * np.sin(x / 70.0)


def ven_y(x):
    return VEN_Y + 10 * np.sin(x / 150.0)


# ------------------------------------------------------------------ global state curves
def spl_depth(t):
    if t < 3.4:
        return 120.0
    if t < 6.0:
        u = (t - 3.4) / 2.6
        return 120 + (DEPTH_FULL - 120) * float(ease_out(u)) + 6 * np.sin(u * np.pi) * (u > 0.85)
    if t < EXTRACT_T - 0.45:
        return DEPTH_FULL
    if t < EXTRACT_T + 1.2:
        u = (t - (EXTRACT_T - 0.45)) / 1.65
        return DEPTH_FULL - 900 * float(ease_in(u))
    return -2000.0


def inflammation(t):
    up = sstep(21.0, 33.0, t)
    down = 1 - 0.3 * sstep(EXTRACT_T, 46.0, t) - 0.7 * sstep(46.5, 51.5, t)
    return float(up * down)


def healing(t):
    return float(sstep(46.4, 52.6, t))


def spl_hw(u):
    return HW_MAX * clamp(u / 200.0) ** 0.75


def spl_frame(px, py, depth):
    tip = SPL_S + AX * depth
    rx, ry = px - tip[0], py - tip[1]
    u = -(rx * AX[0] + ry * AX[1])
    v = rx * NRM[0] + ry * NRM[1]
    return u, v


def splinter_push(p, r, depth, strength=1.0):
    """Displace a point out of the splinter wedge (cells are pushed aside)."""
    if depth < -200:
        return p
    u, v = spl_frame(p[0], p[1], depth)
    y_surf_ok = p[1] > -5
    if not y_surf_ok:
        return p
    margin = r * 0.95 + 2
    if u > 0:
        hw = spl_hw(u)
        gap = hw + margin - abs(v)
        if gap > 0:
            s = 1.0 if v >= 0 else -1.0
            return p + NRM * s * gap * strength
    else:
        dd = np.hypot(u, v)
        if dd < margin:
            tip = SPL_S + AX * depth
            dirv = (p - tip) / (dd + 1e-6)
            return p + dirv * (margin - dd) * strength
    return p


# ------------------------------------------------------------------ population
def _gen_tissue():
    cells = []
    # corneocytes (dead, flattened, no faces)
    for row, y in enumerate((5.0, 13.0, 21.0)):
        x = -520.0 + row * 15
        while x < 1050:
            w = RNG.uniform(19, 24)
            cells.append(dict(kind='corneo', p0=np.array([x, y + RNG.uniform(-1, 1)]), r=w, sx=1.0, sy=0.2,
                              ph=RNG.uniform(0, 6), face=False))
            x += w * 1.9
    # keratinocytes
    y = 44.0
    row = 0
    while y < 240:
        x = -520.0 + (row % 2) * 16 + RNG.uniform(-4, 4)
        while x < 1050:
            r = RNG.uniform(13.5, 16.0)
            pp = np.array([x + RNG.uniform(-3, 3), y + RNG.uniform(-3, 3)])
            if pp[1] < bm_y(pp[0]) - 13:
                basal = pp[1] > bm_y(pp[0]) - 40
                gran = pp[1] < 62
                cells.append(dict(kind='kera_basal' if basal else 'kera', p0=pp, r=r,
                                  sx=0.86 if basal else (1.15 if gran else 1.0),
                                  sy=1.12 if basal else (0.78 if gran else 1.0), ph=RNG.uniform(0, 6), face=True))
            x += 31 + RNG.uniform(-2, 2)
        y += 27
        row += 1
    # fibroblasts in the dermis
    n = 0
    while n < 30:
        pp = np.array([RNG.uniform(-480, 1000), RNG.uniform(250, 1080)])
        if abs(pp[1] - cap_y(pp[0])) < 30 or abs(pp[1] - ven_y(pp[0])) < 80 or pp[1] < bm_y(pp[0]) + 20:
            continue
        cells.append(dict(kind='fibro', p0=pp, r=RNG.uniform(12, 15), sx=1.7, sy=0.55, ang=RNG.uniform(-0.5, 0.5),
                          ph=RNG.uniform(0, 6), face=True))
        n += 1
    # which cells are crushed by the splinter (only living epidermal/dermal cells)
    for c in cells:
        u, v = spl_frame(c['p0'][0], c['p0'][1], DEPTH_FULL)
        c['crushed'] = bool(u > -4 and abs(v) < spl_hw(max(u, 0)) + 3 and c['p0'][1] > -2)
        c['gap'] = bool(u > -8 and abs(v) < spl_hw(max(u, 0)) + 12)
        if c['kind'] == 'corneo':
            c['crushed'] = False
    return cells


TISSUE = _gen_tissue()
DAMAGED = [c for c in TISSUE if c['crushed'] and c['kind'] in ('kera', 'kera_basal', 'fibro')]
for i, c in enumerate(DAMAGED):
    c['frag_t'] = 30.0 + 0.12 * i

# daughter cells for repair: one per crushed keratinocyte, born from nearest healthy neighbour
REPAIR = []
_healthy = [c for c in TISSUE if c['kind'] in ('kera', 'kera_basal') and not c['crushed']]
for i, c in enumerate(sorted([c for c in DAMAGED if c['kind'] != 'fibro'], key=lambda c: c['p0'][1])):
    dists = [np.linalg.norm(h['p0'] - c['p0']) for h in _healthy]
    par = _healthy[int(np.argmin(dists))]
    REPAIR.append(dict(target=c['p0'].copy(), parent=par, r=c['r'], kind=c['kind'], sx=c['sx'], sy=c['sy'],
                       tb=47.2 + 0.28 * i + RNG.uniform(0, 0.3), ph=RNG.uniform(0, 6)))

# debris: produced by the crush (t~6) and by damaged cells breaking down (~30)
DEBRIS = []
for i in range(26):
    u = RNG.uniform(20, DEPTH_FULL - 10)
    s = RNG.choice([-1, 1])
    p = SPL_S + AX * (DEPTH_FULL - u) + NRM * s * (spl_hw(u) + RNG.uniform(3, 14))
    DEBRIS.append(dict(p=p, r=RNG.uniform(2.5, 4.5), ph=RNG.uniform(0, 6), born=5.4 + RNG.uniform(0, 0.8),
                       side=s))
for c in DAMAGED:
    for k in range(2):
        DEBRIS.append(dict(p=c['p0'] + RNG.uniform(-8, 8, 2), r=RNG.uniform(2.5, 4.0), ph=RNG.uniform(0, 6),
                           born=c['frag_t'] + 0.6, side=1 if (c['p0'] - SPL_S) @ NRM > 0 else -1, from_cell=c))

# macrophages (tissue resident)
MACROS = [dict(home=np.array([450.0, 290.0]), r=21, ph=0.3, wake=15.6, side=1),
          dict(home=np.array([90.0, 320.0]), r=22, ph=1.9, wake=15.9, side=-1),
          dict(home=np.array([300.0, 520.0]), r=20, ph=3.1, wake=16.2, side=1)]
# assign debris to macrophages and engulf times
_dsorted = sorted(range(len(DEBRIS)), key=lambda i: DEBRIS[i]['born'])
for n, i in enumerate(_dsorted):
    d = DEBRIS[i]
    d['m'] = 1 if d['side'] < 0 else (0 if d['p'][1] < 200 else 2)
    if d['born'] < 10:
        d['te'] = 23.8 + (n % 18) * 0.75 + RNG.uniform(0, 0.4)
    else:
        d['te'] = 31.5 + (n % 12) * 0.55 + RNG.uniform(0, 0.3)
    if n % 7 == 3:
        d['te'] = 46.6 + (n % 5) * 0.4         # a few remain for the repair crew
# the 'hero' macrophage engulfs debris on camera at ~24.1
for i in _dsorted[:3]:
    DEBRIS[i]['m'] = 0

# bacteria carried in on the splinter surface near the entry
BACT = []
for i in range(7):
    u_from_surface = RNG.uniform(40, 120)
    s = RNG.choice([-1, 1])
    BACT.append(dict(us=u_from_surface, side=s, off=RNG.uniform(2, 9), ang=RNG.uniform(0, 3), ph=RNG.uniform(0, 6),
                     L=RNG.uniform(10, 13)))

# neutrophils
NEUTS = []
for i in range(8):
    x_adh = 300 + 42 * i + RNG.uniform(-8, 8)
    ta = 20.6 + 0.22 * i
    tm0 = 22.25 + 0.12 * i
    NEUTS.append(dict(x_adh=x_adh, ta=ta, tm0=tm0, tm1=tm0 + 1.0, r=12.0, ph=RNG.uniform(0, 6),
                      arr=24.9 + (0.0 if i < 3 else 1.0 + 0.45 * (i - 3)), lane=RNG.uniform(-20, 4)))
for j, b in enumerate(BACT):
    b['n'] = j % 3 if j < 5 else 3 + j % 5
    b['te'] = [25.6, 26.1, 30.2, 31.0, 32.6, 33.6, 35.2][j]


def bact_pos(b, depth):
    u = depth - b['us'] / AX[1]
    tip = SPL_S + AX * depth
    base_pt = tip - AX * u
    return base_pt + NRM * b['side'] * (spl_hw(u) + b['off'] * 0.4 + 4)


def neut_target(i):
    if i < 3:
        b = BACT[i]
        return bact_pos(b, DEPTH_FULL) + NRM * BACT[i]['side'] * 15 + np.array([0, 10.0])
    ang = i * 1.7
    u = 40 + 40 * (i - 3)
    s = 1 if i % 2 else -1
    return SPL_S + AX * (DEPTH_FULL - u) + NRM * s * (spl_hw(u) + 22) + np.array([np.cos(ang), np.sin(ang)]) * 6


def neut_state(n, i, t):
    """position, sx, sy, lumps, visible"""
    wall_in = ven_y(n['x_adh']) - VEN_R + n['r'] + 2
    if t < n['tm0']:
        s = n['ta'] - t
        if s > 0.8:
            x = n['x_adh'] - 170 * (s - 0.4)
        elif s > 0:
            x = n['x_adh'] - 170 * s * s / 1.6
        else:
            x = n['x_adh'] + 2 * np.sin(t * 3 + i)
        lane_y = ven_y(x) + n['lane']
        y = lerp(lane_y, wall_in, float(sstep(1.6, 0.6, s)))
        rollang = 0
        return np.array([x, y]), 1.0, 1.0, (), True
    if t < n['tm1']:
        u = (t - n['tm0']) / (n['tm1'] - n['tm0'])
        y = lerp(wall_in, ven_y(n['x_adh']) - VEN_R - n['r'] - 4, float(ease_io(u)))
        sq = np.sin(np.pi * u)
        return np.array([n['x_adh'] + 3 * u, y]), 1 - 0.45 * sq, 1 + 0.35 * sq, ((-np.pi / 2, 0.6, 0.4 * sq),), True
    start = np.array([n['x_adh'] + 3, ven_y(n['x_adh']) - VEN_R - n['r'] - 4])
    tgt = neut_target(i)
    if t < n['arr']:
        u = (t - n['tm1']) / (n['arr'] - n['tm1'])
        e = float(ease_io(u))
        mid = (start + tgt) / 2 + np.array([60 * np.sin(i * 2.3), 0])
        p = (1 - e) ** 2 * start + 2 * (1 - e) * e * mid + e * e * tgt
        p = p + np.array([np.sin(t * 7 + i) * 3, 0])
        dirv = tgt - p
        a = np.arctan2(dirv[1], dirv[0])
        return p, 1.0, 1.0, ((a, 0.55, 0.32 + 0.1 * np.sin(t * 9 + i)),), True
    p = tgt + np.array([np.sin(t * 1.3 + i) * 4, np.cos(t * 1.1 + i) * 3])
    lumps = ()
    for b in BACT:
        if b['n'] == i and b['te'] - 0.8 < t < b['te'] + 0.4:
            bp = bact_pos(b, max(spl_depth(t), -100))
            dv = bp - p
            a = np.arctan2(dv[1], dv[0])
            k = 1 - abs(t - (b['te'] - 0.2)) / 0.6
            p = p + dv * 0.35 * max(k, 0)
            lumps = ((a + 0.5, 0.45, 0.45 * max(k, 0)), (a - 0.5, 0.45, 0.45 * max(k, 0)))
    # after extraction they leave the scene (numbers decline as healing proceeds)
    if t > 44.0:
        p = p + np.array([0, 1]) * 90 * (t - 44.0) ** 1.3
    if t > 50.0:
        return p, 1, 1, lumps, False
    return p, 1.0, 1.0, lumps, True


def macro_state(m, k, t):
    home = m['home']
    if t < 19.0 + 0.4 * k:
        p = home + np.array([np.sin(t * 0.7 + k) * 3, np.cos(t * 0.6 + k) * 2])
        return p, ()
    # move toward its debris cluster beside the splinter
    mine = [d for d in DEBRIS if d['m'] == k]
    if mine:
        c = np.mean([d['p'] for d in mine], axis=0)
    else:
        c = home
    c = c + NRM * m['side'] * 18
    e = float(ease_io(clamp((t - 19.0 - 0.4 * k) / 4.2)))
    p = lerp(home, c, e)
    lumps = []
    # reach toward the next debris piece to engulf
    nxt = [d for d in mine if d['te'] - 0.9 < t < d['te'] + 0.2]
    if nxt:
        d = nxt[0]
        dv = d['p'] - p
        a = np.arctan2(dv[1], dv[0])
        kk = max(0.0, 1 - abs(t - (d['te'] - 0.35)) / 0.6)
        lumps = [(a + 0.45, 0.4, 0.55 * kk), (a - 0.45, 0.4, 0.55 * kk)]
        p = p + dv * 0.25 * kk
    else:
        lumps = [(t * 0.8 + k, 0.5, 0.22), (t * 0.8 + k + 2.5, 0.5, 0.16)]
    p = p + np.array([np.sin(t * 1.1 + k) * 3, np.cos(t * 0.9 + k) * 3])
    return p, tuple(lumps)


# ------------------------------------------------------------------ signalling particles
SIG = []
_src = [c for c in DAMAGED] or TISSUE[:5]
for i in range(170):
    c = _src[i % len(_src)]
    born = 14.9 + RNG.uniform(0, 6.0)
    ang = RNG.uniform(0, 2 * np.pi)
    SIG.append(dict(o=c['p0'] + RNG.uniform(-6, 6, 2), born=born, v=np.array([np.cos(ang), np.sin(ang)]) * RNG.uniform(25, 60),
                    drift=np.array([RNG.uniform(-10, 25), RNG.uniform(60, 110)]), life=RNG.uniform(3.0, 4.5),
                    col=(255, 214, 110) if i % 3 else (110, 240, 216), ph=RNG.uniform(0, 6)))

# nerve geometry
NERVE_TRUNK = np.array([(820, 1160), (700, 950), (590, 760), (500, 560), (430, 400), (380, 300)], float)
NERVE_ENDS = [np.array([(380, 300), (345, 230), (302, 150), (292, 112)], float),
              np.array([(380, 300), (372, 200), (352, 110), (346, 78)], float),
              np.array([(380, 300), (405, 240), (420, 180), (432, 150)], float)]


def _polyline_len(P):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(seg)])


SIGNAL_PATH = np.concatenate([NERVE_ENDS[0][::-1], NERVE_TRUNK[::-1][1:]])
SIGNAL_LEN = _polyline_len(SIGNAL_PATH)
PULSES = [12.15 + 0.28 * k for k in range(10)]


def point_on(P, L, s):
    s = np.clip(s, 0, L[-1])
    i = min(np.searchsorted(L, s) - 1, len(P) - 2)
    i = max(i, 0)
    u = (s - L[i]) / max(L[i + 1] - L[i], 1e-6)
    return P[i] * (1 - u) + P[i + 1] * u


# ------------------------------------------------------------------ camera
class MCam:
    def __init__(self, cx, cy, zoom, rot=0.0):
        self.c = np.array([cx, cy], float)
        self.z = float(zoom)
        self.rot = float(rot)

    def w2s(self, p):
        p = np.asarray(p, float)
        d = (p - self.c) * self.z
        cr, sr = np.cos(self.rot), np.sin(self.rot)
        x = cr * d[..., 0] - sr * d[..., 1]
        y = sr * d[..., 0] + cr * d[..., 1]
        return np.stack([x + PW / 2, y + PH / 2], -1)

    def grid(self, shake=(0, 0)):
        ys, xs = np.mgrid[0:PH, 0:PW].astype(np.float32)
        dx = (xs + 0.5 - PW / 2 + shake[0]) / self.z
        dy = (ys + 0.5 - PH / 2 + shake[1]) / self.z
        cr, sr = np.cos(-self.rot), np.sin(-self.rot)
        return self.c[0] + cr * dx - sr * dy, self.c[1] + sr * dx + cr * dy


# ------------------------------------------------------------------ palettes
DERMIS = hexpal('#1e0a1a', '#2e1226', '#431a33', '#5a2440', '#72304c', '#8c3e58', '#a85066', '#c46676', '#dc8a8e', '#efb1a8')
EPI_BG = hexpal('#2a0c1c', '#3e1426', '#561c30', '#6e263a')
AIR = hexpal('#06141f', '#0a1f2e', '#0f2b3d', '#15384d', '#1d4a60')
WOODM = hexpal('#2b1508', '#45230f', '#613417', '#7d4620', '#98592b', '#b06d37', '#c88545', '#dca05c', '#ecbd7d', '#f6d9a6')
PLASMA = hexpal('#5c1a28', '#741f30', '#8c2a3a', '#a43848')
NERVE_C = hexpal('#5a4a20', '#8c7430', '#c6a444', '#f0d070', '#fff0b0')


def background(cam, t, inf, heal, depth, shake=(0, 0)):
    X, Y = cam.grid(shake)
    dith = bayer(PH, PW)
    img = np.zeros((PH, PW, 3), np.float32)
    bm = bm_y(X)
    # air above the skin
    air = Y < 0
    a_v = clamp(0.25 + 0.35 * (Y / -400.0) * -1 + 0.6) * 0 + clamp(1.0 + Y / 500.0) * 0.75 \
        + 0.15 * fbm(X * 0.01, Y * 0.01 + t * 0.05, 2, 21)
    img[air] = ramp(AIR, a_v[air], dith[air])
    # epidermis intercellular space
    epi = (Y >= 0) & (Y < bm)
    e_v = 0.45 + 0.35 * fbm(X * 0.03, Y * 0.03, 2, 3) + 0.25 * (Y < CORN_BOT)
    img[epi] = ramp(EPI_BG, e_v[epi], dith[epi])
    # dermis ECM with collagen bundles
    der = Y >= bm
    warp = fbm(X * 0.006, Y * 0.006, 3, 5) * 9.0
    fib = np.sin(Y * 0.11 + warp + 0.4 * np.sin(X * 0.02)) * 0.5 + 0.5
    bund = fbm(X * 0.012, Y * 0.04, 3, 7)
    deep = clamp((Y - bm) / 600.0)
    d_v = 0.30 + 0.30 * fib * sstep(0.35, 0.7, bund) * (0.6 + 0.5 * deep) + 0.10 * fbm(X * 0.05, Y * 0.05, 2, 9) - 0.1 * deep
    img[der] = ramp(DERMIS, d_v[der], dith[der])
    # basement membrane
    bmb = np.abs(Y - bm) < 1.6 / max(cam.z, 0.35) + 0.8
    img[bmb] = np.array([0.98, 0.78, 0.62])
    # vessels: capillary + venule (lumen with plasma, endothelial walls)
    for (vy, vr, extra) in ((cap_y(X), CAP_R + 3 * inf, 0), (ven_y(X), VEN_R + 8 * inf, 1)):
        dist = np.abs(Y - vy)
        lumen = dist < vr
        wall = (dist >= vr) & (dist < vr + 7)
        lv = 0.4 + 0.4 * fbm(X * 0.02 - t * (0.6 if extra else 0.2), Y * 0.05, 2, 13) + 0.2 * (1 - dist / vr)
        img[lumen] = ramp(PLASMA, lv[lumen], dith[lumen])
        wl = 0.6 + 0.3 * np.sin(X * 0.15)
        wcol = np.array([0.86, 0.47, 0.52])
        img[wall] = wcol * (0.75 + 0.25 * wl[wall])[:, None]
    # inflammation: redness + fluid haze in the tissue near the injury
    if inf > 0:
        dI = np.hypot(X - INJ[0], Y - INJ[1])
        k = inf * np.exp(-dI / 380.0) * (Y > 0)
        img = img * (1 - 0.25 * k[..., None]) + np.array([0.75, 0.18, 0.22]) * 0.25 * k[..., None]
    # wound track left behind after removal (fluid/fibrin), fading with healing
    if depth < 0 and heal < 1:
        u, v = spl_frame(X, Y, DEPTH_FULL)
        track = (u > 0) & (np.abs(v) < spl_hw(np.maximum(u, 0)) * (1 - heal) + 0.5) & (Y > 0)
        fib = np.abs(np.sin(u * 0.05 + 3 * fbm(u * 0.02, v * 0.08, 2, 41)) ) < 0.12
        col = np.where(fib[..., None], np.array([0.96, 0.82, 0.70]), np.array([0.62, 0.30, 0.36]))
        img[track] = img[track] * 0.3 + col[track] * 0.7
    return img, X, Y


def splinter_layer(X, Y, depth, cam, t):
    """Giant wooden splinter: returns rgb, alpha masks."""
    u, v = spl_frame(X, Y, depth)
    hw = spl_hw(np.maximum(u, 0))
    edge_n = ((vnoise(u * 0.06, np.sign(v) * 3.0, 31) - 0.5) * 4.0 + (vnoise(u * 0.5, np.sign(v) * 5.0, 32) - 0.5) * 1.6) * clamp(u / 60.0)
    inside = (u > 0) & (np.abs(v) < hw + edge_n)
    if not inside.any():
        return None, inside
    dith = bayer(PH, PW)
    gx = v / max(HW_MAX, 1)
    grain = np.sin(v * 0.55 + 3 * fbm(u * 0.004, v * 0.05, 3, 33)) * 0.5 + 0.5
    fibers = vnoise(v * 0.9, u * 0.02, 35)
    knots = fbm(u * 0.01, v * 0.03, 3, 37)
    shade = 0.62 - 0.33 * gx - 0.25 * np.abs(gx) ** 3
    val = shade + 0.18 * (grain - 0.5) + 0.14 * (fibers - 0.5) + 0.10 * (knots - 0.5)
    rim = (np.abs(v) > hw + edge_n - 2.2 / max(cam.z, 0.3))
    val = np.where(rim, val - 0.28, val)
    col = ramp(WOODM, val, dith)
    return col, inside


def light_shafts(X, Y, t, strength):
    s = (np.sin((X + Y * 0.45) * 0.018 + t * 0.4) * 0.5 + 0.5) * (np.sin((X + Y * 0.45) * 0.041 - t * 0.3) * 0.5 + 0.5)
    fall = clamp(1.0 - Y / 900.0) * (Y > -50)
    return (s ** 3 * fall * strength)[..., None] * np.array([1.0, 0.78, 0.52])


# ------------------------------------------------------------------ expressions
def tissue_expr(c, t, p, depth):
    """Pick an expression for a tissue cell at time t."""
    dist = abs(spl_frame(p[0], p[1], DEPTH_FULL)[1]) - spl_hw(max(spl_frame(p[0], p[1], DEPTH_FULL)[0], 0))
    near = dist < 55
    ph = c['ph']
    if c['crushed']:
        if t < 5.0:
            return EXPR['calm']
        return EXPR['distress']
    if t < 4.45 + 0.05 * (ph % 1):
        return EXPR['calm']
    if t < 8.0:
        return EXPR['shock'] if (near or t < 6.4) else mix_expr('shock', 'worried', clamp((t - 6.4) / 0.5))
    if t < EXTRACT_T + 0.1:
        if 29.0 < t and near:
            return EXPR['worried']
        return EXPR['worried'] if near else EXPR['curious'] if t < 12 else EXPR['worried']
    if t < 46.0:
        return EXPR['relief']
    if t < 49.0:
        return mix_expr('worried', 'relief', clamp((t - 46.5) / 1.5))
    return EXPR['happy']


# ------------------------------------------------------------------ main draw
def draw_micro(cam, t, shake=(0, 0), extra_glow=None, days_label=False):
    inf = inflammation(t)
    heal = healing(t)
    depth = spl_depth(t)
    img, X, Y = background(cam, t, inf, heal, depth, shake)
    emiss = np.zeros((PH, PW, 3), np.float32)
    z = cam.z
    # ---------------- nerve layer (passes behind the vessels)
    nim = Image.new('RGBA', (PW, PH), (0, 0, 0, 0))
    d = ImageDraw.Draw(nim, 'RGBA')
    S = lambda p: cam.w2s(p)
    sxy = cam.w2s
    margin = 40
    onscreen = lambda q, r: -r - margin < q[0] < PW + r + margin and -r - margin < q[1] < PH + r + margin

    # nerve fibres
    act = float(sstep(12.0, 12.25, t) * (1 - sstep(15.5, 17.5, t)) + 0.25 * inf)
    def nerve_pts(P):
        out = []
        for q in P:
            q2 = splinter_push(q, 6, depth) if q[1] < 330 else q
            out.append(tuple(sxy(q2)))
        return out
    wt = max(1, int(round(9 * z)))
    trunk = nerve_pts(NERVE_TRUNK)
    d.line(trunk, fill=(90, 70, 40), width=wt + 2, joint='curve')
    d.line(trunk, fill=(214, 178, 92), width=wt, joint='curve')
    d.line(trunk, fill=(250, 226, 150), width=max(1, wt // 3), joint='curve')
    for E in NERVE_ENDS:
        pts = nerve_pts(E)
        w2 = max(1, int(round(3.5 * z)))
        col = (int(214 + 41 * act), int(178 + 60 * act), int(92 + 90 * act))
        d.line(pts, fill=(90, 70, 40), width=w2 + 2, joint='curve')
        d.line(pts, fill=col, width=w2, joint='curve')
        tip = pts[-1]
        for k in range(3):
            a = -1.2 + k * 1.2 + 0.2 * np.sin(t * 3 + k)
            d.line([tip, (tip[0] + np.cos(a - 1.57) * 9 * z, tip[1] + np.sin(a - 1.57) * 9 * z)], fill=col,
                   width=max(1, int(1.5 * z)))
        if act > 0.05:
            ex, ey = int(tip[0]), int(tip[1])  # glow at the stimulated ending
            if 0 <= ex < PW and 0 <= ey < PH:
                rr = int(10 * z * act + 4)
                y0, y1, x0, x1 = max(0, ey - rr), min(PH, ey + rr), max(0, ex - rr), min(PW, ex + rr)
                emiss[y0:y1, x0:x1] += np.array([1.0, 0.85, 0.4]) * 0.35 * act * (0.6 + 0.4 * np.sin(t * 25))

    narr = np.asarray(nim).astype(np.float32) / 255.0
    vmask = ((np.abs(Y - ven_y(X)) < VEN_R + 8 * inf + 7) | (np.abs(Y - cap_y(X)) < CAP_R + 3 * inf + 7))
    na = narr[..., 3:4] * (~vmask)[..., None]
    img = img * (1 - na) + narr[..., :3] * na
    im = Image.fromarray((clamp(img) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im, 'RGBA')
    # RBCs in the capillary and venule
    def rbc_iter():
        for k in range(70):          # capillary single file
            x = ((k * 27.0 + 70 * t) % 1600) - 520
            yield np.array([x, cap_y(x) + np.sin(k * 1.7) * 2]), 7.0, k
        lanes = (-34, -16, 2, 20, 36)
        for li, ly in enumerate(lanes):
            for k in range(34):
                x = ((k * 48.0 + li * 23 + (150 + 25 * li % 3) * t) % 1650) - 540
                yield np.array([x, ven_y(x) + ly * (1 + 0.15 * inf)]), 8.0, 100 + li * 40 + k
    for p, r, k in rbc_iter():
        q = S(p)
        if not onscreen(q, r * z):
            continue
        tumble = 0.55 + 0.45 * abs(np.sin(t * 1.3 + k * 0.7))
        look = (0.0, -1.0) if 17.3 < t < 21.5 else (1.0, 0.0)
        ex = EXPR['curious'] if 17.3 < t < 21.5 and k % 3 == 0 else EXPR['calm']
        draw_cell(d, 'rbc', q[0], q[1], r * z, t, phase=k, expr=ex, look=look, sx=tumble, ang=0.3 * np.sin(k))

    # tissue cells
    swell_dir = lambda p: (p - INJ) / (np.linalg.norm(p - INJ) + 1e-6)
    for c in TISSUE:
        p0 = c['p0']
        if c['crushed']:
            if t < 4.0 and False:
                pass
            if t > c['frag_t'] + 0.9:
                continue
        # repair: corneocytes/cells that sit in the track are re-formed late
        if c['kind'] == 'corneo' and c['gap'] and depth < 0:
            if t < 51.0:
                continue
            alpha = int(255 * clamp((t - 51.0) / 1.2))
        else:
            alpha = 255
        p = p0 + np.array([np.sin(t * 0.9 + c['ph']) * 0.8, np.cos(t * 0.8 + c['ph']) * 0.8])
        p = splinter_push(p, c['r'] * 0.8, depth)
        if inf > 0:
            dd = np.linalg.norm(p - INJ)
            p = p + swell_dir(p) * 14 * inf * np.exp(-dd / 400)
        # startle hop as the splinter drives in
        hop = 0.0
        if c['kind'] != 'corneo':
            hop = 3.0 * np.exp(-((t - 4.7 - 0.002 * abs(p0[0] - 200)) / 0.12) ** 2)
        p = p + np.array([0, -hop])
        q = S(p)
        r = c['r'] * z
        if not onscreen(q, r * 1.8):
            continue
        kind = c['kind']
        sxf, syf = c['sx'], c['sy']
        crack = False
        if c['crushed'] and t > 5.6:
            kind = 'damaged'
            sxf *= 0.75
            crack = True
            if t > c['frag_t']:
                kk = clamp((t - c['frag_t']) / 0.9)
                r *= (1 - 0.6 * kk)
                alpha = int(255 * (1 - kk))
        face = c['face'] and kind != 'corneo'
        ex = tissue_expr(c, t, p, depth) if face else None
        look = (0, 0)
        if face and 4.4 < t < 12:
            dv = (SPL_S + AX * depth * 0.6) - p
            look = tuple(np.clip(dv / (np.linalg.norm(dv) + 1e-6), -1, 1))
        draw_cell(d, kind, q[0], q[1], r, t, phase=c['ph'], expr=ex, look=look, sx=sxf, sy=syf,
                  ang=c.get('ang', 0) + cam.rot, alpha=alpha, face=face, crack=crack)

    # daughter cells during repair (cell division + migration into the gap)
    for rc in REPAIR:
        if t < rc['tb']:
            continue
        par = rc['parent']
        pp = S(par['p0'])
        u_div = clamp((t - rc['tb']) / 0.6)
        u_mig = float(ease_io(clamp((t - rc['tb'] - 0.6) / 1.4)))
        start = par['p0'] + (rc['target'] - par['p0']) * 0.35 * u_div
        p = lerp(start, rc['target'], u_mig)
        q = S(p)
        r = rc['r'] * z * (0.8 + 0.2 * u_mig)
        if not onscreen(q, r):
            continue
        ex = EXPR['happy'] if u_mig > 0.6 else EXPR['curious']
        draw_cell(d, rc['kind'], q[0], q[1], r, t, phase=rc['ph'], expr=ex, sx=rc['sx'] * (1 + 0.25 * (1 - u_div)),
                  sy=rc['sy'], ang=cam.rot)
        if u_div < 1:   # pinching membrane between the two daughters
            mid = (pp + q) / 2
            d.ellipse([mid[0] - 2, mid[1] - 2, mid[0] + 2, mid[1] + 2], fill=(255, 210, 190, int(200 * (1 - u_div))))

    img = np.asarray(im).astype(np.float32) / 255.0
    # ---------------- splinter
    scol, smask = splinter_layer(X, Y, depth, cam, t)
    if scol is not None:
        img[smask] = scol[smask]
        # warm glow of contact edge
    # ---------------- PIL layer 2: immune cells, debris, bacteria, signals
    im = Image.fromarray((clamp(img) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im, 'RGBA')
    # debris
    for db in DEBRIS:
        if t < db['born'] or t > db['te'] + 0.1:
            continue
        p = db['p'] + np.array([np.sin(t + db['ph']) * 2, np.cos(t * 0.8 + db['ph']) * 2])
        if t > db['te'] - 0.5:
            m = MACROS[db['m']]
            mp, _ = macro_state(m, db['m'], t)
            p = lerp(p, mp, float(ease_in((t - db['te'] + 0.5) / 0.6)))
        q = S(p)
        if onscreen(q, 10):
            a = int(255 * clamp((t - db['born']) / 0.3))
            draw_debris(d, q[0], q[1], db['r'] * z, db['ph'], alpha=a)
    # bacteria
    for b in BACT:
        if t < 4.4 or t > b['te'] + 0.15:
            continue
        p = bact_pos(b, depth) + np.array([np.sin(t * 2 + b['ph']) * 2, np.cos(t * 1.7 + b['ph']) * 2])
        if t > b['te'] - 0.45:
            n = NEUTS[b['n']]
            np_, *_ = neut_state(n, b['n'], t)
            p = lerp(p, np_, float(ease_in((t - b['te'] + 0.45) / 0.55)))
        q = S(p)
        if onscreen(q, 20):
            draw_bacterium(d, q[0], q[1], b['L'] * z, b['ang'] + 0.3 * np.sin(t + b['ph']) + cam.rot, t, b['ph'])
    # macrophages
    for k, m in enumerate(MACROS):
        p, lumps = macro_state(m, k, t)
        if inf > 0:
            p = p + swell_dir(p) * 10 * inf * np.exp(-np.linalg.norm(p - INJ) / 400)
        q = S(p)
        r = m['r'] * z
        if not onscreen(q, r * 2):
            continue
        if t < m['wake']:
            ex = EXPR['sleep']
        elif t < m['wake'] + 1.2:
            ex = EXPR['curious']
        elif t < 29:
            ex = EXPR['determined']
        elif t < EXTRACT_T:
            ex = mix_expr('determined', 'worried', clamp((t - 33.5) / 1.0))
        elif t < 49:
            ex = EXPR['relief']
        else:
            ex = EXPR['happy']
        tgt = SPL_S + AX * 200 - p
        look = tuple(np.clip(tgt / (np.linalg.norm(tgt) + 1e-6), -1, 1))
        draw_cell(d, 'macro', q[0], q[1], r, t, phase=m['ph'], expr=ex, look=look,
                  lumps=tuple((a + cam.rot, w, h) for a, w, h in lumps))
    # neutrophils
    for i, n in enumerate(NEUTS):
        p, sx_, sy_, lumps, vis = neut_state(n, i, t)
        if not vis or t < 17.0:
            continue
        q = S(p)
        r = n['r'] * z
        if not onscreen(q, r * 2):
            continue
        if t < n['ta'] - 0.3:
            ex = EXPR['curious']
        elif t < EXTRACT_T:
            ex = EXPR['determined'] if t < 33.8 else mix_expr('determined', 'worried', clamp((t - 33.8) / 0.8))
        else:
            ex = EXPR['relief'] if t < 45 else EXPR['happy']
        tgt = neut_target(i) - p
        look = tuple(np.clip(tgt / (np.linalg.norm(tgt) + 1e-6), -1, 1))
        draw_cell(d, 'neut', q[0], q[1], r, t, phase=n['ph'], expr=ex, look=look, sx=sx_, sy=sy_, ang=cam.rot,
                  lumps=tuple((a + cam.rot, w, h) for a, w, h in lumps))
    # edema fluid droplets
    if inf > 0.05:
        for k in range(46):
            ang = k * 2.39996
            rad = 40 + (k * 37) % 330
            p = INJ + np.array([np.cos(ang), np.sin(ang) * 1.2]) * rad
            if p[1] < CORN_BOT + 5:
                continue
            u, v = spl_frame(p[0], p[1], DEPTH_FULL)
            if u > 0 and abs(v) < spl_hw(u) + 6 and depth > 0:
                continue
            show = clamp(inf * 1.6 - (k / 46.0) * 0.6)
            if show <= 0:
                continue
            q = S(p + np.array([np.sin(t * 0.7 + k) * 3, np.cos(t * 0.5 + k) * 3]))
            rr = (4 + (k % 5) * 1.6) * z * show
            if onscreen(q, rr):
                d.ellipse([q[0] - rr, q[1] - rr, q[0] + rr, q[1] + rr], fill=(150, 210, 255, int(70 * show)),
                          outline=(200, 240, 255, int(120 * show)))
                d.point((q[0] - rr * 0.4, q[1] - rr * 0.4), fill=(255, 255, 255, int(200 * show)))
    img = np.asarray(im).astype(np.float32) / 255.0
    # ---------------- emissive signals: nerve pulses and chemical messengers
    for t0 in PULSES:
        if t < t0:
            continue
        s = (t - t0) * 720.0
        if s > SIGNAL_LEN[-1] + 40:
            continue
        for trail in range(6):
            pq = point_on(SIGNAL_PATH, SIGNAL_LEN, s - trail * 9)
            if pq[1] < 330:
                pq = splinter_push(pq, 6, depth)
            q = S(pq)
            x, y = int(q[0]), int(q[1])
            rr = max(1, int((6 - trail) * z * 0.9))
            if -rr <= x < PW + rr and -rr <= y < PH + rr:
                y0, y1, x0, x1 = max(0, y - rr), min(PH, y + rr + 1), max(0, x - rr), min(PW, x + rr + 1)
                emiss[y0:y1, x0:x1] += np.array([1.0, 0.92, 0.55]) * (0.9 - trail * 0.13)
    for sgl in SIG:
        age = t - sgl['born']
        if age < 0 or age > sgl['life']:
            continue
        p = sgl['o'] + sgl['v'] * age + sgl['drift'] * age * age * 0.5 + np.array([np.sin(age * 4 + sgl['ph']) * 4, 0])
        q = S(p)
        x, y = int(q[0]), int(q[1])
        if 0 <= x < PW - 1 and 0 <= y < PH - 1:
            fade = min(1.0, age * 3) * (1 - age / sgl['life'])
            rr = max(1, int(1.6 * z))
            emiss[max(0, y - rr):y + rr + 1, max(0, x - rr):x + rr + 1] += np.array(sgl['col']) / 255.0 * fade * 1.1
    if extra_glow is not None:
        emiss += extra_glow
    # ---------------- lighting / atmosphere
    warm = 0.10 + 0.08 * heal
    img = img + light_shafts(X, Y, t, warm)
    if heal > 0:
        img = img + np.array([0.02, 0.10, 0.10]) * heal * (np.sin((X - Y) * 0.01 + t) * 0.5 + 0.5)[..., None] * 0.6
    glow = blur(emiss, 3) * 1.3 + emiss * 0.8
    img = img + glow
    # parallax dust (foreground soft specks)
    return np.clip(img, 0, 1)


# ------------------------------------------------------------------ dust layers
DUST = RNG.uniform(0, 1, (60, 4))


def dust_layer(img, cam, t, depth_factor=1.4, alpha=0.18):
    """Foreground floating particles moving with parallax."""
    out = img.copy()
    for k, (a, b, s, ph) in enumerate(DUST):
        x = ((a * 900 - cam.c[0] * cam.z * depth_factor * 0.3 + t * 6) % (PW + 40)) - 20
        y = ((b * 1400 - cam.c[1] * cam.z * depth_factor * 0.3 + np.sin(t * 0.5 + ph * 6) * 10) % (PH + 40)) - 20
        r = 1 + int(s * 3)
        x0, y0 = int(x), int(y)
        if 0 <= x0 < PW and 0 <= y0 < PH:
            out[max(0, y0 - r):y0 + r, max(0, x0 - r):x0 + r] += np.array([1.0, 0.9, 0.8]) * alpha * (0.5 + s)
    return np.clip(out, 0, 1)
