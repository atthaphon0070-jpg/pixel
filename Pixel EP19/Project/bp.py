"""BioPixel 4.2 core: canvas helpers, dithering, pixel font, sprites (hero, ants, queen, props).

All drawing happens on a 360x640 virtual canvas with no anti-aliasing, then is
integer-scaled x3 to 1080x1920. Sprites are drawn procedurally so they stay
pixel-crisp at any on-screen size (pixel density never changes).
"""
import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 360, 640
FPS = 30


def hx(c):
    c = c.lstrip('#')
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c)


# ---------------------------------------------------------------- palettes (colour script)
PAL = {
    'A': [hx('#A66A42'), hx('#E4B46D'), hx('#F5E9CE'), hx('#4B302B')],
    'B': [hx('#362827'), hx('#A94F35'), hx('#E78C42'), hx('#F4F4EC')],
    'C': [hx('#33232C'), hx('#873E42'), hx('#F3A343'), hx('#FFE0A2')],
    'D': [hx('#392B25'), hx('#795237'), hx('#B9773E'), hx('#EAC078')],
    'E': [hx('#261C2C'), hx('#792F3D'), hx('#A76B36'), hx('#FFD477')],
}
PEARL = hx('#F4F4EC')
PEARL_SH = hx('#C3CCDA')
PEARL_SH2 = hx('#8E9BB2')
HERO_OUT = hx('#3C4660')
INK = hx('#16101A')

BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0 + 1 / 32


def bayer(h, w):
    return np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]


def vgrad(h, w, stops, levels=6):
    """Vertical gradient quantised to `levels` bands per segment with ordered dithering."""
    t = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
    out = np.zeros((h, w, 3))
    pos = [s[0] for s in stops]
    cols = [np.array(s[1], float) for s in stops]
    b = bayer(h, w)
    for i in range(len(stops) - 1):
        m = (t >= pos[i]) & (t <= pos[i + 1])
        lt = (t - pos[i]) / max(1e-6, pos[i + 1] - pos[i])
        q = np.floor(lt * levels + b) / levels
        q = np.clip(q, 0, 1)
        for k in range(3):
            out[..., k] = np.where(m, cols[i][k] + (cols[i + 1][k] - cols[i][k]) * q, out[..., k])
    return out.astype(np.uint8)


def dither_blend(arr, mask_t, color):
    """Blend colour into arr where mask_t in [0,1] using ordered dither (pixel-art glow)."""
    h, w = arr.shape[:2]
    m = mask_t > bayer(h, w)
    arr[m] = color
    return arr


def radial(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    return np.clip(1 - d, 0, 1)


# ---------------------------------------------------------------- primitive helpers
def E(d, cx, cy, rx, ry, fill, outline=None):
    rx, ry = max(rx, 0.5), max(ry, 0.5)
    box = [round(cx - rx), round(cy - ry), round(cx + rx), round(cy + ry)]
    if outline is not None:
        d.ellipse([box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1], fill=outline)
    d.ellipse(box, fill=fill)


def L(d, pts, fill, w=1):
    d.line([(round(x), round(y)) for x, y in pts], fill=fill, width=max(1, int(round(w))))


def P(d, pts, fill, outline=None):
    d.polygon([(round(x), round(y)) for x, y in pts], fill=fill, outline=outline)


def R(d, x0, y0, x1, y1, fill):
    x0, x1 = sorted((round(x0), round(x1)))
    y0, y1 = sorted((round(y0), round(y1)))
    d.rectangle([x0, y0, x1, y1], fill=fill)


# ---------------------------------------------------------------- tiny pixel font (3x5)
FONT = {
    'A': ['010', '101', '111', '101', '101'], 'B': ['110', '101', '110', '101', '110'],
    'C': ['011', '100', '100', '100', '011'], 'D': ['110', '101', '101', '101', '110'],
    'E': ['111', '100', '110', '100', '111'], 'F': ['111', '100', '110', '100', '100'],
    'I': ['111', '010', '010', '010', '111'], 'L': ['100', '100', '100', '100', '111'],
    'M': ['101', '111', '111', '101', '101'], 'N': ['101', '111', '111', '111', '101'],
    'O': ['010', '101', '101', '101', '010'], 'R': ['110', '101', '110', '101', '101'],
    'S': ['011', '100', '010', '001', '110'], 'T': ['111', '010', '010', '010', '010'],
    'U': ['101', '101', '101', '101', '111'], 'X': ['101', '101', '010', '101', '101'],
    'Y': ['101', '101', '010', '010', '010'], 'V': ['101', '101', '101', '101', '010'],
    'P': ['110', '101', '110', '100', '100'], 'G': ['011', '100', '101', '101', '011'],
    'H': ['101', '101', '111', '101', '101'], 'K': ['101', '110', '100', '110', '101'],
    ' ': ['000', '000', '000', '000', '000'], '-': ['000', '000', '111', '000', '000'],
    '!': ['010', '010', '010', '000', '010'],
}


def ptext(d, x, y, s, col, sc=1):
    for ch in s:
        g = FONT.get(ch, FONT[' '])
        for r, row in enumerate(g):
            for c, v in enumerate(row):
                if v == '1':
                    R(d, x + c * sc, y + r * sc, x + c * sc + sc - 1, y + r * sc + sc - 1, col)
        x += 4 * sc
    return x


def ptext_w(s, sc=1):
    return len(s) * 4 * sc - sc


# ---------------------------------------------------------------- THE WHITE SWIMMER (hero)
EXPR = {
    # eye_scale, pupil_scale, brow (inner, outer) offsets, lid (0..1 covering), mouth kind
    'happy':    dict(eye=1.0, pup=0.55, brow=(-1, -1), lid=0.0, mouth='smile'),
    'excited':  dict(eye=1.1, pup=0.5, brow=(-2, -2), lid=0.0, mouth='grin'),
    'confused': dict(eye=1.0, pup=0.5, brow=(-2, 0), lid=0.15, mouth='flat', asym=True),
    'annoyed':  dict(eye=0.95, pup=0.5, brow=(1, -1), lid=0.4, mouth='flat'),
    'suspect':  dict(eye=0.9, pup=0.45, brow=(1, -1), lid=0.45, mouth='flat'),
    'worried':  dict(eye=1.1, pup=0.45, brow=(-2, 1), lid=0.0, mouth='frown'),
    'panic':    dict(eye=1.3, pup=0.32, brow=(-3, 1), lid=0.0, mouth='o'),
    'shout':    dict(eye=1.05, pup=0.45, brow=(2, -2), lid=0.2, mouth='shout'),
    'amazed':   dict(eye=1.3, pup=0.55, brow=(-3, -3), lid=0.0, mouth='o'),
    'scared':   dict(eye=1.35, pup=0.28, brow=(-3, 1), lid=0.0, mouth='wobble'),
    'defeated': dict(eye=1.0, pup=0.45, brow=(-2, 2), lid=0.45, mouth='frown'),
    'gulp':     dict(eye=1.3, pup=0.3, brow=(-3, 1), lid=0.0, mouth='tight'),
}


def draw_tail(d, hx_, hy, face, s, phase, amp, length, curl=0.0):
    n = int(18 + length * 10)
    pts = []
    for i in range(n):
        u = i / (n - 1)
        x = hx_ - face * (s * (11 + u * (34 + 14 * length)))
        a = amp * s * (0.5 + 4.5 * u) * math.sin(phase - u * 7.5)
        y = hy + a + curl * s * 26 * u * u * math.sin(u * 3.0)
        if curl:
            x += face * curl * s * 20 * u * u
        pts.append((x, y, u))
    for passn, col in ((0, HERO_OUT), (1, PEARL_SH), (2, PEARL)):
        for x, y, u in pts:
            r = s * (2.6 - 2.0 * u)
            if passn == 0:
                rr = r + 1
            elif passn == 1:
                rr = r
            else:
                rr = r - 0.9
                y -= 0.5
            if rr <= 0.2:
                if passn == 0:
                    R(d, x, y, x, y, HERO_OUT)
                continue
            E(d, x, y, rr, rr, col)


def draw_hero(img, x, y, s=1.0, face=1, expr='happy', mouth=0.0, look=(0.0, 0.0), blink=0.0,
              tail_phase=0.0, tail_amp=1.0, squash=0.0, tilt=0.0, sweat=False, shock=False,
              tail_len=1.0, curl=0.0, tear=False):
    """Draw the iconic pearl-white swimmer. (x,y) = head centre. s=1 -> head ~28x22 px."""
    d = ImageDraw.Draw(img, 'RGBA')
    ex = EXPR[expr]
    rx = 14 * s * (1 + 0.18 * squash)
    ry = 11 * s * (1 - 0.18 * squash)
    draw_tail(d, x - face * rx * 0.5, y + 1 * s, face, s, tail_phase, tail_amp, tail_len, curl)
    # midpiece / neck
    E(d, x - face * rx * 0.85, y + s, 4 * s, 3.2 * s, PEARL_SH, HERO_OUT)
    # head: outline, shadow body, lit body, rim highlight
    E(d, x, y, rx, ry, PEARL_SH2, HERO_OUT)
    E(d, x - 0.6 * s, y - 0.8 * s, rx - 1.2 * s, ry - 1.4 * s, PEARL_SH)
    E(d, x - 1.4 * s, y - 1.8 * s, rx - 2.6 * s, ry - 3.0 * s, PEARL)
    E(d, x - rx * 0.45, y - ry * 0.5, max(1, 2.6 * s), max(1, 1.6 * s), (255, 255, 255))
    if s >= 2:
        # subtle dithered blue-grey shading on lower half (pixel texture)
        for yy in range(int(y + ry * 0.35), int(y + ry - 1)):
            for xx in range(int(x - rx * 0.7), int(x + rx * 0.7)):
                if (xx + yy) % 2 == 0 and ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2 < 0.82:
                    d.point((xx, yy), fill=PEARL_SH)
    # eyes (placed toward facing side)
    es = ex['eye']
    erx, ery = 3.6 * s * es, 4.6 * s * es
    ecx = [x + face * rx * 0.12, x + face * rx * 0.58]
    ecy = y - ry * 0.18 + tilt * s
    for i, cx in enumerate(ecx):
        cy = ecy + (0.6 * s if (ex.get('asym') and i == 1) else 0)
        er = erx * (0.86 if i == 1 else 1.0)
        E(d, cx, cy, er, ery, (255, 255, 255), INK)
        pr = max(1.0, 3.2 * s * ex['pup'] * es)
        px = cx + look[0] * (er - pr) * 0.9
        py = cy + look[1] * (ery - pr) * 0.9
        E(d, px, py, pr * 0.8, pr, INK)
        if s >= 1.5:
            R(d, px - pr * 0.4, py - pr * 0.6, px - pr * 0.4 + max(0, s - 1), py - pr * 0.6 + max(0, s - 1), (255, 255, 255))
        lid = max(ex['lid'], blink)
        if lid > 0.02:
            ly = cy - ery - 1 + (2 * ery + 2) * lid
            d.rectangle([round(cx - er - 1), round(cy - ery - 2), round(cx + er + 1), round(ly)], fill=PEARL)
            L(d, [(cx - er, ly), (cx + er, ly)], INK, max(1, s * 0.7))
        # brows
        bi, bo = ex['brow']
        inner = cx - face * er * 0.7 if i == 1 else cx + face * er * 0.7
        outer = cx + face * er * 0.9 if i == 1 else cx - face * er * 0.9
        by = cy - ery - 2.2 * s
        L(d, [(inner, by + bi * s * 0.8), (outer, by + bo * s * 0.8)], HERO_OUT, max(1, s * 0.9))
    # mouth
    mx = x + face * rx * 0.36
    my = y + ry * 0.45
    mw = 4.5 * s
    mk = ex['mouth']
    mo = max(0.0, min(1.0, mouth))
    if mk == 'shout':
        mo = max(mo, 0.55)
    if mk in ('o', 'wobble') and mo < 0.35:
        mo = 0.35
    if mo > 0.12:
        oh = 1.2 * s + mo * 5.5 * s
        ow = mw * (0.75 + 0.35 * mo) * (1.25 if mk == 'shout' else 1)
        E(d, mx, my + oh * 0.35, ow, oh * 0.7, (92, 34, 48), INK)
        E(d, mx, my + oh * 0.75, ow * 0.55, oh * 0.28, (210, 96, 112))
    else:
        if mk in ('smile', 'grin', 'happy'):
            L(d, [(mx - mw, my - s), (mx - mw * 0.4, my + s * 0.6), (mx + mw * 0.4, my + s * 0.6), (mx + mw, my - s)], INK, max(1, s * 0.8))
        elif mk == 'frown':
            L(d, [(mx - mw, my + s), (mx - mw * 0.4, my - s * 0.4), (mx + mw * 0.4, my - s * 0.4), (mx + mw, my + s)], INK, max(1, s * 0.8))
        elif mk == 'tight':
            L(d, [(mx - mw * 0.5, my), (mx + mw * 0.5, my)], INK, max(1, s * 0.8))
            E(d, mx, my + 2 * s, 1.6 * s, 1.2 * s, PEARL_SH2)  # gulp bulge
        elif mk == 'wobble':
            pts = [(mx - mw + i * mw / 3, my + (s * 0.8 if i % 2 else -s * 0.3)) for i in range(7)]
            L(d, pts, INK, max(1, s * 0.7))
        else:
            off = s * 0.7 if ex.get('asym') else 0
            L(d, [(mx - mw * 0.8, my + off), (mx + mw * 0.8, my - off)], INK, max(1, s * 0.8))
    if sweat:
        sx, sy = x - face * rx * 0.55, y - ry * 0.75
        E(d, sx, sy, 1.6 * s, 2.4 * s, (150, 210, 255), (40, 80, 140))
        E(d, sx - 0.5 * s, sy - 0.8 * s, 0.6 * s, 0.6 * s, (255, 255, 255))
    if tear:
        tx_, ty_ = ecx[1], ecy + ery + 2 * s
        E(d, tx_, ty_, 1.2 * s, 2.0 * s, (150, 210, 255), (40, 80, 140))
    if shock:
        for k in range(5):
            a = -math.pi / 2 + (k - 2) * 0.42
            r0, r1 = ry + 5 * s, ry + 11 * s
            L(d, [(x + math.cos(a) * r0 * 1.2, y + math.sin(a) * r0), (x + math.cos(a) * r1 * 1.2, y + math.sin(a) * r1)], (255, 240, 200), max(1, s))


def draw_droplet(img, x, y, rx, ry, alpha=110):
    d = ImageDraw.Draw(img, 'RGBA')
    d.ellipse([x - rx - 1, y - ry - 1, x + rx + 1, y + ry + 1], fill=(210, 230, 245, alpha // 2))
    d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(236, 244, 250, alpha // 2))
    d.arc([x - rx, y - ry, x + rx, y + ry], 200, 320, fill=(255, 255, 255, 220), width=1)
    d.arc([x - rx, y - ry, x + rx, y + ry], 20, 150, fill=(150, 175, 200, 160), width=1)
    d.rectangle([x - rx * 0.55, y - ry * 0.6, x - rx * 0.55 + 1, y - ry * 0.6 + 1], fill=(255, 255, 255, 240))


# ---------------------------------------------------------------- ANTS
ANT_OUT = (22, 12, 14)


def ant_colors(base):
    return dict(base=base, dark=shade(base, 0.62), deep=shade(base, 0.4), hi=mix(base, (255, 214, 160), 0.35))


def draw_ant(img, x, y, s=1.0, face=1, phase=0.0, ant=0.0, kind='worker', base=None, rim=None,
             mand=0.0, head_dip=0.0, carry=None, eye_glint=True, walk=1.0):
    """Side-view ant. (x,y) = ground point under thorax. s=1 -> ~48 px long worker.
    kind: worker | soldier | queen | nurse.  head_dip lowers/raises the head (queen lean)."""
    d = ImageDraw.Draw(img, 'RGBA')
    if base is None:
        base = {'worker': (112, 54, 34), 'soldier': (98, 36, 30), 'queen': (121, 47, 61), 'nurse': (126, 70, 44)}[kind]
    C = ant_colors(base)
    f = face

    def T(px, py):
        return (x + f * px * s, y + py * s)

    big = kind == 'queen'
    sol = kind == 'soldier'
    leg_h = 10 if not big else 13
    # body part definitions (local units, facing right)
    gaster = (-15, -leg_h - 2, 10, 7.5) if not big else (-36, -leg_h - 8, 26, 15)
    petiole = (-4, -leg_h + 0.5, 2.2, 2.4) if not big else (-8, -leg_h - 1, 3.5, 3.5)
    thorax = (3, -leg_h, 7, 3.6) if not big else (4, -leg_h - 3, 11, 6.5)
    hd = head_dip
    head = (13.5, -leg_h - 1.5 + hd, 5.8, 5.0) if kind in ('worker', 'nurse') else \
           ((15, -leg_h - 2 + hd, 7.8, 6.6) if sol else (21, -leg_h - 4 + hd, 8.5, 7.2))

    def ell(p, col, out=True, grow=0):
        cx, cy = T(p[0], p[1])
        E(d, cx, cy, p[2] * s + grow, p[3] * s + grow, col, ANT_OUT if out else None)

    def shaded(p):
        if rim is not None:
            cx, cy = T(p[0], p[1])
            E(d, cx - f * 1, cy - 1, p[2] * s + 1, p[3] * s + 1, rim)
        ell(p, C['dark'])
        cx, cy = T(p[0], p[1])
        E(d, cx - f * 0.3 * s, cy - 0.8 * s, p[2] * s * 0.82, p[3] * s * 0.7, C['base'])
        E(d, cx + f * p[2] * s * 0.25, cy - p[3] * s * 0.45, max(1, p[2] * s * 0.28), max(1, p[3] * s * 0.18), C['hi'])

    # legs: attach points on thorax
    atts = [(-1.5, 0), (3, 1), (7, 0)] if not big else [(-3, 0), (4, 1), (11, 0)]
    spread = [(-9, -1), (0, 0), (9, 1)] if not big else [(-14, -1), (0, 0), (14, 1)]
    lw = max(1, s * (1.1 if not big else 1.6))

    def leg(i, far):
        ax, ay = atts[i]
        sx, _ = spread[i]
        ph = phase + (math.pi if (i % 2 == 0) ^ far else 0)
        stride = (4.5 if not big else 3) * walk
        fx = ax + sx + stride * math.sin(ph)
        lift = max(0, math.cos(ph)) * 2.2 * walk
        kx = ax + sx * 0.55 + (2 if i == 2 else -1)
        ky = -leg_h - (3 if not big else 5)
        col = C['deep'] if far else C['dark']
        if far:
            fx += 1.5
        pts = [T(ax, thorax[1] + 1), T(kx, ky), T(fx, -lift)]
        L(d, pts, ANT_OUT, lw + 1)
        L(d, pts, col, lw)
        fxp, fyp = T(fx, -lift)
        L(d, [(fxp, fyp), (fxp + f * 2 * s * (1 if i == 2 else -1), fyp)], ANT_OUT, max(1, lw * 0.8))

    for i in range(3):
        leg(i, True)
    shaded(gaster)
    # gaster segment bands
    gx, gy = T(gaster[0], gaster[1])
    for k in (-0.35, 0.05, 0.45):
        bx = gx + f * k * gaster[2] * s
        hh = gaster[3] * s * math.sqrt(max(0.0, 1 - k * k)) * 0.85
        L(d, [(bx, gy - hh), (bx, gy + hh)], C['dark'], max(1, s * 0.6))
    if big:
        # queen: wing scars on thorax + pale intersegmental bands on swollen gaster
        sx_, sy_ = T(thorax[0] - 2, thorax[1] - thorax[3])
        L(d, [(sx_, sy_), (sx_ - f * 4 * s, sy_ - 3 * s)], C['hi'], max(1, s * 0.8))
        for k in (-0.55, -0.15, 0.25):
            bx = gx + f * k * gaster[2] * s
            hh = gaster[3] * s * math.sqrt(max(0.0, 1 - k * k)) * 0.9
            L(d, [(bx + f * 1, gy - hh), (bx + f * 1, gy + hh)], (196, 120, 110), max(1, s * 0.9))
    shaded(petiole)
    shaded(thorax)
    if sol or big:
        # spines / ridges
        tx_, ty_ = T(thorax[0] - 3, thorax[1] - thorax[3])
        L(d, [(tx_, ty_), (tx_ - f * 1.5 * s, ty_ - 2.5 * s)], C['deep'], max(1, s * 0.8))
    shaded(head)
    hcx, hcy = T(head[0], head[1])
    # eye
    ecx, ecy = T(head[0] + head[2] * 0.25, head[1] - head[3] * 0.25)
    E(d, ecx, ecy, max(1, 1.5 * s * (1.3 if big else 1)), max(1, 1.3 * s * (1.3 if big else 1)), (14, 8, 10))
    if eye_glint and s >= 1.2:
        R(d, ecx - f * 0.5 * s, ecy - 0.6 * s, ecx - f * 0.5 * s, ecy - 0.6 * s, (255, 240, 220))
    # mandibles
    mbx, mby = T(head[0] + head[2] * 0.85, head[1] + head[3] * 0.45)
    ml = (4.0 if not (sol or big) else 6.5) * s
    for k, sgn in enumerate((-1, 1)):
        ang = sgn * (0.25 + 0.55 * mand)
        tip = (mbx + f * ml * math.cos(ang), mby + ml * math.sin(ang) + (1.2 * s if k else 0))
        P(d, [(mbx, mby - s), (mbx, mby + s), tip], C['deep'], ANT_OUT)
    # antennae (elbowed: scape + funiculus)
    for k, off in enumerate((0.0, 1.3)):
        a0 = T(head[0] + head[2] * 0.45, head[1] - head[3] * 0.75)
        w1 = math.sin(ant * 1.0 + k * 1.7) * 1.8
        w2 = math.sin(ant * 1.6 + k * 2.3 + 1) * 3.0
        sl = 6.5 if not big else 9
        elbow = (a0[0] + f * (2.5 + off) * s, a0[1] - (sl + w1 * 0.5) * s)
        tipp = (elbow[0] + f * (8 + w2 * 0.4) * s, elbow[1] + (1.5 + w2) * s)
        col = C['dark'] if k == 0 else C['deep']
        L(d, [a0, elbow, tipp], ANT_OUT, max(1, s * 0.9) + 1)
        L(d, [a0, elbow, tipp], col, max(1, s * 0.9))
        E(d, tipp[0], tipp[1], max(1, 0.9 * s), max(1, 0.9 * s), col)
    for i in range(3):
        leg(i, False)
    if carry is not None:
        carry(d, *T(head[0] + head[2] + 3, head[1] + 1))
    return dict(head=(hcx, hcy), mouth=(mbx, mby))


def draw_ant_front(img, x, y, s=1.0, base=(112, 54, 34), mand=0.0, ant=0.0, look=(0, 0), rim=None, glare=False):
    """Front-facing ant head (looming low-angle stare). s=1 -> head ~40 px wide."""
    d = ImageDraw.Draw(img, 'RGBA')
    C = ant_colors(base)
    if rim:
        E(d, x, y - 1, 21 * s, 18 * s, rim)
    E(d, x, y, 20 * s, 17 * s, C['dark'], ANT_OUT)
    E(d, x, y - 2 * s, 17 * s, 13 * s, C['base'])
    E(d, x - 6 * s, y - 9 * s, 4 * s, 2 * s, C['hi'])
    # clypeus line (flat & stern when glaring)
    if glare:
        L(d, [(x - 7 * s, y + 8 * s), (x + 7 * s, y + 8 * s)], C['deep'], max(1, s))
        for sg in (-1, 1):
            L(d, [(x + sg * 7 * s, y - 7 * s), (x + sg * 19 * s, y - 11 * s)], ANT_OUT, max(2, 2 * s))
    else:
        L(d, [(x - 7 * s, y + 7 * s), (x, y + 9 * s), (x + 7 * s, y + 7 * s)], C['deep'], max(1, s))
    for sg in (-1, 1):
        ex_, ey_ = x + sg * 14 * s, y - 2 * s
        E(d, ex_, ey_, 4.5 * s, 6 * s, (14, 8, 10), ANT_OUT)
        lx = ex_ + look[0] * 1.5 * s
        R(d, lx - s, ey_ - 3 * s, lx, ey_ - 2 * s, (255, 236, 210) if not glare else (255, 210, 120))
        if glare:
            R(d, lx + s, ey_ + s, lx + 1.5 * s, ey_ + 1.5 * s, (255, 120, 60))
        # antenna
        a0 = (x + sg * 6 * s, y - 13 * s)
        w = math.sin(ant + sg) * 4
        el = (x + sg * (10 + w * 0.3) * s, y - 32 * s)
        tp = (x + sg * (26 + w) * s, y - (36 + w * 0.6) * s)
        L(d, [a0, el, tp], ANT_OUT, max(2, 2.2 * s))
        L(d, [a0, el, tp], C['dark'], max(1, 1.4 * s))
        E(d, tp[0], tp[1], 1.4 * s, 1.4 * s, C['dark'], ANT_OUT)
        # mandible
        ang = mand * 0.6
        m0 = (x + sg * 6 * s, y + 13 * s)
        m1 = (x + sg * (14 + 3 * mand) * s, y + 22 * s)
        m2 = (x + sg * (5 - 5 * ang) * s, y + 29 * s)
        P(d, [m0, m1, m2, (x + sg * 3 * s, y + 17 * s)], C['deep'], ANT_OUT)
        for tt in (0.35, 0.65):
            tx_ = m1[0] + (m2[0] - m1[0]) * tt
            ty_ = m1[1] + (m2[1] - m1[1]) * tt
            R(d, tx_ - sg * s, ty_, tx_ - sg * s, ty_, C['hi'])


# ---------------------------------------------------------------- brood
def draw_egg(d, x, y, s=1.0):
    E(d, x, y, 1.6 * s, 2.3 * s, (246, 240, 222), (150, 132, 110))
    R(d, x - 0.5 * s, y - s, x - 0.5 * s, y - s, (255, 255, 255))


def draw_larva(d, x, y, s=1.0, t=0.0):
    for i in range(7):
        a = math.pi * 0.2 + i * 0.22 + 0.05 * math.sin(t + i)
        E(d, x + math.cos(a) * 4 * s, y + math.sin(a) * 4 * s, 2.0 * s * (1 - i * 0.07), 2.0 * s * (1 - i * 0.07), (238, 226, 200), (140, 118, 96))
    R(d, x + 3 * s, y + 0.5 * s, x + 3 * s, y + 0.5 * s, (120, 80, 60))


def draw_pupa(d, x, y, s=1.0):
    E(d, x, y, 2.6 * s, 4.2 * s, (226, 204, 160), (130, 100, 70))
    L(d, [(x - 2 * s, y - s), (x + 2 * s, y - s)], (180, 150, 110), 1)
    L(d, [(x - 2 * s, y + 1.5 * s), (x + 2 * s, y + 1.5 * s)], (180, 150, 110), 1)


def draw_crumb(d, x, y, s=1.0, seed=0, col=(214, 160, 92)):
    rng = np.random.default_rng(seed)
    n = 7
    pts = []
    for i in range(n):
        a = i / n * 2 * math.pi
        r = s * (0.75 + 0.35 * rng.random())
        pts.append((x + math.cos(a) * r * 1.2, y + math.sin(a) * r * 0.8))
    P(d, pts, col, shade(col, 0.5))
    hi = mix(col, (255, 240, 200), 0.5)
    P(d, [(px * 0.6 + x * 0.4 - s * 0.2, py * 0.6 + y * 0.4 - s * 0.25) for px, py in pts[:4]], hi)
    for k in range(int(3 + s / 2)):
        px_, py_ = x + (rng.random() - 0.5) * s * 1.4, y + (rng.random() - 0.5) * s * 0.9
        R(d, px_, py_, px_ + (1 if s > 12 else 0), py_, shade(col, 0.7))


def upscale(arr, k=3):
    return np.repeat(np.repeat(arr, k, axis=0), k, axis=1)
