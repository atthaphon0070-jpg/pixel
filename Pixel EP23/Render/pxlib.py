"""BioPixel 4.5 drawing library: low-res canvas primitives with ordered dithering.

Everything is drawn on a 360x640 float canvas and later scaled x3 (nearest)
to 1080x1920, so every shape stays on the square pixel grid.
"""
import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 360, 640
B4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
BY = B4[YY.astype(int) % 4, XX.astype(int) % 4]


def C(h):
    return np.array([int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)], np.float32)


def P(*hs):
    return np.stack([C(h) for h in hs])


def lerp(a, b, x):
    return a + (b - a) * x


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease(t, a, b):
    if b <= a:
        return float(t >= b)
    return smooth((t - a) / (b - a))


def qramp(val, pal, by):
    n = len(pal)
    idx = np.clip(np.floor(val * (n - 1) + by), 0, n - 1).astype(np.int32)
    return pal[idx]


def hash1(i):
    return (math.sin(i * 127.1 + 311.7) * 43758.5453) % 1.0


# ---------------------------------------------------------------- palettes
HERO_T = P('#4a5670', '#7d8aa3', '#aab6c8', '#d4dce6', '#eef2f7', '#ffffff')
HERO_SKIN = C('#d4dce6')
HERO_TAIL = C('#c9d2de')
HERO_TAIL_HI = C('#f2f5f9')
OUT = C('#1a2130')
WHITE = C('#ffffff')
PUPIL = C('#121722')

BASIL_T = P('#1f3a22', '#2f5532', '#4c7c4e', '#6e9e5e', '#9cc47a')
BASIL_O = C('#122016')
CORN_T = P('#7a5a14', '#b08a22', '#e1c04a', '#f0d872', '#fff2b0')
CORN_O = C('#3f2c0c')
CHILI_T = P('#5a1810', '#8e2a1e', '#c64535', '#e0705a', '#f7b09a')
CHILI_O = C('#2e0b06')
DEBRIS_T = P('#2e231c', '#4a3a2e', '#5e4a3e', '#7a6450', '#9a8268')
DEBRIS_O = C('#17110c')
PAPER_T = P('#8f8a7c', '#b7b1a1', '#d9d4c4', '#ece8dc')

BAC = {
    'olive': P('#2a3318', '#4f5e2c', '#76884a', '#a3b46b', '#cbd894'),
    'teal': P('#163232', '#2e5f5c', '#4f8a82', '#7fb8a8', '#b5e0cf'),
    'pink': P('#42202d', '#7a3a4e', '#a85c6e', '#d48a96', '#f2c0c4'),
    'amber': P('#40300f', '#7a5a24', '#a8843a', '#d4b25a', '#f2dc94'),
    'violet': P('#2a2040', '#4a3a6e', '#6e5a9a', '#9a86c4', '#cbbde8'),
}
BAC_O = C('#10140c')


# ---------------------------------------------------------------- primitives
def pts(cv, px, py, col, w=1, alpha=1.0):
    px = np.asarray(px, np.float64)
    py = np.asarray(py, np.float64)
    if px.size == 0:
        return
    px = np.round(px).astype(int)
    py = np.round(py).astype(int)
    if w > 1:
        o = np.arange(w) - w // 2
        ox, oy = np.meshgrid(o, o)
        px = (px[:, None] + ox.ravel()[None, :]).ravel()
        py = (py[:, None] + oy.ravel()[None, :]).ravel()
    m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    px, py = px[m], py[m]
    if alpha >= 1:
        cv[py, px] = col
    else:
        cv[py, px] = cv[py, px] * (1 - alpha) + np.asarray(col) * alpha


def line(cv, x0, y0, x1, y1, col, w=1, alpha=1.0):
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 2
    ts = np.linspace(0, 1, n)
    pts(cv, x0 + (x1 - x0) * ts, y0 + (y1 - y0) * ts, col, w, alpha)


def polyline(cv, xs, ys, col, w=1, alpha=1.0):
    for i in range(len(xs) - 1):
        line(cv, xs[i], ys[i], xs[i + 1], ys[i + 1], col, w, alpha)


def polyfill(cv, poly, col, alpha=1.0, outline=None):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x0, x1 = int(math.floor(min(xs))) - 1, int(math.ceil(max(xs))) + 2
    y0, y1 = int(math.floor(min(ys))) - 1, int(math.ceil(max(ys))) + 2
    gx0, gx1, gy0, gy1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if gx0 >= gx1 or gy0 >= gy1:
        return
    img = Image.new('L', (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(img).polygon([(x - x0, y - y0) for x, y in poly], fill=255,
                                outline=128 if outline is not None else None)
    a = np.array(img)[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0]
    reg = cv[gy0:gy1, gx0:gx1]
    m = a == 255
    if alpha >= 1:
        reg[m] = col
    else:
        reg[m] = reg[m] * (1 - alpha) + col * alpha
    if outline is not None:
        reg[a == 128] = outline


def shape(cv, cx, cy, rx, ry, ang=0.0, tones=None, outline=None, kind='ellipse', alpha=1.0,
          spec=None, light=(-0.55, -0.7), dither=1.0, p=6.0, seed=0.0, shade_bias=0.0):
    rx = max(rx, 0.5)
    ry = max(ry, 0.5)
    R = max(rx, ry) * 1.45 + 2
    x0, x1 = int(math.floor(cx - R)), int(math.ceil(cx + R))
    y0, y1 = int(math.floor(cy - R)), int(math.ceil(cy + R))
    gx0, gx1, gy0, gy1 = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if gx0 >= gx1 or gy0 >= gy1:
        return None
    ys, xs = np.mgrid[gy0 - 1:gy1 + 1, gx0 - 1:gx1 + 1].astype(np.float32)
    dx = xs + 0.5 - cx
    dy = ys + 0.5 - cy
    ca, sa = math.cos(ang), math.sin(ang)
    lu = dx * ca + dy * sa
    lv = -dx * sa + dy * ca
    u = lu / rx
    v = lv / ry
    if kind == 'ellipse':
        d = u * u + v * v
    elif kind == 'super':
        d = (np.abs(u) ** p + np.abs(v) ** p) ** (2 / p)
    elif kind == 'leaf':
        hw = np.maximum(1 - u * u, 1e-3)
        d = np.where(np.abs(u) < 1, np.maximum(u ** 4, (v / hw) ** 2), 2.0)
    elif kind == 'capsule':
        uu = np.maximum(np.abs(lu) - (rx - ry), 0) / ry
        v = lv / ry
        u = np.sign(lu) * uu
        d = uu * uu + v * v
    elif kind == 'kernel':
        wv = 0.8 - 0.25 * v
        d = (u / wv) ** 2 + v * v
    elif kind == 'blob':
        th = np.arctan2(v, u)
        rr = np.sqrt(u * u + v * v)
        k = 1 + 0.17 * np.sin(3 * th + seed) + 0.1 * np.sin(5 * th + 2.3 * seed)
        d = (rr / k) ** 2
    else:
        raise ValueError(kind)
    inside = d <= 1
    core = inside[1:-1, 1:-1]
    if not core.any():
        return None
    edge = core & ~(inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:])
    reg = cv[gy0:gy1, gx0:gx1]
    if tones is not None:
        tones = np.asarray(tones, np.float32)
        if tones.ndim == 1:
            tones = tones[None, :]
        n = len(tones)
        if n == 1:
            col = np.broadcast_to(tones[0], reg.shape)
            val = None
        else:
            dd = np.clip(d[1:-1, 1:-1], 0, 1)
            nz = np.sqrt(1 - dd)
            uc, vc = u[1:-1, 1:-1], v[1:-1, 1:-1]
            nx = uc * ca - vc * sa
            ny = uc * sa + vc * ca
            L = np.array([light[0], light[1], 0.75])
            L = L / np.linalg.norm(L)
            lit = nx * L[0] + ny * L[1] + nz * L[2]
            val = np.clip(0.42 + 0.62 * lit + shade_bias, 0, 1)
            by = BY[gy0:gy1, gx0:gx1]
            idx = np.clip(np.floor(val * (n - 1) + 0.5 + (by - 0.5) * dither), 0, n - 1).astype(np.int32)
            col = tones[idx]
            if spec is not None:
                col = col.copy()
                col[val > 0.97] = spec
        m = core & ~edge if outline is not None else core
        if alpha >= 1:
            reg[m] = col[m]
        else:
            reg[m] = reg[m] * (1 - alpha) + col[m] * alpha
    if outline is not None:
        if alpha >= 1:
            reg[edge] = outline
        else:
            reg[edge] = reg[edge] * (1 - alpha) + outline * alpha
    return (gy0, gx0, core)


def disc(cv, x, y, r, col, alpha=1.0):
    if r < 0.8:
        pts(cv, [x], [y], col, 1, alpha)
        return
    shape(cv, x, y, r, r, 0, col, None, alpha=alpha)


def ring(cv, x, y, r, col, alpha=1.0, hi=None):
    """Bubble: outline ring plus highlight pixel."""
    if r < 1.2:
        pts(cv, [x], [y], col, 1, alpha)
        return
    R = int(r) + 2
    ys, xs = np.mgrid[int(y) - R:int(y) + R + 1, int(x) - R:int(x) + R + 1]
    d = np.hypot(xs + 0.5 - x, ys + 0.5 - y)
    m = (d <= r) & (d > r - 1.1)
    pts(cv, xs[m], ys[m], col, 1, alpha)
    if hi is not None:
        pts(cv, [x - r * 0.4], [y - r * 0.4], hi, 1 if r < 4 else 2, 1.0)


def star(cv, x, y, r, fill, outline):
    poly = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        poly.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    polyfill(cv, poly, fill, outline=outline)


def vignette_mask(strength=0.35):
    d = np.hypot((XX - 180) / 200, (YY - 320) / 360)
    return 1 - strength * np.clip(d - 0.55, 0, 1) ** 1.3


VIG = vignette_mask()[..., None]

# ---------------------------------------------------------------- pixel font 5x7
FONT = {
    'A': [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    'B': ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    'C': [".####", "#....", "#....", "#....", "#....", "#....", ".####"],
    'D': ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    'E': ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    'F': ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    'G': [".####", "#....", "#....", "#..##", "#...#", "#...#", ".###."],
    'H': ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    'I': ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
    'K': ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    'L': ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    'N': ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    'O': [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    'P': ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    'R': ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    'S': [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    'T': ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    'U': ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    'V': ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
    'W': ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
    'Y': ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    '.': [".....", ".....", ".....", ".....", ".....", ".....", "..#.."],
    '!': ["..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."],
    '?': [".###.", "#...#", "....#", "..##.", "..#..", ".....", "..#.."],
    ' ': [".....", ".....", ".....", ".....", ".....", ".....", "....."],
}


def text_width(s, scale=1):
    return len(s) * 6 * scale - scale


def ptext(cv, s, x, y, col, scale=1, shadow=C('#0d1210'), center=False):
    if center:
        x = x - text_width(s, scale) / 2
    x, y = int(round(x)), int(round(y))
    cells = []
    for i, ch in enumerate(s.upper()):
        g = FONT.get(ch, FONT[' '])
        for r, row in enumerate(g):
            for c, v in enumerate(row):
                if v == '#':
                    cells.append((x + (i * 6 + c) * scale, y + r * scale))
    if not cells:
        return
    cx = np.array([c[0] for c in cells])
    cy = np.array([c[1] for c in cells])
    if shadow is not None:
        for ox in (-1, 0, 1, 2):
            for oy in (-1, 0, 1, 2):
                for a in range(scale):
                    for b in range(scale):
                        pts(cv, cx + a + ox, cy + b + oy, shadow)
    for a in range(scale):
        for b in range(scale):
            pts(cv, cx + a, cy + b, col)


# ---------------------------------------------------------------- the white swimmer
def eye(cv, x, y, rx, ry, look=(0, 0), lids=0.0, kind='normal', pupil=0.5, skin=HERO_SKIN):
    if rx < 1.3:
        pts(cv, [x], [y], OUT, 1 if rx < 0.9 else 2)
        return
    if kind == 'x':
        k = rx * 0.9
        line(cv, x - k, y - k, x + k, y + k, OUT, max(1, int(rx / 3)))
        line(cv, x - k, y + k, x + k, y - k, OUT, max(1, int(rx / 3)))
        return
    if kind == 'shut':
        xs = np.linspace(x - rx, x + rx, int(2 * rx) + 2)
        ys = y + 0.25 * ry * (1 - ((xs - x) / rx) ** 2)
        pts(cv, xs, ys, OUT, max(1, int(rx / 3.5)))
        return
    shape(cv, x, y, rx, ry, 0, WHITE, OUT)
    pr = max(0.8, rx * pupil)
    px = x + look[0] * (rx - pr) * 0.75
    py = y + look[1] * (ry - pr) * 0.7
    shape(cv, px, py, pr, pr * 1.12, 0, PUPIL, None)
    if pr >= 1.5:
        pts(cv, [px - pr * 0.35], [py - pr * 0.4], WHITE, 1 if pr < 4 else 2)
    if lids > 0:
        R = int(max(rx, ry)) + 2
        ys, xs = np.mgrid[int(y) - R:int(y) + R + 1, int(x) - R:int(x) + R + 1]
        d = ((xs + 0.5 - x) / rx) ** 2 + ((ys + 0.5 - y) / ry) ** 2
        cut = y - ry + 2 * ry * lids
        m = (d <= 1.0) & (ys + 0.5 < cut)
        pts(cv, xs[m], ys[m], skin)
        lm = (d <= 1.0) & (ys + 0.5 >= cut) & (ys + 0.5 < cut + max(1, rx / 4))
        pts(cv, xs[lm], ys[lm], OUT)


def mouth(cv, x, y, s, kind='smile', talk=0.0):
    w = 0.26 * s
    lw = max(1, int(round(s / 11)))
    if talk > 0.06 and kind not in ('scream',):
        kind = 'talk'
    if kind in ('talk', 'o', 'scream'):
        if kind == 'scream':
            rx, ry = 0.24 * s, 0.30 * s
        elif kind == 'o':
            rx, ry = 0.1 * s, 0.12 * s
        else:
            rx, ry = 0.17 * s + 0.07 * s * talk, 0.05 * s + 0.2 * s * talk
        if rx < 1.2:
            pts(cv, [x], [y], OUT, 2)
            return
        shape(cv, x, y + ry * 0.3, rx, ry, 0, C('#4a1420'), OUT)
        if ry > 2.5:
            shape(cv, x, y + ry * 0.95, rx * 0.6, ry * 0.4, 0, C('#e0606a'), None)
        return
    n = max(4, int(2 * w) + 2)
    xs = np.linspace(-w, w, n)
    if kind == 'smile':
        ys = 0.45 * w * (1 - (xs / w) ** 2)
    elif kind == 'frown':
        ys = -0.45 * w * (1 - (xs / w) ** 2) + 0.3 * w
    elif kind == 'flat':
        ys = np.zeros_like(xs)
    elif kind == 'wavy':
        ys = 0.18 * w * np.sin(xs / w * 3 * math.pi)
    elif kind == 'smirk':
        ys = -0.35 * w * np.clip(xs / w, 0, 1) ** 2 + 0.1 * w * (1 - (xs / w) ** 2)
    elif kind == 'grit':
        shape(cv, x, y, w * 0.9, 0.13 * s, 0, WHITE, OUT, kind='super', p=4)
        for k in (-0.45, 0, 0.45):
            line(cv, x + k * w * 0.9, y - 0.1 * s, x + k * w * 0.9, y + 0.1 * s, OUT)
        return
    else:
        ys = np.zeros_like(xs)
    pts(cv, x + xs, y + ys, OUT, lw)


def hero(cv, cx, cy, s, t, ang=0.0, eyes='normal', mouth_kind='smile', talk=0.0, look=(0.3, 0),
         lids=0.0, brows=None, tail_amp=1.0, tail_speed=11.0, eye_scale=1.0, pupil=0.48,
         goo=False, squash=1.0, alpha=1.0, tail_len=2.9):
    """The iconic white swimmer.  s = head half-width in canvas pixels, ang = heading."""
    hx, hy = math.cos(ang), math.sin(ang)
    px, py = -hy, hx
    # tail
    N = max(8, int(s * 1.6))
    L = s * tail_len
    pts_t = []
    for i in range(N + 1):
        f = i / N
        dist = s * 0.78 + L * f
        off = math.sin(t * tail_speed - f * 5.2) * s * 0.42 * tail_amp * (f ** 0.85)
        r = s * 0.27 * (1 - f) ** 0.9 + 0.55
        pts_t.append((cx - hx * dist + px * off, cy - hy * dist + py * off, r))
    for x, y, r in pts_t:
        disc(cv, x, y, r + 1, OUT)
    for x, y, r in pts_t:
        disc(cv, x, y, r, HERO_TAIL)
    for x, y, r in pts_t[:-2]:
        if r > 1.6:
            disc(cv, x - r * 0.25, y - r * 0.35, r * 0.45, HERO_TAIL_HI)
    # head
    shape(cv, cx, cy, s * squash, s * 0.8 / squash, ang, HERO_T, OUT, spec=WHITE, light=(-0.5, -0.85))
    if goo:
        shape(cv, cx - 0.15 * s, cy - 0.55 * s, 0.42 * s, 0.17 * s, -0.2, DEBRIS_T[1:4], None, kind='blob', seed=2)
        dy = (t * 1.3 % 1.0) * s * 0.9
        disc(cv, cx + 0.28 * s, cy - 0.45 * s + dy, max(0.8, s * 0.07), DEBRIS_T[2])
    # face (screen aligned, shifted toward heading)
    fx = cx + hx * 0.16 * s
    fy = cy + hy * 0.12 * s - 0.04 * s
    erx, ery = 0.2 * s * eye_scale, 0.26 * s * eye_scale
    ex1, ex2 = fx - 0.33 * s, fx + 0.33 * s
    ey = fy - 0.12 * s
    kinds = eyes if isinstance(eyes, tuple) else (eyes, eyes)
    lid = lids if isinstance(lids, tuple) else (lids, lids)
    eye(cv, ex1, ey, erx, ery, look, lid[0], kinds[0], pupil)
    eye(cv, ex2, ey, erx, ery, look, lid[1], kinds[1], pupil)
    if brows is not None and s >= 6:
        # brows = (left_tilt, right_tilt, raise); tilt>0 -> inner end down (angry)
        bl, br, rz = brows
        bw = 0.2 * s
        by = ey - ery - 0.1 * s - rz * 0.12 * s
        lw = max(1, int(round(s / 9)))
        line(cv, ex1 - bw, by - bl * 0.12 * s, ex1 + bw, by + bl * 0.12 * s, OUT, lw)
        line(cv, ex2 - bw, by + br * 0.12 * s, ex2 + bw, by - br * 0.12 * s, OUT, lw)
    mouth(cv, fx, fy + 0.32 * s, s, mouth_kind, talk)


# ---------------------------------------------------------------- food debris
def basil(cv, x, y, rx, ry, ang=0.0, alpha=1.0, shine=False):
    shape(cv, x, y, rx, ry, ang, BASIL_T, BASIL_O, kind='leaf', spec=C('#c8e6a0') if shine else None,
          alpha=alpha, light=(-0.3, -0.9))
    if rx > 7:
        ca, sa = math.cos(ang), math.sin(ang)
        line(cv, x - ca * rx * 0.85, y - sa * rx * 0.85, x + ca * rx * 0.85, y + sa * rx * 0.85, BASIL_T[1])
        if rx > 14:
            for k in (-0.5, -0.15, 0.2, 0.5):
                bx, byy = x + ca * rx * k, y + sa * rx * k
                for sgn in (-1, 1):
                    ex = bx + ca * rx * 0.18 - sa * sgn * ry * 0.6
                    ey = byy + sa * rx * 0.18 + ca * sgn * ry * 0.6
                    line(cv, bx, byy, ex, ey, BASIL_T[1])


def corn(cv, x, y, r, ang=0.0, hollow=0.0, alpha=1.0):
    shape(cv, x, y, r * 0.95, r, ang, CORN_T, CORN_O, kind='kernel', spec=WHITE, alpha=alpha)
    ca, sa = math.cos(ang), math.sin(ang)
    # pale tip cap
    tx, ty = x - sa * r * 0.85, y + ca * r * 0.85
    shape(cv, tx, ty, r * 0.3, r * 0.17, ang, P('#b8a98a', '#efe6c8'), CORN_O)
    if r > 6:
        # hull texture streaks
        for k in (-0.35, 0.0, 0.35):
            x0 = x + ca * r * k - sa * (-0.55) * r
            y0 = y + sa * r * k + ca * (-0.55) * r
            x1 = x + ca * r * k * 0.7 - sa * 0.4 * r
            y1 = y + sa * r * k * 0.7 + ca * 0.4 * r
            line(cv, x0, y0, x1, y1, CORN_T[3], 1, 0.55)
    if hollow > 0.01:
        shape(cv, x, y - 0.05 * r, r * 0.68 * hollow, r * 0.72 * hollow, ang, P('#3c2c10', '#5a4418'), None,
              kind='kernel')


def chili(cv, x, y, ln, ang=0.0, seeds=True, stem=False, alpha=1.0):
    rr = ln * 0.32
    shape(cv, x, y, ln, rr, ang, CHILI_T, CHILI_O, kind='capsule', spec=C('#ffd8c8'), alpha=alpha,
          light=(-0.3, -0.9))
    ca, sa = math.cos(ang), math.sin(ang)
    if ln > 7:
        # cut face showing pale flesh
        ex, ey = x + ca * ln * 0.82, y + sa * ln * 0.82
        shape(cv, ex, ey, rr * 0.35, rr * 0.8, ang, P('#e88a70', '#f6c8a8'), CHILI_O)
    if seeds and ln > 9:
        for k in (-0.4, -0.1, 0.25):
            pts(cv, [x + ca * ln * k + sa * rr * 0.2], [y + sa * ln * k - ca * rr * 0.2], C('#f4e2a0'),
                1 if ln < 22 else 2)
    if stem:
        sx, sy = x - ca * ln, y - sa * ln
        line(cv, sx, sy, sx - ca * ln * 0.3 - sa * 3, sy - sa * ln * 0.3 - 3, C('#4c7c4e'), max(1, int(ln / 10)))


def debris(cv, x, y, r, seed=1.0, ang=0.0, alpha=1.0):
    shape(cv, x, y, r, r * 0.75, ang, DEBRIS_T, DEBRIS_O, kind='blob', seed=seed, alpha=alpha)
    if r > 6:
        for k in range(4):
            a = seed * 3 + k * 1.7
            pts(cv, [x + math.cos(a) * r * 0.45], [y + math.sin(a) * r * 0.3], DEBRIS_T[4 - (k % 2) * 3])


def paper(cv, x, y, r, ang=0.0, alpha=1.0):
    shape(cv, x, y, r, r * 0.45, ang, PAPER_T, C('#5e5a50'), kind='blob', seed=4.0, alpha=alpha)


# ---------------------------------------------------------------- bacteria
def bacterium(cv, x, y, kind, s, ang, t, mood='curious', col='olive', seed=0.0, look=(0, 0),
              alpha=1.0, glow=False):
    tones = BAC[col]
    jit = 0.0
    if mood == 'panic':
        x += math.sin(t * 61 + seed * 7) * s * 0.12
        y += math.cos(t * 53 + seed * 3) * s * 0.12
    wob = math.sin(t * 6 + seed) * 0.08
    if kind == 'rod':
        L = s * 1.15
        ca, sa = math.cos(ang), math.sin(ang)
        # flagella
        if s >= 4:
            for k, base in enumerate((-1.0, -0.4, 0.4, 1.0)):
                bx = x - ca * L * 0.95 + (-sa) * s * 0.35 * base
                by = y - sa * L * 0.95 + ca * s * 0.35 * base
                n = 9
                xs, ys = [], []
                for i in range(n):
                    f = i / (n - 1)
                    d = f * s * 1.6
                    o = math.sin(t * 14 + f * 7 + k + seed) * s * 0.18
                    xs.append(bx - ca * d - sa * o + (-sa) * base * f * s * 0.4)
                    ys.append(by - sa * d + ca * o + ca * base * f * s * 0.4)
                polyline(cv, xs, ys, tones[1], 1, 0.8 * alpha)
        if glow:
            shape(cv, x, y, L + 3, s * 0.48 + 3, ang, C('#fff2b0'), None, kind='capsule', alpha=0.35)
        shape(cv, x, y, L, s * 0.48 * (1 + wob), ang, tones, BAC_O, kind='capsule', spec=tones[4], alpha=alpha)
        if s >= 7:
            for k in (-0.5, 0.1, 0.6):
                pts(cv, [x + ca * L * k * 0.8 + sa * s * 0.18], [y + sa * L * k * 0.8 - ca * s * 0.18 + s * 0.1],
                    tones[1])
        fx, fy = x + math.cos(ang) * L * 0.35, y + math.sin(ang) * L * 0.35
        _bac_face(cv, fx, fy - s * 0.05, s * 0.9, t, mood, look, seed)
    elif kind == 'cocci':
        offs = [(-0.55, 0.35), (0.55, 0.35), (0.0, -0.45), (1.05, -0.3)]
        for i, (ox, oy) in enumerate(offs[1:] + offs[:1]):
            r = s * 0.55 * (1 + 0.06 * math.sin(t * 5 + i + seed))
            shape(cv, x + ox * s, y + oy * s, r, r, 0, tones, BAC_O, spec=tones[4], alpha=alpha)
        _bac_face(cv, x - 0.55 * s, y + 0.35 * s, s * 0.8, t, mood, look, seed)
    elif kind == 'spiral':
        ca, sa = math.cos(ang), math.sin(ang)
        n = 9
        for i in range(n):
            f = i / (n - 1) - 0.5
            o = math.sin(f * 9 + t * 8 + seed) * s * 0.35
            disc(cv, x + ca * f * s * 3 - sa * o, y + sa * f * s * 3 + ca * o, s * 0.3 + 1, BAC_O)
        for i in range(n):
            f = i / (n - 1) - 0.5
            o = math.sin(f * 9 + t * 8 + seed) * s * 0.35
            disc(cv, x + ca * f * s * 3 - sa * o, y + sa * f * s * 3 + ca * o, s * 0.3, tones[2 + (i % 2)])
        o = math.sin(0.5 * 9 + t * 8 + seed) * s * 0.35
        _bac_face(cv, x + ca * s * 1.5 - sa * o, y + sa * s * 1.5 + ca * o, s * 0.75, t, mood, look, seed)


def _bac_face(cv, x, y, s, t, mood, look, seed):
    if s < 3:
        pts(cv, [x - 1, x + 1], [y, y], OUT)
        return
    blink = (t * 0.7 + seed * 0.37) % 1.0 < 0.05
    er = s * 0.2
    pr = 0.5
    lk = look
    if mood == 'panic':
        er = s * 0.27
        pr = 0.28
        lk = (math.sin(t * 40 + seed), math.cos(t * 37 + seed) * 0.5)
    elif mood == 'blank':
        pr = 0.3
    for sx in (-1, 1):
        ex = x + sx * s * 0.25
        if blink and mood != 'panic':
            line(cv, ex - er, y, ex + er, y, OUT)
        elif mood == 'rude' and sx == -1:
            line(cv, ex - er, y, ex + er, y - 1, OUT)
        else:
            eye(cv, ex, y, er, er * 1.15, lk, 0.0, 'normal', pr)
    my = y + s * 0.38
    if mood == 'panic':
        shape(cv, x, my, s * 0.13, s * 0.17, 0, C('#2a0c10'), OUT)
    elif mood == 'rude':
        line(cv, x - s * 0.15, my, x + s * 0.15, my, OUT)
        shape(cv, x + s * 0.05, my + s * 0.1, s * 0.09, s * 0.12, 0, C('#e0606a'), OUT)
    elif mood == 'blank':
        line(cv, x - s * 0.1, my, x + s * 0.1, my, OUT)
    else:
        mouth(cv, x, my, s * 0.7, 'smile')


# ---------------------------------------------------------------- small icons for the final rant
def ant_icon(cv, x, y, s):
    for k, r in ((-1.1, 0.42), (0, 0.36), (1.05, 0.5)):
        shape(cv, x + k * s, y, r * s, r * s * 0.8, 0, P('#1a1410', '#3a2c22', '#6a5040'), C('#0a0806'))
    for k in (-0.4, 0, 0.4):
        line(cv, x + k * s, y, x + k * s - 0.3 * s, y + 0.8 * s, C('#1a1410'))
        line(cv, x + k * s, y, x + k * s + 0.3 * s, y + 0.8 * s, C('#1a1410'))
    line(cv, x - 1.4 * s, y - 0.2 * s, x - 1.9 * s, y - 0.9 * s, C('#1a1410'))


def monster_icon(cv, x, y, s, t):
    shape(cv, x, y, s, s * 0.9, 0, P('#2c1a40', '#4e2e70', '#7a4aa8', '#a678d0'), C('#140a20'), kind='blob', seed=1.3)
    eye(cv, x, y - s * 0.2, s * 0.32, s * 0.32, (math.sin(t * 5), 0), 0, 'normal', 0.45)
    for k in (-0.3, 0, 0.3):
        polyfill(cv, [(x + k * s - s * 0.12, y + s * 0.35), (x + k * s + s * 0.12, y + s * 0.35),
                      (x + k * s, y + s * 0.58)], WHITE)


def beer_icon(cv, x, y, s):
    shape(cv, x, y, s * 0.6, s * 0.85, 0, P('#7a4a0c', '#b8761a', '#e0a030', '#f6c860'), C('#2a1604'), kind='super', p=5)
    shape(cv, x + s * 0.75, y, s * 0.28, s * 0.4, 0, None, C('#2a1604'))
    shape(cv, x, y - s * 0.85, s * 0.7, s * 0.28, 0, P('#d8d4c8', '#ffffff'), C('#2a1604'), kind='blob', seed=2)
