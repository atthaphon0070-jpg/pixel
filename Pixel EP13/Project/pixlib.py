"""BioPixel EP13 core pixel-art library.

Everything is drawn directly on a 360x640 canvas with aliased primitives
(1 canvas pixel = 3x3 real pixels after integer nearest-neighbour upscale).
"""
import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 360, 640


def hexc(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ---------------------------------------------------------------- palettes
PAL = {
    'A': [hexc(c) for c in ('#151A38', '#6549A0', '#E388BB', '#F8D8B9')],
    'B': [hexc(c) for c in ('#163B64', '#42A8CE', '#B6E6F2', '#F8F8F4')],
    'C': [hexc(c) for c in ('#631E39', '#C84450', '#F08078', '#FFD0A9')],
    'D': [hexc(c) for c in ('#15516B', '#2799C8', '#73DEF3', '#E3FAFF')],
    'E': [hexc(c) for c in ('#304871', '#7B8EB9', '#D8B5D7', '#F4E1CD')],
}
WHITE = (255, 255, 255)
INK = (16, 14, 30)
SKIN = [hexc(c) for c in ('#5A3346', '#9A5E58', '#D9A07E', '#F8D8B9')]
HAIR = [hexc(c) for c in ('#1E1630', '#3A2950', '#5B4278')]
SHIRT = [hexc(c) for c in ('#1F2E4F', '#304871', '#4B66A0')]
IRIS = [hexc(c) for c in ('#3B2416', '#6B4426', '#9C6A3A')]

BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], float) / 16 + 1 / 32
_b8 = np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]], float)
BAYER8 = (_b8 + 0.5) / 64
BAY4_FULL = np.tile(BAYER4, (H // 4 + 1, W // 4 + 1))[:H, :W]
BAY8_FULL = np.tile(BAYER8, (H // 8 + 1, W // 8 + 1))[:H, :W]


def clamp(v, a=0.0, b=1.0):
    return a if v < a else b if v > b else v


def lerp(a, b, t):
    return a + (b - a) * t


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = clamp(t)
    return t ** 3


def seg(t, a, b):
    """0..1 progress of t across [a,b]."""
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


# ---------------------------------------------------------------- backgrounds
def dither_ramp(values, colors, sharp=3.0, bayer=BAY4_FULL):
    """values: HxW float array in [0, len(colors)-1]; returns HxWx3 uint8.
    Selective dithering: solid colour bands with dithered borders."""
    n = len(colors)
    v = np.clip(values, 0, n - 1 - 1e-6)
    base = np.floor(v).astype(int)
    frac = v - base
    frac = np.clip((frac - 0.5) * sharp + 0.5, 0, 1)
    b = bayer[:v.shape[0], :v.shape[1]]
    idx = base + (frac > b)
    idx = np.clip(idx, 0, n - 1)
    pal = np.array(colors, np.uint8)
    return pal[idx]


YY, XX = np.mgrid[0:H, 0:W].astype(float)


def vgrad(colors, y0=0, y1=H, sharp=3.0):
    v = (YY - y0) / max(1, (y1 - y0)) * (len(colors) - 1)
    return dither_ramp(v, colors, sharp)


def radial(colors, cx, cy, r, sharp=3.0, sy=1.0):
    d = np.sqrt((XX - cx) ** 2 + ((YY - cy) / sy) ** 2) / r
    v = d * (len(colors) - 1)
    return dither_ramp(v, colors, sharp)


def to_img(arr):
    return Image.fromarray(arr.astype(np.uint8), 'RGB')


def bayer_dissolve(a, b, p, block=1):
    """Pixel dissolve: p=0 -> a, p=1 -> b."""
    A = np.asarray(a)
    B = np.asarray(b)
    if block == 1:
        m = BAY8_FULL < p
    else:
        small = BAY8_FULL[:H // block + 1, :W // block + 1]
        m = np.repeat(np.repeat(small, block, 0), block, 1)[:H, :W] < p
    return to_img(np.where(m[..., None], B, A))


# ---------------------------------------------------------------- pixel font
_G = {
    'A': ".###.|#...#|#...#|#####|#...#|#...#|#...#",
    'B': "####.|#...#|#...#|####.|#...#|#...#|####.",
    'C': ".####|#....|#....|#....|#....|#....|.####",
    'D': "####.|#...#|#...#|#...#|#...#|#...#|####.",
    'E': "#####|#....|#....|####.|#....|#....|#####",
    'F': "#####|#....|#....|####.|#....|#....|#....",
    'G': ".####|#....|#....|#.###|#...#|#...#|.###.",
    'H': "#...#|#...#|#...#|#####|#...#|#...#|#...#",
    'I': "#####|..#..|..#..|..#..|..#..|..#..|#####",
    'J': "..###|...#.|...#.|...#.|...#.|#..#.|.##..",
    'K': "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#",
    'L': "#....|#....|#....|#....|#....|#....|#####",
    'M': "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#",
    'N': "#...#|##..#|#.#.#|#..##|#...#|#...#|#...#",
    'O': ".###.|#...#|#...#|#...#|#...#|#...#|.###.",
    'P': "####.|#...#|#...#|####.|#....|#....|#....",
    'Q': ".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#",
    'R': "####.|#...#|#...#|####.|#.#..|#..#.|#...#",
    'S': ".####|#....|#....|.###.|....#|....#|####.",
    'T': "#####|..#..|..#..|..#..|..#..|..#..|..#..",
    'U': "#...#|#...#|#...#|#...#|#...#|#...#|.###.",
    'V': "#...#|#...#|#...#|#...#|#...#|.#.#.|..#..",
    'W': "#...#|#...#|#...#|#.#.#|#.#.#|##.##|#...#",
    'X': "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#",
    'Y': "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..",
    'Z': "#####|....#|...#.|..#..|.#...|#....|#####",
    '0': ".###.|#...#|#..##|#.#.#|##..#|#...#|.###.",
    '1': "..#..|.##..|..#..|..#..|..#..|..#..|.###.",
    '2': ".###.|#...#|....#|...#.|..#..|.#...|#####",
    '3': "####.|....#|....#|.###.|....#|....#|####.",
    '!': "..#..|..#..|..#..|..#..|..#..|.....|..#..",
    '?': ".###.|#...#|....#|...#.|..#..|.....|..#..",
    '.': ".....|.....|.....|.....|.....|.....|..#..",
    ',': ".....|.....|.....|.....|.....|..#..|.#...",
    '-': ".....|.....|.....|.###.|.....|.....|.....",
    '/': "....#|....#|...#.|..#..|.#...|#....|#....",
    ':': ".....|..#..|.....|.....|.....|..#..|.....",
    "'": "..#..|..#..|.....|.....|.....|.....|.....",
    '+': ".....|..#..|..#..|#####|..#..|..#..|.....",
    '(': "...#.|..#..|.#...|.#...|.#...|..#..|...#.",
    ')': ".#...|..#..|...#.|...#.|...#.|..#..|.#...",
    ' ': ".....|.....|.....|.....|.....|.....|.....",
}
GLYPH = {k: [[c == '#' for c in row] for row in v.split('|')] for k, v in _G.items()}


def text_width(s, sc=1):
    return (len(s) * 6 - 1) * sc


def draw_text(img, x, y, s, col, sc=1, shadow=INK, outline=True, center=False):
    s = s.upper()
    if center:
        x = int(x - text_width(s, sc) / 2)
    px = img.load()
    pts = []
    for i, ch in enumerate(s):
        g = GLYPH.get(ch, GLYPH[' '])
        for r, row in enumerate(g):
            for c, on in enumerate(row):
                if on:
                    pts.append((x + (i * 6 + c) * sc, y + r * sc))
    def put(ox, oy, colr):
        for (X, Y) in pts:
            for dx in range(sc):
                for dy in range(sc):
                    xx, yy = X + dx + ox, Y + dy + oy
                    if 0 <= xx < W and 0 <= yy < H:
                        px[xx, yy] = colr
    if shadow is not None:
        if outline:
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                put(ox, oy, shadow)
        put(1, 2 if sc > 1 else 1, shadow)
    put(0, 0, col)


def label(img, x, y, s, col=WHITE, sc=2, tx=None, ty=None, line_col=None, appear=1.0):
    """Anatomical label with a leader line to (tx,ty). appear in 0..1 types it in."""
    if appear <= 0:
        return
    n = max(1, int(math.ceil(len(s) * clamp(appear * 1.6))))
    d = ImageDraw.Draw(img)
    if tx is not None and appear > 0.05:
        lc = line_col or col
        w = text_width(s, sc)
        ax = x + w + 2 if tx > x + w else x - 3
        ay = y + 3 * sc
        ax = min(max(ax, 0), W - 1)
        p = clamp(appear * 2)
        ex, ey = lerp(ax, tx, p), lerp(ay, ty, p)
        d.line([(ax, ay), (ex, ey)], fill=INK, width=3)
        d.line([(ax, ay), (ex, ey)], fill=lc, width=1)
        if p >= 1:
            d.rectangle([tx - 1, ty - 1, tx + 1, ty + 1], fill=lc)
    draw_text(img, x, y, s[:n], col, sc)


# ---------------------------------------------------------------- primitives
def ell(d, cx, cy, rx, ry, fill=None, outline=None, width=1):
    rx, ry = max(0.5, rx), max(0.5, ry)
    d.ellipse([round(cx - rx), round(cy - ry), round(cx + rx), round(cy + ry)], fill=fill, outline=outline,
              width=width)


def rect(d, x0, y0, x1, y1, fill):
    d.rectangle([round(x0), round(y0), round(x1), round(y1)], fill=fill)


def poly_mask(points, size=(W, H)):
    m = Image.new('L', size, 0)
    ImageDraw.Draw(m).polygon([(round(x), round(y)) for x, y in points], fill=255)
    return np.asarray(m) > 0


def shade_fill(arr, mask, colors, value):
    """Fill pixels of mask using dither_ramp(value)."""
    sub = dither_ramp(value, colors, 3.0)
    arr[mask] = sub[mask]


def thick_line(d, pts, w, fill):
    pts = [(round(x), round(y)) for x, y in pts]
    if len(pts) < 2:
        return
    d.line(pts, fill=fill, width=max(1, int(round(w))), joint='curve')


def pixel_drop(d, cx, cy, r, body=(250, 240, 245), shade=(214, 190, 214), hi=WHITE, out=INK, tail=0.0, ang=0.0):
    """Liquid droplet with optional teardrop tail pointing at angle ang (radians, direction of the tail)."""
    if tail > 0:
        tx, ty = cx + math.cos(ang) * r * (1 + tail), cy + math.sin(ang) * r * (1 + tail)
        nx, ny = -math.sin(ang) * r * 0.9, math.cos(ang) * r * 0.9
        d.polygon([(cx + nx, cy + ny), (tx, ty), (cx - nx, cy - ny)], fill=out)
        nx2, ny2 = nx * 0.75, ny * 0.75
        d.polygon([(cx + nx2, cy + ny2), (tx - math.cos(ang) * 1.5, ty - math.sin(ang) * 1.5), (cx - nx2, cy - ny2)],
                  fill=body)
    ell(d, cx, cy, r + 1, r + 1, fill=out)
    ell(d, cx, cy, r, r, fill=body)
    ell(d, cx + r * 0.25, cy + r * 0.3, r * 0.6, r * 0.5, fill=shade)
    ell(d, cx - r * 0.1, cy - r * 0.1, r * 0.65, r * 0.6, fill=body)
    if r >= 3:
        rect(d, cx - r * 0.45, cy - r * 0.5, cx - r * 0.45 + max(1, r * 0.25), cy - r * 0.5 + max(1, r * 0.2), hi)


def sparkle(d, x, y, s, col):
    x, y = round(x), round(y)
    d.line([(x - s, y), (x + s, y)], fill=col)
    d.line([(x, y - s), (x, y + s)], fill=col)


class Rng:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def __call__(self, a=0.0, b=1.0):
        return float(self.r.uniform(a, b))


def hash01(*args):
    h = 0
    for a in args:
        h = (h * 1000003 + int(a * 1000)) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0x5bd1e995) & 0xFFFFFFFF
    h ^= h >> 15
    return (h & 0xFFFF) / 65535.0


def shake(t, amp, seed=1):
    if amp <= 0:
        return 0, 0
    f = int(t * 30)
    return int(round((hash01(f, seed) - 0.5) * 2 * amp)), int(round((hash01(f, seed + 7) - 0.5) * 2 * amp))
