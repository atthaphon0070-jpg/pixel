"""BioPixel 4.2 pixel-art core: a 640x360 canvas with hard-edged primitives,
ordered (Bayer) dithering, sphere shading and a hand-made bitmap font.
Final output is scaled x3 with nearest-neighbour to 1920x1080."""
import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 640, 360
FPS = 30

# ---------------------------------------------------------------- utils
def hexc(s):
    s = s.lstrip('#')
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))

def C(*cols):
    return [hexc(c) if isinstance(c, str) else c for c in cols]

def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x

def lerp(a, b, t):
    return a + (b - a) * t

def lerpc(c1, c2, t):
    return tuple(int(round(int(c1[i]) + (int(c2[i]) - int(c1[i])) * t)) for i in range(3))

def smooth(t):
    t = clamp(t); return t * t * (3 - 2 * t)

def ease_out(t):
    t = clamp(t); return 1 - (1 - t) ** 3

def ease_in(t):
    t = clamp(t); return t ** 3

def ease_io(t):
    t = clamp(t); return 4 * t ** 3 if t < .5 else 1 - (-2 * t + 2) ** 3 / 2

def back_out(t, k=1.70158):
    t = clamp(t) - 1; return 1 + (k + 1) * t ** 3 + k * t ** 2

def seg(t, a, b):
    """0..1 progress of t across [a,b]"""
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)

def pulse(t, f=1.0):
    return 0.5 + 0.5 * math.sin(t * f * 2 * math.pi)

def rng(seed):
    return np.random.default_rng(seed)

# ---------------------------------------------------------------- resolution
# All drawing code works in a LOGICAL 640x360 space. Pixels are rasterised at S x that
# (BP_SCALE, default 3 -> native 1920x1080), so the art keeps its layout but gains detail.
import os as _os
S = float(_os.environ.get('BP_SCALE', '3'))
PW, PH = int(round(W * S)), int(round(H * S))
# size (physical px) of one ordered-dither cell and of outlines
DC = max(1, int(round(float(_os.environ.get('BP_DITHER', str(max(1.0, S * 0.67)))))))
OL = max(1, int(round(S * 0.7)))


def _sc(v):
    if v is None:
        return None
    return int(math.floor(v * S + 1e-6))


class LA(np.ndarray):
    """Physical-resolution image array indexed with LOGICAL coordinates on axes 0/1
    (so legacy code like cv.a[y0:y1, x0:x1] = ... keeps working at any resolution)."""

    @staticmethod
    def _idx(idx, setting):
        t = idx if isinstance(idx, tuple) else (idx,)
        for k in t:
            if isinstance(k, np.ndarray) or isinstance(k, list) or k is Ellipsis:
                return idx  # masks / fancy indexing are physical already
        out = []
        for ax, k in enumerate(t):
            if ax < 2 and isinstance(k, slice):
                out.append(slice(_sc(k.start), _sc(k.stop), k.step))
            elif ax < 2 and isinstance(k, (int, np.integer)):
                if setting:
                    a = _sc(int(k)); b = max(a + 1, _sc(int(k) + 1))
                    out.append(slice(a, b) if k >= 0 else slice(a, b if b < 0 else None))
                else:
                    out.append(_sc(int(k)))
            else:
                out.append(k)
        return tuple(out)

    def __getitem__(self, idx):
        r = super().__getitem__(LA._idx(idx, False))
        if isinstance(r, np.ndarray) and r.ndim != 3:
            r = r.view(np.ndarray)
        return r

    def __setitem__(self, idx, val):
        if isinstance(val, LA):
            val = val.view(np.ndarray)
        self.view(np.ndarray)[LA._idx(idx, True)] = val


def _la(a):
    return a.view(LA)


# ---------------------------------------------------------------- dithering
_B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32)
_B4 = np.kron(_B4, np.ones((DC, DC), np.float32))
BAYER = (np.tile(_B4, (PH // _B4.shape[0] + 1, PW // _B4.shape[1] + 1))[:PH, :PW] + 0.5) / 16.0
# physical pixel-centre grids expressed in logical units (XX + .5 = centre)
YY, XX = np.mgrid[0:PH, 0:PW].astype(np.float32)
XX = (XX + 0.5) / S - 0.5
YY = (YY + 0.5) / S - 0.5

def palette_map(tmap, cols, bayer=None):
    """Map a 0..1 float field to a dithered band of palette colours."""
    cols = np.array(cols, np.float32)
    n = len(cols)
    b = BAYER if bayer is None else bayer
    x = np.clip(np.asarray(tmap), 0, 1) * (n - 1)
    i = np.floor(x).astype(np.int32)
    f = x - i
    i = np.where(f > b[:x.shape[0], :x.shape[1]], np.minimum(i + 1, n - 1), i)
    return cols[i].astype(np.uint8)

# ---------------------------------------------------------------- value noise
def _make_noise(size, seed, octaves=4):
    r = rng(seed)
    out = np.zeros((size, size), np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        g = 4 * 2 ** o
        grid = r.random((g + 1, g + 1)).astype(np.float32)
        grid[-1, :] = grid[0, :]; grid[:, -1] = grid[:, 0]
        xs = np.linspace(0, g, size, endpoint=False)
        i = xs.astype(int); f = xs - i; f = f * f * (3 - 2 * f)
        a = grid[i][:, i]; b = grid[i][:, i + 1]; c = grid[i + 1][:, i]; d = grid[i + 1][:, i + 1]
        fx = f[None, :]; fy = f[:, None]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        tot += amp; amp *= 0.5
    return out / tot

NOISE = [_make_noise(256, s) for s in (1, 2, 3)]

def noise_field(k, ox, oy, sx=1.0, sy=1.0, h=H, w=W):
    n = NOISE[k % 3]
    ys = np.arange(int(round(h * S)))[:, None] / S * sy + oy
    xs = np.arange(int(round(w * S)))[None, :] / S * sx + ox
    y0 = np.floor(ys).astype(np.int64); x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0).astype(np.float32); fx = (xs - x0).astype(np.float32)
    y0 %= 256; x0 %= 256; y1 = (y0 + 1) % 256; x1 = (x0 + 1) % 256
    return ((n[y0, x0] * (1 - fx) + n[y0, x1] * fx) * (1 - fy) + (n[y1, x0] * (1 - fx) + n[y1, x1] * fx) * fy)

# ---------------------------------------------------------------- bitmap font 5x7
_FONT = {
 'A': "01110 10001 10001 11111 10001 10001 10001", 'B': "11110 10001 10001 11110 10001 10001 11110",
 'C': "01110 10001 10000 10000 10000 10001 01110", 'D': "11110 10001 10001 10001 10001 10001 11110",
 'E': "11111 10000 10000 11110 10000 10000 11111", 'F': "11111 10000 10000 11110 10000 10000 10000",
 'G': "01110 10001 10000 10111 10001 10001 01111", 'H': "10001 10001 10001 11111 10001 10001 10001",
 'I': "01110 00100 00100 00100 00100 00100 01110", 'J': "00111 00010 00010 00010 00010 10010 01100",
 'K': "10001 10010 10100 11000 10100 10010 10001", 'L': "10000 10000 10000 10000 10000 10000 11111",
 'M': "10001 11011 10101 10101 10001 10001 10001", 'N': "10001 11001 10101 10011 10001 10001 10001",
 'O': "01110 10001 10001 10001 10001 10001 01110", 'P': "11110 10001 10001 11110 10000 10000 10000",
 'Q': "01110 10001 10001 10001 10101 10010 01101", 'R': "11110 10001 10001 11110 10100 10010 10001",
 'S': "01111 10000 10000 01110 00001 00001 11110", 'T': "11111 00100 00100 00100 00100 00100 00100",
 'U': "10001 10001 10001 10001 10001 10001 01110", 'V': "10001 10001 10001 10001 10001 01010 00100",
 'W': "10001 10001 10001 10101 10101 10101 01010", 'X': "10001 10001 01010 00100 01010 10001 10001",
 'Y': "10001 10001 01010 00100 00100 00100 00100", 'Z': "11111 00001 00010 00100 01000 10000 11111",
 '0': "01110 10011 10101 10101 10101 11001 01110", '1': "00100 01100 00100 00100 00100 00100 01110",
 '2': "01110 10001 00001 00010 00100 01000 11111", '3': "11110 00001 00001 01110 00001 00001 11110",
 '4': "00010 00110 01010 10010 11111 00010 00010", '5': "11111 10000 11110 00001 00001 10001 01110",
 '6': "00110 01000 10000 11110 10001 10001 01110", '7': "11111 00001 00010 00100 01000 01000 01000",
 '8': "01110 10001 10001 01110 10001 10001 01110", '9': "01110 10001 10001 01111 00001 00010 01100",
 ' ': "00000 00000 00000 00000 00000 00000 00000", '.': "00000 00000 00000 00000 00000 01100 01100",
 ',': "00000 00000 00000 00000 01100 00100 01000", '!': "00100 00100 00100 00100 00100 00000 00100",
 '?': "01110 10001 00001 00010 00100 00000 00100", '-': "00000 00000 00000 01110 00000 00000 00000",
 ':': "00000 01100 01100 00000 01100 01100 00000", "'": "00100 00100 01000 00000 00000 00000 00000",
 '(': "00010 00100 01000 01000 01000 00100 00010", ')': "01000 00100 00010 00010 00010 00100 01000",
 '/': "00001 00010 00010 00100 01000 01000 10000", '+': "00000 00100 00100 11111 00100 00100 00000",
 '=': "00000 00000 11111 00000 11111 00000 00000", '~': "00000 00000 01000 10101 00010 00000 00000",
 '>': "01000 00100 00010 00001 00010 00100 01000", '<': "00010 00100 01000 10000 01000 00100 00010",
 '%': "11001 11010 00010 00100 01000 01011 10011", '#': "01010 11111 01010 01010 01010 11111 01010",
 '*': "00000 10101 01110 11111 01110 10101 00000", '"': "01010 01010 00000 00000 00000 00000 00000",
 '_': "00000 00000 00000 00000 00000 00000 11111", '^': "00100 01010 10001 00000 00000 00000 00000",
}
_LOWER_W = {'I': 3, '1': 3, ' ': 3, '.': 2, ',': 2, '!': 1, ':': 2, "'": 1}
GLYPH = {}
for k, v in _FONT.items():
    rows = [[c == '1' for c in r] for r in v.split()]
    a = np.array(rows, bool)
    cols = np.where(a.any(0))[0]
    if k == ' ':
        a = a[:, :3]
    elif len(cols):
        a = a[:, max(0, cols[0]):cols[-1] + 1]
    GLYPH[k] = a

def text_width(s, scale=1, spacing=1):
    s = s.upper()
    return sum((GLYPH.get(ch, GLYPH['?']).shape[1] + spacing) * scale for ch in s) - spacing * scale

# ---------------------------------------------------------------- canvas
def _pb(x0, y0, x1, y1):
    """logical float box -> clamped physical int box"""
    X0 = max(0, int(math.floor(x0 * S))); X1 = min(PW, int(math.ceil(x1 * S)))
    Y0 = max(0, int(math.floor(y0 * S))); Y1 = min(PH, int(math.ceil(y1 * S)))
    return X0, Y0, X1, Y1


def _erode(m, k):
    e = m.copy()
    for _ in range(k):
        f = e.copy()
        f[1:, :] &= e[:-1, :]; f[:-1, :] &= e[1:, :]; f[:, 1:] &= e[:, :-1]; f[:, :-1] &= e[:, 1:]
        e = f
    return e


_GLYPH_CACHE = {}


def _glyph(ch, bs):
    key = (ch, bs)
    g = _GLYPH_CACHE.get(key)
    if g is None:
        g0 = GLYPH.get(ch, GLYPH['?'])
        h, w = g0.shape
        H2, W2 = max(1, int(round(h * bs))), max(1, int(round(w * bs)))
        yi = np.minimum((np.arange(H2) / bs).astype(int), h - 1)
        xi = np.minimum((np.arange(W2) / bs).astype(int), w - 1)
        g = g0[yi][:, xi]
        _GLYPH_CACHE[key] = g
    return g


class Canvas:
    def __init__(self, arr=None):
        if arr is None:
            self.p = np.zeros((PH, PW, 3), np.uint8)
        else:
            self.p = np.ascontiguousarray(np.asarray(arr).view(np.ndarray))
            if self.p.shape[:2] != (PH, PW):
                raise ValueError('canvas array must be physical size')

    @property
    def a(self):
        return self.p.view(LA)

    def copy(self):
        return Canvas(self.p.copy())

    # --- basic fills
    def fill(self, c):
        self.p[:] = c

    def rect(self, x0, y0, x1, y1, c, alpha=None):
        X0 = int(round(min(x0, x1) * S)); X1 = int(round(max(x0, x1) * S))
        Y0 = int(round(min(y0, y1) * S)); Y1 = int(round(max(y0, y1) * S))
        X0, Y0 = max(0, X0), max(0, Y0); X1, Y1 = min(PW, X1), min(PH, Y1)
        if X1 > X0 and Y1 > Y0:
            if alpha is None:
                self.p[Y0:Y1, X0:X1] = c
            else:
                m = BAYER[Y0:Y1, X0:X1] < alpha
                self.p[Y0:Y1, X0:X1][m] = c

    def _bbox(self, cx, cy, rx, ry):
        return _pb(cx - rx - 1, cy - ry - 1, cx + rx + 2, cy + ry + 2)

    def mask_apply(self, x0, y0, m, c, alpha=None):
        """x0,y0 are PHYSICAL offsets (as returned by ellipse_mask)."""
        if m is None or not m.any():
            return
        reg = self.p[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        if alpha is None:
            reg[m] = c
        else:
            mm = m & (BAYER[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] < alpha)
            reg[mm] = c

    def ellipse_mask(self, cx, cy, rx, ry, ang=0.0):
        r = max(rx, ry)
        x0, y0, x1, y1 = self._bbox(cx, cy, r, r)
        if x1 <= x0 or y1 <= y0 or rx <= 0 or ry <= 0:
            return x0, y0, None, None, None
        dx = XX[y0:y1, x0:x1] + 0.5 - cx; dy = YY[y0:y1, x0:x1] + 0.5 - cy
        if ang:
            ca, sa = math.cos(ang), math.sin(ang)
            dx, dy = dx * ca + dy * sa, -dx * sa + dy * ca
        u = dx / rx; v = dy / ry
        return x0, y0, (u * u + v * v) <= 1.0, u, v

    def ellipse(self, cx, cy, rx, ry, c, ang=0.0, alpha=None):
        x0, y0, m, _, _ = self.ellipse_mask(cx, cy, rx, ry, ang)
        self.mask_apply(x0, y0, m, c, alpha)

    def disc(self, cx, cy, r, c, alpha=None):
        self.ellipse(cx, cy, r, r, c, 0, alpha)

    def ring(self, cx, cy, r, w, c, alpha=None):
        x0, y0, x1, y1 = self._bbox(cx, cy, r + w, r + w)
        if x1 <= x0 or y1 <= y0:
            return
        d = np.hypot(XX[y0:y1, x0:x1] + .5 - cx, YY[y0:y1, x0:x1] + .5 - cy)
        self.mask_apply(x0, y0, (d <= r + w / 2) & (d >= r - w / 2), c, alpha)

    def capsule(self, xa, ya, xb, yb, r, c, alpha=None):
        x0, y0, x1, y1 = _pb(min(xa, xb) - r - 1, min(ya, yb) - r - 1, max(xa, xb) + r + 2, max(ya, yb) + r + 2)
        if x1 <= x0 or y1 <= y0:
            return
        px = XX[y0:y1, x0:x1] + .5 - xa; py = YY[y0:y1, x0:x1] + .5 - ya
        bx, by = xb - xa, yb - ya; L = bx * bx + by * by
        h = np.clip((px * bx + py * by) / L, 0, 1) if L > 0 else 0
        d = np.hypot(px - bx * h, py - by * h)
        self.mask_apply(x0, y0, d <= r, c, alpha)

    def line(self, xa, ya, xb, yb, c, w=1):
        if w > 1.2:
            self.capsule(xa, ya, xb, yb, w / 2, c); return
        t = max(1, int(round(w * S * 0.7)))
        n = int(max(abs(xb - xa), abs(yb - ya)) * S) + 1
        xs = np.floor(np.linspace(xa + .5, xb + .5, n) * S - t / 2 + .5).astype(int)
        ys = np.floor(np.linspace(ya + .5, yb + .5, n) * S - t / 2 + .5).astype(int)
        for oy in range(t):
            for ox in range(t):
                X = xs + ox; Y = ys + oy
                ok = (X >= 0) & (X < PW) & (Y >= 0) & (Y < PH)
                self.p[Y[ok], X[ok]] = c

    def polyline(self, pts, c, w=1):
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            self.line(xa, ya, xb, yb, c, w)

    def poly(self, pts, c, alpha=None, outline=None):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, y0, x1, y1 = _pb(min(xs) - 1, min(ys) - 1, max(xs) + 2, max(ys) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        im = Image.new('L', (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(im).polygon([(x * S - x0, y * S - y0) for x, y in pts], fill=255, outline=None)
        m = np.asarray(im) > 0
        self.mask_apply(x0, y0, m, c, alpha)
        if outline is not None:
            self.polyline(list(pts) + [pts[0]], outline)

    def px(self, x, y, c):
        """one LOGICAL pixel (an S x S block)"""
        X0, Y0 = int(math.floor(int(x) * S)), int(math.floor(int(y) * S))
        X1, Y1 = max(X0 + 1, int(math.floor((int(x) + 1) * S))), max(Y0 + 1, int(math.floor((int(y) + 1) * S)))
        if 0 <= X0 < PW and 0 <= Y0 < PH:
            self.p[Y0:min(Y1, PH), X0:min(X1, PW)] = c

    # --- shaded volumes
    def shaded_ellipse(self, cx, cy, rx, ry, cols, ang=0.0, light=(-0.55, -0.65), outline=None,
                       rim=None, alpha=None, gamma=1.0):
        """Sphere-shaded ellipse. cols: list dark->light palette."""
        x0, y0, m, u, v = self.ellipse_mask(cx, cy, rx, ry, ang)
        if m is None or not m.any():
            return None
        if ang:
            ca, sa = math.cos(-ang), math.sin(-ang)
            u, v = u * ca + v * sa, -u * sa + v * ca
        z = np.sqrt(np.clip(1 - u * u - v * v, 0, 1))
        lx, ly = light; lz = math.sqrt(max(0.05, 1 - lx * lx - ly * ly))
        lam = np.clip(u * lx + v * ly + z * lz, 0, 1) ** gamma
        self._shade_apply(x0, y0, m, lam, cols, outline, rim, alpha)
        return x0, y0, m

    def shaded_blob(self, cx, cy, rfun, R, cols, light=(-0.55, -0.65), outline=None, rim=None, alpha=None):
        """Polar blob: rfun(theta array)->radius multiplier (around 1)."""
        x0, y0, x1, y1 = self._bbox(cx, cy, R * 1.5, R * 1.5)
        if x1 <= x0 or y1 <= y0:
            return None
        dx = XX[y0:y1, x0:x1] + .5 - cx; dy = YY[y0:y1, x0:x1] + .5 - cy
        th = np.arctan2(dy, dx); rr = R * rfun(th)
        d = np.hypot(dx, dy); m = d <= rr
        if not m.any():
            return None
        u = dx / rr; v = dy / rr
        z = np.sqrt(np.clip(1 - u * u - v * v, 0, 1))
        lx, ly = light; lz = math.sqrt(max(0.05, 1 - lx * lx - ly * ly))
        lam = np.clip(u * lx + v * ly + z * lz, 0, 1)
        self._shade_apply(x0, y0, m, lam, cols, outline, rim, alpha)
        return x0, y0, m

    def _shade_apply(self, x0, y0, m, lam, cols, outline, rim, alpha):
        h, w = m.shape
        reg = self.p[y0:y0 + h, x0:x0 + w]
        col = palette_map(lam, cols, BAYER[y0:y0 + h, x0:x0 + w])
        mm = m
        if alpha is not None:
            mm = m & (BAYER[y0:y0 + h, x0:x0 + w] < alpha)
        reg[mm] = col[mm]
        if rim is not None or outline is not None:
            e = _erode(m, OL)
            edge = m & ~e
            if alpha is not None:
                edge &= BAYER[y0:y0 + h, x0:x0 + w] < alpha
            if outline is not None:
                reg[edge] = outline
            if rim is not None:
                e2 = _erode(e, OL)
                rimm = e & ~e2 & (lam < 0.35)
                reg[rimm] = rim

    # --- light & colour effects
    def glow(self, cx, cy, r, c, strength=1.0, steps=4):
        x0, y0, x1, y1 = self._bbox(cx, cy, r, r)
        if x1 <= x0 or y1 <= y0:
            return
        d = np.hypot(XX[y0:y1, x0:x1] + .5 - cx, YY[y0:y1, x0:x1] + .5 - cy) / r
        a = np.clip(1 - d, 0, 1) ** 1.6 * strength
        a = np.floor(a * steps + BAYER[y0:y1, x0:x1]) / steps
        a = np.clip(a, 0, 1)[..., None]
        reg = self.p[y0:y1, x0:x1].astype(np.float32)
        self.p[y0:y1, x0:x1] = (reg + (np.array(c, np.float32) - reg) * a * 0.85).astype(np.uint8)

    def add_light(self, cx, cy, r, c, strength=0.5):
        """Additive warm light (posterised)."""
        x0, y0, x1, y1 = self._bbox(cx, cy, r, r)
        if x1 <= x0 or y1 <= y0:
            return
        d = np.hypot(XX[y0:y1, x0:x1] + .5 - cx, YY[y0:y1, x0:x1] + .5 - cy) / r
        a = np.clip(1 - d, 0, 1) ** 2 * strength
        a = (np.floor(a * 6 + BAYER[y0:y1, x0:x1]) / 6)[..., None]
        reg = self.p[y0:y1, x0:x1].astype(np.float32)
        self.p[y0:y1, x0:x1] = np.clip(reg + np.array(c, np.float32) * a, 0, 255).astype(np.uint8)

    def tint(self, c, amount):
        if amount <= 0:
            return
        a = np.floor(amount * 8 + BAYER * 0.999)[..., None] / 8
        a = np.clip(a, 0, 1)
        f = self.p.astype(np.float32)
        self.p[:] = (f + (np.array(c, np.float32) - f) * a).astype(np.uint8)

    def fade(self, c, amount):
        """Dithered fade to colour (pixel dissolve look)."""
        if amount <= 0:
            return
        if amount >= 1:
            self.p[:] = c; return
        m = BAYER < amount
        self.p[m] = c

    def mul(self, k):
        self.p[:] = np.clip(self.p.astype(np.float32) * k, 0, 255).astype(np.uint8)

    def grade(self, mult=(1, 1, 1), add=(0, 0, 0)):
        f = self.p.astype(np.float32) * np.array(mult, np.float32) + np.array(add, np.float32)
        self.p[:] = np.clip(f, 0, 255).astype(np.uint8)

    def vignette(self, strength=0.35):
        self.p[:] = (self.p.astype(np.float32) * (1 - strength * VIG)[..., None]).astype(np.uint8)

    def dissolve(self, other, amount):
        """Pixel dissolve from self toward other canvas."""
        m = BAYER < amount
        self.p[m] = other.p[m]

    # --- text
    def text(self, s, x, y, c=(255, 255, 255), scale=1, shadow=(0, 0, 0), spacing=1, align='left',
             outline=None, alpha=None):
        s = s.upper()
        tw = text_width(s, scale, spacing)
        if align == 'center':
            x -= tw / 2
        elif align == 'right':
            x -= tw
        X = int(round(x * S)); Y = int(round(y * S))
        o = max(1, int(round(S * 0.7)))
        if outline is not None:
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                self._text_raw(s, X + ox * o, Y + oy * o, outline, scale, spacing, alpha)
        elif shadow is not None:
            d = max(1, int(round(max(1, scale // 2) * S * 0.8)))
            self._text_raw(s, X + d, Y + d, shadow, scale, spacing, alpha)
        self._text_raw(s, X, Y, c, scale, spacing, alpha)
        return tw

    def _text_raw(self, s, X, Y, c, scale, spacing, alpha):
        bs = scale * S
        x = float(X)
        for ch in s:
            g = _glyph(ch, bs)
            w0 = GLYPH.get(ch, GLYPH['?']).shape[1]
            h, w = g.shape
            xi = int(round(x))
            xa, ya = max(0, xi), max(0, Y)
            xb, yb = min(PW, xi + w), min(PH, Y + h)
            if xb > xa and yb > ya:
                sub = g[ya - Y:yb - Y, xa - xi:xb - xi]
                self.mask_apply(xa, ya, sub, c, alpha)
            x += (w0 + spacing) * bs


VIG = (np.hypot((XX - W / 2) / (W / 2), (YY - H / 2) / (H / 2)) / 1.41) ** 2.2
VIG = np.clip(VIG, 0, 1).astype(np.float32)

# ---------------------------------------------------------------- backgrounds
def vgradient(cols, y0=0, y1=H, noise=0.0, nk=0, ox=0):
    t = np.clip((YY - y0) / max(1, (y1 - y0)), 0, 1)
    if noise:
        t = t + (noise_field(nk, ox, 0) - 0.5) * noise
    return _la(palette_map(t, cols))

def radial(cols, cx, cy, r, noise=0.0, nk=0, ox=0, oy=0):
    t = np.clip(np.hypot(XX - cx, YY - cy) / r, 0, 1)
    if noise:
        t = t + (noise_field(nk, ox, oy) - 0.5) * noise
    return _la(palette_map(t, cols))

# ---------------------------------------------------------------- camera
def shake(T, events, fps=FPS):
    """events: list of (t0, frames, amp). Returns (dx,dy) in logical px."""
    dx = dy = 0.0
    for t0, frames, amp in events:
        d = frames / fps
        if t0 <= T < t0 + d:
            k = (T - t0) / d
            a = amp * (1 - k)
            n = int((T - t0) * fps)
            dx += a * (1 if n % 2 == 0 else -1) * (0.6 + 0.4 * math.sin(n * 2.3))
            dy += a * (1 if (n // 2) % 2 == 0 else -1) * 0.6
    return int(round(dx)), int(round(dy))

def apply_shake(cv, dx, dy):
    if dx or dy:
        cv.p[:] = np.roll(np.roll(cv.p, int(round(dy * S)), 0), int(round(dx * S)), 1)

def roll_x(cv, dx):
    """horizontal pan by dx logical px"""
    cv.p[:] = np.roll(cv.p, int(round(dx * S)), 1)
