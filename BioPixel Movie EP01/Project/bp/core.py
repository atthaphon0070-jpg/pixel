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

# ---------------------------------------------------------------- dithering
_B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32)
BAYER = (np.tile(_B4, (H // 4 + 1, W // 4 + 1))[:H, :W] + 0.5) / 16.0
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def palette_map(tmap, cols, bayer=None):
    """Map a 0..1 float field to a dithered band of palette colours."""
    cols = np.array(cols, np.float32)
    n = len(cols)
    b = BAYER if bayer is None else bayer
    x = np.clip(tmap, 0, 1) * (n - 1)
    i = np.floor(x).astype(np.int32)
    f = x - i
    i = np.where(f > b[:tmap.shape[0], :tmap.shape[1]], np.minimum(i + 1, n - 1), i)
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
    yi = ((np.arange(h)[:, None] * sy + oy).astype(np.int64)) % 256
    xi = ((np.arange(w)[None, :] * sx + ox).astype(np.int64)) % 256
    return n[yi, xi]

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
class Canvas:
    def __init__(self, arr=None):
        self.a = np.zeros((H, W, 3), np.uint8) if arr is None else arr

    def copy(self):
        return Canvas(self.a.copy())

    # --- basic fills
    def fill(self, c):
        self.a[:] = c

    def rect(self, x0, y0, x1, y1, c, alpha=None):
        x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        x0, x1 = max(0, min(x0, x1)), min(W, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(H, max(y0, y1))
        if x1 > x0 and y1 > y0:
            if alpha is None:
                self.a[y0:y1, x0:x1] = c
            else:
                m = BAYER[y0:y1, x0:x1] < alpha
                self.a[y0:y1, x0:x1][m] = c

    def _bbox(self, cx, cy, rx, ry):
        x0 = max(0, int(math.floor(cx - rx)) - 1); x1 = min(W, int(math.ceil(cx + rx)) + 2)
        y0 = max(0, int(math.floor(cy - ry)) - 1); y1 = min(H, int(math.ceil(cy + ry)) + 2)
        return x0, y0, x1, y1

    def mask_apply(self, x0, y0, m, c, alpha=None):
        if m is None or not m.any():
            return
        reg = self.a[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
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
        x0 = max(0, int(min(xa, xb) - r) - 1); x1 = min(W, int(max(xa, xb) + r) + 2)
        y0 = max(0, int(min(ya, yb) - r) - 1); y1 = min(H, int(max(ya, yb) + r) + 2)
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
        n = int(max(abs(xb - xa), abs(yb - ya))) + 1
        xs = np.round(np.linspace(xa, xb, n)).astype(int); ys = np.round(np.linspace(ya, yb, n)).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        self.a[ys[ok], xs[ok]] = c

    def polyline(self, pts, c, w=1):
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            self.line(xa, ya, xb, yb, c, w)

    def poly(self, pts, c, alpha=None, outline=None):
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0 = max(0, int(min(xs)) - 1); x1 = min(W, int(max(xs)) + 2)
        y0 = max(0, int(min(ys)) - 1); y1 = min(H, int(max(ys)) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        im = Image.new('L', (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(im).polygon([(x - x0, y - y0) for x, y in pts], fill=255,
                                   outline=None)
        m = np.asarray(im) > 0
        self.mask_apply(x0, y0, m, c, alpha)
        if outline is not None:
            self.polyline(list(pts) + [pts[0]], outline)

    def px(self, x, y, c):
        x, y = int(x), int(y)
        if 0 <= x < W and 0 <= y < H:
            self.a[y, x] = c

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
        reg = self.a[y0:y0 + h, x0:x0 + w]
        col = palette_map(lam, cols, BAYER[y0:y0 + h, x0:x0 + w])
        mm = m
        if alpha is not None:
            mm = m & (BAYER[y0:y0 + h, x0:x0 + w] < alpha)
        reg[mm] = col[mm]
        if rim is not None or outline is not None:
            e = m.copy()
            e[1:, :] &= m[:-1, :]; e[:-1, :] &= m[1:, :]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]
            edge = m & ~e
            if alpha is not None:
                edge &= BAYER[y0:y0 + h, x0:x0 + w] < alpha
            if outline is not None:
                reg[edge] = outline
            if rim is not None:
                e2 = e.copy(); e2[1:, :] &= e[:-1, :]; e2[:, 1:] &= e[:, :-1]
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
        reg = self.a[y0:y1, x0:x1].astype(np.float32)
        self.a[y0:y1, x0:x1] = (reg + (np.array(c, np.float32) - reg) * a * 0.85).astype(np.uint8)

    def add_light(self, cx, cy, r, c, strength=0.5):
        """Additive warm light (posterised)."""
        x0, y0, x1, y1 = self._bbox(cx, cy, r, r)
        if x1 <= x0 or y1 <= y0:
            return
        d = np.hypot(XX[y0:y1, x0:x1] + .5 - cx, YY[y0:y1, x0:x1] + .5 - cy) / r
        a = np.clip(1 - d, 0, 1) ** 2 * strength
        a = (np.floor(a * 6 + BAYER[y0:y1, x0:x1]) / 6)[..., None]
        reg = self.a[y0:y1, x0:x1].astype(np.float32)
        self.a[y0:y1, x0:x1] = np.clip(reg + np.array(c, np.float32) * a, 0, 255).astype(np.uint8)

    def tint(self, c, amount):
        if amount <= 0:
            return
        a = np.floor(amount * 8 + BAYER * 0.999)[..., None] / 8
        a = np.clip(a, 0, 1)
        f = self.a.astype(np.float32)
        self.a[:] = (f + (np.array(c, np.float32) - f) * a).astype(np.uint8)

    def fade(self, c, amount):
        """Dithered fade to colour (pixel dissolve look)."""
        if amount <= 0:
            return
        if amount >= 1:
            self.a[:] = c; return
        m = BAYER < amount
        self.a[m] = c

    def mul(self, k):
        self.a[:] = np.clip(self.a.astype(np.float32) * k, 0, 255).astype(np.uint8)

    def grade(self, mult=(1, 1, 1), add=(0, 0, 0)):
        f = self.a.astype(np.float32) * np.array(mult, np.float32) + np.array(add, np.float32)
        self.a[:] = np.clip(f, 0, 255).astype(np.uint8)

    def vignette(self, strength=0.35):
        self.a[:] = (self.a.astype(np.float32) * (1 - strength * VIG)[..., None]).astype(np.uint8)

    def dissolve(self, other, amount):
        """Pixel dissolve from self toward other canvas."""
        m = BAYER < amount
        self.a[m] = other.a[m]

    # --- text
    def text(self, s, x, y, c=(255, 255, 255), scale=1, shadow=(0, 0, 0), spacing=1, align='left',
             outline=None, alpha=None):
        s = s.upper()
        tw = text_width(s, scale, spacing)
        if align == 'center':
            x -= tw / 2
        elif align == 'right':
            x -= tw
        x = int(round(x)); y = int(round(y))
        if outline is not None:
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                self._text_raw(s, x + ox, y + oy, outline, scale, spacing, alpha)
        elif shadow is not None:
            self._text_raw(s, x + max(1, scale // 2), y + max(1, scale // 2), shadow, scale, spacing, alpha)
        self._text_raw(s, x, y, c, scale, spacing, alpha)
        return tw

    def _text_raw(self, s, x, y, c, scale, spacing, alpha):
        for ch in s:
            g = GLYPH.get(ch, GLYPH['?'])
            if scale > 1:
                g = np.kron(g, np.ones((scale, scale), bool))
            h, w = g.shape
            xa, ya = max(0, x), max(0, y)
            xb, yb = min(W, x + w), min(H, y + h)
            if xb > xa and yb > ya:
                sub = g[ya - y:yb - y, xa - x:xb - x]
                self.mask_apply(xa, ya, sub, c, alpha)
            x += w + spacing * scale


VIG = (np.hypot((XX - W / 2) / (W / 2), (YY - H / 2) / (H / 2)) / 1.41) ** 2.2
VIG = np.clip(VIG, 0, 1).astype(np.float32)

# ---------------------------------------------------------------- backgrounds
def vgradient(cols, y0=0, y1=H, noise=0.0, nk=0, ox=0):
    t = np.clip((YY - y0) / max(1, (y1 - y0)), 0, 1)
    if noise:
        t = t + (noise_field(nk, ox, 0) - 0.5) * noise
    return palette_map(t, cols)

def radial(cols, cx, cy, r, noise=0.0, nk=0, ox=0, oy=0):
    t = np.clip(np.hypot(XX - cx, YY - cy) / r, 0, 1)
    if noise:
        t = t + (noise_field(nk, ox, oy) - 0.5) * noise
    return palette_map(t, cols)

# ---------------------------------------------------------------- camera
def shake(T, events, fps=FPS):
    """events: list of (t0, frames, amp). Returns integer (dx,dy)."""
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
        cv.a[:] = np.roll(np.roll(cv.a, dy, 0), dx, 1)
