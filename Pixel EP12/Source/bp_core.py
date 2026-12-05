"""BioPixel 3.1 core: geometry, colour, textures, post-processing.

Internal canvas is 540x960 (pixel size 2 on the 1080x1920 delivery).
Everything is drawn procedurally so the camera can push in to any scale
without losing detail (no bitmap upscaling of art assets).
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 540, 960          # internal pixel-art canvas
OUT_W, OUT_H = 1080, 1920
PX = OUT_W // W          # pixel size on delivery
FPS = 30

FONT_DIR = "/usr/share/fonts/opentype/inter/"


def hexc(h, a=None):
    h = h.lstrip('#')
    c = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return c if a is None else c + (a,)


def mix(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = clamp(t)
    return t ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def seg(t, a, b):
    """0..1 progress of t across [a,b]."""
    if b <= a:
        return 1.0 if t >= b else 0.0
    return clamp((t - a) / (b - a))


# ---------------------------------------------------------------- geometry
def ell_pts(cx, cy, rx, ry, rot=0.0, n=None):
    if n is None:
        n = int(clamp(max(rx, ry) * 1.2, 16, 120))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.cos(a) * rx
    y = np.sin(a) * ry
    c, s = math.cos(rot), math.sin(rot)
    return list(zip(cx + x * c - y * s, cy + x * s + y * c))


class Frame:
    """Local coordinate frame: (u,v) -> screen, with scale and rotation."""

    def __init__(self, x, y, sx, sy, rot=0.0):
        self.x, self.y, self.sx, self.sy, self.rot = x, y, sx, sy, rot
        self.c, self.s = math.cos(rot), math.sin(rot)

    def p(self, u, v):
        a, b = u * self.sx, v * self.sy
        return (self.x + a * self.c - b * self.s, self.y + a * self.s + b * self.c)

    def pts(self, uv):
        return [self.p(u, v) for u, v in uv]


def poly(d, pts, fill, outline=None, width=1):
    if len(pts) < 3:
        return
    d.polygon(pts, fill=fill)
    if outline is not None:
        d.line(list(pts) + [pts[0]], fill=outline, width=width, joint="curve")


def disc(d, x, y, r, fill):
    if r < 0.5:
        d.point((x, y), fill=fill)
        return
    d.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def thick_path(d, pts, widths, fill):
    """Variable-width stroke made of discs + segments."""
    for i in range(len(pts) - 1):
        w = max(1, int(round((widths[i] + widths[i + 1]) )))
        d.line([pts[i], pts[i + 1]], fill=fill, width=w)
    for (x, y), w in zip(pts, widths):
        disc(d, x, y, w, fill)


# ----------------------------------------------------------------- textures
_rng = np.random.default_rng(1212)


def fft_noise(h, w, beta=2.2, seed=0):
    """Tileable fractal noise in [0,1]."""
    r = np.random.default_rng(seed)
    f = r.normal(size=(h, w)) + 1j * r.normal(size=(h, w))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k = np.sqrt(kx * kx + ky * ky)
    k[0, 0] = 1
    f = f / k ** (beta / 2)
    f[0, 0] = 0
    n = np.real(np.fft.ifft2(f))
    n = (n - n.min()) / (n.max() - n.min())
    return n.astype(np.float32)


def tile_sample(tex, ox, oy, h=H, w=W, scale=1.0):
    """Sample tileable texture with offset & integer-ish scale (nearest)."""
    th, tw = tex.shape[:2]
    ys = ((np.arange(h) / scale + oy) % th).astype(np.int32)
    xs = ((np.arange(w) / scale + ox) % tw).astype(np.int32)
    return tex[ys[:, None], xs[None, :]]


def grad_map(v, stops):
    """Map scalar field v in [0,1] through colour stops [(pos, (r,g,b)),...]."""
    pos = np.array([s[0] for s in stops], np.float32)
    cols = np.array([s[1] for s in stops], np.float32)
    out = np.empty(v.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(v, pos, cols[:, c])
    return out


YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def radial(cx, cy, r):
    return np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2) / r


def vignette(img, strength=0.45, cx=W / 2, cy=H / 2):
    d = radial(cx, cy, math.hypot(W / 2, H / 2))
    return img * (1 - strength * np.clip(d, 0, 1)[..., None] ** 2)


# ---------------------------------------------------------- post-processing
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   np.float32) + 0.5) / 16 - 0.5
BAYER = np.tile(BAYER4, (H // 4, W // 4))[..., None]


def pixel_quantize(arr, levels=28):
    """Ordered-dither posterisation: gives the crafted pixel-cluster look while
    staying temporally stable (screen-locked threshold matrix)."""
    q = 255.0 / (levels - 1)
    a = arr + BAYER * q * 0.9
    a = np.round(a / q) * q
    return np.clip(a, 0, 255).astype(np.uint8)


def grade(arr, lift=(0, 0, 0), gain=(1, 1, 1), sat=1.0, contrast=1.0):
    a = arr.astype(np.float32)
    if sat != 1.0:
        l = a.mean(axis=2, keepdims=True)
        a = l + (a - l) * sat
    if contrast != 1.0:
        a = (a - 128) * contrast + 128
    a = a * np.array(gain, np.float32) + np.array(lift, np.float32)
    return a


def upscale(arr8):
    return np.repeat(np.repeat(arr8, PX, axis=0), PX, axis=1)


# ------------------------------------------------------------------ fonts
_fonts = {}


def font(name, size):
    k = (name, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_DIR + name, size)
    return _fonts[k]


def draw_text_shadow(d, xy, text, f, fill=(255, 255, 255), shadow=(0, 0, 0),
                     sh_off=3, outline=0, anchor="la", alpha=255):
    x, y = xy
    if outline:
        d.text((x, y), text, font=f, fill=shadow + (int(alpha * 0.85),), anchor=anchor,
               stroke_width=outline, stroke_fill=shadow + (int(alpha * 0.85),))
    d.text((x + sh_off * 0.6, y + sh_off), text, font=f, fill=shadow + (int(alpha * 0.55),), anchor=anchor)
    d.text((x, y), text, font=f, fill=fill + (alpha,), anchor=anchor)
