"""Cinematic BioPixel engine — core utilities.

Everything is rendered at an internal pixel-art resolution (360x640) and later
upscaled x3 with nearest-neighbour to 1080x1920, so the pixel grid stays
perfectly stable for the entire film.
"""
import numpy as np

W, H = 360, 640          # internal pixel-art canvas
SCALE = 3                # 360x640 -> 1080x1920
FPS = 30
F32 = np.float32

YS, XS = np.mgrid[0:H, 0:W].astype(F32)


# ---------------------------------------------------------------- dithering
def _bayer(n):
    if n == 1:
        return np.zeros((1, 1))
    b = _bayer(n // 2)
    return np.block([[4 * b, 4 * b + 2], [4 * b + 3, 4 * b + 1]])


B8 = (_bayer(8) + 0.5) / 64.0
BAYER = np.tile(B8, (H // 8, W // 8)).astype(F32)      # (H,W) thresholds 0..1


def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], F32)


def ramp(*hexes):
    return np.stack([hexc(h) for h in hexes]).astype(F32)


def dith(v, rmp, bay, strength=1.0):
    """Map scalar 0..1 onto a colour ramp with ordered dithering (pixel-art banding)."""
    n = len(rmp)
    f = np.clip(v, 0, 1) * (n - 1) + (bay - 0.5) * strength
    idx = np.clip(np.rint(f), 0, n - 1).astype(np.int32)
    return rmp[idx]


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def sstep(a, b, x):
    """scalar smoothstep"""
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


# ---------------------------------------------------------------- noise
_rng = np.random.default_rng(1234)
NT = 256
_TEX = [_rng.random((NT, NT)).astype(F32) for _ in range(6)]


def vnoise(x, y, k=0):
    """Tileable value noise (period 256) with smooth interpolation."""
    tex = _TEX[k % 6]
    xf = np.floor(x)
    yf = np.floor(y)
    fx = (x - xf).astype(F32)
    fy = (y - yf).astype(F32)
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    xi = xf.astype(np.int64) & (NT - 1)
    yi = yf.astype(np.int64) & (NT - 1)
    xj = (xi + 1) & (NT - 1)
    yj = (yi + 1) & (NT - 1)
    a = tex[yi, xi]
    b = tex[yi, xj]
    c = tex[yj, xi]
    d = tex[yj, xj]
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def fbm(x, y, octaves=4, k=0, lac=2.03, gain=0.5):
    s = 0.0
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x + 17.3 * o, y + 31.7 * o, k + o)
        norm += amp
        x = x * lac
        y = y * lac
        amp *= gain
    return s / norm


# ---------------------------------------------------------------- hashing / voronoi
def ihash(ix, iy, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h


def hrand(h, k):
    return (((h >> (k * 5)) & 1023).astype(F32)) / 1023.0


def voronoi(X, Y, size, seed, t=0.0, wob=0.1, wobfn=None, jit=0.75):
    """Jittered-grid Voronoi. Returns F1, F2, cell hash, dx, dy (pixel - seed), seed x, seed y."""
    gx = np.floor(X / size)
    gy = np.floor(Y / size)
    F1 = np.full(X.shape, 1e9, F32)
    F2 = np.full(X.shape, 1e9, F32)
    ID = np.zeros(X.shape, np.int64)
    SX = np.zeros(X.shape, F32)
    SY = np.zeros(X.shape, F32)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            cx = gx + di
            cy = gy + dj
            h = ihash(cx, cy, seed)
            jx = 0.5 + (hrand(h, 0) - 0.5) * jit
            jy = 0.5 + (hrand(h, 1) - 0.5) * jit
            ph = hrand(h, 2) * 6.2832
            px = (cx + jx) * size
            py = (cy + jy) * size
            a = wob
            if wobfn is not None:
                a = wob + wobfn(px, py)
            px = px + a * size * np.sin(t * 1.3 + ph)
            py = py + a * size * np.cos(t * 1.07 + ph * 1.7)
            d = (X - px) ** 2 + (Y - py) ** 2
            closer = d < F1
            second = (~closer) & (d < F2)
            F2 = np.where(closer, F1, np.where(second, d, F2))
            F1 = np.where(closer, d, F1)
            ID = np.where(closer, h, ID)
            SX = np.where(closer, px, SX)
            SY = np.where(closer, py, SY)
    F1 = np.sqrt(F1)
    F2 = np.sqrt(F2)
    return F1, F2, ID, X - SX, Y - SY, SX, SY


# ---------------------------------------------------------------- camera
class Cam:
    """World <-> screen mapping. (cx,cy) world point shown at screen anchor (ax,ay)."""

    def __init__(self, cx, cy, z, ax=W / 2, ay=H / 2):
        self.cx, self.cy, self.z, self.ax, self.ay = float(cx), float(cy), float(z), ax, ay

    def world(self, xs=None, ys=None, par=1.0, ref=(W / 2, H / 2)):
        xs = XS if xs is None else xs
        ys = YS if ys is None else ys
        z = self.z ** par
        return (ref[0] + (self.cx - ref[0]) * par + (xs - self.ax) / z,
                ref[1] + (self.cy - ref[1]) * par + (ys - self.ay) / z)

    def screen_par(self, x, y, par=1.0, ref=(W / 2, H / 2)):
        z = self.z ** par
        return ((x - ref[0] - (self.cx - ref[0]) * par) * z + self.ax,
                (y - ref[1] - (self.cy - ref[1]) * par) * z + self.ay)

    def screen(self, x, y):
        return ((x - self.cx) * self.z + self.ax, (y - self.cy) * self.z + self.ay)


def catmull(keys, t):
    """keys: list of (t, v0, v1, ...). Catmull-Rom interpolation, clamped."""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        return np.array(keys[0][1:], float)
    if t >= ts[-1]:
        return np.array(keys[-1][1:], float)
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    p0 = np.array(keys[max(i - 1, 0)][1:], float)
    p1 = np.array(keys[i][1:], float)
    p2 = np.array(keys[i + 1][1:], float)
    p3 = np.array(keys[min(i + 2, len(keys) - 1)][1:], float)
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    u = u * u * (3 - 2 * u) * 0.5 + u * 0.5      # soften key arrivals
    u2, u3 = u * u, u * u * u
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)


# ---------------------------------------------------------------- screen-space drawing
def blob(img, x, y, r, col, alpha=1.0, soft=0.0, mode='over'):
    """Disc in screen space. soft>0 -> gaussian-ish falloff (for bokeh / glow)."""
    rr = r + soft * 2 + 1
    x0, x1 = int(max(0, np.floor(x - rr))), int(min(W, np.ceil(x + rr) + 1))
    y0, y1 = int(max(0, np.floor(y - rr))), int(min(H, np.ceil(y + rr) + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    if soft > 0:
        a = np.clip((r + soft - d) / (2 * soft), 0, 1)
        a = a * a * (3 - 2 * a)
    else:
        a = (d <= r).astype(F32)
    a = a * alpha
    reg = img[y0:y1, x0:x1]
    if mode == 'add':
        reg += a[..., None] * col
    else:
        reg[:] = reg * (1 - a[..., None]) + a[..., None] * col


def glow(img, x, y, r, col, strength=1.0):
    """Additive soft radial glow."""
    rr = r * 2.5
    x0, x1 = int(max(0, x - rr)), int(min(W, x + rr + 1))
    y0, y1 = int(max(0, y - rr)), int(min(H, y + rr + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
    d2 = ((xx - x) ** 2 + (yy - y) ** 2) / (r * r)
    img[y0:y1, x0:x1] += (np.exp(-d2 * 1.5) * strength)[..., None] * col


def region(x, y, rr):
    x0, x1 = int(max(0, np.floor(x - rr))), int(min(W, np.ceil(x + rr) + 1))
    y0, y1 = int(max(0, np.floor(y - rr))), int(min(H, np.ceil(y + rr) + 1))
    if x0 >= x1 or y0 >= y1:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
    return x0, x1, y0, y1, xx, yy


def seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy + 1e-9
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return np.sqrt(dx * dx + dy * dy), t


def polyline(img, pts, width, col, alpha=1.0, mode='over', soft=0.0):
    """Thick polyline in screen space (pts Nx2)."""
    pts = np.asarray(pts, F32)
    if len(pts) < 2:
        return
    pad = width + soft * 2 + 2
    x0, x1 = int(max(0, pts[:, 0].min() - pad)), int(min(W, pts[:, 0].max() + pad + 1))
    y0, y1 = int(max(0, pts[:, 1].min() - pad)), int(min(H, pts[:, 1].max() + pad + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
    d = np.full(xx.shape, 1e9, F32)
    for i in range(len(pts) - 1):
        di, _ = seg_dist(xx, yy, pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1])
        d = np.minimum(d, di)
    if soft > 0:
        a = np.clip((width + soft - d) / (2 * soft), 0, 1)
    else:
        a = (d <= width).astype(F32)
    a = a * alpha
    reg = img[y0:y1, x0:x1]
    if mode == 'add':
        reg += a[..., None] * col
    else:
        reg[:] = reg * (1 - a[..., None]) + a[..., None] * col


def bezier(p0, p1, p2, p3, n=40):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2, p3 = map(lambda p: np.asarray(p, float), (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def path_point(pts, s):
    """Point at arc-length fraction s (0..1) along polyline."""
    pts = np.asarray(pts, float)
    seg = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    d = min(max(s, 0), 1) * L
    i = min(np.searchsorted(cum, d, side='right') - 1, len(seg) - 1)
    u = (d - cum[i]) / max(seg[i], 1e-9)
    return pts[i] + (pts[i + 1] - pts[i]) * u


def path_len(pts):
    pts = np.asarray(pts, float)
    return float(np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1)).sum())


def dissolve_mask(p, seed_off=0.0):
    """Pixel dissolve mask (True = new image) for progress p in 0..1."""
    n = vnoise(XS * 0.09 + seed_off, YS * 0.09, 3) * 0.6 + BAYER * 0.4
    return n < p
