"""Cinematic BioPixel engine: low-res procedural pixel rendering primitives.

All scenes are rendered at W x H (360 x 640) and upscaled x3 (nearest) to 1080 x 1920,
so pixel scale stays perfectly constant for the whole film.
"""
import numpy as np

W, H, SCALE = 360, 640, 3
FPS = 30

PY, PX = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5

_B4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16.0
BAYER = np.tile(_B4, (H // 4, W // 4))


def hexc(s):
    s = s.lstrip('#')
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def ramp(hexes):
    return np.stack([hexc(h) for h in hexes])


# ---------------------------------------------------------------- palettes
P = dict(
    SKIN=ramp(["1e0f12", "3a1a1d", "5c2a2b", "7d3d38", "9c5447", "b86d58", "cd8a70", "dea488", "eabda2", "f4d4bd", "fbe7d6"]),
    SKIN_RED=ramp(["240a10", "421419", "66202a", "8a3036", "a8443f", "c25a4e", "d67462", "e4927c", "eeae98", "f6c8b4", "fcdccc"]),
    NAILBED=ramp(["4a2228", "6e3438", "934a4c", "b56662", "cc8279", "dea095", "ecbdb0", "f6d8cc", "fdf0e8"]),
    NAILFREE=ramp(["5e4e44", "8c7a6a", "b8a690", "d8cab4", "ece2d0", "f8f2e6", "fffcf6"]),
    RAW=ramp(["3a0a14", "5e1220", "861c2c", "ad2c38", "cf4a4c", "e8706a", "f8a294"]),
    DRY=ramp(["4a2a24", "7a5040", "a87c64", "cfa688", "e8c8aa", "f7e3cc", "fff4e6"]),
    STEEL=ramp(["101418", "222930", "38424c", "56626c", "7a8790", "a3aeb6", "cdd6dc", "f2f7fa"]),
    GOLD=ramp(["5a3a0e", "8a5c18", "b8822a", "dcaa44", "f2cc6a", "ffe49c", "fff6d6"]),
    COTTON=ramp(["7a7068", "a89e94", "cdc4ba", "e6dfd6", "f6f1ea", "fffdf8"]),
    GLASS=ramp(["1c1410", "3a2a1c", "5e4228", "86603a", "b08650", "d8b47a", "f4e0b0"]),
    # micro world
    DERMIS=ramp(["030c10", "06161b", "0a2026", "0e2a32", "13363e", "19434b", "215259", "2c6267", "3a7476"]),
    INFL=ramp(["12050a", "220810", "360d18", "4c1322", "621a2c", "7a2434", "92303c", "a83e44", "bc5050"]),
    EPI=ramp(["3c1424", "5c1e30", "7f2c3c", "a03e48", "bf5556", "d87264", "ea927a", "f6b49a", "fdd5bf"]),
    EPI_INFL=ramp(["3e0c18", "601424", "842032", "a62c3a", "c43e42", "dc584c", "ec7862", "f89c84", "ffc2aa"]),
    CORNEUM=ramp(["4e2a28", "7a4a44", "a46e62", "c89482", "e2b6a0", "f2d4c0", "fcece0"]),
    NAILM=ramp(["2a2018", "4a3a2c", "6e5a44", "927a5e", "b09a7a", "c8b494", "dccaac", "ece0c8", "f8f2e2"]),
    NEWSKIN=ramp(["5a2a3a", "864458", "b06676", "d08c96", "e8b2b4", "f8d8d2", "fff0ea"]),
    BACT=ramp(["16200e", "2e3c18", "4c5e24", "6e8232", "94a446", "b8c464", "dce490"]),
    IMMUNE=ramp(["262040", "443c66", "6e6696", "9890be", "c2bcdc", "e6e2f2", "fbfaff"]),
    NUC=ramp(["1a0c2a", "34184e", "502676", "6c3898", "8a52b4"]),
    NERVE=ramp(["241206", "3e220c", "603414", "86481c", "aa6026", "cc7c32", "e8a04a", "fcc874"]),
    BLOOD=ramp(["220208", "460610", "720c1a", "a01626", "c82838", "ea4a50", "ff8a80"]),
    FAT=ramp(["0e0b07", "1a150c", "282012", "382e1a", "483c24", "5a4c30", "6c5c3c"]),
    BOKEH=ramp(["2a1d18", "3c2a20", "553a26", "70502e", "8e6838"]),
)


def shade(r, v, bay=None):
    """Map scalar 0..1 to a ramp with ordered (Bayer) dithering between steps."""
    n = len(r)
    if bay is None:
        bay = BAYER
    idx = np.clip(np.floor(v * (n - 1) + bay), 0, n - 1).astype(np.int32)
    return r[idx]


def ramp_mix(ra, rb, v, f, bay):
    """Dithered blend between two ramps: f=0 -> ra, f=1 -> rb."""
    ca = shade(ra, v, bay)
    cb = shade(rb, v, bay)
    use_b = (f > ((bay * 7.31) % 1.0))[..., None]
    return np.where(use_b, cb, ca)


# ---------------------------------------------------------------- noise
def hash2(ix, iy, seed=0.0):
    h = np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453
    return (h - np.floor(h)).astype(np.float32)


def vnoise(x, y, seed=0.0):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    ix = np.floor(x)
    iy = np.floor(y)
    fx = x - ix
    fy = y - iy
    u = fx * fx * (3 - 2 * fx)
    v = fy * fy * (3 - 2 * fy)
    a = hash2(ix, iy, seed)
    b = hash2(ix + 1, iy, seed)
    c = hash2(ix, iy + 1, seed)
    d = hash2(ix + 1, iy + 1, seed)
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v).astype(np.float32)


def fbm(x, y, octaves=4, seed=0.0):
    s = 0.0
    amp = 0.5
    norm = 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x, y, seed + o * 13.1)
        norm += amp
        x = x * 2.03 + 17.1
        y = y * 2.03 + 5.3
        amp *= 0.5
    return s / norm


def cellular(X, Y, G, seed=0.0, t=0.0, wob=0.0):
    """Jittered-grid Voronoi. Returns d1, d2 (world units), cell id hash, nearest center (cx, cy)."""
    gx = X / G
    gy = Y / G
    ix = np.floor(gx)
    iy = np.floor(gy)
    d1 = np.full(X.shape, 1e9, np.float32)
    d2 = np.full(X.shape, 1e9, np.float32)
    cid = np.zeros(X.shape, np.float32)
    ccx = np.zeros(X.shape, np.float32)
    ccy = np.zeros(X.shape, np.float32)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            cx = ix + di
            cy = iy + dj
            h1 = hash2(cx, cy, seed)
            h2 = hash2(cx, cy, seed + 17.3)
            px = cx + 0.18 + 0.64 * h1 + wob * np.sin(t * 1.3 + h2 * 6.283)
            py = cy + 0.18 + 0.64 * h2 + wob * np.cos(t * 1.1 + h1 * 6.283)
            dd = np.hypot(gx - px, gy - py).astype(np.float32)
            closer = dd < d1
            d2 = np.where(closer, d1, np.minimum(d2, dd))
            cid = np.where(closer, h1 * 0.61 + h2 * 0.39, cid)
            ccx = np.where(closer, px * G, ccx)
            ccy = np.where(closer, py * G, ccy)
            d1 = np.where(closer, dd, d1)
    return d1 * G, d2 * G, cid, ccx, ccy


# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, cx, cy, zoom, rot=0.0):
        self.cx, self.cy, self.zoom, self.rot = cx, cy, zoom, rot

    def world(self):
        dx = (PX - W / 2) / self.zoom
        dy = (PY - H / 2) / self.zoom
        if self.rot:
            c, s = np.cos(self.rot), np.sin(self.rot)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        return self.cx + dx, self.cy + dy

    def to_screen(self, x, y):
        dx = np.asarray(x, np.float32) - self.cx
        dy = np.asarray(y, np.float32) - self.cy
        if self.rot:
            c, s = np.cos(-self.rot), np.sin(-self.rot)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        return W / 2 + dx * self.zoom, H / 2 + dy * self.zoom


def lerp_cam(a, b, f):
    return Cam(a.cx + (b.cx - a.cx) * f, a.cy + (b.cy - a.cy) * f,
               np.exp(np.log(a.zoom) + (np.log(b.zoom) - np.log(a.zoom)) * f), a.rot + (b.rot - a.rot) * f)


# ---------------------------------------------------------------- easing / timing
def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smooth(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = clamp01(x)
    return x * x * x * (x * (x * 6 - 15) + 10)


def prog(t, a, b):
    return clamp01((t - a) / (b - a))


def ease_out(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp01(x)
    return x ** 3


def window(t, a, b, fade=0.25):
    """1 inside [a,b] with smooth fades."""
    return float(smooth((t - a) / fade) * smooth((b - t) / fade))


def cam_track(t, keys):
    """keys: list of (time, Cam). Smoothstep interpolation between keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, ca), (tb, cb) in zip(keys, keys[1:]):
        if t <= tb:
            return lerp_cam(ca, cb, float(smoother((t - ta) / (tb - ta))))
    return keys[-1][1]


# ---------------------------------------------------------------- drawing helpers
def splat(buf, sx, sy, col, alpha=None, add=False, size=1):
    sx = np.asarray(sx)
    sy = np.asarray(sy)
    ix = np.floor(sx).astype(np.int32)
    iy = np.floor(sy).astype(np.int32)
    col = np.asarray(col, np.float32)
    for oy in range(size):
        for ox in range(size):
            jx = ix + ox
            jy = iy + oy
            ok = (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H)
            if not ok.any():
                continue
            c = col[ok] if col.ndim == 2 else col
            if add:
                a = 1.0 if alpha is None else (np.asarray(alpha)[ok][:, None] if np.ndim(alpha) else alpha)
                np.add.at(buf, (jy[ok], jx[ok]), c * a)
            else:
                buf[jy[ok], jx[ok]] = c


def resample_polyline(pts, step):
    pts = np.asarray(pts, np.float32)
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0], np.cumsum(L)])
    total = s[-1]
    n = max(2, int(total / step) + 1)
    ss = np.linspace(0, total, n)
    x = np.interp(ss, s, pts[:, 0])
    y = np.interp(ss, s, pts[:, 1])
    return np.stack([x, y], 1).astype(np.float32), ss.astype(np.float32)


def tri_mask(X, Y, a, b, c):
    def edge(p, q):
        return (q[0] - p[0]) * (Y - p[1]) - (q[1] - p[1]) * (X - p[0])
    e1, e2, e3 = edge(a, b), edge(b, c), edge(c, a)
    return ((e1 >= 0) & (e2 >= 0) & (e3 >= 0)) | ((e1 <= 0) & (e2 <= 0) & (e3 <= 0))


def dilate(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


def erode(m):
    return ~dilate(~m)


def bayer_dissolve(a, b, p, cx=W / 2, cy=H / 2, radial=0.55):
    """Pixel dissolve from image a to b, p in 0..1, radiating from (cx,cy)."""
    r = np.hypot(PX - cx, PY - cy) / np.hypot(W, H)
    f = p * (1 + radial) - r * radial * 2
    m = (BAYER < f)[..., None]
    return np.where(m, b, a)
