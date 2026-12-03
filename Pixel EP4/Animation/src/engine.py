"""BioPixel EP4 core engine: procedural pixel-art rasteriser.

Everything is drawn procedurally into a 360x640 float canvas (world -> screen
through a camera), then ordered-dither posterised and upscaled x3 with nearest
neighbour to 1080x1920.  Because every frame is re-rasterised at the same
internal resolution, the pixel scale stays constant through every zoom.
"""
import math
import numpy as np

W, H = 360, 640
UP = 3
SY, SX = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5

# ---------------------------------------------------------------- helpers
def clamp01(x):
    return np.clip(x, 0.0, 1.0)

def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)

def ss(e0, e1, x):
    """scalar smoothstep"""
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)

def lin(e0, e1, x):
    return min(1.0, max(0.0, (x - e0) / (e1 - e0)))

def ease_in(x):
    return x * x * x

def ease_out(x):
    return 1 - (1 - x) ** 3

def ease_io(x):
    return x * x * (3 - 2 * x)

def mix(a, b, t):
    return a + (b - a) * t

def col(*c):
    return np.array(c, np.float32)

def hexc(h, k=1.0):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32) * k

# ---------------------------------------------------------------- noise
_rng = np.random.default_rng(7)

def _fbm_tex(n, slope, seed):
    r = np.random.default_rng(seed)
    wn = r.standard_normal((n, n))
    fx = np.fft.fftfreq(n)[None, :]
    fy = np.fft.fftfreq(n)[:, None]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1
    amp = 1.0 / f ** slope
    amp[0, 0] = 0
    t = np.real(np.fft.ifft2(np.fft.fft2(wn) * amp))
    t = (t - t.mean()) / (t.std() * 4) + 0.5
    return np.clip(t, 0, 1).astype(np.float32)

TEX_N = 512
TEX = [_fbm_tex(TEX_N, 1.6, 11), _fbm_tex(TEX_N, 1.0, 12), _fbm_tex(TEX_N, 2.2, 13)]

def noise(X, Y, scale=1.0, k=0):
    """bilinear sample of tileable noise texture; 1 texel = 1/scale world units"""
    u = X * scale
    v = Y * scale
    x0 = np.floor(u)
    y0 = np.floor(v)
    fx = u - x0
    fy = v - y0
    x0 = x0.astype(np.int64) & (TEX_N - 1)
    y0 = y0.astype(np.int64) & (TEX_N - 1)
    x1 = (x0 + 1) & (TEX_N - 1)
    y1 = (y0 + 1) & (TEX_N - 1)
    t = TEX[k]
    a = t[y0, x0]
    b = t[y0, x1]
    c = t[y1, x0]
    d = t[y1, x1]
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy

def hash1(i):
    x = np.sin(np.asarray(i, np.float64) * 12.9898 + 78.233) * 43758.5453
    return x - np.floor(x)

BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16.0
BAYER = np.tile(BAYER4, (H // 4, W // 4))

# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, cx, cy, zoom=1.0, rot=0.0, shx=0.0, shy=0.0):
        self.cx, self.cy, self.zoom, self.rot, self.shx, self.shy = cx, cy, zoom, rot, shx, shy

    def grid(self):
        dx = SX - W / 2 - self.shx
        dy = SY - H / 2 - self.shy
        c, s = math.cos(self.rot), math.sin(self.rot)
        X = self.cx + (c * dx - s * dy) / self.zoom
        Y = self.cy + (s * dx + c * dy) / self.zoom
        return X.astype(np.float32), Y.astype(np.float32)

    def to_screen(self, x, y):
        dx = (x - self.cx) * self.zoom
        dy = (y - self.cy) * self.zoom
        c, s = math.cos(-self.rot), math.sin(-self.rot)
        return (c * dx - s * dy + W / 2 + self.shx, s * dx + c * dy + H / 2 + self.shy)

    @property
    def px(self):
        """world units per screen pixel"""
        return 1.0 / self.zoom

# ---------------------------------------------------------------- shapes
def seg(X, Y, ax, ay, bx, by):
    px, py = X - ax, Y - ay
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy + 1e-9
    h = np.clip((px * vx + py * vy) / L2, 0, 1)
    qx, qy = px - vx * h, py - vy * h
    dist = np.sqrt(qx * qx + qy * qy)
    L = math.sqrt(L2)
    perp = (vx * py - vy * px) / L
    return h, dist, perp

def capsule(X, Y, a, b, ra, rb):
    """returns signed distance, param along axis, perpendicular coord in [-1,1], normal dir"""
    h, dist, perp = seg(X, Y, a[0], a[1], b[0], b[1])
    r = ra + (rb - ra) * h
    d = dist - r
    s = np.clip(perp / np.maximum(r, 1e-3), -1, 1)
    vx, vy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(vx, vy) + 1e-9
    n = (-vy / L, vx / L)
    return d, h, s, n

def circle(X, Y, cx, cy, r):
    dx, dy = X - cx, Y - cy
    dd = np.sqrt(dx * dx + dy * dy)
    return dd - r, dx / max(r, 1e-6), dy / max(r, 1e-6)

def ellipse(X, Y, cx, cy, rx, ry, ang=0.0):
    c, s = math.cos(ang), math.sin(ang)
    dx, dy = X - cx, Y - cy
    u = (c * dx + s * dy) / rx
    v = (-s * dx + c * dy) / ry
    k = np.sqrt(u * u + v * v)
    d = (k - 1) * min(rx, ry)
    return d, u, v

def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)

def catmull(pts, n=12):
    pts = np.asarray(pts, np.float64)
    P = np.vstack([pts[0] * 2 - pts[1], pts, pts[-1] * 2 - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)

class Tube:
    """polyline tube (nerves, vessels)."""
    def __init__(self, pts, radii, n=8):
        self.P = catmull(pts, n)
        r = np.asarray(radii, np.float64)
        self.R = np.interp(np.linspace(0, 1, len(self.P)), np.linspace(0, 1, len(r)), r)
        seglen = np.hypot(*np.diff(self.P, axis=0).T)
        self.cum = np.concatenate([[0], np.cumsum(seglen)])
        self.length = self.cum[-1]
        self.bbox = (self.P[:, 0].min() - self.R.max(), self.P[:, 1].min() - self.R.max(),
                     self.P[:, 0].max() + self.R.max(), self.P[:, 1].max() + self.R.max())

    def point_at(self, u):
        u = min(max(u, 0), self.length)
        return np.interp(u, self.cum, self.P[:, 0]), np.interp(u, self.cum, self.P[:, 1])

    def eval(self, X, Y, rscale=1.0, region=None):
        best = np.full(X.shape, 1e9, np.float32)
        U = np.zeros(X.shape, np.float32)
        S = np.zeros(X.shape, np.float32)
        NX = np.zeros(X.shape, np.float32)
        NY = np.zeros(X.shape, np.float32)
        P, R = self.P, self.R * rscale
        pad = R.max() * 1.5 + 2
        xmin, xmax = float(X.min()), float(X.max())
        ymin, ymax = float(Y.min()), float(Y.max())
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            if max(a[0], b[0]) + pad < xmin or min(a[0], b[0]) - pad > xmax or \
               max(a[1], b[1]) + pad < ymin or min(a[1], b[1]) - pad > ymax:
                continue
            h, dist, perp = seg(X, Y, a[0], a[1], b[0], b[1])
            r = R[i] + (R[i + 1] - R[i]) * h
            d = dist - r
            m = d < best
            if not m.any():
                continue
            best = np.where(m, d, best)
            U = np.where(m, self.cum[i] + h * (self.cum[i + 1] - self.cum[i]), U)
            S = np.where(m, np.clip(perp / np.maximum(r, 1e-3), -1, 1), S)
            vx, vy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(vx, vy) + 1e-9
            NX = np.where(m, -vy / L, NX)
            NY = np.where(m, vx / L, NY)
        return best, U, S, (NX, NY)

# ---------------------------------------------------------------- shading
LIGHT = np.array([-0.45, -0.62, 0.64], np.float32)
LIGHT /= np.linalg.norm(LIGHT)

def cyl_shade(s, n, light=LIGHT):
    """s: perpendicular coord [-1,1]; n: (nx,ny) world normal of axis side"""
    nz = np.sqrt(np.clip(1 - s * s, 0, 1))
    nx = s * n[0]
    ny = s * n[1]
    diff = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
    rim = np.clip(1 - nz, 0, 1) ** 3
    spec = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1) ** 18
    return diff, rim, spec, nz

def sph_shade(u, v, light=LIGHT):
    r2 = u * u + v * v
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    diff = np.clip(u * light[0] + v * light[1] + nz * light[2], 0, 1)
    spec = diff ** 20
    return diff, spec, nz

def ramp(t, cols):
    """t in [0,1] -> colour along list of colours"""
    cols = np.asarray(cols, np.float32)
    n = len(cols) - 1
    x = np.clip(t, 0, 1) * n
    i = np.clip(np.floor(x).astype(np.int32), 0, n - 1)
    f = (x - i)[..., None]
    return cols[i] * (1 - f) + cols[i + 1] * f

# ---------------------------------------------------------------- frame
class Frame:
    def __init__(self, bg=(0, 0, 0)):
        self.C = np.empty((H, W, 3), np.float32)
        self.C[:] = np.asarray(bg, np.float32)
        self.E = np.zeros((H, W, 3), np.float32)   # emissive (bloom source)
        self.labels = []

    def put(self, mask, color, alpha=1.0):
        """composite colour where mask (bool or float) with alpha"""
        if mask.dtype == bool:
            a = mask.astype(np.float32) * alpha
        else:
            a = np.clip(mask, 0, 1) * alpha
        if np.ndim(color) == 1:
            color = np.asarray(color, np.float32)[None, None, :]
        a3 = a[..., None]
        self.C += (color - self.C) * a3

    def glow(self, amount, color):
        if np.ndim(color) == 1:
            color = np.asarray(color, np.float32)[None, None, :]
        self.E += amount[..., None] * color

    def outline(self, d, zoom, color, alpha=1.0, width=1.0):
        m = (d < 0) & (d > -width / zoom)
        self.put(m, color, alpha)

def solid(d):
    return d < 0

def blur_small(img, r):
    """separable box blur approx gaussian (3 passes) on HxWxC"""
    out = img
    for _ in range(3):
        k = 2 * r + 1
        c = np.cumsum(np.pad(out, ((0, 0), (r + 1, r), (0, 0)), mode='edge'), axis=1)
        out = (c[:, k:] - c[:, :-k]) / k
        c = np.cumsum(np.pad(out, ((r + 1, r), (0, 0), (0, 0)), mode='edge'), axis=0)
        out = (c[k:] - c[:-k]) / k
    return out

def finish(fr, levels=14, bloom=1.0, grade=None, vignette=0.35):
    C = fr.C
    E = fr.E
    if bloom > 0 and E.max() > 0:
        b1 = blur_small(E, 3)
        b2 = blur_small(E[::2, ::2], 6)
        b2 = np.repeat(np.repeat(b2, 2, 0), 2, 1)[:H, :W]
        E = np.minimum(E, 1.6)
        b1 = np.minimum(b1, 1.2)
        C = C + E * 0.55 + (b1 * 0.42 + b2 * 0.5) * bloom
    if vignette:
        vx = (SX / W - 0.5) * 1.1
        vy = (SY / H - 0.5)
        v = 1 - vignette * np.clip(vx * vx + vy * vy, 0, 1) ** 1.2 * 1.6
        C = C * v[..., None]
    if grade is not None:
        C = grade(C)
    C = np.clip(C, 0, 1)
    # tone-preserving ordered dither posterisation (pixel-art banding)
    q = np.floor(C * levels + BAYER[..., None]) / levels
    return np.clip(q, 0, 1)

def upscale(img):
    u8 = (img * 255 + 0.5).astype(np.uint8)
    return np.repeat(np.repeat(u8, UP, 0), UP, 1)

def voronoi2(X, Y, cs, seed=0.0):
    """distances to nearest and second-nearest jittered grid points"""
    gx = np.floor(X / cs)
    gy = np.floor(Y / cs)
    d1 = np.full(X.shape, 1e9, np.float32)
    d2 = np.full(X.shape, 1e9, np.float32)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx = gx + ox
            cy = gy + oy
            hid = cx * 57.0 + cy * 131.0 + seed
            jx = (cx + 0.15 + 0.7 * hash1(hid)) * cs
            jy = (cy + 0.15 + 0.7 * hash1(hid + 3.1)) * cs
            dd = np.hypot(X - jx, Y - jy)
            d2 = np.where(dd < d1, d1, np.minimum(d2, dd))
            d1 = np.minimum(d1, dd)
    return d1, d2
