"""Bio Pixel EP3 - core helpers: noise, SDF, sprites, post-processing.
Low-res pixel buffer (360x640) rendered procedurally, upscaled 3x nearest-neighbour.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

W, H = 360, 640
SCALE = 3
FPS = 30

F32 = np.float32


def C(*rgb):
    return np.array(rgb, dtype=F32)


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def sm(e0, e1, x):  # scalar smoothstep
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def ease_io(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_o(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def mix(a, b, t):
    """a,b: (...,3) or (3,), t: (...) -> blended."""
    t = np.asarray(t, dtype=F32)
    if t.ndim:
        t = t[..., None]
    return a + (b - a) * t


# ---------------------------------------------------------------- noise
def _hash(ix, iy, seed=0):
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF).astype(F32) / 65535.0


def hash1(i, seed=0):
    i = np.asarray(i)
    return _hash(i, i * 0 + 17, seed)


def vnoise(x, y, seed=0):
    xi = np.floor(x)
    yi = np.floor(y)
    fx = (x - xi).astype(F32)
    fy = (y - yi).astype(F32)
    xi = xi.astype(np.int64)
    yi = yi.astype(np.int64)
    ux = fx * fx * (3 - 2 * fx)
    uy = fy * fy * (3 - 2 * fy)
    a = _hash(xi, yi, seed)
    b = _hash(xi + 1, yi, seed)
    c = _hash(xi, yi + 1, seed)
    d = _hash(xi + 1, yi + 1, seed)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def fbm(x, y, oct=3, seed=0):
    s = 0.0
    a = 0.5
    tot = 0.0
    for o in range(oct):
        s = s + a * vnoise(x, y, seed + o * 31)
        tot += a
        x = x * 2.03 + 1.7
        y = y * 2.03 - 3.1
        a *= 0.5
    return s / tot


def voronoi(x, y, seed=0, jitter=0.85):
    """Cellular noise. Returns F1, F2, id-hash (0..1). x,y in cell units."""
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    fx = (x - xi).astype(F32)
    fy = (y - yi).astype(F32)
    f1 = np.full(x.shape, 9.0, F32)
    f2 = np.full(x.shape, 9.0, F32)
    cid = np.zeros(x.shape, F32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx = xi + ox
            cy = yi + oy
            px = ox + 0.5 + jitter * (_hash(cx, cy, seed) - 0.5)
            py = oy + 0.5 + jitter * (_hash(cx, cy, seed + 7) - 0.5)
            d = np.sqrt((px - fx) ** 2 + (py - fy) ** 2)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            cid = np.where(closer, _hash(cx, cy, seed + 13), cid)
            f1 = np.where(closer, d, f1)
    return f1, f2, cid


# ---------------------------------------------------------------- SDF
def seg_dist(px, py, ax, ay, bx, by):
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    L = bax * bax + bay * bay + 1e-9
    h = np.clip((pax * bax + pay * bay) / L, 0, 1)
    dx = pax - bax * h
    dy = pay - bay * h
    return np.sqrt(dx * dx + dy * dy), h


def cone(px, py, ax, ay, ra, bx, by, rb):
    d, h = seg_dist(px, py, ax, ay, bx, by)
    return d - (ra + (rb - ra) * h)


def circ(px, py, cx, cy, r):
    return np.sqrt((px - cx) ** 2 + (py - cy) ** 2) - r


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def poly_dist(px, py, pts, view=None, pad=0.0):
    """Distance to polyline; also returns arclength param at closest point."""
    best = np.full(px.shape, 1e9, F32)
    sarr = np.zeros(px.shape, F32)
    acc = 0.0
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        L = float(np.hypot(bx - ax, by - ay))
        if view is not None:
            x0, y0, x1, y1 = view
            if max(ax, bx) < x0 - pad or min(ax, bx) > x1 + pad or max(ay, by) < y0 - pad or min(ay, by) > y1 + pad:
                acc += L
                continue
        d, h = seg_dist(px, py, ax, ay, bx, by)
        m = d < best
        best = np.where(m, d, best)
        sarr = np.where(m, acc + h * L, sarr)
        acc += L
    return best, sarr


def poly_len(pts):
    p = np.asarray(pts, F32)
    return float(np.sum(np.hypot(*(p[1:] - p[:-1]).T)))


def poly_at(pts, s):
    """Point and tangent at arclength s."""
    p = np.asarray(pts, F32)
    seg = np.hypot(*(p[1:] - p[:-1]).T)
    s = min(max(s, 0.0), float(seg.sum()) - 1e-4)
    for i, L in enumerate(seg):
        if s <= L:
            h = s / max(L, 1e-6)
            a, b = p[i], p[i + 1]
            return a + (b - a) * h, (b - a) / max(L, 1e-6)
        s -= L
    return p[-1], (p[-1] - p[-2]) / max(seg[-1], 1e-6)


# ---------------------------------------------------------------- camera
class Cam:
    def __init__(self, cx, cy, zoom, rot=0.0, sx=0.0, sy=0.0):
        self.cx, self.cy, self.zoom, self.rot = cx, cy, zoom, rot
        self.sx, self.sy = sx, sy  # screen-space shake (lowres px)

    def grid(self):
        ys, xs = np.mgrid[0:H, 0:W].astype(F32)
        u = (xs - W / 2 + 0.5 - self.sx) / self.zoom
        v = (ys - H / 2 + 0.5 - self.sy) / self.zoom
        c, s = np.cos(self.rot), np.sin(self.rot)
        X = self.cx + u * c - v * s
        Y = self.cy + u * s + v * c
        return X.astype(F32), Y.astype(F32)

    def to_screen(self, x, y):
        u = x - self.cx
        v = y - self.cy
        c, s = np.cos(-self.rot), np.sin(-self.rot)
        uu = u * c - v * s
        vv = u * s + v * c
        return uu * self.zoom + W / 2 - 0.5 + self.sx, vv * self.zoom + H / 2 - 0.5 + self.sy

    def view(self, pad=0):
        hw = (W / 2 + abs(self.sx)) / self.zoom * 1.5
        hh = (H / 2 + abs(self.sy)) / self.zoom * 1.5
        r = max(hw, hh) if self.rot else 0
        if r:
            hw = hh = r
        return (self.cx - hw - pad, self.cy - hh - pad, self.cx + hw + pad, self.cy + hh + pad)


def lerp_cam(a, b, t):
    # zoom interpolated geometrically for natural dolly
    z = a.zoom * (b.zoom / a.zoom) ** t
    return Cam(lerp(a.cx, b.cx, t), lerp(a.cy, b.cy, t), z, lerp(a.rot, b.rot, t))


# ---------------------------------------------------------------- sprites (screen space)
def _box(sx, sy, r):
    x0 = int(np.floor(sx - r - 1)); x1 = int(np.ceil(sx + r + 2))
    y0 = int(np.floor(sy - r - 1)); y1 = int(np.ceil(sy + r + 2))
    x0c, y0c = max(x0, 0), max(y0, 0)
    x1c, y1c = min(x1, W), min(y1, H)
    if x0c >= x1c or y0c >= y1c:
        return None
    ys, xs = np.mgrid[y0c:y1c, x0c:x1c].astype(F32)
    return (y0c, y1c, x0c, x1c), xs - sx, ys - sy


def disc(buf, sx, sy, r, col, alpha=1.0, shade=0.35, outline=None, light=(-0.6, -0.75)):
    if r < 0.4:
        return
    b = _box(sx, sy, r)
    if b is None:
        return
    (y0, y1, x0, x1), dx, dy = b
    d = np.sqrt(dx * dx + dy * dy)
    m = smooth(r + 0.5, r - 0.5, d) * alpha
    if not m.any():
        return
    col = np.asarray(col, F32)
    c = np.broadcast_to(col, dx.shape + (3,)).copy()
    if shade:
        nx, ny = dx / r, dy / r
        l = clamp01(-(nx * light[0] + ny * light[1]) * 0.5 + 0.5)
        c = c * (1 - shade + 2 * shade * l)[..., None]
    if outline is not None and r > 1.6:
        e = smooth(r - 1.6, r - 0.6, d)
        c = mix(c, np.asarray(outline, F32), e)
    reg = buf[y0:y1, x0:x1]
    reg[:] = reg + (c - reg) * m[..., None]


def rbc(buf, sx, sy, r, col, alpha=1.0, ang=0.0, squash=1.0):
    """Red blood cell: biconcave disc seen at angle."""
    if r < 0.5:
        return
    b = _box(sx, sy, r)
    if b is None:
        return
    (y0, y1, x0, x1), dx, dy = b
    c, s = np.cos(ang), np.sin(ang)
    u = dx * c + dy * s
    v = (-dx * s + dy * c) / max(squash, 0.2)
    d = np.sqrt(u * u + v * v)
    m = smooth(r + 0.5, r - 0.5, d) * alpha
    if not m.any():
        return
    col = np.asarray(col, F32)
    rr = d / r
    shade = 0.62 + 0.5 * smooth(0.25, 0.75, rr) - 0.35 * smooth(0.82, 1.0, rr)
    hl = clamp01(-(dx / r) * 0.5 - (dy / r) * 0.6) * smooth(0.5, 0.85, rr) * 0.5
    cc = col[None, None, :] * shade[..., None] + hl[..., None] * C(1.0, 0.75, 0.7)
    reg = buf[y0:y1, x0:x1]
    reg[:] = reg + (cc - reg) * m[..., None]


def glow(buf, sx, sy, sigma, col, amt=1.0):
    r = sigma * 3
    b = _box(sx, sy, r)
    if b is None:
        return
    (y0, y1, x0, x1), dx, dy = b
    g = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)) * amt
    buf[y0:y1, x0:x1] += g[..., None] * np.asarray(col, F32)


def blob(buf, sx, sy, r, col, t, seed=0.0, alpha=1.0, nucleus=None, outline=None, lobes=(3, 5)):
    """Amoeboid cell (immune cell)."""
    b = _box(sx, sy, r * 1.35)
    if b is None:
        return
    (y0, y1, x0, x1), dx, dy = b
    th = np.arctan2(dy, dx)
    rr = r * (1 + 0.16 * np.sin(lobes[0] * th + t * 2.1 + seed) + 0.09 * np.sin(lobes[1] * th - t * 1.7 + seed * 2))
    d = np.sqrt(dx * dx + dy * dy)
    m = smooth(rr + 0.5, rr - 0.5, d) * alpha
    if not m.any():
        return
    col = np.asarray(col, F32)
    l = clamp01(-(dx / r) * 0.45 - (dy / r) * 0.6 + 0.5)
    cc = col[None, None, :] * (0.7 + 0.55 * l)[..., None]
    if outline is not None:
        e = smooth(rr - 1.8, rr - 0.6, d)
        cc = mix(cc, np.asarray(outline, F32), e * 0.9)
    if nucleus is not None:
        nd = np.sqrt((dx + r * 0.15) ** 2 + (dy + r * 0.1) ** 2)
        nm = smooth(r * 0.42, r * 0.32, nd)
        cc = mix(cc, np.asarray(nucleus, F32), nm)
    reg = buf[y0:y1, x0:x1]
    reg[:] = reg + (cc - reg) * m[..., None]


def line_glow(buf, cam, pts, col, width_px=1.0, amt=1.0):
    """Additive glowing stroke along a world-space polyline (screen sampled)."""
    p = np.asarray(pts, F32)
    for i in range(len(p) - 1):
        a, b = p[i], p[i + 1]
        sa = np.array(cam.to_screen(*a)); sb = np.array(cam.to_screen(*b))
        n = int(max(2, np.hypot(*(sb - sa)) / 1.2))
        for k in range(n):
            q = sa + (sb - sa) * (k / n)
            glow(buf, q[0], q[1], width_px, col, amt)


# ---------------------------------------------------------------- post
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], F32) + 0.5) / 16 - 0.5
BAYER_FULL = np.tile(BAYER, (H // 4, W // 4))


def post(buf, bloom=0.55, levels=28, vignette=0.35, flash=0.0, flash_col=(1.0, 0.92, 0.75), aberr=0):
    img = np.clip(buf, 0, 4)
    # bloom (computed in low-res, returned separately for smooth upscaling)
    lum = img.max(axis=2)
    bright = img * smooth(0.55, 1.1, lum)[..., None]
    bl = np.stack([gaussian_filter(bright[..., k], 4.0) * 0.6 + gaussian_filter(bright[..., k], 12.0) * 0.55
                   for k in range(3)], -1) * bloom
    ys, xs = np.mgrid[0:H, 0:W].astype(F32)
    vx = (xs / W - 0.5) * 1.15
    vy = (ys / H - 0.5)
    v = 1 - vignette * clamp01((vx * vx + vy * vy) * 2.1) ** 1.3
    img = img * v[..., None]
    if aberr:
        a = int(aberr)
        img = img.copy()
        img[..., 0] = np.roll(img[..., 0], a, axis=1)
        img[..., 2] = np.roll(img[..., 2], -a, axis=1)
    if flash > 0:
        img = img + (np.asarray(flash_col, F32) - img) * min(flash, 1.0) * 0.85
    # filmic-ish tone curve
    img = img / (1 + 0.18 * img)
    img = img * 1.12
    # ordered-dither quantisation for crisp pixel-art banding
    q = np.floor(np.clip(img, 0, 1) * (levels - 1) + 0.5 + BAYER_FULL[..., None] * 0.9) / (levels - 1)
    return np.clip(q, 0, 1).astype(F32), (bl * v[..., None]).astype(F32)
