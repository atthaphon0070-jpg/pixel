"""BioPixel core: procedural noise, Voronoi cells, height-field lighting, compositing.

Everything renders on the internal pixel grid (W x H = 360 x 640) and is later
upscaled 3x with nearest-neighbour sampling to 1080 x 1920, which gives the
consistent "advanced pixel" density of the BioPixel look.

Shading model ("organic 3D before pixel treatment"):
  height field  ->  screen-space normals  ->  wrapped Lambert (subsurface feel)
  + Blinn specular + Fresnel rim  ->  ordered-dither quantisation.
"""
import numpy as np
from scipy import ndimage

W, H = 360, 640
YY, XX = np.mgrid[0:H, 0:W].astype(np.float64)

# ----------------------------------------------------------------- hashing / noise

def hash2(ix, iy, seed=0):
    ix = np.asarray(ix, dtype=np.int64)
    iy = np.asarray(iy, dtype=np.int64)
    h = (ix * 374761393 + iy * 668265263 + (seed * 1442695041 & 0xFFFFFF)) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF) / float(0x1000000)


def vnoise(x, y, seed=0):
    fx0 = np.floor(x); fy0 = np.floor(y)
    fx = x - fx0; fy = y - fy0
    ix = fx0.astype(np.int64); iy = fy0.astype(np.int64)
    u = fx * fx * (3 - 2 * fx); v = fy * fy * (3 - 2 * fy)
    a = hash2(ix, iy, seed); b = hash2(ix + 1, iy, seed)
    c = hash2(ix, iy + 1, seed); d = hash2(ix + 1, iy + 1, seed)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, y, octaves=4, seed=0, lac=2.03, gain=0.5):
    s = 0.0; amp = 1.0; norm = 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x, y, seed + o * 31)
        norm += amp
        x = x * lac + 17.3; y = y * lac - 9.1
        amp *= gain
    return s / norm


def voronoi(x, y, seed=0, jitter=0.85):
    """Returns F1, F2, cell-id hash, nearest feature point (cx, cy)."""
    ix = np.floor(x).astype(np.int64); iy = np.floor(y).astype(np.int64)
    f1 = np.full(x.shape, 1e9); f2 = np.full(x.shape, 1e9)
    cid = np.zeros(x.shape); cx = np.zeros(x.shape); cy = np.zeros(x.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            gx = ix + dx; gy = iy + dy
            px = gx + 0.5 + (hash2(gx, gy, seed) - 0.5) * jitter
            py = gy + 0.5 + (hash2(gx, gy, seed + 17) - 0.5) * jitter
            d = (px - x) ** 2 + (py - y) ** 2
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            f1 = np.where(closer, d, f1)
            cid = np.where(closer, hash2(gx, gy, seed + 5), cid)
            cx = np.where(closer, px, cx); cy = np.where(closer, py, cy)
    return np.sqrt(f1), np.sqrt(f2), cid, cx, cy


# ----------------------------------------------------------------- math helpers

def clamp01(a):
    return np.clip(a, 0.0, 1.0)


def smoothstep(e0, e1, x):
    t = clamp01((x - e0) / (e1 - e0 + 1e-12))
    return t * t * (3 - 2 * t)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def ease_out(t, p=3):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** p


def ease_in(t, p=3):
    t = min(max(t, 0.0), 1.0)
    return t ** p


def lerp(a, b, t):
    return a + (b - a) * t


def seg(t, a, b):
    return min(max((t - a) / (b - a), 0.0), 1.0)


def col(hexs):
    hexs = hexs.lstrip('#')
    return np.array([int(hexs[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def mix(c0, c1, t):
    t = np.asarray(t)
    if t.ndim and t.shape[-1] != 3:
        t = t[..., None]
    return c0 + (c1 - c0) * t


# ----------------------------------------------------------------- camera

class Cam:
    """World -> screen mapping.  screen = (world - c) * zoom + screen-centre."""

    def __init__(self, cx=0.0, cy=0.0, zoom=1.0, rot=0.0, sx=W / 2, sy=H / 2):
        self.cx, self.cy, self.zoom, self.rot, self.sx, self.sy = cx, cy, zoom, rot, sx, sy

    def world_grid(self):
        dx = (XX - self.sx) / self.zoom; dy = (YY - self.sy) / self.zoom
        if self.rot:
            c, s = np.cos(self.rot), np.sin(self.rot)
            dx, dy = c * dx + s * dy, -s * dx + c * dy
        return dx + self.cx, dy + self.cy

    def to_screen(self, x, y):
        dx = (np.asarray(x) - self.cx); dy = (np.asarray(y) - self.cy)
        if self.rot:
            c, s = np.cos(self.rot), np.sin(self.rot)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        return dx * self.zoom + self.sx, dy * self.zoom + self.sy


# ----------------------------------------------------------------- shading

LIGHT = np.array([-0.45, -0.62, 0.64]); LIGHT = LIGHT / np.linalg.norm(LIGHT)


def normals(h, strength=1.0):
    gy, gx = np.gradient(h)
    nx = -gx * strength; ny = -gy * strength; nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    return nx * inv, ny * inv, nz * inv


def shade(h, albedo, strength=1.0, light=LIGHT, amb=0.28, wrap=0.35, spec=0.25,
          shin=24.0, rim=0.0, rim_col=None, sss_col=None, sss=0.0):
    nx, ny, nz = normals(h, strength)
    ndl = nx * light[0] + ny * light[1] + nz * light[2]
    diff = clamp01((ndl + wrap) / (1 + wrap))
    hv = light + np.array([0, 0, 1.0]); hv = hv / np.linalg.norm(hv)
    ndh = clamp01(nx * hv[0] + ny * hv[1] + nz * hv[2])
    sp = spec * ndh ** shin
    out = albedo * (amb + (1 - amb) * diff)[..., None]
    if sss and sss_col is not None:
        term = clamp01(diff - clamp01(ndl)) * sss
        out = out + term[..., None] * sss_col
    if rim:
        fres = (1 - nz) ** 2 * rim
        out = out + fres[..., None] * (rim_col if rim_col is not None else np.ones(3))
    out = out + sp[..., None]
    return out


def over(dst, src, a):
    a = np.asarray(a)
    if a.ndim == 2:
        a = a[..., None]
    return dst * (1 - a) + src * a


def add(dst, src, a=1.0):
    a = np.asarray(a)
    if a.ndim == 2:
        a = a[..., None]
    return dst + src * a


def blur(img, s):
    if s <= 0.05:
        return img
    if img.ndim == 3:
        return ndimage.gaussian_filter(img, (s, s, 0))
    return ndimage.gaussian_filter(img, s)


def vignette(img, k=0.55, p=2.2):
    d = np.sqrt(((XX - W / 2) / (W / 2)) ** 2 + ((YY - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
    return img * (1 - k * d ** p)[..., None]


def bloom(img, thresh=0.75, s=6, k=0.45):
    lum = img.mean(-1)
    m = clamp01((lum - thresh) / (1 - thresh + 1e-6))
    return img + blur(img * m[..., None], s) * k


def god_rays(img, src_xy, k=0.35, steps=10, decay=0.92, thresh=0.6):
    """Cheap volumetric light shafts by radial accumulation from a light source."""
    lum = clamp01((img.mean(-1) - thresh) / (1 - thresh))
    acc = np.zeros_like(lum); w = 1.0; cur = lum
    sx, sy = src_xy
    for i in range(1, steps + 1):
        sc = 1 - i * 0.035
        zy = (YY - sy) * sc + sy; zx = (XX - sx) * sc + sx
        cur = ndimage.map_coordinates(lum, [zy, zx], order=1, mode='nearest')
        acc += cur * w; w *= decay
    return acc / steps * k


def zoom_blur(img, center, amount, steps=6):
    if amount < 0.004:
        return img
    cx, cy = center; acc = img.copy()
    for i in range(1, steps + 1):
        sc = 1 - amount * i / steps
        zy = (YY - cy) * sc + cy; zx = (XX - cx) * sc + cx
        acc += np.stack([ndimage.map_coordinates(img[..., c], [zy, zx], order=1, mode='nearest')
                         for c in range(3)], -1)
    return acc / (steps + 1)


def shift(img, dx, dy):
    if abs(dx) < 0.01 and abs(dy) < 0.01:
        return img
    return np.stack([ndimage.shift(img[..., c], (dy, dx), order=1, mode='nearest') for c in range(3)], -1)


def warp(img, fx, fy):
    """Sample img at (x + fx, y + fy) — used for refractive fluid distortion."""
    return np.stack([ndimage.map_coordinates(img[..., c], [YY + fy, XX + fx], order=1, mode='nearest')
                     for c in range(3)], -1)


BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0
BAYER = np.tile(BAYER4, (H // 4, W // 4))


def pixelize(img, levels=22):
    """Ordered-dither quantisation: crisp, intentional pixel clusters."""
    img = clamp01(img)
    q = np.floor(img * levels + (BAYER[..., None] - 0.5) * 0.9 + 0.5) / levels
    return clamp01(q)


# ----------------------------------------------------------------- particles / sdf helpers

def disc_mask(cx, cy, r, X=XX, Y=YY):
    return ((X - cx) ** 2 + (Y - cy) ** 2) <= r * r


def splat(img, pts, cols, radius, alpha=1.0, soft=True):
    """Draw small round particles (in screen space).  pts: (N,2), cols: (N,3) or (3,)."""
    pts = np.asarray(pts, float)
    cols = np.broadcast_to(np.asarray(cols, float), (len(pts), 3))
    radius = np.broadcast_to(np.asarray(radius, float), (len(pts),))
    alpha = np.broadcast_to(np.asarray(alpha, float), (len(pts),))
    for (x, y), c, r, a in zip(pts, cols, radius, alpha):
        if a <= 0.003:
            continue
        x0 = int(max(0, np.floor(x - r - 1))); x1 = int(min(W, np.ceil(x + r + 2)))
        y0 = int(max(0, np.floor(y - r - 1))); y1 = int(min(H, np.ceil(y + r + 2)))
        if x0 >= x1 or y0 >= y1:
            continue
        sx = XX[y0:y1, x0:x1]; sy = YY[y0:y1, x0:x1]
        d = np.sqrt((sx - x) ** 2 + (sy - y) ** 2) / max(r, 0.3)
        if soft:
            m = clamp01((1 - d) / 0.45)
        else:
            m = (d <= 1).astype(float)
        m = m * a
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m[..., None]) + c * m[..., None]
    return img


def blob_field(points, radii, X, Y):
    """Metaball field in world coordinates."""
    f = np.zeros_like(X)
    for (px, py), r in zip(points, radii):
        f += r * r / ((X - px) ** 2 + (Y - py) ** 2 + 1e-3)
    return f
