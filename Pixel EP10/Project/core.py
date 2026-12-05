"""BioPixel 3.0 rendering core.

Native pixel grid: 540 x 960 (every art pixel becomes an exact 2x2 block in the
1080 x 1920 delivery). All drawing happens on float32 RGB arrays in [0, 1].
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

W, H = 540, 960
FPS = 30


def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


# ---- BioPixel signature palette ------------------------------------------------
NAVY = hexc('#101C36')
TEAL = hexc('#116B88')
CYAN = hexc('#51D8F2')
PEARL = hexc('#F2F5F7')
PINK = hexc('#D88A97')
BURG = hexc('#552D46')
SAPPHIRE = hexc('#4B9DFF')
AMBER = hexc('#F6B955')
ORCHID = hexc('#ECA5D9')

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# 8x8 Bayer matrix for ordered (screen-locked, temporally stable) dithering
_B2 = np.array([[0, 2], [3, 1]])
_B4 = np.block([[4 * _B2, 4 * _B2 + 2], [4 * _B2 + 3, 4 * _B2 + 1]])
_B8 = np.block([[4 * _B4, 4 * _B4 + 2], [4 * _B4 + 3, 4 * _B4 + 1]])
BAYER = ((_B8 + 0.5) / 64.0 - 0.5).astype(np.float32)
BAYER_FULL = np.tile(BAYER, (H // 8 + 1, W // 8 + 1))[:H, :W]


def lerp(a, b, t):
    return a + (b - a) * t


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    t = float(np.clip(t, 0, 1))
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out(t):
    t = float(np.clip(t, 0, 1))
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = float(np.clip(t, 0, 1))
    return t ** 3


def seg(t, a, b):
    """0..1 progress of t through [a, b]."""
    return float(np.clip((t - a) / max(1e-6, b - a), 0, 1))


def canvas(color=NAVY):
    c = np.empty((H, W, 3), np.float32)
    c[:] = color
    return c


def blend(dst, color, alpha, region=None):
    """Alpha-blend a solid colour or colour array into dst (in place)."""
    a = alpha[..., None] if np.ndim(alpha) == 2 else alpha
    if region is None:
        dst += (np.asarray(color, np.float32) - dst) * a
    else:
        y0, y1, x0, x1 = region
        d = dst[y0:y1, x0:x1]
        d += (np.asarray(color, np.float32) - d) * a


def add(dst, color, amount, region=None):
    a = amount[..., None] if np.ndim(amount) == 2 else amount
    if region is None:
        dst += np.asarray(color, np.float32) * a
    else:
        y0, y1, x0, x1 = region
        dst[y0:y1, x0:x1] += np.asarray(color, np.float32) * a


def bbox(cx, cy, rx, ry, pad=2, shape=(H, W)):
    x0 = int(max(0, np.floor(cx - rx - pad)))
    x1 = int(min(shape[1], np.ceil(cx + rx + pad + 1)))
    y0 = int(max(0, np.floor(cy - ry - pad)))
    y1 = int(min(shape[0], np.ceil(cy + ry + pad + 1)))
    return y0, y1, x0, x1


def grid(y0, y1, x0, x1):
    """Broadcastable pixel-coordinate grids for any destination size."""
    return (np.arange(x0, x1, dtype=np.float32)[None, :],
            np.arange(y0, y1, dtype=np.float32)[:, None])


# ---- noise ---------------------------------------------------------------------
_rng = np.random.default_rng(1010)


def _make_noise(n=256, octaves=5, seed=0):
    r = np.random.default_rng(seed)
    acc = np.zeros((n, n), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        cells = 4 * 2 ** o
        g = r.random((cells, cells)).astype(np.float32)
        g = np.tile(g, (3, 3))
        im = Image.fromarray(g).resize((n * 3, n * 3), Image.BICUBIC)
        a = np.asarray(im, np.float32)[n:2 * n, n:2 * n]
        acc += a * amp
        tot += amp
        amp *= 0.5
    acc /= tot
    acc = (acc - acc.min()) / (acc.max() - acc.min())
    return acc


NOISE = [_make_noise(256, 5, s) for s in range(4)]


def noise(u, v, k=0):
    """Tileable fbm noise sampled at float coords (in noise-texel units)."""
    return ndimage.map_coordinates(NOISE[k], [v.ravel(), u.ravel()], order=1,
                                   mode='wrap').reshape(u.shape)


# ---- primitive helpers ------------------------------------------------------------
def ellipse_sdf(px, py, cx, cy, rx, ry, ang=0.0):
    c, s = np.cos(ang), np.sin(ang)
    dx, dy = px - cx, py - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    k = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    return (k - 1.0) * min(rx, ry), u / rx, v / ry


def soft_disc(dst, cx, cy, r, color, alpha=1.0, soft=1.5):
    y0, y1, x0, x1 = bbox(cx, cy, r + soft, r + soft, shape=dst.shape)
    if y1 <= y0 or x1 <= x0:
        return
    gx, gy = grid(y0, y1, x0, x1)
    d = np.hypot(gx - cx, gy - cy) - r
    a = np.clip(0.5 - d / soft, 0, 1) * alpha
    blend(dst, color, a, (y0, y1, x0, x1))


def glow(dst, cx, cy, r, color, amount=1.0, power=2.0):
    y0, y1, x0, x1 = bbox(cx, cy, r, r, shape=dst.shape)
    if y1 <= y0 or x1 <= x0:
        return
    gx, gy = grid(y0, y1, x0, x1)
    d = np.hypot(gx - cx, gy - cy) / r
    a = np.clip(1 - d, 0, 1) ** power * amount
    add(dst, color, a, (y0, y1, x0, x1))


def shaded_sphere(dst, cx, cy, r, base, shadow, light=(-0.55, -0.65, 0.52),
                  bands=4, outline=None, rim=None, rim_amt=0.6, spec=0.5, alpha=1.0):
    """Pixel-art banded sphere (used for cells, nuclei, droplets)."""
    if r < 0.6:
        return
    y0, y1, x0, x1 = bbox(cx, cy, r + 1, r + 1, shape=dst.shape)
    if y1 <= y0 or x1 <= x0:
        return
    gx, gy = grid(y0, y1, x0, x1)
    dx = np.broadcast_to((gx - cx) / r, (y1 - y0, x1 - x0))
    dy = np.broadcast_to((gy - cy) / r, (y1 - y0, x1 - x0))
    rr = dx * dx + dy * dy
    inside = rr <= 1.0
    if not inside.any():
        return
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    L = np.array(light, np.float32)
    L /= np.linalg.norm(L)
    lam = np.clip(dx * L[0] + dy * L[1] + nz * L[2], 0, 1)
    v = 0.25 + 0.75 * lam
    v = np.floor(v * bands + 0.5) / bands
    col = lerp(np.asarray(shadow), np.asarray(base), v[..., None])
    if spec:
        h = np.clip(dx * L[0] + dy * L[1] + nz * L[2], 0, 1) ** 18
        col += (h > 0.5)[..., None] * spec * (1 - col)
    if rim is not None:
        f = np.clip(1 - nz, 0, 1) ** 2 * np.clip(dx * 0.6 + dy * 0.8 + 0.4, 0, 1)
        col += np.asarray(rim) * (np.floor(f * 3) / 3)[..., None] * rim_amt
    a = inside.astype(np.float32) * alpha
    if outline is not None and r > 3:
        ring = (rr > (1 - 1.6 / r) ** 2) & inside
        col[ring] = outline
    region = dst[y0:y1, x0:x1]
    region += (col - region) * a[..., None]


def blur(img, r):
    if r <= 0:
        return img
    return ndimage.gaussian_filter(img, sigma=(r, r, 0), mode='nearest')


def to_pil(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))


def from_pil(im):
    return np.asarray(im.convert('RGB'), np.float32) / 255.0


def affine_sample(src, cx, cy, zoom, ang=0.0, out_w=W, out_h=H, resample=Image.BILINEAR):
    """Camera view into a large PIL layer.

    (cx, cy) = layer point at screen centre; zoom = screen px per layer px.
    """
    c, s = np.cos(ang), np.sin(ang)
    a = c / zoom
    b = s / zoom
    d = -s / zoom
    e = c / zoom
    # layer = M * (screen - centre) + (cx, cy)
    tx = cx - a * out_w / 2 - b * out_h / 2
    ty = cy - d * out_w / 2 - e * out_h / 2
    im = src.transform((out_w, out_h), Image.AFFINE, (a, b, tx, d, e, ty), resample=resample)
    return im


def pixelate_quantize(img, levels=24, dither=0.85):
    """BioPixel controlled-cluster quantisation with a screen-locked Bayer matrix."""
    q = img * (levels - 1) + BAYER_FULL[..., None] * dither
    return np.floor(q + 0.5) / (levels - 1)


def grade(img, lift=(0.0, 0.0, 0.0), gain=(1, 1, 1), sat=1.0, contrast=1.0, vignette=0.35):
    out = img * np.asarray(gain, np.float32) + np.asarray(lift, np.float32)
    lum = out.mean(axis=2, keepdims=True)
    out = lum + (out - lum) * sat
    out = 0.5 + (out - 0.5) * contrast
    if vignette:
        d = np.hypot((XX - W / 2) / (W * 0.62), (YY - H / 2) / (H * 0.62))
        out *= (1 - vignette * smooth(d - 0.25))[..., None]
    return np.clip(out, 0, 1)


def particles(dst, t, n, seed, color, speed=(0, -6), size=(0.6, 2.2), depth_alpha=0.5,
              area=(0, 0, W, H), drift=8.0, twinkle=False, zoom=1.0):
    r = np.random.default_rng(seed)
    xs = r.random(n) * (area[2] - area[0]) + area[0]
    ys = r.random(n) * (area[3] - area[1]) + area[1]
    z = r.random(n)
    ph = r.random(n) * 6.28
    for i in range(n):
        x = (xs[i] + speed[0] * t * (0.4 + z[i]) + np.sin(t * 0.7 + ph[i]) * drift)
        y = (ys[i] + speed[1] * t * (0.4 + z[i]) + np.cos(t * 0.5 + ph[i]) * drift * 0.6)
        x = (x - W / 2) * zoom + W / 2
        y = (y - H / 2) * zoom + H / 2
        x = area[0] + (x - area[0]) % (area[2] - area[0])
        y = area[1] + (y - area[1]) % (area[3] - area[1])
        s = (size[0] + (size[1] - size[0]) * z[i]) * zoom
        a = depth_alpha * (0.3 + 0.7 * z[i])
        if twinkle:
            a *= 0.6 + 0.4 * np.sin(t * 3 + ph[i] * 3)
        if s < 1.2:
            xi, yi = int(x), int(y)
            if 0 <= xi < W and 0 <= yi < H:
                dst[yi, xi] += (np.asarray(color) - dst[yi, xi]) * a
        else:
            soft_disc(dst, x, y, s, color, a, soft=1.0 + s * 0.4)


def tube_polyline(dst, pts, radius, base, shadow, light=(-0.6, -0.7), outline=None,
                  hi=None, alpha=1.0, bands=4, region_pad=2, mask_out=None, tex=None):
    """Shaded tube along polyline pts (N,2) with per-point radius (N,) - pixel art."""
    pts = np.asarray(pts, np.float32)
    rad = np.broadcast_to(np.asarray(radius, np.float32), (len(pts),))
    rmax = float(rad.max())
    Hd, Wd = dst.shape[:2]
    x0 = int(max(0, pts[:, 0].min() - rmax - region_pad))
    x1 = int(min(Wd, pts[:, 0].max() + rmax + region_pad + 1))
    y0 = int(max(0, pts[:, 1].min() - rmax - region_pad))
    y1 = int(min(Hd, pts[:, 1].max() + rmax + region_pad + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    hh, ww = y1 - y0, x1 - x0
    best = np.full((hh, ww), 1e9, np.float32)
    side = np.zeros((hh, ww), np.float32)
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        ra, rb = rad[i], rad[i + 1]
        r = max(ra, rb) + 2
        sx0 = int(max(x0, min(ax, bx) - r)); sx1 = int(min(x1, max(ax, bx) + r + 1))
        sy0 = int(max(y0, min(ay, by) - r)); sy1 = int(min(y1, max(ay, by) + r + 1))
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        px, py = grid(sy0, sy1, sx0, sx1)
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy + 1e-6
        tt = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
        qx = px - (ax + tt * vx); qy = py - (ay + tt * vy)
        dist = np.sqrt(qx * qx + qy * qy)
        rr = ra + (rb - ra) * tt
        sd = dist - rr
        qx = np.broadcast_to(qx, sd.shape); qy = np.broadcast_to(qy, sd.shape)
        cross = (vx * qy - vy * qx) / np.sqrt(L2)
        sl = (slice(sy0 - y0, sy1 - y0), slice(sx0 - x0, sx1 - x0))
        cur = best[sl]
        m = sd < cur
        cur[m] = sd[m]
        side[sl][m] = (cross / np.maximum(rr, 0.5))[m]
        if mask_out is not None:
            pass
    inside = best <= 0
    if not inside.any():
        return None
    # normal across tube
    s = np.clip(side, -1, 1)
    nz = np.sqrt(np.clip(1 - s * s, 0, 1))
    lam = np.clip(-s * 0.55 + nz * 0.75, 0, 1)
    v = np.floor((0.2 + 0.8 * lam) * bands + 0.5) / bands
    col = lerp(np.asarray(shadow), np.asarray(base), v[..., None])
    if hi is not None:
        col = np.where(((s < -0.3) & (s > -0.52))[..., None], lerp(col, np.asarray(hi), 0.55), col)
    a = inside.astype(np.float32)
    if tex is not None:
        col *= tex[y0:y1, x0:x1, None]
    if outline is not None:
        ring = (best > -1.2) & inside
        col[ring] = outline
    if mask_out is not None:
        mo = mask_out[y0:y1, x0:x1]
        np.maximum(mo, a * alpha, out=mo)
    region = dst[y0:y1, x0:x1]
    region += (col - region) * (a * alpha)[..., None]
    return (y0, y1, x0, x1), best


def shaded_ellipse(dst, cx, cy, rx, ry, ang, base, shadow, outline=None, light=(-0.55, -0.65, 0.55),
                   bands=4, alpha=1.0, spec=0.35, rim=None, rim_amt=0.5, mask_out=None):
    R = max(rx, ry) + 1
    y0, y1, x0, x1 = bbox(cx, cy, R, R, shape=dst.shape)
    if y1 <= y0 or x1 <= x0 or min(rx, ry) < 0.5:
        return
    gx, gy = grid(y0, y1, x0, x1)
    c, s_ = np.cos(ang), np.sin(ang)
    dx, dy = gx - cx, gy - cy
    u = (dx * c + dy * s_) / rx
    v = (-dx * s_ + dy * c) / ry
    rr = u * u + v * v
    inside = rr <= 1
    if not inside.any():
        return
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    nx = u * c - v * s_
    ny = u * s_ + v * c
    L = np.array(light, np.float32); L /= np.linalg.norm(L)
    lam = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    val = np.floor((0.25 + 0.75 * lam) * bands + 0.5) / bands
    col = lerp(np.asarray(shadow, np.float32), np.asarray(base, np.float32), val[..., None])
    if spec:
        col += ((lam > 0.97) * spec)[..., None] * (1 - col)
    if rim is not None:
        f = np.clip(1 - nz, 0, 1) ** 2 * np.clip(-(nx * L[0] + ny * L[1]) + 0.3, 0, 1)
        col += np.asarray(rim) * (np.floor(f * 3) / 3)[..., None] * rim_amt
    if outline is not None and min(rx, ry) > 2.5:
        ring = inside & (rr > (1 - 1.5 / min(rx, ry)) ** 2)
        col[ring] = outline
    a = inside.astype(np.float32) * alpha
    reg = dst[y0:y1, x0:x1]
    reg += (col - reg) * a[..., None]
    if mask_out is not None:
        mo = mask_out[y0:y1, x0:x1]
        np.maximum(mo, a, out=mo)
