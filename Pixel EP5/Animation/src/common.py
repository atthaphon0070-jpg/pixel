"""Shared helpers: easing, keyframes, noise, pixel-art palette + dithering."""
import numpy as np

# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return np.minimum(np.maximum(x, a), b)


def sstep(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def ease_in(t):
    t = clamp(t)
    return t * t * t


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_io(t):
    t = clamp(t)
    return np.where(t < 0.5, 4 * t ** 3, 1 - (-2 * t + 2) ** 3 / 2) if isinstance(t, np.ndarray) else (
        4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2)


def lerp(a, b, t):
    return a + (b - a) * t


def keyframes(t, keys, ease=None):
    """keys: list of (time, value or tuple). Smooth (ease-in-out) between keys."""
    ease = ease or ease_io
    if t <= keys[0][0]:
        return np.array(keys[0][1], dtype=float)
    for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
        if t <= t1:
            u = ease((t - t0) / max(t1 - t0, 1e-6))
            return np.array(v0, dtype=float) * (1 - u) + np.array(v1, dtype=float) * u
    return np.array(keys[-1][1], dtype=float)


def pulse(t, t0, dur):
    """1 at t0 decaying to 0 over dur (exponential-ish)."""
    if t < t0:
        return 0.0
    x = (t - t0) / dur
    return float(np.exp(-4 * x)) if x < 2 else 0.0


# ---------------------------------------------------------------- noise
def _hash(ix, iy, seed=0):
    h = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def vnoise(x, y, seed=0):
    """Smooth value noise in [0,1]; x, y float arrays."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3 - 2 * fx)
    uy = fy * fy * (3 - 2 * fy)
    a = _hash(ix, iy, seed)
    b = _hash(ix + 1, iy, seed)
    c = _hash(ix, iy + 1, seed)
    d = _hash(ix + 1, iy + 1, seed)
    return (a * (1 - ux) + b * ux) * (1 - uy) + (c * (1 - ux) + d * ux) * uy


def fbm(x, y, octaves=4, seed=0):
    s = 0.0
    amp = 0.5
    tot = 0.0
    for o in range(octaves):
        s = s + amp * vnoise(x, y, seed + o * 17)
        tot += amp
        x = x * 2.03 + 11.7
        y = y * 2.03 - 5.3
        amp *= 0.5
    return s / tot


def noise3(x, y, z, seed=0):
    """Cheap 3D-ish noise by mixing 2D slices."""
    return 0.5 * (vnoise(x + z * 0.71, y - z * 0.37, seed) + vnoise(z + y * 0.53, x - y * 0.29, seed + 5))


# ---------------------------------------------------------------- pixel art
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0


def bayer(h, w):
    return np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]


def hexpal(*hx):
    return np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hx], dtype=float) / 255.0


def ramp(pal, v, dither=None, amount=1.0):
    """Map scalar field v in [0,1] onto a palette ramp with ordered dithering."""
    n = len(pal)
    x = clamp(v) * (n - 1)
    if dither is not None:
        x = x + (dither - 0.5) * amount
    idx = np.clip(np.round(x), 0, n - 1).astype(int)
    return pal[idx]


def posterize(img, levels=24, dither=None):
    """Global colour quantisation with ordered dither -> cohesive pixel look."""
    h, w = img.shape[:2]
    d = bayer(h, w)[..., None] if dither is None else dither[..., None]
    q = np.floor(clamp(img) * (levels - 1) + d) / (levels - 1)
    return clamp(q)


def to_u8(img):
    return (clamp(img) * 255 + 0.5).astype(np.uint8)


def blur(img, r):
    """Fast box blur (separable, 2 passes ~ gaussian)."""
    if r < 1:
        return img
    r = int(r)
    out = img.astype(np.float32)
    for _ in range(2):
        for ax in (0, 1):
            c = np.cumsum(np.pad(out, [(r + 1, r) if a == ax else (0, 0) for a in range(out.ndim)], mode='edge'), axis=ax)
            n = out.shape[ax]
            sl_hi = [slice(None)] * out.ndim
            sl_lo = [slice(None)] * out.ndim
            sl_hi[ax] = slice(2 * r + 1, 2 * r + 1 + n)
            sl_lo[ax] = slice(0, n)
            out = (c[tuple(sl_hi)] - c[tuple(sl_lo)]) / (2 * r + 1)
    return out


def vignette(h, w, strength=0.45, power=2.2):
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - w / 2) / (w / 2)
    dy = (yy - h / 2) / (h / 2)
    r = np.sqrt(dx * dx * 1.0 + dy * dy * 0.75)
    return 1 - strength * clamp(r) ** power
