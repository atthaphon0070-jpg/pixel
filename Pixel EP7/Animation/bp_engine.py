"""BioPixel 2.0 render engine (reusable across episodes).

Smooth organic geometry is described with signed distance fields (SDFs) in
world space, shaded as soft 2.5D volumes (dome height profile -> normals ->
directional light) and then quantised onto hand-tuned colour ramps with
ordered dithering. Pixel art is the *rendering* aesthetic; the geometry
underneath stays continuous, so anatomy never shows seams or blocks.

Frames are rendered at 360x640 and upscaled x3 (nearest) to 1080x1920,
which keeps the pixel density identical in every shot.
"""
import numpy as np

W, H = 360, 640
SCALE = 3

BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   dtype=np.float32) + 0.5) / 16.0 - 0.5
DITHER = np.tile(BAYER4, (H // 4, W // 4))


def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def ramp(*cols):
    return np.stack([hexc(c) for c in cols])


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(x, a=0.0, b=1.0):
    return np.minimum(np.maximum(x, a), b)


def smooth(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = clamp(t)
    return t ** 3


def ease_io(t):
    t = clamp(t)
    return np.where(t < 0.5, 4 * t ** 3, 1 - (-2 * t + 2) ** 3 / 2) if isinstance(t, np.ndarray) else (
        4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2)


def seg(t, a, b):
    """0..1 progress of t through [a,b]."""
    return float(clamp((t - a) / (b - a)))


def back_out(t, s=1.7):
    t = clamp(t) - 1
    return t * t * ((s + 1) * t + s) + 1


# ----------------------------------------------------------------- SDFs ----
def sd_circle(X, Y, cx, cy, r):
    return np.hypot(X - cx, Y - cy) - r


def sd_ellipse(X, Y, cx, cy, rx, ry, ang=0.0):
    dx, dy = X - cx, Y - cy
    if ang:
        c, s = np.cos(ang), np.sin(ang)
        dx, dy = c * dx + s * dy, -s * dx + c * dy
    k = np.hypot(dx / rx, dy / ry)
    return (k - 1.0) * min(rx, ry)


def sd_capsule(X, Y, ax, ay, bx, by, ra, rb=None):
    if rb is None:
        rb = ra
    px, py = X - ax, Y - ay
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy + 1e-9
    h = clamp((px * vx + py * vy) / L2)
    return np.hypot(px - vx * h, py - vy * h) - (ra + (rb - ra) * h)


def sd_box(X, Y, cx, cy, hw, hh, r=0.0, ang=0.0):
    dx, dy = X - cx, Y - cy
    if ang:
        c, s = np.cos(ang), np.sin(ang)
        dx, dy = c * dx + s * dy, -s * dx + c * dy
    qx, qy = np.abs(dx) - hw + r, np.abs(dy) - hh + r
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def sd_tube(X, Y, pts, radii):
    d = None
    for i in range(len(pts) - 1):
        di = sd_capsule(X, Y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], radii[i], radii[i + 1])
        d = di if d is None else np.minimum(d, di)
    return d


def sd_ring(X, Y, cx, cy, r, w):
    return np.abs(np.hypot(X - cx, Y - cy) - r) - w


def smin(a, b, k):
    h = clamp(0.5 + 0.5 * (b - a) / k)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def bezier(p0, p1, p2, n=12):
    out = []
    for i in range(n + 1):
        t = i / n
        out.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                    (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]))
    return out


def rng(seed):
    return np.random.default_rng(seed)


# --------------------------------------------------------------- Camera ----
class Camera:
    def __init__(self, cx=0.0, cy=0.0, zoom=1.0, rot=0.0):
        self.cx, self.cy, self.zoom, self.rot = cx, cy, zoom, rot

    def world_grid(self, x0, y0, x1, y1):
        px = np.arange(x0, x1, dtype=np.float32) + 0.5 - W / 2
        py = np.arange(y0, y1, dtype=np.float32) + 0.5 - H / 2
        PX, PY = np.meshgrid(px, py)
        PX, PY = PX / self.zoom, PY / self.zoom
        if self.rot:
            c, s = np.cos(self.rot), np.sin(self.rot)
            PX, PY = c * PX - s * PY, s * PX + c * PY
        return PX + self.cx, PY + self.cy

    def to_screen(self, x, y):
        dx, dy = x - self.cx, y - self.cy
        if self.rot:
            c, s = np.cos(-self.rot), np.sin(-self.rot)
            dx, dy = c * dx - s * dy, s * dx + c * dy
        return dx * self.zoom + W / 2, dy * self.zoom + H / 2

    def pix_bbox(self, bb, margin=3):
        x0, y0, x1, y1 = bb
        xs, ys = [], []
        for (x, y) in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            sx, sy = self.to_screen(x, y)
            xs.append(sx)
            ys.append(sy)
        a = max(0, int(np.floor(min(xs))) - margin)
        b = max(0, int(np.floor(min(ys))) - margin)
        c = min(W, int(np.ceil(max(xs))) + margin)
        d = min(H, int(np.ceil(max(ys))) + margin)
        if c <= a or d <= b:
            return None
        return a, b, c, d


LIGHT = np.array([-0.45, -0.65, 0.62], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)


# --------------------------------------------------------------- Canvas ----
class Canvas:
    def __init__(self, cam, bg=(0, 0, 0)):
        self.cam = cam
        self.img = np.zeros((H, W, 3), np.float32)
        self.img[:] = np.asarray(bg, np.float32)
        self.glow = np.zeros((H, W, 3), np.float32)     # additive light, blurred in post
        self.light = LIGHT
        self.tint = None

    # gradient background (screen space)
    def vgrad(self, top, bottom):
        t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        self.img[:] = top * (1 - t) + bottom * t

    def region(self, bb):
        pb = self.cam.pix_bbox(bb)
        if pb is None:
            return None
        x0, y0, x1, y1 = pb
        X, Y = self.cam.world_grid(x0, y0, x1, y1)
        return pb, X, Y

    def shape(self, fn, bb, rmp, depth=None, outline=True, alpha=1.0, light=None,
              dither=0.55, amb=0.32, rim=None, spec=0.0, line_col=None, fill_only=False,
              hmap=None):
        """Draw a shaded volume. fn(X,Y)->sdf (world units)."""
        r = self.region(bb)
        if r is None:
            return None
        (x0, y0, x1, y1), X, Y = r
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        d = fn(X, Y)
        mask = d < 0
        if not mask.any():
            return None
        z = self.cam.zoom
        if depth is None:
            depth = max(4.0, min(bb[2] - bb[0], bb[3] - bb[1]) * 0.35)
        t = clamp(-d / depth)
        h = np.sqrt(1 - (1 - t) ** 2) * depth
        if hmap is not None:
            h = h + hmap(X, Y)
        gy, gx = np.gradient(h)
        gx *= z
        gy *= z
        if self.cam.rot:
            c, s = np.cos(self.cam.rot), np.sin(self.cam.rot)
            gx, gy = c * gx + s * gy, -s * gx + c * gy
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        L = self.light if light is None else light
        diff = clamp(n @ L)
        s = amb + (1 - amb) * diff
        if spec:
            hv = L + np.array([0, 0, 1.0], np.float32)
            hv /= np.linalg.norm(hv)
            s = s + spec * clamp(n @ hv) ** 24
        nr = len(rmp)
        idx = clamp(s, 0, 0.999) * nr + DITHER[y0:y1, x0:x1] * dither
        idx = np.clip(idx.astype(np.int32), 0, nr - 1)
        col = rmp[idx]
        if rim is not None:
            rimf = clamp(1 - n[..., 2] * 1.6) * clamp(-(n[..., 0] * L[0] + n[..., 1] * L[1]) * 2)
            col = np.where((rimf > 0.35)[..., None], col * 0.55 + rim * 0.45, col)
        if outline:
            er = mask.copy()
            er[1:, :] &= mask[:-1, :]
            er[:-1, :] &= mask[1:, :]
            er[:, 1:] &= mask[:, :-1]
            er[:, :-1] &= mask[:, 1:]
            edge = mask & ~er
            lc = rmp[0] * 0.55 if line_col is None else line_col
            col = np.where(edge[..., None], lc, col)
        self._put(x0, y0, x1, y1, mask, col, alpha)
        return mask

    def flat(self, fn, bb, color, alpha=1.0, outline=None, dither_alpha=False):
        r = self.region(bb)
        if r is None:
            return None
        (x0, y0, x1, y1), X, Y = r
        d = fn(X, Y)
        mask = d < 0
        if not mask.any():
            return None
        col = np.broadcast_to(np.asarray(color, np.float32), mask.shape + (3,)).copy()
        if outline is not None:
            er = mask.copy()
            er[1:, :] &= mask[:-1, :]
            er[:-1, :] &= mask[1:, :]
            er[:, 1:] &= mask[:, :-1]
            er[:, :-1] &= mask[:, 1:]
            col = np.where((mask & ~er)[..., None], np.asarray(outline, np.float32), col)
        if dither_alpha and alpha < 1:
            mask = mask & (DITHER[y0:y1, x0:x1] + 0.5 < alpha)
            alpha = 1.0
        self._put(x0, y0, x1, y1, mask, col, alpha)
        return mask

    def soft(self, fn, bb, color, alpha=1.0, feather=6.0, glow=False):
        """Soft-edged (non-pixel) light/shadow element. Goes to glow buffer if glow."""
        r = self.region(bb)
        if r is None:
            return
        (x0, y0, x1, y1), X, Y = r
        d = fn(X, Y)
        a = clamp(-d / feather + 0.5) * alpha
        col = np.asarray(color, np.float32)
        if glow:
            self.glow[y0:y1, x0:x1] += a[..., None] * col
        else:
            sub = self.img[y0:y1, x0:x1]
            sub[:] = sub * (1 - a[..., None]) + col * a[..., None]

    def _put(self, x0, y0, x1, y1, mask, col, alpha):
        sub = self.img[y0:y1, x0:x1]
        if alpha >= 1:
            sub[mask] = col[mask]
        else:
            sub[mask] = sub[mask] * (1 - alpha) + col[mask] * alpha

    def screen_fill(self, color, alpha):
        self.img[:] = self.img * (1 - alpha) + np.asarray(color, np.float32) * alpha

    def finish(self, bloom=0.6, vignette=0.35, grade=None):
        from PIL import Image, ImageFilter
        img = np.clip(self.img, 0, 1)
        lum = img @ np.array([0.3, 0.55, 0.15], np.float32)
        bright = img * clamp((lum - 0.68) / 0.32)[..., None]
        src = bright * bloom + self.glow
        if src.max() > 0:
            im = Image.fromarray((np.clip(src, 0, 4) / 4 * 255).astype(np.uint8))
            g1 = np.asarray(im.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255 * 4
            g2 = np.asarray(im.filter(ImageFilter.GaussianBlur(10)), np.float32) / 255 * 4
            glow = g1 * 0.6 + g2 * 0.7
        else:
            glow = None
        if vignette:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            v = ((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.7)) ** 2
            img = img * (1 - vignette * clamp(v))[..., None]
        if grade is not None:
            img = grade(img)
        return np.clip(img, 0, 1), glow


def compose_full(base, glow):
    """Upscale low-res base (nearest) and glow (smooth) to 1080x1920 uint8."""
    from PIL import Image
    b = (base * 255 + 0.5).astype(np.uint8)
    big = np.asarray(Image.fromarray(b).resize((W * SCALE, H * SCALE), Image.NEAREST), np.float32)
    if glow is not None:
        g = Image.fromarray((np.clip(glow, 0, 1) * 255).astype(np.uint8)).resize(
            (W * SCALE, H * SCALE), Image.BILINEAR)
        g = np.asarray(g, np.float32)
        big = 255 - (255 - big) * (255 - g) / 255          # screen blend
    return np.clip(big, 0, 255).astype(np.uint8)
