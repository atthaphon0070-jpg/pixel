"""BioPixel 2.0 rendering engine.

Everything is drawn procedurally onto a 360x640 low-resolution canvas with a
camera (pan / zoom / roll / shake), then glow, ordered dithering and a x3
nearest-neighbour upscale give crisp, intentional pixel clusters.
Shapes are built from smooth organic geometry (bezier curves, wobbling
blobs); pixel art is only the rendering aesthetic.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from timeline import LW, LH

TAU = math.tau


# ----------------------------------------------------------------- utilities
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_in_out(t):
    t = clamp(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out(t, p=3):
    t = clamp(t)
    return 1 - (1 - t) ** p


def ease_in(t, p=3):
    t = clamp(t)
    return t ** p


def ease_out_back(t, s=1.70158):
    t = clamp(t)
    return 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2


def seg(t, a, b):
    """0..1 progress of t inside [a, b]."""
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def bezier(p0, p1, p2, p3, n=40):
    pts = []
    for i in range(n + 1):
        t = i / n
        a = (1 - t) ** 3
        b = 3 * (1 - t) ** 2 * t
        c = 3 * (1 - t) * t * t
        d = t ** 3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                    a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def path_point(pts, u):
    """Point and tangent at arc-length fraction u along a polyline."""
    if u <= 0:
        u = 0.0
    if u >= 1:
        u = 1.0
    d = [0.0]
    for i in range(1, len(pts)):
        d.append(d[-1] + math.dist(pts[i - 1], pts[i]))
    L = d[-1] * u
    for i in range(1, len(pts)):
        if d[i] >= L:
            f = (L - d[i - 1]) / max(1e-6, d[i] - d[i - 1])
            x = lerp(pts[i - 1][0], pts[i][0], f)
            y = lerp(pts[i - 1][1], pts[i][1], f)
            ang = math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0])
            return x, y, ang
    return pts[-1][0], pts[-1][1], 0.0


def sub_path(pts, u0, u1, n=24):
    return [path_point(pts, lerp(u0, u1, i / n))[:2] for i in range(n + 1)]


# ----------------------------------------------------------------- noise
def _value_noise(size, cells, rng):
    g = rng.random((cells, cells)).astype(np.float32)
    x = np.arange(size) * cells / size
    i0 = np.floor(x).astype(int) % cells
    i1 = (i0 + 1) % cells
    f = x - np.floor(x)
    f = f * f * (3 - 2 * f)
    a = g[i0][:, i0] * (1 - f)[None, :] + g[i0][:, i1] * f[None, :]
    b = g[i1][:, i0] * (1 - f)[None, :] + g[i1][:, i1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def fbm(size=256, octaves=5, seed=0, base=4):
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * _value_noise(size, base * 2 ** o, rng)
        tot += amp
        amp *= 0.5
    out /= tot
    out = (out - out.min()) / (out.max() - out.min() + 1e-6)
    return out


def cells_tex(size=256, n=40, seed=0):
    """Tileable Worley-like cell texture (distance to nearest feature)."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2)) * size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d1 = np.full((size, size), 1e9, np.float32)
    d2 = np.full((size, size), 1e9, np.float32)
    for px, py in pts:
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                d = np.hypot(xx - px - ox, yy - py - oy)
                d2 = np.where(d < d1, d1, np.minimum(d2, d))
                d1 = np.minimum(d1, d)
    edge = d2 - d1
    return d1 / d1.max(), edge / edge.max()


BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   np.float32) + 0.5) / 16.0
BAYER = np.tile(BAYER4, (LH // 4, LW // 4))


def ramp(colors, v):
    """Map array v in [0,1] through a list of colours with ordered dithering."""
    cols = np.array(colors, np.float32)
    n = len(cols) - 1
    vv = np.clip(v, 0, 1) * n
    if vv.shape == BAYER.shape:
        vv = vv + (BAYER - 0.5) * 0.9
    idx = np.clip(np.floor(vv + 0.5), 0, n).astype(int)
    return cols[idx]


# ----------------------------------------------------------------- camera
class Cam:
    def __init__(self, x=0.0, y=0.0, z=1.0, rot=0.0, sx=0.0, sy=0.0):
        self.x, self.y, self.z, self.rot, self.sx, self.sy = x, y, z, rot, sx, sy

    def w2s(self, px, py):
        dx, dy = (px - self.x) * self.z, (py - self.y) * self.z
        c, s = math.cos(self.rot), math.sin(self.rot)
        return (dx * c - dy * s + LW / 2 + self.sx, dx * s + dy * c + LH / 2 + self.sy)

    def grid(self, parallax=1.0):
        """World coordinates of every screen pixel (for texture sampling)."""
        yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
        dx = xx - LW / 2 - self.sx
        dy = yy - LH / 2 - self.sy
        c, s = math.cos(-self.rot), math.sin(-self.rot)
        rx = dx * c - dy * s
        ry = dx * s + dy * c
        z = 1.0 + (self.z - 1.0) * parallax
        return rx / z + self.x * parallax, ry / z + self.y * parallax


# ----------------------------------------------------------------- painter
class Painter:
    def __init__(self, cam=None, bg=(0, 0, 0)):
        self.cam = cam or Cam()
        self.img = Image.new("RGB", (LW, LH), bg)
        self.d = ImageDraw.Draw(self.img)
        self.glow_img = Image.new("RGB", (LW, LH), (0, 0, 0))
        self.gd = ImageDraw.Draw(self.glow_img)
        self.glows = []
        self.labels = []          # (text, x, y, alpha, size, color) in low-res coords

    # -- conversions
    def S(self, x, y):
        return self.cam.w2s(x, y)

    def L(self, r):
        return r * self.cam.z

    def set_array(self, arr):
        self.img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        self.d = ImageDraw.Draw(self.img)

    def array(self):
        return np.asarray(self.img).astype(np.float32)

    # -- primitives (world coords)
    def circle(self, x, y, r, fill, outline=None, ow=1, glow=None):
        sx, sy = self.S(x, y)
        R = self.L(r)
        if R < 0.5 or sx + R < -4 or sx - R > LW + 4 or sy + R < -4 or sy - R > LH + 4:
            return
        box = [sx - R, sy - R, sx + R, sy + R]
        if outline is not None:
            o = ow
            self.d.ellipse([box[0] - o, box[1] - o, box[2] + o, box[3] + o], fill=outline)
        self.d.ellipse(box, fill=fill)

    def ellipse(self, x, y, rx, ry, ang, fill, outline=None, ow=1, n=None, target=None):
        pts = self.ellipse_pts(x, y, rx, ry, ang, n)
        self.poly(pts, fill, outline, ow, screen=True, target=target)

    def ellipse_pts(self, x, y, rx, ry, ang, n=None):
        R = self.L(max(rx, ry))
        n = n or int(clamp(R * 1.2, 12, 72))
        c, s = math.cos(ang), math.sin(ang)
        out = []
        for i in range(n):
            a = TAU * i / n
            u, v = math.cos(a) * rx, math.sin(a) * ry
            out.append(self.S(x + u * c - v * s, y + u * s + v * c))
        return out

    def poly(self, pts, fill, outline=None, ow=1, screen=False, target=None):
        sp = pts if screen else [self.S(*p) for p in pts]
        if len(sp) < 3:
            return
        xs = [p[0] for p in sp]
        ys = [p[1] for p in sp]
        if max(xs) < -4 or min(xs) > LW + 4 or max(ys) < -4 or min(ys) > LH + 4:
            return
        d = target or self.d
        if outline is not None and ow > 0:
            d.polygon(sp, fill=outline)
            # inset by drawing fill shrunk toward centroid
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            sz = max(max(xs) - min(xs), max(ys) - min(ys), 1)
            k = max(0.0, 1 - 2 * ow / sz)
            sp = [(cx + (p[0] - cx) * k, cy + (p[1] - cy) * k) for p in sp]
        d.polygon(sp, fill=fill)

    def line(self, pts, w, fill, screen=False, target=None):
        sp = pts if screen else [self.S(*p) for p in pts]
        W = max(1, int(round(self.L(w) if not screen else w)))
        d = target or self.d
        d.line(sp, fill=fill, width=W, joint="curve")
        if W > 3:
            r = W / 2
            for p in (sp[0], sp[-1]):
                d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=fill)

    def tube(self, pts, w, fill, outline, highlight=None, shadow=None):
        self.line(pts, w + 2.0 / max(self.cam.z, 0.3), outline)
        if shadow is not None:
            off = [(x + w * 0.12, y + w * 0.12) for x, y in pts]
            self.line(off, w * 0.85, shadow)
            self.line([(x - w * 0.06, y - w * 0.06) for x, y in pts], w * 0.8, fill)
        else:
            self.line(pts, w, fill)
        if highlight is not None:
            hp = [(x - w * 0.18, y - w * 0.2) for x, y in pts]
            self.line(hp, max(w * 0.22, 1 / max(self.cam.z, 0.3)), highlight)

    def glow(self, x, y, r, color, k=1.0):
        sx, sy = self.S(x, y)
        R = self.L(r)
        if R < 0.8 or k <= 0 or sx + R < 0 or sx - R > LW or sy + R < 0 or sy - R > LH:
            return
        self.glows.append((sx, sy, R, color, k))

    def glow_line(self, pts, w, color, k=1.0):
        sp = [self.S(*q) for q in pts]
        R = max(self.L(w), 1.0)
        for i in range(len(sp) - 1):
            a, b = sp[i], sp[i + 1]
            n = max(1, int(math.dist(a, b) / (R * 0.5)))
            for j in range(n):
                f = j / n
                x, y = lerp(a[0], b[0], f), lerp(a[1], b[1], f)
                if -R < x < LW + R and -R < y < LH + R:
                    self.glows.append((x, y, R, color, k * 0.45))

    def label(self, text, x, y, alpha=1.0, size=40, color=(255, 246, 228), world=False):
        if alpha <= 0.01:
            return
        if world:
            x, y = self.S(x, y)
        self.labels.append((text, x, y, alpha, size, color))

    # -- finish
    def finish(self, glow_blur=5, vignette=0.35, levels=24, grade=None):
        base = np.asarray(self.img).astype(np.float32)
        acc = np.zeros((LH, LW, 3), np.float32)
        for sx, sy, R, col, k in self.glows:
            x0, x1 = max(0, int(sx - R)), min(LW, int(sx + R) + 1)
            y0, y1 = max(0, int(sy - R)), min(LH, int(sy + R) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d2 = ((xx - sx) ** 2 + (yy - sy) ** 2) / (R * R)
            f = np.clip(1 - d2, 0, 1) ** 2 * k
            acc[y0:y1, x0:x1] += f[..., None] * np.array(col, np.float32)
        out = base + acc * 0.9 + np.asarray(self.glow_img).astype(np.float32)
        if grade is not None:
            out = out * np.array(grade[0], np.float32) + np.array(grade[1], np.float32)
        if vignette:
            yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
            d = ((xx / LW - 0.5) ** 2 * 1.6 + (yy / LH - 0.5) ** 2) * 2.2
            out *= (1 - vignette * np.clip(d, 0, 1) ** 1.6)[..., None]
        step = 255.0 / levels
        out = np.floor(np.clip(out, 0, 255) / step + BAYER[..., None] * 0.85) * step
        return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- palettes
RBC = dict(out=hexc("4a0712"), dark=hexc("8e1023"), body=hexc("c8243a"),
           light=hexc("e8505a"), dimple=hexc("a3182d"), dimple_l=hexc("f07a78"),
           spec=hexc("ffc8b4"))
RBC_VEIN = dict(out=hexc("3a0a1c"), dark=hexc("6e1230"), body=hexc("9e2442"),
                light=hexc("c04a5e"), dimple=hexc("801a36"), dimple_l=hexc("d07484"),
                spec=hexc("f2c0c4"))
EYE_W = hexc("fff6ee")
EYE_K = hexc("1c0a14")
INK = hexc("2a0812")


# ----------------------------------------------------------------- faces
def face(p, x, y, r, rot, sq, e):
    """Draw a cartoon face. e: dict(open, pupil, look, brow, brow_y, mouth, blush, sweat, spin_eyes, sep, eye)."""
    c, s = math.cos(rot), math.sin(rot)

    def W(u, v):
        v = v * sq
        return x + (u * c - v * s) * r, y + (u * s + v * c) * r

    eye_r = e.get("eye", 0.27)
    sep = e.get("sep", 0.33)
    ey = e.get("ey", -0.12)
    op = e.get("open", 1.0)
    look = e.get("look", (0.0, 0.0))
    for side in (-1, 1):
        ex, eyy = W(side * sep, ey)
        if e.get("closed"):
            # happy closed arc ^ ^
            pts = [W(side * sep + k * eye_r * 0.9, ey + 0.02 - eye_r * 0.55 * (1 - k * k)) for k in np.linspace(-1, 1, 7)]
            p.line(pts, max(0.11 * r, 0.6), INK)
            continue
        ry = eye_r * op
        p.ellipse(ex, eyy, eye_r * r * 1.0, max(ry * r * sq, 0.4), rot, EYE_W, outline=INK, ow=1)
        if op > 0.25:
            pr = eye_r * e.get("pupil", 0.55)
            if e.get("spin_eyes"):
                a = e["spin_eyes"] * side
                px, py = W(side * sep + math.cos(a) * eye_r * 0.35, ey + math.sin(a) * eye_r * 0.35)
            else:
                px, py = W(side * sep + look[0] * eye_r * 0.4, ey + look[1] * eye_r * 0.4 * op)
            p.circle(px, py, pr * r * min(1, op), EYE_K)
            hx, hy = W(side * sep - eye_r * 0.22, ey - eye_r * 0.3 * op)
            p.circle(hx, hy, max(pr * r * 0.32, 0.45), EYE_W)
        if "brow" in e:
            b = e["brow"] * side       # positive = worried (inner up)
            by = ey - eye_r * min(op, 1.1) - 0.07 - e.get("brow_y", 0.0)
            a1 = W(side * sep - side * eye_r * 0.9, by + b * 0.12)
            a2 = W(side * sep + side * eye_r * 0.9, by - b * 0.12)
            p.line([a1, a2], max(0.09 * r, 0.6), INK)
    m = e.get("mouth", "smile")
    my = e.get("my", 0.3)
    mw = e.get("mw", 0.22)
    if m == "smile":
        pts = [W(k * mw, my + 0.1 * (1 - k * k)) for k in np.linspace(-1, 1, 7)]
        p.line(pts, max(0.08 * r, 0.6), INK)
    elif m == "grin":
        pts = [W(k * mw * 1.3, my - 0.02 + 0.2 * (1 - k * k)) for k in np.linspace(-1, 1, 9)]
        p.poly(pts, hexc("5a0a1c"), outline=INK, ow=1)
    elif m == "o":
        mx, mmy = W(0, my + 0.05)
        p.ellipse(mx, mmy, mw * 0.55 * r, mw * 0.75 * r * sq, rot, hexc("4a0816"), outline=INK, ow=1)
    elif m == "flat":
        p.line([W(-mw * 0.7, my + 0.05), W(mw * 0.7, my + 0.05)], max(0.08 * r, 0.6), INK)
    elif m == "wavy":
        pts = [W(k * mw, my + 0.05 + 0.05 * math.sin(k * 7)) for k in np.linspace(-1, 1, 9)]
        p.line(pts, max(0.07 * r, 0.6), INK)
    elif m == "frown":
        pts = [W(k * mw, my + 0.1 - 0.08 * (1 - k * k)) for k in np.linspace(-1, 1, 7)]
        p.line(pts, max(0.08 * r, 0.6), INK)
    if e.get("blush"):
        for side in (-1, 1):
            bx, by = W(side * (sep + 0.12), my - 0.02)
            p.ellipse(bx, by, 0.1 * r, 0.05 * r * sq, rot, hexc("ff8a8a"))
    if e.get("sweat"):
        sx_, sy_ = W(sep + 0.42, ey - 0.25)
        p.poly([(sx_, sy_ - 0.16 * r), (sx_ + 0.08 * r, sy_), (sx_, sy_ + 0.06 * r), (sx_ - 0.08 * r, sy_)],
               hexc("bfeaff"), outline=hexc("3a6a8a"), ow=1)


# ----------------------------------------------------------------- characters
# Personality presets for the three hero red blood cells
LEADER, NERVOUS, CLUMSY = "leader", "nervous", "clumsy"

EXPR = {
    "leader_calm": dict(open=0.85, pupil=0.55, brow=-0.15, mouth="smile"),
    "leader_excited": dict(open=1.05, pupil=0.5, brow=-0.35, brow_y=0.04, mouth="grin"),
    "leader_curious": dict(open=0.95, pupil=0.5, brow=0.2, brow_y=0.03, mouth="smile", look=(0.6, -0.2)),
    "nervous_calm": dict(open=1.0, pupil=0.4, brow=0.35, mouth="wavy", eye=0.31),
    "nervous_shock": dict(open=1.35, pupil=0.28, brow=0.6, brow_y=0.12, mouth="o", eye=0.34, sweat=True),
    "nervous_worried": dict(open=1.15, pupil=0.33, brow=0.55, brow_y=0.06, mouth="wavy", eye=0.33, sweat=True),
    "nervous_relief": dict(closed=True, brow=0.2, mouth="smile", eye=0.3),
    "clumsy_calm": dict(open=0.75, pupil=0.6, brow=0.0, mouth="smile", look=(-0.4, 0.3)),
    "clumsy_dizzy": dict(open=1.0, pupil=0.45, brow=0.3, mouth="wavy", spin_eyes=1.0),
    "clumsy_oops": dict(open=1.15, pupil=0.45, brow=0.45, brow_y=0.05, mouth="o", blush=True),
    "happy": dict(closed=True, mouth="grin", blush=True),
    "plain_happy": dict(open=0.9, pupil=0.55, mouth="smile"),
    "plain_surprise": dict(open=1.25, pupil=0.4, brow=0.3, brow_y=0.08, mouth="o"),
}


def draw_rbc(p, x, y, r, spin=0.0, tilt=0.0, expr=None, pal=RBC, squash=1.0):
    """Biconcave red blood cell (no nucleus). tilt rotates the disc toward edge-on."""
    sq = max(0.28, abs(math.cos(tilt))) * squash
    rx, ry = r, r * sq
    # shadow/outline
    p.ellipse(x, y, rx + 0.9 / p.cam.z, ry + 0.9 / p.cam.z, spin, pal["out"])
    p.ellipse(x, y, rx, ry, spin, pal["dark"])
    c, s = math.cos(spin), math.sin(spin)

    def off(u, v):
        return x + (u * c - v * s * sq), y + (u * s + v * c * sq)

    bx, by = off(-0.06 * r, -0.08 * r)
    p.ellipse(bx, by, rx * 0.9, ry * 0.88, spin, pal["body"])
    lx, ly = off(-0.2 * r, -0.26 * r)
    p.ellipse(lx, ly, rx * 0.5, ry * 0.32, spin - 0.3, pal["light"])
    # central concavity (biconcave dimple)
    if sq > 0.4:
        p.ellipse(x, y, rx * 0.5, ry * 0.5, spin, pal["dimple"])
        dx, dy = off(0.08 * r, 0.1 * r)
        p.ellipse(dx, dy, rx * 0.34, ry * 0.3, spin, pal["dimple_l"])
        p.ellipse(x - 0.0, y, rx * 0.36, ry * 0.36, spin, pal["dimple"])
    sx_, sy_ = off(-0.52 * r, -0.5 * r)
    p.circle(sx_, sy_, max(r * 0.09, 0.5), pal["spec"])
    if expr is not None and sq > 0.45 and r * p.cam.z > 5:
        e = EXPR[expr] if isinstance(expr, str) else expr
        face(p, x, y, r, spin, sq, e)


def draw_rbc_simple(p, x, y, r, spin=0.0, tilt=0.0, pal=RBC):
    """Cheap crowd cell (instanced population)."""
    sq = max(0.28, abs(math.cos(tilt)))
    R = r * p.cam.z
    if R < 2.2:
        p.circle(x, y, max(r, 0.6 / p.cam.z), pal["body"], outline=pal["out"] if R > 1.2 else None)
        return
    p.ellipse(x, y, r + 0.8 / p.cam.z, r * sq + 0.8 / p.cam.z, spin, pal["out"])
    p.ellipse(x, y, r, r * sq, spin, pal["body"])
    if sq > 0.4 and R > 3:
        p.ellipse(x, y, r * 0.48, r * sq * 0.48, spin, pal["dimple"])
        c, s = math.cos(spin), math.sin(spin)
        p.ellipse(x - 0.35 * r * c + 0.3 * r * s * sq, y - 0.35 * r * s - 0.3 * r * c * sq,
                  r * 0.32, r * sq * 0.2, spin, pal["light"])


SPONGE = dict(out=hexc("6a1c2e"), dark=hexc("c45a6a"), body=hexc("f08f90"),
              light=hexc("ffc2b6"), trab=hexc("e57d82"), pore_empty=hexc("b34f63"),
              pore_shadow=hexc("8a3247"), blood=hexc("b8162e"), blood_l=hexc("e44a52"))

# porous internal network, positions in unit ellipse (face area kept clear)
_rng = np.random.default_rng(7)
SPONGE_PORES = []
for _ in range(4000):
    if len(SPONGE_PORES) >= 24:
        break
    u, v = _rng.uniform(-0.95, 0.95), _rng.uniform(-0.9, 0.9)
    if u * u + v * v > 0.8:
        continue
    if abs(u) < 0.62 and -0.62 < v < 0.38:
        continue
    if all(math.hypot(u - a, v - b) > 0.2 for a, b, _ in SPONGE_PORES):
        SPONGE_PORES.append((u, v, _rng.uniform(0.75, 1.2)))

SPONGE_EXPR = {
    "relaxed": dict(open=0.55, pupil=0.6, mouth="smile", eye=0.2, sep=0.26, ey=-0.18, my=0.12, mw=0.15),
    "surprised": dict(open=1.25, pupil=0.4, mouth="o", eye=0.22, sep=0.27, ey=-0.2, my=0.15, mw=0.14, brow=0.35, brow_y=0.06),
    "expanded": dict(open=1.15, pupil=0.5, mouth="grin", eye=0.21, sep=0.27, ey=-0.2, my=0.1, mw=0.13, brow=-0.2, brow_y=0.05, blush=True),
    "uhoh": dict(open=1.1, pupil=0.38, mouth="wavy", eye=0.21, sep=0.27, ey=-0.2, my=0.13, mw=0.14, brow=0.45, brow_y=0.05, sweat=True),
    "relief": dict(closed=True, mouth="smile", eye=0.2, sep=0.26, ey=-0.16, my=0.12, mw=0.16, blush=True),
}


def draw_sponge(p, x, y, size, e=0.0, expr="relaxed", t=0.0, breathe=0.0, look=(0, 0)):
    """Friendly expandable sponge-like tissue (analogy for erectile tissue).
    e: 0 resting -> 1 expanded (blood-filled spaces grow, shape firms up)."""
    k = 1 + 0.22 * e + breathe
    rx, ry = size * 1.3 * k, size * 0.82 * (1 + 0.2 * e + breathe)
    wob = 0.06 * (1 - e) + 0.012
    n = 64

    def outline(scale, ox=0.0, oy=0.0):
        pts = []
        for i in range(n):
            a = TAU * i / n
            w = 1 + wob * (math.sin(3 * a + t * 1.7) * 0.6 + math.sin(5 * a - t * 1.1) * 0.4)
            # cushion shape: slightly flattened bottom
            yy = math.sin(a)
            yy = yy if yy < 0 else yy * 0.9
            pts.append((x + ox + math.cos(a) * rx * w * scale, y + oy + yy * ry * w * scale))
        return pts

    p.poly(outline(1.0, 0, 0), SPONGE["out"], screen=False)
    p.poly(outline(0.97, 0, 0), SPONGE["dark"])
    p.poly(outline(0.9, -rx * 0.03, -ry * 0.07), SPONGE["body"])
    p.poly(outline(0.55, -rx * 0.22, -ry * 0.36), mix(SPONGE["body"], SPONGE["light"], 0.55))
    # internal porous network: trabeculae thin as spaces fill with blood
    for i, (u, v, s) in enumerate(SPONGE_PORES):
        px, py = x + u * rx * 0.86, y + v * ry * 0.82
        pr = size * 0.085 * s * (0.75 + 0.85 * e)
        p.circle(px, py, pr * 1.18, SPONGE["trab"])
        col = mix(SPONGE["pore_empty"], SPONGE["blood"], smooth(e * 1.4))
        p.ellipse(px, py, pr, pr * (0.8 + 0.2 * e), 0.3 * i, col, outline=SPONGE["pore_shadow"], ow=1)
        if e > 0.15:
            p.circle(px - pr * 0.35, py - pr * 0.35, pr * 0.28, mix(col, SPONGE["blood_l"], smooth(e)))
    ex = dict(SPONGE_EXPR[expr])
    ex["look"] = look
    face(p, x, y - ry * 0.05, ry * 1.15, 0.0, 1.0, ex)
    # rim light
    rim = outline(0.985, 0, 0)
    p.line(rim[n * 5 // 8: n * 7 // 8], 0.9 / p.cam.z, SPONGE["light"])


NERVE = dict(out=hexc("3d2410"), body=hexc("e0b060"), light=hexc("ffe6a0"),
             myelin=hexc("f2dcb0"), node=hexc("b0803a"), shadow=hexc("a8743a"))
GOLD = hexc("ffc840")
GOLD_GLOW = hexc("ffb020")
CYAN = hexc("40e8ff")
CYAN_GLOW = hexc("20b8ff")


def draw_nerve(p, pts, w, myelin=True, glow_k=0.0):
    p.tube(pts, w, NERVE["body"], NERVE["out"], highlight=NERVE["light"], shadow=NERVE["shadow"])
    if myelin and w * p.cam.z > 3:
        # myelin sheath segments with nodes
        L = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        nseg = max(2, int(L / (w * 3.2)))
        for i in range(nseg):
            u0, u1 = (i + 0.12) / nseg, (i + 0.88) / nseg
            sp = sub_path(pts, u0, u1, 6)
            p.line(sp, w * 0.62, NERVE["myelin"])
            p.line([(a - w * 0.12, b - w * 0.14) for a, b in sp], w * 0.18, hexc("fff4dc"))
    if glow_k > 0:
        p.glow_line(pts, w * 1.6, GOLD_GLOW, 0.25 * glow_k)


def draw_pulse(p, pts, u, size, trail=0.18, k=1.0, color=GOLD, gcol=GOLD_GLOW):
    """Golden electrical signal travelling along a path."""
    if u < -0.05 or u > 1.05:
        return
    for j in range(8):
        uu = u - trail * j / 8
        if 0 <= uu <= 1:
            x, y, _ = path_point(pts, uu)
            f = 1 - j / 8
            p.glow(x, y, size * (1.4 + f), gcol, 0.55 * f * k)
            p.circle(x, y, size * 0.5 * f + 0.4, mix(color, (255, 255, 255), 0.3 * f))
    x, y, _ = path_point(pts, clamp(u))
    p.glow(x, y, size * 3.2, gcol, 0.9 * k)
    p.circle(x, y, size * 0.85, (255, 252, 220))


def draw_neuron(p, x, y, r, t, expr="plain_happy", k_glow=0.0, axon_dir=0.0, dend_seed=3):
    """Sensory / autonomic neuron character with branching dendrites."""
    rng = np.random.default_rng(dend_seed)
    for i in range(6):
        a = axon_dir + math.pi + (i - 2.5) * 0.55 + rng.uniform(-0.15, 0.15)
        L = r * rng.uniform(1.8, 2.6)
        wav = math.sin(t * 2 + i) * 0.08
        p0 = (x + math.cos(a) * r * 0.7, y + math.sin(a) * r * 0.7)
        p3 = (x + math.cos(a + wav) * L, y + math.sin(a + wav) * L)
        p1 = (x + math.cos(a + 0.3) * L * 0.4, y + math.sin(a + 0.3) * L * 0.4)
        pts = bezier(p0, p1, p1, p3, 12)
        p.tube(pts, r * 0.22, NERVE["body"], NERVE["out"], highlight=NERVE["light"])
        for j in (-1, 1):
            a2 = a + j * 0.6
            q = (p3[0] + math.cos(a2) * L * 0.35, p3[1] + math.sin(a2) * L * 0.35)
            p.tube(bezier(p3, p3, q, q, 6), r * 0.11, NERVE["body"], NERVE["out"])
    blob = []
    for i in range(40):
        a = TAU * i / 40
        w = 1 + 0.07 * math.sin(3 * a + t * 2) + 0.04 * math.sin(5 * a)
        blob.append((x + math.cos(a) * r * w, y + math.sin(a) * r * w * 0.92))
    p.poly(blob, NERVE["out"])
    p.poly([(x + (bx - x) * 0.93, y + (by - y) * 0.93) for bx, by in blob], NERVE["body"])
    p.ellipse(x - r * 0.2, y - r * 0.28, r * 0.5, r * 0.3, -0.3, NERVE["light"])
    if k_glow > 0:
        p.glow(x, y, r * 2.2, GOLD_GLOW, 0.6 * k_glow)
    face(p, x, y + r * 0.05, r * 0.95, 0.0, 1.0, EXPR[expr] if isinstance(expr, str) else expr)


NO_PAL = dict(n=hexc("3fc6ff"), n_l=hexc("b8f4ff"), o=hexc("7ff0e6"), o_l=hexc("e8fff8"),
              out=hexc("0c3250"), gold=hexc("ffd25a"))


def draw_no(p, x, y, r, ang=0.0, expr="plain_happy", k=1.0):
    """Nitric oxide: a signalling molecule (N=O), drawn as two bonded atoms."""
    c, s = math.cos(ang), math.sin(ang)
    nx, ny = x - c * r * 0.55, y - s * r * 0.55
    ox, oy = x + c * r * 0.62, y + s * r * 0.62
    p.glow(x, y, r * 2.6, CYAN_GLOW, 0.5 * k)
    p.line([(nx, ny), (ox, oy)], r * 0.35, NO_PAL["gold"])
    p.circle(ox, oy, r * 0.72, NO_PAL["o"], outline=NO_PAL["out"])
    p.circle(ox - r * 0.2, oy - r * 0.22, r * 0.22, NO_PAL["o_l"])
    p.circle(nx, ny, r * 0.85, NO_PAL["n"], outline=NO_PAL["out"])
    p.circle(nx - r * 0.25, ny - r * 0.28, r * 0.25, NO_PAL["n_l"])
    if expr and r * p.cam.z > 5:
        e = dict(EXPR[expr]) if isinstance(expr, str) else dict(expr)
        e.setdefault("eye", 0.3)
        face(p, nx, ny, r * 0.85, 0.0, 1.0, e)


SMC = dict(out=hexc("5a1a1a"), body=hexc("e2725a"), light=hexc("ffac8a"),
           tense=hexc("c8503e"), nuc=hexc("8a2e3e"), relax=hexc("f2a08a"))


def spindle_pts(x, y, L, T, ang, n=16, kink=0.0, t=0.0):
    c, s = math.cos(ang), math.sin(ang)
    top, bot = [], []
    for i in range(n + 1):
        u = -1 + 2 * i / n
        hw = T * (1 - u * u) ** 0.75
        off = kink * math.sin(u * 9 + t * 12) * T * 0.35
        for arr, sgn in ((top, -1), (bot, 1)):
            vx, vy = u * L, sgn * hw + off
            arr.append((x + vx * c - vy * s, y + vx * s + vy * c))
    return top + bot[::-1]


def draw_smc(p, x, y, L, T, ang, tension=1.0, t=0.0):
    """Smooth muscle cell: spindle-shaped with a central elongated nucleus.
    tension 1 = contracted (short, thick, wavy), 0 = relaxed (long, smooth)."""
    Lr = L * (1 + 0.35 * (1 - tension))
    Tr = T * (1 + 0.35 * tension)
    pts = spindle_pts(x, y, Lr, Tr, ang, kink=0.6 * tension, t=t)
    col = mix(SMC["relax"], SMC["tense"], tension)
    p.poly(pts, SMC["out"])
    inner = spindle_pts(x, y, Lr * 0.94, Tr * 0.72, ang, kink=0.6 * tension, t=t)
    p.poly(inner, col)
    hl = spindle_pts(x - math.sin(ang) * -Tr * 0.3, y - math.cos(ang) * Tr * 0.3, Lr * 0.6, Tr * 0.2, ang, n=8)
    p.poly(hl, mix(col, SMC["light"], 0.6))
    p.ellipse(x, y, Lr * 0.28, Tr * 0.32, ang, SMC["nuc"])
