"""BioPixel 2.0 procedural pixel-art engine (EP6).

Everything is rendered at an internal pixel-art resolution (360x640) with
per-material colour ramps + ordered (Bayer) dithering, then upscaled 3x with
nearest-neighbour to 1080x1920 so every art pixel stays crisp.
"""
import math
import numpy as np

W, H = 360, 640
FPS = 30

# ---------------------------------------------------------------- helpers
_B4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0
DITH = np.tile(_B4, (H // 4, W // 4)).astype(np.float32)
PY, PX = np.mgrid[0:H, 0:W].astype(np.float32)

_rng = np.random.default_rng(1234)
_G = _rng.random((256, 256)).astype(np.float32)


def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def ramp_arr(hexes):
    return np.stack([hexc(h) for h in hexes])


def clamp01(x):
    return np.clip(x, 0.0, 1.0)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def ease_io(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_out(t, p=3):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** p


def ease_in(t, p=3):
    t = min(max(t, 0.0), 1.0)
    return t ** p


def lerp(a, b, t):
    return a + (b - a) * t


def vnoise(x, y):
    xi = np.floor(x)
    yi = np.floor(y)
    fx = x - xi
    fy = y - yi
    xi = xi.astype(np.int64) & 255
    yi = yi.astype(np.int64) & 255
    x1 = (xi + 1) & 255
    y1 = (yi + 1) & 255
    u = fx * fx * (3 - 2 * fx)
    v = fy * fy * (3 - 2 * fy)
    a = _G[yi, xi]
    b = _G[yi, x1]
    c = _G[y1, xi]
    d = _G[y1, x1]
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, y, oct=3):
    s = 0.0
    amp = 0.5
    f = 1.0
    tot = 0.0
    for i in range(oct):
        s = s + amp * vnoise(x * f + i * 17.3, y * f - i * 9.1)
        tot += amp
        amp *= 0.5
        f *= 2.03
    return s / tot


def hash2(ix, iy):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def shade(pal, t, dith=None):
    """Map scalar t (0..1) through a colour ramp with ordered dithering."""
    n = len(pal)
    if dith is None:
        dith = DITH
    idx = np.floor(clamp01(t) * (n - 1) + dith).astype(np.int32)
    idx = np.clip(idx, 0, n - 1)
    return pal[idx]


def bump_light(h, L=(-0.55, -0.65, 0.52), k=1.0, spec_pow=24):
    """Screen-space normals from a height field -> (diffuse, specular)."""
    gy, gx = np.gradient(h * k)
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx * inv, -gy * inv, nz * inv
    L = np.array(L, np.float32)
    L = L / np.linalg.norm(L)
    dif = clamp01(nx * L[0] + ny * L[1] + nz * L[2])
    Hh = L + np.array([0, 0, 1.0], np.float32)
    Hh = Hh / np.linalg.norm(Hh)
    sp = clamp01(nx * Hh[0] + ny * Hh[1] + nz * Hh[2]) ** spec_pow
    return dif, sp


def mix(a, b, m):
    """Hard-mask composite (pixel art: no soft edges) — m bool HxW."""
    a[m] = b[m] if b.ndim == 3 else b
    return a


def dissolve_mask(p, shape_dith=None):
    d = DITH if shape_dith is None else shape_dith
    return d < p


# ------------------------------------------------------------- camera
class Cam:
    def __init__(self, cx=0.0, cy=0.0, zoom=1.0, rot=0.0):
        self.cx, self.cy, self.zoom, self.rot = cx, cy, zoom, rot

    def grid(self, f=1.0, zf=None):
        """World coords for every pixel for a parallax layer with factor f."""
        z = self.zoom if zf is None else zf
        c, s = math.cos(self.rot), math.sin(self.rot)
        dx = PX - W / 2 + 0.5
        dy = PY - H / 2 + 0.5
        X = self.cx * f + (c * dx - s * dy) / z
        Y = self.cy * f + (s * dx + c * dy) / z
        return X, Y

    def layer(self, f):
        """Parallax: far layers move & zoom less."""
        return self.grid(f, self.zoom ** f)

    def to_screen(self, x, y):
        c, s = math.cos(self.rot), math.sin(self.rot)
        dx, dy = x - self.cx, y - self.cy
        return (W / 2 + self.zoom * (c * dx + s * dy), H / 2 + self.zoom * (-s * dx + c * dy))


def kf(t, keys):
    """Piecewise smooth keyframes [(t, value), ...] with ease-in-out."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            u = ease_io((t - t0) / (t1 - t0))
            if isinstance(v0, tuple):
                return tuple(lerp(a, b, u) for a, b in zip(v0, v1))
            return lerp(v0, v1, u)
    return keys[-1][1]


def catmull(t, keys):
    """Catmull-Rom through (t, x, y) keys; returns (x, y, vx, vy)."""
    ts = [k[0] for k in keys]
    if t <= ts[0]:
        k0, k1 = keys[0], keys[1]
        vx = (k1[1] - k0[1]) / (k1[0] - k0[0])
        vy = (k1[2] - k0[2]) / (k1[0] - k0[0])
        return k0[1] + vx * (t - ts[0]), k0[2] + vy * (t - ts[0]), vx, vy
    if t >= ts[-1]:
        k0, k1 = keys[-2], keys[-1]
        vx = (k1[1] - k0[1]) / (k1[0] - k0[0])
        vy = (k1[2] - k0[2]) / (k1[0] - k0[0])
        return k1[1] + vx * (t - ts[-1]), k1[2] + vy * (t - ts[-1]), vx, vy
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    p0 = keys[max(i - 1, 0)]
    p1 = keys[i]
    p2 = keys[i + 1]
    p3 = keys[min(i + 2, len(keys) - 1)]
    dt = p2[0] - p1[0]
    u = (t - p1[0]) / dt
    out = []
    for c in (1, 2):
        m1 = (p2[c] - p0[c]) / max(p2[0] - p0[0], 1e-6) * dt
        m2 = (p3[c] - p1[c]) / max(p3[0] - p1[0], 1e-6) * dt
        h00 = 2 * u ** 3 - 3 * u ** 2 + 1
        h10 = u ** 3 - 2 * u ** 2 + u
        h01 = -2 * u ** 3 + 3 * u ** 2
        h11 = u ** 3 - u ** 2
        pos = h00 * p1[c] + h10 * m1 + h01 * p2[c] + h11 * m2
        d = (6 * u ** 2 - 6 * u) * p1[c] + (3 * u ** 2 - 4 * u + 1) * m1 + (-6 * u ** 2 + 6 * u) * p2[c] + (3 * u ** 2 - 2 * u) * m2
        out += [pos, d / dt]
    return out[0], out[2], out[1], out[3]


# ------------------------------------------------------------- palettes
P = {k: ramp_arr(v) for k, v in {
    'tissue': ["#2a0a14", "#4a1222", "#6e1f33", "#963046", "#b94a5c", "#d56c78", "#e8939a", "#f6c2c0"],
    'gum': ["#3a0e18", "#6a1c2a", "#9c3040", "#c8505a", "#e07a78", "#f0a69c", "#fbd0c4"],
    'tooth': ["#4a3a4a", "#76666e", "#a2948a", "#c9bba5", "#e3d6bd", "#f3ead6", "#fffaf0"],
    'tongue': ["#3d0f1d", "#62182c", "#8a2a3e", "#b0435a", "#cc6274", "#e08890", "#f2b4b4"],
    'deep': ["#0c0206", "#18050b", "#260912", "#360d1a", "#4a1424", "#621c30"],
    'eso': ["#1a0509", "#350a13", "#561320", "#7a1f30", "#a03448", "#c25264", "#dc7c86", "#f0aeb0"],
    'stom': ["#1c0605", "#3a0c0c", "#5c1714", "#82261e", "#a63c2c", "#c45c40", "#dc8458", "#efb07a"],
    'gastric': ["#2a1208", "#46200e", "#663414", "#86501e", "#a87230", "#c8964a", "#e2bc70"],
    'swim': ["#46506a", "#6e7890", "#9ea6b8", "#c8ccd4", "#e6e6e2", "#f6f2ea", "#fffdf6"],
    'mid': ["#3e4660", "#646c84", "#8c90a2", "#b4b4ba", "#d2cec6"],
    'muscle': ["#24060c", "#420c16", "#661622", "#8a2230", "#ac3442", "#c84e58", "#e07a78"],
    'body': ["#0d0a16", "#151022", "#1d1530", "#271c3e", "#33254c"],
    'cart': ["#3a4256", "#5c6680", "#8a94aa", "#b8c0d0", "#dfe4ec"],
}.items()}
OUTLINE = hexc("#1c1020")
EYE_W = hexc("#fffef8")
PUPIL = hexc("#140c1c")
BROW = hexc("#2a1a28")
CYAN = hexc("#8fdde6")
AMBER = hexc("#f2b45a")
WHITE = hexc("#ffffff")


# ------------------------------------------------------------- swimmers
TRAITS = {
    'A': dict(tint=(1.0, 0.985, 0.95), eye=1.0, asym=1.0, size=1.06, brow=0.55),   # confident
    'B': dict(tint=(0.96, 0.98, 1.0), eye=1.32, asym=1.0, size=1.0, brow=-0.45),    # nervous
    'C': dict(tint=(1.0, 0.97, 0.9), eye=1.05, asym=0.78, size=0.96, brow=0.0),     # clumsy
    'bg': dict(tint=(0.97, 0.97, 0.97), eye=0.9, asym=1.0, size=1.0, brow=0.0),
}


def new_swimmer(kind, x, y, ang=0.0, size=11.0, **kw):
    s = dict(kind=kind, x=x, y=y, ang=ang, size=size, phase=0.0, amp=0.55, waves=1.3,
             open=1.0, look=(0.3, 0.0), psize=1.0, brow=None, brow_up=0.0, mouth='smile',
             dizzy=0.0, lid=0.0, curl=0.0, dissolve=0.0, sweat=0.0, squash=1.0,
             eyes=True, t=0.0, fade=0.0, holes=0.0, glow=0.0)
    s.update(kw)
    return s


def _seg_dist(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    l2 = abx * abx + aby * aby + 1e-9
    t = np.clip(((px - ax) * abx + (py - ay) * aby) / l2, 0, 1)
    qx = ax + abx * t - px
    qy = ay + aby * t - py
    return np.sqrt(qx * qx + qy * qy), t


def draw_swimmer(img, cam, s, particles=None):
    tr = TRAITS[s['kind']]
    hx, hy = cam.to_screen(s['x'], s['y'])
    sc = s['size'] * tr['size'] * cam.zoom
    if sc < 1.2:
        return
    a = s['ang'] - cam.rot
    ca, sa = math.cos(a), math.sin(a)
    fl = 1.0 if ca >= -0.05 else -1.0
    eu = (ca, sa)
    ev = (-sa * fl, ca * fl)
    sq = s['squash']
    # tail polyline in local units
    N = 16
    L = 5.2
    ks = np.linspace(0, 1, N)
    us = np.concatenate([[-0.78, -1.15, -1.55], -1.55 - L * ks[1:]])
    env = np.concatenate([[0, 0, 0.02], 0.12 + 0.88 * ks[1:]])
    kk = np.concatenate([[0, 0, 0], ks[1:]])
    vs = s['amp'] * env * np.sin(s['phase'] - s['waves'] * 2 * math.pi * kk) + s['curl'] * kk ** 2 * L
    rad = np.concatenate([[0.25, 0.24, 0.2], 0.15 - 0.09 * ks[1:]])
    pxs = hx + sc * (us * eu[0] + vs * ev[0])
    pys = hy + sc * (us * eu[1] + vs * ev[1])
    rpx = np.maximum(rad * sc, 0.55)
    x0 = int(max(min(pxs.min(), hx - 1.2 * sc) - 3, 0))
    x1 = int(min(max(pxs.max(), hx + 1.2 * sc) + 4, W))
    y0 = int(max(min(pys.min(), hy - 1.2 * sc) - 3, 0))
    y1 = int(min(max(pys.max(), hy + 1.2 * sc) + 4, H))
    if x1 <= x0 or y1 <= y0:
        return
    py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    px += 0.5
    py += 0.5
    dxp, dyp = px - hx, py - hy
    u = (dxp * eu[0] + dyp * eu[1]) / sc
    v = (dxp * ev[0] + dyp * ev[1]) / sc
    sub = img[y0:y1, x0:x1]
    dith = DITH[y0:y1, x0:x1]
    # dissolve / membrane holes (stable in local space)
    cell = max(sc / 7.0, 1.0)
    hsh = hash2(np.floor(u * sc / cell) + 999, np.floor(v * sc / cell) + 999)
    keep = hsh >= s['dissolve'] * 1.02
    # tail distance
    td = np.full(px.shape, 1e9, np.float32)
    tpar = np.zeros(px.shape, np.float32)
    for i in range(len(us) - 1):
        d, tt = _seg_dist(px, py, pxs[i], pys[i], pxs[i + 1], pys[i + 1])
        d = d - (rpx[i] + (rpx[i + 1] - rpx[i]) * tt)
        m = d < td
        td = np.where(m, d, td)
        tpar = np.where(m, i + tt, tpar)
    # head
    e = np.sqrt(u * u / (sq * sq) + (v * v) / (0.8 * 0.8 / sq))
    hd = (e - 1.0) * 0.82 * sc
    head = hd < 0
    tail = (td < 0) & ~head
    outl = ((hd < 1.15) | (td < 1.0)) & ~head & ~tail
    tint = np.array(tr['tint'], np.float32)
    fade = s['fade']
    # outline
    m = outl & keep
    oc = OUTLINE if s['holes'] <= 0 else OUTLINE
    sub[m] = oc
    # tail shading
    if tail.any():
        mid = tail & (tpar < 2.0)
        tl = tail & ~mid
        lit = 0.65 - 0.25 * (tpar / len(us))
        col = shade(P['swim'], lit[tl] * (1 - 0.35 * fade), dith[tl]) * tint
        mk = tl & keep
        sub[mk] = (shade(P['swim'], lit * (1 - 0.35 * fade), dith) * tint)[mk]
        mk = mid & keep
        ml = 0.55 + 0.25 * (1 - tpar / 2.0) - s['glow'] * 0.0
        sub[mk] = shade(P['mid'], ml * (1 - 0.4 * fade), dith)[mk]
    # head shading (sphere-ish)
    if head.any():
        nz = np.sqrt(clamp01(1 - e * e))
        nu = u / 1.0
        nv = v / 0.8
        nx = nu * eu[0] + nv * ev[0]
        ny = nu * eu[1] + nv * ev[1]
        ln = (-0.5 * nx - 0.62 * ny + 0.6 * nz)
        lit = clamp01(0.30 + 0.62 * ln + 0.25 * nz)
        spec = (ln > 0.9) & (sc > 7)
        hc = shade(P['swim'], lit * (1 - 0.4 * fade), dith) * tint
        hc[spec & (dith > 0.3)] = WHITE
        acro = (u > 0.35) & (e > 0.55) & (sc > 8)
        hc[acro] = hc[acro] * np.array([0.93, 0.96, 1.02], np.float32)
        mk = head & keep
        sub[mk] = hc[mk]
    # ---- face
    if s['eyes'] and sc >= 5:
        es = tr['eye']
        op = s['open']
        lk = s['look']
        for j, (ecu, ecv) in enumerate(((0.47, -0.16), (-0.05, -0.16))):
            sz = es * (tr['asym'] if j == 1 else 1.0)
            rx, ry = 0.21 * sz, 0.28 * sz * max(op, 0.08)
            # cartoon: eyes allowed to pop out slightly above head when big
            du = (u - ecu) / rx
            dv = (v - ecv) / ry
            ee = du * du + dv * dv
            small = sc < 9
            ring = (ee < (1 + 1.05 / (min(rx, ry) * sc)) ** 2) & ~(ee < 1)
            if small:
                ring &= False
            sub[ring & keep] = OUTLINE
            white = ee < 1
            # eyelid (tired / blink)
            lid = s['lid']
            lidm = white & (v < ecv - ry + 2 * ry * lid)
            sub[white & keep] = EYE_W
            if op > 0.12:
                if s['dizzy'] > 0:
                    ang = s['t'] * 14 + j * 2.2
                    pcx = ecu + 0.09 * sz * math.cos(ang) * s['dizzy']
                    pcv = ecv + 0.09 * sz * math.sin(ang) * s['dizzy']
                else:
                    pcx = ecu + 0.075 * sz * lk[0]
                    pcv = ecv + 0.09 * sz * lk[1] * op
                pr = 0.115 * sz * s['psize']
                pd = ((u - pcx) ** 2 + ((v - pcv) * 0.95) ** 2) < max(pr, 0.6 / sc) ** 2
                pd &= white
                sub[pd & keep] = PUPIL
                if sc > 9 and s['psize'] > 0.5:
                    hl = ((u - (pcx - pr * 0.35)) ** 2 + (v - (pcv - pr * 0.4)) ** 2) < (pr * 0.38) ** 2
                    sub[hl & pd & keep] = WHITE
            if lid > 0 or op <= 0.12:
                lm = lidm if op > 0.12 else white
                sub[lm & keep] = (shade(P['swim'], 0.62 * np.ones_like(u), dith) * tint)[lm & keep]
                # lid line
                lline = white & (np.abs(v - (ecv - ry + 2 * ry * (lid if op > 0.12 else 0.5))) < 0.75 / sc)
                sub[lline & keep] = OUTLINE
            # brows
            if small:
                continue
            bt = tr['brow'] if s['brow'] is None else s['brow']
            inner = 1 if j == 1 else -1     # inner side of front eye is toward -u
            by = ecv - ry - 0.13 - s['brow_up']
            bx0, bx1 = ecu - 0.2 * sz, ecu + 0.2 * sz
            # inner end lowered for positive tilt
            if j == 0:
                by0, by1 = by + 0.12 * bt, by - 0.06 * bt
            else:
                by0, by1 = by - 0.06 * bt, by + 0.12 * bt
            bd, _ = _seg_dist(u, v, bx0, by0, bx1, by1)
            sub[(bd < 0.055 + 0.6 / sc) & keep] = BROW
        # mouth
        mth = s['mouth']
        mu, mv = 0.26, 0.4
        lw = 0.045 + 0.55 / sc
        mm = None
        if mth == 'smile':
            r = np.sqrt((u - mu) ** 2 + (v - (mv - 0.16)) ** 2)
            mm = (np.abs(r - 0.17) < lw) & (v > mv - 0.08)
        elif mth == 'grin':
            r = np.sqrt((u - mu) ** 2 / 1.3 + (v - (mv - 0.08)) ** 2)
            mm = (r < 0.17) & (v > mv - 0.08)
        elif mth == 'frown':
            r = np.sqrt((u - mu) ** 2 + (v - (mv + 0.2)) ** 2)
            mm = (np.abs(r - 0.16) < lw) & (v < mv + 0.1)
        elif mth == 'o':
            mm = ((u - mu) ** 2 / 0.11 ** 2 + (v - mv) ** 2 / 0.14 ** 2) < 1
        elif mth == 'flat':
            d, _ = _seg_dist(u, v, mu - 0.13, mv, mu + 0.13, mv)
            mm = d < lw
        elif mth == 'wavy':
            mm = (np.abs(v - mv - 0.04 * np.sin((u - mu) * 40)) < lw) & (np.abs(u - mu) < 0.16)
        elif mth == 'calm':
            r = np.sqrt((u - mu) ** 2 + (v - (mv - 0.1)) ** 2)
            mm = (np.abs(r - 0.1) < lw * 0.9) & (v > mv - 0.04)
        if mm is not None and sc >= 8:
            sub[mm & head & keep] = OUTLINE
        # sweat drop (nervous)
        if s['sweat'] > 0:
            su, sv = -0.75, -0.75 - 0.15 * s['sweat']
            dd = (u - su) ** 2 / 0.12 ** 2 + (v - sv) ** 2 / 0.17 ** 2
            tip = (np.abs(u - su) < 0.06 * (sv - 0.12 - v) / 0.18 + 0.01) & (v < sv) & (v > sv - 0.3)
            drop = (dd < 1) | tip
            sub[drop] = CYAN
    # dissolved pixels drift away as gentle particles
    if particles is not None and s['dissolve'] > 0:
        rel = (~keep) & (head | tail)
        if rel.any():
            ys, xs = np.nonzero(rel)
            sel = hsh[ys, xs]
            age = (s['dissolve'] * 1.02 - sel) * 6.0
            particles.append((xs + x0, ys + y0, age, sel))
    img[y0:y1, x0:x1] = sub


def draw_particles(img, plist, t):
    """Drift dissolved cell pixels upward with gentle sparkle, fading out."""
    for xs, ys, age, sel in plist:
        ox = xs + np.sin(sel * 40 + age * 2.0) * age * 4.0
        oy = ys - age * (6 + 10 * sel)
        alive = age < (2.2 + sel)
        ox = ox[alive].astype(np.int32)
        oy = oy[alive].astype(np.int32)
        a = age[alive]
        ok = (ox >= 0) & (ox < W) & (oy >= 0) & (oy < H)
        ox, oy, a = ox[ok], oy[ok], a[ok]
        br = clamp01(1.0 - a / 3.0)
        col = np.where(br[:, None] > 0.55, hexc("#fff4dc"), np.where(br[:, None] > 0.3, hexc("#e8c89a"), hexc("#a8785a")))
        keep = (DITH[oy, ox] < br + 0.15)
        img[oy[keep], ox[keep]] = col[keep]


def draw_dot(img, x, y, r, col):
    x0, x1 = int(max(x - r - 1, 0)), int(min(x + r + 2, W))
    y0, y1 = int(max(y - r - 1, 0)), int(min(y + r + 2, H))
    if x1 <= x0 or y1 <= y0:
        return
    py, px = np.mgrid[y0:y1, x0:x1]
    m = (px + 0.5 - x) ** 2 + (py + 0.5 - y) ** 2 <= r * r + 0.3
    img[y0:y1, x0:x1][m] = col


def draw_line(img, x0, y0, x1, y1, col, w=1.0, dash=None):
    n = int(max(abs(x1 - x0), abs(y1 - y0)) * 1.5) + 2
    ts = np.linspace(0, 1, n)
    xs = x0 + (x1 - x0) * ts
    ys = y0 + (y1 - y0) * ts
    if dash:
        keepm = ((ts * n / dash[0]) % 1.0) < dash[1]
        xs, ys = xs[keepm], ys[keepm]
    for ox in range(int(-w // 2), int(w // 2) + 1) if w > 1 else [0]:
        for oy in range(int(-w // 2), int(w // 2) + 1) if w > 1 else [0]:
            xi = (xs + ox).astype(np.int32)
            yi = (ys + oy).astype(np.int32)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            img[yi[ok], xi[ok]] = col


def star_burst(img, x, y, r, t, col=None):
    """Tiny cartoon 'bonk' stars orbiting a head."""
    col = hexc("#ffe08a") if col is None else col
    for k in range(3):
        a = t * 7 + k * 2.09
        sx, sy = x + r * math.cos(a), y + r * 0.45 * math.sin(a)
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            xi, yi = int(sx + dx), int(sy + dy)
            if 0 <= xi < W and 0 <= yi < H:
                img[yi, xi] = col if (dx, dy) != (0, 0) else WHITE


def speed_lines(img, t, strength, cx=W / 2, cy=H / 2, radial=True, angle=0.0, col=None):
    """Pixel speed lines (radial from a centre, or parallel)."""
    if strength <= 0:
        return
    col = hexc("#ffe9d6") if col is None else col
    rng = np.random.default_rng(int(t * 30))
    n = int(26 * strength)
    for i in range(n):
        if radial:
            a = rng.uniform(0, 2 * math.pi)
            r0 = rng.uniform(150, 260)
            ln = rng.uniform(25, 80) * strength
            x0, y0 = cx + math.cos(a) * r0, cy + math.sin(a) * r0 * 1.3
            x1, y1 = cx + math.cos(a) * (r0 + ln), cy + math.sin(a) * (r0 + ln) * 1.3
        else:
            yy = rng.uniform(0, H)
            xx = rng.uniform(-50, W)
            ln = rng.uniform(40, 120) * strength
            x0, y0 = xx, yy
            x1, y1 = xx + ln * math.cos(angle), yy + ln * math.sin(angle)
        draw_line(img, x0, y0, x1, y1, col, dash=None)
