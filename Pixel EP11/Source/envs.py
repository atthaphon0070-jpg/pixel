"""Environments: biological tunnel fly-through, vertical passage with
peristalsis + gland inlets, and a ray-cast bathroom floor with a droplet."""
import math
import numpy as np
from engine import (W, H, XX, YY, hexc, mix, sstep, hash2, region, paint, draw_mini,
                    polyline_dist)


class Pal:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, hexc(v) if isinstance(v, str) else np.asarray(v, np.float32))

    def lerp(self, other, t):
        p = Pal()
        for k in self.__dict__:
            setattr(p, k, mix(getattr(self, k), getattr(other, k), t))
        return p


TEAL = Pal(deep='#062130', mid='#12707B', hi='#A6FFF0', far='#0B4552', light='#FFE9B8',
           fluid='#0B4250', back='#072A36', back2='#0F4C59', wall_hi='#4FD6CF',
           wall='#1A7F86', wall_deep='#08323C', gloss='#D8FFF8', warm='#F2C27A')
ADVENT = Pal(deep='#050F1E', mid='#135F70', hi='#FFC98A', far='#02101A', light='#FFE2A8',
             fluid='#0A3A4A', back='#08243A', back2='#164A5E', wall_hi='#F09A76',
             wall='#1E6F82', wall_deep='#0A2238', gloss='#FFE6CC', warm='#F5A55A')
GOLD = Pal(deep='#2B2412', mid='#8C7440', hi='#FFF4D2', far='#FFF1C9', light='#FFFBEA',
           fluid='#6B6A55', back='#3A3524', back2='#6E6543', wall_hi='#FFE7A8',
           wall='#B79A5E', wall_deep='#4A3C20', gloss='#FFFFFF', warm='#FFD27A')


# ---------------------------------------------------------------------------
# TUNNEL FLY-THROUGH
# ---------------------------------------------------------------------------
def bg_tunnel(t, cx, cy, zoff, pal, light=0.0, pulse=0.0, radius=150.0, fog=0.32,
              twist=0.6, detail=1.0):
    dx = XX - cx
    dy = (YY - cy) * 0.82
    r = np.sqrt(dx * dx + dy * dy) + 0.6
    th = np.arctan2(dy, dx)
    R = radius * (1 + pulse * 0.10 * math.sin(t * 4.0))
    z = R / r
    v = z + zoff
    thw = th + twist * 0.25 * np.sin(v * 0.55 + t * 0.3)
    ring = (0.5 + 0.5 * np.sin(v * 4.4 + 0.7 * np.sin(thw * 3 + v * 0.6))) ** 1.5
    ridge = (0.5 + 0.5 * np.cos(thw * 16 + 1.6 * np.sin(v * 1.3))) ** 3
    cell = 0.5 + 0.5 * np.sin(thw * 29 + v * 13) * np.sin(v * 17 + thw * 6)
    damp = np.clip(1.6 - z * 0.12, 0, 1) * detail
    tex = 0.5 + (0.62 * ring + 0.22 * ridge + 0.16 * cell - 0.42) * damp
    near = np.exp(-z * fog)
    base = mix(pal.deep, pal.mid, tex[..., None])
    gl = (ring * ridge)[..., None]
    base = mix(base, pal.hi, (np.clip(ring * 1.6 - 1.05 + ridge * 0.4, 0, 1) * 0.75 * damp)[..., None])
    col = base * (0.18 + 1.05 * near)[..., None]
    far = (1 - near) ** 1.6
    col = mix(col, pal.far, far[..., None] * 0.9)
    if light > 0:
        glow = np.exp(-r / (14 + 110 * light))
        rays = 0.5 + 0.5 * np.sin(th * 13 + 2 * np.sin(th * 5 + t * 0.7))
        amt = glow * (1.0 + 0.5 * rays) + light * 0.5 * np.exp(-r / (90 + 200 * light))
        col = col + pal.light * (light * 1.3 * amt)[..., None]
        disc = r < 4 + 70 * light ** 2
        col = np.where(disc[..., None], mix(col, pal.light * 1.2, 0.85), col)
    return col.astype(np.float32)


def tunnel_streaks(img, t, cx, cy, speed, n, cols, seed=3, alpha=0.9, length=1.0):
    """Particles rushing toward the camera in a tunnel."""
    rng = np.random.RandomState(seed)
    ang = rng.uniform(0, 2 * math.pi, n)
    z0 = rng.uniform(0, 1, n)
    rad = rng.uniform(0.25, 1.0, n)
    ci = rng.randint(0, len(cols), n)
    col = np.asarray(cols, np.float32)[ci]
    z = 1 - ((z0 + t * speed) % 1.0)            # 1 far -> 0 near
    zz = 0.06 + z * 2.2
    for k in range(6):
        zk = zz + k * 0.018 * speed * length
        rr = rad * 70 / zk
        x = cx + np.cos(ang) * rr
        y = cy + np.sin(ang) * rr * 1.15
        ix, iy = x.astype(int), y.astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H) & (rr < 600)
        a = alpha * (1 - k / 6.0) * np.clip(1.2 - z, 0, 1)
        img[iy[ok], ix[ok]] += (col[ok] - img[iy[ok], ix[ok]]) * a[ok][:, None]


def tunnel_crowd(img, t, cx, cy, speed, n, col, seed=5, alpha=0.75, smax=6.0):
    rng = np.random.RandomState(seed)
    ang = rng.uniform(0, 2 * math.pi, n)
    z0 = rng.uniform(0, 1, n)
    rad = rng.uniform(0.3, 0.9, n)
    ph = rng.uniform(0, 6.28, n)
    z = 1 - ((z0 + t * speed) % 1.0)
    order = np.argsort(-z)
    for i in order:
        zz = 0.25 + z[i] * 2.5
        rr = rad[i] * 75 / zz
        x = cx + math.cos(ang[i]) * rr
        y = cy + math.sin(ang[i]) * rr * 1.15
        s = smax / zz * 0.6
        a = alpha * min(1.0, (1.15 - z[i]) * 1.5)
        draw_mini(img, x, y, s, math.atan2(x - cx, -(y - cy)) * 0.3 + math.sin(t * 2 + ph[i]) * 0.2,
                  t * 10 + ph[i], col * (0.55 + 0.45 * (1 - z[i])), a)


# ---------------------------------------------------------------------------
# VERTICAL PASSAGE (side view, flow upward)
# ---------------------------------------------------------------------------
def passage_walls(wy, t, perist, pspeed, width=1.0, cxo=0.0):
    P = 420.0
    ph = ((wy + pspeed * t) % P) - P / 2
    bulge = perist * np.exp(-(ph * ph) / (2 * 55.0 ** 2))
    half = 120 * width
    xl = 180 + cxo - half + 18 * np.sin(wy / 115) + 8 * np.sin(wy / 41 + 1.3) + bulge
    xr = 180 + cxo + half + 18 * np.sin(wy / 115 + 0.5) + 8 * np.sin(wy / 47 + 2.1) - bulge
    return xl, xr, bulge


def bg_passage(t, camy, pal, perist=18.0, pspeed=160.0, width=1.0, mixamt=0.0,
               cxo=0.0, caust=1.0, zoom=1.0, inlets=()):
    # zoom about screen centre
    sx = (XX - W / 2) / zoom + W / 2
    sy = (YY - H / 2) / zoom + H / 2
    wy = sy + camy
    by = sy + camy * 0.45
    # far tissue layer
    v1 = 0.5 + 0.5 * np.sin(sx / 13 + np.sin(by / 23) * 2) * np.sin(by / 17 + np.sin(sx / 29) * 1.5)
    v2 = 0.5 + 0.5 * np.sin(sx / 37 + by / 53) * np.cos(by / 41 - sx / 61)
    back = mix(pal.back, pal.back2, (v1 * 0.6 + v2 * 0.4)[..., None])
    col = mix(back, pal.fluid, 0.45)
    # caustic light ripples in the fluid
    c = np.sin(sx / 9 + t * 1.3 + np.sin(wy / 31) * 2) * np.sin(wy / 11 - t * 1.9 + np.sin(sx / 23) * 2)
    col = col + (np.clip(c - 0.55, 0, 1) * 0.35 * caust)[..., None] * pal.wall_hi
    # milky mixing medium
    if mixamt > 0:
        rib = np.sin(sx / 6 + np.sin(wy / 28 + t * 1.4) * 3 + np.sin(wy / 9) * 0.5)
        rib = np.clip(rib - 0.86, 0, 1) * 4
        milk = mix(pal.warm, hexc('#FFF6E6'), 0.55)
        col = mix(col, milk * 0.8, mixamt * 0.26)
        col = col + (rib * mixamt * 0.12)[..., None] * milk
        sp = hash2(np.floor(sx / 2), np.floor((wy - t * 40) / 2), 5) > 0.992
        col = col + (sp * mixamt * 0.5)[..., None] * hexc('#FFE7A8')
    xl, xr, bulge = passage_walls(wy, t, perist, pspeed, width, cxo)
    dl = xl - sx
    dr = sx - xr
    d = np.maximum(dl, dr)
    inwall = d > 0
    folds = 0.5 + 0.5 * np.sin(d / 5.5 + wy / 37 + np.sin(wy / 19) * 1.5)
    rings = 0.5 + 0.5 * np.sin(wy / 8.5 + d / 30)
    wd = np.clip(d / 120, 0, 1)
    wcol = mix(pal.wall_hi, pal.wall, np.clip(d / 34, 0, 1)[..., None])
    wcol = mix(wcol, pal.wall_deep, (wd ** 1.5)[..., None])
    vein = np.abs(np.sin(d / 11 + np.sin(wy / 23) * 2.2 + wy / 61)) < 0.08
    wcol = np.where((vein & (d > 6))[..., None], mix(wcol, pal.warm, 0.35), wcol)
    wcol = wcol * (0.7 + 0.3 * folds * (0.6 + 0.4 * rings))[..., None]
    # contraction compresses -> brighter, more saturated band
    wcol = wcol * (1 + (bulge / 40.0)[..., None] * 0.35)
    col = np.where(inwall[..., None], wcol, col)
    # wet membrane edge
    edge = (d > -1.5) & (d < 2.5)
    col = np.where(edge[..., None], mix(col, pal.gloss, 0.75), col)
    ao = (d <= -1.5) & (d > -9)
    col = col * np.where(ao, 0.78 + 0.22 * (-d - 1.5) / 7.5, 1.0)[..., None]
    # gland inlets: (world_y, side, colour, amount)
    for (iy, side, icol, amt) in inlets:
        sy_ = iy - camy
        sy_s = (sy_ - H / 2) * zoom + H / 2
        xw, _, _ = passage_walls(np.array([iy]), t, perist, pspeed, width, cxo)
        _, xw2, _ = passage_walls(np.array([iy]), t, perist, pspeed, width, cxo)
        ex = (xw[0] if side < 0 else xw2[0])
        exs = (ex - W / 2) * zoom + W / 2
        rx, ry = 10 * zoom, 30 * zoom
        e = ((XX - exs) / rx) ** 2 + ((YY - sy_s) / ry) ** 2
        col = np.where((e <= 1.35)[..., None], pal.gloss * 0.9, col)
        inner = mix(pal.wall_deep * 0.5, icol, 0.3 + 0.7 * amt)
        col = np.where((e <= 1)[..., None], inner, col)
    return col.astype(np.float32), (xl, xr)


def inlet_jets(img, t, camy, inlets, perist, pspeed, width=1.0, zoom=1.0, cxo=0.0, seed=11):
    """Glandular fluid jets from inlets merging into the stream."""
    for k, (iy, side, icol, amt) in enumerate(inlets):
        if amt <= 0:
            continue
        rng = np.random.RandomState(seed + k)
        n = 150
        b = rng.uniform(0, 3.0, n)
        off = rng.normal(0, 1, n)
        hue = rng.uniform(0, 1, n)
        a = (t + b) % 3.0
        xw, xw2, _ = passage_walls(np.array([iy]), t, perist, pspeed, width, cxo)
        ex = xw[0] if side < 0 else xw2[0]
        x = ex - side * (110 * (1 - np.exp(-a * 1.6))) + off * (2 + a * 7)
        y = iy - camy - a * a * 22 - a * 28 + off * a * 4
        xs = (x - W / 2) * zoom + W / 2
        ys = (y - H / 2) * zoom + H / 2
        c = mix(icol[None, :], hexc('#FFFFFF')[None, :], (hue[:, None] * 0.6))
        al = np.clip(amt * (1.0 - a / 3.0) * 1.2, 0, 1)
        for ox in (0, 1):
            for oy in (0, 1):
                ix = (xs + ox).astype(int)
                iy2 = (ys + oy).astype(int)
                ok = (ix >= 0) & (ix < W) & (iy2 >= 0) & (iy2 < H)
                img[iy2[ok], ix[ok]] += (c[ok] - img[iy2[ok], ix[ok]]) * (al[ok] * 0.8)[:, None]


def passage_crowd(img, t, camy, n, col, seed=7, speed=90.0, zoom=1.0, smin=2.0, smax=4.5,
                  perist=18, pspeed=160, width=1.0, alpha=0.85, cxo=0.0):
    rng = np.random.RandomState(seed)
    u = rng.uniform(0.12, 0.88, n)
    y0 = rng.uniform(0, 1400, n)
    sp = rng.uniform(0.7, 1.3, n)
    ss = rng.uniform(smin, smax, n)
    ph = rng.uniform(0, 6.28, n)
    for i in range(n):
        wy = (y0[i] - (speed * sp[i]) * t) % 1400 - 380 + camy
        xl, xr, _ = passage_walls(np.array([wy]), t, perist, pspeed, width, cxo)
        x = xl[0] + (xr[0] - xl[0]) * (u[i] + 0.04 * math.sin(t * 1.3 + ph[i]))
        y = wy - camy
        xs = (x - W / 2) * zoom + W / 2
        ys = (y - H / 2) * zoom + H / 2
        draw_mini(img, xs, ys, ss[i] * zoom * 0.5, math.sin(t * 2.3 + ph[i]) * 0.25,
                  t * 11 + ph[i], col * (0.75 + 0.25 * math.sin(ph[i])), alpha)


# ---------------------------------------------------------------------------
# BATHROOM FLOOR (ray cast) + DROPLET
# ---------------------------------------------------------------------------
FOV = math.radians(40)
F_PX = (H / 2) / math.tan(FOV / 2)


class Cam:
    def __init__(self, D, el, az=0.0, target=(0.0, 0.0, 0.8), roll=0.0):
        self.T = np.array(target, np.float64)
        el_r, az_r = math.radians(el), math.radians(az)
        self.C = self.T + D * np.array([math.cos(el_r) * math.sin(az_r),
                                        -math.cos(el_r) * math.cos(az_r), math.sin(el_r)])
        f = self.T - self.C
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0, 0, 1])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)

    def rays(self):
        sx = (XX - W / 2) / F_PX
        sy = -(YY - H / 2) / F_PX
        d = (self.f[None, None, :] + sx[..., None] * self.r[None, None, :]
             + sy[..., None] * self.u[None, None, :])
        n = np.linalg.norm(d, axis=2, keepdims=True)
        return d / n

    def project(self, P):
        v = np.asarray(P, np.float64) - self.C
        z = v @ self.f
        x = v @ self.r
        y = v @ self.u
        return W / 2 + x / z * F_PX, H / 2 - y / z * F_PX, z


TILE = 150.0
GROUT_OFF = (-11.0, 9.0)
DRAIN = (-260.0, 430.0, 55.0)
WALL_Y = 1150.0


def floor_color(Px, Py, fp, blur, light_dim=0.0):
    gx = (Px - GROUT_OFF[0]) / TILE
    gy = (Py - GROUT_OFF[1]) / TILE
    fx = (gx - np.floor(gx)) * TILE
    fy = (gy - np.floor(gy)) * TILE
    de = np.minimum(np.minimum(fx, TILE - fx), np.minimum(fy, TILE - fy))
    soft = fp * 0.8 + blur + 0.3
    g = np.clip((2.4 + soft * 0.5 - de) / soft, 0, 1)
    tid = hash2(np.floor(gx), np.floor(gy), 3)
    base = mix(hexc('#DCE3EA'), hexc('#EEF2F5'), tid[..., None])
    # ceramic micro texture (only when resolved)
    spk = hash2(np.floor(Px / 0.45), np.floor(Py / 0.45), 9)
    det = np.clip(1 - (fp + blur) / 0.25, 0, 1)
    base = base * (1 - ((spk > 0.95) * 0.05 + (spk < 0.03) * -0.03)[..., None] * det[..., None])
    glaze = 0.5 + 0.5 * np.sin(Px / 23 + np.sin(Py / 31) * 2) * np.sin(Py / 17)
    base = base * (0.97 + 0.03 * glaze * det)[..., None]
    grout = hexc('#8E989F')
    col = mix(base, grout, (g * np.clip(1 - blur / 6, 0.35, 1))[..., None])
    # window light pool + falloff
    lp = np.exp(-(((Px + 120) / 900) ** 2 + ((Py - 300) / 700) ** 2))
    col = col * (0.72 + 0.32 * lp * (1 - light_dim))[..., None]
    # bath mat (soft, muted) for household scale
    mx = np.clip(Px, 230, 900)
    my = np.clip(Py, -100, 520)
    cd = np.sqrt((Px - mx) ** 2 + (Py - my) ** 2)
    inmat = (Px > 190) & (Px < 940) & (Py > -140) & (Py < 560) & (cd < 40)
    fuzz = hash2(np.floor(Px / 4), np.floor(Py / 4), 21)
    mat = mix(hexc('#6F8D99'), hexc('#8FAAB4'), fuzz[..., None]) * (0.9 + 0.1 * np.sin(Py / 22))[..., None]
    fr = (cd > 30) & inmat
    mat = np.where(fr[..., None], mat * 0.8, mat)
    col = np.where(inmat[..., None], mat * (0.72 + 0.32 * lp * (1 - light_dim))[..., None], col)
    sh = (~inmat) & (Px > 180) & (Px < 960) & (Py > -160) & (Py < 580) & (cd < 52)
    col = np.where(sh[..., None], col * 0.88, col)
    # drain
    dx, dy = Px - DRAIN[0], Py - DRAIN[1]
    dr = np.sqrt(dx * dx + dy * dy)
    ring = (dr < DRAIN[2]) & (dr > DRAIN[2] - 9)
    inner = dr <= DRAIN[2] - 9
    metal = mix(hexc('#6D7780'), hexc('#F2F6FA'), (0.5 + 0.5 * np.sin(np.arctan2(dy, dx) * 2 + 1))[..., None])
    col = np.where(ring[..., None], metal, col)
    slots = (np.abs(((dx + 300) % 14) - 7) < 3.2) & (np.abs(dy) < np.sqrt(np.clip((DRAIN[2] - 16) ** 2 - dx * dx, 0, None)))
    col = np.where(inner[..., None], np.where(slots[..., None], hexc('#1A1F24'), metal * 0.85), col)
    return col


def wall_color(Px, Pz, fp, blur):
    gx = Px / TILE
    gz = Pz / 300.0
    fx = (gx - np.floor(gx)) * TILE
    fz = (gz - np.floor(gz)) * 300.0
    de = np.minimum(np.minimum(fx, TILE - fx), np.minimum(fz, 300 - fz))
    soft = fp * 0.8 + blur + 0.3
    g = np.clip((2.0 + soft * 0.5 - de) / soft, 0, 1)
    base = hexc('#E9EEF2') * 0.92
    col = mix(base, hexc('#A3ADB4'), (g * 0.8)[..., None])
    skirt = Pz < 60
    col = np.where(skirt[..., None], hexc('#C9D1D7') * 0.85, col)
    col = col * (0.75 + 0.25 * np.clip(Pz / 900, 0, 1))[..., None]
    return col


def bathroom(cam, t, drop_R=5.0, drop_h=None, milk=1.0, focus=None, aperture=1.0,
             light_dim=0.0, residue=0.0, residue_R=5.0, trickle=0.0):
    """Returns (img, info) where info carries droplet hit mask etc."""
    d = cam.rays()
    C = cam.C
    pixang = 1.0 / F_PX
    # floor hit
    dz = d[..., 2]
    tf = np.where(dz < -1e-6, -C[2] / np.minimum(dz, -1e-6), 1e9)
    dyv = d[..., 1]
    tw = np.where(dyv > 1e-6, (WALL_Y - C[1]) / np.maximum(dyv, 1e-6), 1e9)
    use_wall = tw < tf
    tt = np.where(use_wall, tw, tf)
    Px = C[0] + tt * d[..., 0]
    Py = C[1] + tt * d[..., 1]
    Pz = C[2] + tt * d[..., 2]
    fp = tt * pixang
    if focus is None:
        focus = np.linalg.norm(cam.T - C)
    blur = np.abs(tt - focus) / focus * aperture * 3.0
    blur = np.clip(blur, 0, 40)
    fcol = floor_color(Px, Py, fp, blur * fp * 2.5 + blur * 0.6, light_dim)
    wcol = wall_color(Px, Pz, fp, blur)
    col = np.where(use_wall[..., None], wcol, fcol)
    # detail haze for out-of-focus regions
    avg = hexc('#D5DCE2') * 0.85
    col = mix(col, avg, np.clip(blur / 14, 0, 0.55)[..., None])
    # residue ring where droplet used to be (very subtle, dry edge)
    if residue > 0:
        rr = np.sqrt(Px ** 2 + Py ** 2)
        ringm = (np.abs(rr - residue_R) < 0.18 + fp) & ~use_wall
        col = np.where(ringm[..., None], mix(col, hexc('#C8CCC4'), 0.35 * residue), col)
    # wet trickle toward drain carrying other swimmers
    if trickle > 0:
        P = np.array([[-3.5, 0.6], [-18, 5], [-45, 14], [-90, 40], [-150, 120], [-215, 300], [-250, 410]])
        dd, uu = polyline_dist(Px, Py, P)
        wm = (dd < 1.4 + uu * 6) & ~use_wall
        sheen = 0.5 + 0.5 * np.sin(uu * 90 - t * 6)
        col = np.where(wm[..., None], mix(col, hexc('#F7FBFF'), (0.18 + 0.12 * sheen * trickle)[..., None]), col)
        edge = (np.abs(dd - (1.4 + uu * 6)) < 0.25 + fp) & ~use_wall
        col = np.where(edge[..., None], col * 0.86, col)
    info = dict(Px=Px, Py=Py, floor=~use_wall)
    # droplet: ellipsoid x^2/R^2 + y^2/R^2 + z^2/h^2 = 1
    R = drop_R
    hgt = drop_h if drop_h is not None else 0.45 * R
    ox, oy, oz = C
    a = (d[..., 0] ** 2 + d[..., 1] ** 2) / R ** 2 + d[..., 2] ** 2 / hgt ** 2
    b = 2 * ((ox * d[..., 0] + oy * d[..., 1]) / R ** 2 + oz * d[..., 2] / hgt ** 2)
    c = (ox * ox + oy * oy) / R ** 2 + oz * oz / hgt ** 2 - 1
    disc = b * b - 4 * a * c
    hit = disc > 0
    th = (-b - np.sqrt(np.clip(disc, 0, None))) / (2 * a)
    hz = oz + th * d[..., 2]
    hit &= (th > 0) & (hz >= -0.01)
    # caustic on floor (shadow side, away from window light at -x,+y)
    rr2 = np.sqrt((Px - 0.35 * R) ** 2 + (Py + 0.5 * R) ** 2)
    caus = (rr2 < R * 0.75) & ~use_wall & ~hit
    col = col + (np.clip(1 - rr2 / (R * 0.75), 0, 1) ** 2 * 0.22 * caus)[..., None] * hexc('#E9FFFF')
    # contact shadow ring
    rr0 = np.sqrt(Px ** 2 + Py ** 2)
    shad = (rr0 < R * 1.06) & (rr0 > R * 0.94) & ~use_wall & ~hit
    col = np.where(shad[..., None], col * 0.82, col)
    hx = ox + th * d[..., 0]
    hy = oy + th * d[..., 1]
    n = np.stack([hx / R ** 2, hy / R ** 2, hz / hgt ** 2], -1)
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
    ndv = np.clip(-(n * d).sum(-1), 0, 1)
    fres = (1 - ndv) ** 2.2
    # interior: floor seen through + milky pearl tint + refraction edge darkening
    inside = mix(col, hexc('#EAF2F0'), 0.22 * milk)
    inside = inside * (1 - 0.45 * fres)[..., None] + (fres * 0.12)[..., None] * hexc('#5C7688')
    col_drop = np.where(hit[..., None], inside, col)
    info.update(hit=hit, n=n, d=d, fres=fres, R=R, h=hgt)
    return col_drop.astype(np.float32), col.astype(np.float32), info


def droplet_surface(img, info, t, shimmer=1.0, spec_amt=1.0):
    """Specular highlights + fresnel rim drawn over characters."""
    hit, n, d, fres = info['hit'], info['n'], info['d'], info['fres']
    L = np.array([-0.45, 0.55, 0.70])
    L = L / np.linalg.norm(L)
    rdir = d - 2 * (d * n).sum(-1, keepdims=True) * n
    rl = np.clip((rdir * L).sum(-1), 0, 1)
    spec = (rl > 0.985).astype(np.float32) * 0.9 + ((rl > 0.95) & (rl <= 0.985)) * 0.18
    spec2 = np.clip((rdir * np.array([0.6, 0.3, 0.74])).sum(-1), 0, 1)
    spec += (spec2 > 0.993) * 0.45
    rim = np.clip(fres * 1.25, 0, 1)
    tw = 0.85 + 0.15 * math.sin(t * 2.3)
    img += (hit * (spec * spec_amt * tw))[..., None] * hexc('#FFFFFF') * 0.85
    img += (hit * rim * 0.25)[..., None] * hexc('#DFF6FF')
    if shimmer > 0:
        sh = np.sin(n[..., 0] * 23 + t * 1.2) * np.sin(n[..., 1] * 19 - t * 0.9)
        img += (hit * (fres > 0.25) * np.clip(sh - 0.9, 0, 1) * shimmer * 2.0)[..., None] * hexc('#FFF4D8')
    return img


def glint(img, x, y, size, amt, col=None):
    """Small 4-point sparkle (pixel-art)."""
    col = hexc('#FFFFFF') if col is None else col
    for k in range(-int(size), int(size) + 1):
        a = amt * (1 - abs(k) / (size + 1))
        for (px, py) in ((x + k, y), (x, y + k)):
            ix, iy = int(px), int(py)
            if 0 <= ix < W and 0 <= iy < H:
                img[iy, ix] += (col - img[iy, ix]) * a
