"""Internal BioPixel world: longitudinal cross-section of the little toe.
World units: toe axis along y=0, toe tip at x~161 (right), foot continues to the left.
"""
import numpy as np
from bp_core import *

AX, RA = -720.0, 86.0
BX, RB = 95.0, 66.0
X0_WARP = -40.0

# palette
BG_A = C(0.025, 0.07, 0.085)
BG_B = C(0.12, 0.03, 0.06)
EPI = C(0.90, 0.56, 0.52)
DERM = C(0.70, 0.26, 0.30)
SUB = C(0.80, 0.40, 0.36)
FAT = C(0.96, 0.70, 0.50)
MEMB = C(0.42, 0.10, 0.17)
BONE_C = C(0.95, 0.89, 0.76)
BONE_S = C(0.36, 0.42, 0.44)
TRAB = C(0.84, 0.68, 0.50)
MARROW = C(0.55, 0.13, 0.18)
CART = C(0.62, 0.86, 0.84)
NERVE = C(0.98, 0.80, 0.45)
NERVE_D = C(0.55, 0.32, 0.16)
ART = C(0.88, 0.12, 0.16)
VEIN = C(0.40, 0.09, 0.22)
NAIL = C(0.96, 0.84, 0.80)
WOOD = C(0.30, 0.17, 0.09)
GOLD = C(1.0, 0.78, 0.38)
AMBER = C(1.0, 0.70, 0.30)
BRUISE = C(0.28, 0.06, 0.20)
BRUISE_OLD = C(0.55, 0.55, 0.22)

RUPT = (118.0, 47.0)      # ruptured capillary point (lower dermis near tip)


def rfun(x, swell=0.0):
    x = np.asarray(x, F32)
    base = RA + (RB - RA) * (np.minimum(x, BX) - AX) / (BX - AX)
    return base + swell * 15.0 * smooth(-160, 40, x)


def toe_sdf(X, Y, swell=0.0):
    r = rfun(X, swell)
    rb = RB + swell * 15.0
    return np.where(X <= BX, np.abs(Y) - r, np.sqrt((X - BX) ** 2 + Y * Y) - rb)


def tip_x(swell=0.0):
    return BX + RB + swell * 15.0


class Warp:
    """Compression (chair surface pushing into tip) + swelling stretch."""

    def __init__(self, st):
        self.bx = st.get('block_x')
        self.sw = st.get('swell', 0.0)
        tx = tip_x(self.sw)
        self.on = self.bx is not None and self.bx < tx
        if self.on:
            self.k = (tx - X0_WARP) / (self.bx - X0_WARP)
            self.bulge = 0.16 * (tx - self.bx) / 30.0
        else:
            self.k, self.bulge = 1.0, 0.0

    def inv(self, X, Y):
        Xs, Ys = X, Y
        if self.on:
            w = smooth(X0_WARP, self.bx, X)
            Xs = np.where(X > X0_WARP, X0_WARP + (X - X0_WARP) * self.k, X)
            Ys = Y / (1 + self.bulge * w)
        return Xs, Ys

    def fwd(self, xs, ys):
        x, y = xs, ys
        if self.on:
            if xs > X0_WARP:
                x = X0_WARP + (xs - X0_WARP) / self.k
            y = ys * (1 + self.bulge * sm(X0_WARP, self.bx, x))
        return x, y


# ------------------------------------------------------------ static paths
def skin_path(sign, depth, swell=0.0, x_from=-760, step=30.0):
    pts = []
    x = x_from
    while x < BX:
        pts.append((x, sign * (float(rfun(x, swell)) - depth)))
        x += step
    rb = RB + swell * 15.0 - depth
    for a in np.linspace(0, 90, 7)[1:]:
        th = np.radians(a)
        pts.append((BX + rb * np.sin(th), sign * rb * np.cos(th)))
    return pts


def nerve_path(sign):
    return [(-760, sign * 46), (-400, sign * 47), (-200, sign * 47), (-60, sign * 45), (40, sign * 40),
            (96, sign * 31), (128, sign * 17), (140, sign * 4)]


def artery_path(sign):
    return [(-760, sign * 33), (-300, sign * 34), (-60, sign * 33), (60, sign * 28), (112, sign * 18), (124, sign * 6)]


def vein_path(sign):
    return [(-760, sign * 25), (-300, sign * 26), (-40, sign * 25), (60, sign * 21), (104, sign * 12)]


def endings(swell=0.0):
    """Free nerve endings: list of (polyline, receptor point)."""
    out = []
    rng = np.random.RandomState(11)
    for sign in (1, -1):
        for x in np.arange(-230, 92, 21):
            x0 = x + rng.uniform(-4, 4)
            ny = sign * (46 - 6 * sm(-60, 96, x0))
            ex = x0 + rng.uniform(6, 14)
            ey = sign * (float(rfun(ex, swell)) - 8 - rng.uniform(0, 3))
            mx, my = (x0 + ex) / 2 + rng.uniform(-4, 4), (ny + ey) / 2
            out.append(([(x0, ny), (mx, my), (ex, ey)], (ex, ey)))
    for a in np.arange(-62, 63, 14):
        th = np.radians(a)
        rb = RB + swell * 15.0 - 8
        ex, ey = BX + rb * np.cos(th), rb * np.sin(th)
        sx, sy = 124 + 6 * np.cos(th), 0.55 * ey
        out.append(([(sx, sy), ((sx + ex) / 2, (sy + ey) / 2 + 2), (ex, ey)], (ex, ey)))
    return out


def cap_loops(swell=0.0):
    segs = []
    for sign in (1, -1):
        for x in np.arange(-240, 94, 17):
            r = float(rfun(x, swell))
            segs.append(((x, sign * (r - 17)), (x + 3, sign * (r - 8.5))))
    return segs


FRACTURE = [(-6, -24), (-10, -12), (-4, -4), (-12, 6), (-7, 14), (-13, 25)]


# ------------------------------------------------------------ shading
def bone_sdf(X, Y):
    Yb = Y / 0.92
    prox = cone(X, Yb, -330, 0, 21, -126, 0, 19)
    prox = smin(prox, circ(X, Yb, -122, 0, 26), 8)
    mid = cone(X, Yb, -62, 0, 22, 2, 0, 17)
    mid = smin(mid, circ(X, Yb, -62, 0, 24), 6)
    mid = smin(mid, circ(X, Yb, 3, 0, 20), 6)
    dist = cone(X, Yb, 50, 0, 19, 108, 0, 12)
    dist = smin(dist, circ(X, Yb, 50, 0, 20), 6)
    dist = smin(dist, circ(X, Yb, 114, 0, 15.5), 7)
    d = np.minimum(np.minimum(prox, mid), dist) * 0.92
    return d, dist * 0.92


JOINTS = [-91.0, 27.0]


def render_internal(cam, st):
    t = st['t']
    X, Y = cam.grid()
    wp = Warp(st)
    Xs, Ys = wp.inv(X, Y)
    sw = st.get('swell', 0.0)
    Ys = Ys / (1 + 0.10 * sw * smooth(-160, 40, Xs))
    view = cam.view(40)

    d = toe_sdf(Xs, Ys, sw)
    depth = -d
    inside = d < 0

    # ---------------- background (outside the toe) with parallax depth layers
    gy = clamp01((Y - cam.cy) / 900 + 0.5)
    bg = mix(BG_A, BG_B, clamp01(gy * 0.9 + 0.25 * fbm(X * 0.004, Y * 0.004, 2, 3)))
    PX = cam.cx * 0.55 + (X - cam.cx) * 0.55
    PY = cam.cy * 0.55 + (Y - cam.cy) * 0.55
    f1, f2, cid = voronoi(PX / 46 + t * 0.03, PY / 46, 5)
    far = smooth(0.12, 0.0, f2 - f1)
    bg = bg + (far * 0.05)[..., None] * C(0.6, 0.35, 0.4) + (smooth(0.5, 0.0, f1) * 0.035)[..., None] * C(0.3, 0.6, 0.6)
    img = bg

    # ---------------- subcutaneous soft tissue (fat lobules)
    f1, f2, cid = voronoi(Xs / 17.0, Ys / 17.0, 21)
    edge = f2 - f1
    memb = smooth(0.09, 0.02, edge)
    cell = mix(SUB, FAT, clamp01(0.25 + 0.6 * cid))
    cell = cell * (0.78 + 0.32 * smooth(0.65, 0.05, f1))[..., None]
    # tiny nuclei
    nuc = smooth(0.12, 0.07, f1) * (cid > 0.55)
    cell = mix(cell, C(0.55, 0.18, 0.25), nuc * 0.7)
    sub = mix(cell, MEMB, memb * 0.85)
    # damage (crushed cells near impact)
    dmg = st.get('damage', 0.0)
    if dmg > 0:
        reg = smooth(95, 35, np.sqrt((Xs - 150) ** 2 + (Ys * 0.8) ** 2))
        hit = (cid < dmg * 0.6) * reg
        fl = 0.75 + 0.25 * np.sin(t * 9 + cid * 40)
        crushed = mix(C(0.38, 0.06, 0.12), C(0.62, 0.12, 0.16), cid) * fl[..., None]
        crack = smooth(0.04, 0.0, np.abs(vnoise(Xs * 0.7, Ys * 0.7, 9) - 0.5)) * hit
        sub = mix(sub, crushed, hit * 0.95)
        sub = sub + (hit * (1 - st.get('repair', 0.0)) * 0.12 * (0.5 + 0.5 * np.sin(t * 7 + cid * 20)))[..., None] * C(1.0, 0.2, 0.1)
        sub = mix(sub, C(0.15, 0.02, 0.05), crack * 0.8)
        rep = st.get('repair', 0.0)
        if rep > 0:
            sub = mix(sub, cell * 1.06 + C(0.05, 0.04, 0.0), hit * rep)
    # dermis
    fib = fbm(Xs * 0.06, Ys * 0.30 + np.sign(Ys) * Xs * 0.02, 3, 41)
    derm = DERM * (0.78 + 0.45 * fib)[..., None]
    # epidermis
    ep = EPI * (0.85 + 0.12 * np.sin(depth * 2.6) + 0.12 * vnoise(Xs * 0.5, Ys * 0.5, 2))[..., None]
    ep = mix(ep, C(1.0, 0.80, 0.74), smooth(2.0, 0.0, depth) * 0.6)
    tis = np.where((depth < 7.5)[..., None], ep, np.where((depth < 23)[..., None], derm, sub))
    tis = mix(tis, MEMB * 0.9, smooth(1.0, 0.0, np.abs(depth - 7.5)) * 0.5)
    # nail plate (top of distal toe)
    nail = (Ys < 0) & (depth < 8.5) & (Xs > 42) & (Xs < 150) & (np.arctan2(-Ys, Xs - BX) > 0.55)
    nailc = mix(NAIL, C(1.0, 0.95, 0.92), smooth(3, 0, depth) * 0.7) * (0.9 + 0.1 * np.sin(Xs * 0.4))[..., None]
    tis = np.where(nail[..., None], nailc, tis)

    # ---------------- bone
    bd, bdist = bone_sdf(Xs, Ys)
    binside = bd < 0
    bdep = -bd
    g1, g2, gid = voronoi(Xs / 6.5, Ys / 6.5, 77)
    pore = smooth(0.30, 0.42, g1)
    trab = mix(MARROW, TRAB, pore)
    lam = 0.92 + 0.08 * np.sin(Ys * 1.4 + vnoise(Xs * 0.1, Ys * 0.1, 3) * 3)
    cort = BONE_C * lam[..., None]
    bone = np.where((bdep < 6.0)[..., None], cort, trab)
    bone = mix(bone, BONE_S, smooth(-1.2, 1.2, -bdep + 1.2) * 0.6)
    near_j = np.zeros_like(Xs)
    for jx in JOINTS:
        near_j = np.maximum(near_j, smooth(16, 6, np.abs(Xs - jx)))
    bone = mix(bone, CART, near_j * smooth(5, 1.5, bdep))
    # periosteal shadow / AO around bone
    ao = smooth(14, 0, bd) * (bd > 0)
    tis = tis * (1 - 0.35 * ao)[..., None]
    # joint glow
    for jx in JOINTS:
        jg = np.exp(-(((Xs - jx) / 5) ** 2 + (Ys / 20) ** 2))
        tis = tis + (jg * 0.25)[..., None] * CART
    bf = st.get('bone_force', 0.0)
    if bf > 0:
        heat = np.exp(-((Xs - 128) / 55) ** 2) * bf
        band = 0.6 + 0.4 * np.sin(Xs * 0.25 + t * 30)
        bone = bone + (heat * band)[..., None] * C(1.0, 0.55, 0.18) * 1.5
    tis = np.where(binside[..., None], bone, tis)

    # ---------------- vessels & nerves
    infl = st.get('inflam', 0.0)
    vw = 1.0 + 0.45 * infl
    for sign in (1, -1):
        dv, _ = poly_dist(Xs, Ys, vein_path(sign), view, 12)
        m = smooth(3.6 * vw + 0.6, 3.6 * vw - 0.6, dv) * inside
        vc = VEIN * (0.8 + 0.5 * smooth(3.6 * vw, 0, dv))[..., None]
        tis = mix(tis, vc, m)
        da, _ = poly_dist(Xs, Ys, artery_path(sign), view, 12)
        m = smooth(3.0 * vw + 0.6, 3.0 * vw - 0.6, da) * inside
        ac = ART * (0.75 + 0.6 * smooth(3.0 * vw, 0, da))[..., None]
        tis = mix(tis, ac, m)
        dp, _ = poly_dist(Xs, Ys, skin_path(sign, 16.5, sw), view, 8)
        m = smooth(1.9 * vw + 0.5, 1.9 * vw - 0.5, dp) * inside
        tis = mix(tis, C(0.95, 0.22, 0.24), m)
    # capillary loops
    dl = np.full(X.shape, 1e9, F32)
    vx0, vy0, vx1, vy1 = view
    for (a, b) in cap_loops(sw):
        if max(a[0], b[0]) < vx0 or min(a[0], b[0]) > vx1 or max(a[1], b[1]) < vy0 or min(a[1], b[1]) > vy1:
            continue
        dd, _ = seg_dist(Xs, Ys, a[0], a[1], b[0], b[1])
        dl = np.minimum(dl, dd)
    tis = mix(tis, C(0.92, 0.26, 0.28), smooth(1.6 * vw, 0.8 * vw, dl) * inside)
    # rupture gap glow
    rup = st.get('rupture', 0.0)
    if rup > 0:
        rg = np.exp(-(((Xs - RUPT[0]) ** 2 + (Ys - RUPT[1]) ** 2) / (2 * 3.0 ** 2)))
        tis = tis + (rg * rup * 0.8)[..., None] * C(1.0, 0.35, 0.25)

    # bruise cloud (under the skin, around rupture)
    br = st.get('bruise', 0.0)
    if br > 0:
        old = st.get('bruise_old', 0.0)
        rad = 16 + 52 * br
        dd = np.sqrt(((Xs - RUPT[0] + 6) / 1.25) ** 2 + (Ys - RUPT[1] + 4) ** 2)
        n = fbm(Xs * 0.06, Ys * 0.06, 3, 61)
        dens = smooth(rad, rad * 0.25, dd + (n - 0.5) * 30) * br * inside
        dens = dens * (1 - smooth(3.0, 0.0, depth) * 0.3)
        bcol = mix(BRUISE, BRUISE_OLD, old)
        tis = mix(tis, bcol * (0.8 + 0.4 * n)[..., None], np.minimum(dens * 1.5, 1.0) * 0.88 * (1 - 0.45 * old))

    # nerves on top
    nglow = st.get('nerve_glow', 0.0)
    for sign in (1, -1):
        dn, sn = poly_dist(Xs, Ys, nerve_path(sign), view, 12)
        r_n = 3.2
        m = smooth(r_n + 0.6, r_n - 0.6, dn) * inside
        myel = 0.85 + 0.15 * smooth(0.6, 0.9, np.abs(np.sin(sn * 0.35)))
        nc = mix(NERVE_D, NERVE, smooth(r_n, 0.5, dn)) * myel[..., None]
        nc = nc + nglow * C(0.5, 0.35, 0.1)
        tis = mix(tis, nc, m)
    de = np.full(X.shape, 1e9, F32)
    for pts, _ in endings(sw):
        if max(p[0] for p in pts) < vx0 or min(p[0] for p in pts) > vx1:
            continue
        dd, _ = poly_dist(Xs, Ys, pts)
        de = np.minimum(de, dd)
    sens = st.get('sens', 0.0)
    ec = NERVE * (0.85 + 0.6 * nglow + 0.5 * sens * (0.6 + 0.4 * np.sin(t * 8)))
    tis = mix(tis, ec, smooth(1.5, 0.6, de) * inside)

    # fracture warning
    fr = st.get('fracture', 0.0)
    if fr > 0:
        df, sf = poly_dist(Xs, Ys, FRACTURE)
        L = poly_len(FRACTURE)
        reveal = sf < fr * L * 1.05
        crack = smooth(1.3, 0.5, df) * reveal * binside
        tis = mix(tis, C(0.18, 0.02, 0.04), crack)
        pul = 0.6 + 0.4 * np.sin(t * 12)
        tis = tis + (np.exp(-df / 6.0) * reveal * pul * fr)[..., None] * C(1.0, 0.25, 0.12) * 0.8

    # ---------------- lighting of the tissue volume
    lightv = 0.86 + 0.22 * clamp01(-Ys / 120 + 0.3) + 0.10 * smooth(0, 30, depth)
    tis = tis * lightv[..., None]
    rim = smooth(0.0, -3.0, d) * smooth(-6.0, -1.0, d)
    tis = tis + (rim * 0.15)[..., None] * C(1.0, 0.7, 0.65)
    # inflammation warmth (pulsing)
    if infl > 0:
        pul = 0.75 + 0.25 * np.sin(t * 6.3)
        w = infl * pul * smooth(-150, 60, Xs)
        tis = mix(tis, tis * C(1.25, 0.82, 0.70) + C(0.10, 0.02, 0.0), w * 0.8)
    hg = st.get('heal_glow', 0.0)
    if hg > 0:
        tis = mix(tis, tis * C(1.05, 0.95, 0.88) + C(0.05, 0.04, 0.01), hg)

    img = np.where(inside[..., None], tis, img)
    # outer membrane highlight
    shine = 0.55 + 0.45 * st.get('skin_shine', 0.0) * (0.6 + 0.4 * np.sin(Xs * 0.08 - t * 6))
    img = mix(img, C(1.0, 0.86, 0.78), clamp01(smooth(1.4 + st.get('skin_shine', 0.0), 0.0, np.abs(d)) * shine))
    # outer glow halo
    halo = smooth(30, 0, d) * (d > 0) * 0.10
    img = img + halo[..., None] * C(0.9, 0.35, 0.35)

    # ---------------- compression: chair surface block + shock rings
    bx = st.get('block_x')
    if bx is not None:
        blk = X > bx
        wg = fbm(X * 0.02, Y * 0.18, 3, 90)
        wc = mix(C(0.14, 0.07, 0.04), C(0.42, 0.24, 0.12), clamp01(0.2 + 0.9 * wg))
        wc = mix(wc, C(0.75, 0.48, 0.25), smooth(4, 0, X - bx) * 0.8)
        img = np.where(blk[..., None], wc, img)
    for sh in st.get('shocks', []):
        sdt, cx0, cy0, sc = sh
        if sdt < 0 or sdt > 1.4:
            continue
        dist = np.sqrt((X - cx0) ** 2 + ((Y - cy0) * 1.25) ** 2) / sc
        front = 210 * sdt ** 0.8
        ring = np.exp(-((dist - front) / (5 + 10 * sdt)) ** 2) * np.exp(-sdt * 2.2) * ((X < cx0 + 4) | (sc < 1))
        img = img + (ring * 0.9)[..., None] * C(1.0, 0.72, 0.38)
    stress = st.get('stress', 0.0)
    if stress > 0 and bx is not None:
        dist = np.sqrt((X - bx) ** 2 + (Y * 1.2) ** 2)
        iso = smooth(0.25, 0.0, np.abs(((dist - t * 60) / 18) % 1 - 0.5) - 0.25)
        fall = smooth(170, 10, dist) * inside * (X < bx)
        img = img + (iso * fall * stress * 0.35)[..., None] * C(1.0, 0.6, 0.25)

    return img, wp


# ------------------------------------------------------------ particle systems
_rng = np.random.RandomState(7)
FLOW = {sign: [( _rng.uniform(0, 1), _rng.uniform(0.85, 1.15), _rng.uniform(-1.6, 1.6)) for _ in range(70)] for sign in (1, -1)}
PLEX = {sign: [(_rng.uniform(0, 1), _rng.uniform(0.8, 1.2), _rng.uniform(-0.6, 0.6)) for _ in range(110)] for sign in (1, -1)}
LEAK = []
for i in range(90):
    b = 28.45 + _rng.uniform(0, 3.2)
    ang = _rng.uniform(-np.pi * 0.95, np.pi * 0.95)
    dist = _rng.uniform(6, 52) * (0.6 + 0.4 * abs(np.cos(ang)))
    a = 47.6 + _rng.uniform(0, 5.0)  # absorbed / cleared
    LEAK.append((b, ang, dist, a, _rng.uniform(0, 6.28)))
FLUID = [(_rng.uniform(-140, 140), _rng.choice([-1, 1]), _rng.uniform(0, 6.28), _rng.uniform(39.4, 42.5), _rng.uniform(4, 16)) for _ in range(70)]
IMMUNE = [(_rng.uniform(-60, 20), _rng.uniform(-10, 40), _rng.uniform(0, 6.28)) for _ in range(9)]


def leak_pos(i, t):
    b, ang, dist, a, ph = LEAK[i]
    if t < b:
        return None
    k = 1 - np.exp(-(t - b) * 1.4)
    x = RUPT[0] + np.cos(ang) * dist * k + np.sin(t * 0.7 + ph) * 1.2
    y = RUPT[1] + np.sin(ang) * dist * k * 0.75 + np.cos(t * 0.6 + ph) * 1.0
    # keep inside dermis/subcut
    if x <= BX:
        r = float(rfun(x))
        y = float(np.clip(y, -(r - 7), r - 7))
    else:
        dx, dy = x - BX, y
        rr = np.hypot(dx, dy)
        if rr > RB - 7:
            x = BX + dx / rr * (RB - 7); y = dy / rr * (RB - 7)
    return x, y


def draw_particles(buf, cam, st, wp):
    t = st['t']
    z = cam.zoom
    vx0, vy0, vx1, vy1 = cam.view(20)
    sw = st.get('swell', 0.0)
    infl = st.get('inflam', 0.0)

    def S(x, y):
        x2, y2 = wp.fwd(x, y)
        y2 = y2 * (1 + 0.10 * sw * sm(-160, 40, x2))
        return cam.to_screen(x2, y2)

    # blood flow in arteries
    for sign in (1, -1):
        path = artery_path(sign)
        L = poly_len(path)
        for (p0, sp, off) in FLOW[sign]:
            s = ((p0 * L + t * 70 * sp) % L)
            (px, py), tg = poly_at(path, s)
            px += -tg[1] * off; py += tg[0] * off
            if not (vx0 < px < vx1 and vy0 < py < vy1):
                continue
            sx, sy = S(px, py)
            rbc(buf, sx, sy, 2.2 * z * (1 + 0.3 * infl), C(0.92, 0.16, 0.18), ang=np.arctan2(tg[1], tg[0]), squash=0.7)
        path = skin_path(sign, 16.5, sw)
        L = poly_len(path)
        for (p0, sp, off) in PLEX[sign]:
            s = ((p0 * L + t * 40 * sp) % L)
            (px, py), tg = poly_at(path, s)
            if not (vx0 < px < vx1 and vy0 < py < vy1):
                continue
            if st.get('rupture', 0) > 0 and sign == 1 and abs(px - RUPT[0]) < 6:
                continue
            sx, sy = S(px + off * -tg[1], py + off * tg[0])
            rbc(buf, sx, sy, 1.25 * z, C(0.95, 0.2, 0.22), ang=np.arctan2(tg[1], tg[0]), squash=0.75)

    # leaked red blood cells
    if st.get('leak', False):
        for i in range(len(LEAK)):
            p = leak_pos(i, t)
            if p is None:
                continue
            b, ang, dist, a, ph = LEAK[i]
            fade = 1 - sm(a, a + 0.8, t) if st.get('clear', False) else 1.0
            if fade <= 0.01:
                continue
            sx, sy = S(*p)
            col = mix(C(0.85, 0.12, 0.16), C(0.45, 0.10, 0.25), sm(b + 1, b + 5, t))
            rbc(buf, sx, sy, 1.6 * z * (0.5 + 0.5 * fade), col, alpha=fade, ang=ph + t * 0.3, squash=0.8)

    # inflammatory fluid droplets
    fl = st.get('fluid', 0.0)
    if fl > 0:
        for (x, sign, ph, b, dist) in FLUID:
            if t < b:
                continue
            k = 1 - np.exp(-(t - b) * 0.9)
            px = x + np.sin(t * 0.8 + ph) * 3
            py = sign * (30 + dist * k + 6 * np.sin(ph))
            if not (vx0 < px < vx1 and vy0 < py < vy1):
                continue
            sx, sy = S(px, py)
            a = fl * sm(b, b + 0.6, t) * 0.6
            disc(buf, sx, sy, (1.4 + 0.5 * np.sin(ph)) * z, C(0.80, 0.86, 0.70), alpha=a, shade=0.5)
            glow(buf, sx - 0.4 * z, sy - 0.5 * z, 0.5 * z + 0.4, C(0.9, 1.0, 0.9), a * 0.5)

    # immune cells (macrophages) engulfing debris
    im = st.get('immune', 0.0)
    if im > 0:
        for i, (ox, oy, ph) in enumerate(IMMUNE):
            k = sm(46.4 + i * 0.15, 50.2 + i * 0.2, t)
            ang = i / len(IMMUNE) * 6.28
            tx = RUPT[0] - 4 + np.cos(ang) * 22 + np.sin(t * 0.9 + ph) * 4
            ty = RUPT[1] - 2 + np.sin(ang) * 14 + np.cos(t * 0.8 + ph) * 3
            sx0, sy0 = RUPT[0] - 120 + ox, 30 + oy * 0.5
            px, py = lerp(sx0, tx, k), lerp(sy0, ty, k)
            exitk = sm(54.0 + i * 0.1, 56.5, t)
            px -= exitk * 90
            sx, sy = S(px, py)
            blob(buf, sx, sy, 6.0 * z, C(0.80, 0.74, 0.86), t, seed=ph, alpha=im * (1 - exitk),
                 nucleus=C(0.45, 0.32, 0.60), outline=C(0.35, 0.22, 0.45))

    # signal pulses travelling along the plantar nerve (tip -> foot)
    sig = st.get('signals', [])
    path = nerve_path(1)[::-1]
    L = poly_len(path)
    for s0 in sig:
        if s0 < 0 or s0 > L:
            continue
        for k in range(7):
            ss = s0 - k * 6
            if ss < 0:
                continue
            (px, py), _ = poly_at(path, ss)
            sx, sy = S(px, py)
            a = (1 - k / 7) ** 1.5
            glow(buf, sx, sy, (2.2 + 0.4 * k) * z ** 0.7, C(1.0, 0.78, 0.35), a * 1.1)
        (px, py), _ = poly_at(path, s0)
        sx, sy = S(px, py)
        glow(buf, sx, sy, 1.2 * z ** 0.7, C(1.0, 1.0, 0.9), 1.6)

    # receptor bulbs
    act = st.get('receptors', 0.0)
    sens = st.get('sens', 0.0)
    for i, (pts, (ex, ey)) in enumerate(endings(sw)):
        if not (vx0 < ex < vx1 and vy0 < ey < vy1):
            continue
        sx, sy = S(ex, ey)
        near = np.exp(-((ex - 150) ** 2 + (ey * 0.7) ** 2) / (2 * 70 ** 2))
        a_i = act * near * (0.7 + 0.3 * np.sin(t * 17 + i))
        s_i = sens * (0.5 + 0.5 * np.sin(t * 6 + i * 0.7)) * smooth(-170, 60, np.array(ex))
        disc(buf, sx, sy, 1.5 * z ** 0.85, NERVE * (1 + a_i), shade=0.3)
        if a_i > 0.02:
            glow(buf, sx, sy, 2.5 * z ** 0.8, C(1.0, 0.85, 0.45), a_i * 1.3)
        if s_i > 0.02:
            glow(buf, sx, sy, 3.0 * z ** 0.8, C(1.0, 0.45, 0.55), float(s_i) * 0.6)

    # healing sparkles
    hs = st.get('sparkle', 0.0)
    if hs > 0:
        rng = np.random.RandomState(int(t * 8))
        for k in range(14):
            x = RUPT[0] + rng.uniform(-70, 40); y = rng.uniform(-60, 60)
            if abs(y) > float(rfun(min(x, BX))) - 4:
                continue
            sx, sy = S(x, y)
            glow(buf, sx, sy, 1.2 * z ** 0.6, GOLD, hs * rng.uniform(0.3, 1.0))

    # foreground parallax bokeh (depth layer in front of the section)
    rng = np.random.RandomState(99)
    for k in range(16):
        x = rng.uniform(-400, 300); y = rng.uniform(-300, 300); ph = rng.uniform(0, 6.28)
        x += np.sin(t * 0.3 + ph) * 20; y += np.cos(t * 0.25 + ph) * 15
        u = (x - cam.cx) * cam.zoom * 1.7 + W / 2
        v = (y - cam.cy) * cam.zoom * 1.7 + H / 2
        u = (u % (W + 80)) - 40; v = (v % (H + 80)) - 40
        glow(buf, u, v, 5 + 4 * (k % 3), C(0.9, 0.5, 0.45), 0.05)
