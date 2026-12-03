"""External macro world: fingertip, nail, hangnail, thumb, scissors, cotton swab, oil dropper."""
import numpy as np
from engine import (W, H, PX, PY, BAYER, P, shade, fbm, vnoise, hash2, tri_mask, dilate, erode,
                    smooth, clamp01, splat)

LOOP = 74.0
TAU = 2 * np.pi
LIGHT = np.array([-0.50, -0.55, 0.67], np.float32)
LIGHT /= np.linalg.norm(LIGHT)

# Main finger geometry (finger-local, tip-circle centre = origin, +ly toward the knuckle)
R0 = 118.0
NW = 0.70 * R0
HP0 = np.array([NW + 5, 72.0])     # hangnail upper attachment (near cuticle, lateral fold)
HP1 = np.array([NW + 7, 96.0])     # hangnail lower attachment
HT = np.array([NW + 30, 30.0])     # flap tip (lifted)
FINGER_TIP_WORLD = np.array([0.0, -150.0])
PIVOT = np.array([0.0, 620.0])

rng = np.random.default_rng(7)
BOKEH = [(rng.uniform(-40, 400), rng.uniform(-40, 680), rng.uniform(12, 42), rng.uniform(0.25, 0.7),
          int(rng.integers(1, 3)), rng.uniform(0, TAU), rng.uniform(4, 14)) for _ in range(14)]
MOTES = [(rng.uniform(0, W), rng.uniform(0, H), int(rng.integers(1, 4)), rng.uniform(0, TAU), rng.uniform(6, 22),
          rng.uniform(0.3, 1.0)) for _ in range(46)]


def sway(t):
    return 0.016 * np.sin(TAU * t * 9 / LOOP) + 0.006 * np.sin(TAU * t * 4 / LOOP + 1.0)


def finger_xf(t):
    a = sway(t)
    c, s = np.cos(a), np.sin(a)
    o = PIVOT + np.array([c * (FINGER_TIP_WORLD[0] - PIVOT[0]) - s * (FINGER_TIP_WORLD[1] - PIVOT[1]),
                          s * (FINGER_TIP_WORLD[0] - PIVOT[0]) + c * (FINGER_TIP_WORLD[1] - PIVOT[1])])
    u = np.array([-s, c])   # tip -> base axis (rotated (0,1))
    return o, u


def local_to_world(lp, o, u):
    across = np.array([u[1], -u[0]])
    return o + across * lp[0] + u * lp[1]


def to_local(X, Y, o, u):
    dx = X - o[0]
    dy = Y - o[1]
    ly = dx * u[0] + dy * u[1]
    lx = dx * u[1] - dy * u[0]
    return lx, ly


def background(img, cam, t):
    sx = PX + cam.cx * 0.08
    sy = PY + cam.cy * 0.08
    glow = np.exp(-(((sx - 70) ** 2) + ((sy - 90) ** 2)) / (2 * 260 ** 2))
    glow2 = np.exp(-(((sx - 330) ** 2) + ((sy - 600) ** 2)) / (2 * 200 ** 2))
    v = 0.10 + 0.55 * glow + 0.22 * glow2 + 0.10 * fbm(sx / 90 + t * 0.02, sy / 90, 3, 3.0)
    bgr = np.stack([P['BOKEH'][0] * 0.6, P['BOKEH'][0], P['BOKEH'][1], P['BOKEH'][2], P['BOKEH'][3]])
    img[:] = shade(bgr, np.clip(v, 0, 1))
    # soft out-of-focus bokeh discs, dithered
    for (bx, by, br, ba, lay, ph, amp) in BOKEH:
        par = 0.25 * lay
        x = bx - cam.cx * par * 0.3 + amp * np.sin(TAU * t * 2 / LOOP + ph)
        y = by - cam.cy * par * 0.3 + amp * 0.6 * np.cos(TAU * t * 3 / LOOP + ph)
        r = br * (0.85 + 0.15 * cam.zoom ** 0.3)
        d = np.hypot(PX - x, PY - y) / r
        a = ba * smooth((1.0 - d) / 0.35) * 0.55
        m = BAYER < a
        if m.any():
            img[m] = img[m] * 0.45 + P['BOKEH'][4] * 0.55 + np.array([0.06, 0.03, 0.0])


def draw_finger(img, X, Y, o, u, R, t, tone=0.0, nail=True, opts=None):
    opts = opts or {}
    k = R / R0
    nw = NW * k
    lx, ly = to_local(X, Y, o, u)
    dyc = np.where(ly < 0, ly, 0.0)
    r = np.sqrt(lx ** 2 + dyc ** 2) / R
    inside = r < 1.0
    if not inside.any():
        return inside, lx, ly
    nz = np.sqrt(np.clip(1 - r ** 2, 0, 1))
    nx_l = lx / R
    ny_l = dyc / R
    across = np.array([u[1], -u[0]])
    nxw = nx_l * across[0] + ny_l * u[0]
    nyw = nx_l * across[1] + ny_l * u[1]
    lam = np.clip(nxw * LIGHT[0] + nyw * LIGHT[1] + nz * LIGHT[2], 0, 1)
    rim = smooth((nxw - 0.55) / 0.4) * (1 - nz) * 0.9
    tex = fbm(lx / (5 * k), ly / (5 * k), 3, 11.0) - 0.5
    tex2 = vnoise(lx / (1.6 * k), ly / (1.6 * k), 4.0) - 0.5
    s = 0.06 + 0.80 * lam ** 0.9 + 0.14 * tex + 0.05 * tex2 + rim * 0.35 + tone
    # knuckle creases
    crease_band = smooth((ly - 300 * k) / (20 * k)) * smooth((420 * k - ly) / (20 * k))
    cr = np.sin((ly + 6 * np.sin(lx / (25 * k)) + 5 * fbm(lx / (30 * k), ly / (30 * k), 2, 4.0)) / (5.0 * k))
    brk = vnoise(lx / (14 * k), ly / (9 * k), 6.0) > 0.35
    s -= 0.10 * crease_band * (cr > 0.90) * brk * smooth((0.82 * R - np.abs(lx)) / (25 * k))
    s -= 0.07 * smooth((r - 0.86) / 0.14)
    redness = opts.get('redness')
    col = shade(P['SKIN'], np.clip(s, 0, 1))
    if redness is not None:
        cr2 = shade(P['SKIN_RED'], np.clip(s, 0, 1))
        use = (redness > BAYER)[..., None]
        col = np.where(use, cr2, col)
    img[inside] = col[inside]
    if not nail:
        return inside, lx, ly

    an = np.clip(np.abs(lx) / nw, 0, 1)
    ytop = -112 * k + 47 * k * an ** 2
    yprox = 88 * k + 30 * k * np.sqrt(np.clip(1 - an ** 2, 0, 1))
    nailm = inside & (np.abs(lx) < nw) & (ly > ytop) & (ly < yprox)
    # lateral fold ridge + proximal fold
    fold = inside & ~nailm & (np.abs(lx) < nw + 13 * k) & (ly > -40 * k) & (ly < yprox + 22 * k)
    if fold.any():
        sf = s + 0.09 * np.sin(np.clip((np.abs(lx) - nw) / (13 * k), 0, 1) * np.pi)
        img[fold] = shade(P['SKIN'], np.clip(sf, 0, 1))[fold]
    cut = inside & ~nailm & (np.abs(lx) < nw * 0.97) & (ly >= yprox) & (ly < yprox + 6 * k)
    if cut.any():
        sc = 0.30 + 0.55 * lam + 0.12 * tex2
        img[cut] = shade(P['DRY'], np.clip(sc, 0, 1))[cut]
    groove = dilate(nailm) & ~nailm & inside
    img[groove] = P['SKIN'][2]
    # nail plate
    ncurv = np.clip(lx / (nw * 1.15), -1, 1)
    nnz = np.sqrt(1 - ncurv ** 2)
    nlam = np.clip(ncurv * LIGHT[0] * 0.8 + nnz * LIGHT[2] + 0.15, 0, 1)
    spec = np.exp(-(((lx / nw) + 0.40) / 0.09) ** 2) * smooth((ly - ytop) / (30 * k)) * smooth((yprox - ly) / (40 * k))
    spec2 = np.exp(-(((lx / nw) - 0.45) / 0.06) ** 2) * 0.35
    sn = 0.22 - 0.22 * smooth((an - 0.80) / 0.2) + 0.55 * nlam + 0.75 * spec + spec2 + 0.05 * tex2 + tone * 0.5
    yfe = -82 * k + 30 * k * an ** 2
    free = nailm & (ly < yfe)
    lun = nailm & (((lx / (0.55 * nw)) ** 2 + ((ly - 118 * k) / (28 * k)) ** 2) < 1)
    bed = nailm & ~free & ~lun
    img[bed] = shade(P['NAILBED'], np.clip(sn, 0, 1))[bed]
    img[lun] = shade(P['NAILFREE'], np.clip(sn * 0.75 + 0.05, 0, 1))[lun]
    img[free] = shade(P['NAILFREE'], np.clip(sn * 0.9 + 0.1, 0, 1))[free]
    # subtle longitudinal ridges on nail
    ridge = nailm & (np.sin(lx / (3.1 * k)) > 0.93) & (spec < 0.3)
    img[ridge] = img[ridge] * 0.93
    edge = nailm & ~erode(nailm)
    img[edge] = np.where((ly[edge] < yfe[edge])[:, None], P['NAILFREE'][1], P['NAILBED'][1])
    # smile line shadow
    sm = nailm & (np.abs(ly - yfe) < 1.2 / max(opts.get('zoom', 1), 0.5) + 0.6)
    img[sm] = P['NAILBED'][2]
    return inside, lx, ly


def draw_flap(img, X, Y, base, tip, width, shadow=True):
    """Narrow tapered strip of torn skin from attachment 'base' to free 'tip'."""
    d = tip - base
    L = np.hypot(*d) + 1e-3
    n = np.array([-d[1], d[0]]) / L
    a = base + n * width / 2
    b = base - n * width / 2
    mid = base + d * 0.55 + n * width * 0.18
    tipq = tip
    if shadow:
        sh = tri_mask(X - 3, Y - 4, a, b, tipq)
        img[sh] = img[sh] * 0.6
    m1 = tri_mask(X, Y, a, mid, tipq) | tri_mask(X, Y, a, b, mid)
    m2 = tri_mask(X, Y, b, mid, tipq)
    m = m1 | m2
    if not m.any():
        return m
    f = ((X - base[0]) * d[0] + (Y - base[1]) * d[1]) / L ** 2
    nz = vnoise(X / 1.7, Y / 1.7, 9.0) - 0.5
    s1 = 0.42 + 0.48 * np.clip(f, 0, 1) + 0.12 * nz
    s2 = 0.18 + 0.40 * np.clip(f, 0, 1) + 0.10 * nz
    img[m1] = shade(P['DRY'], np.clip(s1, 0, 1))[m1]
    img[m2 & ~m1] = shade(P['DRY'], np.clip(s2, 0, 1))[m2 & ~m1]
    e = m & ~erode(m)
    img[e] = P['DRY'][1]
    return m


def draw_quad(X, Y, pts):
    a, b, c, d = pts
    return tri_mask(X, Y, a, b, c) | tri_mask(X, Y, a, c, d)


def draw_scissors(img, X, Y, pivot, ang, opening):
    order = [(-1, ang - opening / 2), (1, ang + opening / 2)]
    for side, a in order:
        du = np.array([np.cos(a), np.sin(a)])
        dv = np.array([-du[1], du[0]])
        dx = X - pivot[0]
        dy = Y - pivot[1]
        uu = dx * du[0] + dy * du[1]
        vv = dx * dv[0] + dy * dv[1]
        Lb = 66.0
        v0 = 0.0032 * np.clip(uu, 0, None) ** 2
        wb = np.where(uu > 0, 10.5 * (1 - np.clip(uu / Lb, 0, 1)) ** 0.8 + 1.2, 6.5)
        rel = (vv - v0) * side
        blade = (uu > -150) & (uu < Lb) & (rel > -wb / 2) & (rel < wb / 2)
        if not blade.any():
            continue
        g = (rel / wb + 0.5)
        s = 0.25 + 0.55 * g + 0.10 * (vnoise(uu / 6, vv / 2, 3.0) - 0.5)
        s += 0.45 * np.exp(-((g - 0.78) / 0.07) ** 2)
        s = np.where(uu < 0, s * 0.8, s)
        img[blade] = shade(P['STEEL'], np.clip(s, 0, 1))[blade]
        e = blade & ~erode(blade)
        img[e] = P['STEEL'][0]
    d = np.hypot(X - pivot[0], Y - pivot[1])
    sc = d < 5.0
    img[sc] = shade(P['STEEL'], np.clip(0.55 - (Y - pivot[1]) / 10 + 0.3 * (X - pivot[0]) / -10, 0, 1))[sc]
    img[(d < 5.0) & (d > 3.9)] = P['STEEL'][1]
    img[(d < 1.2)] = P['STEEL'][0]


def draw_swab(img, X, Y, c, ang):
    du = np.array([np.cos(ang), np.sin(ang)])
    dv = np.array([-du[1], du[0]])
    dx = X - c[0]
    dy = Y - c[1]
    uu = dx * du[0] + dy * du[1]
    vv = dx * dv[0] + dy * dv[1]
    stick = (uu > 8) & (np.abs(vv) < 2.6)
    img[stick] = shade(P['COTTON'], np.clip(0.55 + vv / 6, 0, 1))[stick]
    rr = np.sqrt((uu / 17) ** 2 + (vv / 10) ** 2)
    fuzz = 0.12 * (vnoise(uu / 2.2, vv / 2.2, 5.0) - 0.5)
    head = rr < 1 + fuzz
    s = 0.85 - 0.4 * np.clip((vv + uu * 0.3) / 14, -1, 1) * 0.5 + 0.15 * (vnoise(uu / 1.5, vv / 1.5, 8.0) - 0.5)
    img[head] = shade(P['COTTON'], np.clip(s, 0, 1))[head]


def draw_dropper(img, X, Y, tipx, tipy):
    dx = X - tipx
    dy = Y - tipy
    w = np.where(dy > -18, 2.5 + (-dy) * 0.13, 5.2)
    tube = (dy < 0) & (np.abs(dx) < w)
    s = 0.35 + 0.45 * (dx / (w + 1e-3)) * -0.6 + 0.25 * np.exp(-((dx / (w + 1e-3) + 0.45) / 0.15) ** 2)
    img[tube] = shade(P['GLASS'], np.clip(s, 0, 1))[tube]
    oil = tube & (dy > -40) & (np.abs(dx) < w - 1.5)
    img[oil] = shade(P['GOLD'], np.clip(s + 0.1, 0, 1))[oil]
    e = tube & ~erode(tube)
    img[e] = P['GLASS'][0]


def draw_drop(img, X, Y, c, r, emis=None):
    d = np.hypot(X - c[0], (Y - c[1]) * 0.9)
    m = d < r
    if m.any():
        s = 0.5 + 0.4 * (-(X - c[0]) - (Y - c[1])) / (r * 1.6)
        img[m] = shade(P['GOLD'], np.clip(s, 0, 1))[m]
        hl = m & (np.hypot(X - c[0] + r * 0.35, Y - c[1] + r * 0.35) < r * 0.28)
        img[hl] = P['GOLD'][6]


def render(t, st, cam):
    """st: dict of state values for this frame."""
    img = np.zeros((H, W, 3), np.float32)
    emis = np.zeros((H, W, 3), np.float32)
    labels = []
    X, Y = cam.world()
    background(img, cam, t)
    o, u = finger_xf(t)
    zoom = cam.zoom

    # dryness / redness fields near hangnail
    p0w = local_to_world(HP0, o, u)
    p1w = local_to_world(HP1, o, u)
    tipw = local_to_world(HT, o, u)
    dist_h = np.hypot(X - (p0w[0] + p1w[0]) / 2, Y - (p0w[1] + p1w[1]) / 2)
    red_amt = st.get('redness', 0.0)
    redness = None
    if red_amt > 0:
        redness = clamp01(red_amt * (1 - dist_h / 55.0)) * 0.95
    inside, lx, ly = draw_finger(img, X, Y, o, u, R0, t, opts={'redness': redness, 'zoom': zoom})

    # dry flakes along the lateral fold
    dry = st.get('dry', 0.0)
    if dry > 0:
        fold_d = np.abs(lx - (NW + 7)) + np.clip(np.abs(ly - 80) - 40, 0, None)
        fl = inside & (fold_d < 9) & (vnoise(lx / 1.3, ly / 1.3, 21.0) > 0.88 - 0.05 * dry) & (BAYER < dry * 0.8)
        img[fl] = P['DRY'][5]
        fl2 = inside & (fold_d < 11) & (vnoise(lx / 3.0, ly / 3.0, 31.0) > 0.70) & (BAYER < dry * 0.5)
        img[fl2] = img[fl2] * 0.6 + P['DRY'][4] * 0.4

    mode = st['mode']
    # raw strip from the pull
    tear = st.get('tear', 0.0)
    if tear > 0:
        top = HP0
        bot = HP1 + np.array([2.0, 46.0 * tear])
        quad = [local_to_world(top + np.array([-2.5, 0]), o, u), local_to_world(top + np.array([3.0, 0]), o, u),
                local_to_world(bot + np.array([2.5, 0]), o, u), local_to_world(bot + np.array([-2.5, 0]), o, u)]
        m = draw_quad(X, Y, quad)
        if m.any():
            s = 0.45 + 0.35 * np.sin(ly / 3.0) * 0.3 + 0.25 * (vnoise(lx / 1.3, ly / 1.3, 2.0) - 0.3)
            img[m] = shade(P['RAW'], np.clip(s, 0, 1))[m]
            e = dilate(m) & ~m & inside
            img[e] = shade(P['SKIN_RED'], np.full(m.shape, 0.55))[e]
            glint = m & (vnoise(lx / 0.9, ly / 0.9 + t * 0.4, 5.0) > 0.86)
            img[glint] = P['RAW'][6]
    bead = st.get('bead', 0.0)
    if bead > 0:
        bc = local_to_world(HP0 + np.array([1.0, 6.0]), o, u)
        d = np.hypot(X - bc[0], Y - bc[1])
        m = d < 3.6 * bead
        img[m] = shade(P['BLOOD'], np.clip(0.55 - (Y - bc[1]) / 8 - (X - bc[0]) / 10, 0, 1))[m]
        img[m & (np.hypot(X - bc[0] + 1.1, Y - bc[1] + 1.1) < 1.0)] = P['BLOOD'][6]

    # hangnail flap
    if mode in ('intact', 'pull', 'care'):
        flap_tip = st.get('flap_tip', tipw)
        if st.get('flap_attached', True):
            bl = (HP0 + HP1) / 2 + np.array([1.0, 46.0 * tear + 4.0 * tear])
            fm = draw_flap(img, X, Y, local_to_world(bl, o, u), flap_tip, 10.0 - 3.0 * tear)
        if mode == 'intact' and st.get('hang_label', 0) > 0:
            labels.append(dict(text='HANGNAIL', anchor=cam.to_screen(*((tipw + p0w) / 2)), a=st['hang_label'],
                               side='left'))
    if st.get('trimmed', False):
        # tiny clean trimmed base
        m = tri_mask(X, Y, p0w, p1w, local_to_world(HP0 + np.array([4.0, 10.0]), o, u))
        img[m] = P['DRY'][3]
    fall = st.get('fall')
    if fall is not None:
        tau, alpha = fall
        off = np.array([10 * tau, 75 * tau * tau + 6 * tau])
        rot = 0.9 * tau
        cen = (p0w + p1w + tipw) / 3
        def rt(p):
            q = p - cen
            c, s = np.cos(rot), np.sin(rot)
            return cen + np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]]) + off
        base = (p0w + p1w) / 2
        dd = tipw - base
        nn = np.array([-dd[1], dd[0]]) / (np.hypot(*dd) + 1e-3)
        m = tri_mask(X, Y, rt(base + nn * 5), rt(base - nn * 5), rt(tipw))
        m &= BAYER < alpha
        img[m] = shade(P['DRY'], np.full(m.shape, 0.6))[m]

    # oil sheen
    sheen = st.get('sheen', 0.0)
    if sheen > 0:
        sc = local_to_world(np.array([NW - 2, 92.0]), o, u)
        rx, ry = 20 + 50 * sheen, 14 + 36 * sheen
        d = np.sqrt(((X - sc[0]) / rx) ** 2 + ((Y - sc[1]) / ry) ** 2)
        a = clamp01(1 - d) * st.get('sheen_a', 1.0)
        gl = inside & (vnoise(X / 3.0, Y / 3.0, 77.0) > 0.62) & (BAYER < a * 0.9)
        img[gl] = img[gl] * 0.5 + P['GOLD'][5] * 0.5
        emis[inside] += (np.array([0.9, 0.65, 0.25]) * 0.10 * a[..., None])[inside]

    # thumb (other hand) + its shadow
    th = st.get('thumb')
    if th is not None:
        Q, ud = th
        Rt = 98.0
        ot = Q + ud * Rt
        lxs, lys = to_local(X - 9, Y - 12, ot, ud)
        shm = (np.sqrt(lxs ** 2 + np.where(lys < 0, lys, 0) ** 2) < Rt) & inside
        img[shm] = img[shm] * 0.55
        draw_finger(img, X, Y, ot, ud, Rt, t, tone=-0.06, opts={'zoom': zoom})

    sc = st.get('scissors')
    if sc is not None:
        draw_scissors(img, X, Y, *sc)
    sw = st.get('swab')
    if sw is not None:
        draw_swab(img, X, Y, *sw)
    dr = st.get('dropper')
    if dr is not None:
        draw_dropper(img, X, Y, *dr)
    dp = st.get('drop')
    if dp is not None:
        draw_drop(img, X, Y, *dp)

    # sting ring
    sting = st.get('sting')
    if sting is not None:
        for (tau, amp) in sting:
            if 0 <= tau <= 1:
                rr = 5 + 80 * (1 - (1 - tau) ** 2)
                d = np.abs(np.hypot(X - p0w[0], Y - p0w[1]) - rr) * zoom
                ring = np.clip(1 - d / 2.2, 0, 1) * (1 - tau) ** 1.5 * amp
                emis += ring[..., None] * np.array([1.0, 0.22, 0.18])
    # sparkles (clean)
    for (sx, sy, a) in st.get('sparkles', []):
        ssx, ssy = cam.to_screen(sx, sy)
        for dx_, dy_, f in ((0, 0, 1), (1, 0, .6), (-1, 0, .6), (0, 1, .6), (0, -1, .6), (2, 0, .25), (-2, 0, .25), (0, 2, .25), (0, -2, .25)):
            ix, iy = int(ssx + dx_), int(ssy + dy_)
            if 0 <= ix < W and 0 <= iy < H:
                emis[iy, ix] += np.array([1.0, 0.92, 0.75]) * a * f

    # floating dust motes (macro atmosphere)
    for (mx, my, lay, ph, amp, br) in MOTES:
        x = (mx + amp * np.sin(TAU * t * lay / LOOP + ph) - cam.cx * 0.05 * lay) % W
        y = (my - (TAU * 0 + t * 0) + amp * np.cos(TAU * t * (lay + 1) / LOOP + ph)) % H
        a = br * (0.5 + 0.5 * np.sin(TAU * t * (lay + 3) / LOOP + ph * 3))
        ix, iy = int(x), int(y)
        emis[iy, ix] += np.array([1.0, 0.78, 0.5]) * 0.30 * a
    return img, emis, labels, dict(p0=p0w, p1=p1w, tip=tipw, o=o, u=u)
