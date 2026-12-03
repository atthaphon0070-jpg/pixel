"""Microscopic cross-section world beside the nail: nail plate, lateral fold, skin layers,
hangnail flap, tear, nerves, capillaries, wound, bacteria, immune cells, healing."""
import numpy as np
from engine import (W, H, PX, PY, BAYER, P, shade, ramp_mix, fbm, vnoise, hash2, cellular, dilate, erode,
                    smooth, clamp01, resample_polyline, splat)

TAU = 2 * np.pi
LOOP = 74.0
NAIL_END = 150.0
NAIL_TOP = 205.0
NAIL_BOT = 247.0
A0 = 154.0  # notch start (nail side)


def ys(x):
    x = np.asarray(x, np.float32)
    return 212 - 20 * np.exp(-((x - 178) / 36) ** 2) + 0.012 * (x - 178)


def epi_th(x):
    return 44 + 9 * np.sin(x / 11.0) + 4 * np.sin(x / 5.3 + 1.0)


def trunk_y(x):
    return 440 + 14 * np.sin(x / 70.0) + 0.03 * x


# ------------------------------------------------------------------ precomputed structures
rng = np.random.default_rng(42)


def _build_capillaries():
    loops = []
    for n in range(-4, 70):
        xc = 11.0 * (1.5 * np.pi + 2 * np.pi * n)
        if xc < 132 or xc > 760:
            continue
        top = float(ys(xc) + epi_th(xc) - 6)
        bot = float(ys(xc) + 82)
        pts = [(xc - 3.2, bot)]
        for k in range(12):
            pts.append((xc - 3.2 + 0.3 * np.sin(k), bot + (top - bot) * k / 11))
        for a in np.linspace(np.pi, 0, 8):
            pts.append((xc + 3.2 * np.cos(a), top - 3.0 * np.sin(a)))
        for k in range(12):
            pts.append((xc + 3.2 + 0.3 * np.sin(k), top + (bot - top) * k / 11))
        loops.append(pts)
    plexus = [(x, float(ys(x) + 82 + 4 * np.sin(x / 23))) for x in np.linspace(-200, 780, 200)]
    # under nail longitudinal vessels
    under = [(x, NAIL_BOT + 30 + 3 * np.sin(x / 17)) for x in np.linspace(-300, 140, 80)]
    return loops, plexus, under


CAP_LOOPS, CAP_PLEXUS, CAP_UNDER = _build_capillaries()
CAP_SAMPLES = []
for pts in CAP_LOOPS + [CAP_PLEXUS, CAP_UNDER]:
    s, ss = resample_polyline(pts, 0.25)
    CAP_SAMPLES.append((s, ss))
CAP_ALL = np.concatenate([s for s, _ in CAP_SAMPLES])


def _build_nerves():
    trunk = [(x, float(trunk_y(x))) for x in np.linspace(-250, 430, 140)]
    desc = []
    for k in range(120):
        f = k / 119
        desc.append((430 + 90 * np.sin(f * 1.6) + 10 * np.sin(f * 9), float(trunk_y(430)) + f * 1000))
    trunk_full = trunk + desc[1:]
    fibers = []
    endings = []
    xs_list = np.linspace(160, 390, 10)
    for i, xt in enumerate(xs_list):
        xt = xt + rng.uniform(-10, 10)
        xs0 = xt + rng.uniform(-110, 90)
        y0 = float(trunk_y(xs0))
        yt = float(ys(xt) + epi_th(xt) + 3)
        cx = (xs0 + xt) / 2 + rng.uniform(-80, 80)
        cy = (y0 + yt) / 2 + rng.uniform(-30, 30)
        pts = []
        for f in np.linspace(0, 1, 40):
            bx = (1 - f) ** 2 * xs0 + 2 * f * (1 - f) * cx + f * f * xt
            by = (1 - f) ** 2 * y0 + 2 * f * (1 - f) * cy + f * f * yt
            bx += 9 * np.sin(f * 11 + i * 1.7) * np.sin(f * np.pi)
            pts.append((bx, by))
        twigs = []
        for j in range(int(rng.integers(3, 5))):
            ang = -np.pi / 2 + rng.uniform(-1.1, 1.1)
            ln = rng.uniform(8, 15)
            tw = [(xt, yt)]
            for k in range(1, 6):
                tw.append((xt + np.cos(ang) * ln * k / 5 + rng.uniform(-1, 1), yt + np.sin(ang) * ln * k / 5))
            twigs.append(tw)
            endings.append(tw[-1])
        fibers.append(dict(pts=pts, twigs=twigs, xs0=xs0, xt=xt))
    return trunk_full, fibers, endings


TRUNK, FIBERS, ENDINGS = _build_nerves()
TRUNK_S, TRUNK_SS = resample_polyline(TRUNK, 0.3)
NERVE_DRAW = [TRUNK_S]
for fb in FIBERS:
    NERVE_DRAW.append(resample_polyline(fb['pts'], 0.3)[0])
    for tw in fb['twigs']:
        NERVE_DRAW.append(resample_polyline(tw, 0.25)[0])
NERVE_ALL = np.concatenate(NERVE_DRAW)
# trunk thickness: mark trunk samples
NERVE_TRUNK_N = len(TRUNK_S)

# pain-signal paths: ending -> fiber -> trunk -> descending branch
PAIN_PATHS = []
_tx = np.array([p[0] for p in TRUNK[:140]])
for fb in FIBERS:
    tw = fb['twigs'][0]
    path = list(reversed(tw)) + list(reversed(fb['pts']))
    xs0 = fb['xs0']
    k0 = int(np.argmin(np.abs(_tx - xs0)))
    path += TRUNK[k0:]
    s, ss = resample_polyline(path, 0.5)
    PAIN_PATHS.append((s, ss))

ENDINGS = np.array(ENDINGS, np.float32)

BACTERIA = [dict(x=rng.uniform(110, 380), y=rng.uniform(70, 182), ang=rng.uniform(0, TAU), kind=int(rng.integers(0, 3)),
                 ph=rng.uniform(0, TAU), sp=rng.uniform(0.6, 1.4)) for _ in range(24)]
IMMUNE = [dict(sx=rng.uniform(170, 330), sy=0.0, tx=rng.uniform(165, 245), ph=rng.uniform(0, TAU)) for _ in range(6)]
FLAKES = [dict(x=rng.uniform(140, 340), ph=rng.uniform(0, TAU), d=rng.uniform(0, 1)) for _ in range(14)]
MOTES = [(rng.uniform(-100, 700), rng.uniform(-100, 1200), rng.uniform(0.3, 1.0), rng.uniform(0, TAU)) for _ in range(160)]
FAR_CELLS = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(10, 26), rng.uniform(0.15, 0.4), rng.uniform(0, TAU)) for _ in range(9)]


def notch_depth(X, st):
    nd = st.get('nd', 8.0)
    a1 = st.get('a1', 200.0)
    heal = st.get('heal', 0.0)
    prof = nd * smooth((X - A0) / 6.0) * smooth((a1 - X) / 10.0)
    return prof, prof * (1 - smooth(heal))


def render(t, st, cam):
    img = np.zeros((H, W, 3), np.float32)
    emis = np.zeros((H, W, 3), np.float32)
    labels = []
    X, Y = cam.world()
    z = cam.zoom
    px1 = 1.0 / z  # one screen pixel in world units

    # ---------------- air / background
    v = 0.16 + 0.10 * (1 - PY / H) + 0.10 * fbm(X / 120 + t * 0.03, Y / 120, 3, 2.0)
    beam = np.sin((PX * 0.9 + PY * 0.45 + cam.cx * 0.2) / 26 + t * 0.25)
    v += 0.10 * smooth((beam - 0.55) / 0.4) * (1 - PY / H)
    img[:] = shade(P['DERMIS'], np.clip(v, 0, 0.55))
    for (fx, fy, fr, fa, fph) in FAR_CELLS:  # out-of-focus far cells for depth
        x = (fx - cam.cx * 0.15 + 8 * np.sin(t * 0.2 + fph)) % (W + 60) - 30
        y = (fy - cam.cy * 0.15) % (H + 60) - 30
        d = np.hypot(PX - x, PY - y) / fr
        m = (BAYER < fa * smooth((1 - d) / 0.4)) & (d < 1)
        img[m] = img[m] * 0.5 + P['EPI'][2] * 0.5 * 0.6

    surf = np.where(X < 128, NAIL_BOT, ys(X))
    d = Y - surf
    prof0, prof = notch_depth(X, st)
    in_notch = (X > A0) & (X < st.get('a1', 200)) & (d < prof) & (X >= 128)
    newskin = (X > A0) & (X < st.get('a1', 200)) & (d < prof0) & (d >= prof) & (X >= 128)
    tissue = (d >= 0) & ~in_notch
    infl_amt = st.get('infl', 0.0)
    wc = np.array([(A0 + st.get('a1', 200)) / 2, float(ys((A0 + st.get('a1', 200)) / 2)) + 10])
    infl = clamp01(infl_amt * np.exp(-np.hypot(X - wc[0], (Y - wc[1]) * 1.3) / 85.0) * 1.25) if infl_amt > 0 else None

    E = np.where(X < 128, 13.0, epi_th(X))
    corn_t = np.where(X < 128, 0.0, 7.0 + 1.5 * vnoise(X / 9, 0 * X, 1.0))
    # corneum
    corn = tissue & (d < corn_t)
    if corn.any():
        Xc, Yc = X[corn], Y[corn]
        d1, d2, cid, _, _ = cellular(Xc, Yc * 3.2, 10.0, 5.0)
        s = 0.62 + 0.25 * (cid - 0.5) - 0.25 * (d[corn] / 8.0)
        s = np.where((d2 - d1) < 1.3 * px1 * 3.2 + 0.5, s - 0.30, s)
        dry = st.get('dry', 0.0)
        if dry > 0:
            crack = ((d2 - d1) < 1.6) & (hash2(np.floor(cid * 97), 0, 3.0) < dry * 0.6)
            s = np.where(crack, 0.05, s)
        img[corn] = shade(P['CORNEUM'], np.clip(s, 0, 1), BAYER[corn])
    # living epidermis
    epi = tissue & (d >= corn_t) & (d < E)
    if epi.any():
        Xe, Ye = X[epi], Y[epi]
        d1, d2, cid, ccx, ccy = cellular(Xe, Ye, 11.0, 1.0, t, 0.05)
        de = d[epi] / E[epi]
        s = 0.78 - 0.42 * de + 0.16 * (cid - 0.5) + 0.14 * (1 - d1 / 7.0)
        s = np.where((d2 - d1) < 1.2 * px1 + 0.35, 0.12, s)
        nuc = d1 < 2.3
        s = np.where(nuc, 0.08 + 0.1 * cid, s)
        nuc_hl = np.hypot(Xe - ccx + 0.8, Ye - ccy + 0.8) < 0.7
        s = np.where(nuc & nuc_hl, 0.35, s)
        bay = BAYER[epi]
        col = shade(P['EPI'], np.clip(s, 0, 1), bay)
        if infl is not None:
            ci = shade(P['EPI_INFL'], np.clip(s, 0, 1), bay)
            col = np.where((infl[epi] > ((bay * 7.31) % 1.0))[:, None], ci, col)
        nw = newskin[epi]
        if nw.any():
            cn = shade(P['NEWSKIN'], np.clip(s + 0.1, 0, 1), bay)
            tint = 1 - smooth((st.get('heal', 0) - 0.75) / 0.25)
            col = np.where((nw & (tint > ((bay * 5.7) % 1.0)))[:, None], cn, col)
        img[epi] = col
        bm = epi & (d > E - 1.2 * px1 - 0.4)
        img[bm] = P['EPI'][1]
    # dermis + hypodermis
    der = tissue & (d >= E)
    if der.any():
        Xd, Yd = X[der], Y[der]
        dd = d[der] - E[der]
        warp = fbm(Xd / 55, Yd / 55, 3, 8.0)
        f1 = np.sin(Yd * 0.17 + 2.5 * np.sin(Xd * 0.031) + 7.0 * warp + t * 0.05)
        f2 = np.sin(Yd * 0.09 + Xd * 0.045 + 6.0 * warp + 1.3)
        s = 0.58 - 0.30 * np.clip(dd / 220, 0, 1) + 0.11 * smooth((f1 - 0.55) / 0.35) * (vnoise(Xd / 18, Yd / 6, 4.0) > 0.4) + 0.06 * smooth((f2 - 0.75) / 0.2)
        s += 0.06 * (vnoise(Xd / 3, Yd / 3, 2.0) - 0.5)
        bay = BAYER[der]
        col = shade(P['DERMIS'], np.clip(s, 0, 1), bay)
        if infl is not None:
            ci = shade(P['INFL'], np.clip(s, 0, 1), bay)
            col = np.where((infl[der] * 0.9 > ((bay * 7.31) % 1.0))[:, None], ci, col)
        fatz = dd > 215
        if fatz.any():
            f1_, f2_, fid, _, _ = cellular(Xd[fatz], Yd[fatz], 34.0, 9.0, t * 0.3, 0.03)
            fs = 0.55 + 0.25 * (fid - 0.5) + 0.25 * (1 - f1_ / 30)
            fs = np.where((f2_ - f1_) < 2.0 * px1 + 0.6, 0.12, fs)
            fcol = shade(P['FAT'], np.clip(fs, 0, 1), bay[fatz])
            blend = smooth((dd[fatz] - 215) / 50)
            fcol = np.where((blend > bay[fatz])[:, None], fcol, col[fatz])
            col[fatz] = fcol
        img[der] = col

    # notch raw surface
    if st.get('nd', 0) > 0:
        rim = tissue & (X > A0 - 2) & (X < st.get('a1', 200) + 2) & (d >= prof) & (d < prof + 2.5 * px1 + 2.5) & (prof > 1.5)
        if rim.any():
            rs = 0.55 + 0.3 * (vnoise(X / 2, Y / 2 + t, 3.0) - 0.5)
            raw = shade(P['RAW'], np.clip(rs, 0, 1))
            healing = st.get('heal', 0)
            if healing > 0:
                raw = np.where((healing * 1.4 > BAYER)[..., None], shade(P['NEWSKIN'], np.clip(rs, 0, 1)), raw)
            img[rim] = raw[rim]
        # exposed-cells glisten
        gl = rim & (vnoise(X / 1.2, Y / 1.2 + t * 2, 6.0) > 0.85)
        img[gl] = P['RAW'][6]

    # ---------------- capillaries + red blood cells
    sx, sy = cam.to_screen(CAP_ALL[:, 0], CAP_ALL[:, 1])
    ok = (sx > -2) & (sx < W + 2) & (sy > -2) & (sy < H + 2)
    if ok.any():
        sz = max(1, int(round(1.3 * z)))
        splat(img, sx[ok] - sz / 2, sy[ok] - sz / 2, P['BLOOD'][1], size=sz)
        splat(img, sx[ok] - sz / 2 + 0.3 * z, sy[ok] - sz / 2, P['BLOOD'][2], size=max(1, sz - 1))
        for (s, ss) in CAP_SAMPLES:
            L = ss[-1]
            n = max(1, int(L / 9))
            pos = (np.arange(n) * 9.0 + t * 16.0) % L
            idx = np.searchsorted(ss, pos).clip(0, len(ss) - 1)
            rx, ry = cam.to_screen(s[idx, 0], s[idx, 1])
            k = (rx > 0) & (rx < W) & (ry > 0) & (ry < H)
            if k.any():
                splat(img, rx[k] - sz / 2, ry[k] - sz / 2, P['BLOOD'][4], size=sz)
                emis_amt = 0.05
                splat(emis, rx[k], ry[k], np.array([0.9, 0.15, 0.12]) * emis_amt, add=True)

    # ---------------- nerves
    nerve_vis = st.get('nerve_vis', 0.6)
    sx, sy = cam.to_screen(NERVE_ALL[:, 0], NERVE_ALL[:, 1])
    ok = (sx > -3) & (sx < W + 3) & (sy > -3) & (sy < H + 3) & (NERVE_ALL[:, 1] > ys(NERVE_ALL[:, 0]) + 5)
    if ok.any():
        trunk = np.zeros(len(NERVE_ALL), bool)
        trunk[:NERVE_TRUNK_N] = True
        szt = max(2, int(round(2.6 * z)))
        szf = max(1, int(round(1.2 * z)))
        kt = ok & trunk
        kf = ok & ~trunk
        splat(img, sx[kt] - szt / 2, sy[kt] - szt / 2, P['NERVE'][2], size=szt)
        splat(img, sx[kt] - szt / 2 + 0.5, sy[kt] - szt / 2 + 0.5, P['NERVE'][4], size=max(1, szt - 2))
        splat(img, sx[kf] - szf / 2, sy[kf] - szf / 2, P['NERVE'][4], size=szf)
        glow = st.get('nerve_glow', 0.0)
        if glow > 0 or nerve_vis > 0:
            a = 0.025 * nerve_vis + 0.07 * glow
            splat(emis, sx[ok], sy[ok], np.array([1.0, 0.62, 0.22]) * a, add=True)
    # endings activation
    endg = st.get('endings', None)
    if endg is not None:
        ex, ey = cam.to_screen(ENDINGS[:, 0], ENDINGS[:, 1])
        for i in range(len(ENDINGS)):
            a = endg(i)
            if a <= 0:
                continue
            for (ox, oy, f) in ((0, 0, 1.0), (1, 0, .5), (-1, 0, .5), (0, 1, .5), (0, -1, .5)):
                ix, iy = int(ex[i] + ox), int(ey[i] + oy)
                if 0 <= ix < W and 0 <= iy < H:
                    emis[iy, ix] += np.array([1.0, 0.72, 0.30]) * a * f * 0.9
    # pain pulses
    for (pi, head, amp) in st.get('pulses', []):
        s, ss = PAIN_PATHS[pi % len(PAIN_PATHS)]
        trail = 38.0
        m = (ss <= head) & (ss >= head - trail)
        if not m.any():
            continue
        f = ((ss[m] - (head - trail)) / trail) ** 2
        px_, py_ = cam.to_screen(s[m, 0], s[m, 1])
        col = np.stack([np.ones_like(f), 0.18 + 0.5 * f ** 4, 0.15 + 0.35 * f ** 6], 1) * (f * amp)[:, None]
        splat(emis, px_, py_, col * 0.55, add=True)
        splat(emis, px_ - 1, py_, col * 0.25, add=True, size=2)
        hx, hy = cam.to_screen(*s[np.searchsorted(ss, head).clip(0, len(ss) - 1)])
        for (ox, oy, ff) in ((0, 0, 1.0), (1, 0, .6), (-1, 0, .6), (0, 1, .6), (0, -1, .6)):
            ix, iy = int(hx + ox), int(hy + oy)
            if 0 <= ix < W and 0 <= iy < H:
                emis[iy, ix] += np.array([1.0, 0.85, 0.7]) * amp * ff

    # ---------------- nail plate (keratin) + cuticle
    nail_end = NAIL_END - 10 * (1 - np.sqrt(np.clip(1 - ((Y - (NAIL_TOP + NAIL_BOT) / 2) / ((NAIL_BOT - NAIL_TOP) / 2)) ** 2, 0, 1)))
    ntop = NAIL_TOP + 0.00012 * (X - 60) ** 2 * 0
    nail = (X < nail_end) & (Y >= ntop) & (Y < NAIL_BOT)
    if nail.any():
        fy = (Y - ntop) / (NAIL_BOT - ntop)
        lam = np.sin(fy * 23 + 0.8 * fbm(X / 40, Y / 10, 2, 3.0) * 6)
        s = 0.62 - 0.35 * fy + 0.08 * lam + 0.30 * np.exp(-((fy - 0.08) / 0.05) ** 2)
        s += 0.08 * np.sin((X - t * 6) / 40)
        img[nail] = shade(P['NAILM'], np.clip(s, 0, 1))[nail]
        e = nail & ~erode(nail)
        img[e] = P['NAILM'][1]
        emis[nail] += (np.array([1.0, 0.75, 0.35]) * 0.04 * smooth(1 - fy * 3)[..., None])[nail]
    # fold lip over nail edge
    lip = (X >= 120) & (X < 158) & (Y >= ys(np.maximum(X, 128)) - 0.0) & (Y < NAIL_TOP + 3) & ~nail
    lip |= (X >= 128) & (X < 158) & (Y >= ys(X)) & (Y < NAIL_TOP + 6) & nail & (X > nail_end - 8)
    if lip.any():
        s = 0.55 + 0.25 * (vnoise(X / 3, Y / 3, 4.0) - 0.5)
        img[lip] = shade(P['CORNEUM'], np.clip(s, 0, 1))[lip]
    cut = (X > 96) & (X < 132) & (Y > NAIL_TOP - 3.5 + 0.8 * np.sin(X / 3)) & (Y < NAIL_TOP)
    if cut.any():
        img[cut] = shade(P['CORNEUM'], np.clip(0.75 + 0.2 * (vnoise(X / 2, Y, 2.0) - 0.5), 0, 1))[cut]

    # ---------------- hangnail flap
    if st.get('flap', True):
        a1 = st.get('a1', 200.0)
        nd = st.get('nd', 8.0)
        lift = st.get('lift', 0.8)
        curl = st.get('curl', 0.5)
        Lf = (a1 - A0) * 0.92 + 6
        n = 30
        ssv = np.linspace(0, Lf, n)
        phi = np.pi + lift + curl * (ssv / Lf) ** 1.6
        hx, hy = a1, float(ys(a1)) + nd * 0.5
        cxs = hx + np.concatenate([[0], np.cumsum(np.cos(phi[:-1]) * np.diff(ssv))])
        cys = hy + np.concatenate([[0], np.cumsum(np.sin(phi[:-1]) * np.diff(ssv))])
        th = nd * (1 - 0.55 * ssv / Lf) + 2.0
        x0, x1 = cxs.min() - nd, cxs.max() + nd
        y0, y1 = cys.min() - nd, cys.max() + nd
        bb = (X > x0) & (X < x1) & (Y > y0) & (Y < y1)
        if bb.any():
            bx, by = X[bb], Y[bb]
            D = np.hypot(bx[:, None] - cxs[None], by[:, None] - cys[None])
            k = np.argmin(D, 1)
            dist = D[np.arange(len(k)), k]
            thk = th[k]
            inside = dist < thk / 2
            ntx, nty = -np.sin(phi[k]), np.cos(phi[k])
            off = (bx - cxs[k]) * ntx + (by - cys[k]) * nty
            # shadow of flap on tissue below
            col = img[bb].copy()
            cfrac = 7.0 / max(nd, 7.0)
            outer = off < -thk / 2 + thk * cfrac
            s_o = 0.55 + 0.3 * (ssv[k] / Lf) + 0.15 * (vnoise(bx / 2, by / 2, 7.0) - 0.5)
            s_i = 0.55 - 0.3 * ((off + thk / 2) / thk) + 0.18 * (vnoise(bx / 2.5, by / 2.5, 8.0) - 0.5)
            bay = BAYER[bb]
            c_o = shade(P['CORNEUM'], np.clip(s_o, 0, 1), bay)
            c_i = shade(P['EPI'], np.clip(s_i, 0, 1), bay)
            c_raw = shade(P['RAW'], np.clip(s_i, 0, 1), bay)
            under = off > thk / 2 - 1.5
            cc = np.where(outer[:, None], c_o, np.where(under[:, None], c_raw, c_i))
            edge = inside & (dist > thk / 2 - 0.9 * px1 - 0.3)
            cc = np.where(edge[:, None], P['CORNEUM'][0], cc)
            col = np.where(inside[:, None], cc, col)
            img[bb] = col
        tip = (cxs[-1], cys[-1])
        if st.get('lab_hang', 0) > 0:
            labels.append(dict(text='HANGNAIL', anchor=cam.to_screen(cxs[n * 2 // 3], cys[n * 2 // 3]),
                               a=st['lab_hang'], side='left', sub='torn skin, not nail'))
    # tear front
    tf = st.get('tearfront', 0.0)
    if tf > 0:
        a1 = st.get('a1', 200.0)
        nd = st.get('nd', 8.0)
        L = 14 + 16 * tf
        xs_ = np.linspace(a1, a1 + L, 40)
        ys_ = ys(xs_) + nd * 0.6 + 1.5 * np.sin(xs_ * 1.7) + np.linspace(0, 3, 40)
        fx, fy = cam.to_screen(xs_, ys_)
        inten = np.linspace(1.0, 0.0, 40) * tf * (0.75 + 0.25 * np.sin(t * 40))
        splat(emis, fx, fy, np.stack([inten, inten * 0.25, inten * 0.2], 1) * 0.9, add=True)

    # ---------------- blood beads
    bead = st.get('bead', 0.0)
    if bead > 0:
        a1 = st.get('a1', 200.0)
        for j, (bxw, delay) in enumerate(((A0 + 16, 0.0), (A0 + 40, 0.25), ((A0 + a1) / 2 + 30, 0.5))):
            b = clamp01((bead - delay) / (1 - delay + 1e-3))
            if b <= 0:
                continue
            p0, _ = notch_depth(np.array([bxw], np.float32), st)
            cy_ = float(ys(bxw)) + float(p0[0]) - 4.0 * b
            r = 5.0 * b
            dd = np.hypot(X - bxw, Y - cy_)
            m = dd < r
            s = 0.55 - (Y - cy_) / (2.2 * r + 1e-3) * -0.0 + 0.35 * (-(X - bxw) - (Y - cy_)) / (2 * r + 1e-3)
            img[m] = shade(P['BLOOD'], np.clip(s, 0, 1))[m]
            hl = m & (np.hypot(X - bxw + r * 0.35, Y - cy_ + r * 0.4) < r * 0.25 + 0.4 * px1)
            img[hl] = P['BLOOD'][6]
            emis[m] += np.array([0.5, 0.05, 0.05]) * 0.12

    # ---------------- protective film
    film = st.get('film', 0.0)
    if film > 0:
        a1 = st.get('a1', 200.0)
        top = ys(X) - 4.5 - 1.0 * np.sin(X / 9 + t)
        fm = (X > A0 - 14) & (X < a1 + 14) & (Y > top) & ~tissue & (Y < ys(X) + prof + 1)
        fm &= (BAYER < film * 0.30) & (vnoise(X / 2.5, Y / 2.5 + t * 0.5, 12.0) > 0.45)
        img[fm] = img[fm] * 0.4 + P['GOLD'][4] * 0.6
        edge = (X > A0 - 14) & (X < a1 + 14) & (np.abs(Y - top) < 0.8 * px1 + 0.3)
        sweep = np.exp(-((X - (A0 - 20 + ((t * 40) % 220))) / 10) ** 2)
        emis[edge] += (np.array([1.0, 0.8, 0.4]) * film * (0.15 + 0.6 * sweep)[..., None])[edge]

    # ---------------- immune cells
    imm = st.get('immune', 0.0)
    if imm > 0:
        for c in IMMUNE:
            sy0 = float(ys(c['sx'])) + 98
            ty0 = float(ys(c['tx'])) + st.get('nd', 8) + 14
            f = smooth(imm)
            cx_ = c['sx'] + (c['tx'] - c['sx']) * f + 2.5 * np.sin(t * 2 + c['ph'])
            cy_ = sy0 + (ty0 - sy0) * f + 2.0 * np.cos(t * 1.7 + c['ph'])
            dx_, dy_ = X - cx_, Y - cy_
            ang = np.arctan2(dy_, dx_)
            r = 7.0 + 0.9 * np.sin(5 * ang + t * 3 + c['ph']) + 0.6 * np.sin(3 * ang - t * 2)
            dd = np.hypot(dx_, dy_)
            m = dd < r
            if not m.any():
                continue
            s = 0.62 + 0.35 * (-dx_ - dy_) / 14 - 0.2 * (dd / r) ** 3
            img[m] = shade(P['IMMUNE'], np.clip(s, 0, 1))[m]
            for (ox, oy) in ((-2.2, -0.8), (0.4, 1.6), (2.4, -0.6)):
                nm = m & (np.hypot(dx_ - ox, dy_ - oy) < 1.9)
                img[nm] = shade(P['NUC'], np.clip(0.6 - (dy_ - oy) / 4, 0, 1))[nm]
            e = m & (dd > r - 0.9 * px1 - 0.2)
            img[e] = P['IMMUNE'][1]
            emis[m] += np.array([0.6, 0.55, 0.9]) * 0.05

    # ---------------- bacteria
    bact = st.get('bact', 0.0)
    if bact > 0:
        bin_ = st.get('bact_in', 0.0)
        a1 = st.get('a1', 200.0)
        for i, b in enumerate(BACTERIA):
            bx = b['x'] + 9 * np.sin(t * 0.5 * b['sp'] + b['ph'])
            by = b['y'] + 6 * np.cos(t * 0.4 * b['sp'] + b['ph'] * 1.3) - (1 - bact) * 60
            if i < 4 and bin_ > 0:
                tx = A0 + 12 + i * 11
                ty = float(ys(tx)) + 4
                f = smooth(bin_)
                bx = bx + (tx - bx) * f
                by = by + (ty - by) * f
            ang = b['ang'] + 0.4 * np.sin(t * 0.7 + b['ph'])
            dx_, dy_ = X - bx, Y - by
            if b['kind'] < 2:   # rod
                ca, sa = np.cos(ang), np.sin(ang)
                u_ = dx_ * ca + dy_ * sa
                v_ = -dx_ * sa + dy_ * ca
                uc = np.clip(u_, -3.8, 3.8)
                dd = np.hypot(u_ - uc, v_)
                m = dd < 2.3
                s = 0.6 - 0.35 * v_ / 2.3 + 0.1 * np.sin(u_ * 2)
            else:               # cocci chain
                dd = np.minimum(np.minimum(np.hypot(dx_ - 4 * np.cos(ang), dy_ - 4 * np.sin(ang)), np.hypot(dx_, dy_)),
                                np.hypot(dx_ + 4 * np.cos(ang), dy_ + 4 * np.sin(ang)))
                m = dd < 2.2
                s = 0.6 - 0.25 * (dx_ + dy_) / 4
            m &= BAYER < bact * 1.2
            if not m.any():
                continue
            img[m] = shade(P['BACT'], np.clip(s, 0, 1))[m]
            e = m & (dd > (2.3 if b['kind'] < 2 else 2.2) - 0.8 * px1 - 0.2)
            img[e] = P['BACT'][1]
            emis[m] += np.array([0.5, 0.7, 0.2]) * 0.05

    # ---------------- dryness: flakes lifting + moisture escaping
    dry = st.get('dry', 0.0)
    if dry > 0:
        for f_ in FLAKES:
            tau = ((t * 0.35 + f_['d']) % 1.0)
            fx = f_['x'] + 6 * np.sin(tau * 5 + f_['ph'])
            fy = float(ys(f_['x'])) - 2 - 34 * tau
            ang = f_['ph'] + tau * 3
            dx_, dy_ = X - fx, Y - fy
            u_ = dx_ * np.cos(ang) + dy_ * np.sin(ang)
            v_ = -dx_ * np.sin(ang) + dy_ * np.cos(ang)
            m = (np.abs(u_) < 3.5) & (np.abs(v_) < 1.0) & (BAYER < dry * (1 - tau) * 1.3)
            img[m] = P['CORNEUM'][5]
            # moisture motes
            mx, my = cam.to_screen(fx + 9, float(ys(f_['x'])) - 50 * ((tau * 1.7) % 1.0))
            ix, iy = int(mx), int(my)
            if 0 <= ix < W and 0 <= iy < H:
                emis[iy, ix] += np.array([0.55, 0.85, 1.0]) * 0.35 * dry * (1 - (tau * 1.7) % 1.0)

    # ---------------- sting ripples
    for (tau, amp) in st.get('sting', []):
        if 0 <= tau <= 1:
            a1 = st.get('a1', 200.0)
            cxr, cyr = (A0 + a1) / 2 + 20, float(ys((A0 + a1) / 2)) + 12
            rr = 6 + 140 * (1 - (1 - tau) ** 2)
            dd = np.abs(np.hypot(X - cxr, Y - cyr) - rr) * z
            ring = np.clip(1 - dd / 2.0, 0, 1) * (1 - tau) ** 1.6 * amp
            emis += ring[..., None] * np.array([1.0, 0.25, 0.2])

    # ---------------- floating motes (parallax)
    for (mx, my, br, ph) in MOTES:
        x = mx + 10 * np.sin(TAU * t * 3 / LOOP + ph)
        y = my - (t * 4 * br) % 1300
        y = (y + 100) % 1300 - 100
        sx_, sy_ = cam.to_screen(x, y)
        ix, iy = int(sx_), int(sy_)
        if 0 <= ix < W and 0 <= iy < H:
            emis[iy, ix] += np.array([0.45, 0.85, 0.85]) * 0.16 * br * (0.6 + 0.4 * np.sin(t * 2 + ph))

    # inflammation glow
    if infl is not None:
        emis += (infl[..., None] * np.array([0.35, 0.04, 0.05]) * 0.18 * (0.8 + 0.2 * np.sin(t * 3)))

    for lab in st.get('labels', []):
        txt, wx, wy, a, side = lab
        labels.append(dict(text=txt, anchor=cam.to_screen(wx, wy), a=a, side=side))
    return img, emis, labels
