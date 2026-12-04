"""Organic human character for BioPixel (face, hands, chili, glasses).

Built entirely from smooth SDF volumes (smooth-unions, no joints), rendered
through the BioPixel pixel pipeline. Reusable: expression is driven by a
state dict.
"""
import numpy as np
from bp_engine import (sd_circle, sd_ellipse, sd_capsule, sd_box, sd_tube, smin, smax,
                       ramp, hexc, lerp, clamp, bezier, DITHER)

SKIN = ramp("#4a2119", "#7c3b2c", "#a8573f", "#cf7d5c", "#e89f7c", "#f6c4a1")
SKIN_FLUSH = ramp("#561a1a", "#8e2f2c", "#bd4a3e", "#df6853", "#f08a70", "#fbb39b")
HAIR = ramp("#120b0e", "#1f1216", "#311c22", "#4a2c31", "#6a4146")
LIP = ramp("#4d1520", "#7d2633", "#a93b45", "#c95a5e", "#e07e7c")
LIP_FLUSH = ramp("#5a0f1a", "#8f1d2a", "#bf2f3a", "#e04a4c", "#f07060")
EYEW = ramp("#9a8f94", "#c9c1c3", "#efe9e6", "#fffaf5")
IRIS = ramp("#1b0f0a", "#3b2215", "#5d3a20", "#875a30")
TEETH = ramp("#9d958a", "#cfc8bb", "#ece6da", "#fffaf0")
TONGUE = ramp("#6a1c2b", "#a23446", "#cc5463", "#e67a83", "#f6a3a6")
CAVITY = hexc("#2a060e")
SHIRT = ramp("#06232a", "#0b3a44", "#12555f", "#1d727b", "#3c9a9e")
CHILI = ramp("#3d0306", "#7a0a10", "#b5141a", "#e0261f", "#ff5a3c", "#ffb08a")
CHILI_IN = ramp("#c7503a", "#e88a62", "#f7c79a", "#fff0d0")
GREEN = ramp("#0c2a0e", "#1c4f1a", "#2f7a26", "#4fa23a", "#86cc5c")
SWEAT = ramp("#4f86a8", "#86bfdc", "#c8ecf8", "#ffffff")
NAIL = ramp("#b77b6e", "#e0aa98", "#f6d3c4")
WATER = hexc("#8fd3f0")
MILK = ramp("#b9ad9b", "#ddd3c2", "#f3ece0", "#fffdf6")


def face_state(**kw):
    st = dict(open=0.0, smile=0.0, eyes=1.0, wide=0.0, look=(0.0, 0.0), brow=0.0, worry=0.0,
              flush=0.0, sweat=0.0, tears=0.0, runny=0.0, t=0.0, chew_bits=0.0,
              mustache=0.0, cheeks=0.0, squint=0.0, head_dx=0.0, head_dy=0.0, tilt=0.0)
    st.update(kw)
    return st


# --------------------------------------------------------------- face ------
def draw_background(c, t, warm=1.0, heat=0.0):
    top = lerp(hexc("#16100f"), hexc("#2a0d0a"), heat)
    bot = lerp(hexc("#0b0a0c"), hexc("#170606"), heat)
    c.vgrad(top, bot)
    # soft kitchen bokeh, slow drift
    r = np.random.default_rng(7)
    for i in range(9):
        x = r.uniform(-200, 200) + np.sin(t * 0.4 + i) * 6
        y = r.uniform(-330, 120)
        rad = r.uniform(14, 34)
        col = [hexc("#ff9a4a"), hexc("#ffcf7a"), hexc("#7ad0ff")][i % 3] * (0.10 + 0.05 * warm)
        c.soft(lambda X, Y, x=x, y=y, rad=rad: sd_circle(X, Y, x, y, rad), (x - rad - 9, y - rad - 9, x + rad + 9, y + rad + 9),
               col, 1.0, feather=10, glow=True)


def draw_face(c, st):
    t = st["t"]
    o = st["open"]
    hx, hy = st["head_dx"], st["head_dy"]
    skin = lerp(SKIN, SKIN_FLUSH, clamp(st["flush"]))
    lip = lerp(LIP, LIP_FLUSH, clamp(st["flush"]))

    # shoulders + shirt
    c.shape(lambda X, Y: smin(sd_ellipse(X, Y, 0, 390, 250, 130), sd_ellipse(X, Y, 0, 275, 130, 60), 40),
            (-260, 250, 260, 600), SHIRT, depth=60, rim=hexc("#ff8a50"))
    # neck
    c.shape(lambda X, Y: smin(sd_capsule(X, Y, hx * .3, 120 + hy * .3, 0, 330, 64, 74),
                              sd_ellipse(X, Y, 0, 300, 95, 34), 20),
            (-110, 90, 110, 345), skin * 0.82, depth=40)
    # neck shadow under jaw
    c.soft(lambda X, Y: sd_ellipse(X, Y, hx, 150 + hy + 18 * o, 70, 26), (-90, 110, 90, 200),
           hexc("#2a120d"), 0.55, feather=12)

    # ears
    for s in (-1, 1):
        ex = s * 126 + hx
        c.shape(lambda X, Y, ex=ex: sd_ellipse(X, Y, ex, -58 + hy, 18, 33, s * 0.15),
                (ex - 24, -100 + hy, ex + 24, -15 + hy), skin, depth=10)
        c.flat(lambda X, Y, ex=ex: sd_ellipse(X, Y, ex + s * 2, -56 + hy, 8, 20, s * 0.15),
               (ex - 12, -80 + hy, ex + 12, -30 + hy), skin[1], 0.6)

    # head: one continuous smooth volume (cranium + cheeks + jaw + chin)
    jy = 62 + 26 * o
    puff = st["cheeks"]

    def head(X, Y):
        X = X - hx
        Y = Y - hy
        d = sd_ellipse(X, Y, 0, -105, 127, 150)
        cheek = smin(sd_ellipse(X, Y, -68, 6, 54 + 12 * puff, 52 + 6 * puff),
                     sd_ellipse(X, Y, 68, 6, 54 + 12 * puff, 52 + 6 * puff), 20)
        d = smin(d, cheek, 30)
        d = smin(d, sd_ellipse(X, Y, 0, jy, 88, 66), 40)
        d = smin(d, sd_ellipse(X, Y, 0, jy + 40, 40, 32), 22)   # chin
        return d

    def head_h(X, Y):   # subtle facial relief: brow ridge, nose bridge, cheekbones
        X = X - hx
        Y = Y - hy
        h = 6 * np.exp(-((X / 22) ** 2 + ((Y + 10) / 46) ** 2))
        h += 5 * np.exp(-((np.abs(X) - 70) ** 2 / 900 + (Y + 20) ** 2 / 700))
        h -= 4 * np.exp(-((np.abs(X) - 48) ** 2 / 500 + (Y + 66) ** 2 / 200))
        return h

    c.shape(head, (-150 + hx, -260 + hy, 150 + hx, jy + 80 + hy), skin, depth=70, hmap=head_h,
            rim=hexc("#ff7a45"))

    # blush / flush
    fl = clamp(st["flush"])
    if fl > 0.01:
        for s in (-1, 1):
            c.soft(lambda X, Y, s=s: sd_ellipse(X, Y, s * 78 + hx, 12 + hy, 40, 26), (s * 78 - 60 + hx, -30 + hy, s * 78 + 60 + hx, 50 + hy),
                   hexc("#ff3a30"), 0.45 * fl, feather=14)
        c.soft(lambda X, Y: sd_ellipse(X, Y, hx, -150 + hy, 90, 50), (-110 + hx, -210 + hy, 110 + hx, -90 + hy),
               hexc("#ff4030"), 0.18 * fl, feather=24)

    # hair (crown + fringe tufts)
    def hair(X, Y):
        X = X - hx
        Y = Y - hy
        cap = sd_ellipse(X, Y, 0, -168, 138, 112)
        carve = sd_ellipse(X, Y, 8, -78, 132, 84)
        d = smax(cap, -carve, 10)
        for (tx, ty, rx, ry, a) in ((-70, -186, 52, 40, .5), (-10, -205, 58, 40, 0.1), (55, -192, 56, 40, -.4),
                                    (98, -150, 30, 52, -.2), (-104, -140, 28, 50, .2)):
            d = smin(d, sd_ellipse(X, Y, tx, ty, rx, ry, a), 12)
        return d
    c.shape(hair, (-150 + hx, -300 + hy, 150 + hx, -90 + hy), HAIR, depth=40, rim=hexc("#ff9050"), spec=0.6)

    draw_eyes(c, st, skin)
    draw_brows(c, st)
    draw_nose(c, st, skin)
    draw_mouth(c, st, skin, lip)
    draw_fluids(c, st)


def draw_eyes(c, st, skin):
    hx, hy = st["head_dx"], st["head_dy"]
    wide = clamp(st["wide"])
    lid = clamp(st["eyes"])
    sq = clamp(st["squint"])
    lx, ly = st["look"]
    for s in (-1, 1):
        cx, cy = s * 50 + hx, -68 + hy
        rx = 22 * (1 + 0.18 * wide)
        ry = 12 * (1 + 0.75 * wide) * (1 - 0.45 * sq)
        top = cy - ry + 2 * ry * (1 - lid)

        def eyew(X, Y, cx=cx, cy=cy, rx=rx, ry=ry, top=top):
            return np.maximum(sd_ellipse(X, Y, cx, cy, rx, ry), top - Y)
        # socket shadow
        c.soft(lambda X, Y, cx=cx, cy=cy: sd_ellipse(X, Y, cx, cy - 2, rx + 9, ry + 8), (cx - 40, cy - 40, cx + 40, cy + 40),
               skin[1], 0.35, feather=8)
        if lid > 0.08:
            c.shape(eyew, (cx - rx - 2, cy - ry - 2, cx + rx + 2, cy + ry + 2), EYEW, depth=8, outline=False)
            ir = 10.5 * (1 - 0.35 * wide)
            pr = 4.8 * (1 - 0.5 * wide)
            ix, iy = cx + lx * 9, cy + ly * 6
            c.shape(lambda X, Y: np.maximum(sd_circle(X, Y, ix, iy, ir), eyew(X, Y)),
                    (ix - ir - 1, iy - ir - 1, ix + ir + 1, iy + ir + 1), IRIS, depth=5, outline=False)
            c.flat(lambda X, Y: np.maximum(sd_circle(X, Y, ix, iy, pr), eyew(X, Y)),
                   (ix - pr - 1, iy - pr - 1, ix + pr + 1, iy + pr + 1), hexc("#07040a"))
            c.flat(lambda X, Y: np.maximum(sd_circle(X, Y, ix - ir * 0.35, iy - ir * 0.4, 2.2), eyew(X, Y)),
                   (ix - ir, iy - ir, ix, iy), hexc("#ffffff"))
            if st["tears"] > 0.05:   # watery line on lower lid
                c.flat(lambda X, Y: np.maximum(np.abs(sd_ellipse(X, Y, cx, cy, rx - 1, ry - 1)) - 1.2,
                                               (cy + ry * 0.2) - Y),
                       (cx - rx, cy, cx + rx, cy + ry + 2), hexc("#d8f6ff"), 0.9 * clamp(st["tears"] * 2))
        # upper lid lash line
        c.flat(lambda X, Y, cx=cx, cy=cy, rx=rx, ry=ry, top=top: np.maximum(
            np.maximum(sd_ellipse(X, Y, cx, cy, rx + 2.5, ry + 2.5), np.abs(Y - top + 0.5) - 1.8 - 0.8 * (lid > 0.08)),
            -(np.abs(X - cx) - 0.0) + (-rx - 3)),
            (cx - rx - 4, top - 4, cx + rx + 4, top + 4), hexc("#1a0c0c"))
        # lower lid crease
        c.flat(lambda X, Y, cx=cx, cy=cy, rx=rx, ry=ry: np.maximum(np.abs(sd_ellipse(X, Y, cx, cy + 2, rx - 2, ry + 1)) - 0.7,
                                                                  (cy + ry * 0.55) - Y),
               (cx - rx, cy, cx + rx, cy + ry + 5), skin[1])


def draw_brows(c, st):
    hx, hy = st["head_dx"], st["head_dy"]
    raise_ = st["brow"]
    worry = st["worry"]
    for s in (-1, 1):
        by = -98 + hy - raise_ * 16 - 8 * clamp(st["wide"])
        inner = (s * 22 + hx, by - worry * 9 + clamp(-worry) * 0)
        mid = (s * 48 + hx, by - 6 - raise_ * 2)
        outer = (s * 74 + hx, by + 2 + worry * 6)
        pts = [inner, mid, outer]
        c.shape(lambda X, Y, pts=pts: sd_tube(X, Y, pts, [4.2, 4.6, 2.6]),
                (min(p[0] for p in pts) - 6, min(p[1] for p in pts) - 6, max(p[0] for p in pts) + 6, max(p[1] for p in pts) + 6),
                HAIR, depth=4)


def draw_nose(c, st, skin):
    hx, hy = st["head_dx"], st["head_dy"]
    c.soft(lambda X, Y: sd_ellipse(X, Y, hx + 6, 22 + hy, 26, 9), (hx - 30, 5 + hy, hx + 40, 40 + hy),
           hexc("#3a160f"), 0.45, feather=6)
    c.shape(lambda X, Y: smin(sd_ellipse(X, Y, hx, 8 + hy, 17, 15), smin(sd_ellipse(X, Y, hx - 15, 14 + hy, 10, 9),
                                                                      sd_ellipse(X, Y, hx + 15, 14 + hy, 10, 9), 6), 8),
            (hx - 30, -12 + hy, hx + 30, 28 + hy), skin, depth=12, outline=False)
    for s in (-1, 1):
        c.flat(lambda X, Y, s=s: sd_ellipse(X, Y, hx + s * 9, 20 + hy, 4.5, 2.6, s * 0.4),
               (hx + s * 9 - 6, 16 + hy, hx + s * 9 + 6, 25 + hy), skin[0])
    c.flat(lambda X, Y: sd_circle(X, Y, hx - 4, 3 + hy, 2.4), (hx - 8, -1 + hy, hx, 7 + hy), skin[5])


def mouth_geom(st):
    o = st["open"]
    hx, hy = st["head_dx"], st["head_dy"]
    cy = 56 + 14 * o + hy
    rx = 33 + 6 * abs(st["smile"]) - 4 * o
    ry = 2.2 + 30 * o
    return hx, cy, rx, ry


def draw_mouth(c, st, skin, lip):
    hx, cy, rx, ry = mouth_geom(st)
    sm = st["smile"]
    o = st["open"]

    def warp(X, Y):
        return Y + sm * 10 * clamp((X - hx) / rx, -1.3, 1.3) ** 2
    bb = (hx - rx - 14, cy - ry - 16, hx + rx + 14, cy + ry + 18)

    def lips(X, Y):
        Yw = warp(X, Y)
        up = sd_ellipse(X, Yw, hx, cy - 1, rx + 5, ry + 7)
        low = sd_ellipse(X, Yw, hx, cy + 3 + 0.25 * ry, rx + 3, ry * 0.8 + 10)
        d = smin(up, low, 6)
        # cupid's bow dip
        d = smax(d, -sd_circle(X, Yw, hx, cy - ry - 10.5, 3.2), 2)
        return d
    c.shape(lips, bb, lip, depth=7, spec=0.35)

    def cav(X, Y):
        return sd_ellipse(X, warp(X, Y), hx, cy, rx, ry)
    if ry > 3.5:
        c.flat(cav, bb, CAVITY)
        # tongue
        c.shape(lambda X, Y: np.maximum(sd_ellipse(X, warp(X, Y), hx, cy + ry * 0.62, rx * 0.74, ry * 0.62), cav(X, Y) + 1),
                bb, TONGUE, depth=8, outline=False)
        c.flat(lambda X, Y: np.maximum(np.maximum(np.abs(X - hx) - 0.8, cy + ry * 0.25 - warp(X, Y)), cav(X, Y) + 3),
               bb, TONGUE[1])
        # upper teeth (smooth band with subtle gaps, not blocks)
        tb = cy - ry + 4 + 4.5 * min(1, ry / 14)

        def teeth_up(X, Y):
            return np.maximum(cav(X, Y), warp(X, Y) - tb)
        m = c.shape(teeth_up, bb, TEETH, depth=4, outline=False, light=np.array([0, -.3, .95]))
        c.flat(lambda X, Y: np.maximum(np.maximum(teeth_up(X, Y) + 0.8,
                                                  np.abs(((X - hx) + 4.5) % 9.0 - 4.5) - 0.45),
                                       warp(X, Y) - (tb - 2.5)), bb, TEETH[1])
        if o > 0.22:
            bt = cy + ry - 3 - 3 * min(1, ry / 14)

            def teeth_lo(X, Y):
                return np.maximum(np.maximum(cav(X, Y), bt - warp(X, Y)), np.abs(X - hx) - rx * 0.62)
            c.shape(teeth_lo, bb, TEETH, depth=3, outline=False)
        if st["chew_bits"] > 0.01:
            r = np.random.default_rng(3)
            for i in range(6):
                bx = hx + r.uniform(-0.6, 0.6) * rx + np.sin(st["t"] * 9 + i) * 3
                by_ = cy + r.uniform(-0.1, 0.5) * ry
                rr = r.uniform(2.5, 4.5) * st["chew_bits"]
                c.shape(lambda X, Y, bx=bx, by_=by_, rr=rr: np.maximum(sd_circle(X, Y, bx, by_, rr), cav(X, Y)),
                        (bx - rr - 1, by_ - rr - 1, bx + rr + 1, by_ + rr + 1), CHILI, depth=2, outline=False)
    else:
        c.flat(lambda X, Y: np.maximum(np.abs(warp(X, Y) - cy) - 1.1, np.abs(X - hx) - rx), bb, hexc("#3a0e14"))
    # milk mustache
    if st["mustache"] > 0.01:
        mm = st["mustache"]
        c.shape(lambda X, Y: smax(sd_ellipse(X, warp(X, Y), hx, cy - ry - 9, rx + 4, 7 * mm), -sd_ellipse(X, warp(X, Y), hx, cy, rx + 1, ry + 3), 3),
                bb, MILK, depth=3)


def teardrop(X, Y, x, y, r):
    return smin(sd_circle(X, Y, x, y, r), sd_capsule(X, Y, x, y - r * 1.6, x, y - r * 0.4, 0.4, r * 0.75), 1.5)


def draw_fluids(c, st):
    t = st["t"]
    hx, hy = st["head_dx"], st["head_dy"]
    sw = st["sweat"]
    if sw > 0.02:
        r = np.random.default_rng(11)
        n = int(2 + 7 * sw)
        for i in range(n):
            x0 = r.choice([-1, 1]) * r.uniform(20, 112)
            y0 = r.uniform(-215, -110) if abs(x0) < 95 else r.uniform(-140, -30)
            sp = r.uniform(10, 26)
            ph = r.uniform(0, 3)
            yy = y0 + ((t * sp + ph * 20) % 60)
            rad = r.uniform(3.2, 5.2) * min(1, sw * 1.6)
            x = x0 + hx
            y = yy + hy
            c.shape(lambda X, Y, x=x, y=y, rad=rad: teardrop(X, Y, x, y, rad), (x - 8, y - 12, x + 8, y + 8),
                    SWEAT, depth=4, spec=0.8)
    if st["tears"] > 0.05:
        for s in (-1, 1):
            for k in range(2):
                ph = (t * 0.9 + k * 0.5 + (s > 0) * 0.25) % 1.0
                x = s * 70 + hx + s * ph * 6
                y = -56 + hy + ph * 95
                rad = 3.6 * clamp(st["tears"] * 2)
                c.shape(lambda X, Y, x=x, y=y, rad=rad: teardrop(X, Y, x, y, rad), (x - 7, y - 10, x + 7, y + 7),
                        SWEAT, depth=4, spec=0.8)
            # wet streak
            c.flat(lambda X, Y, s=s: np.maximum(np.abs(X - (s * 72 + hx)) - 1.0, np.abs(Y - (-10 + hy)) - 44),
                   (s * 72 - 3 + hx, -56 + hy, s * 72 + 3 + hx, 36 + hy), hexc("#bfe7f2"), 0.35 * st["tears"])
    if st["runny"] > 0.05:
        L = 4 + 9 * st["runny"] + 2 * np.sin(t * 3)
        x = hx - 9
        c.shape(lambda X, Y: smin(sd_capsule(X, Y, x, 22 + hy, x, 22 + hy + L, 1.6, 2.4),
                                  sd_circle(X, Y, x, 22 + hy + L + 1, 3.0), 2),
                (x - 6, 18 + hy, x + 6, 30 + hy + L + 6), SWEAT, depth=3, spec=0.8)


# --------------------------------------------------------- hand + chili ---
def _xf(X, Y, ox, oy, ang, sc):
    dx, dy = X - ox, Y - oy
    c, s = np.cos(-ang), np.sin(-ang)
    return (c * dx - s * dy) / sc, (s * dx + c * dy) / sc


def chili_pts(bend=0.0):
    return bezier((0, 0), (-80, -26 + bend), (-152, 6 + bend * 0.5), 14)


def draw_hand_chili(c, ox, oy, ang=0.0, sc=1.0, chili=1.0, skin=SKIN, with_chili=True, t=0.0):
    """Pinch grip holding a chili by its stem; chili points to -x (local)."""
    bbw = (ox - 230 * sc, oy - 150 * sc, ox + 260 * sc, oy + 330 * sc)

    def L(fn, depth, rmp, **kw):
        c.shape(lambda X, Y: fn(*_xf(X, Y, ox, oy, ang, sc)) * sc, bbw, rmp, depth=depth * sc, **kw)
    # forearm + palm (one smooth volume)
    L(lambda X, Y: smin(sd_capsule(X, Y, 78, 60, 190, 290, 40, 48), sd_ellipse(X, Y, 58, 42, 50, 40, -0.55), 26), 34, skin,
      rim=hexc("#ff8a50"))
    # folded middle, ring, little fingers
    for pts, rr in (([(66, 26), (40, 36), (24, 26)], [10, 9.5, 8.5]),
                    ([(76, 42), (50, 56), (34, 48)], [9.8, 9.2, 8]),
                    ([(84, 60), (62, 74), (48, 68)], [8.6, 8, 7])):
        L(lambda X, Y, pts=pts, rr=rr: sd_tube(X, Y, pts, rr), 8, skin)
    # thumb (under the chili)
    L(lambda X, Y: sd_tube(X, Y, [(74, 6), (44, 14), (14, 12), (4, 6)], [13, 10.5, 8.5, 7.5]), 9, skin)
    L(lambda X, Y: sd_ellipse(X, Y, 8, 6, 5, 3.6, -0.2), 2, NAIL, outline=False)
    if with_chili:
        draw_chili(c, ox, oy, ang, sc, chili, t)
    # index finger curled over the stem
    L(lambda X, Y: sd_tube(X, Y, [(52, -4), (34, -22), (14, -22), (4, -12)], [11.5, 9.5, 8.2, 7.4]), 9, skin)
    L(lambda X, Y: sd_ellipse(X, Y, 7, -15, 4.6, 3.4, 0.9), 2, NAIL, outline=False)
    # knuckle crease highlights
    L(lambda X, Y: np.maximum(np.abs(sd_circle(X, Y, 30, -14, 9)) - 0.6, -(Y + 14)), 1, skin[1:2], outline=False)


def draw_chili(c, ox, oy, ang, sc, frac=1.0, t=0.0, bend=0.0):
    bbw = (ox - 230 * sc, oy - 150 * sc, ox + 260 * sc, oy + 330 * sc)
    pts = chili_pts(bend)
    n = len(pts) - 1
    radii = [13.5 * (1 - (i / n) ** 1.6) + 2.0 for i in range(n + 1)]
    m = max(2, int(round(frac * n)) + 1)
    p2, r2 = pts[:m], radii[:m]

    def T(fn):
        return lambda X, Y: fn(*_xf(X, Y, ox, oy, ang, sc)) * sc
    c.shape(T(lambda X, Y: sd_tube(X, Y, p2, r2)), bbw, CHILI, depth=10 * sc, spec=1.2, rim=hexc("#ffd0a0"))
    if frac < 0.98:   # bitten end: pale flesh + seeds
        ex, ey = p2[-1]
        er = r2[-1]
        c.shape(T(lambda X, Y: sd_ellipse(X, Y, ex, ey, er * 0.55, er * 0.95, 0.35)),
                (bbw), CHILI_IN, depth=3 * sc, outline=True)
        for k in range(3):
            c.flat(T(lambda X, Y, k=k: sd_circle(X, Y, ex + (k - 1) * 1.5, ey + (k - 1) * er * 0.45, 1.3)), bbw, hexc("#fff4c0"))
    # calyx + stem
    c.shape(T(lambda X, Y: smin(sd_ellipse(X, Y, 6, 0, 9, 15), smin(sd_ellipse(X, Y, -2, -10, 8, 5, .5),
                                                                    sd_ellipse(X, Y, -2, 10, 8, 5, -.5), 3), 4)),
            bbw, GREEN, depth=5 * sc)
    c.shape(T(lambda X, Y: sd_tube(X, Y, [(12, -2), (24, -10), (30, -26)], [4.2, 3.4, 2.6])), bbw, GREEN, depth=3 * sc)


def draw_glass(c, ox, oy, ang, sc, kind="water", level=0.8, skin=SKIN, hand=True):
    """Glass held by a right hand. Liquid surface stays level with gravity."""
    hw, hh = 34, 72
    bbw = (ox - 150 * sc, oy - 150 * sc, ox + 200 * sc, oy + 330 * sc)

    def T(fn):
        return lambda X, Y: fn(*_xf(X, Y, ox, oy, ang, sc)) * sc
    inner = T(lambda X, Y: sd_box(X, Y, 0, 0, hw - 3, hh - 3, 6))
    outer = T(lambda X, Y: sd_box(X, Y, 0, 0, hw, hh, 8))
    if hand:
        ca_, sa_ = np.cos(ang), np.sin(ang)
        wx, wy = ox + (ca_ * (hw + 16) - sa_ * 30) * sc, oy + (sa_ * (hw + 16) + ca_ * 30) * sc
        ex, ey = ox + 120 * sc, oy + 360 * sc
        c.shape(lambda X, Y: smin(sd_capsule(X, Y, wx, wy, ex, ey, 30 * sc, 40 * sc),
                                  sd_ellipse(X, Y, wx - 4 * sc, wy - 14 * sc, 30 * sc, 38 * sc, ang), 20 * sc),
                (min(wx, ex) - 60 * sc, min(wy, ey) - 60 * sc, max(wx, ex) + 60 * sc, max(wy, ey) + 60 * sc), skin, depth=28 * sc,
                rim=hexc("#ff8a50"))
    c.soft(outer, bbw, hexc("#cfe8f0"), 0.16, feather=2)
    # liquid: inside glass & below a world-horizontal surface
    lvl_local_y = hh - 3 - 2 * (hh - 3) * level
    cx_, cy_ = ox + (-np.sin(ang) * lvl_local_y) * sc, oy + (np.cos(ang) * lvl_local_y) * sc

    def liquid(X, Y):
        return np.maximum(inner(X, Y), cy_ - Y)
    if level > 0.01:
        if kind == "milk":
            c.shape(liquid, bbw, MILK, depth=14 * sc, outline=False)
        else:
            c.soft(liquid, bbw, WATER, 0.45, feather=1.5)
            c.flat(lambda X, Y: np.maximum(inner(X, Y), np.abs(Y - cy_) - 1.2), bbw, hexc("#e8fbff"), 0.8)
    # glass rim + edge highlights
    c.flat(T(lambda X, Y: np.maximum(np.abs(sd_box(X, Y, 0, 0, hw - 1.5, hh - 1.5, 7)) - 1.6, 0 * X)), bbw, hexc("#e9f7fb"), 0.85)
    c.flat(T(lambda X, Y: np.maximum(np.abs(sd_ellipse(X, Y, 0, -hh + 2, hw - 1, 5)) - 1.0, 0 * X)), bbw, hexc("#ffffff"), 0.8)
    c.flat(T(lambda X, Y: sd_box(X, Y, -hw + 9, -10, 2.2, hh - 22, 2)), bbw, hexc("#ffffff"), 0.55)
    if hand:   # fingers wrap in front
        for k, yy in enumerate((-18, 2, 22, 40)):
            ln = 34 - 4 * k
            L = T(lambda X, Y, yy=yy, ln=ln: sd_capsule(X, Y, hw + 10, yy, hw - ln, yy + 3, 10 - k * 0.6, 8 - k * 0.6))
            c.shape(L, bbw, skin, depth=8 * sc)
        c.shape(T(lambda X, Y: sd_tube(X, Y, [(hw + 16, -10), (hw + 4, -42), (hw - 6, -52)], [11, 9, 8])), bbw, skin, depth=8 * sc)
