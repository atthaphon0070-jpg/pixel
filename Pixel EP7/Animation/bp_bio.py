"""Reusable BioPixel biological + molecular assets.

Cells, capsaicin molecules, TRPV1 channels, membranes, nerve fibres,
papillae, symbolic heat effects, milk components, brain/head anatomy.
Personalities (eyes, expressions) are storytelling devices only.
"""
import numpy as np
from bp_engine import (sd_circle, sd_ellipse, sd_capsule, sd_box, sd_tube, sd_ring, smin, smax,
                       ramp, hexc, lerp, clamp, bezier, DITHER, smooth)

CELL = ramp("#5a1a2c", "#913048", "#c24d63", "#e2727f", "#f39b9f", "#ffc6c2")
CELL_CALM = ramp("#3f2a3a", "#6c4458", "#a06578", "#c88a96", "#e4b2b6", "#f6d8d4")
NUC = ramp("#3a1436", "#5e2355", "#843a72", "#a8598f")
TISSUE = ramp("#3b0d1a", "#64182b", "#8f2a3e", "#b84556", "#d9687a", "#f19aa4")
PAPILLA = ramp("#4a0f20", "#7d1f35", "#ab3549", "#d05664", "#ea7f86", "#fbb3b2")
CAPS = ramp("#4a1003", "#8a2205", "#c9400c", "#f26a1b", "#ffa13d", "#ffd27a")
CAPS_BOND = hexc("#ffcf8a")
TRP = ramp("#1d0d33", "#35195a", "#55298a", "#7a45b5", "#a070d6", "#c9a3ef")
TRP_HOT = ramp("#3a0c1f", "#6e1a3a", "#a83252", "#de5a5a", "#ff9060", "#ffd08a")
LIPID_H = ramp("#2d3d5e", "#4a6390", "#7090c0", "#a8c4e8")
LIPID_H_WARM = ramp("#5e2d3d", "#904a63", "#c07090", "#e8a8c4")
NERVE = ramp("#3d1d04", "#6e3a08", "#a8620f", "#d99020", "#f7bf45", "#ffe594")
MYELIN = ramp("#4a3a50", "#776480", "#a693ad", "#d2c3d6", "#f2e8f2")
BRAIN = ramp("#4d1e33", "#7a3550", "#a8546f", "#cf7a8f", "#eba5b0", "#fbd2d2")
CASEIN = ramp("#8f8577", "#bdb3a2", "#e1d9c8", "#fbf6ea")
FAT = ramp("#a08a4a", "#cdb46a", "#ecd68d", "#fff2b8", "#fffbe6")
SALIVA = hexc("#bfe6ff")
INK = hexc("#120608")
WHITE = hexc("#fffaf5")


# ------------------------------------------------------ cell character ----
def expr(**kw):
    e = dict(look=(0.0, 0.0), wide=0.0, worry=0.0, smile=0.0, blink=0.0, sweat=0.0, mouth_o=0.0,
             squash=0.0, angry=0.0, dizzy=0.0, closed=0.0)
    e.update(kw)
    return e


def blink_at(t, seed, period=3.3):
    ph = (t + seed * 0.731) % period
    return 1.0 if ph < 0.12 else 0.0


def draw_cell(c, x, y, r, e, t=0.0, seed=0, rmp=CELL, nucleus=True, face=True, wob=1.0, outline=True):
    sq = e["squash"]
    rx, ry = r * (1 + 0.18 * sq), r * (1 - 0.18 * sq)
    ph = seed * 1.7

    def body(X, Y):
        dx, dy = (X - x) / rx, (Y - y) / ry
        a = np.arctan2(dy, dx)
        rr = 1 + wob * (0.06 * np.sin(3 * a + ph + t * 1.3) + 0.035 * np.sin(5 * a - ph * 1.3 - t * 1.7))
        return (np.hypot(dx, dy) - rr) * min(rx, ry)
    bb = (x - rx * 1.2, y - ry * 1.2, x + rx * 1.2, y + ry * 1.2)
    c.shape(body, bb, rmp, depth=r * 0.55, rim=hexc("#ffd0c0"), outline=outline)
    # membrane highlight
    c.flat(lambda X, Y: np.maximum(np.abs(body(X, Y) + r * 0.08) - max(0.6, r * 0.018), -(Y - y + ry * 0.1) - (X - x)),
           bb, rmp[-1], 0.55)
    if nucleus:
        nx, ny = x - r * 0.5, y + r * 0.42
        c.shape(lambda X, Y: sd_ellipse(X, Y, nx, ny, r * 0.2, r * 0.16, 0.4), (nx - r * .3, ny - r * .3, nx + r * .3, ny + r * .3),
                NUC, depth=r * 0.12, outline=False, alpha=0.55)
    if face:
        draw_face_small(c, x, y - r * 0.12, r, e, t, seed)


def draw_face_small(c, x, y, r, e, t, seed):
    wide = e["wide"]
    lx, ly = e["look"]
    bl = max(e["blink"], blink_at(t, seed)) if e["closed"] < 0.5 else 1.0
    for s in (-1, 1):
        ex, ey = x + s * r * 0.3, y - r * 0.05
        erx = r * 0.15 * (1 + 0.25 * wide)
        ery = r * 0.2 * (1 + 0.45 * wide) * (1 - 0.85 * bl)
        if ery > 0.8:
            c.flat(lambda X, Y: sd_ellipse(X, Y, ex, ey, erx, ery), (ex - erx - 1, ey - ery - 1, ex + erx + 1, ey + ery + 1),
                   WHITE, outline=INK)
            pr = erx * (0.55 - 0.25 * wide)
            px, py = ex + lx * erx * 0.4, ey + ly * ery * 0.4
            if e["dizzy"] > 0.5:
                c.flat(lambda X, Y: np.maximum(sd_ring(X, Y, px, py, pr * 1.1, 0.6), -1 + 0 * X), (px - pr * 2, py - pr * 2, px + pr * 2, py + pr * 2), INK)
            else:
                c.flat(lambda X, Y: sd_circle(X, Y, px, py, max(0.9, pr)), (px - pr - 1, py - pr - 1, px + pr + 1, py + pr + 1), INK)
                if pr > 1.6:
                    c.flat(lambda X, Y: sd_circle(X, Y, px - pr * .35, py - pr * .4, max(0.6, pr * 0.3)), (px - pr, py - pr, px, py), WHITE)
        else:
            c.flat(lambda X, Y: np.maximum(np.abs(Y - ey) - max(0.6, r * 0.025), np.abs(X - ex) - erx), (ex - erx - 1, ey - 2, ex + erx + 1, ey + 2), INK)
        # brows
        w = e["worry"] - e["angry"]
        by = ey - r * 0.28 * (1 + 0.5 * wide)
        inner = (x + s * r * 0.14, by - w * r * 0.1)
        outer = (x + s * r * 0.44, by + w * r * 0.06)
        c.flat(lambda X, Y, inner=inner, outer=outer: sd_capsule(X, Y, inner[0], inner[1], outer[0], outer[1], max(0.7, r * 0.035)),
               (min(inner[0], outer[0]) - 3, min(inner[1], outer[1]) - 3, max(inner[0], outer[0]) + 3, max(inner[1], outer[1]) + 3), INK)
    # mouth
    my = y + r * 0.3
    if e["mouth_o"] > 0.1:
        mo = e["mouth_o"]
        c.flat(lambda X, Y: sd_ellipse(X, Y, x, my, r * 0.09 * (1 + mo * .4), r * 0.12 * mo + 0.8), (x - r * .2, my - r * .2, x + r * .2, my + r * .2),
               hexc("#3a0610"), outline=INK)
    else:
        sm = e["smile"] - 0.6 * e["worry"]
        mw = r * 0.2

        def mouth(X, Y):
            u = (X - x) / mw
            yy = my - sm * r * 0.1 * (1 - u ** 2) * -1 + sm * r * 0.0
            yy = my + sm * r * 0.08 * (1 - u ** 2) - sm * r * 0.04
            if e["worry"] > 0.5:
                yy = yy + np.sin(u * 6) * r * 0.025
            return np.maximum(np.abs(Y - yy) - max(0.6, r * 0.022), np.abs(X - x) - mw)
        c.flat(mouth, (x - mw - 2, my - r * .2, x + mw + 2, my + r * .2), INK)
    if e["sweat"] > 0.05:
        sx, sy = x + r * 0.62, y - r * 0.5 + ((t * 0.8) % 1) * r * 0.25
        rr = r * 0.11 * e["sweat"]
        c.shape(lambda X, Y: smin(sd_circle(X, Y, sx, sy, rr), sd_capsule(X, Y, sx, sy - rr * 1.7, sx, sy - rr * .3, 0.3, rr * .7), 1),
                (sx - rr - 2, sy - rr * 2.2, sx + rr + 2, sy + rr + 2), ramp("#4f86a8", "#86bfdc", "#c8ecf8", "#ffffff"), depth=rr)


# ---------------------------------------------------------- capsaicin -----
def caps_atoms(s=1.0):
    """Stylised capsaicin skeleton: vanillyl ring + amide + branched fatty tail."""
    ring = [(np.cos(a) * 10 * s, np.sin(a) * 10 * s) for a in np.linspace(np.pi / 6, np.pi / 6 + 2 * np.pi, 7)[:-1]]
    subs = [(-19 * s, -11 * s), (-8 * s, -21 * s)]            # OH / OCH3 groups
    chain = [(17 * s, 9 * s), (25 * s, 3 * s), (33 * s, 9 * s), (41 * s, 3 * s), (49 * s, 9 * s), (57 * s, 3 * s),
             (65 * s, 9 * s), (73 * s, 3 * s), (81 * s, 9 * s), (89 * s, 3 * s)]
    branch = [(91 * s, 15 * s)]
    amide_o = (25 * s, -6 * s)
    return ring, subs, chain, branch, amide_o


def draw_capsaicin(c, x, y, s=1.0, ang=0.0, t=0.0, face=True, mood=0.0, glow=0.6, wiggle=1.0, alpha=1.0, seed=0):
    ring, subs, chain, branch, amo = caps_atoms(s)
    ca, sa = np.cos(ang), np.sin(ang)

    def P(p, k=0):
        wx = p[0]
        wy = p[1] + (np.sin(t * 7 + k * 0.9 + seed) * 1.6 * s * wiggle * (k / 10) if k else 0)
        return (x + ca * wx - sa * wy, y + sa * wx + ca * wy)
    R = [P(p) for p in ring]
    S = [P(p) for p in subs]
    C = [P(p, i + 1) for i, p in enumerate(chain)]
    B = [P(branch[0], 10)]
    O = P(amo, 1)
    bonds = [(R[i], R[(i + 1) % 6]) for i in range(6)] + [(R[3], S[0]), (R[2], S[1]), (R[0], C[0]), (C[0], O)]
    bonds += [(C[i], C[i + 1]) for i in range(len(C) - 1)] + [(C[-2], B[0])]
    allp = R + S + C + B + [O]
    xs = [p[0] for p in allp]
    ys = [p[1] for p in allp]
    bb = (min(xs) - 6 * s, min(ys) - 6 * s, max(xs) + 6 * s, max(ys) + 6 * s)
    if glow:
        cx, cy = np.mean(xs), np.mean(ys)
        c.soft(lambda X, Y: sd_ellipse(X, Y, cx, cy, 55 * s, 22 * s, ang), (cx - 60 * s, cy - 60 * s, cx + 60 * s, cy + 60 * s),
               hexc("#ff6a1a") * glow * 0.5, 1.0, feather=14 * s, glow=True)
    for a, b in bonds:
        c.flat(lambda X, Y, a=a, b=b: sd_capsule(X, Y, a[0], a[1], b[0], b[1], max(0.8, 1.3 * s)), bb, CAPS_BOND, alpha)
    for i, p in enumerate(allp):
        rr = (4.6 if i < 6 else 4.0 if i < 8 else 3.6) * s
        rm = CAPS if i not in (6, 7, len(allp) - 1) else ramp("#4a0a20", "#8a1a3a", "#d04060", "#ff7a8a", "#ffc0c8")
        c.shape(lambda X, Y, p=p, rr=rr: sd_circle(X, Y, p[0], p[1], rr), (p[0] - rr - 1, p[1] - rr - 1, p[0] + rr + 1, p[1] + rr + 1),
                rm, depth=rr, spec=0.9, alpha=alpha)
    if face and s >= 0.7:
        cx, cy = np.mean([p[0] for p in R]), np.mean([p[1] for p in R])
        c.shape(lambda X, Y: sd_circle(X, Y, cx, cy, 8.5 * s), (cx - 10 * s, cy - 10 * s, cx + 10 * s, cy + 10 * s), CAPS, depth=6 * s, outline=True)
        for k in (-1, 1):
            ex, ey = cx + k * 3.6 * s, cy - 1.2 * s
            c.flat(lambda X, Y, ex=ex, ey=ey: sd_ellipse(X, Y, ex, ey, 2.2 * s, 2.6 * s * (1 - 0.35 * mood)), (ex - 4 * s, ey - 4 * s, ex + 4 * s, ey + 4 * s), WHITE)
            c.flat(lambda X, Y, ex=ex, ey=ey: sd_circle(X, Y, ex + 0.6 * s, ey + 0.4 * s, 1.15 * s), (ex - 3 * s, ey - 3 * s, ex + 3 * s, ey + 3 * s), INK)
            # mischievous lid
            c.flat(lambda X, Y, ex=ex, ey=ey, k=k: np.maximum(sd_capsule(X, Y, ex - 2.8 * s, ey - 2.2 * s + k * 0.9 * s * mood, ex + 2.8 * s, ey - 2.2 * s - k * 0.9 * s * mood, 0.9 * s), -1 + 0 * X),
                   (ex - 5 * s, ey - 5 * s, ex + 5 * s, ey + 5 * s), hexc("#5a1404"))
        c.flat(lambda X, Y: np.maximum(np.abs(np.hypot(X - cx, Y - (cy + 1.2 * s)) - 3.4 * s) - 0.55 * s, (cy + 3.2 * s) - Y),
               (cx - 5 * s, cy, cx + 5 * s, cy + 6 * s), hexc("#5a1404"))


# -------------------------------------------------------------- TRPV1 -----
def draw_trpv1(c, x, y, s=1.0, opn=0.0, heat=0.0, t=0.0, eyes=None, bound=False):
    """Tetrameric ion channel seen in side section, spanning a membrane at y."""
    gap = (3 + 7 * opn) * s
    rmp = lerp(TRP, TRP_HOT, clamp(heat))
    # back subunits (darker)
    for k in (-1, 1):
        bx = x + k * (8 * s + gap * 0.4)
        c.shape(lambda X, Y, bx=bx: sd_box(X, Y, bx, y, 7 * s, 34 * s, 6 * s), (bx - 9 * s, y - 37 * s, bx + 9 * s, y + 37 * s),
                rmp * 0.62, depth=5 * s)
    # front subunits
    for k in (-1, 1):
        bx = x + k * (gap + 11 * s)
        tilt = k * 0.08 * opn

        def sub(X, Y, bx=bx, tilt=tilt):
            d = sd_box(X, Y, bx, y + 2 * s, 11 * s, 30 * s, 9 * s, tilt)
            d = smin(d, sd_ellipse(X, Y, bx + k * 3 * s, y + 34 * s, 15 * s, 11 * s), 6 * s)      # cytoplasmic domain
            d = smin(d, sd_ellipse(X, Y, bx - k * 2 * s, y - 31 * s, 11 * s, 8 * s), 5 * s)       # outer pore turret
            return d
        c.shape(sub, (bx - 20 * s, y - 42 * s, bx + 20 * s, y + 48 * s), rmp, depth=9 * s, spec=0.5, rim=hexc("#ffb070") if heat > .3 else None)
        # helix stripes
        for j in range(4):
            yy = y - 20 * s + j * 11 * s
            c.flat(lambda X, Y, bx=bx, yy=yy: np.maximum(np.abs(Y - yy - (X - bx) * 0.35) - 0.9 * s, np.abs(X - bx) - 8 * s),
                   (bx - 10 * s, yy - 6 * s, bx + 10 * s, yy + 6 * s), rmp[1], 0.6)
    # pocket highlight (capsaicin site, inner side of membrane)
    if bound:
        for k in (-1, 1):
            c.soft(lambda X, Y, k=k: sd_circle(X, Y, x + k * (gap + 11 * s), y + 6 * s, 9 * s),
                   (x - 60 * s, y - 30 * s, x + 60 * s, y + 30 * s), hexc("#ffa040") * 0.8, 1.0, feather=8 * s, glow=True)
    if eyes is not None:
        e = eyes
        for k in (-1, 1):
            bx = x + k * (gap + 11 * s)
            draw_face_small(c, bx, y - 12 * s, 22 * s, e, t, 3 + k)


def draw_membrane(c, y, x0, x1, t=0.0, s=1.0, warm=0.0, skip=()):
    """Lipid bilayer band centred on y."""
    sp = 6.0 * s
    hr = 2.9 * s
    rmp = lerp(LIPID_H, LIPID_H_WARM, clamp(warm))
    tail = lerp(hexc("#2a3350"), hexc("#4a2a3a"), clamp(warm))
    c.flat(lambda X, Y: np.abs(Y - y) - 12 * s, (x0, y - 13 * s, x1, y + 13 * s), tail)
    c.flat(lambda X, Y: np.maximum(np.abs(np.abs(Y - y) - 6 * s) - 0.7 * s, np.abs(((X + 0) % sp) - sp / 2) - 0.8 * s),
           (x0, y - 13 * s, x1, y + 13 * s), tail * 1.6)
    for row in (-1, 1):
        yy = y + row * 13 * s

        def heads(X, Y, yy=yy, row=row):
            xm = ((X - row * sp / 2 + np.sin(t * 2 + X * 0.05) * 0.6) % sp) - sp / 2
            d = np.hypot(xm, Y - yy) - hr
            for (a, b) in skip:
                d = np.where((X > a) & (X < b), 99, d)
            return d
        c.shape(heads, (x0, yy - hr - 1, x1, yy + hr + 1), rmp, depth=hr, outline=False)


def draw_ion(c, x, y, s=1.0, kind="ca"):
    col = ramp("#0a4a5a", "#1a8aa0", "#4fd0e0", "#b8fbff") if kind == "ca" else ramp("#5a4a0a", "#a08a1a", "#e0cf4f", "#fffbb8")
    c.shape(lambda X, Y: sd_circle(X, Y, x, y, 3.4 * s), (x - 5 * s, y - 5 * s, x + 5 * s, y + 5 * s), col, depth=3 * s, spec=1)
    c.flat(lambda X, Y: np.minimum(np.maximum(np.abs(X - x) - 1.8 * s, np.abs(Y - y) - .5 * s), np.maximum(np.abs(X - x) - .5 * s, np.abs(Y - y) - 1.8 * s)),
           (x - 3 * s, y - 3 * s, x + 3 * s, y + 3 * s), hexc("#0b1e28"))
    c.soft(lambda X, Y: sd_circle(X, Y, x, y, 4 * s), (x - 12 * s, y - 12 * s, x + 12 * s, y + 12 * s), col[2] * 0.7, 1, feather=5 * s, glow=True)


# ------------------------------------------------------------ nerves ------
def draw_nerve(c, pts, r=6.0, t=0.0, pulses=(), heat=0.0, myelin=False, rmp=NERVE):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bb = (min(xs) - r - 4, min(ys) - r - 4, max(xs) + r + 4, max(ys) + r + 4)
    radii = [r] * len(pts)
    if myelin:
        c.shape(lambda X, Y: sd_tube(X, Y, pts, [r * 1.6] * len(pts)), bb, MYELIN, depth=r * 1.2)
    c.shape(lambda X, Y: sd_tube(X, Y, pts, radii), bb, rmp, depth=r * 0.9, spec=0.6)
    # pulses: positions along the polyline (0..1)
    seglen = [np.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    tot = sum(seglen)
    for (u, amp) in pulses:
        if not (0 <= u <= 1) or amp <= 0.01:
            continue
        d = u * tot
        for i, L in enumerate(seglen):
            if d <= L or i == len(seglen) - 1:
                f = d / max(L, 1e-6)
                px = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f
                py = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f
                break
            d -= L
        c.soft(lambda X, Y, px=px, py=py: sd_circle(X, Y, px, py, r * 1.2), (px - r * 5, py - r * 5, px + r * 5, py + r * 5),
               hexc("#ffb43a") * amp, 1.0, feather=r * 1.6, glow=True)
        c.flat(lambda X, Y, px=px, py=py: sd_circle(X, Y, px, py, r * 0.55), (px - r, py - r, px + r, py + r), hexc("#fff3c0"), amp)


def branch_pts(x0, y0, x1, y1, bend, n=10):
    return bezier((x0, y0), ((x0 + x1) / 2 + bend, (y0 + y1) / 2), (x1, y1), n)


# ------------------------------------------------------ tongue surface ----
def draw_fungiform(c, x, y, s=1.0, t=0.0, rmp=PAPILLA, sway=0.0):
    top = y - 46 * s
    c.shape(lambda X, Y: smin(sd_capsule(X, Y, x, y + 10 * s, x + sway, top + 10 * s, 13 * s, 10 * s),
                              sd_ellipse(X, Y, x + sway, top, 27 * s, 17 * s), 8 * s),
            (x - 32 * s + sway, top - 20 * s, x + 32 * s + sway, y + 14 * s), rmp, depth=14 * s, spec=0.35, rim=hexc("#ffd8d0"))
    # taste pore highlights
    c.flat(lambda X, Y: sd_ellipse(X, Y, x + sway - 8 * s, top - 8 * s, 6 * s, 3 * s), (x - 20 * s + sway, top - 14 * s, x + sway, top), rmp[-1], 0.6)


def draw_filiform(c, x, y, s=1.0, rmp=PAPILLA, lean=0.0):
    c.shape(lambda X, Y: sd_capsule(X, Y, x, y, x + lean * s, y - 30 * s, 9 * s, 3 * s),
            (x - 12 * s + min(0, lean * s), y - 36 * s, x + 12 * s + max(0, lean * s), y + 10 * s), rmp, depth=6 * s)


# ------------------------------------------------------- heat symbols -----
FLAME = ramp("#8a1204", "#d6300a", "#ff6a12", "#ffad2e", "#ffe27a", "#fffbe0")


def draw_flame(c, x, y, s=1.0, t=0.0, seed=0, alpha=1.0):
    """Symbolic pixel flame (perceived heat), never touching tissue."""
    ph = seed * 2.1
    fl = 1 + 0.12 * np.sin(t * 13 + ph) + 0.06 * np.sin(t * 23 + ph)

    def outer(X, Y):
        u = (Y - y) / (40 * s * fl)
        xo = np.sin(u * 6 + t * 9 + ph) * 3 * s * clamp(-u)
        return smin(sd_circle(X - xo, Y, x, y, 13 * s), sd_capsule(X - xo, Y, x, y, x + 2 * s * np.sin(t * 5 + ph), y - 38 * s * fl, 9 * s, 0.5), 9 * s)
    bb = (x - 18 * s, y - 46 * s * fl, x + 18 * s, y + 16 * s)
    c.flat(outer, bb, FLAME[1], alpha, dither_alpha=alpha < 1)
    c.flat(lambda X, Y: outer(X, (Y - y) * 1.25 + y + 3 * s) + 3.5 * s, bb, FLAME[3], alpha, dither_alpha=alpha < 1)
    c.flat(lambda X, Y: outer(X, (Y - y) * 1.7 + y + 6 * s) + 7 * s, bb, FLAME[4], alpha, dither_alpha=alpha < 1)
    c.soft(lambda X, Y: sd_circle(X, Y, x, y - 12 * s, 16 * s), (x - 40 * s, y - 60 * s, x + 40 * s, y + 30 * s),
           hexc("#ff6a1a") * 0.55 * alpha, 1, feather=16 * s, glow=True)


def draw_shock_ring(c, x, y, r, w, col, alpha=1.0):
    c.flat(lambda X, Y: sd_ring(X, Y, x, y, r, w), (x - r - w - 2, y - r - w - 2, x + r + w + 2, y + r + w + 2), col, alpha, dither_alpha=True)
    c.soft(lambda X, Y: sd_ring(X, Y, x, y, r, w), (x - r - 20, y - r - 20, x + r + 20, y + r + 20), col * 0.5 * alpha, 1, feather=8, glow=True)


def draw_alarm(c, x, y, s, t, on=1.0):
    """Little symbolic alarm beacon (storytelling device)."""
    c.shape(lambda X, Y: sd_box(X, Y, x, y + 10 * s, 13 * s, 4 * s, 2 * s), (x - 15 * s, y + 4 * s, x + 15 * s, y + 16 * s),
            ramp("#222222", "#444444", "#777777", "#aaaaaa"), depth=3 * s)
    lit = 0.5 + 0.5 * np.sin(t * 18) if on else 0
    col = lerp(ramp("#5a0a0a", "#8a1a1a", "#b02a2a", "#d04a4a"), ramp("#b01010", "#ff3a2a", "#ff8a5a", "#ffe0c0"), lit)
    c.shape(lambda X, Y: smin(sd_ellipse(X, Y, x, y, 10 * s, 11 * s), sd_box(X, Y, x, y + 4 * s, 10 * s, 4 * s), 2 * s),
            (x - 12 * s, y - 13 * s, x + 12 * s, y + 10 * s), col, depth=6 * s, spec=1)
    if on:
        a = t * 7
        for k in (0, np.pi):
            ax, ay = x + np.cos(a + k) * 60 * s, y + np.sin(a + k) * 18 * s
            c.soft(lambda X, Y, ax=ax, ay=ay: sd_capsule(X, Y, x, y, ax, ay, 2 * s, 14 * s), (x - 80 * s, y - 40 * s, x + 80 * s, y + 40 * s),
                   hexc("#ff4a2a") * 0.35 * on, 1, feather=10 * s, glow=True)


def draw_thermo(c, x, y, s, level, col_ok=True):
    """Pixel thermometer (symbol). level 0..1."""
    c.shape(lambda X, Y: smin(sd_capsule(X, Y, x, y - 40 * s, x, y, 6 * s), sd_circle(X, Y, x, y + 6 * s, 10 * s), 3 * s),
            (x - 12 * s, y - 50 * s, x + 12 * s, y + 18 * s), ramp("#7a8a95", "#b8c6cf", "#e4eef3", "#ffffff"), depth=4 * s)
    liq = ramp("#0a5a50", "#14907a", "#2fc8a0", "#9ff5d8") if col_ok else ramp("#6a0a0a", "#b01818", "#f03a2a", "#ff9a7a")
    top = y - 4 * s - 34 * s * level
    c.shape(lambda X, Y: smin(sd_capsule(X, Y, x, top, x, y, 2.8 * s), sd_circle(X, Y, x, y + 6 * s, 7 * s), 2 * s),
            (x - 9 * s, top - 4 * s, x + 9 * s, y + 15 * s), liq, depth=3 * s, outline=False)
    for k in range(4):
        yy = y - 10 * s - k * 9 * s
        c.flat(lambda X, Y, yy=yy: np.maximum(np.abs(Y - yy) - 0.6 * s, np.abs(X - (x + 9 * s)) - 2.5 * s), (x + 5 * s, yy - 2 * s, x + 13 * s, yy + 2 * s), hexc("#e4eef3"))


# --------------------------------------------------------------- milk -----
def draw_micelle(c, x, y, s=1.0, t=0.0, seed=0):
    r = np.random.default_rng(seed)
    pts = [(r.normal(0, 5 * s), r.normal(0, 5 * s)) for _ in range(9)]

    def f(X, Y):
        d = None
        for (a, b) in pts:
            di = sd_circle(X, Y, x + a, y + b, 4.6 * s)
            d = di if d is None else smin(d, di, 2.2 * s)
        return d
    c.shape(f, (x - 20 * s, y - 20 * s, x + 20 * s, y + 20 * s), CASEIN, depth=5 * s, spec=0.4)


def draw_fat(c, x, y, r, t=0.0):
    c.shape(lambda X, Y: sd_circle(X, Y, x, y, r), (x - r - 2, y - r - 2, x + r + 2, y + r + 2), FAT, depth=r * 0.8, spec=1.0)
    c.flat(lambda X, Y: sd_ring(X, Y, x, y, r - 1.2, 0.7), (x - r - 2, y - r - 2, x + r + 2, y + r + 2), hexc("#fff8d8"), 0.6)


# ------------------------------------------------------- head anatomy -----
def draw_head_section(c, x, y, s, t, nerve_u=(), brain_glow=0.0, alpha_skin=0.35, warn=0.0, skin_col=None):
    """Side profile of a head (facing left) with brain, brainstem and the
    trigeminal (V3 lingual branch -> trigeminal ganglion -> brainstem) path."""
    def prof(X, Y):
        X = (X - x) / s
        Y = (Y - y) / s
        d = sd_ellipse(X, Y, 10, -40, 120, 110)
        d = smin(d, sd_ellipse(X, Y, -60, 40, 70, 60), 30)    # face
        d = smin(d, sd_ellipse(X, Y, -40, 95, 60, 38, 0.2), 25)   # jaw
        d = smin(d, sd_capsule(X, Y, 40, 60, 50, 220, 48, 58), 30)    # neck
        d = smin(d, sd_ellipse(X, Y, -118, 30, 14, 20, 0.3), 8)    # nose
        return d * s
    bb = (x - 150 * s, y - 160 * s, x + 140 * s, y + 230 * s)
    sc = skin_col if skin_col is not None else hexc("#e8a080")
    c.soft(prof, bb, sc * 0.55, alpha_skin, feather=2)
    c.flat(lambda X, Y: np.abs(prof(X, Y)) - 1.2, bb, sc, 0.9)
    # brainstem
    stem = [(x + 36 * s, y + 8 * s), (x + 42 * s, y + 50 * s), (x + 46 * s, y + 110 * s)]
    c.shape(lambda X, Y: sd_tube(X, Y, stem, [10 * s, 8.5 * s, 7.5 * s]), (x + 20 * s, y - 5 * s, x + 60 * s, y + 125 * s), BRAIN * 0.8, depth=6 * s)
    # brain
    def brain(X, Y):
        Xl = (X - x) / s
        Yl = (Y - y) / s
        return smin(sd_ellipse(Xl, Yl, 15, -55, 98, 72), sd_ellipse(Xl, Yl, 70, 5, 40, 26, -0.4), 14) * s

    def gyri(X, Y):
        Xl = (X - x) / s
        Yl = (Y - y) / s
        return 2.2 * s * (np.sin(Xl * 0.22 + np.sin(Yl * 0.17) * 2.2) * np.sin(Yl * 0.2 + np.cos(Xl * 0.13) * 1.5))
    br = lerp(BRAIN, ramp("#5a1e14", "#8a3520", "#c25a2a", "#ef8a3a", "#ffbb6a", "#ffe6b0"), clamp(brain_glow) * 0.75)
    c.shape(brain, (x - 90 * s, y - 130 * s, x + 120 * s, y + 40 * s), br, depth=30 * s, hmap=gyri, spec=0.3)
    # cerebellum
    c.shape(lambda X, Y: sd_ellipse((X - x) / s, (Y - y) / s, 78, 30, 30, 20, -0.2) * s, (x + 40 * s, y + 5 * s, x + 115 * s, y + 55 * s),
            BRAIN * 0.85, depth=10 * s, hmap=lambda X, Y: 1.2 * s * np.sin(((Y - y) / s) * 1.1))
    # tongue
    c.shape(lambda X, Y: sd_ellipse(X, Y, x - 60 * s, y + 70 * s, 40 * s, 14 * s, -0.15), (x - 105 * s, y + 50 * s, x - 15 * s, y + 90 * s),
            TISSUE, depth=8 * s)
    # trigeminal path: tongue -> lingual/mandibular branch -> ganglion -> pons
    path = [(x - 70 * s, y + 68 * s), (x - 35 * s, y + 70 * s), (x - 5 * s, y + 55 * s), (x + 10 * s, y + 25 * s),
            (x + 22 * s, y + 8 * s), (x + 38 * s, y + 10 * s)]
    c.soft(lambda X, Y: np.maximum(sd_ellipse(X, Y, x + 40 * s, y - 25 * s, 50 * s, 40 * s), -1e3 + 0 * X), bb, hexc("#ffcc66") * 0, 0)
    draw_nerve(c, path, r=2.6 * s, t=t, pulses=nerve_u)
    c.shape(lambda X, Y: sd_ellipse(X, Y, x + 22 * s, y + 10 * s, 8 * s, 5 * s, 0.4), (x + 10 * s, y, x + 34 * s, y + 20 * s), NERVE, depth=4 * s)
    if brain_glow > 0.01:
        c.soft(lambda X, Y: sd_ellipse(X, Y, x + 10 * s, y - 50 * s, 80 * s, 55 * s), (x - 120 * s, y - 150 * s, x + 130 * s, y + 40 * s),
               hexc("#ff9a30") * 0.5 * brain_glow, 1, feather=30 * s, glow=True)
    return path
