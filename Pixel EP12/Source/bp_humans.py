"""Human-world rig: two adult men (fully clothed), 3/4 view, natural embrace.
Same procedural pixel-art language as the swimmers: banded shading,
warm outlines, soft rim light from the window."""
from bp_core import *
from bp_chars import shaded_ellipse, blink_amount

OUT_H_ = hexc('#2b1a14')

MEN = {
    'A': dict(skin=[hexc('#5a3324'), hexc('#7d4b33'), hexc('#9a6448'), hexc('#b07a5a'), hexc('#c99577')],
              hair=hexc('#1c1411'), hair_hi=hexc('#3a2a22'), beard=True,
              cloth=[hexc('#1d3c40'), hexc('#2b5559'), hexc('#3c6e70'), hexc('#58908c')],
              iris=hexc('#3b2516'), brow=hexc('#1c1411'), lip=hexc('#7a3e34')),
    'B': dict(skin=[hexc('#a7705a'), hexc('#cf9a80'), hexc('#e7b89a'), hexc('#f2cbb0'), hexc('#fbe0cc')],
              hair=hexc('#6b3d24'), hair_hi=hexc('#9a5f38'), beard=False,
              cloth=[hexc('#9c6a2c'), hexc('#c48d42'), hexc('#e0b56a'), hexc('#f3d79c')],
              iris=hexc('#4f6a3a'), brow=hexc('#5a3220'), lip=hexc('#b0675c')),
}


def _bez(p0, p1, p2, n=18):
    out = []
    for i in range(n + 1):
        q = i / n
        out.append(((1 - q) ** 2 * p0[0] + 2 * (1 - q) * q * p1[0] + q * q * p2[0],
                    (1 - q) ** 2 * p0[1] + 2 * (1 - q) * q * p1[1] + q * q * p2[1]))
    return out


def _arm(d, sh, el, ha, hu, M, hand_dir):
    """Organic curved arm (shoulder->elbow->hand as a smooth bezier), tapered sleeve."""
    cl = M['cloth']
    ctrl = (2 * el[0] - (sh[0] + ha[0]) / 2, 2 * el[1] - (sh[1] + ha[1]) / 2)
    pts = _bez(sh, ctrl, ha, 22)
    ws = [hu * (0.19 - 0.06 * i / 22) for i in range(23)]
    thick_path(d, pts, [w + 2 for w in ws], OUT_H_)
    thick_path(d, pts, ws, cl[1])
    thick_path(d, pts, [w * 0.55 for w in ws], cl[2])
    hl = [(x, y - w * 0.45) for (x, y), w in zip(pts, ws)]
    d.line(hl[2:-3], fill=cl[3], width=max(1, int(hu * 0.04)), joint="curve")
    # sleeve folds
    for k in (6, 11, 15):
        x, y = pts[k]
        d.line([(x - hu * 0.05, y - hu * 0.08), (x + hu * 0.04, y + hu * 0.06)], fill=cl[0], width=max(1, int(hu * 0.018)))
    # cuff
    cx, cy = pts[-3]
    disc(d, cx, cy, ws[-3] + 1.5, OUT_H_)
    disc(d, cx, cy, ws[-3], cl[0])
    # hand resting flat (fingers spread along the back)
    ang = math.atan2(hand_dir[1], hand_dir[0])
    hx, hy = ha[0] + hand_dir[0] * hu * 0.1, ha[1] + hand_dir[1] * hu * 0.1
    for k in range(4):
        fa = ang + (k - 1.5) * 0.22
        fx, fy = hx + math.cos(fa) * hu * 0.2, hy + math.sin(fa) * hu * 0.2
        d.line([(hx, hy), (fx, fy)], fill=OUT_H_, width=max(3, int(hu * 0.075)))
        d.line([(hx, hy), (fx, fy)], fill=M['skin'][2], width=max(2, int(hu * 0.05)))
    poly(d, ell_pts(hx, hy, hu * 0.13, hu * 0.11, ang), M['skin'][2], OUT_H_, 2)
    poly(d, ell_pts(hx - hu * 0.02, hy - hu * 0.03, hu * 0.07, hu * 0.045, ang), M['skin'][3])


def _torso(d, x, ys, hu, M, dir_):
    """Tapered, sloped-shoulder torso (3/4 turned toward the partner)."""
    cl = M['cloth']
    w = hu * 0.8
    sh = []
    # left shoulder curve -> neck -> right shoulder curve
    for q in np.linspace(0, 1, 10):
        a = math.pi + q * math.pi / 2
        sh.append((x - w * 0.55 + math.cos(a) * w * 0.45, ys + hu * 0.42 + math.sin(a) * hu * 0.42))
    sh += [(x - w * 0.32, ys - hu * 0.12), (x + w * 0.32, ys - hu * 0.12)]
    for q in np.linspace(0, 1, 10):
        a = 1.5 * math.pi + q * math.pi / 2
        sh.append((x + w * 0.55 + math.cos(a) * w * 0.45, ys + hu * 0.42 + math.sin(a) * hu * 0.42))
    sh += [(x + w * 0.93, ys + hu * 2.2), (x + w * 0.82, ys + hu * 4.2), (x - w * 0.82, ys + hu * 4.2), (x - w * 0.93, ys + hu * 2.2)]
    poly(d, sh, cl[1], OUT_H_, max(2, int(hu * 0.03)))
    # light from window (upper right) -> lit right half, rim on edge
    lit = [(px, py) for px, py in sh if px > x - w * 0.1]
    lit = [(x - w * 0.05, ys)] + lit + [(x - w * 0.15, ys + hu * 4.2)]
    poly(d, lit, cl[2])
    rim = [(px - hu * 0.0, py) for px, py in sh[16:24]] + [(x + w * 0.7, ys + hu * 4.2), (x + w * 0.72, ys + hu * 2.2)]
    poly(d, rim, cl[3])
    # knit ribs / folds
    for k in range(5):
        fy = ys + hu * (0.9 + k * 0.6)
        d.line([(x - w * 0.55, fy), (x - w * 0.15, fy + hu * 0.08)], fill=cl[0], width=max(1, int(hu * 0.022)))
    return sh


def _head(d, M, x, y, hu, dir_, t, smile=1.0, look=1.0, eye_open=1.0, blink_seed=0, tilt=0.0):
    sk = M['skin']
    rx, ry = hu * 0.37, hu * 0.5
    fr = Frame(x, y, rx, ry, tilt)
    # neck
    nk = [fr.p(-0.5 * dir_, 0.5), fr.p(0.4 * dir_, 0.62), fr.p(0.55 * dir_, 1.25), fr.p(-0.65 * dir_, 1.25)]
    poly(d, nk, sk[1], OUT_H_, 2)
    # back hair volume (B: wavy)
    if not M['beard']:
        for k, (u, v, r) in enumerate(((-0.55, -0.45, 0.5), (-0.1, -0.78, 0.48), (0.35, -0.7, 0.42), (-0.75, 0.05, 0.38), (-0.55, 0.38, 0.28))):
            cx, cy = fr.p(u * dir_, v)
            disc(d, cx, cy, hu * r * 0.42 + 2, OUT_H_)
        for k, (u, v, r) in enumerate(((-0.55, -0.45, 0.5), (-0.1, -0.78, 0.48), (0.35, -0.7, 0.42), (-0.75, 0.05, 0.38), (-0.55, 0.38, 0.28))):
            cx, cy = fr.p(u * dir_, v)
            disc(d, cx, cy, hu * r * 0.42, M['hair'])
    # head
    shaded_ellipse(d, x, y, rx, ry, tilt, sk, light=(0.45, -0.5), outline=OUT_H_, ow=max(2, hu * 0.025))
    # nose bump (3/4 view) breaking the silhouette
    nx, ny = fr.p(0.9 * dir_, 0.14)
    poly(d, ell_pts(nx, ny, rx * 0.13, ry * 0.15, tilt), sk[2], OUT_H_, max(1, int(hu * 0.016)))
    poly(d, ell_pts(nx - dir_ * rx * 0.05, ny - ry * 0.02, rx * 0.12, ry * 0.14, tilt), sk[2])
    disc(d, nx + dir_ * rx * 0.02, ny - ry * 0.05, max(1, hu * 0.012), sk[4])
    d.line([fr.p(0.84 * dir_, 0.26), fr.p(0.74 * dir_, 0.25)], fill=sk[0], width=max(1, int(hu * 0.015)))
    # ear (away side)
    ex, ey = fr.p(-0.62 * dir_, 0.05)
    poly(d, ell_pts(ex, ey, hu * 0.07, hu * 0.11, tilt), sk[1], OUT_H_, 2)
    poly(d, ell_pts(ex + dir_ * 1, ey, hu * 0.035, hu * 0.06, tilt), sk[0])
    # hair cap (facing-normalised coords: +u = toward the face)
    P = lambda u, v: fr.p(u * dir_, v)
    cap = []
    for q in np.linspace(0, 1, 26):
        ang = math.pi * (0.92 + 0.9 * q)          # back/ear -> crown -> front temple
        cap.append(P(math.cos(ang) * 1.05, math.sin(ang) * 1.05))
    for u, v in ((0.78, -0.48), (0.45, -0.6), (0.1, -0.56), (-0.25, -0.42), (-0.45, -0.18), (-0.5, 0.12), (-0.7, 0.2), (-0.98, 0.25)):
        cap.append(P(u, v))
    poly(d, cap, M['hair'], OUT_H_, max(1, int(hu * 0.02)))
    # hair strands / texture
    for k in range(9):
        u0 = -0.6 + k * 0.15
        p0 = fr.p(u0 * dir_, -0.9 + abs(u0) * 0.3)
        p1 = fr.p((u0 + 0.12) * dir_, -0.6 + abs(u0) * 0.2)
        d.line([p0, p1], fill=M['hair_hi'], width=max(1, int(hu * 0.02)))
    if not M['beard']:
        # wavy fringe
        for k in range(4):
            cx, cy = fr.p((0.05 + k * 0.2) * dir_, -0.55 + k * 0.03)
            disc(d, cx, cy, hu * 0.09, M['hair'])
            disc(d, cx - hu * 0.02, cy - hu * 0.03, hu * 0.035, M['hair_hi'])
    # beard (A): neat short beard
    if M['beard']:
        bd = [fr.p(-0.55 * dir_, 0.05), fr.p(-0.45 * dir_, 0.55), fr.p(0.0, 0.9), fr.p(0.45 * dir_, 0.86),
              fr.p(0.72 * dir_, 0.5), fr.p(0.74 * dir_, 0.36), fr.p(0.55 * dir_, 0.47), fr.p(0.25 * dir_, 0.5),
              fr.p(-0.2 * dir_, 0.3), fr.p(-0.45 * dir_, -0.05)]
        poly(d, bd, mix(M['hair'], sk[1], 0.3), OUT_H_, 1)
        for k in range(10):
            a = k / 9
            p = fr.p((-0.4 + a * 0.95) * dir_, 0.55 + math.sin(a * 3.1) * 0.28)
            disc(d, p[0], p[1], max(0.7, hu * 0.012), M['hair_hi'])
    # eyes (3/4: near eye larger)
    bl = blink_amount(t, blink_seed, 3.6)
    op = clamp(eye_open * (1 - bl))
    for k, (u, sc) in enumerate(((0.12, 0.85), (0.56, 1.0))):
        cx, cy = fr.p(u * dir_, -0.08)
        ew, eh = hu * 0.075 * sc, hu * 0.05 * sc
        if op < 0.25:
            arc = [(cx + math.cos(a) * ew, cy + eh * 0.2 - math.sin(a) * eh * 0.7) for a in np.linspace(0.1, math.pi - 0.1, 8)]
            d.line(arc, fill=OUT_H_, width=max(2, int(hu * 0.02)))
        else:
            e = ell_pts(cx, cy, ew, eh * op, tilt)
            poly(d, e, (248, 240, 232), OUT_H_, max(1, int(hu * 0.016)))
            ir = eh * 0.95
            ix = cx + dir_ * ew * 0.35 * look
            poly(d, ell_pts(ix, cy, ir * 0.9, min(ir, eh * op), 0), M['iris'])
            disc(d, ix, cy, ir * 0.42, (20, 12, 10))
            disc(d, ix - ir * 0.3, cy - ir * 0.35, max(0.8, ir * 0.25), (255, 255, 255))
            # upper lid line heavy (warm smiling eyes = lower lid raised)
            top = [(cx + math.cos(a) * ew * 1.05, cy - math.sin(a) * eh * op * 1.1) for a in np.linspace(0, math.pi, 9)]
            d.line(top, fill=OUT_H_, width=max(2, int(hu * 0.022)))
            if smile > 0.5:
                lo = [(cx + math.cos(a) * ew, cy + eh * op * 0.7 + math.sin(a) * eh * 0.2) for a in np.linspace(0.2, math.pi - 0.2, 7)]
                d.line(lo, fill=sk[1], width=max(1, int(hu * 0.014)))
        # brow
        bp = [fr.p((u - 0.16) * dir_, -0.33 - 0.02 * smile), fr.p(u * dir_, -0.43 - 0.03 * smile), fr.p((u + 0.16) * dir_, -0.35 - 0.02 * smile)]
        d.line(bp, fill=M['brow'], width=max(2, int(hu * 0.028)))
    # smile lines / cheeks
    for u in (0.7,):
        cx, cy = fr.p(u * dir_, 0.18)
        poly(d, ell_pts(cx - dir_ * hu * 0.08, cy, hu * 0.07, hu * 0.04, tilt), mix(sk[2], hexc('#e08a7a'), 0.35))
    # mouth: warm open smile toward facing side
    mx, my = fr.p(0.42 * dir_, 0.45)
    w = hu * 0.14
    sm = smile
    pts_u = [(mx + q * w, my - sm * hu * 0.035 * (q * q) - sm * hu * 0.01) for q in np.linspace(-1, 1, 12)]
    if sm > 0.6:
        pts_l = [(mx + q * w * 0.9, my - sm * hu * 0.035 * (q * q) + hu * 0.045 * (1 - q * q) * sm) for q in np.linspace(1, -1, 12)]
        poly(d, pts_u + pts_l, OUT_H_)
        inner = [(px, py + 1) for px, py in pts_u] + pts_l
        poly(d, inner, (120, 40, 38))
        tb = [(mx + q * w * 0.8, my - sm * hu * 0.035 * q * q * 0.8 + 1) for q in np.linspace(-1, 1, 8)]
        poly(d, tb + [(px, py + hu * 0.02) for px, py in tb[::-1]], (250, 244, 236))
    else:
        d.line(pts_u, fill=OUT_H_, width=max(2, int(hu * 0.02)))
    # dimple / smile corner
    d.line([pts_u[-1 if dir_ > 0 else 0], (pts_u[-1 if dir_ > 0 else 0][0] + dir_ * hu * 0.02, pts_u[-1 if dir_ > 0 else 0][1] - hu * 0.04)],
           fill=sk[0], width=max(1, int(hu * 0.015)))
    # collar
    return fr


def _hand_on_shoulder(d, x, y, hu, M, dir_):
    """Hand resting over the partner's far shoulder, fingers curling down."""
    for k in range(4):
        fx0, fy0 = x + dir_ * hu * (0.02 + k * 0.05), y
        fx1, fy1 = fx0 + dir_ * hu * 0.04, y + hu * (0.2 - abs(k - 1.5) * 0.03)
        d.line([(fx0, fy0), (fx1, fy1)], fill=OUT_H_, width=max(3, int(hu * 0.08)))
        d.line([(fx0, fy0), (fx1, fy1)], fill=M['skin'][2], width=max(2, int(hu * 0.055)))
    poly(d, ell_pts(x + dir_ * hu * 0.08, y - hu * 0.02, hu * 0.14, hu * 0.08, -0.2 * dir_), M['skin'][2], OUT_H_, 2)
    poly(d, ell_pts(x + dir_ * hu * 0.06, y - hu * 0.05, hu * 0.07, hu * 0.035, -0.2 * dir_), M['skin'][3])


def draw_couple(d, cx, cy, hu, t, embrace=1.0, smile=1.0, lean=1.0):
    """Two adult men, turned toward each other, arms around each other's shoulders.
    cx,cy: point between their heads. hu: head height px. embrace 0..1."""
    e = smooth(embrace)
    gap = hu * lerp(1.0, 0.62, e)
    xa, xb = cx - gap, cx + gap
    yh = cy
    ysh = yh + hu * 0.66
    br = math.sin(t * 2.0) * hu * 0.008
    A, B = MEN['A'], MEN['B']
    # inner arms: from hanging -> up behind the partner's back to the far shoulder
    shA = (xa + hu * 0.55, ysh + hu * 0.25)
    haA = (lerp(xa + hu * 0.72, xb + hu * 0.55, e), lerp(ysh + hu * 2.3, ysh + hu * 0.12, e))
    elA = (lerp(xa + hu * 0.78, xb - hu * 0.2, e), lerp(ysh + hu * 1.3, ysh + hu * 0.9, e))
    shB = (xb - hu * 0.55, ysh + hu * 0.25)
    haB = (lerp(xb - hu * 0.72, xa - hu * 0.55, e), lerp(ysh + hu * 2.3, ysh + hu * 0.12, e))
    elB = (lerp(xb - hu * 0.78, xa + hu * 0.2, e), lerp(ysh + hu * 1.3, ysh + hu * 0.9, e))
    _arm(d, shB, elB, haB, hu, B, (0, 1)) if e < 0.5 else None
    _torso(d, xa, ysh + br, hu, A, 1)
    if e >= 0.5:
        pass
    _arm(d, shA, elA, haA, hu, A, (0, 1)) if e < 0.5 else None
    _torso(d, xb, ysh - br, hu, B, -1)
    # outer arms hanging naturally
    _arm(d, (xa - hu * 0.6, ysh + hu * 0.3), (xa - hu * 0.78, ysh + hu * 1.3), (xa - hu * 0.7, ysh + hu * 2.4), hu, A, (0, 1))
    _arm(d, (xb + hu * 0.6, ysh + hu * 0.3), (xb + hu * 0.78, ysh + hu * 1.3), (xb + hu * 0.7, ysh + hu * 2.4), hu, B, (0, 1))
    # collars
    for x, M, dir_, yy in ((xa, A, 1, ysh + br), (xb, B, -1, ysh - br)):
        col = [(x - hu * 0.26, yy - hu * 0.12), (x + hu * 0.26, yy - hu * 0.12), (x + dir_ * hu * 0.04, yy + hu * 0.2)]
        poly(d, col, M['cloth'][0], OUT_H_, 2)
    # heads lean toward each other as they embrace
    ta = 0.04 + 0.12 * e * lean
    tb = -0.04 - 0.12 * e * lean
    _head(d, A, xa + hu * 0.12 + e * hu * 0.1, yh + br, hu, 1, t, smile=smile, blink_seed=1, tilt=ta)
    _head(d, B, xb - hu * 0.12 - e * hu * 0.1, yh + hu * 0.05 - br, hu * 0.96, -1, t, smile=smile, blink_seed=4, tilt=tb)
    if e < 0.5:
        return
    # hands on far shoulders (arms pass behind the partner's back)
    _hand_on_shoulder(d, haA[0], haA[1], hu, A, 1)
    _hand_on_shoulder(d, haB[0], haB[1], hu, B, -1)
