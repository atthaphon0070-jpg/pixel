"""BioPixel character library (procedural pixel-art sprites).

Every character is drawn from the same parameters in every shot so designs stay
locked: the white hero, the fellow swimmer, crowd swimmers, the friendly
bacterium, the immune cell, the egg cell, the couple and their baby."""
import math
import numpy as np
from .core import Canvas, C, hexc, lerpc, clamp, W, H, BAYER

# ======================================================= palettes (locked)
HERO_COLS = C('#5d6f8e', '#9fb0c8', '#d5dfec', '#f2f6fb', '#ffffff')
HERO_OUT = hexc('#26324d')
COMP_COLS = C('#5a6a80', '#97a6ba', '#ccd6e2', '#e8eef5', '#fbfdff')
COMP_OUT = hexc('#2c3446')
EYE_W = hexc('#ffffff'); PUPIL = hexc('#151a2c'); IRIS = hexc('#3d6fb8')
MOUTH = hexc('#5a2034'); TONGUE = hexc('#e0687c')
BROW = hexc('#26324d')

# ======================================================= sperm cells
def tail_points(x, y, s, ang, t, length=34, amp=3.2, freq=1.0, mode='normal', seed=0, n=None):
    """Points of a flagellum starting behind the head, travelling wave."""
    ca, sa = math.cos(ang), math.sin(ang)
    n = n or max(8, int(length * s / 2.2))
    pts = []
    for i in range(n + 1):
        u = i / n
        d = u * length
        if mode == 'chaotic':
            off = amp * 2.2 * math.sin(d * 0.35 - t * 17 + seed) * u ** 0.6 + 2.5 * math.sin(t * 9 + d * .1) * u
        elif mode == 'limp':
            off = amp * 0.45 * math.sin(d * 0.22 - t * 4 * freq + seed) * u ** 0.8 + 3 * u * u
        elif mode == 'fast':
            off = amp * 1.35 * math.sin(d * 0.3 - t * 22 * freq + seed) * u ** 0.7
        else:
            off = amp * math.sin(d * 0.26 - t * 13 * freq + seed) * u ** 0.75
        bx = -d * s; by = off * s
        pts.append((x + bx * ca - by * sa, y + bx * sa + by * ca))
    return pts


def draw_sperm_simple(cv, x, y, s, ang, t, col=(230, 236, 245), out=(70, 85, 110), seed=0, length=30,
                      mode='normal', alpha=None):
    """Crowd swimmer: cheap, no face."""
    ca, sa = math.cos(ang), math.sin(ang)
    hx, hy = x - 6 * s * ca, y - 6 * s * sa
    pts = tail_points(hx, hy, s, ang, t, length=length, amp=3.0, mode=mode, seed=seed, n=max(5, int(length * s / 3)))
    if s >= 0.9:
        cv.polyline(pts, out, 1)
        pts2 = [(px, py - 1) for px, py in pts[:len(pts) // 2]]
        cv.polyline(pts2, col, 1)
    else:
        cv.polyline(pts, col if s > 0.5 else out, 1)
    if s >= 0.6:
        cv.ellipse(x, y, 6.2 * s + 0.6, 4.6 * s + 0.6, out, ang, alpha)
        cv.ellipse(x, y, 6.2 * s, 4.6 * s, col, ang, alpha)
        if s >= 1.2:
            cv.ellipse(x - 1.5 * s * ca + 1.4 * s * sa, y - 1.5 * s * sa - 1.4 * s * ca, 2.2 * s, 1.4 * s, (255, 255, 255), ang)
    else:
        cv.disc(x, y, max(1, 3 * s), col)


EXPR = {
    # brow (left_angle, right_angle, height), eyes: lid (0 open..1 closed), pupil scale, mouth
    'neutral': dict(brow=(0, 0, 0), lid=0.0, pup=1.0, mouth='smile'),
    'happy': dict(brow=(-.2, .2, .6), lid=0.0, pup=1.0, mouth='grin'),
    'joy': dict(brow=(-.2, .2, .8), lid=0.0, pup=1.0, mouth='grin', arcs=True),
    'surprised': dict(brow=(-.25, .25, 1.4), lid=0.0, pup=.65, mouth='o'),
    'scared': dict(brow=(.45, -.45, 1.0), lid=0.0, pup=.55, mouth='wavy_open', sweat=True),
    'confused': dict(brow=(-.45, -.15, 1.0), brow_r=(.35, -.1), lid=0.0, pup=.9, mouth='wavy', confused=True),
    'smug': dict(brow=(-.3, .15, .6), lid=0.45, pup=1.0, mouth='smirk'),
    'bored': dict(brow=(0, 0, -.2), lid=0.55, pup=1.0, mouth='flat'),
    'sad': dict(brow=(.4, -.4, .5), lid=0.25, pup=1.0, mouth='frown', look=(0, .5)),
    'lonely': dict(brow=(.45, -.45, .4), lid=0.3, pup=1.05, mouth='frown_small', look=(-.2, .5)),
    'determined': dict(brow=(-.45, .45, -.1), lid=0.2, pup=1.0, mouth='firm'),
    'wonder': dict(brow=(-.2, .2, 1.3), lid=0.0, pup=1.25, mouth='o_small', sparkle=True),
    'tired': dict(brow=(.3, -.3, 0), lid=0.5, pup=1.0, mouth='pant', sweat=True),
    'panic': dict(brow=(.5, -.5, 1.4), lid=0.0, pup=.45, mouth='scream', sweat=True),
    'peace': dict(brow=(-.1, .1, .4), lid=0.0, pup=1.0, mouth='smile', arcs=True),
    'annoyed': dict(brow=(-.5, .5, -.2), lid=0.35, pup=1.0, mouth='frown_small'),
    'serious': dict(brow=(-.35, .35, 0), lid=0.2, pup=1.0, mouth='flat'),
    'laugh': dict(brow=(-.2, .2, .7), lid=0.0, pup=1.0, mouth='laugh', arcs=True),
}


def draw_sperm(cv, x, y, s, t, dir=1, ang=0.0, expr='neutral', talk=0.0, look=(0, 0), blink=0.0,
               tail_mode='normal', tail_amp=3.2, tail_freq=1.0, variant='hero', squash=1.0, glow=0.0,
               tail_len=36, show_face=True, alpha=None, seed=0, membrane_shimmer=0.0, acrosome=0.0):
    """The iconic BioPixel white hero (variant='hero') or the fellow swimmer ('companion').
    (x, y) = head centre. dir = +1 faces right. ang = extra body rotation (radians)."""
    comp = variant in ('companion', 'extra')
    extra = variant == 'extra'
    cols = COMP_COLS if comp else HERO_COLS
    out = COMP_OUT if comp else HERO_OUT
    base = ang if dir > 0 else math.pi + ang
    ca, sa = math.cos(base), math.sin(base)
    rx = (7.6 if comp else 7.0) * s * squash; ry = (4.7 if comp else 5.3) * s / max(.6, squash)
    # tail + midpiece
    bx, by = x - rx * 0.92 * ca, y - rx * 0.92 * sa
    mx, my = bx - 3.6 * s * ca, by - 3.6 * s * sa
    pts = tail_points(mx, my, s, base, t, length=tail_len, amp=tail_amp, freq=tail_freq, mode=tail_mode, seed=seed)
    nseg = len(pts) - 1
    for i in range(nseg):
        w = max(0.55, (1.25 - 0.8 * i / nseg) * s)
        cv.capsule(*pts[i], *pts[i + 1], w + 0.9, out, alpha)
    for i in range(nseg):
        w = max(0.0, (1.25 - 0.8 * i / nseg) * s - 0.35)
        if w > 0.3:
            cv.capsule(*pts[i], *pts[i + 1], w, cols[2] if i < nseg * .5 else cols[1], alpha)
    # midpiece (mitochondria-packed)
    cv.capsule(bx, by, mx, my, 1.9 * s + 0.9, out, alpha)
    cv.capsule(bx, by, mx, my, 1.9 * s, cols[1], alpha)
    if s >= 2.5:
        for k in range(3):
            u = (k + 0.5) / 3
            cv.px(bx + (mx - bx) * u, by + (my - by) * u - 0.6 * s, cols[3])
    if glow:
        cv.glow(x, y, rx * 2.4, (255, 240, 200), glow)
    # head
    cv.shaded_ellipse(x, y, rx, ry, cols, ang=base, outline=out, alpha=alpha, light=(-0.45 * dir, -0.7))
    if acrosome > 0:
        ax, ay = x + rx * 0.55 * ca, y + rx * 0.55 * sa
        cv.ellipse(ax, ay, rx * 0.42, ry * 0.8, hexc('#9fe3ff') if acrosome < 0.6 else hexc('#fff1be'), base,
                   alpha=0.35 + 0.5 * acrosome)
    if membrane_shimmer > 0:
        ph = (t * 3) % 1.0
        cv.ellipse(x, y, rx + 1.5, ry + 1.5, hexc('#a4f0ff'), base, alpha=None) if False else None
        for k in range(10):
            th = k / 10 * 2 * math.pi + t * 2
            px = x + (rx + 1.6) * math.cos(th) * ca - (ry + 1.6) * math.sin(th) * sa
            py = y + (rx + 1.6) * math.cos(th) * sa + (ry + 1.6) * math.sin(th) * ca
            if (k / 10 + ph) % 1 < membrane_shimmer * 0.6:
                cv.px(px, py, hexc('#c8f6ff'))
    if not show_face or s < 0.9:
        return
    draw_sperm_face(cv, x, y, s, t, dir, ang, expr, talk, look, blink, comp, rx, ry, extra)


def draw_sperm_face(cv, x, y, s, t, dir, ang, expr, talk, look, blink, comp, rx, ry, extra=False):
    e = EXPR.get(expr, EXPR['neutral'])
    rot = ang  # face rotates with the head tilt
    cr, sr = math.cos(rot), math.sin(rot)

    def P(fx, fy):  # face-local (x right toward dir, y down) -> screen
        fx *= dir
        return x + fx * cr - fy * sr, y + fx * sr + fy * cr

    lk = e.get('look', (0, 0))
    lx = clamp(look[0] + lk[0], -1, 1) * dir; ly = clamp(look[1] + lk[1], -1, 1)
    eyes = [(-0.6, -0.9, 1.0), (3.6, -0.9, 0.92)]  # back eye, front eye (fx, fy, size)
    if comp:
        eyes = [(-0.4, -0.6, .92), (3.8, -0.6, .85)]
    shake_p = 0.35 * s * math.sin(t * 40) if expr in ('panic', 'scared') else 0
    for idx, (fx, fy, k) in enumerate(eyes):
        ex, ey = P(fx * s, fy * s)
        erx, ery = 1.95 * s * k, 2.45 * s * k
        if e.get('confused') and idx == 1:
            erx *= 1.18; ery *= 1.18
        lid = max(e['lid'], blink)
        if comp and not extra:
            lid = max(lid, 0.25)
        if e.get('arcs') and blink < 0.5:
            # happy closed arcs ^ ^
            for j in range(-2, 3):
                u = j / 2
                cv.px(ex + u * erx, ey - (1 - u * u) * ery * 0.55 + ery * 0.2, PUPIL)
                if s >= 2.5:
                    cv.px(ex + u * erx, ey - (1 - u * u) * ery * 0.55 + ery * 0.2 + 1, PUPIL)
            continue
        if lid >= 0.92:
            cv.line(ex - erx, ey + ery * 0.2, ex + erx, ey + ery * 0.2, PUPIL, max(1, s * 0.5))
            continue
        cv.ellipse(ex, ey, erx + 0.9, ery + 0.9, HERO_OUT if not comp else COMP_OUT, rot)
        cv.ellipse(ex, ey, erx, ery, EYE_W, rot)
        # pupil
        pr = 1.25 * s * k * e['pup']
        plx, ply = lx, ly
        if e.get('confused'):
            plx, ply = (lx + (0.6 if idx == 0 else -0.5) * dir, ly - 0.5 if idx == 0 else ly + 0.2)
        px_ = ex + plx * (erx - pr * 0.9) * 0.8 + shake_p
        py_ = ey + ply * (ery - pr * 0.9) * 0.7 + 0.2 * s
        if s >= 2.2:
            cv.ellipse(px_, py_, pr * 1.15, pr * 1.3, IRIS)
        cv.ellipse(px_, py_, pr * 0.8, pr * 0.95, PUPIL)
        cv.px(px_ - pr * 0.35 - 0.5 * dir, py_ - pr * 0.45, EYE_W)
        if e.get('sparkle') and s >= 2:
            cv.px(px_ + pr * 0.4, py_ + pr * 0.3, EYE_W)
            cv.px(ex + erx * 0.6, ey - ery * 0.6, (255, 250, 200))
        if lid > 0.05:
            # eyelid (head colour) from the top
            col = HERO_COLS[3] if not comp else COMP_COLS[3]
            x0, y0, m, u, v = cv.ellipse_mask(ex, ey, erx + 0.9, ery + 0.9, rot)
            if m is not None:
                mm = m & (v < -1 + 2 * lid)
                cv.mask_apply(x0, y0, mm, col)
                edge = m & (v >= -1 + 2 * lid) & (v < -1 + 2 * lid + 1.6 / max(1, ery))
                cv.mask_apply(x0, y0, edge, HERO_OUT)
    # brows
    bl, br, bh = e['brow']
    if comp and not extra:
        bl, br = bl - 0.25, br + 0.25
    for idx, (fx, fy, k) in enumerate(eyes):
        a = bl if idx == 0 else br
        if 'brow_r' in e and idx == 1:
            a, bh2 = e['brow_r']
        else:
            bh2 = bh
        hy = fy * s - 2.45 * s * k - 0.8 * s - bh2 * 0.7 * s
        w = 1.6 * s * k
        x1, y1 = P(fx * s - w, hy - a * w * (1 if idx == 0 else -1) * 0.6)
        x2, y2 = P(fx * s + w, hy + a * w * (1 if idx == 0 else -1) * 0.6)
        cv.line(x1, y1, x2, y2, BROW, max(1, 0.75 * s))
    # mouth
    mx, my = P(1.8 * s, 2.7 * s)
    m = e['mouth']
    if talk > 0.08:
        o = clamp(talk)
        cv.ellipse(mx, my + 0.3 * s * o, 1.6 * s * (0.7 + .3 * o) + .6, (0.5 + 1.5 * o) * s + .6, HERO_OUT, rot)
        cv.ellipse(mx, my + 0.3 * s * o, 1.6 * s * (0.7 + .3 * o), (0.5 + 1.5 * o) * s, MOUTH, rot)
        if o > 0.5 and s >= 2:
            cv.ellipse(mx, my + 0.3 * s * o + o * s * 0.9, 0.9 * s, 0.5 * s, TONGUE, rot)
        return
    lw = max(1, 0.6 * s)
    if m in ('smile', 'grin', 'laugh'):
        wd = {'smile': 1.5, 'grin': 2.0, 'laugh': 2.0}[m] * s
        if m == 'smile':
            pts = [P(1.8 * s + u * wd, 2.5 * s + (1 - u * u) * 0.9 * s) for u in np.linspace(-1, 1, 7)]
            cv.polyline(pts, HERO_OUT, lw)
        else:
            cv.ellipse(mx, my + 0.4 * s, wd + .6, 1.6 * s + .6, HERO_OUT, rot)
            cv.ellipse(mx, my + 0.4 * s, wd, 1.6 * s, MOUTH, rot)
            x0, y0, mm, u, v = cv.ellipse_mask(mx, my + 0.4 * s, wd + .7, 1.6 * s + .7, rot)
            if mm is not None:
                cv.mask_apply(x0, y0, mm & (v < -0.1), HERO_COLS[3])
                cv.mask_apply(x0, y0, mm & (v >= -0.1) & (v < 0.25), HERO_OUT)
            if s >= 2.5:
                cv.ellipse(mx, my + 1.3 * s, 0.9 * s, 0.45 * s, TONGUE, rot)
    elif m in ('o', 'o_small'):
        r = (1.0 if m == 'o' else 0.7) * s
        cv.ellipse(mx, my + 0.4 * s, r + .7, r * 1.2 + .7, HERO_OUT, rot)
        cv.ellipse(mx, my + 0.4 * s, r, r * 1.2, MOUTH, rot)
    elif m == 'scream':
        cv.ellipse(mx, my + 0.8 * s, 1.5 * s + .7, 2.0 * s + .7, HERO_OUT, rot)
        cv.ellipse(mx, my + 0.8 * s, 1.5 * s, 2.0 * s, MOUTH, rot)
        cv.ellipse(mx, my + 1.9 * s, 0.9 * s, 0.6 * s, TONGUE, rot)
    elif m in ('wavy', 'wavy_open'):
        pts = [P(1.8 * s + u * 1.8 * s, 2.7 * s + 0.55 * s * math.sin(u * 5 + t * 3)) for u in np.linspace(-1, 1, 9)]
        if m == 'wavy_open':
            cv.ellipse(mx, my + 0.5 * s, 1.4 * s, 0.9 * s, MOUTH, rot)
        cv.polyline(pts, HERO_OUT, lw)
    elif m == 'smirk':
        pts = [P(1.8 * s + u * 1.6 * s, 2.7 * s - (u + 1) * 0.45 * s * (u > 0) + 0.25 * s) for u in np.linspace(-1, 1, 7)]
        cv.polyline(pts, HERO_OUT, lw)
    elif m in ('frown', 'frown_small'):
        wd = (1.4 if m == 'frown' else 1.0) * s
        pts = [P(1.8 * s + u * wd, 3.0 * s - (1 - u * u) * 0.7 * s) for u in np.linspace(-1, 1, 7)]
        cv.polyline(pts, HERO_OUT, lw)
    elif m in ('flat', 'firm'):
        a1 = P(0.6 * s, 2.8 * s); a2 = P(3.0 * s, 2.8 * s if m == 'flat' else 2.6 * s)
        cv.line(*a1, *a2, HERO_OUT, lw)
    elif m == 'pant':
        cv.ellipse(mx, my + 0.4 * s, 1.0 * s + .6, (0.8 + 0.3 * math.sin(t * 9)) * s + .6, HERO_OUT, rot)
        cv.ellipse(mx, my + 0.4 * s, 1.0 * s, (0.8 + 0.3 * math.sin(t * 9)) * s, MOUTH, rot)
    if e.get('sweat') and s >= 1.5:
        sx, sy = P(-5.5 * s, -3.5 * s + (t * 6 % 2.5) * s)
        cv.ellipse(sx, sy, 0.9 * s, 1.3 * s, hexc('#9fd8f5'))
        cv.px(sx - 0.3 * s, sy - 0.4 * s, (255, 255, 255))


# ======================================================= bacterium (lactobacillus-like rod)
BAC_COLS = C('#163b33', '#24695a', '#3f9e7d', '#7fd3a6', '#c4f2d2')
BAC_OUT = hexc('#0d2621')

def draw_bacterium(cv, x, y, s, t, expr='smug', talk=0.0, dir=-1, blink=0.0, look=(0, 0), laugh=0.0):
    bob = math.sin(t * 2.3) * 1.2 * s
    y = y + bob
    ang = 0.08 * math.sin(t * 1.7)
    # pili
    for k in range(14):
        th = k / 14 * 2 * math.pi + 0.3 * math.sin(t * 2 + k)
        r1x, r1y = 13.5 * s, 6.0 * s
        px0 = x + r1x * math.cos(th); py0 = y + r1y * math.sin(th)
        px1 = x + (r1x + 3 * s) * math.cos(th + 0.15 * math.sin(t * 3 + k)); py1 = y + (r1y + 3 * s) * math.sin(th + .1)
        cv.line(px0, py0, px1, py1, BAC_COLS[2])
    cv.shaded_ellipse(x, y, 14 * s, 6.2 * s, BAC_COLS, ang=ang, outline=BAC_OUT, light=(-0.4, -0.75))
    # spots
    for k, (fx, fy, r) in enumerate([(-8, 1.5, 1.4), (-4.5, -2.5, 1.0), (-10, -1.5, .8), (6.5, 3, .9)]):
        cv.ellipse(x + fx * s * -dir * -1, y + fy * s, r * s, r * s * .8, BAC_COLS[1])
    # face on the leading end
    fx0 = x + dir * 7.0 * s
    e = EXPR.get(expr, EXPR['smug'])
    for i, ox in enumerate((-2.2, 2.4)):
        ex, ey = fx0 + ox * s, y - 1.0 * s
        lid = max(e['lid'], blink)
        if e.get('arcs') or laugh > 0.5:
            pts = [(ex + u * 1.8 * s, ey - (1 - u * u) * 1.2 * s) for u in np.linspace(-1, 1, 6)]
            cv.polyline(pts, BAC_OUT, max(1, .6 * s)); continue
        cv.ellipse(ex, ey, 1.9 * s + .8, 2.3 * s + .8, BAC_OUT)
        cv.ellipse(ex, ey, 1.9 * s, 2.3 * s, EYE_W)
        px_, py_ = ex + (look[0] * dir + .25 * dir) * s, ey + look[1] * s + .3 * s
        cv.ellipse(px_, py_, 1.05 * s, 1.25 * s, hexc('#1f5f4a'))
        cv.ellipse(px_, py_, .65 * s, .8 * s, PUPIL)
        cv.px(px_ - .4 * s, py_ - .5 * s, EYE_W)
        if lid > 0.05:
            x0, y0, m, u, v = cv.ellipse_mask(ex, ey, 1.9 * s + .8, 2.3 * s + .8)
            if m is not None:
                cv.mask_apply(x0, y0, m & (v < -1 + 2 * lid), BAC_COLS[3])
                cv.mask_apply(x0, y0, m & (v >= -1 + 2 * lid) & (v < -1 + 2 * lid + 1.5 / (2.3 * s)), BAC_OUT)
        # brows (sarcastic: one raised)
        a = (-0.5 if i == 0 else 0.35) if expr in ('smug', 'neutral') else (0.2 if i == 0 else -0.2)
        hy = ey - 3.6 * s - (0.8 * s if i == 1 and expr == 'smug' else 0)
        cv.line(ex - 1.6 * s, hy + a * s, ex + 1.6 * s, hy - a * s, BAC_OUT, max(1, .7 * s))
    mx, my = fx0 + 0.3 * s, y + 3.0 * s
    if talk > 0.08 or laugh > 0:
        o = max(talk, laugh * (0.6 + 0.4 * abs(math.sin(t * 14))))
        cv.ellipse(mx, my, 2.0 * s + .7, (0.6 + 1.3 * o) * s + .7, BAC_OUT)
        cv.ellipse(mx, my, 2.0 * s, (0.6 + 1.3 * o) * s, hexc('#3a1426'))
        if o > .4:
            cv.ellipse(mx, my + .8 * o * s, 1.1 * s, .5 * s, TONGUE)
    else:
        pts = [(mx + u * 2.0 * s, my + (0.5 * s if u < 0 else -0.4 * s * u)) for u in np.linspace(-1, 1, 7)]
        cv.polyline(pts, BAC_OUT, max(1, .6 * s))


# ======================================================= immune cell (no face: it just does its job)
IMM_COLS = C('#231a3e', '#3d2c63', '#5e3f86', '#93518a', '#c77ba6', '#f0b3cf')
IMM_OUT = hexc('#140f26')

def draw_immune(cv, x, y, R, t, reach=(1, 0), reach_amt=0.0, alpha=None):
    rd = math.atan2(reach[1], reach[0])

    def rf(th):
        r = 1 + 0.07 * np.sin(3 * th + t * 1.3) + 0.05 * np.sin(5 * th - t * 1.9) + 0.03 * np.sin(9 * th + t * 3)
        if reach_amt:
            dd = np.angle(np.exp(1j * (th - rd)))
            r = r + reach_amt * 0.35 * np.exp(-(dd / 0.35) ** 2)
        return r
    res = cv.shaded_blob(x, y, rf, R, IMM_COLS, outline=IMM_OUT, rim=hexc('#f2ae5d'), alpha=alpha)
    # lobed nucleus + granules
    for k, (ox, oy, rr) in enumerate([(-.18, -.05, .2), (.06, -.18, .19), (.16, .12, .18)]):
        cv.shaded_ellipse(x + ox * R + math.sin(t + k) * R * .02, y + oy * R, rr * R, rr * R * .85,
                          C('#1e1535', '#2e2050', '#47336f'), alpha=alpha)
    r = np.random.default_rng(7)
    for k in range(26):
        th = r.random() * 6.28 + t * 0.15; rr = (0.35 + 0.5 * r.random()) * R
        cv.px(x + rr * math.cos(th), y + rr * math.sin(th) * .95, hexc('#f2ae5d') if k % 3 == 0 else hexc('#a64c78'))


# ======================================================= egg cell
EGG_COLS = C('#7a4b2a', '#b9773b', '#e2a450', '#f5c66b', '#ffe6a3', '#fff1be')
ZONA = hexc('#fff6dc')
CORONA = C('#a86a4a', '#d79a6e', '#f1c39a', '#ffe3c4')

def draw_egg(cv, x, y, R, t, corona=1.0, face=0.0, talk=0.0, zona_wave=0.0, glow=1.0, eyes_open=0.0,
             corona_spread=0.0, seed=3):
    if glow:
        cv.glow(x, y, R * 2.1, hexc('#f5c66b'), 0.55 * glow)
    # corona radiata cells
    r = np.random.default_rng(seed)
    if corona > 0:
        n = 70
        for k in range(n):
            th = k / n * 2 * math.pi + r.random() * 0.1
            rr = R * (1.18 + 0.22 * r.random() + corona_spread * (0.3 + 0.8 * r.random()))
            wob = math.sin(t * 1.1 + k) * R * 0.012
            cr = R * (0.07 + 0.03 * r.random())
            if r.random() < corona:
                cv.shaded_ellipse(x + (rr + wob) * math.cos(th), y + (rr + wob) * math.sin(th), cr, cr * .9, CORONA,
                                  outline=hexc('#6d3d2c') if cr > 4 else None)
    # zona pellucida (translucent glassy shell)
    cv.disc(x, y, R * 1.11, hexc('#e9cf9a'), alpha=0.55)
    cv.ring(x, y, R * 1.1, max(1, R * 0.02), ZONA)
    if zona_wave > 0:
        cv.ring(x, y, R * (1.0 + 0.11 * (zona_wave % 1.0)), max(1, R * .025), hexc('#ffffff'), alpha=0.8 * (1 - zona_wave % 1.0))
    # cytoplasm
    cv.shaded_ellipse(x, y, R, R, EGG_COLS, outline=hexc('#5c3520'), light=(-0.4, -0.6))
    for k in range(int(R * 0.9)):
        th = r.random() * 6.28; rr = math.sqrt(r.random()) * R * 0.9
        gx = x + rr * math.cos(th + t * 0.05); gy = y + rr * math.sin(th + t * 0.05)
        cv.px(gx, gy, EGG_COLS[2] if k % 2 else EGG_COLS[4])
    # fictional face (subtle)
    if face > 0:
        a = clamp(face)
        for sx in (-1, 1):
            ex, ey = x + sx * R * 0.22, y - R * 0.02
            if eyes_open > 0.5:
                cv.ellipse(ex, ey, R * .045, R * .06, hexc('#5c3520'), alpha=a)
                cv.px(ex - R * .015, ey - R * .02, (255, 255, 255))
            else:
                pts = [(ex + u * R * .07, ey + (1 - u * u) * R * 0.035) for u in np.linspace(-1, 1, 7)]
                for p, q in zip(pts[:-1], pts[1:]):
                    cv.line(*p, *q, hexc('#7a4b2a'))
            cv.ellipse(ex + sx * R * 0.03, ey + R * 0.11, R * .06, R * .03, hexc('#f39a7a'), alpha=0.6 * a)
        mx, my = x, y + R * 0.17
        if talk > 0.08:
            cv.ellipse(mx, my, R * .05, R * (0.015 + 0.04 * talk), hexc('#6b2a2a'), alpha=a)
        else:
            pts = [(mx + u * R * .06, my + (1 - u * u) * R * .025) for u in np.linspace(-1, 1, 6)]
            for p, q in zip(pts[:-1], pts[1:]):
                cv.line(*p, *q, hexc('#7a4b2a'))


# ======================================================= humans (design-locked)
MAN = dict(skin=C('#8f5c3f', '#b67c58', '#cf9873', '#e4b48f'), hair=C('#1f1612', '#33241d', '#4f3a2e'),
           eye=hexc('#2a1d1a'), lip=hexc('#9a5a48'), brow=hexc('#2a1d18'), stubble=hexc('#a07257'))
WOMAN = dict(skin=C('#b77d62', '#d9a284', '#f0c3a0', '#fbdcc0'), hair=C('#5c2617', '#8a3d26', '#b05634', '#cf7a4c'),
             eye=hexc('#3a2218'), lip=hexc('#c25e5e'), brow=hexc('#6a2e1e'), clip=hexc('#f4c78b'))
OUTFITS = {
    'man_default': dict(top=C('#1f4a61', '#2f6f8f', '#4b94b3'), pants=C('#262a38', '#3a3f52'), shoe=hexc('#1c1c22')),
    'man_autumn': dict(top=C('#4a3326', '#6e4a35', '#8f6448'), pants=C('#262a38', '#3a3f52'), shoe=hexc('#1c1c22'), scarf=hexc('#b94d37')),
    'man_summer': dict(top=C('#a9b7c4', '#dde6ee', '#ffffff'), pants=C('#4a4236', '#6b604e'), shoe=hexc('#3a2f28')),
    'man_home': dict(top=C('#38455c', '#4f607d', '#6c80a0'), pants=C('#2a2d36', '#3c4050'), shoe=hexc('#5a5a66')),
    'woman_default': dict(top=C('#b07722', '#e0a542', '#f4c870'), inner=hexc('#fff0d2'), pants=C('#2e4466', '#4a6a9a'), shoe=hexc('#5b2e2a')),
    'woman_autumn': dict(top=C('#5a2a3a', '#814f63', '#a6738a'), inner=hexc('#fff0d2'), pants=C('#2e2f3d', '#45475a'), shoe=hexc('#3b2622'), scarf=hexc('#e0a542')),
    'woman_summer': dict(top=C('#a04c58', '#dc969c', '#f4c0c3'), inner=None, pants=C('#a04c58', '#dc969c'), shoe=hexc('#e8d6c0'), dress=True),
    'woman_home': dict(top=C('#5d7f73', '#81a89a', '#a9cbbd'), inner=None, pants=C('#3d4a55', '#56687a'), shoe=hexc('#d9c9b6')),
    'woman_maternity': dict(top=C('#a85d70', '#dc969c', '#f4c7a4'), inner=None, pants=C('#3d4a55', '#56687a'), shoe=hexc('#d9c9b6')),
    'woman_gown': dict(top=C('#7d9bb3', '#a8c4d8', '#d6e6f0'), inner=None, pants=C('#7d9bb3', '#a8c4d8'), shoe=hexc('#e0e0e0'), dress=True),
}


def _arm(cv, sx, sy, a1, a2, u, col, skin, l1=14, l2=13, w=3.2):
    ex = sx + math.sin(a1) * l1 * u; ey = sy + math.cos(a1) * l1 * u
    hx = ex + math.sin(a1 + a2) * l2 * u; hy = ey + math.cos(a1 + a2) * l2 * u
    cv.capsule(sx, sy, ex, ey, w * u + 1.0, hexc('#1a1420'))
    cv.capsule(ex, ey, hx, hy, w * .9 * u + 1.0, hexc('#1a1420'))
    cv.capsule(sx, sy, ex, ey, w * u, col)
    cv.capsule(ex, ey, hx, hy, w * .9 * u, col)
    cv.disc(hx, hy, 2.3 * u + .5, hexc('#1a1420'))
    cv.disc(hx, hy, 2.3 * u, skin)
    return hx, hy


def pose(name, t=0.0):
    """Named arm poses in absolute screen angles (a1 from straight down, + = toward +x).
    Suffix _l mirrors a pose."""
    mirror = name.endswith('_l')
    base = name[:-2] if mirror or name.endswith('_r') else name
    D = (-0.1, 0.12), (0.1, -0.12)
    P = {
        'down': D,
        'reach': ((0.55, 1.05), (0.75, 0.85)),
        'hold': (D[0], (0.55, 0.05)),
        'chest': ((0.25, 1.95), (-0.25, -1.95)),
        'book': (D[0], (-0.3, -1.9)),
        'umbrella': (D[0], (2.7, 0.35)),
        'belly': ((0.4, 1.25), (-0.4, -1.25)),
        'wave': (D[0], (2.5, 0.4 * math.sin(t * 9))),
        'gesture': (D[0], (0.45, 1.5 + 0.25 * math.sin(t * 6))),
        'cradle': ((0.55, 1.55), (-0.55, -1.45)),
        'hug': ((0.9, 1.2), (1.1, 1.0)),
        'phone': (D[0], (-0.35, -2.25)),
        'tummy_touch': (D[0], (0.95, 0.35)),
        'test': ((0.35, 1.7), (-0.35, -1.7)),
        'hips': ((-0.5, 1.6), (0.5, -1.6)),
    }
    l, r = P[base]
    if mirror:
        l, r = (-r[0], -r[1]), (-l[0], -l[1])
    return dict(l=l, r=r)


def draw_person(cv, who, x, y, u, t=0.0, facing=0, walk=None, outfit=None, expr='smile', talk=0.0,
                blink=0.0, look=(0, 0), arms=None, belly=0.0, head_tilt=0.0, tears=0.0, blush=0.0,
                sit=False, bob=0.0, carry=None, alpha=None):
    """Full-body pixel person. (x,y)=feet centre, u=pixels per unit (~100 units tall)."""
    P = MAN if who == 'man' else WOMAN
    of = OUTFITS[outfit or (who + '_default')]
    tall = 1.0 if who == 'man' else 0.93
    y = y - bob * u
    hipy = y - 46 * u * tall
    shy = y - 75 * u * tall
    hx = x
    # walk cycle
    if walk is not None:
        ph = walk * 2 * math.pi
        lsw = math.sin(ph) * 0.45; rsw = -lsw
        asw = math.sin(ph) * 0.5
        y_b = abs(math.cos(ph)) * 1.2 * u
        hipy -= y_b; shy -= y_b
    else:
        lsw = rsw = 0.0; asw = 0.0
    out = hexc('#1a1420')
    hairdark = P['hair'][0]
    # long hair (woman) behind body
    headcy = shy - 13 * u
    if who == 'woman':
        cv.ellipse(hx + facing * -1.5 * u, headcy + 7 * u, 10.5 * u, 14 * u, P['hair'][0])
        cv.ellipse(hx + facing * -1.5 * u, headcy + 6 * u, 9.6 * u, 13 * u, P['hair'][1])
    # legs
    pc = of['pants']
    for side, sw in ((-1, lsw), (1, rsw)):
        lx0 = hx + side * 4.2 * u
        if sit:
            kx, ky = lx0 + facing * 14 * u + side * .5 * u, hipy + 1 * u
            fx, fy = kx + facing * 1 * u, y
        else:
            kx, ky = lx0 + math.sin(sw) * 11 * u * (1 if facing else 0.4), hipy + 22 * u
            fx, fy = kx + math.sin(sw * 0.6) * 10 * u * (1 if facing else 0.4), y - (0 if sw * (1 if facing >= 0 else -1) <= 0 else 1.5 * u * abs(sw))
        cv.capsule(lx0, hipy, kx, ky, 4.1 * u + 1.0, out)
        cv.capsule(kx, ky, fx, fy - 2 * u, 3.6 * u + 1.0, out)
        cv.capsule(lx0, hipy, kx, ky, 4.1 * u, pc[1] if not of.get('dress') else P['skin'][2])
        cv.capsule(kx, ky, fx, fy - 2 * u, 3.6 * u, pc[1] if not of.get('dress') else P['skin'][2])
        cv.ellipse(fx + (facing or 0.3) * 2 * u, fy - 1.3 * u, 4.2 * u + .5, 2.0 * u + .5, out)
        cv.ellipse(fx + (facing or 0.3) * 2 * u, fy - 1.3 * u, 4.2 * u, 2.0 * u, of['shoe'])
    tc = of['top']
    # back arm
    if arms is None:
        arms = dict(l=(-0.1 + asw * .8, 0.12), r=(0.1 - asw * .8, -0.12))
    elif isinstance(arms, str):
        arms = pose(arms, t)
    la, ra = arms['l'], arms['r']
    back_side = -1 if facing >= 0 else 1
    def arm_of(side):
        a = la if side == -1 else ra
        return a
    a = arm_of(back_side)
    _arm(cv, hx + back_side * 10 * u, shy + 2 * u, a[0] * -back_side * -1 if False else a[0], a[1], u, tc[0], P['skin'][1])
    # torso
    waist = 8.5 * u if who == 'man' else 7.5 * u
    shw = 11 * u if who == 'man' else 9.5 * u
    hipw = 9 * u if who == 'man' else 10 * u
    if of.get('dress'):
        pts = [(hx - shw, shy), (hx + shw, shy), (hx + waist, shy + 15 * u), (hx + hipw + 5 * u, y - 16 * u),
               (hx - hipw - 5 * u, y - 16 * u), (hx - waist, shy + 15 * u)]
    else:
        pts = [(hx - shw, shy), (hx + shw, shy), (hx + waist, shy + 16 * u), (hx + hipw, hipy + 3 * u),
               (hx - hipw, hipy + 3 * u), (hx - waist, shy + 16 * u)]
    cv.poly(pts, tc[1], outline=out)
    # shading strip
    cv.poly([(hx + shw * .45 * -facing - 1, shy + 2), (hx + shw * .9 * -facing if facing else hx - shw * .85, shy + 2),
             (hx - hipw * .95 if facing >= 0 else hx + hipw * .95, hipy + 2 * u), (hx - hipw * .45 if facing >= 0 else hx + hipw * .45, hipy + 2 * u)],
            tc[0])
    if of.get('inner'):
        cv.poly([(hx - 3.5 * u + facing * 1.5 * u, shy), (hx + 3.5 * u + facing * 1.5 * u, shy),
                 (hx + 2.5 * u + facing * 1.5 * u, hipy), (hx - 2.5 * u + facing * 1.5 * u, hipy)], of['inner'])
    if of.get('scarf'):
        cv.ellipse(hx + facing * u, shy + 1 * u, 7 * u, 3 * u, of['scarf'])
        cv.rect(hx + facing * u + 2 * u, shy + 1 * u, hx + facing * u + 5 * u, shy + 12 * u, of['scarf'])
    # pregnancy (same woman, belly grows; side bulge when turned)
    if belly > 0:
        bcx = hx + facing * belly * 6 * u
        bcy = hipy - 9 * u
        brx = (7 + 6 * belly) * u * (1.0 if facing == 0 else 0.9)
        bry = (6 + 6.5 * belly) * u
        cv.shaded_ellipse(bcx, bcy, brx, bry, [tc[0], tc[1], tc[1], tc[2]], outline=out, light=(-0.5, -0.5))
    # front arm
    a = arm_of(-back_side)
    hand = _arm(cv, hx - back_side * 10 * u, shy + 2 * u, a[0], a[1], u, tc[1], P['skin'][2])
    # neck + head
    cv.rect(hx - 2.6 * u, shy - 5 * u, hx + 2.6 * u, shy + 1, P['skin'][1])
    draw_head(cv, who, hx, headcy, u, t=t, facing=facing, expr=expr, talk=talk, blink=blink, look=look,
              tilt=head_tilt, tears=tears, blush=blush)
    return hand


def draw_head(cv, who, cx, cy, u, t=0.0, facing=0, expr='smile', talk=0.0, blink=0.0, look=(0, 0), tilt=0.0,
              tears=0.0, blush=0.0, back_hair=False):
    """Head + hair + face.  u = pixels per unit (head ~16x19 units)."""
    P = MAN if who == 'man' else WOMAN
    out = hexc('#1a1420')
    sk = P['skin']; hr = P['hair']
    f = facing
    if back_hair and who == 'woman':
        cv.ellipse(cx - f * 1.5 * u, cy + 7 * u, 10.5 * u, 14 * u, hr[0])
        cv.ellipse(cx - f * 1.5 * u, cy + 6 * u, 9.6 * u, 13 * u, hr[1])
    # ears
    for sd in (-1, 1):
        if f * sd > 0:
            continue
        cv.ellipse(cx + sd * 7.8 * u + f * 1.5 * u, cy + 0.8 * u, 1.6 * u + .5, 2.4 * u + .5, out)
        cv.ellipse(cx + sd * 7.8 * u + f * 1.5 * u, cy + 0.8 * u, 1.6 * u, 2.4 * u, sk[1])
    # face
    cv.shaded_ellipse(cx, cy, 8 * u, 9.6 * u, sk, ang=tilt, outline=out, light=(-0.35 - 0.3 * f, -0.6))
    if who == 'man':
        # stubble shadow along jaw (identity marker)
        x0, y0, m, uu, vv = cv.ellipse_mask(cx, cy, 8 * u - 1, 9.6 * u - 1, tilt)
        if m is not None and u >= 1.4:
            mm = m & (vv > 0.62) & (np.abs(uu) < 0.8) & (BAYER[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] < 0.16)
            cv.mask_apply(x0, y0, mm, P['stubble'])
    fx = f * 2.0 * u
    # eyes
    ex_off = 3.3 * u
    e = expr
    for sd in (-1, 1):
        ex = cx + fx + sd * ex_off * (0.8 if f * sd < 0 else 1.0)
        ey = cy + 0.6 * u
        closed = blink > 0.5 or e in ('laugh', 'joy', 'cry_happy', 'sleep', 'content')
        if u < 1.6:
            if closed:
                cv.px(ex, ey, P['eye']); cv.px(ex + 1, ey, P['eye'])
            else:
                cv.rect(ex - .5, ey - 1, ex + .8, ey + 1, P['eye'])
            continue
        if closed:
            pts = [(ex + k * 1.4 * u, ey - (1 - k * k) * 0.9 * u * (1 if e != 'sleep' else -0.6)) for k in np.linspace(-1, 1, 6)]
            cv.polyline(pts, P['eye'], max(1, .45 * u))
        else:
            big = 1.15 if e in ('surprise', 'wonder') else 1.0
            cv.ellipse(ex, ey, 1.7 * u * big, 1.5 * u * big, (250, 248, 245))
            ix = ex + look[0] * 0.6 * u; iy = ey + look[1] * 0.5 * u
            cv.ellipse(ix, iy, 1.05 * u * big, 1.3 * u * big, P['eye'])
            cv.px(ix - .35 * u, iy - .5 * u, (255, 255, 255))
            cv.line(ex - 1.9 * u, ey - 1.4 * u * big, ex + 1.9 * u, ey - 1.4 * u * big, out, max(1, .4 * u))
            if who == 'woman':
                cv.px(ex + sd * 2.1 * u, ey - 1.6 * u, out)
        # brows
        by = ey - 3.0 * u - (0.8 * u if e in ('surprise', 'wonder', 'worry') else 0)
        tilt_b = {'worry': -0.6, 'sad': -0.6, 'angry': 0.6, 'cry_happy': -0.4, 'confused': 0.5 * sd}.get(e, 0)
        cv.line(ex - 1.8 * u, by + tilt_b * sd * u * -1, ex + 1.8 * u, by - tilt_b * sd * u * -1 * -1 if False else by + tilt_b * sd * u,
                P['brow'], max(1, .55 * u * (1.3 if who == 'man' else 1)))
        if tears > 0 and u >= 1.6:
            ty = ey + 1.6 * u + (t * 9 % 5) * u * tears
            cv.ellipse(ex + sd * .4 * u, ty, .55 * u, .8 * u, hexc('#a9dcf5'))
            cv.line(ex + sd * .4 * u, ey + 1.4 * u, ex + sd * .4 * u, ty, hexc('#cfeefc'))
    # nose
    if u >= 1.6:
        cv.line(cx + fx * 1.4 + 0.2 * u, cy + 2.4 * u, cx + fx * 1.4 + 0.8 * u, cy + 4.0 * u, sk[0], max(1, .45 * u))
    # blush
    if blush > 0 and u >= 1.4:
        for sd in (-1, 1):
            cv.ellipse(cx + fx + sd * 4.4 * u, cy + 3.6 * u, 1.6 * u, .9 * u, hexc('#e0787a'), alpha=0.5 * blush)
    # mouth
    mx, my = cx + fx * 1.1, cy + 5.6 * u
    lw = max(1, .5 * u)
    if talk > 0.08:
        cv.ellipse(mx, my, 1.8 * u, (.4 + 1.3 * talk) * u, hexc('#5a2034'))
    elif e in ('smile', 'content', 'cry_happy', 'joy'):
        pts = [(mx + k * 2.2 * u, my + (1 - k * k) * 0.9 * u - .4 * u) for k in np.linspace(-1, 1, 7)]
        cv.polyline(pts, P['lip'] if u >= 2 else out, lw)
    elif e == 'laugh':
        cv.ellipse(mx, my + .3 * u, 2.4 * u, 1.6 * u, hexc('#5a2034'))
        cv.rect(mx - 1.8 * u, my - 1 * u, mx + 1.8 * u, my - .3 * u, (250, 250, 250))
    elif e in ('surprise', 'wonder'):
        cv.ellipse(mx, my + .3 * u, 1.0 * u, 1.3 * u, hexc('#5a2034'))
    elif e in ('worry', 'sad', 'pain'):
        pts = [(mx + k * 1.8 * u, my + .4 * u - (1 - k * k) * 0.6 * u) for k in np.linspace(-1, 1, 7)]
        cv.polyline(pts, P['lip'] if u >= 2 else out, lw)
    elif e == 'sick':
        pts = [(mx + k * 2.0 * u, my + .4 * u + 0.4 * u * math.sin(k * 6)) for k in np.linspace(-1, 1, 9)]
        cv.polyline(pts, out, lw)
    elif e == 'confused':
        pts = [(mx + k * 2.0 * u, my + 0.45 * u * math.sin(k * 5 + t * 2)) for k in np.linspace(-1, 1, 9)]
        cv.polyline(pts, out, lw)
    elif e == 'kiss':
        cv.ellipse(mx + f * .5 * u, my, .9 * u, .8 * u, P['lip'])
    else:
        cv.line(mx - 1.6 * u, my, mx + 1.6 * u, my, P['lip'] if u >= 2 else out, lw)
    # hair (front)
    if who == 'man':
        cv.ellipse(cx + f * -0.4 * u, cy - 6.2 * u, 8.6 * u, 5.4 * u, hr[1])
        cv.poly([(cx - 8.4 * u, cy - 5 * u), (cx + 8.4 * u, cy - 5.5 * u), (cx + 8.2 * u, cy - 1.5 * u),
                 (cx + 6.5 * u, cy - 4.4 * u), (cx - 1 * u, cy - 4.6 * u), (cx - 5 * u, cy - 3.2 * u), (cx - 8.2 * u, cy - 0.5 * u)], hr[1])
        cv.poly([(cx - 3 * u, cy - 11 * u), (cx + 6 * u, cy - 9.5 * u), (cx + 8.6 * u, cy - 6.5 * u), (cx + 2 * u, cy - 8.4 * u)], hr[2])
        cv.rect(cx - 8.2 * u, cy - 3 * u, cx - 7 * u, cy + 2 * u, hr[0])
        cv.rect(cx + 7 * u, cy - 3 * u, cx + 8.2 * u, cy + 2 * u, hr[0])
    else:
        cv.ellipse(cx - f * 0.4 * u, cy - 5.6 * u, 9.0 * u, 6.0 * u, hr[1])
        cv.poly([(cx - 9 * u, cy - 5 * u), (cx + 9 * u, cy - 5 * u), (cx + 8.4 * u, cy + 3 * u),
                 (cx + 5.5 * u, cy - 3.0 * u), (cx - 2 * u, cy - 4.2 * u), (cx - 7.5 * u, cy - 1.5 * u), (cx - 8.6 * u, cy + 4 * u)], hr[1])
        cv.poly([(cx - 6 * u, cy - 10 * u), (cx + 3 * u, cy - 10.5 * u), (cx - 2 * u, cy - 6.5 * u), (cx - 7 * u, cy - 5 * u)], hr[2])
        # signature golden hair clip
        cv.rect(cx + 5.0 * u, cy - 6.0 * u, cx + 7.6 * u, cy - 4.6 * u, P['clip'])
        cv.px(cx + 5.4 * u, cy - 5.8 * u, (255, 245, 220))
        # long strands framing face
        cv.capsule(cx - 8.6 * u, cy - 2 * u, cx - 9.4 * u, cy + 9 * u, 1.8 * u, hr[1])
        cv.capsule(cx + 8.6 * u, cy - 2 * u, cx + 9.2 * u, cy + 9 * u, 1.8 * u, hr[1])


def draw_bust(cv, who, cx, cy, u, outfit=None, **kw):
    """Close-up: head + shoulders. (cx,cy)=head centre."""
    of = OUTFITS[outfit or (who + '_default')]
    out = hexc('#1a1420')
    P = MAN if who == 'man' else WOMAN
    f = kw.get('facing', 0)
    if who == 'woman':
        cv.ellipse(cx - f * 1.5 * u, cy + 7 * u, 10.5 * u, 14 * u, P['hair'][0])
        cv.ellipse(cx - f * 1.5 * u, cy + 6 * u, 9.6 * u, 13 * u, P['hair'][1])
    shw = (13 if who == 'man' else 11.5) * u
    sh = [(cx - shw * 1.25, cy + 40 * u), (cx - shw * 1.15, cy + 19 * u), (cx - shw * .7, cy + 13.5 * u),
          (cx + shw * .7, cy + 13.5 * u), (cx + shw * 1.15, cy + 19 * u), (cx + shw * 1.25, cy + 40 * u)]
    cv.poly(sh, of['top'][1], outline=out)
    cv.poly([(cx - shw * 1.25, cy + 40 * u), (cx - shw * 1.15, cy + 19 * u), (cx - shw * .8, cy + 15 * u), (cx - shw * .6, cy + 40 * u)], of['top'][0])
    if of.get('inner'):
        cv.poly([(cx - 3.5 * u, cy + 12 * u), (cx + 3.5 * u, cy + 12 * u), (cx + 2 * u, cy + 30 * u), (cx - 2 * u, cy + 30 * u)], of['inner'])
    cv.rect(cx - 3 * u, cy + 7 * u, cx + 3 * u, cy + 13 * u, P['skin'][1])
    draw_head(cv, who, cx, cy, u, **kw)


# ======================================================= baby
BABY_SKIN = C('#c98a72', '#e6a98e', '#f6c7ae', '#ffe0cc')

def draw_baby(cv, cx, cy, u, t=0.0, expr='calm', eyes=0.0, cry=0.0, blanket=hexc('#f4e2a0'), hand=None):
    """Swaddled newborn. expr: calm | cry | confused | smile | sleep."""
    out = hexc('#1a1420')
    bl2 = lerpc(blanket, (0, 0, 0), 0.22)
    cv.ellipse(cx + 4 * u, cy + 9 * u, 13 * u + .7, 10 * u + .7, out)
    cv.ellipse(cx + 4 * u, cy + 9 * u, 13 * u, 10 * u, blanket)
    cv.ellipse(cx + 6 * u, cy + 12 * u, 9 * u, 5 * u, bl2)
    cv.ellipse(cx, cy, 9.5 * u + .7, 9.0 * u + .7, out)
    cv.ellipse(cx, cy, 9.5 * u, 9.0 * u, blanket)
    cv.shaded_ellipse(cx, cy + .5 * u, 6.8 * u, 6.3 * u, BABY_SKIN, outline=out)
    # wisp of hair (auburn-brown: a mix of both parents)
    cv.ellipse(cx - .5 * u, cy - 5.3 * u, 3.6 * u, 1.3 * u, hexc('#6a3424'))
    cv.px(cx + 1.5 * u, cy - 6.5 * u, hexc('#6a3424'))
    ey = cy + .3 * u
    for sd in (-1, 1):
        ex = cx + sd * 2.6 * u
        conf = expr == 'confused'
        if eyes > 0.5 and expr != 'cry':
            r = 1.0 * u * (1.25 if conf and sd > 0 else 1.0)
            cv.ellipse(ex, ey, r, r * 1.1, hexc('#2c2430'))
            cv.px(ex - .3 * u, ey - .4 * u, (255, 255, 255))
        else:
            pts = [(ex + k * 1.2 * u, ey + (1 - k * k) * (.5 if expr != 'cry' else -.5) * u) for k in np.linspace(-1, 1, 5)]
            cv.polyline(pts, hexc('#5a3a3a'))
        if conf:
            by = ey - 2.2 * u - (0.9 * u if sd > 0 else 0)
            cv.line(ex - 1.1 * u, by + (0.3 * u if sd < 0 else -0.2 * u), ex + 1.1 * u, by, hexc('#8a5a48'), max(1, .4 * u))
        elif expr == 'cry':
            cv.line(ex - 1 * u, ey - 2 * u + sd * .3 * u, ex + 1 * u, ey - 2 * u - sd * .3 * u, hexc('#8a5a48'))
    cv.ellipse(cx - 4.3 * u, cy + 2.4 * u, 1.3 * u, .7 * u, hexc('#f09a90'), alpha=.6)
    cv.ellipse(cx + 4.3 * u, cy + 2.4 * u, 1.3 * u, .7 * u, hexc('#f09a90'), alpha=.6)
    mx, my = cx, cy + 3.6 * u
    if expr == 'cry' or cry > 0:
        o = 0.6 + 0.4 * abs(math.sin(t * 6))
        cv.ellipse(mx, my, 1.6 * u, 1.3 * u * o, hexc('#7a2a3a'))
    elif expr == 'confused':
        pts = [(mx + k * 1.6 * u, my + .35 * u * math.sin(k * 5 + t * 2)) for k in np.linspace(-1, 1, 8)]
        cv.polyline(pts, hexc('#7a3a3a'))
    elif expr == 'smile':
        pts = [(mx + k * 1.4 * u, my + (1 - k * k) * .6 * u - .3 * u) for k in np.linspace(-1, 1, 6)]
        cv.polyline(pts, hexc('#7a3a3a'))
    else:
        cv.ellipse(mx, my, .6 * u, .4 * u, hexc('#c86a6a'))
    if hand is not None:
        hx, hy = hand
        cv.disc(hx, hy, 1.9 * u + .6, out)
        cv.disc(hx, hy, 1.9 * u, BABY_SKIN[2])
