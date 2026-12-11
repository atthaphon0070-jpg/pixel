"""EP23 direction: frame(t) -> 360x640 canvas."""
import math
import numpy as np
from pxlib import *  # noqa
from scenes import *  # noqa

HS = 9.0  # hero head half-width in world units (swamp scale)


def keys(t, ks):
    if t <= ks[0][0]:
        return ks[0][1:]
    for a, b in zip(ks, ks[1:]):
        if t <= b[0]:
            f = smooth((t - a[0]) / (b[0] - a[0])) if b[0] > a[0] else 1.0
            return tuple(lerp(x, y, f) for x, y in zip(a[1:], b[1:]))
    return ks[-1][1:]


def bump(t, t0, d=0.35):
    x = (t - t0) / d
    return math.sin(math.pi * x) if 0 <= x <= 1 else 0.0


def whero(cv, cam, x, y, t, scale=1.0, **kw):
    sx, sy = cam.s(x, y)
    hero(cv, sx, sy, HS * cam.z * scale, t, **kw)
    return sx, sy


def sparkle(cv, x, y, r, t, ph=0.0, col=None):
    k = 0.5 + 0.5 * math.sin(t * 9 + ph)
    rr = max(1, r * k)
    col = WHITE if col is None else col
    line(cv, x - rr, y, x + rr, y, col)
    line(cv, x, y - rr, x, y + rr, col)
    if rr > 2:
        pts(cv, [x], [y], CORN_T[4], 2)


def draw_floats(cv, t, cam, spin=0.0, tilt=0.0, surge=0.0, skip=(), pulses=None, shine=()):
    for i in range(len(FLOATS)):
        if i in skip:
            continue
        kind, x, y, s, ang = float_pose(i, t, spin, tilt, surge, cam.x)
        sc = 1.0
        if pulses and i in pulses:
            sc = 1 + 0.22 * bump(t, pulses[i], 0.4)
        sx, sy = cam.s(x, y)
        if -120 < sx < W + 120:
            draw_float(cv, kind, sx, sy, s * sc, ang, cam.z, t, i, shine=i in shine)
            if pulses and i in pulses and 0 < t - pulses[i] < 0.9:
                for k in range(3):
                    a = k * 2.1 + t * 2
                    sparkle(cv, sx + math.cos(a) * s * cam.z * 1.1, sy - s * cam.z * 0.4 + math.sin(a) * s * cam.z * 0.6,
                            3, t, k)


def draw_bacs(cv, t, cam, mood_override=None, near_surface=False, sy=None, alpha=1.0, tm=17.0):
    for i, b in enumerate(BACS):
        x = b['x'] + b['vx'] * (t - tm) + 4 * math.sin(t * 0.9 + b['seed'])
        y = b['y'] + 5 * math.sin(t * 1.1 + b['seed'] * 2)
        if near_surface:
            y = 20 + (b['y'] % 90)
        sx, syy = cam.s(x, y)
        if -40 < sx < W + 40 and -40 < syy < H + 40:
            if sy is not None and syy < sy[int(clamp(sx, 0, W - 1))] + 4:
                continue
            mood = mood_override or b['mood']
            bacterium(cv, sx, syy, b['kind'], b['s'] * cam.z, b['ang'] + 0.2 * math.sin(t + i), t, mood, b['col'],
                      b['seed'], look=(math.sin(b['seed']), 0.3), alpha=alpha)


def finish_swamp(cv, bg, sy, t, cam, phase='B', spin=0.0, dens=0.7, bub=30):
    submerge(cv, bg, sy, phase)
    particles(cv, t, cam, sy, spin, dens)
    bubbles(cv, t, cam, sy, bub, spin)


# ============================================================ S01 — the worst landing
def drop_path(u):
    p0, p1, p2 = (300, 200), (250, 120), (180, 326)
    x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0]
    y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]
    return x, y


T_IMPACT = 2.38


def s01a(t):
    u = clamp(t / T_IMPACT) ** 1.25
    px, py = drop_path(u)
    qx, qy = drop_path(clamp(u + 0.01))
    ang = math.atan2(qy - py, qx - px)
    zf = clamp((t - 0.75) / (T_IMPACT - 0.75))
    z = 1 + 5.5 * zf ** 2.2
    f = smooth((t - 0.45) / 1.6)
    camx, camy = lerp(180, px, f), lerp(320, py, f)
    cv = overview(t, camx, camy, z)
    sx, sy = (px - camx) * z + 180, (py - camy) * z + 320
    # speed lines
    for k in range(6):
        off = (k - 2.5) * 3.2 * z
        l0 = 8 * z
        l1 = (22 + 10 * hash1(k + int(t * 10))) * z
        x0 = sx - math.cos(ang) * l0 - math.sin(ang) * off
        y0 = sy - math.sin(ang) * l0 + math.cos(ang) * off
        line(cv, x0, y0, x0 - math.cos(ang) * l1, y0 - math.sin(ang) * l1, WHITE, 1, 0.75)
    # droplet + hero
    r = 12.5 * z
    shape(cv, sx, sy, r * 1.05, r * 0.95, ang, C('#cfe6ec'), None, alpha=0.28)
    hero(cv, sx, sy, 5.6 * z, t, ang=ang, eyes='normal', mouth_kind='scream', eye_scale=1.25, pupil=0.3,
         brows=(-0.7, -0.7, 1.5), tail_amp=1.7, tail_speed=22, look=(0.5, 0.6))
    ring(cv, sx, sy, r, C('#e8f4f8'), 0.85, hi=WHITE)
    return cv


def s01b(t):
    cam = Cam(*keys(t, [(T_IMPACT, 0, -12, 1.55), (2.95, 0, -9, 2.45), (7.13, 0, -7, 2.75)]))
    bg, sy = swamp_bg(t, cam)
    cv = bg.copy()
    draw_floats(cv, t, cam)
    dt = t - T_IMPACT
    sw = float(surf_w(0.0, t))
    if dt < 0.14:
        hy = lerp(-45, 16, dt / 0.14)
        ang = math.pi / 2
    elif dt < 0.62:
        hy = lerp(16, -6, smooth((dt - 0.14) / 0.48))
        ang = lerp(math.pi / 2, -0.15, smooth((dt - 0.14) / 0.48))
    else:
        hy = -6 + 1.2 * math.sin(t * 2.3)
        ang = -0.1 + 0.06 * math.sin(t * 1.7)
    tk = talk_amt(t)
    kw = dict(goo=dt > 0.1, tail_amp=0.8)
    if dt < 0.55:
        kw.update(eyes='x', mouth_kind='wavy')
    elif t < 3.09:
        kw.update(eyes='normal', mouth_kind='o', eye_scale=1.2, pupil=0.32, look=(math.sin(t * 9), -0.2),
                  brows=(-0.5, -0.5, 1.2))
    elif t < 4.35:
        kw.update(look=(0.1, -1.0), lids=0.32, brows=(-0.7, -0.7, 1.4), mouth_kind='frown', talk=tk)
    elif t < 6.7:
        kw.update(look=(0.15, 0.15), lids=0.48, brows=(0.55, 0.55, 0.0), mouth_kind='flat', talk=tk)
    else:
        kw.update(look=(-0.6, 0.2), lids=0.4, brows=(0.4, -0.3, 0.4), mouth_kind='wavy')
    whero(cv, cam, 0, sw + hy, t, ang=ang, **kw)
    finish_swamp(cv, bg, sy, t, cam, bub=24)
    sx, syy = cam.s(0, sw)
    splash(cv, t, T_IMPACT, sx, syy, cam.z * 0.8, n=60, power=1.2)
    # a sad little bubble rises and pops right when he says "vacation spot"
    if 5.2 < t < 6.3:
        k = (t - 5.2) / 0.9
        bx, by = cam.s(16, sw + 30 - k * 34)
        if k < 0.92:
            ring(cv, bx, by, 2.5 * cam.z, C('#c8d4c0'), 0.9, hi=WHITE)
        else:
            for a in range(6):
                pts(cv, [bx + math.cos(a) * 4 * cam.z], [by + math.sin(a) * 4 * cam.z], WHITE)
    return cv


# ============================================================ S02 — toilet jungle reveal
NAME_T = {4: 8.05, 5: 8.85, 6: 9.7, 7: 10.6}


def hero_x_s02(t):
    return lerp(0, 110, ease(t, 7.3, 11.9))


def s02(t):
    cam = Cam(*keys(t, [(7.13, 0, -7, 2.75), (9.4, 150, -26, 1.05), (11.95, 165, -26, 1.0), (12.2, 165, -26, 1.0),
                        (12.5, 124, -10, 2.3), (14.6, 124, -10, 2.3), (15.1, 125, -2, 2.25)]))
    bg, sy = swamp_bg(t, cam)
    cv = bg.copy()
    draw_floats(cv, t, cam, pulses=NAME_T)
    hx = hero_x_s02(t)
    sw = float(surf_w(hx, t))
    tk = talk_amt(t)
    swimming = 7.3 < t < 11.9
    if t < 12.3:
        named = [k for k, v in NAME_T.items() if t > v - 0.1]
        tgt = FLOATS[named[-1]][1] if named else 75
        lk = (clamp((tgt - hx) / 60, -1, 1), -0.1)
        kw = dict(look=lk, brows=(-0.2, 0.35, 0.6), mouth_kind='wavy', lids=0.15, tail_speed=17 if swimming else 9)
    elif t < 13.35:
        kw = dict(look=(0.9, -0.2), brows=(0.85, 0.85, 0.0), mouth_kind='grit', talk=tk, tail_amp=2.2,
                  tail_speed=16)
    else:
        kw = dict(look=(0.0, 0.0), brows=(-0.6, -0.6, 1.6), eye_scale=1.18, pupil=0.36, mouth_kind='scream',
                  talk=tk, tail_amp=2.0, tail_speed=16)
    ang = -0.15 if t > 12.3 else 0.0
    whero(cv, cam, hx, sw - 6 + 1.2 * math.sin(t * 2.3), t, ang=ang, goo=True, **kw)
    finish_swamp(cv, bg, sy, t, cam, bub=26)
    return cv


# ============================================================ S03 — meet the locals
def s03(t):
    cam = Cam(*keys(t, [(15.1, 125, -2, 2.25), (16.95, 128, 0, 2.25), (17.9, 150, 150, 1.0), (19.6, 168, 158, 1.05),
                        (20.6, 196, 140, 1.75), (22.45, 199, 138, 1.8), (23.0, 122, -12, 2.3), (26.0, 122, -12, 2.3)]))
    bg, sy = swamp_bg(t, cam, phase='C' if 17.2 < t < 22.9 else 'B')
    phase = 'C' if 17.2 < t < 22.9 else 'B'
    cv = bg.copy()
    draw_floats(cv, t, cam)
    hx = 110 - 6 * ease(t, 15.3, 15.6) + 6 * ease(t, 17.0, 18.0)
    sw = float(surf_w(hx, t))
    tk = talk_amt(t)
    # the local who pops up
    lx = 140.0
    if t < 17.2:
        if t < 15.15:
            ly = 34
        elif t < 15.55:
            ly = lerp(34, -10, smooth((t - 15.15) / 0.4))
        else:
            ly = -8 - 4 * math.sin((t - 15.55) * 12) * math.exp(-(t - 15.55) * 4)
        ly = lerp(ly, 60, ease(t, 16.9, 17.6))
        lsw = float(surf_w(lx, t))
        mood = 'curious' if t < 16.3 else 'rude'
        sx, syy = cam.s(lx, lsw + ly)
        bacterium(cv, sx, syy, 'rod', 7.5 * cam.z, -1.25 + 0.3 * ease(t, 15.5, 16.0), t, mood, 'teal', 1.1,
                  look=(-1, 0.2))
    if t < 23.0:
        if t < 17.0:
            kw = dict(look=(1, 0), eye_scale=1.22, pupil=0.3, mouth_kind='o', brows=(-0.6, -0.6, 1.6))
        else:
            kw = dict(look=(0.3, 1), lids=0.2, mouth_kind='wavy', brows=(-0.3, 0.2, 0.5))
    else:
        if t < 23.06 or t > 25.77:
            kw = dict(look=(0.25, 0.1), lids=(0.45, 0.45), brows=(-0.35, 0.45, 0.6), mouth_kind='smirk')
        else:
            kw = dict(look=(0.35, 0.1), lids=(0.45, 0.45), brows=(-0.35, 0.45, 0.6), mouth_kind='smirk', talk=tk)
    hsx, hsy = whero(cv, cam, hx, sw - 6 + 1.2 * math.sin(t * 2.3), t, goo=True, **kw)
    # three locals peeking at the surface for the "bad reviews" joke
    if t > 22.9:
        for k, (bx, kind, col) in enumerate(((142, 'rod', 'olive'), (158, 'cocci', 'amber'), (88, 'rod', 'teal'))):
            rise = ease(t, 23.2 + k * 0.2, 23.6 + k * 0.2)
            bsw = float(surf_w(bx, t))
            sx, syy = cam.s(bx, bsw + lerp(20, 1.5, rise))
            bacterium(cv, sx, syy, kind, 6 * cam.z, -1.4 if kind == 'rod' else 0, t, 'blank', col, k * 2.3,
                      look=(-1 if bx > hx else 1, 0))
    finish_swamp(cv, bg, sy, t, cam, phase, dens=1.0 if 17 < t < 23 else 0.7)
    if 15.15 < t < 16.0:
        sx, syy = cam.s(lx, float(surf_w(lx, t)))
        splash(cv, t, 15.35, sx, syy, cam.z * 0.6, n=30, power=0.7)
    # dense microbial life under the surface
    if 16.9 < t < 23.1:
        a = ease(t, 16.9, 17.5) * (1 - ease(t, 22.6, 23.1))
        if a > 0.02:
            draw_bacs(cv, t, cam, sy=sy)
            e = ECOLI
            ex = e['x'] + 4 * math.sin(t * 0.8)
            ey = e['y'] + 3 * math.sin(t * 1.3)
            sx, syy = cam.s(ex, ey)
            hl = t > 20.05
            bacterium(cv, sx, syy, 'rod', e['s'] * cam.z, e['ang'], t, 'curious', 'pink', 3.3, look=(-0.5, 0.3),
                      glow=hl and (t * 4) % 1 < 0.6)
            if hl:
                k = ease(t, 20.05, 20.25)
                lx2, ly2 = sx, syy - e['s'] * cam.z * 0.9 - 26
                line(cv, sx, syy - e['s'] * cam.z * 0.6, lx2, ly2 + 14, C('#f2c0c4'))
                if k > 0.5:
                    ptext(cv, "E. COLI", lx2, ly2, C('#f2c0c4'), 2, center=True)
            # a confused local
            qx, qy = cam.s(120 + 3 * math.sin(t), 95)
            if qy > sy[int(clamp(qx, 0, W - 1))] + 8:
                ptext(cv, "?", qx + 10 * cam.z, qy - 14 * cam.z, C('#e7e2d6'), 2 if cam.z > 1.4 else 1)
    # one-star review gag
    if t > 23.35:
        for i in range(5):
            ti = 23.4 + 0.12 * i
            if t < ti:
                continue
            sc = 1 + 0.5 * bump(t, ti, 0.2)
            x = hsx + (i - 2) * 22
            y = hsy - 70
            filled = i == 0 and t > 24.6
            star(cv, x, y, 9 * sc * (1 + 0.4 * bump(t, 24.6, 0.25) * (i == 0)),
                 C('#f0c020') if filled else C('#3a4636'), C('#e7e2d6') if not filled else C('#5a3a08'))
    return cv


# ============================================================ S04 — toilet parkour
LEAF_I, CORN_I = 5, 6


def leaf_state(t):
    kind, x, y, s, ang = float_pose(LEAF_I, t, 0, 0, 0, 0)
    a = 0.0
    if t > 27.15:
        a += 0.22 * math.exp(-(t - 27.15) * 3) * math.sin((t - 27.15) * 10)
    if t > 28.0:
        a -= 0.3 * math.exp(-(t - 28.0) * 2.5) * math.sin((t - 28.0) * 8)
    if t > 29.25:
        a += 0.15 * math.exp(-(t - 29.25) * 3) * math.sin((t - 29.25) * 10)
    return x, y, s, ang + a


def leaf_top(x, t):
    lx, ly, s, la = leaf_state(t)
    return ly - s * 0.12 - s * 0.28 * 0.9 + math.tan(la) * (x - lx)


def corn_state(t):
    r = 16
    if t < 27.3:
        x = 300.0
    elif t < 29.3:
        x = lerp(300, 92, (t - 27.3) / 2.0)
    else:
        x = 92 - 6 * ease(t, 29.3, 30.3)
    lx, ly, s, la = leaf_state(t)
    on_leaf = lx - s * 0.92 < x < lx + s * 0.92
    sw = float(surf_w(x, t))
    if on_leaf:
        y = min(leaf_top(x, t) - r * 0.95, sw - r * 0.3)
    else:
        y = sw - r * 0.3
        if 29.0 < t < 29.6 and x < lx - s * 0.92:
            y = sw - r * 0.3 + 10 * bump(t, 29.15, 0.4)
    ang = -(x - 300) / r * 0.6
    return x, y, r, ang


def hero_s04(t):
    """returns x, y, ang, state"""
    if t < 26.7:
        x = lerp(112, 128, ease(t, 26.0, 26.7))
        return x, float(surf_w(x, t)) - 6, 0.0, 'swim'
    if t < 27.15:
        k = (t - 26.7) / 0.45
        x = lerp(128, 150, k)
        y0 = float(surf_w(128, t)) - 6
        y1 = leaf_top(150, t) - 7
        y = lerp(y0, y1, k) - 34 * math.sin(math.pi * k)
        return x, y, -0.5 + k, 'air'
    if t < 28.4:
        return 150, leaf_top(150, t) - 7, leaf_state(t)[3], 'leaf'
    if t < 29.25:
        k = (t - 28.4) / 0.85
        y1 = leaf_top(152, t) - 7
        return lerp(150, 152, k), y1 - 52 * math.sin(math.pi * k), -0.3 + 0.6 * k, 'air2'
    return 152, leaf_top(152, t) - 7, leaf_state(t)[3], 'leaf'


def s04(t, cam=None):
    hx, hy, hang, st = hero_s04(t)
    if cam is None:
        cam = Cam(lerp(122, 168, ease(t, 25.95, 27.3)), lerp(-12, -36, ease(t, 25.95, 26.6)),
                  lerp(2.3, 1.85, ease(t, 25.95, 26.6)))
    bg, sy = swamp_bg(t, cam)
    cv = bg.copy()
    draw_floats(cv, t, cam, skip=(LEAF_I, CORN_I))
    lx, ly, ls, la = leaf_state(t)
    sx, syy = cam.s(lx, ly)
    basil(cv, sx, syy - ls * 0.12 * cam.z, ls * cam.z, ls * 0.28 * cam.z, la, shine=t > 36.3)
    cx_, cy_, cr, ca = corn_state(t)
    tk = talk_amt(t)
    if st == 'swim':
        kw = dict(brows=(0.7, 0.7, 0), mouth_kind='grit', look=(1, 0), tail_speed=20, tail_amp=1.3)
    elif st == 'air':
        kw = dict(eye_scale=1.2, pupil=0.34, mouth_kind='o', brows=(-0.5, -0.5, 1.2), look=(1, 0.4), tail_amp=1.8,
                  tail_speed=20)
    elif st == 'leaf' and t < 27.85:
        kw = dict(lids=0.35, brows=(-0.3, 0.4, 0.6), mouth_kind='smirk', look=(0.2, 0), tail_amp=0.6)
    elif st == 'leaf' and t < 28.4:
        kw = dict(eye_scale=1.25, pupil=0.3, mouth_kind='scream', brows=(-0.7, -0.7, 1.6), look=(1, 0),
                  tail_amp=1.5, tail_speed=18)
    elif st == 'air2':
        kw = dict(eye_scale=1.25, pupil=0.3, mouth_kind='scream', brows=(-0.7, -0.7, 1.6), look=(0.6, 0.8),
                  tail_amp=2.0, tail_speed=24)
    else:
        kw = dict(lids=0.3, mouth_kind='wavy', brows=(-0.4, -0.4, 0.8), look=(-0.8, 0.2), tail_amp=0.7)
    whero(cv, cam, hx, hy, t, ang=hang, goo=True, **kw)
    if t < 30.4 or t > 36.3:
        ccx, ccy = cam.s(cx_, cy_)
        corn(cv, ccx, ccy, cr * cam.z, ca)
    finish_swamp(cv, bg, sy, t, cam)
    for t0, x in ((26.68, 128), (27.15, 150), (29.25, 152), (29.25, 92)):
        px, py = cam.s(x, float(surf_w(x, t)))
        splash(cv, t, t0, px, py, cam.z * 0.6, n=26, power=0.6)
    return cv


# ============================================================ S05 — science in the swamp
def s05(t):
    if t < 36.3:
        cam = Cam(166, -26, 1.3)
    else:
        cam = Cam(*keys(t, [(36.3, 166, -26, 1.3), (36.6, 172, -16, 2.35), (39.4, 172, -16, 2.4)]))
    bg, sy = swamp_bg(t, cam)
    cv = bg.copy()
    draw_floats(cv, t, cam, skip=(LEAF_I, CORN_I))
    lx, ly, ls, la = leaf_state(t)
    sx, syy = cam.s(lx, ly)
    basil(cv, sx, syy - ls * 0.12 * cam.z, ls * cam.z, ls * 0.28 * cam.z, la, shine=t > 36.3)
    # pristine survivor kernel sits on the leaf for the punchline
    kx = 186.0
    ky = leaf_top(kx, t) - 15
    ksx, ksy = cam.s(kx, ky)
    corn(cv, ksx, ksy, 16 * cam.z, 0.15)
    tk = talk_amt(t)
    if t < 36.38:
        kw = dict(lids=0.35, look=(0.4, -0.6), mouth_kind='wavy', brows=(-0.3, -0.3, 0.6))
    elif t < 37.6:
        kw = dict(lids=(0.55, 0.6), look=(0.2, 0.2), brows=(-0.75, -0.75, 0.9), mouth_kind='frown', talk=tk,
                  tail_amp=0.3, tail_speed=5)
    else:
        kw = dict(lids=(0.4, 0.4), look=(1, 0.1), brows=(0.85, 0.85, 0.0), mouth_kind='frown', talk=tk,
                  tail_amp=0.3, tail_speed=5)
    hx = 150.0
    whero(cv, cam, hx, leaf_top(hx, t) - 7, t, ang=la, goo=True, squash=1.06 if t > 36.3 else 1.0, **kw)
    finish_swamp(cv, bg, sy, t, cam)
    if t > 36.3:
        # drips falling off the miserable hero
        hsx, hsy = cam.s(hx, leaf_top(hx, t) - 7)
        for k in range(3):
            ph = (t * 1.1 + k * 0.33) % 1.0
            pts(cv, [hsx + (k - 1) * 9 * cam.z], [hsy + 6 * cam.z + ph * 14 * cam.z], C('#8a9a72'), 2, 1 - ph)
        # the vegetables shine like champions
        for k in range(5):
            a = k * 1.4
            sparkle(cv, ksx + math.cos(a) * 20 * cam.z, ksy + math.sin(a) * 15 * cam.z, 4, t, k)
        lsx, lsy = cam.s(lx + 35, ly - 6)
        sparkle(cv, lsx, lsy, 4, t, 2.2)
        lsx, lsy = cam.s(lx - 40, ly - 4)
        sparkle(cv, lsx, lsy, 3, t, 4.1)
    science_panel(cv, t, 30.34, 36.3)
    return cv


# ============================================================ S06 — the apocalypse warning
def s06(t):
    spin = ease(t, 39.5, 41.6)
    surge = ease(t, 41.75, 42.3)
    tilt = 0.08 * spin * math.sin(t * 2.2)
    lk, lx, ly, ls, la = float_pose(LEAF_I, t, spin, tilt, surge, 166)
    la += leaf_state(t)[3] * 0
    fall = ease(t, 40.85, 41.35)
    hx = lerp(lx - 10, lx - 30, fall)
    hy_leaf = ly - ls * 0.4 - 7
    hy = lerp(hy_leaf, float(surf_w(hx, t, tilt, surge, 166)) - 9, fall) - 14 * bump(t, 40.85, 0.5)
    if t < 41.65:
        cam = Cam(lerp(166, 150, ease(t, 39.4, 41.6)), -24, lerp(1.6, 1.25, ease(t, 39.4, 40.0)))
    else:
        k = ease(t, 41.65, 41.95)
        cam = Cam(lerp(150, hx, k), lerp(-24, hy + 8, k), lerp(1.25, 2.5, k))
    sh = 3 * spin * math.sin(t * 7)
    cam.x += sh
    phase = 'D' if t > 41.7 else 'B'
    bg, sy = swamp_bg(t, cam, spin=spin, surge=surge, tilt=tilt, phase=phase)
    cv = bg.copy()
    draw_floats(cv, t, cam, spin, tilt, surge, skip=(LEAF_I, CORN_I))
    sx, syy = cam.s(lx, ly)
    basil(cv, sx, syy - ls * 0.12 * cam.z, ls * cam.z, ls * 0.28 * cam.z, la)
    kx = lx + 48 - spin * 20
    kx_s, ky_s = cam.s(kx, float(surf_w(kx, t, tilt, surge, 166)) - 6)
    corn(cv, kx_s, ky_s, 16 * cam.z, t * 3 * spin)
    if t < 40.4:
        kw = dict(look=(math.sin(t * 3), -0.2), brows=(-0.3, 0.5, 0.8), mouth_kind='wavy', lids=0.1)
    else:
        kw = dict(eye_scale=1.28, pupil=0.26, mouth_kind='scream', brows=(-0.8, -0.8, 1.8),
                  look=(math.sin(t * 13) * 0.6, 0.2), tail_amp=2.2, tail_speed=26)
    whero(cv, cam, hx, hy, t, ang=la * (1 - fall) + math.sin(t * 6) * 0.2 * spin, goo=True, **kw)
    finish_swamp(cv, bg, sy, t, cam, phase, spin=spin, bub=46)
    # panicking locals
    if spin > 0.1:
        for i in range(10):
            b = BACS[i * 3]
            bx = b['x'] - spin * spin * (t - 39.4) * 70
            by = 30 + (i * 23) % 120
            psx, psy = cam.s(bx, by)
            if psy > sy[int(clamp(psx, 0, W - 1))] + 4 and -30 < psx < W + 30:
                bacterium(cv, psx, psy, b['kind'], b['s'] * cam.z, t * 2 * spin + i, t, 'panic', b['col'], b['seed'])
    return cv


# ============================================================ S07 — the flush vortex
ORBITERS = []
_ok = ['basil', 'corn', 'chili', 'debris', 'bac', 'paper', 'chili', 'corn', 'bac', 'basil', 'debris', 'bac']
for i in range(30):
    ORBITERS.append(dict(kind=_ok[i % len(_ok)], r0=70 + 105 * hash1(i + 0.7), th0=6.283 * hash1(i + 2.9),
                         k=0.1 + 0.16 * hash1(i + 5.1), s=6 + 7 * hash1(i + 8.3), seed=i * 1.9))
T7 = 43.16


def orb_pos(o, t, t0=T7):
    dt = max(0.0, t - t0)
    r = o['r0'] * math.exp(-dt * o['k'])
    th = o['th0'] + dt * (1.1 + 70 / (r + 30))
    return r, th


def draw_orbiters(cv, t, cx, cy, z, rot, hole, t0=T7, scale=1.0):
    for i, o in enumerate(ORBITERS):
        r, th = orb_pos(o, t, t0)
        if r < hole * 0.9:
            continue
        a = th + rot
        for g in (3, 2, 1):
            r2, th2 = orb_pos(o, t - g * 0.035, t0)
            a2 = th2 + rot
            pts(cv, [cx + r2 * math.cos(a2) * z], [cy + r2 * math.sin(a2) * 0.8 * z], FOAM, 1, 0.5 / g)
        x, y = cx + r * math.cos(a) * z, cy + r * math.sin(a) * 0.8 * z
        sz = o['s'] * z * (0.45 + 0.55 * clamp(r / 150)) * scale
        ang = a + math.pi / 2
        k = o['kind']
        if k == 'basil':
            basil(cv, x, y, sz * 1.6, sz * 0.5, ang)
        elif k == 'corn':
            corn(cv, x, y, sz * 0.9, ang)
        elif k == 'chili':
            chili(cv, x, y, sz * 1.2, ang)
        elif k == 'debris':
            debris(cv, x, y, sz, o['seed'], ang)
        elif k == 'paper':
            paper(cv, x, y, sz, ang)
        else:
            bacterium(cv, x, y, 'rod' if i % 2 else 'cocci', sz * 0.8, ang, t, 'panic',
                      ['olive', 'teal', 'amber', 'violet', 'pink'][i % 5], o['seed'])


def hero_orbit(t):
    k = ease(t, T7, 47.3)
    r = lerp(135, 70, k)
    th = 0.9 + (t - T7) * 1.25
    return r, th


def s07(t):
    z = lerp(1.0, 1.25, ease(t, T7, 47.3))
    rot = (t - T7) * 0.35
    cx, cy = 180, 330
    hr, hth = hero_orbit(t)
    a = hth + rot
    hxs, hys = cx + hr * math.cos(a) * z, cy + hr * math.sin(a) * 0.8 * z
    cx = lerp(cx, cx + (cx - hxs) * 0.35, ease(t, 44.5, 47.3))
    cy = lerp(cy, cy + (cy - hys) * 0.35, ease(t, 44.5, 47.3))
    st = lerp(0.85, 1.25, ease(t, T7, 47.3))
    cv = vortex_bg(t, cx, cy, z, rot, st, hole=16)
    draw_orbiters(cv, t, cx, cy, z, rot, 16)
    hxs, hys = cx + hr * math.cos(a) * z, cy + hr * math.sin(a) * 0.8 * z
    for g in (4, 3, 2, 1):
        r2, th2 = hero_orbit(t - g * 0.03)
        a2 = th2 + rot
        disc(cv, cx + r2 * math.cos(a2) * z, cy + r2 * math.sin(a2) * 0.8 * z, 3, WHITE, 0.15)
    hero(cv, hxs, hys, 10 * z, t, ang=a + math.pi / 2 + math.pi, eye_scale=1.3, pupil=0.25, mouth_kind='scream',
         brows=(-0.8, -0.8, 1.8), look=(math.sin(t * 11) * 0.7, 0), tail_amp=2.3, tail_speed=26)
    return cv


# ============================================================ S08 — final doom joke
def s08_close(t):
    zb = 3.0
    rot = (t - 47.3) * 0.9
    # punch-in beats on "Worst." / "Adventure."
    punch = 1 + 0.12 * ease(t, 52.2, 52.3) + 0.12 * ease(t, 52.85, 52.95)
    cv = vortex_bg(t, 96, 760, zb, rot, 1.35, hole=16, bowl=False)
    # background orbiters drifting in the current
    draw_orbiters(cv, t, 96, 760, zb * 0.9, rot, 16, t0=T7 - 2, scale=0.7)
    hx = 186 + 7 * math.sin(t * 2.1)
    hy = 290 + 5 * math.cos(t * 2.6)
    s = 44 * punch
    tk = talk_amt(t)
    ang = -0.35 + 0.22 * math.sin(t * 1.4)
    if t < 50.1:
        kw = dict(eye_scale=1.12, pupil=0.4, brows=(-0.6, -0.6, 1.3), look=(0, 0), mouth_kind='o', talk=tk)
    elif t < 52.0:
        kw = dict(eye_scale=1.2, pupil=0.5, brows=(-0.95, -0.95, 0.9), lids=0.18, look=(0, 0.35),
                  mouth_kind='frown', talk=tk)
    else:
        kw = dict(lids=(0.58, 0.6), brows=(0.15, 0.15, 0.0), look=(0, 0), mouth_kind='flat', talk=tk,
                  tail_amp=0.6, tail_speed=6)
    hero(cv, hx, hy, s, t, ang=ang, goo=True, tail_amp=kw.pop('tail_amp', 1.6), tail_speed=kw.pop('tail_speed', 14),
         **kw)
    if 50.2 < t < 52.0:
        # tears flung into the vortex
        for k in range(2):
            ph = (t * 1.6 + k * 0.5) % 1.0
            for sgn in (-1, 1):
                pts(cv, [hx + sgn * (s * 0.5 + ph * 20)], [hy - s * 0.05 + ph * 6], C('#9fd0e8'), 3, 1 - ph)
    # flashbacks: ants, monsters, beer
    icons = [(48.3, ant_icon, 72, 150), (48.95, monster_icon, 180, 118), (49.55, beer_icon, 290, 150)]
    for ti, fn, ix, iy in icons:
        if t < ti:
            continue
        sc = 1 + 0.45 * bump(t, ti, 0.18)
        k = ease(t, 50.0, 50.9)
        a = k * 5
        px = lerp(ix, 96, k) + math.sin(a) * 40 * k
        py = lerp(iy, 760, k ** 1.6)
        size = 13 * sc * (1 - 0.7 * k)
        if k < 0.98:
            if fn is monster_icon:
                fn(cv, px, py, size, t)
            else:
                fn(cv, px, py, size)
    # foreground streaks
    for i in range(7):
        ph = (t * 0.9 + i * 0.37) % 1.0
        y0 = 40 + i * 70
        x0 = W + 40 - ph * (W + 160)
        line(cv, x0, y0 + ph * 60, x0 + 46, y0 + ph * 60 - 10, FOAM, 2, 0.55)
    return cv


def s08_drain(t):
    t0 = 53.75
    rot = (t - 47.3) * 0.9
    k = ease(t, t0, 54.42)
    z = 1.35
    cx, cy = 180, 320
    gulp = bump(t, 54.4, 0.35)
    calm = ease(t, 54.5, 55.4)
    hole = 16 + 10 * gulp
    cv = vortex_bg(t, cx, cy, z, rot, 1.35 - 0.9 * calm, hole=hole)
    draw_orbiters(cv, t, cx, cy, z, rot, hole, t0=T7 + 1.5)
    if t < 54.42:
        hr = lerp(70, 8, k)
        th = 2.5 + (t - t0) * lerp(2.5, 12, k)
        a = th + rot
        hx, hy = cx + hr * math.cos(a) * z, cy + hr * math.sin(a) * 0.8 * z
        s = lerp(15, 4, k)
        hero(cv, hx, hy, s, t, ang=a + math.pi / 2 + math.pi, lids=(0.58, 0.6), brows=(0.15, 0.15, 0),
             mouth_kind='flat', talk=talk_amt(t), tail_amp=1.0)
    if 54.4 < t < 55.2:
        q = (t - 54.4) / 0.8
        rr = (18 + q * 50) * z
        ring(cv, cx, cy, rr, FOAM, 1 - q)
        for i in range(16):
            a = i * 0.39
            disc(cv, cx + math.cos(a) * rr, cy + math.sin(a) * rr * 0.8, 2, FOAM, 1 - q)
    if 54.75 < t < 55.15:
        q = (t - 54.75) / 0.4
        if q < 0.85:
            ring(cv, cx + 3, cy - 4 - q * 18, 4 + q * 3, C('#c8d4c0'), 1, hi=WHITE)
        else:
            for a in range(8):
                pts(cv, [cx + 3 + math.cos(a * 0.8) * 9], [cy - 22 + math.sin(a * 0.8) * 7], WHITE)
    # iris out on the drain
    if t > 55.0:
        q = ease(t, 55.0, 55.45)
        R = lerp(420, 0, q)
        d = np.hypot(XX + 0.5 - cx, (YY + 0.5 - cy))
        m = d > R
        cv[m] = C('#050708')
        edge = (d > R - 3) & (d <= R)
        cv[edge] = C('#1a2130')
    return cv


# ============================================================ dispatcher
SHAKES = [(T_IMPACT, 0.2, 4), (27.85, 0.13, 2.5), (29.25, 0.1, 2), (41.95, 0.3, 4), (T7, 0.27, 3), (54.4, 0.15, 3)]
FLASHES = [(T_IMPACT, 0.07, 0.85), (41.95, 0.1, 0.5), (T7 - 0.02, 0.07, 0.4)]


def dither_mix(a, b, p):
    return np.where((BY < p)[..., None], b, a)


def raw_frame(t):
    if t < T_IMPACT:
        return s01a(t)
    if t < 7.13:
        return s01b(t)
    if t < 15.1:
        return s02(t)
    if t < 25.95:
        return s03(t)
    if t < 30.34:
        return s04(t)
    if t < 39.4:
        return s05(t)
    if t < 43.0:
        return s06(t)
    if t < 47.3:
        if t < 43.3:
            return dither_mix(s06(t), s07(t), ease(t, 43.0, 43.3))
        return s07(t)
    if t < 47.55:
        return dither_mix(s07(t), s08_close(t), ease(t, 47.3, 47.55))
    if t < 53.75:
        return s08_close(t)
    if t < 54.0:
        return dither_mix(s08_close(t), s08_drain(t), ease(t, 53.75, 54.0))
    return s08_drain(t)


def frame(t):
    cv = raw_frame(t).astype(np.float32)
    # camera shake
    dx = dy = 0
    for t0, d, amp in SHAKES:
        if t0 <= t < t0 + d:
            k = 1 - (t - t0) / d
            dx = int(round(math.sin(t * 97) * amp * k))
            dy = int(round(math.cos(t * 83) * amp * k))
    if dx or dy:
        cv = np.roll(cv, (dy, dx), (0, 1))
    for t0, d, a in FLASHES:
        if t0 <= t < t0 + d:
            cv = cv * (1 - a) + 255 * a
    cv = cv * VIG
    return np.clip(cv, 0, 255).astype(np.uint8)
