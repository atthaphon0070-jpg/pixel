"""Embryo / fetus visualisation (non-graphic, stage-appropriate, simplified)."""
import math
import numpy as np
from .core import C, hexc, lerpc, clamp, smooth

EMB = C('#a8585a', '#d48478', '#f0aa98', '#ffd2c0')
OUT = hexc('#6a2a3a')


def draw_embryo(cv, cx, cy, s, week, t, beat=0.0):
    """week 4-8 embryo: curled C shape, head, heart bulge, limb buds (week>=6)."""
    if week <= 4.5:
        cv.shaded_ellipse(cx, cy, 6 * s, 4 * s, EMB, outline=OUT)
        cv.shaded_ellipse(cx + 9 * s, cy + 2 * s, 5 * s, 5 * s, C('#c8a060', '#e8c880', '#fff0b0'), outline=OUT)  # yolk sac
        return
    m = clamp((week - 5) / 3.0)  # 0 at week5 .. 1 at week8
    # curled body: chain of ellipses along an arc
    n = 9
    for i in range(n):
        a = -0.6 + i / (n - 1) * 3.6
        r = (13 - 9 * i / n) * s * (0.9 + .3 * m)
        R = 16 * s
        x = cx + R * math.cos(a); y = cy + R * math.sin(a)
        cv.shaded_ellipse(x, y, r * .8, r * .8, EMB, outline=OUT if i in (0, n - 1) else None)
    # head
    hr = (12 + 6 * m) * s
    hx, hy = cx + 16 * s * math.cos(-0.6) + 4 * s, cy + 16 * s * math.sin(-0.6) - 4 * s
    cv.shaded_ellipse(hx, hy, hr, hr * .92, EMB, outline=OUT)
    # neural tube line (brain & spinal cord foundation)
    pts = [(cx + (17 + 3) * s * math.cos(a), cy + (17 + 3) * s * math.sin(a)) for a in np.linspace(-0.7, 2.6, 12)]
    cv.polyline(pts, hexc('#fff0e0'))
    # eye spot
    if m > .4:
        cv.disc(hx + hr * .35, hy + hr * .05, max(1, 1.8 * s), hexc('#3a1a2a'))
    # heart bulge
    k = 1 + 0.18 * beat
    cv.shaded_ellipse(cx + 2 * s, cy + 2 * s, 6 * s * k, 5.5 * s * k, C('#8a1a2a', '#c8384a', '#f07080'), outline=OUT)
    # limb buds
    if week >= 6:
        L = (3 + 7 * m) * s
        cv.capsule(cx + 6 * s, cy + 12 * s, cx + 6 * s + L * .6, cy + 12 * s + L * .7, 2.4 * s, EMB[2])
        cv.capsule(cx - 10 * s, cy + 14 * s, cx - 10 * s + L * .3, cy + 14 * s + L * .9, 2.6 * s, EMB[2])
        if m > .6:
            cv.disc(cx + 6 * s + L * .6, cy + 12 * s + L * .7, 2.8 * s, EMB[3])


def draw_fetus(cv, cx, cy, s, week, t, kick=0.0, head_down=False, suck=False):
    """week >= 10 fetus in curled position (simplified)."""
    m = clamp((week - 10) / 28.0)
    flip = -1 if head_down else 1
    # body
    bx, by = cx, cy
    br = (14 + 6 * m) * s
    cv.shaded_ellipse(bx, by, br * 1.05, br * .9, EMB, ang=0.5 * flip, outline=OUT)
    # head
    hr = (15 - 1.5 * m) * s
    hx, hy = bx + 10 * s, by - flip * (br + hr * .55)
    cv.shaded_ellipse(hx, hy, hr, hr * .95, EMB, outline=OUT)
    # face hints
    cv.line(hx + hr * .2, hy - flip * hr * .05, hx + hr * .5, hy - flip * hr * .05, hexc('#6a2a3a'))
    cv.px(hx + hr * .85, hy + flip * hr * .1, hexc('#a8585a'))
    cv.ellipse(hx - hr * .4, hy, hr * .2, hr * .3, EMB[1])  # ear
    # legs (curled) with optional kick
    kk = math.sin(kick * math.pi) if kick > 0 else 0
    lx0, ly0 = bx - br * .5, by + flip * br * .4
    knee = (lx0 + 10 * s + 6 * s * kk, ly0 + flip * 8 * s - 10 * s * kk * flip)
    foot = (knee[0] + 12 * s + 10 * s * kk, knee[1] - flip * 4 * s)
    cv.capsule(lx0, ly0, *knee, 5 * s, OUT); cv.capsule(*knee, *foot, 4 * s, OUT)
    cv.capsule(lx0, ly0, *knee, 4.2 * s, EMB[2]); cv.capsule(*knee, *foot, 3.3 * s, EMB[2])
    cv.ellipse(foot[0] + 2 * s, foot[1], 4 * s, 2.5 * s, EMB[3])
    # arm towards face
    ax0, ay0 = bx + br * .5, by - flip * br * .4
    hand = (hx + hr * .5, hy + flip * hr * .9)
    cv.capsule(ax0, ay0, *hand, 3.5 * s, OUT); cv.capsule(ax0, ay0, *hand, 2.8 * s, EMB[2])
    cv.disc(*hand, 3.2 * s, EMB[3])
    return (bx, by + flip * br * .2)  # navel


def womb(cv, cx, cy, R, t, placenta_ang=-2.3):
    """Amniotic sac cutaway with placenta on the uterine wall; returns placenta centre."""
    cv.disc(cx, cy, R + 10, hexc('#7a3a4a'))
    cv.disc(cx, cy, R + 4, hexc('#a85a68'))
    cv.disc(cx, cy, R, hexc('#f4c7b0'))
    cv.disc(cx, cy, R - 3, hexc('#f8dccc'), alpha=.5)
    px, py = cx + (R - 6) * math.cos(placenta_ang), cy + (R - 6) * math.sin(placenta_ang)
    for i in range(7):
        a = placenta_ang + (i - 3) * .12
        cv.shaded_ellipse(cx + (R - 4) * math.cos(a), cy + (R - 4) * math.sin(a), R * .14, R * .1, C('#5a1a2a', '#8a2a3a', '#b8485a', '#d87080'),
                          ang=a, outline=hexc('#3a0e1a'))
    return px, py


def cord(cv, a, b, t, s=1.0):
    pts = []
    for i in range(16):
        u = i / 15
        x = a[0] + (b[0] - a[0]) * u + 6 * s * math.sin(u * 9 + t * 1.5)
        y = a[1] + (b[1] - a[1]) * u + 6 * s * math.cos(u * 7 + t)
        pts.append((x, y))
    cv.polyline(pts, hexc('#8a4a6a'), int(4 * s) + 2)
    cv.polyline(pts, hexc('#d8a8c8'), max(1, int(4 * s) - 1))
    return pts
