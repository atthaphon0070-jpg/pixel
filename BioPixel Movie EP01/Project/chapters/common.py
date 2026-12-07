"""Shared shot helpers."""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm, draw_sperm_simple


def crowd(cv, t, n, seed, x0=0, x1=W, y0=0, y1=H, vx=60.0, vy=0.0, s=(0.6, 1.2), ang=0.0, pan=0.0,
          jitter=0.25, mode='normal', col=(230, 236, 245), out=(70, 85, 110), wrap=True, dim=None, limp_frac=0.0,
          spread=0.0):
    """A school of simple swimmers moving with velocity (vx,vy)."""
    r = np.random.default_rng(seed)
    w = x1 - x0 + 120; h = y1 - y0 + 60
    for i in range(n):
        px = r.random(); py = r.random(); sc = s[0] + (s[1] - s[0]) * r.random() ** 1.5
        sp = 0.7 + 0.6 * r.random(); ph = r.random() * 6.28
        lim = r.random() < limp_frac
        v = 0.15 if lim else 1.0
        x = (px * w + vx * sp * v * t - pan * sc) % w + x0 - 60 if wrap else px * w + vx * sp * t + x0 - 60
        y = (py * h + vy * sp * v * t + 4 * math.sin(t * 2 + ph)) % h + y0 - 30 if wrap else py * h + y0 - 30 + vy * t
        a = ang + jitter * math.sin(t * 1.7 + ph) + (spread * (r.random() - .5))
        c = col if not lim else lerpc(col, (110, 110, 120), .6)
        if dim is not None:
            c = lerpc(c, dim[0], dim[1])
        draw_sperm_simple(cv, x, y, sc, a, t + ph, col=c, out=out, seed=i, mode='limp' if lim else mode)


def stars_impact(cv, x, y, t, col=(255, 240, 150), n=5, r=10):
    for k in range(n):
        a = k / n * 6.283 + t * 6
        px, py = x + r * math.cos(a), y + r * .5 * math.sin(a)
        cv.px(px, py, col); cv.px(px + 1, py, col); cv.px(px, py + 1, col); cv.px(px - 1, py, col); cv.px(px, py - 1, col)


def burst(cv, x, y, t, dur=0.25, col=(255, 255, 255), n=8, r=18):
    if t < 0 or t > dur:
        return
    k = t / dur
    for i in range(n):
        a = i / n * 6.283
        cv.line(x + r * k * .4 * math.cos(a), y + r * k * .4 * math.sin(a), x + r * (.4 + k) * math.cos(a), y + r * (.4 + k) * math.sin(a), col)


def speedlines(cv, t, col=(255, 255, 255), n=30, seed=1, dir=-1, alpha=None, y0=0, y1=H, speed=900):
    r = np.random.default_rng(seed)
    for k in range(n):
        y = y0 + r.random() * (y1 - y0)
        L = 20 + r.random() * 60
        x = (r.random() * 2000 + dir * t * speed * (0.5 + r.random())) % (W + 200) - 100
        cv.line(x, y, x + L, y, col)


def cell_round(cv, x, y, r, cols, t=0.0, nucleus=True, out=None):
    cv.shaded_ellipse(x, y, r, r * .92, cols, outline=out or lerpc(cols[0], (0, 0, 0), .4))
    if nucleus and r > 5:
        cv.shaded_ellipse(x - r * .15, y - r * .05, r * .42, r * .38, [lerpc(cols[0], (0, 0, 0), .2), cols[0], cols[1]])


def chromosome(cv, x, y, s, col, ang=0.0):
    """X-shaped chromosome glyph."""
    ca, sa = math.cos(ang), math.sin(ang)
    for d in (-1, 1):
        cv.capsule(x - 3 * s * ca - d * 1.2 * s * sa, y - 3 * s * sa + d * 1.2 * s * ca,
                   x + 3 * s * ca + d * 1.2 * s * sa, y + 3 * s * sa - d * 1.2 * s * ca, max(.8, 1.0 * s), col)


def chromosome_grid(cv, cx, cy, n_lit, col, cols=6, s=1.4, gap=11, dim=(80, 90, 110), total=23, t=0.0):
    rows = math.ceil(total / cols)
    for i in range(total):
        r, c = divmod(i, cols)
        x = cx + (c - (cols - 1) / 2) * gap; y = cy + (r - (rows - 1) / 2) * gap * 1.1
        lit = i < n_lit
        chromosome(cv, x, y, s, col if lit else dim, ang=0.4 + 0.2 * math.sin(i))
        if lit and i == int(n_lit) - 1:
            cv.glow(x, y, 8, col, .6)


def hud_frame(cv, col=(99, 207, 235)):
    for (x, y, dx, dy) in ((6, 30, 1, 1), (W - 7, 30, -1, 1), (6, H - 7, 1, -1), (W - 7, H - 7, -1, -1)):
        cv.line(x, y, x + 14 * dx, y, col); cv.line(x, y, x, y + 14 * dy, col)


def thought(cv, x, y, r, show, content=None):
    if show <= 0:
        return
    rr = r * smooth(show)
    cv.disc(x, y, rr + 1, (20, 20, 30)); cv.disc(x, y, rr, (250, 248, 240))
    cv.disc(x - r * .7, y + r * 1.1, r * .22 * smooth(show), (250, 248, 240))
    cv.disc(x - r * 1.0, y + r * 1.5, r * .13 * smooth(show), (250, 248, 240))
    if content and show > .8:
        content(cv, x, y, r)
