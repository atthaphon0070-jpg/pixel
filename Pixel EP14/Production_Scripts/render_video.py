"""BioPixel EP14 - Stuck Between Teeth : procedural 8-bit pixel-art renderer.

Renders a 180x320 pixel canvas per frame, upscales with nearest-neighbour to
1080x1920 (6x6 screen pixels per art pixel), overlays branding + subtitles
and pipes raw frames into ffmpeg.

usage:  python3 render_video.py out.mp4 [--stills DIR] [--assets ROOTDIR]
"""
import math
import random
import subprocess
import sys
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ep14_common import (FPS, END, LOW_W, LOW_H, OUT_W, OUT_H, T, CUES, P,
                         pixel_text, text_width, ease, lerp, seg)

WW, WH = 200, 430          # world size of the tooth-gap level
X0 = 100                   # gap centre
TOOTH_TOP = 40

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0


def bay(x, y):
    return BAYER[y % 4][x % 4]


# ---------------------------------------------------------------- geometry
def half_w(y):
    return 18.5 + 3.0 * math.sin(y * 0.025) + max(0.0, y - 300) * 0.22


def wall_l(y):
    return X0 - half_w(y) - 2.0 * math.sin(y * 0.05)


def wall_r(y):
    return X0 + half_w(y) + 2.0 * math.sin(y * 0.04 + 2.0)


def gum_y(x):
    return min(352.0 + 2 * math.sin(x * 0.2), 318.0 + 1.25 * abs(x - X0))


# ---------------------------------------------------------------- background
def build_background():
    rnd = random.Random(14)
    a = np.zeros((WH, WW, 3), np.uint8)
    for y in range(WH):
        xl, xr = wall_l(y), wall_r(y)
        for x in range(WW):
            b = bay(x, y)
            g = gum_y(x)
            if y >= g:                                  # gum
                d = y - g
                if d < 1.5:
                    c = P['gum_lt']
                elif d < 4 and b < 0.5:
                    c = P['gum_lt']
                else:
                    c = P['gum'] if (math.sin(x * 0.5 + y * 0.15) > -0.6 or b < 0.3) else P['gum_dk']
                    if d > 40 and b < 0.5:
                        c = P['gum_dk']
                a[y, x] = c
                continue
            # tooth crowns: rounded tops near the gap
            if x < xl:
                dx = xl - x
                top = TOOTH_TOP + (max(0.0, 14 - dx) ** 2) / 9.0 + 3 * math.sin(x * 0.15)
                inside = y >= top
                dist = dx
                dtop = y - top
            elif x > xr:
                dx = x - xr
                top = TOOTH_TOP + 2 + (max(0.0, 14 - dx) ** 2) / 9.0 + 3 * math.sin(x * 0.13 + 1)
                inside = y >= top
                dist = dx
                dtop = y - top
            else:
                inside = False
            if inside:
                dd = min(dist, dtop + 1)
                if dd < 1.2:
                    c = P['en_dk']
                elif dd < 3.5:
                    c = P['en_bl'] if b < 0.6 else P['en_sh']
                elif dd < 7:
                    c = P['en_sh'] if b < 0.35 else P['en_md']
                elif dd < 15:
                    c = P['en_md'] if b < 0.4 else P['en_lt']
                else:
                    c = P['en_lt']
                # vertical enamel striation
                if dist > 6 and math.sin(x * 0.9 + math.sin(y * 0.03) * 2) > 0.93:
                    c = P['en_md']
                # near the gum: cervical shading
                if y > g - 20 and b < (y - (g - 20)) / 28.0:
                    c = P['en_sh']
                a[y, x] = c
            else:                                       # gap / mouth background
                if y < TOOTH_TOP + 18:
                    s = y / (TOOTH_TOP + 18.0)
                    c = P['light'] if s < 0.25 and b < 0.6 else (P['palate'] if s < 0.55 + 0.2 * b else P['mouth2'])
                else:
                    s = (y - 60) / 260.0
                    c = P['gapbg2'] if b > s + 0.35 else P['gapbg']
                a[y, x] = c
    img = Image.fromarray(a, 'RGB')
    d = ImageDraw.Draw(img)
    # wet specular streaks on enamel
    for i in range(16):
        side = i % 2
        y0 = rnd.randint(70, 300)
        ln = rnd.randint(8, 30)
        if side == 0:
            x = int(wall_l(y0) - rnd.randint(5, 12))
        else:
            x = int(wall_r(y0) + rnd.randint(5, 12))
        d.line([(x, y0), (x, y0 + ln)], fill=P['en_hi'])
        if rnd.random() < 0.5:
            d.point((x + (1 if side == 0 else -1), y0 + 2), fill=P['wet'])
    # big crown highlight blobs
    for (x, y) in ((40, 90), (160, 100), (55, 170), (150, 200)):
        d.ellipse((x - 3, y - 6, x + 2, y + 6), fill=P['en_hi'])
        d.point((x - 1, y - 9), fill=P['en_hi'])
    # saliva film droplets on walls
    for i in range(22):
        y0 = rnd.randint(60, 330)
        if i % 2 == 0:
            x = int(wall_l(y0) - 1)
        else:
            x = int(wall_r(y0) + 1)
        d.point((x, y0), fill=P['wet'])
        d.point((x, y0 + 1), fill=P['wet2'])
    return img


def build_plaque():
    """List of plaque pixels (x, y, colour) - drawn dynamically so floss can scrape it."""
    rnd = random.Random(7)
    px = []
    for y in range(225, 356):
        for side in (0, 1):
            th = 1.5 + 4.0 * ((y - 225) / 130.0) + 1.6 * math.sin(y * 0.4 + side * 2) + rnd.random()
            th = max(0.0, th)
            for k in range(int(th) + 1):
                if side == 0:
                    x = int(wall_l(y)) + k
                else:
                    x = int(wall_r(y)) - k
                if y >= gum_y(x) - 1 and abs(x - X0) > 6:
                    continue
                b = bay(x, y)
                c = P['plq'] if b < 0.6 else P['plq_lt']
                if k == int(th) or b < 0.12:
                    c = P['plq_dk']
                px.append((x, y, c))
    # crust on the papilla tip
    for x in range(X0 - 14, X0 + 15):
        g = int(gum_y(x))
        for k in range(1, 4 - abs(x - X0) // 6 + 1):
            c = P['plq'] if bay(x, g - k) < 0.6 else P['plq_dk']
            px.append((x, g - k, c))
    return px


# ---------------------------------------------------------------- sprites
def draw_swimmer(d, x, y, t, expr='happy', look=(0, 0), tail_ang=math.pi / 2, wig=1.0,
                 shades=0.0, sweat=False, spin=0.0, tail_len=22):
    x, y = int(round(x)), int(round(y))
    # ---- tail ----
    ca, sa = math.cos(tail_ang), math.sin(tail_ang)
    bx, by = x + ca * 6, y + sa * 5
    pts = []
    for i in range(tail_len):
        amp = 0.16 * i * wig
        off = math.sin(t * 13.0 - i * 0.45) * amp
        pts.append((bx + ca * i - sa * off, by + sa * i + ca * off))
    for i, (px_, py_) in enumerate(pts):
        r = 2 if i < 7 else 1
        d.rectangle((px_ - r, py_ - r, px_ + r - (0 if i < 7 else 1), py_ + r - (0 if i < 7 else 1)), fill=P['sw_ol'])
    for i, (px_, py_) in enumerate(pts):
        if i < 7:
            d.rectangle((px_ - 1, py_ - 1, px_, py_), fill=P['sw'])
        elif i < tail_len - 2:
            d.point((px_, py_), fill=P['sw'])
    # ---- head ----
    d.ellipse((x - 9, y - 8, x + 9, y + 7), fill=P['sw_ol'])
    d.ellipse((x - 8, y - 7, x + 8, y + 6), fill=P['sw_sh'])
    d.ellipse((x - 8, y - 7, x + 6, y + 4), fill=P['sw'])
    d.point((x - 5, y - 5), fill=P['sw_hi']); d.point((x - 4, y - 5), fill=P['sw_hi'])
    d.point((x - 5, y - 4), fill=P['sw_hi'])
    lx, ly = look
    E = P['eye']
    # ---- eyes / brows ----
    if expr in ('relief', 'smug'):
        for ex in (x - 4, x + 3):
            d.point((ex - 1, y - 1), fill=E); d.point((ex, y - 2), fill=E); d.point((ex + 1, y - 1), fill=E)
    elif expr == 'gross':
        for ex in (x - 4, x + 3):
            d.line([(ex - 1, y - 2), (ex + 1, y - 2)], fill=E)
            d.rectangle((ex - 1 + lx, y - 1, ex + lx, y), fill=E)
    elif expr in ('scared', 'shock'):
        for ex in (x - 4, x + 3):
            d.rectangle((ex - 2, y - 4, ex + 1, y + 0), fill=(255, 255, 255))
            d.rectangle((ex - 2, y - 4, ex + 1, y + 0), outline=E)
            d.point((ex - 1 + max(-1, min(1, lx)), y - 2 + ly), fill=E)
        # raised brows
        d.line([(x - 6, y - 7), (x - 3, y - 7)], fill=E)
        d.line([(x + 2, y - 7), (x + 5, y - 7)], fill=E)
    elif expr == 'despair':
        for ex, sgn in ((x - 4, 1), (x + 3, -1)):
            d.line([(ex - 1, y - 2), (ex + 1, y - 2)], fill=E)
            d.point((ex, y - 1), fill=E)
            d.line([(ex - 2, y - 4 - sgn), (ex + 1, y - 4 + sgn)], fill=E)
        d.point((x - 6, y), fill=P['wet']); d.point((x - 6, y + 1), fill=P['wet'])
        d.point((x + 6, y + 1), fill=P['wet']); d.point((x + 6, y + 2), fill=P['wet'])
    elif expr == 'determined':
        for ex, sgn in ((x - 4, 1), (x + 3, -1)):
            d.rectangle((ex - 1 + lx, y - 2 + ly, ex + lx, y + 1 + ly), fill=E)
            d.line([(ex - 2, y - 5 + (0 if sgn > 0 else 1)), (ex + 1, y - 4 - (0 if sgn > 0 else 1))], fill=E)
    else:  # happy / neutral
        for ex in (x - 4, x + 3):
            d.rectangle((ex - 1 + lx, y - 3 + ly, ex + lx, y + ly), fill=E)
            d.point((ex - 1 + lx, y - 3 + ly), fill=(255, 255, 255))
    # cheeks
    if expr in ('happy', 'relief', 'smug'):
        d.point((x - 6, y + 1), fill=P['cheek']); d.point((x - 7, y + 1), fill=P['cheek'])
        d.point((x + 5, y + 1), fill=P['cheek']); d.point((x + 6, y + 1), fill=P['cheek'])
    # ---- mouth ----
    if expr in ('happy', 'relief'):
        d.point((x - 2, y + 2), fill=E); d.line([(x - 1, y + 3), (x + 1, y + 3)], fill=E); d.point((x + 2, y + 2), fill=E)
    elif expr == 'smug':
        d.line([(x - 1, y + 3), (x + 2, y + 3)], fill=E); d.point((x + 3, y + 2), fill=E)
    elif expr == 'gross':
        d.line([(x - 2, y + 3), (x - 1, y + 2), (x, y + 3), (x + 1, y + 2), (x + 2, y + 3)], fill=E)
    elif expr == 'scared':
        d.rectangle((x - 1, y + 2, x + 1, y + 4), fill=E)
    elif expr == 'shock':
        d.rectangle((x - 2, y + 2, x + 2, y + 5), fill=E)
        d.line([(x - 1, y + 4), (x + 1, y + 4)], fill=(220, 70, 90))
    elif expr == 'despair':
        d.line([(x - 2, y + 4), (x - 1, y + 3), (x, y + 4), (x + 1, y + 3), (x + 2, y + 4)], fill=E)
    elif expr == 'determined':
        d.rectangle((x - 2, y + 2, x + 2, y + 3), fill=(255, 255, 255))
        d.rectangle((x - 2, y + 2, x + 2, y + 3), outline=E)
    # ---- vacation sunglasses ----
    if shades > 0:
        sy = y - 2 + int(round(shades))
        d.rectangle((x - 7, sy - 1, x - 1, sy + 2), fill=(16, 16, 30))
        d.rectangle((x + 1, sy - 1, x + 7, sy + 2), fill=(16, 16, 30))
        d.line([(x - 1, sy), (x + 1, sy)], fill=(16, 16, 30))
        d.point((x - 6, sy), fill=(110, 200, 255)); d.point((x + 2, sy), fill=(110, 200, 255))
    if sweat:
        d.point((x + 9, y - 6), fill=P['wet']); d.point((x + 9, y - 5), fill=P['wet'])
        d.point((x + 10, y - 4), fill=P['wet2'])


def draw_bacterium(d, x, y, kind, t, ph, face=True, scared=False):
    x, y = int(round(x)), int(round(y))
    w = math.sin(t * 6 + ph)
    if kind == 0:     # green rod
        c, cd = P['bg1'], P['bg1d']
        d.rounded_rectangle((x - 4, y - 2, x + 4, y + 2), radius=2, fill=cd)
        d.rounded_rectangle((x - 3, y - 2, x + 3, y + 1), radius=1, fill=c)
        # flagella wiggle
        d.point((x + 5, y + (1 if w > 0 else -1)), fill=cd); d.point((x + 6, y), fill=cd)
    elif kind == 1:   # purple coccus
        c, cd = P['bp1'], P['bp1d']
        d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=cd)
        d.ellipse((x - 3, y - 3, x + 2, y + 2), fill=c)
        for k in range(4):
            a = k * math.pi / 2 + t * 2 + ph
            d.point((x + math.cos(a) * 4.5, y + math.sin(a) * 4.5), fill=cd)
    else:             # orange chain
        c, cd = P['bo1'], P['bo1d']
        for k in range(3):
            yy = y + int(round(math.sin(t * 5 + ph + k) * 1))
            d.ellipse((x - 5 + k * 3, yy - 2, x - 2 + k * 3, yy + 1), fill=cd)
            d.point((x - 4 + k * 3, yy - 1), fill=c)
    if face:
        if scared:
            d.point((x - 1, y - 1), fill=(255, 255, 255)); d.point((x + 1, y - 1), fill=(255, 255, 255))
            d.point((x, y + 1), fill=P['eye'])
        else:
            blink = (int(t * 2 + ph * 3) % 7) == 0
            col = P['eye']
            if blink:
                d.line([(x - 1, y - 1), (x + 1, y - 1)], fill=col)
            else:
                d.point((x - 1, y - 1), fill=col); d.point((x + 1, y - 1), fill=col)


def draw_chunk(d, x, y, kind, sh=0, crack=0):
    """food debris pieces: 0 = bread crumb (hide spot), 1 = spinach leaf, 2 = carrot bit, 3 = small crumb"""
    x, y = int(round(x + sh)), int(round(y))
    if kind == 0:
        poly = [(x - 12, y + 7), (x - 13, y - 2), (x - 8, y - 8), (x + 1, y - 9), (x + 9, y - 7),
                (x + 13, y - 1), (x + 12, y + 7)]
        d.polygon(poly, fill=P['fd_dk'])
        d.polygon([(px_ + (1 if px_ < x else -1), py_ + 1) for px_, py_ in poly], fill=P['fd_br'])
        d.polygon([(x - 9, y - 4), (x - 6, y - 7), (x + 2, y - 7), (x + 7, y - 4), (x, y - 2)], fill=P['fd_lt'])
        for (a, b) in ((-6, 1), (3, 2), (8, -2), (-2, 4), (6, 4), (-9, 3)):
            d.point((x + a, y + b), fill=P['fd_dk'])
        d.point((x - 3, y - 6), fill=(236, 190, 120))
        if crack:
            d.line([(x + 2, y - 8), (x + 1, y - 4), (x + 3, y - 1)], fill=P['fd_dk'])
    elif kind == 1:
        d.polygon([(x - 7, y), (x - 2, y - 4), (x + 6, y - 3), (x + 8, y + 1), (x + 1, y + 4)], fill=P['leaf_dk'])
        d.polygon([(x - 5, y), (x - 1, y - 3), (x + 5, y - 2), (x + 6, y), (x + 1, y + 2)], fill=P['leaf'])
        d.line([(x - 5, y), (x + 6, y - 1)], fill=P['leaf_dk'])
    elif kind == 2:
        d.rectangle((x - 3, y - 3, x + 3, y + 3), fill=P['carrot_dk'])
        d.rectangle((x - 3, y - 3, x + 2, y + 2), fill=P['carrot'])
        d.point((x - 2, y - 2), fill=(255, 190, 120))
    else:
        d.rectangle((x - 1, y - 1, x + 1, y + 1), fill=P['fd_br'])
        d.point((x - 1, y - 1), fill=P['fd_lt'])


def draw_toothpick(d, tx, ty, tilt=0.0, length=420):
    """tip at (tx,ty), body extends up. tilt in px per px."""
    def at(dy, dx):
        return (tx + dx - tilt * dy, ty - dy)
    W = 13
    pts_l, pts_r = [], []
    for dy in range(0, length, 3):
        w = min(W, dy * 0.28)
        pts_l.append(at(dy, -w)); pts_r.append(at(dy, w))
    outline = pts_l + pts_r[::-1]
    d.polygon(outline, fill=P['wood_ol'])
    inner_l = [(px_ + 1, py_) for px_, py_ in pts_l[1:]]
    inner_r = [(px_ - 1, py_) for px_, py_ in pts_r[1:]]
    d.polygon([at(0, 0)] + inner_l + inner_r[::-1], fill=P['wood'])
    # shaded right side, lit left side
    for dy in range(2, length, 2):
        w = min(W, dy * 0.28)
        x1 = at(dy, w - 1)[0]
        d.line([(x1 - max(1, w * 0.35), ty - dy), (x1, ty - dy)], fill=P['wood_dk'])
        xl = at(dy, -w + 2)[0]
        if w > 3:
            d.point((xl, ty - dy), fill=P['wood_lt'])
    # grain
    for k, off in enumerate((-6, -2, 3, 7)):
        for dy in range(int(abs(off) / 0.28) + 4, length, 1):
            if math.sin(dy * 0.11 + k * 1.7) > 0.25:
                d.point(at(dy, off + math.sin(dy * 0.05 + k)), fill=P['wood_dk'])


def draw_floss(d, y, t, sag=6.0, x0=-20, x1=WW + 20, saw=0.0, fray=0.0):
    """giant floss band spanning the gap, centre y. multi-strand twisted look."""
    pts = []
    for x in range(x0, x1 + 1):
        u = (x - X0) / 60.0
        yy = y + sag * (1 - min(1.0, u * u)) + math.sin(x * 0.08 + t * 3) * 0.6
        pts.append((x, yy))
    for x, yy in pts:
        d.line([(x, yy - 6), (x, yy + 6)], fill=P['fl_ol'])
    for x, yy in pts:
        d.line([(x, yy - 5), (x, yy + 5)], fill=P['fl_md'])
        d.line([(x, yy - 4), (x, yy + 1)], fill=P['fl'])
        # twisted strands
        ph = (x + saw) * 0.35
        for k in range(3):
            o = math.sin(ph + k * 2.1) * 4.2
            d.point((x, yy + o), fill=P['fl_dk'] if math.cos(ph + k * 2.1) < 0 else P['white'])
    if fray:
        rnd = random.Random(int(t * 10))
        for i in range(int(8 * fray)):
            x = rnd.randint(X0 - 20, X0 + 20)
            d.line([(x, y + 6), (x + rnd.randint(-2, 2), y + 6 + rnd.randint(2, 6))], fill=P['fl_md'])


# ---------------------------------------------------------------- world state sim
class Particle:
    __slots__ = ('x', 'y', 'vx', 'vy', 'g', 'c', 'life', 's')

    def __init__(s, x, y, vx, vy, c, life, g=0.25, size=1):
        s.x, s.y, s.vx, s.vy, s.c, s.life, s.g, s.s = x, y, vx, vy, c, life, g, size


class World:
    def __init__(s):
        s.rnd = random.Random(1414)
        s.bg = build_background()
        s.plaque = build_plaque()
        s.parts = []
        s.shake = 0.0
        homes = [(86, 250, 0), (112, 240, 1), (84, 290, 2), (116, 300, 0), (95, 312, 1), (105, 284, 1),
                 (83, 268, 1), (118, 272, 0), (92, 236, 2), (108, 318, 0), (100, 300, 2), (88, 322, 0)]
        s.bac = [dict(hx=h[0], hy=h[1], x=h[0], y=h[1], vx=0.0, vy=0.0, k=h[2], ph=i * 1.3,
                      alive=True, scared=0.0) for i, h in enumerate(homes)]
        s.food = [dict(k=0, x=108, y=262, vx=0.0, vy=0.0, sh=0.0, hx=108, hy=262),
                  dict(k=1, x=86, y=278, vx=0.0, vy=0.0, sh=0.0, hx=86, hy=278),
                  dict(k=2, x=111, y=304, vx=0.0, vy=0.0, sh=0.0, hx=111, hy=304),
                  dict(k=3, x=93, y=246, vx=0.0, vy=0.0, sh=0.0, hx=93, hy=246),
                  dict(k=3, x=104, y=322, vx=0.0, vy=0.0, sh=0.0, hx=104, hy=322),
                  dict(k=3, x=90, y=300, vx=0.0, vy=0.0, sh=0.0, hx=90, hy=300)]
        s.events_done = set()
        s.plaque_cut = -1.0   # plaque above this y removed
        s.sfx = []

    def burst(s, x, y, n, cols, spd=2.5, up=1.0, g=0.22, life=24, size=1):
        for _ in range(n):
            a = s.rnd.uniform(-math.pi, 0) if up else s.rnd.uniform(0, 2 * math.pi)
            v = s.rnd.uniform(0.6, spd)
            s.parts.append(Particle(x, y, math.cos(a) * v, math.sin(a) * v, s.rnd.choice(cols),
                                    s.rnd.randint(life // 2, life), g, size))

    def impact(s, x, y, strength=1.0):
        s.burst(x, y, int(18 * strength), [P['fd_br'], P['fd_lt'], P['plq'], P['plq_dk']], 3.2)
        s.burst(x, y, int(10 * strength), [P['wet'], P['wet2'], P['white']], 3.6)
        s.burst(x, y - 4, int(6 * strength), [P['wood_lt'], P['wood']], 2.5)
        s.shake = max(s.shake, 4.0 * strength)
        for b in s.bac:
            dx, dy = b['x'] - x, b['y'] - y
            dist = math.hypot(dx, dy) + 1
            if dist < 60:
                b['vx'] += dx / dist * 4.5 * strength
                b['vy'] += dy / dist * 3.0 * strength - 1.0
                b['scared'] = 1.0
        for f in s.food:
            if math.hypot(f['x'] - x, f['y'] - y) < 40:
                f['sh'] = 3.0

    def step(s, t, dt, floss_y=None, floss_on=False):
        s.shake *= 0.86
        for p in s.parts:
            p.x += p.vx; p.y += p.vy; p.vy += p.g; p.vx *= 0.97; p.life -= 1
        s.parts = [p for p in s.parts if p.life > 0 and -50 < p.y < WH + 20]
        for b in s.bac:
            if not b['alive']:
                continue
            if floss_on and floss_y is not None and b['y'] < floss_y + 6 and t > 46.4:
                # swept along by floss
                b['y'] = floss_y + 7 + (b['ph'] % 3)
                b['vy'] = 0
                b['scared'] = 1.0
            tx = b['hx'] + math.sin(t * 0.9 + b['ph']) * 3
            ty = b['hy'] + math.cos(t * 0.7 + b['ph']) * 2
            b['vx'] += (tx - b['x']) * 0.02
            b['vy'] += (ty - b['y']) * 0.02
            b['vx'] *= 0.86; b['vy'] *= 0.86
            b['x'] += b['vx']; b['y'] += b['vy']
            b['scared'] = max(0.0, b['scared'] - dt * 0.4)
            # stay in gap
            lo, hi = wall_l(b['y']) + 4, wall_r(b['y']) - 4
            b['x'] = min(max(b['x'], lo), hi)
        for f in s.food:
            f['sh'] *= 0.8


# ---------------------------------------------------------------- choreography
def strikes():
    # (t_hit, x, y)
    return [(T['gap'] - 0.03, 100, 252), (20.45, 86, 262), (21.30, 113, 258), (22.05, 95, 270), (22.85, 108, 252)]


def toothpick_state(t):
    """return (tip_x, tip_y, tilt) or None"""
    if t < T['massive'] - 0.1 or t > 25.2:
        return None
    st = strikes()
    if t < T['crashing']:
        s = ease(seg(t, T['massive'] - 0.1, T['crashing']))
        return 100, lerp(-10, 125, s), 0.05
    if t < st[0][0]:
        s = seg(t, T['crashing'], st[0][0]) ** 2.2
        return 100, lerp(125, st[0][2], s), 0.05
    for i, (th, x, y) in enumerate(st):
        nxt = st[i + 1] if i + 1 < len(st) else None
        if nxt is None:
            if t < 23.7:
                wob = math.sin(t * 30) * 0.8 if t < th + 0.25 else 0
                return x + wob, y, 0.05
            s = ease(seg(t, 23.7, 25.0))
            return x + s * 30, lerp(y, -260, s), 0.05 + s * 0.15
        if th <= t < nxt[0]:
            up_t = th + 0.12
            down_t = nxt[0] - 0.14
            if t < up_t:
                return x, y, 0.05
            if t < down_t:
                s = ease(seg(t, up_t, down_t))
                hx = lerp(x, nxt[1], s)
                return hx, lerp(y, 150, math.sin(s * math.pi) ** 0.7) if s < 1 else nxt[2], 0.05 + (hx - 100) * 0.003
            s = seg(t, down_t, nxt[0]) ** 2
            return nxt[1], lerp(150, nxt[2], s), 0.05 + (nxt[1] - 100) * 0.003
    return None


def floss_state(t):
    """return (y, sag, saw, x_off) or None"""
    if t < T['giant'] - 0.3 or t > END + 1:
        return None
    if t < T['floss']:
        s = ease(seg(t, T['giant'] - 0.3, T['floss']))
        return lerp(-30, 22, s), 6, 0.0, 0
    if t < T['oh']:
        s = ease(seg(t, T['floss'], T['teeth2']))
        return lerp(22, 160, s), 8, t * 30, 0
    if t < 46.55:
        return 160 + math.sin(t * 40) * 0.6, 8, t * 30, 0
    if t < 48.0:          # sweep down, scraping
        s = ease(seg(t, 46.55, 47.6))
        return lerp(160, 300, s), 10 - 6 * s, t * 60, 0
    if t < 50.0:          # saw back and forth (real flossing motion)
        return 300 - (t - 48.0) * 6, 5, t * 90, math.sin((t - 48.0) * 9) * 9
    s = seg(t, 50.0, END)          # yank up and out - cut at peak chaos
    return lerp(288, 70, s ** 1.6), lerp(5, 22, s), t * 120, math.sin((t - 48.0) * 9) * 9 * (1 - s)


def swimmer_state(t):
    """x, y, expr, look, tail_ang, hidden(0/1/peek), extra dict"""
    ex = {}
    tail = math.pi / 2
    if t < T['but']:
        x, y = 100, 214
        expr = 'happy'
        if t < T['phew'] - 0.3:
            expr = 'happy'
            y += math.sin(t * 7) * 0.6          # wiggle - wedged
            ex['sweat'] = t < 2.2
        elif t < T['safe']:
            expr = 'relief'
            y += 1
        else:
            expr = 'happy'
        return x, y, expr, (0, 0), tail, 0, ex
    if t < T['suddenly']:
        s1 = ease(seg(t, T['but'], 9.3))
        s2 = ease(seg(t, 10.6, 12.0))
        x = lerp(lerp(100, 93, s1), 100, s2)
        y = lerp(lerp(214, 224, s1), 216, s2)
        look = (-1, 1) if t < 9.6 else ((1, 1) if t < 10.5 else (0, 1))
        expr = 'happy' if t < T['hiding'] else 'gross'
        return x, y, expr, look, tail + 0.4 * math.sin(t * 2), 0, ex
    if t < T['massive']:
        x, y = 100, 216
        if t < T['wait']:
            expr, look = 'happy', (0, -1)
        else:
            expr, look = 'scared', (0, -1)
            x += math.sin(t * 60) * 0.7
        return x, y, expr, look, tail, 0, dict(sweat=t > T['wait'])
    # ---- toothpick attack ----
    st = strikes()
    hops = [  # (t0, t1, x0, y0, x1, y1, h)
        (T['massive'], st[0][0] - 0.25, 100, 216, 100, 222, 0),
        (st[0][0] - 0.25, st[0][0] - 0.02, 100, 222, 85, 238, 10),
        (20.08, 20.38, 85, 238, 114, 236, 12),
        (20.95, 21.24, 114, 236, 92, 240, 11),
        (21.72, 22.12, 92, 240, 110, 266, 9),
    ]
    if t < 22.12:
        for (a, b, x0, y0, x1, y1, h) in hops:
            if t < a:
                break
            if t <= b or (hops.index((a, b, x0, y0, x1, y1, h)) == len(hops) - 1):
                s = seg(t, a, b)
                x = lerp(x0, x1, s); y = lerp(y0, y1, s) - h * 4 * s * (1 - s)
                last = (x, y)
            else:
                last = (x1, y1)
        x, y = last
        moving = any(a <= t <= b for (a, b, *_r) in hops[1:])
        expr = 'scared' if t < T['crashing'] + 0.2 else ('determined' if moving else 'scared')
        tail_a = tail + (0.9 * math.sin(t * 25) if moving else 0)
        return x, y, expr, (0, -1), tail_a, 0, dict(sweat=True, wig=2.2 if moving else 1.4)
    if t < T['somehow'] - 0.2:
        return 110, 266, 'scared', (0, -1), tail, 1, ex
    if t < T['survived']:
        s = ease(seg(t, T['somehow'] - 0.2, T['somehow'] + 0.4))
        return lerp(110, 99, s), lerp(266, 252, s), 'scared', (-1 if t % 1.0 < 0.5 else 1, -1), tail, 2, ex
    if t < T['sci'] + 0.5:
        s = ease(seg(t, T['survived'], T['survived'] + 0.5))
        return lerp(99, 98, s), lerp(252, 238, s), 'relief', (0, 0), tail, 0, ex
    # ---- second false safety (after science) ----
    if t < T['then']:
        x, y = 100, 236 + math.sin(t * 2) * 0.6
        expr = 'happy'
        if t > T['smiles']:
            expr = 'smug'
            ex['shades'] = lerp(-12, 0, ease(seg(t, T['smiles'], T['smiles'] + 0.35))) if t < T['smiles'] + 0.35 else 0.001
        if t > T['finally2'] - 0.1:
            expr = 'relief'
        ex['tail_len'] = 22
        return x, y, expr, (0, 0), math.pi / 2 + 0.5, 0, ex
    if t < T['oh']:
        ex['shades'] = 0.001
        expr = 'smug' if t < T['giant'] else 'scared'
        if t > T['giant']:
            ex['shades'] = lerp(0.001, 3, ease(seg(t, T['giant'], T['giant'] + 0.3)))
            ex['sweat'] = True
        return 100, 236, expr, (0, -1), math.pi / 2 + 0.5, 0, ex
    if t < 46.55:
        ex['shades'] = 5 + (t - T['oh']) * 3
        return 100, 236, 'shock', (0, -1), math.pi / 2, 0, ex
    # swept with floss
    return None, None, 'despair', (0, 0), math.pi / 2, 0, ex


def camera(t, sw_xy):
    """(cx, cy, zoom)"""
    sx, sy = sw_xy if sw_xy[0] is not None else (100, 240)
    if t < 2.0:
        return 100, 214, 2.2
    if t < 3.9:
        s = ease(seg(t, 2.0, 3.6))
        return 100, lerp(214, 180, s), lerp(2.2, 1.0, s)
    if t < T['but'] - 0.05:
        return 100, 210, 1.7
    if t < T['suddenly']:
        s = ease(seg(t, T['but'] - 0.05, 9.4))
        return 100, lerp(210, 252, s), lerp(1.7, 1.3, s)
    if t < T['wait']:
        s = ease(seg(t, T['suddenly'], T['shadow']))
        return 100, lerp(250, 170, s), 1.0
    if t < T['massive']:
        s = ease(seg(t, T['wait'], T['wait'] + 0.25))
        return 100, lerp(212, 212, s), lerp(1.4, 2.6, s)
    if t < T['crashing']:                      # low-angle: looking up from the floor
        s = ease(seg(t, T['massive'], T['crashing']))
        return 100, lerp(170, 175, s), lerp(1.05, 1.0, s)
    if t < 23.7:
        s = ease(seg(t, T['crashing'], T['gap']))
        return 100, lerp(200, 236, s), lerp(1.0, 1.35, s)
    if t < T['sci']:
        s = ease(seg(t, 23.7, 25.4))
        return lerp(100, 104, s), lerp(236, 250, s), lerp(1.35, 1.8, s)
    if t < T['back'] + 0.1:
        return 100, 236, 1.8
    if t < T['then']:
        s = ease(seg(t, T['back'], T['smiles']))
        return 100, 236, lerp(1.8, 2.0, s)
    if t < T['oh']:
        s = ease(seg(t, T['then'], T['giant']))
        return 100, lerp(236, 170, s), lerp(2.0, 1.0, s)
    if t < 46.55:
        return 100, 232, 2.8
    fy = floss_state(t)[0]
    if t < 48.0:
        return 100, lerp(200, fy + 20, ease(seg(t, 46.55, 47.4))), lerp(1.3, 1.5, ease(seg(t, 46.55, 47.4)))
    if t < 50.0:
        return 100, fy + 20, 1.5
    return 100, fy + 30, lerp(1.5, 1.8, ease(seg(t, 50.0, 51.5)))


# ---------------------------------------------------------------- science cutaway (screen space)
def draw_tooth_xsec(d, cx, top, w, h, root_h):
    # crown + 2 roots, outlined
    ol = P['en_dk']
    d.rounded_rectangle((cx - w // 2 - 1, top - 1, cx + w // 2 + 1, top + h + 1), radius=7, fill=ol)
    d.polygon([(cx - w // 2 + 1, top + h - 4), (cx - 3, top + h + root_h), (cx - 1, top + h + root_h),
               (cx, top + h + 8), (cx + 1, top + h + root_h), (cx + 3, top + h + root_h),
               (cx + w // 2 - 1, top + h - 4)], fill=ol)
    d.rounded_rectangle((cx - w // 2, top, cx + w // 2, top + h), radius=6, fill=P['en_lt'])
    d.polygon([(cx - w // 2 + 2, top + h - 3), (cx - 3, top + h + root_h - 1), (cx - 1, top + h + root_h - 1),
               (cx, top + h + 7), (cx + 1, top + h + root_h - 1), (cx + 3, top + h + root_h - 1),
               (cx + w // 2 - 2, top + h - 3)], fill=(236, 222, 196))
    d.rectangle((cx + w // 2 - 4, top + 4, cx + w // 2 - 1, top + h - 2), fill=P['en_md'])
    d.line([(cx - w // 2 + 3, top + 4), (cx - w // 2 + 3, top + 14)], fill=P['en_hi'])
    # pulp
    d.rounded_rectangle((cx - 4, top + h // 2, cx + 4, top + h + 6), radius=3, fill=(240, 160, 170))


def science_frame(t):
    img = Image.new('RGB', (LOW_W, LOW_H), P['ui_bg'])
    d = ImageDraw.Draw(img)
    for x in range(0, LOW_W, 12):
        d.line([(x, 0), (x, LOW_H)], fill=P['ui_grid'])
    for y in range(0, LOW_H, 12):
        d.line([(0, y), (LOW_W, y)], fill=P['ui_grid'])
    blink = (int(t * 4) % 2) == 0
    if t < 28.55:
        # ---- mouth silhouette establishing shot ----
        s = ease(seg(t, T['sci'], T['sci'] + 0.4))
        cy = 170
        # face hint
        d.ellipse((10, 40, 170, 300), fill=(232, 170, 140))
        d.ellipse((14, 44, 166, 296), fill=(246, 192, 160))
        d.ellipse((48, 92, 62, 108), fill=P['eye']); d.ellipse((118, 92, 132, 108), fill=P['eye'])
        d.point((51, 95), fill=P['white']); d.point((121, 95), fill=P['white'])
        d.ellipse((24, 118, 40, 130), fill=(250, 150, 150)); d.ellipse((140, 118, 156, 130), fill=(250, 150, 150))
        # open grin with teeth row
        d.chord((30, 120, 150, 240), 0, 180, fill=(170, 40, 60))
        d.chord((34, 124, 146, 236), 0, 180, fill=(90, 14, 34))
        d.rectangle((36, 180, 144, 196), fill=P['en_lt'])
        for k, x in enumerate(range(36, 145, 14)):
            d.line([(x, 180), (x, 196)], fill=P['en_sh'])
        d.rectangle((40, 197, 140, 203), fill=P['gum'])
        d.chord((52, 205, 128, 232), 0, 180, fill=(220, 90, 110))   # tongue
        # highlight the gap
        gx = 36 + 14 * 4
        if blink or t > 28.2:
            d.rectangle((gx - 6, 176, gx + 6, 200), outline=P['ui_hi'])
        # arrow + mini swimmer icon
        ay = int(150 - 6 * math.sin(t * 8))
        d.polygon([(gx - 3, ay + 18), (gx + 3, ay + 18), (gx, ay + 23)], fill=P['ui_hi'])
        d.line([(gx, ay + 6), (gx, ay + 18)], fill=P['ui_hi'])
        draw_swimmer(d, gx, ay - 2, t, 'happy', tail_ang=math.pi * 0.85, tail_len=10)
        return img
    # ---- dental cross-section ----
    gum_top = 196
    d.rectangle((0, gum_top, LOW_W, LOW_H), fill=P['gum_dk'])
    d.rectangle((0, gum_top + 70, LOW_W, LOW_H), fill=(236, 214, 190))   # bone
    for x in range(0, LOW_W, 3):
        d.point((x, gum_top + 70 + (x * 7) % 5), fill=(210, 186, 160))
    teeth = [(32, 54), (90, 54), (148, 54)]
    top = 112
    for cx, w in teeth:
        draw_tooth_xsec(d, cx, top, w, 92, 70)
    # gum with papillae between teeth
    infl = seg(t, T['gum'], T['gum'] + 0.3) * (1 - seg(t, 35.2, 36.0))
    for gx in (61, 119):
        pul = 1 + (math.sin(t * 9) * 0.5 + 0.5) * infl
        col = P['gum'] if infl < 0.5 else (P['gum_red'] if blink else (240, 80, 90))
        d.polygon([(gx - 14, gum_top + 4), (gx, gum_top - 22 - int(4 * pul * infl)), (gx + 14, gum_top + 4)], fill=col)
        d.line([(gx - 8, gum_top - 8), (gx, gum_top - 22 - int(4 * pul * infl))], fill=P['gum_lt'])
    d.rectangle((0, gum_top, LOW_W, gum_top + 6), fill=P['gum'])
    d.line([(0, gum_top), (LOW_W, gum_top)], fill=P['gum_lt'])
    clean = seg(t, T['clean'] + 0.6, 35.3)
    # food + plaque in the gaps
    for gx in (61, 119):
        if clean < 1:
            n_left = int(10 * (1 - clean))
            ys = [150, 158, 166, 174, 182, 160, 170, 178, 154, 186]
            for i in range(n_left):
                yy = ys[i] + (int(t * 3 + i) % 2)
                d.rectangle((gx - 3 + (i % 3) * 2, yy, gx - 1 + (i % 3) * 2, yy + 2),
                            fill=P['fd_br'] if i % 3 == 0 else P['plq'])
            # plaque rim on tooth sides
            for yy in range(140, gum_top - 6):
                if (yy * 7) % 10 < 10 * (1 - clean):
                    d.point((gx - 4, yy), fill=P['plq']); d.point((gx + 4, yy), fill=P['plq_dk'])
    # cavity spot
    cav = seg(t, T['cavities'] - 0.1, T['cavities'] + 0.5)
    if cav > 0:
        r = 2 + 3 * cav
        d.ellipse((90 + 22 - r, 150 - r, 90 + 22 + r, 150 + r), fill=(110, 70, 40))
        d.ellipse((90 + 22 - r + 1, 150 - r + 1, 90 + 22 + r - 1, 150 + r - 1), fill=(60, 36, 24))
        if blink and t < 35.2:
            d.ellipse((90 + 22 - r - 3, 150 - r - 3, 90 + 22 + r + 3, 150 + r + 3), outline=P['ui_red'])
    # floss demo
    if t > T['clean']:
        fs = seg(t, T['clean'], 35.0)
        fy = int(lerp(96, 186, math.sin(fs * math.pi * 1.5) * 0.5 + 0.5 if fs < 0.99 else 1.0))
        for gx in (61,):
            d.line([(gx - 24, fy - 6), (gx, fy)], fill=P['fl'], width=2)
            d.line([(gx, fy), (gx + 24, fy - 6)], fill=P['fl'], width=2)
            d.point((gx, fy + 1), fill=P['fl_dk'])
        for gx in (119,):
            fy2 = int(lerp(96, 186, math.sin(fs * math.pi * 1.5 + 1.2) * 0.5 + 0.5 if fs < 0.99 else 1.0))
            d.line([(gx - 24, fy2 - 6), (gx, fy2)], fill=P['fl'], width=2)
            d.line([(gx, fy2), (gx + 24, fy2 - 6)], fill=P['fl'], width=2)
    # ---- labels ----
    def label(txt, y, col, start, arrow_to=None):
        if t < start:
            return
        s = seg(t, start, start + 0.25)
        w = text_width(txt)
        x = (LOW_W - w) // 2
        yy = int(y + (1 - s) * 8)
        d.rectangle((x - 4, yy - 3, x + w + 3, yy + 9), fill=(10, 12, 30))
        d.rectangle((x - 4, yy - 3, x + w + 3, yy + 9), outline=col)
        pixel_text(img, x, yy, txt, col)
        if arrow_to and s >= 1:
            for (ax, ay) in arrow_to:
                d.line([(LOW_W // 2, yy + 10), (ax, ay)], fill=col)
                d.rectangle((ax - 1, ay - 1, ax + 1, ay + 1), fill=col)
    label('FOOD + PLAQUE', 44, P['ui_hi'], T['plaque'] - 0.1, [(61, 146), (119, 146)] if t < T['cavities'] else None)
    label('CAVITY RISK', 62, P['ui_red'], T['cavities'] - 0.05, [(112, 144)] if t < T['gum'] else None)
    label('GUM INFLAMMATION', 80, (255, 120, 140), T['gum'], None)
    if t > T['clean'] + 0.2:
        # replace the warning stack with the solution
        d.rectangle((0, 36, LOW_W, 94), fill=P['ui_bg'])
        for x in range(0, LOW_W, 12):
            d.line([(x, 36), (x, 94)], fill=P['ui_grid'])
        s = seg(t, T['clean'] + 0.2, T['clean'] + 0.5)
        txt = 'CLEAN BETWEEN TEETH'
        w = text_width(txt)
        x = (LOW_W - w) // 2
        yy = int(48 + (1 - s) * 10)
        d.rectangle((x - 4, yy - 4, x + w + 3, yy + 10), fill=(10, 30, 20))
        d.rectangle((x - 4, yy - 4, x + w + 3, yy + 10), outline=P['ui_grn'])
        pixel_text(img, x, yy, txt, P['ui_grn'])
        if t > T['important'] - 0.2:
            # pixel check mark
            cx_, cy_ = LOW_W // 2, 66
            for k in range(5):
                d.rectangle((cx_ - 10 + k * 2, cy_ + k * 2, cx_ - 8 + k * 2, cy_ + 2 + k * 2), fill=P['ui_grn'])
            for k in range(9):
                d.rectangle((cx_ - 2 + k * 2, cy_ + 8 - k * 2, cx_ + k * 2, cy_ + 10 - k * 2), fill=P['ui_grn'])
    return img


# ---------------------------------------------------------------- gap scene
def render_world(W, t, f):
    img = W.bg.copy()
    d = ImageDraw.Draw(img)
    fl = floss_state(t)
    tp = toothpick_state(t)
    sx, sy, expr, look, tail, hidden, ex = swimmer_state(t)

    # --- events ---
    for i, (th, x, y) in enumerate(strikes()):
        key = ('strike', i)
        if t >= th and key not in W.events_done:
            W.events_done.add(key)
            W.impact(x, y, 1.0 if i < 4 else 0.8)
            if i == 4:
                W.burst(108, 254, 14, [P['fd_lt'], P['fd_br']], 2.6)
    if t >= T['pulls'] and 'pull' not in W.events_done:
        W.events_done.add('pull')
        W.burst(108, 252, 10, [P['wet'], P['wet2']], 1.8, life=30)

    floss_on = fl is not None and t > 46.4
    # floss scrapes plaque
    if fl is not None and t > 46.5:
        fy = fl[0]
        if fy > W.plaque_cut and t < 50.0:
            if int(f) % 2 == 0:
                for _ in range(4):
                    side = W.rnd.choice((0, 1))
                    x = (wall_l(fy) + 3) if side == 0 else (wall_r(fy) - 3)
                    W.parts.append(Particle(x, fy + 6, W.rnd.uniform(-1, 1), W.rnd.uniform(0.5, 2.0),
                                            W.rnd.choice([P['plq'], P['plq_dk'], P['plq_lt']]), 30, 0.12))
            W.plaque_cut = max(W.plaque_cut, fy + 6)
        if t > 47.0 and int(f) % 3 == 0:
            W.shake = max(W.shake, 1.6)
    if t >= 46.55 and 'floss_hit' not in W.events_done:
        W.events_done.add('floss_hit')
        W.shake = 5.0
        W.burst(100, 170, 20, [P['wet'], P['white'], P['wet2']], 3.5)
    if t >= 50.0 and 'yank' not in W.events_done:
        W.events_done.add('yank')
        W.shake = 6.0
        W.burst(100, 290, 26, [P['plq'], P['fd_br'], P['wet'], P['bg1'], P['bp1']], 4.0, up=1)

    W.step(t, 1.0 / FPS, fl[0] if fl else None, floss_on)

    # --- plaque ---
    pxa = img.load()
    for (x, y, c) in W.plaque:
        if y >= W.plaque_cut:
            pxa[x, y] = c

    # --- food debris (behind swimmer except hide chunk) ---
    for fobj in W.food:
        if floss_on and fl and t < 50.0 and fobj['y'] < fl[0] + 8 and fobj['k'] != 0:
            fobj['y'] = fl[0] + 8 + (fobj['hx'] % 5)
        if floss_on and fl and t >= 50.0:
            fobj['y'] = fl[0] + fl[1] - 8 - (fobj['hx'] % 7); fobj['x'] = fobj['hx'] + fl[3] * 0.8
        if fobj['k'] != 0:
            draw_chunk(d, fobj['x'], fobj['y'], fobj['k'], math.sin(t * 50) * fobj['sh'])

    # --- bacteria ---
    for b in W.bac:
        if floss_on and fl and t >= 50.0:
            b['y'] = fl[0] + fl[1] - 7 - (b['ph'] * 3) % 6
            b['x'] = b['hx'] + fl[3] * 0.8
        draw_bacterium(d, b['x'], b['y'], b['k'], t, b['ph'], scared=b['scared'] > 0.2)

    # --- swimmer ---
    hide = W.food[0]
    if t < 46.55:
        if hidden == 0:
            draw_swimmer(d, sx, sy, t, expr, look, tail, wig=ex.get('wig', 1.0), shades=ex.get('shades', 0),
                         sweat=ex.get('sweat', False), tail_len=ex.get('tail_len', 22))
        else:
            draw_swimmer(d, sx, sy, t, expr, look, -math.pi / 2 + 0.6, wig=0.6, sweat=True)
    # hide chunk drawn over swimmer
    if floss_on and fl:
        hide['y'] = min(fl[0] + 14, 330) if t < 50 else fl[0] + fl[1] - 10
        hide['x'] = 108 + (fl[3] * 0.8 if t >= 48 else 0)
    draw_chunk(d, hide['x'], hide['y'], 0, math.sin(t * 50) * hide['sh'], crack=t > strikes()[4][0])

    # --- toothpick ---
    if tp:
        draw_toothpick(d, tp[0], tp[1], tp[2])
        if t > T['gap'] - 0.1:
            # impact flash star at the tip right after a hit
            for th, x, y in strikes():
                if 0 <= t - th < 0.12:
                    for k in range(8):
                        a = k * math.pi / 4
                        r = 6 + 6 * (t - th) / 0.12
                        d.line([(x + math.cos(a) * 3, y + math.sin(a) * 3), (x + math.cos(a) * r, y + math.sin(a) * r)],
                               fill=P['white'] if k % 2 else P['ui_hi'])

    # --- floss + swept swimmer ---
    if fl:
        fy, sag, saw, xo = fl
        draw_floss(d, int(fy), t, sag, saw=saw, fray=1 if t > 47 else 0)
        if t > T['floss']:
            for side in (0, 1):
                xw = wall_l(fy) if side == 0 else wall_r(fy)
                d.line([(xw, fy - 8), (xw, fy + 8)], fill=P['wet'])
        if t >= 46.55:
            if t < 50.0:            # pinned under the floss, pushed down
                swx = 100 + xo
                swy = fy + sag + 15
                exp_ = 'despair' if t > 47.3 else 'shock'
                rot = math.pi / 2 + 0.6 * math.sin(t * 7)
            else:                   # flung up riding the floss, spinning
                swx = 100 + xo + math.sin(t * 13) * 4
                swy = fy + sag - 15 - 6 * abs(math.sin(t * 9))
                exp_ = 'despair'
                rot = math.pi / 2 + (t - 50) * 7
            draw_swimmer(d, swx, swy, t, exp_, (0, 0), rot, wig=2.5, sweat=True)
            if t < 48.6:
                sh_y = swy - 4 + (t - 46.55) * 60
                if sh_y < swy + 80:   # sunglasses falling off
                    d.rectangle((swx + 8, sh_y, swx + 13, sh_y + 2), fill=(16, 16, 30))
                    d.rectangle((swx + 15, sh_y + 1, swx + 20, sh_y + 3), fill=(16, 16, 30))

    # --- particles ---
    for p in W.parts:
        if p.s == 1:
            d.point((p.x, p.y), fill=p.c)
        else:
            d.rectangle((p.x, p.y, p.x + p.s - 1, p.y + p.s - 1), fill=p.c)

    # ambient: drifting saliva bubbles
    for k in range(7):
        bx = 84 + (k * 37) % 34 + math.sin(t + k) * 2
        by = 330 - ((t * (6 + k) + k * 50) % 280)
        if wall_l(by) < bx < wall_r(by):
            d.point((bx, by), fill=P['wet'])
            if k % 3 == 0:
                d.point((bx + 1, by), fill=P['wet2'])

    arr = np.asarray(img).astype(np.float32)
    # --- shadow of the incoming toothpick / floss ---
    sh_amt = 0.0
    if T['suddenly'] <= t < T['crashing'] + 0.3:
        sh_amt = ease(seg(t, T['suddenly'], T['appears'])) * (1 - seg(t, T['crashing'], T['crashing'] + 0.3) * 0.5)
        cx = 100 + 22 * math.sin(t * 0.9)
        cy = lerp(-40, 200, seg(t, T['suddenly'], T['massive']))
        rx, ry = 60, 170
    elif T['then'] <= t < T['floss'] + 0.3:
        sh_amt = ease(seg(t, T['then'], T['giant']))
        cx, cy, rx, ry = 100, lerp(-40, 120, seg(t, T['then'], T['floss'])), 160, 60
    if sh_amt > 0:
        yy, xx = np.mgrid[0:WH, 0:WW]
        m = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) < 1
        dither = (BAYER[yy % 4, xx % 4] < 0.55 * sh_amt)
        fac = np.where(m, 1 - 0.55 * sh_amt, 1 - 0.18 * sh_amt)
        fac = np.where(m & dither, fac * 0.8, fac)
        arr *= fac[..., None]
    if T['wait'] <= t < T['massive']:
        # red alert tint pulse
        pulse = 0.08 * (0.5 + 0.5 * math.sin(t * 14))
        arr[..., 0] *= 1 + pulse
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB'), (sx, sy)


def gap_frame(W, t, f):
    world, swxy = render_world(W, t, f)
    cx, cy, z = camera(t, swxy)
    sh = W.shake
    rr = random.Random(f)
    cx += rr.uniform(-sh, sh); cy += rr.uniform(-sh, sh)
    vw, vh = LOW_W / z, LOW_H / z
    x0 = min(max(cx - vw / 2, 0), WW - vw)
    y0 = min(max(cy - vh / 2, 0), WH - vh)
    return world, (x0, y0, x0 + vw, y0 + vh)


def speed_lines(img, t, kind):
    d = ImageDraw.Draw(img)
    rnd = random.Random(int(t * 20))
    W_, H_ = img.size
    for i in range(18):
        x = rnd.randint(0, W_)
        if kind == 'v':
            y = rnd.randint(0, H_)
            d.line([(x, y), (x, y + rnd.randint(20, 60))], fill=(255, 255, 255))
        else:
            a = rnd.uniform(0, 2 * math.pi)
            cx, cy = W_ / 2, H_ / 2
            r0 = rnd.uniform(0.45, 0.6) * W_
            d.line([(cx + math.cos(a) * r0, cy + math.sin(a) * r0 * 1.6),
                    (cx + math.cos(a) * r0 * 2, cy + math.sin(a) * r0 * 3.2)], fill=(255, 255, 255), width=3)


# ---------------------------------------------------------------- text overlay
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F_BRAND1 = ImageFont.truetype(FONT_B, 60)
F_BRAND2 = ImageFont.truetype(FONT_B, 38)


def wrap(text, font, maxw, draw):
    words = text.split(' ')
    lines, cur = [], ''
    for w in words:
        test = (cur + ' ' + w).strip()
        if draw.textlength(test, font=font) <= maxw:
            cur = test
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return lines


_sub_cache = {}


def subtitle_layout(text, draw):
    if text in _sub_cache:
        return _sub_cache[text]
    for size in (64, 60, 56, 52, 48):
        font = ImageFont.truetype(FONT_B, size)
        lines = wrap(text, font, 960, draw)
        if len(lines) <= 2:
            # balance 2 lines
            if len(lines) == 2:
                words = text.split(' ')
                best = None
                for k in range(1, len(words)):
                    a, b = ' '.join(words[:k]), ' '.join(words[k:])
                    wa, wb = draw.textlength(a, font=font), draw.textlength(b, font=font)
                    if max(wa, wb) <= 960 and (best is None or abs(wa - wb) < best[0]):
                        best = (abs(wa - wb), [a, b])
                lines = best[1]
            _sub_cache[text] = (font, lines)
            return font, lines
    _sub_cache[text] = (font, lines[:2])
    return font, lines[:2]


def overlay_text(frame, t, sub_y=1530):
    d = ImageDraw.Draw(frame)
    # branding
    for (txt, font, y) in (('Bio Pixel', F_BRAND1, 56), ('By Boxer', F_BRAND2, 124)):
        d.text((52 + 3, y + 4), txt, font=font, fill=(0, 0, 0, 0))
        d.text((52, y), txt, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(20, 20, 30))
    # subtitle
    for (a, b, txt) in CUES:
        if a <= t < b:
            font, lines = subtitle_layout(txt, d)
            lh = font.size + 14
            y = sub_y - (len(lines) - 1) * lh
            for ln in lines:
                w = d.textlength(ln, font=font)
                x = (OUT_W - w) / 2
                d.text((x + 4, y + 5), ln, font=font, fill=(0, 0, 0))
                d.text((x, y), ln, font=font, fill=(255, 255, 255), stroke_width=5, stroke_fill=(12, 10, 24))
                y += lh
            break


def dither_mix(a, b, s):
    """pixel dissolve from a to b (both low-res PIL)"""
    A, B = np.asarray(a), np.asarray(b)
    yy, xx = np.mgrid[0:LOW_H, 0:LOW_W]
    m = (BAYER[(yy // 2) % 4, (xx // 2) % 4] < s)[..., None]
    return Image.fromarray(np.where(m, B, A).astype(np.uint8), 'RGB')


def low_from_gap(world, box):
    return world.resize((LOW_W, LOW_H), Image.NEAREST, box=box)


def make_frame(W, f):
    t = f / FPS
    in_sci = T['sci'] <= t < T['back']
    # gap world always simulated for continuity
    world, box = gap_frame(W, t, f)
    z = LOW_W / (box[2] - box[0])
    if in_sci:
        low = science_frame(t)
        if t < T['sci'] + 0.3:
            low = dither_mix(low_from_gap(world, box), low, seg(t, T['sci'], T['sci'] + 0.3))
            big = low.resize((OUT_W, OUT_H), Image.NEAREST)
        elif t > T['back'] - 0.3:
            big = low.resize((OUT_W, OUT_H), Image.NEAREST)
        else:
            big = low.resize((OUT_W, OUT_H), Image.NEAREST)
    else:
        big = world.resize((OUT_W, OUT_H), Image.NEAREST, box=box)
        if T['back'] <= t < T['back'] + 0.3:
            low = dither_mix(science_frame(T['back'] - 0.01), low_from_gap(world, box), seg(t, T['back'], T['back'] + 0.3))
            big = low.resize((OUT_W, OUT_H), Image.NEAREST)
    # comic speed lines on the two big shock beats
    if T['wait'] <= t < T['wait'] + 0.6 or T['oh'] <= t < T['comeon'] + 0.35:
        lay = Image.new('RGB', (LOW_W, LOW_H), (0, 0, 0))
        speed_lines(lay, t, 'r')
        m = lay.convert('L').point(lambda v: 160 if v > 0 else 0)
        big.paste(Image.new('RGB', big.size, (255, 255, 255)), (0, 0), m.resize(big.size, Image.NEAREST))
    if T['gap'] - 0.05 <= t < T['gap'] + 0.05 or 46.55 <= t < 46.63:
        # one-frame impact flash
        big = Image.blend(big, Image.new('RGB', big.size, (255, 250, 230)), 0.55)
    overlay_text(big, t)
    return big


def main():
    out = sys.argv[1]
    stills = None
    if '--stills' in sys.argv:
        stills = sys.argv[sys.argv.index('--stills') + 1]
    only = None
    if '--times' in sys.argv:
        only = [float(v) for v in sys.argv[sys.argv.index('--times') + 1].split(',')]
    W = World()
    n = int(round(END * FPS))
    if only:
        os.makedirs(stills, exist_ok=True)
        want = sorted(int(round(v * FPS)) for v in only)
        for f in range(max(want) + 1):
            fr = make_frame(W, f)
            if f in want:
                fr.save(os.path.join(stills, f'frame_{f / FPS:06.2f}.png'))
        return
    ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{OUT_W}x{OUT_H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                           '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for f in range(n):
        fr = make_frame(W, f)
        ff.stdin.write(fr.tobytes())
        if f % 150 == 0:
            print('frame', f, '/', n, flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == '__main__':
    main()
