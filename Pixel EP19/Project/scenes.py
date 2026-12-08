"""BioPixel EP19 – The Ant Abduction: shot-by-shot animation synced to the original narration.

Master timeline (measured from EP19_Narration.mp3, 53.16 s):
  00.00-03.01 N  The little swimmer blasts out and lands on a dining table.
  03.49-07.52 N  Boxes, food, crumbs... and a condom box nearby.
  08.09-10.74 H  Okay... this place keeps getting weirder.
  11.28-14.11 N  Suddenly, a line of ants stops and stares at him.
  14.70-16.99 H  Uh... why are they looking at me like that?
  17.52-20.36 N  In seconds, the ants grab him and drag him away.
  20.76-22.21 H  HEY! THIS IS KIDNAPPING!
  22.71-27.32 N  They pull him across the table, over the edge, and down into a dark underground nest.
  27.76-32.82 N  Inside, he sees tunnels, food chambers, eggs, and endless marching ants.
  33.28-35.69 H  This is definitely not a rescue mission.
  36.18-38.74 N  Then the ants carry him into a giant chamber.
  39.17-40.72 N  At the center sits the queen.
  41.18-43.79 N  Huge. Hungry. Watching him.
  44.30-45.57 N  The little swimmer gulps.
  46.04-48.00 H  Oh no... I'm the dinner.
  48.48-50.95 N  The queen leans down and swallows him whole.
  51.47-53.16 N  Worst abduction ever.
"""
import math
import numpy as np
from PIL import Image, ImageDraw
from bp import *
import env

END = 54.8
ENVL = None  # per-frame narration envelope (0..1), set by render.py
HERO_LINES = [(8.09, 10.74), (14.70, 16.99), (20.76, 22.21), (33.28, 35.69), (46.04, 48.00)]
SHAKES = [(2.25, 6, 3), (18.45, 4, 2), (20.80, 6, 4), (21.35, 4, 2), (23.35, 3, 2), (27.62, 6, 3),
          (39.20, 6, 2), (41.20, 8, 4), (49.95, 8, 4)]
QUEEN_BASE = (121, 47, 61)
GOLD = hx('#FFD477')


def cl(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, t):
    return a + (b - a) * t


def seg(t, a, b):
    return cl((t - a) / (b - a))


def eo(t):
    t = cl(t)
    return 1 - (1 - t) ** 3


def eio(t):
    t = cl(t)
    return 3 * t * t - 2 * t * t * t


def mouth(t):
    for a, b in HERO_LINES:
        if a - 0.05 <= t <= b + 0.05:
            i = int(t * FPS)
            if ENVL is None or i >= len(ENVL):
                return 0.0
            v = ENVL[i]
            return cl((v - 0.08) * 1.5)
    return 0.0


def blink(t, off=0.0):
    p = (t + off) % 3.1
    return 1.0 if p < 0.09 else 0.0


def new():
    return np.zeros((H, W, 3), np.uint8)


def to_img(a):
    return Image.fromarray(a)


def darken(img, f, color=(0, 0, 0)):
    a = np.array(img).astype(np.float32)
    a = a * (1 - f) + np.array(color) * f
    return Image.fromarray(a.astype(np.uint8))


def dither_dark(img, mask, color):
    a = np.array(img)
    dither_blend(a, mask, color)
    return Image.fromarray(a)


def speed_lines(d, t, n=14, vx=-900, col=(255, 240, 210, 120), seed=1, vertical=False, area=(0, 0, W, H)):
    rng = np.random.default_rng(seed)
    for i in range(n):
        y = rng.uniform(area[1], area[3])
        ln = rng.uniform(20, 60)
        x = (rng.uniform(0, W + 200) + vx * t) % (W + 200) - 100
        if vertical:
            L(d, [(y * W / H, x * H / W), (y * W / H, x * H / W + ln)], col, 1)
        else:
            L(d, [(x, y), (x + ln, y)], col, 1)


def dust(d, t, n=30, col=(255, 212, 119), seed=4, vy=-6, alpha=200, area=(0, 0, W, H)):
    rng = np.random.default_rng(seed)
    for i in range(n):
        x = (rng.uniform(area[0], area[2]) + math.sin(t * 0.8 + i) * 6)
        y = (rng.uniform(area[1], area[3]) + vy * t) % (area[3] - area[1]) + area[1]
        tw = 0.5 + 0.5 * math.sin(t * 3 + i * 1.7)
        if tw > 0.25:
            d.point((round(x), round(y)), fill=col + (int(alpha * tw),))


def marker(d, x, y, t):
    """Blinking pixel marker so the tiny hero is never lost in wide shots."""
    if int(t * 4) % 2 == 0:
        P(d, [(x, y - 4), (x - 3, y - 8), (x + 3, y - 8)], (255, 255, 255))


# ---------------------------------------------------------------- carry group (4 workers hauling crumb + droplet + hero)
def carry_group(img, x, gy, sa, t, hero=None, hs=1.0, speed=1.0, walk=1.0, back=True, ant=None, draw_hero_fn=None, raft_lift=1.0):
    ph = t * 11 * speed
    ant = t * 4 if ant is None else ant
    base_b = (92, 44, 30)
    if back:
        draw_ant(img, x - 22 * sa, gy - 7 * sa, sa * 0.95, 1, ph + 1.2, ant + 1, base=base_b, walk=walk)
        draw_ant(img, x + 18 * sa, gy - 7 * sa, sa * 0.95, 1, ph + 2.4, ant + 2, base=base_b, walk=walk)
    bob = math.sin(ph) * 0.8 * sa * walk
    ry = gy - (12 + 18 * raft_lift) * sa + bob
    d = ImageDraw.Draw(img, 'RGBA')
    draw_crumb(d, x, ry, 13 * sa, seed=5)
    E(d, x + sa, ry - 6 * sa, 9 * sa, 3 * sa, (232, 240, 246, 120))  # droplet film
    hpos = (x + sa, ry - 8 * sa - 9 * hs)
    if hero is not None:
        draw_hero(img, hpos[0], hpos[1], s=hs, **hero)
    if draw_hero_fn:
        draw_hero_fn(img, hpos)
    draw_ant(img, x - 14 * sa, gy + 3 * sa, sa, 1, ph, ant, walk=walk)
    draw_ant(img, x + 24 * sa, gy + 3 * sa, sa, 1, ph + 3.1, ant + 0.5, walk=walk)
    return hpos


# ================================================================ SHOT 01 – the unexpected landing (0.00-3.20)
LAND = 2.25


def shot_flight(t):
    a = new()
    if t < LAND:
        xw = 820 * t
    else:
        u = cl((t - LAND) / 0.75)
        xw = 820 * LAND + 70 * (1 - (1 - u) ** 2)
    hsx = 130 + 45 * eo(t / LAND)
    scroll = xw - hsx
    yg = lerp(800, 470, eio(seg(t, 1.0, 2.05)))
    env.room_bg(a, 300 + scroll * 0.35, yshift=(yg - 470) * 0.55)
    env.surface(a, yg, scroll)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    if t < LAND:
        speed_lines(d, t, 16, -1300, seed=2)
    hs = 1.4
    ground_y = 470 - 11 * hs - 2

    def hy_at(tt):
        if tt >= LAND:
            return ground_y
        u = tt / LAND
        return lerp(150, ground_y, u ** 1.7) - math.sin(math.pi * u) * 40

    def hx_at(tt):
        return 130 + 45 * eo(tt / LAND)

    hy = hy_at(t)
    # crumb he stops beside
    cx = 820 * LAND + 70 + 52 - scroll
    draw_crumb(d, cx, 466, 12, seed=1)
    if t < LAND:
        # pixel trail
        for k in range(1, 10):
            tt = t - k * 0.035
            if tt < 0:
                break
            px = hx_at(tt) - k * 820 * 0.035 * 0.55
            py = hy_at(tt)
            c = (255, 240, 210, 220 - k * 20) if k % 2 else (234, 180, 109, 200 - k * 18)
            R(d, px - 2, py - 1, px + 1, py + 1, c)
        draw_droplet(img, hsx, hy, 26, 20, 120)
        draw_hero(img, hsx, hy, s=hs, expr='excited', mouth=0.5, look=(0.8, 0.2), tail_phase=t * 22, tail_amp=1.3)
    else:
        u = cl((t - LAND) / 0.75)
        # splash puddle + droplets
        E(d, hsx - 6, 470, 40 - 10 * u, 5, (236, 244, 250, 120))
        for k in range(10):
            ang = math.pi * (0.1 + 0.8 * k / 9)
            r = (t - LAND) * 120
            px = hsx + math.cos(ang) * r * 1.3
            py = 466 - math.sin(ang) * r * 0.9 + 300 * (t - LAND) ** 2
            if py < 470 and t - LAND < 0.45:
                R(d, px, py, px + 1, py + 1, (240, 248, 255, 220))
        for k in range(8):
            px = hsx - 20 - k * 7 - (t - LAND) * 30
            py = 468 - abs(math.sin(k * 2.1)) * 6 * (1 - u)
            if t - LAND < 0.5:
                R(d, px, py, px, py, (230, 190, 130))
        sq = max(0, 1 - (t - LAND) * 5) * 1.0
        expr = 'excited' if t < LAND + 0.4 else 'happy'
        draw_hero(img, hsx, ground_y + sq * 3, s=hs, expr=expr, mouth=0.25 if t < LAND + 0.4 else 0,
                  look=(0.6, 0.3), squash=sq, tail_phase=t * (18 - 12 * u), tail_amp=1.0 - 0.5 * u, blink=blink(t))
    return img


# ================================================================ SHOT 02 – dining table reveal (3.20-7.90)
HERO_TBL = (16, 40)
BOX_C = (49, 17)


def shot_table(t):
    lt = t - 3.2
    if lt < 0.25:
        z = 9.0
        c = HERO_TBL
    elif lt < 1.1:
        u = eo((lt - 0.25) / 0.85)
        z = lerp(9.0, 1.15, u)
        c = (lerp(HERO_TBL[0], 0, u), lerp(HERO_TBL[1], 0, u))
    elif lt < 2.7:
        z = 1.15 + 0.06 * (lt - 1.1)
        c = (0, 0)
    else:
        u = eio((lt - 2.7) / 0.8)
        z = lerp(1.25, 3.3, u)
        c = (lerp(0, (HERO_TBL[0] + BOX_C[0]) / 2, u), lerp(0, (HERO_TBL[1] + BOX_C[1]) / 2 + 3, u))
    img = Image.new('RGB', (W, H))

    def hero_draw(im, x, y, zz):
        s = zz / 9 * 1.4
        dd = ImageDraw.Draw(im, 'RGBA')
        if s >= 0.45:
            look = (0.9, -0.5) if lt > 2.4 else (math.sin(lt * 2.5), 0.2)
            expr = 'confused' if lt > 0.3 else 'happy'
            draw_hero(im, x, y, s=s, expr=expr, look=look, tail_phase=t * 6, tail_amp=0.6, blink=blink(t))
            if s < 0.9:
                marker(dd, x, y - 14 * s, t)
        else:
            R(dd, x - 1, y - 1, x + 1, y, PEARL)
            R(dd, x - 3, y, x - 2, y, PEARL_SH)
            marker(dd, x, y - 3, t)

    env.draw_table_wide(img, c[0], c[1], z, t, hero_pos=HERO_TBL, hero_draw=hero_draw)
    return img


# ================================================================ SHOT 03 – "this place keeps getting weirder" (7.90-11.10)
def shot_weirder(t):
    lt = t - 7.9
    a = new()
    yg = 440
    env.room_bg(a, 820 + lt * 6, yshift=yg - 470)
    env.surface(a, yg, 820 + lt * 6)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    draw_crumb(d, 300, 450, 22, seed=1)
    E(d, 175, 446, 46, 6, (60, 30, 20, 90))
    m = mouth(t)
    if lt < 0.6:
        look, ex = ((-0.9, 0), 'confused')
    elif lt < 1.4:
        look, ex = ((0.9, -0.6), 'confused')
    elif lt < 2.2:
        look, ex = ((0.8, -0.7), 'annoyed')
    else:
        look, ex = ((0.2, 0.1), 'annoyed')
    draw_hero(img, 170, 406, s=2.6, expr=ex, mouth=m, look=look, tail_phase=t * 4, tail_amp=0.5, blink=blink(t, 1),
              tilt=math.sin(lt * 2) * 0.6)
    return img


# ================================================================ SHOT 04 – a line of ants stops and stares (11.10-14.50)
def shot_antline(t):
    lt = t - 11.1
    a = new()
    yg = 420
    pan = 480 + lt * 10
    env.room_bg(a, pan * 0.5, yshift=yg - 470)
    env.surface(a, yg, pan)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    draw_crumb(d, 112, 478, 12, seed=1)
    E(d, 92, 476, 22, 4, (60, 30, 20, 90))
    stop_t = 1.55
    targets = [(212, 462), (262, 446), (258, 492), (312, 452), (318, 500), (360, 470), (382, 448)]
    ants = []
    for i, (tx_, ty_) in enumerate(targets):
        sx = 420 + i * 60
        v = (sx - tx_) / (stop_t + i * 0.18)
        x = max(tx_, sx - v * lt)
        moving = x > tx_ + 0.5
        u = cl(1 - (x - tx_) / 80)
        y = lerp(470, ty_, u) if i else 462
        ants.append((y, x, i, moving))
    for y, x, i, moving in sorted(ants):
        E(d, x + 3, y + 2, 26, 4, (40, 20, 14, 100))
        draw_ant(img, x, y, 1.55, -1, lt * 12 + i, lt * (5 if not moving else 3) + i * 1.3, walk=1.0 if moving else 0.0,
                 base=mix((112, 54, 34), (80, 40, 30), (i % 3) / 3), mand=0.2 if not moving else 0)
    if lt > stop_t:
        k = seg(lt, stop_t, stop_t + 0.15)
        if int(lt * 6) % 3 != 0 or lt < stop_t + 0.6:
            ptext(d, 214, int(400 - 6 * k), '!', (255, 236, 200), 3)
    ex = 'happy' if lt < 0.9 else ('suspect' if lt < 2.5 else 'worried')
    look = (0.9, -0.1) if lt > 0.6 else (0.0, 0.0)
    draw_hero(img, 92, 464, s=1.15, expr=ex, look=look, tail_phase=t * 5, tail_amp=0.6, blink=blink(t, 2),
              sweat=lt > 2.6)
    return img


# ================================================================ SHOT 05 – the ant surround (14.50-17.35)
def shot_stare(t):
    lt = t - 14.5
    a = new()
    yg = 500
    env.room_bg(a, 470, yshift=yg - 470, dark=0.25)
    env.surface(a, yg, 470, light=0.8)
    img = to_img(a)
    heads = [(70, 150, 1.6, -1, 0.0), (300, 120, 2.2, 1, 0.2), (190, 60, 1.8, 1, 0.45), (330, 330, 2.5, 1, 0.6)]
    # creeping shadows
    shadow = np.zeros((H, W))
    for hx_, hy_, s, side, dl in heads:
        k = eo(seg(lt, dl, dl + 1.2))
        shadow = np.maximum(shadow, radial(H, W, hx_, hy_ + 150, 150 * k + 1) * 0.7 * k)
    img = dither_dark(img, shadow, (40, 22, 22))
    m = mouth(t)
    bx = 140 - 28 * eo(seg(lt, 0.3, 2.4))
    ex = 'worried' if lt < 1.9 else 'scared'
    for hx_, hy_, s, side, dl in heads:
        k = eo(seg(lt, dl, dl + 1.2))
        x = hx_ + side * (1 - k) * 160
        y = hy_ - (1 - k) * 40
        draw_ant_front(img, x, y, s, base=mix((112, 54, 34), (60, 30, 24), 0.25), ant=t * 3 + hx_, look=(-1, 1),
                       mand=0.3 + 0.2 * math.sin(t * 4 + hx_), rim=(231, 140, 66))
    draw_hero(img, bx, 430, s=2.4, expr=ex, mouth=m, look=(0.8, -0.8), tail_phase=t * 9, tail_amp=1.1,
              blink=blink(t), sweat=True, tilt=-0.5)
    return img


# ================================================================ SHOT 06 – the grab (17.35-20.60)
def shot_grab(t):
    lt = t - 17.35
    a = new()
    yg = 440
    move = eio(seg(lt, 1.6, 3.25)) * 140
    cam = move * 0.6
    env.room_bg(a, 560 + cam * 0.5, yshift=yg - 470)
    env.surface(a, yg, 560 + cam)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    gx = 170 + move - cam
    gy = 496
    grab = 1.1
    lift = eo(seg(lt, grab, grab + 0.45))
    panic = lt > grab - 0.2
    hero = dict(expr='panic' if panic else 'scared', look=(math.sin(t * 9), -0.6), tail_phase=t * (26 if panic else 9),
                tail_amp=1.6 if panic else 1.0, squash=0.3 * math.sin(t * 30) if panic else 0, sweat=True,
                shock=grab < lt < grab + 0.35, face=1 if int(t * 5) % 2 else -1)
    if lt < grab:
        # ants converge on the crumb from both sides
        k = eo(seg(lt, 0, grab))
        E(d, gx, gy, 50, 6, (60, 30, 20, 90))
        draw_ant(img, gx - 22 * 1.5 - (1 - k) * 90, gy - 10, 1.45, 1, lt * 12, lt * 6, base=(92, 44, 30), walk=1 - k)
        draw_ant(img, gx + 18 * 1.5 + (1 - k) * 110, gy - 10, 1.45, -1, lt * 12 + 1, lt * 6, base=(92, 44, 30), walk=1 - k)
        draw_crumb(d, gx, gy - 14, 19, seed=5)
        E(d, gx + 1, gy - 22, 13, 4, (232, 240, 246, 120))
        draw_hero(img, gx + 1, gy - 26 - 13, s=1.45, **hero)
        draw_ant(img, gx - 14 * 1.5 - (1 - k) * 130, gy + 5, 1.5, 1, lt * 12 + 2, lt * 6 + 1, walk=1 - k)
        draw_ant(img, gx + 24 * 1.5 + (1 - k) * 140, gy + 5, 1.5, -1, lt * 12 + 3, lt * 6 + 2, walk=1 - k)
    else:
        E(d, gx, gy + 4, 60, 6, (60, 30, 20, 100))
        carry_group(img, gx, gy, 1.5, t, hero=hero, hs=1.45, walk=1.0 if lt > 1.6 else 0.3, raft_lift=lift)
        if lt < grab + 0.3:
            for k2 in range(6):
                ang = k2 * math.pi / 3 + lt
                r = 30 + (lt - grab) * 90
                R(d, gx + math.cos(ang) * r, gy - 40 + math.sin(ang) * r * 0.6, gx + math.cos(ang) * r + 1,
                  gy - 40 + math.sin(ang) * r * 0.6 + 1, (255, 224, 162))
    return img


# ================================================================ SHOT 07 – "HEY! THIS IS KIDNAPPING!" (20.60-22.50)
def shot_shout(t):
    lt = t - 20.6
    a = new()
    yg = 470
    sc = lt * 260
    env.room_bg(a, 700 + sc * 0.5, yshift=yg - 470 - 40)
    env.surface(a, yg, 700 + sc)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    speed_lines(d, lt, 12, -700, seed=7, area=(0, 120, W, 470))
    ph = t * 12
    # giant indifferent ants hauling below (side view)
    draw_ant(img, 70, 528, 3.3, 1, ph, t * 3, walk=1)
    draw_ant(img, 290, 528, 3.3, 1, ph + 3, t * 3 + 1, walk=1)
    draw_crumb(d, 180, 440, 40, seed=5)
    E(d, 182, 418, 32, 8, (232, 240, 246, 120))
    m = max(mouth(t), 0.0)
    wig = math.sin(t * 28) * 3
    draw_hero(img, 182 + wig, 368, s=2.8, expr='shout', mouth=m, look=(0.3, 0.7), tail_phase=t * 28, tail_amp=1.7,
              shock=0.1 < lt < 0.7 or 0.75 < lt < 1.4, sweat=False, squash=0.15 * math.sin(t * 20), tilt=-0.4)
    # ants' calm side eyes – total indifference
    return img


# ================================================================ SHOT 08 – the great table escape (22.50-27.60)
def shot_route(t):
    lt = t - 22.5
    if lt < 1.5:
        return route_across(t, lt)
    if lt < 2.5:
        return route_edge(t, lt - 1.5)
    if lt < 3.6:
        return route_leg(t, lt - 2.5)
    return route_floor(t, lt - 3.6)


def route_across(t, lt):
    a = new()
    yg = 410
    sc = 900 + lt * 170
    env.room_bg(a, sc * 0.45, yshift=yg - 470)
    env.surface(a, yg, sc)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    # background giant crumbs (slow) and sauce mark
    for i in range(5):
        x = (i * 140 - lt * 120) % 700 - 100
        draw_crumb(d, x, 425, 14 + (i % 2) * 6, seed=30 + i)
    E(d, (250 - lt * 170) % 520 - 80, 452, 30, 5, (150, 40, 30, 200))
    gx, gy = 150, 470
    # falling crumb obstacle that narrowly misses the hero
    ft = lt - 0.35
    hero_ex = 'panic'
    if 0 <= ft < 1.1:
        fx = 222 - ft * 40
        fy = min(450, -30 + 900 * ft * ft)
        if fy >= 450:
            fy = 450 - abs(math.sin((ft - 0.5) * 9)) * 22 * max(0, 1 - (ft - 0.5) * 2)
        draw_crumb(d, fx, fy, 15, seed=44)
        if fy > 300:
            hero_ex = 'scared'
    E(d, gx, gy + 4, 50, 5, (60, 30, 20, 100))
    hero = dict(expr=hero_ex, look=(0.7, -0.5), tail_phase=t * 20, tail_amp=1.5, sweat=True)
    carry_group(img, gx, gy, 1.25, t, hero=hero, hs=1.2, speed=1.3)
    # foreground crumbs (fast parallax)
    for i in range(3):
        x = (i * 210 - lt * 320) % 640 - 140
        draw_crumb(d, x, 600, 34, seed=60 + i, col=(190, 140, 80))
    return img


def route_edge(t, lt):
    # tall composite: table top (rows 0-330) + edge slab + dark under-table wall + far floor
    top = new()
    env.room_bg(top, 1150, yshift=200 - 470)
    env.surface(top, 200, 1150 + lt * 40)
    low = new()
    low[:] = env.WALL[env.WALL_BASE - 430:env.WALL_BASE - 430 + H]
    low[:] = (low * 0.8).astype(np.uint8)
    env.surface(low, 482, 400, tex=env.FLOORWOOD, light=0.85)
    slab = np.zeros((30, W, 3), np.uint8)
    slab[:] = hx('#6e4228')
    slab[:3] = hx('#E4B46D')
    slab[-4:] = hx('#4B302B')
    tall = np.concatenate([top[:330], slab, low[150:]], 0)
    # shadow of table onto the wall below
    tall[360:420] = (tall[360:420] * 0.6).astype(np.uint8)
    y0 = int(lerp(0, 200, eio(seg(lt, 0.15, 0.85))))
    img = to_img(tall[y0:y0 + H].copy())
    d = ImageDraw.Draw(img, 'RGBA')
    gy = 325 - y0
    gx = lerp(120, 205, eo(lt / 0.7))
    tip = cl((lt - 0.65) / 0.35)
    hero = dict(expr='panic', look=(0.2, 1.0), tail_phase=t * 24, tail_amp=1.6, sweat=True, shock=0.2 < lt < 0.7)
    carry_group(img, gx, gy, 1.2, t, hero=hero, hs=1.2, speed=0.8 if tip == 0 else 0.3)
    # vertigo lines
    if lt > 0.4:
        for i in range(6):
            yy = 380 + i * 40 - y0 * 0.2
            L(d, [(20, yy), (40, yy + 10)], (255, 224, 162, 70), 1)
            L(d, [(340, yy), (320, yy + 10)], (255, 224, 162, 70), 1)
    return img


def route_leg(t, lt):
    a = new()
    vy = lt * 900
    wy = int(lerp(0, env.WALL_BASE - 520, eio(lt / 1.1)))
    a[:] = env.WALL[wy:wy + H]
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    # table leg (vertical wood) scrolling upward
    tex = np.transpose(env.WOOD, (1, 0, 2))
    lx0, lx1 = 130, 230
    th = tex.shape[0]
    arr = np.array(img)
    rows = (np.arange(H) + int(vy)) % th
    cols = np.linspace(0, tex.shape[1] - 1, lx1 - lx0).astype(int)
    arr[:, lx0:lx1] = tex[rows][:, cols]
    arr[:, lx0:lx0 + 4] = hx('#4B302B')
    arr[:, lx1 - 10:lx1] = (arr[:, lx1 - 10:lx1] * 0.7).astype(np.uint8)
    arr[:, lx0 + 4:lx0 + 7] = hx('#E4B46D')
    img = to_img(arr)
    d = ImageDraw.Draw(img, 'RGBA')
    speed_lines(d, lt, 14, -1400, col=(255, 230, 200, 110), seed=9, vertical=True)
    # carry group rotated to walk head-first down the leg; hero stays upright (cartoon logic)
    tmp = Image.new('RGBA', (240, 160), (0, 0, 0, 0))
    hp = carry_group(tmp, 120, 110, 1.15, t, hero=None, hs=1.15, speed=1.6)
    rot = tmp.rotate(-90, resample=Image.NEAREST, expand=True)
    rx, ry = 180 - rot.width // 2 + 18, 300 - rot.height // 2
    img.paste(rot, (rx, ry), rot)
    # hero position after rotation (tmp center -> rotated)
    ox, oy = hp[0] - 120, hp[1] - 80
    hpx, hpy = 180 + 18 - oy, 300 + ox
    draw_hero(img, hpx - 8, hpy, s=1.3, face=-1, expr='panic', look=(0, 1), tail_phase=t * 26, tail_amp=1.7, sweat=True,
              squash=0.2 * math.sin(t * 25))
    return img


def route_floor(t, lt):
    a = new()
    yg = 430
    a[:] = env.WALL[env.WALL_BASE - 378:env.WALL_BASE - 378 + H]
    env.surface(a, yg, 300 + lt * 60, tex=env.FLOORWOOD, light=0.9)
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    # baseboard along the back wall + crack entrance with soil mound
    R(d, 0, 378, W, 430, hx('#5a3c2c'))
    R(d, 0, 378, W, 381, hx('#B9773E'))
    R(d, 0, 427, W, 430, hx('#2a1c18'))
    hx0, hy0 = 300, 432
    E(d, hx0, hy0 + 2, 40, 12, hx('#392B25'))
    for k in range(14):
        rr = np.random.default_rng(k)
        R(d, hx0 + rr.uniform(-38, 38), hy0 + rr.uniform(-6, 8), hx0 + rr.uniform(-38, 38) + 1, hy0 + rr.uniform(-6, 8) + 1, hx('#795237'))
    P(d, [(hx0 - 18, 430), (hx0 - 10, 408), (hx0 + 8, 404), (hx0 + 18, 430)], (14, 9, 10))
    gx = lerp(70, 300, eio(seg(lt, 0, 1.45)))
    gy = 470
    hero = dict(expr='scared', look=(0.9, -0.2), tail_phase=t * 18, tail_amp=1.3, sweat=True)
    vis = gx < hx0 - 5 or True
    E(d, gx, gy + 4, 46, 5, (20, 12, 10, 110))
    carry_group(img, gx, gy, 1.1, t, hero=hero, hs=1.1, speed=1.3)
    # descending into the dark: iris closes on the entrance (dark-brown, no hard flash)
    if lt > 0.95:
        k = eio(seg(lt, 0.95, 1.5))
        r = lerp(420, 0, k)
        yy, xx = np.mgrid[0:H, 0:W]
        m = np.sqrt((xx - hx0) ** 2 + (yy - 420) ** 2) > r
        arr = np.array(img)
        arr[m] = hx('#1c1416')
        img = to_img(arr)
    return img


# ================================================================ SHOT 09 – the underground empire (27.60-33.10)
CAM_KEYS = [(27.6, 0, 0), (28.1, 0, 0), (28.9, 0, 110), (29.7, 0, 205), (30.8, 40, 300), (33.1, 30, 430)]
HERO_PATH = [(200, 60), (170, 110), (215, 160), (190, 210), (200, 252), (290, 250), (320, 320), (300, 420),
             (300, 470), (300, 540), (330, 610), (320, 655), (260, 662), (180, 655)]


def cam_at(t):
    for (t0, x0, y0), (t1, x1, y1) in zip(CAM_KEYS[:-1], CAM_KEYS[1:]):
        if t <= t1:
            u = eio(seg(t, t0, t1))
            return lerp(x0, x1, u), lerp(y0, y1, u)
    return CAM_KEYS[-1][1], CAM_KEYS[-1][2]


def shot_colony(t):
    lt = t - 27.6
    cx0, cy0 = cam_at(t)
    cx0, cy0 = int(cx0), int(cy0)
    img = to_img(env.COLONY[cy0:cy0 + H, cx0:cx0 + W].copy())
    d = ImageDraw.Draw(img, 'RGBA')
    # marching ants along every tunnel
    for pi, pts in enumerate(env.COLONY_PATHS):
        _, _, tot = env.path_point(pts, 0)
        n = max(2, int(tot / 34))
        for k in range(n):
            u = (k / n + t * 40 / tot * (1 if pi % 2 == 0 else -1)) % 1.0
            (px, py), ang, _ = env.path_point(pts, u)
            if pi % 2 == 1:
                ang += math.pi
            sx, sy = px - cx0, py - cy0
            if -30 < sx < W + 30 and -30 < sy < H + 30:
                carry = None
                if k % 3 == 0:
                    carry = (lambda dd, x, y: draw_crumb(dd, x, y, 3.2, seed=3))
                env.ant_rot(img, sx, sy + 3, 0.6, ang, phase=t * 14 + k, ant=t * 5 + k, carry=carry,
                            base=mix((112, 54, 34), (70, 36, 28), (k % 4) / 4))
    d = ImageDraw.Draw(img, 'RGBA')
    # brood chamber: larvae wriggle, nurse workers attend
    for i, (bx_, by_) in enumerate(env.BROOD):
        draw_larva(d, bx_ - cx0, by_ - cy0, 1.0, t * 3 + i)
    for i, (nx, ny, f) in enumerate(((265, 552, 1), (318, 552, -1), (352, 530, -1))):
        draw_ant(img, nx - cx0, ny - cy0, 0.7, f, 0, t * 4 + i, kind='nurse', walk=0, mand=0.2)
    # food chamber workers
    for i, (fx_, fy_, f) in enumerate(((70, 445, 1), (165, 443, -1))):
        draw_ant(img, fx_ - cx0, fy_ - cy0, 0.7, f, t * 6, t * 4 + i, walk=0.4,
                 carry=lambda dd, x, y: E(dd, x, y, 3, 2, (222, 190, 120), (110, 80, 50)))
    # defensive ants at junctions
    for gx_, gy_, f in env.GUARDS:
        draw_ant(img, gx_ - cx0, gy_ + 8 - cy0, 0.95, f, 0, t * 2 + gx_, kind='soldier', walk=0,
                 mand=0.3 + 0.3 * math.sin(t * 5 + gx_))
    # the hero's transport team moving through the nest
    u = eio(seg(t, 27.9, 33.1)) * 0.98
    (px, py), ang, _ = env.path_point(HERO_PATH, u)
    hx_, hy_ = px - cx0, py - cy0 + 6

    def hfn(im, hp):
        draw_hero(im, hp[0], hp[1], s=0.75, expr='amazed', look=(math.sin(t), -0.5), tail_phase=t * 10, tail_amp=1.0)
        marker(ImageDraw.Draw(im, 'RGBA'), hp[0], hp[1] - 9, t)
    carry_group(img, hx_, hy_, 0.62, t, hs=0.75, draw_hero_fn=hfn, speed=1.4, back=False)
    # falling soil particles + foreground soil parallax at edges
    dust(d, t, 24, col=(185, 119, 62), seed=12, vy=50, alpha=230)
    rng = np.random.default_rng(5)
    for i in range(8):
        side = -10 if i % 2 == 0 else W + 10
        fy = (rng.uniform(0, 1400) - cy0 * 1.5) % 900 - 130
        r = rng.uniform(26, 44)
        E(d, side, fy, r, r * 0.8, (26, 18, 16))
        E(d, side + (8 if side < 0 else -8), fy - r * 0.3, r * 0.5, r * 0.25, (46, 32, 26))
    # crash zoom in from the entrance dark
    if lt < 0.45:
        k = eo(lt / 0.45)
        zf = lerp(2.4, 1.0, k)
        cw, ch = int(W / zf), int(H / zf)
        ox, oy = (W - cw) // 2, int((H - ch) * 0.1)
        img = img.crop((ox, oy, ox + cw, oy + ch)).resize((W, H), Image.NEAREST)
        img = darken(img, (1 - k) * 0.8, hx('#1c1416'))
    return img


# ================================================================ SHOT 10 – "not a rescue mission" (33.10-36.00)
def shot_tunnel(t):
    lt = t - 33.1
    scroll = 60 + lt * 230
    T = env.TUNNEL
    xs = (np.arange(W) + int(scroll)) % T.shape[1]
    # parallax: back wall slower than tunnel floor/ceiling
    back = T[:, (np.arange(W) + int(scroll * 0.55)) % T.shape[1]]
    a = T[:, xs].copy()
    mid = (np.arange(H) > 175) & (np.arange(H) < 455)
    a[mid] = back[mid]
    img = to_img(a)
    d = ImageDraw.Draw(img, 'RGBA')
    # opposite-direction worker traffic in the back
    for i in range(5):
        x = (i * 110 - lt * 160 * 1.6 + 400) % 560 - 100
        draw_ant(img, x, 440, 1.1, -1, t * 14 + i, t * 4 + i, base=(70, 36, 28), eye_glint=False)
    # defensive ants standing guard, watching
    for gx_w in (300, 640, 900):
        sx = gx_w - scroll
        if -80 < sx < W + 80:
            fy = env.tunnel_floor_y(gx_w)
            draw_ant(img, sx, fy - 38, 2.0, -1, 0, t * 2 + gx_w, kind='soldier', walk=0,
                     mand=0.4 + 0.3 * math.sin(t * 6 + gx_w), rim=(185, 119, 62))
    gx = 165
    gy = env.tunnel_floor_y(gx + scroll) + 10
    m = mouth(t)
    ex = 'suspect' if lt < 1.3 else 'worried'
    hero = dict(expr=ex, mouth=m, look=(0.9, -0.2) if lt < 1.5 else (-0.3, 0.3), tail_phase=t * 6, tail_amp=0.7,
                blink=blink(t), sweat=lt > 1.6)
    carry_group(img, gx, gy, 1.7, t, hero=hero, hs=2.1, speed=1.0)
    dust(d, t, 18, col=(185, 119, 62), seed=14, vy=40)
    return img


# ================================================================ SHOT 11 – the queen's chamber & reveal (36.00-41.05)
REVEAL = 39.17


def silhouette(tmp, col=(12, 7, 12), rim=None):
    a = np.array(tmp)
    m = a[..., 3] > 0
    a[m, :3] = col
    if rim is not None:
        edge = m & ~np.roll(m, -1, 0)
        a[edge, :3] = rim
    return Image.fromarray(a)


def queen_layer(size, x, y, s, t, face=-1, lit=1.0, head_dip=0.0, mand=None):
    tmp = Image.new('RGBA', size, (0, 0, 0, 0))
    m = 0.25 + 0.25 * math.sin(t * 2.2) if mand is None else mand
    draw_ant(tmp, x, y, s, face, 0, t * 1.4, kind='queen', base=QUEEN_BASE, rim=GOLD if lit > 0.5 else None,
             walk=0, mand=m, head_dip=head_dip)
    if lit < 1.0:
        sil = silhouette(tmp, rim=(80, 34, 44) if lit > 0.2 else None)
        if lit > 0:
            return Image.blend(sil, tmp, lit) if lit > 0.02 else sil
        return sil
    return tmp


def chamber_crowd(img, t, march=0.0, lit=1.0):
    # symmetrical worker formations on the tiers, defensive ants flanking the mound
    for i in range(4):
        x = 20 + i * 26
        y = 516 - i * 6
        draw_ant(img, x, y, 0.75, 1, t * 10 if march else 0, t * 3 + i, walk=march,
                 base=shade((112, 54, 34), 0.6 + 0.4 * lit))
        draw_ant(img, W - x, y, 0.75, -1, t * 10 if march else 0, t * 3 + i + 2, walk=march,
                 base=shade((112, 54, 34), 0.6 + 0.4 * lit))
    for i in range(3):
        x = (40 + i * 120 + t * 40 * march) % (W + 60) - 30 if march else 60 + i * 120
        draw_ant(img, x, 600, 1.0, 1, t * 10, t * 4 + i, walk=march, base=shade((92, 44, 30), 0.6 + 0.4 * lit),
                 carry=(lambda dd, xx, yy: draw_crumb(dd, xx, yy, 3.5, seed=8)) if march and i == 1 else None)
    draw_ant(img, 88, 498, 1.15, 1, 0, t * 2, kind='soldier', walk=0, mand=0.3 + 0.2 * math.sin(t * 3), rim=GOLD if lit > 0.5 else None)
    draw_ant(img, 312, 498, 1.15, -1, 0, t * 2 + 1, kind='soldier', walk=0, mand=0.3 + 0.2 * math.sin(t * 3 + 1), rim=GOLD if lit > 0.5 else None)


def chamber_base(t, lit):
    img = to_img(env.CHAMBER.copy())
    if lit < 1:
        img = darken(img, 0.45 * (1 - lit), (8, 4, 10))
    return img


def shot_chamber(t):
    lt = t - 36.0
    if t < REVEAL:
        lit = 0.0
        img = chamber_base(t, lit)
        d = ImageDraw.Draw(img, 'RGBA')
        # enormous shadow on the back wall, then the silhouette itself
        E(d, 215, 330, 150, 90, (14, 8, 14, 150))
        q = queen_layer((W, H), 188, 466, 2.6, t, lit=0.0)
        img.paste(q, (0, 0), q)
        # two eye glints in the dark
        if int(t * 2) % 3 != 2:
            R(d, 129, 410, 130, 410, (255, 212, 119))
        chamber_crowd(img, t, 0, lit=0)
        # transport team enters, tiny against the space
        gx = lerp(-40, 120, eo(seg(t, 36.2, 38.8)))
        hero = dict(expr='worried', look=(1, -0.6), tail_phase=t * 6, tail_amp=0.7)
        carry_group(img, gx, 560, 0.9, t, hero=hero, hs=0.9, walk=1 if t < 38.8 else 0)
        marker(ImageDraw.Draw(img, 'RGBA'), gx + 1, 525, t)
        dust(ImageDraw.Draw(img, 'RGBA'), t, 26, seed=6, alpha=120)
        # tunnel-exit arch sweeping past the camera
        if lt < 0.5:
            k = eio(lt / 0.5)
            x = lerp(0, -W - 60, k)
            dd = ImageDraw.Draw(img, 'RGBA')
            P(dd, [(x, 0), (x + W + 60, 0), (x + W + 60, H), (x, H)], (20, 12, 14))
            E(dd, x + W + 60, H / 2, 70, H / 2 + 40, (20, 12, 14))
        return img
    # REVEAL: light comes up, upward camera move from abdomen to head
    k = eio(seg(t, REVEAL, 41.0))
    lit = cl((t - REVEAL) / 0.5)
    dx, dy = lerp(-150, 30, k), lerp(70, -10, k)
    a = np.zeros((H, W, 3), np.uint8)
    bg = env.CHAMBER
    ox, oy = int(dx * 0.3), int(dy * 0.3)
    a[:] = np.roll(np.roll(bg, oy, 0), ox, 1)
    img = to_img(a)
    if lit < 1:
        img = darken(img, 0.45 * (1 - lit), (8, 4, 10))
    d = ImageDraw.Draw(img, 'RGBA')
    E(d, 200 + dx, 470 + dy + 4, 190, 20, (30, 14, 20))
    q = queen_layer((W + 400, H), 200 + 200 + dx, 470 + dy, 4.0, t, lit=lit)
    img.paste(q, (-200, 0), q)
    dust(d, t, 40, seed=6, alpha=220)
    return img


# ================================================================ SHOT 12 – HUGE. HUNGRY. WATCHING HIM. (41.05-44.10)
def shot_hhw(t):
    if t < 42.05:
        img = chamber_base(t, 1)
        d = ImageDraw.Draw(img, 'RGBA')
        q = queen_layer((W, H), 188, 466, 2.6, t, lit=1)
        img.paste(q, (0, 0), q)
        chamber_crowd(img, t, 0)
        hero = dict(expr='scared', look=(1, -1), tail_phase=t * 8, tail_amp=0.8)
        carry_group(img, 105, 545, 0.8, t, hero=hero, hs=0.75, walk=0)
        marker(d, 106, 514, t)
        dust(d, t, 30, seed=6, alpha=200)
        return img
    if t < 43.05:
        lt = t - 42.05
        img = chamber_base(t, 1)
        img = darken(img, 0.35, (38, 12, 22))
        d = ImageDraw.Draw(img, 'RGBA')
        s = lerp(3.8, 4.4, lt)
        draw_ant_front(img, 180, 250, s, base=QUEEN_BASE, mand=0.5 + 0.5 * math.sin(lt * 9), ant=t * 3.0,
                       rim=GOLD, glare=True)
        dust(d, t, 30, seed=8, alpha=200)
        return img
    lt = t - 43.05
    img = chamber_base(t, 1)
    img = darken(img, 0.5, (30, 10, 20))
    d = ImageDraw.Draw(img, 'RGBA')
    # shadow of the queen's head looming in from the top
    E(d, 180, -40, 260, 150 + lt * 30, (14, 6, 12, 200))
    draw_crumb(d, 180, 418, 38, seed=5)
    draw_hero(img, 180, 352, s=3.0, expr='scared', look=(0, -1), tail_phase=t * 14, tail_amp=1.2, sweat=True,
              squash=0.08 * math.sin(t * 40))
    return img


# ================================================================ SHOT 13 – the gulp (44.10-46.00)
def shot_gulp(t):
    lt = t - 44.1
    img = chamber_base(t, 1)
    img = darken(img, 0.55, (30, 10, 20))
    d = ImageDraw.Draw(img, 'RGBA')
    E(d, 180, -40, 270, 200, (14, 6, 12, 210))
    draw_crumb(d, 180, 418, 38, seed=5)
    g = seg(t, 45.05, 45.45)
    ex = 'gulp' if 45.0 < t < 45.6 else 'scared'
    sq = math.sin(g * math.pi) * 0.35
    draw_hero(img, 180, 352 + sq * 4, s=3.0, expr=ex, look=(0, -0.8), tail_phase=t * 6, tail_amp=0.6, sweat=True,
              squash=sq, blink=blink(t, 0.5))
    if 0 < g < 1:
        # gulp ripple travelling down the neck
        nx = 180 - 14 * 3.0 * 0.85 - g * 30
        E(d, nx, 355, 5, 4, PEARL_SH, HERO_OUT)
    return img


# ================================================================ SHOT 14 – "Oh no... I'm the dinner." (46.00-48.30)
def shot_dinner(t):
    lt = t - 46.0
    img = chamber_base(t, 1)
    img = darken(img, 0.55, (30, 10, 20))
    draw_ant_front(img, 180, -70 + lt * 12, 5.0, base=QUEEN_BASE, mand=0.6 + 0.3 * math.sin(t * 5), ant=t * 2,
                   rim=GOLD, glare=True)
    d = ImageDraw.Draw(img, 'RGBA')
    draw_crumb(d, 180, 430, 38, seed=5)
    realize = t > 47.25
    ex = 'scared' if realize else 'defeated'
    draw_hero(img, 180, 364, s=3.0, expr=ex, mouth=mouth(t), look=(0, -0.7) if not realize else (0, 0.2),
              tail_phase=t * (5 if not realize else 18), tail_amp=0.5 if not realize else 1.0,
              curl=eo(seg(t, 47.25, 47.6)) * 1.0, tear=realize, blink=0 if realize else blink(t), sweat=True)
    return img


# ================================================================ SHOT 15 – the queen's dinner (48.30-51.30)
SNAP = 49.92


def shot_swallow(t):
    img = chamber_base(t, 1)
    d = ImageDraw.Draw(img, 'RGBA')
    chamber_crowd(img, t, 0)
    lean = eio(seg(t, 48.3, 49.6))
    snap = eo(seg(t, SNAP - 0.1, SNAP + 0.05))
    back = eio(seg(t, 50.5, 51.3))
    qx = 290 - 40 * lean - 70 * snap * (1 - back) + 0 * back
    dip = 4 * lean + 9 * snap * (1 - back)
    s = 2.4
    # hero tries one final escape before the snap
    esc = eo(seg(t, 49.15, SNAP - 0.1))
    hx_ = 128 - 40 * esc
    gone = t >= SNAP
    if not gone:
        E(d, 128, 474, 26, 4, (20, 10, 14, 150))
        draw_crumb(d, 128, 462, 12, seed=5)
        draw_hero(img, hx_, 445 - math.sin(esc * math.pi) * 14, s=1.3, face=-1 if esc > 0 else 1,
                  expr='panic', look=(1, -0.6) if esc == 0 else (-1, 0), tail_phase=t * 30, tail_amp=1.7, sweat=True,
                  squash=0.25 * math.sin(t * 30))
    q = queen_layer((W + 200, H), qx + 100, 470, s, t, face=-1, lit=1, head_dip=dip,
                    mand=0.8 if t < SNAP else 0.05)
    img.paste(q, (-100, 0), q)
    if SNAP - 0.06 < t < SNAP + 0.2:
        # pixel whoosh arcs
        for k in range(4):
            L(d, [(qx - 70 + k * 6, 400 + k * 8), (qx - 20 + k * 6, 470)], (255, 224, 162, 160), 1)
    # rapid silhouette transition
    if SNAP + 0.02 < t < SNAP + 0.3:
        a = np.zeros((H, W, 3), np.uint8)
        a[:] = hx('#792F3D')
        dither_blend(a, radial(H, W, 180, 380, 300) * 0.9, hx('#A76B36'))
        sil = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        chamber_crowd(sil, t, 0)
        sil.paste(q, (-100, 0), q)
        sil = silhouette(sil, col=(14, 6, 12), rim=GOLD)
        img = to_img(a)
        img.paste(sil, (0, 0), sil)
        dd = ImageDraw.Draw(img)
        P(dd, [(0, H), (0, 520), (80, 500), (140, 470), (260, 470), (320, 500), (W, 520), (W, H)], (14, 6, 12))
    return img


# ================================================================ SHOT 16 – worst abduction ever (51.30-54.80)
def shot_end(t):
    img = chamber_base(t, 1)
    d = ImageDraw.Draw(img, 'RGBA')
    q = queen_layer((W, H), 188, 466, 2.6, t, lit=1, mand=0.15)
    img.paste(q, (0, 0), q)
    chamber_crowd(img, t, march=1.0)
    dust(d, t, 30, seed=6, alpha=200)
    if t > 52.95:
        k = seg(t, 52.95, 53.25)
        txt = 'A FICTIONAL MICRO-ADVENTURE'
        tw = ptext_w(txt, 2)
        x = (W - tw) // 2
        y = 560
        if k > 0.2:
            ptext(d, x + 1, y + 1, txt, (20, 8, 14), 2)
            ptext(d, x, y, txt, (255, 224, 162), 2)
    return img


SHOTS = [
    (0.0, 3.2, shot_flight),
    (3.2, 7.9, shot_table),
    (7.9, 11.1, shot_weirder),
    (11.1, 14.5, shot_antline),
    (14.5, 17.35, shot_stare),
    (17.35, 20.6, shot_grab),
    (20.6, 22.5, shot_shout),
    (22.5, 27.6, shot_route),
    (27.6, 33.1, shot_colony),
    (33.1, 36.0, shot_tunnel),
    (36.0, 41.05, shot_chamber),
    (41.05, 44.1, shot_hhw),
    (44.1, 46.0, shot_gulp),
    (46.0, 48.3, shot_dinner),
    (48.3, 51.3, shot_swallow),
    (51.3, END + 0.1, shot_end),
]


def shake_off(t):
    dx = dy = 0
    for t0, n, amp in SHAKES:
        f = (t - t0) * FPS
        if 0 <= f < n:
            decay = 1 - f / n
            dx += int(round(amp * decay * math.sin(f * 2.7 + t0)))
            dy += int(round(amp * decay * math.cos(f * 3.3 + t0)))
    return dx, dy


def frame(t):
    for a, b, fn in SHOTS:
        if a <= t < b:
            img = fn(t)
            break
    dx, dy = shake_off(t)
    if dx or dy:
        arr = np.array(img)
        arr = np.roll(np.roll(arr, dy, 0), dx, 1)
        img = to_img(arr)
    return img


def init():
    env.init()
    env.WALL = env.build_wall()
    env.build_colony()
    env.TUNNEL = env.build_tunnel()
    env.CHAMBER = env.build_chamber()
