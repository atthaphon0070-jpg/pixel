"""BioPixel EP17 'The Great Escape' - scene renderers.

Every scene is a pure function of time t (seconds on the narration timeline)
returning (PIL.Image 360x640 RGB, [shake events]).
"""
import math
import numpy as np
from PIL import Image, ImageDraw
from core import *
import timeline as TL

# Narration envelope (0..1 per frame) is injected by render.py for lip-sync
ENV = None


def env_at(t):
    if ENV is None:
        return 0.6
    i = int(t * TL.FPS)
    return float(ENV[min(max(i, 0), len(ENV) - 1)])


def talk(t, windows):
    for a, b in windows:
        if a <= t <= b:
            e = env_at(t)
            # quantise the envelope into 3 mouth shapes, flap at syllable rate
            return 0.0 if e < 0.18 else (0.55 if e < 0.5 else 1.0)
    return 0.0


def hero_talk(t):
    return talk(t, TL.HERO_TALK)


def egg_talk(t):
    return talk(t, TL.EGG_TALK)


def poly_mask(pts):
    m = Image.new('L', (W, H), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.asarray(m, np.float32) / 255.0


def palmix(p1, p2, k):
    return [mix(a, b, k) for a, b in zip(p1, p2)]


def speed_lines(d, t, col, n=18, vx=0, vy=1, seed=3, length=40, alpha_skip=0):
    r = np.random.default_rng(seed)
    xs = r.uniform(0, W, n)
    ys = r.uniform(0, H, n)
    sp = r.uniform(600, 1100, n)
    for i in range(n):
        if alpha_skip and i % alpha_skip == 0:
            continue
        x = (xs[i] + vx * sp[i] * t) % W
        y = (ys[i] + vy * sp[i] * t) % (H + length) - length
        d.line([(x, y), (x - vx * length, y - vy * length)], fill=col, width=1)


SH = []   # shake events, registered per scene


# =====================================================================
# SCENE 01 - THE GREAT COLLISION (0.00 - 8.45)
# =====================================================================
F1 = Field(70, 11, (1, 2))
F1b = Field(30, 12, (2, 3))
SW1 = [  # (dx, dy, s, seed)
    (-70, 40, 10, 1.0), (60, 30, 10, 2.1), (-120, 120, 9, 3.3), (115, 110, 9, 4.2),
    (-30, 110, 10, 5.5), (35, 170, 9, 6.1), (-90, 220, 8, 7.4), (90, 230, 8, 8.8),
    (0, 260, 8, 9.9), (-140, 300, 7, 1.7), (140, 300, 7, 2.9), (-40, 340, 7, 3.1), (50, 360, 7, 4.6),
]
FAR1 = [(r * 37 % 360, (r * 91) % 640, 3 + r % 2, r * 0.7) for r in range(1, 22)]


def cam1(t):
    """Camera travel (px) during the opening rush; stops at the impact."""
    v = 210
    if t < TL.IMPACT_1:
        return v * t
    dt = t - TL.IMPACT_1
    return v * TL.IMPACT_1 + v * 0.12 * (1 - math.exp(-dt * 8))


def wall1_y(t):
    return cam1(t) - cam1(2.95) - 40


def s01(t):
    sh = [(TL.IMPACT_1, 6, 4), (4.70, 3, 2), (4.82, 3, 2)]
    if t >= 4.95:
        return s01_close(t), sh
    P = PAL['A']
    C = cam1(t)
    arr = vgrad([darker(P[0], 0.8), P[0], darker(P[1], 0.75)], 0, H)
    # caustic light shafts
    m = np.clip(0.5 + 0.5 * np.sin(XX * 0.035 + YY * 0.012 + C * 0.01), 0, 1) * np.clip(1 - YY / 520, 0, 1)
    light(arr, m, P[1], 4, 0.35)
    light(arr, radial(180, 120, 260), P[2], 4, 0.22)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F1.draw(d, C / 210.0, 0, 210 * 0.9, darker(P[1], 1.0), P[2], trail=10 if t < TL.IMPACT_1 else 0)
    # far swimmers (parallax layer)
    for (fx, fy, fs, sd) in FAR1:
        y = (fy + C * 0.35) % 700 - 30
        sperm(img, fx + 6 * math.sin(t * 2 + sd), y, 90, fs, t, seed=sd, tint=P[1], face=0)
    # the transparent wall (reservoir dome seen from inside)
    wy = wall1_y(t)
    bul = 0.0
    if t >= TL.IMPACT_1:
        dt = t - TL.IMPACT_1
        bul = 16 * math.exp(-5 * dt) * math.cos(17 * dt)
    if wy > -80:
        pts_top = []
        for x in range(-4, W + 8, 4):
            y = wy + 0.0016 * (x - 180) ** 2 - bul * math.exp(-((x - 180) / 32) ** 2)
            for bx, bt in ((120, 4.70), (240, 4.82)):
                if t > bt:
                    dt = t - bt
                    y -= 7 * math.exp(-6 * dt) * math.cos(18 * dt) * math.exp(-((x - bx) / 22) ** 2)
            pts_top.append((x, y))
        beyond = poly_mask([(-4, -10), (W + 8, -10)] + pts_top[::-1])
        a2 = to_arr(img)
        light(a2, beyond, darker(P[0], 0.6), 4, 0.55)
        # subtle refraction tint band below the membrane
        band = poly_mask(pts_top + [(x, y + 14) for x, y in pts_top[::-1]])
        light(a2, band, P[2], 4, 0.22)
        img = to_img(a2)
        d = ImageDraw.Draw(img)
        d.line(pts_top, fill=P[2], width=3)
        d.line([(x, y + 3) for x, y in pts_top], fill=P[1], width=1)
        for k, (x, y) in enumerate(pts_top):
            if 20 < x < 140 and k % 2 == 0:
                d.point((x, y - 2), fill=P[3])
        for i in range(3):   # specular glints
            gx = 60 + i * 110 + 10 * math.sin(t * 2 + i)
            gy = wy + 0.0016 * (gx - 180) ** 2 + 6
            d.line([(gx - 8, gy + 2), (gx + 8, gy - 2)], fill=P[3], width=1)
    # supporting swimmers
    for i, (dx, dy, s, sd) in enumerate(SW1):
        x = 180 + dx + 8 * math.sin(t * 2.1 + sd)
        y = 420 + dy + 6 * math.sin(t * 3 + sd)
        expr, sq = 'happy', 0
        if i in (0, 1):     # the two side swimmers who also bonk
            bt = 4.70 if i == 0 else 4.82
            tx = 120 if i == 0 else 240
            if t > 4.2:
                k = eout(seg(t, 4.2, bt))
                x = x + (tx - x) * k
                y0 = 420 + dy
                yc = wy + 0.0016 * (tx - 180) ** 2 + s
                y = y0 + (yc - y0) * ein(seg(t, 4.2, bt))
                if t > bt:
                    y = yc + 10 * eout(seg(t, bt, bt + 0.3))
                    expr = 'squash' if t < bt + 0.35 else 'dizzy'
                    sq = max(0, 1 - (t - bt) * 3)
                else:
                    expr = 'shock'
        elif t > TL.IMPACT_1:
            expr = 'shock' if (i % 3) else 'joy'
        sperm(img, x, y, 90, s, t, expr=expr, seed=sd, squash=sq, look=(0, -1))
    # hero
    hx_, hy = 180, 400 + 5 * math.sin(t * 3)
    expr, sq, ang = 'happy', 0.0, 90
    contact = wy + 15 - 1
    if t < 3.55:
        expr = 'happy' if t < 2.5 else 'smug'
    elif t < 3.9:
        hy = 400 + 14 * ease(seg(t, 3.55, 3.9))
        expr = 'smug'
    elif t < TL.IMPACT_1:
        k = ein(seg(t, 3.9, TL.IMPACT_1))
        hy = 414 + (contact - 414) * k
        expr = 'determined'
        for j in range(6):
            yy = hy + 30 + j * 14
            d.line([(hx_ - 12 + j * 5 % 24, yy), (hx_ - 12 + j * 5 % 24, yy + 10 + 8 * k)], fill=P[3], width=1)
    else:
        dt = t - TL.IMPACT_1
        hy = contact - bul * 0.6 + 22 * eout(seg(t, TL.IMPACT_1 + 0.08, TL.IMPACT_1 + 0.45))
        sq = max(0.0, 1 - dt * 2.4)
        expr = 'squash'
        if dt < 0.25:
            r = 10 + dt * 90
            star_burst(d, hx_, contact - 14, r, P[3], 8, dt * 3)
            for j in range(5):
                a = j * 1.25 + 0.4
                pixel_star(d, hx_ + math.cos(a) * r * 1.1, contact - 14 + math.sin(a) * r * 0.6, 2, P[2])
    sperm(img, hx_, hy, ang, 15, t, expr=expr, squash=sq, seed=0.0, look=(0, -1))
    return img, sh


def s01_close(t):
    P = PAL['A']
    arr = vgrad([darker(P[0], 0.85), P[0], darker(P[1], 0.7)], 0, H)
    light(arr, radial(180, 160, 300), P[1], 4, 0.4)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F1b.draw(d, t * 0.2, 6, 10, P[1], darker(P[1], 0.8))
    # background swimmers bumping the wall
    for bx, bt, s, sd in ((70, 5.30, 11, 1.2), (295, 5.80, 10, 2.6), (40, 6.9, 9, 3.3)):
        k = seg(t, bt - 0.5, bt)
        y = 520 - (520 - 262 - s) * ein(k)
        sq, ex = 0, 'happy'
        if t > bt:
            y = 262 + s + 16 * eout(seg(t, bt, bt + 0.4))
            sq = max(0, 1 - (t - bt) * 3)
            ex = 'squash' if t < bt + 0.4 else 'dizzy'
        sperm(img, bx, y, 90, s, t, expr=ex, squash=sq, seed=sd, tint=P[1])
        if bt < t < bt + 0.2:
            star_burst(d, bx, 255, 8 + (t - bt) * 60, P[3], 6)
    # membrane, pressed by the hero's face
    press = 0.0
    if t < 6.38:
        press = 10 + 2 * math.sin(t * 20) * math.exp(-(t - 4.95) * 4)
    else:
        dt = t - 6.38
        press = 10 * math.exp(-6 * dt) * math.cos(14 * dt)
    pts = []
    for x in range(-4, W + 8, 4):
        y = 250 + 0.0009 * (x - 180) ** 2 - press * math.exp(-((x - 180) / 44) ** 2)
        for bx, bt in ((70, 5.30), (295, 5.80), (40, 6.9)):
            if t > bt:
                dt = t - bt
                y -= 6 * math.exp(-6 * dt) * math.cos(16 * dt) * math.exp(-((x - bx) / 20) ** 2)
        pts.append((x, y))
    a2 = to_arr(img)
    light(a2, poly_mask([(-4, -10), (W + 8, -10)] + pts[::-1]), darker(P[0], 0.55), 4, 0.6)
    light(a2, poly_mask(pts + [(x, y + 26) for x, y in pts[::-1]]), P[2], 4, 0.2)
    img = to_img(a2)
    d = ImageDraw.Draw(img)
    d.line(pts, fill=P[2], width=4)
    d.line([(x, y + 4) for x, y in pts], fill=P[1], width=2)
    for i in range(4):
        gx = 40 + i * 90
        gy = 250 + 0.0009 * (gx - 180) ** 2 + 10
        d.line([(gx - 12, gy + 3), (gx + 12, gy - 3)], fill=P[3], width=2)
    # hero close-up
    s = 40
    if t < 6.38:
        sq = 0.75
        hy = 250 - press + s * (1 - 0.32 * sq) + 1 + (t - 4.95) * 5
        expr, look = 'squash', (0, -1)
    else:
        k = eout(seg(t, 6.38, 6.75))
        sq = 0.75 * (1 - k)
        hy = (250 + s * 0.76 + 8) + 70 * k
        expr = 'dizzy' if t < 6.70 else ('shock' if t < 7.40 else 'angry')
        look = (0, -1)
    tl = hero_talk(t)
    ang = 90 + (6 * math.sin(t * 9) if 7.45 < t < 8.45 else 0)
    sperm(img, 180, hy, ang, s, t, expr=expr, squash=sq, talk=tl, look=look,
          tail_amp=1.8 if t > 7.45 else 1.0, blink=False)
    d = ImageDraw.Draw(img)
    # bump on the head + dizzy stars
    if t > 6.38:
        top = hy - s * 0.8 * (1 + 0.3 * sq) - 2
        bump = min(1, (t - 6.38) * 5) * 7
        disc(d, 180 + 10, top + 4, bump, hx('#F2B3BE'), OUT)
        if t < 7.3:
            for j in range(3):
                a = t * 7 + j * 2.1
                pixel_star(d, 180 + math.cos(a) * 46, top - 4 + math.sin(a) * 12, 3, hx('#FFE5AB'))
    if 6.70 < t < 6.95:
        star_burst(d, 180, hy, 70 + (t - 6.7) * 100, P[3], 12, 0.2)
    return img


# =====================================================================
# SCENE 02 - THE TRANSPARENT PRISON REVEAL (8.45 - 10.55)
# =====================================================================
def condom_shape():
    """Neutral product-diagram outline (diagram coords, tip at top)."""
    pts = []
    # rim (bottom) left -> up the left side -> dome -> reservoir -> down right
    for y in range(470, 200, -10):
        w = 46 + 6 * (y - 200) / 270
        pts.append((180 - w, y))
    for a in range(180, 90, -6):          # dome left half (to neck)
        r = math.radians(a)
        x, y = 180 + 46 * math.cos(r), 200 - 46 * math.sin(r)
        if x > 180 - 9:
            break
        pts.append((x, y))
    neck = [(171, 160), (171, 152)]
    tip = []
    for a in range(220, -41, -12):
        r = math.radians(a)
        tip.append((180 + 13 * math.cos(r), 140 - 13 * math.sin(r)))
    right = [(2 * 180 - x, y) for x, y in pts[::-1]]
    return pts + neck + tip + [(189, 152), (189, 160)] + right


CONDOM = condom_shape()
RNG2 = np.random.default_rng(5)
DOTS2 = [(180 + RNG2.uniform(-9, 9), 140 + RNG2.uniform(-8, 9)) for _ in range(26)] + \
        [(180 + RNG2.uniform(-30, 30), 175 + RNG2.uniform(-12, 20)) for _ in range(14)]


def draw_condom(img, tf, z, t, P, fill_k=0.22, gap=None, dots=True, hero=True, outline_w=2):
    pts = [tf(x, y) for x, y in CONDOM]
    arr = to_arr(img)
    light(arr, poly_mask(pts), P[2], 4, fill_k)
    # pale fluid in the reservoir tip only (neutral, non-graphic)
    res = [tf(180 + 12 * math.cos(a / 10), 140 + 12 * math.sin(a / 10)) for a in range(63)]
    light(arr, poly_mask(res), P[3], 4, 0.30)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    if gap is None:
        d.line(pts + [pts[0]], fill=P[2], width=outline_w)
    else:
        d.line(pts, fill=P[2], width=outline_w)
    # highlight streak on the left of the body
    d.line([tf(142, 440), tf(140, 230)], fill=P[3], width=max(1, int(z)))
    # rolled rim
    rx, ry = 64 * z, 12 * z
    cx, cy = tf(180, 470)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=P[2], width=max(3, int(5 * z)))
    d.arc([cx - rx + 2, cy - ry + 1, cx + rx - 2, cy + ry - 1], 190, 350, fill=P[3], width=1)
    if dots:
        for i, (x, y) in enumerate(DOTS2):
            X, Y = tf(x + 1.5 * math.sin(t * 3 + i), y + 1.5 * math.cos(t * 2.6 + i))
            if z > 3:
                sperm(img, X, Y, 90 + 40 * math.sin(i), 0.26 * z, t, seed=i, face=1 if z > 5 else 0)
            else:
                d.point((X, Y), fill=P[3])
        if hero:
            X, Y = tf(180, 136)
            if z > 3:
                sperm(img, X, Y, 90, 0.42 * z, t, expr='annoyed', look=(0, -1))
    return img


def s02(t):
    P = PAL['A']
    arr = np.zeros((H, W, 3), np.float32) + np.array(P[0], np.float32)
    img = to_img(arr)
    if t < 10.26:
        z = 1 + 9 * (1 - eout(seg(t, 8.45, 9.55)))
        ys = 140 + 200 * (1 - eout(seg(t, 8.45, 9.55)))
    else:
        k = ein(seg(t, 10.26, 10.55))
        z = 1 + 13 * k
        ys = 140 + 120 * k

    def tf(x, y):
        return (180 + (x - 180) * z, ys + (y - 140) * z + 60)

    d = ImageDraw.Draw(img)
    # blueprint grid
    g = 24 * z
    while g > 60:
        g /= 2
    ox, oy = tf(180, 140)
    gc = mix(P[0], P[1], 0.28)
    x0 = ox % g
    for i in range(int(W / g) + 2):
        d.line([(x0 + i * g, 0), (x0 + i * g, H)], fill=gc)
    y0 = oy % g
    for i in range(int(H / g) + 2):
        d.line([(0, y0 + i * g), (W, y0 + i * g)], fill=gc)
    img = draw_condom(img, tf, z, t, P)
    d = ImageDraw.Draw(img)
    if t > 8.45:
        # "you are here" marker + label
        X, Y = tf(180, 140)
        r = 16 + 3 * math.sin(t * 10)
        d.ellipse([X - r, Y - r, X + r, Y + r], outline=hx('#FFE5AB'), width=2)
        ptext(d, (X + 22, Y - 6), 'HERE', 9, hx('#FFE5AB'), 'lm')
    if 9.60 < t < 10.30:
        lx, ly = tf(236, 330)
        d.line([tf(229, 330), (lx + 24, ly - 30), (lx + 54, ly - 30)], fill=P[3], width=1)
        label(d, lx + 36, ly - 44, 'CONDOM', t, 9.62, 16, P[3])
        label(d, lx + 36, ly - 18, 'BARRIER', t, 9.80, 9, P[2])
    return img, []


# =====================================================================
# SCENE 03 - THE TERRIBLE ESCAPE PLAN (10.55 - 15.95)
# =====================================================================
DC, DR = (180, 318), 165
BYST = [(110, 420, 10, 1.3), (152, 442, 9, 2.4), (206, 440, 10, 3.5), (250, 418, 9, 4.6), (180, 462, 8, 5.7)]
F3 = Field(40, 21, (1, 2))


def dome_pts(t, bumps, wob=0.0, gap=None, R=DR, c=DC):
    pts = []
    n = 120
    for i in range(n + 1):
        th = 2 * math.pi * i / n
        r = R + wob * math.sin(3 * th + t * 18) + 2 * math.sin(5 * th + t * 2)
        for (thc, t0, amp) in bumps:
            if t >= t0:
                dt = t - t0
                dth = math.atan2(math.sin(th - thc), math.cos(th - thc))
                r += amp * math.exp(-4.5 * dt) * math.cos(15 * dt) * math.exp(-(dth / 0.22) ** 2)
        if gap is not None:
            gc, gw = gap
            dth = math.atan2(math.sin(th - gc), math.cos(th - gc))
            if abs(dth) < gw:
                pts.append(None)
                continue
        pts.append((c[0] + r * math.cos(th), c[1] - r * math.sin(th)))
    return pts


def dome_bg(t, P, bumps, wob=0.0, gap=None, outside_motion=0.0):
    arr = vgrad([darker(P[0], 0.55), darker(P[0], 0.75)], 0, H)
    if outside_motion:
        m = np.clip(np.sin((XX + YY) * 0.03 - t * 9), 0, 1)
        light(arr, m, darker(P[0], 0.35), 3, outside_motion)
    pts = dome_pts(t, bumps, wob, gap)
    full = [p for p in dome_pts(t, bumps, wob) if p]
    inside = poly_mask(full)
    inner = vgrad([P[0], mix(P[0], P[1], 0.6)], 100, 560)
    arr = arr * (1 - inside[..., None]) + inner * inside[..., None]
    light(arr, inside * radial(150, 260, 260), P[1], 4, 0.45)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F3.draw(d, t, 3, -4, mix(P[1], P[2], 0.4))
    # membrane
    runs, cur = [], []
    for p in pts:
        if p is None:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(p)
    if cur:
        runs.append(cur)
    for r in runs:
        if len(r) > 1:
            d.line(r, fill=P[2], width=4)
            d.line([(x + (DC[0] - x) * 0.03, y + (DC[1] - y) * 0.03) for x, y in r], fill=P[1], width=1)
    # specular arc
    d.arc([DC[0] - DR + 14, DC[1] - DR + 14, DC[0] + DR - 14, DC[1] + DR - 14], 200, 245, fill=P[3], width=3)
    d.arc([DC[0] - DR + 22, DC[1] - DR + 22, DC[0] + DR - 22, DC[1] + DR - 22], 212, 230, fill=P[3], width=1)
    return img, runs


def hero_path3(t):
    """Returns x, y, ang, expr, squash for the three failed escape attempts."""
    s = 13
    if t < 11.10:
        lk = -1 if t > 10.85 else 0
        return 180, DC[1] + 3 * math.sin(t * 4), 90 if lk == 0 else 150, 'determined', 0
    if t < TL.BONK_L:
        k = ein(seg(t, 11.10, TL.BONK_L))
        return 180 - (180 - (DC[0] - DR + s)) * k, DC[1], 180, 'determined', 0
    if t < 11.72:
        dt = t - TL.BONK_L
        return DC[0] - DR + s + 30 * eout(dt / 0.17), DC[1], 180, 'squash', max(0, 1 - dt * 6)
    if t < TL.BONK_R:
        k = ein(seg(t, 11.72, TL.BONK_R))
        x0 = DC[0] - DR + s + 30
        return x0 + ((DC[0] + DR - s) - x0) * k, DC[1], 0, 'angry', 0
    if t < 12.40:
        dt = t - TL.BONK_R
        return DC[0] + DR - s - 30 * eout(dt / 0.2), DC[1], 0, 'squash', max(0, 1 - dt * 6)
    if t < 12.75:
        k = ease(seg(t, 12.40, 12.75))
        x0 = DC[0] + DR - s - 30
        return x0 + (180 - x0) * k, DC[1] - 20 * k, 90, 'angry', 0
    if t < TL.BONK_U:
        k = ein(seg(t, 12.75, TL.BONK_U))
        return 180, DC[1] - 20 - (DC[1] - 20 - (DC[1] - DR + s)) * k, 90, 'determined', 0
    dt = t - TL.BONK_U
    y = DC[1] - DR + s + 120 * eout(seg(t, TL.BONK_U + 0.1, 14.1))
    return 180 + 6 * math.sin(dt * 5), y, 90 - 160 * eout(seg(t, TL.BONK_U + 0.2, 14.0)), 'squash' if dt < 0.3 else 'dizzy', max(0, 1 - dt * 3)


def s03(t):
    sh = [(TL.BONK_L, 4, 3), (TL.BONK_R, 4, 3), (TL.BONK_U, 7, 5)]
    if t >= 14.10:
        return s03_prison(t), sh
    P = PAL['A']
    bumps = [(math.pi, TL.BONK_L, -14), (0.0, TL.BONK_R, -14), (math.pi / 2, TL.BONK_U, -20)]
    # negative amp means pushed outward... we want outward bulge: r increases
    bumps = [(a, b, -c) for a, b, c in bumps]
    img, _ = dome_bg(t, P, bumps)
    d = ImageDraw.Draw(img)
    hxp, hyp, ang, expr, sq = hero_path3(t)
    for i, (bx, by, s, sd) in enumerate(BYST):
        look = (hxp - bx, hyp - by)
        ex = 'happy'
        for bt in (TL.BONK_L, TL.BONK_R):
            if bt < t < bt + 0.35:
                ex = 'shock'
        if t > TL.BONK_U:
            ex = 'joy' if i % 2 == 0 else 'smug'
        sperm(img, bx + 3 * math.sin(t * 2 + sd), by + 2 * math.sin(t * 3 + sd), 90, s, t, expr=ex, seed=sd, look=look)
    # motion streaks during dashes
    if 11.1 < t < TL.BONK_L or 11.72 < t < TL.BONK_R:
        sgn = -1 if t < TL.BONK_L else 1
        for j in range(4):
            d.line([(hxp - sgn * (18 + j * 7), hyp - 8 + j * 5), (hxp - sgn * (40 + j * 9), hyp - 8 + j * 5)], fill=P[3])
    sperm(img, hxp, hyp, ang, 13, t, expr=expr, squash=sq, look=(math.cos(math.radians(ang)), -math.sin(math.radians(ang))))
    d = ImageDraw.Draw(img)
    for bt, (bx, by) in ((TL.BONK_L, (DC[0] - DR, DC[1])), (TL.BONK_R, (DC[0] + DR, DC[1])), (TL.BONK_U, (180, DC[1] - DR))):
        if bt < t < bt + 0.22:
            star_burst(d, bx, by, 8 + (t - bt) * 80, P[3], 7, 0.3)
    if t > TL.BONK_U + 0.25:
        for j in range(3):
            a = t * 6 + j * 2.1
            pixel_star(d, hxp + math.cos(a) * 18, hyp - 18 + math.sin(a) * 5, 2, hx('#FFE5AB'))
    return img, sh


def s03_prison(t):
    P = PAL['A']
    arr = vgrad([darker(P[0], 0.8), P[0], mix(P[0], P[1], 0.5)], 0, H)
    light(arr, radial(180, 300, 280), P[1], 4, 0.4)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    # curved membrane behind with vertical "prison bar" reflections
    cy = 900
    for i in range(9):
        x = 52 + i * 32
        top = cy - math.sqrt(max(0, 760 ** 2 - (x - 180) ** 2))
        d.line([(x, top + 10), (x, 470)], fill=mix(P[1], P[2], 0.7), width=4)
        d.line([(x - 1, top + 10), (x - 1, 470)], fill=P[3], width=1)
    d.arc([180 - 760, cy - 760, 180 + 760, cy + 760], 235, 305, fill=P[2], width=5)
    for i, (bx, by, s, sd) in enumerate(((70, 545, 12, 1.0), (295, 555, 12, 2.0))):
        sperm(img, bx, by, 90, s, t, expr='smug' if i else 'joy', seed=sd, look=(180 - bx, -40))
    tl = hero_talk(t)
    sperm(img, 180, 420 + 3 * math.sin(t * 2), 72, 36, t, expr='annoyed', talk=tl, look=(0.4, 1), tail_amp=0.4)
    return img


# =====================================================================
# SCENE 04 - THE ACCIDENTAL TEAR (15.95 - 22.40)
# =====================================================================
GAP_TH = math.radians(68)


def s04(t):
    sh = [(TL.RUMBLE, 10, 4), (TL.TEAR, 8, 4), (TL.EXIT, 5, 3)]
    if t >= 20.55:
        return s04_free(t), sh
    k = ease(seg(t, 16.0, 17.2))
    P = palmix(PAL['A'], PAL['B'], k * 0.75)
    wob = 6 * math.exp(-(t - 16.0) * 1.5) if t > 16.0 else 0
    gap = None
    if t >= TL.TEAR:
        gw = 0.04 + 0.20 * eout(seg(t, TL.TEAR, TL.TEAR + 0.7))
        gap = (GAP_TH, gw)
    img, runs = dome_bg(t, P, [], wob, gap, outside_motion=0.6 * clamp((t - 16.0) * 2) * (1 - seg(t, 18.4, 19.0)))
    d = ImageDraw.Draw(img)
    gx, gy = DC[0] + DR * math.cos(GAP_TH), DC[1] - DR * math.sin(GAP_TH)
    if gap is not None:
        arr = to_arr(img)
        # warm light pouring through the opening
        ang = math.atan2(gy - DC[1], gx - DC[0])
        ddx, ddy = XX - gx, YY - gy
        proj = -(ddx * math.cos(ang) + ddy * math.sin(ang))
        perp = np.abs(-ddx * math.sin(ang) + ddy * math.cos(ang))
        cone = np.clip(1 - perp / (12 + proj * 0.45), 0, 1) * np.clip(1 - proj / 260, 0, 1) * (proj > 0)
        light(arr, cone, PAL['B'][2], 4, 0.55 * seg(t, TL.TEAR, TL.TEAR + 0.4))
        light(arr, radial(gx, gy, 40), PAL['B'][3], 4, 0.7)
        img = to_img(arr)
        d = ImageDraw.Draw(img)
        # flapping membrane edges at the opening (curling outward)
        for r in runs:
            for end in (r[0], r[-1]):
                ex, ey = end
                ox, oy = ex - DC[0], ey - DC[1]
                L = math.hypot(ox, oy)
                fl = 10 + 4 * math.sin(t * 22 + ex)
                d.line([end, (ex + ox / L * fl + 3 * math.sin(t * 30), ey + oy / L * fl)], fill=P[2], width=3)
    # current streaks toward opening
    cur = seg(t, TL.CURRENT, TL.CURRENT + 0.4)
    if cur > 0:
        rng = np.random.default_rng(7)
        for i in range(34):
            a0 = rng.uniform(0, 6.28)
            r0 = rng.uniform(30, 160)
            ph = (t * 1.6 + rng.uniform(0, 1)) % 1.0
            sx, sy = DC[0] + r0 * math.cos(a0), DC[1] + r0 * math.sin(a0)
            px_, py_ = sx + (gx - sx) * ph ** 1.6, sy + (gy - sy) * ph ** 1.6
            qx, qy = sx + (gx - sx) * max(0, ph - 0.12) ** 1.6, sy + (gy - sy) * max(0, ph - 0.12) ** 1.6
            d.line([(qx, qy), (px_, py_)], fill=P[3] if i % 3 == 0 else P[2], width=1)
    # bystanders, then dragged by the current
    for i, (bx, by, s, sd) in enumerate(BYST):
        kk = ein(seg(t, TL.CURRENT + 0.2 + i * 0.25, TL.CURRENT + 1.6 + i * 0.25))
        x, y = bx + (gx - bx) * kk, by + (gy - by) * kk
        if kk > 0.97:
            continue
        ex = 'shock' if t > 16.0 else 'happy'
        if t > TL.CURRENT:
            ex = 'panic'
        sperm(img, x + 2 * math.sin(t * 20 + i) * (t > 16), y, 90 + 400 * kk, s, t, expr=ex, seed=sd, look=(gx - x, gy - y))
    # hero
    hxp, hyp = 180, DC[1]
    ang, expr = 90, 'shock'
    if t < 16.0:
        expr = 'tired'
    elif t < TL.TEAR:
        hxp += 3 * math.sin(t * 30) * (t < 16.4)
        ang = 90 + 20 * math.sin(t * 4)
    else:
        expr = 'shock'
        ang = 90 + 30 * math.sin(t * 2)
    look = (gx - hxp, gy - hyp) if t > TL.TEAR + 0.2 else (math.sin(t * 3), -0.3)
    if t > TL.CURRENT:
        kk = ein(seg(t, TL.CURRENT + 0.1, TL.EXIT))
        hxp, hyp = 180 + (gx + 20 - 180) * kk, DC[1] + (gy - 20 - DC[1]) * kk
        ang = 90 + 900 * kk ** 1.5
        expr = 'panic'
    sperm(img, hxp, hyp, ang, 14, t, expr=expr, look=look)
    d = ImageDraw.Draw(img)
    if TL.TEAR < t < TL.TEAR + 0.9:
        for j in range(5):
            a = j * 1.2 + t * 3
            pixel_star(d, gx + math.cos(a) * 18, gy + math.sin(a) * 18, 2, PAL['B'][3])
    if 16.0 < t < 17.0:
        ptext(d, (hxp + 22, hyp - 34), '!', 18, PAL['B'][3], 'mm')
    return img, sh


F4 = Field(60, 31, (1, 3))


def s04_free(t):
    P = PAL['B']
    arr = vgrad([P[0], mix(P[0], P[1], 0.55), P[1]], -100, H + 120)
    # sunburst rays (rotating, dithered)
    a = np.arctan2(YY - 300, XX - 180)
    rays = (np.sin(a * 10 + t * 1.5) > 0.35).astype(np.float32) * radial(180, 300, 420)
    light(arr, rays, P[2], 3, 0.55 if t > TL.FREEDOM else 0.3)
    light(arr, radial(180, 300, 200), P[3], 4, 0.45)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F4.draw(d, t, -60, 520, P[3], P[2], trail=16)
    speed_lines(d, t, P[3], 16, 0, 1, seed=9, length=50)
    if t < TL.FREEDOM:
        k = eout(seg(t, 20.55, 21.2))
        s = 14 + 14 * k
        x, y = 120 + 60 * k, 560 - 230 * k
        ang = 90 + 360 * (1 - k)
        expr = 'shock'
    else:
        k = seg(t, TL.FREEDOM, 22.4)
        s = 30 + 4 * eout(k)
        x, y = 180 + 4 * math.sin(t * 6), 330 - 10 * k
        ang = 90 + 8 * math.sin(t * 10)
        expr = 'joy'
        for j in range(10):
            aa = j * 0.628 + t * 1.2
            rr = 90 + 30 * math.sin(t * 5 + j)
            pixel_star(d, x + math.cos(aa) * rr, y + math.sin(aa) * rr, 2 + (j % 2), P[3] if j % 2 else P[2])
    sperm(img, x, y, ang, s, t, expr=expr, talk=hero_talk(t), tail_amp=1.6, light_col=P[2])
    return img


# =====================================================================
# SCENE 05 - FEMALE REPRODUCTIVE ANATOMY (22.40 - 24.95)
# =====================================================================
def body_silhouette():
    """Neutral adult female mannequin silhouette (diagram coords)."""
    L = [(180, 40), (162, 45), (152, 62), (151, 86), (158, 104), (168, 114), (168, 128), (150, 136),
         (122, 146), (112, 168), (106, 214), (100, 262), (96, 312), (94, 352), (104, 356), (110, 316),
         (114, 270), (120, 226), (126, 250), (124, 290), (118, 340), (118, 400), (130, 470),
         (138, 560), (142, 650), (174, 650), (176, 560), (178, 420)]
    R = [(360 - x, y) for x, y in L[::-1]]
    return L + R


SIL = body_silhouette()


def uterus_pts():
    pts = []
    for a in range(180, -1, -10):
        r = math.radians(a)
        pts.append((180 + 28 * math.cos(r), 308 - 12 * math.sin(r)))
    pts += [(206, 318), (196, 336), (189, 342), (188, 354)]
    pts += [(172, 354), (171, 342), (164, 336), (154, 318)]
    return pts


TUBE_L = [(156, 304), (144, 297), (130, 294), (118, 297), (109, 305), (104, 316)]
TUBE_R = [(360 - x, y) for x, y in TUBE_L]
ROUTE = [(180, 392), (180, 372), (180, 350), (180, 330), (196, 306), (214, 298), (230, 295), (244, 300)]


def draw_repro(img, tf, z, t, P, labels_t0=None, minimal=False):
    d = ImageDraw.Draw(img)
    lw = max(1, int(round(z * 1.2)))
    # vagina (canal)
    can = [tf(172, 354), tf(188, 354), tf(191, 394), tf(169, 394)]
    d.polygon(can, fill=P[1], outline=P[0])
    d.line([tf(180, 356), tf(180, 392)], fill=darker(P[1], 0.7), width=max(1, int(z * 0.8)))
    # tubes
    for tube in (TUBE_L, TUBE_R):
        pts = [tf(x, y) for x, y in tube]
        d.line(pts, fill=P[0], width=max(2, int(z * 5)))
        d.line(pts, fill=P[2], width=max(1, int(z * 3)))
        ex, ey = pts[-1]
        for j in range(4):   # fimbriae
            a = math.radians(70 + j * 25) + 0.2 * math.sin(t * 3 + j)
            d.line([(ex, ey), (ex + math.cos(a) * z * 7 * (1 if tube is TUBE_R else -1), ey + math.sin(a) * z * 6)], fill=P[2], width=max(1, int(z)))
    # ovaries
    for ox in (116, 244):
        X, Y = tf(ox, 326)
        d.ellipse([X - 9 * z, Y - 6 * z, X + 9 * z, Y + 6 * z], fill=P[3], outline=P[0], width=lw)
    # uterus
    up = [tf(x, y) for x, y in uterus_pts()]
    d.polygon(up, fill=P[2], outline=P[0])
    d.line(up + [up[0]], fill=P[0], width=lw)
    cav = [tf(166, 308), tf(194, 308), tf(182, 336), tf(178, 336)]
    d.polygon(cav, fill=P[1])
    # cervix band
    d.rectangle([*tf(171, 342), *tf(189, 354)], fill=darker(P[2], 0.85), outline=P[0])
    if not minimal:
        # dotted route (possible path, not a choice)
        rp = [tf(x, y) for x, y in ROUTE]
        for i in range(len(rp) - 1):
            x0, y0 = rp[i]
            x1, y1 = rp[i + 1]
            L = math.hypot(x1 - x0, y1 - y0)
            for k in range(0, int(L), max(4, int(3 * z))):
                if (k // max(4, int(3 * z))) % 2 == 0:
                    d.point((x0 + (x1 - x0) * k / L, y0 + (y1 - y0) * k / L), fill=hx('#FFF3C5'))


def route_marker(d, X, Y, t, col=hx('#FFE5AB'), r=4):
    rr = r + 2 * math.sin(t * 9)
    d.ellipse([X - rr - 3, Y - rr - 3, X + rr + 3, Y + rr + 3], outline=col, width=1)
    d.ellipse([X - r, Y - r, X + r, Y + r], fill=col, outline=OUT)


def s05(t):
    P = PAL['D']
    z1 = 1 + 1.0 * ease(seg(t, 22.85, 23.35))
    cxw, cyw = 180, 320 + 25 * ease(seg(t, 22.85, 23.35))
    if t > 24.55:
        k = ein(seg(t, 24.55, 24.95))
        z1 = 2.0 + 22 * k
        cxw, cyw = 180 + (180 - 180) * k, 345 + (348 - 345) * k

    def tf(x, y):
        return ((x - cxw) * z1 + 180, (y - cyw) * z1 + 300)

    arr = vgrad([darker(P[0], 0.45), darker(P[0], 0.7)], 0, H)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for i in range(0, W, 24):
        d.line([(i, 0), (i, H)], fill=darker(P[0], 0.8))
    for j in range(0, H, 24):
        d.line([(0, j), (W, j)], fill=darker(P[0], 0.8))
    sil = [tf(x, y) for x, y in SIL]
    hc = tf(180, 70)
    hr = 30 * z1
    scol = mix(darker(P[0], 0.9), P[1], 0.35)
    d.ellipse([hc[0] - hr, hc[1] - hr * 1.1, hc[0] + hr, hc[1] + hr * 1.1], fill=scol)
    d.polygon(sil, fill=scol)
    d.line(sil, fill=mix(P[1], P[3], 0.3), width=1)
    d.ellipse([hc[0] - hr, hc[1] - hr * 1.1, hc[0] + hr, hc[1] + hr * 1.1], outline=mix(P[1], P[3], 0.3))
    draw_repro(img, tf, z1, t, P)
    d = ImageDraw.Draw(img)
    if t < 24.6:
        X, Y = tf(180, 386)
        route_marker(d, X, Y, t)
        labs = [('UTERUS', (170, 312), (80, 176), 23.15), ('FALLOPIAN TUBE', (236, 296), (282, 168), 23.45),
                ('OVARY', (116, 330), (56, 334), 23.75), ('CERVIX', (189, 348), (300, 340), 24.05),
                ('VAGINA', (172, 380), (74, 420), 22.85)]
        for name, anchor, pos, t0 in labs:
            if t >= t0 and z1 > 1.9:
                ax, ay = tf(*anchor)
                d.line([(ax, ay), pos], fill=hx('#FFF3C5'), width=1)
                label(d, pos[0], pos[1] - 8 if pos[1] < ay else pos[1] + 8, name, t, t0, 11, hx('#FFF3C5'))
        if t < 23.0:
            label(d, 180, 90, 'FEMALE REPRODUCTIVE TRACT', t, 22.72, 12, hx('#FFF3C5'))
    if t > 24.6:
        img = dither_paste(img, to_img(vgrad(PAL['C'][:2], 0, H)), seg(t, 24.75, 24.95))
    return img, []


# =====================================================================
# SCENE 06 - THE BIOLOGICAL OBSTACLE COURSE (24.95 - 29.70)
# =====================================================================
def minimap(img, t, prog):
    """Small anatomical route insert (top-right)."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 262, 70, 352, 168
    d.rectangle([x0, y0, x1, y1], fill=hx('#22162A'), outline=hx('#F4C0A5'))
    P = PAL['D']

    def tf(x, y):
        return (307 + (x - 180) * 0.62, 112 + (y - 330) * 0.62)

    draw_repro(img, tf, 0.62, t, P, minimal=True)
    # marker along the route
    L = [0]
    for i in range(1, len(ROUTE)):
        L.append(L[-1] + math.hypot(ROUTE[i][0] - ROUTE[i - 1][0], ROUTE[i][1] - ROUTE[i - 1][1]))
    s = prog * L[-1]
    for i in range(1, len(ROUTE)):
        if s <= L[i] or i == len(ROUTE) - 1:
            k = clamp((s - L[i - 1]) / (L[i] - L[i - 1]))
            X = ROUTE[i - 1][0] + (ROUTE[i][0] - ROUTE[i - 1][0]) * k
            Y = ROUTE[i - 1][1] + (ROUTE[i][1] - ROUTE[i - 1][1]) * k
            break
    route_marker(d, *tf(X, Y), t, r=2)
    # time-lapse clock
    cx, cy = 272, 158
    d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=hx('#FFF3C5'), outline=OUT)
    a = t * 9
    d.line([(cx, cy), (cx + math.cos(a) * 5, cy + math.sin(a) * 5)], fill=OUT)
    d.line([(cx, cy), (cx + math.cos(a / 12) * 3, cy + math.sin(a / 12) * 3)], fill=OUT)
    ptext(d, (282, 158), 'TIME-LAPSE', 7, hx('#FFF3C5'), 'lm', shadow=False)


MUCUS_X = [28, 70, 108, 150, 196, 238, 280, 322]


def s06(t):
    if t < 27.0:
        img = s06_maze(t)
        prog = 0.08 + 0.22 * seg(t, 24.95, 27.0)
    elif t < 28.30:
        img = s06_uterus(t)
        prog = 0.30 + 0.30 * seg(t, 27.0, 28.3)
    else:
        img = s06_tube(t)
        prog = 0.62 + 0.38 * seg(t, 28.3, 29.6)
    minimap(img, t, prog)
    return img, [(26.95, 4, 2), (28.30, 4, 2)]


F6 = Field(50, 41, (1, 2))


def s06_maze(t):
    P = PAL['C']
    cam = (t - 24.95) * 230
    arr = vgrad([P[0], mix(P[0], P[1], 0.6)], 0, H)
    light(arr, radial(180, 120, 300), P[1], 4, 0.35)
    narrow = ease(seg(t, 26.1, 26.8))
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F6.draw(d, cam / 230, 0, 160, P[2], P[1])
    # translucent mucus strands (vertical channels), sway, converge into canal
    for i, x0 in enumerate(MUCUS_X):
        pts = []
        for y in range(-20, H + 20, 10):
            yy = y - cam * 0.9
            x = x0 + 9 * math.sin(yy * 0.02 + i * 1.7 + t * 1.5)
            x = x + (180 + (x0 - 180) * 0.22 - x) * narrow * clamp((300 - y) / 300 + 0.3) * (abs(x0 - 180) > 50)
            pts.append((x, y))
        d.line(pts, fill=darker(P[1], 0.9), width=5)
        d.line(pts, fill=P[2], width=2)
        d.line([(x - 1, y) for x, y in pts[::3]], fill=P[3], width=1)
    # crossing strands = obstacles
    for t0, side in ((25.45, -1), (25.95, 1)):
        y = 400 - (t - t0) * 230 * 0.9 - 40
        if -40 < y < H + 40:
            xa, xb = (0, 230) if side < 0 else (130, 360)
            pts = [(x, y + 8 * math.sin(x * 0.05 + t * 3)) for x in range(xa, xb + 1, 10)]
            d.line(pts, fill=darker(P[1], 0.9), width=6)
            d.line(pts, fill=P[2], width=3)
            d.line(pts, fill=P[3], width=1)
    # stuck swimmers
    for (sx, sy, sd) in ((70, 180, 1.1), (280, 470, 2.2)):
        y = (sy + cam * 0.9) % 760 - 60
        sperm(img, sx + 2 * math.sin(t * 20), y, 70, 9, t, expr='dizzy', seed=sd, tail_amp=0.3, tint=P[2])
    # hero weaving (dodges)
    x = 180 + 62 * math.sin(math.pi * seg(t, 25.15, 25.75)) - 62 * math.sin(math.pi * seg(t, 25.65, 26.25))
    ang = 90 - 30 * math.cos(math.pi * seg(t, 25.15, 25.75)) * (25.15 < t < 25.75) + 30 * math.cos(math.pi * seg(t, 25.65, 26.25)) * (25.65 < t < 26.25)
    sperm(img, x, 400, ang, 12, t, expr='determined', look=(0, -1), light_col=P[3])
    d = ImageDraw.Draw(img)
    if t > 26.25:
        X, Y = 180, 120 - 30 * (1 - narrow)
        arr2 = to_arr(img)
        light(arr2, radial(180, 60, 140), P[3], 4, 0.6 * narrow)
        img = to_img(arr2)
        d = ImageDraw.Draw(img)
    lab = 'CERVICAL MUCUS' if t < 26.3 else 'CERVIX'
    label(d, 140, 92, lab, t, 25.05 if t < 26.3 else 26.32, 12, P[3])
    if t > 26.8:
        img = dither_paste(img, to_img(vgrad(PAL['D'][:2], 0, H)), seg(t, 26.8, 27.0))
    return img


CELLS_U = [(-20, 120, 70), (370, 200, 80), (-30, 420, 85), (380, 520, 75), (60, -20, 60), (300, 30, 55), (20, 660, 60), (330, 700, 70)]


def s06_uterus(t):
    P = PAL['D']
    cam = (t - 27.0) * 140
    arr = vgrad([P[0], mix(P[0], P[1], 0.45)], 0, H)
    light(arr, radial(180, 260, 260), P[1], 4, 0.3)
    for (cx, cy, r) in CELLS_U:   # giant lining cells (scale contrast)
        y = cy + cam * 0.6
        m = radial(cx, y, r)
        light(arr, (m > 0).astype(np.float32), mix(P[0], P[1], 0.35), 2, 1.0)
        light(arr, m, P[2], 4, 0.5)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for (cx, cy, r) in CELLS_U:
        y = cy + cam * 0.6
        d.ellipse([cx - r, y - r, cx + r, y + r], outline=P[2], width=2)
        d.ellipse([cx - r * 0.3, y - r * 0.3, cx + r * 0.1, y + r * 0.1], fill=darker(P[1], 0.8))
    F6.draw(d, t, 5, 70, P[3], P[2])
    # immune cells drift into the path
    for t0, sx, sd in ((27.35, 1, 0.3), (27.85, -1, 1.7)):
        k = seg(t, t0 - 0.5, t0 + 0.6)
        if 0 < k < 1:
            x = 180 + sx * (200 - 150 * k)
            y = 300 + 40 * math.sin(k * 3) + cam * 0.2
            r = 30
            pts = [(x + (r + 4 * math.sin(a * 5 + t * 8 + sd)) * math.cos(a), y + (r + 4 * math.sin(a * 5 + t * 8 + sd)) * math.sin(a)) for a in np.linspace(0, 6.28, 40)]
            d.polygon(pts, fill=hx('#E6DDF0'), outline=hx('#5A3E6E'))
            for j in range(3):  # lobed nucleus
                d.ellipse([x - 14 + j * 9, y - 8 + 3 * math.sin(j), x - 2 + j * 9, y + 4 + 3 * math.sin(j)], fill=hx('#8A5CA8'))
    # hero dodges
    x = 180 - 70 * math.sin(math.pi * seg(t, 27.15, 27.7)) + 70 * math.sin(math.pi * seg(t, 27.65, 28.2))
    roll = 360 * seg(t, 27.7, 28.0)
    sperm(img, x, 430, 90 + (roll if roll < 360 else 0), 12, t, expr='determined' if not 27.3 < t < 27.5 else 'shock', look=(0, -1), light_col=P[3])
    d = ImageDraw.Draw(img)
    label(d, 140, 92, 'UTERUS', t, 27.05, 12, P[3])
    if t > 28.15:
        img = dither_paste(img, to_img(vgrad([hx('#5a3a3a'), PAL['D'][3]], 0, H)), seg(t, 28.15, 28.3))
    return img


def s06_tube(t):
    P = PAL['D']
    warm = [hx('#4A2A3E'), hx('#B7706A'), hx('#F4C0A5'), hx('#FFE5AB')]
    cam = (t - 28.3) * 160
    arr = vgrad([warm[1], warm[0], darker(warm[0], 0.8)], -40, H)
    glow = seg(t, 28.9, 29.7)
    light(arr, radial(180, -40, 380), warm[3], 4, 0.45 + 0.5 * glow)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for side in (-1, 1):
        wall = []
        for y in range(-10, H + 20, 8):
            yy = y - cam
            x = 180 + side * (122 + 16 * math.sin(yy * 0.03) + 8 * math.sin(yy * 0.07 + 1))
            wall.append((x, y))
        poly = wall + [((W + 10) if side > 0 else -10, H + 20), ((W + 10) if side > 0 else -10, -10)]
        d.polygon(poly, fill=mix(warm[0], P[1], 0.6))
        d.line(wall, fill=warm[2], width=3)
        # waving cilia along the wall
        for i, (x, y) in enumerate(wall):
            a = math.radians(90 + side * 90) + 0.6 * math.sin(t * 12 - i * 0.7)
            for j in (0, 4):
                d.line([(x, y + j), (x - side * 10 * abs(math.cos(a - math.pi / 2 * side)) - side * 2, y + j - 8 * math.sin(a))], fill=warm[3], width=1)
        # folds
        for y in range(-40, H + 40, 46):
            yy = (y + cam) % (H + 80) - 40
            xw = 180 + side * 150
            d.arc([xw - 30, yy - 10, xw + 30, yy + 10], 0, 360, fill=darker(warm[2], 0.75))
    F6.draw(d, t, 0, 90, warm[3], warm[2])
    for sx, sd in ((128, 0.4), (236, 1.9)):
        sperm(img, sx + 6 * math.sin(t * 2 + sd), 520 - (t - 28.3) * 30, 90, 8, t, seed=sd, tint=warm[2])
    sperm(img, 180 + 10 * math.sin(t * 3), 400 - 40 * glow, 90, 12, t, expr='determined' if glow < 0.4 else 'wonder', look=(0, -1), light_col=warm[3])
    d = ImageDraw.Draw(img)
    label(d, 140, 92, 'FALLOPIAN TUBE', t, 28.45, 12, warm[3])
    return img


# =====================================================================
# SCENE 07 - THE GOLDEN EGG (29.70 - 37.37)
# =====================================================================
RNG7 = np.random.default_rng(77)
CUMULUS = [(RNG7.uniform(0, 6.283), RNG7.uniform(1.10, 1.45), RNG7.uniform(0.045, 0.075), RNG7.uniform(0, 6.28)) for _ in range(95)]
F7 = Field(70, 71, (1, 2))


def draw_egg(img, cx, cy, R, t, P, face=False, talkv=0.0, expr='raised', cumulus=True, part=None, zona_glow=0.0):
    """Egg cell: cumulus (corona) cells, zona pellucida, membrane, cytoplasm."""
    arr = to_arr(img)
    light(arr, radial(cx, cy, R * 2.4), P[2], 4, 0.45)
    light(arr, radial(cx, cy, R * 1.6), P[3], 4, 0.25)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    if cumulus:
        for (a, rr, cr, ph) in CUMULUS:
            r = R * rr
            x = cx + r * math.cos(a + 0.03 * math.sin(t + ph))
            y = cy + r * math.sin(a + 0.03 * math.sin(t + ph))
            if part is not None:   # cells part around the incoming swimmer
                px, py, pr = part
                dd = math.hypot(x - px, y - py)
                if dd < pr:
                    k = (pr - dd) / pr
                    x += (x - px) / (dd + 1) * k * pr * 0.8
                    y += (y - py) / (dd + 1) * k * pr * 0.5
            c = R * cr
            d.ellipse([x - c - 1, y - c - 1, x + c + 1, y + c + 1], fill=P[0])
            d.ellipse([x - c, y - c, x + c, y + c], fill=mix(P[1], P[2], 0.35))
            d.ellipse([x - c * 0.3, y - c * 0.3, x + c * 0.2, y + c * 0.2], fill=mix(P[1], P[0], 0.4))
    # zona pellucida (translucent ring)
    arr = to_arr(img)
    zr = R * 1.09
    ring = radial(cx, cy, zr) > 0
    inner = radial(cx, cy, R) > 0
    light(arr, (ring & ~inner).astype(np.float32), P[3], 4, 0.45 + 0.4 * zona_glow)
    # cytoplasm with dithered shading
    shade = np.clip(1 - np.hypot(XX - (cx - R * 0.3), YY - (cy - R * 0.35)) / (R * 1.6), 0, 1)
    cyto = grad([mix(P[2], P[1], 0.45), P[2], mix(P[2], P[3], 0.6), P[3]], shade)
    m = inner[..., None]
    arr = np.where(m, cyto, arr)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    d.ellipse([cx - zr, cy - zr, cx + zr, cy + zr], outline=mix(P[3], P[2], 0.3), width=max(1, int(R * 0.015)))
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=mix(P[2], P[1], 0.5), width=max(2, int(R * 0.02)))
    if not face:
        return img
    # subtle fictional face on the egg
    ey = cy + R * 0.30
    er = R * 0.085
    for side in (-1, 1):
        ex = cx + side * R * 0.25
        blink = (t % 3.7) < 0.1
        if blink:
            d.line([(ex - er, ey), (ex + er, ey)], fill=P[0], width=3)
            continue
        d.ellipse([ex - er, ey - er * 1.25, ex + er, ey + er * 1.25], fill=P[0])
        d.ellipse([ex - er * 0.45, ey - er * 0.9, ex - er * 0.05, ey - er * 0.45], fill=(255, 255, 255))
        if expr == 'raised':
            lift = (side > 0) * R * 0.05
            d.line([(ex - er * 1.2, ey - er * 1.9 - lift), (ex + er * 1.2, ey - er * 1.7 - lift * 1.4)], fill=P[0], width=3)
            d.rectangle([ex - er - 1, ey - er * 1.3, ex + er + 1, ey - er * 0.35], fill=mix(P[2], P[3], 0.55))
            d.line([(ex - er, ey - er * 0.35), (ex + er, ey - er * 0.35)], fill=P[0], width=2)
    my = cy + R * 0.55
    if talkv > 0.15:
        oh = R * (0.04 + 0.07 * talkv)
        d.ellipse([cx - R * 0.09, my - oh * 0.4, cx + R * 0.09, my + oh], fill=hx('#5A2E3E'))
    else:
        d.line([(cx - R * 0.08, my), (cx + R * 0.06, my - R * 0.02)], fill=P[0], width=3)
    return img


def s07(t):
    P = PAL['E']
    sh = []
    if t < 32.55:
        k = ease(seg(t, 29.7, 31.9))
        arr = vgrad([P[0], mix(P[0], P[1], 0.55), P[0]], -200 + 200 * k, H + 100)
        img = to_img(arr)
        d = ImageDraw.Draw(img)
        F7.draw(d, t, 4, 30 + 30 * (1 - k), P[3], P[1])
        ecy = -300 + 510 * k
        img = draw_egg(img, 180, ecy, 132, t, P)
        d = ImageDraw.Draw(img)
        # foreground structures (parallax)
        for (fx, fy, fr) in ((-30, 600, 90), (390, 640, 110), (40, 700, 70)):
            y = fy + 120 * (1 - k)
            d.ellipse([fx - fr, y - fr, fx + fr, y + fr], fill=darker(P[0], 0.6), outline=P[1])
        s = 11
        hy = 450 - 30 * k
        sperm(img, 180, hy, 90, s, t, expr='determined' if t < 31.0 else 'wonder', look=(0, -1), light_col=P[2])
        if t > 30.4:
            label(ImageDraw.Draw(img), 180, 92, 'EGG CELL', t, 31.5, 12, P[3])
        return img, sh
    if t < 33.50:
        arr = vgrad([mix(P[2], P[1], 0.4), P[1], P[0]], 0, H)
        light(arr, radial(180, 0, 380), P[3], 4, 0.6)
        img = to_img(arr)
        d = ImageDraw.Draw(img)
        F7.draw(d, t, 2, 12, P[3], P[2])
        for j in range(8):
            a = j * 0.8 + t
            pixel_star(d, 180 + math.cos(a) * 120, 380 + math.sin(a * 1.3) * 140, 2, P[3])
        sperm(img, 180, 430 - 10 * eout(seg(t, 32.55, 33.4)), 90, 36, t, expr='wonder', look=(0, -1), light_col=P[2], blink=False, tail_amp=0.6)
        return img, sh
    # two-shot: egg talks / hero answers
    arr = vgrad([P[0], mix(P[0], P[1], 0.5)], 0, H)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F7.draw(d, t, 2, 10, P[3], P[1])
    if t < 35.1:
        img = draw_egg(img, 180, 70, 190, t, P, face=True, talkv=egg_talk(t))
        sperm(img, 180, 445, 90, 16, t, expr='happy' if t < 34.9 else 'tired', look=(0, -1), light_col=P[2])
    else:
        img = draw_egg(img, 200, -60, 190, t, P, face=True, talkv=0)
        tl = hero_talk(t)
        hxp, hyp = 140, 405
        sperm(img, hxp, hyp, 80, 28, t, expr='tired', talk=tl, look=(0.5, -1), tail_amp=0.5, light_col=P[2])
        d = ImageDraw.Draw(img)
        # thought bubble: a tiny replay of the wall gag
        if t > 35.9:
            k = eout(seg(t, 35.9, 36.2))
            bx, by, br = 262, 272, 62 * k
            d.ellipse([184, 345, 194, 355], fill=PAL['A'][3], outline=OUT)
            d.ellipse([204, 322, 218, 336], fill=PAL['A'][3], outline=OUT)
            d.ellipse([bx - br, by - br * 0.8, bx + br, by + br * 0.8], fill=PAL['A'][3], outline=OUT, width=2)
            if k > 0.9:
                d.ellipse([bx - br + 6, by - br * 0.8 + 6, bx + br - 6, by + br * 0.8 - 6], fill=PAL['A'][0])
                d.line([(bx + 38, by - 34), (bx + 38, by + 34)], fill=PAL['A'][2], width=3)
                ph = (t * 2.4) % 1.0
                sx = bx - 30 + 60 * min(ph, 0.55) / 0.55 if ph < 0.55 else bx + 30 - 14 * (ph - 0.55)
                sq = 1 - (ph - 0.55) * 4 if 0.55 < ph < 0.8 else 0
                sperm(img, sx, by + 4, 0, 9, t, expr='squash' if ph > 0.55 else 'determined', squash=max(0, sq), tail_amp=0.6)
                if 0.55 < ph < 0.7:
                    star_burst(ImageDraw.Draw(img), bx + 38, by + 4, 10, PAL['A'][3], 6)
    return img, sh


# =====================================================================
# SCENE 08 - FERTILIZATION (37.37 - 40.80)
# =====================================================================
def s08(t):
    P = PAL['E']
    if t < 38.9:
        arr = vgrad([mix(P[2], P[1], 0.3), P[1], P[0]], 0, H)
        img = to_img(arr)
        R = 430
        cy = 300 - R
        k = ease(seg(t, 37.4, 38.3))
        hy = 600 - (600 - (cy + R * 1.0 + 10)) * k
        img = draw_egg(img, 180, cy, R, t, P, part=(180, hy, 70), zona_glow=0.2)
        d = ImageDraw.Draw(img)
        F7.draw(d, t, 2, 8, P[3], P[2])
        fade = 1 - seg(t, 37.9, 38.6)
        merge = seg(t, 38.25, 38.85)
        s = 16 * (1 - 0.6 * merge)
        if merge < 1:
            tmp = img.copy()
            sperm(tmp, 180, hy - 6 * merge, 90, s, t, expr='content', face=fade, look=(0, -1), tail_amp=1 - merge, light_col=P[2])
            img = dither_paste(img, tmp, 1 - merge * 0.9)
            d = ImageDraw.Draw(img)
        if t > 38.25:
            for j in range(3):
                r = (t - 38.25 - j * 0.18) * 140
                if r > 0:
                    d.ellipse([180 - r, hy - r * 0.4, 180 + r, hy + r * 0.4], outline=P[3] if j % 2 == 0 else P[2], width=1)
        if t > 37.6:
            label(d, 180, 470, 'MEMBRANES FUSE', t, 37.8, 12, P[3])
        return img, []
    # wider view: two genetic contributions + outer layer change
    arr = vgrad([P[0], mix(P[0], P[1], 0.45)], 0, H)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    F7.draw(d, t, 2, 8, P[3], P[1])
    ring = 0.0
    for t0 in (39.05, 39.6):
        if t > t0:
            ring = max(ring, 1 - (t - t0) / 0.8)
    img = draw_egg(img, 180, 270, 128, t, P, zona_glow=clamp(seg(t, 39.05, 39.6)))
    d = ImageDraw.Draw(img)
    for t0 in (39.05, 39.6):
        if t0 < t < t0 + 0.9:
            r = 128 + (t - t0) * 60
            d.ellipse([180 - r, 270 - r, 180 + r, 270 + r], outline=P[3], width=1)
    # other sperm are turned away at the outer layer
    for i, (a, sd) in enumerate(((-0.6, 0.2), (2.4, 1.1), (3.6, 2.2), (0.9, 3.3))):
        rr = 165 + 30 * eout(seg(t, 39.15 + i * 0.12, 39.8 + i * 0.12))
        x, y = 180 + rr * math.cos(a), 270 + rr * math.sin(a)
        ang = math.degrees(math.atan2(-(270 - y), 180 - x))
        sperm(img, x, y, ang, 7, t, seed=sd, tint=P[1], face=0)
    d = ImageDraw.Draw(img)
    # pronuclei approach each other
    k = ease(seg(t, 38.95, 40.2))
    sx, sy = 228 - 34 * k, 214 + 40 * k
    ex, ey = 138 + 26 * k, 318 - 40 * k
    for (x, y, c, c2) in ((sx, sy, hx('#D8ECFF'), hx('#6F9FD8')), (ex, ey, hx('#FFD3B8'), hx('#C8758A'))):
        r = 22
        d.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], fill=mix(c2, P[0], 0.3))
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
        for j in range(4):   # chromatin squiggles
            yy = y - 10 + j * 6
            d.line([(x - 10 + 3 * math.sin(t * 4 + j), yy), (x - 2, yy + 3), (x + 6, yy - 2), (x + 11, yy + 2)], fill=c2, width=2)
    if t > 39.1:
        label(d, 268, 190, 'SPERM DNA', t, 39.1, 10, hx('#D8ECFF'))
        label(d, 110, 352, 'EGG DNA', t, 39.3, 10, hx('#FFD3B8'))
    if t > 39.7:
        label(d, 180, 452, 'OUTER LAYER CHANGES', t, 39.75, 10, P[3])
        label(d, 180, 466, 'TO BLOCK OTHER SPERM', t, 39.85, 10, P[3])
    return img, []


# =====================================================================
# SCENE 09 - THE UNEXPECTED CONSEQUENCE (40.80 - 45.75)
# =====================================================================
def condom_icon(img, cx, cy, sc, torn, t, P):
    def tf(x, y):
        return (cx + (x - 180) * sc, cy + (y - 300) * sc)
    img = draw_condom(img, tf, sc, t, [P[0], P[1], P[3], P[3]], fill_k=0.25, dots=False, hero=False)
    d = ImageDraw.Draw(img)
    if torn:
        gx, gy = tf(220, 330)
        d.polygon([(gx - 3, gy - 14), (gx + 5, gy - 4), (gx + 1, gy + 2), (gx + 6, gy + 12), (gx - 2, gy + 2), (gx + 1, gy - 4)], fill=hx('#2B3550'))
        for j in range(4):
            ph = (t * 0.9 + j * 0.25) % 1
            d.point((gx + 6 + ph * 30, gy - 4 + j * 4 + ph * 6), fill=hx('#F7F7F2'))
            d.point((gx + 7 + ph * 30, gy - 4 + j * 4 + ph * 6), fill=hx('#F7F7F2'))
    return img


def s09(t):
    P = PAL['F']
    bg = [hx('#1E2A3C'), hx('#2C3E56')]
    arr = vgrad(bg, 0, H)
    light(arr, radial(180, 260, 300), P[1], 4, 0.25)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    ok_col, warn_col = hx('#8FD3A8'), hx('#F3C45C')
    if t > 41.1:
        k = eout(seg(t, 41.1, 41.4))
        img = condom_icon(img, 92, 200, 0.36 * k + 0.01, False, t, P)
        d = ImageDraw.Draw(img)
        if t > 41.4:
            label(d, 92, 290, 'INTACT', t, 41.4, 12, P[3])
            label(d, 92, 306, 'BARRIER', t, 41.5, 10, ok_col)
            d.line([(124, 182), (132, 190), (148, 170)], fill=ok_col, width=4)
    if t > 42.1:
        k = eout(seg(t, 42.1, 42.4))
        img = condom_icon(img, 268, 200, 0.36 * k + 0.01, True, t, P)
        d = ImageDraw.Draw(img)
        if t > 42.4:
            label(d, 268, 290, 'BROKEN', t, 42.4, 12, P[3])
            label(d, 268, 306, 'SPERM EXPOSURE', t, 42.5, 10, warn_col)
    if t > 43.0:
        k = eout(seg(t, 43.0, 43.3))
        d.line([(268, 318), (268, 318 + 26 * k)], fill=warn_col, width=3)
        if k > 0.9:
            d.polygon([(260, 340), (276, 340), (268, 350)], fill=warn_col)
        # conditional risk symbol: warning triangle with "?"
        tx, ty = 180, 382
        sc = k
        tri = [(tx, ty - 26 * sc), (tx - 30 * sc, ty + 22 * sc), (tx + 30 * sc, ty + 22 * sc)]
        d.polygon(tri, fill=warn_col, outline=OUT)
        if k > 0.9:
            ptext(d, (tx, ty + 6), '?', 20, OUT, 'mm', outline=None)
            d.line([(268, 350), (212, 372)], fill=warn_col, width=2)
    if t > 43.2:
        label(d, 180, 424, 'CONDOM FAILURE =', t, 43.2, 13, P[3])
        label(d, 180, 442, 'POSSIBLE PREGNANCY RISK', t, 43.35, 13, warn_col)
    if t > 43.8:
        bw = 'NOT EVERY TIME'
        k = eout(seg(t, 43.8, 44.0))
        d.rectangle([180 - 62 * k, 140, 180 + 62 * k, 158], fill=hx('#C8758A'), outline=P[3])
        if k > 0.95:
            ptext(d, (180, 149), bw, 10, P[3], 'mm')
    if t > 44.5:
        label(d, 180, 94, 'Emergency contraception may', t, 44.5, 10, hx('#CFE3F0'))
        label(d, 180, 108, 'help after condom failure.', t, 44.6, 10, hx('#CFE3F0'))
    return img, []


# =====================================================================
# SCENE 10 - TWO LINES (45.75 - 53.00)
# =====================================================================
def s10(t):
    if t < 47.25:
        return s10_calendar(t), []
    if t < 49.62:
        return s10_woman(t), []
    return s10_test(t), []


def s10_calendar(t):
    P = PAL['F']
    arr = vgrad([hx('#3A3346'), hx('#6E5A6A')], 0, H)
    light(arr, radial(180, 300, 240), P[0], 4, 0.4)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    # time-lapse particles streaming
    speed_lines(d, t, mix(P[0], P[3], 0.5), 14, 1, 0, seed=4, length=40)
    day = 1 + int(seg(t, 45.85, 47.0) * 34)
    flip = (t * 14) % 1.0
    cx, cy = 180, 290
    w, h = 150, 160
    d.rectangle([cx - w / 2 + 4, cy - h / 2 + 6, cx + w / 2 + 4, cy + h / 2 + 6], fill=hx('#241E2C'))
    d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], fill=P[3], outline=OUT, width=2)
    d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy - h / 2 + 34], fill=P[2], outline=OUT, width=2)
    for i in range(5):
        x = cx - 56 + i * 28
        d.rectangle([x - 3, cy - h / 2 - 10, x + 3, cy - h / 2 + 8], fill=hx('#9AA3B0'), outline=OUT)
    ptext(d, (cx, cy - h / 2 + 18), 'DAY', 12, P[3], 'mm')
    if day < 34:
        # flying page
        fy = cy - h / 2 + 34 - flip * 70
        fx = cx + flip * 170
        d.polygon([(fx - w / 2 * (1 - flip), fy), (fx + w / 2 * (1 - flip * 0.5), fy - 10 * flip), (fx + w / 2, fy + 80 * (1 - flip)), (fx - w / 2 * (1 - flip), fy + 90 * (1 - flip))], fill=mix(P[3], P[0], 0.3), outline=OUT)
    ptext(d, (cx, cy + 16), str(min(day, 34)), 54, hx('#3A3346'), 'mm', outline=None)
    label(d, 180, 118, 'SEVERAL WEEKS LATER', t, 45.85, 16, P[3])
    if t > 46.2:
        label(d, 180, 400, 'after implantation,', t, 46.2, 10, hx('#F4C0A5'))
        label(d, 180, 414, 'the hormone hCG builds up', t, 46.3, 10, hx('#F4C0A5'))
    return img


SKIN = hx('#C98E6B')
SKIN_D = hx('#A36C4E')
HAIR = hx('#3B2A2E')
SWEATER = hx('#7198B2')


def test_stick(d, x, y, sc, lines, t):
    """Generic pregnancy test (horizontal), window with C and T markings."""
    w, h = 150 * sc, 26 * sc
    d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], radius=int(10 * sc), fill=hx('#F7F7F2'), outline=OUT, width=max(1, int(2 * sc)))
    d.rounded_rectangle([x - w / 2, y - h / 2, x - w / 2 + 40 * sc, y + h / 2], radius=int(10 * sc), fill=hx('#C9D6E3'), outline=OUT, width=max(1, int(2 * sc)))
    wx0, wx1 = x - 6 * sc, x + 40 * sc
    d.rectangle([wx0, y - h / 2 + 6 * sc, wx1, y + h / 2 - 6 * sc], fill=hx('#EDE6E0'), outline=hx('#8A8F99'))
    ccol = hx('#C8466A')
    if lines >= 1:
        lx = x + 26 * sc
        d.rectangle([lx, y - h / 2 + 7 * sc, lx + max(1, 3 * sc), y + h / 2 - 7 * sc], fill=ccol)
    if lines >= 2:
        lx = x + 10 * sc
        d.rectangle([lx, y - h / 2 + 7 * sc, lx + max(1, 3 * sc), y + h / 2 - 7 * sc], fill=ccol)
    if sc >= 1.0:
        ptext(d, (x + 27.5 * sc, y - h / 2 - 9 * sc / 1.5), 'C', int(9 * sc / 1.2), OUT, 'mm', outline=None)
        ptext(d, (x + 11.5 * sc, y - h / 2 - 9 * sc / 1.5), 'T', int(9 * sc / 1.2), OUT, 'mm', outline=None)


def s10_woman(t):
    P = PAL['F']
    arr = vgrad([hx('#B9CFDD'), hx('#9DB8CB')], 0, H)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    # bathroom tiles + mirror frame + soft window light
    for y in range(0, 520, 30):
        d.line([(0, y), (W, y)], fill=hx('#8FAABD'))
    for x in range(0, W, 30):
        d.line([(x, 0), (x, 520)], fill=hx('#8FAABD'))
    a2 = to_arr(img)
    light(a2, radial(300, 80, 260), P[3], 4, 0.5)
    img = to_img(a2)
    d = ImageDraw.Draw(img)
    d.rectangle([40, 110, 320, 470], outline=hx('#E8E0D6'), width=6)
    d.rectangle([0, 520, W, H], fill=P[0])
    d.rectangle([0, 520, W, 530], fill=hx('#F7F7F2'))
    L = Image.new('RGBA', (W, H + 80), (0, 0, 0, 0))
    d = ImageDraw.Draw(L)
    # woman (adult, clothed, neutral) - waist up
    cx = 180
    surprised = t > 48.95
    d.polygon([(cx - 90, 720), (cx - 82, 470), (cx - 50, 430), (cx + 50, 430), (cx + 82, 470), (cx + 90, 720)], fill=SWEATER, outline=OUT)
    d.line([(cx - 20, 432), (cx, 450), (cx + 20, 432)], fill=darker(SWEATER, 0.75), width=2)
    d.rectangle([cx - 14, 395, cx + 14, 435], fill=SKIN_D, outline=OUT)
    # hair back
    d.ellipse([cx - 62, 245, cx + 62, 410], fill=HAIR, outline=OUT)
    d.rectangle([cx - 62, 330, cx + 62, 420], fill=HAIR)
    # face
    d.ellipse([cx - 50, 262, cx + 50, 400], fill=SKIN, outline=OUT, width=2)
    d.chord([cx - 56, 240, cx + 56, 330], 180, 360, fill=HAIR)
    d.polygon([(cx - 56, 290), (cx - 20, 268), (cx + 40, 262), (cx + 56, 292), (cx + 30, 280), (cx - 10, 286)], fill=HAIR)
    ey = 336
    look_dy = 6
    for side in (-1, 1):
        ex = cx + side * 21
        er = 8 if surprised else 6
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(255, 255, 255), outline=OUT)
        d.ellipse([ex - 3, ey - 3 + (look_dy if not surprised else 2), ex + 3, ey + 3 + (look_dy if not surprised else 2)], fill=HAIR)
        by = ey - (18 if surprised else 13)
        d.line([(ex - 9, by + (0 if surprised else 2)), (ex + 9, by)], fill=HAIR, width=3)
    d.line([(cx - 2, 344), (cx + 2, 362), (cx - 3, 364)], fill=SKIN_D, width=2)
    if surprised:
        d.ellipse([cx - 6, 374, cx + 6, 386], fill=hx('#7A3A44'), outline=OUT)
    else:
        d.line([(cx - 9, 378), (cx + 9, 378)], fill=hx('#7A3A44'), width=2)
    # arms/hands holding the test
    d.polygon([(cx - 82, 480), (cx - 60, 470), (cx - 20, 500), (cx - 30, 520)], fill=SWEATER, outline=OUT)
    d.polygon([(cx + 82, 480), (cx + 60, 470), (cx + 20, 500), (cx + 30, 520)], fill=SWEATER, outline=OUT)
    lines = 1 if t > 47.8 else 0
    if t > 48.6:
        lines = 2
    test_stick(d, cx, 492, 1.0, lines, t)
    for hxp in (cx - 62, cx + 62):
        d.ellipse([hxp - 14, 480, hxp + 14, 506], fill=SKIN, outline=OUT)
    if surprised:
        k = eout(seg(t, 48.95, 49.2))
        ptext(d, (cx + 76, 262 - 10 * k), '!?', 22, hx('#C8758A'), 'mm')
    img.paste(L, (0, -72), L)
    return img


def s10_test(t):
    P = PAL['F']
    arr = vgrad([hx('#3A4A5E'), hx('#7198B2'), hx('#3A4A5E')], 0, H)
    light(arr, radial(180, 300, 220), P[3], 4, 0.45)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    k = eout(seg(t, 49.62, 51.0))
    sc = 2.1 + 0.25 * k
    test_stick(d, 180 - 30 * sc, 300, sc, 2, t)
    if t > 50.3:
        label(d, 180, 396, 'C = CONTROL    T = TEST', t, 50.3, 12, hx('#F7F7F2'))
        label(d, 180, 416, '2 LINES = POSITIVE (THIS TEST)', t, 50.5, 12, hx('#F4C0A5'))
    for j in range(6):   # soft sparkle callback
        a = j * 1.05 + t * 0.8
        pixel_star(d, 180 + math.cos(a) * 150, 300 + math.sin(a) * 90, 1 + (j % 2), hx('#F7F7F2'))
    return img


SCENE_FUNCS = {
    's01_collision': s01, 's02_prison_reveal': s02, 's03_escape_plan': s03, 's04_accidental_tear': s04,
    's05_anatomy': s05, 's06_obstacle_course': s06, 's07_golden_egg': s07, 's08_fertilization': s08,
    's09_consequence': s09, 's10_two_lines': s10,
}


def render_canvas(t):
    for a, b, sid in TL.SCENES:
        if a <= t < b or (sid == TL.SCENES[-1][2] and t >= a):
            img, sh = SCENE_FUNCS[sid](t)
            return img, shake_offset(t, sh)
    raise ValueError(t)
