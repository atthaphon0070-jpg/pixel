"""BioPixel environments: human-world sets and microscopic worlds.
All painters draw into a Canvas; `pan` is a horizontal camera offset in pixels."""
import math
import numpy as np
from .core import (Canvas, C, hexc, lerpc, clamp, W, H, BAYER, XX, YY, palette_map, vgradient, radial,
                   noise_field, smooth)

R = np.random.default_rng(42)

# ======================================================================== palettes (colour script)
PAL = {
    'love': C('#784B59', '#CA8B83', '#F4C78B', '#FFF0D2'),
    'factory': C('#173450', '#247B9B', '#63CFEB', '#E6F4FC'),
    'desert': C('#572838', '#B94D37', '#E78A35', '#FFD07B'),
    'maze': C('#183F46', '#367D87', '#81C8BC', '#CBF3EA'),
    'immune': C('#18213D', '#543C79', '#A64C78', '#F2AE5D'),
    'fert': C('#3F365C', '#A479B1', '#F5C66B', '#FFF1BE'),
    'preg': C('#814F63', '#DC969C', '#F4C7A4', '#FFF1DD'),
}

# ======================================================================== particles
class Particles:
    def __init__(self, n, seed, w=W, h=H):
        r = np.random.default_rng(seed)
        self.x = r.random(n) * w; self.y = r.random(n) * h
        self.z = 0.3 + r.random(n) * 0.7; self.p = r.random(n) * 6.28
        self.n = n; self.w = w; self.h = h

    def draw(self, cv, t, vx=0.0, vy=0.0, cols=((255, 255, 255),), pan=0.0, wob=2.0, size=1, alpha=None):
        x = (self.x + vx * t * self.z - pan * self.z + np.sin(t * .7 + self.p) * wob) % self.w
        y = (self.y + vy * t * self.z + np.cos(t * .5 + self.p) * wob) % self.h
        for i in range(self.n):
            c = cols[i % len(cols)]
            if size > 1 and self.z[i] > 0.75:
                cv.rect(x[i], y[i], x[i] + size, y[i] + size, c)
            else:
                cv.px(x[i], y[i], c)


# ======================================================================== human world
def sky(cv, cols, y1=H, sun=None, noise=0.0):
    cv.a[:] = vgradient(cols, 0, y1, noise=noise)
    if sun:
        sx, sy, sr, sc = sun
        cv.glow(sx, sy, sr * 4, sc, 0.7)
        cv.disc(sx, sy, sr, lerpc(sc, (255, 255, 255), .5))


def _buildings(cv, pan, k, base_y, col, win_on, win_off, seed, hmin, hmax, wmin=26, wmax=60, lit=0.35, t=0.0):
    r = np.random.default_rng(seed)
    x = -200.0
    xs = []
    while x < 2600:
        w = r.integers(wmin, wmax); h = r.integers(hmin, hmax)
        xs.append((x, w, h, r.integers(0, 1 << 30)))
        x += w + r.integers(0, 6)
    for x0, w, h, sd in xs:
        sx = x0 - pan * k
        if sx > W or sx + w < 0:
            continue
        cv.rect(sx, base_y - h, sx + w, base_y, col)
        rr = np.random.default_rng(sd)
        if win_on is not None:
            for wy in range(int(base_y - h + 5), int(base_y - 6), 7):
                for wx in range(int(sx + 4), int(sx + w - 5), 6):
                    on = rr.random() < lit
                    cv.rect(wx, wy, wx + 3, wy + 4, win_on if on else win_off)
        if rr.random() < 0.3:
            cv.rect(sx + w * .3, base_y - h - 6, sx + w * .35, base_y - h, col)


def city_street(cv, t, pan, mood='golden', peds=True, cafe_x=330):
    """Warm city street with a cafe. mood: golden | dusk | night | rain | autumn"""
    if mood == 'golden':
        sky(cv, C('#f6d49a', '#F4C78B', '#e8a87c', '#CA8B83'), 230, sun=(470 - pan * .05, 150, 16, hexc('#ffe2a8')))
        far, mid, wall = hexc('#c98a7c'), hexc('#a5636a'), hexc('#8d5560')
        won, woff = hexc('#ffe3a6'), hexc('#7a4a55')
    elif mood == 'dusk':
        sky(cv, C('#3c3a6a', '#784B59', '#CA8B83', '#F4C78B'), 230, sun=(520 - pan * .05, 205, 14, hexc('#ffb27a')))
        far, mid, wall = hexc('#6d4a68'), hexc('#5a3a58'), hexc('#4b3150')
        won, woff = hexc('#ffd98a'), hexc('#3a2840')
    elif mood == 'autumn':
        sky(cv, C('#9fb7c8', '#c9cbc0', '#e8cfa6', '#f0b07a'), 230)
        far, mid, wall = hexc('#a49aa0'), hexc('#8a7078'), hexc('#76585f')
        won, woff = hexc('#ffe3a6'), hexc('#5d4650')
    else:  # night / rain
        sky(cv, C('#0e1226', '#1b2140', '#2c2f55', '#4b3a5e'), 230)
        far, mid, wall = hexc('#232745'), hexc('#1c1f38'), hexc('#2a2440')
        won, woff = hexc('#ffd27a'), hexc('#1a1a2e')
    _buildings(cv, pan, 0.25, 215, far, None, None, 3, 60, 150)
    _buildings(cv, pan, 0.5, 235, mid, won, woff, 5, 70, 140, lit=0.5 if mood in ('night', 'rain', 'dusk') else 0.25)
    # street wall / shopfronts at 0.85
    k = 1.0
    cv.rect(0, 120, W, 258, wall)
    for i in range(-2, 14):
        x0 = i * 110 - (pan * k) % 110
        cv.rect(x0 + 6, 160, x0 + 96, 250, lerpc(wall, (0, 0, 0), .25))
        cv.rect(x0 + 10, 165, x0 + 92, 246, won if mood in ('night', 'rain', 'dusk') else lerpc(won, wall, .55))
        cv.rect(x0 + 50, 165, x0 + 52, 246, lerpc(wall, (0, 0, 0), .3))
        cv.rect(x0 + 2, 132, x0 + 100, 138, lerpc(wall, (255, 255, 255), .15))
    # cafe facade
    cx = cafe_x - pan * k
    if -200 < cx < W + 200:
        cv.rect(cx - 70, 120, cx + 70, 258, hexc('#5a3a32'))
        cv.rect(cx - 62, 160, cx + 62, 250, hexc('#ffd9a0') if mood != 'golden' else hexc('#f8cf98'))
        for j in range(-60, 61, 30):
            cv.rect(cx + j - 1, 160, cx + j + 1, 250, hexc('#5a3a32'))
        for j in range(12):  # striped awning
            c = hexc('#b94d37') if j % 2 == 0 else hexc('#fff0d2')
            cv.poly([(cx - 74 + j * 12.3, 140), (cx - 62 + j * 12.3, 140), (cx - 58 + j * 12.3, 158), (cx - 70 + j * 12.3, 158)], c)
        cv.rect(cx - 74, 136, cx + 74, 141, hexc('#7a2f24'))
        cv.text('CAFE', cx, 124, hexc('#fff0d2'), 1, align='center', shadow=hexc('#3a2020'))
        for j in (-50, 50):  # table + chairs outside
            cv.rect(cx + j - 9, 236, cx + j + 9, 239, hexc('#3a2a26'))
            cv.rect(cx + j - 1, 239, cx + j + 1, 258, hexc('#3a2a26'))
    # sidewalk + street
    cv.a[258:300] = vgradient(C('#b08f88', '#8d6f70'), 258, 300)[258:300] if mood == 'golden' else \
        vgradient(C('#5a4a60', '#3b3248'), 258, 300)[258:300]
    for i in range(-1, 25):
        x0 = i * 32 - (pan * k) % 32
        cv.line(x0, 258, x0 - 10, 300, lerpc(cv.a[280, 5], (0, 0, 0), .2))
    cv.rect(0, 298, W, 302, hexc('#6b5458') if mood == 'golden' else hexc('#2a2232'))
    cv.a[302:] = vgradient(C('#5d4a52', '#3c3038'), 302, H)[302:] if mood == 'golden' else vgradient(C('#24202e', '#14121c'), 302, H)[302:]
    for i in range(-1, 12):
        x0 = i * 80 - (pan * 1.1) % 80
        cv.rect(x0, 330, x0 + 34, 332, hexc('#d9c4a0') if mood == 'golden' else hexc('#6a6070'))
    # lamp posts
    for i in range(-1, 6):
        lx = i * 180 + 60 - (pan * k) % 180
        cv.rect(lx - 1, 170, lx + 2, 258, hexc('#2a2028'))
        cv.rect(lx - 6, 164, lx + 7, 171, hexc('#2a2028'))
        lampc = hexc('#ffe7a8') if mood in ('night', 'rain', 'dusk') else hexc('#fff3d0')
        cv.rect(lx - 4, 168, lx + 5, 172, lampc)
        if mood in ('night', 'rain', 'dusk'):
            cv.add_light(lx, 190, 60, (90, 70, 30), 0.6)
    if peds:
        pedestrians(cv, t, pan, mood)


def pedestrians(cv, t, pan, mood, n=7, y=262):
    r = np.random.default_rng(11)
    col = hexc('#6b4a56') if mood == 'golden' else hexc('#2a2236')
    for i in range(n):
        spd = (18 + r.random() * 14) * (1 if i % 2 else -1)
        x = (r.random() * 900 + spd * t - pan * 0.9) % 900 - 130
        h = 46 + r.random() * 10
        ph = t * 3 + i
        cv.ellipse(x, y - h + 4, 4, 5, col)
        cv.rect(x - 5, y - h + 9, x + 5, y - h * .45, col)
        cv.line(x - 2, y - h * .45, x - 2 + 4 * math.sin(ph), y, col, 3)
        cv.line(x + 2, y - h * .45, x + 2 - 4 * math.sin(ph), y, col, 3)


def foreground_leaves(cv, t, pan, cols=None, seed=4, side='both', density=1.0):
    cols = cols or C('#3c2a2a', '#5a3a30')
    r = np.random.default_rng(seed)
    for k in range(int(26 * density)):
        if side == 'left':
            bx = r.random() * 120 - 30
        elif side == 'right':
            bx = W - r.random() * 120 + 30
        else:
            bx = (r.random() * 2 - .5) * W
        by = r.random() * 70 - 15
        x = bx - pan * 1.4 + math.sin(t * 1.1 + k) * 3
        y = by + math.cos(t * 0.9 + k) * 2
        cv.ellipse(x, y, 10 + r.random() * 8, 5 + r.random() * 3, cols[k % len(cols)], ang=r.random() * 3)


def falling_leaves(cv, t, cols, n=18, seed=8):
    r = np.random.default_rng(seed)
    for k in range(n):
        x = (r.random() * W + math.sin(t * 1.3 + k) * 20 + t * 14) % W
        y = (r.random() * H + t * (20 + r.random() * 15)) % H
        cv.ellipse(x, y, 2.5, 1.5, cols[k % len(cols)], ang=t * 3 + k)


def rain(cv, t, n=160, seed=9, col=(150, 170, 210)):
    r = np.random.default_rng(seed)
    x0 = r.random(n) * (W + 60); y0 = r.random(n) * H; sp = 380 + r.random(n) * 140
    for i in range(n):
        x = (x0[i] - (t * sp[i] * 0.25)) % (W + 60) - 30
        y = (y0[i] + t * sp[i]) % H
        cv.line(x, y, x - 2, y + 7, col)


def park_sunset(cv, t, pan=0):
    sky(cv, C('#5a3a68', '#784B59', '#CA8B83', '#F4C78B', '#ffe0a0'), 230, sun=(330 - pan * .1, 205, 22, hexc('#ffd08a')))
    # far hills
    for k, (yb, c, amp) in enumerate([(220, '#8a5a6a', 14), (238, '#6a4258', 10)]):
        ys = yb + amp * np.sin((np.arange(W) + pan * (0.3 + .2 * k)) * 0.012 + k)
        for x in range(W):
            cv.a[int(ys[x]):, x] = hexc(c)
    # lake with sun reflection
    cv.a[250:300] = vgradient(C('#c98a7c', '#8a5a6a', '#5a3a58'), 250, 300)[250:300]
    for i in range(12):
        y = 254 + i * 4
        w = 30 - i * 2 + 4 * math.sin(t * 2 + i)
        cv.rect(330 - pan * .1 - w, y, 330 - pan * .1 + w, y + 1, hexc('#ffd9a0'))
    cv.a[300:] = vgradient(C('#4a3048', '#2f1f33'), 300, H)[300:]
    # trees silhouettes
    for tx in (60, 560):
        x = tx - pan * 1.0
        cv.rect(x - 3, 220, x + 3, 305, hexc('#2a1a28'))
        for k in range(6):
            cv.ellipse(x + (k - 3) * 9, 205 + (k % 2) * 10, 20, 16, hexc('#2f1f33'))
    # bench
    bx = 330 - pan
    cv.rect(bx - 50, 296, bx + 50, 300, hexc('#3a2430'))
    cv.rect(bx - 50, 278, bx + 50, 282, hexc('#3a2430'))
    for j in (-44, 44):
        cv.rect(bx + j - 2, 296, bx + j + 2, 318, hexc('#2a1a24'))


def interior(cv, wall=('#a3685e', '#c98a7c'), floor=('#5a3a32', '#3a2420'), floor_y=270):
    cv.a[:floor_y] = vgradient(C(*wall), 0, floor_y)[:floor_y]
    cv.a[floor_y:] = vgradient(C(*floor), floor_y, H)[floor_y:]
    cv.rect(0, floor_y - 3, W, floor_y, lerpc(hexc(wall[0]), (0, 0, 0), .35))


def window(cv, x0, y0, x1, y1, view='night', t=0.0, frame=hexc('#4a2e2a')):
    if view == 'night':
        cv.a[y0:y1, x0:x1] = vgradient(C('#0e1226', '#1b2140', '#3a2f55'), y0, y1)[y0:y1, x0:x1]
        _sub = Canvas(cv.a.copy())
        cv.disc(x1 - 22, y0 + 20, 7, hexc('#fff1dd'))
        for k in range(14):
            sx = x0 + (k * 37) % (x1 - x0); sy = y0 + (k * 23) % max(1, (y1 - y0) // 2)
            if (k + int(t * 2)) % 5:
                cv.px(sx, sy, (230, 230, 255))
        for k in range(8):
            bx = x0 + k * (x1 - x0) / 8
            bh = 20 + (k * 13) % 30
            cv.rect(bx, y1 - bh, bx + (x1 - x0) / 8 - 2, y1, hexc('#141832'))
            for j in range(3):
                cv.px(bx + 4 + j * 4, y1 - bh + 6, hexc('#ffd27a'))
    elif view == 'morning':
        cv.a[y0:y1, x0:x1] = vgradient(C('#9fc4e0', '#f4d6b0', '#ffe9c8'), y0, y1)[y0:y1, x0:x1]
        cv.disc(x0 + 26, y1 - 18, 9, hexc('#fff6d8'))
        for k in range(5):
            cv.ellipse(x0 + 20 + k * 30, y1 - 4, 18, 8, hexc('#7aa07a'))
    elif view == 'sunrise':
        cv.a[y0:y1, x0:x1] = vgradient(C('#7a6aa8', '#e8a0a0', '#ffd2a0', '#fff1dd'), y0, y1)[y0:y1, x0:x1]
        cv.glow((x0 + x1) / 2, y1 - 6, 40, hexc('#fff1dd'), 0.8)
        cv.disc((x0 + x1) / 2, y1 - 4, 12, hexc('#fff6e0'))
    elif view == 'day':
        cv.a[y0:y1, x0:x1] = vgradient(C('#8fc0e8', '#cfe6f5'), y0, y1)[y0:y1, x0:x1]
        for k in range(3):
            cv.ellipse(x0 + 25 + k * 45, y0 + 18 + (k % 2) * 8, 14, 6, (255, 255, 255))
    cv.rect(x0 - 4, y0 - 4, x1 + 4, y0, frame); cv.rect(x0 - 4, y1, x1 + 4, y1 + 5, frame)
    cv.rect(x0 - 4, y0, x0, y1, frame); cv.rect(x1, y0, x1 + 4, y1, frame)
    cv.rect((x0 + x1) // 2 - 1, y0, (x0 + x1) // 2 + 1, y1, frame)


def lamp(cv, x, y, on=True, col=hexc('#ffd98a')):
    cv.rect(x - 1, y, x + 2, y + 40, hexc('#3a2a26'))
    cv.rect(x - 8, y + 40, x + 9, y + 43, hexc('#3a2a26'))
    cv.poly([(x - 10, y), (x + 11, y), (x + 7, y - 14), (x - 6, y - 14)], col if on else hexc('#c9b08a'))
    if on:
        cv.add_light(x, y - 5, 120, (110, 80, 30), 0.6)


def bedroom_evening(cv, t):
    interior(cv, ('#3a2440', '#6a3a4a'), ('#3a2430', '#24161e'), 280)
    window(cv, 380, 60, 560, 210, 'night', t)
    cv.rect(370, 50, 384, 240, hexc('#814F63')); cv.rect(556, 50, 570, 240, hexc('#814F63'))
    lamp(cv, 90, 200)
    cv.rect(40, 240, 140, 282, hexc('#4a2e2a'))
    for k in range(4):
        cv.rect(170 + k * 40, 60 + (k % 2) * 6, 196 + k * 40, 90 + (k % 2) * 6, hexc('#5a3a4a'))


def kitchen(cv, t, view='morning'):
    interior(cv, ('#e9d2b4', '#f4e2c8'), ('#b08a6a', '#8a6a52'), 276)
    window(cv, 250, 50, 400, 160, view, t)
    for k in range(5):
        cv.rect(20 + k * 44, 40, 60 + k * 44, 110, hexc('#c7a27e')); cv.rect(36 + k * 44, 72, 44 + k * 44, 76, hexc('#8a6a52'))
    cv.rect(10, 190, 240, 276, hexc('#c7a27e')); cv.rect(10, 186, 240, 192, hexc('#efe6d8'))
    for k in range(4):
        cv.rect(24 + k * 55, 205, 56 + k * 55, 268, hexc('#b8916e'))
    # calendar
    cv.rect(470, 60, 540, 140, (250, 246, 238)); cv.rect(470, 60, 540, 74, hexc('#b94d37'))
    for i in range(5):
        for j in range(7):
            cv.rect(474 + j * 9, 78 + i * 12, 480 + j * 9, 86 + i * 12, hexc('#d8cfc0'))
    # table
    cv.rect(380, 240, 600, 248, hexc('#8a5a3a')); cv.rect(392, 248, 400, 300, hexc('#6a4228')); cv.rect(580, 248, 588, 300, hexc('#6a4228'))


def living_room(cv, t, evening=True):
    if evening:
        interior(cv, ('#3e2a3e', '#6a4052'), ('#3a2630', '#22161c'), 282)
        window(cv, 420, 50, 590, 180, 'night', t)
    else:
        interior(cv, ('#d6b8a8', '#ecd2c0'), ('#9a7460', '#7a5848'), 282)
        window(cv, 420, 50, 590, 180, 'day', t)
    lamp(cv, 60, 170, True)
    # sofa
    sc = C('#5a3a58', '#7a4e70', '#9a6a8a')
    cv.rect(140, 190, 400, 230, sc[1]); cv.rect(140, 225, 400, 290, sc[0])
    cv.rect(130, 210, 160, 290, sc[2]); cv.rect(380, 210, 410, 290, sc[2])
    cv.rect(160, 230, 270, 250, sc[2]); cv.rect(272, 230, 380, 250, sc[2])
    # rug + plant
    cv.ellipse(300, 330, 230, 22, hexc('#814F63') if evening else hexc('#c98a7c'))
    cv.rect(590, 230, 620, 282, hexc('#8a4a3a'))
    for k in range(6):
        cv.ellipse(605 + (k - 3) * 6, 220 - (k % 3) * 10, 9, 5, hexc('#4a7a5a'), ang=k * .6)


def nursery(cv, t, prog=1.0):
    interior(cv, ('#e8d6c8', '#f6e8da'), ('#c0a08a', '#a08470'), 284)
    window(cv, 60, 60, 180, 170, 'day', t, frame=hexc('#f0f0f0'))
    # wallpaper stars
    for k in range(30):
        x = (k * 53) % 620 + 10; y = (k * 37) % 220 + 10
        if not (50 < x < 190 and 50 < y < 180):
            cv.px(x, y, hexc('#e0b88a')); cv.px(x + 1, y, hexc('#e0b88a'))
    if prog > 0.15:  # shelf
        cv.rect(250, 90, 360, 94, hexc('#b08a6a'))
        for k in range(int(4 * clamp((prog - .15) / .3))):
            cv.rect(256 + k * 24, 70, 272 + k * 24, 90, [hexc('#f4c7a4'), hexc('#a8c4d8'), hexc('#dc969c'), hexc('#f4e2a0')][k])
    if prog > 0.35:  # crib
        cx = 470
        cv.rect(cx - 80, 200, cx + 80, 206, hexc('#b88a68')); cv.rect(cx - 80, 250, cx + 80, 256, hexc('#b88a68'))
        for k in range(17):
            cv.rect(cx - 80 + k * 10, 200, cx - 78 + k * 10, 256, hexc('#b88a68'))
        cv.rect(cx - 84, 190, cx - 78, 300, hexc('#8a6448')); cv.rect(cx + 78, 190, cx + 84, 300, hexc('#8a6448'))
        cv.line(cx, 60, cx, 120, hexc('#a08470'))
        for k in range(4):
            a = t * .8 + k * 1.57
            cv.disc(cx + 26 * math.cos(a), 125 + 4 * math.sin(a), 4, [hexc('#f4c78b'), hexc('#a8c4d8'), hexc('#dc969c'), hexc('#ffffff')][k])
    if prog > 0.6:  # tiny clothes on a line
        cv.line(230, 130, 370, 136, hexc('#a08470'))
        for k in range(4):
            x = 245 + k * 32
            cv.poly([(x, 132), (x + 18, 133), (x + 16, 152), (x + 2, 152)], [hexc('#f4e2a0'), hexc('#a8dcc8'), hexc('#f4c0c3'), hexc('#c8d8f0')][k])


def clinic(cv, t):
    interior(cv, ('#cfe0e6', '#e6f0f2'), ('#9ab0b8', '#7a909a'), 284)
    cv.rect(40, 60, 140, 140, (250, 252, 252)); cv.rect(40, 60, 140, 70, hexc('#5a9ab0'))
    for k in range(4):
        cv.rect(50, 80 + k * 14, 128 - (k % 2) * 20, 84 + k * 14, hexc('#a8c8d4'))
    cv.rect(150, 225, 420, 240, hexc('#e8eef0')); cv.rect(150, 240, 420, 250, hexc('#a8b8c0'))
    for x in (170, 400):
        cv.rect(x - 3, 250, x + 3, 300, hexc('#8a9aa2'))


def ultrasound_screen(cv, x, y, w, h, t, week=20, show=1.0):
    cv.rect(x - 4, y - 4, x + w + 4, y + h + 4, hexc('#2a3038'))
    cv.rect(x, y, x + w, y + h, (6, 8, 10))
    if show <= 0:
        return
    cx = x + w / 2; cy = y + 10
    sub = Canvas(cv.a)
    # fan-shaped scan area
    for yy in range(int(y + 10), int(y + h - 2)):
        r = yy - cy
        half = r * 0.8
        for xx in range(int(max(x, cx - half)), int(min(x + w, cx + half))):
            n = NOISE_US[(yy * 7 + int(t * 30)) % 256, (xx * 3) % 256]
            v = 30 + n * 50
            cv.a[yy, xx] = (v, v, v + 4)
    # fetal profile in grey
    fx, fy = cx + 4, y + h * 0.62
    g = [(150, 150, 154), (195, 195, 200), (225, 225, 230)]
    cv.ellipse(fx - 12, fy - 6, 13 * show, 11 * show, g[1])
    cv.ellipse(fx + 10, fy + 2, 18 * show, 11 * show, g[0])
    cv.ellipse(fx - 14, fy - 8, 6, 5, g[2])
    cv.line(fx - 2, fy + 4, fx + 6, fy - 4 + 2 * math.sin(t * 3), g[2], 2)
    cv.ellipse(fx + 10, fy + 2, 30, 20, (20, 20, 22), alpha=0)  # noop placeholder
    cv.text(f'{week}W', x + 4, y + 4, (180, 220, 200))


NOISE_US = (np.random.default_rng(5).random((256, 256)) ** 2).astype(np.float32)


def hospital_corridor(cv, t, pan=0.0):
    cv.a[:] = vgradient(C('#c8dade', '#e6eef0'), 0, 200)
    cv.a[200:] = vgradient(C('#9ab4b8', '#6a8488'), 200, H)[200:]
    for i in range(-1, 10):
        x = i * 120 - (pan % 120)
        cv.rect(x + 20, 80, x + 70, 200, hexc('#7ab0b8')); cv.rect(x + 60, 140, x + 64, 146, hexc('#e0e8ea'))
        cv.rect(x + 18, 76, x + 72, 80, hexc('#5a8a90'))
        cv.rect(x + 80, 20, x + 110, 26, (255, 255, 250))
    cv.rect(0, 196, W, 200, hexc('#5a8a90'))
    for i in range(-1, 14):
        x = i * 60 - (pan * 1.4 % 60)
        cv.line(x, 200, x - 60, H, hexc('#7a9498'))


def delivery_room(cv, t, light=1.0):
    interior(cv, ('#d2dce0', '#e8eef0'), ('#9aacb2', '#7a8c92'), 284)
    window(cv, 470, 50, 600, 170, 'morning' if light > .5 else 'night', t, frame=hexc('#e6eef0'))
    cv.rect(40, 70, 110, 130, hexc('#2a3038'))
    for k in range(70):
        x = 44 + k; yv = 100 + (10 * math.sin((k + t * 40) * 0.25) if (k + int(t * 40)) % 23 < 4 else 0)
        cv.px(x, yv, hexc('#7ae0a0'))
    cv.rect(72, 130, 76, 230, hexc('#8a9aa2'))


def car_interior_night(cv, t):
    cv.a[:] = vgradient(C('#0c0e1c', '#1a1c34', '#2a2440'))
    for k in range(6):
        x = (W + 100) - ((t * 260 + k * 160) % (W + 300))
        cv.add_light(x, 80, 60, (120, 100, 50), 0.7)
    cv.rect(0, 0, W, 40, hexc('#0a0a12'))
    cv.rect(0, 230, W, H, hexc('#141220'))
    cv.rect(260, 40, 280, 230, hexc('#0a0a12'))


# ======================================================================== microscopic worlds
def tubule_field(cv, t, zoom=1.0, cx=320, cy=180, glow_idx=None):
    cv.a[:] = radial(C('#2a4a66', '#1e3a56', '#173450'), cx, cy, 420, noise=.15)
    r = np.random.default_rng(21)
    rad = 46 * zoom
    sp = 98 * zoom
    for i in range(-5, 6):
        for j in range(-4, 5):
            x = cx + (i + (j % 2) * .5) * sp + (r.random() - .5) * 20 * zoom
            y = cy + j * sp * .86 + (r.random() - .5) * 20 * zoom
            if -rad * 1.5 < x < W + rad * 1.5 and -rad * 1.5 < y < H + rad * 1.5:
                hl = glow_idx == (i, j)
                cv.disc(x, y, rad + 3 * zoom, hexc('#173450'))
                cv.disc(x, y, rad, hexc('#2e6e8e') if not hl else hexc('#3f8fb0'))
                # concentric cell layers
                for k in range(int(10 + 8 * zoom)):
                    th = k / (10 + 8 * zoom) * 6.283 + i
                    cv.disc(x + rad * .8 * math.cos(th), y + rad * .8 * math.sin(th), max(1, 5 * zoom), hexc('#63CFEB'))
                    cv.disc(x + rad * .58 * math.cos(th + .2), y + rad * .58 * math.sin(th + .2), max(1, 4 * zoom), hexc('#4aaed0'))
                cv.disc(x, y, rad * .35, hexc('#173450'))
                for k in range(6):
                    th = k + t * .3
                    cv.line(x, y, x + rad * .3 * math.cos(th), y + rad * .3 * math.sin(th), hexc('#E6F4FC'))


def factory_bg(cv, t, pan=0.0):
    """Inside a seminiferous tubule: wall at the bottom, maturing cells rising to the lumen."""
    cv.a[:] = vgradient(C('#0f2238', '#173450', '#1e4766'), 0, H, noise=.12, ox=pan * .2)
    # back layer cell sheet
    for row, (yb, rr, col, k) in enumerate([(300, 16, '#247B9B', .6), (262, 13, '#2f8fb0', .8), (230, 10, '#46a8c8', 1.0)]):
        n = int(W / (rr * 1.7)) + 4
        for i in range(n):
            x = (i * rr * 1.75 - pan * k) % (W + rr * 4) - rr * 2
            y = yb + 4 * math.sin(i * 1.3 + row)
            cv.shaded_ellipse(x, y, rr, rr * .85, C('#173450', col, '#63CFEB', '#a8e6f5'), outline=hexc('#0f2238'))
            if rr > 11:
                cv.disc(x - 2, y - 1, rr * .35, hexc('#173450'))
    cv.a[318:] = vgradient(C('#0f2238', '#0a1628'), 318, H)[318:]


def duct_tunnel(cv, t, pan, cols=None, pulse=0.0, speed_lines=0.0):
    cols = cols or C('#2a1f3e', '#3d2e5c', '#5a4680', '#7a66a8')
    cv.a[:] = vgradient([cols[2], cols[1], cols[0], cols[1], cols[2]], 0, H, noise=.08, ox=pan)
    # muscular rings
    for i in range(-1, 12):
        x = i * 64 - (pan % 64)
        sq = 1 + 0.12 * pulse * math.sin(t * 8 - i)
        cv.ellipse(x, 22 * sq, 30, 26, cols[3]); cv.ellipse(x, 22 * sq, 24, 18, cols[2])
        cv.ellipse(x, H - 22 * sq, 30, 26, cols[3]); cv.ellipse(x, H - 22 * sq, 24, 18, cols[2])
    if speed_lines:
        r = np.random.default_rng(3)
        for k in range(int(40 * speed_lines)):
            y = 50 + r.random() * 260
            x = (r.random() * 1400 - t * 900 * (0.5 + r.random())) % (W + 200) - 100
            cv.line(x, y, x + 30 + 40 * r.random(), y, cols[3])


def desert_bg(cv, t, pan=0.0, storm=0.0):
    """Fantasy 'acid desert' - a visual metaphor for the acidic environment."""
    cv.a[:] = vgradient(C('#572838', '#7a3040', '#B94D37', '#E78A35', '#FFD07B'), 0, 200, noise=.08, ox=t * 5)
    cv.glow(470 - pan * .05, 120, 120, hexc('#FFD07B'), .6)
    cv.disc(470 - pan * .05, 120, 20, hexc('#ffe7b0'))
    layers = [(170, 26, '#8a3a3a', .15, .011), (200, 22, '#a8483a', .3, .014), (238, 20, '#c8603a', .55, .018),
              (282, 18, '#e07a3a', .8, .02), (325, 16, '#572838', 1.2, .026)]
    for k, (yb, amp, col, par, fr) in enumerate(layers):
        xs = np.arange(W) + pan * par
        ys = yb + amp * np.sin(xs * fr + k * 1.7) + amp * .4 * np.sin(xs * fr * 2.7 + k)
        c = hexc(col); cl = lerpc(c, hexc('#FFD07B'), .25)
        for x in range(W):
            y0 = int(ys[x])
            if y0 < H:
                cv.a[y0:, x] = c
                cv.a[y0:y0 + 2, x] = cl
        # cellular bumps on ridges (organic, not sand)
        r = np.random.default_rng(k)
        for i in range(18):
            bx = (r.random() * 1600 - pan * par) % (W + 80) - 40
            byi = int(np.clip(bx, 0, W - 1))
            cv.shaded_ellipse(bx, ys[byi] + 4, 7 + k * 2, 5 + k, C(lerpc(c, (0, 0, 0), .3), c, cl), outline=lerpc(c, (0, 0, 0), .45))
    # mesas made of stacked cells
    for i, mx in enumerate((120, 520, 900)):
        x = mx - pan * .45
        if -80 < x < W + 80:
            for j in range(5):
                cv.shaded_ellipse(x + (j % 2) * 8, 230 - j * 14, 26 - j * 2, 10, C('#572838', '#8a3a3a', '#b94d37', '#e78a35'), outline=hexc('#3a1a28'))
    # shimmering particles (acidity metaphor)
    r = np.random.default_rng(5)
    for k in range(int(60 + 140 * storm)):
        x = (r.random() * W - t * (20 + 400 * storm) * (0.5 + r.random())) % W
        y = (r.random() * H + math.sin(t * 2 + k) * 6) % H
        cv.px(x, y, hexc('#FFD07B') if k % 3 else hexc('#ffffff'))
        if storm > .3:
            cv.line(x, y, x + 8 * storm, y, hexc('#e78a35'))


def maze_bg(cv, t, pan=0.0, clarity=0.0, panY=0.0):
    """Cervical mucus as a translucent living maze. clarity 0..1 -> more aligned channels."""
    cv.a[:] = vgradient(C('#0f2a30', '#183F46', '#20525a', '#183F46'), 0, H, noise=.1, ox=pan * .3)
    cols = [hexc('#1f4c54'), hexc('#2c6670'), hexc('#4f9ea0'), hexc('#81C8BC'), hexc('#CBF3EA')]
    r = np.random.default_rng(17)
    for layer in range(4):
        par = 0.3 + layer * 0.3
        nfib = 8 - layer
        for f in range(nfib):
            y0 = r.random() * H
            ph = r.random() * 6.28
            amp = (40 + 60 * r.random()) * (1 - .75 * clarity)
            fr = 0.008 + 0.01 * r.random()
            yc = y0 * (1 - clarity) + (40 + (f % 6) * 56) * clarity
            pts = []
            for x in range(-20, W + 21, 8):
                xx = x + pan * par
                pts.append((x, yc + amp * math.sin(xx * fr + ph + t * .2) - panY * par))
            col = cols[min(4, layer + 1)]
            w = 2 + layer * 2
            cv.polyline(pts, cols[layer], w + 1)
            cv.polyline([(p[0], p[1] - (1 if w > 1 else 0)) for p in pts], col, max(1, w - 1))
    for k in range(40):
        x = (r.random() * W - pan * .5) % W; y = r.random() * H
        cv.disc(x, y, 1 + (k % 3), cols[3], alpha=0.5)


def maze_landmark(cv, x, y, t, s=1.0):
    """The recognisable knot-shaped mucus formation they keep passing."""
    for k in range(3):
        a = t * .6 + k * 2.09
        cv.ring(x + 10 * s * math.cos(a), y + 10 * s * math.sin(a), 16 * s, 3 * s, hexc('#81C8BC'))
    cv.ring(x, y, 16 * s, 2 * s, hexc('#CBF3EA'))
    cv.glow(x, y, 26 * s, hexc('#f2ffd8'), .7)
    cv.disc(x, y, 5 * s, hexc('#f6ffb8'))
    cv.disc(x - 1.5 * s, y - 1.5 * s, 1.5 * s, (255, 255, 255))


def uterus_bg(cv, t, pan=0.0, pulse=0.0, panY=0.0):
    cv.a[:] = vgradient(C('#18213D', '#2a2450', '#3a2c62', '#543C79'), 0, H, noise=.12, ox=pan * .2)
    # light shafts
    for k in range(4):
        x = 100 + k * 150 - pan * .1
        cv.poly([(x, 0), (x + 30, 0), (x + 90, H), (x + 40, H)], hexc('#6a4a8a'), alpha=0.25)
    # vast folded walls
    for layer, (base, amp, col, par) in enumerate([(70, 30, '#3a2c62', .2), (30, 25, '#543C79', .45), (0, 22, '#7a4a88', .8)]):
        xs = np.arange(W) + pan * par
        top = base + amp * np.sin(xs * .013 + layer) + 8 * np.sin(xs * .05 + t * .6 * (1 + pulse))
        bot = H - base - amp * np.sin(xs * .011 + layer * 2) - 8 * np.sin(xs * .045 - t * .7 * (1 + pulse))
        c = hexc(col); cl = lerpc(c, hexc('#A64C78'), .5)
        for x in range(W):
            a0 = int(top[x] - panY * par); b0 = int(bot[x] - panY * par)
            if a0 > 0:
                cv.a[:max(0, min(H, a0)), x] = c; cv.a[max(0, min(H - 1, a0)), x] = cl
            if b0 < H:
                cv.a[max(0, b0):, x] = c; cv.a[max(0, min(H - 1, b0)), x] = cl
    r = np.random.default_rng(9)
    for k in range(50):
        x = (r.random() * W - pan * .6 + math.sin(t + k) * 4) % W; y = (r.random() * H + t * 6) % H
        cv.px(x, y, hexc('#F2AE5D') if k % 4 == 0 else hexc('#A64C78'))


def oviduct_bg(cv, t, pan=0.0, warm=0.0):
    base = C('#3F365C', '#5a3e6a', '#7a4f78', '#A479B1') if warm < .5 else C('#4a3050', '#7a4a60', '#b0705a', '#F5C66B')
    cv.a[:] = vgradient([base[2], base[1], base[0], base[1], base[2]], 0, H, noise=.1, ox=pan * .3)
    for side in (0, 1):
        for i in range(-1, 40):
            x = i * 18 - (pan % 18)
            y = 28 if side == 0 else H - 28
            sgn = 1 if side == 0 else -1
            cv.ellipse(x, y - sgn * 14, 12, 16, base[3])
            for c in range(3):  # cilia beating
                cx = x - 6 + c * 6
                a = 0.5 * math.sin(t * 7 + i * .6 + c)
                cv.line(cx, y, cx + 8 * math.sin(a), y + sgn * 10 * math.cos(a), base[3])


def particles_bg(cv, t, cols, n=90, seed=2, speed=6):
    r = np.random.default_rng(seed)
    for k in range(n):
        x = (r.random() * W + math.sin(t * .4 + k) * 10) % W
        y = (r.random() * H - t * speed * (0.5 + r.random())) % H
        c = cols[k % len(cols)]
        if k % 7 == 0:
            cv.disc(x, y, 1.5, c)
        else:
            cv.px(x, y, c)


def egg_space(cv, t, pan=0.0):
    cv.a[:] = radial(C('#6a4a6a', '#4a3a60', '#3F365C', '#241e3a'), 330 - pan * .2, 180, 460, noise=.1)
    particles_bg(cv, t, [hexc('#F5C66B'), hexc('#FFF1BE'), hexc('#A479B1')], 120, 4, 5)


def embryo_space(cv, t):
    cv.a[:] = radial(C('#f0b8b0', '#dc969c', '#a8687a', '#6a3a52'), 320, 180, 420, noise=.12, ox=t * 3)
    particles_bg(cv, t, [hexc('#FFF1DD'), hexc('#F4C7A4')], 60, 6, 3)


def womb_bg(cv, t):
    cv.a[:] = radial(C('#c86a6a', '#a04a5a', '#814F63', '#4a2838'), 320, 190, 400, noise=.1, ox=t * 2)
    for k in range(6):
        a = k * 1.05 + t * .05
        cv.line(320 + 400 * math.cos(a), 180 + 300 * math.sin(a), 320 + 150 * math.cos(a + .3), 180 + 110 * math.sin(a + .3), hexc('#6a3048'), 3)
    particles_bg(cv, t, [hexc('#F4C7A4'), hexc('#ffd0c0')], 40, 7, 2)


def endometrium(cv, t, y0=250, pan=0.0):
    cols = C('#6a2e46', '#8a3e58', '#b0586a', '#d47e84')
    cv.a[y0:] = vgradient(cols[::-1], y0, H)[y0:]
    for i in range(-1, 30):
        x = i * 26 - pan % 26
        cv.shaded_ellipse(x, y0 + 6 + 3 * math.sin(i), 15, 11, cols, outline=hexc('#4a1e30'))
    for i in range(-1, 20):
        x = i * 40 + 13 - pan % 40
        cv.line(x, y0 + 20, x + 6, H, hexc('#a03050'))
