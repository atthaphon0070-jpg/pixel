"""BioPixel EP.21 -- Monsters Under The Bedsheet: scene choreography.
All times are absolute seconds on the original narration master timeline."""
import math
import random
import numpy as np
from PIL import Image, ImageDraw
from bp_lib import *
from ep21_env import *

FPS = 30
DURATION = 50.0
ENV = {}
MOUTH = None          # per-frame narration envelope (set by renderer)
HERO_LINES = [(2.98, 4.30), (11.90, 14.35), (21.90, 24.36), (30.78, 32.90), (37.10, 38.15), (43.45, 46.42)]

def talk(t):
    if MOUTH is None:
        return 0.0
    for a, b in HERO_LINES:
        if a <= t <= b:
            i = min(int(t * FPS), len(MOUTH) - 1)
            return float(MOUTH[i])
    return 0.0

def blink(t, period=2.7, off=0.0):
    return ((t + off) % period) < 0.09

# --------------------------------------------------------------------------
def init_env():
    if ENV:
        return
    ENV['A'] = build_area('A', ww=560, seed=11)
    ENV['B'] = build_area('B', ww=900, seed=22)
    ENV['C'] = build_area('C', ww=760, seed=33)
    ENV['D'] = build_area('D', ww=1700, seed=44)
    ENV['V'] = build_area('V', ww=480, seed=55)
    ENV['bedroom'] = build_bedroom()
    ENV['sheet'] = build_sheet_macro()
    ENV['vac_h'] = build_vacuum_human()
    ENV['comp'] = build_compartment()
    ENV['pile'] = lint_pile(20, seed=8)
    # --- B set pieces: fork divider, dead-end wall, hanging loop fibre
    P = ENV['B']['P']
    s = rgba(900, 640)
    d = ImageDraw.Draw(s)
    pb = fiber_pal(P['mid'], outline=P['o'], rim=P['rim'])
    draw_yarn(d, [(300, 306), (380, 300), (470, 304), (580, 298), (640, 302)], 8, pb, seed=5)
    draw_yarn(d, [(486, 60), (478, 160), (488, 240), (480, 300)], 11, pb, seed=6)
    draw_yarn(d, [(345, -10), (352, 150), (356, 260)], 3.5, fiber_pal(mixc(P['mid'], P['shade'], .3), outline=P['o']), seed=7, taper=False)
    ENV['Bset'] = s
    # --- A close-up giant noodle
    PA = ENV['A']['P']
    n = rgba(360, 640)
    draw_yarn(ImageDraw.Draw(n), [(-60, 120), (60, 220), (120, 330), (100, 470), (40, 600)], 26,
              fiber_pal(PA['mid'], outline=PA['o']), seed=9, twist=.08)
    ENV['noodle'] = n
    # --- D set pieces: slide fibre, gap fibres
    P = ENV['D']['P']
    pd = fiber_pal(P['mid'], outline=P['o'], rim=P['rim'])
    s = rgba(1700, 640)
    d = ImageDraw.Draw(s)
    draw_yarn(d, [(780, 470), (840, 370), (900, 352), (960, 360), (1010, 470)], 12, pd, seed=12)   # slide arch
    ENV['Dset'] = s
    g = rgba(1700, 640)
    d = ImageDraw.Draw(g)
    big = fiber_pal(mixc(P['mid'], P['fg'], .25), outline=P['o'], rim=P['rim'])
    draw_yarn(d, [(1300, -30), (1330, 150), (1338, 280), (1336, 304)], 19, big, seed=13, twist=.09)
    draw_yarn(d, [(1350, 480), (1340, 420), (1338, 372)], 19, big, seed=14, twist=.09)
    ENV['Dgap'] = g
    # --- lint cluster sprite
    lc = rgba(90, 80)
    draw_lint(ImageDraw.Draw(lc), 45, 44, 30, [C['lint'], C['swhite'], mixc(C['lint'], C['dpurple'], .4), (150, 140, 160)], n=70, seed=3)
    ENV['lintc'] = lc
    # --- skin flakes
    for k, R in ((1, 22), (2, 9), (3, 6)):
        f = rgba(int(R * 3), int(R * 2.4))
        draw_flake(ImageDraw.Draw(f), f.width / 2, f.height / 2, R, seed=k)
        ENV['flake%d' % k] = f
    ENV['MITE_DARK'] = {k: (darker(v, .38) if k not in ('eye', 'pupil') else v) for k, v in MITE_PAL.items()}
    ENV['MITE_DARK']['eye'] = (255, 214, 120)
    ENV['MITE_DARK']['pupil'] = (110, 18, 20)
    ENV['MITE_DARK']['rim'] = (120, 80, 50)

# --------------------------------------------------------------------------
def crop_layer(layer, x, w=360):
    if isinstance(layer, np.ndarray):
        ww = layer.shape[1]
        x = int(clamp(x, 0, ww - w))
        return Image.fromarray(layer[:, x:x + w]).convert('RGBA')
    ww = layer.width
    x = int(clamp(x, 0, ww - w))
    return layer.crop((x, 0, x + w, 640))

def area_base(A, cam, extra=(), dy=0, bgpar=.25, farpar=.5, shadow=None):
    img = crop_layer(A['bg'], cam * bgpar)
    if shadow:
        shadow(img)
    img.alpha_composite(crop_layer(A['far'], cam * farpar), (0, dy // 2))
    img.alpha_composite(crop_layer(A['mid'], cam), (0, dy))
    for L in extra:
        img.alpha_composite(crop_layer(L, cam), (0, dy))
    return img

def area_fg(img, A, cam, dy=0, par=1.35):
    ww = A['ww']
    x = (cam * par) % (ww - 360)
    img.alpha_composite(crop_layer(A['fg'], x), (0, dy))

def put_hero(img, x, y, s, rot=0, **kw):
    spr = hero_sprite(s, **kw)
    spr = rot_nearest(spr, rot)
    paste(img, spr, x, y)

def put_mite(img, x, y, S, rot=0, **kw):
    spr = mite_sprite(S, **kw)
    spr = rot_nearest(spr, rot)
    paste(img, spr, x, y)

def droplet(img, x, y, r, t=0):
    ov = rgba(int(r * 2 + 6), int(r * 2 + 6))
    d = ImageDraw.Draw(ov)
    c = ov.width / 2
    ell(d, c, c, r, r, (190, 230, 255, 70), outline=(225, 248, 255, 230))
    d.arc([c - r + 3, c - r + 3, c + r - 3, c + r - 3], 200, 260, fill=(255, 255, 255, 255), width=2)
    d.point((round(c + r * .4), round(c + r * .5)), fill=(255, 255, 255, 220))
    paste(img, ov, x, y)

def shadow_ground(img, x, y, rx, ry=None, a=110):
    ov = rgba(int(rx * 2 + 2), int((ry or rx * .3) * 2 + 2))
    ell(ImageDraw.Draw(ov), ov.width / 2, ov.height / 2, rx, ry or rx * .3, (10, 8, 16, a))
    paste(img, ov, x, y)

def darken(img, amount, color=(8, 6, 12), grad=None):
    arr = np.array(img.convert('RGB'))
    if grad is None:
        m = np.full(arr.shape[:2], amount)
    else:
        m = grad * amount
    arr = dither_mix(arr, color, m)
    return Image.fromarray(arr).convert('RGBA')

def light(img, cx, cy, r, color, amount):
    arr = np.array(img.convert('RGB'))
    arr = dither_mix(arr, color, radial(360, 640, cx, cy, r, 1.3) * amount)
    return Image.fromarray(arr).convert('RGBA')

_TOPGRAD = np.repeat(np.clip(1 - np.linspace(0, 1, 640) * 1.6, 0, 1)[:, None], 360, 1)

def speed_lines(d, t, n=14, col=(255, 255, 255), vx=-1, vy=0, seed=1, area=(0, 60, 360, 470), L=30):
    rnd = random.Random(seed)
    for i in range(n):
        x0 = rnd.uniform(area[0], area[2])
        y0 = rnd.uniform(area[1], area[3])
        sp = rnd.uniform(500, 900)
        x = (x0 + vx * t * sp) % 420 - 30
        y = (y0 + vy * t * sp) % 700 - 30
        d.line([(round(x), round(y)), (round(x - vx * L), round(y - vy * L))], fill=col, width=1)

def burst(d, x, y, t, t0, n=14, cols=((255, 255, 255),), speed=90, grav=200, seed=0, life=.6, size=2):
    u = t - t0
    if u < 0 or u > life:
        return
    rnd = random.Random(seed)
    for i in range(n):
        a = rnd.uniform(-math.pi, 0) if grav > 0 else rnd.uniform(0, 6.28)
        sp = speed * rnd.uniform(.4, 1.2)
        px = x + math.cos(a) * sp * u
        py = y + math.sin(a) * sp * u + .5 * grav * u * u
        s = max(1, int(size * (1 - u / life) + .5))
        d.rectangle([round(px), round(py), round(px) + s - 1, round(py) + s - 1], fill=cols[i % len(cols)])

def ring(d, x, y, t, t0, rmax=30, life=.3, col=(255, 255, 255), flat=.35):
    u = (t - t0) / life
    if 0 <= u <= 1:
        r = rmax * ease_out(u)
        ell(d, x, y, r, r * flat, None, outline=col)

# --------------------------------------------------------------------------
# SCENES -- each returns (RGBA image, meta)
# --------------------------------------------------------------------------
def s1a_flight(t):
    """0.00-1.10  tracking shot: hero in droplet rockets toward the bed"""
    bed = ENV['bedroom']
    u = seg(t, 0, 1.1)
    camy = int(lerp(120, 330, u))
    camx = 0
    img = bed.crop((0, camy, 360, camy + 640)).convert('RGBA')
    # motion feel: dithered dim + streaks
    img = darken(img, .25, color=(60, 70, 110))
    d = ImageDraw.Draw(img)
    speed_lines(d, t, n=26, col=(236, 240, 255), vx=-.55, vy=-.83, seed=3, area=(0, 0, 360, 640), L=40)
    hx = lerp(110, 230, ease_io(u)) + math.sin(t * 9) * 3
    hy = lerp(180, 330, ease_io(u))
    # trail
    for k in range(10):
        tx, ty = hx - 9 * k * .55 - 20, hy - 9 * k * .83 - 26
        disc(d, tx, ty, max(5 - k * .45, 1), (220, 245, 255) if k % 2 == 0 else (160, 210, 240))
    ex = 'wheee' if t < .72 else expr_blend('wheee', 'shock', seg(t, .72, .82))
    put_hero(img, hx, hy, 17, rot=-38, f=1, t=t, ex=ex, look=(.6, .6) if t > .72 else (.3, 0), tail_speed=16, tail_wave=1.4)
    droplet(img, hx, hy, 30, t)
    if t > .78:
        fx_exclaim(d, int(hx + 26), int(hy - 52), s=3)
    return img, dict(vig=.35, shake=[(0, 1.1, 1)])

def s1b_bed(t):
    """1.10-2.15 wide: droplet streaks onto the bedsheet; crash-zoom at impact"""
    bed = ENV['bedroom']
    camy = int(lerp(300, 360, smooth(seg(t, 1.1, 1.9))))
    img = bed.crop((0, camy, 360, camy + 640)).convert('RGBA')
    d = ImageDraw.Draw(img)
    ix, iy = BED_IMPACT[0], BED_IMPACT[1] - camy
    TI = 1.95
    if t < TI:
        u = seg(t, 1.1, TI)
        for k in range(12):
            uu = max(u - k * .018, 0)
            x = lerp(20, ix, uu)
            y = lerp(40, iy, uu ** 1.6)
            c = (255, 255, 255) if k < 2 else (200, 236, 255) if k < 6 else (170, 200, 235)
            disc(d, x, y, max(3 - k * .25, .6), c)
        x = lerp(20, ix, u)
        y = lerp(40, iy, u ** 1.6)
        disc(d, x, y, 4, (230, 250, 255), outline=(40, 60, 90))
        d.point((round(x - 1), round(y - 1)), fill=(255, 255, 255))
    else:
        ring(d, ix, iy, t, TI, 26, .25, (255, 255, 255))
        ring(d, ix, iy, t, TI + .04, 40, .3, (200, 236, 255))
        burst(d, ix, iy, t, TI, n=16, cols=((255, 255, 255), (200, 236, 255)), speed=70, grav=260, seed=2, life=.3)
    zoom = None
    if t >= TI:
        z = 1 + 7 * ease_in(seg(t, TI, 2.15))
        zoom = (z, ix, iy)
    return img, dict(vig=.25, zoom=zoom, shake=[(TI, 5, 3)])

def s1c_land(t):
    """2.15-2.95 micro: tumble out of the burst droplet, crash onto the weave"""
    A = ENV['A']
    cam = 80
    img = area_base(A, cam)
    d = ImageDraw.Draw(img)
    TL = 2.42
    hx = lerp(150, 182, seg(t, 2.15, TL))
    if t < TL:
        hy = lerp(-30, 430, ease_in(seg(t, 2.15, TL)))
        rot = -540 * seg(t, 2.15, TL)
        sx = sy = 1
        ex = 'shock'
    else:
        b = seg(t, TL, 2.72)
        hy = 432 - math.sin(b * math.pi) * 34 * (1 - b) if b < 1 else 432
        rot = 0
        sq = max(0, 1 - (t - TL) / .12)
        sx, sy = 1 + .35 * sq, 1 - .3 * sq
        ex = 'dizzy'
    shadow_ground(img, hx, 446, 16 * (1 if t > TL else seg(t, 2.25, TL)))
    look = (math.cos(t * 14), math.sin(t * 14)) if t > TL else (0, -1)
    put_hero(img, hx, hy, 14, rot=rot, f=1, t=t, ex=ex, look=look, sx=sx, sy=sy, tail_speed=14)
    if t < 2.3:
        droplet(img, hx, hy, 26)
    # droplet bursts into stylised pixel beads at first contact
    burst(d, hx, 438, t, TL, n=22, cols=((235, 250, 255), (180, 225, 250), (255, 255, 255)), speed=120, grav=420, seed=5, life=.45, size=3)
    ring(d, hx, 446, t, TL, 46, .3, (235, 250, 255), .25)
    if t > 2.55:
        for k in range(3):
            a = t * 7 + k * 2.09
            fx_sparkle(d, int(hx + math.cos(a) * 18), int(hy - 18 + math.sin(a) * 5), 2, (255, 240, 160))
    area_fg(img, A, cam)
    return img, dict(vig=.3, shake=[(TL, 6, 4)])

def s1d_noodles(t):
    """2.95-4.95 close: 'Why is the floor made of noodles?!' + taste-test gag"""
    A = ENV['A']
    cam = 150
    img = area_base(A, cam)
    img.alpha_composite(ENV['noodle'])
    d = ImageDraw.Draw(img)
    tk = talk(t)
    hx, hy, rot = 238, 300, 0
    look = (-1, .1)
    ex = 'confused'
    if t < 3.0:
        ex = 'curious'
    elif t < 4.3:
        ex = 'confused'
        if t > 3.85:
            look = (-.35, .15)   # turns to the audience on "noodles?!"
        rot = math.sin(t * 3) * 3
    elif t < 4.62:
        u = seg(t, 4.3, 4.5)
        hx = lerp(238, 172, ease_io(u))
        ex = 'curious'
        look = (-1, .2)
        rot = 8 * u
        if t > 4.48:
            ex = dict(EXPR['shock'])
            ex['mo'] = .9 if t < 4.53 else .05
            ex['mouth'] = 'scream' if t < 4.53 else 'flat'
            ex['lid'] = (.6, .6)
            ex['pupil'] = .45
            ex['esc'] = 1.0
            ex['brow'] = (-6, -6, .2, .2)
    else:
        u = seg(t, 4.62, 4.8)
        hx = lerp(172, 222, ease_out(u))
        ex = 'yuck'
        look = (-.2, .2)
        rot = math.sin(t * 40) * 5 * (1 - seg(t, 4.62, 4.95))
    put_hero(img, hx, hy, 30, rot=rot, f=-1, t=t, ex=ex, look=look, talk=tk, tail_speed=6, tail_wave=.8)
    if 3.25 < t < 4.3:
        k = int(clamp((t - 3.25) / .06, 0, 3))
        fx_question(d, int(hx + 26), int(hy - 66), s=3 if t < 3.9 else 4)
    if 3.95 < t < 4.3:
        fx_question(d, int(hx - 6), int(hy - 82), s=3)
    # chomp crumbs + stink squiggles
    burst(d, 138, 300, t, 4.5, n=10, cols=((239, 230, 215), (185, 175, 210)), speed=60, grav=260, seed=9, life=.4)
    if t > 4.62:
        for k in range(3):
            xx = hx - 20 + k * 10
            pts = [(xx + math.sin(t * 10 + i * .9 + k) * 2, hy - 46 - i * 3) for i in range(6)]
            d.line(pts, fill=(170, 200, 120), width=1)
    area_fg(img, A, cam)
    return img, dict(vig=.3)

def s2_maze(t):
    """4.95-8.70 Area B: confident wrong turn, bonk, tangle, pretend nothing happened"""
    B = ENV['B']
    xk = [(4.95, 60), (5.45, 250), (5.75, 300), (6.15, 452), (6.25, 446), (6.5, 300), (6.7, 285), (7.0, 395), (7.6, 405), (7.85, 540), (8.7, 650)]
    yk = [(4.95, 330), (5.45, 330), (5.75, 252), (6.15, 236), (6.25, 238), (6.5, 252), (6.7, 360), (7.0, 386), (7.6, 386), (7.85, 360), (8.7, 340)]
    hx = keys(t, xk, smooth)
    hy = keys(t, yk, smooth)
    if 7.0 <= t < 7.6:
        hx = 400 + math.sin(t * 40) * 3 + 6 * seg(t, 7.0, 7.6)
    cam = clamp(hx - 160, 0, B['ww'] - 360)
    img = area_base(B, cam, extra=(ENV['Bset'],))
    d = ImageDraw.Draw(img)
    sx_ = hx - cam
    f, ex, look, sx, sy, rot, tw, ts = 1, 'smug', (.4, 0), 1, 1, 0, 1, 9
    if t < 5.75:
        ex = 'smug'
    elif t < 6.15:
        ex = 'victory'
        look = (1, -.2)
    elif t < 6.55:
        ex = 'dizzy'
        sq = max(0, 1 - (t - 6.15) / .1)
        sx, sy = 1 - .3 * sq, 1 + .2 * sq
        look = (math.cos(t * 16), math.sin(t * 16))
    elif t < 7.0:
        ex = 'deadpan'
        look = (-.6, .2)
    elif t < 7.6:
        ex = 'strain'
        sx = 1 + .15 * abs(math.sin(t * 18))
        ts, tw = 30, 1.8
    elif t < 7.85:
        ex = 'shock'
        rot = -360 * seg(t, 7.6, 7.85)
    else:
        ex = dict(EXPR['whistle'])
        ts = 5
        if t > 8.3:
            ex['lid'] = (1, .25)
            ex['look'] = (-1, .3)
            look = (-1, .3)
    put_hero(img, sx_, hy, 14, rot=rot, f=f, t=t, ex=ex, look=look, sx=sx, sy=sy, tail_speed=ts, tail_wave=tw)
    if 6.15 <= t < 6.6:
        for k in range(4):
            a = t * 8 + k * 1.57
            fx_sparkle(d, int(sx_ + math.cos(a) * 16), int(hy - 16 + math.sin(a) * 5), 2)
        if t < 6.25:
            fx_lines(d, sx_ + 14, hy, 8, n=5, L=6, start=-1.2, spread=2.4)
    if 7.0 <= t < 7.6:
        # loop of the hanging fibre wraps around the tail
        tx = sx_ - 14 * 2.2
        hang = (352 - cam, 260)
        pts = [hang, (tx + 4, hy - 4), (tx, hy + 4)]
        d.line([(round(a), round(b)) for a, b in pts], fill=(30, 30, 50), width=5)
        d.line([(round(a), round(b)) for a, b in pts], fill=mixc(C['fblue'], C['violet'], .3), width=3)
        ell(d, tx, hy, 5, 7, None, outline=(30, 30, 50), width=3)
        ell(d, tx, hy, 5, 7, None, outline=mixc(C['fblue'], C['violet'], .3), width=1)
        fx_sweat(d, sx_ + 14, hy - 14, 2)
    elif t >= 7.6:
        # snapped loop springs back up
        u = seg(t, 7.6, 7.9)
        yb = lerp(hy, 270, ease_out(u))
        d.line([(352 - cam, 260), (352 - cam + math.sin(t * 30) * 6 * (1 - u), yb)], fill=mixc(C['fblue'], C['violet'], .3), width=3)
    if t > 7.95:
        for k, t0 in enumerate((7.95, 8.25)):
            if t > t0:
                u = t - t0
                fx_note(d, int(sx_ + 14 + u * 20), int(hy - 26 - u * 30))
    burst(d, sx_ + 10, hy, t, 7.6, n=10, cols=((212, 219, 229), (135, 163, 193)), speed=80, grav=0, seed=4, life=.35)
    area_fg(img, B, cam)
    return img, dict(vig=.42, shake=[(6.15, 4, 3)])

def s3a_shadows(t):
    """8.70-11.90 Area C: giant shadow, falling dust, hairy legs emerge"""
    A = ENV['C']
    cam = lerp(0, 60, seg(t, 8.7, 11.9))
    def shadow(img):
        u = seg(t, 8.76, 10.6)
        if 0 < u < 1:
            spr = mite_sprite(150, f=1, t=t, walk=t * 4, ex='menace', shadow_only=True)
            a = np.array(spr)
            a[..., 3] = (a[..., 3] * .55).astype(np.uint8)
            paste(img, Image.fromarray(a), lerp(-200, 560, u), 220)
    img = area_base(A, cam, shadow=shadow)
    d = ImageDraw.Draw(img)
    flick = .18 + .12 * math.sin(t * 23) * (1 if 8.76 < t < 10 else 0)
    # hero, small, lower left
    ex = 'whistle' if t < 8.85 else 'curious' if t < 10.4 else 'deadpan'
    look = (1, 0) if t < 10.4 else (.6, -1)
    put_hero(img, 110 - cam * .2, 405, 13, f=1, t=t, ex=ex, look=look, tail_speed=6)
    # legs emerge first: dark mite descending from top-right
    u = seg(t, 9.7, 11.5)
    if u > 0:
        my = lerp(-170, -20, ease_out(u))
        put_mite(img, 300, my, 88, f=-1, t=t, walk=t * 2.2 if u < 1 else 0, ex='menace', pal=ENV['MITE_DARK'], rim=False,
                 blink=blink(t, 2.2, .3), look=(-.6, .7))
    # dust falling from the fibres
    Particles(26, 8, (150, 0, 360, 440), vel=(0, 1), jitter=3, size=(1, 2), cols=((200, 181, 154), (154, 101, 83), (234, 194, 124))).draw(d, t, vel=(-4, 50))
    area_fg(img, A, cam)
    img = darken(img, flick + .15 * seg(t, 9.6, 11.0))
    return img, dict(vig=.55, shake=[(t0, 2, 1) for t0 in np.arange(9.8, 11.5, .45)])

def s3b_great(t):
    """11.90-14.72 'Oh great. My day was going too well.' -> delayed realisation"""
    A = ENV['C']
    cam = 200
    img = area_base(A, cam)
    d = ImageDraw.Draw(img)
    put_mite(img, 330, 70, 100, f=-1, t=t, walk=t * 1.2, ex='menace', pal=ENV['MITE_DARK'], rim=False, blink=blink(t, 2.4), look=(-.8, .8))
    tk = talk(t)
    hx, hy, rot, sy = 130, 330, 0, 1
    if t < 12.92:
        ex, look = 'eyeroll', (.2, -1)
        rot = -4
    elif t < 14.3:
        ex, look = 'sarcastic', (-.55, .1)
        rot = 4 * math.sin(t * 2)
    elif t < 14.45:
        ex, look = 'deadpan', (1, -.7)
    else:
        ex, look = 'terrified', (1, -.6)
        u = seg(t, 14.45, 14.55)
        hy -= 10 * back_out(u)
        sy = 1.12
    put_hero(img, hx, hy, 28, rot=rot, f=1, t=t, ex=ex, look=look, talk=tk, sy=sy, tail_speed=5 if t < 14.45 else 30)
    if 12.75 < t < 13.1:
        u = seg(t, 12.75, 13.1)
        disc(d, hx + 36 + u * 14, hy + 8 - u * 6, 3 + 3 * u, (220, 220, 230))  # sigh puff
    if t > 14.45:
        fx_lines(d, hx, hy - 10, 40, n=7, L=10, col=(255, 240, 200), start=-2.8, spread=2.6, w=2)
        fx_sweat(d, hx - 30, hy - 24, 4)
        fx_exclaim(d, hx + 30, hy - 76, s=4)
    area_fg(img, A, cam)
    img = darken(img, .22)
    return img, dict(vig=.5, shake=[(14.45, 5, 3)])

MITE_W = (395, 262)

def s4a_reveal(t):
    """14.72-16.10 'It's a dust mite!' full lit reveal + label"""
    A = ENV['C']
    cam = 180
    img = area_base(A, cam)
    img = light(img, 260, 170, 230, C['gold'], .45 * seg(t, 14.72, 15.0))
    d = ImageDraw.Draw(img)
    mx, my = MITE_W[0] - cam, MITE_W[1]
    shadow_ground(img, mx, 448, 70, 9, 140)
    put_mite(img, mx, my, 64, f=-1, t=t, walk=math.sin(t * 2) * .3, ex='menace', blink=blink(t, 2.5), look=(-.7, .7))
    put_hero(img, 240 - cam + math.sin(t * 60) * 1, 425, 10, f=1, t=t, ex='terrified', look=(1, -1), tail_speed=30)
    area_fg(img, A, cam)
    img = darken(img, .7 * (1 - seg(t, 14.72, 15.02)))
    labels = [dict(text='HOUSE DUST MITE', x=238, y=100, px=mx, py=my - 62, t0=14.86, t1=16.08, col=C['gold'])]
    return img, dict(vig=.45, labels=labels, shake=[(14.74, 4, 2)])

def s4b_science(t):
    """16.10-21.50 continuous pan: mite eats a shed skin flake; allergen particles"""
    A = ENV['C']
    cam = lerp(180, 300, ease_io(seg(t, 16.1, 17.5)))
    img = area_base(A, cam)
    img = light(img, 260, 170, 230, C['gold'], .45)
    d = ImageDraw.Draw(img)
    # flake on the floor
    FX, FY = 562, 430
    fl = ENV['flake1'].copy()
    bites = int(clamp((t - 17.5) / .55, 0, 7))
    if bites:
        a = np.array(fl)
        for k in range(bites):
            yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
            bx, by = 14 + k * 3.2, 26 + (k % 2) * 6 - 3
            a[((xx - bx) ** 2 + (yy - by) ** 2) < 49, 3] = 0
        fl = Image.fromarray(a)
    paste(img, fl, FX - cam, FY)
    # mite: turns toward the flake, walks over, eats
    if t < 16.45:
        f = -1
        mx = MITE_W[0]
        S = 64
        my = MITE_W[1]
        walk = 0
        ex = 'menace'
    else:
        f = 1
        u = seg(t, 16.45, 17.4)
        mx = lerp(MITE_W[0], 500, ease_io(u))
        S = lerp(64, 56, u)
        my = lerp(MITE_W[1], 318, u)
        walk = t * 9 if u < 1 else 0
        ex = 'menace' if u < 1 else 'chew'
    sq = 1 - .25 * max(0, 1 - abs(t - 16.45) / .06)
    shadow_ground(img, mx - cam, 448, S * 1.1, 9, 140)
    put_mite(img, mx - cam, my, S, f=f, t=t, walk=walk, ex=ex, blink=blink(t, 2.3), look=(.6, .5))
    if t > 17.5:
        burst(d, FX - cam - 22, FY - 6, t, 17.5 + int((t - 17.5) / .55) * .55, n=6, cols=((240, 226, 200), (200, 180, 150)), speed=40, grav=150, seed=int(t / .55), life=.5)
    # allergen-containing particles (waste pellets + fragments) drift up behind the mite
    if t > 19.7:
        rnd = random.Random(31)
        for k in range(9):
            t0 = 19.7 + k * .12
            if t < t0:
                continue
            u = t - t0
            x0 = mx - cam - S * 1.05 + rnd.uniform(-12, 8)
            y0 = my + rnd.uniform(-6, 20)
            x = x0 - u * rnd.uniform(6, 16) + math.sin(u * 3 + k) * 3
            y = y0 - u * rnd.uniform(14, 26)
            r = 2 if k % 3 else 3
            pul = .5 + .5 * math.sin(t * 6 + k)
            halo = mixc(C['orange'], (176, 140, 220), k % 2)
            if pul > .3:
                ell(d, x, y, r + 3, r + 3, None, outline=halo)
            disc(d, x, y, r + .5, (70, 46, 40))
            disc(d, x, y, r - .5, (170, 132, 100))
            d.point((round(x - 1), round(y - 1)), fill=(230, 206, 170))
    # hero peeking from behind a foreground fibre, judging
    put_hero(img, 44, 372, 16, f=1, t=t, ex='judge' if t > 17.8 else 'curious', look=(1, -.1), tail_speed=5)
    pp = fiber_pal((40, 26, 34), outline=(14, 8, 14))
    pp['b'] = (66, 44, 52)
    pp['l'] = (96, 64, 66)
    draw_yarn(ImageDraw.Draw(img), [(4, 300), (12, 380), (8, 470)], 10, pp, seed=77)
    area_fg(img, A, cam)
    labels = [dict(text='DEAD SKIN FLAKES', x=236, y=170, px=FX - cam, py=FY - 18, t0=17.9, t1=19.62, col=C['mbeige'])]
    if t > 19.9:
        labels.append(dict(text='ALLERGENS', x=118, y=150, px=mx - cam - S * 1.2, py=my - 30, t0=19.95, t1=21.48, col=C['orange']))
    return img, dict(vig=.45, labels=labels)

def s4c_hobby(t):
    """21.50-24.90 'Eating dead skin? Dude, get a hobby!' -> awkward mite pause"""
    A = ENV['C']
    cam = 380
    img = area_base(A, cam)
    img = light(img, 300, 140, 220, C['gold'], .4)
    d = ImageDraw.Draw(img)
    mx, my = 286, 300
    shadow_ground(img, mx, 448, 56, 8, 140)
    paused = t > 24.36
    ex = 'blank' if paused else 'chew'
    put_mite(img, mx, my, 50, f=-1, t=t if not paused else 24.36, walk=0, ex=ex, blink=blink(t, 2.4) or (24.45 < t < 24.52) or (24.7 < t < 24.77),
             look=(-.8, .3))
    # flake piece hanging from the mouthparts
    paste(img, ENV['flake2'], mx - 50 - 10, my + 18 + (math.sin(t * 22) * 1 if not paused else 0))
    tk = talk(t)
    rot = 0
    if t < 21.9:
        ex = 'judge'
    elif t < 23.0:
        ex = 'judge'
    elif t < 23.4:
        ex = expr_blend('judge', 'smug', seg(t, 23.0, 23.4))
        rot = -8 * seg(t, 23.0, 23.4)
    else:
        ex = 'smug'
        rot = -8 + 3 * math.sin(t * 4)
    put_hero(img, 104, 318, 26, rot=rot, f=1, t=t, ex=ex, look=(1, -.1) if t < 23.3 or t > 24.36 else (-.4, .1), talk=tk,
             tail_speed=6, tail_curl=1.2 if t > 23.4 else 0)
    if paused:
        n = int(clamp((t - 24.4) / .12, 0, 3))
        fx_bubble(d, mx + 10, my - 92, 28, 14)
        fx_dots(d, mx + 10 - 7, my - 93, n, col=(30, 36, 54), o=(250, 250, 250))
    area_fg(img, A, cam)
    return img, dict(vig=.4)

def s5_charge(t):
    """24.90-26.40 'The monster charges.' awkward smile -> panic flee"""
    A = ENV['C']
    cam = 380
    img = area_base(A, cam)
    img = light(img, 300, 140, 220, C['gold'], .4)
    d = ImageDraw.Draw(img)
    # mite
    if t < 25.15:
        mx, my, S = 286, 300 - 10 * seg(t, 24.9, 25.05), 50
        lu = .6 * seg(t, 24.9, 25.05)
        walk = 0
    elif t < 26.15:
        u = seg(t, 25.15, 26.15)
        mx, my, S = lerp(286, 200, ease_in(u)), lerp(290, 300, u), lerp(50, 60, u)
        lu = 0
        walk = t * 16
    else:
        u = seg(t, 26.15, 26.4)
        mx, my, S = lerp(200, 140, u), lerp(300, 330, u), lerp(60, 86, ease_in(u))
        lu = 0
        walk = t * 18
    shadow_ground(img, mx, 448, S * 1.1, 9, 160)
    put_mite(img, mx, my, S, f=-1, t=t, walk=walk, ex='angry', legs_up=lu, look=(-1, .3))
    if t < 25.15:
        fl_y = lerp(318, 440, ease_in(seg(t, 24.9, 25.15)))
        paste(img, ENV['flake2'], 286 - 60, fl_y)
    if t < 26.0:
        fx_steam(d, int(mx + 10), int(my - 60), t)
        fx_steam(d, int(mx + 30), int(my - 56), t + .3)
    # hero
    if t < 25.15:
        put_hero(img, 104, 318, 26, rot=-8 * (1 - seg(t, 24.9, 25.15)), f=1, t=t, ex=expr_blend('smug', 'deadpan', seg(t, 24.9, 25.15)), look=(1, -.1))
    elif t < 25.9:
        u = seg(t, 25.15, 25.9)
        hx = lerp(104, 70, u)
        put_hero(img, hx, 318, 26, f=1, t=t, ex='awkward', look=(1, -.1), tail_speed=4)
        fx_sweat(d, hx + 30, 290, 4)
    else:
        u = seg(t, 25.9, 26.12)
        hx = lerp(70, -80, ease_in(u))
        put_hero(img, hx, 318, 26, f=-1, t=t, ex='panic', look=(-1, 0), tail_speed=40, tail_wave=1.6)
        speed_lines(d, t, n=10, col=(240, 220, 200), vx=1, vy=0, seed=6, area=(0, 280, 360, 360), L=24)
        burst(d, 70, 330, t, 25.92, n=14, cols=((200, 181, 154), (154, 101, 83)), speed=90, grav=0, seed=12, life=.4, size=3)
    area_fg(img, A, cam)
    if t > 26.1:
        img = darken(img, .35 * seg(t, 26.1, 26.4))
    shakes = [(25.0, 3, 2)] + [(t0, 2, 2) for t0 in np.arange(25.2, 26.4, .18)] + [(26.15, 6, 4)]
    return img, dict(vig=.45, shake=shakes)

# ---- chase (world coords, rendered un-mirrored then flipped) --------------
HX = [(26.4, 220), (26.65, 300), (26.95, 395), (27.3, 520), (27.6, 742), (28.2, 1000), (28.5, 1092), (29.15, 1108), (29.4, 1190), (29.6, 1290), (29.9, 1378), (30.6, 1452)]
HY = [(26.4, 380), (26.62, 392), (26.8, 268), (27.0, 352), (27.3, 382), (27.6, 412), (28.2, 412), (28.35, 386), (28.5, 404), (29.15, 404), (29.4, 380), (29.6, 336), (29.9, 336), (30.3, 372), (30.6, 384)]
MX = [(26.4, 120), (26.68, 228), (26.8, 288), (27.3, 410), (27.7, 620), (28.3, 790), (28.9, 960), (29.4, 1075), (29.8, 1185), (30.1, 1262)]
MY = [(26.4, 360), (26.68, 340), (26.8, 362), (28.2, 362), (28.45, 318), (28.9, 362), (29.2, 350), (29.4, 362)]
GAPX = 1330

def chase_cam(t):
    hx = keys(t, HX, smooth)
    return clamp(hx - 236, 0, 1700 - 360)

def s6_chase(t):
    """26.40-33.30 Area D: dodge, slide, lint, narrow gap, false victory (mirrored so the hero runs left)"""
    D = ENV['D']
    hx = keys(t, HX, smooth)
    hy = keys(t, HY, smooth)
    cam = chase_cam(min(t, 30.6))
    img = area_base(D, cam, extra=(ENV['Dset'],))
    d = ImageDraw.Draw(img)
    # mite
    mx = keys(t, MX, lambda u: u)
    my = keys(t, MY, smooth)
    stuck = t >= 30.1
    if stuck:
        mx = 1262 + math.sin(t * 30) * 2 * (1 - seg(t, 30.1, 30.5))
    lu = 0
    if 26.4 <= t < 26.8:
        lu = .9 * seg(t, 26.45, 26.68) * (1 - seg(t, 26.72, 26.8))
    if stuck:
        mex = 'hurt' if t < 30.55 else 'angry' if t > 31.6 else 'annoyed'
        walk = t * 20 if t > 30.6 else 0
    else:
        mex = 'angry'
        walk = t * 18
    shadow_ground(img, mx - cam, 448, 46, 7, 140)
    put_mite(img, mx - cam, my, 40, f=1, t=t, walk=walk, ex=mex, legs_up=lu, look=(1, .2), blink=stuck and blink(t, 1.9))
    if stuck and t > 30.6:
        fx_steam(d, int(mx - cam - 8), int(my - 40), t)
        fx_steam(d, int(mx - cam + 12), int(my - 44), t + .4)
    # gap fibres (in front of the mite); they bulge when it slams in
    bul = 3 * math.sin((t - 30.1) * 40) * (1 - seg(t, 30.1, 30.5)) if t > 30.1 else 0
    img.alpha_composite(crop_layer(ENV['Dgap'], cam - bul))
    d = ImageDraw.Draw(img)
    # leg-slam impact
    burst(d, 288 - cam + 30, 446, t, 26.8, n=16, cols=((200, 181, 154), (234, 194, 124)), speed=90, grav=300, seed=3, life=.45, size=3)
    ring(d, 288 - cam + 30, 448, t, 26.8, 40, .3, (234, 194, 124), .25)
    # hero
    f = 1
    ex, look, sx, sy, rot, ts, tw = 'panic', (1, 0), 1, 1, 0, 34, 1.5
    if 26.62 < t < 26.95:
        ex, look = 'shock', (-.8, .6)
    elif 27.6 <= t < 28.25:
        ex, sy, sx, rot = 'determined', .62, 1.25, 0
    elif 28.5 <= t < 29.15:
        ex = 'strain'
    elif 29.55 <= t < 29.95:
        ex, sy, sx = 'strain', .7, 1.2
    elif t >= 30.3:
        ts, tw = 8, 1
        if t < 30.75:
            ex, look = 'deadpan', (-1, 0)
        else:
            f = -1
            ex = 'smug' if t < 32.35 else 'victory'
            look = (-1, -.1)
    tk = talk(t)
    hop = 0
    tc = 0
    if t > 32.35:
        hop = -abs(math.sin((t - 32.35) * 7)) * 10 * (1 - seg(t, 32.9, 33.3))
        tc = 4.2 * seg(t, 32.35, 32.6)
        rot = 6 * math.sin((t - 32.35) * 7)
    hxs = hx - cam
    if not (28.5 <= t < 29.15):
        put_hero(img, hxs, hy + hop, 13, rot=rot, f=f, t=t, ex=ex, look=look, sx=sx, sy=sy, tail_speed=ts, tail_wave=tw, talk=tk, tail_curl=tc)
    else:
        # stuck inside the lint cluster: only the wiggling tail sticks out
        put_hero(img, hxs + math.sin(t * 50) * 2, hy, 13, f=f, t=t, ex=ex, look=look, tail_speed=50, tail_wave=2)
    # lint cluster obstacle
    LX, LY = 1122, 404
    if t < 29.15:
        paste(img, ENV['lintc'], LX - cam + (math.sin(t * 50) * 2 if t > 28.5 else 0), LY)
    else:
        u = seg(t, 29.15, 29.6)
        lc = ENV['lintc']
        a = np.array(lc)
        a[..., 3] = (a[..., 3] * (1 - u)).astype(np.uint8)
        paste(img, Image.fromarray(a), LX - cam - 10 * u, LY + 20 * u)
        burst(d, LX - cam, LY, t, 29.15, n=18, cols=(C['lint'], C['swhite'], (150, 140, 160)), speed=110, grav=120, seed=8, life=.5)
        if t < 30.3:   # a lint tuft stuck on his head
            dl = ImageDraw.Draw(img)
            draw_lint(dl, hxs + 2, hy - 13 + hop, 5, [C['lint'], C['swhite']], n=8, seed=2)
    # slide: speed lines
    if 27.6 <= t < 28.25:
        speed_lines(d, t, n=8, col=(240, 230, 210), vx=-1, vy=0, seed=7, area=(0, 390, 360, 430), L=20)
    if 29.55 <= t < 29.95:
        fx_lines(d, hxs, hy, 18, n=6, L=6, col=(255, 240, 200), start=0, spread=6.28)
    if t > 32.4:
        for k in range(5):
            a = (t - 32.4) * 4 + k * 1.25
            fx_sparkle(d, int(hxs + math.cos(a) * 26), int(hy - 10 + hop + math.sin(a) * 14), 2 + (k % 2))
    if 30.15 < t < 30.5:
        fx_lines(d, mx - cam + 40, my, 30, n=7, L=10, col=(255, 230, 180), start=-1.4, spread=2.8, w=2)
    area_fg(img, D, cam)
    shakes = [(26.8, 6, 4), (28.3, 3, 2), (30.1, 9, 5)] + [(t0, 2, 1) for t0 in np.arange(26.4, 30.1, .2)]
    return img, dict(vig=.45, shake=shakes, mirror=True)

# ---- roar ----------------------------------------------------------------
WIND = None

def wind(d, t, t0, strength, toward=(180, -40), n=60, seed=5, cols=((212, 219, 229), (189, 177, 164), (125, 228, 242))):
    """airflow particles converging on the nozzle; spiral paths"""
    rnd = random.Random(seed)
    for i in range(n):
        x0, y0 = rnd.uniform(-20, 380), rnd.uniform(0, 660)
        sp = rnd.uniform(.6, 1.4) * strength
        u = ((t - t0) * sp * .55 + rnd.random()) % 1.0
        # path from start to target with swirl
        x = lerp(x0, toward[0], u ** 1.4) + math.sin(u * 9 + i) * 18 * (1 - u)
        y = lerp(y0, toward[1], u)
        L = 4 + 10 * strength * u
        col = cols[i % len(cols)]
        dx, dy = toward[0] - x, toward[1] - y
        dl = math.hypot(dx, dy) or 1
        d.line([(round(x), round(y)), (round(x - dx / dl * L), round(y - dy / dl * L))], fill=col, width=1 if i % 4 else 2)

def s8a_roar(t):
    D = ENV['D']
    cam = chase_cam(30.6)
    vib = int(round(math.sin(t * 60) * 2)) if (t * 4) % 1 < .7 else 0
    img = area_base(D, cam, extra=(ENV['Dset'],), dy=vib)
    d = ImageDraw.Draw(img)
    mx, my = 1262, 362
    put_mite(img, mx - cam, my, 40, f=1, t=t, walk=t * 6, ex='annoyed' if t < 33.7 else 'scared', look=(.2, -1) if t > 33.7 else (1, .2))
    img.alpha_composite(crop_layer(ENV['Dgap'], cam))
    d = ImageDraw.Draw(img)
    hx, hy = 1452 - cam, 384
    ex = 'victory' if t < 33.5 else expr_blend('victory', 'worried', seg(t, 33.5, 33.7))
    put_hero(img, hx, hy, 13, f=-1, t=t, ex=ex, look=(.3, -1) if t > 33.6 else (-1, 0), tail_speed=6)
    wind(d, t, 33.3, .35 * seg(t, 33.4, 34.1), toward=(120, -60), n=30)
    area_fg(img, D, cam, dy=vib)
    return img, dict(vig=.5, mirror=True, wobble=1.0 * seg(t, 33.4, 33.8), shake=[(33.38, 6, 3)])

def s8b_herocu(t):
    D = ENV['D']
    img = area_base(D, 900)
    img = darken(img, .25)
    d = ImageDraw.Draw(img)
    wind(d, t, 33.3, .55, toward=(250, -60), n=40)
    jit = math.sin(t * 70) * 1.5
    put_hero(img, 180 + jit, 300, 32, f=1, t=t, ex='terrified', look=(.4, -1), tail_speed=30, tail_wave=1.4)
    fx_sweat(d, 140, 250, 5)
    fx_sweat(d, 228, 262, 4)
    area_fg(img, D, 900)
    return img, dict(vig=.55, wobble=1.0, shake=[(34.1, 4, 2)])

def s8c_mitecu(t):
    D = ENV['D']
    img = area_base(D, 1100)
    img = darken(img, .25)
    d = ImageDraw.Draw(img)
    wind(d, t, 33.3, .6, toward=(120, -60), n=40)
    jit = math.sin(t * 70) * 1.5
    put_mite(img, 190 + jit, 290, 64, f=-1, t=t, walk=t * 3, ex='scared', look=(-.2, -1), legs_up=.25 + .1 * math.sin(t * 30))
    fx_sweat(d, 262, 200, 5)
    area_fg(img, D, 1100)
    return img, dict(vig=.55, wobble=1.0, shake=[(34.75, 4, 2)])

def s8d_look(t):
    """35.40-37.00 both turn to each other in terror, then look up"""
    D = ENV['D']
    vib = int(round(math.sin(t * 60) * 2)) if (t * 3) % 1 < .6 else 0
    img = area_base(D, 600, dy=vib)
    d = ImageDraw.Draw(img)
    if t < 35.9:
        lh, lm = (lerp(-.2, 1, seg(t, 35.45, 35.75)), -.2), (lerp(.2, -1, seg(t, 35.5, 35.8)), -.2)
    elif t < 36.25:
        lh, lm = (1, -.1), (-1, -.1)
    else:
        lh, lm = (.1, -1), (-.1, -1)
    jit = math.sin(t * 70)
    put_mite(img, 262 + jit, 352, 42, f=-1, t=t, walk=t * 4, ex='scared', look=lm, legs_up=.15)
    put_hero(img, 108 - jit, 378, 17, f=1, t=t, ex='terrified', look=lh, tail_speed=26)
    if 35.9 < t < 36.25:
        fx_exclaim(d, 108, 330, s=3)
        fx_exclaim(d, 262, 290, s=3)
    wind(d, t, 33.3, .5 + .6 * seg(t, 36.2, 37), toward=(180, -60), n=60)
    area_fg(img, D, 600, dy=vib)
    img = darken(img, .75 * seg(t, 36.2, 37.0), grad=_TOPGRAD)
    return img, dict(vig=.55, wobble=1.0, shake=[(t0, 3, 2) for t0 in (35.5, 36.3, 36.7)])

# ---- vacuum reveal ---------------------------------------------------------
def s9a_pull1(t):
    V = ENV['V']
    img = area_base(V, 60)
    d = ImageDraw.Draw(img)
    put_hero(img, 160, 420, 9, f=1, t=t, ex='terrified', look=(0, -1))
    put_mite(img, 214, 408, 20, f=-1, t=t, ex='scared', look=(0, -1))
    wind(d, t, 37, .9, toward=(180, -60), n=50)
    area_fg(img, V, 60)
    return img, dict(vig=.5, zoom=(lerp(2.4, 1.0, ease_out(seg(t, 37.0, 37.25))), 187, 414))

def s9b_pull2(t):
    img = ENV['sheet'].copy().convert('RGBA')
    d = ImageDraw.Draw(img)
    # the nozzle sweeping in: shadow + bristle strip + lifting lint
    img = darken(img, .8, color=(16, 20, 32), grad=np.repeat(np.clip(1 - np.linspace(0, 1, 640) * 2.2, 0, 1)[:, None], 360, 1))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 360, 70], fill=(20, 24, 36))
    d.rectangle([0, 70, 360, 78], fill=C['orange'])
    for x in range(0, 360, 4):
        L = 26 + (x * 7) % 9
        d.line([(x, 78), (x + math.sin(t * 30 + x) * 2, 78 + L)], fill=(46, 54, 70), width=2)
    wind(d, t, 37, 1.0, toward=(180, 40), n=40, cols=((239, 230, 215), (185, 175, 210)))
    return img, dict(vig=.4, zoom=(lerp(2.2, 1.0, ease_out(seg(t, 37.25, 37.55))), 180, 380))

def s9c_vacuum(t):
    img = ENV['vac_h'].copy().convert('RGBA')
    d = ImageDraw.Draw(img)
    nx = lerp(140, 196, seg(t, 37.55, 38.8))
    ny = 430
    # suction puff
    for k in range(10):
        u = ((t * 2.5) + k / 10) % 1
        x = nx + (k - 5) * 18 * (1 - u)
        y = ny + 40 - u * 50
        disc(d, x, y, 1 + 2 * (1 - u), (220, 226, 236))
    draw_vacuum(d, nx, ny, t, scale=1.1)
    img = light(img, nx + 105, ny - 345, 110, C['orange'], .25 + .2 * math.sin(t * 9))
    z = None
    if t < 37.85:
        z = (lerp(1.8, 1.0, ease_out(seg(t, 37.55, 37.85))), nx, ny - 60)
    elif t > 38.55:
        z = (1 + 6 * ease_in(seg(t, 38.55, 38.8)), nx, ny + 6)
    return img, dict(vig=.45, zoom=z, shake=[(37.6, 4, 2), (38.0, 3, 1), (38.4, 3, 1)])

def nozzle_top(img, t, y_lip=86):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 360, y_lip], fill=(12, 14, 22))
    for k in range(6):
        d.line([(0, y_lip - 22 + k * 4), (360, y_lip - 22 + k * 4)], fill=mixc((12, 14, 22), C['steel'], .15 + .1 * k), width=2)
    d.rectangle([0, y_lip, 360, y_lip + 8], fill=C['steel'])
    d.line([(0, y_lip), (360, y_lip)], fill=C['cyan'])
    d.rectangle([0, y_lip + 8, 360, y_lip + 12], fill=C['orange'])
    for x in range(0, 360, 4):
        L = 16 + (x * 7) % 9
        sw = math.sin(t * 34 + x * .3) * 3
        d.line([(x, y_lip + 12), (x + sw, y_lip + 12 + L)], fill=(46, 54, 70), width=2)
    # dark intake mouth in the middle
    ell(d, 180, y_lip - 30, 120, 26, (4, 4, 8), outline=C['cyan'])
    return d

def s9d_suction(t):
    """38.80-41.25 Area V: the suction apocalypse; both sucked up together"""
    V = ENV['V']
    vib = int(round(math.sin(t * 70) * 2)) if (t * 5) % 1 < .5 else 0
    img = area_base(V, 80, dy=vib)
    img = light(img, 180, 40, 260, C['cyan'], .3)
    img = light(img, 180, 40, 200, C['orange'], .18 + .12 * math.sin(t * 9))
    d = ImageDraw.Draw(img)
    # loose fibres lifting toward the nozzle
    pv = fiber_pal(mixc(C['steel'], C['silver'], .3), outline=(10, 12, 20), rim=C['cyan'])
    for k, (bx, by) in enumerate(((40, 470), (318, 466))):
        lift = seg(t, 38.8 + k * .2, 40.6)
        pts = []
        for i in range(6):
            u = i / 5
            pts.append((bx + math.sin(t * 14 + k + u * 4) * 10 * u + (180 - bx) * .25 * lift * u, by - u * (90 + 110 * lift)))
        draw_yarn(d, pts, 3, pv, seed=60 + k, step=2, taper=True)
    st = 1.2 + .8 * seg(t, 39.6, 41.0)
    wind(d, t, 38.8, st, toward=(180, 50), n=80)
    # lint fragments tumbling
    rnd = random.Random(9)
    for k in range(8):
        u = ((t - 38.8) * rnd.uniform(.5, .9) + rnd.random()) % 1
        x = lerp(rnd.uniform(0, 360), 180, u)
        y = lerp(520, 40, u)
        draw_lint(d, x, y, 5 + 4 * rnd.random(), [C['lint'], C['swhite']], n=6, seed=k)
    # mite: clings, then loses its grip
    if t < 39.95:
        mx, my, mr = 258 + math.sin(t * 40) * 2, 404 - 8 * seg(t, 38.8, 39.95), math.sin(t * 30) * 3
        mex, lu, mw = 'scared', 0, t * 30
    else:
        u = seg(t, 39.95, 41.15)
        mx, my = lerp(258, 200, u), lerp(396, -110, ease_in(u))
        mr = -200 * u
        mex, lu, mw = 'scared', .6, t * 40
    # hero: swims against the airflow, then gets yanked up
    if t < 40.25:
        u = seg(t, 38.8, 40.25)
        hx, hy = 128 + math.sin(t * 25) * 2, lerp(400, 340, u)
        hr = -28
        hex_, hl = 'strain', (.3, .9)
    else:
        u = seg(t, 40.25, 41.2)
        hx, hy = lerp(128, 170, u), lerp(340, -90, ease_in(u))
        hr = -28 + 300 * u
        hex_, hl = 'terrified', (1, 0) if 40.45 < t < 40.75 else (0, -1)
    if 40.45 < t < 40.75:
        mex = 'scared'
    put_mite(img, mx, my, 38, rot=mr, f=-1, t=t, walk=mw, ex=mex, legs_up=lu, look=(-1, 0) if 40.45 < t < 40.75 else (0, -1))
    put_hero(img, hx, hy, 15, rot=hr, f=1, t=t, ex=hex_, look=hl, tail_speed=40, tail_wave=1.8)
    nozzle_top(img, t)
    area_fg(img, V, 80, dy=vib)
    return img, dict(vig=.5, wobble=1.0, shake=[(t0, 4, 3) for t0 in (38.85, 39.5, 39.95, 40.3, 40.8)])

def s9e_tube(t):
    img = Image.new('RGBA', (360, 640), C['navy'])
    arr = dither_gradient(360, 640, [(10, 12, 20), C['navy'], (10, 12, 20)], vertical=False)
    img = Image.fromarray(arr).convert('RGBA')
    d = ImageDraw.Draw(img)
    rnd = random.Random(4)
    for i in range(46):
        x = rnd.uniform(20, 340)
        sp = rnd.uniform(1500, 2600)
        y = (rnd.uniform(0, 700) + (t - 41.25) * sp) % 720 - 40
        L = rnd.uniform(20, 70)
        d.line([(round(x), round(y)), (round(x), round(y - L))], fill=rnd.choice([C['cyan'], C['steel'], C['lint'], (255, 255, 255)]), width=1)
    u = seg(t, 41.25, 41.5)
    put_hero(img, 160, 330, 14, rot=720 * u, f=1, t=t, ex='terrified', tail_speed=40)
    put_mite(img, 210, 290, 30, rot=-540 * u, f=-1, t=t, walk=t * 40, ex='scared', legs_up=.6)
    return img, dict(vig=.6)

# ---- roommates -------------------------------------------------------------
def s10_roommates(t):
    """41.50-50.00 vacuum dust compartment: the worst roommates"""
    img = ENV['comp'].copy().convert('RGBA')
    d = ImageDraw.Draw(img)
    HXF, HYF = 104, 420
    MXF, MYF = 252, 392
    PILE = (330, 438)
    # small lint pile = "your side of the room"
    paste(img, ENV['pile'], *PILE)
    # --- mite
    if t < 41.62:
        mx, my, mr = 96, 100, 0
        mvis = False
    else:
        mvis = True
        u = seg(t, 41.62, 41.92)
        mx = lerp(96, MXF, u)
        my = lerp(100, MYF, ease_in(u)) if u < 1 else MYF
        mr = -160 * (1 - u)
        if t > 41.92:
            b = seg(t, 41.92, 42.12)
            my = MYF - math.sin(b * math.pi) * 14
    mf = 1 if t < 42.95 else -1
    if t < 42.5:
        mex, ml = 'dizzy', (math.cos(t * 12), math.sin(t * 12))
    elif t < 45.9:
        mex, ml = 'blank', (-1 if mf < 0 else 1, 0)
        if 42.95 > t > 42.6:
            ml = (-1, 0)
    elif t < 46.4:
        mex, ml = 'confused', (-1, -.2)
    elif t < 46.9:
        mex, ml = 'confused', (1, .5)  # looks at the lint pile
    elif t < 48.4:
        mex, ml = 'blank', (-1, .2)
    else:
        mex, ml = 'confused', (-1, .3)
    mrot = mr
    if 45.95 < t < 46.6:
        mrot = 12 * seg(t, 45.95, 46.1)
    elif 46.6 <= t < 47.0:
        mrot = 12 * (1 - seg(t, 46.6, 46.8))
    # --- hero
    u = seg(t, 41.5, 41.78)
    hx = lerp(92, HXF, u)
    hy = lerp(96, HYF, ease_in(u)) if u < 1 else HYF
    hr = 540 * (1 - u) if u < 1 else 0
    if t > 41.78:
        b = seg(t, 41.78, 41.98)
        hy = HYF - math.sin(b * math.pi) * 18
    sx = sy = 1
    sq = max(0, 1 - abs(t - 41.79) / .08)
    sx, sy = 1 + .3 * sq, 1 - .25 * sq
    hf = -1 if t < 42.72 else 1
    tk = talk(t)
    tail_kw = dict(tail_speed=5, tail_wave=.8)
    if t < 42.5:
        hex_, hl = 'dizzy', (math.cos(t * 13), math.sin(t * 13))
    elif t < 43.45:
        hex_, hl = 'deadpan', (-1, 0) if t < 42.72 else (1, 0)
        if 43.0 < t < 43.3:
            hl = (-.4, .1)      # glances at the audience mid-stare
    elif t < 44.45:
        hex_, hl = 'defeated', (.3, .1)
    elif t < 45.62:
        hex_, hl = 'deadpan', (1, 0)
        tail_kw = dict(tail_speed=4, tail_wave=1.2, tail_curl=1.5 * math.sin((t - 44.5) * 5))
    elif t < 47.0:
        hex_, hl = 'sarcastic', (1, .1)
        p = seg(t, 45.62, 45.85)
        tail_kw = dict(tail_speed=3, tail_wave=.3, tail_angle=1.45 * p, tail_curl=2.1 * p, tail_len=3.2)   # tail curls round to point at the pile
    elif t < 48.4:
        hex_, hl = 'smug', (-.3, 0)
        hex_ = dict(EXPR['smug'])
        hex_['lid'] = (1, 1)
    elif t < 48.75:
        hex_, hl = 'deadpan', (.6, 1)
    else:
        hex_, hl = 'yuck', (.6, .8)
    # rent payment: the mite slides a tiny skin flake over
    if t > 47.3:
        u = seg(t, 47.3, 48.2)
        paste(img, ENV['flake2'], lerp(200, 142, ease_io(u)), 440)
    shadow_ground(img, hx, 444, 24, 5, 120)
    if mvis:
        shadow_ground(img, mx, 446, 56, 7, 120)
        put_mite(img, mx, my, 50, rot=mrot, f=mf, t=t, walk=(t * 20 if t < 41.95 else 0) + (math.sin(t * 8) * .3 if 47.3 < t < 48.2 else 0),
                 ex=mex, look=ml, blink=blink(t, 2.6, .9) or (46.95 < t < 47.05), legs_up=.5 if t < 41.92 else 0)
    hblink = blink(t, 3.1, .2) or (43.08 < t < 43.15)
    put_hero(img, hx, hy, 22, rot=hr, f=hf, t=t, ex=hex_, look=hl, talk=tk, sx=sx, sy=sy, blink=hblink and t > 42.5, **tail_kw)
    # landing poofs
    for (bx, by, t0, sd) in ((HXF, 440, 41.78, 1), (MXF, 440, 41.92, 2)):
        burst(d, bx, by, t, t0, n=20, cols=(C['lint'], C['swhite'], C['dpurple']), speed=90, grav=160, seed=sd, life=.5, size=3)
        ring(d, bx, by + 4, t, t0, 40, .3, C['swhite'], .25)
    if 46.0 < t < 47.0:
        fx_question(d, int(mx + 4), int(my - 86), s=4)
    if t > 48.75:
        for k in range(3):
            xx = hx - 8 + k * 8
            pts = [(xx + math.sin(t * 10 + i * .9 + k) * 2, hy - 30 - i * 3) for i in range(5)]
            d.line(pts, fill=(170, 200, 120), width=1)
    # floating dust in the compartment
    Particles(30, 77, (0, 80, 360, 460), jitter=6, size=(1, 2), cols=(C['lint'], C['swhite'], C['dpurple']), twinkle=True).draw(d, t, vel=(3, -2))
    return img, dict(vig=.45, shake=[(41.79, 4, 2), (41.93, 6, 3)])

SCENES = [
    (0.00, 1.10, s1a_flight), (1.10, 2.15, s1b_bed), (2.15, 2.95, s1c_land), (2.95, 4.95, s1d_noodles),
    (4.95, 8.70, s2_maze), (8.70, 11.90, s3a_shadows), (11.90, 14.72, s3b_great), (14.72, 16.10, s4a_reveal),
    (16.10, 21.50, s4b_science), (21.50, 24.90, s4c_hobby), (24.90, 26.40, s5_charge), (26.40, 33.30, s6_chase),
    (33.30, 34.10, s8a_roar), (34.10, 34.75, s8b_herocu), (34.75, 35.40, s8c_mitecu), (35.40, 37.00, s8d_look),
    (37.00, 37.25, s9a_pull1), (37.25, 37.55, s9b_pull2), (37.55, 38.80, s9c_vacuum), (38.80, 41.25, s9d_suction),
    (41.25, 41.50, s9e_tube), (41.50, 50.01, s10_roommates),
]

def scene_at(t):
    for a, b, fn in SCENES:
        if a <= t < b:
            return fn
    return SCENES[-1][2]

# --------------------------------------------------------------------------
def shake_offset(t, events, fi):
    dx = dy = 0
    for (t0, frames, amp) in events:
        if frames is None:
            continue
        df = (t - t0) * FPS
        if 0 <= df < frames:
            k = (1 - df / frames)
            rnd = random.Random(int(t0 * 1000) + fi)
            dx += rnd.choice((-1, 1)) * round(amp * k + .4)
            dy += rnd.choice((-1, 1)) * round(amp * k * .7 + .3)
    return int(dx), int(dy)

def postprocess(img, meta, t, fi):
    arr = np.array(img.convert('RGB'))
    if meta.get('vig'):
        arr = vignette(arr, meta['vig'])
    if meta.get('wobble'):
        amp = meta['wobble']
        rows = np.arange(640)
        sh = np.round(np.sin(rows * .06 + t * 30) * amp).astype(int)
        out = arr.copy()
        for v in (-1, 1):
            m = sh == v
            out[m] = np.roll(arr[m], v, axis=1)
        arr = out
    z = meta.get('zoom')
    if z and z[0] > 1.001:
        zf, cx, cy = z
        w, h = 360 / zf, 640 / zf
        x0 = clamp(cx - w / 2, 0, 360 - w)
        y0 = clamp(cy - h / 2, 0, 640 - h)
        arr = np.array(Image.fromarray(arr).resize((360, 640), Image.NEAREST, box=(x0, y0, x0 + w, y0 + h)))
    if meta.get('mirror'):
        arr = arr[:, ::-1]
        for L in meta.get('labels', []):
            L['x'] = 360 - L['x']
            L['px'] = 360 - L['px']
    dx, dy = shake_offset(t, meta.get('shake', []), fi)
    if dx or dy:
        arr = np.roll(arr, (dy, dx), axis=(0, 1))
        if dy > 0: arr[:dy] = arr[dy]
        if dy < 0: arr[dy:] = arr[dy - 1]
        if dx > 0: arr[:, :dx] = arr[:, dx:dx + 1]
        if dx < 0: arr[:, dx:] = arr[:, dx - 1:dx]
    return arr

def render(fi):
    t = fi / FPS
    fn = scene_at(t)
    img, meta = fn(t)
    arr = postprocess(img, meta, t, fi)
    return arr, meta.get('labels', [])
