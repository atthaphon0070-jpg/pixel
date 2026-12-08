"""EP.21 environments: human bedroom, bedsheet macro, fabric maze areas A-D,
vacuum (human + micro) and the dust compartment.  All pre-rendered once."""
import math
import random
import numpy as np
from PIL import Image, ImageDraw
from bp_lib import *

C = {k: hexc(v) for k, v in dict(
    ivory='#EFE6D7', lav='#B9AFD2', dblue='#7895B5', dshadow='#35435D',
    midnight='#242E48', violet='#62557A', fblue='#87A3C1', silver='#D4DBE5',
    burg='#392936', rust='#9A6553', mbeige='#C8B59A', gold='#EAC27C',
    navy='#202A3A', steel='#597B96', cyan='#7DE4F2', orange='#F1A14B',
    char='#34353E', dpurple='#706779', lint='#BDB1A4', swhite='#ECEBE4').items()}

def rgba(w, h):
    return Image.new('RGBA', (w, h), (0, 0, 0, 0))

# ---------------------------------------------------------------------------
# HUMAN SCALE: bedroom (tall image for the opening tracking pan)
# ---------------------------------------------------------------------------
def build_bedroom(h=1000, vacuum=False):
    w = 360
    arr = dither_gradient(w, h, [mixc(C['lav'], C['ivory'], .25), C['lav'], C['dblue']])
    # glow from lamp
    arr = dither_mix(arr, C['gold'], radial(w, h, 320, 560, 230, 1.6) * .55)
    # window light
    arr = dither_mix(arr, C['ivory'], radial(w, h, 100, 230, 200, 1.4) * .5)
    img = Image.fromarray(arr).convert('RGBA')
    d = ImageDraw.Draw(img)
    # wallpaper pinstripes
    for x in range(8, w, 24):
        for y in range(0, 560, 2):
            if (y // 2 + x) % 6 == 0:
                d.point((x, y), fill=mixc(C['lav'], C['ivory'], .45))
    # window
    d.rectangle([28, 110, 178, 330], fill=C['dshadow'])
    sky = dither_gradient(138, 208, [mixc(C['dblue'], C['ivory'], .2), mixc(C['lav'], C['ivory'], .55), C['ivory']])
    img.paste(Image.fromarray(sky), (34, 116))
    d = ImageDraw.Draw(img)
    for xx in (34, 103, 171):
        d.rectangle([xx - 2, 116, xx + 2, 324], fill=C['ivory'])
    d.rectangle([34, 216, 171, 220], fill=C['ivory'])
    d.rectangle([22, 104, 184, 112], fill=darker(C['ivory'], .85))
    # sun disc + clouds
    disc(d, 140, 160, 14, (255, 246, 222))
    for cxx, cyy in ((70, 150), (90, 190), (130, 260)):
        ell(d, cxx, cyy, 16, 5, (255, 252, 246))
    # curtains
    for side, x0 in ((-1, 10), (1, 168)):
        pts = []
        for y in range(96, 380, 4):
            sway = math.sin(y * .05) * 3
            pts.append((x0 + sway, y))
        for k in range(4):
            xx = x0 + k * 6
            d.line([(xx + math.sin(y * .05 + k) * 3, y) for y in range(96, 380, 4)], fill=mixc(C['lav'], C['dshadow'], .25 + .15 * (k % 2)), width=6)
        d.line([(xx + 4 + math.sin(y * .05) * 3, y) for y in range(96, 380, 4)], fill=lighter(C['lav'], .3), width=1)
    d.rectangle([0, 92, 200, 97], fill=C['dshadow'])
    # picture frame
    d.rectangle([232, 150, 322, 232], fill=C['dshadow'])
    pic = dither_gradient(80, 72, [C['ivory'], C['lav'], C['dblue']])
    img.paste(Image.fromarray(pic), (237, 155))
    d = ImageDraw.Draw(img)
    d.polygon([(237, 227), (262, 190), (282, 212), (298, 196), (317, 227)], fill=C['dshadow'])
    # nightstand + lamp
    d.rectangle([262, 600, 360, 780], fill=mixc(C['dshadow'], C['violet'], .3))
    d.rectangle([262, 600, 360, 606], fill=lighter(C['violet'], .2))
    d.rectangle([272, 640, 352, 700], outline=C['dshadow'])
    disc(d, 312, 670, 2, C['gold'])
    d.rectangle([306, 540, 316, 600], fill=C['dshadow'])
    d.polygon([(282, 540), (342, 540), (330, 488), (294, 488)], fill=C['gold'])
    d.polygon([(282, 540), (342, 540), (338, 530), (286, 530)], fill=mixc(C['gold'], C['rust'], .3))
    d.rectangle([292, 598, 330, 602], fill=C['dshadow'])
    # floor
    d.rectangle([0, 780, 360, h], fill=mixc(C['dshadow'], C['violet'], .2))
    for y in range(790, h, 18):
        d.line([(0, y), (360, y)], fill=darker(mixc(C['dshadow'], C['violet'], .2), .85))
    # headboard
    d.rounded_rectangle([-20, 470, 250, 640], radius=18, fill=mixc(C['violet'], C['dshadow'], .35))
    d.rounded_rectangle([-12, 480, 242, 630], radius=14, outline=lighter(C['violet'], .2), width=2)
    # mattress / sheet (perspective top)
    sheet_poly = [(-10, 640), (262, 610), (300, 900), (-10, 960)]
    d.polygon([(-10, 650), (275, 620), (310, 930), (-10, 990)], fill=mixc(C['lav'], C['dshadow'], .5))
    d.polygon(sheet_poly, fill=C['ivory'])
    # sheet side drop
    d.polygon([(262, 610), (300, 900), (312, 930), (276, 622)], fill=C['lav'])
    # folds / wrinkles
    rnd = random.Random(4)
    for k in range(9):
        y0 = 670 + k * 30 + rnd.randint(-8, 8)
        x0 = rnd.randint(0, 120)
        pts = [(x0 + i * 6, y0 + math.sin(i * .4 + k) * 4 + i * .6) for i in range(rnd.randint(10, 24))]
        d.line(pts, fill=mixc(C['ivory'], C['lav'], .55), width=2)
        d.line([(x, y - 2) for x, y in pts], fill=(255, 252, 244), width=1)
    # pillow
    d.rounded_rectangle([18, 560, 198, 650], radius=26, fill=mixc(C['ivory'], C['lav'], .4))
    d.rounded_rectangle([18, 556, 196, 640], radius=26, fill=(250, 246, 238))
    d.arc([40, 570, 180, 640], 200, 340, fill=mixc(C['ivory'], C['lav'], .6), width=2)
    # folded blanket
    d.polygon([(-10, 900), (300, 860), (312, 930), (-10, 990)], fill=C['dblue'])
    d.polygon([(-10, 900), (300, 860), (302, 872), (-10, 914)], fill=lighter(C['dblue'], .3))
    for x in range(0, 300, 14):
        d.line([(x, 905 - x * .13 + 12), (x + 4, 960 - x * .2)], fill=darker(C['dblue'], .85))
    return img.convert('RGB')

BED_IMPACT = (176, 772)

# ---------------------------------------------------------------------------
# HUMAN SCALE: vacuum cleaner on the bed  (Phase D palette)
# ---------------------------------------------------------------------------
def build_vacuum_human():
    w, h = 360, 640
    arr = dither_gradient(w, h, [mixc(C['navy'], C['steel'], .35), C['navy'], mixc(C['navy'], C['dshadow'], .5)])
    img = Image.fromarray(arr).convert('RGBA')
    d = ImageDraw.Draw(img)
    # sheet surface in perspective (lower part)
    d.polygon([(-20, 330), (380, 300), (380, 640), (-20, 640)], fill=mixc(C['ivory'], C['steel'], .35))
    for k in range(10):
        y = 340 + k * 30
        d.line([(-20, y + 10), (380, y - 14)], fill=mixc(C['ivory'], C['steel'], .5), width=1)
    for k in range(7):
        x0 = k * 60 - 20
        d.line([(x0, 330), (x0 - 40 + k * 8, 640)], fill=mixc(C['ivory'], C['steel'], .5), width=1)
    # pillow edge in back
    d.rounded_rectangle([-40, 244, 130, 336], radius=30, fill=mixc(C['ivory'], C['steel'], .45))
    d.rounded_rectangle([-40, 240, 126, 326], radius=30, fill=mixc(C['ivory'], C['steel'], .2))
    d.arc([-20, 252, 110, 320], 200, 340, fill=mixc(C['ivory'], C['steel'], .5), width=2)
    return img.convert('RGB')

def draw_vacuum(d, nx, ny, t, scale=1.0, light=True):
    """Handheld vacuum with mattress nozzle. (nx,ny) = centre of nozzle mouth."""
    s = scale
    o = (16, 20, 30)
    body = (58, 72, 96)
    steel = C['steel']
    # wand going up-right to the motor unit
    wx0, wy0 = nx + 10 * s, ny - 30 * s
    wx1, wy1 = nx + 70 * s, ny - 235 * s
    d.line([(wx0, wy0), (wx1, wy1)], fill=o, width=int(24 * s))
    d.line([(wx0, wy0), (wx1, wy1)], fill=steel, width=int(18 * s))
    d.line([(wx0 - 5 * s, wy0), (wx1 - 5 * s, wy1)], fill=lighter(steel, .4), width=max(int(4 * s), 1))
    # motor unit
    mx, my = wx1 + 6 * s, wy1 - 50 * s
    d.rounded_rectangle([mx - 60 * s, my - 70 * s, mx + 70 * s, my + 60 * s], radius=int(26 * s), fill=o)
    d.rounded_rectangle([mx - 55 * s, my - 65 * s, mx + 65 * s, my + 55 * s], radius=int(22 * s), fill=body)
    d.rounded_rectangle([mx - 40 * s, my - 50 * s, mx + 10 * s, my + 40 * s], radius=int(14 * s), fill=mixc(C['cyan'], body, .65))
    for k in range(5):
        yy = my - 40 * s + k * 16 * s
        d.line([(mx + 22 * s, yy), (mx + 55 * s, yy)], fill=o, width=max(int(4 * s), 1))
    # warning light + LED
    pulse = .5 + .5 * math.sin(t * 9)
    disc(d, mx + 40 * s, my - 52 * s, 7 * s, o)
    disc(d, mx + 40 * s, my - 52 * s, 5 * s, mixc(C['orange'], (255, 230, 170), pulse * .6) if light else C['orange'])
    disc(d, mx - 15 * s, my + 48 * s, 3 * s, C['cyan'])
    # nozzle head
    d.polygon([(nx - 110 * s, ny + 18 * s), (nx + 110 * s, ny + 18 * s), (nx + 88 * s, ny - 34 * s), (nx - 88 * s, ny - 34 * s)], fill=o)
    d.polygon([(nx - 104 * s, ny + 14 * s), (nx + 104 * s, ny + 14 * s), (nx + 84 * s, ny - 30 * s), (nx - 84 * s, ny - 30 * s)], fill=body)
    d.rectangle([nx - 100 * s, ny - 6 * s, nx + 100 * s, ny], fill=C['orange'])
    d.rectangle([nx - 104 * s, ny + 14 * s, nx + 104 * s, ny + 20 * s], fill=o)
    d.line([(nx - 84 * s, ny - 28 * s), (nx + 84 * s, ny - 28 * s)], fill=lighter(body, .35), width=max(int(2 * s), 1))

# ---------------------------------------------------------------------------
# SCALE 02 : bedsheet macro (top-down weave)
# ---------------------------------------------------------------------------
def build_sheet_macro(pal=None, seed=3):
    w, h = 360, 640
    pal = pal or dict(bg=C['dshadow'], yarn=C['ivory'], shade=C['lav'], deep=C['dblue'])
    img = Image.new('RGB', (w, h), pal['bg'])
    d = ImageDraw.Draw(img)
    sp = 30
    yw = 24
    yarnp = fiber_pal(pal['yarn'], outline=darker(pal['deep'], .6))
    # weft (horizontal)
    for j in range(-1, h // sp + 2):
        y = j * sp + 15
        d.rectangle([0, y - yw // 2 - 1, w, y + yw // 2 + 1], fill=yarnp['o'])
        d.rectangle([0, y - yw // 2, w, y + yw // 2], fill=mixc(pal['yarn'], pal['shade'], .35))
        d.rectangle([0, y - yw // 2 + 2, w, y - 2], fill=pal['yarn'])
        for x in range(-20, w + 20, 6):
            d.line([(x, y + yw // 2), (x + 10, y - yw // 2)], fill=mixc(pal['yarn'], pal['shade'], .55))
    # warp (vertical) over every other crossing
    for i in range(-1, w // sp + 2):
        x = i * sp + 15
        for j in range(-1, h // sp + 2):
            if (i + j) % 2:
                continue
            y = j * sp + 15
            d.rounded_rectangle([x - yw // 2 - 1, y - sp // 2 - 4, x + yw // 2 + 1, y + sp // 2 + 4], radius=8, fill=yarnp['o'])
            d.rounded_rectangle([x - yw // 2, y - sp // 2 - 3, x + yw // 2, y + sp // 2 + 3], radius=7, fill=mixc(pal['yarn'], pal['shade'], .25))
            d.rounded_rectangle([x - yw // 2 + 3, y - sp // 2 - 1, x, y + sp // 2 + 1], radius=5, fill=lighter(pal['yarn'], .3))
            for yy in range(y - sp // 2, y + sp // 2, 5):
                d.line([(x - yw // 2, yy + 6), (x + yw // 2, yy)], fill=mixc(pal['yarn'], pal['shade'], .45))
    # lint and dust on top
    draw_lint(d, 80, 420, 30, [lighter(pal['shade'], .4), pal['yarn'], (255, 255, 255)], n=26, seed=seed)
    draw_lint(d, 290, 140, 22, [lighter(pal['shade'], .4), pal['yarn']], n=16, seed=seed + 1)
    rnd = random.Random(seed)
    for k in range(70):
        x, y = rnd.randint(0, w), rnd.randint(0, h)
        d.rectangle([x, y, x + rnd.randint(0, 1), y + rnd.randint(0, 1)], fill=darker(pal['shade'], .6))
    flake = rgba(80, 60)
    draw_flake(ImageDraw.Draw(flake), 40, 30, 26, seed=2)
    img.paste(flake, (220, 470), flake)
    return img

# ---------------------------------------------------------------------------
# MICRO WORLD fibre fields
# ---------------------------------------------------------------------------
def random_fiber_path(rnd, x0, y0, length, ang, curl=.006, step=60):
    pts = [(x0, y0)]
    x, y = x0, y0
    for i in range(int(length / step)):
        ang += rnd.uniform(-1, 1) * curl * step * 3
        x += math.cos(ang) * step
        y += math.sin(ang) * step
        pts.append((x, y))
    return pts

def weave_floor(d, ww, yf, pal, seed=0, period=46, amp=11, r=10, dark=False, fill=True):
    """Side cross-section of woven fabric: weft undulating over/under warp ellipses."""
    fp = fiber_pal(pal['yarn'], outline=pal['o'], rim=pal.get('rim'))
    wp = fiber_pal(mixc(pal['yarn'], pal['shade'], .35), outline=pal['o'])
    # back weft (phase shifted, darker)
    back = fiber_pal(mixc(pal['yarn'], pal['shade'], .6), outline=pal['o'])
    pts = [(x, yf - 6 + amp * math.sin(math.pi * (x + period) / period)) for x in range(-period, ww + period * 2, period // 2)]
    draw_yarn(d, pts, r - 1, back, seed=seed + 1, twist=.16)
    # warp ellipses under weft
    def warp(x, y):
        ell(d, x, y, r * 1.45 + 1, r * 1.05 + 1, pal['o'])
        ell(d, x, y, r * 1.45, r * 1.05, wp['d'])
        # bundle of filament cross-sections
        for k in range(7):
            a = k / 7 * 6.28
            disc(d, x + math.cos(a) * r * .75, y + math.sin(a) * r * .5, r * .32, wp['b'])
        disc(d, x, y, r * .35, wp['l'])
        d.point((round(x - r * .5), round(y - r * .55)), fill=wp['h'])
    for i in range(-1, ww // period + 3):
        if i % 2 == 0:
            warp(i * period, yf + amp * .9)
    pts = [(x, yf + amp * math.sin(math.pi * x / period)) for x in range(-period, ww + period * 2, period // 2)]
    draw_yarn(d, pts, r, fp, seed=seed, twist=.14)
    for i in range(-1, ww // period + 3):
        if i % 2 == 1:
            warp(i * period, yf - amp * .9 - 2)
    # fill below floor
    if fill:
        d.rectangle([0, yf + r * 2 + amp, ww, yf + 200], fill=pal['o'])

def build_area(kind, ww=720, h=640, seed=1):
    """Returns dict(bg=RGB ndarray, far=RGBA, mid=RGBA, fg=RGBA, ww=..)"""
    rnd = random.Random(seed)
    if kind == 'A':
        P = dict(sky=[mixc(C['lav'], C['ivory'], .45), C['lav'], C['dblue']], far=mixc(C['dblue'], C['lav'], .4),
                 mid=C['ivory'], fg=C['dshadow'], o=C['dshadow'], yarn=C['ivory'], shade=C['lav'], rim=None, light=C['ivory'])
    elif kind == 'B':
        P = dict(sky=[C['midnight'], mixc(C['midnight'], C['violet'], .6), C['violet']], far=mixc(C['violet'], C['midnight'], .3),
                 mid=C['fblue'], fg=(16, 20, 34), o=(14, 16, 30), yarn=C['fblue'], shade=C['violet'], rim=C['silver'], light=C['silver'])
    elif kind == 'C':
        P = dict(sky=[(30, 20, 28), C['burg'], mixc(C['burg'], C['rust'], .45)], far=mixc(C['burg'], C['rust'], .35),
                 mid=mixc(C['rust'], C['burg'], .35), fg=(20, 12, 18), o=(22, 12, 20), yarn=mixc(C['rust'], C['burg'], .2),
                 shade=C['rust'], rim=C['gold'], light=C['gold'])
    elif kind == 'D':
        P = dict(sky=[(30, 24, 44), mixc(C['burg'], C['violet'], .5), mixc(C['violet'], C['rust'], .4)], far=mixc(C['violet'], C['burg'], .4),
                 mid=mixc(C['fblue'], C['violet'], .45), fg=(18, 14, 24), o=(16, 12, 22), yarn=mixc(C['fblue'], C['violet'], .35),
                 shade=C['violet'], rim=C['gold'], light=C['gold'])
    elif kind == 'V':
        P = dict(sky=[(14, 18, 28), C['navy'], mixc(C['navy'], C['steel'], .45)], far=mixc(C['navy'], C['steel'], .45),
                 mid=C['steel'], fg=(10, 14, 22), o=(10, 12, 20), yarn=mixc(C['steel'], C['silver'], .3),
                 shade=C['navy'], rim=C['cyan'], light=C['cyan'])
    bg = dither_gradient(ww, h, P['sky'])
    # atmospheric light shafts
    lightm = np.zeros((h, ww))
    for k in range(ww // 180 + 1):
        cx = 60 + k * 180 + rnd.randint(-30, 30)
        yy, xx = np.mgrid[0:h, 0:ww]
        lightm += np.clip(1 - np.abs((xx - cx) - (yy * .35)) / 40, 0, 1) * np.clip(1 - yy / h, 0, 1) * .35
    bg = dither_mix(bg, P['light'], np.clip(lightm, 0, .5))
    far = rgba(ww, h)
    fd = ImageDraw.Draw(far)
    farp = fiber_pal(P['far'], outline=mixc(P['far'], P['sky'][0], .6))
    for k in range(int(ww / 70)):
        pts = random_fiber_path(rnd, rnd.uniform(-100, ww), rnd.uniform(40, h - 80), rnd.uniform(300, 700), rnd.uniform(-1.2, 1.2), curl=.004)
        draw_yarn(fd, pts, rnd.uniform(3, 6), farp, seed=k, twist=.2)
    # distant weave floor
    weave_floor(fd, ww, 425, dict(yarn=P['far'], shade=P['sky'][0], o=mixc(P['far'], P['sky'][0], .6)), seed=seed + 9, period=30, amp=7, r=6)
    mid = rgba(ww, h)
    md = ImageDraw.Draw(mid)
    midp = fiber_pal(P['mid'], outline=P['o'], rim=P['rim'])
    # varied "noodles": tilted arches, S-curves, loops, sagging spans
    for k in range(int(ww / (95 if kind in 'AB' else 130))):
        x0 = rnd.uniform(-80, ww)
        kind_ = k % 4
        if kind_ == 0:   # tilted arch from floor
            top = rnd.uniform(60, 200); span = rnd.uniform(150, 280); lean = rnd.uniform(-80, 80)
            pts = [(x0, 480), (x0 + span * .2 + lean, top + 70), (x0 + span * .55 + lean, top), (x0 + span, rnd.uniform(380, 480))]
        elif kind_ == 1:  # long diagonal S-curve
            y0 = rnd.uniform(60, 200)
            pts = [(x0 - 150, y0), (x0, y0 + rnd.uniform(60, 140)), (x0 + 160, y0 + rnd.uniform(-40, 60)), (x0 + 320, y0 + rnd.uniform(120, 260))]
        elif kind_ == 2:  # loop / curl
            cx_, cy_, R = x0, rnd.uniform(110, 240), rnd.uniform(30, 55)
            pts = [(cx_ - 180, cy_ + 120)] + [(cx_ + math.cos(a) * R, cy_ + math.sin(a) * R) for a in np.linspace(1.6, 1.6 + 5.6, 8)] + [(cx_ + 190, cy_ - 60)]
        else:             # sagging span between top crossings
            y0 = rnd.uniform(40, 110)
            pts = [(x0 - 160, y0), (x0, y0 + rnd.uniform(90, 170)), (x0 + 170, y0 + rnd.uniform(-10, 30))]
        draw_yarn(md, pts, rnd.uniform(6.5, 10), midp, seed=100 + k, twist=.12, taper=kind_ in (1, 2))
    weave_floor(md, ww, 520, dict(yarn=mixc(P['yarn'], P['o'], .45), shade=P['shade'], o=P['o']), seed=seed + 3, period=48, amp=12, r=11)
    weave_floor(md, ww, 470, dict(yarn=P['yarn'], shade=P['shade'], o=P['o'], rim=P['rim']), seed=seed, period=48, amp=12, r=11, fill=False)
    fg = rgba(ww, h)
    gd = ImageDraw.Draw(fg)
    fgp = fiber_pal(P['fg'], outline=darker(P['fg'], .5))
    fgp['b'] = mixc(P['fg'], P['mid'], .18)
    fgp['l'] = mixc(P['fg'], P['mid'], .3)
    fgp['h'] = mixc(P['fg'], P['light'], .4)
    for k in range(int(ww / 240) + 1):
        x0 = rnd.uniform(0, ww)
        if rnd.random() < .5:  # crossing at the top edge
            pts = [(x0 - 200, -20), (x0, rnd.uniform(30, 70)), (x0 + 220, -10)]
        else:                  # crossing at the bottom edge (below action lane)
            pts = [(x0 - 220, 680), (x0, rnd.uniform(575, 610)), (x0 + 220, 670)]
        draw_yarn(gd, pts, rnd.uniform(16, 22), fgp, seed=300 + k, twist=.09)
    return dict(bg=bg, far=far, mid=mid, fg=fg, ww=ww, P=P)

# ---------------------------------------------------------------------------
# AREA E : vacuum dust compartment
# ---------------------------------------------------------------------------
def build_compartment():
    w, h = 360, 640
    bg = dither_gradient(w, h, [(28, 28, 36), C['char'], mixc(C['char'], C['dpurple'], .6)])
    bg = dither_mix(bg, C['dpurple'], radial(w, h, 180, 120, 300, 1.2) * .6)
    img = Image.fromarray(bg).convert('RGBA')
    d = ImageDraw.Draw(img)
    # curved clear plastic bin walls with reflections
    for side in (-1, 1):
        x0 = 180 + side * 175
        d.arc([x0 - 120, -100, x0 + 120, 760], 90 + (0 if side > 0 else 180) - 90, 90 + (0 if side > 0 else 180) + 90, fill=mixc(C['char'], C['swhite'], .25), width=3)
    for k in range(3):
        d.line([(30 + k * 9, 60), (18 + k * 9, 520)], fill=mixc(C['char'], C['cyan'], .18 - k * .04), width=2)
        d.line([(320 - k * 9, 60), (334 - k * 9, 520)], fill=mixc(C['char'], C['cyan'], .14 - k * .04), width=2)
    # cyclone filter mesh at top
    d.rectangle([40, 0, 320, 70], fill=(30, 30, 40))
    for x in range(40, 321, 8):
        d.line([(x, 0), (x, 70)], fill=mixc(C['char'], C['dpurple'], .6))
    for y in range(0, 71, 8):
        d.line([(40, y), (320, y)], fill=mixc(C['char'], C['dpurple'], .6))
    d.rectangle([36, 70, 324, 78], fill=(22, 22, 30))
    d.line([(36, 78), (324, 78)], fill=C['dpurple'])
    # intake hole top-left
    ell(d, 92, 96, 36, 12, (14, 14, 20), outline=C['dpurple'])
    # back debris mounds (far)
    rnd = random.Random(21)
    for k in range(8):
        x = rnd.uniform(0, w)
        draw_lint(d, x, 410 + rnd.uniform(-20, 10), rnd.uniform(30, 55), [mixc(C['lint'], C['char'], .55), mixc(C['dpurple'], C['char'], .3)], n=40, seed=k)
    # floor mound of lint
    d.ellipse([-60, 430, 420, 760], fill=mixc(C['lint'], C['dpurple'], .35))
    d.arc([-60, 430, 420, 760], 200, 340, fill=C['lint'], width=2)
    for k in range(14):
        draw_lint(d, rnd.uniform(-10, w + 10), rnd.uniform(450, 600), rnd.uniform(25, 45), [C['lint'], mixc(C['lint'], C['dpurple'], .4), C['swhite'], mixc(C['lint'], C['char'], .3)], n=34, seed=40 + k, lw=1)
    # crumbs / debris
    for k in range(40):
        x, y = rnd.uniform(0, w), rnd.uniform(440, 620)
        c = rnd.choice([C['swhite'], C['lint'], mixc(C['rust'], C['char'], .4), C['dpurple']])
        r = rnd.uniform(1, 3)
        disc(d, x, y, r, c)
    # a stray hair
    d.line([(10, 470), (80, 455), (160, 470), (240, 452), (350, 466)], fill=(46, 36, 34), width=2)
    return img.convert('RGB')

def lint_pile(R=26, seed=5):
    img = rgba(int(R * 3), int(R * 2.4))
    d = ImageDraw.Draw(img)
    cx, cy = img.width / 2, img.height * .62
    ell(d, cx, cy + R * .25, R * 1.1, R * .4, mixc(C['char'], (0, 0, 0), .3) + (160,))
    draw_lint(d, cx, cy, R, [C['lint'], C['swhite'], mixc(C['lint'], C['dpurple'], .4)], n=60, seed=seed)
    return img
