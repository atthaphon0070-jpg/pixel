"""EP.22 'The Forbidden Drink' - scene renderers (virtual canvas 360x640)."""
import math
import numpy as np
from PIL import Image, ImageDraw
from pixlib import *

RNG = np.random.default_rng(22)
BPM = 124.0
BEAT = 60.0 / BPM

# =====================================================================================
# WORLD 1+2 : VIP KARAOKE ROOM  (world units = canvas px at zoom 1)
# =====================================================================================
GLASS_X, GLASS_BOT = 215.0, 494.0
GLASS_H, GLASS_TW, GLASS_BW = 50.0, 29.0, 22.0
GS = 0.42            # glass local units -> world units (realistic scale next to adults)
RIM_Y = GLASS_BOT - GLASS_H * GS          # 444
FOAM_TOP = RIM_Y - 1.6
LIQ_Y = RIM_Y + 5.0

_foam_bubs = [(RNG.uniform(-14.8, 14.8), RNG.uniform(-2.2, 5.0), RNG.uniform(0.35, 1.25)) for _ in range(170)]
_liq_bubs = [(RNG.uniform(-0.45, 0.45), RNG.uniform(0, 1), RNG.uniform(0.18, 0.55), RNG.uniform(0.25, 0.7)) for _ in range(55)]
_cond = [(RNG.uniform(-0.5, 0.5), RNG.uniform(0.15, 0.95), RNG.uniform(0.2, 0.45)) for _ in range(40)]
_carpet_seed = RNG.integers(0, 1000)


def room_background(t, cam):
    """Screen-space dithered wall/floor so pixel density stays native at every zoom."""
    rows = np.arange(H)
    cols = np.arange(W)
    wy = cam.cy + (rows - cam.sy) / cam.z
    wx = cam.cx + (cols - cam.sx) / cam.z
    v_wall = np.clip(wy / 430.0, 0, 1)
    c0, c1, fr = grad_stops(v_wall, [(0, hx('0C0618')), (0.35, PAL['midnight']), (1.0, hx('2B1546'))])
    wall = dither_rows((c0, c1, fr), H, W)
    v_floor = np.clip((wy - 430) / 210.0, 0, 1)
    f0, f1, ff = grad_stops(v_floor, [(0, hx('241238')), (1, hx('120819'))])
    floor = dither_rows((f0, f1, ff), H, W)
    is_floor = (wy >= 430)[:, None]
    img = np.where(is_floor[..., None] if is_floor.ndim == 2 else is_floor, floor, wall)
    img = np.where(np.broadcast_to(is_floor[..., None], img.shape), floor, wall)
    # acoustic wall panels
    WX, WY = np.meshgrid(wx, wy)
    panel = ((WX % 36) < 1.3) & (WY < 430) & (WY > 130)
    img[panel] = (img[panel] * 0.72).astype(np.uint8)
    # carpet sparkle pattern
    carpet = (WY > 432) & ((((WX * 0.8 + WY * 1.3) % 23) < 0.9) & (((WX - WY * 0.6) % 31) < 6))
    img[carpet] = rgb(hx('3A1D5A'))
    # skirting neon strip where wall meets floor
    strip = (WY > 427) & (WY < 431)
    img[strip] = rgb(hx('5B2A8F'))
    return Image.fromarray(img, 'RGB').convert('RGBA')


VIP_STROKES = [
    [(0, 0), (13, 40), (26, 0)],                                       # V
    [(40, 0), (40, 40)],                                               # I
    [(56, 40), (56, 0), (72, 0), (79, 4), (82, 11), (79, 18), (72, 22), (56, 22)],  # P
]


def draw_vip_sign(d, cam, t, ox=139, oy=62):
    pulse = 0.85 + 0.15 * math.sin(t * 2 * math.pi / (BEAT * 4))
    # back board
    cam.rect(d, ox - 14, oy - 12, ox + 96, oy + 62, fill=hx('140A22'))
    cam.rect(d, ox - 14, oy - 12, ox + 96, oy + 62, outline=hx('43D9FF', 160), width=0.8)
    glow = with_a(PAL['pink'], 70 * pulse)
    for strokes, w, col in ((VIP_STROKES, 7.5, glow), (VIP_STROKES, 4.0, PAL['pink']), (VIP_STROKES, 1.6, hx('FFD3EE'))):
        for s in strokes:
            cam.line(d, [(ox + x, oy + y) for x, y in s], col, w)
    # little stars either side
    for sx_ in (ox - 6, ox + 89):
        a, b = cam.p(sx_, oy + 8)
        draw_star(d, a, b, cam.s(3.2), PAL['cyan'])
    a, b = cam.p(ox + 41, oy + 52)
    if 7 * cam.z < 260:
        ptext(d, (a, b), "KARAOKE", 7.5 * cam.z, PAL['cyan'], anchor='mm')


def draw_karaoke_screen(d, cam, t):
    x0, y0, x1, y1 = 248, 150, 345, 236
    cam.rect(d, x0 - 3, y0 - 3, x1 + 3, y1 + 3, fill=hx('0A0612'))
    cam.rect(d, x0, y0, x1, y1, fill=hx('1E2A6B'))
    cam.rect(d, x0, y0 + 42, x1, y1, fill=hx('2C2475'))
    # animated retro sun + grid
    sx_, sy_ = cam.p((x0 + x1) / 2, y0 + 44)
    d.pieslice([round(sx_ - cam.s(18)), round(sy_ - cam.s(18)), round(sx_ + cam.s(18)), round(sy_ + cam.s(18))], 180, 360, fill=hx('F34CA9'))
    for i in range(5):
        yy = y0 + 44 + i * i * 2.2 + ((t * 6) % 2.2)
        cam.line(d, [(x0, yy), (x1, yy)], hx('43D9FF', 140), 0.5)
    cam.rect(d, x0, y0, x1, y1, outline=PAL['cyan'], width=1.2)
    # karaoke "lyrics" = generic la-la line, wipe highlight (no real song)
    a, b = cam.p((x0 + x1) / 2, y1 - 14)
    if cam.z * 7 < 200:
        ptext(d, (a, b), "~ LA LA LA ~", 7 * cam.z, hx('FFFFFF'), anchor='mm', outline=hx('0A0612'))
        wipe = (t % (BEAT * 8)) / (BEAT * 8)
        notes = "♪ ♫ ♪"
        ptext(d, cam.p((x0 + x1) / 2, y0 + 12), notes, 8 * cam.z, hx('FFF1AF'), anchor='mm')
        # bouncing ball
        bx = x0 + 18 + wipe * (x1 - x0 - 36)
        by = y1 - 24 - abs(math.sin(wipe * math.pi * 6)) * 6
        cam.ell(d, bx, by, 2, 2, fill=PAL['pink'])


def draw_disco_ball(d, ov, cam, t):
    cx, cy, r = 180, 24, 11
    cam.line(d, [(cx, 0), (cx, cy - r)], hx('6B5A80'), 0.8)
    cam.ell(d, cx, cy, r, r, fill=hx('5E6378'))
    rot = t * 1.6
    for i in range(-5, 6):
        for j in range(-5, 6):
            px_, py_ = cx + i * 2.0, cy + j * 2.0
            if (px_ - cx) ** 2 + (py_ - cy) ** 2 > (r - 1) ** 2:
                continue
            k = (i * 3 + j * 5 + int(rot * 4)) % 7
            col = [hx('C9D2E8'), hx('8C93AE'), hx('FFFFFF'), hx('A4ACC8'), PAL['pink'], hx('B0B8D0'), PAL['cyan']][k]
            cam.rect(d, px_ - 0.9, py_ - 0.9, px_ + 0.9, py_ + 0.9, fill=col)
    # light beams (soft, slow - no strobe)
    od = ImageDraw.Draw(ov)
    for k, col in enumerate((PAL['pink'], PAL['cyan'], PAL['violet'], PAL['pink'])):
        ang = math.radians(90 + 55 * math.sin(t * 0.9 + k * 1.7))
        L = 700
        spread = 0.09
        p0 = cam.p(cx, cy)
        p1 = cam.p(cx + L * math.cos(ang - spread), cy + L * math.sin(ang - spread))
        p2 = cam.p(cx + L * math.cos(ang + spread), cy + L * math.sin(ang + spread))
        od.polygon([p0, p1, p2], fill=with_a(col, 26))


def person_front(d, cam, x, yf, h, skin, hair, top, pants, pose, t, seated=False, extra=None):
    """Simple adult figure (approx 7.5-8 heads tall), facing camera."""
    hr = h / 16.0
    sway = pose.get('sway', 0.0)
    hip_y = yf - h * 0.47 if not seated else yf - h * 0.16
    sh_y = hip_y - h * 0.31
    head_y = sh_y - hr * 1.9 + pose.get('bob', 0)
    hx_ = x + sway
    shw = h * 0.125
    # legs
    if seated:
        cam.poly(d, [(x - shw * 0.9, hip_y), (x + shw * 0.9, hip_y), (x + shw * 0.95, hip_y + h * 0.07), (x - shw * 0.95, hip_y + h * 0.07)], fill=pants)
        cam.rect(d, x - shw * 0.9, hip_y + h * 0.05, x - shw * 0.15, yf, fill=pants)
        cam.rect(d, x + shw * 0.15, hip_y + h * 0.05, x + shw * 0.9, yf, fill=pants)
    else:
        cam.poly(d, [(x - shw * 0.8, hip_y), (x - shw * 0.05, hip_y), (x - shw * 0.2 + pose.get('lk', 0), yf), (x - shw * 0.75 + pose.get('lk', 0), yf)], fill=pants)
        cam.poly(d, [(x + shw * 0.05, hip_y), (x + shw * 0.8, hip_y), (x + shw * 0.75 + pose.get('rk', 0), yf), (x + shw * 0.2 + pose.get('rk', 0), yf)], fill=pants)
    cam.rect(d, x - shw * 0.85 + pose.get('lk', 0), yf - 2, x - shw * 0.05 + pose.get('lk', 0), yf + 1, fill=hx('0A0610'))
    cam.rect(d, x + shw * 0.05 + pose.get('rk', 0), yf - 2, x + shw * 0.85 + pose.get('rk', 0), yf + 1, fill=hx('0A0610'))
    # torso
    cam.poly(d, [(x - shw + sway * 0.5, sh_y), (x + shw + sway * 0.5, sh_y), (x + shw * 0.82, hip_y + 2), (x - shw * 0.82, hip_y + 2)], fill=top)
    if extra and 'dress' in extra:
        cam.poly(d, [(x - shw * 0.85, hip_y - 2), (x + shw * 0.85, hip_y - 2), (x + shw * 1.2, hip_y + h * 0.2), (x - shw * 1.2, hip_y + h * 0.2)], fill=top)
    # collar/neck
    cam.rect(d, hx_ - hr * 0.38, sh_y - hr * 0.6, hx_ + hr * 0.38, sh_y + 1, fill=skin)
    # arms (shoulder -> elbow -> hand)
    aw = h * 0.045
    for side, key in ((-1, 'la'), (1, 'ra')):
        sx_ = x + side * shw * 0.92 + sway * 0.5
        elb, hand = pose.get(key, ((sx_ + side * 4, sh_y + h * 0.16), (sx_ + side * 5, sh_y + h * 0.3)))
        cam.line(d, [(sx_, sh_y + 2), elb, hand], top, aw * 1.15)
        cam.ell(d, hand[0], hand[1], hr * 0.42, hr * 0.42, fill=skin)
    # head
    cam.ell(d, hx_, head_y, hr * 0.92, hr * 1.08, fill=skin)
    hs = pose.get('hair', 'short')
    if hs == 'short':
        cam.poly(d, [(hx_ - hr, head_y - hr * 0.1), (hx_ - hr * 0.8, head_y - hr * 1.05), (hx_, head_y - hr * 1.3), (hx_ + hr * 0.85, head_y - hr * 1.0), (hx_ + hr, head_y - hr * 0.1), (hx_ + hr * 0.7, head_y - hr * 0.55), (hx_ - hr * 0.7, head_y - hr * 0.55)], fill=hair)
    elif hs == 'long':
        cam.poly(d, [(hx_ - hr * 1.1, head_y + hr * 2.0), (hx_ - hr * 1.15, head_y - hr * 0.5), (hx_ - hr * 0.6, head_y - hr * 1.2), (hx_ + hr * 0.6, head_y - hr * 1.2), (hx_ + hr * 1.15, head_y - hr * 0.5), (hx_ + hr * 1.1, head_y + hr * 2.0), (hx_ + hr * 0.75, head_y + hr * 2.0), (hx_ + hr * 0.8, head_y - hr * 0.3), (hx_ - hr * 0.8, head_y - hr * 0.3), (hx_ - hr * 0.75, head_y + hr * 2.0)], fill=hair)
    elif hs == 'bun':
        cam.ell(d, hx_, head_y - hr * 1.3, hr * 0.5, hr * 0.42, fill=hair)
        cam.poly(d, [(hx_ - hr, head_y), (hx_ - hr * 0.7, head_y - hr * 1.0), (hx_ + hr * 0.7, head_y - hr * 1.0), (hx_ + hr, head_y), (hx_ + hr * 0.6, head_y - hr * 0.5), (hx_ - hr * 0.6, head_y - hr * 0.5)], fill=hair)
    # face
    ex_ = hr * 0.38
    ey = head_y + hr * 0.05
    eyes_closed = pose.get('laugh', False)
    for s_ in (-1, 1):
        if eyes_closed:
            cam.line(d, [(hx_ + s_ * ex_ - hr * 0.18, ey), (hx_ + s_ * ex_, ey - hr * 0.15), (hx_ + s_ * ex_ + hr * 0.18, ey)], hx('1A0E1E'), 0.35)
        else:
            cam.rect(d, hx_ + s_ * ex_ - hr * 0.12, ey - hr * 0.12, hx_ + s_ * ex_ + hr * 0.12, ey + hr * 0.15, fill=hx('1A0E1E'))
    if pose.get('beard'):
        cam.poly(d, [(hx_ - hr * 0.9, head_y + hr * 0.15), (hx_ + hr * 0.9, head_y + hr * 0.15), (hx_ + hr * 0.55, head_y + hr * 1.05), (hx_, head_y + hr * 1.25), (hx_ - hr * 0.55, head_y + hr * 1.05)], fill=hair)
    mo = pose.get('mouth', 0.0)
    if mo > 0.05:
        cam.ell(d, hx_, head_y + hr * 0.55, hr * 0.28, hr * 0.12 + hr * 0.22 * mo, fill=hx('4A1424'))
    else:
        cam.line(d, [(hx_ - hr * 0.25, head_y + hr * 0.55), (hx_ + hr * 0.25, head_y + hr * 0.55)], hx('6A2A30'), 0.3)
    if pose.get('earring'):
        cam.ell(d, hx_ - hr * 0.95, head_y + hr * 0.45, hr * 0.13, hr * 0.13, fill=PAL['cyan'])
        cam.ell(d, hx_ + hr * 0.95, head_y + hr * 0.45, hr * 0.13, hr * 0.13, fill=PAL['cyan'])
    if extra and 'mic' in extra:
        mx_, my_ = pose.get('ra')[1]
        cam.line(d, [(mx_, my_), (mx_ - 2, my_ - 8)], hx('1A1A24'), 1.4)
        cam.ell(d, mx_ - 2.4, my_ - 9.5, 2.0, 2.0, fill=hx('B8BCC8'))
    return head_y


def drinker(d, cam, t, p, glass_draw):
    """Adult guest seated on right sofa arm, side profile facing LEFT. p: 0 (rest) .. 1 (drinking)."""
    x, seat_y = 287.0, 452.0
    skin, hair, jacket, pants = hx('B9825E'), hx('2A1A14'), hx('263A63'), hx('1A1626')
    hip = (x, seat_y - 4)
    # legs (thigh to the left, shin down)
    cam.poly(d, [(hip[0] + 6, hip[1] - 7), (hip[0] - 26, hip[1] - 6), (hip[0] - 26, hip[1] + 3), (hip[0] + 6, hip[1] + 4)], fill=pants)
    cam.poly(d, [(hip[0] - 26, hip[1] - 6), (hip[0] - 18, hip[1] - 6), (hip[0] - 20, 494), (hip[0] - 27, 494)], fill=pants)
    cam.rect(d, hip[0] - 34, 491, hip[0] - 19, 496, fill=hx('0A0610'))
    # torso, slight lean back when drinking
    lean = 4 * ease(lin(p, 0.4, 1.0))
    sh = (x - 2 + lean, seat_y - 52)
    cam.poly(d, [(hip[0] - 9, hip[1]), (hip[0] + 9, hip[1]), (sh[0] + 9, sh[1]), (sh[0] - 10, sh[1] + 2)], fill=jacket)
    cam.line(d, [(sh[0] - 9, sh[1] + 4), (hip[0] - 8, hip[1] - 2)], hx('3C5590'), 0.8)
    # head (profile, facing left) - tilts back while drinking
    tilt = -14 * ease(lin(p, 0.55, 1.0))
    hcx, hcy = sh[0] - 1, sh[1] - 13
    cam.rect(d, hcx - 2.5, hcy + 5, hcx + 3, sh[1] + 2, fill=skin)  # neck
    R = 8.5
    ang = math.radians(tilt)

    def hp(dx, dy):
        return (hcx + dx * math.cos(ang) - dy * math.sin(ang), hcy + dx * math.sin(ang) + dy * math.cos(ang))
    face = [(-6, -8), (-8.2, -3), (-8.0, -1), (-10.6, 1.8), (-8.3, 3.2), (-8.6, 5.2), (-7.2, 6.2), (-7.4, 8.2), (-4, 9.5), (3, 9), (8, 5), (8.5, -4), (5, -9.5), (-2, -10.5)]
    cam.poly(d, [hp(*q) for q in face], fill=skin)
    cam.poly(d, [hp(*q) for q in [(-6.5, -7.5), (-2, -11.6), (5.5, -10.6), (9.6, -5), (9.3, 2), (5, 1.5), (4, -3.5), (-1, -6.8)]], fill=hair)
    cam.poly(d, [hp(*q) for q in [(-7.2, 5.6), (-4, 9.8), (3, 9.3), (4.5, 4.5), (0.5, 4.8), (-3, 6.4)]], fill=hair)   # beard
    cam.ell(d, *hp(2.6, 1.2), 1.5, 2.0, fill=hx('9A6A4A'))   # ear
    ex, ey = hp(-4.6, -1.6)
    cam.rect(d, ex - 0.6, ey - 0.6, ex + 0.7, ey + 0.8, fill=hx('1A0E1E'))
    cam.line(d, [hp(-6.2, -3.6), hp(-3.4, -4.0)], hair, 0.6)
    mouth = hp(-8.0, 5.4)
    # arm + glass
    rest = (GLASS_X, GLASS_BOT)
    hold = (x - 22, seat_y - 26)
    lip = (mouth[0] - 6.5 * GS - 1.5, mouth[1] + 1.0)
    if p < 0.35:
        u = ease(p / 0.35)
        gpos = (rest[0] + (hold[0] - rest[0]) * u, rest[1] + (hold[1] + 22 * GS - rest[1]) * u)
        gang = 0
    else:
        u = ease((p - 0.35) / 0.65)
        gpos = (hold[0] + (lip[0] - hold[0]) * u, hold[1] + 22 * GS + (lip[1] + 14 * GS - hold[1] - 22 * GS) * u)
        gang = -72 * u
    # upper arm behind glass, forearm to the hand
    hand = glass_point(gpos, gang, 6 * GS, -24 * GS)
    if p > 0.02:
        elbow = (sh[0] + 3, sh[1] + 24)
        cam.line(d, [(sh[0] + 1, sh[1] + 4), elbow, (hand[0] + 6, hand[1] + 4)], jacket, 5.2)
    else:
        cam.line(d, [(sh[0] + 1, sh[1] + 4), (sh[0] - 2, sh[1] + 24), (sh[0] - 14, sh[1] + 34)], jacket, 5.2)
        cam.ell(d, sh[0] - 15, sh[1] + 35, 2.4, 2.2, fill=skin)
    glass_draw(gpos, gang)
    if p > 0.02:
        # hand wraps the glass (fingers in front)
        for k in range(4):
            fx, fy = glass_point(gpos, gang, (6.8 - 0.3 * k) * GS, (-29 + k * 3.4) * GS)
            cam.ell(d, fx, fy, 3.8 * GS, 1.8 * GS, fill=skin, outline=hx('8E5B3E'), width=0.25 * GS)
        tx, ty = glass_point(gpos, gang, -9.5 * GS, -27 * GS)
        cam.ell(d, tx, ty, 1.7 * GS, 3.2 * GS, fill=skin, outline=hx('8E5B3E'), width=0.25 * GS)
    return mouth


def glass_point(base, ang, dx, dy):
    a = math.radians(ang)
    # rotate (dx,dy) about glass base centre; positive ang = clockwise on screen
    return (base[0] + dx * math.cos(a) - dy * math.sin(a), base[1] + dx * math.sin(a) + dy * math.cos(a))


def clip_below(poly, ylev):
    """Keep part of polygon with y >= ylev (Sutherland-Hodgman)."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[1] >= ylev, b[1] >= ylev
        if ina:
            out.append(a)
        if ina != inb:
            u = (ylev - a[1]) / (b[1] - a[1])
            out.append((a[0] + (b[0] - a[0]) * u, ylev))
    return out


def draw_beer_glass(d, ov, cam, t, base, ang=0.0, fill_lvl=1.0, foam=True, detail=True, pour=0.0):
    """Generic straight tumbler (no logos). base = bottom-centre world pos."""
    gp = lambda dx, dy: glass_point(base, ang, dx * GS, dy * GS)
    tw, bw, h = GLASS_TW / 2, GLASS_BW / 2, GLASS_H
    outer = [gp(-bw, 0), gp(bw, 0), gp(tw, -h), gp(-tw, -h)]
    inner = [gp(-bw + 1.3, -1.8), gp(bw - 1.3, -1.8), gp(tw - 1.0, -h), gp(-tw + 1.0, -h)]
    od = ImageDraw.Draw(ov)
    # glass body (slightly bluish transparent)
    od.polygon([cam.p(*q) for q in outer], fill=(200, 230, 255, 38))
    # liquid: level (y-down) - surface stays horizontal while glass tilts
    lvl0 = gp(0, -h + (h - 6) * (1 - fill_lvl) + 6)[1]
    rim_low = max(inner[2][1], inner[3][1])
    lvl = max(lvl0, rim_low - 0.2) if ang != 0 else lvl0
    liq = clip_below(inner, lvl)
    if len(liq) >= 3:
        cam.poly(d, liq, fill=PAL['gold'])
        # darker lower half + bright upper band (dithered by alternating lines when zoomed)
        lowp = clip_below(inner, lvl + (gp(0, 0)[1] - lvl) * 0.55)
        if len(lowp) >= 3:
            cam.poly(d, lowp, fill=hx('E09A22'))
        lowp2 = clip_below(inner, lvl + (gp(0, 0)[1] - lvl) * 0.85)
        if len(lowp2) >= 3:
            cam.poly(d, lowp2, fill=PAL['bronze'])
        if detail:
            for (u, v, r, sp) in _liq_bubs:
                ph = (v - t * sp * 0.6) % 1.0
                q = gp(u * (bw + (tw - bw) * (1 - ph)) * 1.7, -2.5 - ph * (h - 9))
                if q[1] > lvl + 0.8:
                    cam.ell(d, q[0], q[1], r * GS, r * GS, outline=hx('FFE7A0'), fill=None, width=0.12 * GS)
        if foam and fill_lvl > 0.6:
            # foam head
            ftop = [gp(-tw + 0.9, -h + 5.4), gp(tw - 0.9, -h + 5.4), gp(tw - 0.3, -h - 0.2), gp(tw * 0.5, -h - 1.8), gp(0, -h - 2.4), gp(-tw * 0.5, -h - 1.9), gp(-tw + 0.3, -h - 0.2)]
            if ang == 0:
                cam.poly(d, ftop, fill=PAL['foam'])
                cam.poly(d, [gp(-tw + 0.9, -h + 5.4), gp(tw - 0.9, -h + 5.4), gp(tw - 0.9, -h + 4.0), gp(-tw + 0.9, -h + 4.0)], fill=hx('F0D58A'))
                if detail and cam.z > 2.0 / GS:
                    for (fx, fy, fr) in _foam_bubs:
                        if abs(fx) < tw - 1.0 - fr * 0.3:
                            q = gp(fx, -h + fy - 0.4)
                            cam.ell(d, q[0], q[1], fr * GS, fr * 0.9 * GS, fill=hx('FFF8E2'), outline=hx('E8D49E'), width=0.12 * GS)
                            if fr > 0.8:
                                cam.ell(d, q[0] - fr * 0.35 * GS, q[1] - fr * 0.35 * GS, fr * 0.2 * GS, fr * 0.2 * GS, fill=hx('FFFFFF'))
            else:
                # foam rides the surface
                fp = clip_below(inner, lvl - 0.01)
                band = [p for p in fp]
                if len(band) >= 3:
                    ys = [p[1] for p in band]
                    top = min(ys)
                    fb = [(p[0], p[1]) for p in band if p[1] <= top + 4.0]
                    xs = sorted(p[0] for p in band if abs(p[1] - top) < 0.5)
                    if len(xs) >= 2:
                        cam.poly(d, [(xs[0], top), (xs[-1], top), (xs[-1], top + 3.0 * GS), (xs[0], top + 3.0 * GS)], fill=PAL['foam'])
    # glass outline + highlights
    hl = hx('E6F7FF', 210)
    od.line([cam.p(*outer[3]), cam.p(*outer[0]), cam.p(*outer[1]), cam.p(*outer[2])], fill=hl, width=cam.w(0.7 * GS))
    od.line([cam.p(*outer[3]), cam.p(*outer[2])], fill=hx('FFFFFF', 230), width=cam.w(0.6 * GS))
    a1, a2 = gp(-tw + 3.0, -h + 4), gp(-bw + 2.6, -5)
    od.line([cam.p(*a1), cam.p(*a2)], fill=(255, 255, 255, 120), width=cam.w(1.6 * GS))
    a1, a2 = gp(tw - 3.5, -h + 8), gp(bw - 3.2, -14)
    od.line([cam.p(*a1), cam.p(*a2)], fill=(255, 255, 255, 60), width=cam.w(0.8 * GS))
    # thick glass base
    od.polygon([cam.p(*q) for q in [gp(-bw, 0), gp(bw, 0), gp(bw - 0.5, -2.5), gp(-bw + 0.5, -2.5)]], fill=(230, 245, 255, 90))
    if detail and cam.z > 2.5 / GS:
        for (u, v, r) in _cond:
            q = gp(u * (bw + (tw - bw) * v) * 1.95, -v * h)
            od.ellipse([cam.p(q[0] - r * GS, q[1] - r * GS), cam.p(q[0] + r * GS, q[1] + r * GS)], fill=(255, 255, 255, 90))
    return lvl


def draw_table(d, ov, cam, t, glass_on_table=True):
    # table top (perspective trapezoid), glossy dark with neon edge
    cam.poly(d, [(98, 470), (262, 470), (290, 522), (70, 522)], fill=hx('241433'))
    cam.poly(d, [(70, 522), (290, 522), (290, 560), (70, 560)], fill=hx('150B20'))
    cam.line(d, [(70, 522), (290, 522)], PAL['cyan'], 0.8)
    cam.line(d, [(98, 470), (262, 470)], hx('7134BB'), 0.6)
    # reflections of lights on table top
    od = ImageDraw.Draw(ov)
    for k in range(3):
        xx = 120 + ((t * 18 + k * 60) % 160)
        od.polygon([cam.p(xx, 472), cam.p(xx + 8, 472), cam.p(xx + 2, 520), cam.p(xx - 8, 520)], fill=with_a(PAL['pink'] if k % 2 else PAL['cyan'], 30))
    # snack plate with chips
    cam.ell(d, 128, 492, 17, 5, fill=hx('DDE2F0'), outline=hx('8D93B0'), width=0.5)
    for i in range(9):
        cx_, cy_ = 118 + (i * 7) % 22, 489 + (i * 5) % 6
        cam.poly(d, [(cx_, cy_), (cx_ + 4, cy_ - 1), (cx_ + 2, cy_ + 3)], fill=hx('F2C14E'))
    # second plate (fruit)
    cam.ell(d, 160, 510, 11, 3.6, fill=hx('DDE2F0'), outline=hx('8D93B0'), width=0.5)
    for i, col in enumerate((hx('E8455A'), hx('7BD35A'), hx('F7A23B'), hx('E8455A'))):
        cam.ell(d, 154 + i * 4, 508.5, 1.8, 1.6, fill=col)
    # generic soda glass with straw (cyan) + water pitcher
    cam.poly(d, [(98, 500), (110, 500), (109, 478), (99, 478)], fill=hx('2EA3C9'))
    cam.line(d, [(106, 478), (110, 468)], PAL['pink'], 1.0)
    od.polygon([cam.p(97, 501), cam.p(111, 501), cam.p(110, 476), cam.p(98, 476)], outline=(230, 245, 255, 180))
    cam.poly(d, [(256, 505), (270, 505), (272, 474), (254, 474)], fill=hx('6C8FB8'))
    od.polygon([cam.p(255, 506), cam.p(271, 506), cam.p(274, 470), cam.p(252, 470), cam.p(250, 466)], outline=(230, 245, 255, 200))
    # microphone on table
    cam.line(d, [(232, 512), (246, 509)], hx('1A1A24'), 1.6)
    cam.ell(d, 248, 508.5, 2.6, 2.6, fill=hx('B8BCC8'))


def room_scene(t, cam, drink_p=0.0, glass_draw_extra=None, hero_cb=None, beer_fill=1.0, show_foreground=True):
    img = room_background(t, cam)
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # wall light spots
    od = ImageDraw.Draw(ov)
    for k in range(9):
        ang = t * 0.55 + k * 0.7
        wx_ = 180 + 160 * math.sin(ang * 1.3 + k)
        wy_ = 230 + 120 * math.sin(ang * 0.9 + k * 2)
        col = (PAL['pink'], PAL['cyan'], PAL['violet'])[k % 3]
        a, b = cam.p(wx_, wy_)
        r = cam.s(2.2)
        od.ellipse([a - r, b - r, a + r, b + r], fill=with_a(col, 150))
    # side neon strips on wall
    cam.line(d, [(12, 140), (12, 410)], PAL['pink'], 1.4)
    cam.line(d, [(348, 260), (348, 410)], PAL['cyan'], 1.4)
    draw_vip_sign(d, cam, t)
    draw_karaoke_screen(d, cam, t)
    # back sofa
    cam.rect(d, 18, 330, 342, 396, fill=hx('3A1A68'))
    cam.rect(d, 18, 330, 342, 338, fill=hx('7134BB'))
    for xx in (98, 180, 262):
        cam.line(d, [(xx, 338), (xx, 392)], hx('2A124C'), 0.8)
    cam.rect(d, 18, 386, 342, 430, fill=hx('4B2386'))
    cam.rect(d, 18, 386, 342, 391, fill=hx('8B4FD6'))
    # side sofa (right) where drinker sits
    cam.rect(d, 300, 392, 352, 470, fill=hx('3A1A68'))
    cam.rect(d, 268, 440, 352, 470, fill=hx('4B2386'))
    cam.rect(d, 268, 440, 352, 445, fill=hx('8B4FD6'))
    beat = (t / BEAT) % 1.0
    bounce = abs(math.sin(math.pi * t / BEAT))
    # Guest A: singer standing left with mic
    sway = 3 * math.sin(t * 2 * math.pi / (BEAT * 2))
    hyA = 470 - 150 * 0.47 - 150 * 0.31
    person_front(d, cam, 44, 470, 150, hx('C98D6B'), hx('1B1420'), hx('2B7FA8'), hx('1A1626'),
                 dict(sway=sway, hair='short', mouth=0.5 + 0.5 * abs(math.sin(t * 7)), bob=bounce * 1.2,
                      la=((30, hyA + 22), (26, hyA + 42)), ra=((62 + sway, hyA + 18), (50 + sway, hyA - 4)), beard=False), t, extra=('mic',))
    # Guest B: dancer (woman, long hair) arm up on beat
    up = 0.5 + 0.5 * math.sin(t * 2 * math.pi / (BEAT * 2))
    hyB = 470 - 142 * 0.47 - 142 * 0.31
    person_front(d, cam, 104, 456, 142, hx('8D5A3B'), hx('140C10'), hx('B03A8A'), hx('140C18'),
                 dict(sway=-sway, hair='long', mouth=0.3 + 0.4 * up, bob=bounce * 1.5, earring=True,
                      la=((84, hyB + 14 - 18 * up), (80 + 4 * up, hyB - 14 - 22 * up)), ra=((122, hyB + 20), (126, hyB + 38)), lk=-1, rk=1), t, extra=('dress',))
    # Guest C: seated laughing on sofa
    person_front(d, cam, 170, 430, 128, hx('E0B08F'), hx('D9B45A'), hx('5B3BA0'), hx('22183A'),
                 dict(hair='bun', laugh=True, mouth=0.4 + 0.5 * abs(math.sin(t * 9)), bob=1.2 * abs(math.sin(t * 9)),
                      la=((156, 384), (162, 404)), ra=((184, 384), (182, 404))), t, seated=True)
    draw_disco_ball(d, ov, cam, t)
    img.alpha_composite(ov)
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    draw_table(d, ov, cam, t)
    img.alpha_composite(ov)
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    state = {}

    def gdraw(base, ang):
        state['lvl'] = draw_beer_glass(d, ov, cam, t, base, ang, fill_lvl=beer_fill)
        state['base'], state['ang'] = base, ang
        img.alpha_composite(ov)
        ov.paste((0, 0, 0, 0), [0, 0, W, H])
        if glass_draw_extra:
            glass_draw_extra(img, d, ov, base, ang)
    mouth = drinker(d, cam, t, drink_p, gdraw)
    state['mouth'] = mouth
    img.alpha_composite(ov)
    if hero_cb:
        hero_cb(img)
    # foreground silhouettes (parallax, out of focus)
    if show_foreground:
        fd = ImageDraw.Draw(img)
        fz = cam.z * 1.25
        fcam = Cam(cam.cx, cam.cy, fz)
        fcam.ell(fd, -10 + 2 * math.sin(t), 690, 70, 85, fill=hx('0B0614'))
        fcam.ell(fd, 30, 618, 22, 26, fill=hx('0B0614'))
        fcam.ell(fd, 382, 700, 60, 80, fill=hx('0B0614'))
        fcam.line(fd, [(24, 605), (30, 592)], hx('F34CA9', 160), 1.0)
    return img, state


# =====================================================================================
# WORLD 3 : MICROSCOPIC GOLDEN OCEAN
# =====================================================================================
_far = [(RNG.uniform(0, 1), RNG.uniform(0, 1), RNG.uniform(1.2, 3.0), RNG.uniform(14, 26)) for _ in range(70)]
_mid = [(RNG.uniform(0, 1), RNG.uniform(0, 1), RNG.uniform(4, 9), RNG.uniform(26, 44)) for _ in range(26)]
_big = [(RNG.uniform(0, 1), RNG.uniform(0, 1), RNG.uniform(14, 30), RNG.uniform(40, 60)) for _ in range(7)]
_specks = [(RNG.uniform(0, 1), RNG.uniform(0, 1), RNG.uniform(0.3, 1.0)) for _ in range(140)]

_ray_cache = {}


def ocean_scene(t, cam_y=0.0, tilt=0.0, flow=(0.0, 0.0), speed=1.0, wall_x=None, wave=0.0, big=0.0,
                swirl=None, tsunami=0.0, bright=1.0, rim=False, cam_x=0.0):
    """Returns RGBA 360x640. cam_y: world depth of screen centre (0 = just under foam)."""
    BW_, BH_ = (760, 760) if abs(tilt) > 0.2 else (W, H)
    ox, oy = (BW_ - W) / 2, (BH_ - H) / 2
    rows = np.arange(BH_)
    wy = cam_y + rows - BH_ / 2          # world depth per row
    v = np.clip((wy + 260) / 1300.0, 0, 1)
    c0, c1, fr = grad_stops(v, [(0, PAL['champ']), (0.16, PAL['gold']), (0.5, PAL['bronze']), (1.0, PAL['amber'])])
    arr = dither_rows((c0, c1, fr), BH_, BW_).astype(np.int16)
    # light rays (stepped levels for pixel look)
    yy, xx = np.mgrid[0:BH_, 0:BW_]
    ph = (xx + cam_x * 0.3 + (yy + cam_y * 0.2) * 0.42) / 46.0 + t * 0.12
    ray = np.sin(ph) * 0.5 + 0.5
    ray2 = np.sin(ph * 0.53 + 1.7 + t * 0.07) * 0.5 + 0.5
    inten = (ray * ray2) ** 3
    fade = np.clip(1.0 - (wy[:, None] + 200) / 900.0, 0, 1)
    inten = inten * fade * bright
    lvl = np.floor(inten * 3 + BAYER4[yy % 4, xx % 4] * 0.9) / 3.0
    arr += (lvl[..., None] * np.array([46, 40, 22])).astype(np.int16)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, 'RGB').convert('RGBA')
    d = ImageDraw.Draw(img)
    ov = Image.new('RGBA', (BW_, BH_), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    fx, fy = flow
    # floating specks
    for (u, vv, s) in _specks:
        x = (u * BW_ + t * fx * 20 * s + cam_x * s) % BW_
        y = (vv * BH_ - cam_y * s * 0.6 + t * (fy * 20 - 3) * s) % BH_
        col = PAL['champ'] if s > 0.6 else PAL['bronze']
        d.point((int(x), int(y)), fill=col)
    # surface foam band
    surf = BH_ / 2 - cam_y - 200   # world depth -200 = foam underside
    if surf > -60:
        pts = [(0, -10)]
        for x in range(0, BW_ + 8, 8):
            pts.append((x, surf + 5 * math.sin(x * 0.05 + t * 2.0) * (1 + wave * 3) + wave * 14 * math.sin(x * 0.012 - t * 3.0)))
        pts.append((BW_, -10))
        d.polygon(pts, fill=PAL['foam'])
        for x in range(0, BW_, 11):
            yb = surf + 5 * math.sin(x * 0.05 + t * 2.0) * (1 + wave * 3) + wave * 14 * math.sin(x * 0.012 - t * 3.0)
            r = 3 + (x * 7) % 6
            d.ellipse([x - r, yb - r, x + r, yb + r], fill=PAL['foam'], outline=hx('F0D58A'))
            d.point((x - r // 2, int(yb - r // 2)), fill=PAL['white'])
        d.line([(x, surf + 5 * math.sin(x * 0.05 + t * 2.0) * (1 + wave * 3) + wave * 14 * math.sin(x * 0.012 - t * 3.0) + 7) for x in range(0, BW_ + 8, 8)], fill=hx('FFE08A'), width=2)
    # glass wall
    if wall_x is not None and wall_x + ox < BW_ - 1:
        wxs = wall_x + ox
        od.rectangle([wxs, 0, BW_, BH_], fill=(60, 30, 90, 110))
        od.rectangle([wxs, 0, wxs + 5, BH_], fill=(255, 250, 220, 120))
        d.line([(wxs + 1, 0), (wxs + 1, BH_)], fill=PAL['champ'], width=2)
        for k in range(0, BH_, 37):
            yk = (k - cam_y * 0.8) % BH_
            od.rectangle([wxs + 9, yk, wxs + 12, yk + 14], fill=(255, 255, 255, 70))
    # bubbles (parallax layers)
    def layer(lst, par, alpha_fill, alpha_line, scale=1.0):
        for (u, vv, r, sp) in lst:
            r = r * scale
            span = BH_ + 4 * r + 120
            y = (vv * span - t * sp * speed - cam_y * par) % span - 2 * r - 60
            x = (u * (BW_ + 40) + t * fx * sp * 0.6 + cam_x * par + 4 * math.sin(t * 1.3 + u * 20)) % (BW_ + 40) - 20
            bubble(od, x, y, r, a_fill=alpha_fill, a_line=alpha_line)
    layer(_far, 0.4, 25, 120)
    layer(_mid, 0.8, 35, 190)
    if big > 0:
        layer(_big, 1.2, 40, 220, scale=big)
    # jacuzzi swirl
    if swirl is not None:
        sx_, sy_, s_str = swirl
        sx_ += ox; sy_ += oy
        for k in range(26):
            a = t * 5.0 + k * 0.62
            rr = 40 + (k * 13) % 95
            x = sx_ + math.cos(a + rr * 0.02) * rr
            y = sy_ + math.sin(a + rr * 0.02) * rr * 0.75
            bubble(od, x, y, 3 + (k % 5) * 1.6, a_fill=40, a_line=int(220 * s_str))
        for k in range(5):
            a0 = t * 4.0 + k * 1.25
            rr = 60 + k * 22
            od.arc([sx_ - rr, sy_ - rr * 0.75, sx_ + rr, sy_ + rr * 0.75], math.degrees(a0), math.degrees(a0) + 70, fill=with_a(PAL['foam'], int(180 * s_str)), width=2)
    # tsunami wall
    if tsunami > 0:
        front = BW_ * (1.1 - tsunami * 1.3)
        pts = [(BW_ + 20, -20), (BW_ + 20, BH_ + 20)]
        for y in range(BH_ + 20, -21, -16):
            pts.append((front + 30 * math.sin(y * 0.03 + t * 6) + 0.25 * (y - BH_ / 2), y))
        od.polygon(pts, fill=with_a(PAL['gorange'], 120))
        for y in range(-20, BH_ + 20, 9):
            xw = front + 30 * math.sin(y * 0.03 + t * 6) + 0.25 * (y - BH_ / 2)
            r = 4 + (y * 3) % 7
            od.ellipse([xw - r, y - r, xw + r, y + r], fill=with_a(PAL['foam'], 230))
    img.alpha_composite(ov)
    if abs(tilt) > 0.2:
        img = img.rotate(tilt, resample=Image.NEAREST)
        img = img.crop((int(ox), int(oy), int(ox) + W, int(oy) + H))
    return img


# =====================================================================================
# SCIENCE PANEL
# =====================================================================================
def science_panel(img, t, t0, beats):
    """beats: dict of reveal times; drawn over the ocean (top area, below branding)."""
    a_in = ease(lin(t, t0, t0 + 0.25))
    a_out = 1 - ease(lin(t, beats['out'], beats['out'] + 0.3))
    k = a_in * a_out
    if k <= 0.01:
        return
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    y0 = 76 + (1 - k) * -30
    od.rounded_rectangle([12, y0, 348, y0 + 150], radius=8, fill=(40, 20, 8, int(200 * k)), outline=with_a(PAL['champ'], 230 * k), width=2)
    img.alpha_composite(ov)
    if k < 0.6:
        return
    d = ImageDraw.Draw(img)
    ptext(d, (180, y0 + 14), "DURING BREWING", 12, PAL['champ'], anchor='mm', outline=hx('2A1406'))
    ptext(d, (180, y0 + 30), "( alcoholic fermentation )", 9, PAL['honey'], anchor='mm')
    cy = y0 + 82

    def pop(tt):
        return back_out(lin(t, tt, tt + 0.25))
    # sugar
    s = pop(beats['sugar'])
    if s > 0:
        for i, (dx, dy) in enumerate(((-9, -6), (5, -9), (-3, 6), (9, 4))):
            r = 6 * s
            cx_, cy_ = 46 + dx, cy - 6 + dy + math.sin(t * 4 + i) * 1.5
            pts = [(cx_ + r * math.cos(math.radians(60 * j + 30)), cy_ + r * math.sin(math.radians(60 * j + 30))) for j in range(6)]
            d.polygon(pts, fill=hx('FFFFFF'), outline=hx('9AA6C8'))
            d.point((round(cx_ - 2), round(cy_ - 2)), fill=hx('C8D2EE'))
        ptext(d, (46, cy + 26), "SUGAR", 11, PAL['white'], anchor='mm', outline=hx('2A1406'))
    # arrow 1
    a1 = lin(t, beats['yeast'] - 0.1, beats['yeast'] + 0.2)
    if a1 > 0:
        d.line([(76, cy - 6), (76 + 28 * a1, cy - 6)], fill=PAL['champ'], width=3)
        if a1 >= 1:
            d.polygon([(104, cy - 12), (112, cy - 6), (104, cy)], fill=PAL['champ'])
    s = pop(beats['yeast'])
    if s > 0:
        spr, anc = yeast_sprite(15 * s, 'happy')
        paste(img, spr, anc, (140, cy - 8 + math.sin(t * 5) * 1.5))
        ptext(d, (140, cy + 26), "YEAST", 11, PAL['white'], anchor='mm', outline=hx('2A1406'))
        ptext(d, (140, cy + 39), "(a fungus)", 9, PAL['honey'], anchor='mm')
    a2 = lin(t, beats['alcohol'] - 0.15, beats['alcohol'] + 0.15)
    if a2 > 0:
        d.line([(168, cy - 6), (168 + 26 * a2, cy - 6)], fill=PAL['champ'], width=3)
        if a2 >= 1:
            d.polygon([(194, cy - 12), (202, cy - 6), (194, cy)], fill=PAL['champ'])
    s = pop(beats['alcohol'])
    if s > 0:
        # ethanol molecule icon (C-C-O)
        cx_ = 232
        for j, (dx, col, r) in enumerate(((-11, hx('4A4A5A'), 5), (0, hx('4A4A5A'), 5), (11, hx('E8455A'), 5))):
            pass
        d.line([(cx_ - 11, cy - 6), (cx_ + 11, cy - 12)], fill=hx('FFFFFF'), width=2)
        for dx, dy, col, r in ((-11, -6, hx('3E3E50'), 6 * s), (0, -12, hx('3E3E50'), 6 * s), (11, -6, hx('E8455A'), 5.5 * s)):
            d.ellipse([cx_ + dx - r, cy + dy - r, cx_ + dx + r, cy + dy + r], fill=col, outline=hx('FFFFFF'))
        for dx, dy in ((-18, -1), (-15, -14), (17, 0)):
            d.ellipse([cx_ + dx - 2.5 * s, cy + dy - 2.5 * s, cx_ + dx + 2.5 * s, cy + dy + 2.5 * s], fill=hx('FFFFFF'))
        ptext(d, (232, cy + 26), "ALCOHOL", 11, PAL['white'], anchor='mm', outline=hx('2A1406'))
        ptext(d, (232, cy + 39), "(ethanol)", 9, PAL['honey'], anchor='mm')
    s = pop(beats['co2'])
    if s > 0:
        ptext(d, (266, cy - 6), "+", 14, PAL['champ'], anchor='mm')
        for j in range(4):
            by = cy + 2 - ((t - beats['co2']) * 28 + j * 9) % 34
            bx = 306 + (j % 2) * 10 - 5
            d.ellipse([bx - 4 * s, by - 4 * s, bx + 4 * s, by + 4 * s], outline=PAL['champ'], width=1)
            d.point((round(bx - 1.5), round(by - 1.5)), fill=PAL['white'])
        ptext(d, (306, cy + 26), "CO₂", 12, PAL['white'], anchor='mm', outline=hx('2A1406'))
        ptext(d, (306, cy + 39), "(bubbles)", 9, PAL['honey'], anchor='mm')


# =====================================================================================
# WORLD 4 : DIGESTIVE ROUTE  (educational sagittal cutaway, head facing LEFT)
# =====================================================================================
HEAD_OUT = [(300, 92), (250, 66), (190, 64), (138, 84), (112, 120), (104, 150), (100, 168), (74, 196), (80, 204), (92, 208),
            (88, 220), (96, 226), (90, 238), (98, 246), (92, 262), (100, 286), (130, 300), (158, 312), (162, 330), (164, 472),
            (282, 472), (272, 330), (300, 250), (322, 190), (322, 130)]
PATH = [(40, 214), (70, 224), (98, 232), (124, 236), (152, 236), (178, 232), (196, 236), (206, 252), (208, 274), (209, 296),
        (214, 318), (220, 340), (220, 380), (220, 420), (220, 470)]


def _path_cum():
    L = [0.0]
    for a, b in zip(PATH, PATH[1:]):
        L.append(L[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return L
PATH_L = _path_cum()


def path_at(u):
    s = clamp(u) * PATH_L[-1]
    for i in range(len(PATH) - 1):
        if s <= PATH_L[i + 1]:
            k = (s - PATH_L[i]) / max(1e-6, PATH_L[i + 1] - PATH_L[i])
            a, b = PATH[i], PATH[i + 1]
            return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k), math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return PATH[-1], 90.0


def anatomy_scene(t, t0, hero_u, flow_u, labels):
    v = np.linspace(0, 1, H)
    c0, c1, fr = grad_stops(v, [(0, hx('1B102D')), (1, hx('2A1530'))])
    img = Image.fromarray(dither_rows((c0, c1, fr), H, W), 'RGB').convert('RGBA')
    d = ImageDraw.Draw(img)
    # head/neck silhouette
    d.polygon([(x + 0, y + 0) for x, y in HEAD_OUT], fill=PAL['tissue'], outline=hx('5A2A36'))
    d.line(HEAD_OUT + [HEAD_OUT[0]], fill=hx('5A2A36'), width=2)
    # skull/brain area muted
    d.polygon([(140, 92), (190, 74), (250, 76), (296, 100), (312, 140), (300, 176), (210, 180), (150, 160), (128, 128)], fill=hx('C27B76'))
    # spine (vertebrae) behind esophagus
    for k in range(9):
        y = 236 + k * 26
        d.rounded_rectangle([244, y, 268, y + 21], radius=4, fill=hx('E9D6C2'), outline=hx('9A7E6A'))
    # nasal cavity
    d.polygon([(104, 176), (180, 172), (200, 186), (196, 204), (104, 204)], fill=hx('7A3A48'))
    # oral cavity
    d.polygon([(96, 214), (150, 212), (190, 214), (200, 222), (204, 240), (196, 252), (98, 252), (92, 232)], fill=PAL['burg'])
    # palate
    d.line([(100, 210), (182, 208), (198, 214), (202, 226)], fill=hx('F0B0A6'), width=3)
    d.polygon([(198, 220), (204, 234), (200, 236)], fill=hx('C66A72'))      # uvula
    # tongue
    d.chord([96, 226, 206, 282], 180, 360, fill=PAL['rose'])
    d.polygon([(110, 254), (200, 254), (204, 288), (196, 300), (120, 290)], fill=PAL['rose'])
    d.arc([110, 236, 196, 270], 200, 300, fill=hx('C06A76'), width=2)
    # pharynx (posterior, vertical)
    d.polygon([(200, 226), (226, 224), (230, 300), (226, 330), (196, 330), (198, 290), (206, 252)], fill=PAL['burg'])
    # trachea (ANTERIOR / left) with cartilage rings
    d.rectangle([170, 324, 198, 472], fill=hx('5A3550'))
    for k in range(12):
        d.line([(170, 332 + k * 12), (198, 332 + k * 12)], fill=hx('E9D6C2'), width=3)
    # esophagus (POSTERIOR / right) - muscular tube
    d.rectangle([206, 324, 236, 472], fill=PAL['burg'])
    d.line([(206, 324), (206, 472)], fill=hx('C06A76'), width=2)
    d.line([(236, 324), (236, 472)], fill=hx('C06A76'), width=2)
    # epiglottis closed over the airway
    d.polygon([(200, 300), (168, 320), (172, 326), (204, 310)], fill=hx('F0B0A6'), outline=hx('8E3E4E'))
    # lips + glass at mouth
    d.ellipse([84, 218, 100, 230], fill=hx('C9636E'))
    d.ellipse([84, 236, 100, 248], fill=hx('C9636E'))
    gl = [(4, 160), (36, 150), (72, 222), (52, 238)]
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.polygon(gl, fill=(200, 230, 255, 50), outline=(230, 245, 255, 200))
    od.polygon([(36, 196), (60, 186), (72, 222), (52, 238)], fill=with_a(PAL['gold'], 230))
    img.alpha_composite(ov)
    # liquid stream along PATH up to flow_u
    pts = []
    n = 60
    for i in range(n + 1):
        u = i / n * flow_u
        pts.append(path_at(u)[0])
    if len(pts) > 1:
        d.line([(round(x), round(y)) for x, y in pts], fill=PAL['liquid'], width=7, joint='curve')
        d.line([(round(x), round(y) - 2) for x, y in pts], fill=hx('FFDFA0'), width=2)
        for k in range(10):
            u = ((t * 0.9 + k / 10) % 1.0) * flow_u
            (x, y), _ = path_at(u)
            d.rectangle([round(x) - 1, round(y) - 1, round(x) + 1, round(y)], fill=PAL['champ'])
    # labels
    def label(txt, xy, target, a):
        if a <= 0:
            return
        x, y = xy
        d.line([(x, y), target], fill=hx('FFFFFF'), width=1)
        d.rectangle([target[0] - 1, target[1] - 1, target[0] + 1, target[1] + 1], fill=hx('FFFFFF'))
        f = font(11)
        w_ = d.textlength(txt, font=f)
        bx0 = x - w_ / 2 - 5
        ovl = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(ovl).rounded_rectangle([bx0, y - 9, bx0 + w_ + 10, y + 9], radius=4, fill=(20, 8, 20, 215), outline=(255, 255, 255, 200))
        img.alpha_composite(ovl)
        ptext(ImageDraw.Draw(img), (x, y), txt, 11, PAL['white'], anchor='mm')
    dd = d
    label("ORAL CAVITY", (70, 300), (140, 240), labels.get('oral', 0))
    label("PHARYNX", (300, 230), (214, 270), labels.get('phar', 0))
    label("ESOPHAGUS", (300, 400), (226, 400), labels.get('eso', 0))
    label("TRACHEA", (92, 404), (182, 404), labels.get('tra', 0))
    if labels.get('tra', 0) > 0:
        ptext(ImageDraw.Draw(img), (92, 421), "(airway sealed)", 9, hx('F0C0C8'), anchor='mm')
    return img


# =====================================================================================
# ESOPHAGUS INTERIOR (tunnel)
# =====================================================================================
def esophagus_scene(t, scroll, zoom=1.0):
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    cx = 180 + 10 * np.sin((rows + scroll) * 0.012)
    half = 128 + 16 * np.sin((rows + scroll) * 0.03 + t * 3.0)  # peristaltic squeeze
    dist = np.abs(cols - cx) / half
    v = np.clip(dist, 0, 1.6)
    flat = v.ravel()
    c0, c1, fr = grad_stops(np.clip(flat / 1.6, 0, 1), [(0, PAL['burg']), (0.45, hx('5A2A3E')), (0.62, PAL['rose']), (0.8, PAL['tissue']), (1.0, hx('E9A79E'))])
    yy, xx = np.mgrid[0:H, 0:W]
    thr = BAYER4[yy % 4, xx % 4].ravel()
    out = np.where((fr > thr)[:, None], c1, c0).reshape(H, W, 3)
    # muscular folds: rings scrolling upward
    ring = ((rows + scroll + 18 * (dist ** 2)) % 46) < 5
    wallmask = dist > 0.6
    m = ring & wallmask
    out[m] = (out[m] * 0.72).astype(out.dtype)
    ring_hl = (((rows + scroll + 18 * (dist ** 2)) % 46) < 1.5) & wallmask
    out[np.broadcast_to(ring_hl, (H, W))] = rgb(hx('F2B8AE'))
    img = Image.fromarray(out.astype(np.uint8), 'RGB').convert('RGBA')
    d = ImageDraw.Draw(img)
    # golden liquid stream down the lumen
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for k in range(18):
        x = 180 + ((k * 37) % 120) - 60 + 6 * math.sin(t * 3 + k)
        y = ((k * 53) + t * 520) % (H + 80) - 40
        od.line([(x, y), (x, y + 26 + (k % 4) * 8)], fill=with_a(PAL['liquid'], 200), width=2 + k % 3)
    od.polygon([(130, H), (230, H), (220, 0), (140, 0)], fill=with_a(PAL['liquid'], 55))
    img.alpha_composite(ov)
    return img
