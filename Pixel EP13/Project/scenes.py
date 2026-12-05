"""EP13 shot list, synced to the narration (word timestamps from the original file)."""
import math
import numpy as np
from PIL import Image, ImageDraw
from pixlib import *
from characters import draw_head, sprite, paste_sprite
from human import Cam, draw_profile, draw_face_front, draw_eye_section, draw_eye_front, EYE_P
from micro import draw_surface, draw_vessels, draw_bacterium, draw_virus

FPS = 30
DUR = 76.4
ENV = np.zeros(int(DUR * FPS) + 2)   # narration envelope per frame (set by render.py)

# character dialogue windows (from word timestamps)
LINES = {
    'david': [(15.74, 16.24), (16.94, 18.24)],
    'robito': [(46.74, 47.94)],
    'lisa': [(49.78, 51.70)],
}


def mouth(t, who):
    for a, b in LINES[who]:
        if a <= t <= b:
            f = min(len(ENV) - 1, int(t * FPS))
            return clamp(ENV[f] * 1.5)
    return 0.0


# =============================================================== shared pieces
_r = np.random.default_rng(7)
BUILDINGS = []
x = -40
while x < 520:
    w = _r.uniform(22, 48)
    h = _r.uniform(60, 190)
    wins = [(_r.uniform(0, 1), _r.uniform(0, 1), _r.uniform(0, 1)) for _ in range(int(w * h / 180))]
    BUILDINGS.append((x, w, h, wins))
    x += w + _r.uniform(-4, 6)
STARS = [(_r.uniform(0, W), _r.uniform(0, 300), _r.uniform(0, 6.28)) for _ in range(60)]
BOKEH = [(_r.uniform(0, W), _r.uniform(0, H), _r.uniform(2, 5), _r.uniform(0.2, 1.0)) for _ in range(14)]


def bg_city(tau, par=0.0):
    """Phase A night window background. tau is loop-time (continuous across the loop point)."""
    img = to_img(vgrad([PAL['A'][0], PAL['A'][0], PAL['A'][1], PAL['A'][2]], 0, H * 0.95))
    d = ImageDraw.Draw(img)
    for (sx, sy, ph) in STARS:
        if math.sin(tau * 2.5 + ph * 3) > -0.3:
            d.point((round(sx - par * 0.1) % W, round(sy)), fill=PAL['A'][3])
    for i, (bx, bw, bh, wins) in enumerate(BUILDINGS):
        X = bx - par * 0.35
        top = H - 120 - bh
        rect(d, X, top, X + bw, H, hexc('#1B1F45') if i % 2 else hexc('#221F50'))
        for (u, v, ph) in wins:
            if ph > 0.45:
                wx = X + 3 + u * (bw - 7)
                wy = top + 4 + v * (bh - 8)
                wx, wy = round(wx / 3) * 3, round(wy / 4) * 4
                c = PAL['A'][3] if ph > 0.8 else PAL['A'][2]
                rect(d, wx, wy, wx + 1, wy + 2, c)
    for (bx, by, s, sp) in BOKEH:
        xx = (bx + tau * 9 * sp - par * 0.6) % (W + 20) - 10
        yy = (by - tau * 5 * sp) % H
        rect(d, xx, yy, xx + s, yy + s, PAL['A'][2])
        rect(d, xx + 1, yy + 1, xx + s - 1, yy + s - 1, mix(PAL['A'][2], PAL['A'][3], 0.6))
    return img


CAM0 = (-50.0, 41.0, 1.15)


def drop_world(u):
    s = (u + 0.6) / 5.1
    x = lerp(-205, -46, s)
    y = lerp(28, -32, s) - 70 * math.sin(math.pi * clamp(s, -0.3, 1.0))
    return x, y


def draw_trail(d, cam, u, n=16, step=0.05):
    for k in range(1, n):
        uu = u - k * step
        x, y = cam(*drop_world(uu))
        s = max(1, int(3 - k * 0.18))
        if k % 2 == 0 or k < 4:
            c = PAL['A'][2] if k % 3 else PAL['A'][3]
            rect(d, x - s / 2, y - s / 2, x + s / 2, y + s / 2, c)


def opening_frame(t, tau, cam, impact_t=4.5):
    """Wide/medium profile shot with the droplet; tau = loop time for bg/drop."""
    par = (cam.cx - CAM0[0]) * cam.z
    img = bg_city(tau, par)
    draw_profile(img, cam)
    d = ImageDraw.Draw(img)
    u = tau
    if u < impact_t:
        draw_trail(d, cam, u)
        x, y = cam(*drop_world(u))
        r = max(3, cam.s(4.6))
        s1 = drop_world(u - 0.02)
        ang = math.atan2(s1[1] - drop_world(u)[1], s1[0] - drop_world(u)[0])
        pixel_drop(d, x, y, r, tail=0.9, ang=ang)
        sparkle(d, x - r * 0.6, y - r * 0.9, 2 if (int(tau * 15) % 2) else 1, WHITE)
    return img


def droplet_bubble(img, cx, cy, rx, ry, bg_alpha=0.55, rim=PAL['A'][2]):
    """Large translucent droplet (dither-blended) — the Tiny Swimmers' vehicle."""
    lay = img.copy()
    dl = ImageDraw.Draw(lay)
    ell(dl, cx, cy, rx, ry, fill=hexc('#F4EAF2'))
    ell(dl, cx + rx * 0.15, cy + ry * 0.2, rx * 0.8, ry * 0.7, fill=hexc('#EAD8EA'))
    m = poly_mask([(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(0, 6.28, 48)])
    m2 = m & (BAY4_FULL < bg_alpha)
    img.paste(to_img(np.where(m2[..., None], np.asarray(lay), np.asarray(img))))
    d = ImageDraw.Draw(img)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=INK, width=2)
    d.ellipse([cx - rx + 2, cy - ry + 2, cx + rx - 2, cy + ry - 2], outline=rim, width=1)
    d.arc([cx - rx * 0.8, cy - ry * 0.8, cx + rx * 0.8, cy + ry * 0.8], 200, 250, fill=WHITE, width=3)
    rect(d, cx + rx * 0.45, cy - ry * 0.6, cx + rx * 0.45 + 3, cy - ry * 0.6 + 3, WHITE)


def skin_macro(t, scroll_y=0.0, pal=SKIN):
    v = np.clip(1.6 + 0.9 * np.sin((XX * 0.012 + (YY + scroll_y) * 0.02)), 1, 3)
    arr = dither_ramp(v, pal, 2.0)
    img = to_img(arr)
    d = ImageDraw.Draw(img)
    for k in range(40):
        x = hash01(k, 1) * W
        y = (hash01(k, 2) * (H + 40) - scroll_y) % (H + 40) - 20
        rect(d, x, y, x + 2, y + 1, SKIN[1])
        d.point((round(x + 1), round(y - 1)), fill=SKIN[0])
    return img


def hair_log(d, x0, y0, x1, y1, w):
    d.line([(x0, y0), (x1, y1)], fill=HAIR[0], width=w + 2)
    d.line([(x0, y0), (x1, y1)], fill=HAIR[1], width=w)
    d.line([(x0 - w * 0.2, y0 - w * 0.3), (x1 - w * 0.2, y1 - w * 0.3)], fill=HAIR[2], width=max(1, w // 4))


def exclaim(d, x, y, col=PAL['C'][3], n=1):
    for i in range(n):
        xx = x + i * 8
        rect(d, xx - 2, y, xx + 2, y + 11, INK)
        rect(d, xx - 1, y + 1, xx + 1, y + 9, col)
        rect(d, xx - 2, y + 13, xx + 2, y + 17, INK)
        rect(d, xx - 1, y + 14, xx + 1, y + 16, col)


def trio_tiny(d_img, x, y, r, t):
    for i, who in enumerate(('robito', 'david', 'lisa')):
        draw_head(d_img, x + (i - 1) * r * 2.4, y + math.sin(t * 6 + i) * 1, r, who, 'neutral', tail=False)


# =============================================================== SHOTS
def s_open_wide(t):
    k = ease(seg(t, 0.0, 1.7))
    cam = Cam(lerp(CAM0[0], -62, k), lerp(CAM0[1], 12, k), lerp(CAM0[2], 1.45, k))
    return opening_frame(t, t, cam)


def s_track(t):
    lt = t - 1.7
    img = bg_city(t, par=120 + lt * 260)
    d = ImageDraw.Draw(img)
    # speed lines
    for k in range(26):
        y = hash01(k, 11) * H
        L = 20 + 60 * hash01(k, 12)
        x = (hash01(k, 13) * (W + 200) - lt * (500 + 300 * hash01(k, 14))) % (W + 200) - 100
        d.line([(x, y), (x + L, y)], fill=PAL['A'][3] if k % 3 == 0 else PAL['A'][2])
    # approaching face on the right (Lisa notices it)
    e = ease(seg(lt, 0, 1.7))
    z = lerp(1.8, 2.8, e)
    X = lerp(305, 262, e)
    cam = Cam(-70 - (X - 180) / z, -28 - (250 - 320) / z, z)
    draw_profile(img, cam)
    d = ImageDraw.Draw(img)
    cx, cy = 160 + 3 * math.sin(lt * 9), 300 + 4 * math.sin(lt * 7)
    rx, ry = 112 + 4 * math.sin(lt * 11), 104 - 4 * math.sin(lt * 11)
    droplet_bubble(img, cx, cy, rx, ry)
    # characters inside
    lisa_look = (1, -0.2) if lt > 0.75 else (0, 0)
    draw_head(img, cx - 48, cy - 18, 20, 'robito', 'excited', tail_ang=2.6, phase=lt * 14, t=t,
              mouth=0)
    lay = sprite('david', 19, 'surprised' if lt < 0.9 else 'dizzy', rot=lt * 7.5, tail_ang=1.9, phase=lt * 14, t=t)
    paste_sprite(img, lay, cx + 10, cy + 42)
    draw_head(img, cx + 40, cy - 46, 19, 'lisa', 'curious' if lt < 0.75 else 'surprised', look=lisa_look,
              tail_ang=2.4, phase=lt * 12, t=t)
    d = ImageDraw.Draw(img)
    if lt > 0.85:
        exclaim(d, cx + 70, cy - 98)
    # name tags
    ap = seg(lt, 0.05, 0.5)
    if lt < 1.55:
        label(img, 10, 238, 'ROBITO', hexc('#8FB8FF'), 2, tx=cx - 66, ty=cy - 18, appear=ap)
        label(img, 40, 440, 'DAVID', hexc('#FFD36B'), 2, tx=cx - 6, ty=cy + 60, appear=ap)
        label(img, 120, 168, 'LISA', hexc('#E388BB'), 2, tx=cx + 32, ty=cy - 66, appear=ap)
    return img


def s_impact(t):
    lt = t - 3.4
    k = ease(seg(lt, 0, 2.2))
    sx, sy = shake(t, 2 if 4.5 <= t < 4.75 else 0)
    cam = Cam(lerp(-92, -64, k), lerp(-8, -30, k), lerp(2.3, 3.3, k), sx, sy)
    img = opening_frame(t, t, cam)
    d = ImageDraw.Draw(img)
    # route indicator: dotted path from the left edge to the eyebrow
    for j in range(30):
        uu = 1.0 + j * 0.12
        if uu > min(t, 4.5):
            break
        x, y = cam(*drop_world(uu))
        if (j + int(t * 10)) % 3 == 0:
            rect(d, x - 1, y - 1, x, y, PAL['A'][3])
    if t >= 4.5:
        lt2 = t - 4.5
        bx, by = cam(-46, -31)
        wob = math.exp(-lt2 * 5) * math.sin(lt2 * 30)
        rx = cam.s(7.5) * (1 + 0.35 * wob)
        ry = cam.s(4.2) * (1 - 0.35 * wob)
        ell(d, bx, by + ry * 0.2, rx + 1, ry + 1, fill=INK)
        ell(d, bx, by + ry * 0.2, rx, ry, fill=hexc('#F4EAF2'))
        ell(d, bx + rx * 0.2, by + ry * 0.45, rx * 0.6, ry * 0.4, fill=hexc('#D9BED6'))
        rect(d, bx - rx * 0.5, by - ry * 0.4, bx - rx * 0.5 + 3, by - ry * 0.4 + 2, WHITE)
        if lt2 < 0.6:
            # impact burst
            for j in range(12):
                a = j / 12 * 6.28 + 0.3
                rr = cam.s(6) + lt2 * 160 * (0.6 + 0.4 * hash01(j, 1))
                px, py = bx + math.cos(a) * rr, by + math.sin(a) * rr * 0.7 + lt2 * lt2 * 200
                s = max(1, int(4 - lt2 * 6))
                rect(d, px, py, px + s, py + s, PAL['A'][3] if j % 2 else PAL['A'][2])
            rr = cam.s(8) + lt2 * 120
            d.ellipse([bx - rr, by - rr * 0.6, bx + rr, by + rr * 0.6], outline=PAL['A'][3])
        if lt2 > 0.25:
            label(img, 20, 120, 'EYEBROW', WHITE, 2, tx=bx - rx, ty=by, appear=seg(lt2, 0.25, 0.7))
    return img


def s_inside(t):
    lt = t - 5.6
    img = skin_macro(t, scroll_y=lt * 4)
    d = ImageDraw.Draw(img)
    # eyebrow hair logs (behind)
    for k in range(5):
        x0 = -40 + k * 95 + 8 * math.sin(k)
        hair_log(d, x0, 640, x0 + 150, 80, 14)
    # lashes + the glossy eye at the bottom edge
    ell(d, 180, 700, 260, 90, fill=hexc('#20304A'))
    ell(d, 180, 704, 255, 86, fill=PAL['B'][3])
    ell(d, 200, 720, 70, 70, fill=IRIS[1])
    for k in range(14):
        x = 10 + k * 26
        d.line([(x, 612), (x - 10 + k, 560)], fill=HAIR[0], width=4)
    # droplet dome
    droplet_bubble(img, 180, 470, 230, 260, bg_alpha=0.5)
    d = ImageDraw.Draw(img)
    for k in range(2):  # foreground hairs
        x0 = 10 + k * 260
        hair_log(d, x0, 700, x0 + 90, 380, 18)
    bob = lambda i: 3 * math.sin(t * 3 + i * 1.7)
    p = lt
    r_expr = 'confident' if p < 1.9 else 'worried'
    d_expr = 'happy' if p < 0.6 else ('surprised' if p < 2.2 else 'worried')
    l_expr = 'curious' if p < 0.6 else ('surprised' if p < 1.6 else 'observe')
    l_look = (0, 0) if p < 0.6 else (0.3, 1)
    r_look = (0, 0) if p < 0.6 else ((1, 0) if p < 1.9 else (0.4, 1))
    draw_head(img, 85, 300 + bob(0), 30, 'robito', r_expr, look=r_look, tail_ang=2.2, phase=t * 6, t=t)
    draw_head(img, 185, 350 + bob(1), 30, 'david', d_expr, look=(0, 0.6) if p > 2.2 else (0, 0), tail_ang=1.4,
              phase=t * 6, t=t)
    draw_head(img, 285, 290 + bob(2), 30, 'lisa', l_expr, look=l_look, tail_ang=0.9, phase=t * 5, t=t)
    d = ImageDraw.Draw(img)
    if 0.6 < p < 2.4:
        exclaim(d, 300, 228)
    if p > 1.2:
        # pixel sign pointing to the eye below
        a = seg(p, 1.2, 1.5)
        if int(t * 4) % 2 == 0 or p < 1.5:
            yy = 410 + 4 * math.sin(t * 8)
            d.polygon([(300, yy + 30), (284, yy + 12), (294, yy + 12), (294, yy), (306, yy), (306, yy + 12),
                       (316, yy + 12)], fill=PAL['B'][2], outline=INK)
        label(img, 230, 385, 'EYE', PAL['B'][2], 2, appear=a)
    return img


SLIDE_PATH = [(52, -33), (54, -24), (51, -16), (47, -10), (44, -3)]


def _path_pt(P, u):
    u = clamp(u)
    L = len(P) - 1
    f = u * L
    a = min(L - 1, int(f))
    return lerp(P[a][0], P[a + 1][0], f - a), lerp(P[a][1], P[a + 1][1], f - a)


def s_slide(t):
    lt = t - 9.2
    k1 = ease(seg(t, 9.2, 13.0))
    k2 = ease(seg(t, 13.0, 15.4))
    cam = Cam(44, lerp(lerp(-30, -14, k1), -6, k2), lerp(lerp(5.0, 4.0, k1), 4.4, k2))
    img = to_img(vgrad(PAL['A']))
    draw_face_front(img, cam, {'R': {'open': 1.0}}, t=t)
    d = ImageDraw.Draw(img)
    u = ease(seg(t, 11.6, 14.6))
    # wet trail behind
    if u > 0:
        pts = [cam(*_path_pt(SLIDE_PATH, uu)) for uu in np.linspace(0, u, 20)]
        d.line(pts, fill=hexc('#F6EEF2'), width=max(2, int(cam.s(2.5))))
        d.line([(x - 2, y) for x, y in pts], fill=WHITE, width=1)
    # route indicator ahead (marching pixel dots + arrow head)
    if t > 10.0 and u < 0.98:
        for j in range(14):
            uu = u + (j + (t * 3 % 1)) / 14 * (1 - u)
            x, y = cam(*_path_pt(SLIDE_PATH, uu))
            if j % 2 == 0:
                rect(d, x - 1, y - 1, x + 1, y + 1, PAL['B'][2])
        ex, ey = cam(*SLIDE_PATH[-1])
        d.polygon([(ex, ey + 6), (ex - 6, ey - 4), (ex + 6, ey - 4)], fill=PAL['B'][2], outline=INK)
    x, y = cam(*_path_pt(SLIDE_PATH, u))
    r = cam.s(5)
    moving = 0 < u < 1
    pixel_drop(d, x, y, r, tail=0.9 if moving else 0.25, ang=-math.pi / 2)
    trio_tiny(img, x, y + 1, max(2, r * 0.18), t)
    d = ImageDraw.Draw(img)
    bx, by = cam(36, -30)
    label(img, 14, 100, 'EYEBROW', WHITE, 2, tx=bx, ty=by, appear=seg(t, 10.9, 11.5))
    lx, ly = cam(36, -14)
    label(img, 14, 250 if ly > 250 else 200, 'EYELID', WHITE, 2, tx=lx, ty=ly, appear=seg(t, 12.9, 13.4))
    ex, ey = cam(38, 2)
    label(img, 14, 420, 'EYE', PAL['B'][2], 2, tx=ex, ty=ey, appear=seg(t, 14.2, 14.6))
    return img


def s_david(t):
    lt = t - 15.4
    img = skin_macro(t, scroll_y=-lt * 160)
    d = ImageDraw.Draw(img)
    # eyelashes rushing past (approaching the eye)
    for k in range(6):
        y = (k * 140 - lt * 260) % 800 - 80
        d.line([(-10, y + 60), (120, y)], fill=HAIR[0], width=7)
        d.line([(250, y + 20), (380, y + 90)], fill=HAIR[0], width=7)
    droplet_bubble(img, 180, 290, 250, 290, bg_alpha=0.55)
    sx, sy = shake(t, 2 if 16.9 <= t < 17.3 else 0)
    zoom = 1 + 0.18 * ease_out(seg(t, 16.9, 17.05))
    R = 50 * zoom
    m = mouth(t, 'david')
    expr = 'shock' if t < 16.9 else 'panic'
    if 15.74 <= t <= 16.3:
        m = max(m, 0.9)
    look = (math.sin(t * 9) * 0.5, -0.3) if t > 16.9 else (0, 0)
    draw_head(img, 40 + sx, 150 + sy, 30, 'robito', 'worried' if t > 15.9 else 'confident', look=(0.8, 0.4),
              tail_ang=2.4, phase=t * 6, t=t)
    draw_head(img, 318 + sx, 160 + sy, 30, 'lisa', 'observe', look=(-0.2, 1), tail_ang=0.8, phase=t * 6, t=t)
    draw_head(img, 180 + sx, 300 + sy, R, 'david', expr, mouth=m, look=look, tail_ang=1.5, phase=t * 10,
              t=t, jitter=int(math.sin(t * 40) * 1) if expr == 'panic' else 0)
    d = ImageDraw.Draw(img)
    if t > 15.7:
        exclaim(d, 250 + sx, 205 + sy, n=2)
    return img


def s_silhouette(t):
    lt = t - 18.7
    img = to_img(vgrad([PAL['B'][0], PAL['B'][0], PAL['B'][1]], 0, H))
    d = ImageDraw.Draw(img)
    for x in range(0, W, 20):
        d.line([(x, 0), (x, H)], fill=hexc('#1D4A78'))
    for y in range(0, H, 20):
        d.line([(0, y), (W, y)], fill=hexc('#1D4A78'))
    k = ease(seg(t, 18.7, 20.8))
    cam = Cam(lerp(0, 22, k), lerp(70, 20, k), lerp(0.95, 1.35, k))
    draw_face_front(img, cam, {'R': {'glow': 1.0, 'wet': 0.5}}, t=t)
    d = ImageDraw.Draw(img)
    # route (eyebrow -> eye)
    pts = [cam(*p) for p in SLIDE_PATH]
    for j, (x, y) in enumerate(pts):
        rect(d, x - 1, y - 1, x + 1, y + 1, PAL['A'][2])
    ex, ey = cam(44, -3)
    pixel_drop(d, ex, ey, max(2, cam.s(3)))
    label(img, 170, 96, 'EYE SURFACE', PAL['B'][2], 2, tx=ex + 8, ty=ey - 10, appear=seg(t, 19.3, 19.9))
    label(img, 14, 440, 'HEAD', PAL['B'][3], 2, appear=seg(t, 18.8, 19.2))
    return img


SECTION_CAM = (-20, 40, 1.05)
SECTION_LABELS = [
    (20.85, 'EYELID', 6, 94, (-132, -112)),
    (21.05, 'LASHES', 6, 440, (-146, 118)),
    (21.25, 'CORNEA', 196, 236, (-112, -24)),
    (21.45, 'TEAR FILM', 6, 330, (-120, 12)),
    (21.65, 'CONJUNCTIVA', 160, 440, (-80, 92)),
    (21.85, 'SCLERA', 268, 370, (60, 78)),
    (22.05, 'LACRIMAL GLAND', 150, 80, (-40, -128)),
]


def s_section(t, gland=0.0, tear=0.4, blink=0.0, particles=None, labels=True, drop=True):
    img = to_img(vgrad([PAL['B'][0], PAL['B'][1], PAL['B'][2]], 0, H))
    z = SECTION_CAM[2]
    cx, cy = SECTION_CAM[0], SECTION_CAM[1]
    if t > 22.45 and labels:
        e = ease_in(seg(t, 22.45, 22.9))
        z = z * math.exp(e * 2.6)
        cx = lerp(cx, -118, e)
        cy = lerp(cy, -8, e)
    cam = Cam(cx, cy, z)
    draw_eye_section(img, cam, blink=blink, tear=tear, drop=(-120, -8, 7) if drop else None, t=t,
                     gland_glow=gland, particles=particles)
    if labels:
        for (t0, s, x, y, tgt) in SECTION_LABELS:
            if t < 22.45:
                label(img, x, y, s, WHITE, 2, tx=cam(*tgt)[0], ty=cam(*tgt)[1], appear=seg(t, t0, t0 + 0.3))
        if t > 22.45:
            d = ImageDraw.Draw(img)
            e = seg(t, 22.45, 22.9)
            for j in range(24):
                a = j / 24 * 6.28
                r0 = 60 + 200 * ((e * 2 + hash01(j, 4)) % 1)
                d.line([(180 + math.cos(a) * r0, 320 + math.sin(a) * r0),
                        (180 + math.cos(a) * (r0 + 30), 320 + math.sin(a) * (r0 + 30))], fill=PAL['B'][3])
    return img


def s_micro(t):
    pan = ease(seg(t, 24.4, 25.1))
    surf = lerp(400, 250, pan)
    img = Image.new('RGB', (W, H))
    draw_surface(img, t, surf_y=surf, scroll=t * 14, fluid=1.0, irritate=ease(seg(t, 23.0, 23.6)) * 0.8,
                 nerves_vis=seg(t, 24.4, 24.9), pulses=float(t > 24.9), pal='B')
    off = surf - 400
    bob = lambda i: 4 * math.sin(t * 2.2 + i * 2)
    draw_head(img, 80, 210 + off + bob(0), 18, 'robito', 'surprised', look=(0.3, 1), tail_ang=2.8, phase=t * 6, t=t)
    draw_head(img, 175, 250 + off + bob(1), 18, 'david', 'worried', look=(0, 1), tail_ang=0.3, phase=t * 6, t=t)
    draw_head(img, 275, 190 + off + bob(2), 18, 'lisa', 'observe', look=(-0.2, 1), tail_ang=0.6, phase=t * 6, t=t)
    label(img, 200, 96 + off * 0.0, 'TEAR FILM', PAL['B'][3], 2, appear=seg(t, 22.95, 23.3) * (1 - pan))
    label(img, 14, 362 + off, 'SURFACE CELLS', WHITE, 2, appear=seg(t, 23.2, 23.6))
    label(img, 14, 430, 'SENSORY NERVES', hexc('#FFE16B'), 2, appear=seg(t, 24.5, 24.9))
    return img


NERVE_PATH = [EYE_P, (-24, -18), (2, -20), (30, -12), (46, -4), (52, -30), (40, -70), (22, -96)]


def s_nerve_head(t):
    img = to_img(vgrad([hexc('#2A0F1E'), PAL['C'][0], PAL['C'][1]], 0, H * 1.2))
    cam = Cam(8, -20, 1.45)
    draw_profile(img, cam, brain=ease(seg(t, 25.6, 25.9)))
    d = ImageDraw.Draw(img)
    P = [cam(*p) for p in NERVE_PATH]
    d.line(P, fill=hexc('#6E4A10'), width=5)
    d.line(P, fill=hexc('#E0B040'), width=3)
    L = len(P) - 1
    for j in range(4):
        u = (t - 25.7) * 0.7 - j * 0.12
        if 0 <= u <= 1:
            f = u * L
            a = min(L - 1, int(f))
            x = lerp(P[a][0], P[a + 1][0], f - a)
            y = lerp(P[a][1], P[a + 1][1], f - a)
            s = 4 - j
            rect(d, x - s, y - s, x + s, y + s, PAL['C'][3] if j else WHITE)
            rect(d, x - s + 1, y - s + 1, x + s - 1, y + s - 1, hexc('#FFB040') if j else PAL['C'][3])
    # brain signal arrival
    if t > 26.4:
        bx, by = P[-1]
        rr = 6 + ((t - 26.4) * 40) % 26
        d.ellipse([bx - rr, by - rr, bx + rr, by + rr], outline=PAL['C'][3])
        sparkle(d, bx, by, 4, WHITE)
    ex, ey = cam(*EYE_P)
    d.ellipse([ex - 9, ey - 7, ex + 9, ey + 7], outline=PAL['C'][3])
    label(img, 170, 96, 'BRAIN', PAL['C'][3], 2, tx=P[-1][0], ty=P[-1][1], appear=seg(t, 26.3, 26.7))
    label(img, 8, 400, 'SENSORY NERVE', hexc('#FFE16B'), 2, tx=P[2][0], ty=P[2][1], appear=seg(t, 25.7, 26.1))
    return img


def s_blink(t):
    img = to_img(vgrad([PAL['C'][0], PAL['C'][1], PAL['C'][2]], 0, H))
    w = ease(seg(t, 27.75, 28.1)) * (1 - 0.6 * ease(seg(t, 29.0, 29.8)))
    closeR = 1 - ease(seg(t, 27.9, 28.15)) + ease(seg(t, 28.75, 29.05))
    closeR = clamp(closeR)
    cam = Cam(24, -6, 2.6)
    st = {'wince': w, 'mouth': 'grimace' if w > 0.3 else 'neutral',
          'R': {'open': closeR, 'red': 0.15 * seg(t, 28.8, 29.8), 'tear': 0.35 * seg(t, 28.8, 29.5), 'wet': 0.5},
          'L': {'open': lerp(1, 0.55, w)}}
    sx, sy = shake(t, 1 if 28.0 < t < 28.4 else 0)
    cam.ox, cam.oy = sx, sy
    draw_face_front(img, cam, st, t=t)
    return img


def s_vessels(t):
    img = Image.new('RGB', (W, H))
    dil = ease(seg(t, 32.1, 33.0))
    draw_vessels(img, t, dil=dil, zoom=lerp(1.0, 1.12, seg(t, 30.0, 33.1)))
    d = ImageDraw.Draw(img)
    if dil > 0.05:
        for (x, y) in ((120, 190), (250, 330)):
            o = 10 + 8 * dil
            for s in (-1, 1):
                d.polygon([(x + s * (o + 10), y), (x + s * o, y - 6), (x + s * o, y + 6)], fill=WHITE, outline=INK)
    label(img, 150, 92, 'BLOOD VESSELS', WHITE, 2, appear=seg(t, 30.3, 30.7))
    label(img, 14, 440, 'CONJUNCTIVA', PAL['C'][3], 2, appear=seg(t, 31.35, 31.8))
    return img


def s_redeye(t):
    img = to_img(vgrad([PAL['C'][0], PAL['C'][1]], 0, H))
    z = lerp(4.6, 3.8, ease(seg(t, 33.1, 35.5)))
    cam = Cam(42, -6, z)
    red = 0.08 + 0.55 * ease(seg(t, 33.4, 34.6))
    draw_face_front(img, cam, {'R': {'red': red, 'tear': 0.3, 'wet': 0.6}}, t=t)
    return img


GLAND = [(62, -20), (70, -22), (77, -18), (66, -14), (74, -13), (80, -11)]


def s_gland(t):
    img = to_img(vgrad([PAL['D'][0], PAL['D'][1]], 0, H))
    cam = Cam(44, -10, 3.4)
    act = seg(t, 37.6, 38.0)
    draw_face_front(img, cam, {'R': {'red': 0.4, 'tear': 0.2 + 0.5 * seg(t, 38.0, 39.5), 'wet': 1.0}}, t=t)
    d = ImageDraw.Draw(img)
    # lacrimal gland (under the skin, upper-outer) — dotted glowing outline
    glow = 0.5 + 0.5 * math.sin(t * 9) * act
    col = mix(PAL['D'][2], PAL['D'][3], glow)
    for (gx, gy) in GLAND:
        x, y = cam(gx, gy)
        r = cam.s(4.5)
        for a in np.linspace(0, 6.28, 18)[:-1]:
            if int(a * 3 + t * 6) % 2 == 0:
                d.point((round(x + math.cos(a) * r), round(y + math.sin(a) * r * 0.8)), fill=col)
        ell(d, x, y, r * 0.75, r * 0.6, fill=mix(hexc('#E0A0B4'), PAL['D'][3], glow * 0.5))
        d.ellipse([x - r * 0.75, y - r * 0.6, x + r * 0.75, y + r * 0.6], outline=col)
    # tears flowing across the eye toward the inner corner
    if t > 37.8:
        for j in range(10):
            u = ((t - 37.8) * 0.6 + j / 10) % 1
            gx = lerp(74, 18, u)
            gy = -9 + 10 * math.sin(math.pi * u) * 0.6 + (j % 3) * 1.5
            x, y = cam(gx, gy)
            pixel_drop(d, x, y, max(2, cam.s(1.4)), body=PAL['D'][2], shade=PAL['D'][1], out=PAL['D'][0])
        for j in range(3):
            ax, ay = cam(lerp(64, 26, j / 2), 6)
            d.polygon([(ax - 7, ay), (ax + 3, ay - 5), (ax + 3, ay + 5)], fill=PAL['D'][3], outline=INK)
    gx, gy = cam(72, -16)
    label(img, 120, 100, 'LACRIMAL GLAND', PAL['D'][3], 2, tx=gx, ty=gy - 10, appear=seg(t, 36.1, 36.6))
    tx_, ty_ = cam(40, 8)
    label(img, 14, 430, 'TEARS', PAL['D'][2], 2, tx=tx_, ty=ty_, appear=seg(t, 38.0, 38.4))
    return img


def blink_curve(t, times, dur=0.16):
    o = 1.0
    for b in times:
        if b <= t <= b + dur:
            o = min(o, abs((t - b) / dur * 2 - 1))
    return o


def s_section_blink(t):
    blink = 1 - blink_curve(t, [40.25, 40.85], 0.3)
    parts = []
    for j in range(16):
        u = ((t - 39.5) * 0.35 + j / 16) % 1
        ang = lerp(-1.0, 1.0, (j * 7 % 16) / 16)
        r = 60 + 5
        x = -60 - (54 + 6) * math.cos(ang)
        y = 62 * math.sin(ang) + u * 60
        parts.append((x - u * 6, y))
    img = s_section(t, gland=1.0, tear=lerp(0.4, 1.4, seg(t, 39.5, 41.0)), blink=blink, particles=parts,
                    labels=False, drop=False)
    label(img, 14, 94, 'BLINK', WHITE, 2, appear=seg(t, 40.2, 40.4))
    label(img, 14, 440, 'TEARS', PAL['D'][2], 2, appear=seg(t, 39.6, 39.9))
    return img


def s_ext_blink(t):
    img = to_img(vgrad([PAL['D'][0], PAL['D'][1], PAL['D'][2]], 0, H))
    o = blink_curve(t, [41.15, 41.55, 41.9], 0.16)
    cam = Cam(22, -4, 2.3)
    draw_face_front(img, cam, {'R': {'open': o, 'tear': 0.9, 'red': 0.35, 'wet': 1},
                               'L': {'open': o}}, t=t)
    return img


def wave_wall(img, x, top, pal='D'):
    d = ImageDraw.Draw(img)
    P = PAL[pal]
    pts = [(x - 120, H), (x - 120, top)]
    for k in range(10):
        yy = top + k * (H - top) / 9
        pts.append((x + 14 * math.sin(yy * 0.05) + (20 if k == 0 else 0), yy))
    d.polygon(pts, fill=P[2])
    d.line(pts[2:], fill=P[3], width=3)
    for k in range(18):
        yy = top + hash01(k, 3) * (H - top)
        xx = x + 6 + hash01(k, 4) * 20
        rect(d, xx, yy, xx + 2, yy + 2, P[3])


def s_flood_start(t):
    img = Image.new('RGB', (W, H))
    fl = 0.15 + 0.5 * seg(t, 42.2, 44.5)
    draw_surface(img, t, surf_y=420, scroll=t * 30, flood=fl, fluid=lerp(0.8, 0.4, seg(t, 42.2, 44.5)), pal='D')
    bob = lambda i: 4 * math.sin(t * 3 + i * 2)
    drift = 30 * ease_in(seg(t, 43.6, 44.5))
    draw_head(img, 80 + drift, 230 + bob(0), 20, 'robito', 'surprised', look=(-1, 0), tail_ang=0.2, phase=t * 8, t=t)
    draw_head(img, 180 + drift, 290 + bob(1), 20, 'david', 'worried', look=(-1, 0), tail_ang=0.3, phase=t * 8, t=t)
    draw_head(img, 280 + drift, 220 + bob(2), 20, 'lisa', 'observe', look=(-1, 0.2), tail_ang=0.1, phase=t * 8,
              t=t)
    # tear current wall approaching from the left
    wx = lerp(-160, 60, ease(seg(t, 43.2, 44.5)))
    if wx > -130:
        wave_wall(img, wx, 40)
    label(img, 170, 94, 'TEAR CURRENT', PAL['D'][3], 2, appear=seg(t, 43.3, 43.7))
    return img


def flood_bg(t, strength=1.0):
    img = Image.new('RGB', (W, H))
    draw_surface(img, t, surf_y=520, scroll=t * 220 * strength, flood=strength, fluid=0.2, pal='D')
    d = ImageDraw.Draw(img)
    for k in range(14):  # bubbles
        x = (hash01(k, 21) * (W + 60) + t * (260 + 200 * hash01(k, 22))) % (W + 60) - 30
        y = (hash01(k, 23) * 460 - t * 30 * hash01(k, 24)) % 460 + 20
        r = 2 + int(hash01(k, 25) * 4)
        d.ellipse([x - r, y - r, x + r, y + r], outline=PAL['D'][3])
        d.point((round(x - r / 2), round(y - r / 2)), fill=WHITE)
    return img


def s_flood_wide(t):
    img = flood_bg(t)
    sx, sy = shake(t, 1)
    look = (math.copysign(1, math.sin(t * 5)), 0)
    draw_head(img, 110 + 20 * math.sin(t * 2) + sx, 220 + 10 * math.sin(t * 3) + sy, 24, 'robito', 'panic',
              look=look, tail_ang=math.pi + 0.3 * math.sin(t * 5), phase=t * 16, t=t)
    lay = sprite('david', 22, 'dizzy', rot=t * 5, tail_ang=math.pi, phase=t * 16, t=t)
    paste_sprite(img, lay, 200 + 30 * math.sin(t * 1.7) + sx, 330 + sy)
    draw_head(img, 270 + sx, 190 + 12 * math.sin(t * 2.5) + sy, 22, 'lisa', 'urgent', look=(-0.5, 0),
              tail_ang=math.pi - 0.2, phase=t * 14, t=t)
    return img


def s_robito(t):
    img = flood_bg(t, 0.8)
    sx, sy = shake(t, 1)
    m = mouth(t, 'robito')
    look = (math.sin(t * 6), -0.2 * math.cos(t * 6)) if t < 46.74 else (0.6 * math.sin(t * 3), -0.3)
    draw_head(img, 180 + sx, 270 + sy + 4 * math.sin(t * 4), 58, 'robito', 'panic', mouth=m, look=look,
              tail_ang=math.pi * 0.8 + 0.3 * math.sin(t * 4), phase=t * 14, t=t,
              jitter=int(round(math.sin(t * 50))))
    d = ImageDraw.Draw(img)
    if t > 46.7:
        exclaim(d, 270 + sx, 160 + sy, PAL['D'][3], 1)
        draw_text(img, 286 + sx, 160 + sy, '?', PAL['D'][3], 3)
    return img


def s_lisa(t):
    img = flood_bg(t, 0.9)
    # David tumbling awkwardly behind
    u = seg(t, 48.4, 51.9)
    lay = sprite('david', 24, 'dizzy', rot=t * 6, tail_ang=math.pi, phase=t * 18, t=t)
    paste_sprite(img, lay, lerp(420, -60, u), 390 + 20 * math.sin(t * 4))
    sx, sy = shake(t, 1)
    m = mouth(t, 'lisa')
    expr = 'urgent' if t >= 49.6 else 'observe'
    draw_head(img, 175 + sx, 250 + sy + 3 * math.sin(t * 4), 56, 'lisa', expr, mouth=m,
              look=(-0.6, 0) if t < 49.6 else (0.3, 0.1), tail_ang=math.pi * 0.85, phase=t * 12, t=t)
    return img


def s_away(t):
    img = flood_bg(t, 1.3)
    u = ease_in(seg(t, 51.9, 52.5))
    d = ImageDraw.Draw(img)
    for i, who in enumerate(('robito', 'david', 'lisa')):
        x = lerp(90 + i * 90, 520 + i * 60, u)
        y = 220 + i * 60
        for k in range(4):
            d.line([(x - 40 - k * 15, y - 10 + k * 7), (x - 20 - k * 15, y - 10 + k * 7)], fill=PAL['D'][3])
        lay = sprite(who, 22, 'panic' if who != 'david' else 'dizzy', rot=t * 8 if who == 'david' else 0,
                     tail_ang=math.pi, phase=t * 18, t=t)
        paste_sprite(img, lay, x, y)
    return img


def tiles_bg():
    img = to_img(vgrad([PAL['B'][2], PAL['B'][3]], 0, H))
    d = ImageDraw.Draw(img)
    for x in range(0, W, 30):
        d.line([(x, 0), (x, H)], fill=hexc('#9ACFDF'))
    for y in range(0, H, 30):
        d.line([(0, y), (W, y)], fill=hexc('#9ACFDF'))
    return img


def draw_hand(d, x, y, s=1.0):
    d.rounded_rectangle([x - 16 * s, y - 10 * s, x + 16 * s, y + 18 * s], radius=int(6 * s), fill=SKIN[2],
                        outline=SKIN[0])
    for k in range(4):
        fx = x - 14 * s + k * 8 * s
        d.rounded_rectangle([fx, y - 22 * s, fx + 6 * s, y - 6 * s], radius=int(3 * s), fill=SKIN[2],
                            outline=SKIN[0])
    d.rounded_rectangle([x - 24 * s, y - 4 * s, x - 12 * s, y + 6 * s], radius=int(3 * s), fill=SKIN[2],
                        outline=SKIN[0])


def s_rinse(t):
    img = tiles_bg()
    cam = Cam(30, 10, 2.0)
    o = blink_curve(t, [55.6, 57.0], 0.2)
    red = lerp(0.45, 0.2, seg(t, 52.5, 58.4))
    draw_face_front(img, cam, {'R': {'open': o, 'red': red, 'tear': 0.5, 'wet': 1.0}, 'L': {'open': o},
                               'look': (-0.2, 0)}, t=t)
    d = ImageDraw.Draw(img)
    # cup pouring a gentle stream of clean water across the eye (inner -> outer corner)
    pour = ease(seg(t, 52.7, 53.4))
    cx_, cy_ = 300, 190
    d.polygon([(cx_ - 30, cy_ - 50), (cx_ + 18, cy_ - 70), (cx_ + 30, cy_ - 10), (cx_ - 12, cy_ + 6)],
              fill=hexc('#E3FAFF'), outline=hexc('#15516B'))
    d.polygon([(cx_ - 26, cy_ - 30), (cx_ + 24, cy_ - 46), (cx_ + 28, cy_ - 14), (cx_ - 10, cy_ + 2)],
              fill=PAL['D'][2])
    if pour > 0:
        ix, iy = cam(18, -2)
        P = [(cx_ - 30, cy_ - 46)]
        for k in range(1, 9):
            u = k / 8 * pour
            P.append((lerp(cx_ - 30, ix, u), lerp(cy_ - 46, iy, u) - 40 * math.sin(math.pi * u)))
        d.line(P, fill=PAL['D'][1], width=7)
        d.line(P, fill=PAL['D'][2], width=4)
        for k in range(len(P) - 1):
            if (k + int(t * 12)) % 3 == 0:
                d.line([P[k], P[k + 1]], fill=WHITE, width=1)
        if pour >= 1:
            # sheet of water across the eye toward the outer corner, then down the cheek
            sheet = [cam(18, -2), cam(42, 4), cam(68, 4), cam(74, 30), cam(76, 60)]
            d.line(sheet, fill=PAL['D'][2], width=5)
            for k in range(6):
                u = ((t * 1.5 + k / 6) % 1)
                x, y = cam(lerp(18, 76, u), lerp(-2, 60, u ** 2))
                rect(d, x - 1, y - 1, x + 1, y + 1, WHITE)
            for k in range(4):
                u = (t * 1.2 + k / 4) % 1
                x, y = cam(76, 60 + u * 60)
                pixel_drop(d, x, y, 3, body=PAL['D'][2], shade=PAL['D'][1], out=PAL['D'][0], tail=1, ang=-1.57)
    if t > 54.3:
        a = seg(t, 54.3, 55.0)
        draw_text(img, 180, 88, 'RINSE WITH CLEAN', WHITE, 2, shadow=PAL['D'][0], center=True)  if a >= 1 else \
            label(img, 180 - text_width('RINSE WITH CLEAN', 2) // 2, 88, 'RINSE WITH CLEAN', WHITE, 2, appear=a)
        if t > 55.6:
            label(img, 180 - text_width('WATER OR SALINE', 2) // 2, 106, 'WATER OR SALINE', PAL['D'][3], 2,
                  appear=seg(t, 55.6, 56.2))
    if t > 57.4:
        a = seg(t, 57.4, 57.7)
        hy = 430
        draw_hand(d, 70, hy, 1.2)
        if a > 0.5:
            d.line([(36, hy - 34), (104, hy + 30)], fill=INK, width=8)
            d.line([(104, hy - 34), (36, hy + 30)], fill=INK, width=8)
            d.line([(36, hy - 34), (104, hy + 30)], fill=PAL['C'][1], width=5)
            d.line([(104, hy - 34), (36, hy + 30)], fill=PAL['C'][1], width=5)
        label(img, 130, 420, 'DO NOT RUB', PAL['C'][2], 2, appear=a)
    return img


def s_sti(t):
    img = to_img(vgrad([PAL['E'][0], hexc('#24365A')], 0, H))
    d = ImageDraw.Draw(img)
    # top: sperm cells (our characters)
    d.rounded_rectangle([14, 84, 346, 236], radius=8, outline=PAL['E'][1], width=2)
    for i, who in enumerate(('robito', 'david', 'lisa')):
        draw_head(img, 90 + i * 90, 150 + 3 * math.sin(t * 3 + i), 18, who, 'worried' if who != 'lisa' else 'observe',
                  tail_ang=1.9, tail_len=55, phase=t * 6, t=t)
    label(img, 180 - text_width('SPERM CELLS', 2) // 2, 92, 'SPERM CELLS', PAL['E'][3], 2, appear=seg(t, 58.5, 58.9))
    # bottom: possible pathogens (distinct shapes + colours), in a dashed "possible" frame
    d = ImageDraw.Draw(img)
    vis = seg(t, 59.4, 60.2)
    for x in range(14, 346, 8):
        d.line([(x, 256), (x + 4, 256)], fill=PAL['E'][2])
        d.line([(x, 444), (x + 4, 444)], fill=PAL['E'][2])
    for y in range(256, 444, 8):
        d.line([(14, y), (14, y + 4)], fill=PAL['E'][2])
        d.line([(346, y), (346, y + 4)], fill=PAL['E'][2])
    if vis > 0:
        lay = img.copy()
        dl = ImageDraw.Draw(lay)
        g1, g2 = hexc('#6FCF6A'), hexc('#1E5A2A')
        for k in range(6):
            x = 60 + (k % 3) * 50 + 6 * math.sin(t * 2 + k)
            y = 310 + (k // 3) * 60
            draw_bacterium(dl, x, y, 0.5 + k, 22, g1, g2)
        for k in range(4):
            x = 230 + (k % 2) * 40
            y = 300 + (k // 2) * 60 + 5 * math.sin(t * 2.5 + k)
            ell(dl, x - 5, y, 5, 6, fill=hexc('#B8E86A'), outline=g2)
            ell(dl, x + 5, y, 5, 6, fill=hexc('#B8E86A'), outline=g2)
        for k in range(3):
            draw_virus(dl, 300 + (k % 2) * 20, 300 + k * 40, 8, hexc('#5BC0A0'), hexc('#1A4F42'), t)
        m = BAY4_FULL < vis * 0.85
        img.paste(to_img(np.where(m[..., None], np.asarray(lay), np.asarray(img))))
    label(img, 180 - text_width('POSSIBLE PATHOGENS', 2) // 2, 266, 'POSSIBLE PATHOGENS', hexc('#B8E86A'), 2,
          appear=seg(t, 59.4, 59.9))
    label(img, 180 - text_width('NOT ALWAYS PRESENT', 2) // 2, 420, 'NOT ALWAYS PRESENT', WHITE, 2,
          appear=seg(t, 60.6, 61.2))
    return img


def icon_box(img, x, y, w, h, kind, a, t, text):
    if a <= 0:
        return
    d = ImageDraw.Draw(img)
    yy = y + int((1 - ease_out(a)) * 20)
    d.rounded_rectangle([x, yy, x + w, yy + h], radius=6, fill=hexc('#1B2747'), outline=PAL['E'][2], width=2)
    cx, cy = x + w // 2, yy + 34
    if kind == 'pain':
        d.polygon([(cx + 4, cy - 22), (cx - 12, cy + 2), (cx, cy + 2), (cx - 6, cy + 22), (cx + 14, cy - 4),
                   (cx + 2, cy - 4)], fill=hexc('#FFD36B'), outline=INK)
    elif kind in ('red', 'blur'):
        for off in ((-3, 0), (3, 0)) if kind == 'blur' else ((0, 0),):
            ox = off[0]
            d.polygon([(cx - 26 + ox, cy), (cx + ox, cy - 14), (cx + 26 + ox, cy), (cx + ox, cy + 14)],
                      fill=hexc('#F4B0B0') if kind == 'red' else hexc('#C8D8E8'), outline=INK)
            ell(d, cx + ox, cy, 9, 9, fill=IRIS[1] if kind == 'red' else hexc('#8090A8'))
            ell(d, cx + ox, cy, 4, 4, fill=INK)
        if kind == 'red':
            for k in range(4):
                d.line([(cx - 24 + k * 3, cy - 2 + k), (cx - 12, cy + 2 - k)], fill=PAL['C'][1])
                d.line([(cx + 24 - k * 3, cy - 2 + k), (cx + 12, cy + 2 - k)], fill=PAL['C'][1])
        else:
            m = (BAY4_FULL < 0.4)
            arr = np.asarray(img).copy()
            sl = (slice(cy - 16, cy + 16), slice(cx - 32, cx + 32))
            sub = arr[sl]
            sh = np.roll(sub, 2, axis=1)
            arr[sl] = np.where(m[sl][..., None], sh, sub)
            img.paste(to_img(arr))
    for i, line in enumerate(text.split('/')):
        draw_text(img, cx, yy + 62 + i * 16, line, WHITE, 2, center=True)


def s_doctor(t):
    img = to_img(vgrad([PAL['E'][1], PAL['E'][2], PAL['E'][3]], 0, H))
    cam = Cam(0, 150, 0.75)
    draw_face_front(img, cam, {'R': {'red': 0.3, 'tear': 0.2}, 'look': (0.2, 0)}, t=t)
    d = ImageDraw.Draw(img)
    a = seg(t, 63.0, 63.3)
    if a > 0:
        cx, cy = 304, 190
        s = int(26 * ease_out(a))
        d.rounded_rectangle([cx - s, cy - s, cx + s, cy + s], radius=6, fill=WHITE, outline=INK, width=2)
        w = max(1, s // 3)
        rect(d, cx - w, cy - s + 6, cx + w, cy + s - 6, PAL['C'][1])
        rect(d, cx - s + 6, cy - w, cx + s - 6, cy + w, PAL['C'][1])
    label(img, 180 - text_width('SEEK MEDICAL ADVICE', 2) // 2, 86, 'SEEK MEDICAL ADVICE', WHITE, 2,
          appear=seg(t, 63.1, 63.8))
    icon_box(img, 10, 330, 106, 108, 'pain', seg(t, 65.5, 65.8), t, 'PAIN')
    icon_box(img, 127, 330, 106, 108, 'red', seg(t, 66.2, 66.5), t, 'REDNESS')
    icon_box(img, 244, 330, 106, 108, 'blur', seg(t, 67.1, 67.4), t, 'BLURRED/VISION')
    return img


def s_end(t):
    img = to_img(vgrad([PAL['E'][0], PAL['E'][1], PAL['E'][2]], 0, H))
    d = ImageDraw.Draw(img)
    for k in range(8):
        y = 120 + k * 50
        d.line([(x, y + 3 * math.sin(x * 0.04 + t * 1.5 + k)) for x in range(0, W + 6, 6)], fill=PAL['E'][2])
    for k in range(10):
        x = hash01(k, 31) * W
        y = (hash01(k, 32) * H - t * 18 * (0.5 + hash01(k, 33))) % H
        r = 2 + int(hash01(k, 34) * 3)
        d.ellipse([x - r, y - r, x + r, y + r], outline=PAL['E'][3])
    bob = lambda i: 4 * math.sin(t * 1.6 + i * 2)
    lt = t - 69.0
    draw_head(img, 85, 290 + bob(0), 30, 'robito', 'defeated', look=(0, 0.5), tail_ang=1.9, phase=t * 2,
              wiggle=0.4, t=t)
    lay = sprite('david', 30, 'dizzy', rot=0.25 * math.sin(t * 2), tail_ang=1.5, phase=t * 2, wiggle=0.3, t=t)
    paste_sprite(img, lay, 185, 340 + bob(1))
    l_expr = 'knowing'
    draw_head(img, 285, 280 + bob(2), 30, 'lisa', l_expr, look=(-1, 0.2), tail_ang=1.2, phase=t * 2, wiggle=0.5,
              t=t)
    d = ImageDraw.Draw(img)
    if 70.6 < t < 71.8:   # David's sigh bubble
        u = seg(t, 70.6, 71.8)
        y = 290 - u * 60
        r = 4 + u * 5
        d.ellipse([200 - r, y - r, 200 + r, y + r], outline=WHITE)
    return img


def s_reverse(t):
    """Ocular surface -> eye -> face -> head silhouette -> opening composition."""
    tau = t - DUR
    if t < 74.9:
        k = seg(t, 73.6, 74.9)
        z = 9.0 * math.exp(-k * math.log(9.0 / 0.9))
        cam = Cam(lerp(44, 6, ease(k)), lerp(-2, 60, ease(k)), z)
        img = to_img(vgrad([PAL['E'][0], PAL['E'][1], PAL['E'][2]], 0, H))
        draw_face_front(img, cam, {'R': {'wet': 0.4}}, t=t)
        inset = 1 - ease(seg(t, 73.6, 74.2))
        if inset > 0:
            micro = Image.new('RGB', (W, H))
            draw_surface(micro, t, surf_y=420, scroll=t * 10, pal='B')
            draw_head(micro, 120, 260, 24, 'robito', 'defeated', tail_ang=1.9, t=t)
            draw_head(micro, 190, 300, 24, 'david', 'dizzy', tail_ang=1.6, t=t)
            draw_head(micro, 260, 250, 24, 'lisa', 'knowing', look=(-1, 0), tail_ang=1.3, t=t)
            s = max(0.05, inset)
            sm = micro.resize((max(1, int(W * s)), max(1, int(H * s))), Image.NEAREST)
            ex, ey = cam(42, 0)
            img.paste(sm, (int(ex - sm.width / 2), int(ey - sm.height / 2)))
            d = ImageDraw.Draw(img)
            d.rectangle([ex - sm.width / 2 - 1, ey - sm.height / 2 - 1, ex + sm.width / 2, ey + sm.height / 2],
                        outline=PAL['B'][2])
        return img
    # profile pull-back to the exact opening camera
    k = ease(seg(t, 74.9, DUR - 0.35))
    cam = Cam(lerp(-46, CAM0[0], k), lerp(-20, CAM0[1], k), CAM0[2] * math.exp((1 - k) * math.log(3.2 / CAM0[2])))
    img = opening_frame(t, tau, cam)
    return img


SHOTS = [
    (0.0, 1.7, s_open_wide, 0),
    (1.7, 3.4, s_track, 0),
    (3.4, 5.6, s_impact, 0),
    (5.6, 9.2, s_inside, 0.15),
    (9.2, 15.4, s_slide, 0.2),
    (15.4, 18.7, s_david, 0),
    (18.7, 20.8, s_silhouette, 0.2),
    (20.8, 22.9, s_section, 0.2),
    (22.9, 25.6, s_micro, 0.15),
    (25.6, 27.6, s_nerve_head, 0.15),
    (27.6, 30.0, s_blink, 0),
    (30.0, 33.1, s_vessels, 0.2),
    (33.1, 35.5, s_redeye, 0.15),
    (35.5, 39.5, s_gland, 0.2),
    (39.5, 41.0, s_section_blink, 0.15),
    (41.0, 42.2, s_ext_blink, 0),
    (42.2, 44.5, s_flood_start, 0.15),
    (44.5, 46.4, s_flood_wide, 0),
    (46.4, 48.4, s_robito, 0),
    (48.4, 51.9, s_lisa, 0),
    (51.9, 52.5, s_away, 0),
    (52.5, 58.4, s_rinse, 0.2),
    (58.4, 62.8, s_sti, 0.2),
    (62.8, 69.0, s_doctor, 0.2),
    (69.0, 73.6, s_end, 0.2),
    (73.6, DUR + 0.1, s_reverse, 0.15),
]


def render(t):
    for i, (a, b, fn, dis) in enumerate(SHOTS):
        if a <= t < b:
            img = fn(t)
            if dis > 0 and t < a + dis and i > 0:
                prev = SHOTS[i - 1][2](t)
                img = bayer_dissolve(prev, img, (t - a) / dis, block=2)
            # 74.9 internal cut inside s_reverse: dissolve front face -> profile
            if fn is s_reverse and 74.9 <= t < 75.15:
                prev = s_reverse(74.899)
                img = bayer_dissolve(prev, img, (t - 74.9) / 0.25, block=2)
            return img
    return SHOTS[-1][2](t)
