"""EP.18 'The Alien Abduction' scene renderers. Each returns a 360x640 RGB PIL image."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from core import *
from timeline import HERO_DIALOGUE

MOUTH_ENV = None  # set by render.py: per-frame narration envelope 0..1


def mouth_at(t):
    if MOUTH_ENV is None:
        return 0.0
    for a, b in HERO_DIALOGUE:
        if a - 0.03 <= t <= b + 0.03:
            i = int(t * 30)
            return float(MOUTH_ENV[min(i, len(MOUTH_ENV) - 1)])
    return 0.0


def blinker(t, period=2.7, off=0.0):
    p = (t + off) % period
    return 1.0 if p < 0.09 else 0.0


# ------------------------------------------------------------------ shared environment pieces
P_FAR = Particles(26, 1, 0.15, 0.35)
P_MID = Particles(40, 2, 0.4, 0.7)
P_NEAR = Particles(9, 3, 1.0, 1.4)


def micro_bg(t, f_alien=0.0, camx=0.0, camy=0.0, rays=True, drift=(0, -4)):
    top = mix(hx("#285779"), hx("#573691"), f_alien)
    mid = mix(hx("#1A3557"), hx("#2C1D5A"), f_alien)
    bot = mix(hx("#101C38"), hx("#180F35"), f_alien)
    arr = vgrad([(0, top), (0.45, mid), (1, bot)])
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    lay = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(lay)
    if rays:
        rc = mix((60, 120, 160), (90, 60, 150), f_alien)
        for k in range(5):
            x0 = (40 + k * 85 - camx * 0.1 + 18 * math.sin(t * 0.4 + k)) % 460 - 50
            d.polygon([(x0, -10), (x0 + 22, -10), (x0 + 120, H), (x0 + 60, H)], fill=tuple(int(c * 0.16) for c in rc))
    # far organic blobs
    bc = mix((50, 110, 150), (110, 70, 170), f_alien)
    for k in range(7):
        bx = (k * 67 + 30 - camx * 0.2 + 6 * math.sin(t * 0.3 + k)) % 420 - 30
        by = (k * 97 + 60 - camy * 0.2) % 680 - 20
        r = 18 + (k * 13) % 22
        d.ellipse([bx - r, by - r * 0.8, bx + r, by + r * 0.8], fill=tuple(int(c * 0.45) for c in bc))
    lay = lay.filter(ImageFilter.GaussianBlur(10))
    a = np.asarray(img, np.float32) + np.asarray(lay, np.float32)
    return a


def draw_particles(img, t, camx=0.0, camy=0.0, vx=0.0, vy=-4.0, cols=None, layers=(P_FAR, P_MID)):
    d = ImageDraw.Draw(img)
    cols = cols or [hx("#3F86AA"), hx("#60B8DA"), hx("#A3D9EE")]
    for li, P in enumerate(layers):
        xs, ys = P.positions(t, camx, camy, vx, vy)
        for i in range(len(xs)):
            c = cols[min(len(cols) - 1, int(P.k[i]) if li else 0)]
            r = 0 if li == 0 else (1 if P.k[i] < 2 else 1.5)
            disc(d, xs[i], ys[i], r, c)


def near_bokeh(img, t, camx, camy, col, vx=0, vy=-6):
    """Large foreground out-of-focus particles (dithered rings)."""
    d = ImageDraw.Draw(img)
    xs, ys = P_NEAR.positions(t, camx * 1.4, camy * 1.4, vx, vy)
    for i in range(len(xs)):
        r = 5 + (i % 3) * 3
        d.ellipse([xs[i] - r, ys[i] - r, xs[i] + r, ys[i] + r], outline=col, width=1)
        disc(d, xs[i] - r * 0.3, ys[i] - r * 0.3, 1, col)


class NPC:
    def __init__(self, x, y, L, speed, ang, ph, tint):
        self.x, self.y, self.L, self.speed, self.ang, self.ph, self.tint = x, y, L, speed, ang, ph, tint


NPCS = [NPC(60, 170, 15, 14, 10, 0.3, hx("#DDEEF8")), NPC(300, 230, 13, -11, -5, 1.1, hx("#E4F0FA")),
        NPC(90, 470, 18, 10, -15, 2.0, hx("#D6E8F4")), NPC(290, 520, 16, -9, 12, 2.7, hx("#E8F6FF")),
        NPC(200, 120, 12, 8, 5, 0.9, hx("#D9EBF6")), NPC(30, 330, 14, 12, 0, 1.7, hx("#E0EEF8"))]


def draw_npcs(img, t, camx=0, camy=0, mode="swim", scatter_t=0.0, center=(180, 300), look_up=0.0):
    for k, n in enumerate(NPCS):
        if mode == "swim":
            x = (n.x + n.speed * t - camx * 0.8) % 420 - 30
            y = n.y + 5 * math.sin(t * 1.3 + n.ph) - camy * 0.8
            expr = "neutral" if look_up < 0.5 else ("curious" if k % 2 else "surprise")
            s = swimmer(n.L, t + n.ph, expr, tail_speed=1.0 - 0.8 * look_up, tint=n.tint,
                        look=(0, -look_up), blink=blinker(t, 3.1, n.ph))
            place(img, s, x, y, angle=n.ang * (1 - look_up) + 25 * look_up * (1 if n.speed > 0 else -1), flip=n.speed < 0)
        else:  # scatter radially away from center with trails
            dx, dy = n.x - center[0], n.y - center[1]
            dd = math.hypot(dx, dy) + 1e-3
            ux, uy = dx / dd, dy / dd
            dist = 260 * ease_in(scatter_t) + 40 * scatter_t
            x, y = n.x + ux * dist, n.y + uy * dist
            ang = math.degrees(math.atan2(-uy, ux))
            s = swimmer(n.L, t * 3 + n.ph, "panic", tail_speed=3.5, tint=n.tint, sweat=True)
            d = ImageDraw.Draw(img)
            for j in range(1, 5):
                tx, ty = x - ux * j * 7, y - uy * j * 7
                d.line([(tx, ty), (tx - ux * 5, ty - uy * 5)], fill=hx("#C6FFF4"), width=1)
            place(img, s, x, y, angle=ang)


def tube_overlay(size, p0, p1, r_body, r_tip, taper, rim=(98, 245, 218), glass=(182, 223, 235), a_fill=60,
                 bevel=False, glow_rim=True):
    """Glass micropipette from body point p0 to tip p1 as an RGBA overlay."""
    ov = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x0, y0 = p0; x1, y1 = p1
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    tb = max(0, L - taper)
    def pt(s, w):
        return (x0 + ux * s + nx * w, y0 + uy * s + ny * w)
    def width(s):
        return r_body if s <= tb else r_body + (r_tip - r_body) * ((s - tb) / max(1, taper))
    ss = np.linspace(0, L, 40)
    up = [pt(s, width(s)) for s in ss]
    dn = [pt(s, -width(s)) for s in ss]
    if bevel:
        up[-1] = pt(L + r_tip * 1.6, width(L) * 0.2)
    d.polygon(up + dn[::-1], fill=glass + (a_fill,))
    lw = max(1, int(r_body / 10))
    d.line(up, fill=glass + (235,), width=lw + 1)
    d.line(dn, fill=glass + (200,), width=lw + 1)
    # inner wall (lumen)
    upi = [pt(s, width(s) * 0.62) for s in ss]
    dni = [pt(s, -width(s) * 0.62) for s in ss]
    d.line(upi, fill=glass + (110,), width=lw)
    d.line(dni, fill=glass + (110,), width=lw)
    # highlight stripe
    hl = [pt(s, width(s) * 0.82) for s in ss[:-4]]
    d.line(hl, fill=(255, 255, 255, 200), width=max(1, lw))
    if glow_rim:
        w = width(L)
        a, b_ = pt(L, w), pt(L, -w)
        d.line([a, b_], fill=rim + (255,), width=lw + 1)
    return ov


# ------------------------------------------------------------------ SCENE 1 + 2a : peaceful world, shadow
def scene_peaceful(t):
    camx, camy = 16 * t, 0
    f_alien = ease(seg(t, 2.05, 3.0))
    arr = micro_bg(t, f_alien, camx, camy)
    # giant shadow sweeping
    if t > 1.94:
        sp = seg(t, 1.94, 3.1)
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).ellipse([-260 + 560 * ease(sp) - 200, -180, -260 + 560 * ease(sp) + 260, 520], fill=170)
        sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(30)), np.float32)[:, :, None] / 255.0
        arr = arr * (1 - 0.75 * sh)
        # cyan rim light from above
        arr = add_glow(arr, 180 + 60 * math.sin(t * 2), -40, 260, (60, 160, 150), 0.5 * f_alien)
    pal = PAL_A if f_alien <= 0 else (PAL_B if f_alien >= 1 else PAL_A + PAL_B)
    img = quantize(arr.clip(0, 255), pal)
    draw_particles(img, t, camx, camy, cols=[mix(hx("#3F86AA"), hx("#7E47B8"), f_alien),
                                             mix(hx("#60B8DA"), hx("#A75BE2"), f_alien),
                                             mix(hx("#A3D9EE"), hx("#62F5DA"), f_alien)])
    look_up = ease(seg(t, 2.3, 2.8))
    draw_npcs(img, t, camx, camy, look_up=look_up)
    # hero
    hx_, hy_ = 175 + 4 * math.sin(t * 1.7), 330 + 5 * math.sin(t * 2.2)
    if t < 2.3:
        expr, look, ang = ("smug" if t < 1.2 else "relaxed"), (0.6 if t < 0.8 else -0.2, 0.3 if t > 0.8 else 0), 6
    else:
        expr, look, ang = "curious", (0.2, -1), 6 + 30 * look_up
    s = swimmer(46, t, expr, tail_speed=1.0 - 0.7 * look_up, blink=blinker(t, 2.4, 1.4), look=look)
    place(img, s, hx_, hy_, angle=ang)
    near_bokeh(img, t, camx, camy, mix(hx("#60B8DA"), hx("#62F5DA"), f_alien))
    return img


# ------------------------------------------------------------------ SCENE 2b : the mysterious object (low angle)
def ufo_view(t, tip_y, pal=PAL_B, hero=True, alien=True):
    """Extreme low-angle view of the object descending. Used in S2 and in the final comparison."""
    arr = vgrad([(0, hx("#2C1D5A")), (0.5, hx("#180F35")), (1, hx("#0C0820"))])
    cx = 180
    # violet halo around the object
    arr = add_glow(arr, cx, tip_y - 120, 330, (120, 70, 200), 0.9)
    arr = add_glow(arr, cx, tip_y + 10, 70, (60, 230, 200), 0.8 if alien else 0.4)
    # light cone (fictional tractor beam look)
    if alien:
        cone = Image.new("L", (W, H), 0)
        ImageDraw.Draw(cone).polygon([(cx - 28, tip_y), (cx + 28, tip_y), (cx + 150, H), (cx - 150, H)], fill=150)
        cone = np.asarray(cone.filter(ImageFilter.GaussianBlur(10)), np.float32)[:, :, None] / 255.0
        arr = arr + cone * np.array([60, 200, 180], np.float32) * (0.55 + 0.1 * math.sin(t * 9))
    img = quantize(arr.clip(0, 255), pal)
    rgba = img.convert("RGBA")
    # object body: perspective - wide at top, opening at bottom
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    top_w, bot_w = 150, 38
    body_col = (40, 26, 80, 235) if alien else (182, 223, 235, 110)
    d.polygon([(cx - top_w, -40), (cx + top_w, -40), (cx + bot_w, tip_y), (cx - bot_w, tip_y)], fill=body_col)
    # rings / panels (actually glass reflections)
    for k in range(6):
        yy = ((k * 70 + t * 90) % 420) - 40
        if yy < tip_y - 6:
            f = (yy + 40) / (tip_y + 40)
            w = top_w + (bot_w - top_w) * f
            col = (167, 91, 226, 200) if alien else (255, 255, 255, 150)
            d.line([(cx - w + 3, yy), (cx + w - 3, yy)], fill=col, width=1)
    # edges
    ec = (98, 245, 218, 255) if alien else (220, 240, 250, 255)
    d.line([(cx - top_w, -40), (cx - bot_w, tip_y)], fill=ec, width=2)
    d.line([(cx + top_w, -40), (cx + bot_w, tip_y)], fill=(87, 54, 145, 255) if alien else (150, 190, 210, 255), width=2)
    # highlight stripe
    d.line([(cx - top_w * 0.6, -40), (cx - bot_w * 0.6, tip_y - 8)], fill=(198, 255, 244, 200) if alien else (255, 255, 255, 220), width=1)
    # opening (end-on ellipse)
    d.ellipse([cx - bot_w, tip_y - 9, cx + bot_w, tip_y + 9], fill=(12, 8, 32, 255) if alien else (120, 170, 190, 160),
              outline=ec, width=2)
    if alien:
        # pulsing lights around rim
        for k in range(10):
            a = k / 10 * 2 * math.pi + t * 3
            px, py = cx + math.cos(a) * bot_w, tip_y + math.sin(a) * 9
            if math.sin(a) > -0.3:
                disc(d, px, py, 1.5, (198, 255, 244, 255) if (k + int(t * 8)) % 3 == 0 else (98, 245, 218, 255))
    rgba.alpha_composite(ov)
    img = rgba.convert("RGB")
    if hero:
        dd = ImageDraw.Draw(img)
        # rising particles toward the object
        for k in range(30):
            px = (k * 37 + 11) % 360
            py = (600 - ((t * 70 + k * 53) % 520))
            pull = (600 - py) / 600
            px = px + (cx - px) * pull * 0.6
            disc(dd, px, py, 1 if k % 3 else 0, hx("#62F5DA") if k % 2 else hx("#A75BE2"))
        for k, (x, y, L) in enumerate([(70, 560, 12), (290, 585, 13), (240, 610, 10)]):
            s = swimmer(L, t + k, "surprise", tail_speed=0.3, look=(0, -1), tint=hx("#D6E8F4"))
            place(img, s, x, y, angle=70 if k % 2 == 0 else 110, flip=k % 2 == 1)
        s = swimmer(28, t, "terror", tail_speed=0.0, tail_freeze=1.0, look=(0, -1))
        place(img, s, 165, 575, angle=75)
    return img


def scene_object(t):
    tip_y = -30 + 330 * ease_out(seg(t, 3.0, 4.3)) + 4 * math.sin(t * 2.5) * seg(t, 4.3, 5.3)
    return ufo_view(t, tip_y)


# ------------------------------------------------------------------ SCENE 3 : horror close-up, ALIENS!, run
def scene_horror(t):
    arr = vgrad([(0, hx("#573691")), (0.5, hx("#2C1D5A")), (1, hx("#180F35"))])
    arr = add_glow(arr, 260 + 30 * math.sin(t * 1.5), -60, 320, (70, 220, 190), 0.45 + 0.1 * math.sin(t * 7))
    # moving shadow bands
    k = (t * 60) % 200
    band = np.zeros((H, W, 1), np.float32)
    yy = np.arange(H)[:, None, None]
    band += 0.22 * np.clip(np.sin((yy + k) / 40.0), 0, 1) ** 2
    arr = arr * (1 - band)
    img = quantize(arr.clip(0, 255), PAL_B)
    draw_particles(img, t, 0, 0, vy=-10, cols=[hx("#7E47B8"), hx("#A75BE2"), hx("#62F5DA")])
    p = seg(t, 5.4, 6.4)
    L = int(150 + 40 * ease(seg(t, 5.29, 7.4)))
    expr = "curious" if p < 0.35 else "terror"
    mouth = 0.0 if p < 0.35 else 0.25 + 0.5 * ease(seg(t, 6.0, 7.0))
    freeze = 0.0 if t > 7.25 else 1.2  # tail stops (frozen) then twitches
    s = swimmer(L, t * (4 if t > 7.25 else 1), expr, mouth=mouth, tail_freeze=None if t > 7.25 else freeze,
                look=(0.35, -1), sweat=t > 6.6, tail_speed=3.0)
    place(img, s, 200, 300 - 0.0 * L, angle=12)
    d = ImageDraw.Draw(img)
    if t > 6.8:  # shock lines
        for k in range(10):
            a = k / 10 * 2 * math.pi
            r0 = 150 + 6 * math.sin(t * 30 + k)
            d.line([(200 + math.cos(a) * r0, 290 + math.sin(a) * r0 * 1.1), (200 + math.cos(a) * (r0 + 22), 290 + math.sin(a) * (r0 + 22) * 1.1)],
                   fill=hx("#C6FFF4"), width=2)
    return img


def scene_aliens(t):
    arr = vgrad([(0, hx("#573691")), (1, hx("#180F35"))])
    pulse = 0.5 + 0.5 * math.sin(t * 10)
    arr = add_glow(arr, 180, 280, 330, (179, 51, 89), 0.35 + 0.2 * pulse)
    img = quantize(arr.clip(0, 255), PAL_B + [hx("#B33359"), hx("#6B2A52")])
    draw_particles(img, t, 0, 0, vy=-25, cols=[hx("#7E47B8"), hx("#A75BE2"), hx("#62F5DA")])
    draw_npcs(img, t, mode="scatter", scatter_t=seg(t, 7.55, 8.5) * 0.9, center=(180, 300))
    d = ImageDraw.Draw(img)
    for k in range(14):  # speed burst lines
        a = k / 14 * 2 * math.pi + 0.2
        r0 = 95 + (t * 300 + k * 37) % 140
        d.line([(180 + math.cos(a) * r0, 290 + math.sin(a) * r0), (180 + math.cos(a) * (r0 + 18), 290 + math.sin(a) * (r0 + 18))],
               fill=hx("#FFC875") if k % 2 else hx("#C6FFF4"), width=2)
    m = mouth_at(t)
    s = swimmer(92, t * 4, "panic", mouth=max(0.35, m), sweat=True, tail_speed=2.5, look=(0.2, -0.2))
    place(img, s, 205 + 3 * math.sin(t * 50), 290, angle=8)
    return img


def scene_run(t):
    lt = t - 8.45
    camx = 0
    arr = micro_bg(t, 1.0, camx, 0)
    arr = add_glow(arr, 320, -10, 180, (60, 220, 190), 0.8)
    img = quantize(arr.clip(0, 255), PAL_B)
    rgba = img.convert("RGBA")
    rgba.alpha_composite(tube_overlay((W, H), (420, -120), (300, 70), 46, 26, 60, a_fill=170, glass=(87, 54, 145)))
    img = rgba.convert("RGB")
    draw_particles(img, t, 0, 0, vy=-8, cols=[hx("#7E47B8"), hx("#A75BE2"), hx("#62F5DA")])
    # wrong direction comedy beat
    if lt < 0.45:
        x, y, flip, expr, ts, look = 150 + 70 * ease_out(lt / 0.45), 330 - 30 * lt, False, "panic", 3.0, (1, -0.3)
        ang = 20
    elif lt < 0.85:
        x, y, flip, expr, ts, look = 220, 316, False, "confused", 0.2, (-1, 0) if lt > 0.6 else (1, -1)
        ang = 10
    else:
        q = ease_in((lt - 0.85) / 0.55)
        x, y, flip, expr, ts, look = 220 - 330 * q, 316 + 40 * q, True, "panic", 5.0, (1, 0)
        ang = -10
    m = mouth_at(t)
    s = swimmer(54, t, expr, mouth=m, sweat=True, tail_speed=ts, look=look)
    d = ImageDraw.Draw(img)
    if lt > 0.85:  # pixel trail and dust puff
        for j in range(8):
            tx = x + 30 + j * 14
            d.line([(tx, y - 6 + j % 3 * 6), (tx + 10, y - 6 + j % 3 * 6)], fill=hx("#C6FFF4"), width=2)
        for j in range(6):
            a = j * 1.1
            r = 8 + 30 * seg(lt, 0.85, 1.2)
            disc(d, 225 + math.cos(a) * r, 316 + math.sin(a) * r * 0.6, 3 * (1 - seg(lt, 0.9, 1.4)), hx("#A75BE2"))
    if 0.45 < lt < 0.85:  # "!?" bubble
        pixel_text(img, "?!", (x + 8, y - 42), 18, hx("#FFC875"))
    place(img, s, x, y, angle=ang, flip=flip)
    return img


# ------------------------------------------------------------------ SCENE 4 : chase (side scroller)
OBST = [(10.15, 230), (10.65, 420), (11.05, 260), (11.45, 380), (11.95, 300), (12.45, 410)]


def hero_chase_y(t):
    y = 330 + 18 * math.sin(t * 3.0)
    for (tc, oy) in OBST:
        dt = t - (tc - 0.05)
        if -0.35 < dt < 0.35:
            away = 1 if oy < 330 else -1
            y += away * 55 * math.exp(-(dt / 0.18) ** 2)
    return y


def scene_chase(t):
    lt = t - 9.85
    scroll = 280 * lt
    pulse = 0.5 + 0.5 * math.sin(t * 8)
    arr = vgrad([(0, hx("#3A2C5A")), (0.5, hx("#222440")), (1, hx("#121326"))])
    arr = add_glow(arr, 180, 680, 260, (255, 120, 72), 0.25 + 0.25 * pulse)
    # far parallax tissue blobs
    lay = Image.new("RGB", (W, H), 0)
    d = ImageDraw.Draw(lay)
    for k in range(9):
        bx = (k * 61 - scroll * 0.25) % 440 - 40
        by = 90 + (k * 113) % 480
        r = 20 + (k * 17) % 25
        d.ellipse([bx - r, by - r, bx + r, by + r * 0.8], fill=(80, 40, 90))
    arr += np.asarray(lay.filter(ImageFilter.GaussianBlur(6)), np.float32) * 0.8
    arr = add_glow(arr, 70, hero_chase_y(t), 120, (98, 245, 218), 0.45)
    img = quantize(arr.clip(0, 255), PAL_C + [hx("#62F5DA"), hx("#3BA7A0")])
    d = ImageDraw.Draw(img)
    # mid particles and speed lines
    for k in range(40):
        px = (k * 53 - scroll * (0.6 + (k % 3) * 0.3)) % 400 - 20
        py = (k * 97) % 640
        ln = 4 + (k % 3) * 5
        d.line([(px, py), (px + ln, py)], fill=hx("#FFC875") if k % 5 == 0 else hx("#B33359"), width=1)
    hy = hero_chase_y(t)
    # pursuing object from the left
    ty = hy + 15 * math.sin(t * 4) - 10
    tip_x = 60 + 25 * math.sin(t * 2.2)
    rgba = img.convert("RGBA")
    rgba.alpha_composite(tube_overlay((W, H), (-240, ty - 40), (tip_x, ty), 34, 20, 50, a_fill=190, glass=(87, 54, 145)))
    img = rgba.convert("RGB")
    d = ImageDraw.Draw(img)
    for k in range(12):  # fictional pull particles
        a = (t * 4 + k) % 1.0
        px = tip_x + 14 + 150 * (1 - a)
        py = ty + (k - 6) * 9 * (1 - a)
        disc(d, px, py, 1, hx("#62F5DA"))
    near = any(abs(t - tc) < 0.2 for tc, _ in OBST[2:3])
    s = swimmer(46, t * 1.0, "terror" if near else "panic", mouth=0.3, sweat=True, tail_speed=4.0,
                look=(-1, 0) if (t * 2) % 2 < 0.6 else (1, 0))
    for j in range(5):
        d.line([(230 - 80 - j * 10, hy - 4 + (j % 2) * 8), (230 - 72 - j * 10, hy - 4 + (j % 2) * 8)], fill=hx("#FFE9B8"))
    place(img, s, 232, hy, angle=-(hero_chase_y(t + 0.05) - hy) * 1.2)
    # foreground obstacles (debris cells)
    for (tc, oy) in OBST:
        ox = 232 + (tc - t) * 600
        if -80 < ox < 440:
            r = 38
            d.ellipse([ox - r, oy - r * 0.8, ox + r, oy + r * 0.8], fill=hx("#6B2A52"), outline=hx("#121326"), width=2)
            d.ellipse([ox - r * 0.6, oy - r * 0.55, ox + r * 0.2, oy - r * 0.1], fill=hx("#B33359"))
            disc(d, ox - r * 0.4, oy - r * 0.45, 3, hx("#FF7848"))
            d.ellipse([ox - r * 0.2, oy + r * 0.1, ox + r * 0.5, oy + r * 0.5], outline=hx("#3A2C5A"), width=2)
    return img


# ------------------------------------------------------------------ SCENE 5 : abduction
def scene_capture(t):
    lt = t - 12.99
    arr = vgrad([(0, hx("#2C1D5A")), (1, hx("#0C0820"))])
    ox, oy = 92, 300
    arr = add_glow(arr, ox, oy, 230, (60, 230, 200), 0.55 + 0.1 * math.sin(t * 6))
    arr = add_glow(arr, 330, 600, 200, (179, 51, 89), 0.3)
    # beam cone
    cone = Image.new("L", (W, H), 0)
    ImageDraw.Draw(cone).polygon([(ox, oy - 40), (ox, oy + 40), (W + 40, oy + 170), (W + 40, oy - 170)], fill=90)
    cone = np.asarray(cone.filter(ImageFilter.GaussianBlur(14)), np.float32)[:, :, None] / 255.0
    arr = arr + cone * np.array([70, 200, 190], np.float32)
    img = quantize(arr.clip(0, 255), PAL_B)
    d = ImageDraw.Draw(img)
    # spiral particles converging into the opening
    for k in range(70):
        ph = (t * 0.9 + k / 70) % 1.0
        rad = 230 * (1 - ph) + 6
        ang = k * 2.4 + ph * 9
        px = ox + 20 + math.cos(ang) * rad * 1.2
        py = oy + math.sin(ang) * rad * 0.75
        if px > ox - 5:
            disc(d, px, py, 1 if ph < 0.7 else 0, hx("#62F5DA") if k % 3 else hx("#C6FFF4"))
    # hero struggle then suck-in
    pull = ease_in(seg(t, 14.45, 15.25))
    hx_ = 255 - 45 * ease(seg(t, 12.99, 14.4)) - (255 - 45 - ox + 30) * pull
    hy_ = 300 + 10 * math.sin(t * 9) * (1 - pull)
    sx = 1.0 + 1.3 * pull
    sy = 1.0 - 0.45 * pull
    s = swimmer(40, t * 1.0, "terror" if pull < 0.1 else "panic", mouth=0.4 + 0.3 * pull, sweat=True,
                tail_speed=6.0, look=(-1, 0))
    if t < 15.25:
        place(img, s, hx_, hy_, flip=False, sx=sx, sy=sy, angle=360 * pull * 1.5)
    rgba = img.convert("RGBA")
    rgba.alpha_composite(tube_overlay((W, H), (-260, oy - 20), (ox, oy), 70, 42, 60, a_fill=150, glass=(87, 54, 145)))
    img = rgba.convert("RGB")
    d = ImageDraw.Draw(img)
    if t > 14.9:  # pull-in sparkle ring
        r = 10 + 60 * seg(t, 14.9, 15.4)
        d.ellipse([ox - r * 0.4, oy - r, ox + r * 0.4, oy + r], outline=hx("#C6FFF4"), width=2)
    return img


def tube_interior_bg(t, palette_alien=True, giants=0.0, warp=0.0):
    if palette_alien:
        arr = vgrad([(0, hx("#2C1D5A")), (0.5, hx("#180F35")), (1, hx("#0C0820"))])
    else:
        arr = vgrad([(0, hx("#B6DFEB")), (1, hx("#70A4BC"))])
    return arr


def draw_glass_band(img, y0, y1, t, alien=True):
    """Thick glass wall seen in cross-section (horizontal band)."""
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    gc = (98, 245, 218) if alien else (220, 240, 250)
    d.rectangle([0, y0, W, y1], fill=gc + (55,))
    d.line([(0, y0), (W, y0)], fill=gc + (230,), width=2)
    d.line([(0, y1), (W, y1)], fill=gc + (160,), width=1)
    for k in range(4):  # moving reflections
        x = (k * 110 + t * 70) % 480 - 60
        d.line([(x, y0 + 3), (x + 40, y0 + 3)], fill=(255, 255, 255, 200), width=1)
        d.line([(x + 20, y1 - 3), (x + 34, y1 - 3)], fill=(255, 255, 255, 120), width=1)
    rgba.alpha_composite(ov)
    return rgba.convert("RGB")


def scene_inside(t):
    arr = vgrad([(0, hx("#2C1D5A")), (0.5, hx("#180F35")), (1, hx("#0C0820"))])
    arr = add_glow(arr, 180, 330, 220, (60, 200, 180), 0.35)
    img = quantize(arr.clip(0, 255), PAL_B)
    draw_particles(img, t, 0, 0, vx=-20, vy=0, cols=[hx("#573691"), hx("#7E47B8"), hx("#62F5DA")])
    tumble = seg(t, 15.25, 15.8)
    hx_ = 400 - 300 * ease_out(tumble)
    ang = 720 * ease_out(tumble)
    s = swimmer(46, t, "panic" if tumble < 1 else "confused", mouth=0.4, sweat=True, tail_speed=4, look=(0.5, 0.5))
    place(img, s, hx_, 330, angle=ang)
    d = ImageDraw.Draw(img)
    if t > 15.8:  # bonk stars
        for k in range(5):
            a = t * 6 + k * 1.25
            disc(d, 105 + math.cos(a) * 26, 300 + math.sin(a) * 9, 2, hx("#FFC875"))
    # left end of the tube (closed side) and walls
    img = draw_glass_band(img, 230, 252, t)
    img = draw_glass_band(img, 410, 432, t)
    return img


def scene_plead(t):
    arr = vgrad([(0, hx("#573691")), (0.6, hx("#2C1D5A")), (1, hx("#180F35"))])
    arr = add_glow(arr, 300, 300, 200, (60, 220, 190), 0.45)
    img = quantize(arr.clip(0, 255), PAL_B)
    m = mouth_at(t)
    bump = abs(math.sin((t - 16.54) * 4.2))  # repeatedly bonks into the glass
    x = 215 + 22 * bump
    s = swimmer(108, t * 2, "pleading", mouth=max(0.3, m), tears=True, tail_speed=4, look=(0.6, -0.1))
    place(img, s, x, 290, angle=5, sx=1.0 - 0.06 * (bump > 0.95), sy=1.0 + 0.05 * (bump > 0.95))
    # vertical glass wall on the right
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([300, 0, 330, H], fill=(98, 245, 218, 60))
    d.line([(300, 0), (300, H)], fill=(198, 255, 244, 230), width=2)
    d.line([(330, 0), (330, H)], fill=(98, 245, 218, 140), width=1)
    for k in range(3):
        y = (k * 230 + t * 50) % 700 - 30
        d.line([(305, y), (305, y + 50)], fill=(255, 255, 255, 180), width=1)
    rgba.alpha_composite(ov)
    img = rgba.convert("RGB")
    d = ImageDraw.Draw(img)
    if bump > 0.93:
        for k in range(4):
            d.line([(296, 250 + k * 20), (285, 245 + k * 22)], fill=hx("#C6FFF4"), width=1)
    return img


# ------------------------------------------------------------------ SCENE 6 : masked giants
def giant_layer(t, rise, warp=0.0, alien=True):
    """Blurred masked silhouettes beyond the glass (float array)."""
    arr = vgrad([(0, hx("#2C1D5A")), (0.55, hx("#180F35")), (1, hx("#0C0820"))])
    arr = add_glow(arr, 180, 40, 380, (130, 80, 210), 0.9)
    lay = Image.new("RGB", (W, H), 0)
    m = Image.new("L", (W, H), 0)
    dm = ImageDraw.Draw(m)
    det = Image.new("RGB", (W, H), 0)
    dd = ImageDraw.Draw(det)
    for k, (cx, sc, base) in enumerate([(118, 1.0, 0), (292, 0.78, 60)]):
        cy = 205 + base + (1 - rise) * 420 + 6 * math.sin(t * 0.7 + k)
        hw, hh = 78 * sc, 96 * sc
        dm.ellipse([cx - hw, cy - hh, cx + hw, cy + hh], fill=255)                     # head
        dm.ellipse([cx - hw * 1.12, cy - hh * 1.18, cx + hw * 1.12, cy + hh * 0.15], fill=255)  # puffy cap
        dm.rectangle([cx - hw * 0.45, cy + hh * 0.8, cx + hw * 0.45, cy + hh * 1.3], fill=255)  # neck
        dm.ellipse([cx - hw * 2.0, cy + hh * 1.15, cx + hw * 2.0, cy + hh * 3.6], fill=255)    # shoulders
        # cap texture
        dd.arc([cx - hw * 1.1, cy - hh * 1.15, cx + hw * 1.1, cy + hh * 0.1], 190, 350, fill=(70, 50, 120), width=3)
        dd.line([(cx - hw * 1.05, cy - hh * 0.45), (cx + hw * 1.05, cy - hh * 0.45)], fill=(80, 60, 140), width=4)
        # goggles = 'alien eyes'
        dd.rounded_rectangle([cx - hw * 0.92, cy - hh * 0.32, cx + hw * 0.92, cy + hh * 0.12], 14, fill=(30, 110, 110))
        for gx in (-0.45, 0.45):
            ex, ey = cx + gx * hw, cy - 0.1 * hh
            dd.ellipse([ex - 0.38 * hw, ey - 0.20 * hh, ex + 0.38 * hw, ey + 0.20 * hh], fill=(50, 190, 170))
            glint = 0.5 + 0.5 * math.sin(t * 1.3 + k)
            dd.ellipse([ex - 0.22 * hw, ey - 0.14 * hh, ex - 0.04 * hw, ey - 0.03 * hh], fill=(int(140 + 110 * glint), 255, 240))
        # surgical mask with pleats and ear loops
        dd.rounded_rectangle([cx - 0.8 * hw, cy + 0.2 * hh, cx + 0.8 * hw, cy + 0.88 * hh], 16, fill=(120, 110, 185))
        for p in range(3):
            yy = cy + (0.36 + p * 0.17) * hh
            dd.line([(cx - 0.68 * hw, yy), (cx + 0.68 * hw, yy)], fill=(80, 70, 140), width=3)
        dd.line([(cx - 0.8 * hw, cy + 0.3 * hh), (cx - 1.0 * hw, cy + 0.05 * hh)], fill=(120, 110, 185), width=3)
        dd.line([(cx + 0.8 * hw, cy + 0.3 * hh), (cx + 1.0 * hw, cy + 0.05 * hh)], fill=(120, 110, 185), width=3)
    sil = np.asarray(m.filter(ImageFilter.GaussianBlur(5)), np.float32)[:, :, None] / 255
    body = np.array([22, 14, 46], np.float32)
    arr = arr * (1 - sil) + body * sil
    detail = np.asarray(det.filter(ImageFilter.GaussianBlur(2)), np.float32)
    dm_ = np.asarray(det.convert('L'), np.float32)[:, :, None] > 0
    arr = np.where(np.asarray(det.filter(ImageFilter.GaussianBlur(2)).convert('L'))[:, :, None] > 8, detail, arr)
    # rim light (backlight) from silhouette edge
    edge = np.asarray(m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.GaussianBlur(4)), np.float32)[:, :, None] / 255
    arr = arr + edge * np.array([140, 90, 230], np.float32) * 3.0
    if warp > 0:  # glass distortion: row-wise shift
        rows = (np.sin(np.arange(H) / 23.0 + t * 1.5) * warp).astype(int)
        for y in range(H):
            arr[y] = np.roll(arr[y], rows[y], axis=0)
    return arr


def scene_giants(t):
    rise = ease_out(seg(t, 18.73, 21.8))
    arr = giant_layer(t, rise, warp=3.0)
    img = quantize(arr.clip(0, 255), PAL_B + [hx("#16102C")])
    draw_particles(img, t, 0, 0, vy=-3, cols=[hx("#573691"), hx("#7E47B8"), hx("#62F5DA")], layers=(P_MID,))
    # tube with hero in lower third
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(ov).rectangle([0, 330, W, 450], fill=(98, 245, 218, 40))
    rgba.alpha_composite(ov)
    img = rgba.convert("RGB")
    s = swimmer(44, t, "terror", mouth=0.2, look=(0.3, -1), tail_speed=0.6, sweat=True)
    place(img, s, 200 - 8 * rise, 395, angle=10)
    img = draw_glass_band(img, 318, 334, t)
    img = draw_glass_band(img, 450, 466, t)
    return img


def scene_resigned(t):
    arr = giant_layer(t, 1.0, warp=4.0)
    # darken & push the giant out of focus further
    arr = np.asarray(Image.fromarray(arr.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4)), np.float32) * 0.8
    img = quantize(arr, PAL_B + [hx("#16102C")])
    surprised = t >= 26.28
    m = mouth_at(t)
    L = 112 if not surprised else int(112 + 14 * ease_out(seg(t, 26.28, 26.45)))
    if surprised:
        s = swimmer(L, t, "surprise", look=(0.5, -0.4), tail_speed=1.5)
        ang, y = 8, 290
    else:
        slump = ease(seg(t, 22.62, 23.3))
        s = swimmer(L, t * 0.4, "resigned", mouth=m * 0.8, look=(0.25, 0.35), tail_amp=0.5, tail_speed=0.3,
                    blink=blinker(t, 2.2, 0.3))
        ang, y = -12 * slump, 290 + 14 * slump
    place(img, s, 185, y, angle=ang)
    img = draw_glass_band(img, 470, 484, t)
    d = ImageDraw.Draw(img)
    if 25.68 < t < 26.2:  # sigh puff
        q = seg(t, 25.68, 26.2)
        disc(d, 260 + 25 * q, 330 - 10 * q, 6 * (1 - q) + 1, hx("#C6FFF4"))
    if surprised:
        pixel_text(img, "!", (185, 150 - 8 * ease_out(seg(t, 26.28, 26.4))), 46, hx("#FFC875"))
    return img


# ------------------------------------------------------------------ LAB / ICSI drawings (reality B)
EGG = (175, 330)


def field_scene(t, inj=0.0, deliver=0.0, withdraw=0.0, warm=0.0, zygote=False, labels=False, hero_face=False):
    """Microscope field view: egg, holding pipette (left), injection pipette (right).
    inj: 0..1 pipette advance; deliver 0..1 sperm moves out; withdraw 0..1."""
    cx, cy = EGG
    base = mix(hx("#B6DFEB"), hx("#E9DDB0"), warm)
    arr = vgrad([(0, base), (1, mix(hx("#95C2D4"), hx("#CDB98A"), warm))])
    arr = add_glow(arr, cx, cy, 260, (40, 40, 30), 0.6)
    # circular field vignette
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((xx - 180) ** 2 + (yy - 330) ** 2)
    vig = np.clip((rr - 150) / 40, 0, 1)[:, :, None]
    dark = np.array(mix(hx("#16263A"), hx("#1E1330"), warm), np.float32)
    arr = arr * (1 - vig) + dark * vig
    pal = PAL_FIELD if warm < 0.5 else (PAL_E + [hx("#E9DDB0"), hx("#CDB98A"), hx("#F2F8FF")])
    img = quantize(arr.clip(0, 255), pal, spread=24)
    d = ImageDraw.Draw(img)
    zc_out, zc_in, ool = 88, 75, 66
    zona_col = mix(hx("#DCEFF6"), hx("#FFF2B8"), warm)
    zona_edge = mix(hx("#4A6E86"), hx("#9C8A62"), warm)
    cyto = mix(hx("#E9DDB0"), hx("#F3C65D"), warm * 0.6)
    cyto_dk = mix(hx("#CDB98A"), hx("#C89A4A"), warm * 0.6)
    pvs = mix(hx("#B6DFEB"), hx("#FFE08A"), warm)
    # zona pellucida
    d.ellipse([cx - zc_out, cy - zc_out, cx + zc_out, cy + zc_out], fill=zona_col, outline=zona_edge, width=2)
    for k in range(60):  # zona texture (dither speckle)
        a = k * 0.37
        r = zc_in + 3 + (k * 7) % 10
        d.point((cx + math.cos(a) * r, cy + math.sin(a) * r), fill=mix(zona_col, zona_edge, 0.4))
    d.ellipse([cx - zc_in, cy - zc_in, cx + zc_in, cy + zc_in], fill=pvs, outline=zona_edge, width=1)
    # polar bodies at 12 o'clock
    nb = 2 if zygote else 1
    for k in range(nb):
        disc(d, cx - 4 + k * 10, cy - ool - 5 + (k % 2), 5 if k == 0 else 4, cyto_dk)
        d.ellipse([cx - 9 + k * 10, cy - ool - 10 + (k % 2), cx + 1 + k * 10, cy - ool + (k % 2)], outline=zona_edge)
    # oolemma (with indentation by the injection pipette)
    tip_x = 300 - (300 - 197) * ease(inj) + (320 - 197) * ease(withdraw) * (1 if inj >= 1 else 0)
    breach = inj >= 0.82
    dent = 0.0
    if not breach and tip_x < cx + ool:
        dent = (cx + ool) - tip_x
    if withdraw > 0:
        dent = max(0.0, 18 * (1 - ease(withdraw * 2)))
    pts = []
    for k in range(120):
        a = k / 120 * 2 * math.pi
        r = ool
        if dent > 0:
            r -= dent * math.exp(-(math.atan2(math.sin(a), math.cos(a)) / 0.22) ** 2)
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    d.polygon(pts, fill=cyto, outline=zona_edge)
    rng = np.random.default_rng(5)
    for k in range(170):  # granular cytoplasm
        a, r = rng.uniform(0, 6.28), ool * math.sqrt(rng.uniform(0, 0.9))
        d.point((cx + math.cos(a) * r, cy + math.sin(a) * r), fill=cyto_dk)
    if zygote:  # two pronuclei
        pn_col = mix(hx("#F2F8FF"), hx("#FFF2B8"), warm)
        for k, (px, py) in enumerate([(cx - 17, cy + 2), (cx + 18, cy - 1)]):
            d.ellipse([px - 19, py - 19, px + 19, py + 19], fill=pn_col, outline=mix(hx("#9C8A62"), hx("#5A3D73"), warm), width=2)
            for n in range(4):
                disc(d, px - 7 + (n % 2) * 12, py - 6 + (n // 2) * 12, 2.5, mix(hx("#9C8A62"), hx("#9172B5"), warm))
    # holding pipette (left), egg held by gentle suction
    rgba = img.convert("RGBA")
    hold = tube_overlay((W, H), (-40, cy), (cx - zc_out - 1, cy), 24, 24, 1, glass=(220, 236, 242), a_fill=150, glow_rim=False)
    rgba.alpha_composite(hold)
    dh = ImageDraw.Draw(rgba)
    dh.rectangle([cx - zc_out - 6, cy - 9, cx - zc_out - 1, cy + 9], fill=mix(zona_col, pvs, 0.5) + (255,))
    if not zygote:
        # injection pipette (right) - thin, bevelled
        if inj < 1 or withdraw < 1:
            tx = tip_x if not (inj >= 1 and withdraw > 0) else 197 + (330 - 197) * ease(withdraw)
            rgba.alpha_composite(tube_overlay((W, H), (420, cy - 2), (tx, cy), 9, 3.5, 60, glass=(220, 236, 242),
                                              a_fill=120, bevel=True, glow_rim=False))
        img = rgba.convert("RGB")
        d = ImageDraw.Draw(img)
        # the selected sperm: inside pipette, head toward the tip; then delivered into cytoplasm
        if inj < 1 or deliver <= 0:
            sx_ = tip_x + 9
        else:
            sx_ = 197 + 9 - 22 * ease(deliver)
        if withdraw <= 0 or True:
            s = swimmer(9 if not hero_face else 10, t, "neutral", face=hero_face, tail_speed=0.0 if inj > 0 else 0.5,
                        tail_amp=0.4)
            place(img, s, sx_, cy, flip=True)
    else:
        img = rgba.convert("RGB")
    if labels:
        lab_col = hx("#F2F8FF")
        a1 = seg(t, 33.0, 33.3)
        if a1 > 0:
            d = ImageDraw.Draw(img)
            pixel_text(img, "HOLDING PIPETTE", (70, 262), 11, lab_col)
            d.line([(55, 270), (55, cy - 26)], fill=lab_col)
            pixel_text(img, "INJECTION", (300, 395), 11, lab_col)
            pixel_text(img, "PIPETTE", (300, 408), 11, lab_col)
            d.line([(300, 386), (300, cy + 8)], fill=lab_col)
            pixel_text(img, "EGG (OOCYTE)", (cx, cy + zc_out + 16), 11, lab_col)
            sxl = 285 if t < 34.7 else 186
            pixel_text(img, "SPERM", (sxl, 286), 11, hx("#FFE08A"))
            d.line([(sxl, 293), (sxl, cy - 6)], fill=hx("#FFE08A"))
    return img


def lab_scene(t, push=0.0):
    """Human reality: embryology lab with masked specialists at an inverted microscope."""
    arr = vgrad([(0, hx("#F2F8FF")), (0.15, hx("#DCEFF6")), (0.66, hx("#B6DFEB")), (1, hx("#95C2D4"))])
    arr = add_glow(arr, 180, -40, 300, (40, 40, 40), 0.5)
    img = quantize(arr.clip(0, 255), PAL_LAB, spread=20)
    d = ImageDraw.Draw(img)
    C = {k: hx(v) for k, v in dict(navy="#253B50", ink="#16263A", mid="#3E5A72", steel="#4A6E86", blue="#70A4BC",
                                    pale="#B6DFEB", ice="#DCEFF6", white="#F2F8FF", gown="#5E9DB5", gown2="#3C7690",
                                    glove="#7C8CD8", glove2="#525FA8", skin="#D9A988", skin2="#A8765E",
                                    dark="#2B3140", cap="#95C2D4", egg="#E9DDB0").items()}
    # ceiling light
    d.rectangle([0, 0, W, 10], fill=C["white"]); d.line([(0, 10), (W, 10)], fill=C["pale"])
    # shelves with bottles
    d.rectangle([12, 118, 160, 122], fill=C["steel"])
    for k in range(6):
        x = 20 + k * 23
        d.rectangle([x, 96, x + 12, 117], fill=C["ice"], outline=C["mid"])
        d.rectangle([x + 3, 91, x + 9, 96], fill=C["blue"])
    # wall monitor showing the egg
    d.rectangle([205, 92, 348, 196], fill=C["dark"], outline=C["ink"], width=2)
    d.rectangle([211, 98, 342, 190], fill=C["ice"])
    d.ellipse([248, 113, 306, 171], fill=C["pale"], outline=C["mid"])
    d.ellipse([255, 120, 299, 164], fill=C["egg"], outline=C["mid"])
    d.rectangle([211, 140, 244, 145], fill=C["pale"])
    d.rectangle([306, 141, 342, 143], fill=C["mid"])
    # incubator (right)
    d.rectangle([300, 230, 360, 430], fill=C["white"], outline=C["mid"], width=2)
    d.rectangle([306, 240, 354, 300], fill=C["ice"], outline=C["blue"])
    disc(d, 345, 320, 2, hx("#62F5DA"))
    # second specialist (standing, background)
    sx0 = 262
    d.rounded_rectangle([sx0 - 30, 268, sx0 + 30, 430], 14, fill=C["gown"], outline=C["gown2"], width=2)
    d.ellipse([sx0 - 20, 214, sx0 + 20, 262], fill=C["skin"], outline=C["skin2"])
    d.chord([sx0 - 22, 208, sx0 + 22, 252], 180, 360, fill=C["cap"])          # cap
    d.rounded_rectangle([sx0 - 19, 240, sx0 + 19, 262], 6, fill=C["white"], outline=C["pale"])  # mask
    d.line([(sx0 - 19, 246), (sx0 - 22, 238)], fill=C["white"])
    d.rounded_rectangle([sx0 - 17, 229, sx0 + 17, 240], 4, fill=C["pale"], outline=C["mid"])  # goggles
    disc(d, sx0 - 8, 234, 1.5, C["ink"]); disc(d, sx0 + 8, 234, 1.5, C["ink"])
    d.rectangle([sx0 - 36, 318, sx0 - 10, 352], fill=C["dark"], outline=C["ink"])   # tablet
    d.rectangle([sx0 - 33, 321, sx0 - 13, 349], fill=C["pale"])
    disc(d, sx0 - 22, 352, 5, C["glove"])
    # bench
    d.rectangle([0, 430, W, 446], fill=C["white"], outline=C["mid"])
    d.rectangle([0, 446, W, H], fill=C["blue"])
    for k in range(4):
        d.rectangle([10 + k * 90, 470, 90 + k * 90, 540], outline=C["steel"], width=2)
        d.rectangle([40 + k * 90, 500, 60 + k * 90, 504], fill=C["steel"])
    # inverted microscope
    d.rectangle([170, 398, 300, 430], fill=C["white"], outline=C["mid"], width=2)    # base
    d.rectangle([270, 250, 290, 400], fill=C["white"], outline=C["mid"], width=2)    # pillar
    d.rectangle([215, 244, 290, 260], fill=C["white"], outline=C["mid"], width=2)    # arm
    d.rectangle([222, 260, 240, 312], fill=C["ice"], outline=C["mid"], width=2)      # condenser
    disc(d, 231, 318, 4, hx("#FFF2B8"))
    d.rectangle([176, 352, 296, 362], fill=C["dark"], outline=C["ink"])             # stage
    d.ellipse([214, 344, 248, 356], fill=C["ice"], outline=C["steel"])              # culture dish
    d.ellipse([224, 347, 238, 353], fill=C["egg"])
    d.polygon([(198, 372), (176, 336), (168, 342), (190, 378)], fill=C["white"], outline=C["mid"])   # eyepiece tube
    d.rectangle([162, 328, 176, 344], fill=C["dark"])
    d.rectangle([200, 362, 270, 398], fill=C["ice"], outline=C["mid"])              # body
    disc(d, 285, 380, 6, C["steel"])                                                # focus knob
    # micromanipulators + pipette holders
    for sgn, bx in ((-1, 184), (1, 282)):
        d.rectangle([bx - 8, 318, bx + 8, 340], fill=C["steel"], outline=C["ink"])
        d.line([(bx, 340), (231 + sgn * 6, 349)], fill=C["mid"], width=2)
    # joysticks on bench
    for jx in (130, 330):
        d.rectangle([jx - 12, 416, jx + 12, 430], fill=C["mid"], outline=C["ink"])
        d.line([(jx, 416), (jx, 400)], fill=C["dark"], width=3)
        disc(d, jx, 398, 4, C["dark"])
    # main specialist (seated, leaning into eyepieces)
    d.polygon([(10, 640), (10, 380), (40, 320), (110, 300), (150, 330), (150, 430), (120, 640)], fill=C["gown"], outline=C["gown2"])
    d.line([(60, 330), (80, 640)], fill=C["gown2"], width=2)
    # arm to joystick
    d.line([(110, 330), (128, 398)], fill=C["gown"], width=16)
    disc(d, 130, 400, 8, C["glove"])
    d.line([(124, 396), (136, 404)], fill=C["glove2"], width=2)
    # head profile
    hxh, hyh = 140, 300
    d.ellipse([hxh - 34, hyh - 36, hxh + 22, hyh + 26], fill=C["skin"], outline=C["skin2"])
    d.chord([hxh - 38, hyh - 44, hxh + 24, hyh + 4], 160, 360, fill=C["cap"], outline=C["blue"])   # cap
    d.polygon([(hxh - 2, hyh + 2), (hxh + 26, hyh + 4), (hxh + 22, hyh + 24), (hxh - 6, hyh + 26)], fill=C["white"], outline=C["pale"])  # mask
    d.line([(hxh - 2, hyh + 6), (hxh - 26, hyh - 2)], fill=C["white"])
    d.line([(hxh + 2, hyh + 12), (hxh + 22, hyh + 13)], fill=C["pale"])
    d.rounded_rectangle([hxh + 2, hyh - 14, hxh + 24, hyh - 1], 3, fill=C["pale"], outline=C["mid"])  # goggles
    disc(d, hxh + 14, hyh - 8, 1.5, C["ink"])
    d.line([(hxh - 30, hyh - 10), (hxh + 2, hyh - 8)], fill=C["mid"])
    d.ellipse([hxh - 22, hyh - 8, hxh - 12, hyh + 6], fill=C["skin2"])   # ear
    return img


def stage_scene(t):
    """Close-up of microscope stage / culture dish."""
    arr = vgrad([(0, hx("#3E5A72")), (1, hx("#16263A"))])
    arr = add_glow(arr, 180, 330, 170, (230, 230, 200), 0.8)
    img = quantize(arr.clip(0, 255), PAL_FIELD, spread=24)
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.ellipse([20, 170, 340, 490], fill=(220, 236, 242, 70), outline=(242, 248, 255, 255), width=3)  # dish
    d.ellipse([30, 180, 330, 480], outline=(182, 223, 235, 200), width=1)
    d.ellipse([40, 190, 320, 470], fill=(233, 221, 176, 50))                                         # oil overlay
    for (x, y, r) in [(180, 330, 34), (95, 260, 22), (265, 260, 22), (95, 400, 22), (265, 400, 22), (180, 220, 18), (180, 440, 18)]:
        d.ellipse([x - r, y - r * 0.9, x + r, y + r * 0.9], fill=(182, 223, 235, 140), outline=(242, 248, 255, 200))
    disc(d, 180, 330, 4, (233, 221, 176, 255))
    rgba.alpha_composite(ov)
    rgba.alpha_composite(tube_overlay((W, H), (-40, 120), (168, 330), 7, 4, 40, glass=(242, 248, 255), a_fill=150, glow_rim=False))
    rgba.alpha_composite(tube_overlay((W, H), (400, 120), (192, 330), 6, 2, 60, glass=(242, 248, 255), a_fill=150, glow_rim=False))
    img = rgba.convert("RGB")
    d = ImageDraw.Draw(img)
    for (x0, y0, x1, y1) in [(0, 60, 70, 120), (290, 60, 360, 120)]:  # holders
        d.rectangle([x0, y0, x1, y1], fill=hx("#4A6E86"), outline=hx("#16263A"))
    return img


def hero_tube_close(t):
    """L0 of the reverse zoom: hero inside the injection pipette, clinical colours."""
    arr = vgrad([(0, hx("#DCEFF6")), (1, hx("#95C2D4"))])
    img = quantize(arr, PAL_FIELD, spread=24)
    s = swimmer(112, t, "surprise", look=(-0.5, -0.3), tail_speed=1.0)
    place(img, s, 150, 330, flip=True)
    img = draw_glass_band(img, 230, 246, t, alien=False)
    img = draw_glass_band(img, 414, 430, t, alien=False)
    return img


# reverse zoom: (renderer, rect of previous level inside this level: (cx, cy, w))
ZOOM = [(hero_tube_close, None), (lambda t: field_scene(t, hero_face=True), (300 + 9 + 1, 330, 26)),
        (stage_scene, (180, 330, 48)), (lambda t: lab_scene(t), (231, 350, 34))]
ZT = [26.69, 27.15, 27.65, 28.15, 28.75]   # level boundaries (zoom out of level k between ZT[k]..ZT[k+1])


def zoom_frame(t):
    if t < ZT[1]:
        return hero_tube_close(t) if t < ZT[0] + 0.12 else _zoom_between(t, 0, seg(t, ZT[0] + 0.12, ZT[1]))
    for k in range(1, 4):
        if t < ZT[k + 1]:
            return _zoom_between(t, k, seg(t, ZT[k], ZT[k + 1]))
    return ZOOM[3][0](t)


def _zoom_between(t, k, f):
    """Transition showing level k shrinking into level k+1 (camera pulls back)."""
    if k >= 3:
        return ZOOM[3][0](t)
    inner = ZOOM[k][0](t)
    outer = ZOOM[k + 1][0](t)
    cx, cy, rw = ZOOM[k + 1][1]
    rh = rw * H / W
    z0 = W / rw                    # zoom where inner fills screen
    z = math.exp(math.log(z0) * (1 - ease(f)))
    # visible window on outer
    vw, vh = W / z, H / z
    ox = cx + (180 - cx) * (1 - z / z0) * 0  # keep centred on rect, then drift to centre
    oc_x = cx + (W / 2 - cx) * ease(f) ** 2
    oc_y = cy + (H / 2 - cy) * ease(f) ** 2
    x0, y0 = oc_x - vw / 2, oc_y - vh / 2
    big = outer.resize((max(1, int(W * z)), max(1, int(H * z))), Image.NEAREST) if z < 6 else None
    if big is None:
        frame = Image.new("RGB", (W, H), outer.getpixel((int(cx), int(cy))))
    else:
        frame = Image.new("RGB", (W, H))
        frame.paste(big, (int(-x0 * z), int(-y0 * z)))
    # inner rect in output space
    ix0 = (cx - rw / 2 - x0) * z
    iy0 = (cy - rh / 2 - y0) * z
    iw, ih = rw * z, rh * z
    small = inner.resize((max(1, int(iw)), max(1, int(ih))), Image.BOX if iw < W else Image.NEAREST)
    if k == 1:
        mk = Image.new("L", small.size, 0)
        sw, sh_ = small.size
        rr_ = sw * 0.49
        ImageDraw.Draw(mk).ellipse([sw / 2 - rr_, sh_ * 330 / 640 - rr_, sw / 2 + rr_, sh_ * 330 / 640 + rr_], fill=255)
        frame.paste(small, (int(ix0), int(iy0)), mk)
    else:
        frame.paste(small, (int(ix0), int(iy0)))
    d = ImageDraw.Draw(frame)
    # crash-zoom streaks from the inner rect
    if f < 0.9:
        for kk in range(16):
            a = kk / 16 * 2 * math.pi + k
            r0 = 60 + (f * 500 + kk * 23) % 240
            d.line([(180 + math.cos(a) * r0, 320 + math.sin(a) * r0), (180 + math.cos(a) * (r0 + 16), 320 + math.sin(a) * (r0 + 16))],
                   fill=hx("#F2F8FF"), width=1)
    return frame


def scene_lab(t):
    img = lab_scene(t)
    # slow push-in toward the microscope (integer-crisp: crop then scale)
    p = ease(seg(t, 28.75, 32.9))
    z = 1.0 + 0.18 * p
    if z > 1.001:
        vw, vh = W / z, H / z
        cx, cy = 180 + 25 * p, 330 - 10 * p
        crop = img.crop((int(cx - vw / 2), int(cy - vh / 2), int(cx - vw / 2) + int(vw), int(cy - vh / 2) + int(vh)))
        img = crop.resize((W, H), Image.NEAREST)
    if t >= 31.2:
        q = ease_out(seg(t, 31.2, 31.45))
        dl = ImageDraw.Draw(img)
        dl.rounded_rectangle([60, 70, 300, 70 + 92 * q], 8, fill=hx("#16263A"), outline=hx("#70A4BC"), width=2)
        pixel_text(img, "ICSI", (180, 92 + 10 * (1 - q)), int(18 + 22 * q), hx("#F2F8FF"), shadow=hx("#16263A"))
        if t > 31.45:
            pixel_text(img, "INTRACYTOPLASMIC", (180, 128), 14, hx("#B6DFEB"), shadow=hx("#16263A"))
            pixel_text(img, "SPERM INJECTION", (180, 146), 14, hx("#B6DFEB"), shadow=hx("#16263A"))
    return img


def scene_injection(t):
    inj = seg(t, 33.35, 34.7)
    deliver = seg(t, 34.75, 35.45)
    withdraw = seg(t, 35.5, 36.6)
    img = field_scene(t, inj=inj, deliver=deliver, withdraw=withdraw, labels=True, warm=0.4 * seg(t, 36.6, 37.28))
    pixel_text(img, "ICSI", (180, 92), 26, hx("#F2F8FF"), shadow=hx("#16263A"))
    return img


# ------------------------------------------------------------------ SCENE 9 : golden cell (subjective callback)
GP = Particles(45, 9, 0.4, 1.0)


def scene_golden(t):
    push = ease(seg(t, 37.28, 41.4))
    deliver = ease(seg(t, 43.78, 44.35))
    arr = vgrad([(0, hx("#38264F")), (0.5, hx("#5A3D73")), (1, hx("#1E1330"))])
    ecx = -300 + 40 * push + 120 * deliver
    ecy, er = 330, 420
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((xx - ecx) ** 2 + (yy - ecy) ** 2)
    zona = np.clip(1 - np.abs(rr - (er - 22)) / 26, 0, 1)[:, :, None]
    inside = np.clip((er - 44 - rr) / 30 + 1, 0, 1)[:, :, None]
    gold = np.array(hx("#F3C65D"), np.float32); ivory = np.array(hx("#FFF2B8"), np.float32)
    core = np.clip(1 - rr / er, 0, 1)[:, :, None]
    arr = arr * (1 - inside) + (gold * (0.75 + 0.25 * core) + ivory * core * 0.2) * inside
    arr = arr * (1 - zona * 0.6) + ivory * zona * 0.6
    arr = add_glow(arr, 120, 330, 330, (220, 160, 60), 0.35 + 0.08 * math.sin(t * 2))
    img = quantize(arr.clip(0, 255), PAL_E)
    d = ImageDraw.Draw(img)
    xs, ys = GP.positions(t, 0, 0, -6, -5)
    for i in range(len(xs)):
        disc(d, xs[i], ys[i], 1 if GP.k[i] else 0, hx("#FFF2B8") if GP.k[i] == 2 else hx("#FFE08A"))
    # inside the pipette tip: converging glass walls
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    tipx = 118 + 60 * deliver
    od.polygon([(W, 170), (tipx, 286), (tipx, 374), (W, 490)], fill=(255, 242, 184, 26))
    od.line([(W, 170), (tipx, 286)], fill=(255, 242, 184, 230), width=3)
    od.line([(W, 490), (tipx, 374)], fill=(255, 242, 184, 200), width=3)
    od.line([(W, 182), (tipx + 6, 292)], fill=(255, 255, 255, 160), width=1)
    rgba.alpha_composite(ov)
    img = rgba.convert("RGB")
    # hero
    m = mouth_at(t)
    if t < 41.35:
        s = swimmer(76, t, "amazed", look=(-1, -0.1), sparkle=True, tail_speed=0.8, blink=blinker(t, 2.6, 0.5))
    elif t < 42.15:
        s = swimmer(76, t, "suspicious", mouth=m, look=(1, 0.2), tail_speed=0.3)   # looks to camera
    else:
        s = swimmer(76, t, "disbelief", mouth=max(0.25, m), look=(0.8, 0), tail_speed=1.2, asym_brow=True)
    x = 245 - 10 * push - 190 * deliver
    if deliver > 0:
        s = dissolve(s, deliver * 1.15)
    place(img, s, x, 330, flip=True, angle=0)
    d = ImageDraw.Draw(img)
    if deliver > 0.3:
        r = 6 + 22 * deliver
        disc(d, x, 330, r * (1 - deliver) + 2, hx("#FFF2B8"))
    # 'MOMENTS EARLIER' tag
    if 37.28 <= t < 39.1:
        pixel_text(img, "A MOMENT EARLIER...", (180, 96), 14, hx("#FFF2B8"), shadow=hx("#1E1330"))
    # thought bubble: callback to the long journey of earlier episodes
    if 42.2 <= t < 43.85:
        q = ease_out(seg(t, 42.2, 42.4))
        bx, by, bw, bh = 196, 96, 150 * q, 118 * q
        if q > 0.2:
            d.rounded_rectangle([bx, by, bx + bw, by + bh], 12, fill=hx("#FFF2B8"), outline=hx("#1E1330"), width=2)
            disc(d, 236, 236, 5, hx("#FFF2B8")); disc(d, 222, 252, 3, hx("#FFF2B8"))
            if q > 0.95:
                pts = []
                for k in range(60):
                    u = k / 59
                    pts.append((bx + 14 + u * (bw - 28), by + 70 + 28 * math.sin(u * 13) * (1 - 0.3 * u) - 16 * u))
                d.line(pts, fill=hx("#9172B5"), width=3)
                d.line(pts, fill=hx("#C89A4A"), width=1)
                ex, ey = pts[-1]
                disc(d, ex + 4, ey - 2, 7, hx("#F3C65D"))
                d.ellipse([ex - 3, ey - 9, ex + 11, ey + 5], outline=hx("#5A3D73"))
                pixel_text(img, "THE LONG WAY", (bx + bw / 2, by + 16), 11, hx("#38264F"), outline=False)
                hp = (t - 42.4) / 1.4
                k = int(clamp(hp) * 40)
                hs = swimmer(12, t * 3, "panic", tail_speed=3, sweat=False)
                place(img, hs, pts[k][0], pts[k][1] - 4)
                d.line([(bx + 10, by + bh - 12), (bx + bw - 10, by + 22)], fill=hx("#B33359"), width=3)
    return img


# ------------------------------------------------------------------ SCENE 10 : next day, comparison, ending
def scene_calendar(t):
    arr = vgrad([(0, hx("#5A3D73")), (1, hx("#1E1330"))])
    arr = add_glow(arr, 180, 300, 260, (243, 198, 93), 0.35)
    img = quantize(arr.clip(0, 255), PAL_E)
    d = ImageDraw.Draw(img)
    cx, cy = 180, 290
    d.rectangle([cx - 70, cy - 70, cx + 70, cy + 80], fill=hx("#FFF2B8"), outline=hx("#1E1330"), width=3)
    d.rectangle([cx - 70, cy - 70, cx + 70, cy - 40], fill=hx("#B33359"), outline=hx("#1E1330"), width=3)
    for k in (-40, 40):
        d.rectangle([cx + k - 4, cy - 80, cx + k + 4, cy - 58], fill=hx("#38264F"))
    flip = seg(t, 44.55, 45.0)
    pixel_text(img, "DAY 1" if flip > 0.5 else "DAY 0", (cx, cy + 22), 28, hx("#38264F"), outline=False)
    if 0 < flip < 1:  # torn page flying away
        q = ease_in(flip)
        d.polygon([(cx - 66 + 60 * q, cy - 38 - 200 * q), (cx + 66 + 90 * q, cy - 38 - 240 * q),
                   (cx + 66 + 70 * q, cy + 76 - 220 * q), (cx - 66 + 40 * q, cy + 76 - 180 * q)], fill=hx("#FFE08A"), outline=hx("#1E1330"))
    pixel_text(img, "THE NEXT DAY", (180, 430), 28, hx("#FFF2B8"), shadow=hx("#1E1330"))
    return img


def scene_zygote(t, banner=False, caption=False):
    img = field_scene(t, zygote=True, warm=1.0)
    d = ImageDraw.Draw(img)
    cx, cy = EGG
    if not banner:
        pixel_text(img, "FERTILIZATION CONFIRMED", (180, 104), 15, hx("#FFF2B8"), shadow=hx("#1E1330"))
        d.line([(cx + 80, cy - 112), (cx + 22, cy - 18)], fill=hx("#FFF2B8"), width=2)
        pixel_text(img, "2 PRONUCLEI", (cx + 100, cy - 124), 13, hx("#FFF2B8"), shadow=hx("#1E1330"))
    else:
        q = ease_out(seg(t, 49.3, 49.6))
        if q > 0:
            d.rectangle([60, 70, 300, 70 + 44 * q], fill=hx("#38264F"), outline=hx("#F3C65D"), width=2)
            if q > 0.9:
                pixel_text(img, "SHORTCUT UNLOCKED!", (180, 92), 16, hx("#FFE08A"), shadow=hx("#1E1330"))
        for k in range(10):  # sparkle
            a = k * 0.63 + t
            r = 100 + 8 * math.sin(t * 3 + k)
            if (int(t * 8) + k) % 3:
                x, y = cx + math.cos(a) * r, cy + math.sin(a) * r
                d.line([(x - 3, y), (x + 3, y)], fill=hx("#FFF2B8")); d.line([(x, y - 3), (x, y + 3)], fill=hx("#FFF2B8"))
    if caption:
        q = seg(t, 51.55, 51.8)
        if q > 0:
            d.rectangle([20, 452, 340, 512], fill=hx("#1E1330"), outline=hx("#9172B5"))
            pixel_text(img, "ICSI DOES NOT GUARANTEE", (180, 470), 15, hx("#FFF2B8"), shadow=hx("#1E1330"))
            pixel_text(img, "FERTILIZATION.", (180, 492), 15, hx("#FFF2B8"), shadow=hx("#1E1330"))
    return img


def scene_compare(t):
    top = ufo_view(t, 250, hero=False)
    lab = Image.new("RGB", (W, H))
    arr = vgrad([(0, hx("#F2F8FF")), (1, hx("#B6DFEB"))])
    lab = quantize(arr, PAL_D).convert("RGBA")
    lab.alpha_composite(tube_overlay((W, H), (180, 330), (180, 640 - 120), 30, 10, 110, glass=(112, 164, 188), a_fill=120, glow_rim=False))
    lab = lab.convert("RGB")
    wipe = ease_out(seg(t, 47.58, 47.9))
    img = Image.new("RGB", (W, H))
    img.paste(top.crop((0, 70, W, 70 + 320)), (0, 0))
    img.paste(lab.crop((0, 320, W, 640)), (0, 320))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 316, W, 323], fill=hx("#F2F8FF"))
    pixel_text(img, "WHAT HE SAW", (180, 286), 18, hx("#62F5DA"), shadow=hx("#0C0820"))
    pixel_text(img, "WHAT IT WAS", (180, 350), 18, hx("#253B50"), shadow=hx("#F2F8FF"))
    pixel_text(img, "A GLASS MICROPIPETTE", (180, 372), 12, hx("#253B50"), shadow=hx("#F2F8FF"))
    if wipe < 1:
        img2 = scene_zygote(t)
        img2.paste(img.crop((0, 0, W, int(H * wipe))), (0, 0))
        img = img2
    return img


# ------------------------------------------------------------------ master dispatcher
SHAKES = [(4.30, 9, 4), (7.58, 6, 3), (9.28, 4, 2), (11.03, 4, 2), (15.25, 6, 3), (15.80, 5, 3), (17.0, 3, 2),
          (20.6, 4, 1), (26.25, 4, 2)]


def frame_at(t):
    if t < 3.1:
        img = scene_peaceful(t)
    elif t < 5.29:
        img = scene_object(t)
    elif t < 7.54:
        img = scene_horror(t)
    elif t < 8.45:
        img = scene_aliens(t)
    elif t < 9.85:
        img = scene_run(t)
    elif t < 12.99:
        img = scene_chase(t)
    elif t < 15.25:
        img = scene_capture(t)
    elif t < 16.54:
        img = scene_inside(t)
    elif t < 18.73:
        img = scene_plead(t)
    elif t < 22.62:
        img = scene_giants(t)
    elif t < 26.69:
        img = scene_resigned(t)
    elif t < ZT[-1]:
        img = zoom_frame(t)
    elif t < 32.92:
        img = scene_lab(t)
    elif t < 37.28:
        img = scene_injection(t)
    elif t < 44.35:
        img = scene_golden(t)
    elif t < 45.55:
        img = scene_calendar(t)
    elif t < 47.58:
        img = scene_zygote(t)
    elif t < 49.23:
        img = scene_compare(t)
    else:
        img = scene_zygote(t, banner=True, caption=True)
    # controlled camera shake
    for (ts, nfr, amp) in SHAKES:
        fi = (t - ts) * 30
        if 0 <= fi < nfr:
            decay = 1 - fi / nfr
            rng = np.random.default_rng(int(t * 30))
            dx, dy = (rng.integers(-amp, amp + 1, 2) * decay).astype(int)
            img = Image.fromarray(np.roll(np.asarray(img), (int(dy), int(dx)), axis=(0, 1)))
    return img
