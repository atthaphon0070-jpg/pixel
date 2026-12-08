"""BioPixel 4.2 - EP.20 'The Forbidden Jungle' - shot list synced to the
original narration (word timings measured from EP20_Narration.mp3)."""
import math
import numpy as np
from PIL import Image, ImageDraw
from bp_gfx import *
from bp_env import *

FPS = 30
DURATION = 55.6

# narration envelope (filled by render.py): per-frame 0..1 loudness
ENV = None
# speaking intervals for lip-sync: (start, end, who)
SPEECH = [(6.27, 7.92, 'hero'), (11.37, 13.68, 'rod'), (14.19, 15.93, 'hero'),
          (30.27, 32.58, 'hero'), (39.18, 40.11, 'hero'), (51.12, 54.27, 'hero')]

# camera shakes: (time, frames, amplitude in working pixels)
SHAKES = [(1.25, 4, 2), (1.97, 3, 1), (16.42, 4, 1), (17.02, 4, 1), (17.70, 6, 2), (18.30, 4, 1),
          (23.22, 7, 4), (25.05, 5, 2), (30.30, 4, 1), (34.00, 5, 2), (34.82, 5, 2), (37.92, 7, 3),
          (41.50, 4, 1), (42.50, 5, 2), (43.70, 7, 3), (46.55, 8, 3), (50.00, 7, 3), (54.45, 4, 2)]


def mouth(T, who='hero'):
    for a, b, w in SPEECH:
        if a - 0.02 <= T <= b + 0.05 and w == who:
            if ENV is None:
                return 0.5 + 0.5 * math.sin(T * 25)
            f = int(T * FPS)
            v = float(ENV[min(max(f, 0), len(ENV) - 1)])
            return clamp((v - 0.12) / 0.6)
    return None


def blink(T, seed=0.0, period=3.1):
    ph = (T + seed * 0.77) % period
    if ph < 0.12:
        return 1.0 - abs(ph - 0.06) / 0.06 * 0.5
    return 0.0


def hero(img, T, x, y, s, expr='neutral', swim=0.4, blink_seed=0.0, who='hero', **kw):
    m = kw.pop('mouth', 'auto')
    if m == 'auto':
        m = mouth(T, who)
    kw.setdefault('tail_phase', T * (4 + 10 * swim))
    kw.setdefault('tail_amp', 0.55 + 0.6 * swim)
    b = kw.pop('blink', None)
    if b is None:
        b = blink(T, blink_seed)
    draw_hero(img, x, y, s, expr=expr, mouth=m, blink=b, **kw)


def stage(cam_x, which='B', seed=7, width=1400, par=(0.35, 0.7, 0.85), mid=True):
    L = jungle(width, which, seed)
    img = L['sky'].copy()
    paste(img, L['far'], -cam_x * par[0], 0)
    if mid:
        paste(img, L['mid'], -cam_x * par[1], 0)
    paste(img, L['ground'], -cam_x * par[2], 0)
    return img


def fg(img, cam_x, which='B', seed=7, width=1400, par=1.35):
    L = jungle(width, which, seed)
    paste(img, L['fg'], -cam_x * par, 0)


def stars(d, T, x, y, r, n=4):
    for k in range(n):
        a = T * 5 + k * 2 * math.pi / n
        px, py = x + math.cos(a) * r, y + math.sin(a) * r * 0.35
        c = C('#FFE07A')
        d.point((round(px), round(py)), fill=c)
        d.point((round(px) - 1, round(py)), fill=c)
        d.point((round(px) + 1, round(py)), fill=c)
        d.point((round(px), round(py) - 1), fill=c)
        d.point((round(px), round(py) + 1), fill=c)


def sparkles(d, T, t0, x, y, n=10, spread=40, col=C('#FFE07A'), seed=1):
    lt = T - t0
    if lt < 0 or lt > 0.9:
        return
    r = rng(seed)
    for k in range(n):
        a = r.uniform(0, 6.28)
        dist = spread * ease_out(lt / 0.6) * r.uniform(0.5, 1)
        px, py = x + math.cos(a) * dist, y + math.sin(a) * dist
        sz = 2 if lt < 0.5 else 1
        if (k + int(lt * 20)) % 3 == 0:
            continue
        d.line([(round(px - sz), round(py)), (round(px + sz), round(py))], fill=col)
        d.line([(round(px), round(py - sz)), (round(px), round(py + sz))], fill=col)


def mark(img, x, y, ch, T, t0, col=C('#FFFFFF'), size=16):
    lt = T - t0
    if lt < 0:
        return
    sc = 1.0 + 0.4 * max(0, 1 - lt / 0.15)
    pixel_text(img, x, y - 3 * math.sin(min(lt, 0.3) * 10), ch, int(size * sc), col, outline=C('#151924'))


def vignette(img, amount=0.5, color=(0, 0, 0)):
    yy, xx = np.mgrid[0:H, 0:W]
    v = (((xx - 180) / 200.0) ** 2 + ((yy - 320) / 360.0) ** 2)
    a = np.clip((v - 0.55) * amount * 1.6, 0, 0.85)
    img.alpha_composite(dither_alpha_layer(a, color + (255,)))


_VIG = {}


def vig(img, amount=0.5, color=(10, 6, 8)):
    key = (amount, color)
    if key not in _VIG:
        yy, xx = np.mgrid[0:H, 0:W]
        v = (((xx - 180) / 200.0) ** 2 + ((yy - 320) / 360.0) ** 2)
        a = np.clip((v - 0.55) * amount * 1.6, 0, 0.85)
        _VIG[key] = dither_alpha_layer(a, color + (255,))
    img.alpha_composite(_VIG[key])


def shade_overlay(img, amount, color=(8, 6, 10), top=None):
    """Ordered-dither darkening overlay; optional vertical falloff from the top."""
    if amount <= 0:
        return
    if top is None:
        a = np.full((H, W), amount)
    else:
        yy = np.arange(H)[:, None] * np.ones((1, W))
        a = np.clip(amount * (1 - (yy - top) / 260.0), 0, amount)
        a[yy < top] = amount
    img.alpha_composite(dither_alpha_layer(a, color + (255,)))


# =========================================================== SHOTS
def droplet(d, x, y, r, vx=0.0, vy=1.0):
    ang = math.atan2(vy, vx)
    tx, ty = x - math.cos(ang) * r * 1.9, y - math.sin(ang) * r * 1.9
    nx, ny = -math.sin(ang), math.cos(ang)
    d.polygon([(round(x + nx * r * 0.95), round(y + ny * r * 0.95)), (round(tx), round(ty)), (round(x - nx * r * 0.95), round(y - ny * r * 0.95))], fill=C('#8FB3C8'))
    ell(d, x, y, r + 1, r + 1, C('#8FB3C8'))
    ell(d, x, y, r, r, C('#DDEEF5'))
    d.polygon([(round(x + nx * r * 0.8), round(y + ny * r * 0.8)), (round(tx + math.cos(ang) * 2), round(ty + math.sin(ang) * 2)), (round(x - nx * r * 0.8), round(y - ny * r * 0.8))], fill=C('#DDEEF5'))
    ell(d, x - r * 0.4, y - r * 0.45, r * 0.25, r * 0.18, C('#FFFFFF'))


def s01_landing(T):
    img = skin_closeup().copy()
    d = ImageDraw.Draw(img)
    ix, iy = IMPACT
    TI = 1.25
    if T < TI:
        def pos(tt):
            u = clamp(tt / TI)
            return lerp(312, ix, u), lerp(40, iy, u ** 1.7)
        for k in range(1, 10):
            px, py = pos(T - k * 0.025)
            if T - k * 0.025 >= -0.2:
                c = mix(C('#FFFFFF'), C('#D7A085'), k / 10)
                sz = max(1, 4 - k // 3)
                d.rectangle([round(px) - sz // 2, round(py) - sz // 2, round(px) + sz // 2, round(py) + sz // 2], fill=c)
        x, y = pos(T)
        x2, y2 = pos(T + 0.02)
        droplet(d, x, y, 10, x2 - x, y2 - y)
        draw_hero(img, x + 1, y + 1, 0.55, facing=-1, expr='curious', tail_len=0.35, tail_phase=T * 12)
    else:
        lt = T - TI
        # flattened droplet on the skin + ripple + soft burst
        rr = 10 + 18 * ease_out(lt / 0.35)
        ell(d, ix, iy + 2, rr, rr * 0.3, C('#B9D2DE'))
        ell(d, ix, iy + 1, rr - 2, rr * 0.3 - 1, C('#E6F2F6'))
        if lt < 0.4:
            d.ellipse([ix - rr - 8, iy - (rr * 0.3) - 4, ix + rr + 8, iy + rr * 0.3 + 6], outline=C('#F3F0E8'))
        particles(d, lt, 3, 16, (ix, iy - 2), 70, 0.45, C('#E6F2F6'), grav=260, spread=(math.pi * 1.05, math.pi * 1.95), size=(1, 2))
        draw_hero(img, ix + 2, iy - 1, 0.55, facing=1, expr='dizzy', tail_len=0.35, tail_phase=T * 6, dizzy_t=T)
    if T > 1.32:
        u = (T - 1.32) / 0.5
        z = 1 + 11 * ease_in(u)
        img = zoom_nearest(img, z, ix, iy)
        dd = ImageDraw.Draw(img)
        r = rng(int(T * 30))
        for k in range(26):
            a = r.uniform(0, 6.28)
            r0 = r.uniform(60, 200)
            L = 30 + 120 * u
            dd.line([(round(180 + math.cos(a) * r0), round(320 + math.sin(a) * r0)), (round(180 + math.cos(a) * (r0 + L)), round(320 + math.sin(a) * (r0 + L)))], fill=C('#F3F0E8'))
    return img


def s02_jungle_reveal(T):
    lt = T - 1.82
    cam = 360
    img = stage(cam)
    d = ImageDraw.Draw(img)
    hx, hy = 176, 418
    # giant droplet arrives and bursts
    if lt < 0.14:
        y = lerp(-30, hy - 8, ease_in(lt / 0.14))
        droplet(d, hx, y, 26, 0, 1)
        draw_hero(img, hx, y, 1.4, expr='shock', tail_len=0.45, tail_phase=T * 12, facing=-1)
    else:
        b = lt - 0.14
        particles(d, b, 21, 26, (hx, hy), 150, 0.6, C('#DDEEF5'), grav=500, spread=(math.pi * 1.0, math.pi * 2.0), size=(1, 3), colors=[C('#DDEEF5'), C('#9FD0D6'), C('#FFFFFF')])
        ell(d, hx, hy + 12, 30 * ease_out(b / 0.3), 5, C('#9FD0D6'))
        # bounce out
        bx = hx + 20 * ease_out(b / 0.6)
        by = hy - 2 - 50 * math.sin(clamp(b / 0.45) * math.pi) - 12 * math.sin(clamp((b - 0.45) / 0.25) * math.pi)
        ang = 360 * clamp(b / 0.55) if b < 0.55 else 0
        dz = T if T < 3.05 else None
        ex = 'dizzy' if T < 3.05 else 'confused'
        hero(img, T, bx, by, 2.3, expr=ex, angle=-ang, dizzy_t=dz, swim=0.1)
        if 0.7 < b < 1.25:
            stars(d, T, bx, by - 16, 16)
        if 0.55 < b < 0.75:
            particles(d, b - 0.55, 22, 10, (bx, hy + 14), 40, 0.4, C('#C9A15D'), grav=80, spread=(math.pi, 2 * math.pi))
    dust_motes(d, T, 5, 40, (0, 0, W, 430), C('#C9A15D'))
    fg(img, cam)
    z = 1 + 1.1 * (1 - ease_out(lt / 0.55))
    if z > 1.001:
        img = zoom_nearest(img, z, hx, hy)
    return img


def s03_lowangle(T):
    lt = T - 3.45
    img = lowangle().copy()
    d = ImageDraw.Draw(img)
    dust_motes(d, T, 8, 55, (0, 0, W, 560), C('#E6C98A'), drift=(2, 6))
    dust_motes(d, T, 9, 25, (0, 0, W, 560), C('#C9A15D'), drift=(-2, 9), size=2)
    f = 1 if lt < 1.1 else -1
    look = (0.2 * f, -1.0)
    hero(img, T, 180 + 6 * math.sin(lt * 1.3), 596, 1.9, expr='curious' if lt < 1.4 else 'worried', look=look, facing=f, swim=0.2, mouth=None)
    return img


def closeup_bg(T, cam, which='B', dark=0.25):
    img = stage(cam, which)
    paste(img, jungle(1400, which, 7)['mid'], -cam * 0.7 - 40, 0)
    if dark:
        shade_overlay(img, dark, (6, 10, 8))
    return img


def s04_wait(T):
    lt = T - 5.95
    img = closeup_bg(T, 520 + lt * 6)
    d = ImageDraw.Draw(img)
    dust_motes(d, T, 10, 30, (0, 0, W, 640), C('#C9A15D'))
    if T < 6.27:
        look = (0.0, -0.4)
    elif T < 6.9:
        look = (-1.0, 0.0)
    elif T < 7.45:
        look = (1.0, 0.0)
    else:
        look = (0.1, -0.8)
    ex = 'confused' if T > 6.2 else 'curious'
    bob = 3 * math.sin(lt * 2.2)
    hero(img, T, 200, 300 + bob, 5.0, expr=ex, look=look, swim=0.15, blink_seed=0.4)
    if T > 7.55:
        mark(img, 290, 212, '?', T, 7.55, size=26)
    vig(img, 0.5)
    return img


def rod_hop(lt, x0, x1, t0, t1, hops=3, h=10):
    if lt <= t0:
        return x0, 0, 1.0
    if lt >= t1:
        return x1, 0, 1.0
    u = (lt - t0) / (t1 - t0)
    ph = (u * hops) % 1.0
    y = -h * math.sin(ph * math.pi)
    sq = 1.0 - 0.25 * max(0, 1 - ph * 6) if ph < 0.18 else 1.0
    return lerp(x0, x1, u), y, sq


def s05_bacterium(T):
    lt = T - 8.40
    cam = 760
    img = stage(cam)
    d = ImageDraw.Draw(img)
    dust_motes(d, T, 11, 30, (0, 0, W, 430), C('#C9A15D'))
    # rod peeks from behind a hair shaft then hops over
    rx, ry_off, sq = rod_hop(lt, 268, 214, 0.95, 2.3, hops=3, h=9)
    lean = -0.5 if lt < 0.95 else 0.0
    if lt < 0.25:
        rx = 280
    elif lt < 0.95:
        rx = lerp(280, 268, ease_out((lt - 0.25) / 0.4))
    hl = (-1, 0) if lt > 0.3 else (0, 0)
    draw_rod(img, rx, 438 + ry_off, 2.5, t=T, look=hl, expr='happy', lean=lean, squash=sq)
    live_hairs(img, [(262, 620, 26, -0.08, 10, 1.3)], t=T)
    # hero reacts
    look = (1.0, 0.1) if lt > 0.25 else (0.3, -0.5)
    ex = 'curious' if lt < 1.6 else 'neutral'
    hero(img, T, 112, 412 + 2 * math.sin(lt * 2), 2.5, expr=ex, look=look, swim=0.2)
    if 0.25 < lt < 1.1:
        mark(img, 112, 380, '!', T, 8.65, col=C('#FFE07A'), size=14)
    fg(img, cam)
    return img


def s06_welcome(T):
    lt = T - 11.25
    img = closeup_bg(T, 980 + lt * 4, dark=0.15)
    d = ImageDraw.Draw(img)
    # background residents waving
    for k, (x, s, kind) in enumerate(((60, 1.6, 'c'), (300, 1.7, 'v'), (250, 1.3, 'c'))):
        bounce = -abs(math.sin(T * 5 + k)) * 4
        if kind == 'c':
            draw_coccus(img, x, 470 + bounce, s, look=(0.3, 0), n=4)
        else:
            draw_coccus(img, x, 470 + bounce, s, pal=VIO, n=3, look=(-0.3, 0))
    m = mouth(T, 'rod')
    big = 1.0 + (0.1 if 12.95 < T < 13.5 else 0.0)
    hop = -abs(math.sin(lt * 7)) * 6 if T < 12.95 else -10 * math.sin(clamp((T - 12.95) / 0.35) * math.pi)
    lean = 0.25 * math.sin(lt * 3.5) if T < 12.95 else -0.35
    draw_rod(img, 180, 460 + hop, 6.0 * big, t=T, look=(0, 0.1), expr='happy', mouth=m, lean=lean)
    sparkles(d, T, 12.98, 180, 330, n=14, spread=110, seed=4)
    sparkles(d, T, 13.15, 180, 330, n=10, spread=70, col=C('#BDEB8E'), seed=5)
    vig(img, 0.45)
    return img


def s07_unfortunate(T):
    lt = T - 14.0
    img = closeup_bg(T, 300 - lt * 5)
    d = ImageDraw.Draw(img)
    draw_rod(img, 312, 470, 1.6, look=(-1, 0), expr='happy')
    hero(img, T, 175, 300 + 1.5 * math.sin(lt * 1.5), 5.0, expr='awkward', look=(0.0, 0.05), swim=0.05,
         sweat=T > 15.1, blink_seed=1.3)
    vig(img, 0.55)
    return img


BACTS = [  # kind, x, s, run direction, start delay
    ('rod', 222, 2.3, 1, 0.05), ('coc', 278, 1.8, 1, 0.25), ('vio', 58, 1.4, -1, 0.15),
    ('rod', 326, 1.5, 1, 0.4), ('coc', 22, 1.3, -1, 0.35), ('vio', 176, 1.2, -1, 0.55)]


def bacteria_stage(img, T, scatter_t0=None, freeze_t=16.62):
    d = ImageDraw.Draw(img)
    for i, (kind, x, s, dirn, dly) in enumerate(BACTS):
        y = 440 if s > 1.6 else 434
        x0 = x
        expr = 'happy'
        look = (-0.4, 0) if x > 140 else (0.4, 0)
        if T > freeze_t + i * 0.05:
            expr = 'shock'
            look = (0, -0.6)
        if scatter_t0 is not None and T > scatter_t0 + dly:
            b = T - scatter_t0 - dly
            x = x0 + dirn * (230 * b + 80 * b * b)
            y -= abs(math.sin(b * 18)) * 6
            expr = 'scared'
            look = (dirn, 0)
            if b < 1.2:
                particles(d, (b * 5) % 0.3, 50 + i * 7 + int(b * 5), 4, (x - dirn * 6 * s, 440), 30, 0.3, C('#8C6C53'), grav=60, spread=(math.pi, 2 * math.pi))
        else:
            y -= abs(math.sin(T * 4 + i)) * 2 if T < freeze_t else 0
        if -40 < x < W + 40:
            if kind == 'rod':
                draw_rod(img, x, y, s, t=T, look=look, expr=expr)
            elif kind == 'coc':
                draw_coccus(img, x, y, s, look=look, expr=expr, n=4)
            else:
                draw_coccus(img, x, y, s, pal=VIO, n=3, look=look, expr=expr)
        if freeze_t + 0.08 < T < (scatter_t0 or 99) + dly and i < 3:
            mark(img, x, y - 16 * s - 10, '!', T, freeze_t + 0.08 + i * 0.05, col=C('#FFE07A'), size=12)


def s08_shakes(T):
    lt = T - 16.35
    cam = 1010
    img = stage(cam)
    d = ImageDraw.Draw(img)
    # falling dust from the canopy after each tremor
    for k, tt in enumerate((16.42, 17.02, 17.70, 18.30)):
        if T > tt:
            particles(d, T - tt, 100 + k, 24, (180, -10), 40, 1.6, C('#C9A15D'), grav=120, spread=(0.2, math.pi - 0.2), size=(1, 2))
    bacteria_stage(img, T)
    look = (-1, -0.2) if (lt % 1.4) < 0.7 else (1, -0.2)
    hero(img, T, 118, 414, 2.4, expr='confused' if T < 16.9 else 'worried', look=look, swim=0.1)
    # big passing shadow
    if 17.5 < T < 18.6:
        u = (T - 17.5) / 1.1
        a = np.zeros((H, W))
        xs = np.arange(W)[None, :]
        cx = lerp(-200, 560, u)
        a[:, :] = np.clip(0.55 - np.abs(xs - cx) / 260.0, 0, 0.55)
        img.alpha_composite(dither_alpha_layer(a, (10, 6, 8, 255)))
    fg(img, cam)
    return img


def s09_scatter(T):
    lt = T - 18.58
    cam = 1010
    img = stage(cam)
    d = ImageDraw.Draw(img)
    for k, tt in enumerate((18.6, 19.4, 20.1)):
        if T > tt:
            particles(d, T - tt, 120 + k, 18, (180, -10), 40, 1.6, C('#C9A15D'), grav=120, spread=(0.2, math.pi - 0.2), size=(1, 2))
    bacteria_stage(img, T, scatter_t0=18.62)
    hx = 118 - 22 * ease_io(lt / 2.0)
    look = (math.sin(lt * 4.5), -0.3)
    hero(img, T, hx, 414, 2.4, expr='worried', look=look, swim=0.1, sweat=lt > 1.0, facing=1)
    shade_overlay(img, 0.32 * ease_io(lt / 2.2), (20, 8, 12))
    fg(img, cam)
    return img


def glow_eyes(d, hx, hy, s, op=1.0, look=(0, 0)):
    for side in (-1, 1):
        ex, ey = hx + side * 5 * s, hy - 0.5 * s
        er = 3.8 * s
        ell(d, ex, ey, er + 2, er * 0.9 * op + 2, mix(L_SHADE, L_EYE, 0.35))
        ell(d, ex, ey, er, er * 0.9 * op, L_EYE)
        ell(d, ex - er * 0.25, ey - er * 0.25, er * 0.45, er * 0.35 * op, L_EYE2)
        px = ex + look[0] * er * 0.35
        if op > 0.25:
            d.rectangle([round(px - max(0.5, 0.45 * s)), round(ey - er * 0.75 * op), round(px + max(0.5, 0.45 * s)), round(ey + er * 0.75 * op)], fill=L_OUT)
        b_in = (ex - side * er * 1.0, ey - er * 0.55)
        b_out = (ex + side * er * 1.3, ey - er * 1.45)
        seg(d, b_in, b_out, 2.4 * s, 1.6 * s, L_OUT)


def s10_emerge(T):
    lt = T - 20.80
    img = stage(420, 'K')
    d = ImageDraw.Draw(img)
    vig(img, 0.9)
    shaft_x = 206
    bend = 0.0 + 0.05 * ease_io(lt / 2.0) + 0.01 * math.sin(T * 6)
    live_hairs(img, [(shaft_x, 640, 30, bend, 6, 0.4)], t=T, pal=PAL_DARK)
    # louse creeping down the shaft: claws first, then body, then glowing eyes
    s = 4.0
    by = lerp(-150, 135, ease_io(clamp((lt - 0.2) / 2.1)))
    feet = []
    sx = shaft_x - 14 + bend * 300 * 0.0
    for side in (-1, 1):
        for i, oy in enumerate((-14, 6, 26)):
            k = side * 3 + i
            reach = clamp((lt - 0.15 - i * 0.12 - (0.3 if side > 0 else 0)) / 0.25)
            fy = by + (oy + 12) * s * lerp(0.4, 1.0, reach) + 6 * math.sin(T * 3 + k)
            fx = shaft_x + side * (16 + 4 * i) + math.sin(fy * 0.02) * 4
            feet.append((fx, fy))
    lay = new()
    draw_louse(lay, shaft_x, by, s, t=T, feet=feet, claw_open=0.05, eyes_open=0.0, eye_glow=0.0)
    lay = darken(lay, 0.62, (10, 4, 8))
    img.alpha_composite(lay)
    if T > 22.25:
        op = clamp((T - 22.25) / 0.2)
        glow_eyes(d, shaft_x, by - 15 * s, s, op)
    hero(img, T, 92 - 10 * ease_io(lt / 2.3), 566, 1.7, expr='scared', look=(0.8, -1), swim=0.1, sweat=True)
    return img


def louse_ground_feet(cx, s, T, walk=0.0):
    pts = [(-0.72, 300), (-0.95, 380), (-0.82, 436), (0.72, 300), (0.95, 380), (0.82, 436)]
    out = []
    for i, (fx, fy) in enumerate(pts):
        out.append((cx + fx * 32 * s + walk * math.sin(T * 8 + i) * 3, fy + walk * min(0, math.sin(T * 8 + i)) * 5))
    return out


def boss_bg(T):
    img = lowangle('K').copy()
    img = grade(img, (0.55, 0.42, 0.45), (14, 2, 6))
    return img


def s11_reveal(T):
    lt = T - 23.10
    img = boss_bg(T)
    d = ImageDraw.Draw(img)
    s = 5.0
    cx = 180
    land = 23.22
    if T < land:
        by = lerp(-60, 250, ease_in((T - 23.10) / 0.12))
        feet = None
    else:
        b = T - land
        by = 250 + 10 * math.exp(-b * 8) * math.cos(b * 30)
        feet = louse_ground_feet(cx, s, T)
    breath = math.sin(T * 2.4) * 2
    draw_louse(img, cx, by + breath, s, t=T, feet=feet, claw_open=0.35 + 0.25 * math.sin(T * 2.5), rim=(0, -1, C('#A8594A')),
               roar=clamp(1 - abs(lt - 0.45) / 0.35) * 0.8, look=(0, 0.6))
    if T > land:
        particles(d, T - land, 140, 40, (cx - 140, 436), 120, 0.9, C('#8C6C53'), grav=200, spread=(math.pi * 1.05, math.pi * 1.6), size=(1, 3))
        particles(d, T - land, 141, 40, (cx + 140, 436), 120, 0.9, C('#8C6C53'), grav=200, spread=(math.pi * 1.4, math.pi * 1.95), size=(1, 3))
    hero(img, T, 180, 596, 1.5, expr='panic', look=(0, -1), swim=0.4, sweat=True)
    vig(img, 0.7)
    return img


def s12_name(T):
    lt = T - 24.88
    img = boss_bg(T)
    d = ImageDraw.Draw(img)
    s = 5.0
    cx = 180
    by = 250 + math.sin(T * 2.4) * 2
    roar = clamp(1 - abs(T - 25.3) / 0.45)
    draw_louse(img, cx, by, s, t=T, feet=louse_ground_feet(cx, s, T), claw_open=0.3 + 0.5 * roar, rim=(0, -1, C('#A8594A')), roar=roar, look=(0, 0.6))
    if 25.05 < T < 25.9:
        r = rng(int(T * 30))
        for k in range(18):
            a = r.uniform(0, 6.28)
            r0 = r.uniform(110, 170)
            d.line([(round(180 + math.cos(a) * r0), round(180 + math.sin(a) * r0)), (round(180 + math.cos(a) * (r0 + 40)), round(180 + math.sin(a) * (r0 + 40)))], fill=C('#E9A34C'))
    # boss name card (small, quick)
    if 24.98 < T < 26.42:
        u = ease_out((T - 24.98) / 0.2)
        x = lerp(-120, 180, u) if T < 26.2 else lerp(180, 480, ease_in((T - 26.2) / 0.2))
        d.rectangle([round(x - 66), 88, round(x + 66), 110], fill=C('#1E1015'))
        d.rectangle([round(x - 66), 88, round(x + 66), 89], fill=C('#E9A34C'))
        d.rectangle([round(x - 66), 109, round(x + 66), 110], fill=C('#E9A34C'))
        pixel_text(img, x, 99, 'PUBIC LOUSE', 13, C('#F3F0E8'))
        pixel_text(img, x, 120, 'Pthirus pubis', 9, C('#E9A34C'))
    hero(img, T, 180, 596, 1.5, expr='panic', look=(0, -1), swim=0.4, sweat=True)
    vig(img, 0.7)
    return img


def s13_cling(T):
    lt = T - 26.45
    if T < 28.3:
        img = stage(900, 'K')
        img = grade(img, (0.85, 0.7, 0.75), (8, 0, 2))
        d = ImageDraw.Draw(img)
        xl, xr = 96, 266
        live_hairs(img, [(xl, 700, 28, 0.0, 5, 0.7), (xr, 700, 28, 0.0, 5, 2.1)], t=T, pal=PAL_DARK)
        s = 3.6
        by = 300 - 50 * ease_io(clamp(lt / 1.8)) + 4 * math.sin(T * 5)
        feet = []
        for side, sx in ((-1, xl + 15), (1, xr - 15)):
            for i, oy in enumerate((-30, 0, 32)):
                step = math.sin(T * 7 + i * 2 + side)
                fy = by + oy - (5 if step > 0.6 else 0)
                feet.append((sx + side * 6, fy))
        draw_louse(img, 180, by, s, t=T, feet=feet, claw_open=[0.0] * 6, look=(0, 0.5))
        for side, sx in ((-1, xl), (1, xr)):
            for i in range(3):
                if math.sin(T * 7 + i * 2 + side) > 0.97:
                    particles(d, 0.05, int(T * 30) + i, 5, (sx, by - 30 + i * 32), 30, 0.2, C('#E9A34C'))
        vig(img, 0.6)
        return img
    # close: head peeking around a hair shaft, claw wrapped round it
    img = stage(1150, 'K')
    img = grade(img, (0.8, 0.65, 0.7), (6, 0, 2))
    d = ImageDraw.Draw(img)
    s = 7.0
    cx, cy = 250, 330
    feet = [(cx - 120, cy - 120), (cx - 118, cy + 10), (cx - 115, cy + 140), (cx + 200, cy - 80), (cx + 210, cy + 40), (cx + 200, cy + 200)]
    draw_louse(img, cx, cy, s, t=T, feet=feet, claw_open=[0.0, 0.05, 0.0, 0.3, 0.3, 0.3], look=(-1, 0.3))
    live_hairs(img, [(118, 760, 40, 0.0, 6, 3.3)], t=T, pal=PAL_DARK)
    # front claws gripping over the shaft (drawn in front)
    for k, (yy) in enumerate((cy - 90, cy + 40)):
        _ = d
        from bp_gfx import _claw
        _claw(d, (118 + 22, yy + 3 * math.sin(T * 3 + k)), math.pi * 0.95, 4.5 * 4, 0.0, L_OUT, L_BASE, L_HI2, 3)
    vig(img, 0.7)
    return img


def s14_scream(T):
    lt = T - 30.15
    img = stage(700, 'K')
    img = grade(img, (0.75, 0.6, 0.65), (10, 0, 4))
    lay = new()
    draw_louse(lay, 180, 150, 8.0, t=T, look=(0, 1), claw_open=0.4 + 0.3 * math.sin(T * 3))
    lay = darken(lay, 0.55, (14, 4, 8))
    img.alpha_composite(lay)
    d = ImageDraw.Draw(img)
    glow_eyes(d, 180, 150 - 15 * 8, 8.0, 1.0, look=(0, 1))
    r = rng(int(T * 15))
    for k in range(22):
        a = r.uniform(0, 6.28)
        r0 = r.uniform(95, 150)
        d.line([(round(180 + math.cos(a) * r0), round(340 + math.sin(a) * r0)), (round(180 + math.cos(a) * (r0 + 35)), round(340 + math.sin(a) * (r0 + 35)))], fill=C('#A8594A'))
    jit = (math.sin(T * 90) * 1.2, math.cos(T * 77) * 1.0)
    m = mouth(T)
    hero(img, T, 180 + jit[0], 380 + jit[1], 5.2, expr='panic', look=(0, 0.2), mouth=max(0.45, m or 0), swim=1.0, sweat=True, blink=0)
    vig(img, 0.6)
    return img


# ------------------------------------------------------------ chase (side-scroller)
CH_W = 2000
SWAMP = (575, 775)


def hero_world(T):
    """(x, y_offset) of the hero along the chase."""
    if T < 35.40:
        x = 150 + 175 * (T - 32.85)
    elif T < 36.05:
        b = T - 35.40
        x = 150 + 175 * 2.55 + 175 * b - 120 * b * b
    elif T < 37.05:
        x = 150 + 175 * 2.55 + 175 * 0.65 - 120 * 0.65 ** 2
    else:
        b = T - 37.05
        x0 = 150 + 175 * 2.55 + 175 * 0.65 - 120 * 0.65 ** 2
        x = x0 + 260 * b + 120 * b * b
    return x


def cam_world(T):
    if T < 38.55:
        return hero_world(T) - 235
    return hero_world(38.55) - 235


def louse_world(T, hx):
    if T < 35.4:
        off = -128 + 18 * math.sin(T * 3)
        if 33.75 < T < 34.15 or 34.6 < T < 35.0:
            off = -100
    elif T < 37.05:
        off = lerp(-200, -95, ease_io((T - 35.9) / 1.1))
    else:
        Tc = min(T, 37.95)
        hx = hero_world(Tc)
        off = -95 - 70 * (Tc - 37.05)
    return hx + off


CH_HAIRS = [(470, 700, 22, -0.02, 6, 0.3), (512, 700, 20, 0.03, 8, 1.8),
            (905, 700, 22, 0.05, 6, 2.2), (948, 720, 20, -0.07, 7, 4.0)]


def s15_chase(T):
    hx = hero_world(T)
    cam = cam_world(T)
    img = stage(cam, 'C', 11, CH_W, par=(0.3, 0.6, 1.0))
    d = ImageDraw.Draw(img)
    if SWAMP[0] - cam < W + 40 and SWAMP[1] - cam > -40:
        swamp_patch(img, SWAMP[0], SWAMP[1], 456, T, cam_x=cam)
    hy = 408
    expr, look, swim = 'panic', (1, 0), 1.0
    angle = 0
    stuck = 36.05 <= T < 37.05
    if 33.85 < T < 34.25:
        hy += 22 * math.sin((T - 33.85) / 0.4 * math.pi)
        look = (-1, -0.4)
    if 34.7 < T < 35.1:
        hy -= 26 * math.sin((T - 34.7) / 0.4 * math.pi)
        look = (-1, 0.4)
    if 35.4 <= T < 36.05:
        hy = 432 + 4 * (1 - ease_out((T - 35.4) / 0.3))
        expr = 'shock'
        angle = -8
    if stuck:
        hy = 440 + 1.5 * math.sin(T * 40)
        expr = 'determined' if T < 36.55 else 'panic'
        look = (-1, 0) if T > 36.55 else (1, 0)
        swim = 2.2
    if 37.05 <= T < 37.4:
        b = (T - 37.05) / 0.35
        hy = lerp(440, 404, b) - 28 * math.sin(b * math.pi)
        expr = 'happy'
    if T >= 37.4:
        expr = 'panic' if T < 38.05 else 'determined'
        look = (-1, 0) if T < 38.05 else (1, 0)
    sx = hx - cam
    # louse
    lx = louse_world(T, hx) - cam
    s = 2.5
    ly = 356
    feet = louse_default_feet(lx, ly, s, T, walk=1.0)
    co = None
    # swipes / lunges
    for tsw in (34.0, 34.85):
        if tsw - 0.2 < T < tsw + 0.25:
            u = clamp((T - (tsw - 0.2)) / 0.2)
            tx = lerp(feet[3][0], sx - 8, ease_out(u))
            ty = lerp(feet[3][1], hy + (14 if tsw < 34.5 else -20), ease_out(u))
            feet[3] = (tx, ty)
            co = [0.3, 0.3, 0.3, 0.9 if T < tsw else 0.0, 0.3, 0.3]
            if T > tsw:
                particles(d, T - tsw, int(tsw * 10), 22, (tx + 10, ty), 110, 0.4, C('#E9A34C'), grav=200, size=(1, 2), colors=[C('#E9A34C'), C('#F3F0E8')])
    if 36.2 < T < 37.05:
        reach = ease_io((T - 36.2) / 0.85)
        feet[3] = (lerp(feet[3][0], sx - 25, reach * 0.8), lerp(feet[3][1], hy - 10, reach * 0.8))
        co = [0.3, 0.3, 0.3, 0.2 + 0.7 * reach, 0.3, 0.3]
    if 37.6 < T < 38.1:
        u = clamp((T - 37.6) / 0.32)
        tgt = (lx + 95, 404)
        feet[3] = (lerp(feet[3][0], tgt[0], ease_out(u)), lerp(feet[3][1], tgt[1], ease_out(u)))
        co = [0.3, 0.3, 0.3, 0.9 if T < 37.92 else 0.0, 0.3, 0.3]
    if T >= 38.1:
        tgt = (lx + 95, 404 + 2 * math.sin(T * 30))
        feet[3] = tgt
        co = [0.3, 0.3, 0.3, 0.0, 0.3, 0.3]
        feet = [(f[0] + 2 * math.sin(T * 25 + i), f[1]) for i, f in enumerate(feet)]
    draw_louse(img, lx, ly, s, t=T, feet=feet, claw_open=co, walk=0.0 if T >= 38.1 else 1.0, look=(1, 0.3), roar=0.6 if 37.6 < T < 38.3 else 0.0)
    if T > 37.92:
        particles(d, T - 37.92, 79, 28, (lx + 105, 404), 130, 0.5, C('#E9A34C'), grav=150, size=(1, 2), colors=[C('#E9A34C'), C('#F3F0E8')])
    # hero
    if stuck or 35.4 <= T < 36.05:
        # sticky strands
        for k in range(4):
            stretch = 6 + 10 * abs(math.sin(T * 6 + k)) if stuck else 4
            ax = sx - 10 + k * 7
            d.line([(round(ax), round(hy + 6)), (round(ax + math.sin(T * 9 + k) * 2), round(hy + 6 + stretch))], fill=C('#F4C46A'), width=2)
    if 37.05 <= T < 37.4:
        particles(d, T - 37.05, 66, 18, (sx, 446), 90, 0.4, C('#F4C46A'), grav=250, spread=(math.pi, 2 * math.pi), size=(1, 3), colors=[C('#F4C46A'), C('#C9822F')])
    if 35.42 < T < 36.0:
        particles(d, (T - 35.42) % 0.25, 70 + int((T - 35.42) * 4), 6, (sx - 18, 446), 50, 0.25, C('#F4C46A'), grav=150, spread=(math.pi, 1.6 * math.pi))
    hero(img, T, sx, hy, 2.3, expr=expr, look=look, swim=swim, sweat=True, angle=angle, blink=0)
    if T >= 38.25:
        speed_lines(d, T, 81, 12, (0, 380, W, 440), C('#F3F0E8'), direction=(1, 0), speed=600)
    # foreground hair shafts the hero slips between (drawn in front)
    for (wx, h, w, lean, curl, ph) in CH_HAIRS:
        x = wx - cam
        if -60 < x < W + 60:
            live_hairs(img, [(x, h, w, lean, curl, ph)], t=T, pal=PAL_C)
    return img


# ------------------------------------------------------------ false victory + white wall
def clearing(T, bend=0.0, wind=0.0, cam=1180):
    img = stage(cam, 'B', mid=False)
    yy = np.arange(H)[:, None] * np.ones((1, W))
    xx = np.ones((H, 1)) * np.arange(W)[None, :]
    a = np.exp(-((xx - 180 - (yy - 300) * 0.25) / 60.0) ** 2) * np.clip(1 - yy / 470, 0, 1) * 0.35
    img.alpha_composite(dither_alpha_layer(a, C('#E6C98A')))
    live_hairs(img, CLEARING_HAIRS, bend=bend, t=T, wind=wind)
    return img


def s18_alive(T):
    lt = T - 39.10
    img = clearing(T)
    d = ImageDraw.Draw(img)
    dust_motes(d, T, 12, 40, (0, 0, W, 430), C('#E6C98A'))
    jump = 0
    if T > 39.2:
        b = (T - 39.2) / 0.55
        jump = -34 * math.sin(clamp(b) * math.pi)
    ex = 'relief' if T < 39.2 else 'happy'
    sq = 1.0 + 0.06 * math.sin(T * 14) if T < 39.2 else 1.0
    hero(img, T, 180, 404 + jump, 3.2, expr=ex, swim=1.2 if T > 39.2 else 0.3, squash=sq, blink=0 if T > 39.2 else None)
    sparkles(d, T, 39.3, 180, 380, n=16, spread=70, seed=7)
    sparkles(d, T, 39.6, 180, 380, n=10, spread=95, col=C('#F3F0E8'), seed=8)
    return img


def s19_wall(T, img_override=None):
    lt = T - 40.5
    bend = 0.22 * ease_in(clamp((T - 40.7) / 1.5))
    wind = clamp((T - 40.8) / 0.6)
    img = clearing(T, bend=bend, wind=wind)
    d = ImageDraw.Draw(img)
    dust_motes(d, T, 12, 40, (0, 0, W, 430), C('#E6C98A'), drift=(3 + 160 * wind, 4 + 40 * wind))
    if wind > 0:
        speed_lines(d, T, 90, int(10 * wind), (0, 0, W, 420), C('#DCDCD2'), direction=(1, 0), speed=520)
        r = rng(int(T * 10))
    jump = -8 * abs(math.sin(T * 6)) if T < 40.75 else 0
    if T < 40.95:
        ex, look = 'happy', (0, 0)
    elif T < 41.55:
        ex, look = 'curious', (0.2, -1)
    else:
        ex, look = 'shock', (0, -1)
    shade_overlay(img, 0.55 * ease_io(clamp((T - 40.7) / 1.6)), (16, 18, 26), top=lerp(-300, 380, ease_io(clamp((T - 40.7) / 1.6))))
    hero(img, T, 180, 404 + jump, 3.2, expr=ex, look=look, swim=0.6, blink=0 if T > 40.95 else None, sweat=T > 41.55)
    if 40.95 < T < 41.6:
        mark(img, 205, 350, '?', T, 41.0, size=18)
    return img


def s19b_descend(T):
    lt = T - 42.3
    img = lowangle().copy()
    img = grade(img, (0.75, 0.78, 0.85))
    d = ImageDraw.Draw(img)
    edge = lerp(60, 330, ease_io(clamp(lt / 2.1)))
    # shadow under the descending wall
    yy = np.arange(H)[:, None] * np.ones((1, W))
    a = np.clip(0.6 - (yy - edge) / 300.0, 0, 0.6)
    a[yy < edge] = 0
    img.alpha_composite(dither_alpha_layer(a, (20, 24, 34, 255)))
    img.alpha_composite(tissue_edge_layer(T, edge))
    speed_lines(d, T, 92, 14, (0, int(edge) + 10, W, 560), C('#CFCFC7'), direction=(1, 0), speed=700)
    for k in range(3):
        particles(d, (T * 1.0 + k * 0.33) % 1.0, 200 + k + int(T), 10, (180, edge + 10), 160, 1.0, C('#CFCFC7'), grav=100, spread=(0.2, math.pi - 0.2))
    hero(img, T, 180 + math.sin(T * 60), 596, 1.9, expr='panic', look=(0, -1), swim=1.0, sweat=True, blink=0)
    return img


def s20_tissue(T):
    lt = T - 44.48
    img = new(W, H, C('#3A3F4A'))
    bg = stage(1180, 'B', mid=False)
    bg = grade(bg, (0.6, 0.65, 0.75))
    img.alpha_composite(bg)
    edge = 455 + 6 * math.sin(T * 2)
    yy = np.arange(H)[:, None] * np.ones((1, W))
    a = np.clip(0.65 - (yy - edge) / 160.0, 0, 0.65)
    a[yy < edge] = 0
    img.alpha_composite(dither_alpha_layer(a, (20, 24, 34, 255)))
    tex = tissue_texture(W, H, 1.6, 6)
    lay = tissue_edge_layer(T, edge)
    # replace with the larger-scale (closer) texture
    m = np.asarray(lay)[..., 3] > 0
    arr = np.asarray(lay).copy()
    t2 = np.asarray(tex)
    keep_edge = np.asarray(lay)[..., :3].sum(axis=2) < 600
    sel = m & ~keep_edge
    arr[sel] = t2[sel]
    img.alpha_composite(Image.fromarray(arr, 'RGBA'))
    d = ImageDraw.Draw(img)
    # zoom-in ring hint on the quilted embossing
    hero(img, T, 180 + math.sin(T * 70) * 1.2, 588, 2.6, expr='shock', look=(0, -1), swim=0.9, sweat=True, blink=0)
    if T > 44.6:
        mark(img, 180, 548, '!!', T, 44.6, col=C('#E98A45'), size=15)
    return img


def wave_front(T):
    return lerp(-90, 470, ease_in(clamp((T - 45.72) / 1.6)) * 0.6 + clamp((T - 45.72) / 1.6) * 0.4)


def s21_tsunami(T):
    lt = T - 45.72
    if T < 47.45:
        cam = 1100
        img = stage(cam, 'B')
        img = grade(img, (0.72, 0.78, 0.9), (6, 8, 14))
        xf = wave_front(T)
        # hairs ahead of the wave bend away from it
        hairs = [(60, 560, 20, 0, 18, 0.2), (150, 520, 16, 0, 14, 1.1), (250, 560, 22, 0, 20, 2.4), (330, 540, 18, 0, 16, 3.3)]
        d = ImageDraw.Draw(img)
        for hh in hairs:
            dist = hh[0] - xf
            if dist < -10:
                continue
            bend = 0.6 * clamp(1 - dist / 160.0)
            live_hairs(img, [hh], bend=bend, t=T, wind=1.0, pal={'mid': (C('#2E2A2C'), C('#141214'), C('#5E5A5E')), 'rim': C('#E98A45')})
        # flying debris ahead of the front
        particles(d, (lt % 0.5), 300 + int(lt * 2), 26, (xf + 10, 380), 260, 0.5, C('#CFCFC7'), grav=-40, spread=(-0.9, 0.4), size=(1, 3), colors=[C('#CFCFC7'), C('#8C6C53'), C('#C9A15D')])
        # hero swept
        hx0, hy0 = 238, 410
        if xf < hx0 - 30:
            hx, hy, ang, ex = hx0, hy0, 0, 'shock'
            look = (-1, 0)
        else:
            b = T - 46.45
            hx = clamp(xf + 20, 0, 400) if xf + 20 < 300 else 300 - 120 * clamp(b - 0.4)
            hx = min(hx, 300)
            hy = hy0 - 120 * ease_out(clamp(b / 0.6)) + 30 * math.sin(b * 7)
            ang = b * 800
            ex = 'panic'
            look = (0, 0)
        # tissue wave body
        tex = tissue_texture()
        x_int = int(max(0, min(W, xf)))
        if x_int > 0:
            img.paste(tex.crop((W - x_int, 0, W, H)), (0, 0))
        dd = ImageDraw.Draw(img)
        # curling crest
        for k in range(46):
            yy = k * 14
            bulge = 26 * math.sin(yy / 640 * math.pi) + 10 * math.sin(yy * 0.05 + T * 8)
            xx = xf + bulge
            ell(dd, xx, yy, 20, 12, C('#CFCFC7'))
            ell(dd, xx - 4, yy - 2, 17, 10, C('#F4F4EF'))
        for k in range(20):
            yy = 30 + k * 31 + 8 * math.sin(T * 6 + k)
            dd.line([(round(xf + 15), round(yy)), (round(xf + 45 + 20 * math.sin(k + T * 9)), round(yy - 4))], fill=C('#E98A45') if k % 5 == 0 else C('#CFCFC7'))
        hero(img, T, hx, hy, 2.6, expr=ex, look=look, swim=1.4, angle=ang, sweat=True, blink=0)
        return img
    # rapid zoom-out: the white world becomes a crumpled tissue flying toward the bin
    u = clamp((T - 47.45) / 0.85)
    img = trash_room().copy()
    img = grade(img, (0.9, 0.92, 1.0))
    d = ImageDraw.Draw(img)
    r = lerp(520, 34, ease_out(u))
    cx, cy = lerp(180, 240, u), lerp(320, 200, u)
    tissue_ball(img, cx, cy, r, ang=T * 2, seed=3)
    s = lerp(2.4, 0.5, ease_out(u))
    draw_hero(img, cx - r * 0.1, cy - r * 0.05, s, expr='panic', angle=T * 700 % 360, tail_len=0.6, tail_phase=T * 20)
    rr = rng(int(T * 30))
    for k in range(24):
        a = rr.uniform(0, 6.28)
        r0 = rr.uniform(r + 10, r + 160)
        dd = 30
        d.line([(round(cx + math.cos(a) * r0), round(cy + math.sin(a) * r0)), (round(cx + math.cos(a) * (r0 + dd)), round(cy + math.sin(a) * (r0 + dd)))], fill=C('#ECE9E1'))
    return img


def s22_trash(T):
    lt = T - 48.30
    img = trash_room().copy()
    d = ImageDraw.Draw(img)
    land = 50.0
    wob = 0.0
    if T > land:
        wob = 5 * math.exp(-(T - land) * 5) * math.sin((T - land) * 30)
    if T < land:
        u = clamp((T - 48.30) / (land - 48.30))
        x = lerp(250, 180, u)
        y = lerp(200, 290, u) - 150 * math.sin(u * math.pi) * (1 - u * 0.3)
        tissue_ball(img, x, y, 34, ang=T * 7, seed=3)
        draw_hero(img, x - 4, y - 2, 0.5, expr='panic', angle=T * 900 % 360, tail_len=0.6, tail_phase=T * 20)
        for k in range(1, 6):
            uu = clamp((T - k * 0.04 - 48.30) / (land - 48.30))
            px = lerp(250, 180, uu)
            py = lerp(200, 290, uu) - 150 * math.sin(uu * math.pi) * (1 - uu * 0.3)
            d.point((round(px + 30), round(py)), fill=C('#ECE9E1'))
    draw_can(img, 180, 300, wob)
    if T > land:
        particles(d, T - land, 400, 30, (180, 296), 110, 0.7, C('#A7A399'), grav=260, spread=(math.pi * 1.05, math.pi * 1.95), size=(1, 2), colors=[C('#ECE9E1'), C('#A7A399')])
        if T - land < 0.25:
            for k in range(8):
                a = math.pi + k * math.pi / 7
                d.line([(round(180 + math.cos(a) * 70), round(290 + math.sin(a) * 30)), (round(180 + math.cos(a) * 95), round(290 + math.sin(a) * 45))], fill=C('#ECE9E1'))
    return img


def s23_ending(T):
    lt = T - 50.98
    img = can_interior().copy()
    d = ImageDraw.Draw(img)
    settle = 3 * math.exp(-lt * 6) * math.sin(lt * 25)
    hx, hy = 186, 440 + settle
    # the crumpled tissue the hero is stuck in (behind)
    tissue_ball(img, 180, 470, 92, ang=0.4, seed=12)
    sq = 1.0
    ex = 'defeated'
    look = (0, 0.2)
    if 52.4 < T < 53.0:
        look = (-0.7, -0.6)
    dz = None
    if T > 54.47:
        b = T - 54.47
        sq = 1.0 - 0.22 * math.exp(-b * 6) * abs(math.cos(b * 18))
        ex = 'dizzy'
        dz = T
    hero(img, T, hx, hy + (1 - sq) * 30, 4.0, expr=ex, look=look, swim=0.02, tail_on=False, squash=sq, dizzy_t=dz, blink_seed=2.0)
    # tissue fold wrapping his lower body (front)
    poly = [(96, 460), (130, 446), (170, 462), (205, 452), (250, 448), (284, 470), (270, 540), (110, 548)]
    d.polygon([(a, b + 2) for a, b in poly], fill=C('#A7A399'))
    d.polygon(poly, fill=C('#ECE9E1'))
    d.line([(120, 470), (160, 492)], fill=C('#CFCFC7'))
    d.line([(214, 466), (250, 500)], fill=C('#CFCFC7'))
    d.line([(150, 520), (220, 512)], fill=C('#CFCFC7'))
    # limp tail flopping out of the tissue
    pts = [(250 + k * 3, 500 + 6 * math.sin(k * 0.35 + T * 0.8) + k * 0.6) for k in range(26)]
    d.line([(round(a), round(b)) for a, b in pts], fill=P_OUT, width=5)
    d.line([(round(a), round(b)) for a, b in pts], fill=PEARL, width=3)
    # final gag: one more tissue lands on his head
    if T > 54.2:
        b = T - 54.2
        y = min(lerp(-60, hy - 40, ease_in(clamp(b / 0.27))), hy - 40)
        tissue_ball(img, hx + 4, y, 26, ang=1.0, seed=31)
        if T > 54.47:
            particles(d, T - 54.47, 500, 16, (hx, hy - 40), 70, 0.5, C('#ECE9E1'), grav=200, spread=(math.pi, 2 * math.pi))
            if T - 54.47 < 0.6:
                stars(d, T, hx, hy - 30, 34, 5)
    return img


SHOTS = [
    (0.00, 1.82, s01_landing, 'Outer_Skin_Landing'),
    (1.82, 3.45, s02_jungle_reveal, 'Hair_Jungle'),
    (3.45, 5.95, s03_lowangle, 'Hair_Jungle'),
    (5.95, 8.40, s04_wait, 'White_Swimmer'),
    (8.40, 11.25, s05_bacterium, 'Skin_Bacteria'),
    (11.25, 14.00, s06_welcome, 'Skin_Bacteria'),
    (14.00, 16.35, s07_unfortunate, 'White_Swimmer'),
    (16.35, 18.58, s08_shakes, 'Hair_Jungle'),
    (18.58, 20.80, s09_scatter, 'Skin_Bacteria'),
    (20.80, 23.10, s10_emerge, 'Pubic_Louse'),
    (23.10, 24.88, s11_reveal, 'Pubic_Louse'),
    (24.88, 26.45, s12_name, 'Pubic_Louse'),
    (26.45, 30.15, s13_cling, 'Pubic_Louse'),
    (30.15, 32.85, s14_scream, 'White_Swimmer'),
    (32.85, 39.10, s15_chase, 'Sticky_Swamp'),
    (39.10, 40.50, s18_alive, 'Hair_Jungle'),
    (40.50, 42.30, s19_wall, 'Tissue_Disaster'),
    (42.30, 44.48, s19b_descend, 'Tissue_Disaster'),
    (44.48, 45.72, s20_tissue, 'Tissue_Disaster'),
    (45.72, 48.30, s21_tsunami, 'Tissue_Disaster'),
    (48.30, 50.98, s22_trash, 'Trash_Can_Ending'),
    (50.98, DURATION + 0.1, s23_ending, 'Trash_Can_Ending'),
]


def frame(T):
    for a, b, fn, _ in SHOTS:
        if a <= T < b:
            return fn(T)
    return SHOTS[-1][2](T)


def shake_offset(T):
    dx = dy = 0
    for (t0, frames, amp) in SHAKES:
        f = (T - t0) * FPS
        if 0 <= f < frames:
            k = int(f)
            decay = 1 - k / frames
            r = rng(int(t0 * 100) + k)
            dx += int(round(r.choice([-1, 1]) * amp * decay))
            dy += int(round(r.choice([-1, 1]) * amp * decay * 0.8))
    return dx, dy
