#!/usr/bin/env python3
"""BioPixel by Boxer — EP16 "The Butt Pimple Disaster" (BioPixel 4.2 short cinematic).
Procedural pixel-art renderer. Master timeline = Audio_Mix/timeline.json (derived from the
original narration). Virtual canvas 360x640 -> crisp x3 integer scale -> 1080x1920 @ 30 fps.

usage: python3 render_ep16.py frames <out_dir_or_->   (raw RGB frames to stdout when '-')
       python3 render_ep16.py still <t> <png> [--clean]
       python3 render_ep16.py srt <file.srt>
"""
import os, sys, json, math
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from pixlib import *
from envs import *

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TL = json.load(open(os.path.join(ROOT, 'Audio_Mix', 'timeline.json')))
U = TL['utts']
END = round(U[-1]['end'] + 0.55, 3)
NF = int(round(END * FPS))


def us(i): return U[i]['start']
def ue(i): return U[i]['end']


def ws(i, word, k=0):
    m = [w for w in U[i]['words'] if w['w'].split('(')[0] == word]
    return m[k]['s'] if len(m) > k else U[i]['start']


# ------------------------------------------------------------------ narration envelope for mouth sync
_nar, _sr = sf.read(os.path.join(ROOT, 'Audio_Mix', 'narration_timed.wav'))
if _nar.ndim > 1:
    _nar = _nar.mean(1)
_hop = _sr // FPS
_env = np.array([np.sqrt(np.mean(_nar[max(0, i * _hop - _hop // 2): i * _hop + _hop // 2 + 1] ** 2)) if i * _hop < len(_nar) else 0.0
                 for i in range(NF + 2)])
_env = _env / np.percentile(_env[_env > 1e-3], 92)


def mouth(t, i, from_t=None):
    a = from_t if from_t is not None else us(i)
    if not (a <= t <= ue(i)):
        return 0.0
    v = _env[min(len(_env) - 1, int(t * FPS))]
    v = cl(v * 1.15)
    return [0.0, 0.35, 0.7, 1.0][int(v * 3.6) if v < 0.98 else 3]  # quantised pixel mouth shapes


# ------------------------------------------------------------------ scene time map
T_S1 = 4.55
T_S2 = us(2) - 0.15
T_S3 = us(3) - 0.10
T_DIVE = ws(3, 'right') + 0.05
T_XS1 = T_DIVE + 0.28
T_CZ = ue(3) - 0.02
T_MIC = T_CZ + 0.36
T_S4 = us(5) - 0.18
T_STUCK = ws(5, 'oil') + 0.15
T_FREE = ws(5, 'bacteria') - 0.05
T_S5 = us(6) - 0.13
T_RX = ue(7) - 0.12
T_S6 = us(8) - 0.16
T_S7 = us(9) - 0.16
T_WBC = ws(9, 'body') - 0.1
T_S8 = us(10) - 0.12
T_S8B = ws(10, 'swelling') - 0.12
T_S9 = us(11) - 0.12
T_DARK = ue(12) - 0.15
T_S10 = us(13) - 0.12
T_SCREAM = ws(14, 'incoming')
T_S11 = us(15) - 0.10
T_CONTACT = ws(15, 'squeezes') + 0.05
T_S11B = ue(15) - 0.95
T_CU = us(16) - 0.28
T_S12 = us(17) - 0.10
T_S12B = ws(17, 'little') - 0.08
T_S12C = ws(17, 'out') - 0.25
T_LAND = us(18) - 0.35
T_S13 = us(18) - 0.10

SHAKES = [  # (t0, frames, amplitude px)
    (2.66, 5, 3), (T_CZ + 0.34, 4, 2), (T_FREE, 4, 2), (T_S5 + 0.25, 3, 1), (T_WBC + 0.25, 8, 3),
    (T_WBC + 0.9, 6, 2), (T_S8 + 0.4, 5, 2), (T_S10 + 0.10, 9, 3), (ws(13, 'pimple'), 8, 3), (ws(13, 'shaking'), 10, 4),
    (T_SCREAM - 0.05, 8, 3), (T_CONTACT, 8, 4), (T_S11B + 0.05, 10, 4), (us(16), 6, 3), (ws(16, 'on'), 8, 3),
    (T_S12, 10, 5), (ws(17, 'chaos'), 6, 3), (T_S12C + 0.25, 8, 4), (T_LAND, 5, 3),
]


def shake_off(t):
    dx = dy = 0.0
    fi = int(round(t * FPS))
    for t0, nfr, amp in SHAKES:
        f0 = int(round(t0 * FPS))
        if f0 <= fi < f0 + nfr:
            dec = 1 - (fi - f0) / nfr
            dx += amp * dec * (hr(fi, 1) * 2 - 1) * 1.6
            dy += amp * dec * (hr(fi, 2) * 2 - 1)
    return int(round(dx)), int(round(dy))


def apply_shake(arr, dx, dy):
    if dx == 0 and dy == 0:
        return arr
    m = max(abs(dx), abs(dy)) + 1
    pad = np.pad(arr, ((m, m), (m, m), (0, 0)), mode='edge')
    return pad[m - dy:m - dy + H, m - dx:m - dx + W]


def crash_zoom(arr, cx, cy, z):
    cw, ch = W / z, H / z
    x0 = cl(cx - cw / 2, 0, W - cw)
    y0 = cl(cy - ch / 2, 0, H - ch)
    img = Image.fromarray(arr).crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))
    return np.array(img.resize((W, H), Image.NEAREST))


def speed_lines(d, t, cx, cy, n=28, col=(255, 255, 255), inner=60, seed=1):
    for k in range(n):
        a = hr(seed, k) * 6.283
        r0 = inner + ((t * 900 + hr(seed, k, 3) * 400) % 300)
        ln = 20 + hr(seed, k, 2) * 40
        d.line([(cx + math.cos(a) * r0, cy + math.sin(a) * r0),
                (cx + math.cos(a) * (r0 + ln), cy + math.sin(a) * (r0 + ln))], fill=col, width=1 + k % 2)


def h_streaks(d, t, col, n=26, speed=520, seed=3, y0=40, y1=600):
    for k in range(n):
        y = y0 + hr(seed, k) * (y1 - y0)
        ln = 14 + hr(seed, k, 1) * 50
        x = W - ((t * speed * (0.6 + hr(seed, k, 2)) + hr(seed, k, 3) * 700) % (W + 140)) + 40
        d.line([(x, y), (x + ln, y)], fill=col, width=1 + (k % 3 == 0))


def burst(d, cx, cy, t, n, seed, cols, spd=180, life=1.0, size=2, grav=0.0):
    if t < 0 or t > life:
        return
    for k in range(n):
        a = hr(seed, k) * 6.283
        v = spd * (0.35 + hr(seed, k, 1))
        x = cx + math.cos(a) * v * t
        y = cy + math.sin(a) * v * t + grav * t * t
        s = max(1, int(round(size * (1 - t / life) + 0.5)))
        d.rectangle([x, y, x + s - 1, y + s - 1], fill=cols[k % len(cols)])


def star(d, cx, cy, r1, r2, n, col, out=None, rot=0.0):
    pts = []
    for k in range(2 * n):
        r = r1 if k % 2 == 0 else r2
        a = rot + k * math.pi / n
        pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    if out:
        d.polygon([(x + 1, y + 1) for x, y in pts], fill=out)
    d.polygon(pts, fill=col)


def finish(img, vig=None, dark=1.0, tint=None):
    arr = np.array(img).astype(np.float32)
    if vig is not None:
        arr *= vig[..., None]
    if dark != 1.0:
        arr *= dark
    if tint is not None:
        col, a = tint
        arr = arr * (1 - a) + np.array(col, np.float32) * a
    return np.clip(arr, 0, 255).astype(np.uint8)


# ================================================================== SCENES
# each returns (np.uint8 HxWx3, overlays list)

def sc_opening(t):
    ov = []
    if t < 1.45:  # airborne tracking — the droplet streaks through the air
        img = Image.fromarray(vgrad(W, H, [hx('#3B4762'), P['cool'], hx('#7A8BA5'), hx('#9AA9C0')]))
        d = ImageDraw.Draw(img)
        h_streaks(d, t, hx('#B8C4D6'), n=30, speed=620)
        h_streaks(d, t + 3, hx('#8494AE'), n=20, speed=300, seed=9)
        bx = 190 + math.sin(t * 3.1) * 10
        by = 300 + math.sin(t * 4.3) * 14 - t * 10
        # pixel trail
        for k in range(26):
            tx = bx - 36 - k * 7
            ty = by + math.sin((t * 8 - k * 0.5)) * 3 + k * 1.2
            s = 3 if k < 8 else (2 if k < 18 else 1)
            c = P['pearl'] if k % 3 else P['ice']
            d.rectangle([tx, ty, tx + s - 1, ty + s - 1], fill=c)
        R = 36
        e(d, bx, by, R + 1, R + 1, fill=hx('#7FB6D0'))
        e(d, bx, by, R, R, fill=hx('#9ACBE0'))
        e(d, bx + 3, by + 3, R - 4, R - 4, fill=hx('#B4DCEC'))
        spr, a = hero_sprite(12, 'excited', mouth=0.0, t=t * 1.6, look=(0.6, -0.2), tail_len=3.0)
        place(img, spr, a, bx + 9, by + 2, rot=12 * math.sin(t * 5))
        d = ImageDraw.Draw(img)
        e(d, bx - 14, by - 20, 9, 5, fill=(255, 255, 255))
        e(d, bx + 20, by + 18, 3, 2, fill=(255, 255, 255))
        d.arc([bx - R + 4, by - R + 4, bx + R - 4, by + R - 4], 200, 250, fill=(255, 255, 255), width=2)
        if t < 0.25:  # pre-roll pops: immediate energy on frame 0
            burst(d, bx - 30, by, t + 0.15, 14, 5, [P['pearl'], P['ice']], spd=200, life=0.5)
        return finish(img, vignette(0.35)), ov
    if t < 2.45:  # SCALE 01 — where are we? neutral clothed overview
        lt = t - 1.45
        img = overview_img().copy()
        d = ImageDraw.Draw(img)
        tx, ty = 232, 300
        f = eo(lin(0, 0.78, lt))
        sx, sy = 30, 90
        bx = lerp(sx, tx, f)
        by = lerp(sy, ty, f) - math.sin(f * math.pi) * 70
        for k in range(1, 12):
            ff = max(0, f - k * 0.025)
            px = lerp(sx, tx, ff)
            py = lerp(sy, ty, ff) - math.sin(ff * math.pi) * 70
            d.rectangle([px, py, px + 1, py + 1], fill=P['pearl'] if k % 2 else P['ice'])
        e(d, bx, by, 4, 4, fill=hx('#7FB6D0'))
        e(d, bx, by, 3, 3, fill=hx('#CFEAF5'))
        d.point((bx + 1, by), fill=(255, 255, 255))
        # target reticle
        rr = 26 - 6 * math.sin(lt * 9)
        col = hx('#FFE08A') if int(lt * 8) % 2 == 0 else hx('#FFFFFF')
        for (ax, ay) in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            d.line([(tx + ax * rr, ty + ay * rr), (tx + ax * (rr - 9), ty + ay * rr)], fill=col, width=2)
            d.line([(tx + ax * rr, ty + ay * rr), (tx + ax * rr, ty + ay * (rr - 9))], fill=col, width=2)
        d.line([(tx - 4, ty), (tx + 4, ty)], fill=col)
        d.line([(tx, ty - 4), (tx, ty + 4)], fill=col)
        ov.append(('label', 'LANDING ZONE: BUTT SKIN', 232 * 3, 238 * 3, hx('#FFE08A'), 'c'))
        arr = finish(img)
        if lt > 0.72:
            z = 1 + ei(lin(0.72, 1.0, lt)) * 7
            arr = crash_zoom(arr, tx, ty, z)
            im2 = Image.fromarray(arr)
            speed_lines(ImageDraw.Draw(im2), t, W / 2, H / 2, col=hx('#FFF6EC'))
            arr = np.array(im2)
        return arr, ov
    # SCALE 02 — land on the skin and slide
    lt = t - 2.45
    land = 0.21
    hxw = lerp(60, 470, eo(lin(land, 1.85, lt)))   # hero world x
    cam = cl(hxw - 150, 0, 9999)
    gy = 430
    img = Image.new('RGB', (W, H))
    d = draw_skin(img, cam, gy, t)
    r = 11
    if lt < land:
        f = lt / land
        bx = 60 - cam + f * 30
        by = lerp(-30, gy - 16, ei(f) * 0.6 + f * 0.4)
        d.line([(bx - 6, by - 40), (bx, by - 10)], fill=P['pearl'], width=2)
        e(d, bx, by, 15, 15, fill=hx('#7FB6D0'))
        e(d, bx, by, 14, 14, fill=hx('#B4DCEC'))
        spr, a = hero_sprite(8, 'excited', t=t, tail_len=2.5)
        place(img, spr, a, bx + 4, by)
    else:
        lt2 = lt - land
        burst(d, 90 - cam, gy - 6, lt2, 22, 7, [hx('#CFEAF5'), P['pearl'], hx('#9ACBE0')], spd=140, life=0.5, grav=260)
        sx = hxw - cam
        sy = gy - r - 1
        # sliding sparks / skin dust
        v = 1 - lin(land, 1.85, lt)
        for k in range(10):
            if v > 0.1:
                px = sx - 26 - k * 6 - hr(k, int(t * 30)) * 4
                py = gy - 2 - hr(k, 3, int(t * 30)) * 6 * v
                d.rectangle([px, py, px + 1, py + 1], fill=hx('#FBDCC6') if k % 2 else hx('#E9B394'))
        expr = 'surprise' if lt < 1.3 else 'confused'
        spr, a = hero_sprite(r, expr, t=t * (0.6 + v), look=(0.8 if lt < 1.3 else -0.4, 0), tail_amp=0.4 + v,
                             squash=(1 + 0.15 * v, 1 - 0.1 * v))
        place(img, spr, a, sx, sy, rot=-6 * v)
    return finish(img, vignette(0.25)), ov


def sc_weird(t):
    """close-up on skin: 'Okay... this is already weird.'"""
    lt = t - T_S1
    img = Image.new('RGB', (W, H))
    cam = 410 + lt * 6
    gy = 470
    d = draw_skin(img, cam, gy, t, hair_scale=1.6, far=True)
    m = mouth(t, 1)
    look = (-0.8, 0) if (lt % 1.6) < 0.8 else (0.8, -0.3)
    if lt > 2.0:
        look = (0.2, -0.6)
    spr, a = hero_sprite(30, 'confused', mouth=m, t=t * 0.5, look=look, tail_amp=0.35, tail_len=3.4,
                         blink=1.0 if 1.15 < lt < 1.23 else 0)
    hy = gy - 31 + math.sin(lt * 2) * 1.5
    place(img, spr, a, 205, hy, rot=5 * math.sin(lt * 1.3))
    d = ImageDraw.Draw(img)
    if lt > 1.0:
        bob = int(math.sin(lt * 5) * 2)
        glyph(d, 250, 300 + bob - (6 if lt < 1.12 else 0), '?', 4, hx('#FFE08A'), out=hx('#4A2F2A'))
    return finish(img, vignette(0.3)), []


def sc_mountain(t):
    """low-angle reveal of the inflamed bump"""
    lt = t - T_S2
    dur = T_S3 - T_S2
    f = ss(0.1, dur - 0.3, lt)
    gy = lerp(440, 612, f)
    img = Image.new('RGB', (W, H))
    hw, hh = 270, 470

    def mnd(base):
        draw_mound(base, 205, gy + 2, hw, hh, t)

    d = draw_skin(img, 200, gy, t, hair_scale=1.0, far=True, sky=0, mound=mnd, hair_skip=(2, 3, 4, 5))
    spr, a = hero_sprite(8, 'curious' if lt > 0.9 else 'surprise', t=t, look=(0.4, -1.0), tail_amp=0.5)
    place(img, spr, a, 34, gy - 9)
    # light pulse glow on mound (environmental movement)
    arr = finish(img, vignette(0.3))
    return arr, []


def sc_entry(t):
    """approach the follicle opening, slip in, cross-section, crash zoom"""
    ov = []
    if t < T_XS1:
        lt = t - T_S3
        img = Image.new('RGB', (W, H))
        gy = 760
        cx = 180

        def mnd(base):
            draw_mound(base, cx, gy, 520, 470, t, hair=False)

        draw_skin(img, 0, gy, t, far=False, dust=True, mound=mnd)
        d = ImageDraw.Draw(img)
        topy = gy - 470 + 4
        ww = 520 * 0.16
        # hairs on the mound top
        draw_hair(d, cx - 150, topy + 70, 260, -0.9, 6, t, 1)
        draw_hair(d, cx + 160, topy + 76, 250, 0.9, 6, t, 2)
        ox, oy = cx + ww * 0.15, topy + ww * 0.25
        f = eo(lin(0, T_DIVE - T_S3, lt))
        hx_ = lerp(10, ox - 18, f)
        hy_ = lerp(topy + 40, oy - 16, f) + math.sin(lt * 6) * 2
        r = 12
        expr = 'curious'
        rot = -12
        sc_ = 1.0
        if t > T_DIVE:
            g = lin(T_DIVE, T_XS1, t)
            hx_ = lerp(ox - 18, ox, g)
            hy_ = lerp(oy - 16, oy + 2, g)
            rot = -60 * g
            r = int(lerp(12, 4, g))
            expr = 'excited'
        spr, a = hero_sprite(r, expr, t=t, look=(0.6, 0.6), tail_amp=0.8)
        place(img, spr, a, hx_, hy_, rot=rot)
        if t > T_DIVE:
            burst(ImageDraw.Draw(img), ox, oy, t - T_DIVE, 10, 4, [P['gold'], P['pearl']], spd=90, life=0.3)
        return finish(img, vignette(0.3)), ov
    # cross-section with labels
    arr, lab = cross_img('normal')
    img = Image.fromarray(arr.copy())
    d = ImageDraw.Draw(img)
    lt = t - T_XS1
    cx = XS['cx']
    ty = follicle_entry_y('normal')
    # hero as a tiny white swimmer sliding down the canal
    f = eo(lin(0, T_CZ - T_XS1, lt))
    hy = lerp(ty - 30, ty + 70, f)
    spr, a = hero_sprite(3, 'neutral', t=t, tail_len=3.5, extras=False)
    place(img, spr, a, cx - 2, hy, rot=-90)
    # pulse ring at the follicle
    pr = 14 + (lt * 40) % 30
    d.ellipse([cx - pr, ty + 10 - pr * 0.6, cx + pr, ty + 10 + pr * 0.6], outline=hx('#FFE08A'))
    arr = np.array(img)
    ov.append(('tag', 'SKIN CROSS-SECTION', 26 * 3, 98 * 3, hx('#7FA8C9'), 'l'))
    if lt > 0.05:
        ov.append(('label', 'HAIR FOLLICLE', (lab['follicle'][0] + 52) * 3, lab['follicle'][1] * 3, hx('#FFE08A'), 'c'))
    if lt > 0.35:
        ov.append(('label', 'SEBACEOUS GLAND', (lab['gland'][0] + 6) * 3, (lab['gland'][1] + 40) * 3, hx('#F6DC98'), 'c'))
    if lt > 0.65:
        ov.append(('label', 'HAIR SHAFT', (lab['shaft'][0] + 52) * 3, (lab['shaft'][1]) * 3, hx('#E8C4A8'), 'c'))
    if t > T_CZ:
        z = 1 + ei(lin(T_CZ, T_MIC, t)) * 9
        arr = crash_zoom(arr, cx, ty + 60, z)
        im2 = Image.fromarray(arr)
        speed_lines(ImageDraw.Draw(im2), t, W / 2, H / 2, n=36, col=P['gold'])
        arr = np.array(im2)
        ov = [o for o in ov if o[0] != 'label']
    return arr, ov


def micro_hero(img, x, y, r, expr, t, **kw):
    spr, a = hero_sprite(r, expr, t=t, **kw)
    rot = kw.pop('rot', 0) if 'rot' in kw else 0
    place(img, spr, a, x, y)


def sc_whoa(t):
    lt = t - T_MIC
    cam = 120 + lt * 22
    img, vig = draw_micro('C', cam, t)
    d = ImageDraw.Draw(img)
    particles(d, t, 40, 3, MPAL['C']['parts'], vx=-10, vy=-6, cam=cam * 0.9)
    # floating bacteria in the distance
    for k in range(3):
        b, a = bact_sprite(10, 5, P['moss'] if k % 2 else P['teal'], t, 'grin', seed=k, face=False)
        place(img, b, a, (260 + k * 90 - cam * 0.8) % (W + 60) - 30, 200 + k * 70 + math.sin(t + k) * 5)
    m = mouth(t, 4)
    r = 22 if lt < 0.5 else 22
    zoom_in = eo(lin(0, 0.35, lt))
    spr, a = hero_sprite(int(lerp(8, 22, zoom_in)), 'surprise' if lt < 0.9 else 'excited', mouth=m, t=t,
                         look=(math.sin(lt * 2.2) * 0.9, -0.3), tail_amp=0.6)
    place(img, spr, a, 175, 320 + math.sin(lt * 2.5) * 4)
    d = ImageDraw.Draw(img)
    if lt < 0.25:  # arrival flash
        burst(d, 175, 320, lt, 30, 8, [P['gold'], P['wwhite'], P['amber']], spd=300, life=0.4, size=3)
    if lt > 1.1:
        for k in range(4):  # sparkles of excitement
            a_ = lt * 3 + k * 1.57
            sx, sy = 175 + math.cos(a_) * 52, 300 + math.sin(a_) * 40
            star(d, sx, sy, 4, 1, 4, P['wwhite'])
    return finish(img, vig), []


def sc_greasy(t):
    lt = t - T_S4
    ov = []
    cam = 400 + lt * 46
    img, vig = draw_micro('C', cam, t)
    d = ImageDraw.Draw(img)
    particles(d, t, 50, 4, MPAL['C']['parts'], vx=-6, vy=-10, cam=cam)
    # featured sebum glob (where the tail gets stuck)
    gx, gy_ = 78, 360
    stuck = T_STUCK <= t < T_FREE
    hxp = 205 + math.sin(lt * 1.7) * 10
    hyp = 330 + math.sin(lt * 2.3) * 12
    if t >= T_STUCK - 0.6 and t < T_FREE + 0.8:
        gx = 70 - (t - (T_STUCK - 0.6)) * 0
    e(d, gx, gy_, 25, 25, fill=MPAL['C']['seb_o'])
    e(d, gx, gy_, 24, 24, fill=P['amber'])
    e(d, gx + 4, gy_ + 5, 18, 17, fill=mul(P['amber'], 0.86))
    e(d, gx - 8, gy_ - 10, 7, 4, fill=P['gold'])
    d.point((gx + 9, gy_ - 12), fill=(255, 255, 255))
    expr = 'curious'
    tail_amp, stretch, rot = 0.9, 1.0, 0
    hx_, hy_ = hxp, hyp
    if stuck:
        g = lin(T_STUCK, T_FREE, t)
        hx_ = 150 + g * 40 + math.sin(t * 40) * 2 * g
        hy_ = 345 + math.sin(t * 33) * 2
        expr = 'determined' if g < 0.45 else 'frustrated'
        tail_amp, stretch = 0.12, 1.0 + g * 0.5
        rot = -4 + math.sin(t * 30) * 3
    elif t >= T_FREE:
        g = lin(T_FREE, T_FREE + 0.5, t)
        hx_ = lerp(200, hxp, ss(0, 1, lin(T_FREE + 0.3, T_FREE + 1.2, t))) + (1 - eo(g)) * 30
        hy_ = lerp(345, hyp, ss(0, 1, lin(T_FREE + 0.3, T_FREE + 1.2, t)))
        expr = 'disgust' if t < T_FREE + 1.0 else 'nervous'
        rot = 18 * (1 - eo(g)) * math.sin(t * 20)
    else:
        if t > T_STUCK - 0.6:
            g = lin(T_STUCK - 0.6, T_STUCK, t)
            hx_ = lerp(hxp, 150, g)
            hy_ = lerp(hyp, 345, g)
    r = 11
    spr, a = hero_sprite(r, expr, t=t, look=(-0.8, 0.2) if stuck else (0.7, 0), tail_amp=tail_amp,
                         tail_stretch=stretch, mouth=0.7 if (stuck and expr == 'frustrated') else 0)
    if stuck:
        # sticky oil strand from tail tip to the glob
        tip_x = hx_ - r * 1.22 * 0.82 - r * 4.4 * stretch
        d.line([(tip_x, hy_ + 2), (gx + 20, gy_ - 6)], fill=P['amber'], width=3)
        d.line([(tip_x, hy_ + 1), (gx + 20, gy_ - 7)], fill=P['gold'], width=1)
    place(img, spr, a, hx_, hy_, rot=rot)
    d = ImageDraw.Draw(img)
    if T_FREE <= t < T_FREE + 0.35:
        burst(d, 120, 350, t - T_FREE, 16, 6, [P['amber'], P['gold']], spd=160, life=0.35, size=2)
    # featured colony (for the BACTERIA label)
    bxc, byc = 285, 210
    for k in range(7):
        b, a = bact_sprite(6, 3, P['moss'] if k % 2 else P['teal'], t, face=False, seed=k)
        place(img, b, a, bxc + (k % 4) * 12 - 18 + math.sin(t * 3 + k) * 1.5, byc + (k // 4) * 9 + math.cos(t * 3 + k))
    # featured flakes stack (dead skin)
    fxs, fys = 250, 470
    for j in range(4):
        pts = [(fxs - 26, fys - j * 8), (fxs - 20, fys - j * 8 - 5), (fxs + 24, fys - j * 8 - 6), (fxs + 28, fys - j * 8),
               (fxs + 20, fys - j * 8 + 4), (fxs - 22, fys - j * 8 + 4)]
        d.polygon(pts, fill=MPAL['C']['flake_o'])
        d.polygon([(x, y - 1) for x, y in pts], fill=MPAL['C']['flake'])
        d.line([pts[4], pts[5]], fill=MPAL['C']['flake_sh'])
    # pressure gauge flicker on walls (environment instability)
    if t > ws(5, 'pressure') - 0.05:
        g = lin(ws(5, 'pressure') - 0.05, T_S5, t)
        for k in range(6):
            y = 120 + k * 4
            d.line([(300, y), (300 + int(40 * cl(g * 1.6 - k * 0.12)), y)], fill=P['coral'] if k < 4 else P['bcrimson'], width=2)
    tw = lambda w_: ws(5, w_)
    if t > tw('oil') - 0.05:
        ov.append(('label', 'OIL (SEBUM)', gx * 3 + 90, (gy_ - 46) * 3, P['gold'], 'l'))
    if t > tw('dead') - 0.05:
        ov.append(('label', 'DEAD SKIN CELLS', fxs * 3, (fys - 52) * 3, MPAL['C']['flake'], 'c'))
    if t > tw('bacteria') - 0.05:
        ov.append(('label', 'BACTERIA', bxc * 3, (byc - 22) * 3, hx('#9ED6A0'), 'c'))
    if t > tw('pressure') - 0.05:
        ov.append(('label', 'PRESSURE', 320 * 3, 106 * 3, P['coral'], 'c'))
    return finish(img, vig), ov


def sc_bacterium(t):
    lt = t - T_S5
    cam = 700 + lt * 8
    img, vig = draw_micro('C', cam, t)
    d = ImageDraw.Draw(img)
    particles(d, t, 30, 5, MPAL['C']['parts'], vx=-4, vy=-6, cam=cam)
    if t < T_RX:
        f = eo(lin(0.12, 0.55, lt))
        bx = lerp(430, 262, f)
        by = 322 + math.sin(lt * 3) * 4
        m = mouth(t, 7)
        expr = 'talk' if us(7) <= t <= ue(7) else 'grin'
        b, a = bact_sprite(64, 28, P['teal'], t, expr, mouth=m, look=(-0.9, 0.1), seed=2)
        place(img, b, a, bx, by, rot=-4 * math.sin(lt * 2.5))
        hexpr = 'surprise' if lt < 1.0 else ('suspicious' if t < us(7) + 0.9 else 'confused')
        spr, a = hero_sprite(17, hexpr, t=t, look=(0.9, 0), tail_amp=0.5,
                             blink=1.0 if abs(lt - 2.4) < 0.05 else 0)
        place(img, spr, a, 92, 330 + math.sin(lt * 2) * 3)
        d = ImageDraw.Draw(img)
        if 0.12 < lt < 0.5:
            burst(d, 300, 322, lt - 0.12, 14, 2, [P['teal'], hx('#BFF0E6')], spd=160, life=0.35)
        if us(7) <= t <= ue(7):  # heat shimmer: 'hottest spot in town'
            for k in range(5):
                yy = 190 - ((t * 40 + k * 22) % 90)
                d.line([(220 + k * 18, yy), (224 + k * 18, yy - 6)], fill=P['orange'], width=2)
        arr = finish(img, vig)
    else:  # reaction close-up
        spr, a = hero_sprite(40, 'confused', t=t * 0.4, look=(0.7, -0.4), tail_amp=0.2, tail_len=2.6,
                             blink=1.0 if t - T_RX < 0.06 else 0)
        place(img, spr, a, 196, 330)
        d = ImageDraw.Draw(img)
        glyph(d, 268, 220, '?', 5, hx('#FFE08A'), out=hx('#3A2132'))
        arr = finish(img, vig)
    return arr, []


def sc_xs_clogged(t):
    lt = t - T_S6
    arr, lab = cross_img('clogged')
    img = Image.fromarray(arr.copy())
    d = ImageDraw.Draw(img)
    cx = XS['cx']
    ty = follicle_entry_y('clogged')
    # blinking outline around the plug
    if int(lt * 4) % 2 == 0 and t > ws(8, 'clogged') - 0.1:
        d.rectangle([cx - 15, ty - 2, cx + 15, ty + 80], outline=hx('#FFE08A'))
    # oil droplets drifting from the gland into the canal
    for k in range(4):
        g = (lt * 0.6 + k * 0.25) % 1
        px = lerp(XS['cx'] - 30, cx - 4, g)
        py = lerp(255, ty + 40, g)
        d.rectangle([px, py, px + 1, py + 1], fill=hx('#F6DC98'))
    ov = [('tag', 'ACNE-TYPE CLOGGED FOLLICLE', 26 * 3, 98 * 3, hx('#7FA8C9'), 'l')]
    if t > ws(8, 'follicle') - 0.1:
        ov.append(('label', 'HAIR FOLLICLE', (cx + 62) * 3, 330 * 3, hx('#FFE08A'), 'c'))
    if t > ws(8, 'oil', 0) - 0.1:
        ov.append(('label', 'OIL', (cx - 60) * 3, (ty + 6) * 3, hx('#F6DC98'), 'c'))
    if t > ws(8, 'dead') - 0.1:
        ov.append(('label', 'DEAD SKIN', (cx + 62) * 3, (ty + 30) * 3, hx('#EADBC4'), 'c'))
    if t > us(8) + 0.35:
        ov.append(('note', 'Butt bumps may also be folliculitis.', 0, 0, None, None))
    return np.array(img), ov


def wbc_scene_common(t, cam, key='D', squeeze=0.0, wobble=0.0):
    img, vig = draw_micro(key, cam, t, squeeze=squeeze, wobble=wobble)
    d = ImageDraw.Draw(img)
    particles(d, t, 40, 6, MPAL[key]['parts'], vx=-12, vy=-5, cam=cam)
    return img, vig


def sc_immune(t):
    lt = t - T_S7
    ov = []
    cam = 1500 + lt * 30
    img, vig = wbc_scene_common(t, cam)
    d = ImageDraw.Draw(img)
    # bacteria multiplying (binary fission)
    split_t = ws(9, 'multiply') - 0.1
    for k in range(4):
        bx0 = 200 + (k % 2) * 90 - (k // 2) * 40
        by0 = 210 + k * 70
        g = lin(split_t + k * 0.12, split_t + 0.6 + k * 0.12, t)
        col = P['moss'] if k % 2 else P['teal']
        expr = 'grin' if t < T_WBC + 0.2 else 'scared'
        look = (-1, 0) if t > T_WBC else (0, 0)
        if g < 1:
            b, a = bact_sprite(14 + 12 * g, 7, col, t, expr, seed=k, look=look)
            place(img, b, a, bx0, by0)
            if g > 0.5:
                d.line([(bx0, by0 - 6), (bx0, by0 + 6)], fill=mul(col, 0.4))
        else:
            for sgn in (-1, 1):
                off = 13 + 6 * eo(lin(0, 0.4, t - split_t - 0.6 - k * 0.12))
                b, a = bact_sprite(12, 7, col, t, expr, seed=k * 2 + sgn, look=look)
                place(img, b, a, bx0 + sgn * off, by0 + sgn * 3)
    # white blood cells arrive (scale contrast vs. tiny hero)
    if t > T_WBC:
        g = eo(lin(T_WBC, T_WBC + 0.9, t))
        w1, a1 = wbc_sprite(68, t, seed=1, reach=(0.0, 0.35 * g), look=(1, 0), expr='focused')
        place(img, w1, a1, lerp(-90, 40, g), 250)
        g2 = eo(lin(T_WBC + 0.5, T_WBC + 1.4, t))
        w2, a2 = wbc_sprite(56, t + 3, seed=4, reach=(0.6, 0.3 * g2), look=(1, 0.6), expr='focused')
        place(img, w2, a2, lerp(-80, 60, g2), lerp(560, 460, g2))
        if g < 1:
            burst(d, 40, 250, t - T_WBC - 0.1, 12, 9, [P['ice'], P['pearl2']], spd=120, life=0.5)
    # hero dodging
    dodge = math.sin(lt * 3.4) * 40 if t > T_WBC else 0
    hx_ = 300 - (6 if t < T_WBC else 0)
    spr, a = hero_sprite(10, 'panic' if t > T_WBC else 'nervous', t=t * 1.5, look=(-0.9, 0), tail_amp=1.2)
    place(img, spr, a, hx_, 330 + dodge, flip=True)
    if t > ws(9, 'white') - 0.08:
        ov.append(('label', 'WHITE BLOOD CELLS', 140 * 3, 160 * 3, P['ice'], 'c'))
    return finish(img, vig), ov


def sc_battle(t):
    lt = t - T_S8
    cam = 1620 + lt * 40
    img, vig = wbc_scene_common(t, cam)
    d = ImageDraw.Draw(img)
    # engulfing (phagocytosis): bacterium drawn inside WBC, shrinking
    g = lin(0.1, 1.0, lt)
    w1, a1 = wbc_sprite(76, t, seed=2, reach=(0.0, 0.45 * (1 - g)), look=(0.6, 0.2), expr='focused')
    place(img, w1, a1, 120, 290)
    bscale = 1 - 0.6 * g
    b, a = bact_sprite(14 * bscale + 2, 7 * bscale + 1, mix(P['moss'], WBC_CEN, 0.5 * g), t, 'scared', seed=3)
    place(img, b, a, lerp(205, 150, eo(g)), 284)
    if g > 0.6:
        burst(d, 150, 284, lt - 0.6, 10, 12, [P['ice'], WBC_NUC], spd=60, life=0.5)
    w2, a2 = wbc_sprite(50, t + 1, seed=6, reach=(3.4, 0.3), look=(-1, 0))
    place(img, w2, a2, 300, 470)
    for k in range(3):
        b, a = bact_sprite(12, 6, P['teal'] if k % 2 else P['moss'], t, 'panic', seed=k + 7, look=(1, -0.3))
        place(img, b, a, 270 + k * 22 + lt * 50, 180 + k * 26 + math.sin(t * 9 + k) * 3)
    # hero zig-zag dodge (arcade)
    zz = abs(((lt * 2.2) % 2) - 1) * 2 - 1
    spr, a = hero_sprite(10, 'panic', t=t * 1.6, look=(0.9, zz * 0.5), tail_amp=1.3)
    place(img, spr, a, 250 + zz * 10, 360 + zz * 46)
    d = ImageDraw.Draw(img)
    for k in range(6):  # dodge motion ghosts
        d.point((250 + zz * 10 - 22 - k * 3, 360 + zz * 46 + k * (-zz) * 3), fill=P['pearl2'])
    return finish(img, vig), []


def sc_xs_inflamed(t, mode_label=True):
    lt = t - T_S8B
    arr, lab = cross_img('inflamed')
    img = Image.fromarray(arr.copy())
    d = ImageDraw.Draw(img)
    cx = XS['cx']
    # throbbing redness ring
    rr = 70 + 6 * math.sin(lt * 7)
    d.ellipse([cx - rr * 1.3, 250 - rr, cx + rr * 1.3, 250 + rr], outline=P['bcrimson'])
    ov = [('tag', 'SKIN CROSS-SECTION', 26 * 3, 98 * 3, hx('#7FA8C9'), 'l')]
    if mode_label:
        if t > ws(10, 'swelling') - 0.05:
            ov.append(('label', 'INFLAMMATION', lab['inflam'][0] * 3 + 20, (lab['inflam'][1] + 64) * 3, hx('#FF8E8A'), 'c'))
        if t > ws(10, 'redness') - 0.05:
            ov.append(('label', 'WHITE BLOOD CELLS', (lab['wbc'][0] + 10) * 3, (lab['wbc'][1] + 96) * 3, P['ice'], 'c'))
        if t > ws(10, 'pus') - 0.05:
            ov.append(('label', 'PUS', (lab['pus'][0] + 40) * 3, (lab['pus'][1] - 22) * 3, P['gold'], 'c'))
    return np.array(img), ov


def sc_nervous(t):
    lt = t - T_S9
    cam = 1820 + lt * 6
    img, vig = wbc_scene_common(t, cam)
    d = ImageDraw.Draw(img)
    # crowded background: wobbling WBCs and bacteria
    w1, a1 = wbc_sprite(60, t, seed=3, look=(0.5, 0.3))
    place(img, w1, a1, 40, 170)
    w2, a2 = wbc_sprite(50, t + 2, seed=8, look=(-0.6, -0.4))
    place(img, w2, a2, 330, 480)
    # the grinning bacterium on the right
    b, a = bact_sprite(50, 22, P['teal'], t, 'grin', look=(-1, 0), seed=2)
    place(img, b, a, 292, 300 + math.sin(t * 2) * 3)
    m = mouth(t, 12)
    if t < us(12):
        look = [(-1, 0), (1, -0.3), (-0.6, 0.6), (1, 0.4)][int(lt * 3.2) % 4]
        expr = 'nervous'
        hxp = 130
    else:
        look = (0.8, 0)
        expr = 'nervous'
        hxp = 130 - eo(lin(us(12), ue(12), t)) * 40
    spr, a = hero_sprite(22, expr, mouth=m, t=t * 0.7, look=look, tail_amp=0.5)
    place(img, spr, a, hxp + math.sin(t * 7) * (1.5 if t > us(12) else 0), 318)
    d = ImageDraw.Draw(img)
    dark = 1.0 - 0.45 * ss(T_DARK, T_S10, t)
    return finish(img, vig, dark=dark), []


def sc_shaking(t):
    lt = t - T_S10
    ov = []
    cam = 1900 + lt * 10
    wob = 0.4 + 0.6 * ss(0, 2.5, lt)
    img, vig = draw_micro('E', cam, t, wobble=wob, squeeze=0.04 * math.sin(t * 9) * wob)
    d = ImageDraw.Draw(img)
    particles(d, t, 60, 7, MPAL['E']['parts'], vx=-30 * math.sin(t * 3), vy=40, cam=cam, speed=1.2)
    if t < T_SCREAM - 0.35:
        # bacteria panic, hero loses balance
        for k in range(4):
            b, a = bact_sprite(14, 7, P['teal'] if k % 2 else P['moss'], t, 'panic', seed=k, look=(math.sin(t * 8 + k), -0.5))
            place(img, b, a, 60 + k * 80 + math.sin(t * 13 + k) * 6, 200 + (k % 2) * 220 + math.cos(t * 11 + k) * 6)
        spr, a = hero_sprite(16, 'fear' if lt < 1.0 else 'panic', t=t * 1.4, look=(math.sin(t * 6), -0.6), tail_amp=1.4)
        place(img, spr, a, 180 + math.sin(t * 5) * 12, 320 + math.sin(t * 7) * 8, rot=28 * math.sin(t * 4.4))
    else:
        # close-up: the bacterium screams
        m = mouth(t, 14, from_t=T_SCREAM)
        b, a = bact_sprite(70, 36, P['teal'], t, 'scream' if t > T_SCREAM - 0.05 else 'panic', mouth=m, look=(0, -0.8), seed=2)
        place(img, b, a, 180 + math.sin(t * 40) * 2, 330)
    # giant shadow sweeping down from above
    arr = finish(img, vig)
    sh = ss(0.6, 3.2, lt)
    yy = np.arange(H)[:, None]
    shadow = np.clip(1 - sh * 0.55 * np.clip((sh * 760 - yy) / 260, 0, 1), 0.5, 1)
    q = np.floor(shadow * 6 + bayer(H, W)) / 6
    arr = (arr.astype(np.float32) * np.clip(q, 0.45, 1)[..., None]).astype(np.uint8)
    if t > T_SCREAM - 0.1:
        # hazard stripes banner (environmental warning)
        im2 = Image.fromarray(arr)
        d2 = ImageDraw.Draw(im2)
        on = int((t - T_SCREAM) * 3) % 2 == 0
        if on:
            d2.rectangle([0, 132, W, 164], fill=hx('#1A1210'))
            for k in range(-2, 26):
                x = k * 16 + (t * 40) % 16
                d2.polygon([(x, 134), (x + 8, 134), (x + 2, 162), (x - 6, 162)], fill=hx('#F0B83E'))
            d2.rectangle([0, 140, W, 156], fill=hx('#1A1210'))
        arr = np.array(im2)
        if on:
            ov.append(('warn', 'PRESSURE INCOMING!', 180 * 3, 148 * 3, hx('#FF5A4E'), 'c'))
    return arr, ov


def sc_finger(t):
    """external view: a giant finger presses from above (stylised, no technique)"""
    lt = t - T_S11
    img = Image.new('RGB', (W, H))
    gy = 520
    press = ss(T_CONTACT - T_S11, T_CONTACT - T_S11 + 0.35, lt)
    cx = 180

    def mnd(base):
        draw_mound(base, cx, gy, 150, 150, t, press=press, hair=True)

    draw_skin(img, 600, gy, t, far=True, sky=1, mound=mnd, hair_skip=(6, 7, 8, 9, 10))
    d = ImageDraw.Draw(img)
    topy = gy - 150 * (1 - 0.18 * press) + 4
    fy = lerp(-260, topy - 8, ss(0, T_CONTACT - T_S11, lt))
    # shadow on the bump
    sha = ss(0.0, T_CONTACT - T_S11, lt)
    arr0 = np.array(img).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    m = (((xx - cx) / 120.0) ** 2 + ((yy - topy - 40) / 90.0) ** 2) < 1
    arr0[m] *= (1 - 0.35 * sha)
    img = Image.fromarray(arr0.astype(np.uint8))
    d = ImageDraw.Draw(img)
    # the finger (pixel art, side view, tip down)
    FO, FS, FM, FL = hx('#5C3A30'), hx('#B97C65'), P['peach'], hx('#F2C3A6')
    fw = 64
    d.rounded_rectangle([cx - fw - 2, fy - 520, cx + fw + 2, fy + 2], radius=fw, fill=FO)
    d.rounded_rectangle([cx - fw, fy - 520, cx + fw, fy], radius=fw - 2, fill=FS)
    d.rounded_rectangle([cx - fw + 8, fy - 520, cx + fw - 22, fy - 10], radius=fw - 12, fill=FM)
    d.rounded_rectangle([cx - fw + 16, fy - 520, cx - fw + 30, fy - 40], radius=6, fill=FL)
    # nail (finger seen from the back-side)
    d.rounded_rectangle([cx - 30, fy - 120, cx + 34, fy - 24], radius=22, fill=hx('#C98B86'))
    d.rounded_rectangle([cx - 27, fy - 117, cx + 31, fy - 28], radius=20, fill=hx('#F3D2CB'))
    d.rounded_rectangle([cx - 22, fy - 112, cx - 6, fy - 60], radius=6, fill=hx('#FFF1EC'))
    for k in range(5):  # knuckle wrinkles
        d.arc([cx - 40, fy - 220 - k * 9, cx + 40, fy - 200 - k * 9], 200, 340, fill=FS)
    if lt > T_CONTACT - T_S11:
        burst(d, cx - 70, topy + 6, lt - (T_CONTACT - T_S11), 8, 3, [P['wwhite'], P['coral']], spd=120, life=0.4)
        burst(d, cx + 70, topy + 6, lt - (T_CONTACT - T_S11), 8, 4, [P['wwhite'], P['coral']], spd=120, life=0.4)
    return finish(img, vignette(0.3)), []


def sc_compress(t):
    lt = t - T_S11B
    sq = 0.10 + 0.55 * ss(0, T_CU - T_S11B + 0.4, lt) + 0.03 * math.sin(t * 30)
    cam = 2100 + lt * 4
    img, vig = draw_micro('E', cam, t, squeeze=min(sq, 0.62), wobble=0.6)
    d = ImageDraw.Draw(img)
    particles(d, t, 70, 8, MPAL['E']['parts'], vx=-50, vy=0, cam=cam, speed=1.5)
    if t < T_CU:
        for k in range(3):
            b, a = bact_sprite(14, 7, P['teal'], t, 'panic', seed=k, squash=0.75)
            place(img, b, a, 60 + k * 110, 320 + math.sin(t * 20 + k) * 4)
        spr, a = hero_sprite(12, 'panic', t=t * 2, look=(0, -1), tail_amp=1.4, squash=(1.1, 0.85))
        place(img, spr, a, 190, 322 + math.sin(t * 25) * 2)
        flick = 1.0 - 0.2 * (int(t * 12) % 2)
        return finish(img, vig, dark=flick, tint=(P['orange'], 0.10)), []
    # close-up: OH, COME ON!
    m = mouth(t, 16)
    spr, a = hero_sprite(44, 'frustrated', mouth=max(m, 0.2 if t < ue(16) else 0), t=t * 0.3, look=(0, 0.3),
                         tail_amp=0.3, tail_len=2.2, squash=(1.06, 0.92))
    place(img, spr, a, 196 + math.sin(t * 50) * 1.5, 330)
    return finish(img, vig, tint=(P['orange'], 0.08)), []


def sc_blast(t):
    ov = []
    if t < T_S12B + 0.35:
        lt = t - T_S12
        img, vig = draw_micro('E', 2200 + lt * 30, t, camy=(lt * 900) % H, walls=True, wobble=0.5,
                              squeeze=0.25 * (1 - lin(0, 0.5, lt)))
        d = ImageDraw.Draw(img)
        # rising stream of abstract pixel particles (stylised pressure release)
        for k in range(140):
            sp = 300 + hr(k, 1) * 500
            x = 180 + (hr(k, 2) - 0.5) * 300 * (0.4 + 0.6 * hr(k, 5)) + math.sin(t * 6 + k) * 6
            y = H - ((t * sp + hr(k, 3) * 900) % (H + 40))
            c = MPAL['E']['parts'][k % 3]
            s = 1 + (k % 4 == 0) + (k % 9 == 0)
            d.rectangle([x, y, x + s - 1, y + s * 2], fill=c)
        for k in range(6):  # debris flakes
            y = H - ((t * 420 + k * 130) % (H + 60))
            x = 40 + k * 55 + math.sin(t * 3 + k) * 10
            d.polygon([(x - 10, y), (x + 8, y - 4), (x + 10, y + 3), (x - 8, y + 5)], fill=MPAL['E']['flake'])
        spr, a = hero_sprite(16, 'panic', mouth=0.7, t=t * 2, look=(0, -1), tail_amp=1.5)
        place(img, spr, a, 180 + math.sin(t * 9) * 26, 330 + math.cos(t * 7) * 18, rot=(t * 720) % 360)
        return finish(img, vig), ov
    if t < T_S12C + 0.15:  # reverse anatomical zoom (micro -> cross-section)
        lt = t - (T_S12B + 0.35)
        arr, lab = cross_img('inflamed')
        img = Image.fromarray(arr.copy())
        d = ImageDraw.Draw(img)
        cx = XS['cx']
        ty = follicle_entry_y('inflamed')
        dur = (T_S12C + 0.15) - (T_S12B + 0.35)
        g = lin(0, dur, lt)
        hy = lerp(ty + 40, ty - 120, eo(g))
        for k in range(30):
            a_ = -math.pi / 2 + (hr(k, 1) - 0.5) * 1.6
            v = 60 + hr(k, 2) * 160
            px = cx + math.cos(a_) * v * lt * 1.4
            py = ty + math.sin(a_) * v * lt * 1.4
            d.rectangle([px, py, px + 1, py + 1], fill=[P['orange'], P['wwhite'], P['bcrimson']][k % 3])
        spr, a = hero_sprite(4, 'panic', t=t, tail_len=3, extras=False)
        place(img, spr, a, cx, hy, rot=(t * 900) % 360)
        arr = np.array(img)
        z = 1 + 7 * (1 - eo(lin(0, dur * 0.7, lt)))
        arr = crash_zoom(arr, cx, ty + 50, z)
        ov.append(('tag', 'SKIN CROSS-SECTION', 26 * 3, 98 * 3, hx('#7FA8C9'), 'l'))
        return arr, ov
    # SCALE 02 — external: hero launched out in a comedic arc
    lt = t - (T_S12C + 0.15)
    img = Image.new('RGB', (W, H))
    gy = 520
    cx = 90

    def mnd(base):
        draw_mound(base, cx, gy, 110, 105, t, hair=True)

    draw_skin(img, 640, gy, t, far=True, sky=0, mound=mnd, hair_skip=(6, 7, 8, 9))
    d = ImageDraw.Draw(img)
    topy = gy - 105 + 4
    # cartoon "POP" star burst (abstract, non-graphic)
    if lt < 0.7:
        s = eo(lin(0, 0.2, lt)) * (1 - lin(0.45, 0.7, lt))
        star(d, cx, topy - 6, 46 * s, 20 * s, 9, P['orange'], out=P['bcrimson'], rot=lt * 2)
        star(d, cx, topy - 6, 28 * s, 12 * s, 9, P['wwhite'], rot=lt * 2 + 0.3)
        burst(d, cx, topy - 6, lt, 40, 11, [P['orange'], P['wwhite'], P['bcrimson'], P['gold']], spd=220, life=0.7, size=3, grav=200)
    fl = T_LAND - (T_S12C + 0.15)
    g = lin(0, fl, lt)
    hx_ = lerp(cx, 300, g)
    hy_ = lerp(topy - 10, gy - 12, g) - math.sin(g * math.pi) * 230
    for k in range(1, 16):  # arc trail
        gg = max(0, g - k * 0.03)
        px = lerp(cx, 300, gg)
        py = lerp(topy - 10, gy - 12, gg) - math.sin(gg * math.pi) * 230
        d.rectangle([px, py, px + 1, py + 1], fill=P['wwhite'] if k % 2 else P['orange'])
    if g < 1:
        spr, a = hero_sprite(11, 'panic', mouth=0.7, t=t * 2, tail_amp=1.4)
        place(img, spr, a, hx_, hy_, rot=-(lt * 800) % 360)
    else:
        lt2 = lt - fl
        burst(d, 300, gy - 4, lt2, 16, 13, [hx('#FBDCC6'), hx('#E9B394')], spd=90, life=0.4, grav=200)
        spr, a = hero_sprite(11, 'exhausted', t=0, tail_amp=0.1, squash=(1.2, 0.8))
        place(img, spr, a, 300 + 14 * eo(lin(0, 0.3, lt2)), gy - 9)
    return finish(img, vignette(0.25)), ov


def sc_end(t):
    lt = t - T_S13
    img = Image.new('RGB', (W, H))
    gy = 480

    def mnd(base):
        draw_mound(base, 30, gy, 120, 115, t, hair=True)

    draw_skin(img, 700, gy, t, hair_scale=1.3, far=True, mound=mnd, hair_skip=(6, 7, 8, 9))
    d = ImageDraw.Draw(img)
    breath = math.sin(lt * 3) * 0.04
    spr, a = hero_sprite(22, 'exhausted', t=lt * 0.2, look=(0, 0), tail_amp=0.15, tail_len=3.6,
                         squash=(1.18 + breath, 0.80 - breath), blink=0.0)
    place(img, spr, a, 210, gy - 16)
    d = ImageDraw.Draw(img)
    # dizzy stars circling
    for k in range(3):
        a_ = lt * 4 + k * 2.09
        star(d, 222 + math.cos(a_) * 30, 432 + math.sin(a_) * 8, 4, 2, 5, hx('#FFE08A'), out=hx('#7A4F2A'))
    # match-cut seed: the airborne streaks of the opening return in the last beat
    if t > END - 0.35:
        h_streaks(d, t, hx('#FFF6EC'), n=int(30 * lin(END - 0.35, END, t)), speed=620)
    ov = []
    if t > ws(18, 'hiding') - 0.1:
        ov.append(('caption', "Don't squeeze pimples.", 0, 0, None, None))
    return finish(img, vignette(0.28)), ov


def render_lowres(t):
    if t < T_S1:
        arr, ov = sc_opening(t)
    elif t < T_S2:
        arr, ov = sc_weird(t)
    elif t < T_S3:
        arr, ov = sc_mountain(t)
    elif t < T_MIC:
        arr, ov = sc_entry(t)
        if t > T_XS1:
            ov.append(('note', 'Story zoom: real sperm can’t get through skin.', 0, 0, None, None))
    elif t < T_S4:
        arr, ov = sc_whoa(t)
        ov.append(('note', 'Story zoom: real sperm can’t get through skin.', 0, 0, None, None))
    elif t < T_S5:
        arr, ov = sc_greasy(t)
    elif t < T_S6:
        arr, ov = sc_bacterium(t)
    elif t < T_S7:
        arr, ov = sc_xs_clogged(t)
    elif t < T_S8:
        arr, ov = sc_immune(t)
    elif t < T_S8B:
        arr, ov = sc_battle(t)
    elif t < T_S9:
        arr, ov = sc_xs_inflamed(t)
    elif t < T_S10:
        arr, ov = sc_nervous(t)
    elif t < T_S11:
        arr, ov = sc_shaking(t)
    elif t < T_S11B:
        arr, ov = sc_finger(t)
    elif t < T_S12:
        arr, ov = sc_compress(t)
    elif t < T_S13:
        arr, ov = sc_blast(t)
    else:
        arr, ov = sc_end(t)
    dx, dy = shake_off(t)
    return apply_shake(arr, dx, dy), ov


# ================================================================== HI-RES OVERLAYS (text stays crisp)
FD = '/usr/share/fonts/opentype/inter/'
F_BRAND1 = ImageFont.truetype(FD + 'Inter-ExtraBold.otf', 62)
F_BRAND2 = ImageFont.truetype(FD + 'Inter-SemiBold.otf', 36)
F_SUB = ImageFont.truetype(FD + 'Inter-Bold.otf', 58)
F_LAB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', 34)
F_TAG = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', 28)
F_NOTE = ImageFont.truetype(FD + 'Inter-SemiBold.otf', 36)
F_CAP = ImageFont.truetype(FD + 'Inter-ExtraBold.otf', 74)
F_WARN = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', 58)
SUB_Y = int(0.79 * 1920)
_cache = {}


def text_sprite(key, fn):
    if key not in _cache:
        _cache[key] = fn()
    return _cache[key]


def mk_brand():
    im = Image.new('RGBA', (520, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for (tx, ty, s, f) in ((6, 6, 'Bio Pixel', F_BRAND1), (8, 82, 'By Boxer', F_BRAND2)):
        d.text((tx + 3, ty + 4), s, font=f, fill=(10, 8, 20, 150))
    d.text((6, 6), 'Bio Pixel', font=F_BRAND1, fill=(255, 255, 255, 255))
    d.text((8, 82), 'By Boxer', font=F_BRAND2, fill=(255, 255, 255, 235))
    return im


def wrap(text, font, maxw):
    words = text.split()
    lines = ['']
    for w_ in words:
        cand = (lines[-1] + ' ' + w_).strip()
        if font.getlength(cand) <= maxw:
            lines[-1] = cand
        else:
            lines.append(w_)
    return lines


def mk_sub(text):
    lines = wrap(text, F_SUB, 940)
    if len(lines) > 2:
        lines = [' '.join(lines[:len(lines) // 2 + 1]), ' '.join(lines[len(lines) // 2 + 1:])]
    lh = 72
    im = Image.new('RGBA', (1080, lh * len(lines) + 30), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        w_ = F_SUB.getlength(ln)
        d.text(((1080 - w_) / 2, 8 + i * lh), ln, font=F_SUB, fill=(255, 255, 255, 255),
               stroke_width=5, stroke_fill=(18, 14, 26, 255))
    return im


def mk_label(text, col, font=F_LAB, box=True):
    w_ = int(font.getlength(text))
    hgt = font.size + 22
    im = Image.new('RGBA', (w_ + 36, hgt + 6), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if box:
        d.rectangle([3, 3, w_ + 33, hgt + 3], fill=(10, 8, 18, 120))
        d.rectangle([0, 0, w_ + 30, hgt], fill=(22, 20, 36, 235), outline=col + (255,), width=3)
        # pixel notch corners
        for (x, y) in ((0, 0), (w_ + 27, 0), (0, hgt - 3), (w_ + 27, hgt - 3)):
            d.rectangle([x, y, x + 2, y + 2], fill=(0, 0, 0, 0))
    d.text((15, 9), text, font=font, fill=col + (255,))
    return im


def mk_note(text):
    w_ = int(F_NOTE.getlength(text))
    im = Image.new('RGBA', (w_ + 48, 70), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w_ + 44, 64], fill=(14, 12, 24, 205), outline=(255, 224, 138, 255), width=3)
    d.text((22, 12), text, font=F_NOTE, fill=(255, 244, 214, 255))
    return im


def mk_caption(text):
    w_ = int(F_CAP.getlength(text))
    im = Image.new('RGBA', (w_ + 90, 140), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([9, 9, w_ + 87, 137], fill=(10, 6, 16, 160))
    d.rectangle([0, 0, w_ + 78, 128], fill=(36, 29, 54, 240), outline=(240, 138, 62, 255), width=6)
    d.text((39, 22), text, font=F_CAP, fill=(255, 240, 214, 255), stroke_width=3, stroke_fill=(20, 12, 24, 255))
    return im


def mk_warn(text, col):
    w_ = int(F_WARN.getlength(text))
    im = Image.new('RGBA', (w_ + 20, 80), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((10, 6), text, font=F_WARN, fill=col + (255,), stroke_width=4, stroke_fill=(20, 10, 8, 255))
    return im


def build_chunks():
    out = []
    for u in U:
        toks = u['text'].split()
        wl = u['words']
        if len(toks) != len(wl):
            dur = (u['end'] - u['start']) / len(toks)
            wl = [dict(s=u['start'] + i * dur) for i in range(len(toks))]
        cur = []
        groups = []
        for i, tok in enumerate(toks):
            cur.append(i)
            txt = ' '.join(toks[j] for j in cur)
            brk = tok[-1] in ',.!?:' or tok.endswith('"')
            nxt = len(txt) + 1 + len(toks[i + 1]) if i + 1 < len(toks) else 999
            last = i == len(toks) - 1
            if last or (brk and len(txt) >= 18 and len(' '.join(toks[i + 1:])) >= 8) or nxt > 60:
                groups.append(list(cur))
                cur = []
        for gi, g in enumerate(groups):
            s = wl[g[0]]['s'] if gi else u['start']
            e_ = wl[groups[gi + 1][0]]['s'] if gi + 1 < len(groups) else u['end'] + 0.25
            out.append([s, e_, ' '.join(toks[j] for j in g)])
    for i in range(len(out) - 1):  # never overlap
        out[i][1] = min(out[i][1], out[i + 1][0] - 0.02)
    out[-1][1] = min(out[-1][1], END)
    return out


CHUNKS = build_chunks()


def write_srt(path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    with open(path, 'w') as f:
        for i, (s, e_, txt) in enumerate(CHUNKS):
            f.write(f"{i + 1}\n{ts(s)} --> {ts(e_)}\n{txt}\n\n")


def compose(t, subs=True):
    lr, ov = render_lowres(t)
    hrimg = Image.fromarray(np.repeat(np.repeat(lr, S, 0), S, 1))
    for o in ov:
        kind = o[0]
        if kind in ('label', 'tag'):
            _, txt, x, y, col, anc = o
            sp = text_sprite(('L', txt, col, kind), lambda: mk_label(txt, col, F_LAB if kind == 'label' else F_TAG,
                                                                       box=(kind == 'label')))
            px = x - sp.width // 2 if anc == 'c' else x
            px = int(cl(px, 24, 1080 - sp.width - 24))
            hrimg.paste(sp, (px, int(y - sp.height // 2)), sp)
        elif kind == 'note':
            sp = text_sprite(('N', o[1]), lambda: mk_note(o[1]))
            hrimg.paste(sp, ((1080 - sp.width) // 2, 1240), sp)
        elif kind == 'caption':
            sp = text_sprite(('C', o[1]), lambda: mk_caption(o[1]))
            hrimg.paste(sp, ((1080 - sp.width) // 2, 1090), sp)
        elif kind == 'warn':
            _, txt, x, y, col, anc = o
            sp = text_sprite(('W', txt), lambda: mk_warn(txt, col))
            hrimg.paste(sp, (int(x - sp.width // 2), int(y - sp.height // 2)), sp)
    br = text_sprite('brand', mk_brand)
    hrimg.paste(br, (48, 96), br)
    if subs:
        for s, e_, txt in CHUNKS:
            if s <= t < e_:
                sp = text_sprite(('S', txt), lambda: mk_sub(txt))
                hrimg.paste(sp, (0, SUB_Y - 44), sp)
                break
    return hrimg


def _frame(args):
    i, subs = args
    return compose(i / FPS, subs).tobytes()


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'still':
        t = float(sys.argv[2])
        compose(t, subs='--clean' not in sys.argv).save(sys.argv[3])
    elif cmd == 'lowres':
        t = float(sys.argv[2])
        Image.fromarray(render_lowres(t)[0]).save(sys.argv[3])
    elif cmd == 'srt':
        write_srt(sys.argv[2])
    elif cmd == 'frames':
        from multiprocessing import Pool
        subs = '--clean' not in sys.argv
        out = sys.stdout.buffer
        a0 = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 0
        with Pool(int(os.environ.get('JOBS', '4'))) as pool:
            for b in pool.imap(_frame, [(i, subs) for i in range(a0, NF)], chunksize=4):
                out.write(b)
    elif cmd == 'info':
        print('END', END, 'NF', NF)
        for k, v in sorted(globals().items()):
            if k.startswith('T_'):
                print(k, round(v, 3))
