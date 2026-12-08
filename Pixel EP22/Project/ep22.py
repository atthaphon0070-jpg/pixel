"""BioPixel by Boxer - EP.22 'The Forbidden Drink'  (BioPixel 4.4)
Director script: narration-locked timeline -> frames.
Usage:  python3 ep22.py still <t> [out.png]     |    python3 ep22.py render
"""
import json, math, os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pixlib import *
from scenes import *

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FPS = 30
NARR = os.path.join(ROOT, 'Audio_Original', 'EP22_Narration.mp3')
NARR_DUR = 47.31
END = 48.40                       # final sting tail after last word
SCALE = 3
OW, OH = W * SCALE, H * SCALE

# ------------------------------------------------------------------ narration master timeline
CUES = [  # (start, end, text, speaker)
    (0.00, 2.41, "The VIP party is getting wild!", 'N'),
    (2.72, 6.28, "Suddenly, the little swimmer flies straight into a glass of beer.", 'N'),
    (6.42, 8.29, "Whoa! Wrong glass, buddy!", 'H'),
    (8.71, 12.24, "He discovers a golden ocean filled with gigantic bubbles.", 'N'),
    (12.45, 14.91, "Finally! A five-star resort!", 'H'),
    (15.20, 17.35, "A tiny yeast cell floats past him.", 'N'),
    (17.61, 21.64, "During brewing, yeast converts sugar into alcohol and carbon dioxide.", 'N'),
    (21.85, 23.91, "So you're responsible for this party?", 'H'),
    (24.10, 25.00, "Respect!", 'H'),
    (25.28, 28.60, "Suddenly, enormous bubbles launch him across the glass.", 'N'),
    (28.94, 31.14, "Okay! Who turned on the jacuzzi?!", 'H'),
    (31.45, 34.11, "Then the entire world begins to tilt.", 'N'),
    (34.28, 35.86, "Someone is drinking the beer!", 'N'),
    (36.02, 37.97, "HEY! I HAVEN'T CHECKED OUT YET!", 'H'),
    (38.25, 41.98, "He gets swept into a gigantic mouth and disappears down the throat.", 'N'),
    (42.14, 44.69, "Seriously? Another wrong entrance?!", 'H'),
    (44.86, 47.31, "Worst VIP experience ever.", 'H'),
]


def cue_windows():
    out = []
    for i, (a, b, txt, sp) in enumerate(CUES):
        nxt = CUES[i + 1][0] if i + 1 < len(CUES) else END
        out.append((max(0.0, a - 0.05), min(nxt - 0.06, b + 0.40), txt, sp))
    return out
WINDOWS = cue_windows()

# ------------------------------------------------------------------ narration envelope (mouth sync)
def _envelope():
    raw = os.path.join(ROOT, 'Project', '.cache_narr16k.raw')
    if not os.path.exists(raw):
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', NARR, '-ac', '1', '-ar', '16000', '-f', 's16le', raw], check=True)
    x = np.fromfile(raw, dtype=np.int16).astype(np.float32) / 32768
    hop = 16000 // FPS
    n = len(x) // hop
    e = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))
    e = e / (np.percentile(e, 95) + 1e-6)
    return np.clip(e, 0, 1.2)
ENV = _envelope()


def talk(t):
    for a, b, _, sp in CUES:
        if sp == 'H' and a - 0.03 <= t <= b + 0.03:
            i = int(t * FPS)
            v = ENV[i] if i < len(ENV) else 0
            return float(clamp((v - 0.12) * 1.25, 0, 1))
    return 0.0

# ------------------------------------------------------------------ camera shake events (start, frames, amplitude px)
SHAKES = [(5.62, 6, 4), (8.70, 4, 3), (25.30, 5, 3), (27.00, 4, 2), (27.60, 4, 2), (28.30, 7, 5),
          (31.47, 9, 3), (33.55, 6, 2), (36.02, 8, 4), (37.95, 5, 3), (42.12, 4, 2)]


def shake(t):
    for s, fr, amp in SHAKES:
        k = (t - s) * FPS
        if 0 <= k < fr:
            decay = 1 - k / fr
            return (int(round(amp * decay * math.sin(k * 2.7 + s))), int(round(amp * decay * math.cos(k * 3.3 + s * 2))))
    return (0, 0)

# =====================================================================================
# SCENE A : VIP ROOM -> FLIGHT -> GLASS SURFACE  (0.00 - 8.72)
# =====================================================================================
P0, P1, P2 = (372.0, 150.0), (318.0, 300.0), (GLASS_X + 0.6 * GS, GLASS_BOT - GLASS_H * GS - 1.6 * GS)
ZK = 1.0 / GS


def droplet_pos(t):
    u = clamp((t - 2.45) / (5.62 - 2.45)) ** 1.12
    x = (1 - u) ** 2 * P0[0] + 2 * (1 - u) * u * P1[0] + u * u * P2[0]
    y = (1 - u) ** 2 * P0[1] + 2 * (1 - u) * u * P1[1] + u * u * P2[1]
    return x, y


def room_cam(t):
    if t < 8.25:
        Y = P2[1]
        cx, cy, z = keyframes(t, [(0.0, (180.0, 338.0, 1.0)), (2.6, (196.0, 380.0, 1.25)), (4.0, (240.0, 380.0, 2.2)),
                                   (5.55, (P2[0], Y - 1.0, 7.0 * ZK)), (5.75, (P2[0], Y, 8.7 * ZK)), (6.25, (P2[0], Y, 9.6 * ZK)),
                                   (8.25, (P2[0], Y + 0.2, 10.4 * ZK))])
        if 2.2 < t < 5.62:      # projectile tracking: frame droplet + glass together
            dx, dy = droplet_pos(max(t, 2.45))
            gx, gy = P2
            span_x = abs(dx - gx) + 30
            fz = min(10.4 * ZK, max(1.25, min(W * 0.8 / span_x, 320 / (abs(dy - gy) + 12))))
            fcx, fcy = (dx + gx) / 2, gy - 80 / fz
            k = ease(lin(t, 2.2, 2.6)) * (1 - ease(lin(t, 5.45, 5.62)))
            cx, cy = cx + (fcx - cx) * k, cy + (fcy - cy) * k
            z = z * (fz / z) ** k
        return Cam(cx, cy, z)
    u = lin(t, 8.25, 8.72)
    z = 10.4 * ZK * (9.0) ** (u ** 1.6)
    return Cam(P2[0], P2[1] + 0.2 + 8 * GS * u, z)


def hero_room_expr(t, tk):
    if t < 5.62:
        return E(open=1.25, mouth='o', raise_=1.0, pupil=0.75, brow=0.6)
    if t < 6.0:
        return E(spiral=True, mouth='wavy', brow=0.5)
    if t < 6.42:
        lk = math.sin((t - 6.0) * 14) * 0.9
        return E(look=(lk, 0), mouth='flat', brow=0.3, open=0.9 if (t - 6.0) % 0.4 > 0.06 else 0.1)
    if t < 7.05:
        return E(open=1.3, raise_=1.2, mouth='o', talk=tk, pupil=0.7, brow=0.8, sweat=True)
    if t < 8.30:
        return E(brow=-1.0, look=(-0.2, 0.25), mouth='frown', talk=tk, anger=t > 7.2, lid=0.1)
    return E(open=1.3, brow=1.0, mouth='wavy', sweat=True, pupil=0.6)


def scene_room_open(t):
    cam = room_cam(t)

    def hero_cb(img):
        d = ImageDraw.Draw(img)
        tk = talk(t)
        if 2.45 <= t < 5.62:
            x, y = droplet_pos(t)
            # pixel trail
            for k in range(1, 14):
                tx, ty = droplet_pos(t - k * 0.035)
                if t - k * 0.035 < 2.45:
                    break
                sx_, sy_ = cam.p(tx, ty)
                s = max(1, int(max(2.5, cam.s(1.4 * GS)) * (1 - k / 14)))
                col = PAL['white'] if k % 2 else PAL['cyan']
                d.rectangle([sx_ - s, sy_ - s, sx_ + s, sy_ + s], fill=with_a(col, 255 - k * 16))
            sx_, sy_ = cam.p(x, y)
            rs = max(9.0, cam.s(3.2 * GS))
            ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(ov).ellipse([sx_ - rs, sy_ - rs, sx_ + rs, sy_ + rs], fill=(215, 238, 255, 95), outline=(240, 250, 255, 230), width=1)
            img.alpha_composite(ov)
            vx, vy = droplet_pos(t)[0] - droplet_pos(t - 0.03)[0], droplet_pos(t)[1] - droplet_pos(t - 0.03)[1]
            ang = -math.degrees(math.atan2(vy, -vx))
            draw_hero(img, sx_, sy_, max(4.0, rs * 0.62), hero_room_expr(t, tk), phase=t * 16, angle=ang, flip=True)
            hl = max(1, int(rs * 0.25))
            ImageDraw.Draw(img).rectangle([sx_ - rs * 0.55, sy_ - rs * 0.6, sx_ - rs * 0.55 + hl, sy_ - rs * 0.6 + hl], fill=PAL['white'])
        elif t >= 5.62:
            # splash particles
            ts = t - 5.62
            if ts < 0.8:
                rng = np.random.default_rng(5)
                for k in range(34):
                    a = rng.uniform(math.pi * 1.05, math.pi * 1.95)
                    spd = rng.uniform(3, 10)
                    px_ = P2[0] + math.cos(a) * spd * ts * 1.6 * GS
                    py_ = P2[1] + (math.sin(a) * spd * ts * 1.6 + 9 * ts * ts * 2) * GS
                    r = rng.uniform(0.25, 0.7) * (1 - ts / 0.8) * GS
                    col = PAL['foam'] if k % 3 else PAL['gold']
                    cam.ell(d, px_, py_, r, r, fill=col)
                rr = (1.0 + ts * 9) * GS
                cam.ell(d, P2[0], P2[1] + 1.2 * GS, rr, rr * 0.25, outline=with_a(PAL['white'], 220 * (1 - ts / 0.8)), width=0.15 * GS)
            sink = ein(lin(t, 8.28, 8.6)) * 3.5 * GS
            bob = 0.25 * GS * math.sin(t * 5)
            x, y = P2[0] + 0.25 * GS * math.sin(t * 2.3), P2[1] - 0.6 * GS + bob + sink
            sx_, sy_ = cam.p(x, y)
            rx = cam.s(2.5 * GS)
            ang = 8 * math.sin(t * 2.0)
            if t < 6.0:
                ang = 25 * (1 - (t - 5.62) / 0.38)
            draw_hero(img, sx_, sy_, rx, hero_room_expr(t, tk), phase=t * 7, angle=ang, flip=True)
            # foam clinging in front of his lower body
            for k in range(7):
                fx = x + (-2.6 + k * 0.85) * GS
                fy = P2[1] + (1.4 + 0.25 * math.sin(k * 2 + t * 3)) * GS
                cam.ell(d, fx, fy, 0.75 * GS, 0.6 * GS, fill=hx('FFF8E2'), outline=hx('E8D49E'), width=0.12 * GS)
    img, _ = room_scene(t, cam, drink_p=0.0, hero_cb=hero_cb, show_foreground=cam.z < 2.8)
    # crash-zoom speed lines + golden flash
    if t > 8.3:
        u = lin(t, 8.3, 8.72)
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for k in range(28):
            a = k * 2 * math.pi / 28 + 0.3
            r0 = 60 + 220 * (1 - u)
            od.line([(180 + math.cos(a) * r0, 320 + math.sin(a) * r0), (180 + math.cos(a) * (r0 + 120), 320 + math.sin(a) * (r0 + 120))], fill=with_a(PAL['champ'], 200), width=2)
        od.rectangle([0, 0, W, H], fill=with_a(PAL['gold'], 255 * ein(u)))
        img.alpha_composite(ov)
    return img

# =====================================================================================
# SCENE B-G : GOLDEN OCEAN (8.72 - 34.25)
# =====================================================================================
STAR_T = [13.42, 13.56, 13.70, 13.84, 13.98]


def scene_ocean(t):
    tk = talk(t)
    # ---------- parameters for the world
    cam_y = keyframes(t, [(8.72, -40.0), (10.8, 180.0), (15.0, 230.0), (21.75, 260.0), (25.25, 280.0), (26.7, 60.0),
                          (28.6, -10.0), (31.35, 0.0), (32.5, -60.0), (34.25, -80.0)])
    tilt = keyframes(t, [(31.35, 0.0), (33.3, 30.0), (33.8, 26.0), (34.25, 33.0)]) if t > 31.35 else 0.0
    big = keyframes(t, [(8.72, 0.0), (22.0, 0.0), (24.8, 0.6), (25.3, 1.0), (31.0, 1.0), (34.25, 1.3)])
    speed = keyframes(t, [(8.72, 1.0), (25.0, 1.0), (25.5, 2.6), (31.0, 2.6), (32.0, 3.5)])
    flow = (keyframes(t, [(31.35, 0.0), (33.0, 2.5)]) if t > 31.35 else 0.0, 0.0)
    wall = None
    if 27.2 < t < 31.35:
        wall = keyframes(t, [(27.2, 380.0), (28.2, 318.0), (29.6, 318.0), (30.4, 390.0)])
    swirl = None
    if 29.6 < t < 31.6:
        swirl = (180, 320, ease(lin(t, 29.6, 30.0)) * (1 - ease(lin(t, 31.2, 31.6))))
    wave = keyframes(t, [(31.35, 0.0), (33.0, 0.6)]) if t > 31.35 else 0.0
    img = ocean_scene(t, cam_y=cam_y, tilt=tilt, flow=flow, speed=speed, wall_x=wall, wave=wave, big=big, swirl=swirl)
    d = ImageDraw.Draw(img)
    phase = t * 6.0
    yeast = None
    # ---------- B: arrival + reveal + five-star resort
    if t < 15.0:
        if t < 9.6:
            u = eout(lin(t, 8.72, 9.6))
            x, y = 180, -30 + u * 300
            ang = 300 * (1 - u)
            e = E(open=1.2, mouth='o', raise_=1, pupil=0.7)
            # entry bubble trail
            for k in range(8):
                bubble(d, x + 8 * math.sin(k * 1.7 + t * 6), y - 20 - k * 16, 2 + k % 3)
        else:
            x, y = 180 + 6 * math.sin(t * 0.9), 270 + 5 * math.sin(t * 1.6)
            ang = 0
            if t < 10.6:
                e = E(open=1.2, raise_=0.8, mouth='o', look=(math.sin((t - 9.6) * 5) * 0.9, -0.4), pupil=0.85)
            elif t < 12.45:
                e = E(open=1.15, raise_=0.6, mouth='grin', look=(math.sin((t - 10.6) * 2.6) * 0.8, -0.5), blush=False)
            else:
                # relaxed float on his back, smug
                k = ease(lin(t, 12.45, 12.8))
                ang = 22 * k + 3 * math.sin(t * 2)
                e = E(lid=0.38 * k, mouth='grin', talk=tk, brow=-0.15, look=(0.2, -0.3), blush=t > 13.4)
                if t > 14.9:
                    e = E(lid=0.5, mouth='smirk', brow1=0.4, brow2=-0.2, look=(0.4, -0.2))
        draw_hero(img, x, y, 19, e, phase=phase * 0.6, angle=ang)
        if t > 12.45:
            d = ImageDraw.Draw(img)
            for i, st in enumerate(STAR_T):
                s = back_out(lin(t, st, st + 0.22)) * (1 - ease(lin(t, 15.1, 15.4)))
                if s > 0.05:
                    a = math.radians(-150 + i * 30)
                    sx_, sy_ = x + 8 + math.cos(a) * 44, y - 6 + math.sin(a) * 40
                    draw_star(d, sx_, sy_ + math.sin(t * 5 + i) * 1.5, 7 * s, hx('FFE45C'), outline=hx('8A4A00'))
                    if i == 4 and s > 0.9 and t < 14.9:
                        ptext(d, (x + 8, y - 64), "5-STAR RESORT", 9, PAL['white'], anchor='mm', outline=hx('8A4A00'))
        # foreshadowing hazard: bubbles gathering behind him
        if t > 12.0:
            k = ease(lin(t, 12.0, 15.0))
            for i in range(3):
                bubble(d, 70 + i * 30, 480 - k * 60 - i * 14 + 4 * math.sin(t * 3 + i), 9 + i * 3)
        if t < 9.0:
            ov = Image.new('RGBA', (W, H), with_a(PAL['champ'], 230 * (1 - lin(t, 8.72, 9.0))))
            img.alpha_composite(ov)
        return img
    # ---------- C: yeast arrives
    if t < 17.6:
        yx = keyframes(t, [(15.0, 430.0), (16.6, 262.0), (17.6, 248.0)], f=eout)
        yy = 300 + 8 * math.sin(t * 1.4)
        hx_ = keyframes(t, [(15.0, 180.0), (16.4, 180.0), (17.6, 150.0)])
        hy_ = keyframes(t, [(15.0, 270.0), (17.6, 330.0)])
        lk = (0.9, 0.1) if t > 15.3 else (0.0, -0.3)
        e = E(look=lk, raise_=0.9 if t > 15.6 else 0.2, open=1.1, mouth='o' if t > 15.6 else 'smile', brow1=0.7 if t > 16.2 else None)
        draw_hero(img, hx_, hy_, 19, e, phase=phase * 0.6, angle=4 * math.sin(t))
        draw_yeast(img, yx, yy, 24, 'confused' if t > 16.4 else 'neutral', look=(-1, 0), angle=6 * math.sin(t * 1.2))
        return img
    # ---------- D: science
    if t < 21.75:
        hx_, hy_ = 116 + 4 * math.sin(t), 380 + 4 * math.sin(t * 1.5)
        e = E(look=(0.3, -0.85), raise_=0.8, open=1.15, mouth='o' if t < 19.8 else 'smile', pupil=0.9)
        draw_hero(img, hx_, hy_, 17, e, phase=phase * 0.5, angle=-6)
        yx, yy = 258, 384 + 5 * math.sin(t * 1.3)
        draw_yeast(img, yx, yy, 22, 'happy' if t > 18.5 else 'neutral', look=(-0.5, -0.5), angle=4 * math.sin(t * 2))
        # small CO2 bubbles leaving the yeast as illustration
        for k in range(5):
            by = yy - 30 - ((t * 30 + k * 17) % 90)
            bubble(d, yx + 10 * math.sin(t * 2 + k), by, 2 + k % 3)
        science_panel(img, t, 17.61, dict(sugar=18.10, yeast=18.55, alcohol=19.85, co2=20.60, out=21.55))
        return img
    # ---------- E: two-shot  "responsible for this party? ... Respect!"
    if t < 25.25:
        hx_, hy_ = 112, 330 + 4 * math.sin(t * 1.4)
        yx, yy = 262, 330 + 5 * math.sin(t * 1.2)
        ang = 0
        if t < 24.05:
            e = E(look=(0.85, 0.0), brow1=0.7, brow2=-0.45, lid=0.25, mouth='smirk', talk=tk)
        else:
            nod = math.sin(lin(t, 24.05, 24.7) * math.pi * 2) * (1 - lin(t, 24.6, 25.0))
            ang = -14 * nod
            e = E(happy_eyes=t < 24.75, mouth='grin', talk=tk, brow=-0.2)
            if t > 24.85:
                e = E(open=1.3, raise_=1.2, mouth='o', look=(-0.6, 0.8), pupil=0.65, sweat=True)
        draw_hero(img, hx_, hy_, 24, e, phase=phase * 0.7, angle=ang)
        draw_yeast(img, yx, yy, 32, 'awkward', look=(-0.2, 0.9) if t < 24.0 else (-1, 0), angle=3 * math.sin(t * 2))
        if 24.1 < t < 24.9:
            k = lin(t, 24.1, 24.9)
            for i in range(4):
                a = i * 1.57 + k * 2
                draw_star(d, hx_ + 20 + math.cos(a) * 34, hy_ - 30 + math.sin(a) * 12, 3 * (1 - k) + 1, PAL['white'])
        return img
    # ---------- F: bubble disaster
    if t < 31.35:
        hx_, hy_, ang = 180, 300, 0
        e = E(open=1.3, mouth='o', raise_=1.2, pupil=0.6, sweat=True, brow=0.8)
        if t < 26.7:
            # giant bubble rising beneath
            bu = eout(lin(t, 25.28, 26.0))
            by = 760 - bu * 420 - lin(t, 26.0, 26.7) * 60
            bubble(d, 150, by, 60, a_fill=55, a_line=240)
            hx_ = 150 + 3 * math.sin(t * 9)
            hy_ = min(330, by - 74)
            ang = 10 * math.sin(t * 7)
            yu = lin(t, 25.3, 26.3)
            if yu < 1:
                draw_yeast(img, 262 + yu * 180, 330 - yu * 120, 30, 'shock', angle=yu * 400)
        elif t < 28.25:
            u = lin(t, 26.7, 28.25)
            hx_ = 150 + u * 145
            hy_ = 256 + 50 * abs(math.sin(u * math.pi * 2.0))
            ang = -u * 540
            e = E(open=1.25, mouth='wavy', brow=1.0, pupil=0.55, sweat=True, look=(math.sin(t * 20), 0))
            for tb in (27.0, 27.6):
                k = lin(t, tb, tb + 0.3)
                if 0 < k < 1:
                    for j in range(8):
                        a = j * 0.785
                        d.rectangle([hx_ + math.cos(a) * 26 * (0.5 + k), hy_ + math.sin(a) * 26 * (0.5 + k), hx_ + math.cos(a) * 26 * (0.5 + k) + 2, hy_ + math.sin(a) * 26 * (0.5 + k) + 2], fill=PAL['foam'])
        elif t < 29.65:
            # splat on the glass wall then slide
            k = lin(t, 28.25, 29.65)
            hx_ = 296
            hy_ = 300 + 70 * ein(k)
            sq = 1 - 0.35 * (1 - ease(lin(t, 28.3, 28.7)))
            e = E(open=1.25, brow=1.0, mouth='open', talk=max(tk, 0.3), sweat=True, pupil=0.55, sx=sq, sy=2 - sq, look=(-0.6, 0)) if t > 28.85 else E(spiral=True, mouth='wavy', sx=sq, sy=2 - sq)
            ang = 0
            draw_hero(img, hx_, hy_, 24, e, phase=t * 14, angle=ang, flip=True)
            return img
        else:
            # jacuzzi spin
            a = (t - 29.65) * 4.2
            r = 70 * (1 - 0.3 * lin(t, 30.8, 31.35))
            hx_ = 180 + math.cos(a) * r
            hy_ = 320 + math.sin(a) * r * 0.75
            ang = -math.degrees(a) - 90
            e = E(lid=0.25, brow1=0.8, brow2=-0.5, mouth='open', talk=max(tk, 0.2), look=(0.0, 0.0))
            draw_hero(img, hx_, hy_, 24, e, phase=t * 14, angle=ang * 0.25)
            return img
        draw_hero(img, hx_, hy_, 24, e, phase=t * 14, angle=ang)
        return img
    # ---------- G: the world tilts
    hx_ = 180 - 20 * lin(t, 31.35, 34.25) + 6 * math.sin(t * 3)
    hy_ = 320 + 8 * math.sin(t * 2.2)
    e = E(open=1.25, brow=1.0, mouth='wavy', sweat=True, pupil=0.55, look=(0.9, -0.5))
    if t < 31.9:
        e = E(open=1.1, raise_=0.6, mouth='flat', look=(math.sin(t * 9) * 0.9, -0.2), lid=0.0)
    draw_hero(img, hx_, hy_, 22, e, phase=t * 22, angle=-12, flip=False)
    return img

# =====================================================================================
# SCENE H : REVERSE CRASH ZOOM  -> adult guest lifts the glass (34.25 - 36.02)
# =====================================================================================
def glass_pose(p):
    x, seat_y = 287.0, 452.0
    rest = (GLASS_X, GLASS_BOT)
    hold = (x - 30, seat_y - 32)
    return rest, hold


def scene_reveal(t):
    p = keyframes(t, [(34.25, 0.40), (35.3, 0.72), (36.02, 0.92)])
    u = eout(lin(t, 34.25, 35.25))
    # glass centre at drink_p ~ 0.4 (approx, near hold position)
    gbx, gby = drink_pose(0.4)['gpos']
    gx, gy = gbx, gby - 10 * GS
    z = 13 * ZK * (1.35 / (13 * ZK)) ** u
    cx = gx + (232 - gx) * u
    cy = gy + (392 - gy) * u
    cam = Cam(cx, cy, z)
    img, st = room_scene(t, cam, drink_p=p, show_foreground=z < 2.6)
    if t < 34.45:
        ov = Image.new('RGBA', (W, H), with_a(PAL['champ'], 255 * (1 - lin(t, 34.25, 34.45))))
        img.alpha_composite(ov)
    # reverse zoom streaks
    if u < 0.7:
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for k in range(24):
            a = k * 2 * math.pi / 24
            r0 = 40 + 260 * u
            od.line([(180 + math.cos(a) * r0, 320 + math.sin(a) * r0), (180 + math.cos(a) * (r0 + 50), 320 + math.sin(a) * (r0 + 50))], fill=(255, 255, 255, int(160 * (1 - u / 0.7))), width=1)
        img.alpha_composite(ov)
    return img

# =====================================================================================
# SCENE I : GOLDEN TSUNAMI (36.02 - 38.22)
# =====================================================================================
def scene_tsunami(t):
    tk = talk(t)
    u = lin(t, 36.0, 38.25)
    img = ocean_scene(t, cam_y=-120, tilt=44 + 6 * math.sin(t * 2), flow=(5.0, 0), speed=4.0, wave=1.0, big=1.2, tsunami=u, bright=1.2)
    d = ImageDraw.Draw(img)
    if t < 37.97:
        hx_ = 205 - 30 * math.sin(lin(t, 36.0, 37.9) * math.pi / 2) + 5 * math.sin(t * 12)
        hy_ = 330 + 6 * math.sin(t * 5)
        e = E(brow=-1.0, anger=True, mouth='open', talk=max(tk, 0.35), open=1.15, look=(0.9, -0.2))
        draw_hero(img, hx_, hy_, 26, e, phase=t * 30, angle=-18 + 4 * math.sin(t * 8))
        # effort lines
        for k in range(3):
            d.line([(hx_ - 70 - k * 8, hy_ - 20 + k * 14), (hx_ - 96 - k * 8, hy_ - 22 + k * 14)], fill=PAL['white'], width=2)
    else:
        k = ein(lin(t, 37.97, 38.25))
        draw_hero(img, 175 + 240 * k, 330 - 220 * k, 26, E(open=1.3, mouth='o', pupil=0.5, brow=1, sweat=True), phase=t * 30, angle=-720 * k)
    return img

# =====================================================================================
# SCENE J : SWALLOW  (exterior 38.22-39.25, anatomical cutaway 39.25-42.12)
# =====================================================================================
def scene_swallow(t):
    if t < 39.25:
        cam = Cam(262, 392, 4.6)
        u = lin(t, 38.22, 39.25)

        def extra(img, d, ov, base, ang):
            pass
        img, st = room_scene(t, cam, drink_p=1.0, beer_fill=0.85, show_foreground=False)
        d = ImageDraw.Draw(img)
        # golden flow from rim to lips, with the (tiny) hero marked
        P = drink_pose(1.0)
        rim = glass_point(P['gpos'], P['gang'], 13.0 * GS, -GLASS_H * GS)
        m = st['mouth']
        a = cam.p(rim[0] + 1.0, rim[1])
        b = cam.p(m[0] - 0.4, m[1] + 0.2)
        d.line([a, b], fill=PAL['gold'], width=cam.w(1.2))
        k = (u * 1.6) % 1.0
        sx_, sy_ = a[0] + (b[0] - a[0]) * min(1, u * 1.3), a[1] + (b[1] - a[1]) * min(1, u * 1.3)
        if u < 0.78:
            pr = 6 + 3 * math.sin(t * 18)
            d.ellipse([sx_ - pr, sy_ - pr, sx_ + pr, sy_ + pr], outline=PAL['white'], width=1)
            d.rectangle([sx_ - 1, sy_ - 1, sx_ + 1, sy_ + 1], fill=PAL['white'])
        if t < 38.36:
            ov = Image.new('RGBA', (W, H), with_a(PAL['champ'], 255 * (1 - lin(t, 38.22, 38.36))))
            img.alpha_composite(ov)
        return img
    hu = ease(lin(t, 39.35, 42.05))
    fu = clamp(0.25 + 0.9 * ease(lin(t, 39.25, 41.4)))
    labels = dict(oral=lin(t, 39.9, 40.0), phar=lin(t, 40.5, 40.6), tra=lin(t, 40.95, 41.05), eso=lin(t, 41.15, 41.25))
    img = anatomy_scene(t, 39.25, hu, fu, labels)
    (x, y), ang = path_at(hu)
    draw_hero(img, x, y - 2, 10, E(open=1.3, mouth='o', brow=1.0, pupil=0.6), phase=t * 25, angle=-ang * 0.5)
    if t < 39.4:
        ov = Image.new('RGBA', (W, H), (255, 255, 255, int(200 * (1 - lin(t, 39.25, 39.4)))))
        img.alpha_composite(ov)
    return img


def _pose_from_p(p):
    # mirrors drinker() glass placement for p >= 0.35
    x, seat_y = 287.0, 452.0
    hold = (x - 22, seat_y - 26)
    # approximate mouth location for full tilt (head tilted back)
    tilt = -14 * ease(lin(p, 0.55, 1.0))
    lean = 4 * ease(lin(p, 0.4, 1.0))
    sh = (x - 2 + lean, seat_y - 52)
    hcx, hcy = sh[0] - 1, sh[1] - 13
    a = math.radians(tilt)
    mouth = (hcx + -8.0 * math.cos(a) - 5.4 * math.sin(a), hcy + -8.0 * math.sin(a) + 5.4 * math.cos(a))
    lip = (mouth[0] - 6.5 * GS - 1.5, mouth[1] + 1.0)
    if p < 0.35:
        u = ease(p / 0.35)
        return (GLASS_X + (hold[0] - GLASS_X) * u, GLASS_BOT + (hold[1] + 22 * GS - GLASS_BOT) * u), 0.0
    u = ease((p - 0.35) / 0.65)
    gpos = (hold[0] + (lip[0] - hold[0]) * u, hold[1] + 22 * GS + (lip[1] + 14 * GS - hold[1] - 22 * GS) * u)
    return gpos, -72 * u

# =====================================================================================
# SCENE K : ESOPHAGUS - "Seriously? Another wrong entrance?!" / "Worst VIP experience ever."
# =====================================================================================
def scene_esophagus(t):
    tk = talk(t)
    img = esophagus_scene(t, scroll=t * 300)
    d = ImageDraw.Draw(img)
    rx = keyframes(t, [(42.1, 28.0), (44.8, 30.0), (45.6, 44.0)])
    x = 182 + 4 * math.sin(t * 2.3)
    y = keyframes(t, [(42.1, 150.0), (42.6, 300.0), (45.6, 300.0)], f=eout) + 3 * math.sin(t * 3.1)
    ang = 0
    if t < 42.55:
        e = E(open=1.3, raise_=1.2, brow=1.0, mouth='o', pupil=0.55, sweat=True)
        ang = 30 * (1 - lin(t, 42.1, 42.55))
    elif t < 44.75:
        e = E(lid=0.45, look=(-0.85, 0.15), brow1=-0.4, brow2=-0.1, mouth='flat', talk=tk)
    elif t < 47.35:
        e = E(lid=0.55, look=(-0.95, 0.1), brow=-0.35, mouth='flat', talk=tk)
    else:
        e = E(lid=0.7, look=(-0.95, 0.2), brow=-0.2, mouth='frown')
    draw_hero(img, x, y, rx, e, phase=t * (8 if t > 42.6 else 20), angle=ang, flip=True, amp_f=0.36 if t < 47.3 else 0.12)
    # speed lines (he keeps sliding down)
    for k in range(6):
        lx = 60 + k * 48
        ly = (k * 97 + t * 900) % (H + 100) - 100
        d.line([(lx, ly), (lx, ly + 40)], fill=(255, 230, 210, 150), width=1)
    # 1-star rating callback on "ever"
    s = back_out(lin(t, 46.67, 46.9))
    if s > 0:
        d = ImageDraw.Draw(img)
        cx0 = x - 68
        for i in range(5):
            filled = i == 0
            draw_star(d, cx0 + i * 34, y - rx - 52, 11 * s, hx('FFE45C') if filled else hx('5A3040'), outline=hx('2A0E18') if filled else hx('C98A96'))
    return img

# =====================================================================================
# MASTER FRAME FUNCTION
# =====================================================================================
def frame_virtual(t):
    if t < 8.72:
        img = scene_room_open(t)
    elif t < 34.25:
        img = scene_ocean(t)
    elif t < 36.02:
        img = scene_reveal(t)
    elif t < 38.22:
        img = scene_tsunami(t)
    elif t < 42.12:
        img = scene_swallow(t)
    else:
        img = scene_esophagus(t)
    dx, dy = shake(t)
    if dx or dy:
        a = np.array(img)
        a = np.roll(a, (dy, dx), axis=(0, 1))
        if dy > 0: a[:dy] = a[dy:dy + 1]
        if dy < 0: a[dy:] = a[dy - 1:dy]
        if dx > 0: a[:, :dx] = a[:, dx:dx + 1]
        if dx < 0: a[:, dx:] = a[:, dx - 1:dx]
        img = Image.fromarray(a)
    return img.convert('RGB')

# ------------------------------------------------------------------ full-res overlays
INTER_B = '/usr/share/fonts/opentype/inter/Inter-Bold.otf'
INTER_SB = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
_brand = None
_subs = {}


def brand_layer():
    global _brand
    if _brand is None:
        L = Image.new('RGBA', (OW, OH), (0, 0, 0, 0))
        sh = Image.new('RGBA', (OW, OH), (0, 0, 0, 0))
        f1 = ImageFont.truetype(INTER_B, 66)
        f2 = ImageFont.truetype(INTER_SB, 40)
        for lay, off, col in ((sh, 4, (0, 0, 0, 190)), (L, 0, (255, 255, 255, 255))):
            dd = ImageDraw.Draw(lay)
            dd.text((54 + off, 66 + off), "Bio Pixel", font=f1, fill=col)
            dd.text((57 + off, 146 + off), "By Boxer", font=f2, fill=col)
        sh = sh.filter(ImageFilter.GaussianBlur(3))
        sh.alpha_composite(L)
        _brand = sh
    return _brand


def wrap(text, f, maxw, d):
    words = text.split()
    lines, cur = [], ''
    for w_ in words:
        test = (cur + ' ' + w_).strip()
        if d.textlength(test, font=f) <= maxw:
            cur = test
        else:
            lines.append(cur); cur = w_
    lines.append(cur)
    if len(lines) == 2:
        # balance the two lines
        best = None
        for i in range(1, len(words)):
            a, b = ' '.join(words[:i]), ' '.join(words[i:])
            wa, wb = d.textlength(a, font=f), d.textlength(b, font=f)
            if max(wa, wb) <= maxw and (best is None or abs(wa - wb) < best[0]):
                best = (abs(wa - wb), [a, b])
        if best:
            lines = best[1]
    return lines


def sub_layer(text):
    if text not in _subs:
        L = Image.new('RGBA', (OW, OH), (0, 0, 0, 0))
        d = ImageDraw.Draw(L)
        f = ImageFont.truetype(INTER_SB, 64)
        lines = wrap(text, f, 930, d)
        lh = 80
        cy = int(OH * 0.79)
        y0 = cy - (len(lines) * lh) // 2
        for i, ln in enumerate(lines):
            d.text((OW // 2 + 3, y0 + i * lh + 4), ln, font=f, fill=(0, 0, 0, 150), anchor='ma', stroke_width=7, stroke_fill=(0, 0, 0, 150))
            d.text((OW // 2, y0 + i * lh), ln, font=f, fill=(255, 255, 255, 255), anchor='ma', stroke_width=6, stroke_fill=(16, 10, 24, 255))
        _subs[text] = L
    return _subs[text]


def active_sub(t):
    for a, b, txt, _ in WINDOWS:
        if a <= t < b:
            return txt
    return None


def compose(t, with_subs=True):
    v = frame_virtual(t)
    big = v.resize((OW, OH), Image.NEAREST).convert('RGBA')
    big.alpha_composite(brand_layer())
    clean = big
    if with_subs:
        txt = active_sub(t)
        if txt:
            s = big.copy()
            s.alpha_composite(sub_layer(txt))
            return clean, s
    return clean, clean


def _work(i):
    t = i / FPS
    c, s = compose(t)
    return i, c.convert('RGB').tobytes(), s.convert('RGB').tobytes()


def write_srt(path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    with open(path, 'w') as f:
        for i, (a, b, txt, _) in enumerate(WINDOWS, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{txt}\n\n")


def render():
    from multiprocessing import Pool
    n = int(round(END * FPS))
    out_dir = os.path.join(ROOT, 'Render')
    os.makedirs(out_dir, exist_ok=True)
    enc = ['-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', '-r', str(FPS)]
    cmd = lambda o: ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-'] + enc + [o]
    p_clean = subprocess.Popen(cmd(os.path.join(out_dir, 'video_clean_nosubs.mp4')), stdin=subprocess.PIPE)
    p_subs = subprocess.Popen(cmd(os.path.join(out_dir, 'video_subs.mp4')), stdin=subprocess.PIPE)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for i, c, s in pool.imap(_work, range(n), chunksize=4):
            p_clean.stdin.write(c)
            p_subs.stdin.write(s)
            if i % 60 == 0:
                print(f"frame {i}/{n}", flush=True)
    for p in (p_clean, p_subs):
        p.stdin.close(); p.wait()
    write_srt(os.path.join(ROOT, 'Subtitles', 'Pixel_EP22_The_Forbidden_Drink.en.srt'))


if __name__ == '__main__':
    if sys.argv[1] == 'still':
        t = float(sys.argv[2])
        out = sys.argv[3] if len(sys.argv) > 3 else f'/tmp/still_{t:.2f}.png'
        c, s = compose(t)
        s.convert('RGB').resize((OW // 3, OH // 3), Image.LANCZOS if '--small' in sys.argv else Image.NEAREST).save(out) if '--small' in sys.argv else s.convert('RGB').save(out)
    elif sys.argv[1] == 'sheet':
        ts = [float(x) for x in sys.argv[3:]]
        tiles = [compose(t)[1].convert('RGB').resize((360, 640), Image.BILINEAR) for t in ts]
        cols = min(6, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        S = Image.new('RGB', (cols * 360, rows * 640))
        for k, im in enumerate(tiles):
            S.paste(im, ((k % cols) * 360, (k // cols) * 640))
        S.save(sys.argv[2])
    elif sys.argv[1] == 'render':
        render()
