"""BIOPIXEL BY BOXER - EP.12 "THE WRONG TUNNEL"  (editable animation project)

Audio-driven timeline: every shot boundary below is anchored to the word
timestamps of the original narration (Subtitles/transcript_words.json).
render_frame(i) -> (clean_rgb_1080x1920, subtitled_rgb_1080x1920)
"""
import json, math, os, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from bp_core import *
from bp_chars import *
from bp_env import *
from bp_humans import draw_couple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DURATION = 83.4
NFRAMES = int(round(DURATION * FPS))

# ------------------------------------------------------------------ lip sync
def _load_env():
    w = wave.open(os.path.join(ROOT, 'Audio_Mix', 'narration_44k.wav'))
    sr = w.getframerate()
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    hop = sr // FPS
    n = len(a) // hop + 1
    env = np.zeros(n + 200, np.float32)
    for i in range(n):
        seg_ = a[i * hop:(i + 1) * hop]
        if len(seg_):
            env[i] = np.sqrt(np.mean(seg_ ** 2))
    ref = np.percentile(env[env > 0.005], 92)
    env = np.clip(env / ref, 0, 1.2)
    # light smoothing (attack fast, release ~2 frames) keeps mouth shapes readable
    out = env.copy()
    for i in range(1, len(out)):
        out[i] = max(env[i], out[i - 1] * 0.55)
    return out


MOUTH_ENV = _load_env()

SPEAK = [  # (start, end, character) - only this character's mouth moves
    (42.15, 42.98, 'poop'), (43.30, 44.40, 'poop'),
    (46.72, 49.10, 'david'),
    (51.52, 52.86, 'robito'),
    (55.46, 56.86, 'lisa'), (57.26, 58.86, 'lisa'),
    (68.12, 68.52, 'poop'), (70.05, 71.20, 'poop'),
]


def lip(who, T):
    for a, b, k in SPEAK:
        if a <= T <= b and k == who:
            i = int(T * FPS)
            v = float(MOUTH_ENV[min(i, len(MOUTH_ENV) - 1)])
            # vary vowel shapes a little so it never looks like a flapping hinge
            return clamp(v * (0.85 + 0.25 * math.sin(T * 23.0)), 0, 1.05)
    return 0.0


def kf(lt, keys):
    """Keyframed face blend: keys=[(time, face_dict), ...] (local time)."""
    if lt <= keys[0][0]:
        return keys[0][1]
    for (t0, f0), (t1, f1) in zip(keys, keys[1:]):
        if lt <= t1:
            return blend_face(f0, f1, smooth((lt - t0) / max(1e-3, t1 - t0)))
    return keys[-1][1]


def canvas(arr, blur=0.0):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return im, ImageDraw.Draw(im)


def blur_im(im, r):
    return im.filter(ImageFilter.GaussianBlur(r)) if r > 0 else im


def speed_lines(d, t, n=40, col=(160, 230, 255), x0=0, x1=W, seed=5, speed=3000, length=60):
    r = np.random.default_rng(seed)
    xs = r.uniform(x0, x1, n)
    ph = r.uniform(0, H, n)
    for i in range(n):
        y = (ph[i] + t * speed) % (H + 200) - 100
        d.line([(xs[i], y), (xs[i], y + length)], fill=col, width=1)


CROWD = Crowd()
CROWD_DUCT = Crowd(n=420, seed=8, xr=(0.22, 0.78))
BACT = Bacteria()
MOTES_A = Motes(160, 2)
MOTES_C = Motes(140, 5)


def soft_glow(im, x, y, r, col, strength=0.6):
    a = np.asarray(im).astype(np.float32)
    g = np.exp(-radial(x, y, r) ** 2)[..., None] * np.array(col, np.float32) * strength
    return Image.fromarray(np.clip(a + g, 0, 255).astype(np.uint8))


def trio(d, T, pos, faces, sizes, tilts=None, tails=None, wild=None, order=('david', 'lisa', 'robito'), **kw):
    for k in order:
        if k not in pos:
            continue
        x, y = pos[k]
        draw_swimmer(d, k, x, y, sizes[k], T, faces[k],
                     tilt=(tilts or {}).get(k, 0.0),
                     tail_ang=(tails or {}).get(k, None),
                     tail_wild=(wild or {}).get(k, 0.0),
                     blink_seed={'robito': 0, 'david': 1.3, 'lisa': 2.1}[k],
                     mouth_extra=lip(k, T), **kw)


# ================================================================== SHOTS
# Each shot: f(T, lt, p) -> (PIL image W x H, grade dict, overlay text list)

def s01_launch(T, lt, p):
    """WOW 01 - biological launch: clinical cut-away of the ductus deferens."""
    zoom = lerp(0.62, 1.0, ease_out(lt / 0.7))
    scroll = T * 900
    arr, half = env_duct(T, scroll, zoom, contraction=1.0)
    im, d = canvas(arr)
    speed_lines(d, T, 30, (120, 210, 240), 150, 390, speed=2600)
    CROWD_DUCT.draw(d, T, speed=1.6, zoom=zoom, tint=(225, 240, 255), far=(40, 100, 150), max_size=6)
    s = 36 * zoom
    trio(d, T, {'robito': (270 + 8 * math.sin(T * 3), 470), 'david': (195 + 14 * math.sin(T * 5), 610),
                'lisa': (345, 580 + 6 * math.sin(T * 2.5))},
         {'robito': face('excited'), 'david': face(('fear', 0.6), ('excited', 0.4)), 'lisa': face('curious', lx=-0.3)},
         {'robito': s * 1.08, 'david': s, 'lisa': s}, tilts={'david': 0.25 * math.sin(T * 7)},
         wild={'david': 0.6}, tail_speed=16)
    return im, dict(sat=1.1), []


def s02_crowd(T, lt, p):
    """WOW 02 - the massive microscopic journey (wide reveal, pull back)."""
    z = lerp(1.55, 0.9, ease_out(p))
    im, d = canvas(env_chamber(T, T * 120, z))
    CROWD.draw(d, T, speed=0.22, zoom=z, tint=(230, 240, 255), far=(30, 60, 110), max_size=7)
    s = lerp(42, 15, ease_out(p))
    cx, cy = 270, lerp(560, 520, p)
    for k, dx, dy in (('david', -1.9, 0.9), ('lisa', 1.9, 0.6), ('robito', 0, 0)):
        im = soft_glow(im, cx + dx * s, cy + dy * s, s * 2.5, CHARS[k]['accent'], 0.5)
    d = ImageDraw.Draw(im)
    trio(d, T, {'robito': (cx, cy), 'david': (cx - 1.9 * s, cy + 0.9 * s), 'lisa': (cx + 1.9 * s, cy + 0.6 * s)},
         {'robito': face('excited'), 'david': face('happy'), 'lisa': face('curious')},
         {'robito': s, 'david': s, 'lisa': s})
    MOTES_A.draw(d, T, 0, -T * 0.05, (200, 235, 255), (30, 50, 90))
    return im, dict(sat=1.08), []


def _chamber_bg(T, blur=5, z=1.2):
    im, d = canvas(env_chamber(T, T * 120, z))
    CROWD.draw(d, T, speed=0.22, zoom=z * 1.4, tint=(200, 220, 250), far=(30, 60, 110), max_size=8)
    return blur_im(im, blur)


def s03_robito(T, lt, p):
    im = _chamber_bg(T, 5)
    d = ImageDraw.Draw(im)
    s = lerp(140, 156, p)
    f = kf(lt, [(0, face('confident')), (0.35, face('excited', lx=0.2))])
    draw_swimmer(d, 'robito', 270, 420, s, T, f, tilt=-0.06, tail_len=4.2, mouth_extra=lip('robito', T))
    return im, dict(sat=1.1), []


def s04_david(T, lt, p):
    im = _chamber_bg(T, 4, 1.0)
    d = ImageDraw.Draw(im)
    for i in range(26):   # horizontal current streaks (side tracking)
        y = (i * 37 + 13) % H
        x = (i * 151 - T * 1500) % (W + 300) - 150
        d.line([(x, y), (x + 120, y)], fill=(120, 190, 230), width=1)
    wob = math.sin(lt * 9)
    f = kf(lt, [(0, face('fear', lx=-0.5)), (0.45, face('awkward', lx=0.5))])
    draw_swimmer(d, 'david', 290 + 25 * wob, 430 + 15 * math.sin(lt * 13), 118, T, f, tilt=0.22 * wob,
                 tail_ang=math.pi + 0.5 * wob, tail_len=4.5, tail_wild=1.0, tail_speed=18)
    return im, dict(sat=1.1), []


def s05_lisa(T, lt, p):
    im = _chamber_bg(T, 5)
    d = ImageDraw.Draw(im)
    lx = lerp(-0.8, 0.8, smooth(seg(lt, 0.2, 0.9)))
    f = face('curious', lx=lx, ly=-0.2)
    draw_swimmer(d, 'lisa', 270, 425, lerp(146, 154, p), T, f, tilt=0.05 - 0.08 * lx, tail_len=4.2)
    return im, dict(sat=1.1), []


def s06_mission(T, lt, p):
    z = 1.1 + p * 0.1
    im = _chamber_bg(T, 2.0, z)
    im = soft_glow(im, 270, 300, 260, hexc('#F6B955'), 0.35)
    d = ImageDraw.Draw(im)
    s = lerp(58, 64, p)
    trio(d, T, {'robito': (270, 470), 'david': (130, 540 + 8 * math.sin(T * 4)), 'lisa': (410, 525)},
         {'robito': face('determined', ly=-0.5), 'david': face('excited', lx=0.5, ly=-0.4),
          'lisa': face('happy') if lt > 1.2 else face('excited', lx=-0.4, ly=-0.4)},
         {'robito': s * 1.1, 'david': s, 'lisa': s}, tilts={'david': 0.15 * math.sin(T * 4)})
    MOTES_A.draw(d, T, 0, -T * 0.05, (230, 240, 255), (40, 60, 100))
    return im, dict(sat=1.1), []


def s07_egg(T, lt, p):
    """The imagined destination (clearly a dream bubble)."""
    im = _chamber_bg(T, 6, 1.0)
    a = np.asarray(im).astype(np.float32) * 0.55
    k = ease_out(seg(lt, 0, 0.45))
    cx, cy, R = 270, 330, 215 * k
    rr = radial(cx, cy, max(R, 1))
    wob = 1 + 0.04 * np.sin(np.arctan2(YY - cy, XX - cx) * 9 + T * 3)
    inside = (rr < wob)
    gold = grad_map(np.clip(1 - rr, 0, 1), [(0, hexc('#8a5a2a')), (0.4, hexc('#F6B955')), (1, hexc('#fff1c8'))])
    a = np.where(inside[..., None], gold, a)
    edge = np.exp(-((rr - wob) / 0.03) ** 2)[..., None]
    a = a * (1 - edge) + edge * 255
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    # thought-bubble tail
    for i, (bx, by, br) in enumerate(((250, 590, 16), (262, 640, 10), (270, 680, 6))):
        if k > 0.5:
            disc(d, bx, by, br + 2, (255, 255, 255))
            disc(d, bx, by, br, hexc('#ffe7b0'))
    if R > 40:
        er = 105 * k
        # corona radiata cells
        for j in range(26):
            ang = j / 26 * 2 * math.pi + T * 0.2
            px, py = cx + math.cos(ang) * er * 1.38, cy + math.sin(ang) * er * 1.38
            disc(d, px, py, er * 0.14 + 1, hexc('#b07a3a'))
            disc(d, px, py, er * 0.14, hexc('#f3cf86'))
            disc(d, px - 2, py - 2, er * 0.05, (255, 248, 220))
        disc(d, cx, cy, er * 1.16, hexc('#fff5dc'))        # zona pellucida
        disc(d, cx, cy, er * 1.06, hexc('#f0d9a8'))
        shaded_ellipse(d, cx, cy, er, er, 0, [hexc('#c98b3e'), hexc('#e8ad5a'), hexc('#F6B955'), hexc('#ffd98e'), hexc('#fff3d6')],
                       outline=hexc('#7a4c1c'), ow=2)
        disc(d, cx + er * 0.2, cy + er * 0.15, er * 0.22, hexc('#e3a24f'))    # nucleus
        for j in range(8):
            ang = T * 1.5 + j * 0.785
            sx, sy = cx + math.cos(ang) * er * 1.7, cy + math.sin(ang) * er * 1.7
            r = 3 + 2 * math.sin(T * 6 + j)
            d.line([(sx - r * 2, sy), (sx + r * 2, sy)], fill=(255, 255, 255))
            d.line([(sx, sy - r * 2), (sx, sy + r * 2)], fill=(255, 255, 255))
    trio(d, T, {'robito': (270, 770), 'david': (150, 800), 'lisa': (390, 795)},
         {k_: face('hopeful', ly=-1.0, lx=lx_) for k_, lx_ in (('robito', 0), ('david', 0.5), ('lisa', -0.5))},
         {'robito': 52, 'david': 48, 'lisa': 48})
    return im, dict(sat=1.1, gain=(1.05, 1.0, 0.92)), []


def s08_current(T, lt, p):
    if lt < 1.6:     # high-speed tracking through the duct
        arr, _ = env_duct(T, T * 1500, 1.25, contraction=1.2)
        im, d = canvas(arr)
        speed_lines(d, T, 50, (170, 235, 255), 120, 420, speed=4200, length=90)
        CROWD_DUCT.draw(d, T, speed=2.6, zoom=1.25, tint=(225, 240, 255), far=(40, 100, 150), max_size=6)
        trio(d, T, {'robito': (270, 520), 'david': (180 + 20 * math.sin(T * 6), 640), 'lisa': (360, 610)},
             {'robito': face('determined', ly=-0.8), 'david': face('fear', ly=-0.6), 'lisa': face('surprise', ly=-0.6)},
             {'robito': 46, 'david': 42, 'lisa': 42}, wild={'david': 0.8}, tail_speed=18)
        k = smooth(seg(lt, 1.35, 1.6))
        if k > 0:   # bright abstract match cut begins
            a = np.asarray(im).astype(np.float32)
            ring = np.exp(-((radial(270, 520, 1) - k * 700) / 60) ** 2)[..., None]
            a = a * (1 - k * 0.7) + 255 * k * 0.7 + ring * 120
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return im, dict(sat=1.1), []
    lt2 = lt - 1.6
    arr = env_tunnel(T, -T * 70, vy=H * 0.36)
    im, d = canvas(arr)
    MOTES_C.draw(d, T, 0, -T * 0.03, (240, 190, 200), (60, 30, 60))
    s = lerp(22, 46, ease_out(seg(lt2, 0, 2.8)))
    y = lerp(520, 600, seg(lt2, 0, 2.8))
    trio(d, T, {'robito': (270, y), 'david': (270 - 2.1 * s, y + 1.2 * s), 'lisa': (270 + 2.1 * s, y + 1.0 * s)},
         {'robito': face('confident'), 'david': face(('fear', 0.4), ('curious', 0.6), lx=0.5), 'lisa': face('curious', lx=-0.6, ly=-0.4)},
         {'robito': s, 'david': s * 0.95, 'lisa': s * 0.95})
    k = 1 - smooth(seg(lt2, 0, 0.35))
    if k > 0:
        a = np.asarray(im).astype(np.float32) * (1 - k) + k * np.array([230, 250, 255], np.float32)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im, dict(sat=1.05), []


def s09_lead(T, lt, p):
    im, d = canvas(env_tunnel(T, -T * 90, vy=H * 0.32, twist=0.05 * math.sin(T)))
    MOTES_C.draw(d, T, 0, -T * 0.03, (240, 190, 200), (60, 30, 60))
    trio(d, T, {'david': (165, 330 + 8 * math.sin(T * 5)), 'lisa': (380, 305)},
         {'david': face('fear', lx=0.4), 'lisa': face('suspicious', lx=-0.5)}, {'david': 34, 'lisa': 34},
         tilts={'david': 0.2 * math.sin(T * 5)})
    s = lerp(112, 120, p)
    f = kf(lt, [(0, face('confident', ly=-0.3)), (1.2, face('determined', lx=0.3, ly=-0.3))])
    draw_swimmer(d, 'robito', 270, 560, s, T, f, tilt=-0.08 + 0.04 * math.sin(T * 2), tail_len=3.6)
    return im, dict(sat=1.05), []


def s10_spin(T, lt, p):
    im, d = canvas(env_sidewall_b(T, T * 220))
    MOTES_C.draw(d, T, -T * 0.2, 0, (240, 190, 200), (60, 30, 60))
    spin = ease_out(seg(lt, 0.0, 1.5)) * 4 * math.pi
    dx = lerp(150, 300, smooth(seg(lt, 0.2, 1.7)))
    bump = seg(lt, 1.5, 2.4)
    rf = kf(lt, [(0, face('confident', lx=-0.6)), (1.55, face('surprise', lx=-0.9)), (2.2, face('confused', lx=-0.8))])
    draw_swimmer(d, 'robito', 420 + 20 * smooth(bump), 400, 62, T, rf, tilt=-0.25 * smooth(bump) * math.cos(bump * 3),
                 tail_ang=math.pi * 0.95, tail_len=3.8)
    df = kf(lt, [(0, face('fear')), (1.6, face('embarrassed', lx=0.6))])
    draw_swimmer(d, 'david', dx, 470 + 30 * math.sin(lt * 4), 80, T, df, tilt=spin + (0.15 * math.sin(lt * 10) if lt > 1.5 else 0),
                 tail_ang=spin + math.pi * 0.95, tail_len=3.6, tail_wild=1.2, tail_speed=20)
    return im, dict(sat=1.05), []


def s11_lisa_notice(T, lt, p):
    im, d = canvas(env_sidewall_b(T, T * 120), )
    # a strange microbe drifts across in the background
    bx = lerp(560, 330, seg(lt, 0.6, 2.7))
    d.line([(bx - 30, 250), (bx + 30, 230)], fill=OUTLINE, width=26)
    d.line([(bx - 30, 250), (bx + 30, 230)], fill=hexc('#71845A'), width=22)
    d.line([(bx - 26, 244), (bx + 26, 226)], fill=hexc('#a9bb86'), width=5)
    im = blur_im(im, 3.5)
    d = ImageDraw.Draw(im)
    f = kf(lt, [(0, face('curious', lx=-0.2)), (0.9, face('curious', lx=0.7, ly=-0.6)), (1.6, face('suspicious', lx=0.8, ly=-0.6))])
    draw_swimmer(d, 'lisa', 240, 440, lerp(148, 160, p), T, f, tilt=0.08, tail_len=4.0)
    return im, dict(sat=1.0), []


def s12_walls(T, lt, p):
    im, d = canvas(env_mucosa(T, 60 + lt * 70, 30 + lt * 20, 2.2))
    x = lerp(40, 520, p)
    trio(d, T, {'robito': (x, 640 - p * 90), 'david': (x - 70, 700 - p * 80), 'lisa': (x - 30, 590 - p * 90)},
         {'robito': face('confident', lx=0.6), 'david': face('fear', lx=-0.3, ly=-0.4), 'lisa': face('curious', lx=-0.6, ly=-0.6)},
         {'robito': 24, 'david': 22, 'lisa': 22}, tails={k: math.pi * 1.02 for k in ('robito', 'david', 'lisa')})
    return im, dict(sat=1.0), []


def s13_bacteria(T, lt, p):
    """WOW 03 - the unfamiliar world: layered gut microbiota."""
    bg = env_mucosa(T, 10 + lt * 20, 200 + lt * 30, 1.0) * 0.72
    im, d = canvas(bg, 2.0)
    BACT.draw(d, T, 1.0, panx=lt * 0.03, pany=lt * 0.05, fog=(40, 55, 45), maxz=0.62)
    dodge = smooth(seg(lt, 1.6, 2.1)) - smooth(seg(lt, 2.6, 3.1))
    trio(d, T, {'robito': (290, 470), 'david': (180 - 50 * dodge, 560), 'lisa': (390, 545)},
         {'robito': face('confident', lx=0.3), 'david': kf(lt, [(0, face('fear', lx=0.5)), (1.6, face('horrified', lx=0.9))]),
          'lisa': face('suspicious', lx=-0.7)},
         {'robito': 44, 'david': 40, 'lisa': 40}, tilts={'david': -0.4 * dodge})
    BACT.draw(d, T, 1.0, panx=lt * 0.03, pany=lt * 0.05, fog=(40, 55, 45), minz=0.62)
    MOTES_C.draw(d, T, 0, -T * 0.02, (200, 220, 170), (40, 50, 40))
    return im, dict(sat=1.0), []


def s14_panels(T, lt, p):
    bg = env_mucosa(T, 100 + lt * 10, lt * 15, 1.5) * 0.45
    im, d = canvas(bg, 3)
    keys = (('robito', 0.0, face('confident', lx=0.3), 0), ('david', 0.25, None, 1), ('lisa', 0.5, face('suspicious', lx=-0.6), 2))
    for k, delay, f, i in keys:
        y0, y1 = i * 240, (i + 1) * 240
        e = ease_out(seg(lt, delay, delay + 0.35))
        off = (1 - e) * (W if i % 2 == 0 else -W)
        pan = Image.new('RGB', (W, 240))
        pd = ImageDraw.Draw(pan)
        col = mix(CHARS[k]['accent'], (20, 25, 30), 0.65)
        pan.paste(Image.fromarray(np.clip(env_mucosa(T, i * 200 + lt * 30, i * 90, 2.0)[:240] * 0.55 + np.array(col) * 0.3, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)))
        if k == 'david':
            dx = 0.8 * math.sin(lt * 9)
            f = face('fear', lx=dx, ly=0.1)
        draw_swimmer(pd, k, 270 + (0 if k != 'robito' else 0), 125, 96, T, f, tilt=0.0, tail_len=3.0,
                     blink_seed=i)
        im.paste(pan, (int(off), y0))
        d.line([(0, y1), (W, y1)], fill=(10, 14, 12), width=4)
    return im, dict(sat=1.0), []


def s15_shadow(T, lt, p):
    """POV: a gigantic silhouette appears ahead."""
    im, d = canvas(env_encounter(T, glow=0.35 + 0.2 * p, zoom=1.0))
    S = lerp(640, 760, ease_in(p) * 0.5 + p * 0.5)
    sil = mix((48, 56, 44), (16, 14, 12), smooth(seg(lt, 0, 1.2)))
    draw_poop(d, 270, 940, S, T, sil=sil, eyes=0)
    MOTES_C.draw(d, T, 0, -T * 0.03, (170, 180, 140), (40, 48, 38))
    a = np.asarray(im).astype(np.float32)
    fog = np.array(hexc('#344A3D'), np.float32)
    k = 0.45 * (1 - p)
    im = Image.fromarray(np.clip(a * (1 - k) + fog * k, 0, 255).astype(np.uint8))
    return im, dict(sat=0.95), []


def s16_david_eyes(T, lt, p):
    im, d = canvas(env_encounter(T, glow=0.4), 6)
    f = kf(lt, [(0, face('fear', lid=0.1, pupil=1.0)), (0.35, face('horrified', mopen=0.4)), (1.2, face('horrified', mopen=0.5))])
    s = lerp(330, 360, ease_out(p))
    draw_swimmer(d, 'david', 270, 520, s, T, f, tail_len=2, auto_blink=False)
    return im, dict(sat=1.0), []


def s17_hopeful(T, lt, p):
    im, d = canvas(env_encounter(T, glow=1.0, warm=0.2), 7)
    im = soft_glow(im, 270, 120, 300, hexc('#F6B955'), 0.55 * (0.6 + 0.4 * math.sin(T * 3)))
    d = ImageDraw.Draw(im)
    f = kf(lt, [(0, face('curious', ly=-0.6)), (0.6, face('hopeful', ly=-0.7)), (1.5, face('excited', ly=-0.8))])
    draw_swimmer(d, 'robito', 270, 470, lerp(130, 146, p), T, f, tilt=-0.05, tail_len=4)
    for j in range(10):
        ang = T * 0.8 + j * 0.63
        sx, sy = 270 + math.cos(ang) * 230, 300 + math.sin(ang) * 260
        r = 2 + 1.5 * math.sin(T * 7 + j)
        d.line([(sx - r * 2, sy), (sx + r * 2, sy)], fill=(255, 230, 170))
        d.line([(sx, sy - r * 2), (sx, sy + r * 2)], fill=(255, 230, 170))
    return im, dict(sat=1.05, gain=(1.05, 1.0, 0.9)), []


def s18_awaken(T, lt, p):
    """Low-angle rise up the giant shape; it opens its eyes and smiles."""
    rise = smooth(seg(lt, 0, 2.4))
    S = 1300
    by = lerp(760, 905, rise)
    arr = env_encounter(T, glow=lerp(0.3, 1.0, seg(lt, 1.3, 2.4)), cam_y=-rise * 120)
    lit = smooth(seg(lt, 1.35, 2.3))
    eyes = smooth(seg(lt, 1.35, 1.8))
    sm = lerp(0.15, 1.0, smooth(seg(lt, 2.75, 3.2)))
    im_c, dc = canvas(arr)
    draw_poop(dc, 270, by, S, T, eyes=eyes, smile=sm, ly=0.5, lx=0.0)
    if lit < 1:
        im_s, ds = canvas(arr * 0.85)
        draw_poop(ds, 270, by, S, T, sil=(44, 36, 28), glow_eyes=eyes)
        im_s = soft_glow(im_s, 270, by - S * 0.5, S * 0.7, hexc('#DBAE72'), 0.18)
        a = np.asarray(im_s).astype(np.float32) * (1 - lit) + np.asarray(im_c).astype(np.float32) * lit
        im = Image.fromarray(a.astype(np.uint8))
    else:
        im = im_c
    return im, dict(sat=1.0), []


def s19_hello(T, lt, p):
    """WOW 04 - MR. POOP full reveal + comedic pull-back to show scale."""
    k = ease_out(seg(lt, 0.3, 2.2))
    S = lerp(1000, 540, k)
    by = lerp(1150, 820, k)
    im, d = canvas(env_encounter(T, glow=1.0, warm=0.3))
    draw_poop(d, 270, by, S, T, mopen=lip('poop', T), smile=1.0, ly=0.4 + 0.3 * k, wave=1.0 if lt > 1.2 else 0.0)
    if k > 0.3:
        ys = lerp(1000, 845, k)
        trio(d, T, {'robito': (230, ys), 'david': (150, ys + 15), 'lisa': (320, ys + 8)},
             {'robito': face('hopeful', ly=-1), 'david': face('surprise', ly=-1), 'lisa': face('suspicious', ly=-1)},
             {'robito': 24, 'david': 22, 'lisa': 22})
    return im, dict(sat=1.05), []


def s20_beat(T, lt, p):
    """Music drops out: the joke lands on faces alone."""
    im, d = canvas(env_encounter(T, glow=1.0, warm=0.3))
    draw_poop(d, 270, 820, 540, T, smile=1.0, ly=0.7)
    trio(d, 0.0, {'robito': (230, 845), 'david': (150, 860), 'lisa': (320, 853)},
         {'robito': face('surprise', ly=-1, smile=0.0, mopen=0.2), 'david': face('horrified', ly=-1, mopen=0.6),
          'lisa': face('frustrated', ly=-1)},
         {'robito': 24, 'david': 22, 'lisa': 22}, auto_blink=False)
    return im, dict(sat=1.05), []


def _poop_bg(T, blur=7, x=270, by=1150, S=900, mopen=0.0):
    im, d = canvas(env_encounter(T, glow=1.0, warm=0.3))
    draw_poop(d, x, by, S, T, smile=1.0, mopen=mopen)
    return blur_im(im, blur)


def s21_react(T, lt, p):
    im = _poop_bg(T, 8, by=1250, S=1100)
    d = ImageDraw.Draw(im)
    rf = kf(lt, [(0, face('hopeful')), (0.25, face('surprise', smile=0.2)), (0.8, face('disappointed', ly=-0.3))])
    df = kf(lt, [(0, face('surprise')), (0.15, face('horrified', mopen=1.15, pupil=0.4))])
    lf = kf(lt, [(0, face('suspicious', ly=-0.5)), (0.5, face('frustrated', lx=-0.6)), (1.2, face('frustrated', lx=-0.9))])
    shake = 3 * math.sin(T * 40) * (1 - seg(lt, 0.1, 0.6))
    trio(d, T, {'robito': (270, 520), 'david': (115 + shake, 600), 'lisa': (430, 590)},
         {'robito': rf, 'david': df, 'lisa': lf}, {'robito': 74, 'david': 72, 'lisa': 70},
         tilts={'lisa': -0.12 * smooth(seg(lt, 0.4, 1.2))})
    return im, dict(sat=1.0), []


def s22_david_line(T, lt, p):
    im = _poop_bg(T, 8, x=420, by=1200, S=1000)
    d = ImageDraw.Draw(im)
    look = 0.85 if lt < 1.0 else (-0.85 if lt < 2.0 else 0.0)
    f = kf(lt, [(0, face('horrified', lx=0.85, mopen=0.0)), (1.0, face('fear', lx=-0.85, mopen=0.0)),
                (2.0, face('embarrassed', lx=-0.5))])
    f['lx'] = lerp(f['lx'], look, 0.6)
    draw_swimmer(d, 'david', 250, 430, lerp(146, 156, p), T, f, tilt=0.04 * math.sin(T * 6), tail_len=4.0,
                 tail_wild=0.5, tail_speed=14, mouth_extra=lip('david', T))
    return im, dict(sat=1.0), []


def s23_turn(T, lt, p):
    im = _poop_bg(T, 7, x=270, by=1300, S=1100)
    d = ImageDraw.Draw(im)
    turn = smooth(seg(lt, 0.3, 1.1))
    rf = blend_face(face('disappointed', lx=-0.4, ly=-0.5), face('embarrassed', lx=0.9), turn)
    draw_swimmer(d, 'robito', 170, 470, 84, T, rf, tilt=0.22 * turn, tail_len=4)
    lf = face('frustrated', lx=-0.8)
    draw_swimmer(d, 'lisa', 390, 500, 78, T, lf, tilt=-0.06, tail_len=4)
    return im, dict(sat=1.0), []


def s24_robito_line(T, lt, p):
    im = _poop_bg(T, 8, x=120, by=1150, S=1000)
    d = ImageDraw.Draw(im)
    f = face('embarrassed', lx=0.75, brow_raise=0.6, smile=-0.25)
    draw_swimmer(d, 'robito', 280, 430, lerp(146, 154, p), T, f, tilt=0.12, tail_len=4, mouth_extra=lip('robito', T))
    return im, dict(sat=1.0), []


def s25_sigh(T, lt, p):
    im = _poop_bg(T, 6, x=420, by=1250, S=1100)
    d = ImageDraw.Draw(im)
    lx = math.sin(seg(lt, 0.2, 1.3) * math.pi * 2) * 0.9
    sigh = smooth(seg(lt, 1.45, 2.0))
    f = blend_face(face('curious', lx=lx, ly=-0.3), face('sigh'), sigh)
    y = 470 + 18 * sigh
    draw_swimmer(d, 'lisa', 260, y, 100, T, f, tilt=-0.1 * sigh, tail_len=4.5, tail_speed=9 * (1 - 0.6 * sigh))
    if sigh > 0.3:   # sigh breath bubbles
        for j in range(4):
            q = (lt - 1.6 - j * 0.12)
            if q > 0:
                bx, by_ = 260 + 30 + q * 60 + j * 6, y + 50 - q * 40
                disc(d, bx, by_, 4 + j, (210, 225, 220))
                disc(d, bx - 1, by_ - 1, 1.5, (255, 255, 255))
    return im, dict(sat=0.98), []


def s26_lisa_line(T, lt, p):
    im = _poop_bg(T, 8, x=130, by=1200, S=1000)
    d = ImageDraw.Draw(im)
    f = kf(lt, [(0, face('sigh', lx=-0.6, mopen=0)), (0.4, face('frustrated', lx=-0.7, smile=-0.1))])
    draw_swimmer(d, 'lisa', 290, 430, lerp(148, 156, p), T, f, tilt=-0.08, tail_len=4, mouth_extra=lip('lisa', T))
    return im, dict(sat=0.98), []


def s27_poop_react(T, lt, p):
    im, d = canvas(env_encounter(T, glow=1.0, warm=0.35))
    draw_poop(d, 270, 900, 820, T, smile=1.0, ly=0.3, lx=-0.3, wave=1.0, brow=0.6)
    return im, dict(sat=1.05), []


def s28_three(T, lt, p):
    im = _poop_bg(T, 6, x=470, by=1100, S=900)
    d = ImageDraw.Draw(im)
    trio(d, T, {'robito': (120, 540), 'lisa': (275, 480), 'david': (430, 560)},
         {'robito': face('embarrassed', lx=0.6), 'lisa': face('frustrated', lx=lerp(-0.6, 0.6, seg(lt, 0.2, 1.0))),
          'david': face('embarrassed', lx=-0.6)},
         {'robito': 60, 'lisa': 66, 'david': 58})
    return im, dict(sat=0.98), []


# ------------------------------------------------- anatomical visualisation
def _route(pts, n=60):
    pts = np.array(pts, np.float32)
    seglen = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1))
    cum = np.concatenate([[0], np.cumsum(seglen)])
    out = []
    for q in np.linspace(0, cum[-1], n):
        i = min(np.searchsorted(cum, q, side='right') - 1, len(seglen) - 1)
        f = (q - cum[i]) / max(seglen[i], 1e-3)
        out.append(tuple(pts[i] + (pts[i + 1] - pts[i]) * f))
    return out


REPRO_PATH = _route([(270, 420), (270, 330), (270, 290), (272, 250), (300, 205), (345, 175), (380, 180)], 80)
DIGEST_PATH = _route([(270, 738), (268, 676), (265, 616), (262, 588)], 60)


def s29_anatomy(T, lt, p):
    """Clean clinical comparison: two separate systems, no internal connection."""
    bg = grad_map(np.clip(YY / H, 0, 1), [(0, hexc('#16243f')), (1, hexc('#0c1426'))])
    grid = ((XX.astype(np.int32) % 30 == 0) | (YY.astype(np.int32) % 30 == 0))
    bg = bg + grid[..., None] * 10
    im, d = canvas(bg)
    reveal = ease_out(seg(lt, 0.0, 0.6))
    a1 = int(255 * reveal)
    pink, pink_d = hexc('#e7a1b4'), hexc('#a85872')
    brown, brown_d = hexc('#c98f62'), hexc('#7a4a2c')
    # panel frames
    for (y0, y1, c) in ((90, 455, hexc('#317DC5')), (500, 775, hexc('#C97B83'))):
        d.rounded_rectangle((28, y0, W - 28, y1), 16, outline=mix((20, 30, 50), c, reveal), width=2)
    # ---- female reproductive tract (schematic, frontal)
    cx = 270
    # vaginal canal
    d.rounded_rectangle((cx - 22, 300, cx + 22, 430), 14, fill=pink_d)
    d.rounded_rectangle((cx - 15, 302, cx + 15, 428), 10, fill=pink)
    # cervix
    poly(d, [(cx - 34, 300), (cx + 34, 300), (cx + 22, 272), (cx - 22, 272)], pink_d)
    d.line([(cx, 274), (cx, 300)], fill=hexc('#5a2a3a'), width=3)
    # uterus (inverted pear)
    ut = [(cx - 26, 272), (cx - 70, 215), (cx - 74, 180), (cx - 50, 160), (cx, 165), (cx + 50, 160), (cx + 74, 180), (cx + 70, 215), (cx + 26, 272)]
    poly(d, ut, pink_d, hexc('#5a2a3a'), 2)
    cav = [(cx - 8, 268), (cx - 42, 205), (cx - 44, 185), (cx, 190), (cx + 44, 185), (cx + 42, 205), (cx + 8, 268)]
    poly(d, cav, pink)
    # fallopian tubes + fimbriae + ovaries
    for sg in (-1, 1):
        tube = [(cx + sg * 60, 178), (cx + sg * 95, 170), (cx + sg * 125, 165), (cx + sg * 150, 175), (cx + sg * 168, 200)]
        d.line(tube, fill=pink_d, width=12, joint="curve")
        d.line(tube, fill=pink, width=7, joint="curve")
        for f in range(5):
            ang = math.pi / 2 + sg * (f - 2) * 0.35
            fx, fy = cx + sg * 168, 200
            d.line([(fx, fy), (fx + math.cos(ang) * 16 * sg, fy + math.sin(ang) * 14)], fill=pink, width=3)
        poly(d, ell_pts(cx + sg * 145, 232, 24, 16, sg * 0.4), hexc('#d9b0c4'), hexc('#5a2a3a'), 2)
    # egg inside the right tube (ampulla)
    glow = 0.6 + 0.4 * math.sin(T * 5)
    fert = smooth(seg(T, 63.4, 64.0))
    im = soft_glow(im, cx + 112, 167, 30 + 20 * fert, hexc('#F6B955'), 0.5 * glow + 0.4 * fert)
    d = ImageDraw.Draw(im)
    disc(d, cx + 112, 167, 9, hexc('#fff1c8'))
    disc(d, cx + 112, 167, 7, hexc('#F6B955'))
    # ---- digestive: sigmoid colon -> rectum -> anal canal (schematic)
    DY = 26
    col_pts = [(110, 520 + DY), (150, 540 + DY), (190, 535 + DY), (230, 555 + DY), (255, 585 + DY)]
    d.line(col_pts, fill=brown_d, width=40, joint="curve")
    d.line(col_pts, fill=brown, width=30, joint="curve")
    rect = [(x, y + DY) for x, y in [(240, 570), (300, 570), (318, 620), (310, 680), (285, 705), (255, 705), (230, 680), (222, 620)]]
    poly(d, rect, brown_d)
    poly(d, [(x + (270 - x) * 0.18, y + (640 + DY - y) * 0.12) for x, y in rect], brown)
    d.rounded_rectangle((258, 700 + DY, 282, 735 + DY), 8, fill=brown_d)
    d.rounded_rectangle((263, 702 + DY, 277, 733 + DY), 6, fill=brown)
    # haustra hints
    for x, y in col_pts[1:-1]:
        d.line([(x - 8, y - 14), (x + 8, y + 14)], fill=brown_d, width=2)
    # ---- animated routes
    k1 = smooth(seg(T, 59.7, 62.9))
    pts = REPRO_PATH[:max(2, int(k1 * len(REPRO_PATH)))]
    if k1 > 0.02:
        d.line(pts, fill=hexc('#51D8F2'), width=3)
        disc(d, pts[-1][0], pts[-1][1], 5, (255, 255, 255))
    k2 = smooth(seg(T, 60.3, 61.9))
    pts2 = DIGEST_PATH[:max(2, int(k2 * len(DIGEST_PATH)))]
    if k2 > 0.02:
        d.line(pts2, fill=hexc('#51D8F2'), width=3)
        disc(d, pts2[-1][0], pts2[-1][1], 5, (255, 255, 255))
    # dead end + barrier
    x_k = smooth(seg(T, 61.9, 62.3))
    if x_k > 0:
        r = 14 * x_k
        for sgn in (-1, 1):
            d.line([(262 - r, 566 - r * sgn), (262 + r, 566 + r * sgn)], fill=hexc('#ff5a6a'), width=5)
    by = 478
    for xx in range(40, W - 40, 22):
        d.line([(xx, by), (xx + 12, by)], fill=mix((20, 30, 50), hexc('#ff8a96'), x_k), width=3)
    txt = []
    if reveal > 0.05:
        A = int(255 * reveal)
        txt += [('REPRODUCTIVE TRACT', 270, 112, 40, (140, 200, 255), A, 'mt', 'Inter-Bold.otf'),
                ('DIGESTIVE TRACT', 270, 508, 40, (240, 170, 160), A, 'mt', 'Inter-Bold.otf'),
                ('CERVIX', 330, 290, 24, (230, 230, 240), A, 'lm', 'Inter-SemiBold.otf'),
                ('UTERUS', 190, 150, 24, (230, 230, 240), A, 'rm', 'Inter-SemiBold.otf'),
                ('FALLOPIAN TUBE', 445, 150, 22, (230, 230, 240), A, 'mm', 'Inter-SemiBold.otf'),
                ('EGG', 382, 196, 24, (255, 214, 120), A, 'lm', 'Inter-Bold.otf'),
                ('RECTUM', 330, 666, 24, (230, 230, 240), A, 'lm', 'Inter-SemiBold.otf'),
                ('ANAL CANAL', 296, 750, 22, (230, 230, 240), A, 'lm', 'Inter-SemiBold.otf'),
                ('COLON', 108, 588, 22, (230, 230, 240), A, 'lm', 'Inter-SemiBold.otf')]
    if x_k > 0:
        txt.append(('NO INTERNAL CONNECTION', 270, 478, 34, (255, 140, 150), int(255 * x_k), 'mm', 'Inter-ExtraBold.otf'))
    # compress layout vertically (keeps DIGESTIVE TRACT clear of subtitles)
    top = im.crop((0, 80, W, H)).resize((W, int((H - 80) * 0.9)), Image.BILINEAR)
    out = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    out.paste(top, (0, 80))
    txt = [(t_[0], t_[1], 80 + (t_[2] - 80) * 0.9) + t_[3:] for t_ in txt]
    return out, dict(sat=1.0, fade=smooth(seg(lt, 5.95, 6.15))), txt


def s30_over(T, lt, p):
    """Phase D - realisation: muted navy/blue-grey, faces emphasised."""
    arr = env_encounter(T, glow=0.5)
    im, d = canvas(arr, 5)
    sink = lt * 12
    trio(d, T, {'robito': (270, 470 + sink), 'david': (125, 540 + sink * 1.2), 'lisa': (420, 520 + sink * 0.8)},
         {'robito': face('disappointed', ly=0.9), 'david': face('tired', ly=0.6, lx=-0.2),
          'lisa': kf(lt, [(0, face('sigh', lx=-0.5)), (1.0, face('gentle', lx=-0.7))])},
         {'robito': 72, 'david': 68, 'lisa': 66},
         tilts={'robito': 0.0, 'david': -0.15, 'lisa': -0.05}, tail_speed=4, tail_amp=0.1)
    return im, dict(sat=0.62, gain=(0.86, 0.95, 1.08), lift=(6, 10, 18)), []


def _company(T, lt, d):
    draw_poop(d, 410, 810, 540, T, smile=1.0, mopen=lip('poop', T), lx=-0.8, ly=0.5, brow=0.5)
    david_f = kf(lt, [(0, face('tired', lx=0.6, ly=-0.4)), (2.4, face('awkward', lx=0.7, ly=-0.5, smile=0.5))])
    trio(d, T, {'robito': (135, 520), 'david': (85, 635), 'lisa': (205, 605)},
         {'robito': face('disappointed', ly=0.6, lx=0.3), 'david': david_f, 'lisa': face('gentle', lx=-0.8)},
         {'robito': 44, 'david': 42, 'lisa': 42}, tilts={'robito': 0.15}, tail_speed=6)


def s31_company(T, lt, p):
    arr = env_encounter(T, glow=1.0, warm=0.6)
    im, d = canvas(arr)
    _company(T, lt, d)
    return im, dict(sat=0.95, gain=(1.06, 1.0, 0.9)), []


_COMPANY_FRAME = {}


def s32_scale(T, lt, p):
    """WOW 06a - double-scale pull back: microscopic -> tissue -> light -> human world."""
    key = 'f'
    if key not in _COMPANY_FRAME:
        im0, d0 = canvas(env_encounter(71.6, glow=1.0, warm=0.6))
        _company(71.6, 3.6, d0)
        _COMPANY_FRAME[key] = im0
    base = _COMPANY_FRAME[key]
    z = math.exp(-lt * 1.5)         # zoom factor of the micro world
    # outer tissue layer at matching scale
    arr = env_mucosa(T, 300 + lt * 5, 300, max(0.6, 3.5 * z)) * 0.9
    arr += np.exp(-((radial(W / 2, H / 2, 1) - W * z * 0.42) / (8 + 30 * z)) ** 2)[..., None] * np.array(hexc('#FFE8C9'), np.float32) * 0.7
    warm = smooth(seg(lt, 0.9, 2.1))
    arr = arr * (1 - warm) + warm * grad_map(radial(W / 2, H / 2, 600), [(0, hexc('#FFE8C9')), (1, hexc('#EAB78A'))])
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    w, h = max(2, int(W * z)), max(2, int(H * z))
    small = base.resize((w, h), Image.BILINEAR)
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).ellipse((w * 0.1, h * 0.12, w * 0.9, h * 0.88), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(1, w * 0.05)))
    if lt < 0.15:
        mask = Image.new('L', (w, h), 255)
    im.paste(small, ((W - w) // 2, (H - h) // 2), mask)
    # bright abstract match-cut into sunlight
    fl = smooth(seg(lt, 2.0, 2.6))
    a = np.asarray(im).astype(np.float32)
    a = a * (1 - fl) + fl * np.array(hexc('#FFE8C9'), np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), dict(sat=1.0), []


def _leaves(d, t, dx, col=(46, 62, 40), col2=(70, 92, 56)):
    for i, (x, y, ang, L) in enumerate(((-10, 880, -0.9, 170), (40, 940, -1.2, 190), (500, 900, -2.3, 160), (560, 950, -2.0, 180))):
        x += dx
        a = ang + 0.03 * math.sin(t * 1.3 + i)
        tip = (x + math.cos(a) * L, y + math.sin(a) * L)
        nrm = (-math.sin(a), math.cos(a))
        mid = ((x + tip[0]) / 2, (y + tip[1]) / 2)
        pts = [(x, y), (mid[0] + nrm[0] * L * 0.22, mid[1] + nrm[1] * L * 0.22), tip,
               (mid[0] - nrm[0] * L * 0.22, mid[1] - nrm[1] * L * 0.22)]
        poly(d, pts, col)
        d.line([(x, y), tip], fill=col2, width=2)


def s33_couple(T, lt, p):
    """WOW 06b - the two men, warm golden-hour interior, gentle orbit."""
    orbit = lerp(-0.6, 0.4, smooth(p))
    im, d = canvas(env_interior(T, orbit), lerp(3.0, 1.0, seg(lt, 0, 1.2)))
    d = ImageDraw.Draw(im)
    dust(d, T, 70, region=(300, 100, 540, 700))
    e = smooth(seg(T, 74.55, 75.55))
    hu = lerp(118, 132, smooth(p))
    draw_couple(d, 270 + orbit * 25, 405, hu, T, embrace=e)
    fg = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    _leaves(ImageDraw.Draw(fg), T, -orbit * 90)
    fg = fg.filter(ImageFilter.GaussianBlur(2.5))
    im.paste(fg, (0, 0), fg)
    k = 1 - smooth(seg(lt, 0, 0.35))
    if k > 0:
        a = np.asarray(im).astype(np.float32) * (1 - k) + k * np.array(hexc('#FFE8C9'), np.float32)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im, dict(sat=1.02, gain=(1.04, 1.0, 0.94)), []


def s34_faces(T, lt, p):
    im, d = canvas(env_interior(T, 0.2), 7)
    d = ImageDraw.Draw(im)
    hu = lerp(300, 325, smooth(p))
    draw_couple(d, 270, 360, hu, T, embrace=1.0)
    return im, dict(sat=1.02, gain=(1.05, 1.0, 0.93)), []


def s35_final(T, lt, p):
    orbit = lerp(0.4, 0.7, p)
    im, d = canvas(env_interior(T, orbit), 1.0)
    d = ImageDraw.Draw(im)
    dust(d, T, 70, region=(300, 100, 540, 700))
    hu = lerp(150, 142, smooth(p))
    draw_couple(d, 270 + orbit * 25, 395, hu, T, embrace=1.0)
    fg = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    _leaves(ImageDraw.Draw(fg), T, -orbit * 90)
    fg = fg.filter(ImageFilter.GaussianBlur(2.5))
    im.paste(fg, (0, 0), fg)
    fade = smooth(seg(T, DURATION - 0.8, DURATION))
    return im, dict(sat=1.03, gain=(1.06, 1.0, 0.92), fade=fade), []


SHOTS = [
    (0.00, 2.50, s01_launch), (2.50, 6.50, s02_crowd), (6.50, 7.35, s03_robito), (7.35, 8.10, s04_david),
    (8.10, 9.30, s05_lisa), (9.30, 11.50, s06_mission), (11.50, 13.70, s07_egg), (13.70, 18.30, s08_current),
    (18.30, 20.80, s09_lead), (20.80, 23.20, s10_spin), (23.20, 25.90, s11_lisa_notice), (25.90, 27.40, s12_walls),
    (27.40, 30.60, s13_bacteria), (30.60, 33.20, s14_panels), (33.20, 35.00, s15_shadow), (35.00, 36.20, s16_david_eyes),
    (36.20, 38.30, s17_hopeful), (38.30, 42.10, s18_awaken), (42.10, 44.40, s19_hello), (44.40, 45.00, s20_beat),
    (45.00, 46.60, s21_react), (46.60, 49.40, s22_david_line), (49.40, 51.35, s23_turn), (51.35, 53.25, s24_robito_line),
    (53.25, 55.45, s25_sigh), (55.45, 57.20, s26_lisa_line), (57.20, 57.95, s27_poop_react), (57.95, 59.35, s28_three),
    (59.35, 65.50, s29_anatomy), (65.50, 68.00, s30_over), (68.00, 71.60, s31_company), (71.60, 74.20, s32_scale),
    (74.20, 77.50, s33_couple), (77.50, 79.95, s34_faces), (79.95, DURATION, s35_final),
]

# ---------------------------------------------------------------- subtitles
SUBS = [
    (0.00, 1.40, "Here we go again!"),
    (2.56, 6.06, "Millions of tiny swimmers begin\ntheir extraordinary journey."),
    (6.80, 8.40, "Robito, David, and Lisa"),
    (8.40, 11.36, "are ready for the greatest\nmission of their lives."),
    (12.10, 13.14, "Finding an egg!"),
    (13.78, 15.34, "The current carries them forward,"),
    (15.70, 17.82, "straight into a mysterious\nnew tunnel."),
    (18.60, 20.40, "Robito confidently leads the way."),
    (21.04, 22.88, "David can barely control his tail,"),
    (23.12, 25.42, "while Lisa notices\nsomething strange."),
    (26.00, 27.30, "The walls look different."),
    (27.30, 30.02, "Unfamiliar bacteria\nare everywhere."),
    (30.84, 32.30, "Something doesn't feel right."),
    (33.34, 35.74, "Suddenly, a gigantic shadow\nappears ahead."),
    (36.30, 37.92, "Wait... is that the egg?"),
    (38.42, 41.54, "The mysterious creature\nopens its eyes and smiles."),
    (42.22, 44.34, "“Hey, little guys!\nWelcome to my home!”"),
    (44.88, 46.16, "David looks horrified."),
    (46.76, 49.06, "“Guys... I don't think\nthat's an egg!”"),
    (49.72, 51.06, "Robito turns toward Lisa."),
    (51.58, 52.82, "“Did we take the wrong tunnel?”"),
    (53.46, 55.40, "Lisa looks around and sighs."),
    (55.50, 56.82, "“Of course we did!”"),
    (57.30, 58.82, "“This is the digestive tract!”"),
    (59.54, 62.10, "There is no internal pathway\nfrom the rectum"),
    (62.10, 65.02, "to the reproductive organs where\nfertilization normally occurs."),
    (65.76, 67.68, "Their mission is officially over."),
    (68.18, 69.66, "“Well,” says their new friend,"),
    (70.10, 71.16, "“at least you've got company!”"),
    (71.72, 73.90, "As the camera returns\nto the world outside,"),
    (74.48, 77.26, "two men embrace and smile\nwarmly at each other."),
    (77.78, 79.72, "Not every journey leads to new life."),
    (80.26, 81.72, "And that's perfectly okay."),
]


def sub_at(T):
    for i, (a, b, txt) in enumerate(SUBS):
        nxt = SUBS[i + 1][0] if i + 1 < len(SUBS) else b + 1
        end = min(b + 0.35, nxt - 0.02)
        if a - 0.05 <= T <= end:
            fade = min(1.0, (T - a + 0.05) / 0.08, (end - T) / 0.08)
            return txt, clamp(fade)
    return None, 0


def write_srt(path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    with open(path, 'w') as f:
        for i, (a, b, txt) in enumerate(SUBS):
            nxt = SUBS[i + 1][0] if i + 1 < len(SUBS) else b + 1
            f.write(f"{i + 1}\n{ts(a)} --> {ts(min(b + 0.35, nxt - 0.02))}\n{txt}\n\n")


# ---------------------------------------------------------------- compositing
def shot_at(T):
    for a, b, fn in SHOTS:
        if a <= T < b:
            return a, b, fn
    return SHOTS[-1]


def overlay(base8, texts, subtitle=None, sub_alpha=1.0):
    img = Image.fromarray(base8).convert('RGBA')
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # branding - top-left, two lines, no box
    draw_text_shadow(d, (52, 70), "Bio Pixel", font('Inter-Bold.otf', 54), sh_off=3)
    draw_text_shadow(d, (55, 132), "By Boxer", font('Inter-Medium.otf', 32), sh_off=2)
    for (txt, x, y, size, col, a, anchor, fname) in texts:
        draw_text_shadow(d, (x * PX, y * PX), txt, font(fname, size), fill=col, anchor=anchor, alpha=a, sh_off=2)
    if subtitle:
        f = font('Inter-SemiBold.otf', 56)
        lines = subtitle.split('\n')
        lh = 70
        y0 = int(OUT_H * 0.795) - (len(lines) - 1) * lh // 2
        for i, ln in enumerate(lines):
            draw_text_shadow(d, (OUT_W // 2, y0 + i * lh), ln, f, anchor='mm', outline=4, sh_off=4,
                             alpha=int(255 * sub_alpha))
    img.alpha_composite(ov)
    return np.asarray(img.convert('RGB'))


def render_frame(i):
    T = i / FPS
    a, b, fn = shot_at(T)
    lt = T - a
    p = clamp(lt / (b - a))
    im, g, texts = fn(T, lt, p)
    arr = np.asarray(im).astype(np.float32)
    arr = grade(arr, lift=g.get('lift', (0, 0, 0)), gain=g.get('gain', (1, 1, 1)), sat=g.get('sat', 1.0),
                contrast=g.get('contrast', 1.04))
    arr = vignette(arr, 0.32)
    fade = g.get('fade', 0.0)
    if fade:
        arr = arr * (1 - fade)
    a8 = upscale(pixel_quantize(arr, 30))
    clean = overlay(a8, texts)
    sub, sa = sub_at(T)
    subbed = overlay(a8, texts, sub, sa) if sub else clean
    return clean, subbed
