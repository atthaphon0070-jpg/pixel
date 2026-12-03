"""Bio Pixel EP3 - master timeline + renderer.
Usage: python3 bp_main.py render  |  python3 bp_main.py still t1 t2 ...  |  python3 bp_main.py srt
"""
import os, sys, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from bp_core import *
import bp_external as EX
import bp_internal as IN
import bp_body as BD

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FONT_DIR = '/usr/share/fonts/opentype/inter/'
V_STARTS = [0.30, 8.90, 17.40, 26.80, 37.00, 46.55, 57.55]
T_END = 68.4
NFR = int(round(T_END * FPS))
T_IMP = EX.T_IMP
SCALE_EI = 7.0  # internal units per external px


# ====================================================================== helpers
def seg(t, a, b):
    return ease_io((t - a) / (b - a))


def shake(t, amp, seed=0):
    return (amp * (np.sin(t * 73 + seed) * 0.6 + np.sin(t * 131 + 2 * seed) * 0.4),
            amp * (np.sin(t * 89 + 1 + seed) * 0.6 + np.sin(t * 151 + seed) * 0.4))


def cam_wide(g):
    return Cam(168 + 3.0 * g, 520 - 2.0 * g, 1.0 + 0.03 * g)


def toe_axis_ext(g):
    st = EX.gait(g)
    return st['fx'] + EX.TOE_TIP_LX - 2, EX.SOLE_Y - st['lift'] - 12


def ext_to_int(cx, cy, z, g):
    tx, ty = toe_axis_ext(g)
    return Cam(IN.tip_x() + (cx - tx) * SCALE_EI, (cy - ty) * SCALE_EI, z / SCALE_EI)


def int_to_ext(cam, g):
    tx, ty = toe_axis_ext(g)
    return Cam(tx + (cam.cx - IN.tip_x()) / SCALE_EI, ty + cam.cy / SCALE_EI, cam.zoom * SCALE_EI)


def keycam(t, keys):
    """keys: list of (time, Cam). eased interpolation between consecutive keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, ca), (tb, cb) in zip(keys, keys[1:]):
        if t <= tb:
            return lerp_cam(ca, cb, ease_io((t - ta) / (tb - ta)))
    return keys[-1][1]


def ext_frame(cam, g, t, **kw):
    img, info = EX.render_external(cam, g, t=t, **kw)
    EX.dust(img, cam, g)
    return img, info


def int_frame(cam, st):
    img, wp = IN.render_internal(cam, st)
    IN.draw_particles(img, cam, st, wp)
    return img


# ====================================================================== internal state over time
def int_state(t):
    st = dict(t=t)
    # S3 compression
    if 9.3 < t < 16.8:
        if t < 9.45:
            bx = 230.0
        elif t < 9.55:
            bx = lerp(230, 134, ease_io((t - 9.45) / 0.1) ** 0.7)
        elif t < 14.4:
            bx = 134 - 5 * sm(12.55, 12.7, t) + 1.4 * np.sin(t * 38) * np.exp(-(t - 9.55) * 1.5)
        else:
            bx = lerp(129, 260, ease_io((t - 14.4) / 2.0))
        st['block_x'] = bx
        st['shocks'] = [(t - 9.53, bx, 0, 1), (t - 9.8, bx, 0, 1), (t - 12.62, bx, 0, 1)]
        st['stress'] = sm(9.5, 9.8, t) * (1 - sm(14.4, 15.2, t))
        st['bone_force'] = 0.7 * np.exp(-max(t - 9.55, 0) * 3) * (t > 9.5) + sm(12.6, 13.0, t) * (1 - sm(14.5, 15.5, t))
    st['damage'] = sm(14.3, 15.8, t)
    st['repair'] = sm(51.5, 55.5, t)
    # S4 nerves
    if 17.0 < t < 23.9:
        st['receptors'] = 0.25 * sm(17.6, 18.4, t) + 0.9 * sm(21.0, 21.4, t)
        st['nerve_glow'] = sm(21.2, 22.0, t)
        st['signals'] = [(t - tk) * 640 for tk in (21.55, 21.85, 22.15, 22.45, 22.75)]
        st['shocks'] = [(t - 20.35, IN.tip_x(), 0, 1)]
    # S5 bruise
    if t >= 26.5:
        st['rupture'] = sm(28.3, 28.5, t) * (1 - sm(36.0, 40.0, t))
        st['leak'] = t >= 28.4
        st['bruise'] = (0.3 * sm(29.0, 32.0, t) + 0.7 * sm(33.4, 36.6, t)) * (1 - sm(53.5, 56.8, t))
        st['skin_shine'] = sm(32.0, 32.5, t) * (1 - sm(33.6, 34.2, t))
        if 28.3 < t < 30:
            st['shocks'] = [(t - 28.4, IN.RUPT[0], IN.RUPT[1], 0.25)]
    # S6 inflammation
    if t >= 37.0:
        st['inflam'] = sm(37.4, 38.6, t) * (1 - sm(52.0, 56.0, t))
        st['fluid'] = sm(39.3, 40.0, t) * (1 - sm(52.0, 55.0, t))
        st['swell'] = sm(39.6, 43.5, t) * (1 - sm(54.0, 57.2, t))
        st['sens'] = sm(43.0, 43.6, t) * (1 - sm(46.2, 47.5, t))
    # S7 healing
    if t >= 46.3:
        st['immune'] = sm(46.4, 47.0, t)
        st['clear'] = True
        st['bruise_old'] = sm(51.3, 54.5, t)
        st['sparkle'] = sm(51.3, 52.0, t) * (1 - sm(56.0, 57.5, t))
        st['heal_glow'] = sm(54.0, 57.0, t) * (1 - 0.6 * sm(59.0, 60.5, t))
    if t >= 59.5:
        st['fracture'] = sm(61.2, 62.4, t) * (1 - sm(63.1, 63.9, t))
    if t > 66:
        st['leak'] = False
    return st


INT_KEYS = [
    (7.7, Cam(150, -6, 1.32)), (9.40, Cam(60, 0, 1.30)),
    (9.52, Cam(60, 0, 1.30)), (9.62, Cam(98, 4, 1.80)),
    (10.9, Cam(102, 2, 1.95)), (11.6, Cam(122, -8, 2.7)), (12.45, Cam(124, -8, 2.8)),
    (13.0, Cam(100, 2, 2.25)), (14.3, Cam(102, 2, 2.35)), (15.0, Cam(134, 26, 3.3)), (17.25, Cam(130, 28, 3.6)),
    (17.9, Cam(112, 50, 2.7)), (19.9, Cam(30, 50, 2.6)), (20.6, Cam(138, 22, 2.4)), (22.55, Cam(136, 20, 2.55)),
]
BRUISE_KEYS = [
    (26.6, Cam(IN.RUPT[0] - 4, IN.RUPT[1] - 4, 5.2)), (28.3, Cam(IN.RUPT[0] - 4, IN.RUPT[1] - 4, 5.8)),
    (29.2, Cam(IN.RUPT[0] - 4, IN.RUPT[1] - 4, 5.8)), (31.7, Cam(IN.RUPT[0] - 6, IN.RUPT[1] - 6, 3.5)),
    (32.0, Cam(IN.RUPT[0] - 6, IN.RUPT[1] - 6, 3.5)), (33.6, Cam(110, 24, 2.0)), (36.6, Cam(108, 22, 2.15)),
    (37.6, Cam(40, 0, 1.3)), (40.0, Cam(50, 0, 1.38)), (43.0, Cam(50, 0, 1.38)), (44.0, Cam(116, 30, 2.3)),
    (46.3, Cam(118, 32, 2.45)),
    (47.1, Cam(IN.RUPT[0] - 22, 36, 2.9)), (51.0, Cam(IN.RUPT[0] - 18, 38, 3.1)),
    (53.6, Cam(IN.RUPT[0] - 18, 38, 3.1)), (56.0, Cam(40, 0, 1.25)), (59.8, Cam(46, 0, 1.36)),
    (60.6, Cam(-10, 0, 2.6)), (63.5, Cam(-6, 0, 2.75)), (64.6, Cam(80, 0, 1.25)),
]


def signal_cam(t):
    path = IN.nerve_path(1)[::-1]
    s = (t - 22.45) * 640
    (px, py), _ = poly_at(path, max(s, 0))
    k = seg(t, 22.55, 22.9)
    base = keycam(t, INT_KEYS)
    tr = Cam(px - 20, py - 10, lerp(2.5, 1.7, seg(t, 22.6, 23.7)))
    return lerp_cam(base, tr, k)


# ====================================================================== labels
LABELS = [  # start, end, text, scene-anchor key
    (1.62, 4.3, 'IMPACT', 'ext_contact'),
    (10.9, 12.6, 'SOFT TISSUE COMPRESSION', 'int_tip_soft'),
    (13.0, 14.5, 'BONE FORCE', 'int_bone'),
    (22.0, 23.6, 'PAIN SIGNAL', 'signal'),
    (24.1, 26.2, 'PAIN SIGNAL', 'body_signal'),
    (28.5, 31.6, 'RUPTURED CAPILLARIES', 'rupt'),
    (34.0, 36.6, 'BRUISE', 'bruise'),
    (38.3, 41.2, 'INFLAMMATION', 'infl'),
    (42.0, 45.0, 'SWELLING', 'swell'),
    (51.0, 54.0, 'DAYS LATER', None),
]


# ====================================================================== frame composer
def compose(t):
    """Return low-res image, extras dict (flash, aberr, anchors)."""
    ex = dict(flash=0.0, aberr=0, anchors={}, bright=1.0, flash_col=(1.0, 0.92, 0.75))
    # --------------------------------------------------- S1 hook + S2 dive (external)
    if t < 7.7:
        g = t
        dt = t - T_IMP
        cw = cam_wide(min(g, T_IMP))
        if dt < 0:
            cam = cw
        else:
            tx, ty = toe_axis_ext(g)
            punch = Cam(lerp(cw.cx, 232, 0.6), lerp(cw.cy, 548, 0.6), 1.55)
            hold = Cam(tx - 22, ty - 8, 2.25)
            if dt < 0.09:
                cam = lerp_cam(cw, punch, ease_o(dt / 0.09))
            elif t < 4.8:
                cam = lerp_cam(punch, hold, ease_io((dt - 0.09) / 2.4))
            else:
                k = ((t - 4.8) / 2.9)
                k = k ** 2.2
                dive = Cam(tx - 6, ty, 2.25 * (9.4 / 2.25) ** k)
                hold = Cam(tx - 22, ty - 8, 2.25)
                cam = Cam(lerp(hold.cx, dive.cx, min(1, k * 3)), lerp(hold.cy, dive.cy, min(1, k * 3)), dive.zoom)
            sa = 9.0 * np.exp(-dt * 5.5) if dt < 1.0 else 0.0
            sa += 1.2 * sm(4.8, 6.5, t) * (1 - sm(7.0, 7.6, t))
            cam.sx, cam.sy = shake(t, sa)
        ripple = (EX.LEG_X0, 562, dt, 7.0) if 0 <= dt < 0.9 else None
        img, info = ext_frame(cam, g, t, impact_dt=dt if dt >= 0 else None,
                              pain=sm(0.04, 0.3, dt) if dt >= 0 else 0.0, ripple=ripple)
        if 0 <= dt < 0.3:
            ex['flash'] = max(0.0, 1 - dt / 0.08) * 0.6
            ex['aberr'] = 3 if dt < 0.12 else (2 if dt < 0.3 else 0)
            # radial impact streaks
            sx, sy = cam.to_screen(EX.LEG_X0, 560)
            a = np.exp(-dt * 12)
            for k in range(12):
                ang = k / 12 * 6.283 + 0.3
                for j in range(6, 26, 2):
                    rr = (j + dt * 180) * cam.zoom * 0.6
                    glow(img, sx + np.cos(ang) * rr, sy + np.sin(ang) * rr, 1.0, C(1.0, 0.8, 0.5), a * 0.9 * (1 - j / 26))
            for k in range(3):
                glow(img, sx, sy, 10 + 30 * dt + k * 8, C(1.0, 0.65, 0.3), a * 0.5)
        ex['anchors']['ext_contact'] = cam.to_screen(EX.LEG_X0, 560)
        # dive reveal into the anatomical cross-section
        if t > 6.75:
            k = ease_io((t - 6.75) / 0.95)
            icam = ext_to_int(cam.cx, cam.cy, cam.zoom, g)
            icam.sx, icam.sy = cam.sx, cam.sy
            iimg = int_frame(icam, int_state(t))
            img = reveal(img, iimg, k)
        return img, ex
    # --------------------------------------------------- S3 / S4 internal
    if t < 23.75:
        if t < 22.55:
            cam = keycam(t, INT_KEYS)
        else:
            cam = signal_cam(t)
        sa = 0.0
        if 9.52 < t < 10.6:
            sa = 7 * np.exp(-(t - 9.52) * 4)
        if 12.6 < t < 13.3:
            sa = 4 * np.exp(-(t - 12.6) * 5)
        if 20.35 < t < 20.9:
            sa = 2.5 * np.exp(-(t - 20.35) * 5)
        cam.sx, cam.sy = shake(t, sa, 3)
        st = int_state(t)
        img = int_frame(cam, st)
        if 9.52 < t < 9.66:
            ex['flash'] = (1 - (t - 9.52) / 0.14) * 0.55
            ex['aberr'] = 2
        ex['anchors'].update(dict(int_tip_soft=cam.to_screen(140, -30), int_bone=cam.to_screen(118, 4)))
        if t >= 22.0:
            path = IN.nerve_path(1)[::-1]
            (px, py), _ = poly_at(path, max((t - 22.45) * 640, 0))
            ex['anchors']['signal'] = cam.to_screen(px, py)
        if t > 23.55:
            k = ease_io((t - 23.55) / 0.2)
            bimg = body_frame(23.75)
            img = img * (1 - k) + bimg * k
            ex['flash'] = max(ex['flash'], np.sin(k * np.pi) * 0.4)
            ex['flash_col'] = (1.0, 0.85, 0.55)
        return img, ex
    # --------------------------------------------------- S4b body
    if t < 26.6:
        img = body_frame(t, ex)
        if t > 26.35:
            k = ease_io((t - 26.35) / 0.25)
            ex['flash'] = np.sin(k * np.pi) * 0.45
            ex['flash_col'] = (1.0, 0.55, 0.5)
            if k > 0.5:
                st = int_state(26.6)
                img = img * 0 + int_frame(BRUISE_KEYS[0][1], st) * 1
        return img, ex
    # --------------------------------------------------- S5..S8 internal
    if t < 64.6:
        cam = keycam(t, BRUISE_KEYS)
        sa = 3.5 * np.exp(-(t - 28.4) * 6) if 28.4 < t < 29.4 else 0.0
        if 61.3 < t < 62.6:
            sa = 1.5
        cam.sx, cam.sy = shake(t, sa, 5)
        st = int_state(t)
        img = int_frame(cam, st)
        # time-lapse day cycle
        if 51.0 < t < 55.6:
            env = sm(51.0, 51.4, t) * (1 - sm(55.0, 55.6, t))
            ex['bright'] = 1 + 0.16 * np.sin((t - 51.0) * 2 * np.pi * 2.0) * env
            if t < 51.25:
                ex['flash'] = (1 - (t - 51.0) / 0.25) * 0.35
                ex['flash_col'] = (1.0, 0.9, 0.7)
        ex['anchors'].update(dict(rupt=cam.to_screen(IN.RUPT[0], IN.RUPT[1]),
                                  bruise=cam.to_screen(IN.RUPT[0] - 6, IN.RUPT[1] - 4),
                                  infl=cam.to_screen(60, -20), swell=cam.to_screen(120, -62)))
        return img, ex
    # --------------------------------------------------- S8 pull-back to the room (loop)
    g = t - T_END
    if t < 65.5:
        # internal zooming out + reveal back to skin
        icam = lerp_cam(BRUISE_KEYS[-1][1], Cam(150, -6, 1.32), ease_io((t - 64.6) / 0.9))
        ecam = int_to_ext(icam, g)
        st = int_state(t)
        iimg = int_frame(icam, st)
        eimg, _ = ext_frame(ecam, g, t)
        k = 1 - ease_io((t - 64.75) / 0.75)
        return reveal(eimg, iimg, k), ex
    tx, ty = toe_axis_ext(g)
    c0 = Cam(tx - 6 + (150 - IN.tip_x()) / SCALE_EI, ty - 6 / SCALE_EI, 1.32 * SCALE_EI)
    cw = cam_wide(g)
    k = ease_io((t - 65.5) / 1.5)
    cam = lerp_cam(c0, cw, k) if t < 67.0 else cw
    img, _ = ext_frame(cam, g, t)
    return img, ex


def reveal(ext_img, int_img, k):
    """Circular x-ray reveal of the internal world (k 0..1)."""
    ys, xs = np.mgrid[0:H, 0:W].astype(F32)
    d = np.sqrt((xs - W / 2) ** 2 + (ys - H / 2) ** 2)
    R = k * 420
    m = smooth(R, R - 14, d) if k > 0 else np.zeros_like(d)
    edge = np.exp(-((d - R) / 5.0) ** 2) * (0 < k < 1)
    out = ext_img * (1 - m[..., None]) + int_img * m[..., None]
    out = out + edge[..., None] * C(1.0, 0.62, 0.38) * 0.9
    return out


def body_frame(t, ex=None):
    path = BD.signal_path()
    L = poly_len(path)
    s = lerp(0, L, ease_io((t - 23.75) / 1.65) ** 0.9) if t > 23.75 else 0.0
    (px, py), _ = poly_at(path, s)
    flare = sm(25.25, 25.5, t) * (1 - 0.5 * sm(25.9, 26.4, t))
    track = Cam(px + 30, py - 40, lerp(2.2, 1.1, seg(t, 23.75, 24.9)))
    wide = Cam(0, 900, 0.345)
    k = seg(t, 24.85, 25.35)
    cam = lerp_cam(track, wide, k)
    if t > 25.9:
        foot = Cam(-115, 1725, 5.0)
        cam = lerp_cam(cam, foot, ease_io((t - 25.9) / 0.7) ** 2)
    img = BD.render_body(cam, t, s, flare)
    BD.draw_body_particles(img, cam, t, s, flare)
    if ex is not None:
        ex['anchors']['body_signal'] = cam.to_screen(px, py) if t < 25.3 else cam.to_screen(0, 112)
    return img


# ====================================================================== overlays (full-res)
def font(w, size):
    return ImageFont.truetype(FONT_DIR + {'sb': 'Inter-SemiBold.otf', 'b': 'Inter-Bold.otf', 'm': 'Inter-Medium.otf'}[w], size)


def text_rgba(lines, fnt, fill, spacing=0, shadow=True, track=0, backing=None, line_gap=10, align='center'):
    tmp = Image.new('L', (10, 10))
    dd = ImageDraw.Draw(tmp)
    sizes = []
    for ln in lines:
        w = sum(dd.textlength(ch, font=fnt) + track for ch in ln) - track if track else dd.textlength(ln, font=fnt)
        a, dsc = fnt.getmetrics()
        sizes.append((int(w), a + dsc))
    Wt = max(s[0] for s in sizes) + 60
    Ht = sum(s[1] for s in sizes) + line_gap * (len(lines) - 1) + 40
    im = Image.new('RGBA', (Wt, Ht), (0, 0, 0, 0))
    if backing:
        b = Image.new('RGBA', (Wt, Ht), (0, 0, 0, 0))
        ImageDraw.Draw(b).rounded_rectangle((8, 8, Wt - 8, Ht - 8), radius=22, fill=backing)
        im = Image.alpha_composite(im, b)
    txt = Image.new('RGBA', (Wt, Ht), (0, 0, 0, 0))
    td = ImageDraw.Draw(txt)
    y = 20
    for ln, (w, h) in zip(lines, sizes):
        x = (Wt - w) // 2 if align == 'center' else 30
        if track:
            for ch in ln:
                td.text((x, y), ch, font=fnt, fill=fill)
                x += td.textlength(ch, font=fnt) + track
        else:
            td.text((x, y), ln, font=fnt, fill=fill)
        y += h + line_gap
    if shadow:
        sh = Image.new('RGBA', (Wt, Ht), (0, 0, 0, 0))
        sh.putalpha(txt.split()[3].filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * 0.85)))
        im = Image.alpha_composite(im, sh)
    return Image.alpha_composite(im, txt)


def build_cues():
    words = json.load(open(os.path.join(ROOT, 'Subtitles', 'narration_word_timings.json')))
    cues = []
    for vi, wl in enumerate(words):
        off = V_STARTS[vi]
        cur = []
        for i, (w, a, b) in enumerate(wl):
            cur.append((w, a + off, b + off))
            txt = ' '.join(x[0] for x in cur)
            nxt_gap = (wl[i + 1][1] - b) if i + 1 < len(wl) else 9
            end_sent = w[-1] in '.?!'
            soft = w[-1] in ',' and len(txt) > 18
            if end_sent or soft or len(txt) > 34 or nxt_gap > 0.3 and len(txt) > 14 or i == len(wl) - 1:
                cues.append([cur[0][1], cur[-1][2], txt])
                cur = []
    # extend ends to bridge small gaps, keep readable min duration
    for i, c in enumerate(cues):
        nxt = cues[i + 1][0] if i + 1 < len(cues) else c[1] + 1.0
        c[1] = min(max(c[1] + 0.25, c[0] + 0.9), nxt - 0.02)
    return cues


def wrap2(txt, maxc=24):
    if len(txt) <= maxc:
        return [txt]
    ws = txt.split()
    best = None
    for i in range(1, len(ws)):
        a, b = ' '.join(ws[:i]), ' '.join(ws[i:])
        sc = max(len(a), len(b))
        if best is None or sc < best[0]:
            best = (sc, [a, b])
    return best[1]


def write_srt(cues, path):
    def ts(x):
        ms = int(round(x * 1000)); h = ms // 3600000; m = ms // 60000 % 60; s = ms // 1000 % 60
        return f'{h:02d}:{m:02d}:{s:02d},{ms % 1000:03d}'
    with open(path, 'w') as f:
        for i, (a, b, txt) in enumerate(cues, 1):
            f.write(f'{i}\n{ts(a)} --> {ts(b)}\n' + '\n'.join(wrap2(txt)) + '\n\n')


class Overlays:
    def __init__(self):
        self.cues = build_cues()
        f = font('sb', 54)
        self.sub_imgs = [text_rgba(wrap2(c[2]), f, (247, 244, 238, 255), backing=(8, 6, 10, 92), line_gap=8)
                         for c in self.cues]
        bp = text_rgba(['Bio Pixel'], font('sb', 36), (246, 240, 232, 240), track=1, align='left')
        bb = text_rgba(['By Boxer'], font('m', 24), (236, 222, 205, 215), track=1, align='left')
        brand = Image.new('RGBA', (max(bp.width, bb.width), bp.height + bb.height - 44), (0, 0, 0, 0))
        brand.alpha_composite(bp, (0, 0))
        brand.alpha_composite(bb, (0, bp.height - 44))
        self.brand = brand
        self.lab = {}
        for (_, _, txt, _) in LABELS:
            if txt not in self.lab:
                fs = 50 if txt == 'DAYS LATER' else 40
                self.lab[txt] = text_rgba([txt], font('b' if txt == 'DAYS LATER' else 'sb', fs), (255, 248, 238, 255), track=5 if txt == 'DAYS LATER' else 3)

    def apply(self, frame, t, anchors, subs=True):
        im = Image.fromarray(frame)
        im = im.convert('RGBA')
        im.alpha_composite(self.brand, (34, 92))
        dr = ImageDraw.Draw(im)
        for (a, b, txt, key) in LABELS:
            if not (a <= t <= b):
                continue
            al = min(1.0, (t - a) / 0.25, (b - t) / 0.25)
            li = self.lab[txt]
            if key is None:  # centered caption
                x = (1080 - li.width) // 2
                y = 300
                tmp = li.copy(); tmp.putalpha(tmp.split()[3].point(lambda v: int(v * al)))
                im.alpha_composite(tmp, (x, y))
                yy = y + li.height - 14
                dr.line((540 - 90 * al, yy, 540 + 90 * al, yy), fill=(255, 190, 110, int(220 * al)), width=3)
                continue
            if key not in anchors:
                continue
            ax, ay = anchors[key]
            ax, ay = ax * SCALE + 1, ay * SCALE + 1
            # label sits above-left/right of the anchor, inside safe area
            lx = ax + 70 if ax < 560 else ax - 70 - li.width + 40
            lx = int(np.clip(lx, 40, 1080 - li.width - 30))
            ly = int(np.clip(ay - 190, 230, 1250))
            tmp = li.copy(); tmp.putalpha(tmp.split()[3].point(lambda v: int(v * al)))
            im.alpha_composite(tmp, (lx, ly - int((1 - al) * 12)))
            ex_ = lx + 30 if ax < lx + 30 else lx + li.width - 30
            ey_ = ly + li.height - 16
            col = (255, 196, 120, int(230 * al))
            dr.line((ex_, ey_, ax, ay), fill=col, width=3)
            dr.ellipse((ax - 7, ay - 7, ax + 7, ay + 7), outline=col, width=3)
            dr.line((lx + 30, ey_, lx + li.width - 30, ey_), fill=col, width=3)
        if subs:
            for (a, b, txt), si in zip(self.cues, self.sub_imgs):
                if a <= t < b:
                    al = min(1.0, (t - a) / 0.08, (b - t) / 0.08)
                    tmp = si.copy(); tmp.putalpha(tmp.split()[3].point(lambda v: int(v * al)))
                    im.alpha_composite(tmp, ((1080 - si.width) // 2, 1452 - si.height // 2))
        return np.asarray(im.convert('RGB'))


# ====================================================================== final frame
def render_frame(i):
    t = i / FPS
    img, ex = compose(t)
    img = img * ex.get('bright', 1.0)
    q, bl = post(img, flash=ex['flash'], aberr=ex['aberr'], flash_col=ex['flash_col'])
    big = np.repeat(np.repeat(q, SCALE, 0), SCALE, 1)
    blb = np.asarray(Image.fromarray((np.clip(bl, 0, 1) * 255).astype(np.uint8)).resize((W * SCALE, H * SCALE), Image.BILINEAR), F32) / 255
    out = big + blb * (1 - big * 0.5)
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return out, {k: (float(v[0]), float(v[1])) for k, v in ex['anchors'].items()}


_OV = None


def worker(i):
    global _OV
    if _OV is None:
        _OV = Overlays()
    base, anchors = render_frame(i)
    t = i / FPS
    a = _OV.apply(base, t, anchors, subs=True)
    b = _OV.apply(base, t, anchors, subs=False)
    return i, a.tobytes(), b.tobytes()


def ffmpeg_pipe(path):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
                             '-pix_fmt', 'yuv420p', '-tune', 'animation', path], stdin=subprocess.PIPE)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'srt':
        write_srt(build_cues(), os.path.join(ROOT, 'Subtitles', 'Pixel_EP03_Why_Does_Stubbing_Your_Toe_Hurt_So_Much.srt'))
    elif mode == 'still':
        out = sys.argv[2]
        ts = [float(x) for x in sys.argv[3:]]
        ov = Overlays()
        tiles = []
        for t in ts:
            base, anc = render_frame(int(round(t * FPS)))
            tiles.append(ov.apply(base, t, anc))
        Image.fromarray(np.concatenate(tiles, 1)).resize((360 * len(tiles), 640)).save(out)
    elif mode == 'render':
        import multiprocessing as mp
        a0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        a1 = int(sys.argv[3]) if len(sys.argv) > 3 else NFR
        pa = ffmpeg_pipe(os.path.join(ROOT, 'Render', 'video_subs.mp4'))
        pb = ffmpeg_pipe(os.path.join(ROOT, 'Render', 'video_clean.mp4'))
        with mp.Pool(4) as pool:
            for i, a, b in pool.imap(worker, range(a0, a1), chunksize=2):
                pa.stdin.write(a); pb.stdin.write(b)
                if i % 60 == 0:
                    print('frame', i, '/', a1, flush=True)
        pa.stdin.close(); pb.stdin.close(); pa.wait(); pb.wait()
        print('done')
