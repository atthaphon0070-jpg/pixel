"""Master timeline — everything is keyed to the measured narration timings.

Narration placement (seconds on the master timeline):
  VOICE 1  0.35 -> 10.62   flame / beneath the surface
  VOICE 2 10.90 -> 20.77   thermal damage
  VOICE 3 21.10 -> 29.46   pain receptors -> nerves -> brain
  VOICE 4 29.80 -> 38.89   alarm system / spinal reflex
  VOICE 5 39.20 -> 48.68   blister
  VOICE 6 49.00 -> 59.61   repair
  VOICE 7 59.90 -> 74.35   time-lapse healing + return
  end     75.60            (loops seamlessly to frame 0)
"""
import numpy as np
from .core import *
from . import candle, tissue, nervous

FPS = 30
T_TOTAL = 75.6
N_FRAMES = int(round(T_TOTAL * FPS))
VOICE_OFFSETS = [0.35, 10.90, 21.10, 29.80, 39.20, 49.00, 59.90]


def ramp_in(t, a, b):
    return ease((t - a) / (b - a))


def window(t, a, b, fi=0.4, fo=0.4):
    return min(ease((t - a) / fi), 1 - ease((t - (b - fo)) / fo))


# ================================================================= candle world
B_REST = candle.burn_center(candle.REST_TIP)


def finger_open(t):
    """Opening action: brief accidental touch and instant withdrawal."""
    rest, touch = candle.REST_TIP, candle.TOUCH_TIP
    recoil = rest + np.array([5.0, -9.0])
    if t < 0.9:
        return rest.copy(), 0.0
    if t < 1.55:
        k = ease((t - 0.9) / 0.65)
        return rest + (touch - rest) * k, 0.0
    if t < 1.95:
        j = np.array([0.6 * np.sin(t * 60), 0.4 * np.sin(t * 47)])
        return touch + j, 1.0
    if t < 2.3:
        k = 1 - (1 - (t - 1.95) / 0.35) ** 3
        return touch + (recoil - touch) * k, max(0.0, 1 - (t - 1.95) / 0.15)
    k = ease((t - 2.3) / 1.6)
    return recoil + (rest - recoil) * k, 0.0


def candle_cam_open(t):
    keys = [(0.0, 180, 320, 1.0), (1.6, 182, 328, 1.05), (3.2, 190, 334, 1.2), (5.6, 196, 326, 1.42)]
    if t <= 5.6:
        cx, cy, z = catmull(keys, t)
        return Cam(cx, cy, z)
    tip, _ = finger_open(t)
    B = candle.burn_center(tip)
    c0 = np.array([196.0, 326.0])
    z0 = 1.42
    k = ease_io((t - 5.6) / 2.2)
    z = np.exp(np.log(z0) + (np.log(17.0) - np.log(z0)) * k)
    c = B + (c0 - B) * (z0 / z)
    return Cam(c[0], c[1], z)


def candle_cam_close(t):
    B = B_REST
    c0 = np.array([180.0, 320.0])
    k = ease_io((t - 71.0) / 3.4)
    z = np.exp(np.log(17.0) + (np.log(1.0) - np.log(17.0)) * k)
    c = B + (c0 - B) * (1.0 / z)
    return Cam(c[0], c[1], z)


# ================================================================= tissue world
TISSUE_KEYS = [
    (6.9, 6, -12, 5.5), (7.9, 4, 22, 3.3), (9.4, 0, 80, 1.75), (10.7, 0, 108, 1.25),
    (12.5, 0, 102, 1.28), (14.3, 18, 72, 1.9), (15.4, 30, 56, 3.3), (17.5, 30, 58, 3.4),
    (18.9, 6, 92, 1.5), (20.9, 0, 104, 1.3), (22.1, -22, 92, 2.1), (23.2, -18, 104, 2.15),
    (24.0, -18, 104, 2.1),
    (36.8, 0, 118, 1.6), (38.2, 0, 108, 1.32), (39.6, 0, 104, 1.3), (41.4, 0, 100, 1.45),
    (46.2, 0, 86, 1.7), (48.8, 0, 92, 1.62), (50.6, -36, 132, 2.1), (53.4, -44, 158, 2.25),
    (55.4, -76, 132, 2.5), (59.2, -92, 124, 2.6), (61.5, 0, 102, 1.32), (65.5, 0, 98, 1.3),
    (68.4, 12, 86, 2.3), (69.6, 14, 86, 2.5), (71.6, 0, 128, 0.95), (72.2, 0, 130, 0.9)]

PULSE_T0 = 22.9
PULSE_V = 190.0     # world units / s
S_START = min(tissue.NL0 - path_len(b) for b in tissue.BRANCHES)


def pulse_s(t, k=0):
    return S_START + PULSE_V * (t - PULSE_T0 - k * 0.28)


def tissue_cam(t):
    keys = [k for k in TISSUE_KEYS if (k[0] < 30) == (t < 30)]
    cx, cy, z = catmull(keys, t)
    cx += 2.5 * np.sin(t * 0.31) / max(z, 1) ** 0.5
    cy += 2.0 * np.cos(t * 0.23) / max(z, 1) ** 0.5
    # nerve-signal tracking shot
    w = ramp_in(t, 23.1, 23.9) if t < 30 else 0.0
    if w > 0:
        s = pulse_s(t)
        p = tissue.nerve_point(s, 2)
        zt = 2.1 - 0.5 * ramp_in(t, 23.2, 26.0)
        cx = lerp(cx, p[0], w)
        cy = lerp(cy, p[1] + 10, w)
        z = lerp(z, zt, w)
    return Cam(cx, cy, z)


def tissue_state(t):
    S = {}
    S['hr'] = 1.0 * ramp_in(t, 11.0, 19.8)
    S['heat_glow'] = ramp_in(t, 10.9, 12.0) * (1 - ramp_in(t, 37.0, 40.0))
    S['heat_air'] = 0.9 * (1 - ramp_in(t, 10.5, 16.0)) * ramp_in(t, 6.0, 7.5) + 0.12 * (ramp_in(t, 10.5, 16) - ramp_in(t, 16, 22))
    S['haze'] = 1.1 * S['heat_air']
    S['proteins'] = window(t, 14.4, 18.4, 0.6, 0.7)
    S['unfold'] = ramp_in(t, 15.1, 16.7)
    S['crack'] = ramp_in(t, 41.3, 43.2) * (1 - ramp_in(t, 44.0, 45.5))
    S['lift'] = 38.0 * ramp_in(t, 42.4, 46.6) * (1 - ramp_in(t, 63.4, 67.6))
    S['plasma'] = window(t, 43.3, 48.0, 0.6, 1.0)
    S['debris'] = ramp_in(t, 40.5, 42.0) * (1 - ramp_in(t, 64.0, 66.0))
    S['infl'] = 0.75 * ramp_in(t, 39.5, 46.0) + 0.25 * ramp_in(t, 49.0, 52.0)
    S['infl'] *= 1 - ramp_in(t, 63.0, 69.0)
    S['dilate'] = (0.3 * ramp_in(t, 49.0, 52.0) + 0.7 * ramp_in(t, 53.8, 55.2)) * (1 - ramp_in(t, 63.5, 69.5))
    S['flow'] = 14.0 + 16.0 * ramp_in(t, 53.8, 55.5) * (1 - ramp_in(t, 64.0, 69.5))
    S['immune'] = ramp_in(t, 51.0, 51.3) * (1 - ramp_in(t, 64.5, 66.5))
    S['derm_clear'] = ramp_in(t, 52.5, 63.0)
    S['heal_g'] = 0.7 * ramp_in(t, 49.0, 58.0) - 0.45 * ramp_in(t, 66.0, 71.0)
    S['rf'] = 102.0 * (1 - ramp_in(t, 55.0, 68.0))
    S['regen_on'] = ramp_in(t, 54.8, 55.6)
    S['mitosis'] = window(t, 55.5, 68.5, 0.6, 1.0)
    S['roof_gone'] = ramp_in(t, 64.6, 69.4)
    S['nerve_flash'] = max(0.0, 1 - (t - 22.25) / 1.2) if 22.25 <= t < 23.45 else 0.0
    pulses = []
    if 22.6 < t < 30:
        for k in range(3):
            s = pulse_s(t, k)
            if s > S_START - 5:
                pulses.append((s, 1.0 - 0.25 * k))
    S['pulses'] = pulses
    return S


def flakes(img, t, cam):
    """Old dead surface layer shedding during the time-lapse."""
    u = ramp_in(t, 65.8, 70.0)
    if u <= 0 or u >= 1:
        return
    rng = np.random.default_rng(11)
    for i in range(36):
        x0 = rng.uniform(-95, 95)
        st = rng.uniform(0, 0.7)
        k = np.clip((u - st) / 0.3, 0, 1)
        if k <= 0 or k >= 1:
            continue
        x = x0 + k * rng.uniform(-30, 30)
        y = tissue.y_surf(x0) - k * rng.uniform(60, 160)
        sx, sy = cam.screen(x, y)
        r = rng.uniform(1.2, 2.6) * max(1, cam.z * 0.6)
        blob(img, sx, sy, r, hexc('#c08070'), 0.8 * (1 - k))


# ================================================================= nervous world
NERVE_KEYS = [(25.6, 208, 372, 1.9), (26.9, 190, 340, 1.35), (28.0, 170, 270, 1.05),
              (29.6, 165, 250, 1.0), (31.5, 160, 190, 1.18), (33.4, 162, 198, 1.15),
              (34.6, 205, 375, 1.45), (36.4, 205, 378, 1.5), (37.6, 200, 382, 1.95)]


def nerve_cam(t):
    cx, cy, z = catmull(NERVE_KEYS, t)
    cx += 2.0 * np.sin(t * 0.4)
    cy += 1.5 * np.cos(t * 0.3)
    return Cam(cx, cy, z)


def nerve_state(t):
    S = {}
    pulses = []
    N = nervous
    # first pass: sensory -> spinal cord -> reflex motor (fast) ; ascending to brain (slower)
    s1 = (t - 26.05) / 0.5
    s2 = (t - 26.55) / 0.42
    s3 = (t - 26.55) / 1.2
    pulses.append((N.SENS, s1, 1.0, N.C_AMB))
    pulses.append((N.INTER, (t - 26.5) / 0.12, 0.8, N.C_AMB))
    pulses.append((N.MOTOR, s2, 1.0, N.C_TEAL))
    pulses.append((N.ASC, s3, 1.0, N.C_AMB))
    # re-emphasis of the reflex arc
    pulses.append((N.SENS, (t - 34.6) / 0.55, 0.9, N.C_AMB))
    pulses.append((N.INTER, (t - 35.15) / 0.15, 0.8, N.C_AMB))
    pulses.append((N.MOTOR, (t - 35.3) / 0.5, 0.9, N.C_TEAL))
    S['pulses'] = pulses
    S['arc_vis'] = ramp_in(t, 26.4, 26.8)
    S['asc_vis'] = ramp_in(t, 26.6, 27.8)
    S['arc_glow'] = window(t, 34.3, 37.2, 0.5, 0.8) + 0.5 * window(t, 26.5, 27.6, 0.2, 0.6)
    S['brain_glow'] = ramp_in(t, 27.6, 28.3) * (1 - 0.5 * ramp_in(t, 33.5, 35.0))
    rings = []
    for k in range(6):
        t0 = 29.8 + k * 0.62
        u = (t - t0) / 1.6
        if 0 <= u <= 1:
            rings.append((10 + u * 70, 0.7 * (1 - u)))
    if 27.75 <= t < 28.9:
        u = (t - 27.75) / 1.15
        rings.append((6 + u * 45, 0.8 * (1 - u)))
    S['rings'] = rings
    S['inset'] = ramp_in(t, 25.8, 26.3) * (1 - ramp_in(t, 36.9, 37.5))
    rest, touch = candle.REST_TIP, candle.TOUCH_TIP
    away = rest + np.array([5.0, -9.0])
    if t < 26.97:
        S['inset_tip'], S['inset_touch'] = touch.copy(), 1.0
    else:
        k = 1 - (1 - min((t - 26.97) / 0.3, 1)) ** 3
        S['inset_tip'], S['inset_touch'] = touch + (away - touch) * k, max(0.0, 1 - (t - 26.97) / 0.12)
    S['inset_burn'] = 0.35
    return S


# ================================================================= labels
def labels(t, cams):
    out = []

    def add(text, t0, t1, anchor, side, accent):
        a = window(t, t0, t1, 0.45, 0.45)
        if a > 0 and anchor is not None:
            out.append(dict(text=text, alpha=a, anchor=anchor, side=side, accent=accent))
    tc = cams.get('tissue')
    nc = cams.get('nerve')
    amber, teal = (255, 181, 74), (127, 224, 204)
    if tc is not None:
        add('EPIDERMIS', 8.7, 10.8, tc.screen(-70, 64), 'left', (240, 182, 176))
        add('THERMAL DAMAGE', 19.0, 21.0, tc.screen(28, 56), 'right', amber)
        if 23.4 < t < 26.2:
            p = tissue.nerve_point(pulse_s(t), 2)
            add('PAIN SIGNAL', 23.5, 26.1, tc.screen(p[0], p[1]), 'right', amber)
        add('BLISTER', 45.9, 48.7, tc.screen(0, tissue.y_dej(0) - 14), 'right', (242, 211, 154))
        if 51.5 < t < 55.0:
            x, y, _ = tissue.imm_pos(4, t)
            add('IMMUNE RESPONSE', 51.7, 54.8, tc.screen(x, y), 'right', teal)
        if 55.8 < t < 59.7:
            x = -(tissue_state(t)['rf'] + 14)
            add('CELL REGENERATION', 56.0, 59.6, tc.screen(x, tissue.y_dej(x) - 8), 'right', teal)
    if nc is not None:
        if 26.6 < t < 28.2:
            p = path_point(nervous.ASC, (t - 26.55) / 1.2)
            add('PAIN SIGNAL', 26.6, 28.2, nc.screen(p[0], p[1]), 'left', amber)
        add('SPINAL CORD', 27.0, 29.6, nc.screen(nervous.cord_x(300), 300), 'left', (232, 176, 196))
        add('BRAIN', 28.0, 30.4, nc.screen(118, 118), 'left', amber)
        add('SPINAL REFLEX', 34.4, 37.0, nc.screen(nervous.cord_x(372) + 2, 372), 'left', teal)
    return out


def banners(t):
    out = []
    a = window(t, 61.0, 69.9, 0.6, 0.6)
    if a > 0:
        out.append(dict(kind='timelapse', text='DAYS TO WEEKS LATER', alpha=a, progress=ramp_in(t, 62.0, 69.6)))
    a = window(t, 62.8, 69.4, 0.7, 0.7)
    if a > 0:
        out.append(dict(kind='safety', text=['Cool burns under cool running water for 20 minutes.', 'Do not pop blisters.'], alpha=a))
    return out


# ================================================================= frame composer
def _tissue(t):
    cam = tissue_cam(t)
    S = tissue_state(t)
    img = tissue.render(t, cam, S)
    tissue.overlays(img, t, cam, S)
    flakes(img, t, cam)
    return img, cam


def _slice(img_a, img_b, p, downward=True):
    """Reveal img_b over img_a with a glowing scan line (macro -> cross-section)."""
    edge = p * (H + 60) - 30
    off = 3.0 * np.sin(XS * 0.08) + 2.0 * (BAYER - 0.5)
    if downward:
        m = YS < edge + off
    else:
        m = YS > H - edge + off
    out = np.where(m[..., None], img_b, img_a)
    yl = edge if downward else H - edge
    line = np.exp(-((YS - yl - off) / 2.2) ** 2)
    out += line[..., None] * hexc('#ffb060') * 0.55
    return out


def frame(t):
    """Returns (internal image HxWx3, extra glows, labels, banners, time-lapse flicker)."""
    glows = []
    cams = {}
    if t < 7.75:
        tip, touch = finger_open(t)
        burn = ramp_in(t, 1.6, 3.6)
        cam = candle_cam_open(t)
        img, glows = candle.render(t, cam, tip, burn=burn, touch=touch)
        if touch > 0:
            sx, sy = cam.screen(*(tip + candle.AX * 2))
            glow(img, sx, sy, 14 * cam.z, hexc('#ff8a3a'), 0.5 * touch)
        if t > 6.9:
            timg, tcam = _tissue(t)
            cams['tissue'] = tcam
            img = _slice(img, timg, ease((t - 6.9) / 0.85), True)
            glows = [] if t > 7.4 else glows
    elif t < 25.6:
        img, cams['tissue'] = _tissue(t)
    elif t < 26.3:
        timg, cams['tissue'] = _tissue(t)
        ncam = nerve_cam(t)
        cams['nerve'] = ncam
        nimg = nervous.render(t, ncam, nerve_state(t))
        m = dissolve_mask(ease((t - 25.6) / 0.7), 1.0)
        img = np.where(m[..., None], nimg, timg)
    elif t < 36.7:
        ncam = nerve_cam(t)
        cams['nerve'] = ncam
        img = nervous.render(t, ncam, nerve_state(t))
    elif t < 37.6:
        ncam = nerve_cam(t)
        nimg = nervous.render(t, ncam, nerve_state(t))
        timg, cams['tissue'] = _tissue(t)
        m = dissolve_mask(ease((t - 36.7) / 0.9), 5.0)
        img = np.where(m[..., None], timg, nimg)
    elif t < 71.0:
        img, cams['tissue'] = _tissue(t)
    elif t < 71.9:
        timg, tcam = _tissue(t)
        cam = candle_cam_close(t)
        cimg, glows = candle.render(t, cam, candle.REST_TIP, burn=0.0)
        img = _slice(timg, cimg, ease((t - 71.0) / 0.9), False)
    else:
        cam = candle_cam_close(t)
        img, glows = candle.render(t, cam, candle.REST_TIP, burn=0.0)
    tl = 0.0
    if 62.2 < t < 69.6:
        tl = 0.05 * np.sin((t - 62.2) * TAU * 1.3) * window(t, 62.2, 69.6, 0.6, 0.6)
    return img, glows, labels(t, cams), banners(t), tl


TAU = 2 * np.pi
