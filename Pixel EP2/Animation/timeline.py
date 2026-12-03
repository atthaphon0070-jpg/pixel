"""Master timeline: narration placement, camera keys and per-frame scene state."""
import json
import os
import numpy as np
from engine import Cam, cam_track, prog, smooth, window, ease_out, ease_in, bayer_dissolve, W, H
import ext_scene as E
import micro_scene as M

HERE = os.path.dirname(os.path.abspath(__file__))
DURATION = 74.0
# narration file -> start time (s) in the film
VO_OFFSETS = {1: 0.20, 2: 8.70, 3: 18.45, 4: 27.35, 5: 38.30, 6: 49.45, 7: 58.60}


def load_words():
    w = json.load(open(os.path.join(HERE, '..', 'Subtitles', 'narration_words.json')))
    out = []
    for k in sorted(w, key=int):
        for word, a, b in w[k]:
            out.append((word, a + VO_OFFSETS[int(k)], b + VO_OFFSETS[int(k)], int(k)))
    return out


# ------------------------------------------------------------------ external world
EXT_KEYS_A = [(0.0, Cam(0, 0, 1.0)), (6.8, Cam(52, -52, 1.45)), (8.5, Cam(66, -58, 1.6)), (10.0, Cam(90, -66, 4.2))]
EXT_KEYS_C = [(49.0, Cam(92, -74, 3.4)), (50.4, Cam(96, -78, 1.9)), (57.6, Cam(96, -76, 2.15)), (58.9, Cam(90, -68, 4.6))]
EXT_KEYS_E = [(69.6, Cam(90, -68, 4.2)), (73.5, Cam(0, 0, 1.0))]
THUMB_DIR = np.array([0.62, -0.78]) / np.hypot(0.62, -0.78)


def ext_cam(t):
    if t < 30:
        return cam_track(t, EXT_KEYS_A)
    if t < 65:
        return cam_track(t, EXT_KEYS_C)
    return cam_track(t, EXT_KEYS_E)


def ext_state(t):
    o, u = E.finger_xf(t)
    tipw = E.local_to_world(E.HT, o, u)
    p0 = E.local_to_world(E.HP0, o, u)
    p1 = E.local_to_world(E.HP1, o, u)
    st = dict()
    if t < 30:
        st['mode'] = 'intact' if t < 7.25 else 'pull'
        st['dry'] = 0.75
        st['hang_label'] = window(t, 3.9, 6.6, 0.3)
        Q = None
        if t >= 4.8:
            if t < 6.9:
                f = ease_out(prog(t, 4.8, 6.9))
                Q = tipw + np.array([150, -175]) * (1 - f) + np.array([2, -2])
            elif t < 7.25:
                Q = tipw + np.array([2, -2]) + np.array([-1.5, 2.0]) * smooth(prog(t, 6.9, 7.2))
            else:
                f = smooth(prog(t, 7.25, 8.35))
                f2 = smooth(prog(t, 8.35, 10.0))
                Q = tipw + np.array([0.5, 0]) + np.array([85, -78]) * f + np.array([22, -18]) * f2
                st['flap_tip'] = Q + np.array([-1.0, 1.5])
        if Q is not None:
            st['thumb'] = (Q, THUMB_DIR)
        st['tear'] = float(smooth(prog(t, 7.55, 8.15)))
        st['bead'] = float(smooth(prog(t, 8.2, 8.9)))
        st['redness'] = 0.85 * float(smooth(prog(t, 7.9, 8.8)))
        st['sting'] = [((t - 8.12) / 0.9, 1.0), ((t - 8.42) / 0.9, 0.6)]
    elif t < 65:
        st['mode'] = 'care'
        st['dry'] = 0.75 * (1 - float(smooth(prog(t, 56.2, 57.4))))
        st['redness'] = 0.25 * (1 - float(smooth(prog(t, 56.0, 58.0))))
        C = (p0 + p1) / 2 + np.array([3.0, 0.0])
        ang = np.pi + 0.35
        dirv = np.array([np.cos(ang), np.sin(ang)])
        pv = C - dirv * 40
        if 50.6 <= t < 54.2:
            enter = 1 - ease_out(prog(t, 50.6, 51.9))
            leave = ease_in(prog(t, 53.4, 54.2))
            off = np.array([170, 70]) * enter + np.array([170, 80]) * leave
            if t < 52.95:
                opening = 0.08 + 0.42 * smooth(prog(t, 51.7, 52.4))
            else:
                opening = 0.50 - 0.46 * smooth(prog(t, 52.95, 53.08)) + 0.12 * smooth(prog(t, 53.4, 53.9))
            st['scissors'] = (pv + off, ang, opening)
        cut = t >= 53.05
        st['flap_attached'] = not cut
        st['trimmed'] = cut
        if cut and t < 54.2:
            st['fall'] = (float(prog(t, 53.05, 54.1)), float(1 - prog(t, 53.6, 54.1)))
        if 54.4 <= t < 55.9:
            f = prog(t, 54.4, 55.9)
            lp = np.array([E.NW + 12, 40 + 90 * np.sin(np.pi * smooth(prog(t, 54.7, 55.6)))])
            c = E.local_to_world(lp, o, u) + np.array([180, -150]) * (ease_in(1 - prog(t, 54.4, 54.75)) + ease_in(prog(t, 55.55, 55.9)))
            st['swab'] = (c, -0.75)
        sp = []
        if 54.9 < t < 56.3:
            rng = np.random.default_rng(int(t * 10))
            for k in range(5):
                a = float(np.sin(np.pi * prog(t, 54.9 + k * 0.12, 55.6 + k * 0.14)))
                if a > 0:
                    lp = np.array([E.NW + 8 + 10 * np.sin(k * 2.1), 50 + k * 16.0])
                    sp.append((*E.local_to_world(lp, o, u), a * 0.9))
        st['sparkles'] = sp
        land = E.local_to_world(np.array([E.NW - 2, 92.0]), o, u)
        tipy0 = land[1] - 62
        if 55.4 <= t < 57.4:
            yoff = -220 * (1 - ease_out(prog(t, 55.4, 55.85))) - 240 * ease_in(prog(t, 56.6, 57.4))
            st['dropper'] = (land[0], tipy0 + yoff)
            if 55.85 <= t < 56.18:
                r = 3.8 * smooth(prog(t, 55.85, 56.12))
                st['drop'] = (np.array([land[0], tipy0 + r]), r)
            elif 56.18 <= t < 56.38:
                f = ease_in(prog(t, 56.18, 56.38))
                st['drop'] = (np.array([land[0], tipy0 + 4 + (62 - 4) * f]), 3.8)
        st['sheen'] = float(smooth(prog(t, 56.36, 57.7)))
        st['sheen_a'] = 1 - 0.5 * float(smooth(prog(t, 57.7, 58.9)))
    else:
        st['mode'] = 'healed'
        st['dry'] = 0.0
    return st


def ext_labels(t, st, cam):
    out = []
    if st['mode'] == 'care':
        a = window(t, 51.2, 58.0, 0.35)
        if a > 0:
            o, u = E.finger_xf(t)
            p = E.local_to_world(E.HP0 + np.array([4, 12]), o, u)
            out.append(dict(text="TRIM, DON'T PULL", anchor=cam.to_screen(*p), a=a, side='left', big=True))
    return out


# ------------------------------------------------------------------ micro world
MIC_KEYS_B = [(9.2, Cam(198, 196, 3.0)), (12.6, Cam(165, 300, 1.05)), (18.2, Cam(182, 292, 1.12)),
              (20.0, Cam(235, 256, 1.7)), (26.6, Cam(252, 262, 1.55)), (28.9, Cam(252, 335, 1.15)),
              (32.7, Cam(256, 350, 1.12)), (35.6, Cam(350, 720, 1.15)), (38.1, Cam(240, 256, 1.6)),
              (44.8, Cam(236, 252, 1.65)), (46.6, Cam(240, 262, 1.25)), (48.9, Cam(232, 240, 1.4)),
              (49.9, Cam(225, 220, 2.6))]
MIC_KEYS_D = [(58.0, Cam(222, 214, 2.8)), (59.6, Cam(228, 252, 1.5)), (68.6, Cam(228, 266, 1.3)), (70.6, Cam(210, 214, 3.2))]


def mic_cam(t):
    return cam_track(t, MIC_KEYS_B if t < 54 else MIC_KEYS_D)


def pain_heads(t):
    heads = []
    if t < 32.6:
        return heads
    for rep in range(5):
        for k in range(len(M.PAIN_PATHS)):
            t0 = 32.7 + rep * 0.62 + k * 0.07
            if t >= t0:
                h = (t - t0) * 300.0
                if h < M.PAIN_PATHS[k][1][-1] + 40:
                    amp = (1.0 if rep < 3 else 0.6) * (1 - 0.5 * smooth(prog(t, 36.8, 38.2)))
                    heads.append((k, h, amp))
    return heads


def mic_state(t):
    st = {}
    if t < 54:
        a1 = 200 + 65 * smooth(prog(t, 19.4, 22.0)) + 15 * smooth(prog(t, 23.5, 25.5)) + 10 * smooth(prog(t, 31.1, 32.3))
        nd = 8 + 10 * smooth(prog(t, 19.4, 22.0)) + 2 * smooth(prog(t, 23.5, 25.5)) + 4 * smooth(prog(t, 31.1, 32.3))
        st.update(a1=float(a1), nd=float(nd), flap=True,
                  lift=float(0.45 + 0.25 * smooth(prog(t, 19.4, 22.0)) + 0.15 * smooth(prog(t, 23.5, 25.5)) + 0.04 * np.sin(t * 1.3)),
                  curl=-0.5)
        st['tearfront'] = max(window(t, 19.3, 22.3, 0.3), window(t, 31.0, 32.5, 0.25))
        st['dry'] = window(t, 14.8, 18.0, 0.5)
        st['nerve_vis'] = 0.15 + 0.85 * float(smooth(prog(t, 27.6, 29.0)))
        st['nerve_glow'] = 0.6 * float(smooth(prog(t, 28.4, 29.4))) * (1 - 0.7 * float(smooth(prog(t, 37.5, 39.0))))

        def endings(i, t=t):
            a = float(smooth((t - (28.6 + (i % 30) * 0.05)) / 0.3)) * (0.55 + 0.45 * np.sin(t * 5 + i * 1.7))
            a += 0.8 * float(smooth(prog(t, 31.2, 32.6))) * (0.6 + 0.4 * np.sin(t * 17 + i))
            return a * (1 - 0.8 * float(smooth(prog(t, 37.5, 39.0))))
        st['endings'] = endings if t > 28.4 else None
        st['pulses'] = pain_heads(t)
        st['sting'] = [((t - 32.75) / 1.0, 0.7), ((t - 36.0) / 1.0, 1.0), ((t - 36.5) / 1.0, 0.7)]
        st['infl'] = float(smooth(prog(t, 42.2, 43.6)))
        st['bead'] = float(smooth(prog(t, 44.2, 45.8)))
        st['bact'] = float(smooth(prog(t, 45.0, 46.6)))
        st['bact_in'] = float(smooth(prog(t, 47.7, 49.3)))
        st['immune'] = float(smooth(prog(t, 45.6, 49.2)))
        labs = []
        wa = window(t, 9.9, 11.6, 0.25)
        if wa > 0:
            labs.append(('NAIL', 70, 226, wa, 'right'))
        st['lab_hang'] = window(t, 11.7, 13.5, 0.25)
        wa = window(t, 13.6, 15.8, 0.25)
        if wa > 0:
            labs.append(('CUTICLE AREA', 118, 202, wa, 'right'))
        wa = window(t, 20.2, 24.0, 0.3)
        if wa > 0:
            labs.append(('TORN SKIN', (M.A0 + a1) / 2 + 6, float(M.ys((M.A0 + a1) / 2)) + nd * 0.75, wa, 'right'))
        wa = window(t, 39.9, 42.6, 0.3)
        if wa > 0:
            labs.append(('OPEN WOUND', (M.A0 + a1) / 2 + 10, float(M.ys((M.A0 + a1) / 2)) + nd * 0.8, wa, 'right'))
        wa = window(t, 46.5, 49.4, 0.3)
        if wa > 0:
            labs.append(('INFECTION RISK', 205, 150, wa, 'right'))
        wa = window(t, 33.0, 35.7, 0.3)
        if wa > 0:
            hs = [h for h in st['pulses'] if h[0] == 4]
            if hs:
                k, hd, _ = hs[0]
                s, ss = M.PAIN_PATHS[k]
                idx = int(np.clip(np.searchsorted(ss, hd), 0, len(ss) - 1))
                labs.append(('PAIN SIGNAL', float(s[idx, 0]), float(s[idx, 1]), wa, 'auto'))
        st['labels'] = labs
    else:
        st.update(a1=290.0, nd=24.0, flap=False)
        st['nerve_vis'] = 0.25
        st['infl'] = 1 - float(smooth(prog(t, 65.0, 67.0)))
        st['heal'] = float(smooth(prog(t, 60.6, 68.4)) ** 0.9)
        st['film'] = float(smooth(prog(t, 59.3, 60.3))) * (1 - float(smooth(prog(t, 67.6, 69.2))))
        st['immune'] = 1 - float(smooth(prog(t, 62.5, 66.8)))
        st['bact'] = 1 - float(smooth(prog(t, 58.6, 60.8)))
        st['labels'] = []
    return st


# ------------------------------------------------------------------ frame scheduler
DISSOLVES = [(9.2, 10.0, 'E', 'M'), (49.0, 49.9, 'M', 'E'), (58.0, 58.9, 'E', 'M'), (69.6, 70.6, 'M', 'E')]


def world_at(t):
    for (a, b, w1, w2) in DISSOLVES:
        if a <= t < b:
            return (w1, w2, (t - a) / (b - a))
    if t < 9.2 or (49.9 <= t < 58.0) or t >= 70.6:
        return ('E', None, 0)
    return ('M', None, 0)


def render_world(w, t):
    if w == 'E':
        cam = ext_cam(t)
        st = ext_state(t)
        img, emis, labels, aux = E.render(t, st, cam)
        labels = labels + ext_labels(t, st, cam)
        return img, emis, labels
    cam = mic_cam(t)
    st = mic_state(t)
    return M.render(t, st, cam)


def scene(t):
    w1, w2, p = world_at(t)
    img, emis, labels = render_world(w1, t)
    if w2 is not None:
        img2, emis2, labels2 = render_world(w2, t)
        pp = float(smooth(p))
        img = bayer_dissolve(img, img2, pp)
        emis = emis * (1 - pp) + emis2 * pp
        labels = labels2 if pp > 0.5 else labels
        # bright passage glow through the dissolve
        emis = emis + np.float32(0.035 * np.sin(np.pi * pp))
    fx = dict(redflash=0.45 * float(np.exp(-((t - 8.2) / 0.22) ** 2)) + 0.25 * float(np.exp(-((t - 36.1) / 0.2) ** 2))
              + 0.18 * float(np.exp(-((t - 36.6) / 0.2) ** 2)),
              exposure=1.0 + (0.07 * np.sin(2 * np.pi * (t - 60.8) * 1.4) if 60.8 < t < 68.4 else 0.0),
              caption=window(t, 60.9, 64.6, 0.4))
    return img, emis, labels, fx
