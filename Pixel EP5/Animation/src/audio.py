"""Original cinematic-chiptune score, sound design and the final mix.

Everything is synthesised here (no samples, no third-party music).
The narration files are only placed in time and balanced, never edited.

usage: audio.py NARRATION_DIR OUT_DIR
"""
import os
import subprocess
import sys

import numpy as np
import pyloudnorm as pyln
from scipy import signal

sys.path.insert(0, os.path.dirname(__file__))
from timeline import VOICE_START, DURATION, IMPACT_T, EXTRACT_T, BPM  # noqa: E402

SR = 48000
TAIL = 3.5                      # rendered past the loop point, then wrapped
N = int((DURATION + TAIL) * SR)
NL = int(DURATION * SR)
BEAT = 60.0 / BPM
BAR = 4 * BEAT
rng = np.random.default_rng(7)


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def tt(n):
    return np.arange(n) / SR


def env_adsr(n, a=0.005, d=0.1, s=0.6, r=0.1, hold=None):
    hold = n / SR if hold is None else hold
    t = tt(n)
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    rel = np.clip(1 - (t - hold) / max(r, 1e-4), 0, 1)
    return e * np.where(t > hold, rel, 1.0)


def osc(kind, f, n, duty=0.25, phase=0.0, vib=0.0, vib_rate=5.5):
    t = tt(n)
    fm = f * (1 + vib * np.sin(2 * np.pi * vib_rate * t)) if vib else f
    ph = (np.cumsum(np.full(n, 1.0) * fm) / SR + phase) % 1.0 if vib else (f * t + phase) % 1.0
    if kind == 'pulse':
        return np.where(ph < duty, 1.0, -1.0) - (2 * duty - 1)
    if kind == 'saw':
        return 2 * ph - 1
    if kind == 'tri':
        return 4 * np.abs(ph - 0.5) - 1
    return np.sin(2 * np.pi * ph)


def lp(x, fc, order=2):
    b, a = signal.butter(order, min(fc, SR * 0.45) / (SR / 2), 'low')
    return signal.lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'high')
    return signal.lfilter(b, a, x)


def bp(x, f1, f2, order=2):
    b, a = signal.butter(order, [f1 / (SR / 2), min(f2, SR * 0.45) / (SR / 2)], 'band')
    return signal.lfilter(b, a, x)


def add(buf, x, t0, gain=1.0, pan=0.0):
    """Add mono x to a stereo buffer at time t0 with equal-power pan."""
    i0 = int(round(t0 * SR))
    if i0 >= buf.shape[1] or i0 + len(x) <= 0:
        return
    s0 = max(0, -i0)
    i0c = max(i0, 0)
    n = min(len(x) - s0, buf.shape[1] - i0c)
    a = (pan + 1) * np.pi / 4
    buf[0, i0c:i0c + n] += x[s0:s0 + n] * gain * np.cos(a)
    buf[1, i0c:i0c + n] += x[s0:s0 + n] * gain * np.sin(a)


def reverb_ir(sec=1.6, decay=3.2, seed=1):
    r = np.random.default_rng(seed)
    n = int(sec * SR)
    t = tt(n)
    ir = r.standard_normal((2, n)) * np.exp(-decay * t)[None]
    ir = np.stack([lp(ir[0], 6000), lp(ir[1], 5500)])
    ir[:, :int(0.012 * SR)] = 0
    return ir / np.sqrt((ir ** 2).sum(axis=1, keepdims=True))


IR = reverb_ir()


def reverb(st, wet=0.25):
    out = np.stack([signal.fftconvolve(st[0], IR[0])[:st.shape[1]],
                    signal.fftconvolve(st[1], IR[1])[:st.shape[1]]])
    return st + out * wet


def pingpong(st, delay, fb=0.35, mix=0.3):
    d = int(delay * SR)
    out = st.copy()
    l, r = np.zeros(st.shape[1]), np.zeros(st.shape[1])
    src = st.mean(0)
    g = mix
    for k in range(1, 6):
        sh = d * k
        if sh >= st.shape[1]:
            break
        tgt = l if k % 2 else r
        tgt[sh:] += src[:-sh] * g
        g *= fb
    out[0] += l
    out[1] += r
    return out


# ----------------------------------------------------------------- instruments
def kick(level=1.0, big=False):
    n = int((0.55 if big else 0.32) * SR)
    t = tt(n)
    f = 45 + (160 if big else 120) * np.exp(-t * 28)
    ph = np.cumsum(f) / SR
    x = np.sin(2 * np.pi * ph) * np.exp(-t * (4.5 if big else 9))
    x += 0.4 * np.exp(-t * 400) * rng.standard_normal(n) * 0.3
    return np.tanh(x * 1.6) * level


def snare(level=1.0, n_sec=0.18):
    n = int(n_sec * SR)
    t = tt(n)
    noise = bp(rng.standard_normal(n), 1200, 7000) * np.exp(-t * 22)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)
    return (noise * 0.8 + tone * 0.6) * level


def clap(level=1.0):
    n = int(0.2 * SR)
    t = tt(n)
    e = np.zeros(n)
    for k, o in enumerate((0, 0.011, 0.022)):
        e += np.exp(-np.clip(t - o, 0, None) * 120) * (t >= o)
    e += 0.6 * np.exp(-t * 18)
    return bp(rng.standard_normal(n), 900, 5000) * e * 0.6 * level


def hat(level=1.0, open_=False):
    n = int((0.22 if open_ else 0.045) * SR)
    t = tt(n)
    x = hp(rng.standard_normal(n), 7000) * np.exp(-t * (14 if open_ else 90))
    return x * level


def crash(level=1.0, sec=1.8):
    n = int(sec * SR)
    t = tt(n)
    return hp(rng.standard_normal(n), 4000) * np.exp(-t * 2.4) * level


def bass_note(m, dur, level=1.0, cutoff=700):
    n = int((dur + 0.05) * SR)
    f = midi(m)
    x = 0.6 * osc('saw', f, n) + 0.5 * osc('pulse', f * 0.5, n, 0.5) * 0.6 + 0.4 * osc('sine', f * 0.5, n)
    x = lp(x, cutoff, 2)
    return x * env_adsr(n, 0.004, 0.12, 0.7, 0.05, dur) * level


def arp_note(m, dur, level=1.0, duty=0.25, cutoff=3200):
    n = int((dur + 0.02) * SR)
    x = osc('pulse', midi(m), n, duty)
    x = lp(x, cutoff, 2)
    return x * env_adsr(n, 0.002, 0.07, 0.35, 0.02, dur) * level


def lead_note(m, dur, level=1.0, kind='pulse', cutoff=2600):
    n = int((dur + 0.08) * SR)
    x = osc(kind, midi(m), n, 0.5 if kind == 'pulse' else 0.25, vib=0.004, vib_rate=5.2)
    x = lp(x, cutoff, 2)
    return x * env_adsr(n, 0.008, 0.2, 0.75, 0.07, dur) * level


def pad_chord(notes, dur, level=1.0, cutoff=1400):
    n = int((dur + 0.6) * SR)
    L = np.zeros(n)
    R = np.zeros(n)
    for m in notes:
        f = midi(m)
        L += osc('saw', f * 1.003, n) + osc('saw', f * 0.997, n, phase=0.3)
        R += osc('saw', f * 0.998, n, phase=0.6) + osc('saw', f * 1.004, n, phase=0.1)
    e = env_adsr(n, 0.35, 0.6, 0.85, 0.55, dur)
    return np.stack([lp(L, cutoff) * e, lp(R, cutoff) * e]) * level / (2 * len(notes))


def bell(m, level=1.0, sec=1.4):
    n = int(sec * SR)
    t = tt(n)
    f = midi(m)
    mod = np.sin(2 * np.pi * f * 3.5 * t) * 2.2 * np.exp(-t * 6)
    return np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 3.2) * level


def riser(sec, level=1.0, f0=300, f1=6000):
    n = int(sec * SR)
    t = tt(n)
    x = rng.standard_normal(n)
    out = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        u = i / n
        fc = f0 * (f1 / f0) ** u
        seg = x[max(0, i - 256):i + blk]
        y = bp(seg, fc * 0.7, fc * 1.4)
        out[i:i + blk] = y[-len(out[i:i + blk]):]
    return out * (t / sec) ** 2 * level


def sub_drop(level=1.0, sec=1.2):
    n = int(sec * SR)
    t = tt(n)
    f = 30 + 50 * np.exp(-t * 3)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2) * level


# ----------------------------------------------------------------- score
AM, F, C, G, DM, E, EM = ([45, 57, 60, 64], [41, 57, 60, 65], [48, 55, 60, 64], [43, 55, 59, 62],
                          [50, 57, 62, 65], [40, 56, 59, 64], [40, 55, 59, 64])
CHORDS = [AM, AM, AM, F, C, G, AM, F, C, G, AM, F, C, G, AM, F, DM, E, DM, E, F, C, G, F, C, G, C, AM, E]
SECTION = (['hook'] * 2 + ['disc'] * 7 + ['act'] * 10 + ['ext'] * 2 + ['bright'] * 2 + ['rec'] * 4 + ['ret'] * 2)
OPEN_MOTIF = [0, 2, 3, 4, 3, 2, 1, 2, 0, 2, 3, 4, 5, 4, 3, 2]   # indices into chord tones


def chord_tones(ch, octave_shift=12):
    base = [m + octave_shift for m in ch[1:]]
    return base + [b + 12 for b in base]


def score():
    bus = {k: np.zeros((2, N)) for k in ('drums', 'bass', 'arp', 'pad', 'lead', 'fx')}
    s16 = BEAT / 4
    for bi, ch in enumerate(CHORDS):
        t0 = bi * BAR
        sec = SECTION[bi]
        tones = chord_tones(ch)
        root = ch[0]
        # ---------------- drums
        if sec == 'hook':
            if bi == 0:
                for b in (0, 1, 2):
                    add(bus['drums'], kick(0.8), t0 + b * BEAT)
                for k in range(8):           # snare build into the impact
                    add(bus['drums'], snare(0.15 + 0.08 * k, 0.09), t0 + 2 * BEAT + k * s16 * 0.5 + 0.0)
                add(bus['drums'], kick(1.2, big=True), IMPACT_T)
                add(bus['drums'], crash(0.14, 1.0), IMPACT_T)
                add(bus['fx'], sub_drop(0.9), IMPACT_T)
            else:
                for k in range(8):
                    add(bus['drums'], hat(0.22), t0 + k * BEAT / 2 + BEAT / 4, pan=0.2)
                add(bus['drums'], kick(0.6), t0)
                add(bus['fx'], riser(1.0, 0.25), t0 + 2 * BEAT)
            for k in range(16):
                add(bus['drums'], hat(0.16 if k % 2 else 0.24), t0 + k * s16, pan=-0.15)
        elif sec in ('disc',):
            add(bus['drums'], kick(0.75), t0)
            add(bus['drums'], kick(0.55), t0 + 2.5 * BEAT)
            if bi >= 4:
                add(bus['drums'], clap(0.35), t0 + BEAT)
                add(bus['drums'], clap(0.35), t0 + 3 * BEAT)
            for k in range(8):
                add(bus['drums'], hat(0.18 if k % 2 else 0.12), t0 + k * BEAT / 2, pan=0.25)
        elif sec == 'act':
            for b in range(4):
                add(bus['drums'], kick(0.9), t0 + b * BEAT)
            add(bus['drums'], kick(0.5), t0 + 3.75 * BEAT)
            add(bus['drums'], snare(0.6), t0 + BEAT)
            add(bus['drums'], snare(0.6), t0 + 3 * BEAT)
            for k in range(16):
                add(bus['drums'], hat(0.2 if k % 4 == 2 else 0.11, open_=(k % 4 == 2)), t0 + k * s16, pan=0.2)
            if bi == 9:
                add(bus['drums'], crash(0.3), t0)
        elif sec == 'ext':
            if bi == 19:
                for k in range(8):
                    add(bus['drums'], kick(0.5 + 0.04 * k), t0 + k * BEAT / 2)
                for k in range(16):
                    add(bus['drums'], snare(0.08 + 0.025 * k, 0.08), t0 + k * s16)
                add(bus['fx'], riser(2.4, 0.35, 400, 8000), t0 + 0.1)
            else:
                add(bus['fx'], crash(0.25, 0.9)[::-1], EXTRACT_T - 0.9)     # reverse swell into the pull
                add(bus['drums'], kick(1.1, big=True), EXTRACT_T)
                for k, m in enumerate((60, 64, 67, 72)):
                    add(bus['fx'], lp(bell(m, 0.12, 1.6), 1800), EXTRACT_T + k * 0.05, pan=-0.3 + 0.2 * k)
                for k in range(4, 8):
                    add(bus['drums'], hat(0.13), t0 + k * BEAT / 2, pan=0.2)
        elif sec == 'bright':
            add(bus['drums'], kick(0.7), t0)
            add(bus['drums'], kick(0.5), t0 + 2.5 * BEAT)
            add(bus['drums'], clap(0.35), t0 + 2 * BEAT)
            for k in range(8):
                add(bus['drums'], hat(0.12), t0 + k * BEAT / 2, pan=0.2)
        elif sec == 'rec':
            add(bus['drums'], kick(0.6), t0)
            add(bus['drums'], kick(0.45), t0 + 2.5 * BEAT)
            add(bus['drums'], clap(0.25), t0 + BEAT)
            add(bus['drums'], clap(0.25), t0 + 3 * BEAT)
            for k in range(8):
                add(bus['drums'], hat(0.1 if k % 2 else 0.14), t0 + k * BEAT / 2, pan=0.2)
        elif sec == 'ret':
            add(bus['drums'], kick(0.75), t0)
            add(bus['drums'], kick(0.55), t0 + 2.5 * BEAT)
            add(bus['drums'], clap(0.3), t0 + BEAT)
            add(bus['drums'], clap(0.3), t0 + 3 * BEAT)
            for k in range(16):
                add(bus['drums'], hat(0.16 if k % 2 else 0.22), t0 + k * s16, pan=-0.15)
            if bi == 28:
                add(bus['fx'], riser(1.6, 0.18, 500, 5000), t0 + 0.4)
        # ---------------- bass
        if sec == 'hook' and bi == 0:
            add(bus['bass'], bass_note(root - 12, 2.4, 0.9, 500), IMPACT_T)
        elif sec == 'act':
            pat = [0, 0, 12, 0, 0, 12, 0, 7, 0, 0, 12, 0, 0, 12, 10, 7]
            for k, iv in enumerate(pat):
                add(bus['bass'], bass_note(root + iv, s16 * 0.9, 0.55, 900), t0 + k * s16)
        elif sec in ('disc', 'ret', 'hook'):
            for k in range(8):
                iv = [0, 0, 12, 0, 0, 12, 7, 12][k]
                add(bus['bass'], bass_note(root + iv, BEAT / 2 * 0.85, 0.5, 650), t0 + k * BEAT / 2)
        elif sec == 'ext':
            if bi == 19:
                for k in range(8):
                    add(bus['bass'], bass_note(root, BEAT / 2 * 0.9, 0.45 + 0.03 * k, 500 + 80 * k), t0 + k * BEAT / 2)
            else:
                add(bus['bass'], bass_note(root, BEAT * 1.8, 0.5), t0)
                add(bus['bass'], bass_note(41, BEAT * 1.9, 0.6, 700), EXTRACT_T)   # F: brighter resolution
        else:
            for k in range(4):
                add(bus['bass'], bass_note(root + (12 if k == 2 else 0), BEAT * 0.9, 0.45, 600), t0 + k * BEAT)
        # ---------------- arps (opening motif in hook/return, flowing elsewhere)
        if sec in ('hook', 'ret'):
            for k, idx in enumerate(OPEN_MOTIF):
                add(bus['arp'], arp_note(tones[idx], s16 * 0.8, 0.22, 0.25), t0 + k * s16, pan=-0.4 if k % 2 else 0.4)
        elif sec in ('disc', 'act', 'bright', 'rec'):
            seq = [0, 1, 2, 3, 4, 3, 2, 1]
            lvl = 0.14 if sec == 'disc' else 0.12
            duty = 0.125 if sec == 'disc' else 0.25
            for k in range(16):
                m = tones[seq[k % 8]] + (12 if sec == 'rec' and k % 4 == 3 else 0)
                add(bus['arp'], arp_note(m, s16 * 0.7, lvl, duty, 2800), t0 + k * s16, pan=-0.5 if k % 2 else 0.5)
        elif sec == 'ext' and bi == 19:
            for k in range(16):
                add(bus['arp'], arp_note(tones[k % 5] + (k // 8) * 12, s16 * 0.7, 0.12, 0.25), t0 + k * s16,
                    pan=-0.4 if k % 2 else 0.4)
        # ---------------- pads
        if sec != 'hook':
            lvl = {'disc': 0.22, 'act': 0.16, 'ext': 0.2, 'bright': 0.26, 'rec': 0.3, 'ret': 0.18}[sec]
            pc = pad_chord([m + 12 for m in ch[1:]], BAR, lvl, 1600 if sec in ('rec', 'bright') else 1100)
            i0 = int(t0 * SR)
            n = min(pc.shape[1], N - i0)
            bus['pad'][:, i0:i0 + n] += pc[:, :n]
        # healing chimes in recovery
        if sec == 'rec':
            for k, iv in enumerate((0, 2, 1, 3)):
                add(bus['fx'], bell(tones[iv] + 12, 0.035, 1.0), t0 + k * BEAT + BEAT / 2, pan=-0.5 + k * 0.33)
    # ---------------- lead melody: only in narration gaps (keeps consonants clear)
    phrases = {
        26.5: [(0, 76, 2), (2, 79, 2), (4, 81, 3), (7, 79, 1), (8, 76, 2), (10, 74, 2), (12, 72, 2), (14, 74, 2),
               (16, 76, 4), (20, 72, 2), (22, 69, 6)],
        35.2: [(0, 74, 2), (2, 77, 2), (4, 76, 2), (6, 74, 2), (8, 72, 3), (11, 71, 1), (12, 68, 4), (16, 71, 4)],
        45.0: [(0, 72, 2), (2, 76, 2), (4, 79, 4), (8, 81, 4)],
        53.4: [(0, 79, 2), (2, 81, 2), (4, 84, 4), (8, 83, 2), (10, 79, 2), (12, 76, 4)],
    }
    for t0, notes in phrases.items():
        kind = 'tri' if t0 > 44 else 'pulse'
        for (st, m, du) in notes:
            add(bus['lead'], lead_note(m, du * s16, 0.2 if kind == 'pulse' else 0.28, kind), t0 + st * s16, pan=0.1)
    # buses -> effects
    bus['arp'] = pingpong(bus['arp'], 3 * BEAT / 4, 0.35, 0.28)
    bus['lead'] = reverb(pingpong(bus['lead'], 3 * BEAT / 4, 0.3, 0.2), 0.3)
    bus['pad'] = reverb(bus['pad'], 0.35)
    bus['fx'] = reverb(bus['fx'], 0.3)
    bus['drums'] = reverb(bus['drums'], 0.08)
    gains = {'drums': 0.55, 'bass': 0.5, 'arp': 0.55, 'pad': 0.6, 'lead': 0.6, 'fx': 0.6}
    music = sum(bus[k] * g for k, g in gains.items())
    music = hp(music, 30)
    return music, bus


# ----------------------------------------------------------------- sound design
def noise(n, seed=None):
    r = np.random.default_rng(seed) if seed is not None else rng
    return r.standard_normal(n)


def whoosh(sec, f0=300, f1=3000, level=1.0, rev=False):
    x = riser(sec, 1.0, f0, f1)
    n = len(x)
    t = tt(n)
    e = np.sin(np.pi * t / sec) ** 2
    y = x / (np.abs(x).max() + 1e-9) * e * level
    return y[::-1] if rev else y


def blip(f0, f1, sec, level=1.0, kind='sine'):
    n = int(sec * SR)
    t = tt(n)
    f = f0 * (f1 / f0) ** (t / sec)
    ph = np.cumsum(f) / SR
    x = np.sin(2 * np.pi * ph) if kind == 'sine' else np.sign(np.sin(2 * np.pi * ph)) * 0.5
    return x * np.exp(-t * 6 / sec) * (1 - np.exp(-t * 400)) * level


def sfx():
    impact = np.zeros((2, N))
    env = np.zeros((2, N))        # ambience
    micro = np.zeros((2, N))      # microscopic sfx
    import micro as M
    import shots_macro as SMm
    # ---- hand slide on wood (continuous across the loop seam: 56.2 .. 58 + 1.32)
    seg_t0 = 56.2
    seg_t1 = DURATION + SMm.TC
    n = int((seg_t1 - seg_t0) * SR)
    t = seg_t0 + tt(n)
    speed = np.ones(n)
    s_open = np.where(t >= 57.0, 1.0, np.clip((t - 56.2) / 0.8, 0, 1))
    speed *= s_open
    grain = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 9.3 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 2.7 * t))
    x = bp(noise(n, 3), 700, 4200) * 0.6 + bp(noise(n, 4), 150, 600) * 0.4
    fade_end = np.clip((seg_t1 - t) / 0.03, 0, 1)
    add(impact, x * speed * grain * fade_end * 0.16, seg_t0, pan=-0.1)
    # ---- skin contact, penetration and impact
    add(impact, lp(noise(int(0.12 * SR), 5), 2500) * np.exp(-tt(int(0.12 * SR)) * 30) * 0.25, SMm.TC)
    cr = bp(noise(int(0.14 * SR), 6), 600, 1800) * np.exp(-tt(int(0.14 * SR)) * 18) * 0.5
    cr *= 1 + 0.8 * np.sin(2 * np.pi * 70 * tt(len(cr)))
    add(impact, cr, SMm.T_PIERCE)
    click = hp(noise(int(0.03 * SR), 8), 2000) * np.exp(-tt(int(0.03 * SR)) * 150)
    add(impact, click * 0.9, IMPACT_T)
    add(impact, kick(0.6, big=True), IMPACT_T)
    add(impact, whoosh(0.3, 300, 1500, 0.2), IMPACT_T + 0.02, pan=0.3)     # recoil
    # ---- crash zoom and anatomical cutaways
    add(impact, whoosh(1.0, 200, 7000, 0.55), 3.0)
    for t0 in (3.55, 45.6):
        add(impact, blip(200, 900, 0.45, 0.25), t0)
    add(impact, whoosh(1.9, 200, 6000, 0.4, rev=True), 53.6)               # reverse zoom
    add(impact, blip(900, 200, 0.5, 0.25), 55.25)
    # ---- splinter drives into tissue: woody creaks and a thud
    for k, t0 in enumerate((4.1, 4.6, 5.1, 5.5)):
        cr = bp(noise(int(0.25 * SR), 10 + k), 300, 1400) * np.exp(-tt(int(0.25 * SR)) * 9) * 0.35
        cr *= 1 + 0.9 * np.sin(2 * np.pi * (40 + 10 * k) * tt(len(cr)))
        add(micro, cr, t0, pan=-0.2)
    add(micro, kick(0.35), 6.0)
    # ---- whip pans
    for (a, b) in ((13.3, 13.75), (23.4, 23.8)):
        add(impact, whoosh(b - a + 0.15, 500, 5000, 0.35), a - 0.05)
    # ---- neural signal pulses
    for t0 in M.PULSES:
        add(micro, blip(1300, 2400, 0.07, 0.10, 'square'), t0, pan=0.3)
    # ---- chemical signals: soft twinkles
    r = np.random.default_rng(12)
    for k in range(26):
        t0 = 15.0 + r.uniform(0, 5.0)
        add(micro, bell(r.choice([84, 88, 91, 96]), 0.035, 0.6), t0, pan=r.uniform(-0.7, 0.7))
    # ---- immune response accents
    for n_ in M.NEUTS:
        add(micro, blip(220, 140, 0.18, 0.18), n_['ta'], pan=0.2)            # adhesion "boop"
        sq = lp(noise(int(0.5 * SR), 20), 700) * np.sin(np.pi * tt(int(0.5 * SR)) / 0.5) * 0.25
        add(micro, sq, n_['tm0'] + 0.2, pan=-0.2)                            # squeeze through wall
    for d in M.DEBRIS + M.BACT:
        te = d['te']
        if te < 46.0 or (46.0 < te < 49):
            add(micro, blip(500, 160, 0.12, 0.09), te, pan=r.uniform(-0.5, 0.5))   # engulf "gulp"
    # ---- extraction
    tk = bell(96, 0.12, 0.4) + hp(noise(int(0.4 * SR), 30), 5000) * np.exp(-tt(int(0.4 * SR)) * 60) * 0.3
    add(impact, tk * 0.5, 39.95, pan=0.3)                                          # tweezers grip
    cr = bp(noise(int(0.5 * SR), 31), 500, 2000) * np.linspace(0.1, 0.5, int(0.5 * SR))
    add(impact, cr, EXTRACT_T - 0.47)
    pop = blip(600, 180, 0.12, 0.5) + lp(noise(int(0.12 * SR), 32), 1500) * np.exp(-tt(int(0.12 * SR)) * 50) * 0.3
    add(impact, pop, EXTRACT_T)
    add(impact, whoosh(0.3, 300, 1200, 0.12), EXTRACT_T + 0.02, pan=-0.3)
    # ---- gentle washing
    n = int(3.0 * SR)
    w = bp(noise(n, 40), 600, 6000) * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 3.1 * tt(n))))
    e = np.clip(tt(n) / 0.3, 0, 1) * np.clip((3.0 - tt(n)) / 0.5, 0, 1)
    add(env, w * e * 0.10, 41.8)
    for k in range(14):
        add(env, blip(r.uniform(500, 1200), r.uniform(1500, 2500), 0.05, 0.05), 41.9 + k * 0.19)
    # ---- healing chimes at cell divisions + DAYS LATER cue
    add(micro, bell(88, 0.12, 2.0), 46.3)
    add(micro, bell(91, 0.08, 2.0), 46.42)
    for rc in M.REPAIR:
        add(micro, bell(r.choice([79, 83, 86, 88]), 0.03, 0.8), rc['tb'] + 0.3, pan=r.uniform(-0.6, 0.6))
    # ---- biological ambience (soft low pulse + bubbles) during microscopic scenes
    n = N
    t = tt(n)
    amb = lp(noise(n, 50), 220) * 0.9 * (0.75 + 0.25 * np.sin(2 * np.pi * 1.0 * t))
    on = np.clip((t - 3.6) / 0.4, 0, 1) * np.clip((38.0 - t) / 0.3, 0, 1)
    on += np.clip((t - 40.95) / 0.1, 0, 1) * np.clip((41.75 - t) / 0.1, 0, 1)
    on += np.clip((t - 45.7) / 0.3, 0, 1) * np.clip((55.6 - t) / 0.4, 0, 1)
    env[0] += amb * on * 0.12
    env[1] += np.roll(amb, 977) * on * 0.12
    for k in range(70):
        t0 = r.uniform(4.0, 55.0)
        if 38.0 < t0 < 45.8 and not (41.0 < t0 < 41.7):
            continue
        add(env, blip(r.uniform(250, 600), r.uniform(600, 1100), 0.08, 0.035), t0, pan=r.uniform(-0.8, 0.8))
    # ---- room tone in the human-scale shots (very soft)
    room = lp(noise(N, 60), 400) * 0.03
    off = 1 - np.clip(on, 0, 1)
    env[0] += room * off
    env[1] += np.roll(room, 501) * off
    return impact, env, micro


# ----------------------------------------------------------------- mix
def load_narration(ndir):
    nar = np.zeros(N)
    for i in range(7):
        path = os.path.join(ndir, f"VOICE 0{i + 1}.mp3")
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).astype(np.float64)
        i0 = int(round(VOICE_START[i] * SR))
        nar[i0:i0 + len(x)] += x
    return nar


def speech_gate(nar, attack=0.03, release=0.35):
    win = int(0.02 * SR)
    pw = np.convolve(nar ** 2, np.ones(win) / win, mode='same')
    db = 10 * np.log10(pw + 1e-12)
    g = (db > -45).astype(float)
    # hold short gaps between words so the music does not pump
    hold = int(0.25 * SR)
    g = np.convolve(g, np.ones(hold), mode='same') > 0
    out = np.zeros(len(g))
    a = np.exp(-1 / (attack * SR))
    r_ = np.exp(-1 / (release * SR))
    # one-pole attack/release follower (vectorised in blocks)
    y = 0.0
    gg = g.astype(float)
    blk = 256
    for i in range(0, len(gg), blk):
        target = gg[i:i + blk].max()
        coef = a if target > y else r_
        coef_b = coef ** blk
        y = target + (y - target) * coef_b
        out[i:i + blk] = y
    return out


def wrap(st):
    """Fold the rendered tail past the loop point back onto the start."""
    if st.ndim == 1:
        out = st[:NL].copy()
        tail = st[NL:]
        out[:len(tail)] += tail
        return out
    out = st[:, :NL].copy()
    tail = st[:, NL:]
    out[:, :tail.shape[1]] += tail
    return out


def true_peak_db(x):
    up = signal.resample_poly(x, 4, 1, axis=-1)
    return 20 * np.log10(np.abs(up).max() + 1e-12)


def limiter(x, ceiling_db=-1.5, look=0.004, release=0.08):
    c = 10 ** (ceiling_db / 20)
    peak = np.abs(x).max(axis=0)
    la = int(look * SR)
    # running max over the look-ahead window
    win = np.lib.stride_tricks.sliding_window_view(np.pad(peak, (0, la)), la + 1).max(axis=1)
    need = np.minimum(1.0, c / (win + 1e-12))
    g = np.empty_like(need)
    rcoef = np.exp(-1 / (release * SR))
    cur = 1.0
    for i in range(0, len(need), 64):
        m = need[i:i + 64].min()
        cur = m if m < cur else 1 - (1 - cur) * rcoef ** 64
        cur = min(cur, 1.0)
        g[i:i + 64] = cur
    g = np.minimum(g, need)
    return x * g[None]


def main(ndir, out):
    os.makedirs(out, exist_ok=True)
    meter = pyln.Meter(SR)
    music, bus = score()
    impact, amb, mic = sfx()
    nar = load_narration(ndir)
    music, impact, amb, mic = map(wrap, (music, impact, amb, mic))
    nar = nar[:NL]
    gate = speech_gate(nar)
    # narration reference loudness (speech-only parts)
    nar_l = meter.integrated_loudness(np.stack([nar, nar], 1))
    # music: base level then sidechain-style ducking and a presence dip during speech
    m_l = meter.integrated_loudness(music.T)
    music = music * 10 ** ((nar_l - 15.0 - m_l) / 20)            # ~15 dB under the voice
    band = np.stack([bp(music[0], 1500, 4000), bp(music[1], 1500, 4000)])
    duck = 1 - (1 - 10 ** (-5.0 / 20)) * gate                        # -4.5 dB while speaking
    dip = (1 - 10 ** (-4.0 / 20)) * gate                              # extra -4 dB at 1.5-4 kHz
    music_d = (music - band * dip[None]) * duck[None]
    # restore a little lift in the gaps between sentences
    music_d *= (1 + 0.12 * (1 - gate))[None]
    # sfx buses (lightly ducked so they never mask words)
    sfx_duck = (1 - (1 - 10 ** (-6 / 20)) * gate)[None]
    impact_l = meter.integrated_loudness(impact.T)
    impact = impact * 10 ** ((nar_l - 9.0 - impact_l) / 20) * sfx_duck
    mic_l = meter.integrated_loudness(mic.T)
    mic = mic * 10 ** ((nar_l - 17.0 - mic_l) / 20) * sfx_duck
    amb_l = meter.integrated_loudness(amb.T)
    amb = amb * 10 ** ((nar_l - 24.0 - amb_l) / 20) * sfx_duck
    voice = np.stack([nar, nar])
    mix = voice + music_d + impact + mic + amb
    # loudness to -14 LUFS, then true-peak safe limiting
    for _ in range(3):
        L = meter.integrated_loudness(mix.T)
        g = 10 ** ((-14.0 - L) / 20)
        mix = limiter(mix * g, -1.6)
        voice, music_d, impact, mic, amb = (s * g for s in (voice, music_d, impact, mic, amb))
    L = meter.integrated_loudness(mix.T)
    tp = true_peak_db(mix)
    print(f"final integrated loudness {L:.2f} LUFS, true peak {tp:.2f} dBTP")
    print(f"narration {nar_l:.1f} LUFS(raw), music under voice by ~{15.0 + 4.5:.1f} dB during speech")

    def save(name, st):
        st = np.clip(st, -1, 1)
        data = (st.T * 32767).astype(np.int16).tobytes()
        p = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', '2', '-i', '-',
                            os.path.join(out, name)], input=data, check=True)

    save('mix_master.wav', mix)
    save('stem_narration.wav', voice)
    save('stem_music.wav', music_d)
    save('stem_sfx_impacts.wav', impact)
    save('stem_sfx_microscopic.wav', mic)
    save('stem_ambience.wav', amb)
    save('music_full_unducked.wav', music * 10 ** ((-14.0 - meter.integrated_loudness(music.T)) / 20) * 0.7)
    np.save(os.path.join(out, 'speech_gate.npy'), gate[::480].astype(np.float32))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
