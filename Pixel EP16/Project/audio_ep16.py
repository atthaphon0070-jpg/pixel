#!/usr/bin/env python3
"""BioPixel EP16 — original procedural chiptune score + synthesized sound design + mix.
All music and effects are generated here from oscillators/noise (no third-party audio).
Outputs stems to Audio_Mix/ and the final mix (pre-loudnorm) Audio_Mix/mix_premaster.wav"""
import os, math
import numpy as np
import soundfile as sf
import render_ep16 as R

SR = 48000
ROOT = R.ROOT
OUT = os.path.join(ROOT, 'Audio_Mix')
DUR = R.END
N = int(DUR * SR) + SR // 10
rng = np.random.default_rng(16)


def buf():
    return np.zeros((N, 2), np.float32)


def add(dst, sig, t0, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if i0 >= N or len(sig) == 0:
        return
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    n = min(len(sig), N - i0)
    l = math.cos((pan + 1) * math.pi / 4)
    r = math.sin((pan + 1) * math.pi / 4)
    dst[i0:i0 + n, 0] += sig[:n] * gain * l * 1.414
    dst[i0:i0 + n, 1] += sig[:n] * gain * r * 1.414


def tt(d):
    return np.arange(int(d * SR)) / SR


def env(d, a=0.005, r=0.05, sus=1.0):
    n = int(d * SR)
    e = np.ones(n) * sus
    na = max(1, int(a * SR))
    nr = max(1, int(r * SR))
    e[:na] = np.linspace(0, 1, na) * sus if na < n else e[:na]
    if nr < n:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def sq(f, d, duty=0.5, a=0.004, r=0.04, vib=0.0):
    t = tt(d)
    ph = np.cumsum(f * (1 + vib * np.sin(2 * np.pi * 5.5 * t)) / SR) if vib else f * t
    return np.where((ph % 1) < duty, 1.0, -1.0) * env(d, a, r)


def tri(f, d, a=0.004, r=0.04):
    t = tt(d)
    return (2 * np.abs(2 * ((f * t) % 1) - 1) - 1) * env(d, a, r)


def noise(d):
    return rng.uniform(-1, 1, int(d * SR))


def lp(x, fc):
    a = math.exp(-2 * math.pi * fc / SR)
    y = np.empty_like(x)
    acc = 0.0
    # vectorised one-pole via lfilter-free recursion in chunks
    from scipy.signal import lfilter
    return lfilter([1 - a], [1, -a], x)


def hp(x, fc):
    return x - lp(x, fc)


def kick(d=0.22):
    t = tt(d)
    f = 45 + 110 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14)


def snare(d=0.16):
    t = tt(d)
    return (hp(noise(d), 1200) * 0.8 + np.sin(2 * np.pi * 190 * t) * 0.4) * np.exp(-t * 22)


def hat(d=0.05):
    t = tt(d)
    return hp(noise(d), 6000) * np.exp(-t * 70)


def clank(d=0.12):
    t = tt(d)
    return (np.where((t * 1730) % 1 < 0.5, 1, -1) * 0.4 + np.where((t * 2390) % 1 < 0.5, 1, -1) * 0.3
            + hp(noise(d), 3000) * 0.4) * np.exp(-t * 35)


def mtof(m):
    return 440 * 2 ** ((m - 69) / 12)


# ================================================================== MUSIC
BPM = 136
ST = 60 / BPM / 4  # 16th
T = lambda name: getattr(R, name)
SECTIONS = [
    (0.0, T('T_S2'), 'play'), (T('T_S2'), T('T_S4'), 'myst'), (T('T_S4'), T('T_S5'), 'indus'),
    (T('T_S5'), T('T_S6'), 'enc'), (T('T_S6'), T('T_S7'), 'expl'), (T('T_S7'), T('T_S9'), 'action'),
    (T('T_S9'), T('T_S10'), 'tiptoe'), (T('T_S10'), T('T_SCREAM') - 0.2, 'tension'),
    (T('T_SCREAM') - 0.2, T('T_SCREAM') + 0.02, 'stop'), (T('T_SCREAM') + 0.02, T('T_S11'), 'tension2'),
    (T('T_S11'), R.us(16) - 0.05, 'esc'), (R.us(16) - 0.05, R.ue(16) + 0.05, 'stop'),
    (R.ue(16) + 0.05, T('T_S12'), 'esc'), (T('T_S12'), T('T_S13') - 0.15, 'chaos'),
    (T('T_S13') - 0.15, DUR + 1, 'resolve'),
]
PROG = {
    'play': [48, 43, 45, 41], 'myst': [45, 41, 43, 40], 'indus': [50, 50, 48, 46], 'enc': [50, 48, 46, 45],
    'expl': [48, 45, 41, 43], 'action': [40, 36, 38, 35], 'tiptoe': [45, 45, 44, 44], 'tension': [40, 40, 41, 41],
    'tension2': [40, 41, 42, 43], 'esc': [40, 43, 41, 46], 'chaos': [42, 45, 43, 47],
}
MINOR = {'myst', 'indus', 'enc', 'action', 'tiptoe', 'tension', 'tension2', 'esc', 'chaos'}
LEAD = {  # 16-step motifs (scale degrees, None = rest)
    'play': [0, None, 2, 4, None, 4, 7, None, 9, 7, None, 4, 2, None, 4, None],
    'myst': [7, None, None, None, 5, None, 3, None, None, None, 2, None, 0, None, None, None],
    'indus': [0, None, 0, 3, None, None, 5, None, 0, None, 7, None, 5, 3, None, None],
    'enc': [7, None, 5, None, 3, None, 5, None, 7, None, 10, None, 7, None, None, None],
    'action': [0, 3, 7, 3, 10, 7, 3, 7, 12, 10, 7, 3, 7, 10, 12, 15],
    'esc': [12, None, 10, None, 12, None, 15, None, 12, None, 10, 7, 12, None, 15, 17],
    'chaos': [12, 15, 12, 17, 12, 15, 19, 15, 12, 17, 15, 12, 19, 17, 15, 12],
}


def deg(root, dgr, minor):
    sc = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    o, k = divmod(dgr, 7) if dgr < 12 else divmod(dgr, 7)
    return root + 12 * o + sc[k]


def section_at(t):
    for a, b, s in SECTIONS:
        if a <= t < b:
            return s, a, b
    return 'resolve', DUR, DUR


def music():
    drums, bass, lead, pad = buf(), buf(), buf(), buf()
    nsteps = int(DUR / ST) + 1
    for i in range(nsteps):
        t = i * ST
        s, a, b = section_at(t)
        st = i % 16
        bar = (i // 16) % 4
        if s in ('stop', 'resolve'):
            continue
        root = PROG[s][bar]
        minor = s in MINOR
        if t + ST > b:  # keep section edges clean
            pass
        # ---- drums
        if s == 'play':
            if st in (0, 8, 10): add(drums, kick(), t, 0.9)
            if st in (4, 12): add(drums, snare(), t, 0.5)
            if st % 2 == 0: add(drums, hat(), t, 0.22, 0.3)
        elif s == 'myst':
            if st == 0: add(drums, kick(), t, 0.5)
            if st in (6, 14): add(drums, hat(0.08), t, 0.12, -0.4)
        elif s in ('indus', 'enc'):
            if st in (0, 6, 8, 14): add(drums, kick(), t, 0.8)
            if st in (4, 12): add(drums, clank(), t, 0.45, 0.2)
            if st % 2 == 1: add(drums, hat(), t, 0.14, -0.3)
        elif s == 'expl':
            if st % 4 == 2: add(drums, hat(), t, 0.12)
            if st == 0: add(drums, kick(), t, 0.4)
        elif s == 'action':
            if st % 4 == 0: add(drums, kick(), t, 1.0)
            if st in (4, 12): add(drums, snare(), t, 0.6)
            add(drums, hat(), t, 0.18 if st % 2 else 0.1, 0.3)
        elif s == 'tiptoe':
            if st in (0, 8): add(drums, kick(0.12), t, 0.3)
        elif s in ('tension', 'tension2'):
            if st % 8 == 0: add(drums, kick(0.35), t, 0.8)
            if s == 'tension2' and st % 2 == 0: add(drums, snare(0.08), t, 0.25)
        elif s == 'esc':
            if st % 4 == 0: add(drums, kick(), t, 1.0)
            if st % 4 == 2: add(drums, snare(), t, 0.45)
            add(drums, hat(), t, 0.15)
        elif s == 'chaos':
            if st % 2 == 0: add(drums, kick(0.15), t, 0.9)
            if st % 4 == 2: add(drums, snare(), t, 0.55)
            add(drums, hat(), t, 0.2, (st % 2) * 0.6 - 0.3)
        # ---- bass
        if s == 'play' and st % 2 == 0:
            add(bass, tri(mtof(root - 12 + (12 if st % 4 == 2 else 0)), ST * 1.8), t, 0.55)
        elif s == 'myst' and st % 4 == 0:
            add(bass, tri(mtof(root - 12), ST * 3.5, r=0.1), t, 0.45)
        elif s in ('indus', 'enc') and st % 2 == 0:
            add(bass, sq(mtof(root - 24), ST * 0.9, 0.25), t, 0.18)
        elif s == 'expl' and st == 0:
            add(bass, tri(mtof(root - 12), ST * 15, a=0.1, r=0.4), t, 0.35)
        elif s in ('action', 'esc', 'chaos'):
            add(bass, sq(mtof(root - 24 + (12 if st % 2 else 0)), ST * 0.9, 0.25), t, 0.16)
        elif s == 'tiptoe' and st % 4 == 0:
            add(bass, tri(mtof(root - 12 + (7 if st == 4 or st == 12 else 0)), ST * 0.8, r=0.03), t, 0.5)
        elif s in ('tension', 'tension2') and st == 0:
            add(bass, sq(mtof(root - 24), ST * 16, 0.5, a=0.3, r=0.3), t, 0.12)
        # ---- lead / arps
        if s in LEAD:
            dg = LEAD[s][st]
            if dg is not None:
                f = mtof(deg(root + 24, dg, minor))
                dur = ST * (1.6 if s in ('play', 'enc', 'esc') else (3.5 if s == 'myst' else 0.9))
                g = {'play': 0.16, 'myst': 0.13, 'indus': 0.11, 'enc': 0.13, 'action': 0.10, 'esc': 0.13, 'chaos': 0.11}[s]
                add(lead, sq(f, dur, 0.25 if s != 'myst' else 0.125, vib=0.006 if s == 'myst' else 0), t, g, 0.25)
        if s == 'myst' and st % 2 == 0:
            arp = [0, 3, 7, 12][(st // 2) % 4]
            add(pad, tri(mtof(root + 12 + arp), ST * 1.5), t, 0.10, -0.3)
        if s in ('tension', 'tension2'):
            rise = int((t - a) / (b - a + 1e-6) * 12)
            add(pad, sq(mtof(root + 24 + [0, 3, 7, 12][st % 4] + rise), ST * 0.8, 0.125), t, 0.06, -0.2)
        if s == 'tiptoe' and st in (2, 7, 10, 15):
            add(lead, sq(mtof(root + 24 + [7, 3, 10, 7][st % 4]), ST * 0.5, 0.25, r=0.02), t, 0.09, 0.3)
        if s == 'expl' and st in (0, 8):
            for k, iv in enumerate((0, 4, 7)):
                add(pad, tri(mtof(root + 12 + iv), ST * 7.5, a=0.08, r=0.2), t, 0.06, -0.4 + k * 0.4)
        if s == 'esc' and st in (0, 3, 6):
            for iv in (0, 3, 7):
                add(pad, sq(mtof(root + 12 + iv), ST * 1.2, 0.5), t, 0.05)
    # ---- comedic resolution: descending "wah-wah" + final chord
    t0 = R.T_S13 - 0.1
    for k, m in enumerate((67, 66, 65)):
        add(lead, sq(mtof(m), 0.32, 0.5, vib=0.01, r=0.1), t0 + k * 0.36, 0.14)
    add(lead, sq(mtof(64), 0.9, 0.5, vib=0.03, r=0.4), t0 + 1.08, 0.14)
    for iv in (0, 4, 7, 12):
        add(pad, tri(mtof(48 + iv), DUR - (t0 + 1.9) + 0.05, a=0.02, r=0.3), t0 + 1.9, 0.08)
    add(drums, kick(0.4), t0 + 1.9, 0.6)
    return drums, bass, lead, pad


# ================================================================== SOUND DESIGN
def whoosh(d=0.45, f0=300, f1=3000, up=True):
    x = noise(d)
    t = tt(d)
    from scipy.signal import lfilter
    y = np.zeros_like(x)
    # sweeping band via changing lowpass in blocks
    blk = 256
    out = []
    for i in range(0, len(x), blk):
        frac = i / len(x)
        fc = f0 + (f1 - f0) * (frac if up else 1 - frac)
        a = math.exp(-2 * math.pi * fc / SR)
        out.append(x[i:i + blk])
    y = lp(x, (f0 + f1) / 2)
    e = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2
    return y * e


def sweep(f0, f1, d, wave='sq', g=1.0):
    t = tt(d)
    f = f0 * (f1 / f0) ** (t / d)
    ph = np.cumsum(f) / SR
    s = np.where(ph % 1 < 0.5, 1, -1) if wave == 'sq' else np.sin(2 * np.pi * ph)
    return s * env(d, 0.005, 0.05) * g


def thump(d=0.3, f=70):
    t = tt(d)
    return np.sin(2 * np.pi * np.cumsum(f + 80 * np.exp(-t * 25)) / SR) * np.exp(-t * 12) + lp(noise(d), 400) * np.exp(-t * 20) * 0.6


def boing(d=0.45, f=300):
    t = tt(d)
    ff = f * (1 + 0.6 * np.exp(-t * 6) * np.sin(2 * np.pi * 14 * t))
    return np.sin(2 * np.pi * np.cumsum(ff) / SR) * np.exp(-t * 6)


def blip(f, d=0.06):
    return sq(f, d, 0.25, r=0.02)


def sparkle(d=0.6):
    o = np.zeros(int(d * SR))
    for k in range(8):
        s = sq(mtof(84 + [0, 4, 7, 12, 16, 19, 24, 28][k]), 0.06, 0.25, r=0.03) * (1 - k / 10)
        i = int(k * 0.05 * SR)
        o[i:i + len(s)] += s[:len(o) - i]
    return o


def rumble(d):
    t = tt(d)
    return lp(noise(d), 90) * 3 * env(d, 0.4, 0.3) * (0.7 + 0.3 * np.sin(2 * np.pi * 7 * t))


def explosion(d=0.9):
    t = tt(d)
    return (lp(noise(d), 900) * 1.4 + np.sin(2 * np.pi * np.cumsum(40 + 60 * np.exp(-t * 8)) / SR)) * np.exp(-t * 4.5)


def blorp(d=0.35):
    t = tt(d)
    f = 120 + 300 * np.exp(-t * 10) + 40 * np.sin(2 * np.pi * 18 * t)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)


def stretch(d):
    t = tt(d)
    f = 150 + 250 * (t / d) + 20 * np.sin(2 * np.pi * 9 * t)
    return sq(1, d) * 0 + np.where((np.cumsum(f) / SR) % 1 < 0.3, 1, -1) * env(d, 0.05, 0.05) * 0.5


def sfx():
    ch, ac, tr, amb = buf(), buf(), buf(), buf()
    # transitions
    add(tr, whoosh(0.5, 400, 3000), 0.0, 0.5, -0.4)
    add(tr, whoosh(0.4), 1.40, 0.4, 0.3)
    add(tr, sweep(200, 2400, 0.3, 'sin'), 2.15, 0.22)
    add(tr, whoosh(0.5), 2.35, 0.6)
    for t in (R.T_S1 - 0.05, R.T_S2 - 0.1, R.T_S3 - 0.1, R.T_XS1 - 0.05, R.T_S4 - 0.1, R.T_S6 - 0.1, R.T_S7 - 0.1,
              R.T_S8B - 0.1, R.T_S9 - 0.1, R.T_S11 - 0.1, R.T_S11B - 0.1, R.T_S13 - 0.1):
        add(tr, whoosh(0.3, 300, 2000), t, 0.25)
    add(tr, sweep(300, 3000, R.T_MIC - R.T_CZ, 'sin'), R.T_CZ, 0.25)
    add(tr, whoosh(0.4), R.T_CZ, 0.5)
    add(tr, sweep(2500, 200, 0.6, 'sin'), R.T_S12B + 0.3, 0.2)
    # action
    add(ac, thump(0.35, 80), 2.66, 0.8)
    sl = lp(noise(1.7), 1500) * np.linspace(1, 0, int(1.7 * SR)) ** 1.5
    add(ac, sl, 2.7, 0.35, 0.2)
    add(ac, blorp(0.2), R.T_DIVE + 0.2, 0.5)
    add(ac, thump(0.3, 60), R.T_MIC - 0.02, 0.6)
    add(ac, thump(0.4, 55), R.T_WBC + 0.25, 0.8, -0.5)
    add(ac, thump(0.4, 50), R.T_WBC + 0.9, 0.6, -0.4)
    add(ac, blorp(0.4), R.T_S8 + 0.4, 0.6, -0.3)
    add(ac, blorp(0.3), R.T_S8 + 0.75, 0.4, -0.2)
    for k in range(4):
        add(ac, sweep(900, 400, 0.08), R.T_S8 + 0.15 + k * 0.23, 0.12, 0.4)  # dodge blips
    for k in range(6):
        add(ac, sweep(700, 1400, 0.07), R.T_S7 + 1.5 + k * 0.45, 0.08, 0.5)
    add(ac, rumble(R.T_S11 - R.T_S10 + 0.2), R.T_S10, 0.9)
    for t0, nfr, amp in R.SHAKES:
        if t0 > R.T_S10:
            add(ac, thump(0.3, 50), t0, 0.25 * amp)
    add(ac, thump(0.6, 40), R.T_CONTACT, 1.2)
    add(ac, rumble(R.T_S12 - R.T_S11B), R.T_S11B, 1.0)
    add(ac, explosion(1.0), R.T_S12, 0.9)
    add(ac, whoosh(1.2, 500, 4000), R.T_S12 + 0.1, 0.6)
    add(ac, explosion(0.5), R.T_S12C + 0.15, 0.5)
    add(ac, sweep(300, 1600, 0.25), R.T_S12C + 0.15, 0.15)  # comedic launch
    add(ac, sweep(1600, 200, R.T_LAND - R.T_S12C - 0.2), R.T_S12C + 0.3, 0.07)
    add(ac, thump(0.3, 70), R.T_LAND, 0.7)
    # character accents
    add(ch, boing(0.4, 420), R.T_S1 + 1.0, 0.25)  # '?' pops
    add(ch, sweep(500, 260, 0.35, 'sq', 0.1), R.ws(1, 'weird') + 0.05, 1.0)
    add(ch, sparkle(), R.T_MIC + 1.1, 0.12)
    add(ch, stretch(R.T_FREE - R.T_STUCK), R.T_STUCK, 0.12)
    add(ch, boing(0.5, 260), R.T_FREE, 0.45)
    add(ch, sq(mtof(84), 0.08, 0.25) * 1, R.T_S5 + 0.12, 0.15)
    add(ch, sq(mtof(91), 0.15, 0.25), R.T_S5 + 0.2, 0.15)
    add(ch, sweep(400, 250, 0.4, 'sq', 0.1), R.T_RX, 1.0)
    add(ch, sweep(300, 120, 0.25, 'sin'), R.ws(11, 'nervously'), 0.35)  # gulp
    for k in range(5):
        add(ch, blip(mtof(76 + (k % 2) * 3)), R.us(12) + 0.1 + k * 0.45, 0.06)
    add(ch, sweep(800, 2000, 0.2), R.T_SCREAM - 0.1, 0.06)
    add(ch, sweep(200, 900, 0.18), R.us(16) - 0.02, 0.10)
    # ambience
    ext = lp(noise(DUR + 0.1), 500) * 0.25
    micro = lp(noise(DUR + 0.1), 220) * 0.5
    t = np.arange(len(ext)) / SR
    def gate(a, b, fade=0.15):
        return np.clip(np.minimum((t - a) / fade, (b - t) / fade), 0, 1)
    ext_g = gate(0, R.T_XS1) + gate(R.T_S11, R.T_S11B) + gate(R.T_S12C + 0.15, DUR + 1)
    mic_g = gate(R.T_MIC, R.T_S6) + gate(R.T_S7, R.T_S8B) + gate(R.T_S9, R.T_S11) + gate(R.T_S11B, R.T_S12B + 0.35)
    amb_sig = ext * ext_g + micro * mic_g
    for k in range(int(DUR * 4)):  # biological bubble blips
        tb = rng.uniform(0, DUR)
        i = int(tb * SR)
        if mic_g[min(i, len(mic_g) - 1)] > 0.5:
            b_ = sweep(rng.uniform(300, 700), rng.uniform(150, 300), 0.07, 'sin') * 0.25
            amb_sig[i:i + len(b_)] += b_[:len(amb_sig) - i]
    add(amb, amb_sig.astype(np.float32), 0.0, 0.35)
    return ch, ac, tr, amb


def norm_rms(x, db):
    r = np.sqrt(np.mean(x ** 2) + 1e-12)
    return x * (10 ** (db / 20) / r)


if __name__ == '__main__':
    nar, sr = sf.read(os.path.join(OUT, 'narration_timed.wav'))
    assert sr == SR
    narr = np.zeros((N, 2), np.float32)
    narr[:len(nar), 0] = nar
    narr[:len(nar), 1] = nar
    drums, bass, lead, pad = music()
    mus = drums * 0.9 + bass + lead + pad
    mus = norm_rms(mus, -23)
    ch, ac, tr, amb = sfx()
    # ducking key from narration
    a = np.abs(nar)
    blk = SR // 100
    lev = np.array([a[i:i + blk].max() if i < len(a) else 0 for i in range(0, N, blk)])
    key = (lev > 0.03).astype(float)
    sm = np.zeros_like(key)
    v = 0
    for i, k in enumerate(key):  # fast attack (30 ms), slow release (300 ms)
        v = v + (k - v) * (0.33 if k > v else 0.033)
        sm[i] = v
    duck = np.repeat(sm, blk)[:N]
    mus_g = (1 - duck * (1 - 10 ** (-13 / 20)))[:, None]   # music -13 dB further under speech
    fx_g = (1 - duck * (1 - 10 ** (-5 / 20)))[:, None]
    stems = dict(narration=narr, music=mus * mus_g, ambience=amb * fx_g, character_fx=ch * fx_g,
                 action_fx=ac * fx_g, transition_fx=tr * fx_g)
    mix = sum(stems.values())
    pk = np.abs(mix).max()
    for k, s in stems.items():
        sf.write(os.path.join(OUT, f'stem_{k}.flac'), (s / max(pk, 1) * 0.9).astype(np.float32), SR)
    mix = mix / max(pk, 1) * 0.9
    sf.write(os.path.join(OUT, 'mix_premaster.wav'), mix.astype(np.float32), SR, subtype='FLOAT')
    print('ok', mix.shape, 'speech/music check:',
          20 * np.log10(np.sqrt(np.mean(narr[duck > 0.9] ** 2)) / np.sqrt(np.mean((mus * mus_g)[duck > 0.9] ** 2))))
