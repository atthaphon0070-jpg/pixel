"""BioPixel EP17 audio: original chiptune score + synthesized SFX + ambience,
ducked under the untouched original narration, then loudness-normalised.

All music and effects are generated here from scratch (no samples, no
existing melodies).  Outputs:
  Audio_Mix/stems/{narration,music,sfx,ambience}.flac
  Audio_Mix/mix_premaster.wav, Audio_Mix/EP17_final_mix.wav (-14 LUFS, -1 dBTP)
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

SR = 48000
N = int(TL.DURATION * SR)
rng = np.random.default_rng(2024)
BPM = 140
BEAT = 60 / BPM


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(dur):
    return np.arange(int(dur * SR)) / SR


def adsr(n, a=0.005, d=0.05, s=0.6, r=0.05):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    na = min(na, n)
    e[:na] = np.linspace(0, 1, na) if na else e[:na]
    if nd and na < n:
        k = min(nd, n - na)
        e[na:na + k] = np.linspace(1, s, nd)[:k]
    if nr:
        k = min(nr, n)
        e[n - k:] *= np.linspace(1, 0, k)
    return e


def osc(kind, f, dur, duty=0.5, vib=0.0):
    t = tt(dur)
    ph = f * t + (vib * np.sin(2 * np.pi * 5.5 * t) / (2 * np.pi * 5.5) * f * 0.01 if vib else 0)
    ph = ph % 1.0
    if kind == 'sq':
        return np.where(ph < duty, 1.0, -1.0)
    if kind == 'tri':
        return 4 * np.abs(ph - 0.5) - 1
    if kind == 'saw':
        return 2 * ph - 1
    if kind == 'sin':
        return np.sin(2 * np.pi * ph)
    raise ValueError(kind)


def lp_fast(x, cutoff):
    """Cheap smoothing low-pass (moving average approx) for long buffers."""
    k = max(1, int(SR / cutoff / 2))
    c = np.cumsum(np.concatenate([[0], x]))
    y = (c[k:] - c[:-k]) / k
    return np.concatenate([y, np.zeros(k - 1)])[:len(x)]


class Track:
    def __init__(self):
        self.buf = np.zeros(N + SR * 2)

    def add(self, t0, sig, gain=1.0):
        i = int(t0 * SR)
        if i < 0:
            sig = sig[-i:]
            i = 0
        j = min(len(self.buf), i + len(sig))
        self.buf[i:j] += sig[:j - i] * gain


# ---------------------------------------------------------------- instruments
def lead(f, dur, vol=0.18, duty=0.25):
    n = int(dur * SR)
    return osc('sq', f, dur, duty, vib=1.0) * adsr(n, 0.004, 0.08, 0.55, 0.04) * vol


def bell(f, dur, vol=0.18):
    n = int(dur * SR)
    t = tt(dur)
    s = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.0 * t) + 0.15 * np.sin(2 * np.pi * f * 3.01 * t))
    return s * np.exp(-t * 3.5) * adsr(n, 0.002, 0.01, 1, 0.05) * vol


def bass(f, dur, vol=0.22):
    n = int(dur * SR)
    return osc('tri', f, dur) * adsr(n, 0.003, 0.06, 0.8, 0.03) * vol


def pad(freqs, dur, vol=0.07, cutoff=1800):
    n = int(dur * SR)
    s = np.zeros(n)
    for f in freqs:
        for det in (-0.004, 0.0, 0.005):
            s += osc('saw', f * (1 + det), dur)
    s = lp_fast(s, cutoff) / (len(freqs) * 3)
    return s * adsr(n, 0.35, 0.2, 0.9, 0.5) * vol * 3


def kick(vol=0.5):
    t = tt(0.22)
    f = 50 + 110 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14) * vol


def snare(vol=0.25):
    t = tt(0.16)
    nz = rng.uniform(-1, 1, len(t))
    return (nz * 0.8 + 0.4 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22) * vol


def hat(vol=0.08, dur=0.05):
    t = tt(dur)
    nz = rng.uniform(-1, 1, len(t))
    nz = nz - lp_fast(nz, 3000)
    return nz * np.exp(-t * 70) * vol


# ---------------------------------------------------------------- the score
M = Track()
# Original hero motif (scale degrees in C major, beats)
HERO = [(76, .5), (79, .5), (81, 1), (79, .5), (76, .5), (74, .5), (72, .5),
        (74, .5), (76, .5), (79, .5), (84, 1), (83, .5), (81, 1.5)]
CH_PROG = [(48, [60, 64, 67]), (53, [60, 65, 69]), (45, [57, 60, 64]), (55, [59, 62, 67])]   # C F Am G


def drums(t0, t1, pattern='full', vol=1.0):
    b = 0
    t = t0
    while t < t1 - 0.01:
        step = b % 8
        if pattern == 'full':
            if step in (0, 4):
                M.add(t, kick(0.5 * vol))
            if step in (2, 6):
                M.add(t, snare(0.22 * vol))
            M.add(t, hat(0.06 * vol))
            M.add(t + BEAT / 4, hat(0.035 * vol))
        elif pattern == 'boom':
            if step in (0, 4):
                M.add(t, kick(0.4 * vol))
            if step in (2, 6):
                M.add(t, snare(0.12 * vol))
        elif pattern == 'hats':
            M.add(t, hat(0.05 * vol))
            M.add(t + BEAT / 2, hat(0.03 * vol))
        t += BEAT / 2
        b += 1


def bassline(t0, t1, notes, div=2, vol=0.22, stacc=0.8):
    """notes: list of midi roots cycled per bar"""
    step = BEAT / div
    t, k = t0, 0
    while t < t1 - 0.01:
        bar = int((t - t0) / (BEAT * 4))
        root = notes[bar % len(notes)]
        oct_ = 12 if (k % 4 == 2 and div >= 2) else 0
        M.add(t, bass(midi(root + oct_), step * stacc, vol))
        t += step
        k += 1


def melody(t0, seq, transpose=0, vol=0.16, inst=lead, speed=1.0, tmax=None):
    t = t0
    for m, d in seq:
        dur = d * BEAT * speed
        if tmax and t >= tmax:
            break
        if m is not None:
            M.add(t, inst(midi(m + transpose), min(dur * 0.92, (tmax - t) if tmax else 9), vol))
        t += dur
    return t


def arp(t0, t1, chords, rate=4, vol=0.07, inst=None, octave=12):
    step = BEAT / rate
    t, k = t0, 0
    while t < t1 - 0.01:
        bar = int((t - t0) / (BEAT * 4))
        ch = chords[bar % len(chords)]
        n = ch[k % len(ch)] + octave
        if inst is None:
            M.add(t, lead(midi(n), step * 0.8, vol, duty=0.125))
        else:
            M.add(t, inst(midi(n), step * 1.5, vol))
        t += step
        k += 1


def score():
    # 1 OPENING rush (0 - 4.45): immediate arcade energy
    drums(0.0, TL.IMPACT_1, 'full')
    bassline(0.0, TL.IMPACT_1, [48, 48, 53, 55])
    melody(0.0, HERO, vol=0.13, tmax=TL.IMPACT_1 - 0.05)
    # impact stab
    M.add(TL.IMPACT_1, pad([48, 55, 60, 63], 0.5, 0.10, 2500))
    # 2 comedic aftermath (4.9 - 8.45): bouncy, sparse
    drums(4.95, 8.45, 'boom', 0.8)
    bassline(4.95, 8.45, [48, 43], div=1, vol=0.2, stacc=0.4)
    melody(5.2, [(72, .5), (71, .5), (70, .5), (69, 1.5), (None, 1), (67, .5), (69, .5), (72, 1)], vol=0.08, tmax=8.4)
    # 3 reveal (8.45 - 10.55): mysterious pad + ticks
    M.add(8.45, pad([45, 52, 57, 60], 2.2, 0.09, 1200))
    drums(8.45, 10.5, 'hats', 0.8)
    arp(8.45, 10.5, [[57, 60, 64, 71]], rate=4, vol=0.04)
    # 4 escape plan comedy (10.55 - 14.1): tuba-ish staccato
    drums(10.55, 14.0, 'boom', 0.9)
    bassline(10.55, 14.0, [48, 53, 48, 55], div=2, vol=0.2, stacc=0.35)
    melody(10.7, [(67, .5), (None, .5), (67, .5), (69, .5), (71, .5), (None, .5), (72, 1)] * 2, vol=0.07, tmax=14.0)
    # "sad trombone" style descending square (original)
    melody(14.1, [(67, 1), (66, 1), (65, 1), (64, 1.6)], vol=0.07, inst=lambda f, d, v: lead(f, d, v, 0.5), speed=0.5)
    M.add(14.1, pad([43, 50, 55], 1.8, 0.06, 900))
    # 5 sudden tension (16.0 - 16.9) then musical pause (16.9 - 17.55)
    M.add(16.0, pad([33, 40, 45, 46], 0.95, 0.12, 700))
    # 6 tear + current (17.55 - 20.55): A-minor pulse rising
    bassline(17.55, 20.55, [45, 45, 41, 43], div=4, vol=0.18, stacc=0.6)
    drums(18.65, 20.55, 'full', 0.7)
    t = 17.55
    for i in range(12):   # riser
        M.add(t + i * 0.25, lead(midi(57 + i), 0.22, 0.03 + i * 0.004, 0.5))
    # 7 FREEDOM (20.55 - 22.4): hero motif in full
    drums(20.55, 22.4, 'full', 1.0)
    bassline(20.55, 22.4, [48, 53], div=2)
    melody(20.55, HERO[6:], vol=0.12, tmax=22.4)
    M.add(21.24, pad([60, 64, 67, 72], 1.2, 0.08, 3000))
    # 8 anatomy (22.4 - 24.95): light clinical arps
    arp(22.4, 24.9, [[57, 60, 64, 67], [53, 57, 60, 64]], rate=4, vol=0.045)
    drums(22.4, 24.9, 'hats', 0.8)
    M.add(22.4, pad([45, 52, 57], 2.5, 0.06, 1400))
    # 9 biological speedrun (24.95 - 29.7)
    drums(24.95, 29.6, 'full', 1.0)
    bassline(24.95, 29.6, [45, 41, 43, 40], div=2, vol=0.21)
    run = [(69, .25), (72, .25), (76, .25), (72, .25), (69, .25), (72, .25), (77, .5),
           (76, .25), (74, .25), (72, .25), (71, .25), (72, .5), (74, .5)]
    tt0 = 24.95
    while tt0 < 29.5:
        tt0 = melody(tt0, run, vol=0.09, tmax=29.6)
    # 10 golden egg (29.7 - 37.37): cinematic expansion, no drums
    prog = [[48, 55, 64, 71], [53, 60, 69, 72], [45, 57, 64, 72], [55, 62, 67, 71]]
    t = 29.7
    for i, ch in enumerate(prog * 2):
        dur = 1.9
        if t >= 37.3:
            break
        M.add(t, pad(ch, dur + 0.4, 0.10, 2200))
        t += dur
    arp(29.7, 34.8, [[72, 76, 79, 83], [77, 81, 84, 88]], rate=4, vol=0.05, inst=bell, octave=0)
    melody(31.3, [(76, 1), (79, 1), (84, 2)], vol=0.08, inst=bell)
    # comedic pauses: single ticks only (34.87-35.25, 36.93-37.37)
    M.add(35.25, bell(midi(67), 0.3, 0.05))
    # 11 fertilization (37.37 - 40.8): warm resolution F -> G -> C
    M.add(37.37, pad([53, 60, 65, 69], 1.3, 0.11, 2400))
    M.add(38.6, pad([55, 62, 67, 71], 1.2, 0.11, 2400))
    M.add(39.7, pad([48, 55, 64, 72], 1.6, 0.12, 2600))
    melody(38.3, [(72, .5), (76, .5), (79, .5), (84, 2)], vol=0.08, inst=bell)
    # 12 consequence (40.8 - 45.75): soft neutral pulse
    bassline(40.85, 45.7, [45, 41, 48, 43], div=1, vol=0.12, stacc=0.7)
    M.add(40.85, pad([57, 60, 64], 2.4, 0.05, 1200))
    M.add(43.25, pad([53, 57, 60], 2.4, 0.05, 1200))
    # 13 calendar time-lapse (45.75 - 47.25)
    arp(45.75, 47.2, [[60, 64, 67, 72]], rate=8, vol=0.04)
    # 14 test reveal: short surprised accent at 48.95
    M.add(47.3, pad([57, 60, 64], 1.6, 0.05, 1300))
    M.add(48.95, pad([56, 60, 63, 68], 0.6, 0.10, 3000))
    # 15 callback of the hero motif on bells, clean ending
    melody(49.7, [(76, .5), (79, .5), (81, 1), (79, .5), (76, .5), (72, 2.5)], vol=0.10, inst=bell, speed=1.15)
    M.add(50.9, pad([48, 55, 64, 72], 2.1, 0.09, 2400))


# ---------------------------------------------------------------- SFX
S = Track()


def noise(dur):
    return rng.uniform(-1, 1, int(dur * SR))


def sweep(f0, f1, dur, kind='sin'):
    t = tt(dur)
    f = f0 * (f1 / f0) ** (t / dur)
    ph = np.cumsum(f) / SR
    return np.sin(2 * np.pi * ph) if kind == 'sin' else np.where(ph % 1 < 0.5, 1.0, -1.0)


def whoosh(dur, f0=300, f1=3000, vol=0.25):
    nz = noise(dur)
    t = tt(dur)
    out = np.zeros_like(nz)
    # time-varying band via two smoothing filters of changing width (blockwise)
    blk = int(0.02 * SR)
    for i in range(0, len(nz), blk):
        fc = f0 * (f1 / f0) ** (i / len(nz))
        seg = nz[max(0, i - 400):i + blk]
        y = lp_fast(seg, fc * 2) - lp_fast(seg, fc / 2)
        out[i:i + blk] = y[-len(out[i:i + blk]):]
    env = np.sin(np.pi * t / dur) ** 1.5
    return out * env * vol * 3


def sfx(name):
    if name in ('whoosh_long',):
        return whoosh(0.9, 200, 2500, 0.18)
    if name == 'whoosh_short':
        return whoosh(0.35, 400, 4000, 0.14)
    if name == 'dash':
        return whoosh(0.5, 300, 3500, 0.16) + sweep(300, 900, 0.5, 'sq') * 0.03 * np.linspace(1, 0, int(0.5 * SR))
    if name in ('bonk', 'bonk_big'):
        big = name == 'bonk_big'
        d = 0.32 if big else 0.22
        t = tt(d)
        s = sweep(520 if big else 700, 140, d, 'sq') * np.exp(-t * 12) * 0.12
        s += np.sin(2 * np.pi * 90 * t) * np.exp(-t * 18) * 0.35
        s += noise(d) * np.exp(-t * 60) * 0.15
        return s * (1.3 if big else 1.0)
    if name == 'boing':
        t = tt(0.6)
        f = 260 + 120 * np.exp(-t * 4) * np.sin(2 * np.pi * 9 * t)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5) * 0.14
    if name == 'swish':
        return whoosh(0.3, 600, 5000, 0.10)
    if name in ('zoom_cut', 'pullback', 'zoom_in', 'crash_zoom'):
        up = name in ('zoom_in', 'crash_zoom')
        d = 0.45 if name != 'pullback' else 0.9
        return whoosh(d, 300 if up else 2500, 3000 if up else 250, 0.13) + \
            sweep(200 if up else 900, 900 if up else 200, d) * 0.04 * np.sin(np.pi * tt(d) / d)
    if name == 'accent_hit':
        t = tt(0.4)
        return (kick(0.4)[:len(t)] if len(kick()) >= len(t) else np.pad(kick(0.4), (0, len(t) - len(kick()))))[:len(t)] + \
            sweep(880, 440, 0.4, 'sq') * np.exp(-t * 10) * 0.05
    if name == 'label_pop':
        t = tt(0.08)
        return osc('sq', 1320, 0.08, 0.25) * np.exp(-t * 40) * 0.05
    if name == 'sad_slide':
        return sweep(600, 300, 0.8, 'sin') * np.exp(-tt(0.8) * 2) * 0.05
    if name == 'rumble':
        d = 1.0
        t = tt(d)
        nz = lp_fast(noise(d), 120)
        return nz * np.minimum(1, t * 10) * np.exp(-t * 1.6) * 2.2
    if name == 'membrane_open':
        d = 0.7
        t = tt(d)
        # abstract stretchy membrane give: low creak + airy release
        creak = osc('saw', 70, d) * (np.sin(2 * np.pi * 23 * t) > 0) * np.exp(-t * 6) * 0.05
        air = whoosh(d, 2000, 500, 0.12)
        return creak + air
    if name == 'current':
        d = 1.9
        return whoosh(d, 150, 1500, 0.22)
    if name == 'dodge':
        t = tt(0.15)
        return sweep(500, 1500, 0.15, 'sq') * np.exp(-t * 18) * 0.05 + whoosh(0.15, 1000, 5000, 0.06)
    if name == 'shimmer':
        out = np.zeros(int(1.2 * SR))
        for i, m in enumerate((84, 88, 91, 96, 100)):
            b = bell(midi(m), 0.9, 0.05)
            j = int(i * 0.07 * SR)
            out[j:j + len(b)] += b[:len(out) - j]
        return out
    if name == 'pause_tick':
        t = tt(0.06)
        return osc('sq', 2000, 0.06, 0.5) * np.exp(-t * 60) * 0.03
    if name == 'fusion':
        t = tt(1.0)
        return (np.sin(2 * np.pi * 523 * t) + 0.5 * np.sin(2 * np.pi * 784 * t)) * np.exp(-t * 3) * 0.08
    if name == 'fusion_ring':
        return bell(midi(91), 0.8, 0.06)
    if name == 'calendar':
        out = np.zeros(int(1.4 * SR))
        for k in range(18):
            t = tt(0.03)
            c = noise(0.03) * np.exp(-t * 150) * 0.10
            j = int(k * 0.075 * SR)
            out[j:j + len(c)] += c
        return out
    if name == 'line_blip':
        return bell(midi(84), 0.4, 0.06)
    if name == 'surprise':
        return sweep(400, 1200, 0.25, 'sq') * np.exp(-tt(0.25) * 8) * 0.05
    raise KeyError(name)


# ---------------------------------------------------------------- ambience
def ambience():
    A = np.zeros(N + SR * 2)
    base = lp_fast(rng.uniform(-1, 1, len(A)), 220) * 0.9
    lvl = np.zeros(len(A))
    table = [(0, 8.45, 0.9), (8.45, 10.55, 0.2), (10.55, 22.4, 0.8), (22.4, 24.95, 0.2),
             (24.95, 29.7, 1.0), (29.7, 40.8, 0.6), (40.8, 45.75, 0.15), (45.75, 49.62, 0.25), (49.62, 54, 0.15)]
    for a, b, v in table:
        lvl[int(a * SR):int(b * SR)] = v
    lvl = lp_fast(lvl, 3)
    # slow bubbling movement
    t = np.arange(len(A)) / SR
    mod = 0.7 + 0.3 * np.sin(2 * np.pi * 0.31 * t) * np.sin(2 * np.pi * 0.07 * t + 1)
    return base * lvl * mod


# ---------------------------------------------------------------- mix
def load_narration():
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", os.path.join(ROOT, TL.NARRATION), "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).astype(np.float64)
    out = np.zeros(N + SR * 2)
    out[:len(a)] = a
    return out


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def write_wav(path, x):
    import wave
    x = np.clip(x, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype('<i2').tobytes())


def main():
    out_dir = os.path.join(ROOT, "Audio_Mix")
    stems = os.path.join(out_dir, "stems")
    os.makedirs(stems, exist_ok=True)
    narr = load_narration()
    score()
    for t0, name in TL.SFX:
        S.add(t0, sfx(name))
    amb = ambience()
    mus = M.buf
    # speech activity envelope for ducking (attack 20 ms, release 250 ms)
    frame = int(0.01 * SR)
    nfr = len(narr) // frame
    e = np.sqrt(np.mean(narr[:nfr * frame].reshape(nfr, frame) ** 2, axis=1))
    speech_rms = np.percentile(e[e > 1e-3], 60)
    act = (e > speech_rms * 0.12).astype(float)
    sm = np.zeros_like(act)
    v = 0.0
    for i, a in enumerate(act):
        k = 0.4 if a > v else 0.04          # fast attack, slow release
        v += (a - v) * k
        sm[i] = v
    duck = np.repeat(sm, frame)
    duck = np.concatenate([duck, np.zeros(len(narr) - len(duck))])
    # levels relative to the narration's speech RMS
    nr = rms(narr[np.abs(narr) > 0.003])
    mus *= (nr * 10 ** (-5 / 20)) / rms(mus[mus != 0])
    mus_g = 1 - (1 - 10 ** (-12 / 20)) * duck       # -12 dB further under speech
    sfx_g = 1 - (1 - 10 ** (-5 / 20)) * duck
    music = mus * mus_g
    sfxs = S.buf * (nr * 10 ** (-6 / 20) / rms(S.buf[np.abs(S.buf) > 1e-4])) * sfx_g
    amb = amb * (nr * 10 ** (-24 / 20) / rms(amb[np.abs(amb) > 1e-5]))
    # fade tail to a clean end
    tail = int((TL.DURATION - 0.6) * SR)
    fade = np.ones(len(narr))
    fade[tail:int(TL.DURATION * SR)] = np.linspace(1, 0, int(TL.DURATION * SR) - tail)
    fade[int(TL.DURATION * SR):] = 0
    music *= fade
    sfxs *= fade
    amb *= fade
    mix = (narr + music + sfxs + amb)[:N]
    # report the speech-vs-music level difference while narration is active
    sp = np.repeat(act, frame)[:N].astype(bool)
    diff = 20 * np.log10(rms(narr[:N][sp]) / rms(music[:N][sp]))
    peak = np.max(np.abs(mix))
    g = 0.89 / peak if peak > 0.89 else 1.0
    for nm, x in (("narration", narr[:N]), ("music", music[:N]), ("sfx", sfxs[:N]), ("ambience", amb[:N])):
        p = os.path.join(stems, nm + ".wav")
        write_wav(p, x * g)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", p, os.path.join(stems, nm + ".flac")], check=True)
        os.remove(p)
    pre = os.path.join(out_dir, "mix_premaster.wav")
    write_wav(pre, mix * g)
    # mastering: gain + transparent true-peak limiter, iterated to -14 LUFS / <= -1 dBTP
    final = os.path.join(out_dir, "EP17_final_mix.wav")

    def measure(path):
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af",
                            "loudnorm=I=-14:TP=-1:LRA=11:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
        return json.loads(r[r.rfind("{"):r.rfind("}") + 1])

    js = measure(pre)
    gain = -14.0 - float(js["input_i"])
    for _ in range(4):
        af = (f"volume={gain:.2f}dB,aresample=192000,"
              "alimiter=limit=0.74:attack=3:release=60:level=false:latency=true,aresample=48000")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", pre, "-af", af, final], check=True)
        js = measure(final)
        err = -14.0 - float(js["input_i"])
        if abs(err) < 0.2 and float(js["input_tp"]) <= -2.0:
            break
        gain += err
    print(json.dumps({"music_below_narration_dB_during_speech": round(diff, 1), "premaster": js}, indent=1))


if __name__ == "__main__":
    main()
