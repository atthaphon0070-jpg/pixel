"""EP.12 original score, sound design and mix (all synthesised; no samples, no licensed melodies).

Outputs (Audio_Mix/stems): narration.wav, music.wav, sfx.wav, ambience.wav, transitions.wav
and Audio_Mix/mix_premaster.wav. Loudness normalisation is done afterwards with ffmpeg loudnorm.
"""
import os, wave
import numpy as np

SR = 44100
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUR = 83.4
N = int(DUR * SR)
rng = np.random.default_rng(12)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(n):
    return np.arange(n) / SR


def env_adsr(n, a=0.005, d=0.1, s=0.6, r=0.1):
    t = tt(n)
    dur = n / SR
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    rel = np.clip((dur - t) / max(r, 1e-4), 0, 1)
    return e * rel


def onepole(x, cutoff):
    """Simple low-pass (cutoff may be array)."""
    c = np.broadcast_to(np.asarray(cutoff, np.float64), x.shape)
    a = 1 - np.exp(-2 * np.pi * c / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a[i] * (x[i] - acc)
        y[i] = acc
    return y


def lp_fast(x, cutoff):
    """FFT brick-ish lowpass with soft roll-off (static cutoff)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (f / cutoff) ** 4)
    return np.fft.irfft(X, len(x))


def hp_fast(x, cutoff):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 - 1 / (1 + (f / cutoff) ** 4)
    return np.fft.irfft(X, len(x))


def bp_fast(x, lo, hi):
    return hp_fast(lp_fast(x, hi), lo)


class Track:
    def __init__(self):
        self.b = np.zeros(N + SR * 4)

    def add(self, t0, sig, gain=1.0):
        i = int(t0 * SR)
        if i < 0:
            sig = sig[-i:]
            i = 0
        self.b[i:i + len(sig)] += sig * gain

    def get(self):
        return self.b[:N]


# ------------------------------------------------------------ instruments
def saw(f, n, detune=0.0):
    t = tt(n)
    return 2 * ((t * f * (1 + detune)) % 1) - 1


def square(f, n, duty=0.5):
    t = tt(n)
    return np.where((t * f) % 1 < duty, 1.0, -1.0)


def kick(gain=1.0):
    n = int(0.35 * SR)
    t = tt(n)
    f = 45 + 95 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 9) * gain + 0.3 * rng.normal(size=n) * np.exp(-t * 300)


def clap():
    n = int(0.22 * SR)
    t = tt(n)
    x = bp_fast(rng.normal(size=n), 900, 4000)
    e = np.exp(-t * 22) * (1 + 0.6 * (np.sin(t * 2 * np.pi * 90) > 0) * (t < 0.03))
    return x * e * 0.6


def hat(open_=False):
    n = int((0.18 if open_ else 0.05) * SR)
    t = tt(n)
    return hp_fast(rng.normal(size=n), 7000) * np.exp(-t * (18 if open_ else 70)) * 0.35


def shaker():
    n = int(0.07 * SR)
    t = tt(n)
    return hp_fast(rng.normal(size=n), 5000) * np.sin(np.pi * t / t[-1]) * 0.18


def bass(m, dur, cutoff=600, kind='saw'):
    n = int(dur * SR)
    f = mtof(m)
    x = saw(f, n) * 0.6 + square(f / 2, n) * 0.4 if kind == 'saw' else np.sin(2 * np.pi * f * tt(n)) + 0.3 * np.sin(4 * np.pi * f * tt(n))
    x = lp_fast(x, cutoff)
    return x * env_adsr(n, 0.005, 0.12, 0.55, 0.04) * 0.5


def chip(m, dur, duty=0.25, vib=0.0):
    n = int(dur * SR)
    f = mtof(m) * (1 + vib * np.sin(2 * np.pi * 6 * tt(n)))
    ph = np.cumsum(f) / SR
    x = np.where(ph % 1 < duty, 1.0, -1.0)
    return lp_fast(x, 6000) * env_adsr(n, 0.002, 0.06, 0.4, 0.03) * 0.16


def pluck(m, dur=0.6, bright=3000, gain=0.3):
    n = int(dur * SR)
    t = tt(n)
    f = mtof(m)
    x = sum(np.sin(2 * np.pi * f * k * t) / k ** 1.3 * np.exp(-t * (4 + k * 2.5)) for k in range(1, 7))
    return lp_fast(x, bright) * gain * np.minimum(1, t / 0.003)


def bell(m, dur=1.6, gain=0.18):
    n = int(dur * SR)
    t = tt(n)
    f = mtof(m)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 2.2) + 0.5 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t * 4) \
        + 0.25 * np.sin(2 * np.pi * f * 3.01 * t) * np.exp(-t * 6) + 0.12 * np.sin(2 * np.pi * f * 4.2 * t) * np.exp(-t * 9)
    return x * gain * np.minimum(1, t / 0.002)


def keys(m, dur=1.2, gain=0.22):
    """Warm electric-piano style tone for the human-world ending."""
    n = int(dur * SR)
    t = tt(n)
    f = mtof(m)
    x = np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * f * t) * np.exp(-t * 3)) * np.exp(-t * 1.6)
    x += 0.25 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 3.5)
    return x * gain * np.minimum(1, t / 0.004) * np.clip((dur - t) / 0.1, 0, 1)


def pad(ms, dur, cutoff=1400, gain=0.08, attack=0.6, release=0.8):
    n = int(dur * SR)
    x = np.zeros(n)
    for m in ms:
        f = mtof(m)
        for dt in (-0.004, 0.0, 0.005):
            x += saw(f, n, dt)
    x = lp_fast(x / (len(ms) * 3), cutoff)
    t = tt(n)
    e = np.minimum(1, t / attack) * np.clip((dur - t) / release, 0, 1)
    return x * e * gain * 3


def brass(ms, dur, gain=0.12):
    n = int(dur * SR)
    t = tt(n)
    x = np.zeros(n)
    for m in ms:
        x += saw(mtof(m), n, 0.002) + saw(mtof(m), n, -0.003)
    cut = 600 + 2600 * np.minimum(1, t / 0.08) * np.exp(-t * 1.5)
    x = onepole(x / len(ms), cut)
    return x * gain * env_adsr(n, 0.03, 0.3, 0.7, 0.15)


def noise_sweep(dur, f0, f1, gain=0.3, shape='up'):
    n = int(dur * SR)
    t = tt(n)
    x = rng.normal(size=n)
    cut = f0 * (f1 / f0) ** (t / dur)
    y = onepole(x, cut) - onepole(x, cut * 0.25)
    e = np.sin(np.pi * t / dur) ** (1.2 if shape == 'up' else 0.8)
    return y * e * gain


def blip(f0, f1, dur=0.12, gain=0.15):
    n = int(dur * SR)
    t = tt(n)
    f = f0 * (f1 / f0) ** (t / dur)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / dur) * gain


def boom(gain=0.6, f=48, dur=1.4):
    n = int(dur * SR)
    t = tt(n)
    ff = f + 40 * np.exp(-t * 6)
    return np.sin(2 * np.pi * np.cumsum(ff) / SR) * np.exp(-t * 2.5) * gain


# ================================================================== SCORE
def score():
    mus = Track()
    beat = 60 / 128
    # ---------------- A: energetic adventure (0 - 11.5), D minor  i-VI-III-VII
    chords = [(50, [62, 65, 69]), (46, [62, 65, 70]), (53, [60, 65, 69]), (48, [60, 64, 67])]
    t = 0.0
    bar = 0
    mus.add(0, boom(0.5, 55, 1.2))
    mus.add(0, noise_sweep(1.0, 9000, 2000, 0.25, 'down'))
    while t < 11.45:
        root, ch = chords[bar % 4]
        for b in range(4):
            tb = t + b * beat
            if tb >= 11.45:
                break
            mus.add(tb, kick(0.9))
            if b in (1, 3):
                mus.add(tb, clap(), 0.8)
            for h in range(2):
                mus.add(tb + h * beat / 2, hat(h == 1 and b == 3))
            for e in range(2):
                mus.add(tb + e * beat / 2, bass(root - 12 + (12 if e == 1 else 0), beat / 2 * 0.9, 700))
            for s16 in range(4):
                m = ch[(b * 4 + s16) % 3] + 12 + (12 if s16 == 3 else 0)
                mus.add(tb + s16 * beat / 4, chip(m, beat / 4 * 0.8, 0.25), 0.9)
        mus.add(t, pad(ch, 4 * beat + 0.3, 1800, 0.06, 0.2, 0.3))
        # lead motif (original) on bars 2 & 4
        if bar % 2 == 1:
            mel = [74, 77, 81, 79, 77, 76, 74, 72] if bar % 4 == 1 else [74, 77, 81, 84, 81, 79, 77, 76]
            for k, m in enumerate(mel):
                mus.add(t + k * beat / 2, chip(m, beat / 2 * 0.9, 0.5, 0.004), 1.3)
        t += 4 * beat
        bar += 1
    # ---------------- egg dream (11.5 - 13.7): golden shimmer, drums out
    mus.add(11.45, pad([53, 57, 60, 64, 69], 2.6, 2500, 0.09, 0.15, 0.7))
    for k, m in enumerate([65, 69, 72, 76, 77, 81, 84, 88]):
        mus.add(11.55 + k * 0.2, bell(m, 1.4, 0.13))
    mus.add(11.5, noise_sweep(1.6, 3000, 12000, 0.08))
    # ---------------- B: rising excitement (13.7 - 15.6) -> mysterious tunnel (15.7 - 26)
    t = 13.7
    for k in range(8):
        tb = t + k * beat / 2
        mus.add(tb, kick(0.7 + k * 0.03))
        mus.add(tb, bass(38 + (k % 2) * 12, beat / 2 * 0.9, 500 + k * 150))
        mus.add(tb, chip(62 + k, beat / 2 * 0.8, 0.25), 0.8)
    mus.add(13.7, pad([50, 57, 62, 65], 2.0, 900, 0.08, 1.2, 0.3))
    # tunnel: half-time, minor with #11 colour
    t = 15.7
    prog = [(38, [62, 65, 69, 76]), (46, [62, 65, 70, 76]), (43, [62, 67, 70, 74]), (45, [61, 64, 69, 73])]
    bar = 0
    while t < 25.9:
        root, ch = prog[bar % 4]
        mus.add(t, pad(ch, 4 * beat + 0.4, 1100, 0.07, 0.5, 0.5))
        for b in range(4):
            tb = t + b * beat
            if tb > 25.9:
                break
            if b in (0, 2) and t > 18.2:
                mus.add(tb, kick(0.6))
            if b == 2 and t > 18.2:
                mus.add(tb, clap(), 0.45)
            mus.add(tb + beat / 2, hat(), 0.6)
            mus.add(tb, bass(root, beat * 0.45, 400, 'sine'), 0.9)
            for s in range(2):
                m = ch[(b * 2 + s + bar) % 4] + 12
                mus.add(tb + s * beat / 2, pluck(m, 0.5, 2500, 0.11))
        t += 4 * beat
        bar += 1
    # ---------------- C: mysterious exploration (25.9 - 33.2): drone + phrygian plucks
    mus.add(25.9, pad([38, 45, 50], 7.5, 500, 0.12, 1.0, 1.0))
    phryg = [62, 63, 65, 67, 69, 70, 72, 74]
    r = np.random.default_rng(3)
    tt_ = 26.0
    while tt_ < 33.0:
        mus.add(tt_, pluck(int(r.choice(phryg)) + (12 if r.random() < 0.3 else 0), 0.7, 1800, 0.12))
        if r.random() < 0.5:
            mus.add(tt_, hat(), 0.35)
        tt_ += r.choice([0.23, 0.47, 0.47, 0.7])
    # ---------------- D: suspense (33.2 - 36.2): heartbeat pulse + rising cluster
    for k in range(5):
        tb = 33.3 + k * 0.62
        mus.add(tb, boom(0.45, 52, 0.5))
        mus.add(tb + 0.16, boom(0.3, 50, 0.4))
    n = int(3.0 * SR)
    rise = sum(saw(mtof(m) * (1 + 0.06 * tt(n) / 3), n, d) for m in (50, 51, 56) for d in (-0.003, 0.003))
    rise = lp_fast(rise / 6, 1500) * np.minimum(1, tt(n) / 2.5) * 0.12
    mus.add(33.2, rise)
    # heroic motif "is that the egg?" (36.3 - 38.3)
    mus.add(36.3, brass([62, 66, 69], 0.5, 0.14))
    mus.add(36.85, brass([64, 67, 71], 0.35, 0.13))
    mus.add(37.25, brass([66, 69, 74], 1.0, 0.16))
    mus.add(36.3, kick(0.8))
    mus.add(37.25, kick(0.8))
    mus.add(37.25, noise_sweep(0.9, 8000, 3000, 0.08, 'down'))
    # ---------------- E: curious build (38.3 - 44.35)
    n = int(6.05 * SR)
    trem = (0.6 + 0.4 * np.sin(2 * np.pi * 7 * tt(n)))
    build = pad([50, 57, 62, 63], 6.05, 900, 0.10, 2.5, 0.05)[:n] * trem
    mus.add(38.3, build)
    for k in range(10):
        mus.add(38.4 + k * 0.38, pluck(50 if k % 2 == 0 else 57, 0.4, 900, 0.18))
    # eyes open / smile warm turn (39.8 / 41.1)
    mus.add(39.8, bell(74, 1.2, 0.1))
    mus.add(40.0, bell(79, 1.2, 0.08))
    mus.add(41.05, pad([60, 64, 67, 72], 3.3, 1600, 0.07, 0.3, 0.05))
    # "Hey little guys!" bouncy greeting (42.1 - 44.35)
    for k, m in enumerate([72, 76, 79, 76, 72, 74, 76, 79, 84]):
        mus.add(42.15 + k * 0.24, pluck(m, 0.3, 3500, 0.09))
    # ===== 44.35 - 44.85 : MUSIC STOPS (comedic silence)
    # ---------------- F: playful comedy rhythm (44.85 - 59.35), 112 BPM, C major
    bt = 60 / 112
    prog = [(36, [64, 67, 72]), (45, [64, 69, 72]), (41, [65, 69, 72]), (43, [62, 67, 71])]
    t = 44.85
    bar = 0
    while t < 59.3:
        root, ch = prog[bar % 4]
        for b in range(4):
            tb = t + b * bt
            if tb > 59.3:
                break
            mus.add(tb, kick(0.5) if b in (0, 2) else clap() * 0.5)
            mus.add(tb, shaker())
            mus.add(tb + bt / 2, shaker(), 0.7)
            # bouncy staccato bass: root - fifth with chromatic pickup
            bm = [root, root + 7, root + 12, root + 7][b]
            if b == 3 and bar % 2 == 1:
                bm = root - 1
            mus.add(tb, bass(bm, bt * 0.35, 900, 'sine'), 1.2)
            # pizzicato chord stabs on the off-beats
            for m in ch:
                mus.add(tb + bt / 2, pluck(m + 12, 0.18, 3000, 0.05))
        # cheeky chip melody every other bar
        if bar % 2 == 0:
            mel = [(0, 79), (0.5, 76), (1.0, 77), (1.5, 79), (2.5, 84), (3.0, 83)]
            for off, m in mel:
                mus.add(t + off * bt, chip(m, bt * 0.4, 0.125), 0.7)
        t += 4 * bt
        bar += 1
    # ---------------- G: calm educational (59.35 - 65.5)
    prog = [[60, 64, 67, 71], [57, 60, 64, 67], [53, 57, 60, 64], [55, 59, 62, 67]]
    for k, ch in enumerate(prog):
        t0 = 59.4 + k * 1.55
        mus.add(t0, pad(ch, 1.9, 1300, 0.07, 0.4, 0.4), 3.0)
        for j, m in enumerate(ch + [ch[1] + 12]):
            mus.add(t0 + j * 0.3, bell(m + 12, 1.2, 0.07), 3.0)
    # ---------------- H: deflated (65.5 - 68.0) -> soft warmth (68 - 71.6)
    for k, m in enumerate([76, 74, 72, 71, 69, 67]):
        mus.add(65.6 + k * 0.38, pluck(m, 0.6, 1600, 0.11))
    mus.add(65.5, pad([57, 60, 64], 2.6, 700, 0.07, 0.5, 0.6))
    mus.add(68.0, pad([53, 57, 60, 64], 3.8, 1200, 0.07, 0.6, 0.4))
    for k, m in enumerate([65, 69, 72, 69, 67, 69, 72, 76]):
        mus.add(68.2 + k * 0.42, keys(m, 0.8, 0.1))
    # ---------------- I: scale transition (71.6 - 74.2) + warm resolution (74.2 - end), F major
    n = int(2.8 * SR)
    sw = pad([53, 60, 65, 69, 72], 2.8, 3000, 0.1, 2.2, 0.3)
    mus.add(71.6, sw)
    for k in range(12):
        mus.add(71.7 + k * 0.2, bell(77 + [0, 4, 7, 12][k % 4], 0.9, 0.05 + k * 0.004))
    prog = [(41, [65, 69, 72]), (40, [64, 67, 72]), (38, [62, 65, 69]), (46, [62, 65, 70]),
            (41, [65, 69, 72]), (48, [64, 67, 70]), (41, [65, 69, 72])]
    starts = [74.2, 75.6, 77.0, 78.4, 79.8, 80.9, 81.75]
    durs = [1.4, 1.4, 1.4, 1.4, 1.1, 0.85, 3.6]
    melody = [[(0, 81), (0.35, 79), (0.7, 77)], [(0, 76), (0.7, 79)], [(0, 77), (0.35, 76), (0.7, 74)], [(0, 74), (0.7, 77)],
              [(0, 81), (0.5, 84)], [(0, 82), (0.4, 79)], [(0, 81)]]
    for (root, ch), s0, du, mel in zip(prog, starts, durs, melody):
        mus.add(s0, pad(ch, du + 0.4, 1500, 0.07, 0.25, 0.4))
        mus.add(s0, bass(root - 12, du * 0.95, 300, 'sine'), 0.8)
        for j, m in enumerate(ch):
            mus.add(s0 + j * 0.09, keys(m, du + 0.2, 0.07))
        for off, m in mel:
            mus.add(s0 + off, keys(m, 1.4 if du > 2 else 0.9, 0.14))
    mus.add(81.75, bell(89, 2.5, 0.05))
    x = mus.get()
    # hard musical stop 44.35-44.85 (with 20 ms fades)
    a, b = int(44.35 * SR), int(44.85 * SR)
    f = int(0.02 * SR)
    x[a - f:a] *= np.linspace(1, 0, f)
    x[a:b] = 0
    # final fade
    e = int(82.6 * SR)
    x[e:] *= np.linspace(1, 0, N - e) ** 2
    return x


def sfx():
    fx, amb, tr = Track(), Track(), Track()
    # transitions
    tr.add(0.0, noise_sweep(0.8, 1500, 9000, 0.35))
    tr.add(2.45, noise_sweep(0.6, 3000, 600, 0.2, 'down'))
    tr.add(13.7, noise_sweep(1.7, 400, 7000, 0.28))
    tr.add(15.3, noise_sweep(0.6, 9000, 1200, 0.35, 'down'))
    for k, m in enumerate([84, 88, 91, 96]):
        tr.add(15.35 + k * 0.05, bell(m, 0.8, 0.05))
    tr.add(25.85, noise_sweep(0.5, 2000, 500, 0.15, 'down'))
    tr.add(59.25, noise_sweep(0.45, 800, 5000, 0.16))
    tr.add(65.45, noise_sweep(0.5, 3000, 400, 0.12, 'down'))
    tr.add(71.6, noise_sweep(2.6, 300, 10000, 0.22))
    tr.add(73.9, noise_sweep(0.7, 8000, 2000, 0.12, 'down'))
    # character / comedy accents (subtle, no bodily noises)
    for k in range(5):   # David spinning swirl
        fx.add(20.9 + k * 0.3, noise_sweep(0.3, 800 + k * 200, 3000, 0.10))
    fx.add(22.35, blip(300, 200, 0.12, 0.18))                  # soft bump
    fx.add(28.9, blip(500, 900, 0.1, 0.08))                    # David dodges
    fx.add(33.3, boom(0.5, 40, 2.0))                           # shadow sub-boom
    fx.add(35.05, blip(400, 1400, 0.16, 0.1))                  # David's eyes widen
    fx.add(39.75, blip(600, 1000, 0.08, 0.1))                  # eyes open
    fx.add(39.9, blip(700, 1100, 0.08, 0.1))
    for k in range(3):                                         # smile sparkle
        fx.add(41.05 + k * 0.07, bell(96 + k * 3, 0.5, 0.04))
    fx.add(45.02, blip(500, 1700, 0.2, 0.11))                  # David's horrified jolt
    fx.add(49.85, noise_sweep(0.25, 1200, 2500, 0.06))         # Robito turns
    fx.add(54.75, noise_sweep(0.7, 1200, 400, 0.05, 'down'))   # sigh air (bubbles)
    for k in range(3):
        fx.add(55.0 + k * 0.12, blip(900 + k * 150, 1500 + k * 150, 0.06, 0.05))
    for k, tk in enumerate([59.6, 59.75, 59.9, 60.05, 60.2]):  # label ticks
        fx.add(tk, blip(1800, 1800, 0.03, 0.04))
    fx.add(61.95, boom(0.25, 70, 0.4))                         # dead end
    fx.add(61.95, blip(500, 300, 0.15, 0.08))
    fx.add(63.45, bell(84, 1.4, 0.06))                         # fertilization glow (egg)
    fx.add(65.6, blip(500, 220, 0.5, 0.07))                    # deflate
    fx.add(70.75, blip(600, 760, 0.12, 0.05))                  # David awkward smile
    # bubbles in the microscopic world
    r = np.random.default_rng(8)
    t = 0.2
    while t < 71.5:
        if not (44.35 <= t <= 44.9) and not (59.3 <= t <= 65.5):
            f0 = r.uniform(500, 1200)
            fx.add(t, blip(f0, f0 * 1.8, r.uniform(0.04, 0.08), r.uniform(0.015, 0.035)))
        t += r.uniform(0.25, 0.9)
    # ambience: biological low rumble (0-71.6), soft room tone (74-end)
    n = int(71.8 * SR)
    rum = lp_fast(rng.normal(size=n), 180) * 0.6 + lp_fast(rng.normal(size=n), 600) * 0.08
    lfo = 0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * tt(n))
    rum *= lfo
    rum[:int(0.3 * SR)] *= np.linspace(0, 1, int(0.3 * SR))
    rum[-int(1.5 * SR):] *= np.linspace(1, 0, int(1.5 * SR))
    gate = np.ones(n)
    a, b = int(59.35 * SR), int(65.5 * SR)
    gate[a:b] = 0.25
    amb.add(0, rum * gate * 0.35)
    n = int(9.5 * SR)
    room = lp_fast(rng.normal(size=n), 900) * 0.05 + lp_fast(rng.normal(size=n), 120) * 0.12
    room *= np.minimum(1, tt(n) / 1.0)
    amb.add(73.9, room)
    return fx.get(), amb.get(), tr.get()


def read_wav(p):
    w = wave.open(p)
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    return a


def write_wav(p, x, ch=1):
    x = np.clip(x, -1, 1)
    w = wave.open(p, 'wb')
    w.setnchannels(ch)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((x * 32767).astype(np.int16).tobytes())
    w.close()


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


def main():
    out = os.path.join(ROOT, 'Audio_Mix', 'stems')
    os.makedirs(out, exist_ok=True)
    narr = np.zeros(N)
    na = read_wav(os.path.join(ROOT, 'Audio_Mix', 'narration_44k.wav'))
    narr[:len(na)] = na[:N]
    mus = score()
    fx, amb, tr = sfx()
    # --- side-chain ducking driven by the narration envelope
    hop = int(0.01 * SR)
    frames = N // hop + 1
    e = np.array([rms(narr[i * hop:(i + 1) * hop]) if i * hop < N else 0.0 for i in range(frames)])
    speech = e > 0.012
    sp_rms = rms(narr[np.repeat(speech, hop)[:N]])
    mus_rms = rms(mus[np.abs(mus) > 1e-4])
    # music sits ~17 dB under speech while talking, ~9 dB under between lines
    g_talk = sp_rms / mus_rms * 10 ** (-19.5 / 20)
    g_free = sp_rms / mus_rms * 10 ** (-9 / 20)
    target = np.where(speech, g_talk, g_free)
    g = np.empty(frames)
    acc = g_free
    att = 1 - np.exp(-0.01 / 0.03)     # 30 ms attack
    rel = 1 - np.exp(-0.01 / 0.35)     # 350 ms release
    for i in range(frames):
        k = att if target[i] < acc else rel
        acc += k * (target[i] - acc)
        g[i] = acc
    # hold the music down a little across short gaps inside sentences
    gs = np.interp(np.arange(N), np.arange(frames) * hop, g)
    mus_d = mus * gs
    fx_g = sp_rms / max(rms(fx[np.abs(fx) > 1e-4]), 1e-6) * 10 ** (-16 / 20)
    tr_g = sp_rms / max(rms(tr[np.abs(tr) > 1e-4]), 1e-6) * 10 ** (-15 / 20)
    am_g = sp_rms / max(rms(amb[np.abs(amb) > 1e-5]), 1e-6) * 10 ** (-26 / 20)
    fx, tr, amb = fx * fx_g, tr * tr_g, amb * am_g
    for name, x in (('narration', narr), ('music', mus_d), ('sfx', fx), ('transitions', tr), ('ambience', amb)):
        write_wav(os.path.join(out, name + '.wav'), x / 1.5)
    mix = narr + mus_d + fx + tr + amb
    mix /= max(1.0, np.abs(mix).max() / 0.95)
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'mix_premaster.wav'), mix)
    print('speech rms', sp_rms, 'talk gain', g_talk, 'free gain', g_free)


if __name__ == '__main__':
    main()
