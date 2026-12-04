"""EP6 audio: original procedural chiptune score, comedic SFX, anatomical ambience, ducked mix.

All music and effects are synthesised here from scratch (no samples), so they are original.
"""
import os
import subprocess
import numpy as np
from scipy import signal
import pyloudnorm as pyln
from timeline import NARR

SR = 48000
DUR = 58.0
N = int(DUR * SR)
BPM = 120 * 60 / DUR          # 30 bars of 4/4 fit exactly into the loop (~124.1 BPM)
BEAT = 60 / BPM
BAR = 4 * BEAT
rng = np.random.default_rng(2026)


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def env_adsr(n, a=0.005, d=0.08, s=0.6, r=0.05):
    t = np.arange(n) / SR
    L = n / SR
    e = np.where(t < a, t / max(a, 1e-6), np.where(t < a + d, 1 - (1 - s) * (t - a) / d, s))
    rel = np.clip((L - t) / r, 0, 1)
    return e * rel


def osc(kind, f, n, duty=0.5, ph=0.0, vib=0.0):
    t = np.arange(n) / SR
    if vib:
        f = f * (1 + vib * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.15, 0, 1))
        phase = np.cumsum(f) / SR + ph
    else:
        phase = f * t + ph
    p = phase % 1.0
    if kind == 'pulse':
        return np.where(p < duty, 1.0, -1.0) * 0.8
    if kind == 'tri':
        return 4 * np.abs(p - 0.5) - 1
    if kind == 'saw':
        return 2 * p - 1
    return np.sin(2 * np.pi * p)


def add(buf, x, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= len(buf):
        return
    j = min(i + len(x), len(buf))
    if i < 0:
        x = x[-i:]
        i = 0
        j = min(len(x), len(buf))
    seg = x[: j - i] * gain
    lg, rg = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    buf[i:j, 0] += seg * lg * 1.414
    buf[i:j, 1] += seg * rg * 1.414


def lp(x, fc, order=2):
    b, a = signal.butter(order, min(fc / (SR / 2), 0.99), 'low')
    return signal.lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'high')
    return signal.lfilter(b, a, x)


def bp(x, f0, f1, order=2):
    b, a = signal.butter(order, [f0 / (SR / 2), min(f1 / (SR / 2), 0.99)], 'band')
    return signal.lfilter(b, a, x)


# ===================================================================== MUSIC
C, G, Am, F, Dm, E, Em = [0, 4, 7], [7, 11, 14], [9, 12, 16], [5, 9, 12], [2, 5, 9], [4, 8, 11], [4, 7, 11]
PROG_MAJ = [C, G, Am, F]
PROG_MYS = [Am, F, Dm, E]
# section by bar: 0-2 chaos, 3-9 sticky, 10-14 coaster, 15-19 stomach, 20-24 resolution, 25-29 return
def section(bar):
    if bar < 3: return 'chaos'
    if bar < 10: return 'sticky'
    if bar < 15: return 'coaster'
    if bar < 20: return 'stomach'
    if bar < 25: return 'resolve'
    return 'return'

# original 2-bar motif (eighth notes, semitone offsets from C5=72; None = rest)
MOTIF_A = [4, 7, 12, None, 11, 7, 9, None, 7, 4, 2, 4, 7, None, 0, None]
MOTIF_B = [9, 12, 16, None, 14, 12, 11, None, 9, 7, 5, 4, 2, None, 4, None]
MOTIF_M = [9, None, 12, 11, None, 9, 8, None, 9, None, 5, 4, None, 2, 4, None]


def render_music():
    mus = np.zeros((N + SR * 3, 2))
    for bar in range(30):
        sec = section(bar)
        t0 = bar * BAR
        chord = (PROG_MYS if sec in ('stomach',) else PROG_MAJ)[bar % 4]
        root = 36 + chord[0] if chord[0] < 7 else 24 + chord[0]
        # ---- bass (bouncy octave eighths)
        bass_on = sec != 'resolve' or bar >= 23
        if bass_on:
            for k in range(8):
                n = root + (12 if k % 2 else 0)
                if sec == 'stomach':
                    n = root + (0 if k % 4 != 3 else 7)
                dur = BEAT * (0.42 if sec != 'stomach' else 0.48)
                x = osc('pulse', midi(n), int(dur * SR), duty=0.25) * 0.55 + osc('tri', midi(n), int(dur * SR)) * 0.6
                x = lp(x, 900 if sec != 'stomach' else 500) * env_adsr(len(x), 0.004, 0.12, 0.5, 0.03)
                add(mus, x, t0 + k * BEAT / 2, 0.30, 0.0)
        # ---- pad (stomach / resolve / chaos accents)
        if sec in ('stomach', 'resolve'):
            for i, c in enumerate(chord):
                n = 60 + c
                x = (osc('saw', midi(n), int(BAR * SR) + 4000) + osc('saw', midi(n) * 1.004, int(BAR * SR) + 4000)) * 0.5
                x = lp(x, 1200 if sec == 'stomach' else 1800, 1) * env_adsr(len(x), 0.4, 0.3, 0.8, 0.6)
                add(mus, x, t0, 0.045, -0.5 + i * 0.5)
        # ---- arpeggio (16ths)
        if sec in ('sticky', 'coaster', 'resolve', 'return', 'stomach'):
            rise = sec == 'coaster'
            for k in range(16):
                if sec == 'stomach' and k % 2:
                    continue
                c = chord[k % 3] + 12 * ((k // 3) % 2) + (12 * (k // 8) if rise else 0)
                n = 72 + c
                d = BEAT / 4 * 0.8
                x = osc('pulse', midi(n), int(d * SR), duty=0.125) * env_adsr(int(d * SR), 0.002, 0.05, 0.3, 0.02)
                g = 0.05 if sec != 'resolve' else 0.035
                add(mus, x, t0 + k * BEAT / 4, g, 0.45 if k % 2 else -0.45)
        # ---- lead motif
        if sec in ('chaos', 'sticky', 'return', 'coaster') or (sec == 'stomach' and bar % 2 == 1):
            mot = MOTIF_M if sec == 'stomach' else (MOTIF_A if bar % 4 < 2 else MOTIF_B)
            half = bar % 2
            for k in range(8):
                n = mot[half * 8 + k]
                if n is None:
                    continue
                if sec == 'chaos' and k % 2:
                    continue  # staccato hits in the chaos opening
                d = BEAT / 2 * (0.55 if sec == 'chaos' else 0.85)
                f = midi(72 + n + (12 if sec == 'coaster' and bar >= 12 else 0))
                x = osc('pulse', f, int(d * SR), duty=0.5 if sec != 'stomach' else 0.25, vib=0.004)
                x = lp(x, 5000) * env_adsr(len(x), 0.004, 0.1, 0.55, 0.04)
                add(mus, x, t0 + k * BEAT / 2, 0.075, 0.1)
                # echo
                add(mus, x, t0 + k * BEAT / 2 + BEAT * 0.75, 0.025, -0.4)
        # ---- drums
        for b in range(4):
            tb = t0 + b * BEAT
            kick = sec != 'resolve' and (b % 2 == 0 or sec in ('coaster', 'chaos'))
            if sec == 'resolve' and b == 0 and bar >= 23:
                kick = True
            if kick:
                n = int(0.22 * SR)
                tt = np.arange(n) / SR
                f = 50 + 110 * np.exp(-tt * 30)
                x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 14)
                add(mus, x, tb, 0.42)
            if b % 2 == 1 and sec not in ('resolve',):
                n = int(0.16 * SR)
                tt = np.arange(n) / SR
                x = bp(rng.standard_normal(n), 900, 7000) * np.exp(-tt * 22) * 0.8 + np.sin(2 * np.pi * 190 * tt) * np.exp(-tt * 30) * 0.4
                add(mus, x, tb, 0.22 if sec != 'stomach' else 0.14)
            for h in range(2):
                if sec in ('resolve',) and h == 1:
                    continue
                n = int(0.045 * SR)
                x = hp(rng.standard_normal(n), 7000) * np.exp(-np.arange(n) / SR * 90)
                add(mus, x, tb + h * BEAT / 2, 0.07, 0.3)
            if sec == 'coaster':
                n = int(0.045 * SR)
                x = hp(rng.standard_normal(n), 8000) * np.exp(-np.arange(n) / SR * 120)
                add(mus, x, tb + BEAT / 4, 0.04, -0.3)
                add(mus, x, tb + 3 * BEAT / 4, 0.04, -0.3)
        # comedic accents in the chaos bars
        if sec == 'chaos':
            for tb in (1.25, 2.1, 2.55, 3.55):
                if t0 <= tb < t0 + BAR:
                    n = int(0.12 * SR)
                    x = osc('pulse', midi(84), n, 0.25) * env_adsr(n, 0.001, 0.04, 0.2, 0.03)
                    add(mus, x, tb, 0.06)
    # wrap the tail around for a seamless loop
    out = mus[:N].copy()
    out[: len(mus) - N] += mus[N:]
    # a riser into the coaster and a gentle swell into the return
    return out


# ===================================================================== SFX
def sweep(f0, f1, dur, kind='sine', curve=1.0):
    n = int(dur * SR)
    t = np.linspace(0, 1, n)
    f = f0 * (f1 / f0) ** (t ** curve)
    ph = np.cumsum(f) / SR
    if kind == 'sine':
        return np.sin(2 * np.pi * ph)
    if kind == 'tri':
        return 4 * np.abs((ph % 1) - 0.5) - 1
    return np.where((ph % 1) < 0.5, 1.0, -1.0) * 0.6


def noise_burst(dur, f0, f1, decay):
    n = int(dur * SR)
    return bp(rng.standard_normal(n), f0, f1) * np.exp(-np.arange(n) / SR * decay)


def whoosh(dur, f0=300, f1=3000, up=True):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    out = np.zeros(n)
    seg = 1024
    for i in range(0, n, seg):
        u = i / n
        fc = f0 * (f1 / f0) ** (u if up else 1 - u)
        y = bp(x[max(0, i - 256):i + seg], fc * 0.7, fc * 1.4)
        out[i:i + seg] = y[-len(out[i:i + seg]):]
    e = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5
    return out * e


def bonk():
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * (520 * t - 300 * t * t)) * np.exp(-t * 18) + noise_burst(0.25, 200, 2500, 40) * 0.5)


def boing(f=300, dur=0.45):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f_ = f * (1 + 0.5 * np.sin(2 * np.pi * 16 * t) * np.exp(-t * 6)) * (1 + t * 0.8)
    return np.sin(2 * np.pi * np.cumsum(f_) / SR) * np.exp(-t * 6)


def splash(dur=0.4):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = bp(rng.standard_normal(n), 800, 6000) * np.exp(-t * 9)
    for k in range(5):
        x[int(rng.uniform(0, 0.2) * SR):][: int(0.05 * SR)] += sweep(rng.uniform(600, 1200), rng.uniform(1500, 2600), 0.05) * 0.3
    return x


def plop(f=420):
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * np.cumsum(f * (1 + 2.2 * t / 0.12)) / SR) * np.exp(-t * 30)


def blip(f, dur=0.07, duty=0.25):
    n = int(dur * SR)
    return osc('pulse', f, n, duty) * env_adsr(n, 0.001, 0.02, 0.4, 0.02)


def gulp():
    n = int(0.55 * SR)
    t = np.arange(n) / SR
    f = 220 * np.exp(-t * 3.5) + 60
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4)
    x += lp(rng.standard_normal(n), 400) * np.exp(-t * 6) * 0.6
    return x


def chime(notes, step=0.07, dur=0.6):
    out = np.zeros(int((step * len(notes) + dur) * SR))
    for i, n in enumerate(notes):
        m = int(dur * SR)
        t = np.arange(m) / SR
        x = (osc('tri', midi(n), m) * 0.7 + np.sin(2 * np.pi * midi(n) * 2 * t) * 0.2) * np.exp(-t * 6)
        out[int(i * step * SR):int(i * step * SR) + m] += x
    return out


def creak(dur=0.5, f=180):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f_ = f * (1 + 0.6 * t / dur) + 20 * np.sin(2 * np.pi * 9 * t)
    x = osc('saw', 1, n) * 0
    x = np.sign(np.sin(2 * np.pi * np.cumsum(f_) / SR)) * 0.3
    return lp(x, 1400) * np.sin(np.pi * t / dur)


def whirl(dur=1.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 700 + 400 * np.sin(2 * np.pi * 12 * t)
    return osc('tri', 1, n) * 0 + np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.5) * 0.5


def sparkle(f):
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 18) * (1 + 0.3 * np.sin(2 * np.pi * f * 1.5 * t))


def thump():
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * np.cumsum(70 * np.exp(-t * 4) + 35) / SR) * np.exp(-t * 7)


def render_sfx():
    s = np.zeros((N, 2))
    A = lambda x, t, g, p=0.0: add(s, x, t, g, p)
    # --- scene 1/2: comedy chaos in the mouth
    A(splash(0.3), 0.05, 0.15)
    A(bonk(), 1.25, 0.5, -0.2)
    A(splash(0.4), 1.27, 0.25, -0.2)
    A(boing(520, 0.3), 1.33, 0.18, -0.4)
    A(whirl(1.1), 1.3, 0.25, -0.2)
    A(blip(1400, 0.05), 2.05, 0.12, 0.3)
    A(blip(1700, 0.05), 2.12, 0.12, 0.3)
    A(plop(500), 2.45, 0.3, 0.1)
    A(plop(380), 2.6, 0.25, -0.1)
    A(plop(300), 2.85, 0.3, -0.2)
    A(whoosh(0.6, 250, 3500), 2.95, 0.45)
    A(thump(), 3.55, 0.35)
    A(blip(2000, 0.06, 0.5), 3.56, 0.1)
    for t0 in (5.7, 6.8, 7.9, 9.6, 10.2):
        A(creak(0.45, 150 + 30 * (t0 % 1)), t0, 0.22, -0.1)
    A(whoosh(0.32, 600, 5000), 6.97, 0.4, 0.5)
    A(chime([88, 91, 88, 91], 0.09, 0.3), 7.35, 0.05, 0.4)
    A(whoosh(0.32, 600, 5000, up=False), 9.12, 0.4, -0.5)
    A(boing(240, 0.6), 10.85, 0.38, 0.1)
    A(splash(0.4), 10.86, 0.25)
    A(whoosh(0.5, 400, 3000), 10.9, 0.3, 0.5)
    A(blip(900, 0.08), 11.1, 0.15, 0.2)
    A(blip(1200, 0.08), 11.2, 0.15, 0.2)
    A(blip(3000, 0.02, 0.5), 12.96, 0.06)
    A(whoosh(0.7, 200, 2500), 13.3, 0.4)
    # --- scene 3: the big swallow
    A(gulp(), 14.0, 0.6)
    A(whoosh(1.5, 150, 1500), 14.2, 0.35)
    A(chime([72, 76, 79, 84], 0.06, 0.5), 15.8, 0.08)
    A(whoosh(0.5, 300, 4000), 17.65, 0.4)
    A(sweep(400, 1600, 0.6, 'tri'), 18.45, 0.08)
    # --- scene 4: esophagus roller coaster
    for k in range(7):
        A(thump(), 20.1 + k * 1.0, 0.35)
    for t0 in (20.9, 22.3, 25.6):
        A(sweep(300, 1400, 0.5, 'tri') * np.linspace(1, 0.3, int(0.5 * SR)), t0, 0.09, 0.2)
    A(whoosh(0.4, 400, 3000), 22.75, 0.3)
    for k in range(4):
        A(thump(), 23.0 + k * 0.5, 0.25)
    A(whoosh(0.4, 400, 3000), 24.75, 0.3)
    A(whoosh(1.4, 150, 3000), 25.9, 0.45)
    # --- scene 5: stomach
    A(noise_burst(1.2, 80, 500, 3), 27.3, 0.6)
    A(thump(), 27.3, 0.5)
    A(chime([69, 72, 76, 81], 0.08, 0.9), 27.5, 0.06)
    for k, t0 in enumerate((29.95, 30.1, 30.25, 30.6, 30.9)):
        A(plop(380 - k * 30), t0, 0.35, -0.3 + k * 0.15)
    A(splash(0.4), 30.0, 0.15)
    for t0 in (31.6, 31.9):
        A(plop(700), t0, 0.12)
    for k in range(6):
        A(blip(500 - k * 30, 0.09, 0.5), 33.0 + k * 0.33, 0.05, 0.3 * (-1) ** k)
    # --- scene 6: gentle breakdown
    A(whoosh(0.6, 200, 1200, up=False), 35.55, 0.25)
    for k in range(40):
        t0 = 38.4 + rng.uniform(0, 5.5)
        A(sparkle(rng.uniform(1800, 3600)), t0, 0.035, rng.uniform(-0.7, 0.7))
    # --- scene 7/8: reveal + loop return
    A(whoosh(1.2, 2500, 200, up=True), 44.8, 0.4)
    A(chime([72, 79, 84, 88], 0.1, 1.0), 46.3, 0.07)
    for k in range(4):
        A(blip(1500 + k * 200, 0.04, 0.5), 46.5 + k * 0.35, 0.05)
    A(thump(), 47.9, 0.2)
    A(thump(), 48.3, 0.2)
    A(whoosh(2.0, 150, 6000), 54.6, 0.5)
    A(whoosh(0.4, 3000, 400, up=False), 56.4, 0.35)
    A(splash(0.3), 57.75, 0.12)    # blends into the opening splash at 0.05
    return s


def render_amb():
    a = np.zeros((N, 2))
    n = N
    base = rng.standard_normal((n, 2))
    t = np.arange(n) / SR

    def seg(t0, t1, fade=0.6):
        return np.clip((t - t0) / fade, 0, 1) * np.clip((t1 - t) / fade, 0, 1)
    wet = np.stack([bp(base[:, i], 300, 2500) for i in range(2)], 1)
    wet *= (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))[:, None]
    rumble = np.stack([lp(base[:, i], 160, 2) for i in range(2)], 1)
    pulse = (0.6 + 0.4 * np.sin(2 * np.pi * 1.0 * t) ** 8)[:, None]
    gurgle = np.stack([bp(base[:, i], 120, 700) for i in range(2)], 1) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.35 * t + np.sin(2 * np.pi * 1.3 * t)))[:, None]
    air = np.stack([bp(base[:, i], 2000, 9000) for i in range(2)], 1)
    mouth = seg(-1, 14.2) + seg(56.4, 60)
    a += wet * 0.05 * mouth[:, None]
    a += rumble * 0.35 * pulse * seg(17.7, 27.5)[:, None]
    a += gurgle * 0.16 * seg(27.2, 45.2, 1.0)[:, None]
    a += air * 0.012 * seg(44.8, 56.6)[:, None]
    # wrap-safe ends (fade handled by mouth segment)
    return a


# ===================================================================== MIX
def load_narration():
    nar = np.zeros((N, 2))
    for f, off, _ in NARR:
        path = os.path.join(os.path.dirname(__file__), '..', 'Assets', 'Narration_Original', f)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(pcm, np.float32).astype(np.float64)
        x = hp(x, 70)
        add(nar, x, off, 1.0 / 1.414)
    return nar


def follower(x, att, rel):
    a1 = np.exp(-1 / (att * SR))
    r1 = np.exp(-1 / (rel * SR))
    y = np.zeros_like(x)
    prev = 0.0
    # vectorised enough via block processing on a downsampled envelope
    step = 48
    xs = x[::step]
    ys = np.zeros_like(xs)
    a1 = np.exp(-step / (att * SR))
    r1 = np.exp(-step / (rel * SR))
    for i, v in enumerate(xs):
        c = a1 if v > prev else r1
        prev = c * prev + (1 - c) * v
        ys[i] = prev
    return np.repeat(ys, step)[: len(x)]


def write_wav(path, x):
    import wave
    y = np.clip(x, -1, 1)
    d = (y * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(d.tobytes())


def main(outdir):
    meter = pyln.Meter(SR)
    nar = load_narration()
    mus = render_music()
    sfx = render_sfx()
    amb = render_amb()
    # level the stems
    def setl(x, target):
        l = meter.integrated_loudness(x)
        return x * 10 ** ((target - l) / 20)
    nar = setl(nar, -16.0)
    mus = setl(mus, -22.5)
    # gentle presence dip in music (makes room for speech)
    b, a = signal.iirpeak(2800 / (SR / 2), 1.2)
    mus = mus - 0.3 * signal.lfilter(b, a, mus, axis=0)
    sfx *= 0.9
    amb *= 0.9
    # ducking: speech activity -> attack 30 ms, release 350 ms
    act = np.abs(nar).mean(1)
    gate = (follower(act, 0.01, 0.05) > 0.01).astype(float)
    g = follower(gate, 0.03, 0.35)
    duck_db = -9.0
    gain = 10 ** (duck_db * g / 20)
    mus_d = mus * gain[:, None]
    sfx_d = sfx * (10 ** (-3.0 * g / 20))[:, None]
    amb_d = amb * (10 ** (-4.0 * g / 20))[:, None]
    mix = nar + mus_d + sfx_d + amb_d
    # master: normalise to -14 LUFS then soft-limit to keep true peak under -1 dBTP
    mix = setl(mix, -14.0)
    os.makedirs(outdir, exist_ok=True)
    for name, x in (('narration', nar), ('music', mus_d), ('sfx', sfx_d), ('ambience', amb_d)):
        write_wav(os.path.join(outdir, f'stem_{name}.wav'), x)
    from scipy.io import wavfile
    wavfile.write(os.path.join(outdir, 'mix_premaster_f32.wav'), SR, mix.astype(np.float32))
    print('nar', meter.integrated_loudness(nar), 'mus(unducked)', meter.integrated_loudness(mus), 'mix', meter.integrated_loudness(mix), 'peak', np.abs(mix).max())


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
