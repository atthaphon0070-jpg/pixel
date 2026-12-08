"""BioPixel EP19 audio: original procedural chiptune score + synthesized SFX + ducked mix.

Everything here is generated from scratch (no samples, no existing game music).
The original narration is used unaltered except for one uniform gain in the final mix.
"""
import subprocess, json, math
import numpy as np
import wave

SR = 44100
ROOT = '/home/user/pixel/Pixel EP19'
NARR = ROOT + '/Audio_Original/EP19_Narration.mp3'
END = 54.8
N = int(END * SR)
rng = np.random.default_rng(1919)


def mf(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(dur):
    return np.arange(int(dur * SR)) / SR


def env_adsr(n, a=0.005, d=0.05, s=0.6, r=0.05):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    na = min(na, n)
    e[:na] = np.linspace(0, 1, na) if na else e[:na]
    nd = min(nd, n - na)
    e[na:na + nd] = np.linspace(1, s, nd)
    nr = min(nr, n)
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def sq(f, dur, duty=0.5, vib=0.0, vibr=5.5, slide=None):
    t = tt(dur)
    if slide is not None:
        fr = np.linspace(f, slide, len(t))
    else:
        fr = np.full(len(t), f)
    if vib:
        fr = fr * (1 + vib * np.sin(2 * np.pi * vibr * t))
    ph = np.cumsum(fr) / SR
    return np.where((ph % 1) < duty, 1.0, -1.0) * 0.5


def tri(f, dur, slide=None):
    t = tt(dur)
    fr = np.linspace(f, slide, len(t)) if slide else np.full(len(t), f)
    ph = np.cumsum(fr) / SR
    return (2 * np.abs(2 * (ph % 1) - 1) - 1) * 0.6


def sine(f, dur, slide=None):
    t = tt(dur)
    fr = np.linspace(f, slide, len(t)) if slide else np.full(len(t), f)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR)


def noise(dur, step=1):
    n = int(dur * SR)
    x = rng.uniform(-1, 1, n // step + 1)
    return np.repeat(x, step)[:n]


def lp(x, a):
    """one-pole low-pass, a in (0,1): smaller = darker"""
    y = np.zeros_like(x)
    acc = 0.0
    # vectorised via lfilter-like recursion using cumulative trick is complex; use simple loop on decimated blocks
    from scipy.signal import lfilter
    return lfilter([a], [1, -(1 - a)], x)


def put(buf, x, t0, g=1.0):
    i = int(t0 * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    if i < 0:
        x = x[-i:]
        i = 0
        j = min(len(buf), len(x))
    buf[i:j] += x[:j - i] * g


# ============================================================== MUSIC
BPM = 140
B = 60 / BPM  # beat
music = np.zeros(N)


def note(t0, m, dur, inst='sq', g=0.2, duty=0.25, a=0.004, d=0.06, s=0.55, r=0.04, vib=0.0, slide=None, vibr=5.5):
    if inst == 'sq':
        x = sq(mf(m), dur, duty, vib, vibr, slide=mf(slide) if slide else None)
    elif inst == 'tri':
        x = tri(mf(m), dur, slide=mf(slide) if slide else None)
    else:
        x = sine(mf(m), dur)
    x = x * env_adsr(len(x), a, d, s, r)
    put(music, x, t0, g)


def kick(t0, g=0.5):
    x = sine(150, 0.16, slide=42) * np.exp(-tt(0.16) * 22)
    put(music, x, t0, g)


def snare(t0, g=0.22):
    x = lp(noise(0.14, 2), 0.5) * np.exp(-tt(0.14) * 28) + sine(190, 0.14) * np.exp(-tt(0.14) * 40) * 0.4
    put(music, x, t0, g)


def hat(t0, g=0.06):
    x = noise(0.04) * np.exp(-tt(0.04) * 90)
    x = x - lp(x, 0.3)
    put(music, x, t0, g)


def tom(t0, m, g=0.3):
    x = sine(mf(m), 0.35, slide=mf(m) * 0.6) * np.exp(-tt(0.35) * 9)
    put(music, x, t0, g)


def crash(t0, g=0.18, dur=1.6):
    x = noise(dur) * np.exp(-tt(dur) * 3)
    put(music, x - lp(x, 0.2), t0, g)


def boom(t0, g=0.7):
    x = sine(70, 1.4, slide=28) * np.exp(-tt(1.4) * 3.2)
    x += lp(noise(1.4), 0.03) * np.exp(-tt(1.4) * 4) * 2
    put(music, x, t0, g)


# --- A: playful adventure (0 - 11.1) in C major, BioPixel hero motif (original)
CH_A = [(48, [60, 64, 67]), (53, [65, 69, 72]), (55, [67, 71, 74]), (48, [60, 64, 67])]
HERO_MOTIF = [(0, 72, .5), (.5, 76, .5), (1, 79, .5), (1.5, 81, .5), (2, 79, .75), (2.75, 76, .25), (3, 74, .5), (3.5, 76, .5)]
HERO_MOTIF2 = [(0, 77, .5), (.5, 76, .5), (1, 74, .5), (1.5, 72, .5), (2, 74, 1.0), (3, 67, .5), (3.5, 71, .5)]
bar = 4 * B
nb = int(11.1 / bar) + 1
for b in range(nb):
    t0 = b * bar
    root, chord = CH_A[b % 4]
    for k in range(8):
        tk = t0 + k * B / 2
        if tk >= 11.1:
            break
        note(tk, root + (12 if k % 2 else 0), B / 2 * 0.9, 'tri', 0.32)
        hat(tk)
    for k in range(4):
        tk = t0 + k * B
        if tk < 11.1:
            (kick if k % 2 == 0 else snare)(tk)
    motif = HERO_MOTIF if b % 2 == 0 else HERO_MOTIF2
    for (o, m, dd) in motif:
        tk = t0 + o * B
        if tk < 10.9:
            note(tk, m, dd * B * 0.92, 'sq', 0.13, duty=0.25, vib=0.004)
    for k, m in enumerate(chord):
        if t0 + 2 * B < 11.1:
            note(t0 + 2 * B + k * 0.03, m, B * 0.4, 'sq', 0.05, duty=0.125)

# --- B: ant discovery, mysterious ticks (11.1 - 17.35) A minor
t0 = 11.1
pent = [69, 72, 74, 76, 79, 81]
i = 0
while t0 < 17.3:
    note(t0, 45, B * 0.8, 'tri', 0.34, a=0.01, s=0.5)
    if i % 2 == 0:
        note(t0 + B * 0.5, 52, B * 0.3, 'tri', 0.2)
    for k in range(4):
        if rng.random() < 0.55:
            note(t0 + k * B / 4, pent[rng.integers(0, 6)] + 12, B / 4 * 0.5, 'sq', 0.04, duty=0.125, r=0.02)
    hat(t0 + B / 2, 0.04)
    if i % 4 == 3:
        note(t0, 68, B * 1.5, 'sq', 0.05, duty=0.5, vib=0.01, a=0.1)  # tension semitone
    t0 += B
    i += 1

# --- C: kidnapping / table descent action (17.35 - 27.6)
t0 = 17.35
CH_C = [45, 41, 43, 40]
ARP = {45: [69, 72, 76, 81], 41: [65, 69, 72, 77], 43: [67, 71, 74, 79], 40: [64, 68, 71, 76]}
b = 0
while t0 < 27.55:
    root = CH_C[b % 4]
    for k in range(8):
        tk = t0 + k * B / 2
        if tk >= 27.55:
            break
        note(tk, root + (0 if k % 4 != 2 else 12), B / 2 * 0.85, 'sq', 0.11, duty=0.5, s=0.7)
        note(tk, root - 12, B / 2 * 0.85, 'tri', 0.3)
        hat(tk, 0.07)
    for k in range(4):
        tk = t0 + k * B
        if tk < 27.55:
            kick(tk, 0.5)
            if k % 2:
                snare(tk)
    for k in range(16):
        tk = t0 + k * B / 4
        if tk < 27.4 and not (24.0 < tk < 25.0):
            note(tk, ARP[root][k % 4] + (12 if (b % 2 and k >= 8) else 0), B / 4 * 0.8, 'sq', 0.05, duty=0.25, r=0.01)
    t0 += bar
    b += 1
# edge riser + descent glissando
note(24.0, 64, 1.0, 'sq', 0.08, duty=0.5, slide=88, a=0.05)
note(25.0, 88, 1.1, 'sq', 0.08, duty=0.25, slide=52, vib=0.02, vibr=11)
crash(27.62, 0.25, 2.0)

# --- D: underground empire (27.6 - 36.0) D minor, expansive
CH_D = [[50, 53, 57, 62], [46, 50, 53, 58], [43, 46, 50, 55], [45, 49, 52, 57]]
t0 = 27.7
b = 0
MEL_D = [74, 77, 81, 79, 77, 76, 74, 73, 74, 81, 86, 84, 82, 81, 79, 81]
while t0 < 35.95:
    ch = CH_D[b % 4]
    dur = min(bar, 36.0 - t0)
    for m in ch:
        for det in (0.0, 0.07):
            note(t0, m + det, dur, 'sq', 0.025, duty=0.5, a=0.4, d=0.2, s=0.8, r=0.4)
    note(t0, ch[0] - 12, dur * 0.95, 'tri', 0.3, a=0.05, s=0.8, r=0.2)
    for k in range(4):
        tk = t0 + k * B
        if tk < 35.9:
            m = MEL_D[(b * 4 + k) % 16]
            note(tk, m, B * 0.95, 'tri', 0.14, a=0.02, s=0.7, vib=0.006)
        if k in (0, 2) and tk < 35.9:
            tom(tk, 40 if k == 0 else 43, 0.2)
        if tk < 35.9:
            hat(tk + B / 2, 0.035)
    t0 += bar
    b += 1

# --- E: queen's chamber boss theme (36.0 - 44.1)
t0 = 36.0
OST = [38, 38, 41, 38, 39, 38, 36, 38]
while t0 < 44.05:
    for k in range(8):
        tk = t0 + k * B / 2
        if tk >= 44.05:
            break
        lit = tk > 39.17
        note(tk, OST[k] - 12 + (0 if not lit else 0), B / 2 * 0.9, 'sq', 0.12 if lit else 0.08, duty=0.5, s=0.8)
        note(tk, OST[k] - 24, B / 2 * 0.9, 'tri', 0.36)
        if lit:
            hat(tk, 0.05)
    tom(t0, 38, 0.35)
    tom(t0 + 2 * B, 36, 0.25)
    if t0 > 39.0:
        kick(t0, 0.5)
        kick(t0 + 2 * B, 0.5)
        for m in (62, 65, 69):
            note(t0 + B, m, B * 2.5, 'sq', 0.035, duty=0.25, a=0.08, vib=0.01)
    t0 += bar
boom(39.17, 0.8)
for m in (50, 57, 62, 65):
    note(39.17, m, 1.8, 'sq', 0.05, duty=0.5, a=0.01, d=0.5, s=0.4, r=0.6)
boom(41.18, 0.9)
boom(42.18, 0.6)
boom(43.07, 0.5)

# --- F: realization, almost silent (44.1 - 48.3) – a lone drone and a heartbeat
x = sine(mf(38), 4.2) * env_adsr(int(4.2 * SR), 0.3, 0.1, 1.0, 0.5)
put(music, x, 44.1, 0.05)
for k in range(5):
    put(music, sine(55, 0.12, slide=40) * np.exp(-tt(0.12) * 25), 44.3 + k * 0.85, 0.35)
    put(music, sine(55, 0.12, slide=40) * np.exp(-tt(0.12) * 25), 44.5 + k * 0.85, 0.22)
note(47.25, 75, 1.0, 'sq', 0.05, duty=0.125, vib=0.03, vibr=8, a=0.01)
note(47.25, 74, 1.0, 'sq', 0.05, duty=0.125, vib=0.03, vibr=7, a=0.01)

# --- G: the lean (48.3 - 49.9) rising tremolo, then cut
for k in range(int(1.6 / (B / 4))):
    tk = 48.3 + k * B / 4
    note(tk, 50 + k * 0.6, B / 4 * 0.7, 'sq', 0.04 + 0.002 * k, duty=0.25, r=0.01)
    note(tk, 38, B / 4 * 0.7, 'tri', 0.25)

# --- H: colony returns to routine + comedic sting (51.3 - 54.8)
t0 = 51.35
for k in range(int(1.9 / (B / 2))):
    tk = t0 + k * B / 2
    note(tk, [45, 52, 45, 50][k % 4], B / 2 * 0.6, 'tri', 0.18)
    note(tk, [81, 84, 81, 79][k % 4], B / 2 * 0.3, 'sq', 0.025, duty=0.125, r=0.01)
for k, m in enumerate((67, 66, 65)):
    note(53.25 + k * 0.28, m, 0.26, 'sq', 0.12, duty=0.5, vib=0.01)
note(53.25 + 3 * 0.28, 64, 0.65, 'sq', 0.12, duty=0.5, vib=0.04, vibr=6, r=0.25)
note(53.25, 43, 1.5, 'tri', 0.3, r=0.4)
kick(54.15, 0.45)

# ============================================================== SFX stems
amb = np.zeros(N)
ants = np.zeros(N)
act = np.zeros(N)
char = np.zeros(N)
trans = np.zeros(N)


def whoosh(buf, t0, dur, g=0.3, f0=0.02, f1=0.3):
    x = noise(dur)
    n = len(x)
    a = np.linspace(f0, f1, n)
    y = np.zeros(n)
    acc = 0.0
    # time-varying one-pole lowpass
    for blk in range(0, n, 256):
        aa = a[blk]
        seg = x[blk:blk + 256]
        out = np.empty_like(seg)
        for i_ in range(len(seg)):
            acc += aa * (seg[i_] - acc)
            out[i_] = acc
        y[blk:blk + 256] = out
    e = np.sin(np.linspace(0, np.pi, n)) ** 1.5
    put(buf, y * e * 3, t0, g)


def click(buf, t0, g=0.08, f=3000):
    x = sine(f, 0.012) * np.exp(-tt(0.012) * 400)
    put(buf, x, t0, g)


def steps(buf, a, b, rate=14, g=0.05, seed=0):
    r = np.random.default_rng(seed)
    t0 = a
    while t0 < b:
        click(buf, t0 + r.uniform(0, 0.02), g * r.uniform(0.6, 1.0), r.uniform(2200, 4200))
        t0 += 1 / rate
    return


def chirp(buf, t0, g=0.05, f0=1800, f1=2600, dur=0.07):
    x = sq(f0, dur, 0.25, slide=f1) * env_adsr(int(dur * SR), 0.002, 0.02, 0.6, 0.02)
    put(buf, x, t0, g)


def thump(buf, t0, g=0.4, f=110):
    x = sine(f, 0.25, slide=f * 0.4) * np.exp(-tt(0.25) * 14) + lp(noise(0.25), 0.08) * np.exp(-tt(0.25) * 20)
    put(buf, x, t0, g)


# 01 airborne whoosh, landing, slide
whoosh(trans, 0.0, 2.3, 0.35, 0.05, 0.35)
thump(act, 2.25, 0.45, 140)
put(act, lp(noise(0.12), 0.25) * np.exp(-tt(0.12) * 30), 2.25, 0.25)
x = lp(noise(0.7), 0.12) * np.linspace(1, 0, int(0.7 * SR)) ** 2
put(act, x, 2.3, 0.35)
# room ambience (0 - 27.6): soft filtered room tone
put(amb, lp(noise(27.6), 0.01) * 1.2, 0.0, 0.18)
# 02 pullback + condom-box accent
whoosh(trans, 3.42, 0.8, 0.28, 0.3, 0.03)
chirp(char, 6.12, 0.05, 1200, 1500, 0.09)
whoosh(trans, 6.55, 0.5, 0.12, 0.03, 0.2)
# 04 ant footsteps, stop, antenna accents
steps(ants, 11.1, 12.7, 16, 0.05, 1)
chirp(ants, 12.68, 0.08, 2600, 3400, 0.05)
for k in range(6):
    chirp(ants, 13.0 + k * 0.35, 0.035, 2400 + 200 * k, 2000, 0.05)
# 05 stare – suspense rumble + antenna clicks
put(amb, lp(noise(2.9), 0.006) * np.linspace(0, 1, int(2.9 * SR)), 14.5, 0.9)
for k in range(8):
    chirp(ants, 14.6 + k * 0.33, 0.03, 2100, 2800, 0.04)
# 06 grab
thump(act, 18.45, 0.4, 200)
click(act, 18.44, 0.3, 1500)
steps(ants, 18.6, 27.0, 20, 0.04, 2)
# 07 shout impacts
thump(act, 20.8, 0.35, 120)
thump(act, 21.35, 0.2, 140)
# 08 route
thump(act, 23.35, 0.35, 160)
thump(act, 23.55, 0.15, 180)
whoosh(trans, 24.4, 0.6, 0.15, 0.02, 0.15)
whoosh(trans, 25.0, 1.1, 0.35, 0.25, 0.03)
whoosh(trans, 27.0, 0.6, 0.3, 0.2, 0.01)
thump(act, 27.62, 0.5, 70)
# underground ambience (27.6 - END)
put(amb, lp(noise(END - 27.6), 0.004) * 3.0, 27.6, 0.5)
r2 = np.random.default_rng(9)
for k in range(40):
    t0 = r2.uniform(27.8, 36.0)
    for j in range(r2.integers(2, 6)):
        click(amb, t0 + j * 0.03, 0.03, r2.uniform(800, 1800))  # falling soil particles
steps(ants, 27.8, 36.0, 10, 0.025, 3)
# 11 chamber
whoosh(trans, 36.0, 0.6, 0.3, 0.25, 0.02)
put(amb, sine(41, 8.0) * env_adsr(int(8 * SR), 1.0, 0.1, 1.0, 1.0), 36.0, 0.18)  # deep rumble
# 13 gulp (soft cartoon)
x = sine(420, 0.2, slide=160) * env_adsr(int(0.2 * SR), 0.01, 0.05, 0.7, 0.05)
put(char, x, 45.05, 0.22)
# 14 realization tail-curl twang
chirp(char, 47.3, 0.06, 900, 600, 0.25)
# 15 lean creak, final whoosh, snap (no chewing)
whoosh(trans, 49.55, 0.45, 0.45, 0.02, 0.4)
thump(act, 49.93, 0.45, 90)
click(act, 49.92, 0.25, 900)
# 16 routine footsteps
steps(ants, 51.3, 54.6, 12, 0.03, 4)

# ============================================================== MIX
def load_narr():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', NARR, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    out = np.zeros(N)
    out[:min(N, len(x))] = x[:N]
    return out


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def wav(path, x, ch=1):
    y = np.clip(x, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y * 32767).astype(np.int16).tobytes())


narr = load_narr()
# speech detector -> ducking envelope (attack 30 ms, release 350 ms)
win = int(0.02 * SR)
lvl = np.sqrt(np.convolve(narr ** 2, np.ones(win) / win, 'same'))
speech = (lvl > 10 ** (-38 / 20)).astype(float)
duck = np.zeros(N)
acc = 0.0
att, rel = 1 - math.exp(-1 / (0.03 * SR)), 1 - math.exp(-1 / (0.35 * SR))
for i in range(0, N, 64):
    tgt = speech[i]
    acc += ((att if tgt > acc else rel) * 64) * (tgt - acc)
    acc = min(1, max(0, acc))
    duck[i:i + 64] = acc

speech_rms = rms_db(narr[speech > 0])
music_gain_db = speech_rms - rms_db(music[music != 0]) - 6   # music ~6 dB under voice when alone
duck_db = -10.0                                               # -> ~18 dB under voice during speech
mg = 10 ** ((music_gain_db + duck_db * duck) / 20)
music_m = music * mg
fx_gain = 10 ** ((speech_rms - rms_db(act[act != 0]) - 8) / 20)
fx_duck = 10 ** ((-6 * duck) / 20)
stems = {
    'narration': narr,
    'music': music_m,
    'ambience': amb * fx_gain * 0.5 * fx_duck,
    'ant_fx': ants * fx_gain * fx_duck,
    'action_fx': act * fx_gain * fx_duck,
    'character_fx': char * fx_gain,
    'transitions': trans * fx_gain * fx_duck,
}
mix = sum(stems.values())
for k, v in stems.items():
    wav(f'{ROOT}/Audio_Mix/stem_{k}.wav', v * 0.5)
wav(ROOT + '/Audio_Mix/premix.wav', mix * 0.5)
wav(ROOT + '/Music/EP19_score_chiptune.wav', music / (np.max(np.abs(music)) + 1e-9) * 0.8)
print('speech rms dB', speech_rms, 'music gain', music_gain_db)
