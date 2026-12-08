"""EP.22 audio: original disco-chiptune score + synthesized SFX + narration-led mix.
All music and effects are generated here from scratch (no samples, no licensed material).
Outputs stems to ../Music, ../Sound_Effects, ../Audio_Mix
"""
import os, subprocess, json, math
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SR = 44100
END = 48.40
N = int(END * SR)
BPM = 124.0
BEAT = 60.0 / BPM
STEP = BEAT / 4
rng = np.random.default_rng(2222)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)


def bp(x, f1, f2, order=2):
    return sosfilt(butter(order, [f1, f2], 'band', fs=SR, output='sos'), x)


def env_adsr(n, a=0.005, d=0.08, s=0.6, r=0.05):
    t = np.arange(n) / SR
    dur = n / SR
    e = np.where(t < a, t / max(a, 1e-6), np.where(t < a + d, 1 - (1 - s) * (t - a) / d, s))
    rel = np.clip((dur - t) / r, 0, 1)
    return e * rel


def pulse(f, dur, duty=0.5, vib=0.0):
    t = np.arange(int(dur * SR)) / SR
    ph = np.cumsum(np.full_like(t, f) * (1 + vib * np.sin(2 * np.pi * 6 * t))) / SR
    return np.where((ph % 1.0) < duty, 1.0, -1.0)


def tri(f, dur):
    t = np.arange(int(dur * SR)) / SR
    ph = (f * t) % 1.0
    return 4 * np.abs(ph - 0.5) - 1


def add(buf, sig, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= buf.shape[0] or i + len(sig) <= 0:
        return
    j0 = max(0, -i)
    sig = sig[j0:]
    i = max(0, i)
    n = min(len(sig), buf.shape[0] - i)
    l = math.cos((pan + 1) * math.pi / 4)
    r = math.sin((pan + 1) * math.pi / 4)
    buf[i:i + n, 0] += sig[:n] * gain * l * 1.414
    buf[i:i + n, 1] += sig[:n] * gain * r * 1.414


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)

# ------------------------------------------------------------------ drums
def kick():
    n = int(0.22 * SR); t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 28)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14)


def clap():
    n = int(0.16 * SR); t = np.arange(n) / SR
    x = rng.standard_normal(n)
    e = np.exp(-t * 30) + 0.6 * np.exp(-((t - 0.012) * 400) ** 2) + 0.5 * np.exp(-((t - 0.024) * 400) ** 2)
    return bp(x, 900, 3500) * e


def hat(open_=False):
    n = int((0.16 if open_ else 0.035) * SR); t = np.arange(n) / SR
    return hp(rng.standard_normal(n), 7000) * np.exp(-t * (18 if open_ else 110))


def tom(f0):
    n = int(0.25 * SR); t = np.arange(n) / SR
    f = f0 * (1 + 0.6 * np.exp(-t * 20))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11)

# ------------------------------------------------------------------ score
PROG = [(57, [57, 60, 64]), (50, [50, 53, 57]), (55, [55, 59, 62]), (48, [48, 52, 55])]   # Am Dm G C
SECTIONS = [  # (start, end, name)
    (0.0, 8.72, 'party'), (8.72, 17.6, 'resort'), (17.6, 25.25, 'curious'), (25.25, 31.35, 'action'),
    (31.35, 36.02, 'tension'), (36.02, 42.12, 'drive'), (42.12, 47.31, 'deflate'), (47.31, END, 'sting')]


def section(t):
    for a, b, n in SECTIONS:
        if a <= t < b:
            return n
    return 'sting'


def build_music():
    drums = np.zeros((N, 2)); bass = np.zeros((N, 2)); keys = np.zeros((N, 2)); lead = np.zeros((N, 2))
    K, C, Hc, Ho = kick(), clap(), hat(), hat(True)
    nsteps = int(47.31 / STEP) + 1
    for s in range(nsteps):
        t = s * STEP
        sec = section(t)
        beat_i, sub = divmod(s, 4)
        bar = beat_i // 4
        root, chord = PROG[bar % 4]
        on_beat = sub == 0
        # ---- drums
        if sec in ('party', 'action', 'drive'):
            if on_beat: add(drums, K, t, 0.9)
            if on_beat and beat_i % 2 == 1: add(drums, C, t, 0.45)
            if sub == 2: add(drums, Ho, t, 0.16, 0.3)
            if sec != 'party' and sub in (1, 3): add(drums, Hc, t, 0.12, -0.3)
            if sec == 'action' and beat_i % 8 == 7 and sub in (0, 2): add(drums, tom(140 - sub * 20), t, 0.5)
        elif sec == 'resort':
            if on_beat and beat_i % 2 == 0: add(drums, K, t, 0.45)
            if sub == 2: add(drums, Hc, t, 0.10, 0.3)
        elif sec == 'curious':
            if sub in (0, 3) and beat_i % 2 == 0: add(drums, Hc, t, 0.12)
            if on_beat and beat_i % 4 == 0: add(drums, K, t, 0.4)
        elif sec == 'tension':
            if on_beat and beat_i % 2 == 0: add(drums, K, t, 0.75)
            dens = (t - 31.35) / 4.67
            if sub == 2 or (dens > 0.5 and sub % 1 == 0): add(drums, Hc, t, 0.08 + 0.08 * dens)
        elif sec == 'deflate':
            if on_beat and beat_i % 2 == 0: add(drums, K, t, 0.35)
            if sub == 2: add(drums, Hc, t, 0.06)
        # ---- bass (funk octaves)
        if sec in ('party', 'action', 'drive', 'tension', 'curious', 'resort', 'deflate'):
            pat = [0, None, 12, 0, None, 0, 12, None] if sec in ('party', 'action', 'drive') else [0, None, None, 7, None, None, 12, None]
            p = pat[s % 8]
            if p is not None and not (sec == 'tension' and s % 2):
                f = mtof(root - 24 + p)
                if sec == 'deflate': f *= 0.985
                dur = STEP * 0.9
                sig = (pulse(f, dur, 0.25) * 0.6 + tri(f, dur) * 0.6) if sec not in ('resort', 'curious') else tri(f, dur) * 0.9
                sig = lp(sig, 900) * env_adsr(len(sig), 0.003, 0.05, 0.7, 0.02)
                add(bass, sig, t, 0.32)
        # ---- chord stabs / pads
        if sec in ('party', 'drive') and sub == 2:
            sig = sum(pulse(mtof(m), STEP * 0.8, 0.5) for m in chord) / 3
            add(keys, lp(sig, 2500) * env_adsr(len(sig), 0.002, 0.06, 0.3, 0.03), t, 0.22, 0.2)
        if sec in ('resort', 'deflate') and s % 16 == 0:
            dur = BEAT * 4
            sig = sum(pulse(mtof(m + 12), dur, 0.5, vib=0.004) + pulse(mtof(m + 12) * 1.004, dur, 0.5) for m in chord) / 6
            add(keys, lp(sig, 1400) * env_adsr(len(sig), 0.25, 0.4, 0.6, 0.5), t, 0.16 if sec == 'resort' else 0.11)
        # ---- arps / lead
        if sec in ('party', 'curious', 'action', 'drive'):
            arp = [chord[0], chord[1], chord[2], chord[1] + 12 if False else chord[2] + 5 - 5, chord[0] + 12, chord[2], chord[1], chord[2] + 12]
            if sec == 'curious' and s % 2:
                continue
            m = arp[s % 8] + (12 if sec in ('action', 'drive') else 0)
            sig = pulse(mtof(m), STEP * 0.7, 0.125 if sec != 'curious' else 0.5)
            if sec == 'curious':
                sig = tri(mtof(m + 12), STEP * 1.2)
            add(lead, sig * env_adsr(len(sig), 0.002, 0.05, 0.4, 0.02), t, 0.09, -0.25 if s % 2 else 0.25)
        if sec == 'resort' and s % 8 in (0, 3, 6):
            m = chord[(s // 8) % 3] + 12
            sig = tri(mtof(m), STEP * 2.5)
            add(lead, sig * env_adsr(len(sig), 0.01, 0.2, 0.3, 0.1), t, 0.12, 0.3)
    # tension riser
    tt0, tt1 = 31.35, 36.0
    n = int((tt1 - tt0) * SR); tt = np.arange(n) / SR
    f = 110 * 2 ** (tt / (tt1 - tt0) * 2)
    rise = (np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.5 + pulse(55, tt1 - tt0, 0.5)[:n] * 0.25) * (tt / (tt1 - tt0)) ** 1.5
    add(keys, lp(rise, 2000), tt0, 0.25)
    # final comedic sting: descending "wah-wah-wah-waaah" + thud
    t0 = 47.36
    for i, (m, dur) in enumerate(((64, 0.2), (63, 0.2), (62, 0.2), (61, 0.62))):
        n = int(dur * SR); tt = np.arange(n) / SR
        bend = 1 - (0.06 * tt / dur if i == 3 else 0)
        f = mtof(m - 12) * bend * (1 + 0.012 * np.sin(2 * np.pi * 7 * tt) * (i == 3))
        sig = np.where((np.cumsum(f) / SR % 1) < 0.35, 1.0, -1.0)
        sig = lp(sig, 1800) * env_adsr(n, 0.01, 0.05, 0.8, 0.06)
        add(lead, sig, t0 + i * 0.2, 0.34)
    add(drums, kick(), t0 + 0.92, 0.9)
    add(drums, clap(), t0 + 0.92, 0.3)
    mus = drums + bass + keys + lead
    return mus, dict(drums=drums, bass=bass, keys=keys, lead=lead)

# ------------------------------------------------------------------ SFX
def noise(d):
    return rng.standard_normal(int(d * SR))


def whoosh(d, f0, f1, rev=False):
    n = int(d * SR); x = noise(d)
    out = np.zeros(n)
    seg = 512
    for i in range(0, n, seg):
        u = i / n
        f = f0 * (f1 / f0) ** u
        out[i:i + seg] = bp(x[max(0, i - 2048):i + seg], f * 0.6, min(f * 1.6, 18000))[-len(out[i:i + seg]):]
    e = np.sin(np.pi * np.linspace(0, 1, n)) ** 2
    if rev:
        e = np.linspace(0, 1, n) ** 3
    return out * e


def blip(f0, f1, d, shape='sine'):
    n = int(d * SR); t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (t / d)
    ph = np.cumsum(f) / SR
    s = np.sin(2 * np.pi * ph) if shape == 'sine' else np.where(ph % 1 < 0.5, 1.0, -1.0)
    return s * np.exp(-t / d * 3)


def ahh_sigh(d=0.95):
    """Short cartoon 'ahh~' (satisfied, breathy) - formant synthesis, no recorded voice."""
    from scipy.signal import lfilter
    n = int(d * SR); t = np.arange(n) / SR
    f0 = 150 + 30 * np.sin(np.pi * np.clip(t / 0.35, 0, 1)) - 45 * np.clip((t - 0.35) / (d - 0.35), 0, 1) ** 1.3
    f0 = f0 * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * t))
    ph = np.cumsum(f0) / SR
    src = (2 * (ph % 1.0) - 1) - 0.5 * np.sin(2 * np.pi * ph)     # bright glottal-ish source
    breath = rng.standard_normal(n)
    mixw = np.clip((t - 0.45) / (d - 0.45), 0, 1)                   # voice fades into breath ('...hh')
    exc = src * (1 - 0.75 * mixw) * 0.6 + breath * (0.18 + 0.5 * mixw) * 0.5
    out = np.zeros(n)
    for f, bw, g in ((780, 90, 1.0), (1180, 110, 0.6), (2650, 160, 0.25), (3400, 220, 0.12)):
        r = math.exp(-math.pi * bw / SR); th = 2 * math.pi * f / SR
        out += g * lfilter([1 - r], [1, -2 * r * math.cos(th), r * r], exc)
    env = np.clip(t / 0.09, 0, 1) * np.clip((d - t) / 0.3, 0, 1) ** 1.5
    out = out * env
    return out / (np.abs(out).max() + 1e-9)


def build_sfx():
    st = {k: np.zeros((N, 2)) for k in ('ahh','party_amb', 'micro_amb', 'bubbles', 'yeast', 'liquid', 'glass', 'digestive', 'accents', 'impacts')}
    # party ambience: crowd murmur (filtered noise with slow AM) in human-scale scenes
    for a, b in ((0.0, 8.72), (34.25, 36.02), (38.22, 39.25)):
        d = b - a
        x = bp(noise(d), 250, 1800, 2)
        t = np.arange(len(x)) / SR
        am = 0.6 + 0.4 * np.sin(2 * np.pi * 3.1 * t) * np.sin(2 * np.pi * 0.7 * t + 1)
        e = np.clip(t / 0.15, 0, 1) * np.clip((d - t) / 0.15, 0, 1)
        if a > 0: e *= 0.7
        add(st['party_amb'], x * am * e, a, 0.05, -0.2)
        add(st['party_amb'], bp(noise(d), 400, 2500) * am[::-1] * e, a, 0.04, 0.3)
    # microscopic underwater ambience + fizz
    for a, b in ((8.72, 34.25), (36.02, 38.22)):
        d = b - a
        x = lp(noise(d), 300)
        t = np.arange(len(x)) / SR
        e = np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.15, 0, 1)
        add(st['micro_amb'], x * e * (0.8 + 0.2 * np.sin(2 * np.pi * 0.3 * t)), a, 0.35)
        fz = np.zeros(len(x))
        idx = rng.integers(0, len(x) - 200, int(d * 90))
        for i in idx:
            fz[i:i + 60] += np.exp(-np.arange(60) / 10) * rng.uniform(-1, 1)
        add(st['micro_amb'], hp(fz, 4000) * e, a, 0.12)
        # bubble pops / blips
        for k in range(int(d * 2.4)):
            tb = a + rng.uniform(0.2, d - 0.2)
            f = rng.uniform(500, 1400)
            add(st['bubbles'], blip(f, f * 1.8, rng.uniform(0.04, 0.09)), tb, rng.uniform(0.05, 0.12), rng.uniform(-0.7, 0.7))
    # the launch moment: one short satisfied 'ahh~' (cartoon, ~1 s) - can be muted via the 'ahh' stem
    if os.environ.get('EP22_NO_AHH') != '1':
        add(st['ahh'], ahh_sigh(0.95), 2.40, 0.55, 0.15)
    # airborne whoosh + tracking + splash
    add(st['accents'], whoosh(0.8, 600, 3500), 2.42, 0.5, 0.6)
    add(st['accents'], whoosh(0.9, 2500, 500), 4.75, 0.45, 0.0)
    sp = lp(noise(0.5), 3000) * np.exp(-np.arange(int(0.5 * SR)) / SR * 9)
    add(st['liquid'], sp, 5.62, 0.6)
    for k in range(6):
        add(st['bubbles'], blip(700 + k * 140, 1400 + k * 200, 0.06), 5.65 + k * 0.05, 0.15, rng.uniform(-0.5, 0.5))
    # crash zoom into the beer + plunge
    add(st['accents'], whoosh(0.45, 400, 6000, rev=True), 8.27, 0.45)
    add(st['liquid'], lp(noise(0.7), 900) * np.exp(-np.arange(int(0.7 * SR)) / SR * 5), 8.72, 0.7)
    # five-star chimes
    for i, ts in enumerate((13.42, 13.56, 13.70, 13.84, 13.98)):
        add(st['accents'], blip(mtof(76 + [0, 2, 4, 7, 9][i]), mtof(76 + [0, 2, 4, 7, 9][i]), 0.25, 'square') * 0.5, ts, 0.10, -0.4 + i * 0.2)
    # yeast movement (soft wobbly boings)
    for ts in (15.25, 16.6):
        n = int(0.35 * SR); t = np.arange(n) / SR
        add(st['yeast'], np.sin(2 * np.pi * (220 * t + 30 * np.sin(2 * np.pi * 9 * t) / 9)) * np.exp(-t * 7), ts, 0.22, 0.4)
    for ts in (18.10, 18.55, 19.85, 20.60):           # science reveal pops
        add(st['accents'], blip(900, 1800, 0.08, 'square') * 0.4, ts, 0.12)
    add(st['accents'], blip(1500, 3000, 0.3) * 0.5, 24.1, 0.15)     # "Respect" sparkle
    add(st['yeast'], blip(400, 250, 0.25), 24.9, 0.15)
    # bubble disaster
    n = int(1.4 * SR); t = np.arange(n) / SR
    add(st['impacts'], lp(noise(1.4), 200) * np.sin(np.pi * t / 1.4) + 0.5 * np.sin(2 * np.pi * (60 + 40 * t) * t) * np.sin(np.pi * t / 1.4), 25.28, 0.6)
    add(st['bubbles'], blip(180, 700, 0.5), 25.3, 0.4)
    for ts in (27.0, 27.6):
        add(st['bubbles'], blip(300, 1200, 0.12), ts, 0.35, 0.3)
        add(st['impacts'], lp(noise(0.15), 600) * np.exp(-np.arange(int(0.15 * SR)) / SR * 30), ts, 0.4)
    add(st['glass'], sum(np.sin(2 * np.pi * f * np.arange(int(0.6 * SR)) / SR) * np.exp(-np.arange(int(0.6 * SR)) / SR * (8 + i * 3)) for i, f in enumerate((2100, 3370, 5150))) * 0.3, 28.3, 0.35, 0.7)
    add(st['impacts'], kick() * 0.8, 28.3, 0.6)
    # jacuzzi swirl
    d = 1.7; x = noise(d); t = np.arange(len(x)) / SR
    sw = bp(x, 300, 2400) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)) * np.sin(np.pi * t / d)
    for i in range(len(x) // SR * 8 + 12):
        pass
    add(st['liquid'], sw, 29.65, 0.35)
    for k in range(14):
        add(st['bubbles'], blip(rng.uniform(400, 900), rng.uniform(900, 1800), 0.07), 29.7 + k * 0.11, 0.12, math.sin(k))
    # tilt rumble
    d = 2.9; t = np.arange(int(d * SR)) / SR
    rum = lp(noise(d), 120) * 2.5 + 0.4 * np.sin(2 * np.pi * 38 * t)
    add(st['impacts'], rum * np.clip(t / 1.5, 0, 1) * np.clip((d - t) / 0.2, 0, 1), 31.35, 0.55)
    add(st['liquid'], lp(noise(d), 600) * (t / d) ** 2, 31.35, 0.35)
    # reverse crash zoom + glass lift
    add(st['accents'], whoosh(0.5, 6000, 300), 34.2, 0.5)
    add(st['glass'], sum(np.sin(2 * np.pi * f * np.arange(int(0.4 * SR)) / SR) * np.exp(-np.arange(int(0.4 * SR)) / SR * 12) for f in (1800, 2950)) * 0.25, 34.55, 0.3, 0.5)
    # tsunami roar
    d = 2.25; t = np.arange(int(d * SR)) / SR
    add(st['liquid'], lp(noise(d), 1500) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.2, 0, 1) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t)), 36.0, 0.6)
    add(st['impacts'], lp(noise(0.5), 150) * np.exp(-np.arange(int(0.5 * SR)) / SR * 4), 36.02, 0.8)
    add(st['accents'], whoosh(0.3, 800, 4000), 37.95, 0.4)
    # swallow: stylised liquid flow (soft, non-gross)
    d = 3.9; t = np.arange(int(d * SR)) / SR
    flow = bp(noise(d), 150, 900) * (0.6 + 0.4 * np.sin(2 * np.pi * 5 * t)) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.3, 0, 1)
    add(st['digestive'], flow, 38.22, 0.35)
    for ts in (39.25, 39.95, 40.6, 41.2):
        add(st['digestive'], blip(220, 90, 0.18), ts, 0.35)
    for ts in (39.93, 40.55, 41.0, 41.18):
        add(st['accents'], blip(1200, 1200, 0.06, 'square') * 0.3, ts, 0.1)
    # esophagus slide
    d = 5.2; t = np.arange(int(d * SR)) / SR
    add(st['digestive'], lp(noise(d), 400) * np.clip(t / 0.2, 0, 1) * np.clip((d - t) / 0.4, 0, 1) * (0.7 + 0.3 * np.sin(2 * np.pi * 1.1 * t)), 42.12, 0.3)
    add(st['impacts'], lp(noise(0.3), 300) * np.exp(-np.arange(int(0.3 * SR)) / SR * 12), 42.12, 0.4)
    for i in range(5):   # one-star rating
        add(st['accents'], blip(mtof(84 - i * 3), mtof(84 - i * 3), 0.1, 'square') * 0.35, 46.67 + i * 0.05, 0.12)
    sfx = sum(st.values())
    return sfx, st


def narration():
    src = os.path.join(ROOT, 'Audio_Original', 'EP22_Narration.mp3')
    wav = os.path.join(ROOT, 'Project', '.cache_narr44k.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-ac', '1', '-ar', str(SR), wav], check=True)
    x, _ = sf.read(wav)
    out = np.zeros(N); out[:len(x)] = x[:N]
    return out


def speech_env(x):
    win = int(0.03 * SR)
    e = np.sqrt(np.convolve(x ** 2, np.ones(win) / win, mode='same'))
    act = (e > 0.01).astype(float)
    # attack 40 ms, release 300 ms smoothing
    out = np.zeros_like(act); v = 0.0
    a_up, a_dn = 1 - math.exp(-1 / (0.04 * SR)), 1 - math.exp(-1 / (0.30 * SR))
    for i in range(0, len(act), 64):
        tgt = act[i:i + 64].max()
        k = a_up if tgt > v else a_dn
        v = v + (tgt - v) * (1 - (1 - k) ** 64)
        out[i:i + 64] = v
    return out


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)


def main():
    narr = narration()
    mus, mstems = build_music()
    sfx, sstems = build_sfx()
    sp = speech_env(narr)[:, None]
    speech_mask = sp[:, 0] > 0.5
    nrms = rms_db(narr[speech_mask])
    # level music so that under speech it sits ~17 dB below the voice; between lines it lifts ~8 dB
    m_rms = rms_db(mus[:int(47.3 * SR)].mean(1))
    base = 10 ** ((nrms - 17 - m_rms) / 20)
    duck = (1 - sp) * 10 ** (8 / 20) + sp
    # brief dip before strongest punchlines
    for tp in (12.45, 24.10, 36.02, 42.14, 44.86):
        i0, i1 = int((tp - 0.35) * SR), int(tp * SR)
        duck[i0:i1, 0] *= np.linspace(1, 0.6, i1 - i0)
    music_mix = mus * base * duck
    s_rms = rms_db(sfx.mean(1))
    sfx_gain = 10 ** ((nrms - 12 - s_rms) / 20)
    sfx_mix = sfx * sfx_gain * (1 - 0.5 * sp)
    voice = np.stack([narr, narr], 1)
    mix = voice + music_mix + sfx_mix
    os.makedirs(os.path.join(ROOT, 'Audio_Mix'), exist_ok=True)
    # stems (pre-loudnorm, same gain staging as the mix)
    sf.write(os.path.join(ROOT, 'Audio_Mix', 'stem_narration_original.flac'), voice, SR)
    sf.write(os.path.join(ROOT, 'Music', 'EP22_disco_chiptune_full_unducked.flac'), mus / (np.abs(mus).max() + 1e-9) * 0.9, SR)
    sf.write(os.path.join(ROOT, 'Audio_Mix', 'stem_music_ducked.flac'), music_mix, SR)
    for k, v in mstems.items():
        sf.write(os.path.join(ROOT, 'Music', f'music_stem_{k}.flac'), v * base, SR)
    for k, v in sstems.items():
        sf.write(os.path.join(ROOT, 'Sound_Effects', f'sfx_{k}.flac'), v * sfx_gain, SR)
    sf.write(os.path.join(ROOT, 'Audio_Mix', 'stem_sfx.flac'), sfx_mix, SR)
    pre = os.path.join(ROOT, 'Project', '.cache_premix.wav')
    sf.write(pre, mix / max(1.0, np.abs(mix).max()), SR, subtype='FLOAT')
    # two-pass loudnorm to -14 LUFS / -1 dBTP (linear gain so the voice is not re-shaped)
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', pre, '-af', 'loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json', '-f', 'null', '-'], capture_output=True, text=True)
    js = json.loads(r.stderr[r.stderr.rfind('{'):r.stderr.rfind('}') + 1])
    af = (f"loudnorm=I=-14:TP=-1.0:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    out = os.path.join(ROOT, 'Audio_Mix', 'EP22_final_mix.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', pre, '-af', af, '-ar', str(SR), out], check=True)
    print('voice rms under speech', round(nrms, 1), 'dBFS; music under speech approx', round(rms_db((music_mix[speech_mask]).mean(1)), 1))


if __name__ == '__main__':
    main()
