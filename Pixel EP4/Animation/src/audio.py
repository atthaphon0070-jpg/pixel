"""Sound design + music bed + mix for EP4.  Everything synthesised procedurally;
the seven narration files are placed unaltered (only overall mix gain)."""
import os
import subprocess
import sys
import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from timeline import V_START, T_END, TRANSITIONS

PROJ = os.path.abspath(os.path.join(HERE, '..', '..'))
SR = 48000
N = int(T_END * SR)
rng = np.random.default_rng(42)

def tt(n):
    return np.arange(n) / SR

def load_mp3(p):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()

def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], 'bandpass', fs=SR, output='sos')
    return signal.sosfilt(sos, x)

def lp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, 'lowpass', fs=SR, output='sos'), x)

def hp(x, f, order=2):
    return signal.sosfilt(signal.butter(order, f, 'highpass', fs=SR, output='sos'), x)

def add(buf, x, t0, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if i0 < 0:
        x = x[-i0:]
        i0 = 0
    n = min(len(x), N - i0)
    if n <= 0:
        return
    l = np.cos((pan + 1) * np.pi / 4)
    r = np.sin((pan + 1) * np.pi / 4)
    buf[0, i0:i0 + n] += x[:n] * gain * l * 1.414
    buf[1, i0:i0 + n] += x[:n] * gain * r * 1.414

def env(n, a, d, curve=1.0):
    t = tt(n)
    e = np.minimum(1, t / max(a, 1e-4)) * np.exp(-np.maximum(t - a, 0) / max(d, 1e-4))
    return e ** curve

def noise(n):
    return rng.standard_normal(n)

# ------------------------------------------------------------------ SFX
def wood_impact():
    n = int(0.9 * SR)
    t = tt(n)
    f = 85 * np.exp(-t * 9) + 48
    thump = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.16)
    modes = sum(a * np.sin(2 * np.pi * fr * t + p) * np.exp(-t / d) for fr, a, d, p in
                [(196, 0.7, 0.11, 0.2), (412, 0.55, 0.075, 1.0), (787, 0.4, 0.05, 2.0), (1240, 0.25, 0.035, 0.4), (2110, 0.12, 0.02, 0.8)])
    body = bp(noise(n), 250, 1800) * env(n, 0.001, 0.045) * 1.4
    click = hp(noise(n), 2500) * env(n, 0.0005, 0.004) * 0.8
    x = thump * 1.2 + modes + body + click
    return x / np.abs(x).max()

def ceramic_clink(scale=1.0):
    n = int(0.5 * SR)
    t = tt(n)
    x = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, a, d in
            [(2140, 0.5, 0.16), (3390, 0.35, 0.1), (5230, 0.2, 0.06), (7010, 0.1, 0.03)])
    x += hp(noise(n), 3000) * env(n, 0.0005, 0.003) * 0.3
    return x * scale / np.abs(x).max()

def nerve_sting(dur=0.7, f0=1700):
    n = int(dur * SR)
    t = tt(n)
    idx = 6 * np.exp(-t * 5)
    mod = np.sin(2 * np.pi * 93 * t) * idx
    car = np.sin(2 * np.pi * f0 * t + mod) * env(n, 0.004, dur * 0.3)
    shimmer = bp(noise(n), 3500, 9000) * env(n, 0.002, 0.08) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 37 * t)))
    tone = np.sin(2 * np.pi * (f0 / 2) * t) * env(n, 0.01, dur * 0.4) * 0.4
    x = car * 0.6 + shimmer * 0.5 + tone
    return x / np.abs(x).max()

def whoosh(dur=0.8, f0=300, f1=3000, rev=False):
    n = int(dur * SR)
    t = tt(n)
    x = noise(n)
    out = np.zeros(n)
    # time-varying bandpass by block processing
    blk = 1024
    for i in range(0, n, blk):
        k = i / n
        fc = f0 * (f1 / f0) ** k
        lo, hi = max(fc * 0.6, 40), min(fc * 1.6, SR / 2 - 100)
        out[i:i + blk] = bp(x[i:i + blk + 2048], lo, hi)[:len(out[i:i + blk])]
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.6
    out *= e
    if rev:
        out = out[::-1]
    return out / (np.abs(out).max() + 1e-9)

def zip_blip(dur=0.09, f0=500, f1=1900):
    n = int(dur * SR)
    t = tt(n)
    f = f0 * (f1 / f0) ** (t / dur)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / dur) ** 2
    return x

def tick(f=2400):
    n = int(0.05 * SR)
    t = tt(n)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.008) + bp(noise(n), f * 0.7, f * 1.4) * np.exp(-t / 0.004) * 0.5
    return x

def soft_thud():
    n = int(0.7 * SR)
    t = tt(n)
    f = 70 * np.exp(-t * 7) + 38
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.003, 0.22)
    x += lp(noise(n), 400) * env(n, 0.002, 0.06) * 2
    return x / np.abs(x).max()

def cloth(dur=0.6):
    n = int(dur * SR)
    t = tt(n)
    x = bp(noise(n), 700, 4500) * (np.sin(np.pi * t / dur) ** 2) * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 7 * t)))
    return x / np.abs(x).max()

def sparkle(dur):
    n = int(dur * SR)
    out = np.zeros(n)
    for _ in range(int(dur * 22)):
        i = rng.integers(0, max(1, n - 4000))
        f = rng.uniform(3000, 7500)
        m = int(0.06 * SR)
        tm = tt(m)
        out[i:i + m] += np.sin(2 * np.pi * f * tm) * np.exp(-tm / 0.012) * rng.uniform(0.3, 1)
    return out / (np.abs(out).max() + 1e-9)

def ambience(dur, kind):
    n = int(dur * SR)
    t = tt(n)
    if kind == 'room':
        x = lp(np.cumsum(noise(n)) * 0.002, 900) + lp(noise(n), 2500) * 0.15
        x += 0.15 * np.sin(2 * np.pi * 60 * t) + 0.06 * np.sin(2 * np.pi * 120 * t)
    elif kind == 'micro':
        x = lp(noise(n), 300) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.3 * t))
        x += 0.25 * np.sin(2 * np.pi * 55 * t + 0.3 * np.sin(2 * np.pi * 0.2 * t))
        bub = bp(noise(n), 500, 1400) * (np.maximum(0, np.sin(2 * np.pi * 1.7 * t + np.sin(t))) ** 6)
        x += bub * 0.4
    else:  # calm
        x = lp(noise(n), 500) * 0.6 + 0.2 * np.sin(2 * np.pi * 110 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.1 * t))
    x = x / (np.abs(x).max() + 1e-9)
    fade = np.minimum(1, np.minimum(t / 0.6, (dur - t) / 0.6))
    return x * fade

# ------------------------------------------------------------------ music
def note(m):
    return 440.0 * 2 ** ((m - 69) / 12)

def pad_voice(f, n, bright):
    t = tt(n)
    x = np.zeros(n)
    for det in (-0.12, 0.0, 0.11):
        ff = f * 2 ** (det / 12)
        ph = 2 * np.pi * ff * t + rng.uniform(0, 6)
        # soft saw approximation (few partials)
        for k in range(1, 7):
            x += np.sin(k * ph) / k * (bright ** (k - 1))
    return x

def music_at(t0, t1, prog, chord_len):
    """render music between absolute times t0..t1 following chord progression"""
    n = int((t1 - t0) * SR)
    out = np.zeros(n)
    t = t0 + tt(n)
    for ci in range(int(np.floor(t0 / chord_len)) - 1, int(np.ceil(t1 / chord_len)) + 1):
        cs = ci * chord_len
        notes = prog[ci % len(prog)]
        a = int((cs - t0) * SR)
        L = int((chord_len + 2.5) * SR)
        seg = np.zeros(L)
        for m in notes:
            seg += pad_voice(note(m), L, 0.45)
        tl = tt(L)
        e = np.minimum(1, tl / 1.2) * np.clip((chord_len + 2.5 - tl) / 2.5, 0, 1)
        seg *= e
        i0, i1 = max(a, 0), min(a + L, n)
        if i1 > i0:
            out[i0:i1] += seg[i0 - a:i1 - a]
    return lp(out, 1800)

PROG_TENSE = [[50, 57, 62, 65], [46, 53, 62, 65], [41, 53, 60, 65], [48, 55, 60, 64]]   # Dm Bb F C
PROG_CALM = [[50, 57, 62, 66], [43, 55, 62, 67], [47, 54, 62, 66], [45, 52, 61, 64]]    # D G Bm A

def music():
    tense = music_at(-3.0, T_END, PROG_TENSE, 4.0)     # index 0 == t=-3
    calm = music_at(-3.0, T_END, PROG_CALM, 4.0)
    off = int(3.0 * SR)
    t = tt(N)
    w_calm = np.clip((t - 46.5) / 3.0, 0, 1) * (1 - np.clip((t - 63.0) / 4.0, 0, 1))
    m = tense[off:off + N] * (1 - w_calm) + calm[off:off + N] * w_calm
    # seamless loop: crossfade the last 3 s into the music that precedes t=0
    pre = tense[:off]                                   # t in [-3, 0)
    k = np.clip((t[N - off:] - (T_END - 3.0)) / 3.0, 0, 1)
    m[N - off:] = m[N - off:] * (1 - k) + pre * k
    # soft heartbeat-like pulse under the microscopic sequence
    pulse = np.zeros(N)
    for b in np.arange(27.4, 37.4, 60 / 96):
        add1 = soft_thud() * 0.5
        i = int(b * SR)
        pulse[i:i + len(add1)] += add1[:max(0, min(len(add1), N - i))]
    # gentle bell arpeggio in recovery
    bells = np.zeros(N)
    for j, b in enumerate(np.arange(50.0, 62.0, 0.75)):
        mnote = [74, 78, 81, 78, 76, 74, 73, 76][j % 8]
        L = int(1.2 * SR)
        tl = tt(L)
        x = np.sin(2 * np.pi * note(mnote) * tl) * np.exp(-tl / 0.5) + 0.3 * np.sin(4 * np.pi * note(mnote) * tl) * np.exp(-tl / 0.2)
        i = int(b * SR)
        bells[i:i + L] += x[:max(0, min(L, N - i))]
    m = m / (np.abs(m).max() + 1e-9)
    return m, pulse, bells

# ------------------------------------------------------------------ build
def build():
    buf = np.zeros((2, N))
    # narration (unaltered)
    narr = np.zeros(N)
    for i in range(7):
        x = load_mp3(os.path.join(PROJ, 'Assets', 'Narration', 'VOICE %02d.mp3' % (i + 1)))
        a = int(V_START[i] * SR)
        n = min(len(x), N - a)
        narr[a:a + n] += x[:n]
    # voice envelope for ducking
    venv = np.abs(narr)
    venv = lp(venv, 4)
    venv = np.clip(venv / (venv.max() * 0.25), 0, 1)
    duck = 1 - 0.5 * venv
    # music
    m, pulse, bells = music()
    music_gain = 0.085
    buf[0] += m * music_gain * duck
    buf[1] += m * music_gain * duck
    add(buf, pulse * 0.10, 0)
    add(buf, bells * 0.035, 0, pan=0.2)
    # ambiences
    add(buf, ambience(10.0, 'room'), -1.0, 0.05)
    add(buf, ambience(7.5, 'room'), 65.0, 0.05)
    add(buf, ambience(10.6, 'micro'), 27.1, 0.07)
    add(buf, ambience(4.0, 'micro'), 49.4, 0.05)
    add(buf, ambience(3.0, 'micro'), 61.1, 0.05)
    add(buf, ambience(15.0, 'calm'), 46.0, 0.04)
    add(buf, ambience(19.0, 'micro'), 8.3, 0.03)
    # accident
    add(buf, cloth(1.2), 0.0, 0.13, pan=-0.2)
    add(buf, wood_impact(), 1.32, 0.62)
    add(buf, ceramic_clink(), 1.36, 0.10, pan=0.4)
    add(buf, ceramic_clink(0.6), 1.50, 0.06, pan=0.4)
    add(buf, nerve_sting(0.8, 1700), 1.37, 0.16)
    add(buf, cloth(0.5), 1.42, 0.12, pan=-0.1)
    add(buf, cloth(0.6), 1.65, 0.09, pan=-0.4)
    add(buf, whoosh(1.0, 200, 2500), 2.45, 0.16)
    add(buf, nerve_sting(1.0, 1300), 3.3, 0.10)
    for i, te in enumerate([4.05, 4.4, 4.75, 5.1, 5.45]):
        add(buf, zip_blip(0.12, 600, 2200), te, 0.07, pan=0.3 * (-1) ** i)
    add(buf, whoosh(1.0, 2500, 300), 7.3, 0.08)
    # layered reveal
    add(buf, whoosh(0.8, 800, 4000), 10.0, 0.07)
    add(buf, whoosh(0.8, 600, 3000), 10.85, 0.06)
    add(buf, whoosh(0.8, 400, 1600), 11.7, 0.05)
    add(buf, zip_blip(0.3, 300, 900), 13.3, 0.06)
    for te in [14.1, 14.5, 15.0, 15.6, 16.2, 16.8]:
        add(buf, zip_blip(0.1, 700, 1800), te, 0.035)
    # compression
    add(buf, whoosh(1.2, 300, 1200), 17.6, 0.05)
    add(buf, whoosh(0.5, 200, 900), 23.8, 0.07)
    add(buf, soft_thud(), 24.3, 0.5)
    add(buf, nerve_sting(0.9, 1500), 24.32, 0.12)
    for te in [24.35, 24.6, 24.85, 25.15, 25.5, 25.9, 26.3]:
        add(buf, zip_blip(0.1, 500, 1600), te, 0.04)
    # transitions
    for (t0, t1, a, b) in TRANSITIONS:
        add(buf, whoosh(t1 - t0 + 0.6, 300, 3200), t0 - 0.2, 0.10)
    # neural activity in the fly-through
    rt = 27.6
    while rt < 37.4:
        dens = 9 + 10 * (33.6 < rt < 36.5)
        add(buf, tick(rng.uniform(1400, 3200)), rt, 0.035 * rng.uniform(0.5, 1), pan=rng.uniform(-0.7, 0.7))
        rt += rng.exponential(1 / dens)
    add(buf, nerve_sting(0.9, 1900), 33.6, 0.12)
    burn = bp(noise(int(1.5 * SR)), 1500, 6000) * (rng.uniform(0, 1, int(1.5 * SR)) > 0.985) * 2
    add(buf, burn * env(len(burn), 0.3, 0.6), 35.7, 0.05)
    # body: signals up to the brain, finger tingle
    for te in [37.9, 38.15, 38.4, 38.65, 43.3, 43.55, 43.8]:
        add(buf, zip_blip(0.16, 900, 300), te, 0.06)
    add(buf, nerve_sting(0.5, 1200), 43.25, 0.06)
    add(buf, sparkle(2.4), 40.1, 0.035, pan=0.3)
    add(buf, sparkle(1.6), 44.5, 0.05, pan=0.3)
    # fading
    for te in [46.25, 46.6, 47.0, 47.5, 48.1, 48.9]:
        add(buf, zip_blip(0.12, 600, 1200), te, 0.03 * (1 - (te - 46.2) / 3.5))
    add(buf, sparkle(2.0), 53.4, 0.02, pan=0.3)
    rt = 49.8
    while rt < 53.2:
        add(buf, tick(rng.uniform(900, 1600)), rt, 0.018, pan=rng.uniform(-0.5, 0.5))
        rt += rng.exponential(1 / 3.0)
    # hand / recovery
    add(buf, cloth(2.0), 57.0, 0.03)
    add(buf, cloth(2.0), 59.0, 0.025)
    # loop return
    add(buf, whoosh(2.6, 3000, 300, rev=False), 61.4, 0.06)
    add(buf, whoosh(2.8, 2000, 250), 64.0, 0.07)
    add(buf, whoosh(1.6, 1500, 200), 66.3, 0.05)
    add(buf, cloth(1.4), 69.6, 0.10, pan=-0.2)
    # narration on top (centre)
    buf[0] += narr * 0.9
    buf[1] += narr * 0.9
    return buf.astype(np.float32)

if __name__ == '__main__':
    out = os.path.join(PROJ, 'Sound_Effects')
    buf = build()
    raw = os.path.join(out, 'mix_raw.wav')
    import wave
    pk = np.abs(buf).max()
    b16 = (np.clip(buf / max(pk, 1.0) * 0.98, -1, 1) * 32767).astype('<i2').T.copy()
    with wave.open(raw, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b16.tobytes())
    # two-pass loudness normalisation to -14 LUFS / -1 dBTP
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', raw, '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json',
                        '-f', 'null', '-'], capture_output=True, text=True)
    import json, re
    js = json.loads(re.findall(r'\{[^{}]*\}', r.stderr, re.S)[-1])
    af = ('loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=%s:measured_TP=%s:measured_LRA=%s:measured_thresh=%s:offset=%s:linear=true'
          % (js['input_i'], js['input_tp'], js['input_lra'], js['input_thresh'], js['target_offset']))
    final = os.path.join(out, 'Pixel_EP04_mix.wav')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', raw, '-af', af + ',alimiter=limit=0.85:level=false', '-ar', '48000', final], check=True)
    print('measured', js['input_i'], js['input_tp'])
