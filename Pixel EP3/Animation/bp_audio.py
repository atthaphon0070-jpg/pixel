"""Bio Pixel EP3 - synthesized soundscape + narration mix (numpy, 48 kHz stereo)."""
import os, subprocess
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from bp_main import V_STARTS, T_END, ROOT

SR = 48000
N = int(T_END * SR)
rng = np.random.RandomState(1)
SFX = os.path.join(ROOT, 'Sound_Effects')


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'low', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'high', fs=SR, output='sos'), x)


def env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-t / d)


def place(buf, x, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= len(buf):
        return
    x = x[: len(buf) - i]
    L = gain * np.sqrt(0.5 * (1 - pan)); R = gain * np.sqrt(0.5 * (1 + pan))
    if x.ndim == 1:
        buf[i:i + len(x), 0] += x * L; buf[i:i + len(x), 1] += x * R
    else:
        buf[i:i + len(x)] += x * gain


def noise(sec):
    return rng.randn(int(sec * SR))


def tt(sec):
    return np.arange(int(sec * SR)) / SR


# ------------------------------------------------------------------ elements
def impact():
    t = tt(1.6)
    f = 46 + 90 * np.exp(-t * 28)
    thump = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(len(t), 0.002, 0.22)
    knock = sum(np.sin(2 * np.pi * fr * t) * np.exp(-t * dc) * a for fr, dc, a in
                [(190, 16, 0.7), (410, 22, 0.5), (870, 30, 0.35), (1530, 45, 0.2)])
    click = hp(noise(1.6), 2500) * env(len(t), 0.0005, 0.012)
    body = lp(noise(1.6), 900) * env(len(t), 0.001, 0.05)
    x = thump * 1.0 + knock * 0.55 + click * 0.6 + body * 0.5
    ir = rng.randn(int(0.5 * SR)) * np.exp(-np.arange(int(0.5 * SR)) / SR / 0.12)
    rev = fftconvolve(x, lp(ir, 3000))[: len(x)] * 0.015
    return x + rev


def sting(sec=3.2):
    t = tt(sec)
    x = np.sin(2 * np.pi * (2900 + 25 * np.sin(2 * np.pi * 5 * t)) * t) * 0.5 + np.sin(2 * np.pi * 4350 * t) * 0.15
    trem = 0.75 + 0.25 * np.sin(2 * np.pi * 9 * t)
    return x * trem * np.minimum(t / 0.05, 1) * np.exp(-t / 1.1)


def whoosh(sec, up=True, lo=200, hi=4000):
    n = int(sec * SR)
    x = noise(sec)
    out = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        k = i / n
        k = k if up else 1 - k
        fc = lo * (hi / lo) ** k
        seg = bp(x[max(0, i - 2048):i + blk], fc * 0.7, min(fc * 1.4, 20000))
        out[i:i + blk] = seg[-len(out[i:i + blk]):]
    shape = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5
    return out * shape


def footstep_swish(sec=1.5):
    x = bp(noise(sec), 300, 1800)
    t = tt(sec)
    return x * np.sin(np.pi * t / sec) ** 2 * 0.5


def drone(sec, base=55.0):
    t = tt(sec)
    x = sum(np.sin(2 * np.pi * base * m * t + np.sin(2 * np.pi * 0.07 * m * t) * 2) / m for m in (1, 2, 3, 4.01))
    x += lp(noise(sec), 300) * 3
    return x


def bubbles(sec, rate=6):
    out = np.zeros(int(sec * SR))
    for _ in range(int(sec * rate)):
        i = rng.randint(0, len(out) - SR // 4)
        f0 = rng.uniform(300, 900)
        t = tt(0.08)
        b = np.sin(2 * np.pi * (f0 + 2000 * t) * t) * np.exp(-t * 60)
        out[i:i + len(b)] += b * rng.uniform(0.2, 0.6)
    return out


def blip(f=1200, d=0.09):
    t = tt(d)
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 40) + 0.3 * np.sin(2 * np.pi * f * 2 * t) * np.exp(-t * 60)


def chime(f, d=2.0):
    t = tt(d)
    return sum(np.sin(2 * np.pi * f * m * t) * np.exp(-t * (1.2 + m)) / m for m in (1, 2.01, 3.02)) * np.minimum(t / 0.005, 1)


def pad_chord(freqs, sec, bright=1200):
    t = tt(sec)
    x = np.zeros(len(t))
    for f in freqs:
        for det in (-0.12, 0.0, 0.12):
            ph = rng.uniform(0, 6.28)
            x += np.sin(2 * np.pi * f * (1 + det / 100) * t + ph) + 0.25 * np.sin(2 * np.pi * 2 * f * (1 + det / 100) * t + ph)
    x = lp(x, bright)
    a = np.minimum(t / 1.2, 1) * np.minimum((sec - t) / 1.2, 1)
    return x * np.clip(a, 0, 1) / len(freqs)


def music():
    out = np.zeros((N, 2))
    nt = lambda m: 440 * 2 ** ((m - 69) / 12)
    tense = [[50, 57, 62, 65], [46, 53, 58, 62], [48, 55, 60, 63], [45, 52, 57, 60]]   # Dm Bb Cm Am-ish
    heal = [[53, 60, 64, 69], [48, 55, 60, 64], [50, 57, 62, 65], [46, 53, 58, 65]]     # F C Dm Bb(add)
    t0 = 7.0
    i = 0
    while t0 < 46.5:
        ch = tense[i % 4]
        x = pad_chord([nt(m) for m in ch], 5.4, 900)
        place(out, x, t0, 0.22, pan=0.2 * (-1) ** i)
        t0 += 4.8; i += 1
    t0 = 46.4; i = 0
    while t0 < 66.5:
        x = pad_chord([nt(m) for m in heal[i % 4]], 5.4, 1500)
        place(out, x, t0, 0.24, pan=0.2 * (-1) ** i)
        t0 += 4.8; i += 1
    # soft pulse (low heartbeat-like) under the injury sections
    for tb in np.arange(9.0, 46.0, 0.86):
        t = tt(0.3)
        k = np.sin(2 * np.pi * 52 * t) * np.exp(-t * 18)
        place(out, k, tb, 0.35); place(out, k * 0.6, tb + 0.2, 0.35)
    return out


def load_voice(i):
    p = os.path.join(ROOT, 'Assets', 'Narration', f'VOICE 0{i}.mp3')
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)


def build():
    fx = np.zeros((N, 2))
    # room ambience on external sections (loopable: same noise at start and end)
    amb = lp(noise(T_END), 500) * 0.06 + hp(lp(noise(T_END), 3000), 800) * 0.01
    rm = np.zeros(N)
    tl = np.arange(N) / SR
    rm = (1 - np.clip((tl - 7.0) / 0.8, 0, 1)) + np.clip((tl - 64.6) / 0.8, 0, 1)
    fx[:, 0] += amb * rm; fx[:, 1] += np.roll(amb, 3000) * rm
    # foot swish -> impact -> sting
    place(fx, footstep_swish(1.45), 0.05, 0.25, -0.3)
    place(fx, footstep_swish(1.5), T_END - 0.75 - 0.0, 0.22, -0.3)
    place(fx, impact(), 1.5, 1.0, 0.15)
    place(fx, lp(noise(0.4), 200) * env(int(0.4 * SR), 0.002, 0.1), 1.5, 0.8)
    place(fx, sting(3.2), 1.56, 0.06)
    # whooshes
    place(fx, whoosh(2.6, True, 150, 5000), 4.9, 0.30)
    place(fx, whoosh(0.9, True, 400, 8000), 6.9, 0.25)
    for tw in (10.9, 12.5, 14.3, 17.3, 19.9, 37.0, 44.0, 46.5, 53.6, 60.0):
        place(fx, whoosh(0.9, True, 200, 2500), tw - 0.2, 0.10, rng.uniform(-0.5, 0.5))
    place(fx, whoosh(0.7, True, 300, 7000), 23.3, 0.25)
    place(fx, whoosh(0.7, True, 300, 7000), 26.0, 0.25)
    place(fx, whoosh(1.8, False, 150, 6000), 64.3, 0.28)
    place(fx, whoosh(1.6, False, 150, 3000), 65.4, 0.16)
    # biological ambience
    d = drone(57.0) * 0.035
    fade = np.minimum(np.minimum(tt(57.0) / 1.0, 1), np.minimum((57.0 - tt(57.0)) / 1.0, 1))
    place(fx, lp(d, 600) * fade, 7.4, 1.0)
    place(fx, bubbles(57.0, 5) * fade * 0.05, 7.4, 1.0, 0.3)
    # internal replay hit + bone push
    place(fx, lp(impact(), 700), 9.5, 0.75)
    place(fx, lp(impact(), 500), 12.6, 0.4)
    # nerve: receptor sparks + travelling signal
    for k, tb in enumerate(np.arange(21.0, 22.6, 0.11)):
        place(fx, blip(1400 + 80 * (k % 5)), tb, 0.10, rng.uniform(-0.6, 0.6))
    for k, tb in enumerate(np.arange(22.4, 25.3, 0.12)):
        place(fx, blip(700 + k * 45, 0.07), tb, 0.11, -0.3 + k * 0.025)
    place(fx, chime(587, 2.5), 25.35, 0.14)
    place(fx, chime(880, 2.0), 25.38, 0.07)
    place(fx, lp(impact(), 350), 25.33, 0.3)
    # rupture pop + leak bubbling
    t = tt(0.25)
    pop = np.sin(2 * np.pi * (180 + 400 * np.exp(-t * 30)) * t) * np.exp(-t * 20)
    place(fx, pop, 28.38, 0.45)
    place(fx, bubbles(3.2, 18) * 0.12, 28.6, 1.0)
    # inflammation swell + sensitivity throbs
    place(fx, lp(whoosh(4.5, True, 60, 400), 500), 39.4, 0.6)
    for tb in np.arange(43.0, 46.0, 0.6):
        place(fx, blip(980, 0.12) * 0.6, tb, 0.08, 0.3)
    # healing: sparkles + time-lapse rush
    place(fx, whoosh(1.2, True, 300, 9000), 50.8, 0.22)
    for k in range(18):
        place(fx, chime(rng.choice([1318, 1568, 1760, 2093]), 1.0), 51.3 + k * 0.28, 0.025, rng.uniform(-0.7, 0.7))
    # fracture warning
    place(fx, lp(impact(), 900), 61.5, 0.35)
    t = tt(1.2)
    warn = (np.sin(2 * np.pi * 110 * t) + np.sin(2 * np.pi * 116.5 * t)) * np.exp(-t * 2.5)
    place(fx, warn, 61.5, 0.12)
    crack = hp(noise(0.15), 2000) * env(int(0.15 * SR), 0.001, 0.02)
    for k in range(4):
        place(fx, crack, 61.45 + k * 0.07, 0.25)

    mus = music()
    voice = np.zeros((N, 2))
    for i, t0 in enumerate(V_STARTS, 1):
        v = load_voice(i)
        place(voice, v, t0, 1.0)
    # sidechain ducking from the narration envelope
    venv = np.abs(voice).max(1)
    k = int(0.25 * SR)
    cs = np.concatenate([[0], np.cumsum(venv)])
    idx = np.arange(N)
    venv = (cs[np.minimum(idx + k // 2, N)] - cs[np.maximum(idx - k // 2, 0)]) / k
    duck = 1 - 0.55 * np.clip(venv / 0.05, 0, 1)
    bed = (mus * 0.9 + fx * 1.0)
    bed[:, 0] *= duck; bed[:, 1] *= duck
    # keep the impact punchy (no duck in first 3 s)
    bed[: 3 * SR] = (mus[: 3 * SR] * 0.9 + fx[: 3 * SR])
    os.makedirs(SFX, exist_ok=True)
    write_wav(os.path.join(SFX, 'sfx_music_bed.wav'), bed)
    mix = voice * 1.0 + bed * 0.55
    mix = mix / max(1e-6, np.abs(mix).max()) * 0.89
    write_wav(os.path.join(ROOT, 'Render', 'mix_raw.wav'), mix)


def write_wav(path, x):
    import wave
    y = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes())


if __name__ == '__main__':
    build()
    print('audio ok')
