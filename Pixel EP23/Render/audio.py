#!/usr/bin/env python3
"""EP23 original score + SFX synthesis and the ducked mix (all sounds generated here, no samples)."""
import os, sys, subprocess, math
import numpy as np
from scipy.signal import butter, lfilter, sosfilt
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from timeline import VIDEO_DURATION  # noqa

SR = 44100
N = int(VIDEO_DURATION * SR)
rng = np.random.default_rng(2323)


def T(sec):
    return int(sec * SR)


def tt(d):
    return np.arange(int(d * SR)) / SR


def env(n, a=0.005, d=0.1, s=0.6, r=0.05):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    na = min(na, n)
    e[:na] = np.linspace(0, 1, na)
    nd = min(nd, n - na)
    e[na:na + nd] = np.linspace(1, s, nd)
    if nr > 0 and n > nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def square(f, d, duty=0.5, vib=0.0, vibf=5.5):
    t = tt(d)
    fr = f * (1 + vib * np.sin(2 * np.pi * vibf * t)) if vib else f
    ph = np.cumsum(np.ones_like(t) * fr) / SR if vib else f * t
    return np.where((ph % 1.0) < duty, 1.0, -1.0)


def tri(f, d):
    t = tt(d)
    return 2 * np.abs(2 * ((f * t) % 1.0) - 1) - 1


def sine_sweep(f0, f1, d, curve=1.0):
    t = tt(d)
    k = (t / d) ** curve
    f = f0 + (f1 - f0) * k
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def noise(d):
    return rng.uniform(-1, 1, int(d * SR))


def lp(x, fc, order=2):
    sos = butter(order, min(fc, SR / 2 - 100) / (SR / 2), 'low', output='sos')
    return sosfilt(sos, x)


def hp(x, fc, order=2):
    sos = butter(order, fc / (SR / 2), 'high', output='sos')
    return sosfilt(sos, x)


def bp(x, f0, f1, order=2):
    sos = butter(order, [f0 / (SR / 2), min(f1, SR / 2 - 100) / (SR / 2)], 'band', output='sos')
    return sosfilt(sos, x)


def add(buf, x, t0, g=1.0):
    i = T(t0)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    buf[i:j] += x[:j - i] * g


def mtof(m):
    return 440 * 2 ** ((m - 69) / 12)


# ============================================================ drums
def kick(g=1.0):
    d = 0.22
    x = sine_sweep(150, 42, d, 0.4) * env(T(d), 0.001, 0.2, 0.0, 0.01)
    return x * g


def snare(g=1.0):
    d = 0.16
    x = bp(noise(d), 900, 6000) * env(T(d), 0.001, 0.14, 0.0, 0.01) + 0.3 * tri(190, d) * env(T(d), 0.001, 0.05, 0, 0.01)
    return x * g


def hat(g=1.0, d=0.04):
    return hp(noise(d), 7000) * env(T(d), 0.001, d, 0.0, 0.005) * g


def blip(f, d=0.07, duty=0.25):
    return square(f, d, duty) * env(T(d), 0.002, d, 0.0, 0.01)


# ============================================================ score
def music():
    m = np.zeros(N)
    bpm = 116
    beat = 60 / bpm
    step = beat / 4  # 16th
    # E phrygian-ish swamp (E F G A B C D) with chromatic slime
    root = 40  # E2
    bass_pat_A = [0, None, 0, None, 3, None, 1, None, 0, None, 7, None, 6, 5, 3, 1]
    bass_pat_B = [0, None, None, 0, None, None, 5, None, 3, None, None, 3, 1, None, 0, None]
    arp_pat = [12, 15, 19, 22, 19, 15, 13, 15, 12, 15, 19, 24, 22, 19, 15, 13]
    sneaky = [12, None, None, 13, None, None, 12, None, 10, None, None, None, 8, None, 7, None]

    def section(t0, t1):
        return int((t1 - t0) / step)

    # --- OPENING: awkward comedic shock (0 - 2.38): wobbly descending tones
    for i, (n, d) in enumerate([(76, 0.28), (75, 0.28), (74, 0.28), (73, 0.6)]):
        x = square(mtof(n), d, 0.25, vib=0.02, vibf=7) * env(T(d), 0.005, 0.1, 0.5, 0.05)
        add(m, lp(x, 3500), 0.05 + i * 0.3, 0.16)
    for i in range(4):
        add(m, hat(0.25), 0.05 + i * 0.3)
    add(m, sine_sweep(600, 120, 0.9, 1.5) * env(T(0.9), 0.01, 0.9, 0.0, 0.05), 1.45, 0.12)

    def groove(t0, t1, pat, lvl=1.0, drums='half', arp=False, lead=None, bassoct=0, bright=2200):
        n = section(t0, t1)
        for k in range(n):
            ts = t0 + k * step
            i = k % 16
            p = pat[i % len(pat)]
            if p is not None:
                d = step * 1.6
                f = mtof(root + p + bassoct)
                x = square(f, d, 0.5) * env(T(d), 0.003, 0.08, 0.5, 0.03)
                x = lp(x, 700 + 300 * math.sin(ts * 1.3))
                add(m, x, ts, 0.21 * lvl)
            if drums == 'half':
                if i in (0, 10):
                    add(m, kick(0.55 * lvl), ts)
                if i == 8:
                    add(m, snare(0.28 * lvl), ts)
                if i % 4 == 2:
                    add(m, hat(0.12 * lvl), ts)
            elif drums == 'bouncy':
                if i in (0, 6, 10):
                    add(m, kick(0.55 * lvl), ts)
                if i in (4, 12):
                    add(m, snare(0.3 * lvl), ts)
                if i % 2 == 0:
                    add(m, hat(0.1 * lvl), ts)
            elif drums == 'drive':
                if i % 4 == 0:
                    add(m, kick(0.6 * lvl), ts)
                if i in (4, 12):
                    add(m, snare(0.34 * lvl), ts)
                add(m, hat(0.09 * lvl, 0.03), ts)
            elif drums == 'tick':
                if i in (0, 8):
                    add(m, kick(0.4 * lvl), ts)
                if i % 4 == 3:
                    add(m, hat(0.12 * lvl, 0.02), ts)
            if arp:
                a = arp_pat[i]
                x = square(mtof(root + 24 + a), step * 0.9, 0.125) * env(T(step * 0.9), 0.002, 0.05, 0.3, 0.01)
                add(m, lp(x, bright), ts, 0.07 * lvl)
            if lead is not None:
                a = lead[i]
                if a is not None:
                    d = step * 2.2
                    x = tri(mtof(root + 24 + a), d) * env(T(d), 0.004, 0.12, 0.3, 0.04)
                    add(m, x, ts, 0.13 * lvl)

    # --- TOILET WORLD: weird exploratory groove (2.38 - 15.1)
    groove(2.38, 15.1, bass_pat_A, 1.0, 'half')
    # slimy synth slides (pitch-bending pulse) every 2 bars
    for ts in np.arange(3.0, 15.0, beat * 8):
        d = beat * 1.5
        x = square(1, d)  # placeholder replaced below
        f = np.linspace(mtof(64), mtof(58), T(d))
        ph = np.cumsum(f) / SR
        x = np.where((ph % 1) < 0.3, 1.0, -1.0) * env(T(d), 0.02, 0.3, 0.4, 0.1)
        add(m, lp(x, 1800), ts + beat * 2, 0.08)
    # comic punctuation on the reveal list
    for ts, n in ((8.05, 79), (8.85, 81), (9.7, 83), (10.6, 74)):
        add(m, blip(mtof(n), 0.09), ts, 0.12)
    # --- BACTERIA: sneaky curious rhythm (15.1 - 25.95)
    groove(15.1, 25.95, bass_pat_B, 0.95, 'tick', lead=sneaky)
    # --- SURVIVAL: faster arcade beat (25.95 - 30.34)
    groove(25.95, 30.34, bass_pat_A, 1.1, 'drive', arp=True)
    # --- SCIENCE swamp: light groove (30.34 - 39.4)
    groove(30.34, 39.4, bass_pat_B, 0.8, 'half', arp=False)
    for ts in np.arange(30.4, 39.2, beat * 2):
        x = tri(mtof(76 + (int(ts * 10) % 3) * 2), 0.12) * env(T(0.12), 0.003, 0.1, 0.0, 0.01)
        add(m, x, ts, 0.05)
    # --- FLUSH BUILD-UP: rising tension (39.4 - 43.16)
    n = int((43.16 - 39.4) / step)
    for k in range(n):
        ts = 39.4 + k * step
        prog = k / n
        add(m, square(mtof(root + int(prog * 12)), step, 0.5) * env(T(step), 0.002, 0.05, 0.4, 0.01) * 0.6,
            ts, 0.18)
        if k % max(1, int(4 - prog * 3)) == 0:
            add(m, snare(0.15 + 0.25 * prog), ts)
    d = 43.16 - 39.4
    riser = sine_sweep(200, 1400, d, 2.0) * np.linspace(0, 1, T(d)) ** 2
    add(m, riser, 39.4, 0.07)
    # --- VORTEX CLIMAX: high-energy disaster (43.16 - 54.4)
    crash = hp(noise(1.6), 3000) * env(T(1.6), 0.001, 1.6, 0.0, 0.05)
    add(m, crash, 43.16, 0.3)
    groove(43.16, 54.3, [0, 0, 12, 0, 0, 12, 1, 13, 0, 0, 12, 0, 3, 15, 1, 13], 1.15, 'drive', arp=True,
           bright=3200)
    # --- ENDING: short bitter-comedy sting (54.45 -)
    for i, (n_, d) in enumerate([(67, 0.22), (66, 0.22), (65, 0.22), (64, 0.75)]):
        x = square(mtof(n_), d, 0.5, vib=0.012 if i == 3 else 0.0, vibf=6) * env(T(d), 0.01, 0.1, 0.7, 0.08)
        add(m, lp(x, 1600), 54.45 + i * 0.22, 0.2)
        add(m, lp(square(mtof(n_ - 12), d, 0.5), 600) * env(T(d), 0.01, 0.1, 0.6, 0.08), 54.45 + i * 0.22, 0.12)
    add(m, kick(0.8), 55.11)
    return m


# ============================================================ SFX
def sfx():
    s = np.zeros(N)
    amb = np.zeros(N)
    # toilet-bowl room tone + water lapping (2.38 - 43)
    a0, a1 = 2.38, 43.2
    rt = lp(noise(a1 - a0), 300) * 0.5 + bp(noise(a1 - a0), 300, 1200) * 0.15 * (
        0.5 + 0.5 * np.sin(2 * np.pi * 0.4 * tt(a1 - a0)))
    fade = np.minimum(1, np.minimum(tt(a1 - a0) / 0.3, (a1 - a0 - tt(a1 - a0)) / 0.5))
    add(amb, rt * fade, a0, 0.22)
    # random bubble blips
    for i in range(70):
        ts = rng.uniform(2.6, 42.5)
        d = rng.uniform(0.04, 0.09)
        f0 = rng.uniform(350, 900)
        x = sine_sweep(f0, f0 * 2.2, d, 0.7) * env(T(d), 0.003, d, 0.0, 0.01)
        add(amb, x, ts, 0.06)
    # falling whoosh (0 - 2.38)
    d = 2.38
    x = noise(d)
    out = np.zeros_like(x)
    seg = T(0.1)
    for k in range(0, len(x), seg):
        f = 400 + 3000 * (k / len(x)) ** 2
        out[k:k + seg] = bp(x[k:k + seg + 2000], f * 0.7, f * 1.4)[:len(out[k:k + seg])]
    add(s, out * np.linspace(0.1, 1, len(out)) ** 1.5, 0, 0.35)

    def splash_s(t0, g=1.0, d=0.7):
        x = lp(noise(d), 2500) * env(T(d), 0.002, d * 0.8, 0.0, 0.05)
        x += 0.5 * bp(noise(d), 1500, 5000) * env(T(d), 0.001, d * 0.3, 0.0, 0.02)
        add(s, x, t0, 0.55 * g)
        for k in range(5):
            f0 = 400 + 400 * k
            bd = 0.06
            add(s, sine_sweep(f0, f0 * 2.5, bd) * env(T(bd), 0.002, bd, 0, 0.01), t0 + 0.08 + k * 0.05, 0.1 * g)

    splash_s(2.38, 1.3, 0.9)
    add(s, kick(1.0), 2.38, 0.6)
    # reveal pops (bouncy boings)
    for ts in (8.05, 8.85, 9.7, 10.6):
        d = 0.18
        add(s, sine_sweep(220, 520, d, 0.5) * env(T(d), 0.003, d, 0, 0.02) * (1 + 0.3 * np.sin(2 * np.pi * 30 * tt(d))),
            ts, 0.14)
    # bacterium pops up + squirm
    add(s, sine_sweep(160, 700, 0.25, 0.6) * env(T(0.25), 0.003, 0.25, 0, 0.02), 15.3, 0.3)
    splash_s(15.35, 0.6, 0.5)
    d = 1.4
    sq = np.sin(2 * np.pi * np.cumsum(500 + 180 * np.sin(2 * np.pi * 9 * tt(d))) / SR) * env(T(d), 0.05, d, 0.0, 0.1)
    add(s, lp(sq, 1500), 15.6, 0.07)
    add(s, blip(1200, 0.05) * 0.8, 16.3)  # rude "pfft"
    add(s, bp(noise(0.25), 200, 900) * env(T(0.25), 0.01, 0.2, 0, 0.03), 16.32, 0.25)
    # microbe swarm wriggle bed (17.3 - 22.6)
    d = 5.3
    w = bp(noise(d), 1800, 4000) * (0.5 + 0.5 * np.sin(2 * np.pi * 13 * tt(d))) * np.minimum(1, np.minimum(tt(d), d - tt(d)))
    add(amb, w, 17.3, 0.05)
    # E. coli label chime
    for k, n in enumerate((84, 88, 91)):
        add(s, blip(mtof(n), 0.08, 0.5), 20.05 + k * 0.06, 0.07)
    # review stars + sad one-star bonk
    for k in range(5):
        add(s, blip(mtof(84 + k), 0.05), 23.4 + 0.12 * k, 0.06)
    add(s, sine_sweep(300, 120, 0.35, 0.6) * env(T(0.35), 0.003, 0.3, 0, 0.03), 24.6, 0.22)
    # parkour
    for ts in (26.65, 28.38):
        d = 0.3
        add(s, bp(noise(d), 600, 3000) * np.sin(np.pi * tt(d) / d), ts, 0.25)
    splash_s(26.68, 0.5, 0.45)
    splash_s(27.15, 0.6, 0.5)
    d = 0.6
    wob = np.sin(2 * np.pi * np.cumsum(140 + 40 * np.sin(2 * np.pi * 9 * tt(d))) / SR) * env(T(d), 0.005, d, 0, 0.05)
    add(s, wob, 27.17, 0.25)  # leaf wobble
    d = 2.0
    roll = lp(noise(d), 160) * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 2.5 * tt(d))))
    add(s, roll * np.minimum(1, (d - tt(d)) / 0.3), 27.3, 0.6)
    for ts, g in ((27.85, 1.0), (29.25, 0.7)):
        add(s, sine_sweep(90, 38, 0.35, 0.5) * env(T(0.35), 0.001, 0.33, 0, 0.02), ts, 0.7 * g)
    splash_s(29.25, 0.8, 0.6)
    # science panel swishes and item "ding"s
    for ts in (30.34, 36.0):
        d = 0.3
        add(s, bp(noise(d), 1500, 6000) * np.sin(np.pi * tt(d) / d), ts, 0.12)
    for ts, n in ((31.29, 88), (32.39, 86), (33.95, 91), (35.0, 93)):
        add(s, blip(mtof(n), 0.1, 0.5), ts, 0.06)
    # sparkle chimes on the surviving vegetables
    for k in range(6):
        add(s, tri(mtof(96 + (k % 3) * 3), 0.12) * env(T(0.12), 0.002, 0.1, 0, 0.01), 36.45 + k * 0.17, 0.06)
    # swirl + suction build-up (39.5 - 42)
    d = 2.4
    x = noise(d)
    out = np.zeros_like(x)
    for k in range(0, len(x), seg):
        f = 250 + 900 * (k / len(x))
        out[k:k + seg] = bp(x[k:k + seg + 2000], f * 0.6, f * 1.6)[:len(out[k:k + seg])]
    add(s, out * (tt(d) / d) ** 1.2 * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * tt(d))), 39.5, 0.45)
    # THE FLUSH roar (41.7 - ~48) + gurgles
    d = 7.0
    roar = lp(noise(d), 900) * 0.9 + lp(noise(d), 180) * 1.2
    e = np.minimum(1, tt(d) / 0.35) * np.exp(-np.maximum(tt(d) - 1.2, 0) / 3.2)
    add(s, roar * e, 41.7, 0.55)
    add(s, sine_sweep(70, 40, 1.2, 0.5) * env(T(1.2), 0.01, 1.1, 0, 0.05), 41.95, 0.6)
    for i in range(26):
        ts = 42.2 + rng.uniform(0, 12)
        d = rng.uniform(0.06, 0.15)
        f0 = rng.uniform(120, 320)
        add(s, sine_sweep(f0, f0 * 0.5, d) * env(T(d), 0.003, d, 0, 0.01), ts, 0.13)
    # vortex pull whooshes
    for ts in np.arange(43.3, 54.3, 0.9):
        d = 0.7
        add(s, lp(bp(noise(d), 300, 1500), 2000) * np.sin(np.pi * tt(d) / d) ** 2, ts, 0.16)
    # flashback icon pops
    for ts in (48.3, 48.95, 49.55):
        add(s, blip(mtof(79), 0.06, 0.5), ts, 0.07)
        add(s, blip(mtof(86), 0.06, 0.5), ts + 0.05, 0.07)
    # punch-in hits on "Worst." "Adventure."
    for ts in (52.22, 52.85):
        add(s, kick(0.8), ts)
    # final gulp + bubble pop
    add(s, sine_sweep(260, 50, 0.45, 0.6) * env(T(0.45), 0.004, 0.42, 0, 0.03), 54.4, 0.6)
    add(s, sine_sweep(500, 1300, 0.07, 0.6) * env(T(0.07), 0.002, 0.07, 0, 0.01), 55.1, 0.2)
    return s, amb


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def load_narr():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(ROOT, 'Audio_Original', 'EP23_Narration.mp3'),
                          '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).astype(np.float64)
    out = np.zeros(N)
    out[:min(N, len(a))] = a[:N]
    return out


def duck_env(narr):
    hop = 441
    n = len(narr) // hop
    rms = np.sqrt(np.mean(narr[:n * hop].reshape(n, hop) ** 2, axis=1))
    act = (rms > 0.01).astype(float)
    # hold through short gaps, attack 30 ms / release 350 ms
    g = np.zeros(n)
    v = 0.0
    for i in range(n):
        tgt = act[max(0, i - 12):i + 4].max()
        k = 0.35 if tgt > v else 0.03
        v += (tgt - v) * k
        g[i] = v
    return np.repeat(g, hop)[:len(narr)].tolist() + [0.0] * (len(narr) - n * hop)


if __name__ == '__main__':
    mus = music()
    sx, amb = sfx()
    write_wav(os.path.join(ROOT, 'Music', 'EP23_Score_original.wav'), mus * 0.9)
    write_wav(os.path.join(ROOT, 'Sound_Effects', 'EP23_SFX_stem.wav'), sx * 0.9)
    write_wav(os.path.join(ROOT, 'Sound_Effects', 'EP23_Ambience_stem.wav'), amb * 0.9)
    narr = load_narr()
    de = np.array(duck_env(narr))
    pk = np.max(np.abs(narr)) + 1e-9
    narr_n = narr / pk * 0.8
    music_db_duck = 17.0  # music sits ~16 dB lower while the narrator speaks
    sfx_db_duck = 7.0
    gm = 10 ** (-music_db_duck * de / 20)
    gs = 10 ** (-sfx_db_duck * de / 20)
    mix = narr_n + mus * 0.55 * gm + (sx * 0.8 + amb * 0.8) * gs
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'EP23_premaster.wav'), mix / (np.max(np.abs(mix)) + 1e-9) * 0.9)
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'EP23_narration_stem.wav'), narr_n)
    print('ok')
