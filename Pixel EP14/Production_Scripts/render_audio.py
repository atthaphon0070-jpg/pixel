"""BioPixel EP14 - original 8-bit chiptune score, synthesized SFX and final mix.

usage: python3 render_audio.py <ep14_root_dir>
writes Music/EP14_Score.wav, Sound_Effects/EP14_SFX.wav, Audio_Mix/EP14_Mix.wav
(the narration file is only read, never modified)
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ep14_common import END, T

SR = 44100
N = int(END * SR) + SR // 2
rng = np.random.default_rng(14)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def env_adsr(n, a=0.005, d=0.05, s=0.6, r=0.04):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    na = min(na, n); e[:na] = np.linspace(0, 1, na, endpoint=False) if na else e[:na]
    nd = min(nd, n - na)
    if nd > 0:
        e[na:na + nd] = np.linspace(1, s, nd)
    nr = min(nr, n)
    if nr > 0:
        e[n - nr:] *= np.linspace(1, 0, nr)
    return e


def osc(kind, f, n, duty=0.25, vib=0.0, slide=0.0):
    t = np.arange(n) / SR
    fr = f * (1 + vib * np.sin(2 * np.pi * 5.5 * t)) * (2 ** (slide * t))
    ph = np.cumsum(fr) / SR
    ph -= np.floor(ph)
    if kind == 'pulse':
        return np.where(ph < duty, 1.0, -1.0)
    if kind == 'tri':
        return 4 * np.abs(ph - 0.5) - 1
    if kind == 'saw':
        return 2 * ph - 1
    return np.sin(2 * np.pi * ph)


def noise(n, period=1):
    x = rng.uniform(-1, 1, n // period + 1)
    return np.repeat(x, period)[:n]


def add(buf, t0, sig, gain=1.0):
    i = int(t0 * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    if i < 0:
        sig = sig[-i:]; i = 0
    j = min(len(buf), i + len(sig))
    buf[i:j] += sig[:j - i] * gain


def lowpass(x, cutoff):
    a = math.exp(-2 * math.pi * cutoff / SR)
    y = np.empty_like(x); acc = 0.0
    # vectorised-ish one-pole via lfilter equivalent
    try:
        from scipy.signal import lfilter
        return lfilter([1 - a], [1, -a], x)
    except Exception:
        for k in range(len(x)):
            acc = (1 - a) * x[k] + a * acc
            y[k] = acc
        return y


# ------------------------------------------------------------------ drums
def kick(dur=0.18):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 150 * np.exp(-t * 22) + 45
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14)


def snare(dur=0.16):
    n = int(dur * SR)
    t = np.arange(n) / SR
    return (noise(n, 2) * 0.8 + osc('tri', 190, n) * 0.4) * np.exp(-t * 20)


def hat(dur=0.05):
    n = int(dur * SR)
    t = np.arange(n) / SR
    return noise(n, 1) * np.exp(-t * 70)


# ------------------------------------------------------------------ score
def note(buf, t0, dur, m, kind='pulse', vol=0.2, duty=0.25, vib=0.0, slide=0.0, a=0.004, d=0.05, s=0.6, r=0.03):
    n = int(dur * SR)
    if n <= 0:
        return
    add(buf, t0, osc(kind, mtof(m), n, duty, vib, slide) * env_adsr(n, a, d, s, r), vol)


SECTIONS = [
    # (start, end, bpm, root, scale, style)
    (0.00, 7.60, 124, 60, 'maj', 'quirky'),
    (7.60, 12.20, 100, 57, 'weird', 'weird'),
    (12.20, 17.10, 100, 52, 'min', 'suspense'),
    (17.10, 23.90, 156, 52, 'min', 'action'),
    (23.90, 27.25, 84, 60, 'maj', 'calm'),
    (27.25, 36.40, 120, 55, 'maj', 'science'),
    (36.40, 41.20, 96, 60, 'maj', 'relaxed'),
    (41.20, 45.40, 120, 50, 'min', 'suspense2'),
    (45.40, 46.50, 120, 50, 'min', 'stab'),
    (46.50, END, 172, 50, 'min', 'chaos'),
]
SC = {'maj': [0, 2, 4, 5, 7, 9, 11], 'min': [0, 2, 3, 5, 7, 8, 10], 'weird': [0, 1, 4, 5, 6, 8, 10]}
PROG = {'maj': [0, 5, 3, 4], 'min': [0, 5, 2, 6], 'weird': [0, 1, 0, 6]}


def deg(root, scale, d):
    sc = SC[scale]
    return root + sc[d % 7] + 12 * (d // 7)


def score():
    lead = np.zeros(N); bass = np.zeros(N); drum = np.zeros(N); pad = np.zeros(N)
    r = np.random.default_rng(3)
    for (t0, t1, bpm, root, scale, style) in SECTIONS:
        st = 60.0 / bpm / 4          # 16th note
        nsteps = int((t1 - t0) / st)
        for k in range(nsteps):
            t = t0 + k * st
            bar = k // 16
            ch = PROG[scale][bar % 4]
            beat = k % 16
            tri = [deg(root, scale, ch + i) for i in (0, 2, 4)]
            if style == 'quirky':
                if beat in (0, 6, 8, 14):
                    note(bass, t, st * 1.6, tri[0] - 12, 'tri', 0.34)
                if beat in (0, 3, 6, 8, 10, 11, 14):
                    m = tri[(beat // 3) % 3] + 12 + (2 if beat == 11 else 0)
                    note(lead, t, st * 0.8, m, 'pulse', 0.10, 0.25, s=0.4)
                if beat % 4 == 2:
                    add(drum, t, hat(), 0.10)
                if beat in (0, 8):
                    add(drum, t, kick(), 0.5)
                if beat in (4, 12):
                    add(drum, t, snare(), 0.18)
            elif style == 'weird':
                if beat in (0, 8):
                    note(bass, t, st * 6, tri[0] - 12, 'tri', 0.30, s=0.8)
                if beat % 3 == 0:
                    m = deg(root, scale, ch + r.integers(0, 7)) + 12
                    note(lead, t, st * 2.4, m, 'pulse', 0.08, 0.125, vib=0.02, slide=-0.3, s=0.5)
                if beat in (4, 12):
                    add(drum, t, hat(0.03), 0.10)
            elif style == 'suspense':
                if beat in (0, 4, 8, 12):
                    note(bass, t, st * 3.5, root - 12, 'tri', 0.36, s=0.5)
                if beat in (0, 3):
                    add(drum, t, kick(0.22), 0.45)           # heartbeat
                prog = (t - t0) / (t1 - t0)
                if beat % 2 == 0:
                    note(lead, t, st * 0.9, root + 12 + int(prog * 8) + (1 if beat % 4 == 2 else 0), 'pulse', 0.05 + prog * 0.06, 0.5, s=0.5)
            elif style in ('action', 'chaos'):
                if beat % 2 == 0:
                    note(bass, t, st * 0.9, tri[0] - 12 + (12 if beat % 4 == 2 else 0), 'tri', 0.34)
                arp = [tri[0], tri[1], tri[2], tri[1] + 12 if style == 'chaos' else tri[1]]
                note(lead, t, st * 0.9, arp[beat % 4] + 12, 'pulse', 0.085, 0.25 if beat % 8 < 4 else 0.125, s=0.5)
                if beat in (0, 6, 8, 11) or (style == 'chaos' and beat % 4 == 0):
                    add(drum, t, kick(), 0.55)
                if beat in (4, 12):
                    add(drum, t, snare(), 0.26)
                add(drum, t, hat(0.03), 0.07)
                if beat == 0 and bar % 2 == 1:
                    note(pad, t, st * 8, tri[2] + 24, 'pulse', 0.04, 0.5, vib=0.01)
            elif style == 'calm':
                if beat % 4 == 0:
                    note(lead, t, st * 3, tri[(beat // 4) % 3] + 12, 'tri', 0.16, s=0.5, r=0.1)
                if beat == 0:
                    note(bass, t, st * 14, tri[0] - 12, 'tri', 0.22, s=0.7, r=0.3)
            elif style == 'science':
                if beat in (0, 8):
                    note(bass, t, st * 3, tri[0] - 12, 'tri', 0.28)
                if beat in (4, 12):
                    note(bass, t, st * 2, tri[2] - 12, 'tri', 0.22)
                if beat % 2 == 0:
                    m = [tri[0], tri[1], tri[2], tri[1]][(beat // 2) % 4] + 12
                    note(lead, t, st * 0.7, m, 'pulse', 0.07, 0.125, s=0.4)
                if beat % 4 == 2:
                    add(drum, t, hat(), 0.08)
                if beat in (0,):
                    add(drum, t, kick(), 0.35)
            elif style == 'relaxed':
                if beat in (0, 10):
                    note(bass, t, st * 4, tri[0] - 12, 'tri', 0.28, s=0.7)
                if beat in (0, 3, 8, 11):
                    note(lead, t, st * 2.5, tri[(beat // 3) % 3] + 12, 'pulse', 0.07, 0.5, vib=0.01, s=0.6, r=0.06)
                if beat in (6, 14):
                    add(drum, t, hat(0.04), 0.08)
            elif style == 'suspense2':
                prog = (t - t0) / (t1 - t0)
                if beat % 2 == 0:
                    note(bass, t, st * 1.8, root - 12 + int(prog * 6), 'tri', 0.3)
                note(lead, t, st * 0.9, root + 12 + int(prog * 12) + (beat % 2) * 12, 'pulse', 0.05 + prog * 0.05, 0.5, s=0.5)
                if beat % 4 == 0:
                    add(drum, t, kick(0.2), 0.3 + prog * 0.3)
                if prog > 0.6 and beat % 2 == 1:
                    add(drum, t, snare(0.08), 0.12)
    # stabs: toothpick reveal, "Oh, COME ON!", final hit
    for (tt, root) in ((T['massive'], 52), (T['oh'], 50), (END - 0.45, 50)):
        for m in (root, root + 3, root + 7, root + 12):
            note(lead, tt, 0.45, m + 12, 'pulse', 0.06, 0.5, s=0.7, r=0.2)
        note(bass, tt, 0.5, root - 12, 'tri', 0.4, s=0.8, r=0.2)
        add(drum, tt, kick(0.3), 0.6); add(drum, tt, snare(0.3), 0.3)
    return lead + bass + drum * 0.9 + pad


# ------------------------------------------------------------------ SFX
def whoosh(dur, f0, f1, vol=1.0):
    n = int(dur * SR)
    x = noise(n, 1)
    t = np.linspace(0, 1, n)
    out = np.zeros(n)
    # sweep a simple resonant band by chunks
    chunk = 512
    for i in range(0, n, chunk):
        fc = f0 + (f1 - f0) * t[i]
        seg_ = x[i:i + chunk]
        out[i:i + chunk] = lowpass(seg_, fc) - lowpass(seg_, fc * 0.4)
    return out / (np.abs(out).max() + 1e-9) * np.sin(np.pi * t) * vol


def thud(vol=1.0):
    n = int(0.35 * SR); t = np.arange(n) / SR
    f = 90 * np.exp(-t * 10) + 35
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    crack = noise(n, 3) * np.exp(-t * 45)
    return (body * 0.9 + crack * 0.6) * vol


def splash(vol=1.0):
    n = int(0.3 * SR); t = np.arange(n) / SR
    x = noise(n, 1)
    x = x - lowpass(x, 1800)
    drops = np.zeros(n)
    for k in range(5):
        i = int(rng.uniform(0.02, 0.2) * SR); m = int(0.04 * SR)
        drops[i:i + m] += np.sin(2 * np.pi * np.cumsum(np.linspace(1800, 3200, m)) / SR) * np.exp(-np.arange(m) / SR * 60) * 0.4
    return (x * np.exp(-t * 14) * 0.5 + drops) * vol


def blip(f0, f1, dur=0.08, vol=0.3, kind='pulse'):
    n = int(dur * SR); t = np.arange(n) / SR
    fr = np.linspace(f0, f1, n)
    ph = np.cumsum(fr) / SR
    s = np.where((ph % 1) < 0.5, 1.0, -1.0) if kind == 'pulse' else np.sin(2 * np.pi * ph)
    return s * np.exp(-t * 18) * vol


def sfx(narr_env):
    b = np.zeros(N)
    gap_scene = lambda t: not (T['sci'] <= t < T['back'])
    # wet ambience bed (gap scenes only)
    amb = lowpass(noise(N, 1), 300) * 3.0
    bubble = np.zeros(N)
    for k in range(70):
        tt = rng.uniform(0, END)
        if gap_scene(tt):
            add(bubble, tt, blip(600 + rng.uniform(0, 600), 1400 + rng.uniform(0, 800), 0.04, 0.05, 'sine'))
    tt = np.arange(N) / SR
    mask = np.where((tt < T['sci']) | (tt >= T['back']), 1.0, 0.0)
    mask = lowpass(mask, 3)
    b += (amb * 0.10 + bubble) * mask
    # bacteria squeaks
    for tt_ in np.linspace(T['hiding'], 11.9, 9):
        add(b, tt_ + rng.uniform(-0.1, 0.1), blip(1200, 1900 + rng.uniform(0, 600), 0.06, 0.09))
    # shadow rumble
    add(b, T['suddenly'], lowpass(noise(int(4.8 * SR), 4), 120) * np.linspace(0, 3.5, int(4.8 * SR)), 0.5)
    # "wait" stinger
    add(b, T['wait'], blip(1500, 700, 0.25, 0.12))
    # toothpick
    strikes = [T['gap'] - 0.03, 20.45, 21.30, 22.05, 22.85]
    add(b, T['crashing'] - 0.1, whoosh(0.9, 300, 2500, 0.45))
    for i, s_ in enumerate(strikes):
        if i > 0:
            add(b, s_ - 0.28, whoosh(0.3, 600, 3000, 0.3))
        add(b, s_, thud(0.9 if i < 4 else 0.7))
        add(b, s_ + 0.02, splash(0.5))
        # falling crumbs
        for k in range(5):
            add(b, s_ + 0.08 + k * 0.05, blip(900 + k * 120, 500, 0.03, 0.05))
    # dodge hops (tiny jump blips)
    for tt_ in (19.15, 20.08, 20.95, 21.72):
        add(b, tt_, blip(400, 900, 0.12, 0.08))
    # toothpick pulls away: wet squelch
    add(b, T['pulls'], whoosh(0.6, 1500, 300, 0.35))
    add(b, T['pulls'] + 0.05, splash(0.3))
    # science transitions + UI blips
    add(b, T['sci'], whoosh(0.35, 400, 4000, 0.25))
    add(b, T['back'], whoosh(0.35, 4000, 400, 0.25))
    for tt_ in (T['plaque'] - 0.1, T['cavities'] - 0.05, T['gum'], T['clean'] + 0.2):
        add(b, tt_, blip(880, 880, 0.06, 0.12)); add(b, tt_ + 0.07, blip(1320, 1320, 0.08, 0.12))
    for k, m in enumerate((72, 76, 79, 84)):
        add(b, T['important'] - 0.2 + k * 0.07, blip(mtof(m), mtof(m), 0.1, 0.1))
    add(b, T['clean'] + 0.1, whoosh(1.4, 2000, 6000, 0.12))  # floss demo shimmer
    # sunglasses "ting"
    add(b, T['smiles'] + 0.35, blip(2600, 2600, 0.35, 0.08, 'sine'))
    # floss arrival / slide
    add(b, T['then'], lowpass(noise(int(2.0 * SR), 4), 140) * np.linspace(0, 3, int(2.0 * SR)), 0.4)
    add(b, T['giant'], whoosh(1.4, 3000, 900, 0.25))
    add(b, T['floss'], whoosh(1.3, 2500, 600, 0.35))
    # "Oh, COME ON" comedic accent: falling chiptune wah
    add(b, T['comeon'] + 0.35, blip(700, 180, 0.45, 0.10))
    # floss impact + scraping + sawing
    add(b, 46.55, thud(0.9)); add(b, 46.57, splash(0.5))
    n = int((50.0 - 46.6) * SR)
    t_ = np.arange(n) / SR + 46.6
    scr = noise(n, 1); scr = scr - lowpass(scr, 900)
    saw_env = np.where(t_ < 48.0, 0.8, np.abs(np.cos((t_ - 48.0) * 9)) * 0.9 + 0.1)
    add(b, 46.6, scr * saw_env * np.minimum(1, (t_ - 46.6) * 4), 0.20)
    add(b, 50.0, whoosh(1.6, 300, 5000, 0.55))
    add(b, 50.05, splash(0.6))
    for k in range(8):
        add(b, 50.1 + k * 0.17, blip(1500 - k * 90, 600, 0.05, 0.06))
    return b


def read_wav(path):
    w = wave.open(path, 'rb')
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    if w.getnchannels() == 2:
        x = x.reshape(-1, 2).mean(1)
    return x


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    w = wave.open(path, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close()


def main():
    root = sys.argv[1]
    narr_src = os.path.join(root, 'Audio_Original', 'EP14_Narration.mp3')
    tmp = os.path.join(root, 'Audio_Mix', '_narration_decoded.wav')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', narr_src, '-ac', '1', '-ar', str(SR), tmp], check=True)
    narr = read_wav(tmp)
    os.remove(tmp)
    narr = np.pad(narr, (0, max(0, N - len(narr))))[:N]
    # narration envelope for ducking
    env = lowpass(np.abs(narr), 8)
    env = env / (env.max() + 1e-9)
    duck = 1.0 - 0.55 * np.clip(env * 4, 0, 1)
    duck = lowpass(duck, 4)
    mus = score()
    mus = mus / (np.abs(mus).max() + 1e-9) * 0.9
    fx = sfx(env)
    fx = fx / (np.abs(fx).max() + 1e-9) * 0.9
    # fade the tail so the last sample is not a click
    tail = np.ones(N); nf = int(0.08 * SR)
    end_i = int(END * SR)
    tail[end_i - nf:end_i] = np.linspace(1, 0, nf); tail[end_i:] = 0
    write_wav(os.path.join(root, 'Music', 'EP14_Score.wav'), mus * tail * 0.8)
    write_wav(os.path.join(root, 'Sound_Effects', 'EP14_SFX.wav'), fx * tail * 0.8)
    mix = narr * 1.0 + mus * duck * 0.30 + fx * 0.30
    mix = mix * tail
    mix = mix / (np.abs(mix).max() + 1e-9) * 0.95
    write_wav(os.path.join(root, 'Audio_Mix', 'EP14_Mix_premaster.wav'), mix[:end_i])
    print('ok', len(mix) / SR)


if __name__ == '__main__':
    main()
