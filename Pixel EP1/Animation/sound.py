#!/usr/bin/env python3
"""Pixel EP1 sound design + mix (all sounds synthesised here — original, royalty-free).

Everything is generated on a circular timeline (length = film length) and
reverb/delay tails are wrapped around, so the soundtrack loops seamlessly
together with the picture. Narration files are used untouched (only placed,
level-matched and peak-limited as a whole mix).
"""
import os
import subprocess
import sys
import numpy as np
import pyloudnorm as pyln
from scipy import signal
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from biopixel import timeline as TL   # noqa: E402

SR = 48000
T = TL.T_TOTAL
N = int(round(T * SR))
PAD = 6 * SR                      # extra render length, wrapped back to the start
NN = N + PAD
rng = np.random.default_rng(2024)
tt = np.arange(NN) / SR


def sec(t):
    return int(round(t * SR))


def db(x):
    return 10 ** (x / 20)


def env_adsr(n, a, r, curve=3.0):
    e = np.ones(n)
    na, nr = max(1, int(a * SR)), max(1, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    if nr < n:
        e[-nr:] *= np.linspace(1, 0, nr) ** curve
    return e


def lp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'low')
    return signal.lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'high')
    return signal.lfilter(b, a, x)


def bp(x, f1, f2, order=2):
    b, a = signal.butter(order, [f1 / (SR / 2), f2 / (SR / 2)], 'band')
    return signal.lfilter(b, a, x)


def circ_noise(n, color='pink'):
    """FFT-synthesised noise: exactly periodic over n samples (perfect loop)."""
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = rng.normal(size=f.size) + 1j * rng.normal(size=f.size)
    f[0] = f[1]
    if color == 'pink':
        spec /= np.sqrt(f)
    elif color == 'brown':
        spec /= f
    x = np.fft.irfft(spec, n)
    return x / np.abs(x).max()


def add(buf, start, x, gain=1.0, pan=0.0):
    s = sec(start)
    if s < 0:
        x = x[-s:]
        s = 0
    e = min(NN, s + len(x))
    if e <= s:
        return
    l = np.cos((pan + 1) * np.pi / 4)
    r = np.sin((pan + 1) * np.pi / 4)
    buf[s:e, 0] += x[:e - s] * gain * l * 1.414
    buf[s:e, 1] += x[:e - s] * gain * r * 1.414


def reverb(x, mix=0.3, decay=0.82):
    """Small Schroeder reverb (stereo decorrelated)."""
    out = np.zeros_like(x)
    for ch in range(2):
        y = np.zeros(len(x))
        for d in ([1557, 1617, 1491, 1422], [1277, 1356, 1188, 1116])[ch]:
            D = int(d * SR / 44100 * 1.6)
            a = np.zeros(D + 1)
            a[0], a[D] = 1, -decay
            y += signal.lfilter([1], a, x[:, ch])
        y /= 4
        for d in (225, 556):
            D = int(d * SR / 44100)
            g = 0.5
            b = np.zeros(D + 1)
            b[0], b[D] = -g, 1
            a = np.zeros(D + 1)
            a[0], a[D] = 1, -g
            y = signal.lfilter(b, a, y)
        out[:, ch] = y
    return x * (1 - mix) + lp(out, 6000) * mix * 1.0


def seg_env(starts_ends, fade=1.0):
    e = np.zeros(NN)
    for (a, b) in starts_ends:
        e += np.clip(np.minimum((tt - a) / fade, (b - tt) / fade), 0, 1)
    return np.clip(e, 0, 1)


# ================================================================= layers
def room_tone():
    x = lp(circ_noise(N, 'brown'), 500)
    x = np.concatenate([x, x[:PAD]])
    x = x / np.abs(x).max()
    return np.stack([x, np.roll(x, 2400)], 1) * db(-36)


def candle_layer():
    buf = np.zeros((NN, 2))
    active = [(0, 7.9), (25.7, 37.3), (70.9, T + 6)]
    for (a, b) in active:
        tcur = a
        while tcur < b:
            tcur += rng.exponential(0.32)
            n = int(SR * rng.uniform(0.004, 0.02))
            click = rng.normal(size=n) * np.exp(-np.linspace(0, 8, n))
            click = bp(click, 1500, 7000)
            g = db(rng.uniform(-36, -24)) * (0.45 if 25 < tcur < 38 else 1.0)
            add(buf, tcur, click, g, rng.uniform(-0.4, 0.4))
    # soft flame breath (periodic noise, follows candle presence)
    br = bp(circ_noise(N, 'pink'), 80, 700)
    br = np.concatenate([br, br[:PAD]])
    mod = 0.7 + 0.3 * np.sin(2 * np.pi * 0.7 * tt) * np.sin(2 * np.pi * 0.23 * tt)
    e = seg_env([(-5, 7.6), (71.2, T + 7)], 0.8) + 0.25 * seg_env([(26, 37)], 0.6)
    buf[:, 0] += br * mod * e * db(-30)
    buf[:, 1] += np.roll(br, 900) * mod * e * db(-30)
    return buf


def heat_contact():
    buf = np.zeros((NN, 2))
    n = int(0.75 * SR)
    x = hp(rng.normal(size=n), 2500) * env_adsr(n, 0.02, 0.6, 2.0)
    x += bp(rng.normal(size=n), 300, 900) * env_adsr(n, 0.01, 0.35, 3) * 0.6
    add(buf, 1.56, x / np.abs(x).max(), db(-22))
    # inset replay in the nerve view (quieter)
    add(buf, 25.95, x / np.abs(x).max(), db(-33), 0.5)
    return buf


def whoosh(dur, rise=True, f0=200, f1=3000):
    n = int(dur * SR)
    x = rng.normal(size=n)
    fc = np.geomspace(f0, f1, n) if rise else np.geomspace(f1, f0, n)
    y = np.zeros(n)
    st = 0.0
    for i in range(0, n, 256):     # block-wise time-varying low-pass
        a = np.exp(-2 * np.pi * fc[i] / SR)
        seg = x[i:i + 256]
        z = signal.lfilter([1 - a], [1, -a], seg, zi=[st * a])
        y[i:i + 256] = z[0]
        st = z[0][-1]
    e = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.6
    y = y * e
    return y / np.abs(y).max()


def transitions():
    buf = np.zeros((NN, 2))
    for (t0, d, rise, g, f0, f1) in [(5.5, 2.5, True, -21, 150, 2500), (25.4, 1.2, True, -25, 300, 3000),
                                     (36.5, 1.3, False, -25, 300, 3000), (69.8, 2.4, False, -22, 150, 2500),
                                     (14.0, 1.6, True, -32, 200, 1500), (50.0, 1.6, True, -32, 200, 1500),
                                     (60.8, 1.6, False, -32, 200, 1500), (17.6, 1.4, False, -33, 200, 1500)]:
        w = whoosh(d, rise, f0, f1)
        add(buf, t0, w, db(g), -0.2)
        add(buf, t0 + 0.03, w, db(g - 3), 0.3)
    return buf


def micro_bed():
    """Organic microscopic world: slow pulsing low texture + soft cellular bubbles."""
    buf = np.zeros((NN, 2))
    x = lp(circ_noise(N, 'brown'), 260)
    x = np.concatenate([x, x[:PAD]])
    mod = 0.65 + 0.35 * np.sin(2 * np.pi * 0.18 * tt + np.sin(2 * np.pi * 0.05 * tt))
    e = seg_env([(7.0, 26.2), (36.8, 71.6)], 1.2)
    buf[:, 0] += x * mod * e * db(-24)
    buf[:, 1] += np.roll(x, 3000) * mod * e * db(-24)
    # cellular blips
    tcur = 7.5
    while tcur < 71:
        tcur += rng.exponential(0.55)
        if 26 < tcur < 37:
            continue
        f = rng.uniform(380, 900)
        n = int(SR * 0.12)
        k = np.arange(n) / SR
        b = np.sin(2 * np.pi * (f * k + 600 * k * k)) * np.exp(-k * 40)
        add(buf, tcur, b, db(rng.uniform(-40, -33)), rng.uniform(-0.7, 0.7))
    return buf


def liquid():
    buf = np.zeros((NN, 2))
    # blister fluid & plasma: bubbly chirps
    for (a, b, dens, g) in [(43.2, 48.6, 0.12, -31), (53.6, 59.5, 0.2, -34), (63.4, 67.8, 0.25, -36)]:
        tcur = a
        while tcur < b:
            tcur += rng.exponential(dens)
            f = rng.uniform(300, 1100)
            n = int(SR * rng.uniform(0.04, 0.09))
            k = np.arange(n) / SR
            s = np.sin(2 * np.pi * f * (1 + 25 * k) * k) * np.sin(np.pi * k / k[-1]) ** 2
            add(buf, tcur, s, db(g + rng.uniform(-5, 2)), rng.uniform(-0.6, 0.6))
    # increased blood flow: soft rhythmic flow swells
    n = int(0.9 * SR)
    sw = lp(rng.normal(size=n), 220) * np.sin(np.pi * np.linspace(0, 1, n)) ** 2
    sw /= np.abs(sw).max()
    tcur = 53.8
    while tcur < 63.0:
        g = -24 if tcur < 59.5 else -30
        add(buf, tcur, sw, db(g))
        tcur += 0.92
    return buf


def tone(f, dur, decay=6.0, harm=(1, 0.3, 0.1), glide=0.0, attack=0.005):
    n = int(dur * SR)
    k = np.arange(n) / SR
    ph = 2 * np.pi * (f * k + 0.5 * glide * k * k)
    y = sum(a * np.sin(ph * (i + 1)) for i, a in enumerate(harm))
    e = np.exp(-k * decay) * np.clip(k / attack, 0, 1)
    return y * e


def nerve_sfx():
    buf = np.zeros((NN, 2))
    # receptor activation sparkle
    for i, f in enumerate([880, 1320, 1760]):
        add(buf, 22.25 + i * 0.05, tone(f, 1.2, 5, (1, 0.2)), db(-30), -0.3 + 0.3 * i)
    # impulses travelling through tissue: soft rising zips
    for k in range(3):
        t0 = TL.PULSE_T0 + k * 0.28
        z = tone(300, 3.0, 0.8, (1, 0.25, 0.08), glide=60) * (1 + 0.4 * np.sin(2 * np.pi * 14 * np.arange(int(3 * SR)) / SR))
        z *= np.sin(np.pi * np.linspace(0, 1, len(z)))
        add(buf, t0, z, db(-31 - 3 * k))
    # nervous-system view
    add(buf, 26.05, tone(520, 0.6, 4, (1, 0.3), glide=500), db(-27), 0.4)   # sensory in
    add(buf, 26.55, tone(660, 0.5, 5, (1, 0.2), glide=-300), db(-28), 0.5)  # reflex out (motor)
    asc = tone(330, 1.4, 1.2, (1, 0.3, 0.1), glide=500)
    add(buf, 26.55, asc * np.sin(np.pi * np.linspace(0, 1, len(asc))) ** 0.5, db(-28), -0.1)
    for f in (587.3, 880, 1174.7):                                            # pain registered
        add(buf, 27.75, tone(f, 3.0, 1.6, (1, 0.15)), db(-29), 0)
    for k in range(6):                                                        # alarm rings
        add(buf, 29.8 + k * 0.62, tone(1174.7 if k % 2 else 987.8, 1.4, 3.0, (1, 0.12)), db(-34 - k), 0.2 * (-1) ** k)
    add(buf, 34.6, tone(520, 0.6, 4, (1, 0.3), glide=500), db(-29), 0.4)
    add(buf, 35.3, tone(660, 0.6, 4, (1, 0.2), glide=-300), db(-29), 0.5)
    return buf


def healing():
    buf = np.zeros((NN, 2))
    e = seg_env([(49.5, 71.5)], 3.0)
    for f, det in ((1174.7, 0.4), (1760, -0.3), (2349.3, 0.2), (1318.5, -0.5)):
        y = np.sin(2 * np.pi * f * tt + 2 * np.sin(2 * np.pi * 0.13 * tt)) * (0.5 + 0.5 * np.sin(2 * np.pi * (0.07 + det * 0.02) * tt))
        buf[:, 0] += y * e * db(-46) * (1 + det)
        buf[:, 1] += y * e * db(-46) * (1 - det)
    # gentle chimes for dividing cells
    pent = [587.3, 659.3, 880, 987.8, 1174.7, 1318.5]
    tcur = 55.6
    while tcur < 68.5:
        tcur += rng.uniform(0.7, 1.4)
        add(buf, tcur, tone(rng.choice(pent), 2.0, 2.5, (1, 0.1, 0.05)), db(-37), rng.uniform(-0.6, 0.6))
    # immune cells arriving: soft low plucks
    for t0 in TL.tissue.IMM_T0:
        add(buf, t0 + 0.3, tone(rng.choice([293.7, 349.2, 440]), 1.0, 5, (1, 0.4, 0.2)), db(-37), rng.uniform(-0.5, 0.5))
    return buf


def music():
    """Atmospheric score: detuned-saw pads + soft pulse, D minor -> healing major colours -> D minor (loop)."""
    def nf(n):
        return 440 * 2 ** ((n - 69) / 12)
    D2, A2 = 38, 45
    chords = [  # (start, notes)
        (0.0, [38, 45, 50, 53, 57]), (10.9, [34, 41, 50, 53, 57]), (21.1, [31, 43, 50, 55, 58]),
        (25.6, [33, 45, 49, 52, 57]), (29.8, [38, 45, 50, 53, 57]), (34.6, [34, 46, 50, 53, 58]),
        (39.2, [34, 41, 50, 53, 58]), (44.0, [36, 43, 48, 52, 55]), (49.0, [41, 48, 53, 57, 60]),
        (54.0, [36, 43, 52, 55, 60]), (59.9, [34, 46, 50, 57, 60]), (64.0, [41, 48, 53, 57, 64]),
        (68.0, [43, 50, 55, 58, 62]), (71.0, [38, 45, 50, 53, 57])]
    pad = np.zeros((NN, 2))
    for ci, (s, notes) in enumerate(chords):
        e_ = chords[ci + 1][0] if ci + 1 < len(chords) else T + 6
        a, b = s - 1.2, e_ + 1.2
        env = np.clip(np.minimum((tt - a) / 2.4, (b - tt) / 2.4), 0, 1)
        if ci == 0:
            env = np.clip((b - tt) / 2.4, 0, 1)
        idx = np.nonzero(env > 0)[0]
        if idx.size == 0:
            continue
        k = tt[idx]
        y = np.zeros((idx.size, 2))
        for j, n in enumerate(notes):
            f = nf(n)
            for d, pan in ((-0.09, -0.6), (0.0, 0.0), (0.11, 0.6)):
                ph = 2 * np.pi * f * (1 + d / 100) * k + j * 1.3 + d * 10
                saw = 2 * ((ph / (2 * np.pi)) % 1) - 1
                w = saw * 0.35 + np.sin(ph) * 0.65
                g = 1.0 / (1 + 0.5 * j)
                y[:, 0] += w * g * (1 - pan) * 0.5
                y[:, 1] += w * g * (1 + pan) * 0.5
        pad[idx] += y * env[idx, None]
    cut = 700 + 500 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * tt))
    pad = np.stack([lp(pad[:, 0], 900), lp(pad[:, 1], 900)], 1)
    pad *= (0.85 + 0.15 * np.sin(2 * np.pi * 0.11 * tt))[:, None]
    pad /= np.abs(pad).max()
    # soft arpeggiated pulse (gives momentum through the explanation)
    arp = np.zeros((NN, 2))
    step = 0.5
    tcur = 10.9
    i = 0
    while tcur < 70.0:
        notes = [c[1] for c in chords if c[0] <= tcur][-1]
        n = notes[2 + (i % 3)] + 12
        g = -6 if 26 < tcur < 37 else 0
        if 49 <= tcur < 70:
            n += 0
        pl = tone(nf(n), 1.2, 4.5, (1, 0.25, 0.06), attack=0.01)
        add(arp, tcur, pl, db(-12 + g), 0.4 * np.sin(i * 0.9))
        tcur += step
        i += 1
    arp_env = seg_env([(10.9, 70.5)], 2.0)
    arp *= arp_env[:, None]
    # low sub swell on key moments
    sub = np.zeros((NN, 2))
    for t0, f in ((1.56, 73.4), (27.75, 73.4), (45.9, 65.4), (69.6, 87.3)):
        s_ = tone(f, 4.0, 0.9, (1, 0.2), attack=0.4)
        add(sub, t0, s_, db(-10))
    mix = pad * db(-7) + arp * db(-14) + sub * db(-14)
    return mix


# ================================================================= narration
def narration():
    buf = np.zeros((NN, 2))
    for i, off in enumerate(TL.VOICE_OFFSETS, 1):
        p = os.path.join(ROOT, 'Assets', 'Narration', f'VOICE FILE {i}.mp3')
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).astype(np.float64)
        add(buf, off, x, 1.0 / 1.414, 0.0)
    return buf


def wrap(x):
    """Fold the render tail back onto the start -> seamless circular soundtrack."""
    out = x[:N].copy()
    out[:PAD] += x[N:N + PAD]
    return out


def true_peak_limit(x, ceiling_db=-1.2):
    ceil = db(ceiling_db)
    up = signal.resample_poly(x, 4, 1, axis=0)
    pk = np.abs(up).max(1).reshape(-1, 4).max(1)[:len(x)]
    if len(pk) < len(x):
        pk = np.pad(pk, (0, len(x) - len(pk)))
    need = np.minimum(1.0, ceil / np.maximum(pk, 1e-9))
    la = int(0.004 * SR)
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, size=2 * la + 1, origin=0)      # look-ahead (and behind) minimum
    rel = np.exp(-1 / (0.12 * SR))
    return x * _smooth_gain(g, rel)[:, None]


def _smooth_gain(g, rel):
    # attack instant (min), release exponential: implemented via reversed-cummin trick in blocks
    out = np.empty_like(g)
    cur = 1.0
    blk = 4096
    for s in range(0, len(g), blk):
        seg = g[s:s + blk]
        res = np.empty_like(seg)
        for i, v in enumerate(seg):
            cur = v if v < cur else cur + (1 - rel) * (v - cur)
            res[i] = cur
        out[s:s + blk] = res
    return out


def main():
    od = os.path.join(ROOT, 'Sound_Effects')
    os.makedirs(od, exist_ok=True)
    meter = pyln.Meter(SR)
    voice = narration()
    sfx = (room_tone() + candle_layer() + heat_contact() + transitions() + micro_bed() + liquid()
           + nerve_sfx() + healing())
    sfx = reverb(sfx, 0.22)
    mus = reverb(music(), 0.35, 0.86)
    voice_w, sfx_w, mus_w = wrap(voice), wrap(sfx), wrap(mus)
    # side-chain ducking of the bed under the narration
    env = np.abs(voice_w).max(1)
    env = signal.lfilter([1 - np.exp(-1 / (0.02 * SR))], [1, -np.exp(-1 / (0.02 * SR))], env)
    env = np.convolve(env, np.ones(int(0.25 * SR)) / int(0.25 * SR), mode='same')
    env = np.clip(env / (np.percentile(env[env > 1e-4], 90) + 1e-9), 0, 1)
    duck = 1 - 0.42 * env
    bed = (sfx_w * db(6) + mus_w * db(-3)) * duck[:, None]
    # balance: bed sits ~16 dB under narration
    lv = meter.integrated_loudness(voice_w)
    lb = meter.integrated_loudness(bed)
    bed *= db((lv - 16) - lb)
    mix = voice_w + bed
    L = meter.integrated_loudness(mix)
    gain = db(-14.0 - L)
    mix *= gain
    mix = true_peak_limit(mix, -1.3)
    L2 = meter.integrated_loudness(mix)
    mix *= db(-14.0 - L2)
    mix = true_peak_limit(mix, -1.2)
    up = signal.resample_poly(mix, 4, 1, axis=0)
    tp = 20 * np.log10(np.abs(up).max())
    print(f'integrated {meter.integrated_loudness(mix):.2f} LUFS, true peak {tp:.2f} dBTP')
    wavfile.write(os.path.join(od, 'mix_master_48k.wav'), SR, mix.astype(np.float32))
    stem_g = gain
    wavfile.write(os.path.join(od, 'stem_narration.wav'), SR, (voice_w * stem_g).astype(np.float32))
    wavfile.write(os.path.join(od, 'stem_sound_design.wav'), SR, (sfx_w * duck[:, None] * db((lv - 16) - lb) * stem_g).astype(np.float32))
    wavfile.write(os.path.join(od, 'stem_music.wav'), SR, (mus_w * db(-3) * duck[:, None] * db((lv - 16) - lb) * stem_g).astype(np.float32))


if __name__ == '__main__':
    main()
