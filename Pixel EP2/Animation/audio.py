"""Sound design + music bed + narration mix. Writes stems to Sound_Effects/ and mix to Render/mix.wav."""
import os
import subprocess
import sys
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline as TL  # noqa: E402

SR = 48000
DUR = TL.DURATION
N = int(SR * DUR)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
rng = np.random.default_rng(3)


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'bandpass', fs=SR, output='sos'), x)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, 'lowpass', fs=SR, output='sos'), x)


def hp(x, f, order=2):
    return sosfilt(butter(order, f, 'highpass', fs=SR, output='sos'), x)


def place(buf, sig, t, gain=1.0):
    i = int(t * SR)
    if i >= len(buf):
        return
    n = min(len(sig), len(buf) - i)
    if i < 0:
        sig = sig[-i:]
        n = min(len(sig), len(buf))
        i = 0
    buf[i:i + n] += sig[:n] * gain


def env_ad(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-np.maximum(t - a, 0) / d)


def reverb(x, secs=2.4, mix=0.3, seed=1):
    r = np.random.default_rng(seed)
    n = int(secs * SR)
    ir = r.standard_normal(n) * np.exp(-np.arange(n) / SR * 6.9 / secs)
    ir = lp(ir, 5000)
    ir /= np.sqrt(np.sum(ir ** 2))
    wet = fftconvolve(x, ir)[:len(x)]
    return x * (1 - mix) + wet * mix


# ---------------------------------------------------------------- sfx generators
def s_contact():
    n = int(0.09 * SR)
    return bp(rng.standard_normal(n), 300, 2500) * env_ad(n, 0.005, 0.03) * 0.5


def s_stretch(d=0.35):
    n = int(d * SR)
    t = np.arange(n) / SR
    x = bp(rng.standard_normal(n), 400, 1800) * (t / d) ** 2 * 0.25
    return x


def s_tear(d=0.55, dens=900, amp=0.5, lo=1800, hi=7000):
    n = int(d * SR)
    x = np.zeros(n)
    t = np.arange(n) / SR
    rate = dens * (0.4 + 0.6 * np.sin(np.pi * t / d))
    clicks = rng.random(n) < rate / SR
    x[clicks] = rng.uniform(-1, 1, clicks.sum())
    x = bp(x, lo, hi) * 3
    x += bp(rng.standard_normal(n), 900, 3000) * 0.08 * np.sin(np.pi * t / d)
    return x * amp


def s_sting(amp=1.0):
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * 2900 * t) + 0.6 * np.sin(2 * np.pi * 4350 * t + 1) + 0.4 * np.sin(2 * np.pi * 1930 * t))
    x *= (0.6 + 0.4 * np.sin(2 * np.pi * 31 * t)) * np.exp(-t / 0.22) * 0.12
    x += np.sin(2 * np.pi * 70 * t * (1 - 0.3 * t)) * np.exp(-t / 0.12) * 0.35
    return x * amp


def s_whoosh(d=1.1, rev=False, amp=0.5):
    n = int(d * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    # sweep via a few bands crossfaded
    bands = [(150, 400), (300, 900), (700, 2000), (1500, 4500)]
    f = t / d if not rev else 1 - t / d
    for k, (lo, hi) in enumerate(bands):
        w = np.exp(-((f * 3 - k) ** 2) / 0.6)
        out += bp(noise, lo, hi) * w
    e = np.sin(np.pi * t / d) ** 1.5
    return out * e * amp


def s_blip(f0=900, d=0.08, amp=0.2):
    n = int(d * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * f0 * t) * np.exp(-t / (d / 4)) * amp


def s_chime(f0, d=1.6, amp=0.12):
    n = int(d * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * f0 * t) + 0.35 * np.sin(2 * np.pi * f0 * 2.76 * t) + 0.15 * np.sin(2 * np.pi * f0 * 5.4 * t)
    return x * np.exp(-t / (d / 4)) * np.minimum(t / 0.004, 1) * amp


def s_snip():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    x = hp(rng.standard_normal(n), 3000) * np.exp(-t / 0.006) * 0.8
    x += (np.sin(2 * np.pi * 3650 * t) + 0.5 * np.sin(2 * np.pi * 5230 * t)) * np.exp(-t / 0.07) * 0.18
    x += bp(rng.standard_normal(n), 1500, 6000) * np.exp(-t / 0.025) * 0.3
    return x


def s_slide(d=0.5, amp=0.15):
    n = int(d * SR)
    t = np.arange(n) / SR
    return bp(rng.standard_normal(n), 4000, 9000) * np.sin(np.pi * t / d) * amp


def s_wipe(d=1.0, amp=0.2):
    n = int(d * SR)
    t = np.arange(n) / SR
    mod = 0.6 + 0.4 * np.sin(2 * np.pi * 2.2 * t) ** 2
    return bp(rng.standard_normal(n), 600, 3500) * np.sin(np.pi * t / d) * mod * amp


def s_plip(amp=0.35):
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    f = 1100 * np.exp(-t / 0.03) + 280
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / 0.06) * amp


def s_drop_bead(amp=0.2):
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    f = 500 * np.exp(-t / 0.05) + 180
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.08) * amp


# ---------------------------------------------------------------- beds
def bed_room():
    x = lp(rng.standard_normal(N), 900) * 0.012
    return x


def bed_micro(mask):
    t = np.arange(N) / SR
    drone = (np.sin(2 * np.pi * 55 * t) * 0.5 + np.sin(2 * np.pi * 82.4 * t + 1) * 0.3) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.11 * t))
    hiss = bp(rng.standard_normal(N), 200, 1200) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t + 2))
    x = drone * 0.045 + hiss * 0.02
    # bubbly cellular blips
    for k in range(260):
        tt = rng.uniform(0, DUR)
        place(x, s_blip(rng.uniform(300, 900), 0.07, 0.03), tt)
    return x * mask


def micro_mask():
    t = np.arange(N) / SR
    m = np.zeros(N)
    for a, b in ((9.4, 49.6), (58.3, 70.2)):
        m += np.clip((t - a) / 0.8, 0, 1) * np.clip((b - t) / 0.8, 0, 1)
    return np.clip(m, 0, 1)


def music():
    t = np.arange(N) / SR

    def nf(m):
        return 440 * 2 ** ((m - 69) / 12)
    # chord timeline: (start, midi notes)
    chords = [(0.0, [50, 57, 62, 64, 65]), (8.6, [46, 53, 58, 62, 65]), (18.3, [43, 50, 55, 58, 62]),
              (27.2, [45, 52, 57, 61, 64]), (38.1, [50, 57, 60, 65, 69]), (49.3, [41, 48, 53, 57, 60]),
              (54.0, [43, 50, 55, 58, 62]), (58.4, [41, 48, 55, 57, 64]), (63.4, [48, 55, 60, 64, 67]),
              (67.0, [46, 53, 58, 62, 69]), (69.8, [41, 48, 53, 57, 60, 64])]
    pad = np.zeros(N)
    for ci, (st, notes) in enumerate(chords):
        en = chords[ci + 1][0] if ci + 1 < len(chords) else DUR
        a, b = int(st * SR), min(N, int((en + 1.8) * SR))
        tt = t[a:b] - st
        L = en - st
        env = np.minimum(tt / 1.6, 1) * np.clip((L + 1.8 - tt) / 1.8, 0, 1)
        seg = np.zeros(b - a)
        for m in notes:
            f = nf(m)
            for det in (-0.12, 0.12):
                for h in range(1, 6):
                    seg += np.sin(2 * np.pi * f * h * (1 + det / 100) * tt + h + m) / h ** 1.6
        seg *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.17 * tt + ci)
        pad[a:b] += seg * env
    pad = lp(pad, 1800) * 0.010
    # soft pixel bell arpeggio
    bell = np.zeros(N)
    step = 60 / 84 / 2
    k = 0
    tt = 0.4
    while tt < DUR - 0.5:
        ci = max(i for i, c in enumerate(chords) if c[0] <= tt)
        notes = chords[ci][1]
        m = notes[[2, 3, 4, 3][k % 4]] + 12
        a = 0.022 if (9.5 < tt < 49 or 58.5 < tt < 70) else 0.014
        if 7.4 < tt < 8.6 or 31.0 < tt < 37.5:
            a *= 0.4
        place(bell, s_chime(nf(m), 1.2, a), tt)
        tt += step * (2 if k % 4 == 3 else 1)
        k += 1
    sub = np.sin(2 * np.pi * 36.7 * t) * 0.02 * np.clip((t - 27) / 2, 0, 1) * np.clip((38.5 - t) / 2, 0, 1)
    mus = reverb(pad + bell, 3.0, 0.45, 5) + sub
    fade = np.clip(t / 0.6, 0, 1) * np.clip((DUR - t) / 1.0, 0, 1) * 0.6 + 0.4
    return mus * fade


# ---------------------------------------------------------------- narration
def narration():
    x = np.zeros(N)
    for k, off in TL.VO_OFFSETS.items():
        p = os.path.join(ROOT, 'Assets', 'Narration', f'VOICE FILE {k}.mp3')
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 's16le', '-ac', '1', '-ar', str(SR), '-'],
                             capture_output=True).stdout
        a = np.frombuffer(raw, np.int16).astype(np.float64) / 32768
        place(x, a, off)
    return x


def main():
    sfx = np.zeros(N)
    ev = []

    def add(name, sig, t, g=1.0):
        place(sfx, sig, t, g)
        ev.append((name, sig))
    # scene 1-2
    add('contact', s_contact(), 6.92, 0.9)
    add('stretch', s_stretch(0.4), 7.25, 1.0)
    add('tear', s_tear(0.6, 1200, 0.55), 7.55)
    add('sting', s_sting(1.0), 8.12)
    add('sting', s_sting(0.5), 8.42)
    # transitions
    for (a, b, w1, w2) in TL.DISSOLVES:
        add('whoosh', s_whoosh(1.3, rev=(w2 == 'E'), amp=0.35), a - 0.2)
    # dryness flakes
    for k in range(10):
        add('flake', s_blip(rng.uniform(2200, 3200), 0.05, 0.035), 15.0 + k * 0.28)
    # micro tears
    add('tear_micro', s_tear(2.6, 500, 0.22, 1200, 5000), 19.4)
    add('tear_micro', s_tear(1.0, 600, 0.18, 1200, 5000), 23.5)
    add('tear_micro', s_tear(1.2, 700, 0.25, 1200, 5000), 31.1)
    # nerve endings awaken
    for k, m in enumerate([74, 77, 81, 84, 86]):
        add('nerve_chime', s_chime(440 * 2 ** ((m - 69) / 12), 1.4, 0.05), 28.6 + k * 0.22)
    # pain signals
    for rep in range(5):
        for k in range(3):
            add('signal_tick', s_blip(1250 - k * 120, 0.06, 0.07 * (1 if rep < 3 else 0.6)), 32.7 + rep * 0.62 + k * 0.07)
    add('sting', s_sting(0.55), 32.75)
    add('sting', s_sting(0.9), 36.0)
    add('sting', s_sting(0.55), 36.5)
    # wound
    for k, d in enumerate((0.0, 0.35, 0.7)):
        add('bead', s_drop_bead(0.16), 44.4 + d)
    t = np.arange(int(4.2 * SR)) / SR
    wob = lp(rng.standard_normal(len(t)), 300) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.3 * t)) * np.sin(np.pi * t / 4.2) * 0.08
    add('bacteria', wob, 45.2)
    # care
    add('scissor_slide', s_slide(0.6, 0.12), 51.6)
    add('snip', s_snip(), 52.97, 0.9)
    add('flap_fall', s_blip(1800, 0.05, 0.05), 53.9)
    add('wipe', s_wipe(1.0, 0.18), 54.65)
    for k in range(4):
        add('sparkle', s_chime(2093 * (1 + 0.25 * k), 0.8, 0.03), 55.0 + k * 0.14)
    add('oil_drop', s_plip(0.32), 56.36)
    # healing
    for k, m in enumerate([65, 69, 72, 76]):
        add('heal_chime', s_chime(440 * 2 ** ((m - 69) / 12), 2.4, 0.045), 59.7 + k * 0.18)
    t = np.arange(int(7.8 * SR)) / SR
    shimmer = sum(np.sin(2 * np.pi * f * t + f) for f in (1318, 1567, 1975, 2637)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t)) \
        * np.sin(np.pi * t / 7.8) ** 2 * 0.006
    add('heal_shimmer', shimmer, 60.6)
    add('resolve_chime', s_chime(523.25, 2.6, 0.06), 68.4)
    add('loop_chime', s_chime(698.46, 2.4, 0.045), 72.3)

    sfx = reverb(sfx, 1.6, 0.22, 9)
    sfx = np.tanh(sfx * 2.2) / 2.2
    mm = micro_mask()
    amb = bed_room() * (1 - mm * 0.6) + bed_micro(mm)
    mus = music()
    vo = narration()
    # sidechain duck
    env = np.abs(vo)
    k = int(0.25 * SR)
    env = np.convolve(env, np.ones(k) / k, mode='same')
    duck = 1 - 0.45 * np.clip(env / 0.03, 0, 1)
    mix = vo * 1.0 + mus * duck * 0.9 + sfx * (1 - 0.25 * np.clip(env / 0.03, 0, 1)) + amb
    # stems
    sd = os.path.join(ROOT, 'Sound_Effects')
    write_wav(os.path.join(sd, 'stem_sfx.wav'), sfx)
    write_wav(os.path.join(sd, 'stem_ambience.wav'), amb)
    write_wav(os.path.join(sd, 'stem_music.wav'), mus)
    seen = set()
    for name, sig in ev:
        if name not in seen:
            seen.add(name)
            write_wav(os.path.join(sd, f'sfx_{name}.wav'), sig / max(1e-6, np.max(np.abs(sig))) * 0.8)
    peak = np.max(np.abs(mix))
    write_wav(os.path.join(ROOT, 'Render', 'mix.wav'), mix / peak * 0.89)
    print('peak', peak)


if __name__ == '__main__':
    main()
