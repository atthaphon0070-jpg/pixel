"""Original score + sound design + mix for EP.11 (all synthesized, no samples).

Outputs (WAV 48 kHz stereo):
  Music/EP11_Score.wav
  Sound_Effects/EP11_SFX.wav
  Audio_Mix/stem_narration.wav, stem_music.wav, stem_sfx.wav, EP11_Mix.wav
"""
import os
import subprocess
import numpy as np
from scipy import signal

SR = 48000
DUR = 76.0
N = int(SR * DUR)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
rng = np.random.RandomState(7)

# key times (seconds) from the narration / picture
T_CUT = 39.95          # hard cut to the bathroom
T_SAD = 50.3           # melancholy section begins


def tt(n):
    return np.arange(n) / SR


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def env_adsr(n, a=0.01, d=0.1, s=0.7, r=0.2):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    na = max(na, 1)
    e[:na] = np.linspace(0, 1, na)
    e[na:na + nd] = np.linspace(1, s, len(e[na:na + nd]))
    if nr > 0 and nr < n:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def lp(x, fc, order=2):
    b, a = signal.butter(order, min(fc / (SR / 2), 0.99), 'low')
    return signal.lfilter(b, a, x, axis=0)


def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), 'high')
    return signal.lfilter(b, a, x, axis=0)


def bp(x, f1, f2, order=2):
    b, a = signal.butter(order, [f1 / (SR / 2), f2 / (SR / 2)], 'band')
    return signal.lfilter(b, a, x, axis=0)


def saw(f, n, phase=0.0):
    ph = (phase + np.cumsum(np.full(n, f) / SR)) % 1.0
    return 2 * ph - 1


def square(f, n, duty=0.5):
    ph = np.cumsum(np.full(n, f) / SR) % 1.0
    return np.where(ph < duty, 1.0, -1.0)


def place(buf, x, t0, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    if i0 >= len(buf):
        return
    x = x[:len(buf) - i0]
    if x.ndim == 1:
        l = np.cos((pan + 1) * np.pi / 4)
        r = np.sin((pan + 1) * np.pi / 4)
        buf[i0:i0 + len(x), 0] += x * gain * l * 1.414
        buf[i0:i0 + len(x), 1] += x * gain * r * 1.414
    else:
        buf[i0:i0 + len(x)] += x * gain


def reverb_ir(sec=2.5, decay=0.7, seed=1):
    r = np.random.RandomState(seed)
    n = int(sec * SR)
    t = tt(n)
    ir = r.randn(n, 2) * np.exp(-t / decay)[:, None]
    ir = lp(ir, 6000)
    ir[:int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))[:, None]
    return ir / np.sqrt((ir ** 2).sum(0))


def reverb(x, sec=2.5, decay=0.7, wet=0.3):
    ir = reverb_ir(sec, decay)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    y = np.stack([signal.fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in range(2)], 1)
    return x * (1 - wet) + y * wet


# ----------------------------------------------------------------- instruments
def pad(notes, dur, cutoff=1800, det=0.12, amp=0.12):
    n = int(dur * SR)
    out = np.zeros(n)
    for m in notes:
        for d in (-det, 0, det):
            out += saw(midi(m + d * 0.1), n, rng.rand())
    out = lp(out, cutoff) * amp / len(notes)
    return out * env_adsr(n, a=min(0.6, dur * 0.3), d=0.2, s=0.9, r=min(0.8, dur * 0.4))


def pluck(m, dur=0.22, amp=0.12, duty=0.25, cutoff=3500):
    n = int(dur * SR)
    x = square(midi(m), n, duty)
    x = lp(x, cutoff) * np.exp(-tt(n) * 14)
    return x * amp


def bass(m, dur, amp=0.25, cutoff=500):
    n = int(dur * SR)
    x = saw(midi(m), n) * 0.7 + np.sin(2 * np.pi * midi(m - 12) * tt(n)) * 0.6
    x = lp(x, cutoff) * env_adsr(n, 0.005, 0.08, 0.6, 0.05)
    return x * amp


def kick(amp=0.5):
    n = int(0.35 * SR)
    t = tt(n)
    f = 45 + 95 * np.exp(-t * 30)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    return x * amp


def hat(amp=0.05, dur=0.05):
    n = int(dur * SR)
    return hp(rng.randn(n), 7000) * np.exp(-tt(n) * 70) * amp


def snare(amp=0.15):
    n = int(0.25 * SR)
    t = tt(n)
    x = bp(rng.randn(n), 1200, 7000) * np.exp(-t * 18) + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25) * 0.6
    return x * amp


def piano(m, dur=3.0, amp=0.16):
    n = int(dur * SR)
    t = tt(n)
    f = midi(m)
    x = np.zeros(n)
    for k in range(1, 8):
        fk = f * k * (1 + 0.0004 * k * k)
        x += np.sin(2 * np.pi * fk * t) / k ** 1.6 * np.exp(-t * (0.9 + 0.55 * k))
    x *= np.minimum(1, t / 0.004)
    x = lp(x, 4200)
    return x * amp


def bell(m, dur=1.5, amp=0.06):
    n = int(dur * SR)
    t = tt(n)
    f = midi(m)
    x = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 3)) * np.exp(-t * 2.2)
    return x * amp


def cymbal_swell(dur, amp=0.12):
    n = int(dur * SR)
    x = hp(rng.randn(n), 4000) * (np.linspace(0, 1, n) ** 2.5)
    return x * amp


# ----------------------------------------------------------------- SCORE
def score():
    mus = np.zeros((N, 2))
    bpm = 110.0
    beat = 60 / bpm
    # chord roots per bar (4 beats) in D minor:  Dm Bb F C | Gm Bb C Dm ...
    prog = [(50, [62, 65, 69]), (46, [62, 65, 70]), (53, [60, 65, 69]), (48, [60, 64, 67]),
            (43, [62, 67, 70]), (46, [62, 65, 70]), (48, [60, 64, 67]), (50, [62, 65, 69])]
    bar = 4 * beat
    t = 0.0
    bi = 0
    while t < T_CUT - 0.01:
        root, ch = prog[bi % len(prog)]
        # final push: lift to Bb - C - D major
        if t >= 30.6:
            fp = [(46, [62, 65, 70]), (48, [64, 67, 72]), (50, [62, 66, 69]), (50, [62, 66, 69, 74])]
            k = min(int((t - 30.6) / bar), 3)
            root, ch = fp[k] if t < 35.4 else (50, [62, 66, 69, 74])
        dur = min(bar, T_CUT - t)
        inten = 0.6 if t < 7.8 else (1.0 if t < 24.2 else 1.1)
        if t >= 30.6:
            inten = 1.25
        if t >= 35.4:
            inten = 1.45
        place(mus, pad([m for m in ch] + [ch[0] + 12], dur + 0.4, cutoff=1500 + 900 * inten, amp=0.10 * inten), t,
              pan=0.0)
        for b in range(int(round(dur / (beat / 2)))):
            tb = t + b * beat / 2
            if tb >= T_CUT:
                break
            place(mus, bass(root - 12 + (12 if b % 4 == 3 else 0), beat / 2 * 0.9, amp=0.2 * min(inten, 1.2)), tb)
            # pixel-texture arpeggio
            note = ch[[0, 1, 2, 1, 0, 2, 1, 2][b % 8]] + 12
            if t >= 4.7:
                place(mus, pluck(note, amp=0.045 * inten, duty=0.25), tb, pan=-0.35 if b % 2 else 0.35)
            if t >= 24.2:
                place(mus, bell(note + 12, amp=0.018 * inten), tb + beat / 4, pan=0.5 if b % 2 else -0.5)
            # drums
            if t >= 0.0 and b % 2 == 0:
                place(mus, kick(0.32 * (0.6 if t < 7.8 else 1.0) * (1.1 if t > 30.6 else 1)), tb)
            if t >= 7.8:
                place(mus, hat(0.03 + 0.01 * (t > 30.6)), tb, pan=0.3)
                place(mus, hat(0.018), tb + beat / 4, pan=-0.3)
                if b % 4 == 2:
                    place(mus, snare(0.09 * inten), tb)
        t += bar
        bi += 1
    # heroic brass-like lead on the triumph
    for (ts, m, d) in ((35.45, 74, 0.6), (36.05, 78, 0.6), (36.65, 81, 1.2), (37.9, 79, 0.5), (38.4, 81, 0.5),
                       (38.9, 86, 1.05)):
        n = int(d * SR)
        x = (saw(midi(m), n) + saw(midi(m) * 1.003, n)) * 0.5
        x = lp(x, 2600) * env_adsr(n, 0.05, 0.1, 0.8, 0.1) * 0.07
        place(mus, x, ts)
    # snare roll + cymbal swell into the light
    for k in range(32):
        place(mus, snare(0.03 + 0.07 * k / 32), 37.9 + k * (2.0 / 32))
    place(mus, cymbal_swell(2.05, 0.14), 37.9)
    # HARD DROP at the cut
    i = int(T_CUT * SR)
    fade = int(0.012 * SR)
    mus[i:i + fade] *= np.linspace(1, 0, fade)[:, None]
    mus[i + fade:] = 0
    mus = reverb(mus, 2.2, 0.55, 0.22)
    mus[i + fade:] *= 0.0            # also kill the reverb tail: a true silence
    # ---------------- melancholy: slow piano in A minor, 66 bpm
    sad = np.zeros((N, 2))
    sbeat = 60 / 66.0
    sbar = 4 * sbeat
    chords = [(57, [64, 69, 72]), (53, [65, 69, 72]), (48, [64, 67, 72]), (55, [62, 67, 71]),
              (57, [64, 69, 72]), (53, [65, 69, 72, 76]), (48, [64, 67, 72, 74])]
    melody = [[76, None, 74, 72], [72, None, None, 69], [67, None, 72, None], [71, None, None, None],
              [76, None, 74, 72], [77, None, 76, None], [74, None, 72, None]]
    t = T_SAD
    for bi_, (root, ch) in enumerate(chords):
        last = bi_ == len(chords) - 1
        bd = sbar * (1.6 if last else 1.0)
        place(sad, pad(ch, bd + 1.5, cutoff=900, amp=0.07), t)
        place(sad, piano(root - 12, 5.0, 0.13), t, pan=-0.1)
        for k, m in enumerate(ch):
            place(sad, piano(m, 4.5, 0.06), t + 0.03 * k + sbeat * 0.0, pan=0.15 * (k - 1))
        if not last:
            for k, m in enumerate(ch):
                place(sad, piano(m, 2.5, 0.035), t + sbeat * 2 + 0.03 * k, pan=0.15 * (k - 1))
        for k, m in enumerate(melody[bi_]):
            if m is not None and t > 53.0:
                place(sad, piano(m, 3.5, 0.075), t + k * sbeat, pan=0.1)
        t += sbar
    sad = reverb(sad, 3.5, 1.1, 0.42)
    # gentle fade at the very end
    e = np.ones(N)
    i0, i1 = int(73.5 * SR), N
    e[i0:i1] = np.linspace(1, 0, i1 - i0) ** 1.6
    sad *= e[:, None]
    s0 = int(T_SAD * SR)
    sad[:s0] = 0
    return mus + sad


# ----------------------------------------------------------------- SFX
def noise_bed(n, f1, f2, seed):
    r = np.random.RandomState(seed)
    return bp(r.randn(n), f1, f2)


def whoosh(dur, f1=300, f2=2500, amp=0.15, up=True, seed=3):
    n = int(dur * SR)
    x = np.random.RandomState(seed).randn(n)
    out = np.zeros(n)
    seg = 1024
    for i in range(0, n, seg):
        k = i / n
        fc = f1 + (f2 - f1) * (k if up else 1 - k)
        b, a = signal.butter(2, [max(fc * 0.6, 40) / (SR / 2), min(fc * 1.4, SR / 2 - 100) / (SR / 2)], 'band')
        out[i:i + seg] = signal.lfilter(b, a, x[i:i + seg + 2000])[:len(out[i:i + seg])]
    e = np.sin(np.pi * np.linspace(0, 1, n)) ** 1.5
    return out * e * amp


def thump(amp=0.4, f=55):
    n = int(0.6 * SR)
    t = tt(n)
    x = np.sin(2 * np.pi * (f + 25 * np.exp(-t * 12)) * t) * (1 - np.exp(-t * 60)) * np.exp(-t * 6)
    return x * amp


def plip(amp=0.25, f0=1500, f1=700):
    n = int(0.18 * SR)
    t = tt(n)
    f = f1 + (f0 - f1) * np.exp(-t * 40)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 28)
    return x * amp


def shimmer(dur, amp=0.05, seed=4):
    n = int(dur * SR)
    r = np.random.RandomState(seed)
    out = np.zeros(n)
    for _ in range(int(dur * 14)):
        i = r.randint(0, max(1, n - int(0.4 * SR)))
        out[i:i + int(0.4 * SR)] += bell(r.randint(84, 100), 0.4, 1.0)[:len(out[i:i + int(0.4 * SR)])]
    return out * amp * np.sin(np.pi * np.linspace(0, 1, n))


def sfx():
    fx = np.zeros((N, 2))
    # fluid rush bed inside the body, intensity follows the story
    n = int(T_CUT * SR)
    bed = np.stack([noise_bed(n, 150, 1100, 1), noise_bed(n, 150, 1100, 2)], 1)
    t = tt(n)
    inten = np.interp(t, [0, 7.8, 14.6, 15.4, 17, 24.2, 30.7, 35.4, 37.9, 39.9],
                      [0.55, 0.6, 0.75, 1.3, 0.8, 0.85, 1.0, 1.1, 1.3, 1.6])
    mod = 0.8 + 0.2 * np.sin(2 * np.pi * 0.35 * t)
    bed *= (inten * mod * 0.075)[:, None]
    fx[:n] += bed
    # muscular pulse ambience (vas deferens contractions)
    tp = 8.0
    while tp < 24.2:
        place(fx, thump(0.11 if tp < 14.6 else 0.15, 52), tp)
        tp += 1.25
    place(fx, thump(0.3, 45), 15.3)
    place(fx, whoosh(1.4, 120, 900, 0.22, up=False, seed=9), 14.9)
    # cut whooshes
    for tc in (2.55, 3.30, 3.95):
        place(fx, whoosh(0.45, 600, 3000, 0.07, seed=int(tc * 10)), tc - 0.2, pan=0.2)
    place(fx, whoosh(1.9, 300, 1800, 0.14, seed=17), 17.0, pan=-0.3)     # David's spin
    place(fx, whoosh(1.9, 1800, 300, 0.10, seed=18), 17.0, pan=0.3)
    place(fx, whoosh(1.2, 400, 2500, 0.08, seed=21), 20.2, pan=-0.6)     # David tumbles past
    # gland fluids joining: soft sparkling shimmer (not gross)
    place(fx, shimmer(3.0, 0.05, 5), 24.4, pan=-0.4)
    place(fx, shimmer(3.0, 0.05, 6), 26.3, pan=0.4)
    place(fx, whoosh(1.5, 200, 1200, 0.07, seed=22), 24.4, pan=-0.5)
    place(fx, whoosh(1.5, 200, 1200, 0.07, seed=23), 26.3, pan=0.5)
    # bright transition swell
    place(fx, whoosh(2.6, 400, 9000, 0.12, seed=30), 33.2)
    place(fx, shimmer(4.4, 0.04, 31), 35.45)
    place(fx, whoosh(2.05, 300, 12000, 0.2, seed=32), 37.9)
    # HARD silence at the cut, then a tiny soft landing in the droplet
    i = int(T_CUT * SR)
    f = int(0.01 * SR)
    fx[i:i + f] *= np.linspace(1, 0, f)[:, None]
    fx[i + f:] = 0
    land = reverb(plip(0.22, 1400, 650), 1.2, 0.25, 0.25)
    place(fx, land, 40.0)
    # quiet bathroom ambience: room tone + distant drips + faint ventilation
    n2 = N - int(40.0 * SR)
    room = np.stack([lp(np.random.RandomState(41).randn(n2), 380), lp(np.random.RandomState(42).randn(n2), 380)], 1)
    room += np.stack([np.sin(2 * np.pi * 59.7 * tt(n2))] * 2, 1) * 0.15
    ramp = np.minimum(1, tt(n2) / 0.8)[:, None]
    place(fx, room * ramp * 0.045, 40.0)
    for td in (42.7, 47.9, 53.2, 58.8, 64.6, 70.1):
        place(fx, reverb(plip(0.05, 2200, 1500), 1.8, 0.5, 0.5), td, pan=0.6)
    # reveal / pull-back air whooshes (restrained)
    place(fx, whoosh(3.0, 200, 1500, 0.06, seed=50), 47.2)
    place(fx, whoosh(4.2, 200, 1100, 0.045, seed=51), 71.6)
    # tiny "oh no" accent: soft muted pluck, no cartoon sound
    place(fx, reverb(pluck(57, 0.3, 0.05, 0.5, 900), 1.0, 0.3, 0.3), 46.85)
    e = np.ones(N)
    e[int(74.5 * SR):] = np.linspace(1, 0, N - int(74.5 * SR)) ** 1.5
    return fx * e[:, None]


# ----------------------------------------------------------------- MIX
def load_narration(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    out = np.zeros(N)
    out[:min(N, len(x))] = x[:N]
    return out


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    pcm = (x * 32767).astype('<i2')
    p = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', str(x.shape[1]),
                        '-i', '-', path], input=pcm.tobytes(), check=True)


def follower(x, att=0.03, rel=0.45, blk=480):
    """Block RMS envelope with attack/release smoothing, upsampled to sample rate."""
    nb = len(x) // blk + 1
    xp = np.zeros(nb * blk)
    xp[:len(x)] = x
    rms = np.sqrt((xp.reshape(nb, blk) ** 2).mean(1))
    a = np.exp(-blk / (att * SR))
    r = np.exp(-blk / (rel * SR))
    y = np.zeros(nb)
    v = 0.0
    for i in range(nb):
        c = a if rms[i] > v else r
        v = rms[i] + (v - rms[i]) * c
        y[i] = v
    return np.repeat(y, blk)[:len(x)]


if __name__ == '__main__':
    nar = load_narration(os.path.join(ROOT, 'Audio_Original', 'BioPixel_by_Boxer_EP11_Narration.mp3'))
    nar = nar / (np.abs(nar).max() + 1e-9) * 0.89
    mus = score()
    fxs = sfx()
    env = follower(nar)
    env = env / (env.max() + 1e-9)
    duck = 1 - 0.55 * np.clip(env * 2.2, 0, 1)
    duck_fx = 1 - 0.35 * np.clip(env * 2.2, 0, 1)
    mus_d = mus * duck[:, None]
    fx_d = fxs * duck_fx[:, None]
    nar2 = np.stack([nar, nar], 1)
    ii = np.arange(N)
    body = np.where(ii < int(7.8 * SR), 0.85, np.where(ii < int(T_CUT * SR), 0.58, 0.85))[:, None]
    mus_d = mus_d * body
    fx_d = fx_d * 0.8
    mix = nar2 + mus_d * 0.95 + fx_d * 1.0
    peak = np.abs(mix).max()
    g = 0.94 / peak if peak > 0.94 else 1.0
    for d in ('Music', 'Sound_Effects', 'Audio_Mix'):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    write_wav(os.path.join(ROOT, 'Music', 'EP11_Score.wav'), mus / max(1e-9, np.abs(mus).max()) * 0.89)
    write_wav(os.path.join(ROOT, 'Sound_Effects', 'EP11_SFX.wav'), fxs / max(1e-9, np.abs(fxs).max()) * 0.89)
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'stem_narration.wav'), nar2 * g)
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'stem_music.wav'), mus_d * 0.95 * g)
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'stem_sfx.wav'), fx_d * g)
    write_wav(os.path.join(ROOT, 'Audio_Mix', 'EP11_Mix_premaster.wav'), mix * g)
    print('peak', peak, 'gain', g)
