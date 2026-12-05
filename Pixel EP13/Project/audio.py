"""EP13 audio: original chiptune score, synthesized SFX, ducked mix + stems.

Usage: python3 audio.py <episode_dir>
"""
import json, math, os, subprocess, sys
import numpy as np

SR = 44100
DUR = 76.4
N = int(SR * DUR)
BARS = 42
BPM = BARS * 4 * 60 / DUR          # 131.94 -> exactly 42 bars = loopable
BEAT = 60 / BPM
EP = sys.argv[1] if len(sys.argv) > 1 else '..'
rng = np.random.default_rng(13)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env(n, a=0.004, d=0.08, s=0.6, r=0.03):
    t = np.arange(n) / SR
    e = np.ones(n) * s
    na = max(1, int(a * SR))
    e[:na] = np.linspace(0, 1, na)
    dd = (t >= a) & (t < a + d)
    e[dd] = 1 - (1 - s) * (t[dd] - a) / d
    nr = max(1, int(r * SR))
    e[-nr:] *= np.linspace(1, 0, nr)
    return e


def pulse(f, dur, duty=0.5, vib=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    ph = np.cumsum(np.full(n, f) * (1 + vib * np.sin(2 * np.pi * 5.5 * t) * np.clip(t * 4 - 0.5, 0, 1))) / SR
    return np.where((ph % 1) < duty, 1.0, -1.0)


def tri(f, dur):
    n = int(dur * SR)
    ph = (np.arange(n) * f / SR) % 1
    return 4 * np.abs(ph - 0.5) - 1


def onepole(x, a):
    y = np.empty_like(x)
    acc = 0.0
    # vectorised one-pole via lfilter-like recursion
    from numpy import frompyfunc
    b = 1 - a
    y = np.zeros_like(x)
    acc = 0.0
    for i in range(0, len(x), 4096):
        seg = x[i:i + 4096]
        out = np.empty_like(seg)
        for j, v in enumerate(seg):
            acc = acc * a + v * b
            out[j] = acc
        y[i:i + 4096] = out
    return y


try:
    from scipy.signal import lfilter, butter
    def lp(x, fc):
        b, a = butter(2, fc / (SR / 2))
        return lfilter(b, a, x)
    def hp(x, fc):
        b, a = butter(2, fc / (SR / 2), 'high')
        return lfilter(b, a, x)
except Exception:  # pragma: no cover
    def lp(x, fc):
        return onepole(x, math.exp(-2 * math.pi * fc / SR))
    def hp(x, fc):
        return x - lp(x, fc)


def add(buf, x, t0, gain=1.0):
    i = int(t0 * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(x))
    if i < 0:
        x = x[-i:]
        i = 0
        j = min(len(buf), len(x))
    buf[i:j] += x[:j - i] * gain


# ------------------------------------------------------------------ drums
def kick():
    n = int(0.2 * SR)
    t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 14)


def snare():
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    nz = hp(rng.uniform(-1, 1, n), 1200) * np.exp(-t * 22)
    return 0.7 * nz + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)


def hat(open_=False):
    n = int((0.12 if open_ else 0.035) * SR)
    t = np.arange(n) / SR
    return hp(rng.uniform(-1, 1, n), 7000) * np.exp(-t * (25 if open_ else 90))


KICK, SNARE, HAT, OHAT = kick(), snare(), hat(), hat(True)

# ------------------------------------------------------------------ harmony
CH = {'C': (48, [0, 4, 7]), 'F': (41, [0, 4, 7]), 'Dm': (50, [0, 3, 7]), 'G': (43, [0, 4, 7]),
      'Am': (45, [0, 3, 7]), 'E': (40, [0, 4, 7]), 'Em': (40, [0, 3, 7]), 'Fmaj7': (41, [0, 4, 7, 11]),
      'Em7': (40, [0, 3, 7, 10]), 'Dm7': (50, [0, 3, 7, 10])}
SECTION = []
for b in range(BARS):
    if b < 5:
        s = 'open'
    elif b < 10:
        s = 'play'
    elif b < 14:
        s = 'curious'
    elif b < 20:
        s = 'tension'
    elif b < 29:
        s = 'flood'
    elif b < 38:
        s = 'calm'
    else:
        s = 'open'
    SECTION.append(s)
PROG = {'open': ['C', 'F', 'Dm', 'G'], 'play': ['C', 'F', 'Dm', 'G'], 'curious': ['Fmaj7', 'Em7', 'Dm7', 'G'],
        'tension': ['Am', 'F', 'Dm', 'E'], 'flood': ['Am', 'G', 'F', 'E'], 'calm': ['F', 'C', 'G', 'Am']}
# Tiny Swimmers motif: (eighth, length in eighths, midi) per bar of a 4-bar phrase
MOTIF = [
    [(0, 1, 76), (1, 1, 79), (2, 2, 84), (4, 1, 83), (5, 1, 79), (6, 2, 76)],
    [(0, 1, 77), (1, 1, 81), (2, 2, 84), (4, 1, 86), (5, 1, 84), (6, 2, 81)],
    [(0, 1, 74), (1, 1, 77), (2, 2, 81), (4, 2, 79), (6, 1, 77), (7, 1, 76)],
    [(0, 3, 79), (3, 1, 74), (4, 2, 71), (6, 2, 74)],
]
MOTIF_MIN = [
    [(0, 1, 76), (1, 1, 72), (2, 2, 69), (4, 1, 72), (5, 1, 76), (6, 2, 81)],
    [(0, 1, 79), (1, 1, 74), (2, 2, 71), (4, 1, 74), (5, 1, 79), (6, 2, 83)],
    [(0, 1, 81), (1, 1, 77), (2, 2, 72), (4, 1, 77), (5, 1, 81), (6, 2, 84)],
    [(0, 2, 83), (2, 2, 80), (4, 2, 76), (6, 2, 71)],
]


def score():
    L = np.zeros(N + SR)
    R = np.zeros(N + SR)
    drums = np.zeros(N + SR)
    E8 = BEAT / 2
    E16 = BEAT / 4
    for b in range(BARS):
        sec = SECTION[b]
        t0 = b * 4 * BEAT
        chord = PROG[sec][b % 4]
        root, ivs = CH[chord]
        # ---- bass (triangle)
        if sec in ('open', 'play', 'flood', 'tension'):
            for k in range(8):
                m = root - 12 + (12 if (k % 2 and sec != 'tension') else 0)
                if sec == 'flood':
                    m = root - 12 + (12 if k % 2 else 0)
                x = tri(mtof(m), E8 * 0.9) * env(int(E8 * 0.9 * SR), d=0.05, s=0.7)
                add(L, x, t0 + k * E8, 0.32)
                add(R, x, t0 + k * E8, 0.32)
        else:
            for k in range(2):
                x = tri(mtof(root - 12), BEAT * 1.9) * env(int(BEAT * 1.9 * SR), d=0.3, s=0.5, r=0.2)
                add(L, x, t0 + k * 2 * BEAT, 0.3)
                add(R, x, t0 + k * 2 * BEAT, 0.3)
        # ---- arpeggio (12.5% pulse), left
        if sec in ('curious', 'flood', 'tension', 'play', 'calm', 'open'):
            step = E16 if sec in ('flood', 'curious') else E8
            nsteps = int(4 * BEAT / step + 0.5)
            for k in range(nsteps):
                if sec == 'calm' and k % 2:
                    continue
                iv = ivs[k % len(ivs)] + (12 if (k // len(ivs)) % 2 else 0)
                m = root + 12 + iv
                d_ = step * 0.8
                x = pulse(mtof(m), d_, 0.125) * env(int(d_ * SR), d=0.04, s=0.3)
                g = 0.07 if sec != 'flood' else 0.08
                add(L, x, t0 + k * step, g)
                add(R, x, t0 + k * step, g * 0.35)
        # ---- lead (25% pulse with vibrato), right
        phrase = b % 4
        if sec in ('open', 'play', 'flood') or (sec == 'calm' and b % 2 == 0):
            mot = MOTIF_MIN if sec == 'flood' else MOTIF
            for (e8, ln, m) in mot[phrase]:
                if sec == 'calm':
                    m -= 12
                d_ = ln * E8 * 0.92
                x = pulse(mtof(m), d_, 0.25, vib=0.006) * env(int(d_ * SR), d=0.06, s=0.55, r=0.04)
                g = 0.11 if sec in ('open', 'flood') else 0.075
                add(R, x, t0 + e8 * E8, g)
                add(L, x, t0 + e8 * E8, g * 0.4)
                # echo
                add(L, x, t0 + e8 * E8 + E8 * 1.5, g * 0.25)
        if sec == 'tension':
            # tense pulsing high note
            for k in range(8):
                m = 76 if k % 2 == 0 else 77
                d_ = E8 * 0.5
                x = pulse(mtof(m), d_, 0.5) * env(int(d_ * SR), d=0.03, s=0.2)
                add(R, x, t0 + k * E8, 0.04)
        # ---- drums
        if sec in ('open', 'play', 'flood', 'tension'):
            for k in range(4):
                add(drums, KICK, t0 + k * BEAT, 0.75 if k % 2 == 0 or sec == 'flood' else 0.0)
                if k % 2 == 1:
                    add(drums, SNARE, t0 + k * BEAT, 0.45)
            hs = 16 if sec == 'flood' else 8
            for k in range(hs):
                add(drums, HAT if k % 4 != 2 else OHAT, t0 + k * 4 * BEAT / hs, 0.12)
        elif sec == 'curious':
            for k in range(8):
                add(drums, HAT, t0 + k * E8, 0.07)
            add(drums, KICK, t0, 0.4)
        elif sec == 'calm':
            add(drums, KICK, t0, 0.35)
            add(drums, KICK, t0 + 2.5 * BEAT, 0.25)
            for k in range(4):
                add(drums, HAT, t0 + k * BEAT + E8, 0.06)
    L += drums
    R += drums
    st = np.stack([L[:N], R[:N]], 1)
    st = lp(st.T, 9000).T
    return st


# ------------------------------------------------------------------ SFX
def noise(d):
    return rng.uniform(-1, 1, int(d * SR))


def sweep_noise(d, f0, f1, decay=None):
    n = int(d * SR)
    x = noise(d)
    t = np.arange(n) / SR
    out = np.zeros(n)
    chunks = 32
    for c in range(chunks):
        a, b = c * n // chunks, (c + 1) * n // chunks
        f = f0 * (f1 / f0) ** (c / chunks)
        out[a:b] = lp(x, min(f, 18000))[a:b]
    e = np.sin(np.pi * t / d) ** 2 if decay is None else np.exp(-t * decay)
    return out * e


def blip(f0, f1, d, duty=0.5):
    n = int(d * SR)
    t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (t / d)
    ph = np.cumsum(f) / SR
    return np.where(ph % 1 < duty, 1.0, -1.0) * np.exp(-t * 6 / d)


def splat():
    d = 0.35
    t = np.arange(int(d * SR)) / SR
    x = lp(noise(d), 1800) * np.exp(-t * 14)
    x += 0.6 * np.sin(2 * np.pi * np.cumsum(220 * np.exp(-t * 9) + 60) / SR) * np.exp(-t * 12)
    return x


def zap():
    d = 0.18
    t = np.arange(int(d * SR)) / SR
    return blip(1400, 300, d, 0.3) * 0.6 + hp(noise(d), 3000) * np.exp(-t * 30) * 0.4


def boing(f0=300):
    d = 0.4
    t = np.arange(int(d * SR)) / SR
    f = f0 * (1 + 0.5 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 6))
    return np.where((np.cumsum(f) / SR) % 1 < 0.5, 1.0, -1.0) * np.exp(-t * 7)


def water(d, cut=900):
    t = np.arange(int(d * SR)) / SR
    x = lp(noise(d), cut)
    mod = 0.6 + 0.4 * np.sin(2 * np.pi * 3.1 * t) * np.sin(2 * np.pi * 0.7 * t)
    fade = np.minimum(1, np.minimum(t / 0.3, (d - t) / 0.4))
    # bubbly blips
    for k in range(int(d * 6)):
        i = int(rng.uniform(0, len(t) - SR * 0.06))
        b = blip(rng.uniform(500, 1200), rng.uniform(1300, 2400), 0.05, 0.5) * 0.25
        x[i:i + len(b)] += b
    return x * mod * fade


def swish(d=0.25, up=True):
    return sweep_noise(d, 400 if up else 6000, 6000 if up else 400)


def chime(notes, step=0.07):
    out = np.zeros(int((len(notes) * step + 0.4) * SR))
    for i, m in enumerate(notes):
        x = pulse(mtof(m), 0.3, 0.25) * env(int(0.3 * SR), d=0.1, s=0.2, r=0.1)
        i0 = int(i * step * SR)
        out[i0:i0 + len(x)] += x
    return out


def heartbeat():
    d = 0.5
    t = np.arange(int(d * SR)) / SR
    x = np.sin(2 * np.pi * 55 * t) * np.exp(-t * 18)
    j = int(0.22 * SR)
    x[j:] += 0.7 * np.sin(2 * np.pi * 50 * t[:len(x) - j]) * np.exp(-t[:len(x) - j] * 18)
    return x


def sfx_track():
    S = np.zeros(N + SR * 2)
    # opening flight: whoosh starting before the loop point wraps from the end
    add(S, sweep_noise(1.3, 600, 5000), -0.5 + 0.0, 0.5)
    add(S, sweep_noise(1.3, 900, 7000), 1.6, 0.35)
    add(S, sweep_noise(1.1, 700, 4000), 3.4, 0.45)
    add(S, splat(), 4.5, 0.9)
    add(S, blip(900, 1800, 0.12), 6.3, 0.18)
    add(S, blip(700, 500, 0.15), 7.5, 0.12)
    for k in range(4):
        add(S, blip(1500, 1500, 0.05, 0.25), 10.0 + k * 0.5, 0.06)
    add(S, sweep_noise(3.0, 300, 900), 11.6, 0.25)
    add(S, blip(1200, 1600, 0.1), 10.9, 0.1)
    add(S, blip(1200, 1600, 0.1), 14.2, 0.1)
    add(S, boing(260), 15.7, 0.2)
    add(S, blip(400, 1600, 0.18), 16.9, 0.2)
    add(S, swish(0.3), 18.7, 0.3)
    for k in range(7):
        add(S, blip(1300 + k * 90, 1300 + k * 90, 0.05, 0.25), 20.85 + k * 0.2, 0.07)
    add(S, sweep_noise(0.45, 500, 9000), 22.45, 0.55)
    add(S, water(2.7, 700), 22.9, 0.25)
    for k in range(8):
        add(S, zap(), 24.95 + k * 0.33, 0.13)
    for k in range(4):
        add(S, zap(), 25.75 + k * 0.25, 0.12)
    add(S, blip(800, 1600, 0.2), 26.45, 0.12)
    add(S, swish(0.2, False), 27.9, 0.3)
    for k in range(5):
        add(S, heartbeat(), 30.1 + k * 0.62, 0.4)
    add(S, chime([72, 76, 79, 84]), 35.55, 0.12)
    add(S, chime([79, 84]), 37.7, 0.1)
    add(S, water(5.0, 900), 38.6, 0.25)
    for tt in (40.25, 40.85, 41.15, 41.55, 41.9):
        add(S, swish(0.14, False), tt, 0.18)
    add(S, water(8.6, 1600), 43.0, 0.33)
    add(S, sweep_noise(1.4, 300, 3000), 43.2, 0.35)
    add(S, boing(420), 45.7, 0.1)
    add(S, blip(500, 1500, 0.15), 48.45, 0.1)
    add(S, sweep_noise(0.6, 600, 8000), 51.9, 0.4)
    add(S, water(5.8, 2400), 52.7, 0.2)
    add(S, blip(1000, 1000, 0.08), 54.35, 0.08)
    add(S, blip(500, 300, 0.15, 0.3), 57.45, 0.14)
    add(S, swish(0.3), 58.4, 0.25)
    add(S, chime([67, 64]), 59.45, 0.08)
    add(S, chime([72, 79]), 63.05, 0.1)
    for tt, m in ((65.5, 76), (66.2, 79), (67.1, 83)):
        add(S, chime([m]), tt, 0.1)
    add(S, chime([84, 79, 76, 72], 0.1), 69.05, 0.08)
    add(S, blip(300, 700, 0.12), 70.7, 0.08)
    add(S, sweep_noise(1.3, 8000, 500), 73.6, 0.4)
    add(S, sweep_noise(1.2, 3000, 300), 74.9, 0.25)
    # loop wrap: the opening whoosh that started at -0.5 s plays at the tail too
    add(S, sweep_noise(1.3, 600, 5000)[:int(0.5 * SR)], DUR - 0.5, 0.5)
    return S[:N]


# ------------------------------------------------------------------ mix
def load_narration(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    out = np.zeros(N)
    out[:min(N, len(x))] = x[:N]
    return out


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def write_wav(path, x):
    x = np.atleast_2d(x.T).T if x.ndim == 1 else x
    ch = 1 if x.ndim == 1 else x.shape[1]
    data = np.clip(x, -1, 1).astype(np.float32).tobytes()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', str(ch), '-i', '-',
                    '-c:a', 'pcm_s24le', path], input=data, check=True)


def main():
    nar = load_narration(os.path.join(EP, 'Audio_Original', 'EP13_Narration.mp3'))
    music = score()
    sfx = sfx_track()
    # narration envelope (10 ms hop) for ducking & mouth sync
    hop = SR // 100
    fr = np.sqrt(np.convolve(nar ** 2, np.ones(hop * 3) / (hop * 3), 'same')[::hop])
    speech = fr > (np.percentile(fr, 95) * 0.08)
    # attack 30 ms / release 350 ms smoothing of the duck amount
    duck = np.zeros(len(speech))
    a_att, a_rel = math.exp(-1 / 3.0), math.exp(-1 / 35.0)
    g = 0.0
    for i, sp in enumerate(speech):
        tgt = 1.0 if sp else 0.0
        a = a_att if tgt > g else a_rel
        g = g * a + tgt * (1 - a)
        duck[i] = g
    duck_s = np.interp(np.arange(N) / SR, np.arange(len(duck)) * hop / SR, duck)
    nar_speech_db = rms_db(nar[np.repeat(speech, hop)[:N]]) if speech.any() else rms_db(nar)
    # music base: 13 dB under speech, plus 5 dB extra duck while talking -> ~18 dB under during speech
    mdb = rms_db(music)
    mgain = 10 ** ((nar_speech_db - 13 - mdb) / 20)
    music *= mgain
    music *= (10 ** (-5 * duck_s / 20))[:, None]
    sdb = rms_db(sfx[np.abs(sfx) > 1e-4]) if np.any(np.abs(sfx) > 1e-4) else -60
    sgain = 10 ** ((nar_speech_db - 11 - sdb) / 20)
    sfx = sfx * sgain * (10 ** (-3 * duck_s / 20))
    sfx_st = np.stack([sfx, sfx], 1)
    nar_st = np.stack([nar, nar], 1)
    mix = nar_st + music + sfx_st
    os.makedirs(os.path.join(EP, 'Audio_Mix'), exist_ok=True)
    write_wav(os.path.join(EP, 'Music', 'EP13_Music_TinySwimmersTheme.wav'), music)
    write_wav(os.path.join(EP, 'Sound_Effects', 'EP13_SFX.wav'), sfx_st)
    write_wav(os.path.join(EP, 'Audio_Mix', 'stem_narration.wav'), nar_st)
    write_wav(os.path.join(EP, 'Audio_Mix', 'stem_music_ducked.wav'), music)
    write_wav(os.path.join(EP, 'Audio_Mix', 'stem_sfx.wav'), sfx_st)
    pre = os.path.join(EP, 'Audio_Mix', 'mix_premaster.wav')
    write_wav(pre, mix * 0.5)
    # 2-pass loudnorm -> -14 LUFS, -1 dBTP
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', pre, '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json',
                        '-f', 'null', '-'], capture_output=True, text=True)
    js = json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])
    af = ('loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={input_i}:measured_TP={input_tp}:measured_LRA={input_lra}:'
          'measured_thresh={input_thresh}:offset={target_offset}:linear=true').format(**js)
    final = os.path.join(EP, 'Audio_Mix', 'EP13_Final_Mix.wav')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', pre, '-af', af, '-ar', str(SR), '-c:a', 'pcm_s24le', final],
                   check=True)
    # mouth envelope per video frame (30 fps)
    fps = 30
    fe = np.array([fr[min(len(fr) - 1, int(i / fps * 100)):min(len(fr), int(i / fps * 100) + 4)].mean()
                   for i in range(int(DUR * fps) + 2)])
    fe = fe / (np.percentile(fe, 97) + 1e-9)
    np.save(os.path.join(EP, 'Audio_Mix', 'mouth_env.npy'), fe)
    print('BPM', round(BPM, 3), 'speech dB', round(nar_speech_db, 1), 'loudnorm in', js['input_i'])


if __name__ == '__main__':
    main()
