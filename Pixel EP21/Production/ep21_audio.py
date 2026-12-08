"""BioPixel EP.21 audio: original procedural chiptune score + synthesized SFX,
ducked under the ORIGINAL narration (unaltered) and loudness-normalised.
Everything here is generated from scratch (no samples, no third-party music)."""
import os
import json
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SR = 48000
DUR = 50.0
N = int(SR * DUR)
NARR = os.path.join(ROOT, 'Audio_Original', 'EP21_Narration.mp3')
rng = np.random.default_rng(21)

def tvec(d):
    return np.arange(int(d * SR)) / SR

def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)

def env_adsr(n, a=.005, d=.06, s=.6, r=.05):
    e = np.ones(n) * s
    A, D, R = int(a * SR), int(d * SR), int(r * SR)
    A = min(A, n); e[:A] = np.linspace(0, 1, A)
    D = min(D, n - A); e[A:A + D] = np.linspace(1, s, D)
    R = min(R, n); e[n - R:] *= np.linspace(1, 0, R)
    return e

def osc(kind, f, d, duty=.25):
    t = tvec(d)
    if np.isscalar(f):
        ph = f * t
    else:
        ph = np.cumsum(f) / SR
    ph = ph % 1
    if kind == 'sq':
        return np.where(ph < duty, 1.0, -1.0)
    if kind == 'tri':
        return 4 * np.abs(ph - .5) - 1
    if kind == 'saw':
        return 2 * ph - 1
    return np.sin(2 * np.pi * ph)

def noise(d):
    return rng.uniform(-1, 1, int(d * SR))

def lp(x, a):
    """one-pole low-pass, a in (0,1): smaller = darker"""
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a * (x[i] - acc)
        y[i] = acc
    return y

def lp_fast(x, cutoff):
    # FFT brick-ish low-pass for long buffers
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (fr / cutoff) ** 4)
    return np.fft.irfft(X, len(x))

def hp_fast(x, cutoff):
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 - 1 / (1 + (fr / cutoff) ** 4)
    return np.fft.irfft(X, len(x))

def add(buf, x, t0, gain=1.0, pan=0.0):
    i = int(t0 * SR)
    if i >= buf.shape[1] or i + len(x) <= 0:
        return
    j = min(buf.shape[1], i + len(x))
    seg = x[:j - i] * gain
    buf[0, i:j] += seg * np.sqrt(.5 * (1 - pan))
    buf[1, i:j] += seg * np.sqrt(.5 * (1 + pan))

# ---------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------
def pulse_note(n, d, duty=.25, vol=1, a=.004, dec=.08, s=.5, vib=0):
    f = midi(n)
    if vib:
        t = tvec(d)
        f = f * (1 + vib * np.sin(2 * np.pi * 6 * t) * np.clip(t * 4, 0, 1))
    return osc('sq', f, d, duty) * env_adsr(int(d * SR), a, dec, s, .03) * vol

def tri_note(n, d, vol=1):
    return osc('tri', midi(n), d) * env_adsr(int(d * SR), .003, .05, .8, .02) * vol

def kick(vol=1):
    d = .16
    t = tvec(d)
    f = 150 * np.exp(-t * 28) + 42
    return osc('sin', f, d) * np.exp(-t * 18) * vol

def snare(vol=1):
    d = .14
    t = tvec(d)
    return (noise(d) * .8 + osc('tri', 190, d) * .4) * np.exp(-t * 26) * vol

def hat(vol=1, d=.04):
    t = tvec(d)
    return hp_fast(noise(d), 6000) * np.exp(-t * 90) * vol

# ---------------------------------------------------------------------------
# SCORE
# ---------------------------------------------------------------------------
BPM = 148
B = 60 / BPM
S16 = B / 4

def section(buf, t0, t1, chords, arp_oct=0, arp_rate=S16, arp_duty=.25, arp_vol=.18, bass_vol=.32, bass_rate=B / 2,
            kick_on=(0,), snare_on=(), hats=True, hat_vol=.08, bars_per_chord=1, lead=None, lead_vol=.14, arp_pattern=(0, 1, 2, 3)):
    bar = 4 * B
    t = t0
    ci = 0
    while t < t1 - 1e-6:
        root, tones = chords[ci % len(chords)]
        cend = min(t + bar * bars_per_chord, t1)
        # arpeggio
        if arp_vol:
            k = 0
            tt = t
            while tt < cend - 1e-6:
                n = tones[arp_pattern[k % len(arp_pattern)] % len(tones)] + 12 * arp_oct
                add(buf, pulse_note(n, arp_rate * .9, arp_duty, arp_vol, dec=.05, s=.35), tt, pan=.25 if k % 2 else -.25)
                k += 1
                tt += arp_rate
        # bass
        if bass_vol:
            tt = t
            k = 0
            while tt < cend - 1e-6:
                n = root - 24 + (12 if (k % 2 and bass_rate < B) else 0)
                add(buf, tri_note(n, bass_rate * .85, bass_vol), tt)
                k += 1
                tt += bass_rate
        # drums
        tt = t
        beat = 0
        while tt < cend - 1e-6:
            if beat % 4 in kick_on:
                add(buf, kick(.55), tt)
            if beat % 4 in snare_on:
                add(buf, snare(.28), tt)
            if hats:
                add(buf, hat(hat_vol), tt + B / 2, pan=.4)
            beat += 1
            tt += B
        t = cend
        ci += 1
    if lead:
        for (st, n, d) in lead:
            if t0 <= st < t1:
                add(buf, pulse_note(n, d, .5, lead_vol, dec=.1, s=.6, vib=.006), st, pan=-.1)

C_ = 60
def ch(root, kind='M'):
    iv = {'M': (0, 4, 7, 12), 'm': (0, 3, 7, 12), 'sus': (0, 5, 7, 12), 'dim': (0, 3, 6, 12)}[kind]
    return (root, [root + i for i in iv])

def score():
    buf = np.zeros((2, N))
    # A  opening -- playful adventure (C major), immediate
    section(buf, 0.0, 4.95, [ch(60), ch(67), ch(69, 'm'), ch(65)], arp_vol=.15, bars_per_chord=.5, kick_on=(0, 2), snare_on=(),
            lead=[(0.0, 72, .2), (.2, 76, .2), (.4, 79, .4), (1.2, 77, .2), (1.4, 76, .2), (1.6, 74, .5), (2.55, 79, .15), (2.7, 84, .35)])
    # B  fabric maze -- curious, mysterious (A minor), triangle-ish arps
    section(buf, 4.95, 8.70, [ch(57, 'm'), ch(53), ch(50, 'm'), ch(52)], arp_rate=B / 2, arp_duty=.125, arp_vol=.13, bars_per_chord=.5,
            kick_on=(0,), hats=True, hat_vol=.05, arp_pattern=(0, 2, 1, 3, 2, 1))
    # C  monster in the shadows -- boss intro: drone + pulses
    d = 14.70 - 8.70
    t = tvec(d)
    drone = (osc('saw', midi(28), d) * .5 + osc('sq', midi(40) * 1.003, d, .5) * .25)
    drone = lp_fast(drone, 380) * np.clip(t / 1.2, 0, 1) * (.75 + .25 * np.sin(2 * np.pi * 1.2 * t)) * .35
    add(buf, drone, 8.70)
    for k, tt in enumerate(np.arange(8.76, 14.5, B * 2)):
        add(buf, kick(.5), tt)
        add(buf, pulse_note(40 + (1 if k % 4 == 3 else 0), B * 1.5, .5, .1, dec=.2, s=.2), tt)
    for st in (8.76, 11.9):
        for n in (52, 53, 58):
            add(buf, pulse_note(n, .5, .5, .07, dec=.3, s=.15), st)
    # boss hit for the reveal
    for n in (40, 47, 52, 55):
        add(buf, pulse_note(n, 1.0, .5, .09, dec=.5, s=.1), 14.72)
    add(buf, kick(.9), 14.72)
    # D  science segment -- light rhythm, narration-friendly (E minor)
    section(buf, 15.1, 24.36, [ch(64, 'm'), ch(60), ch(67), ch(62)], arp_vol=.08, arp_rate=B / 2, bass_vol=.2, bass_rate=B,
            kick_on=(0,), hats=True, hat_vol=.045, arp_duty=.125)
    # awkward silence 24.36-24.9 (nothing)
    # E  the charge -- short boss stab
    for n in (40, 46, 52):
        add(buf, pulse_note(n, .6, .5, .12, dec=.25, s=.25), 24.92)
    for k, tt in enumerate(np.arange(25.15, 26.40, S16)):
        add(buf, tri_note(40 + (12 if k % 2 else 0), S16 * .8, .3), tt)
        if k % 4 == 0:
            add(buf, kick(.55), tt)
    # F  chase -- fast arcade beat
    section(buf, 26.40, 30.62, [ch(64, 'm'), ch(60), ch(62), ch(59)], arp_oct=1, arp_vol=.12, bass_rate=S16 * 2, bars_per_chord=.5,
            kick_on=(0, 2), snare_on=(1, 3), hat_vol=.07,
            lead=[(26.4 + i * B, n, B * .9) for i, n in enumerate([76, 79, 83, 81, 79, 76, 74, 76, 79, 83, 86])], lead_vol=.1)
    # G  false victory -- brief triumphant cue under/after the line
    for i, n in enumerate([72, 76, 79, 84]):
        add(buf, pulse_note(n, .14 if i < 3 else .55, .5, .16, dec=.1, s=.6, vib=.008 if i == 3 else 0), 32.40 + i * .1)
    add(buf, tri_note(48, .7, .3), 32.40)
    section(buf, 30.62, 32.40, [ch(60), ch(65)], arp_vol=.06, bass_vol=.15, bass_rate=B, kick_on=(0,), hats=False, bars_per_chord=.5)
    # H  the roar -- music drops, low tension tremolo rising
    d = 37.0 - 33.3
    t = tvec(d)
    trem = osc('sq', midi(40) * (1 + t * .04), d, .5) * (np.sin(2 * np.pi * 12 * t) > 0) * .07 * np.clip(t / 2, .2, 1)
    add(buf, lp_fast(trem, 1500), 33.3)
    # I  vacuum disaster -- mechanical electronic tension
    for k, tt in enumerate(np.arange(37.55, 41.25, S16)):
        n = 38 + (12 if k % 4 == 2 else 0) + (1 if (k // 16) % 2 else 0)
        add(buf, pulse_note(n, S16 * .7, .5, .1, dec=.03, s=.4), tt)
        if k % 4 == 0:
            add(buf, kick(.5), tt)
        if k % 2:
            add(buf, hat(.06, .03), tt)
    for i, n in enumerate((62, 65, 68, 71)):
        add(buf, pulse_note(n, .45, .25, .06, dec=.2, s=.3), 38.8 + i * .55)
    # J  roommate ending -- awkward near-silence: two lonely bloops
    for st, n in ((42.62, 67), (43.05, 66)):
        add(buf, tri_note(n, .14, .18), st)
    # sting after the rent joke and a final comedic button
    for i, n in enumerate((60, 59)):
        add(buf, pulse_note(n, .18, .5, .12, dec=.1, s=.4), 46.48 + i * .2)
    for i, (n, dd) in enumerate(((67, .12), (66, .12), (65, .12), (64, .7))):
        add(buf, pulse_note(n, dd, .5, .16, dec=.15, s=.5, vib=.012 if i == 3 else 0), 48.78 + i * .13)
    add(buf, tri_note(36, .9, .35), 49.17)
    add(buf, kick(.4), 49.17)
    return buf

# ---------------------------------------------------------------------------
# SFX
# ---------------------------------------------------------------------------
def whoosh(d, f0=600, f1=2500, vol=.5):
    t = tvec(d)
    x = noise(d)
    out = np.zeros_like(x)
    # sweep a band-pass by blending two low-passes
    segs = 24
    L = len(x) // segs + 1
    for s in range(segs):
        u = s / segs
        fc = f0 * (f1 / f0) ** u
        a = 1 - np.exp(-2 * np.pi * fc / SR)
        part = x[s * L:(s + 1) * L]
        out[s * L:(s + 1) * L] = part
    out = lp_fast(out, f1) - lp_fast(out, f0 * .5)
    e = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.5
    return out * e * vol

def thump(vol=.8, f=90, d=.3):
    t = tvec(d)
    return (osc('sin', f * np.exp(-t * 6) + 30, d) * np.exp(-t * 12) + lp_fast(noise(d), 800) * np.exp(-t * 30) * .6) * vol

def splash(vol=.4):
    d = .45
    t = tvec(d)
    x = hp_fast(noise(d), 1800) * np.exp(-t * 9)
    drops = np.zeros_like(x)
    for k in range(6):
        st = rng.uniform(0, .3)
        f = rng.uniform(900, 2200)
        i = int(st * SR)
        dd = tvec(.05)
        drops[i:i + len(dd)] += osc('sin', f * (1 + dd * 12), .05) * np.exp(-dd * 70) * .5
    return (x * .6 + drops) * vol

def bonk(vol=.5):
    d = .25
    t = tvec(d)
    return (osc('tri', 320 * np.exp(-t * 3), d) * np.exp(-t * 18) + osc('sin', 520, d) * np.exp(-t * 30) * .4) * vol

def twang(vol=.4):
    d = .35
    t = tvec(d)
    return osc('tri', 220 * (1 + .3 * np.exp(-t * 12)) * (1 + .03 * np.sin(2 * np.pi * 18 * t)), d) * np.exp(-t * 9) * vol

def creak(d=.6, vol=.25):
    t = tvec(d)
    f = 70 + 30 * np.sin(2 * np.pi * 3 * t)
    x = osc('saw', f, d) * (np.sin(2 * np.pi * 25 * t) > .2)
    return lp_fast(x, 900) * vol * np.clip(t * 10, 0, 1) * np.clip((d - t) * 10, 0, 1)

def step(vol=.35):
    d = .12
    t = tvec(d)
    return (osc('sin', 70 * np.exp(-t * 10) + 35, d) * np.exp(-t * 25) + lp_fast(noise(d), 1500) * np.exp(-t * 50) * .3) * vol

def click(vol=.2, f=1600):
    d = .04
    t = tvec(d)
    return (hp_fast(noise(d), 1500) * .5 + osc('sin', f, d) * .5) * np.exp(-t * 120) * vol

def sparkle(vol=.12):
    d = .5
    out = np.zeros(int(d * SR))
    for k in range(5):
        x = pulse_note(84 + k * 3, .08, .25, 1, dec=.03, s=.3)
        i = int(k * .07 * SR)
        out[i:i + len(x)] += x
    return out * vol

def boom(vol=.9, d=1.6):
    t = tvec(d)
    return lp_fast(osc('sin', 45 * np.exp(-t * .8) + 22, d) + noise(d) * .3, 220) * np.exp(-t * 2.2) * vol

def shock_sting(vol=.25):
    d = .35
    t = tvec(d)
    return osc('sq', 880 * (1 + t * 2), d, .5) * np.exp(-t * 10) * vol

def slide(d=.6, vol=.3):
    t = tvec(d)
    return lp_fast(hp_fast(noise(d), 1200), 4000) * np.sin(np.pi * t / d) * vol

def poof(vol=.35):
    d = .35
    t = tvec(d)
    return lp_fast(noise(d), 1400) * np.exp(-t * 11) * vol

def squeak(vol=.18):
    d = .3
    t = tvec(d)
    return osc('sq', 600 + 900 * t / d, d, .3) * np.sin(np.pi * t / d) * vol

def rumble(t0, t1, vol=.6):
    d = t1 - t0
    t = tvec(d)
    x = lp_fast(noise(d), 120) * 6 + osc('saw', 38 + 10 * t / d, d) * .4 + osc('sq', 76 + 30 * t / d, d, .5) * .12
    x = lp_fast(x, 400)
    e = np.clip(t / 1.2, 0, 1) * (.75 + .25 * np.sin(2 * np.pi * 7 * t))
    return x * e * vol

def vacuum(t0, t1, vol=.55):
    d = t1 - t0
    t = tvec(d)
    spin = np.clip(t / 1.0, 0, 1)
    f = 90 + 260 * spin + 10 * np.sin(2 * np.pi * .8 * t)
    motor = osc('saw', f, d) * .35 + osc('sq', f * 2.01, d, .5) * .1
    motor = lp_fast(motor, 2400)
    air = lp_fast(hp_fast(noise(d), 400), 5000) * (.4 + .6 * spin)
    e = np.clip(t / .4, 0, 1) * np.clip((d - t) / .15, 0, 1)
    return (motor + air * .9) * e * vol

def sfx():
    buf = np.zeros((2, N))
    add(buf, whoosh(1.1, 400, 3000, .45), 0.0)
    add(buf, whoosh(.85, 1500, 4000, .22), 1.1, pan=.3)
    add(buf, splash(.35), 1.95)
    add(buf, thump(.55, 110, .3), 1.95)
    add(buf, thump(.7, 90, .35), 2.42)
    add(buf, splash(.4), 2.42)
    add(buf, sparkle(.1), 2.6)
    add(buf, click(.25, 900), 4.5)
    add(buf, click(.18, 700), 4.56)
    add(buf, whoosh(.5, 500, 1800, .15), 5.0)
    add(buf, bonk(.5), 6.15)
    add(buf, sparkle(.08), 6.2)
    add(buf, creak(.6, .25), 7.0)
    add(buf, twang(.4), 7.6)
    add(buf, whoosh(.3, 800, 3000, .25), 7.6)
    add(buf, boom(.8, 1.8), 8.76)
    for tt in np.arange(9.8, 11.6, .45):
        add(buf, step(.45), tt, pan=.4)
    add(buf, shock_sting(.22), 14.45)
    add(buf, boom(.6, 1.0), 14.72)
    for tt in np.arange(16.5, 17.4, .15):
        add(buf, step(.18), tt, pan=.3)
    for k in range(7):
        add(buf, click(.12, 1200 + 200 * (k % 2)), 17.5 + k * .55)
    add(buf, sparkle(.08), 19.75)
    add(buf, thump(.45, 70, .3), 24.95)
    for tt in np.arange(25.2, 26.4, .18):
        add(buf, step(.35), tt, pan=.3)
    add(buf, whoosh(.3, 900, 3500, .3), 25.9, pan=-.4)
    for tt in np.arange(26.4, 30.1, .2):
        add(buf, step(.22), tt, pan=.3)
    add(buf, whoosh(.2, 1200, 4000, .25), 26.65, pan=-.2)
    add(buf, thump(.8, 85, .4), 26.8)
    add(buf, slide(.65, .28), 27.6)
    add(buf, poof(.3), 28.5)
    add(buf, poof(.3), 29.15)
    add(buf, squeak(.15), 29.6)
    add(buf, thump(.95, 70, .5), 30.1)
    add(buf, rumble(33.38, 41.25, .55), 33.38)
    add(buf, shock_sting(.15), 35.9)
    add(buf, whoosh(.25, 300, 1500, .3), 37.0)
    add(buf, whoosh(.3, 300, 1500, .3), 37.25)
    add(buf, vacuum(37.55, 41.3, .55), 37.55)
    add(buf, whoosh(.3, 2000, 6000, .2), 38.55)
    add(buf, whoosh(.3, 600, 4000, .35), 41.22)
    add(buf, poof(.45), 41.78)
    add(buf, poof(.5), 41.93)
    add(buf, thump(.4, 80, .25), 41.93)
    add(buf, slide(.9, .08), 47.3)
    return buf

# ---------------------------------------------------------------------------
def load_narr():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', NARR, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    out = np.zeros(N)
    out[:min(N, len(x))] = x[:N]
    return out

def speech_env(x):
    win = int(.03 * SR)
    p = np.convolve(x ** 2, np.ones(win) / win, 'same')
    e = (np.sqrt(p) > 0.01).astype(float)
    # hold + smooth (attack 30 ms, release 300 ms)
    k = int(.25 * SR)
    e = np.convolve(e, np.ones(k) / k, 'same') > 0
    e = e.astype(float)
    sm = np.convolve(e, np.hanning(int(.12 * SR)) / np.hanning(int(.12 * SR)).sum(), 'same')
    return np.clip(sm, 0, 1)

def write_wav(path, buf):
    import wave
    b = np.clip(buf, -1, 1)
    if b.ndim == 1:
        b = np.stack([b, b])
    data = (b.T * 32767).astype('<i2').tobytes()
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data)

def main():
    stems = os.path.join(ROOT, 'Audio_Mix', 'stems')
    os.makedirs(stems, exist_ok=True)
    narr = load_narr()
    env = speech_env(narr)
    mus = score()
    fx = sfx()
    # normalise stems to sensible levels relative to narration peak
    npk = np.max(np.abs(narr)) + 1e-9
    mus *= (npk * .55) / (np.max(np.abs(mus)) + 1e-9)
    fx *= (npk * .75) / (np.max(np.abs(fx)) + 1e-9)
    # ducking: music -16 dB, sfx -11 dB under speech
    duck_m = 10 ** (-16 / 20)
    duck_f = 10 ** (-11 / 20)
    gm = 1 - env * (1 - duck_m)
    gf = 1 - env * (1 - duck_f)
    mus_d = mus * gm
    fx_d = fx * gf
    # fade tail
    fade = np.ones(N)
    fl = int(.35 * SR)
    fade[-fl:] = np.linspace(1, 0, fl)
    mix = (np.stack([narr, narr]) + mus_d + fx_d) * fade
    write_wav(os.path.join(stems, 'EP21_stem_narration_original.wav'), narr)
    write_wav(os.path.join(stems, 'EP21_stem_music_ducked.wav'), mus_d * fade)
    write_wav(os.path.join(stems, 'EP21_stem_sfx_ducked.wav'), fx_d * fade)
    write_wav(os.path.join(ROOT, 'Music', 'EP21_score_chiptune_dry.wav'), mus)
    write_wav(os.path.join(ROOT, 'Sound_Effects', 'EP21_sfx_track_dry.wav'), fx)
    pre = os.path.join(ROOT, 'Audio_Mix', 'EP21_mix_prenorm.wav')
    mixpk = np.max(np.abs(mix))
    write_wav(pre, mix / max(mixpk, 1) * .9)
    # two-pass loudnorm to -14 LUFS / -1 dBTP
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', pre, '-af', 'loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    js = json.loads(r[r.rindex('{'):r.rindex('}') + 1])
    out = os.path.join(ROOT, 'Audio_Mix', 'EP21_final_mix.wav')
    af = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true,aresample=48000")
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', pre, '-af', af, '-ar', '48000', out], check=True)
    print('mix written', out)

if __name__ == '__main__':
    main()
