"""Original cinematic sci-fi chiptune score + sound design + mix for EP.18 (all synthesized, no samples)."""
import numpy as np, subprocess, os, sys
from timeline import VIDEO_DURATION

SR = 44100
N = int(VIDEO_DURATION * SR)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(18)


def buf():
    return np.zeros(N, np.float32)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(d):
    return np.arange(int(d * SR)) / SR


def env(n, a=0.005, d=0.1, s=0.6, r=0.05, dur=None):
    t = np.arange(n) / SR
    dur = dur or n / SR
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    rel = np.clip((dur - t) / max(r, 1e-4), 0, 1)
    return (e * rel).astype(np.float32)


def osc(kind, f, d, duty=0.5, vib=0.0, vibf=5.5, glide=None):
    t = tt(d)
    if glide is not None:
        fr = np.linspace(f, glide, len(t))
    else:
        fr = np.full(len(t), f)
    if vib:
        fr = fr * (1 + vib * np.sin(2 * np.pi * vibf * t))
    ph = np.cumsum(fr) / SR
    ph = ph % 1.0
    if kind == "sq":
        return np.where(ph < duty, 1.0, -1.0).astype(np.float32)
    if kind == "tri":
        return (4 * np.abs(ph - 0.5) - 1).astype(np.float32)
    if kind == "saw":
        return (2 * ph - 1).astype(np.float32)
    return np.sin(2 * np.pi * ph).astype(np.float32)


def add(b, t0, sig, g=1.0):
    i = int(t0 * SR)
    if i >= N or i + len(sig) <= 0:
        return
    s = sig
    if i < 0:
        s, i = s[-i:], 0
    j = min(N, i + len(s))
    b[i:j] += s[: j - i] * g


def note(b, t0, m, d, kind="sq", g=0.1, duty=0.5, a=0.004, dec=0.12, s=0.5, r=0.03, vib=0.0, glide=None, vibf=5.5):
    sig = osc(kind, mtof(m), d, duty, vib, vibf, glide=mtof(glide) if glide else None)
    add(b, t0, sig * env(len(sig), a, dec, s, r), g)


def noise(d):
    return rng.uniform(-1, 1, int(d * SR)).astype(np.float32)


def lp(x, a):
    """one-pole lowpass, a in (0,1): smaller = darker"""
    y = np.empty_like(x); acc = 0.0
    # vectorised via scipy-less IIR approximation
    from numpy.lib.stride_tricks import sliding_window_view  # noqa
    for i in range(len(x)):
        acc += a * (x[i] - acc); y[i] = acc
    return y


def lp_fast(x, k):
    """moving-average lowpass (k samples) - cheap"""
    c = np.cumsum(np.concatenate([[0], x]))
    y = (c[k:] - c[:-k]) / k
    return np.concatenate([y, np.zeros(k - 1)]).astype(np.float32)


def kick(b, t0, g=0.5):
    d = 0.18
    sig = osc("sin", 150, d, glide=45) * np.exp(-tt(d) * 22)
    add(b, t0, sig, g)


def snare(b, t0, g=0.25):
    d = 0.14
    sig = (noise(d) * 0.8 + osc("tri", 190, d) * 0.4) * np.exp(-tt(d) * 26)
    add(b, t0, sig, g)


def hat(b, t0, g=0.08):
    d = 0.04
    n = noise(d); n = n - lp_fast(n, 3)
    add(b, t0, n * np.exp(-tt(d) * 90), g)


# ------------------------------------------------------------------ MUSIC
def music():
    mu = buf()
    # A: peaceful ambience 0-1.94 (Am9 pad + soft arp)
    for m in (57, 60, 64, 67):
        note(mu, 0.0, m, 2.3, "tri", 0.05, a=0.02, dec=1.0, s=0.8, r=0.5)
    e8 = 60 / 144 / 2
    for i, m in enumerate([69, 72, 76, 79, 76, 72, 69, 72, 76]):
        note(mu, i * e8, m, e8 * 0.9, "sq", 0.025, duty=0.25, dec=0.08, s=0.2)
    # B: suspense 1.94-5.29 (drone, pulse bass, rising synth)
    note(mu, 1.94, 33, 3.35, "saw", 0.10, a=0.6, dec=2, s=1, r=0.2)
    note(mu, 1.94, 45, 3.35, "sq", 0.03, duty=0.12, a=1.5, dec=2, s=1, r=0.2)
    s16 = 60 / 144 / 4
    k = 0
    t = 1.94
    while t < 5.2:
        note(mu, t, 33 if k % 4 else 45, s16 * 0.8, "tri", 0.10 * (0.4 + 0.6 * (t - 1.94) / 3.3), dec=0.05, s=0.2)
        t += s16; k += 1
    note(mu, 2.3, 60, 2.9, "sin", 0.05, a=0.5, dec=3, s=1, r=0.1, glide=79, vib=0.006)
    # stab at 4.30 (object stops) and 5.29
    for tt0, ch in ((4.30, (45, 48, 52, 57)), (5.29, (45, 48, 51, 57))):
        for m in ch:
            note(mu, tt0, m, 0.9, "saw", 0.06, dec=0.25, s=0.0, r=0.3)
        add(mu, tt0, noise(0.3) * np.exp(-tt(0.3) * 14), 0.12)
    # C: horror tremolo 5.29-7.54 + heartbeat
    for m in (57, 60, 63):
        sig = osc("tri", mtof(m), 2.25) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 12 * tt(2.25))))
        add(mu, 5.29, sig * env(len(sig), 0.3, 2, 1, 0.1), 0.035)
    for tb in np.arange(5.4, 7.5, 0.6):
        kick(mu, tb, 0.35); kick(mu, tb + 0.18, 0.22)
    # D/E: action 7.54-15.25 at 150 bpm
    bpm = 150; bt = 60 / bpm; s16 = bt / 4
    prog = [(45, [69, 72, 76]), (41, [65, 69, 72]), (43, [67, 71, 74]), (40, [64, 68, 71])]
    t = 7.54; bar = 0
    while t < 15.25:
        root, ch = prog[bar % 4]
        for b_ in range(4):
            tb = t + b_ * bt
            if tb >= 15.25: break
            kick(mu, tb, 0.42)
            if b_ % 2 == 1: snare(mu, tb, 0.22)
            for h in range(2): hat(mu, tb + h * bt / 2, 0.06)
            for h in range(2):
                note(mu, tb + h * bt / 2, root + (12 if h else 0), bt / 2 * 0.8, "tri", 0.14, dec=0.08, s=0.5)
            for a_ in range(4):
                m = ch[(b_ * 4 + a_) % 3] + (12 if (a_ == 3 and bar % 2) else 0)
                if tb >= 12.99:  # abduction: rising chromatic intensity
                    m += int((tb - 12.99) / 0.5)
                note(mu, tb + a_ * s16, m, s16 * 0.85, "sq", 0.035, duty=0.25, dec=0.05, s=0.4)
        t += 4 * bt; bar += 1
    # lead hook in action
    for i, (m, d) in enumerate([(81, 0.4), (79, 0.2), (76, 0.2), (77, 0.4), (76, 0.4), (74, 0.6)]):
        pass
    # tension riser into capture
    note(mu, 13.0, 57, 2.25, "saw", 0.04, a=1.5, dec=3, s=1, r=0.1, glide=81)
    # inside tube 15.25-18.73: pulsing alarm-y minor ostinato (lighter)
    t = 15.25
    while t < 18.6:
        note(mu, t, 45, 0.18, "tri", 0.12, dec=0.08, s=0.3)
        note(mu, t + 0.2, 57, 0.15, "sq", 0.03, duty=0.25, dec=0.05, s=0.3)
        hat(mu, t + 0.1, 0.04)
        t += 0.4
    # F: masked giants 18.73-25.6 eerie pad + theremin
    for m in (46, 49, 53, 56):
        note(mu, 18.73, m, 7.0, "tri", 0.035, a=1.0, dec=3, s=0.9, r=1.0)
    for (t0, m, d) in [(19.0, 70, 1.2), (20.3, 73, 0.9), (21.3, 72, 1.4), (22.8, 68, 1.6), (24.5, 66, 1.1)]:
        note(mu, t0, m, d, "sin", 0.045, a=0.15, dec=1, s=0.9, r=0.3, vib=0.012)
    note(mu, 18.73, 34, 7.0, "sin", 0.12, a=1.0, dec=3, s=1, r=1.0)
    # comedic interruption: 'wah-wah' (25.70-26.20)
    note(mu, 25.70, 58, 0.22, "sq", 0.06, duty=0.3, dec=0.2, s=0.8, r=0.03, glide=57)
    note(mu, 25.93, 55, 0.30, "sq", 0.06, duty=0.3, dec=0.3, s=0.8, r=0.08, glide=52, vib=0.02)
    # H: silence 26.22-26.69, then I: bright riser into reveal
    for i, m in enumerate([48, 52, 55, 60, 64, 67, 72, 76, 79, 84]):
        note(mu, 26.75 + i * 0.19, m, 0.25, "sq", 0.035, duty=0.25, dec=0.1, s=0.3)
    # J/K: reveal in C major 28.75-37.28 (bright), softer from 32.92
    bt = 60 / 120
    prog = [(48, [60, 64, 67]), (43, [62, 67, 71]), (45, [60, 64, 69]), (41, [60, 65, 69])]
    t = 28.75; bar = 0
    mel = [76, 74, 72, 74, 76, 79, 77, 76, 74, 72, 71, 72, 74, 76, 72, 0]
    while t < 37.2:
        root, ch = prog[bar % 4]
        soft = 0.6 if t >= 32.92 else 1.0
        for m in ch:
            note(mu, t, m, 4 * bt * 0.95, "tri", 0.03 * soft, a=0.05, dec=1.0, s=0.7, r=0.2)
        for b_ in range(4):
            tb = t + b_ * bt
            if tb >= 37.2: break
            note(mu, tb, root, bt * 0.6, "tri", 0.12 * soft, dec=0.1, s=0.4)
            if t < 32.92:
                kick(mu, tb, 0.25) if b_ % 2 == 0 else snare(mu, tb, 0.12)
                hat(mu, tb + bt / 2, 0.04)
            for a_ in range(2):
                note(mu, tb + a_ * bt / 2, ch[(b_ * 2 + a_) % 3] + 12, bt / 2 * 0.7, "sq", 0.022 * soft, duty=0.125, dec=0.05, s=0.2)
            m = mel[(bar * 4 + b_) % 16]
            if m and t < 32.92:
                note(mu, tb, m, bt * 0.9, "sq", 0.03, duty=0.5, dec=0.2, s=0.6, vib=0.004)
        t += 4 * bt; bar += 1
    # L: golden egg 37.28-44.35 warm, emotional (F - C/E - Dm - Bb)
    bt = 60 / 96
    prog = [(41, [65, 69, 72]), (40, [64, 67, 72]), (38, [62, 65, 69]), (46, [62, 65, 70])]
    mel = [(77, 1.5), (76, 0.5), (74, 1), (72, 1), (74, 2), (72, 1), (69, 1), (70, 1.5), (72, 0.5), (74, 2)]
    t = 37.28; bar = 0
    while t < 44.3:
        root, ch = prog[bar % 4]
        for m in ch:
            note(mu, t, m, min(4 * bt, 44.35 - t), "tri", 0.035, a=0.2, dec=1.5, s=0.8, r=0.3)
        note(mu, t, root, min(4 * bt, 44.35 - t), "tri", 0.10, a=0.05, dec=1.0, s=0.7, r=0.2)
        for a_ in range(8):
            if t + a_ * bt / 2 < 44.3:
                note(mu, t + a_ * bt / 2, ch[a_ % 3] + 12, bt / 2 * 0.7, "sq", 0.016, duty=0.125, dec=0.1, s=0.2)
        t += 4 * bt; bar += 1
    t = 37.6
    for m, d in mel:
        if t > 43.9: break
        note(mu, t, m, d * bt * 0.95, "sq", 0.03, duty=0.5, a=0.02, dec=0.3, s=0.7, r=0.1, vib=0.006)
        t += d * bt
    # 'wait...' record stop feel at 41.41 (brief pitch drop on pad)
    note(mu, 41.41, 65, 0.35, "tri", 0.04, dec=0.3, s=0.5, glide=58)
    # M: comedic resolution 44.35-51.5 bouncy C major
    bt = 60 / 132
    t = 44.35; i = 0
    bass = [48, 55, 53, 55, 48, 55, 43, 55]
    while t < 51.45:
        if 47.58 <= t < 48.9:
            t += bt / 2; i += 1; continue
        note(mu, t, bass[i % 8], bt * 0.4, "tri", 0.11, dec=0.06, s=0.2)
        if i % 2 == 1:
            note(mu, t, [72, 76, 79, 76][(i // 2) % 4], bt * 0.3, "sq", 0.025, duty=0.25, dec=0.05, s=0.2)
        if i % 4 == 0: kick(mu, t, 0.18)
        if i % 4 == 2: snare(mu, t, 0.08)
        t += bt / 2; i += 1
    # UFO callback for comparison 47.58-48.9 (theremin wobble)
    note(mu, 47.58, 70, 1.25, "sin", 0.05, a=0.05, dec=1, s=0.9, r=0.2, vib=0.03, vibf=7)
    # final sting 51.55: ta-da
    for i, m in enumerate([67, 72, 76]):
        note(mu, 51.55 + i * 0.09, m, 0.12, "sq", 0.05, duty=0.25, dec=0.08, s=0.3)
    for m in (60, 64, 67, 72, 79):
        note(mu, 51.85, m, 1.6, "sq" if m > 70 else "tri", 0.045, duty=0.25, dec=0.6, s=0.25, r=0.6, vib=0.004)
    note(mu, 51.85, 36, 1.6, "tri", 0.14, dec=0.6, s=0.3, r=0.6)
    kick(mu, 51.85, 0.3)
    return mu


# ------------------------------------------------------------------ SFX
def whoosh(d, up=True, g=1.0):
    n = noise(d)
    lo = lp_fast(n, 24)
    hi = n - lp_fast(n, 4)
    f = np.linspace(0, 1, len(n)) if up else np.linspace(1, 0, len(n))
    sig = lo * (1 - f) + hi * f * 0.5
    e = np.sin(np.pi * np.linspace(0, 1, len(n))) ** 2
    return (sig * e * g).astype(np.float32)


def sfx():
    amb, fx_sci, fx_act, fx_char, fx_lab, fx_tr = buf(), buf(), buf(), buf(), buf(), buf()
    # microscopic fluid ambience 0-26.69 and calm field later
    n = lp_fast(noise(26.7), 60)
    lfo = 0.7 + 0.3 * np.sin(2 * np.pi * 0.25 * tt(26.7))
    fade = np.minimum(1, np.minimum(tt(26.7) / 0.05, (26.7 - tt(26.7)) / 0.3))
    add(amb, 0, n * lfo * fade, 0.9)
    for t0 in (0.3, 0.9, 1.5):  # bubbles
        add(amb, t0, osc("sin", 700, 0.06, glide=1400) * np.exp(-tt(0.06) * 50), 0.05)
    # lab ambience 28.75-37.28 (room tone + hum)
    d = 8.55
    room = lp_fast(noise(d), 30) * 0.5 + osc("sin", 60, d) * 0.03 + osc("sin", 120, d) * 0.015
    room *= np.minimum(1, np.minimum(tt(d) / 0.3, (d - tt(d)) / 0.4))
    add(fx_lab, 28.75, room, 0.6)
    # approaching object: rumble + electronic hum
    d = 3.4
    rum = lp_fast(noise(d), 200) * 6 + osc("sin", 38, d) * 0.4
    rum *= np.minimum(1, tt(d) / 1.8) * np.minimum(1, (d - tt(d)) / 0.6)
    add(fx_sci, 1.94, rum, 0.5)
    d = 2.6
    hum = (osc("sin", 110, d) + osc("sin", 111.7, d) + 0.5 * osc("sq", 55, d, duty=0.1)) * 0.3
    hum *= np.minimum(1, tt(d) / 0.4) * np.minimum(1, (d - tt(d)) / 0.3)
    add(fx_sci, 2.9, hum, 0.25)
    add(fx_sci, 4.30, osc("sin", 70, 0.5, glide=30) * np.exp(-tt(0.5) * 7), 0.6)  # arrival thud
    # horror sting / panic accents
    add(fx_char, 6.2, osc("sq", 900, 0.25, duty=0.25, glide=1800) * np.exp(-tt(0.25) * 9), 0.05)
    add(fx_char, 7.55, osc("sq", 600, 0.2, duty=0.5, glide=1200) * np.exp(-tt(0.2) * 10), 0.05)
    add(fx_act, 7.58, whoosh(0.4, True), 0.25)
    add(fx_char, 8.95, osc("sq", 1200, 0.08, duty=0.25) * np.exp(-tt(0.08) * 30), 0.04)  # double-take blip
    add(fx_act, 9.28, whoosh(0.5, False), 0.4)  # dash
    # chase dodges
    for tc in (10.15, 10.65, 11.05, 11.45, 11.95, 12.45):
        add(fx_act, tc - 0.2, whoosh(0.35, True), 0.25)
    add(fx_char, 11.03, osc("sq", 1500, 0.1, duty=0.25, glide=700) * np.exp(-tt(0.1) * 20), 0.04)
    # fictional energy field + suction
    d = 2.3
    fld = osc("sin", 220, d, vib=0.08, vibf=9) * 0.5 + osc("sq", 110, d, duty=0.08, vib=0.05, vibf=4.5) * 0.2
    fld *= np.minimum(1, tt(d) / 0.5) * np.minimum(1, (d - tt(d)) / 0.2)
    add(fx_sci, 12.99, fld, 0.12)
    d = 0.8
    suck = whoosh(d, False) + osc("sin", 900, d, glide=120) * 0.3 * np.exp(-tt(d) * 2)
    add(fx_sci, 14.45, suck, 0.45)
    # glass bonk + taps
    def glass(t0, g):
        d = 0.35
        s = (osc("sin", 2100, d) + 0.6 * osc("sin", 3170, d) + 0.3 * osc("sin", 5200, d)) * np.exp(-tt(d) * 14)
        add(fx_char, t0, s, g)
    glass(15.80, 0.07)
    k = 0
    while True:
        tb = 16.54 + (np.pi / 2 + k * np.pi) / 4.2
        if tb > 18.6: break
        glass(tb, 0.03); k += 1
    # giants: low breathing swells
    for t0 in (19.0, 21.0):
        d = 1.6
        br = lp_fast(noise(d), 80) * np.sin(np.pi * tt(d) / d) ** 2
        add(fx_sci, t0, br, 0.5)
    # 'but wait' ding
    add(fx_char, 26.28, (osc("sq", 1568, 0.25, duty=0.25) + osc("sq", 2093, 0.25, duty=0.25)) * np.exp(-tt(0.25) * 10), 0.03)
    # reverse crash zoom
    d = 2.0
    rz = whoosh(d, True) * np.linspace(0.3, 1, int(d * SR))
    add(fx_tr, 26.72, rz, 0.5)
    add(fx_tr, 28.72, osc("sin", 90, 0.4, glide=50) * np.exp(-tt(0.4) * 9), 0.35)
    # ICSI label pop
    add(fx_tr, 31.2, osc("sq", 880, 0.12, duty=0.25, glide=1760) * np.exp(-tt(0.12) * 18), 0.04)
    # injection: gentle glassy contact + soft release + shimmer
    add(fx_lab, 33.75, osc("sin", 2600, 0.12) * np.exp(-tt(0.12) * 30), 0.04)
    add(fx_lab, 34.72, osc("sin", 500, 0.15, glide=900) * np.exp(-tt(0.15) * 20), 0.05)
    def shimmer(t0, d, g, base=84):
        for i in range(10):
            note(fx_tr, t0 + i * d / 10, base + [0, 4, 7, 12, 16][i % 5], 0.3, "sin", g, dec=0.2, s=0.1, r=0.1)
    shimmer(35.45, 0.8, 0.02)
    shimmer(37.28, 1.2, 0.025)
    shimmer(43.78, 0.6, 0.03)
    # calendar page flip
    pf = noise(0.25); pf = (pf - lp_fast(pf, 5)) * np.exp(-tt(0.25) * 12)
    add(fx_tr, 44.55, pf, 0.25)
    shimmer(45.6, 0.6, 0.02, 88)
    add(fx_tr, 47.58, whoosh(0.35, True), 0.25)
    add(fx_tr, 49.23, whoosh(0.3, False), 0.2)
    for i, m in enumerate([88, 95]):  # coin 'shortcut unlocked'
        note(fx_tr, 49.32 + i * 0.07, m, 0.18 if i else 0.07, "sq", 0.03, duty=0.5, dec=0.15, s=0.3)
    return dict(ambience=amb, scifi_fx=fx_sci, action_fx=fx_act, character_fx=fx_char, lab_ambience=fx_lab, transition_fx=fx_tr)


def load_narration():
    src = os.path.join(ROOT, "Audio_Original", "EP18_Narration.mp3")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32).copy()
    out = buf(); out[: min(N, len(a))] = a[:N]
    return out


def envelope(x, att=0.02, rel=0.30):
    hop = 441
    rms = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, mode="same"))[::hop]
    e = np.zeros_like(rms); v = 0
    for i, r in enumerate(rms):
        k = 1 - np.exp(-0.01 / (att if r > v else rel))
        v += k * (r - v); e[i] = v
    return np.interp(np.arange(len(x)) / hop, np.arange(len(e)), e).astype(np.float32)


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", path],
                   input=x.astype(np.float32).tobytes(), check=True)


if __name__ == "__main__":
    narr = load_narration()
    mu = music()
    fx = sfx()
    e = envelope(narr)
    speech = np.clip(e / 0.03, 0, 1)
    duck_db = -15.0 * speech                    # music ~15 dB under narration during speech
    mu_d = mu * (10 ** (duck_db / 20)) * 1.35
    fx_d = {k: v * (10 ** ((-8.0 * speech) / 20)) * (2.0 if k in ("action_fx", "character_fx", "transition_fx") else 1.0) for k, v in fx.items()}
    stems = dict(narration=narr, music=mu_d, **fx_d)
    mix = sum(stems.values())
    peak = np.max(np.abs(mix))
    print("peak", peak)
    sd = os.path.join(ROOT, "Audio_Mix", "stems")
    os.makedirs(sd, exist_ok=True)
    for k, v in stems.items():
        write_wav(os.path.join(sd, f"EP18_stem_{k}.flac"), v)
    write_wav(os.path.join(ROOT, "Music", "EP18_Score_SciFi_Chiptune.flac"), mu * 0.75)
    write_wav(os.path.join(ROOT, "Audio_Mix", "EP18_premix.wav"), mix / max(1.0, peak))
    # per-frame mouth envelope for lip sync
    fe = envelope(narr, 0.01, 0.06)[:: SR // 30]
    np.save(os.path.join(ROOT, "Audio_Mix", "mouth_env.npy"), np.clip(fe / (np.percentile(fe[fe > 0.005], 90) + 1e-6), 0, 1))
