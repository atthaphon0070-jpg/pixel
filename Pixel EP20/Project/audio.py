"""BioPixel EP.20 - original procedural chiptune score, sound effects and mix.
All music and SFX are synthesized here (no third-party audio)."""
import os, subprocess, json, math
import numpy as np
from scipy.signal import lfilter, butter
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SR = 44100
DUR = 55.6
N = int(SR * DUR)
BPM = 140
BEAT = 60 / BPM
rng = np.random.default_rng(2020)


def mf(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tt(d):
    return np.arange(int(d * SR)) / SR


def adsr(n, a=0.005, d=0.05, s=0.6, r=0.05):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    na = min(na, n); e[:na] = np.linspace(0, 1, na) if na else e[:na]
    nd = min(nd, n - na)
    if nd > 0:
        e[na:na + nd] = np.linspace(1, s, nd)
    nr = min(nr, n)
    if nr > 0:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def osc(kind, f, d, duty=0.5, vib=0.0, vibf=5.5, glide=None):
    t = tt(d)
    if glide is not None:
        fr = np.geomspace(f, glide, len(t))
    else:
        fr = np.full(len(t), f)
    if vib:
        fr = fr * (1 + vib * np.sin(2 * np.pi * vibf * t) * np.clip(t / 0.15, 0, 1))
    ph = np.cumsum(fr) / SR
    p = ph % 1.0
    if kind == 'sq':
        return np.where(p < duty, 1.0, -1.0) * 0.6
    if kind == 'tri':
        return (4 * np.abs(p - 0.5) - 1)
    if kind == 'sin':
        return np.sin(2 * np.pi * ph)
    if kind == 'saw':
        return (2 * p - 1) * 0.5


def lp(x, fc):
    b, a = butter(2, min(fc / (SR / 2), 0.99), 'low')
    return lfilter(b, a, x)


def hp(x, fc):
    b, a = butter(2, min(fc / (SR / 2), 0.99), 'high')
    return lfilter(b, a, x)


def bp(x, lo, hi):
    b, a = butter(2, [lo / (SR / 2), min(hi / (SR / 2), 0.99)], 'band')
    return lfilter(b, a, x)


def add(buf, t0, sig, g=1.0):
    i = int(t0 * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    if i < 0:
        sig = sig[-i:]
        i = 0
    n = min(len(sig), len(buf) - i)
    buf[i:i + n] += sig[:n] * g


def note(buf, t0, m, d, kind='sq', g=0.1, duty=0.5, a=0.005, dc=0.08, s=0.6, r=0.06, vib=0.0, glide=None, vibf=5.5):
    sig = osc(kind, mf(m), d, duty, vib, vibf, glide=mf(glide) if glide else None)
    add(buf, t0, sig * adsr(len(sig), a, dc, s, r), g)


def kick(buf, t0, g=0.5):
    t = tt(0.28)
    f = 50 + 120 * np.exp(-t * 30)
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11)
    add(buf, t0, sig, g)


def noise(d):
    return rng.uniform(-1, 1, int(d * SR))


def snare(buf, t0, g=0.25):
    n = bp(noise(0.18), 1200, 7000) * np.exp(-tt(0.18) * 22)
    tone = np.sin(2 * np.pi * 190 * tt(0.18)) * np.exp(-tt(0.18) * 30)
    add(buf, t0, n * 1.6 + tone * 0.5, g)


def hat(buf, t0, g=0.06, d=0.04):
    add(buf, t0, hp(noise(d), 7000) * np.exp(-tt(d) * 90), g * 2)


def shaker(buf, t0, g=0.05):
    n = bp(noise(0.07), 4000, 10000)
    e = np.sin(np.linspace(0, np.pi, len(n)))
    add(buf, t0, n * e, g * 2)


def tom(buf, t0, m=45, g=0.3):
    t = tt(0.35)
    f = mf(m) * (1 + 0.6 * np.exp(-t * 20))
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    add(buf, t0, sig, g)


def crash(buf, t0, g=0.15, d=1.4):
    add(buf, t0, hp(noise(d), 3000) * np.exp(-tt(d) * 3.2), g)


def boom(buf, t0, g=0.6, d=1.2):
    t = tt(d)
    f = 35 + 60 * np.exp(-t * 6)
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3)
    add(buf, t0, sig + lp(noise(d), 200) * np.exp(-t * 4) * 0.8, g)


def beats(t0, t1, sub=1):
    """grid times (aligned to global tempo) in [t0, t1)"""
    step = BEAT / sub
    k = math.ceil(t0 / step - 1e-9)
    out = []
    while k * step < t1 - 1e-9:
        out.append((k, k * step))
        k += 1
    return out


# =============================================================== MUSIC
def music():
    m = np.zeros(N)
    # A. opening: curious arpeggio + riser into the landing
    arp = [74, 77, 81, 84, 81, 77]
    for k, t in beats(0.0, 1.2, 4):
        note(m, t, arp[k % len(arp)], 0.1, 'sq', 0.07, duty=0.25)
    for k, t in beats(0.0, 1.2, 2):
        note(m, t, 50 if (k // 2) % 2 == 0 else 46, BEAT / 2, 'tri', 0.18)
    rz = noise(0.65); add(m, 0.6, hp(rz, 2000) * np.linspace(0, 1, len(rz)) ** 2, 0.12)
    kick(m, 1.25, 0.6); crash(m, 1.25, 0.12, 1.0)
    note(m, 1.32, 62, 0.48, 'sq', 0.07, duty=0.125, glide=86, s=1.0, r=0.02)
    # B. jungle: tribal toms, shaker, ostinato bass, soft pad, flute
    prog = [(38, [62, 65, 69]), (34, [58, 62, 65]), (36, [60, 64, 67]), (38, [62, 65, 69])]
    tom_pat = [1, 0, 0, 1, 0, 1, 0, 0]
    for k, t in beats(1.85, 14.05, 2):
        if tom_pat[k % 8]:
            tom(m, t, 43 if k % 8 == 0 else 48, 0.28)
        shaker(m, t, 0.035 if k % 2 else 0.05)
    for k, t in beats(1.85, 16.2, 1):
        bar = (k // 4) % 4
        root, ch = prog[bar]
        note(m, t, root if k % 2 == 0 else root + 7, BEAT * 0.9, 'tri', 0.2, r=0.05)
        if k % 4 == 0:
            for c in ch:
                note(m, t, c, BEAT * 4, 'sq', 0.018, duty=0.5, a=0.3, dc=0.2, s=0.8, r=0.4)
    flute = [(3.6, 69, 0.4), (4.05, 72, 0.4), (4.5, 74, 0.9), (5.6, 72, 0.3), (5.9, 69, 0.6),
             (8.0, 74, 0.3), (8.3, 77, 0.6), (11.0, 81, 0.3), (11.25, 79, 0.3)]
    for t, n, d in flute:
        note(m, t, n, d, 'tri', 0.09, a=0.03, vib=0.012, r=0.1)
    # comedic 'awkward' bassoon at "Oh. That's unfortunate."
    for t, n, d in ((14.3, 45, 0.25), (14.62, 44, 0.25), (16.0, 43, 0.3)):
        note(m, t, n, d, 'sq', 0.09, duty=0.3, r=0.08)
    # C. tension: drone + heartbeat
    dr = osc('sq', mf(26), 4.5, 0.5); add(m, 16.3, lp(dr, 300) * adsr(len(dr), 0.3, 0.1, 1, 0.3), 0.18)
    t, iv = 16.4, 0.62
    while t < 20.7:
        kick(m, t, 0.45); kick(m, t + 0.15, 0.25)
        t += iv; iv = max(0.32, iv * 0.94)
    trem = osc('sq', mf(81), 4.3, 0.25) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 12 * tt(4.3))))
    add(m, 16.4, trem * adsr(len(trem), 1.0, 0.1, 1, 0.3), 0.02)
    # D. monster emerges
    for i, t in enumerate(np.arange(20.8, 23.1, 0.4)):
        note(m, t, 38 + i, 0.38, 'saw', 0.25)
    for t in (21.0, 21.6):
        for n in (50, 51, 62):
            note(m, t, n, 0.35, 'sq', 0.06, r=0.2)
    note(m, 22.3, 93, 0.6, 'sin', 0.05, r=0.4)
    kick(m, 23.22, 0.7); boom(m, 23.22, 0.6); crash(m, 23.22, 0.12)
    # boss stinger at "A pubic louse!"
    for n in (50, 53, 56, 62, 26):
        note(m, 24.92, n, 1.1, 'sq' if n > 30 else 'tri', 0.06 if n > 30 else 0.3, r=0.6, s=0.7)
    kick(m, 24.92, 0.7); crash(m, 24.92, 0.16, 1.8)
    # E. boss groove
    riff = [38, 38, 41, 38, 39, 38, 36, 37]
    for k, t in beats(25.9, 30.1, 2):
        note(m, t, riff[k % 8], BEAT / 2 * 0.85, 'saw', 0.22)
        if k % 4 == 0:
            kick(m, t, 0.5)
        if k % 4 == 2:
            snare(m, t, 0.22)
        hat(m, t, 0.03)
    # scream tension
    for k, t in beats(30.15, 32.85, 4):
        note(m, t, 62 + (k % 2), BEAT / 4 * 0.8, 'sq', 0.035, duty=0.25)
    for k, t in beats(30.15, 32.85, 1):
        note(m, t, 38, BEAT * 0.9, 'saw', 0.2); kick(m, t, 0.35)
    # F. chase
    cprog = [38, 34, 36, 33]
    lead = [[74, 77, 81, 77], [70, 74, 77, 74], [72, 76, 79, 76], [69, 73, 76, 73]]
    for k, t in beats(32.85, 39.05, 4):
        bar = (k // 16) % 4
        if k % 2 == 0:
            r = cprog[bar]
            note(m, t, r if (k // 2) % 2 == 0 else r + 12, BEAT / 2 * 0.8, 'saw', 0.22)
        note(m, t, lead[bar][k % 4], BEAT / 4 * 0.8, 'sq', 0.035, duty=0.25)
        hat(m, t, 0.025 if k % 2 else 0.04)
        if k % 4 == 0:
            kick(m, t, 0.5)
        if k % 8 == 4:
            snare(m, t, 0.24)
    for t in (34.0, 34.85, 37.92):
        crash(m, t, 0.1, 0.8)
    # G. false victory jingle
    for i, n in enumerate((74, 78, 81, 86)):
        note(m, 39.2 + i * 0.11, n, 0.14 if i < 3 else 0.7, 'sq', 0.08, duty=0.25, r=0.3)
        note(m, 39.2 + i * 0.11, n - 12, 0.14 if i < 3 else 0.7, 'tri', 0.1, r=0.3)
    for n in (62, 66, 69):
        note(m, 39.7, n, 0.9, 'tri', 0.05, a=0.1, r=0.4)
    # H. the white wall: rumble + tension tremolo, hit at "It's a tissue!"
    rb = lp(noise(5.2), 120); add(m, 40.6, rb * np.linspace(0, 1, len(rb)) ** 1.5, 0.5)
    for n in (50, 51, 57):
        s = osc('sq', mf(n), 4.0, 0.5) * (0.6 + 0.4 * np.sin(2 * np.pi * 9 * tt(4.0)))
        add(m, 40.6, lp(s, 1500) * np.linspace(0, 1, len(s)) ** 2, 0.06)
    for n in (38, 50, 53, 56, 59):
        note(m, 44.5, n, 1.1, 'sq', 0.06 if n > 40 else 0.2, r=0.6)
    boom(m, 44.5, 0.7); crash(m, 44.5, 0.14)
    # I. tsunami: descending runs + 8th kicks
    for k, t in beats(45.72, 48.25, 4):
        note(m, t, 86 - (k % 24), BEAT / 4 * 0.9, 'sq', 0.04, duty=0.25)
    for k, t in beats(45.72, 48.25, 2):
        kick(m, t, 0.35); note(m, t, 38 - (k % 6), BEAT / 2 * 0.9, 'saw', 0.18)
    sw = noise(2.5); add(m, 45.7, bp(sw, 400, 3000) * np.sin(np.linspace(0, np.pi, len(sw))), 0.12)
    # J. slide-whistle fall
    sig = osc('sin', 1400, 1.6, vib=0.03, vibf=8, glide=300)
    add(m, 48.35, sig * adsr(len(sig), 0.05, 0.1, 1, 0.1), 0.09)
    # K. sad ending + comedic defeat sting
    note(m, 51.0, 38, 3.2, 'tri', 0.18, a=0.2, r=1.0, s=0.8)
    for t, n, d in ((51.3, 69, 0.8), (52.2, 65, 0.8), (53.1, 64, 0.6), (53.7, 62, 0.6)):
        note(m, t, n, d, 'tri', 0.06, a=0.05, vib=0.01, r=0.2)
    for i, (n, d) in enumerate(((58, 0.26), (57, 0.26), (56, 0.26), (55, 0.95))):
        t0 = 54.35 + i * 0.28
        note(m, t0, n, d, 'sq', 0.12, duty=0.35, a=0.02, vib=0.03 if i == 3 else 0.0, vibf=6, r=0.15)
        note(m, t0, n - 12, d, 'tri', 0.12, r=0.15)
    return m


# =============================================================== SFX
def whoosh(d, f0=300, f1=3000, g=1.0):
    n = noise(d)
    out = np.zeros_like(n)
    seg = 0.05
    k = int(seg * SR)
    for i in range(0, len(n), k):
        u = i / len(n)
        fc = f0 * (f1 / f0) ** u
        out[i:i + k] = bp(n[max(0, i - 2000):i + k], fc * 0.7, fc * 1.3)[-len(n[i:i + k]):]
    return out * np.sin(np.linspace(0, np.pi, len(n))) * g


def pop(f=900, d=0.08):
    t = tt(d)
    return np.sin(2 * np.pi * np.cumsum(f * (1 + 2 * np.exp(-t * 60))) / SR) * np.exp(-t * 40)


def clang():
    t = tt(1.4)
    out = np.zeros_like(t)
    for f, dcy in ((420, 3), (1130, 4), (1870, 5), (2730, 6), (3510, 8)):
        out += np.sin(2 * np.pi * f * t) * np.exp(-t * dcy)
    return out / 3 + hp(noise(1.4), 2000) * np.exp(-tt(1.4) * 25) * 0.5


def sfx():
    s = np.zeros(N)
    add(s, 0.0, whoosh(1.25, 500, 2500), 0.35)
    soft = lp(noise(0.25), 500) * np.exp(-tt(0.25) * 18); add(s, 1.25, soft, 0.9)
    add(s, 1.25, pop(300, 0.15), 0.4)
    add(s, 1.3, whoosh(0.55, 200, 5000), 0.5)
    add(s, 1.96, pop(700, 0.1), 0.5); add(s, 1.96, lp(noise(0.2), 900) * np.exp(-tt(0.2) * 15), 0.5)
    for t in (2.25, 2.55):
        add(s, t, pop(250, 0.1), 0.3)
    for t in np.arange(2.5, 3.0, 0.12):
        note(s, t, 96, 0.05, 'sin', 0.05)
    add(s, 6.3, pop(1500, 0.05), 0.2); add(s, 6.95, pop(1700, 0.05), 0.2)
    note(s, 7.58, 84, 0.08, 'sq', 0.05, duty=0.25); note(s, 7.66, 88, 0.12, 'sq', 0.05, duty=0.25)
    add(s, 8.65, pop(1100, 0.08), 0.35)
    for t in np.linspace(9.35, 10.7, 3):
        add(s, t, pop(600, 0.08), 0.3)
    for i, n in enumerate((84, 88, 91, 96)):
        note(s, 12.98 + i * 0.05, n, 0.12, 'sin', 0.06, r=0.08)
    # tremors and rumble
    rb = lp(noise(4.5), 90); add(s, 16.35, rb * np.clip(np.linspace(0.3, 1.2, len(rb)), 0, 1), 0.9)
    for t, g in ((16.42, 0.5), (17.02, 0.5), (17.70, 0.9), (18.30, 0.5)):
        boom(s, t, g, 0.6)
    for i, t in enumerate(np.arange(18.62, 19.6, 0.11)):
        add(s, t, pop(500 + 140 * (i % 5), 0.07), 0.28)
    for t in (16.7, 16.75, 16.8):
        add(s, t, pop(2000, 0.04), 0.12)
    # claws
    def click(t, g=0.4):
        add(s, t, hp(noise(0.03), 2500) * np.exp(-tt(0.03) * 120), g)
        add(s, t, pop(1800, 0.04), g * 0.4)
    for t in (21.0, 21.12, 21.6, 21.72, 26.6, 27.1, 27.55, 28.1):
        click(t, 0.35)
    note(s, 22.3, 100, 0.5, 'sin', 0.04, r=0.4)
    rb2 = lp(noise(2.2), 70); add(s, 20.8, rb2, 0.6)
    boom(s, 23.22, 0.9, 1.0)
    add(s, 23.18, whoosh(0.12, 400, 1200), 0.4)
    growl = lp(osc('saw', 55, 0.9, vib=0.08, vibf=11) + noise(0.9) * 0.3, 600) * adsr(int(0.9 * SR), 0.05, 0.1, 0.8, 0.3)
    add(s, 25.0, growl, 0.45)
    add(s, 30.2, whoosh(0.3, 300, 2000), 0.25)
    # chase
    for t in (33.85, 34.7):
        add(s, t, whoosh(0.3, 600, 3500), 0.45)
    for t in (34.0, 34.85, 37.92):
        click(t, 0.6); boom(s, t, 0.4, 0.4)
    add(s, 37.7, whoosh(0.25, 500, 3000), 0.45)
    slide = bp(noise(0.6), 800, 2500) * np.linspace(1, 0, int(0.6 * SR)); add(s, 35.42, slide, 0.25)
    # sticky stretching (rubbery creak), pop free
    stretch = osc('sq', 180, 1.0, 0.3, vib=0.15, vibf=7) ; add(s, 36.05, lp(stretch, 900) * adsr(int(SR), 0.05, 0.1, 0.7, 0.1), 0.12)
    boing = osc('sin', 200, 0.4, glide=600) * np.exp(-tt(0.4) * 5) * (1 + 0.5 * np.sin(2 * np.pi * 18 * tt(0.4)))
    add(s, 37.05, boing, 0.35); add(s, 37.05, pop(400, 0.1), 0.4)
    add(s, 38.25, whoosh(0.6, 300, 4000), 0.4)
    for i, n in enumerate((96, 100, 103)):
        note(s, 39.3 + i * 0.06, n, 0.1, 'sin', 0.04)
    # wind rush of the descending tissue
    wnd = noise(5.2)
    w2 = np.zeros_like(wnd)
    k = int(0.1 * SR)
    for i in range(0, len(wnd), k):
        fc = 300 + 1500 * (i / len(wnd)) + 300 * math.sin(i / SR * 3)
        w2[i:i + k] = bp(wnd[max(0, i - 3000):i + k], fc * 0.6, fc * 1.4)[-len(wnd[i:i + k]):]
    add(s, 40.6, w2 * np.linspace(0, 1, len(w2)) ** 1.3, 0.5)
    for t, g in ((41.5, 0.4), (42.5, 0.5), (43.7, 0.8)):
        boom(s, t, g, 0.7)
    # white tsunami sweep
    add(s, 45.7, whoosh(2.4, 150, 2500), 0.9)
    boom(s, 46.55, 0.6, 0.8)
    add(s, 47.45, whoosh(0.85, 3000, 300), 0.5)
    # throw + trash can
    add(s, 48.3, whoosh(0.3, 500, 2000), 0.35)
    add(s, 50.0, clang(), 0.5); boom(s, 50.0, 0.5, 0.5)
    add(s, 50.0, lp(noise(0.3), 800) * np.exp(-tt(0.3) * 12), 0.5)
    add(s, 51.0, lp(noise(0.2), 500) * np.exp(-tt(0.2) * 15), 0.4)
    # final bonk
    add(s, 54.47, pop(220, 0.18), 0.6); add(s, 54.47, lp(noise(0.15), 700) * np.exp(-tt(0.15) * 20), 0.5)
    for i in range(4):
        note(s, 54.6 + i * 0.09, 100 - i * 2, 0.07, 'sin', 0.03)
    return s


def read_narr():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(ROOT, 'Audio_Original', 'EP20_Narration.mp3'),
                          '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float64) / 32768
    out = np.zeros(N)
    out[:min(N, len(a))] = a[:N]
    return out


def write_wav(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def rms(x):
    return np.sqrt(np.mean(x ** 2) + 1e-12)


def main():
    narr = read_narr()
    mus = music()
    fx = sfx()
    # speech activity envelope for ducking
    a = np.abs(narr)
    k = int(0.02 * SR)
    env = np.convolve(a, np.ones(k) / k, 'same')
    gate = (env > 0.01).astype(float)
    # smooth: fast attack, slow release
    hold = np.convolve(gate, np.ones(int(0.25 * SR)), 'same') > 0
    sm = lfilter([0.0015], [1, -0.9985], hold.astype(float))
    sm = np.clip(sm, 0, 1)
    speech_rms = rms(narr[hold])
    mus = mus / rms(mus) * speech_rms * 10 ** (-10 / 20)
    duck = 1 - sm * (1 - 10 ** (-7 / 20))        # -7 dB under speech => ~-17 dB vs narration
    mus_d = mus * duck
    fx = fx / rms(fx) * speech_rms * 10 ** (-12 / 20)
    fx_d = fx * (1 - sm * (1 - 10 ** (-3 / 20)))
    mix = narr + mus_d + fx_d
    dur_check = {'music_vs_narration_during_speech_dB': float(20 * np.log10(rms(mus_d[hold]) / speech_rms))}
    od = os.path.join(ROOT, 'Audio_Mix')
    write_wav(os.path.join(ROOT, 'Music', 'EP20_music_original.wav'), mus * 0.9 / max(1, np.abs(mus).max()))
    write_wav(os.path.join(ROOT, 'Sound_Effects', 'EP20_sfx_original.wav'), fx * 0.9 / max(1, np.abs(fx).max()))
    peak = max(1.0, np.abs(mix).max() / 0.95)
    write_wav(os.path.join(od, 'stem_narration.wav'), narr / peak)
    write_wav(os.path.join(od, 'stem_music_ducked.wav'), mus_d / peak)
    write_wav(os.path.join(od, 'stem_sfx.wav'), fx_d / peak)
    write_wav(os.path.join(od, 'mix_premaster.wav'), mix / peak)
    json.dump(dur_check, open(os.path.join(od, 'mix_report.json'), 'w'), indent=1)
    print(dur_check)


if __name__ == '__main__':
    main()
