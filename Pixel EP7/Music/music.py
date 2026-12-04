"""Original chiptune / electronic score for Pixel EP7 (fully synthesised).

32 bars at ~134.97 BPM = exactly the 56.9 s picture length. Rendered into
a circular buffer so tails wrap to the start -> seamless musical loop.
Writes stems + a stereo mix (48 kHz, float WAV).
"""
import os
import sys
import numpy as np
import wave

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Animation"))
import timeline as TL

SR = 48000
N = int(round(TL.TOTAL * SR))
B = TL.BEAT
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1234)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def put(buf, start_s, sig):
    i0 = int(round(start_s * SR)) % N
    n = len(sig)
    end = i0 + n
    if end <= N:
        buf[i0:end] += sig
    else:
        k = N - i0
        buf[i0:] += sig[:k]
        rest = sig[k:]
        while len(rest):
            m = min(len(rest), N)
            buf[:m] += rest[:m]
            rest = rest[m:]


def env_adsr(n, a=0.003, d=0.08, s=0.5, r=0.05, hold=None):
    t = np.arange(n) / SR
    hold = hold if hold is not None else n / SR - r
    e = np.where(t < a, t / a, np.where(t < a + d, 1 - (1 - s) * (t - a) / d, s))
    e = np.where(t > hold, e * np.clip(1 - (t - hold) / r, 0, 1), e)
    return e


def osc(kind, f, n, duty=0.5, ph=0.0):
    t = np.arange(n) / SR
    if np.ndim(f):
        phase = np.cumsum(f) / SR + ph
    else:
        phase = f * t + ph
    p = phase % 1.0
    if kind == "sq":
        return np.where(p < duty, 1.0, -1.0)
    if kind == "tri":
        return 4 * np.abs(p - 0.5) - 1
    if kind == "saw":
        return 2 * p - 1
    return np.sin(2 * np.pi * phase)


def onepole_lp(x, fc):
    a = np.exp(-2 * np.pi * fc / SR)
    y = np.empty_like(x)
    acc = 0.0
    # vectorised via lfilter-like recursion in chunks
    from itertools import accumulate  # noqa
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


def fft_filter(x, lo=None, hi=None, gain_db=None, band=None):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.ones_like(f)
    if lo:
        g *= 1 / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        g *= 1 / np.sqrt(1 + (f / hi) ** 4)
    if band:
        f0, f1, db = band
        w = np.exp(-0.5 * (np.log(np.maximum(f, 1) / np.sqrt(f0 * f1)) / (np.log(f1 / f0) / 2)) ** 2)
        g *= 10 ** (db * w / 20)
    return np.fft.irfft(X * g, len(x))


# ------------------------------------------------------------ voices ----
def kick(vel=1.0):
    n = int(0.32 * SR)
    t = np.arange(n) / SR
    f = 48 + 110 * np.exp(-t * 28)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    click = rng.standard_normal(n) * np.exp(-t * 400) * 0.3
    return (s + click) * vel


def snare(vel=1.0):
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    nz = fft_filter(rng.standard_normal(n), lo=1200, hi=9000) * np.exp(-t * 18)
    tone = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30) * 0.6
    return (nz * 0.9 + tone) * vel


def hat(vel=1.0, open_=False):
    n = int((0.16 if open_ else 0.045) * SR)
    t = np.arange(n) / SR
    nz = fft_filter(rng.standard_normal(n), lo=7000) * np.exp(-t * (14 if open_ else 80))
    return nz * vel


def pluck(m, dur, kind="sq", duty=0.25, vel=1.0, decay=10.0, vib=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = mtof(m) * (1 + vib * 0.006 * np.sin(2 * np.pi * 6 * t) * np.clip(t * 4 - 0.4, 0, 1))
    s = osc(kind, f, n, duty) * np.exp(-t * decay)
    return s * env_adsr(n, 0.002, 0.02, 1.0, 0.02) * vel


def note(m, dur, kind="sq", duty=0.5, vel=1.0, a=0.005, d=0.1, s=0.6, r=0.06, vib=0.0, glide=None):
    n = int((dur + r) * SR)
    t = np.arange(n) / SR
    f0 = mtof(m)
    if glide is not None:
        f = mtof(glide) + (f0 - mtof(glide)) * np.clip(t / 0.05, 0, 1)
    else:
        f = np.full(n, f0)
    f = f * (1 + vib * 0.008 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t * 3 - 0.3, 0, 1))
    sig = osc(kind, f, n, duty)
    return sig * env_adsr(n, a, d, s, r, hold=dur) * vel


# ---------------------------------------------------------- harmony ----
CH = {"Am": (57, [57, 60, 64]), "F": (53, [53, 57, 60]), "G": (55, [55, 59, 62]), "E": (52, [52, 56, 59]),
      "C": (48, [48, 52, 55]), "Dm": (50, [50, 53, 57]), "Fmaj7": (53, [53, 57, 60, 64]), "Csus": (48, [48, 53, 55])}
PROG = ["Am", "F", "G", "E",          # 0-3   chili impact / crash zoom
        "Am", "F", "C", "G",          # 4-7   capsaicin discovery
        "Am", "F", "Dm", "E",         # 8-11  false fire alarm
        "Am", "F", "G", "E",          # 12-15 neural emergency
        "Am", "F", "C", "G", "Am", "Dm",   # 16-21 total chaos
        "F", "C", "F", "C", "Dm", "G",     # 22-27 milk rescue -> brighter
        "C", "F", "Am", "E"]               # 28-31 relief -> back to opening (loop)


def section_intensity(bar):
    if bar < 3:
        return 1.0
    if bar < 7:
        return 0.6
    if bar < 11:
        return 0.85
    if bar < 15:
        return 0.9
    if bar < 21:
        return 1.0
    if bar < 26:
        return 0.65
    if bar < 29:
        return 0.5
    return 0.8


def build():
    drums = np.zeros(N)
    bass = np.zeros(N)
    arp = np.zeros(N)
    lead = np.zeros(N)
    pad = np.zeros(N)
    fx = np.zeros(N)
    nbars = 32
    for bar in range(nbars):
        t0 = bar * 4 * B
        ch = PROG[bar]
        root, tones = CH[ch]
        I = section_intensity(bar)
        calm = 22 <= bar <= 28
        # ---- drums
        for k in range(4):
            tb = t0 + k * B
            if calm:
                if k in (0, 2):
                    put(drums, tb, kick(0.75))
                if k in (1, 3):
                    put(drums, tb, snare(0.35))
            else:
                put(drums, tb, kick(1.0 if k in (0, 2) else 0.8))
                if k in (1, 3):
                    put(drums, tb, snare(0.8 * I + 0.1))
                if I >= 0.9 and k == 3:
                    put(drums, tb + B * 0.75, kick(0.55))
            for h in range(4 if I >= 0.85 else 2):
                put(drums, tb + h * B / (4 if I >= 0.85 else 2), hat(0.25 + 0.15 * (h % 2 == 0), open_=(h == 2 and calm)))
        if bar in (10, 15, 20) or bar == 31:      # fills (bar 31 fill leads into bar 0)
            for k in range(8):
                put(drums, t0 + 3 * B + k * B / 8, snare(0.25 + 0.06 * k))
        # ---- bass (8ths, octave bounce)
        for k in range(8):
            m = root - 12 + (12 if k % 2 else 0)
            if calm and k % 2:
                continue
            put(bass, t0 + k * B / 2, note(m, B / 2 * 0.85, "tri" if calm else "sq", duty=0.5 if calm else 0.25,
                                           vel=0.9, a=0.003, d=0.12, s=0.55, r=0.03))
        # ---- arpeggio (16ths) / calm 8ths
        step = B / 4 if not calm else B / 2
        cnt = 16 if not calm else 8
        seq = tones + [tones[1] + 12, tones[2]] if len(tones) == 3 else tones
        for k in range(cnt):
            m = seq[k % len(seq)] + 12 + (12 if (k // len(seq)) % 2 and I > 0.8 else 0)
            put(arp, t0 + k * step, pluck(m, step * 0.95, "sq", 0.125 if not calm else 0.5, 0.55, decay=14 if not calm else 6))
        # ---- pad (soft) for discovery + calm sections
        if 4 <= bar < 8 or calm or bar >= 29:
            for m in tones:
                for det in (-0.07, 0.07):
                    p = note(m + det, 4 * B, "saw", vel=0.12, a=0.25, d=0.4, s=0.8, r=0.4)
                    put(pad, t0, p)
    pad = fft_filter(pad, hi=1600)

    # ---- lead motifs
    # opening motif (A minor pentatonic riff) bars 0-3 and the loop return bars 30-31
    motif = [(0, .5, 76), (.5, .5, 79), (1, .5, 81), (1.5, .5, 84), (2, 1, 81), (3, .5, 79), (3.5, .5, 76),
             (4, .5, 74), (4.5, .5, 76), (5, 1, 77), (6, 1, 76), (7, .5, 74), (7.5, .5, 71)]
    motif2 = [(0, .5, 76), (.5, .5, 79), (1, .5, 81), (1.5, .5, 84), (2, 1, 86), (3, 1, 83),
              (4, .5, 80), (4.5, .5, 83), (5, .5, 86), (5.5, .5, 88), (6, 2, 83)]

    def play(seq, bar0, vel=0.5, kind="sq", duty=0.5, oct_=0):
        for (b_, d_, m) in seq:
            put(lead, (bar0 * 4 + b_) * B, note(m + oct_, d_ * B * 0.9, kind, duty, vel, vib=1.0))
    play(motif, 0)
    play(motif2, 2)
    play(motif, 30, vel=0.45)
    play([(0, .5, 76), (.5, .5, 79), (1, .5, 81), (1.5, .5, 84), (2, 1, 83), (3, .5, 80), (3.5, .5, 83)], 31, 0.45)
    # discovery: playful sparse plinks (molecule notes)
    for bar in range(4, 8):
        root, tones = CH[PROG[bar]]
        for k, off in enumerate((0.0, 1.5, 2.5, 3.25)):
            put(lead, (bar * 4 + off) * B, pluck(tones[k % 3] + 24, 0.25, "tri", vel=0.5, decay=9))
    # alarm motif (two-tone, restrained) bars 9.5-11
    for k in range(10):
        m = 81 if k % 2 == 0 else 76
        put(lead, TL.T_ALARM + k * B / 2, note(m, B / 2 * 0.8, "sq", 0.5, 0.28, a=0.002, d=0.05, s=0.8, r=0.02))
    # rising arp in alarm bars
    for k in range(32):
        put(arp, 8 * 4 * B + k * B / 2 * 0.5 + 6 * B, pluck(57 + (k % 12) + 12, 0.1, "sq", 0.25, 0.25, decay=20))
    # chaos lead: syncopated hook bars 16-21
    hook = [(0, .5, 81), (.75, .25, 81), (1, .5, 84), (1.5, .5, 81), (2, .5, 79), (2.5, .5, 76), (3, 1, 77)]
    for bar in range(16, 21):
        sh = {"Am": 0, "F": -4, "C": -9 + 12, "G": -2, "Dm": -7}.get(PROG[bar], 0)
        play([(b_, d_, m + sh) for (b_, d_, m) in hook], bar, vel=0.42, duty=0.25)
    # milk rescue: bright major melody bars 22-27
    sweet = [(0, 1, 72), (1, .5, 76), (1.5, .5, 79), (2, 1.5, 81), (3.5, .5, 79)]
    for bar in range(22, 28):
        root, tones = CH[PROG[bar]]
        play([(b_, d_, m + (tones[0] - 48) if PROG[bar] != "C" else m) for (b_, d_, m) in sweet], bar, vel=0.32, kind="tri")
    # relief bars 28-29: gentle bells
    for k in range(8):
        put(lead, (28 * 4 + k) * B, pluck([84, 79, 76, 79, 81, 77, 72, 77][k], 0.6, "sin", vel=0.4, decay=4))

    # ---- musical fx: crash zoom riser + impacts (part of score)
    n = int(1.3 * SR)
    t = np.arange(n) / SR
    riser = osc("saw", 220 * 2 ** (t * 2.2), n) * (t / 1.3) ** 2 * 0.25
    put(fx, TL.T_ZOOM, fft_filter(riser, lo=300, hi=6000))
    for tt, v in ((TL.T_BITE, 1.0), (TL.T_REACT, 1.0), (TL.T_ALARM, 0.9), (TL.T_MILK_MICRO, 0.6)):
        put(fx, tt, kick(v) * 1.2)

    stems = dict(drums=drums, bass=fft_filter(bass, hi=2400), arp=fft_filter(arp, lo=200, hi=7000),
                 lead=fft_filter(lead, hi=8000), pad=pad, fx=fx)
    return stems


def write_wav(path, x, sr=SR):
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    pk = np.max(np.abs(x))
    if pk > 0.999:
        x = x / pk * 0.999
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def pan(x, p):
    return np.stack([x * np.sqrt((1 - p) / 2), x * np.sqrt((1 + p) / 2)], 1)


def mixdown(st):
    mix = (pan(st["drums"], 0) * 0.55 + pan(st["bass"], 0) * 0.32 + pan(st["arp"], -0.35) * 0.16 +
           pan(st["lead"], 0.25) * 0.2 + pan(st["pad"], 0.1) * 0.35 + pan(st["fx"], 0) * 0.35)
    # widen arp with a short delay on the right
    d = int(0.011 * SR)
    mix[:, 1] += np.roll(st["arp"], d) * 0.06
    return mix


if __name__ == "__main__":
    st = build()
    os.makedirs(os.path.join(OUT, "stems"), exist_ok=True)
    peak = 0
    for k, v in st.items():
        write_wav(os.path.join(OUT, "stems", f"music_{k}.wav"), v / (np.max(np.abs(v)) + 1e-9) * 0.9)
    mix = mixdown(st)
    np.save(os.path.join(OUT, "music_mix.npy"), mix.astype(np.float32))
    write_wav(os.path.join(OUT, "ep7_music_loop.wav"), mix / np.max(np.abs(mix)) * 0.89)
    print("music ok", mix.shape, TL.BPM)
