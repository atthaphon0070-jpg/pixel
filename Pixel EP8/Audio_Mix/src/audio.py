"""Pixel EP8 audio: original chiptune score, synthesized SFX, narration mix.

Outputs (48 kHz):
  Music/EP08_music_loop.wav               full undducked score (seamless 32-bar loop)
  Sound_Effects/EP08_sfx.wav              SFX bus (comedy + neural + transitions)
  Blood_Flow/EP08_bloodflow_ambience.wav  ambience bus
  Audio_Mix/EP08_narration.wav            original narration placed on the timeline
  Audio_Mix/EP08_premaster.wav            ducked mix before loudness normalisation
"""
import os
import sys
import subprocess
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy import signal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "Animation", "src"))
from timeline import ROOT, DURATION, BEAT, BAR, NARRATION, SCENES  # noqa: E402

SR = 48000
N = int(round(DURATION * SR))
BS = int(round(BEAT * SR))           # samples per beat (21750)
rng = np.random.default_rng(1)


def t_(n):
    return np.arange(n) / SR


def env(n, a=0.002, d=0.1, s=0.0, r=0.05, hold=None):
    """Simple AD(S)R envelope over n samples."""
    e = np.ones(n)
    na = max(1, int(a * SR))
    e[:na] = np.linspace(0, 1, na)
    rest = np.arange(n - na) / SR
    e[na:] = s + (1 - s) * np.exp(-rest / max(d, 1e-4))
    nr = min(n, int(r * SR))
    e[n - nr:] *= np.linspace(1, 0, nr)
    return e


def pulse(freq, n, duty=0.5):
    ph = np.cumsum(np.full(n, freq) if np.isscalar(freq) else freq) / SR
    return np.where((ph % 1.0) < duty, 1.0, -1.0)


def tri(freq, n):
    ph = np.cumsum(np.full(n, freq) if np.isscalar(freq) else freq) / SR
    return 4 * np.abs((ph % 1.0) - 0.5) - 1


def saw(freq, n):
    ph = np.cumsum(np.full(n, freq) if np.isscalar(freq) else freq) / SR
    return 2 * (ph % 1.0) - 1


def lp(x, fc, order=2):
    b, a = signal.butter(order, min(fc, SR * 0.45) / (SR / 2), "low")
    return signal.lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = signal.butter(order, fc / (SR / 2), "high")
    return signal.lfilter(b, a, x)


def bp(x, f1, f2, order=2):
    b, a = signal.butter(order, [f1 / (SR / 2), f2 / (SR / 2)], "band")
    return signal.lfilter(b, a, x)


def peaking(x, f0, gain_db, q=0.9):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    al = np.sin(w0) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w0), 1 - al * A]
    a = [1 + al / A, -2 * np.cos(w0), 1 - al / A]
    return signal.lfilter(b, a, x)


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(buf, x, pos, gain=1.0, wrap=True):
    """Add x into buf at sample pos; wrap the tail to the start (seamless loop)."""
    pos = int(pos) % len(buf)
    n = len(x)
    end = pos + n
    if end <= len(buf):
        buf[pos:end] += x * gain
    else:
        k = len(buf) - pos
        buf[pos:] += x[:k] * gain
        if wrap:
            buf[:n - k] += x[k:] * gain


# ------------------------------------------------------------------ instruments
def kick():
    n = int(0.32 * SR)
    f = 48 + 110 * np.exp(-t_(n) / 0.035)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.13)
    click = hp(rng.standard_normal(n), 3000) * env(n, 0.0005, 0.004) * 0.3
    return np.tanh((x + click) * 1.6) * 0.9


def snare():
    n = int(0.22 * SR)
    nz = bp(rng.standard_normal(n), 1200, 7000) * env(n, 0.001, 0.07)
    tone = np.sin(2 * np.pi * 190 * t_(n)) * env(n, 0.001, 0.04)
    return (nz * 0.8 + tone * 0.5)


def hat(open_=False):
    n = int((0.16 if open_ else 0.05) * SR)
    return hp(rng.standard_normal(n), 7500) * env(n, 0.0005, 0.06 if open_ else 0.014) * 0.35


def bass_note(m, dur, bright=0.5):
    n = int(dur * SR)
    f = mtof(m)
    x = tri(f, n) * 0.8 + pulse(f, n, 0.25) * 0.35 * bright
    x = lp(x, 500 + 1600 * bright)
    return x * env(n, 0.003, 0.18, 0.55, 0.03)


def arp_note(m, dur, duty=0.25, cutoff=5000):
    n = int(dur * SR)
    x = pulse(mtof(m), n, duty)
    x = lp(x, cutoff)
    return x * env(n, 0.002, 0.07, 0.2, 0.02)


def lead_note(m, dur, vib=True):
    n = int(dur * SR)
    f = mtof(m) * (1 + (0.006 * np.sin(2 * np.pi * 5.5 * t_(n)) * np.clip(t_(n) / 0.15, 0, 1) if vib else 0))
    x = pulse(f, n, 0.5) * 0.6 + pulse(f * 2.003, n, 0.25) * 0.15
    x = lp(x, 4200)
    return x * env(n, 0.004, 0.25, 0.6, 0.04)


def pad_chord(ms, dur):
    n = int(dur * SR)
    x = np.zeros(n)
    for m in ms:
        for det in (-0.07, 0.07):
            x += saw(mtof(m + det), n)
    x = lp(x / (len(ms) * 2), 1300)
    a = np.clip(t_(n) / 0.25, 0, 1) * np.clip((dur - t_(n)) / 0.3, 0, 1)
    return x * a


def bell(m, dur=1.2):
    n = int(dur * SR)
    tt = t_(n)
    f = mtof(m)
    x = np.sin(2 * np.pi * f * tt + 1.6 * np.sin(2 * np.pi * f * 3.5 * tt) * np.exp(-tt / 0.3))
    return x * env(n, 0.002, 0.45)


# ------------------------------------------------------------------ score
# A minor progression: Am  F  C  G   (i  VI  III  VII), one chord per bar
PROG = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]
# Original lead motif (two bars, 16th grid: (step, midi, length_in_16ths))
MOTIF = [(0, 76, 2), (2, 79, 2), (4, 81, 3), (8, 79, 1), (9, 76, 1), (10, 74, 2), (12, 76, 4),
         (16, 72, 2), (18, 74, 2), (20, 76, 3), (24, 74, 2), (26, 71, 2), (28, 69, 4)]
RUSH_LEAD = [(0, 81, 1), (1, 79, 1), (2, 76, 2), (4, 81, 2), (6, 84, 2), (8, 83, 3), (11, 81, 1),
             (12, 79, 2), (14, 76, 2), (16, 77, 2), (18, 81, 2), (20, 84, 4), (24, 83, 2), (26, 79, 2),
             (28, 81, 4)]


def section(bar):
    if bar < 3:
        return "hook"
    if bar < 6:
        return "neural"
    if bar < 10:
        return "gates"
    if bar < 17:
        return "rush"
    if bar < 22:
        return "expand"
    if bar < 27:
        return "calm"
    return "return"


def build_music():
    stems = {k: np.zeros(N) for k in ("drums", "bass", "arp", "lead", "pad")}
    K, S = kick(), snare()
    H, HO = hat(), hat(True)
    s16 = BS / 4
    for bar in range(32):
        sec = section(bar)
        root, chord = PROG[bar % 4]
        b0 = bar * 4 * BS
        # ---- drums
        for beat in range(4):
            pos = b0 + beat * BS
            if sec == "calm":
                if beat in (0, 2):
                    add(stems["drums"], K, pos, 0.7)
                if beat == 2:
                    add(stems["drums"], S, pos, 0.25)
            else:
                add(stems["drums"], K, pos, 0.95 if sec in ("rush", "expand") else 0.8)
                if beat in (1, 3) and sec in ("rush", "expand", "return", "hook") or (sec == "gates" and bar >= 8 and beat in (1, 3)):
                    add(stems["drums"], S, pos, 0.55 if sec == "rush" else 0.4)
        for st in range(16):
            pos = b0 + st * s16
            if sec == "rush" or sec == "expand":
                add(stems["drums"], HO if st % 4 == 2 else H, pos, 0.6 if st % 2 == 0 else 0.4)
            elif sec in ("hook", "return", "neural", "gates"):
                if st % 2 == 0:
                    add(stems["drums"], HO if st % 8 == 4 else H, pos, 0.45)
            elif sec == "calm" and st % 4 == 2:
                add(stems["drums"], H, pos, 0.3)
        # rush fill on last bar before the rush, and before expansion
        if bar in (9, 16):
            for st in range(12, 16):
                add(stems["drums"], S, b0 + st * s16, 0.25 + 0.08 * (st - 12))
        # ---- bass (bouncy 8ths with octave jumps)
        for e8 in range(8):
            pos = b0 + e8 * 2 * s16
            if sec == "calm":
                if e8 in (0, 3, 4):
                    add(stems["bass"], bass_note(root - 12, BEAT * 1.2, 0.2), pos, 0.6)
                continue
            m = root - 12 + (12 if e8 % 2 == 1 and sec in ("rush", "expand", "return", "hook") else 0)
            if sec == "neural" and e8 % 2 == 1:
                m = root - 12 + 7
            add(stems["bass"], bass_note(m, BEAT * 0.45, 0.8 if sec == "rush" else 0.5), pos, 0.7)
        # ---- arpeggio (16ths)
        if sec != "calm" or True:
            up = {"hook": 0, "neural": 12 * (bar - 3) // 3 + 12, "gates": 12, "rush": 12, "expand": 12,
                  "calm": 0, "return": 0}[sec]
            pattern = [0, 1, 2, 1, 0, 2, 1, 2] if sec != "neural" else [0, 1, 2, 3, 2, 1, 2, 3]
            notes = chord + [chord[0] + 12]
            for st in range(16):
                if sec == "calm" and st % 2 == 1:
                    continue
                m = notes[pattern[st % 8]] + up
                cutoff = 2500 + 4000 * ((bar - 6) / 4 if sec == "gates" else 1.0 if sec != "calm" else 0.2)
                g = 0.32 if sec != "calm" else 0.22
                if sec == "neural":
                    g *= 0.6 + 0.4 * (st / 16)
                add(stems["arp"], arp_note(m, s16 / SR * 0.9, 0.25 if sec != "calm" else 0.5, cutoff), b0 + st * s16, g)
        # ---- lead
        if sec in ("hook", "return"):
            ph = (bar - (0 if sec == "hook" else 27)) % 2
            for st, m, ln in MOTIF:
                if (st >= 16) == (ph == 1):
                    add(stems["lead"], lead_note(m, ln * s16 / SR * 0.95), b0 + (st % 16) * s16, 0.32)
        if sec == "rush" and bar >= 11:
            ph = (bar - 11) % 2
            for st, m, ln in RUSH_LEAD:
                if (st >= 16) == (ph == 1):
                    add(stems["lead"], lead_note(m, ln * s16 / SR * 0.95), b0 + (st % 16) * s16, 0.34)
        if sec == "expand":
            for st, m in ((0, chord[2] + 24), (6, chord[1] + 24), (12, chord[2] + 24 + (bar - 17))):
                add(stems["lead"], lead_note(m, 3 * s16 / SR), b0 + st * s16, 0.25)
        # ---- pads
        if sec in ("calm", "gates", "expand", "return") or sec == "neural":
            gain = {"calm": 0.5, "gates": 0.22, "expand": 0.2, "return": 0.18, "neural": 0.16}[sec]
            add(stems["pad"], pad_chord([m + 12 for m in chord], BAR), b0, gain)
    # gates: filter sweep riser in bar 9; expansion riser bars 20-21
    for b_start, nb in ((8.5, 1.5), (20, 2)):
        n = int(nb * BAR * SR)
        nz = rng.standard_normal(n)
        sweep = np.zeros(n)
        fcs = np.geomspace(300, 9000, 40)
        segl = n // 40
        for i, fc in enumerate(fcs):
            seg_ = nz[i * segl:(i + 1) * segl]
            sweep[i * segl:(i + 1) * segl] = bp(seg_, fc * 0.7, min(fc * 1.3, 20000))
        sweep *= np.linspace(0, 1, n) ** 2 * 0.25
        add(stems["pad"], sweep, b_start * BAR * SR, 1.0)
    return stems


# ------------------------------------------------------------------ SFX
def sfx_zap(dur=0.35, f0=300, f1=1600):
    n = int(dur * SR)
    tt = t_(n)
    f = f0 * (f1 / f0) ** (tt / dur)
    x = pulse(f, n, 0.3) * 0.4 + np.sin(2 * np.pi * np.cumsum(f * 2) / SR) * 0.4
    x = np.round(x * 6) / 6                      # bit-crush sparkle
    return lp(x, 6000) * env(n, 0.003, dur * 0.4)


def sfx_whoosh(dur=0.45, f0=400, f1=4000, rev=False):
    n = int(dur * SR)
    nz = rng.standard_normal(n)
    out = np.zeros(n)
    k = 30
    for i in range(k):
        a, b = i * n // k, (i + 1) * n // k
        fc = f0 * (f1 / f0) ** (i / k)
        out[a:b] = bp(nz[a:b], fc * 0.6, min(fc * 1.6, 20000))
    e = np.sin(np.pi * np.linspace(0, 1, n)) ** 2
    if rev:
        e = np.linspace(0, 1, n) ** 2 * np.clip((1 - np.linspace(0, 1, n)) * 12, 0, 1)
    return out * e * 1.2


def sfx_boing(f0=420, dur=0.3):
    n = int(dur * SR)
    tt = t_(n)
    f = f0 * (1 + 0.5 * np.exp(-tt / 0.04)) * (1 + 0.08 * np.sin(2 * np.pi * 18 * tt) * np.exp(-tt / 0.15))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.1) * 0.8 + \
        tri(f * 0.5, n) * env(n, 0.002, 0.06) * 0.3


def sfx_surprise():
    out = np.zeros(int(0.35 * SR))
    for i, m in enumerate((79, 83, 86, 91)):
        x = pulse(mtof(m), int(0.07 * SR), 0.25) * env(int(0.07 * SR), 0.001, 0.04)
        add(out, lp(x, 7000), i * int(0.045 * SR), 0.35, wrap=False)
    return out


def sfx_bubble(f0=900):
    n = int(0.09 * SR)
    tt = t_(n)
    f = f0 * (1 + 1.5 * tt / 0.09)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.002, 0.03) * 0.5


def sfx_chime(root=81):
    out = np.zeros(int(1.6 * SR))
    for i, m in enumerate((root, root + 4, root + 7, root + 12)):
        add(out, bell(m, 1.2), i * int(0.07 * SR), 0.28, wrap=False)
    return out


def sfx_stretch(up=True, dur=0.6):
    n = int(dur * SR)
    tt = t_(n)
    f = (180 * (1.8 ** (tt / dur)) if up else 320 * (0.5 ** (tt / dur))) * (1 + 0.05 * np.sin(2 * np.pi * 9 * tt))
    x = tri(f, n) * 0.6 + pulse(f, n, 0.5) * 0.15
    return lp(x, 1800) * np.sin(np.pi * np.linspace(0, 1, n)) ** 0.7 * 0.7


def sfx_relax(dur=1.6):
    n = int(dur * SR)
    out = np.zeros(n)
    for i, m in enumerate((84, 79, 76, 72)):
        add(out, bell(m, 1.0) * 0.6, i * int(0.18 * SR), 0.22, wrap=False)
    nz = lp(rng.standard_normal(n), 900) * np.sin(np.pi * np.linspace(0, 1, n)) * 0.25
    return out + nz


def sfx_punch():
    n = int(0.12 * SR)
    f = 120 * np.exp(-t_(n) / 0.05) + 60
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.05) * 0.8


SFX_CUES = [
    # (time, generator, gain)
    (0.35, lambda: sfx_zap(0.5, 1200, 2400), 0.25),
    (1.0, lambda: sfx_zap(0.4, 220, 1400), 0.5),
    (1.05, sfx_surprise, 0.6),
    (1.95, lambda: sfx_whoosh(0.45, 300, 5000), 0.55),
    (3.1, lambda: sfx_whoosh(0.5, 3000, 400), 0.4),
    (3.85, sfx_surprise, 0.65),
    (4.15, sfx_punch, 0.6),
    (5.25, lambda: sfx_whoosh(0.35, 600, 6000), 0.55),
    (5.69, lambda: sfx_zap(0.45, 260, 1500), 0.45),
    (7.9, lambda: sfx_zap(0.3, 500, 2200), 0.35),
    (8.44, lambda: sfx_zap(0.45, 1500, 300), 0.4),
    (10.04, sfx_surprise, 0.6),
    (10.8, lambda: sfx_whoosh(0.3, 6000, 600), 0.45),
    (13.78, sfx_chime, 0.8),
    (13.9, lambda: sfx_stretch(True, 1.4), 0.4),
    (17.68, lambda: sfx_whoosh(0.5, 300, 6000), 0.6),
    (20.7, lambda: sfx_whoosh(0.4, 2500, 500), 0.55),
    (21.1, lambda: sfx_whoosh(0.3, 600, 6000), 0.5),
    (22.48, lambda: sfx_boing(380), 0.75),
    (22.55, sfx_surprise, 0.45),
    (24.55, lambda: sfx_whoosh(0.3, 600, 6000), 0.5),
    (27.7, lambda: sfx_whoosh(0.6, 5000, 300), 0.5),
    (28.2, lambda: sfx_stretch(True, 1.2), 0.35),
    (29.85, lambda: sfx_boing(300, 0.25), 0.4),
    (30.75, lambda: sfx_whoosh(0.35, 500, 5000), 0.45),
    (31.2, lambda: sfx_stretch(True, 1.8), 0.3),
    (33.0, lambda: sfx_stretch(False, 0.8), 0.3),
    (35.95, lambda: sfx_whoosh(0.3, 5000, 500), 0.45),
    (36.25, lambda: sfx_boing(500, 0.35), 0.6),
    (37.4, sfx_surprise, 0.4),
    (38.2, lambda: sfx_boing(700, 0.2), 0.45),
    (38.3, lambda: sfx_boing(820, 0.2), 0.35),
    (38.4, lambda: sfx_boing(600, 0.2), 0.35),
    (39.85, sfx_relax, 0.7),
    (42.75, lambda: sfx_whoosh(0.35, 3000, 400), 0.35),
    (45.85, lambda: sfx_whoosh(0.35, 400, 3000), 0.35),
    (46.0, lambda: sfx_stretch(False, 2.2), 0.3),
    (46.8, lambda: sfx_whoosh(0.8, 1200, 300), 0.25),
    (48.94, lambda: sfx_chime(76), 0.5),
    (53.25, lambda: sfx_chime(81), 0.55),
    (56.5, lambda: sfx_whoosh(1.4, 200, 3000, rev=True), 0.4),
]

for i in range(9):
    SFX_CUES.append((11.3 + i * 0.27, (lambda k=i: sfx_bubble(700 + 90 * (k % 4))), 0.35))
for i in range(4):
    SFX_CUES.append((7.0 + i * 0.12, lambda: sfx_bubble(1400), 0.15))


def build_sfx():
    buf = np.zeros(N)
    for tm, gen, g in SFX_CUES:
        add(buf, gen(), tm * SR, g)
    return buf


def build_ambience():
    """Blood-flow ambience: low filtered noise with flowing modulation, level per scene."""
    nz = rng.standard_normal(N + SR)
    base = lp(nz, 260, 2)[:N]
    swish = bp(nz, 500, 1800)[:N]
    tt = t_(N)
    lvl_keys = [(0, 0.25), (5.4, 0.3), (10.9, 0.35), (18.1, 1.0), (30.8, 0.6), (39.9, 0.3), (48.9, 0.3),
                (56.5, 0.25), (58.0, 0.25)]
    lvl = np.interp(tt, [k[0] for k in lvl_keys], [k[1] for k in lvl_keys])
    mod = 0.65 + 0.35 * np.sin(2 * np.pi * tt / (BEAT * 2))          # pulsatile flow on the beat grid
    x = (base * 1.4 + swish * 0.25 * lvl) * lvl * mod
    # seamless loop: crossfade the last 0.5 s into the first
    m = int(0.5 * SR)
    f = np.linspace(0, 1, m)
    x[-m:] = x[-m:] * (1 - f) + x[:m] * f
    return x


# ------------------------------------------------------------------ narration
def build_narration():
    buf = np.zeros(N)
    for fn, st, du in NARRATION:
        p = os.path.join(ROOT, "Narration_Original", fn)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                             capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).astype(np.float64)
        s = int(round(st * SR))
        buf[s:s + len(x)] += x[:N - s]
    return buf


def speech_mask(nar):
    """Envelope follower on the narration: attack ~30 ms, release ~380 ms."""
    win = int(0.02 * SR)
    rms = np.sqrt(np.convolve(nar ** 2, np.ones(win) / win, "same"))
    gate = (rms > 10 ** (-42 / 20)).astype(float)
    # hold over short gaps between words
    hold = int(0.18 * SR)
    gate = np.convolve(gate, np.ones(hold), "same") > 0
    out = np.zeros(N)
    a_att = np.exp(-1 / (0.03 * SR))
    a_rel = np.exp(-1 / (0.38 * SR))
    y = 0.0
    g = gate.astype(float)
    # vectorised one-pole via scipy for each regime is awkward; loop in chunks
    for i in range(0, N, 1):
        x = g[i]
        a = a_att if x > y else a_rel
        y = a * y + (1 - a) * x
        out[i] = y
    return out


def lufs(x):
    return pyln.Meter(SR).integrated_loudness(x)


def main():
    os.makedirs(os.path.join(ROOT, "Music"), exist_ok=True)
    stems = build_music()
    music = (stems["drums"] * 0.9 + stems["bass"] * 1.0 + stems["arp"] * 0.8 + stems["lead"] * 0.85 +
             stems["pad"] * 0.7)
    music = np.tanh(music * 0.9) / 0.9
    sfx = build_sfx()
    amb = build_ambience()
    nar = build_narration()

    # reference levels (pre-master): narration ~ -21.7 LUFS as supplied
    music = music * 10 ** ((-27.0 - lufs(music)) / 20)       # bed sits 5-6 dB under the voice when free
    sfx = sfx * 10 ** ((-30.0 - lufs(sfx)) / 20)
    amb = amb * 10 ** ((-36.0 - lufs(amb)) / 20)

    for name, sig in stems.items():
        sf.write(os.path.join(ROOT, "Music", f"stem_{name}.wav"), (sig / (np.abs(sig).max() + 1e-9) * 0.8).astype(np.float32), SR)
    sf.write(os.path.join(ROOT, "Music", "EP08_music_loop.wav"), music.astype(np.float32), SR)

    mask = speech_mask(nar)
    np.save(os.path.join(ROOT, "Audio_Mix", "speech_mask.npy"), mask[::480])
    # ducking: music -11 dB under speech (=> ~16-17 dB below narration), plus 2.5 kHz EQ dip
    duck_db = 12.5
    music_eq = peaking(peaking(music, 2500, -4.5, 0.8), 1600, -2.0, 1.0)
    music_d = (music * (1 - mask) + music_eq * mask) * 10 ** (-duck_db * mask / 20)
    sfx_d = sfx * 10 ** (-6.0 * mask / 20)
    amb_d = amb * 10 ** (-4.0 * mask / 20)

    sf.write(os.path.join(ROOT, "Sound_Effects", "EP08_sfx.wav"), sfx.astype(np.float32), SR)
    os.makedirs(os.path.join(ROOT, "Blood_Flow"), exist_ok=True)
    sf.write(os.path.join(ROOT, "Blood_Flow", "EP08_bloodflow_ambience.wav"), amb.astype(np.float32), SR)
    sf.write(os.path.join(ROOT, "Audio_Mix", "EP08_narration.wav"), nar.astype(np.float32), SR)
    sf.write(os.path.join(ROOT, "Audio_Mix", "EP08_music_ducked.wav"), music_d.astype(np.float32), SR)
    sf.write(os.path.join(ROOT, "Audio_Mix", "EP08_sfx_ducked.wav"), (sfx_d + amb_d).astype(np.float32), SR)

    mix = nar + music_d + sfx_d + amb_d
    sf.write(os.path.join(ROOT, "Audio_Mix", "EP08_premaster.wav"), mix.astype(np.float32), SR)

    # report music-vs-speech level difference during narration
    sp = mask > 0.9
    def rms_db(x):
        return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    print("speech RMS dB", round(rms_db(nar[sp]), 2), "music under speech dB", round(rms_db(music_d[sp]), 2),
          "music free dB", round(rms_db(music_d[mask < 0.05]), 2))
    nb, mb = bp(nar, 1500, 4000), bp(music_d + sfx_d + amb_d, 1500, 4000)
    print("speech-band (1.5-4k) voice over bed during speech:", round(rms_db(nb[sp]) - rms_db(mb[sp]), 2), "dB")
    print("music below narration during speech:", round(rms_db(nar[sp]) - rms_db(music_d[sp]), 2), "dB")


if __name__ == "__main__":
    main()
