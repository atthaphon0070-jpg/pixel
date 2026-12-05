"""Original soundtrack, sound design and final mix for EP.10.

TINY SWIMMERS THEME - recurring motif (key of D, 120 BPM):
    A4 - D5 - F#5 - E5   (rising fourth, third, falling step: "curious, hopeful, unfinished")
  resolved form  : A4 D5 F#5 E5 | D5
  unresolved form: A4 D5 F#5 | G5 (held over A-sus) -> next adventure
Everything here is synthesised from scratch (no samples, no third-party music).
"""
import os
import json
import subprocess
import numpy as np
from scipy import signal
import pyloudnorm as pyln
from timeline import VO, DURATION

SR = 44100
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
N = int((DURATION + 0.6) * SR)
BPM = 120
BEAT = 60 / BPM
rng = np.random.default_rng(10)


def hz(n):
    """MIDI note -> Hz."""
    return 440.0 * 2 ** ((n - 69) / 12)


NOTE = {'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11}


def m(name):
    pc = name[:-1]
    octv = int(name[-1])
    return 12 * (octv + 1) + NOTE[pc]


MOTIF = ['A4', 'D5', 'F#5', 'E5']


def env_adsr(n, a=0.01, d=0.1, s=0.7, r=0.2, sr=SR):
    t = np.arange(n) / sr
    dur = n / sr
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    rel = np.clip((dur - t) / max(r, 1e-4), 0, 1)
    return e * rel


def saw(f, n, phase=0.0):
    t = np.arange(n) / SR
    return signal.sawtooth(2 * np.pi * f * t + phase)


def pulse(f, n, duty=0.5):
    t = np.arange(n) / SR
    return signal.square(2 * np.pi * f * t, duty)


def lp(x, fc, order=2):
    sos = signal.butter(order, min(fc, SR / 2 - 100), 'low', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def hp(x, fc, order=2):
    sos = signal.butter(order, fc, 'high', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], 'band', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


class Bus:
    def __init__(self):
        self.L = np.zeros(N + SR * 4)
        self.R = np.zeros(N + SR * 4)

    def add(self, x, t, gain=1.0, pan=0.0):
        i = int(t * SR)
        if i >= len(self.L) or len(x) == 0:
            return
        x = x[:len(self.L) - i] * gain
        gl = np.cos((pan + 1) * np.pi / 4)
        gr = np.sin((pan + 1) * np.pi / 4)
        self.L[i:i + len(x)] += x * gl * 1.414
        self.R[i:i + len(x)] += x * gr * 1.414

    def stereo(self):
        return np.stack([self.L[:N], self.R[:N]], 1)


def reverb_ir(sec=2.2, seed=1, damp=3.5):
    r = np.random.default_rng(seed)
    n = int(sec * SR)
    t = np.arange(n) / SR
    irs = []
    for c in range(2):
        x = r.normal(0, 1, n) * np.exp(-t * damp)
        x = lp(x, 6000)
        irs.append(x / np.sqrt(np.sum(x ** 2)))
    return irs


def add_reverb(st, wet=0.25, sec=2.2):
    irs = reverb_ir(sec)
    out = st.copy()
    for c in range(2):
        out[:, c] += wet * signal.fftconvolve(st[:, c], irs[c])[:len(st)]
    return out


def delay(st, t=BEAT * 0.75, fb=0.35, wet=0.3):
    d = int(t * SR)
    out = st.copy()
    tap = st.copy()
    for k in range(4):
        tap = np.roll(tap, d, axis=0) * fb
        tap[:d] = 0
        out[:, 0] += wet * tap[:, 1 if k % 2 else 0]
        out[:, 1] += wet * tap[:, 0 if k % 2 else 1]
    return out


# ---------------------------------------------------------------- instruments
def inst_pad(notes, dur, bright=1200):
    n = int(dur * SR)
    x = np.zeros(n)
    for nt in notes:
        f = hz(nt)
        for det in (-0.12, 0.0, 0.11):
            x += saw(f * 2 ** (det / 12), n, rng.uniform(0, 6))
    x = lp(x / (3 * len(notes)), bright, 2)
    return x * env_adsr(n, a=min(0.9, dur * 0.3), d=1.0, s=0.9, r=min(1.0, dur * 0.4))


def inst_bass(nt, dur):
    n = int(dur * SR)
    f = hz(nt)
    x = np.sin(2 * np.pi * f * np.arange(n) / SR) + 0.35 * lp(saw(f, n), 500)
    x = np.tanh(1.4 * x)
    return x * env_adsr(n, a=0.005, d=0.25, s=0.55, r=0.06)


def inst_arp(nt, dur, duty=0.25):
    n = int(dur * SR)
    x = lp(pulse(hz(nt), n, duty), 3800)
    return x * env_adsr(n, a=0.002, d=0.09, s=0.15, r=0.03)


def inst_lead(nt, dur, vib=0.12):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = hz(nt) * 2 ** ((vib * np.sin(2 * np.pi * 5.2 * t) * np.clip(t / 0.25, 0, 1)) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = 0.55 * signal.square(ph, 0.5) + 0.45 * signal.sawtooth(ph)
    x = lp(x, 3000)
    return x * env_adsr(n, a=0.012, d=0.3, s=0.75, r=0.12)


def inst_bell(nt, dur=1.6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = hz(nt)
    x = (np.sin(2 * np.pi * f * t) * np.exp(-t * 2.5) + 0.45 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 5)
         + 0.2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 9))
    return x * np.clip(t / 0.003, 0, 1)


def inst_kick():
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    f = 45 + 85 * np.exp(-t * 28)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)
    x += 0.2 * np.exp(-t * 200) * rng.normal(0, 1, n)
    return np.tanh(1.5 * x)


def inst_snare():
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    x = bp(rng.normal(0, 1, n), 1200, 7000) * np.exp(-t * 18) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    return x


def inst_hat(open_=False):
    n = int((0.18 if open_ else 0.04) * SR)
    t = np.arange(n) / SR
    return hp(rng.normal(0, 1, n), 7500) * np.exp(-t * (14 if open_ else 90))


def inst_tom(nt=45):
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = hz(nt) * (1 + 0.5 * np.exp(-t * 20))
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 8)


def riser(dur, f0=200, f1=4000):
    n = int(dur * SR)
    t = np.arange(n) / SR
    k = t / dur
    noise = rng.normal(0, 1, n)
    # sweep band through short blocks
    out = np.zeros(n)
    blk = 2048
    for i in range(0, n, blk):
        fc = f0 * (f1 / f0) ** (i / n)
        seg = noise[i:i + blk]
        out[i:i + blk] = bp(seg, max(40, fc * 0.6), min(SR / 2 - 200, fc * 1.4), 1)
    tone = signal.sawtooth(2 * np.pi * np.cumsum(110 * 2 ** (k * 2.5)) / SR) * 0.15
    return (out * 0.8 + lp(tone, 2500)) * k ** 2


def impact(depth=1.0):
    n = int(2.2 * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * np.cumsum(38 + 60 * np.exp(-t * 9)) / SR) * np.exp(-t * 2.2) * depth
    x += lp(rng.normal(0, 1, n), 900) * np.exp(-t * 6) * 0.5
    return np.tanh(1.3 * x)


def whoosh(dur=0.9, up=True):
    n = int(dur * SR)
    t = np.arange(n) / SR
    k = t / dur
    e = np.sin(np.pi * k) ** 2
    noise = rng.normal(0, 1, n)
    out = np.zeros(n)
    blk = 1024
    for i in range(0, n, blk):
        kk = i / n if up else 1 - i / n
        fc = 300 * (12 ** kk)
        out[i:i + blk] = bp(noise[i:i + blk], fc * 0.5, min(SR / 2 - 200, fc * 1.6), 1)
    return out * e


def shimmer(dur=1.5, base=88, n_notes=10, seed=0):
    r = np.random.default_rng(seed)
    out = np.zeros(int(dur * SR) + SR)
    for i in range(n_notes):
        nt = base + int(r.choice([0, 2, 4, 7, 9, 12, 14]))
        b = inst_bell(nt, 1.0) * 0.25
        st = int(r.uniform(0, dur * 0.8) * SR)
        out[st:st + len(b)] += b
    return out


def blip(f0, f1, dur=0.18, duty=0.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 * (f1 / f0) ** (t / dur)
    x = signal.square(2 * np.pi * np.cumsum(f) / SR, duty)
    return lp(x, 3500) * env_adsr(n, 0.003, 0.08, 0.5, 0.05)


def wobble(dur=0.6, f=520):
    n = int(dur * SR)
    t = np.arange(n) / SR
    ff = f * (1 + 0.18 * np.sin(2 * np.pi * 9 * t)) * (1 - 0.3 * t / dur)
    return np.sin(2 * np.pi * np.cumsum(ff) / SR) * env_adsr(n, 0.01, 0.2, 0.6, 0.15)


def pop():
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    f = 300 * np.exp(-t * 6) + 180
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 18)


# ---------------------------------------------------------------- composition
CH = {  # chords as MIDI note lists (pad voicings)
    'Bm': [m('B2'), m('F#3'), m('B3'), m('D4'), m('F#4')],
    'G': [m('G2'), m('D3'), m('G3'), m('B3'), m('D4')],
    'D': [m('D3'), m('A3'), m('D4'), m('F#4'), m('A4')],
    'A': [m('A2'), m('E3'), m('A3'), m('C#4'), m('E4')],
    'Asus': [m('A2'), m('E3'), m('A3'), m('D4'), m('E4')],
    'Em': [m('E3'), m('B3'), m('E4'), m('G4'), m('B4')],
    'Gadd9': [m('G2'), m('D3'), m('A3'), m('B3'), m('D4')],
}
ROOTS = {'Bm': m('B1'), 'G': m('G1'), 'D': m('D2'), 'A': m('A1'), 'Asus': m('A1'), 'Em': m('E2'), 'Gadd9': m('G1')}


def section_chords(t0, t1, prog, bar=2.0):
    out = []
    t = t0
    i = 0
    while t < t1 - 0.05:
        out.append((t, min(bar, t1 - t), prog[i % len(prog)]))
        t += bar
        i += 1
    return out


def compose_music():
    pads, bass, arps, lead, drums, fx = Bus(), Bus(), Bus(), Bus(), Bus(), Bus()
    sections = [  # (start, end, progression, energy)
        (0.0, 3.9, ['Bm'], 0),
        (3.9, 10.0, ['Bm', 'G', 'D', 'A'], 1),
        (10.0, 21.6, ['Bm', 'G', 'D', 'A'], 2),
        (21.6, 33.15, ['Em', 'Bm', 'G', 'A'], 3),
        (33.15, 44.55, ['D', 'Bm', 'G', 'A'], 4),
        (44.55, 58.5, ['D', 'A', 'Bm', 'G'], 5),
        (58.5, 70.4, ['Bm', 'G', 'D', 'A'], 6),
        (70.4, 77.9, ['D', 'A', 'Bm', 'G'], 7),
        (77.9, 80.6, ['G', 'A'], 8),
        (80.6, DURATION + 0.6, ['Gadd9', 'Asus'], 9),
    ]
    for (s0, s1, prog, en) in sections:
        bar = 2.0 if en not in (9,) else 2.0
        for (t, dur, c) in section_chords(s0, s1, prog, bar):
            notes = CH[c]
            bright = [700, 900, 1300, 1500, 1800, 2200, 2200, 2400, 1500, 1600][en]
            pads.add(inst_pad(notes, dur + 0.6, bright), t, 0.22 if en != 0 else 0.3)
            r = ROOTS[c]
            # bass
            if en == 0:
                bass.add(inst_bass(r, 1.9), t, 0.25)
            elif en in (1, 3):
                for k in range(int(dur / (BEAT))):
                    bass.add(inst_bass(r + (12 if k % 2 else 0), BEAT * 0.9), t + k * BEAT, 0.28)
            elif en in (2, 5, 6, 7):
                for k in range(int(dur / (BEAT / 2))):
                    bass.add(inst_bass(r + (12 if k % 4 == 3 else 0), BEAT * 0.45), t + k * BEAT / 2, 0.30)
            elif en == 4:
                for k in range(int(dur / BEAT)):
                    bass.add(inst_bass(r, BEAT * 0.95), t + k * BEAT, 0.26)
            elif en == 8:
                bass.add(inst_bass(r, dur * 0.95), t, 0.28)
            elif en == 9:
                bass.add(inst_bass(r, dur), t, 0.22)
            # arps (chiptune textures)
            ch_notes = sorted(set([n % 12 for n in notes]))
            arp_pool = [n for n in notes if n >= m('D4')] + [n + 12 for n in notes if n >= m('A3')]
            arp_pool = sorted(arp_pool)[:6]
            if en >= 1 and en != 8:
                step = BEAT / 4 if en in (3, 5, 6) else BEAT / 2
                cnt = int(dur / step)
                for k in range(cnt):
                    if en == 3:
                        nt = arp_pool[(k * 3 + (k // 4)) % len(arp_pool)]  # intricate meiosis pattern
                    else:
                        nt = arp_pool[[0, 2, 1, 3, 2, 4, 3, 5][k % 8] % len(arp_pool)]
                    g = {1: 0.05, 2: 0.06, 3: 0.075, 4: 0.05, 5: 0.06, 6: 0.07, 7: 0.06, 9: 0.035}.get(en, 0.05)
                    arps.add(inst_arp(nt, step * 0.9, 0.25 if k % 2 else 0.125), t + k * step, g,
                             pan=0.35 if k % 2 else -0.35)
            # drums
            if en in (2, 5, 6, 7):
                for k in range(int(dur / BEAT)):
                    tb = t + k * BEAT
                    if k % 2 == 0 or en in (6,):
                        drums.add(inst_kick(), tb, 0.55)
                    if k % 4 == 2 or (en in (5, 6, 7) and k % 2 == 1):
                        drums.add(inst_snare(), tb, 0.22 if en != 7 else 0.25)
                    drums.add(inst_hat(), tb + BEAT / 2, 0.10, pan=0.3)
                    if en in (5, 6):
                        drums.add(inst_hat(), tb, 0.06, pan=-0.3)
            elif en in (3, 4):
                for k in range(int(dur / BEAT)):
                    tb = t + k * BEAT
                    if k % 4 == 0:
                        drums.add(inst_kick(), tb, 0.38)
                    drums.add(inst_hat(), tb + BEAT / 2, 0.06 if en == 3 else 0.045, pan=0.3)
                    if en == 3:
                        drums.add(inst_hat(), tb + BEAT / 4, 0.035, pan=-0.4)
            elif en in (0, 1):
                for k in range(int(dur / (2 * BEAT))):
                    drums.add(inst_kick(), t + k * 2 * BEAT, 0.28 if en == 0 else 0.4)  # heartbeat-like pulse

    # ---- motif placements (the Tiny Swimmers theme)
    def motif(t, oct_shift=0, form='plain', g=0.16, inst='lead', dur_scale=1.0):
        rhythm = [0.75, 0.25, 1.0, 1.5] if form != 'slow' else [1.0, 1.0, 1.0, 2.0]
        notes = list(MOTIF)
        if form == 'resolved':
            notes = notes + ['D5']
            rhythm = rhythm[:3] + [1.0, 2.0]
        if form == 'unresolved':
            notes = ['A4', 'D5', 'F#5', 'G5']
            rhythm = [0.75, 0.25, 1.0, 3.5]
        tt = t
        for nt, r in zip(notes, rhythm):
            d = r * BEAT * dur_scale
            nn = m(nt) + 12 * oct_shift
            if inst == 'lead':
                lead.add(inst_lead(nn, d * 0.95), tt, g)
            else:
                lead.add(inst_bell(nn, max(1.2, d * 1.5)), tt, g)
            tt += d
        return tt

    motif(0.55, 1, 'slow', 0.10, 'bell', 0.7)              # first hint of the theme
    motif(18.0, 0, 'plain', 0.07, 'bell')                   # distant echo in the tubules
    motif(37.0, 0, 'plain', 0.10, 'bell')                   # warmer, during formation
    motif(41.2, 0, 'plain', 0.11, 'lead')
    motif(47.3, 0, 'resolved', 0.15, 'lead')                # MAIN THEME - meet our heroes
    # character accents
    for nt, d, k in (('D5', 0.25, 0), ('A5', 0.75, 0.25)):    # ROBITO: confident leap
        lead.add(inst_lead(m(nt), d * 0.95, vib=0.05), 49.67 + k, 0.14)
    for k, nt in enumerate(['F#5', 'A5', 'F#5', 'B5', 'A5']):  # DAVID: playful bouncy blips
        arps.add(inst_arp(m(nt), 0.11, 0.5), 52.23 + k * 0.12, 0.16, pan=(-0.4 + 0.2 * k))
    for k, nt in enumerate(['B5', 'D6', 'F#6']):              # LISA: gentle elegant bell
        lead.add(inst_bell(m(nt), 1.8), 55.11 + k * 0.22, 0.13)
    motif(70.4, 0, 'resolved', 0.15, 'lead')                # resolution of the theme
    motif(74.4, 1, 'plain', 0.08, 'bell')
    motif(80.6, 0, 'unresolved', 0.15, 'lead')              # the next adventure (unresolved)
    motif(82.8, 1, 'unresolved', 0.07, 'bell', 0.6)

    # ---- cinematic transitions in the score
    fx.add(riser(1.1), 2.8, 0.35)
    fx.add(impact(1.0), 3.9, 0.55)
    fx.add(impact(0.6), 10.0, 0.30)
    fx.add(riser(2.2), 42.3, 0.18)
    fx.add(impact(0.7), 44.55, 0.30)
    fx.add(riser(1.6), 63.9, 0.16)
    fx.add(impact(0.5), 70.4, 0.30)
    fx.add(riser(3.6), 80.9, 0.20)
    for tt in (64.6, 64.85, 65.1, 65.35):
        drums.add(inst_tom(45 - int((tt - 64.6) * 8)), tt, 0.3)

    stems = {k: b.stereo() for k, b in (('pads', pads), ('bass', bass), ('arps', arps), ('lead', lead),
                                         ('drums', drums), ('fx', fx))}
    stems['lead'] = delay(stems['lead'], wet=0.25)
    stems['arps'] = delay(stems['arps'], t=BEAT * 0.5, wet=0.2)
    music = sum(stems.values())
    music = add_reverb(music, 0.22, 2.4)
    # gentle EQ dip in the speech presence band
    for c in range(2):
        speech = bp(music[:, c], 900, 3500, 1)
        music[:, c] -= 0.25 * speech
    # fade out the very end
    t = np.arange(N) / SR
    music *= np.clip((DURATION + 0.4 - t) / 0.8, 0, 1)[:, None]
    return music, stems


def compose_sfx():
    b = Bus()
    E = []  # (time, sound, gain, pan, description)

    def ev(t, x, g, pan=0.0, d=''):
        b.add(x, t, g, pan)
        E.append(dict(t=round(t, 2), gain=g, desc=d))

    ev(0.0, shimmer(2.5, 86, 12, 1), 0.10, 0.2, 'microscopic shimmer')
    ev(2.85, whoosh(1.1, True), 0.30, 0, 'crash-zoom whoosh')
    ev(7.7, whoosh(2.2, True), 0.20, -0.2, 'anatomical dive')
    ev(15.1, whoosh(0.6, True), 0.18, 0.2, 'transition into tubule')
    ev(15.6, shimmer(1.4, 84, 6, 2), 0.08, 0, 'epithelium reveal shimmer')
    ev(21.2, whoosh(0.6, True), 0.18, 0, 'into molecular scale')
    ev(22.5, shimmer(1.0, 91, 8, 3), 0.08, 0, 'DNA replication sparkle')
    for tt in (24.6, 26.35):
        ev(tt, pop(), 0.22, 0, 'cell division accent')
        ev(tt + 0.05, inst_bell(m('E6'), 1.2), 0.07, 0, 'division chime')
    for k, nt in enumerate(('D6', 'F#6', 'A6')):
        ev(27.6 + k * 0.15, inst_bell(m(nt), 1.4), 0.07, -0.4 + 0.4 * k, 'three lineages glow')
    ev(29.2, shimmer(3.0, 88, 14, 4), 0.06, 0, 'nutrient twinkles')
    ev(33.0, whoosh(0.5, True), 0.15, 0, 'time-lapse')
    ev(34.6, shimmer(1.2, 86, 6, 5), 0.07, 0, 'head shaping')
    ev(36.4, blip(300, 1200, 0.6, 0.5), 0.05, 0, 'tail growth sweep')
    ev(38.0, shimmer(1.4, 93, 10, 6), 0.07, 0, 'mitochondria gather')
    ev(39.7, pop(), 0.18, 0, 'residual cytoplasm released')
    ev(41.3, inst_bell(m('A5'), 2.0), 0.08, 0, 'discovery tone')
    ev(47.3, shimmer(1.8, 86, 10, 7), 0.07, 0, 'meet our heroes')
    ev(49.8, inst_bell(m('D6'), 1.2), 0.08, -0.2, 'Robito eyes open')
    ev(52.05, whoosh(0.7, False), 0.22, 0.4, 'fluid shift')
    ev(52.15, blip(500, 900, 0.16), 0.09, 0, 'David surprise')
    ev(52.75, wobble(0.6, 620), 0.07, 0, 'David dizzy wobble')
    ev(53.75, blip(700, 520, 0.14), 0.06, 0, 'David embarrassed')
    ev(55.2, shimmer(0.8, 95, 5, 8), 0.06, 0.2, 'Lisa sparkle')
    ev(56.95, inst_bell(m('B5'), 1.4), 0.07, 0.2, 'Lisa smile')
    ev(57.95, blip(520, 950, 0.14), 0.08, 0, 'David surprised by Robito')
    ev(58.5, shimmer(1.4, 84, 10, 9), 0.09, 0, 'formation complete')
    ev(59.2, whoosh(1.4, False), 0.12, 0, 'spermiation release')
    ev(62.1, wobble(0.8, 420), 0.07, 0.1, 'David floppy tail')
    ev(63.55, blip(600, 1000, 0.13), 0.07, -0.2, 'Robito surprise')
    ev(65.45, whoosh(0.7, True), 0.24, 0, 'into rete testis')
    ev(66.7, whoosh(0.5, True), 0.14, 0, 'efferent ductules')
    ev(67.85, whoosh(0.5, False), 0.18, 0, 'out to route map')
    ev(68.1, shimmer(1.6, 88, 10, 10), 0.07, 0, 'route trace')
    ev(69.1, inst_bell(m('F#5'), 1.6), 0.08, 0, 'epididymis reveal')
    ev(74.0, whoosh(2.0, False), 0.18, 0, 'pull-back')
    ev(77.85, whoosh(0.5, True), 0.12, 0, 'cut back to heroes')
    ev(78.44, inst_bell(m('D6'), 1.0), 0.08, -0.4, 'Robito named')
    ev(79.26, blip(740, 880, 0.12), 0.07, 0, 'David named')
    ev(79.78, inst_bell(m('B6'), 1.0), 0.06, 0.4, 'Lisa named')
    ev(80.6, shimmer(3.5, 86, 14, 11), 0.08, 0, 'cinematic ending rise')
    ambience = lp(rng.normal(0, 1, N), 500) * 0.04
    ambience *= 1 + 0.3 * np.sin(2 * np.pi * 0.25 * np.arange(N) / SR)
    amb = np.stack([ambience, np.roll(ambience, 1500)], 1)
    return b.stereo(), amb, E


def load_vo():
    out = np.zeros((N, 2))
    for f, off in VO:
        p = os.path.join(ROOT, 'Audio_Original', f)
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', p, '-f', 'f32le', '-ac', '1', '-ar', str(SR), '-'])
        x = np.frombuffer(raw, np.float32).astype(np.float64)
        i = int(off * SR)
        out[i:i + len(x), 0] += x[:N - i]
        out[i:i + len(x), 1] += x[:N - i]
    return out


def envelope(x, att=0.03, rel=0.35):
    """Speech activity envelope for the music side-chain."""
    mono = np.abs(x[:, 0])
    hop = 441
    frames = np.sqrt(np.convolve(mono ** 2, np.ones(hop) / hop, 'same'))[::hop]
    act = np.clip((20 * np.log10(frames + 1e-9) + 45) / 15, 0, 1)
    g = np.zeros_like(act)
    a_c = np.exp(-hop / SR / att)
    r_c = np.exp(-hop / SR / rel)
    for i in range(1, len(act)):
        c = a_c if act[i] > g[i - 1] else r_c
        g[i] = c * g[i - 1] + (1 - c) * act[i]
    return np.interp(np.arange(len(x)), np.arange(len(g)) * hop, g)


def tp_limit(x, ceiling_db=-1.2):
    c = 10 ** (ceiling_db / 20)
    up = signal.resample_poly(x, 4, 1, axis=0)
    pk = np.abs(up).max(axis=1).reshape(-1, 4).max(axis=1)[:len(x)]
    pk = np.pad(pk, (0, len(x) - len(pk)), constant_values=pk[-1] if len(pk) else 0)
    need = np.minimum(1.0, c / np.maximum(pk, 1e-9))
    la = int(0.005 * SR)
    need = ndimin(need, la)
    g = np.ones_like(need)
    rel = np.exp(-1 / (0.08 * SR))
    gg = 1.0
    for i in range(len(need)):
        gg = need[i] if need[i] < gg else rel * gg + (1 - rel) * need[i]
        g[i] = gg
    return x * g[:, None]


def ndimin(v, la):
    from scipy.ndimage import minimum_filter1d
    return minimum_filter1d(v, size=2 * la + 1, origin=0)


def main():
    meter = pyln.Meter(SR)
    music, stems = compose_music()
    sfx, amb, events = compose_sfx()
    vo = load_vo()
    L_vo = meter.integrated_loudness(vo)
    vo *= 10 ** ((-16.0 - L_vo) / 20)
    L_mus = meter.integrated_loudness(music)
    music *= 10 ** ((-28.5 - L_mus) / 20)     # bed level
    # side-chain ducking: music ~16 dB under speech while talking, rises 5 dB in gaps
    env = envelope(vo)
    duck_db = -5.5 * env
    music *= (10 ** (duck_db / 20))[:, None]
    L_sfx = meter.integrated_loudness(sfx + 1e-9)
    sfx *= 10 ** ((-27.0 - L_sfx) / 20)
    sfx *= (10 ** ((-3.0 * env) / 20))[:, None]
    amb *= 10 ** ((-40.0 - meter.integrated_loudness(amb)) / 20)
    mix = vo + music + sfx + amb
    L = meter.integrated_loudness(mix)
    mix *= 10 ** ((-14.0 - L) / 20)
    pre = mix.copy()
    gain_db = 0.0
    for it in range(3):  # converge on -14 LUFS after true-peak limiting
        out_mix = tp_limit(pre * 10 ** (gain_db / 20), -1.3)
        L2 = meter.integrated_loudness(out_mix)
        gain_db += -14.0 - L2
    mix = out_mix
    out = os.path.join(ROOT, 'Audio_Mix')
    import soundfile as sf
    sf.write(os.path.join(out, 'EP10_final_mix.wav'), mix.astype(np.float32), SR, subtype='PCM_24')
    # separate stems (same gain staging as the mix, pre-limiter)
    g_master = 10 ** ((-14.0 - L) / 20)
    sf.write(os.path.join(out, 'stem_narration.wav'), (vo * g_master).astype(np.float32), SR, subtype='PCM_24')
    sf.write(os.path.join(out, 'stem_music.wav'), (music * g_master).astype(np.float32), SR, subtype='PCM_24')
    sf.write(os.path.join(out, 'stem_sfx.wav'), (sfx * g_master).astype(np.float32), SR, subtype='PCM_24')
    sf.write(os.path.join(out, 'stem_ambience.wav'), (amb * g_master).astype(np.float32), SR, subtype='PCM_24')
    # soundtrack on its own (unducked) for the asset library
    mus_only, _ = compose_music()
    mus_only *= 10 ** ((-14.0 - meter.integrated_loudness(mus_only)) / 20)
    mus_only = tp_limit(mus_only, -1.3)
    sf.write(os.path.join(ROOT, 'Music', 'Tiny_Swimmers_Theme_EP10_Origin.wav'), mus_only.astype(np.float32), SR,
             subtype='PCM_24')
    json.dump(events, open(os.path.join(ROOT, 'Sound_Effects', 'EP10_sfx_cue_sheet.json'), 'w'), indent=1)
    # speech vs music level during speech
    sp = env > 0.8
    vo_db = 10 * np.log10(np.mean(vo[sp] ** 2))
    mu_db = 10 * np.log10(np.mean(music[sp] ** 2))
    print(f'integrated {L2:.2f} LUFS | music under speech {mu_db - vo_db:.1f} dB')


if __name__ == '__main__':
    main()
