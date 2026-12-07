"""Original score + sound design for BioPixel EP.01, synthesized procedurally (numpy/scipy).

Outputs (48 kHz):
  Music/BioPixel_EP01_music_stem.wav        - full score (pre-duck)
  Sound_Effects/BioPixel_EP01_sfx_stem.wav  - all SFX + ambience
  Audio_Mix/BioPixel_EP01_premix.wav        - narration + ducked music + sfx
  (final loudness normalisation to -14 LUFS / -1 dBTP is done by assemble.py with ffmpeg loudnorm)
"""
import json, math, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
TLJ = json.load(open(os.path.join(ROOT, 'Master_Timeline', 'master_timeline.json')))
DUR = TLJ['duration']
N = int(math.ceil(DUR * SR))
SEN = {s['id']: s for s in TLJ['sentences']}
RNG = np.random.default_rng(7)


def st(sid, off=0.0):
    return SEN[sid]['start'] + off


def wt(sid, word):
    for w in SEN[sid]['words']:
        if w[0].lower().strip('.,!?') == word:
            return w[1]
    raise KeyError((sid, word))


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def lp(x, fc, order=2):
    return sosfilt(butter(order, fc / (SR / 2), 'low', output='sos'), x)


def hp(x, fc, order=2):
    return sosfilt(butter(order, fc / (SR / 2), 'high', output='sos'), x)


def bp(x, f0, f1, order=2):
    return sosfilt(butter(order, [f0 / (SR / 2), f1 / (SR / 2)], 'band', output='sos'), x)


def env_adsr(n, a=0.01, d=0.1, s=0.7, r=0.2):
    t = np.arange(n) / SR
    L = n / SR
    e = np.where(t < a, t / max(a, 1e-4), np.where(t < a + d, 1 - (1 - s) * (t - a) / max(d, 1e-4), s))
    rel = np.clip((L - t) / max(r, 1e-4), 0, 1)
    return e * rel


def add(buf, t0, x, gain=1.0):
    i0 = int(round(t0 * SR))
    if i0 >= len(buf):
        return
    if i0 < 0:
        x = x[-i0:]; i0 = 0
    n = min(len(x), len(buf) - i0)
    buf[i0:i0 + n] += gain * x[:n]


# ------------------------------------------------------------------ instruments
def osc(kind, f, dur, duty=0.5, vib=0.0, vibf=5.5, detune=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    ff = f * (1 + vib * np.sin(2 * np.pi * vibf * t) * np.clip(t / 0.25, 0, 1))
    ph = np.cumsum(ff) / SR
    if detune:
        ph2 = np.cumsum(ff * (1 + detune)) / SR
    if kind == 'pulse':
        return np.where((ph % 1) < duty, 1.0, -1.0)
    if kind == 'tri':
        return 4 * np.abs((ph % 1) - .5) - 1
    if kind == 'saw':
        y = 2 * (ph % 1) - 1
        if detune:
            y = .5 * y + .5 * (2 * (ph2 % 1) - 1)
        return y
    if kind == 'sine':
        return np.sin(2 * np.pi * ph)
    raise ValueError(kind)


def note_pad(f, dur):
    y = osc('saw', f, dur + .6, detune=.006) + .6 * osc('saw', f * .5, dur + .6, detune=-.004)
    y = lp(y, min(1800, f * 4))
    return .16 * y * env_adsr(len(y), a=.45, d=.3, s=.85, r=.6)


def note_string(f, dur):
    y = osc('saw', f, dur + .3, vib=.006, detune=.004)
    y = lp(y, min(3200, f * 6))
    return .22 * y * env_adsr(len(y), a=.12, d=.2, s=.8, r=.3)


def note_lead(f, dur):
    y = osc('pulse', f, dur + .08, duty=.25, vib=.012) * .6 + osc('tri', f, dur + .08) * .4
    y = lp(y, 5000)
    return .20 * y * env_adsr(len(y), a=.008, d=.12, s=.65, r=.08)


def note_pluck(f, dur):
    d = min(dur, .5) + .05
    y = osc('pulse', f, d, duty=.125)
    y = lp(y, 3500)
    n = len(y)
    return .10 * y * np.exp(-np.arange(n) / SR / .12)


def note_bass(f, dur):
    y = osc('tri', f, dur + .05)
    return .30 * y * env_adsr(len(y), a=.005, d=.08, s=.8, r=.05)


def note_bell(f, dur):
    d = 2.2
    t = np.arange(int(d * SR)) / SR
    y = np.sin(2 * np.pi * f * t) + .4 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t / .3) + .2 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t / .12)
    return .12 * y * np.exp(-t / .7) * np.clip(t / .003, 0, 1)


def note_box(f, dur):  # music box
    d = 1.4
    t = np.arange(int(d * SR)) / SR
    y = np.sin(2 * np.pi * f * t) + .3 * np.sin(2 * np.pi * f * 3 * t) * np.exp(-t / .1)
    return .10 * y * np.exp(-t / .45) * np.clip(t / .002, 0, 1)


def drum_kick():
    t = np.arange(int(.35 * SR)) / SR
    f = 50 + 90 * np.exp(-t / .03)
    return .5 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .12)


def drum_hat():
    n = int(.06 * SR)
    return .05 * hp(RNG.standard_normal(n), 7000) * np.exp(-np.arange(n) / SR / .015)


def drum_snare():
    n = int(.2 * SR)
    t = np.arange(n) / SR
    return (.12 * bp(RNG.standard_normal(n), 1200, 6000) + .1 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t / .06)


def drum_tom(f=110):
    t = np.arange(int(.4 * SR)) / SR
    ff = f * (1 + .5 * np.exp(-t / .05))
    return .3 * np.sin(2 * np.pi * np.cumsum(ff) / SR) * np.exp(-t / .15)


KICK, HAT, SNARE = drum_kick(), drum_hat(), drum_snare()

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
# The hero motif (scale degree, beats): a rising, playful "question" that resolves home.
MOTIF = [(0, .5), (2, .5), (4, 1), (5, .5), (4, .5), (2, .5), (4, .5), (7, 2)]
MOTIF_MINOR_END = [(0, .5), (2, .5), (4, 1), (5, .5), (4, .5), (2, .5), (1, .5), (0, 2)]


def deg(root, scale, d):
    o, i = divmod(d, 7)
    return root + 12 * o + scale[i]


# ------------------------------------------------------------------ score
def chapter_starts():
    return [0.0, st('A08', -0.4), st('A25', -0.3), st('B00', -0.6), st('B19', -0.15), st('B34', -0.15),
            st('B54', -0.15), st('C00', -0.9), st('C16', -0.2), st('C44', -0.15), DUR]


CH = [
    # root, scale, bpm, progression(degrees), instruments, motif bars
    dict(root=53, sc=MAJOR, bpm=76, prog=[0, 5, 3, 4], inst='pad bass pluck bell', motif=[1, 5], name='two worlds'),
    dict(root=48, sc=MAJOR, bpm=104, prog=[0, 3, 4, 0], inst='pad bass pluck hat lead', motif=[2, 10], name='factory'),
    dict(root=50, sc=MAJOR, bpm=124, prog=[0, 4, 5, 3], inst='pad bass arp16 kick hat snare lead string', motif=[2, 6, 14, 18], name='departure'),
    dict(root=50, sc=MINOR, bpm=92, prog=[0, 5, 6, 4], inst='pad bass tom hat arp', motif=[4, 16], minor=True, name='acid desert'),
    dict(root=52, sc=MINOR, bpm=88, prog=[0, 3, 5, 4], inst='pad bass arp bell', motif=[3, 11], minor=True, name='mucus maze'),
    dict(root=45, sc=MINOR, bpm=70, prog=[0, 5, 2, 6], inst='pad bass string', motif=[2, 8], minor=True, name='last survivors'),
    dict(root=48, sc=MAJOR, bpm=80, prog=[0, 4, 5, 3], inst='pad bass bell string pluck', motif=[3, 11, 19, 27, 31], name='golden egg'),
    dict(root=43, sc=MAJOR, bpm=72, prog=[0, 3, 0, 4], inst='pad bass box', motif=[2, 8], name='new beginning'),
    dict(root=53, sc=MAJOR, bpm=90, prog=[0, 3, 5, 4], inst='pad bass box pluck hat', motif=[2, 10, 18, 26], name='nine months'),
    dict(root=48, sc=MAJOR, bpm=66, prog=[0, 5, 3, 4], inst='pad bass string bell', motif=[], name='hello world'),
]


def chapter_music(ci, t0, t1, silence=()):
    """Render one chapter's cue into a buffer covering [t0-0.5, t1+2]."""
    c = CH[ci]
    root, sc, bpm, prog = c['root'], c['sc'], c['bpm'], c['prog']
    inst = c['inst'].split()
    beat = 60.0 / bpm
    bar = 4 * beat
    L = t1 - t0 + 2.5
    buf = np.zeros(int(L * SR) + SR)
    nbars = int(math.ceil((t1 - t0) / bar)) + 1

    def muted(t):
        return any(a <= t0 + t < b for a, b in silence)

    for b in range(nbars):
        tb = b * bar
        d = prog[b % len(prog)]
        chord = [deg(root, sc, d + k) for k in (0, 2, 4)]
        intensity = min(1.0, .55 + .45 * b / 8)
        if muted(tb):
            continue
        if 'pad' in inst:
            for m in chord:
                add(buf, tb, note_pad(mtof(m), bar), .8)
        if 'string' in inst:
            add(buf, tb, note_string(mtof(chord[0] + 12), bar * .98), .6 * intensity)
            add(buf, tb, note_string(mtof(chord[2] + 12), bar * .98), .45 * intensity)
        if 'bass' in inst:
            for k in (0, 2) if bpm < 100 else (0, 1, 2, 3):
                add(buf, tb + k * beat, note_bass(mtof(chord[0] - 12), beat * (1.8 if bpm < 100 else .9)))
        for k in range(8):
            t = tb + k * beat / 2
            if muted(t):
                continue
            if 'pluck' in inst and k % 2 == 0:
                add(buf, t, note_pluck(mtof(chord[(k // 2) % 3] + 12), beat * .5), .9)
            if 'arp' in inst:
                add(buf, t, note_pluck(mtof(chord[k % 3] + 12 + 12 * (k // 3 % 2)), beat * .5), .8)
            if 'hat' in inst and k % 2 == 1:
                add(buf, t, HAT, .9 * intensity)
            if 'box' in inst and k % 2 == 0:
                add(buf, t, note_box(mtof(chord[[0, 1, 2, 1][(k // 2) % 4]] + 24), beat), .9)
        if 'arp16' in inst:
            for k in range(16):
                add(buf, tb + k * beat / 4, note_pluck(mtof(chord[k % 3] + 24), beat * .25), .6 * intensity)
        if 'kick' in inst:
            for k in range(4):
                add(buf, tb + k * beat, KICK, .8 * intensity)
        if 'snare' in inst:
            for k in (1, 3):
                add(buf, tb + k * beat, SNARE, intensity)
        if 'tom' in inst:
            add(buf, tb, drum_tom(90), .8); add(buf, tb + 2.5 * beat, drum_tom(70), .6)
        if 'bell' in inst and b % 2 == 0:
            add(buf, tb, note_bell(mtof(chord[2] + 24), beat), .8)
    # hero motif
    mot = MOTIF_MINOR_END if c.get('minor') else MOTIF
    for mb in c['motif']:
        t = mb * bar
        if t > (t1 - t0) - 2 * bar or muted(t):
            continue
        for d, bl in mot:
            f = mtof(deg(root + 12, sc, d))
            add(buf, t, note_lead(f, bl * beat * .95), 1.0)
            if 'string' in inst or ci in (6, 9):
                add(buf, t, note_string(f, bl * beat), .5)
            t += bl * beat
    return buf


def finale(t0):
    """Ch.10 full motif statement on 'A little adventure...' through the end title."""
    root, sc, bpm = 48, MAJOR, 66
    beat = 60 / bpm
    L = DUR - t0 + 1
    buf = np.zeros(int(L * SR))
    t = 0.0
    for rep in range(2):
        for d, bl in MOTIF:
            f = mtof(deg(root + 12, sc, d))
            add(buf, t, note_string(f, bl * beat), .9)
            add(buf, t, note_lead(f, bl * beat * .95), .55)
            add(buf, t, note_bell(f * 2, bl * beat), .3)
            t += bl * beat
        t += beat
    # last chord, held
    for m in (48, 52, 55, 60, 64):
        add(buf, t, note_pad(mtof(m), DUR - t0 - t - .5), 1.0)
    return buf


def build_music():
    cs = chapter_starts()
    music = np.zeros(N + SR * 3)
    t_cry = wt('C48', 'cry')
    silence = [(st('C47', 0.9), t_cry - 0.05)]  # dramatic drop before the cry
    for ci in range(10):
        t0, t1 = cs[ci], cs[ci + 1]
        x = chapter_music(ci, t0, t1, silence=silence if ci == 9 else ())
        n = len(x)
        tt = np.arange(n) / SR
        fade_in = np.clip(tt / 1.2, 0, 1)
        fade_out = np.clip((t1 - t0 + 1.0 - tt) / 1.4, 0, 1)
        g = fade_in * fade_out
        if ci == 9:  # chapter 10 hands over to the finale
            g *= np.clip((st('C57', -0.6) - t0 + 1.5 - tt) / 1.5, 0, 1)
        add(music, t0, x * g)
    # silence window before the cry (hard duck with short fades)
    a, b = silence[0]
    tt = np.arange(len(music)) / SR
    m = np.clip(np.minimum((a + .6 - tt) / .6, (tt - b) / .05), 0, 1)
    m[(tt < a)] = 1; m[(tt > b + .05)] = 1
    music *= m
    # cry swell: soft bell chord
    for k, mm in enumerate((60, 64, 67, 72)):
        add(music, t_cry + .05 + k * .09, note_bell(mtof(mm + 12), 1), .9)
        add(music, t_cry + .1, note_pad(mtof(mm), 4.0), .5)
    add(music, st('C57', -0.6), finale(st('C57', -0.6)))
    # global end fade
    music[:N] *= np.clip((DUR - tt[:N]) / 2.5, 0, 1)
    music = music[:N]
    return music / (np.max(np.abs(music)) + 1e-9) * .5


# ------------------------------------------------------------------ SFX
def noise(d):
    return RNG.standard_normal(int(d * SR))


def whoosh(d=0.8, f0=300, f1=3000):
    n = int(d * SR)
    x = noise(d)
    out = np.zeros(n)
    seg = 1024
    for i in range(0, n, seg):
        u = i / n
        fc = f0 * (f1 / f0) ** u
        out[i:i + seg] = lp(x[max(0, i - 4096):i + seg], fc)[-len(x[i:i + seg]):]
    e = np.sin(np.pi * np.arange(n) / n) ** 2
    return .25 * out * e


def thump(f=55, d=.18, g=.6):
    t = np.arange(int(d * SR)) / SR
    return g * np.sin(2 * np.pi * f * (1 + .5 * np.exp(-t / .02)) * t) * np.exp(-t / .05)


def heartbeat(bpm=70, beats=4, f=55, g=.6):
    per = 60 / bpm
    out = np.zeros(int((beats * per + .5) * SR))
    for k in range(beats):
        add(out, k * per, thump(f, g=g))
        add(out, k * per + .16 * per / .85 * .85, thump(f * .9, g=g * .7))
    return out


def sparkle(d=1.5, n=18, base=1800):
    out = np.zeros(int((d + .5) * SR))
    for k in range(n):
        f = base * 2 ** (RNG.random() * 2)
        t = np.arange(int(.25 * SR)) / SR
        add(out, RNG.random() * d, .05 * np.sin(2 * np.pi * f * t) * np.exp(-t / .06))
    return out


def blip(f=880, d=.08, sweep=1.0, g=.12):
    t = np.arange(int(d * SR)) / SR
    ff = f * sweep ** (t / d)
    return g * np.where((np.cumsum(ff) / SR % 1) < .5, 1., -1.) * np.exp(-t / (d * .5))


def bubble(g=.08):
    d = .12
    t = np.arange(int(d * SR)) / SR
    f = 400 + 900 * t / d
    return g * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .03)


def slide_whistle(f0=500, f1=1400, d=.6, g=.08):
    t = np.arange(int(d * SR)) / SR
    f = f0 + (f1 - f0) * (t / d)
    return g * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d)


def tick(g=.12):
    t = np.arange(int(.03 * SR)) / SR
    return g * hp(noise(.03), 2500) * np.exp(-t / .004)


def bed(kind, d, g):
    x = noise(d)
    if kind == 'city':
        y = lp(x, 500) * .5 + .05 * bp(noise(d), 1500, 4000)
    elif kind == 'hum':
        t = np.arange(len(x)) / SR
        y = .4 * np.sin(2 * np.pi * 60 * t) + .2 * np.sin(2 * np.pi * 120 * t) + .3 * lp(x, 200)
    elif kind == 'flow':
        y = lp(x, 180)
        y = y / (np.std(y) + 1e-9) * .4
    elif kind == 'wind':
        t = np.arange(len(x)) / SR
        y = bp(x, 300, 1400) * (.6 + .4 * np.sin(2 * np.pi * .13 * t))
    elif kind == 'womb':
        y = lp(x, 120); y = y / (np.std(y) + 1e-9) * .4
    elif kind == 'room':
        y = lp(x, 900) * .3
    else:
        y = x
    n = len(y)
    fade = np.clip(np.minimum(np.arange(n), n - np.arange(n)) / (1.0 * SR), 0, 1)
    return g * y / (np.std(y) + 1e-9) * fade * .1


def build_sfx():
    sfx = np.zeros(N + SR * 3)
    cs = chapter_starts()
    beds = ['city', 'hum', 'flow', 'wind', 'flow', 'womb', 'room', 'womb', 'room', 'room']
    gains = [.5, .5, .8, .7, .6, .6, .3, .5, .35, .3]
    for ci in range(10):
        t0, t1 = cs[ci], cs[ci + 1]
        add(sfx, max(0, t0 - .5), bed(beds[ci], t1 - t0 + 1.0, gains[ci]))
        if ci > 0:
            add(sfx, t0 - .3, whoosh(.9), .8)
    # chapter 2: factory clanks
    for k in range(int((cs[2] - cs[1]) / 1.7)):
        add(sfx, cs[1] + 1 + k * 1.7, thump(140, .08, .12))
    # microscopic chapters: sparse bubbles
    for ci in (2, 3, 4, 5, 6):
        t0, t1 = cs[ci], cs[ci + 1]
        for k in range(int((t1 - t0) / 0.9)):
            add(sfx, t0 + RNG.random() * (t1 - t0), bubble(.05 + .04 * RNG.random()))
    # comedic beats on the hero's lines
    add(sfx, st('A16'), slide_whistle(500, 1300))
    add(sfx, st('A28'), blip(660, .18, 1.6, .1)); add(sfx, st('A28', .2), blip(990, .18, 1.6, .1))
    add(sfx, st('A31'), whoosh(2.5, 150, 2500), 1.2)
    add(sfx, st('B18'), slide_whistle(1100, 400, .7))
    add(sfx, st('B26'), blip(440, .12, .7, .08)); add(sfx, st('B26', .15), blip(330, .2, .7, .08))
    add(sfx, st('B42'), blip(220, .3, .5, .1))
    add(sfx, st('B60'), sparkle(2.0, 14, 1500), .8)
    # fusion + block to polyspermy
    t = st('B71'); add(sfx, t, thump(45, .6, .8)); add(sfx, t, sparkle(2.5, 30, 2000), 1.2)
    add(sfx, st('B76'), whoosh(2.0, 2000, 300), .7); add(sfx, st('B76', .3), sparkle(1.5, 10, 900), .6)
    # cell divisions
    for sid in ('C01', 'C02', 'C03'):
        if sid in SEN:
            add(sfx, st(sid, .2), blip(700, .1, 1.5, .08))
    add(sfx, st('C06'), thump(60, .3, .3))
    # maternal heartbeat bed in early pregnancy, fetal heartbeat on C18
    add(sfx, st('C17'), heartbeat(68, 6, 50, .35))
    add(sfx, st('C18'), heartbeat(140, 14, 70, .5))
    add(sfx, wt('C34', 'movement'), thump(80, .25, .6))
    add(sfx, st('C35', .5), thump(80, .25, .45))
    # hours passed: clock ticks
    for k in range(10):
        add(sfx, st('C47', -0.2) + k * .2, tick())
    add(sfx, wt('C48', 'cry'), sparkle(1.2, 12, 2400), .8)
    add(sfx, wt('C52', 'wrapped'), sparkle(1.0, 6, 2000), .6)
    add(sfx, st('C59'), heartbeat(120, 4, 60, .35))
    add(sfx, st('C61'), note_bell(mtof(84), 1), 1.0)
    sfx = sfx[:N]
    tt = np.arange(N) / SR
    sfx *= np.clip((DUR - tt) / 2.0, 0, 1)
    return sfx / (np.max(np.abs(sfx)) + 1e-9) * .4


# ------------------------------------------------------------------ mixing
def speech_env():
    act = np.zeros(N)
    for s in TLJ['sentences']:
        a, b = int((s['start'] - .08) * SR), int((s['end'] + .12) * SR)
        act[max(0, a):b] = 1
    # attack ~80 ms, release ~400 ms (one-pole on a decimated control signal)
    hop = 48
    c = act[::hop]
    out = np.zeros_like(c)
    a_att = math.exp(-1 / (0.08 * SR / hop)); a_rel = math.exp(-1 / (0.4 * SR / hop))
    v = 0.0
    for i, x in enumerate(c):
        k = a_att if x > v else a_rel
        v = k * v + (1 - k) * x
        out[i] = v
    return np.repeat(out, hop)[:N]


def rms_db(x):
    return 20 * math.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def main():
    sr, narr = wavfile.read(os.path.join(ROOT, 'Audio_Mix', 'narration_master.wav'))
    assert sr == SR
    narr = narr.astype(np.float64)
    if narr.ndim > 1:
        narr = narr.mean(1)
    narr = np.pad(narr, (0, max(0, N - len(narr))))[:N]
    print('synth music...'); music = build_music()
    print('synth sfx...'); sfx = build_sfx()
    os.makedirs(os.path.join(ROOT, 'Music'), exist_ok=True)
    os.makedirs(os.path.join(ROOT, 'Sound_Effects'), exist_ok=True)
    wavfile.write(os.path.join(ROOT, 'Music', 'BioPixel_EP01_music_stem.wav'), SR, music.astype(np.float32))
    wavfile.write(os.path.join(ROOT, 'Sound_Effects', 'BioPixel_EP01_sfx_stem.wav'), SR, sfx.astype(np.float32))
    # levels: speech-active narration RMS as reference
    e = speech_env()
    nar_db = rms_db(narr[e > .9])
    music_g = 10 ** ((nar_db - 7 - rms_db(music[music != 0])) / 20)   # un-ducked music ~7 dB under speech
    sfx_g = 10 ** ((nar_db - 12 - rms_db(sfx[sfx != 0])) / 20)
    duck_music = 1 - (1 - 10 ** (-16 / 20)) * e     # -16 dB under narration (14-20 dB spec)
    duck_sfx = 1 - (1 - 10 ** (-6 / 20)) * e
    m = music * music_g * duck_music
    x = sfx * sfx_g * duck_sfx
    mix = narr + m + x
    print(f'narration {nar_db:.1f} dBFS | music under speech {rms_db(m[e > .9]) - nar_db:.1f} dB rel | '
          f'music gaps {rms_db(m[e < .05]) - nar_db:.1f} dB rel')
    st = np.stack([mix, mix], 1)
    st /= max(1.0, np.max(np.abs(st)) / .9)
    wavfile.write(os.path.join(ROOT, 'Audio_Mix', 'BioPixel_EP01_premix.wav'), SR, st.astype(np.float32))
    wavfile.write(os.path.join(ROOT, 'Audio_Mix', 'BioPixel_EP01_music_ducked_stem.wav'), SR, (m * 1.0).astype(np.float32))
    print('done', len(mix) / SR)


if __name__ == '__main__':
    main()
