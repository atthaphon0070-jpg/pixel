"""BioPixel EP9 audio: original synthesized score ("Dark Cinematic Pixel Pulse", 125 BPM, D minor),
synthesized sound design, and narration-first mix with sidechain-style ducking.

  python3 audio.py OUT_DIR   -> narration.wav, music.wav, sfx.wav, mix_premaster.wav
All sounds are generated here from oscillators and filtered noise (no samples, no third-party audio).
"""
import sys, os, subprocess, json
import numpy as np
from scipy.signal import lfilter, butter, sosfilt
from scipy.io import wavfile

SR = 48000
DUR = 57.6
N = int(SR * DUR)
BPM = 125.0
BEAT = 60 / BPM; BAR = BEAT * 4
HERE = os.path.dirname(os.path.abspath(__file__))
EP = os.path.join(HERE, '..')
VO_START = [0.45, 7.30, 13.10, 20.10, 28.40, 36.60, 45.40]
rng = np.random.default_rng(2026)
t_all = np.arange(N) / SR


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def lp(x, fc, order=2):
    sos = butter(order, min(fc, SR * 0.45) / (SR / 2), 'low', output='sos'); return sosfilt(sos, x)


def hp(x, fc, order=2):
    sos = butter(order, fc / (SR / 2), 'high', output='sos'); return sosfilt(sos, x)


def bp(x, lo, hi, order=2):
    sos = butter(order, [lo / (SR / 2), min(hi, SR * 0.45) / (SR / 2)], 'band', output='sos'); return sosfilt(sos, x)


def env_adsr(n, a, d, s, r, sus_len):
    A = int(a * SR); D = int(d * SR); S = max(0, int(sus_len * SR)); R = int(r * SR)
    e = np.concatenate([np.linspace(0, 1, max(A, 1)), np.linspace(1, s, max(D, 1)), np.full(S, s), np.linspace(s, 0, max(R, 1))])
    e = e[:n] if len(e) >= n else np.pad(e, (0, n - len(e)))
    return e


def place(buf, x, t0, gain=1.0):
    i = int(round(t0 * SR))
    if i >= len(buf):
        return
    j = max(0, -i); x = x[j:]; i = max(i, 0)
    k = min(len(x), len(buf) - i)
    buf[i:i + k] += x[:k] * gain


def saw(f, n, ph=0.0):
    tt = np.arange(n) / SR
    return 2 * np.mod(f * tt + ph, 1.0) - 1


def pulse(f, n, duty=0.25):
    tt = np.arange(n) / SR
    return np.where(np.mod(f * tt, 1.0) < duty, 1.0, -1.0)


def section_gain(t, pts):
    """piecewise-linear automation: pts = [(t, gain), ...]"""
    ts, gs = zip(*pts)
    return np.interp(t, ts, gs)


# ------------------------------------------------------------------ score
# Dm - Bb - Gm - A  (i - VI - iv - V), one chord per bar; dark, unresolved, loops seamlessly
CHORDS = [(50, [62, 65, 69]), (46, [62, 65, 70]), (43, [62, 67, 70]), (45, [61, 64, 69])]


def music():
    L = np.zeros(N); R = np.zeros(N)
    nb = int(round(DUR / BAR))
    # automation lanes (section dynamics following the emotional timeline)
    g_pad = section_gain(t_all, [(0, .55), (4.6, .6), (28, .8), (38, .65), (44.6, .75), (55, .55), (57.6, .55)])
    for b in range(nb):
        root, tri = CHORDS[b % 4]
        t0 = b * BAR; n = int(BAR * SR) + int(0.6 * SR)
        # pad: detuned saws, soft filter, slow swell
        pad = np.zeros(n)
        for m in tri:
            for det in (-0.08, 0.0, 0.09):
                pad += saw(mtof(m - 12) * 2 ** (det / 12), n, rng.uniform())
        e = env_adsr(n, 0.5, 0.3, 0.8, 0.6, BAR - 0.8)
        pad = lp(pad * e, 900 + 500 * np.sin(b * 0.7) ** 2) * 0.05
        place(L, pad, t0, 1.0); place(R, np.roll(pad, 240), t0, 1.0)
        # sub/bass pulse on 8ths
        for k in range(8):
            ts = t0 + k * BEAT / 2
            nn = int(BEAT / 2 * SR)
            f = mtof(root - 12)
            x = np.sin(2 * np.pi * f * np.arange(nn) / SR) * 0.7 + lp(saw(f, nn), 400) * 0.35
            x *= np.exp(-np.arange(nn) / SR / 0.11) * (1.0 if k % 2 == 0 else 0.7)
            place(L, x, ts, 0.22); place(R, x, ts, 0.22)
        # chiptune arpeggio (pulse wave), 16ths, enters for the microscopic discovery
        for k in range(16):
            ts = t0 + k * BEAT / 4
            if not (10.0 <= ts < 44.6):
                continue
            seq = [tri[0], tri[1], tri[2], tri[1] + 12, tri[2], tri[0] + 12, tri[1], tri[2]]
            m = seq[k % 8] + (12 if 18 <= ts < 38 and k % 4 == 3 else 0)
            nn = int(BEAT / 4 * SR * 0.9)
            x = lp(pulse(mtof(m), nn, 0.25 if k % 2 else 0.125), 2600) * np.exp(-np.arange(nn) / SR / 0.07)
            lvl = 0.05 if ts < 18 else (0.065 if ts < 38 else 0.045)
            place(L, x, ts, lvl * (1.1 if k % 2 else 0.8)); place(R, x, ts + 0.012, lvl * (0.8 if k % 2 else 1.1))
        # percussion
        for k in range(4):
            ts = t0 + k * BEAT
            kick_on = (k in (0, 2)) or (28.0 <= ts < 38.0)
            if 44.6 <= ts < 55.0:
                kick_on = k == 0
            if kick_on:
                nn = int(0.35 * SR); tt = np.arange(nn) / SR
                f = 45 + 75 * np.exp(-tt / 0.04)
                x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.16)
                place(L, x, ts, 0.38); place(R, x, ts, 0.38)
            if 28.0 <= ts < 38.0 and k in (1, 3) or (18 <= ts < 28 and k == 3):
                nn = int(0.25 * SR)
                x = bp(rng.normal(0, 1, nn), 900, 5000) * np.exp(-np.arange(nn) / SR / 0.06)
                place(L, x, ts, 0.10); place(R, x, ts, 0.10)
        for k in range(16):
            ts = t0 + k * BEAT / 4
            if 4.6 <= ts < 44.6:
                nn = int(0.06 * SR)
                x = hp(rng.normal(0, 1, nn), 7000) * np.exp(-np.arange(nn) / SR / 0.015)
                lv = 0.035 if k % 4 == 2 else 0.018
                place(L, x, ts, lv * (1.2 if k % 2 else 0.8)); place(R, x, ts, lv * (0.8 if k % 2 else 1.2))
        # restrained, purposeful bell pulse for the medical-urgency section
        if 44.6 <= t0 < 55.0:
            for k in (0, 3, 6):
                ts = t0 + k * BEAT / 2; nn = int(1.2 * SR); tt = np.arange(nn) / SR
                f = mtof(tri[k // 3] + 12)
                x = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * f * 2.76 * tt)) * np.exp(-tt / 0.45)
                place(L, x, ts, 0.035); place(R, x, ts + 0.02, 0.035)
    L *= 1.0; R *= 1.0
    # pad-level automation
    return np.stack([L, R], 1) * np.stack([g_pad, g_pad], 1) / 0.6


# ------------------------------------------------------------------ sound design

def noise(n):
    return rng.normal(0, 1, n)


def whoosh(dur, f0, f1, rev=False):
    n = int(dur * SR); x = noise(n); out = np.zeros(n)
    hop = 512
    for i in range(0, n, hop):
        q = i / n; q = 1 - q if rev else q
        fc = f0 * (f1 / f0) ** q
        seg = x[max(0, i - 2048):i + hop]
        y = bp(seg, fc * 0.6, fc * 1.6)
        out[i:i + hop] = y[-min(hop, n - i):]
    e = np.sin(np.pi * np.linspace(0, 1, n)) ** (1.5 if not rev else 0.8)
    return out * e


def sfx():
    S = np.zeros((N, 2))
    def put(x, t0, g, pan=0.0):
        place(S[:, 0], x, t0, g * (1 - max(pan, 0))); place(S[:, 1], x, t0, g * (1 + min(pan, 0)))
    # forest ambience (wind through foliage) — identical at loop start/end
    for t0, t1 in ((0.0, 4.6), (55.0, DUR)):
        n = int((t1 - t0) * SR)
        x = lp(noise(n), 700) * (0.6 + 0.4 * np.sin(np.arange(n) / SR * 0.9))
        x *= np.minimum(1, np.minimum(np.arange(n) / (0.02 * SR), (n - np.arange(n)) / (0.4 * SR)))
        put(x, t0, 0.06)
    # grass movement with the stride (also before the loop point)
    for t0 in (0.05, 0.7, 55.7, 56.6, 57.25):
        n = int(0.5 * SR); x = bp(noise(n), 2000, 7000) * np.sin(np.pi * np.linspace(0, 1, n)) ** 2
        put(x, t0, 0.05, pan=0.2)
    # subtle snake movement before the strike
    n = int(0.5 * SR); put(bp(noise(n), 1500, 4000) * np.linspace(0, 1, n) ** 2, 0.85, 0.035, -0.3)
    # strike: short air rush + bite impact (controlled low hit, no gore)
    put(whoosh(0.18, 800, 3000), 1.26, 0.12, -0.2)
    n = int(1.2 * SR); tt = np.arange(n) / SR
    hit = np.sin(2 * np.pi * np.cumsum(32 + 60 * np.exp(-tt / 0.06)) / SR) * np.exp(-tt / 0.35)
    put(hit, 1.44, 0.55)
    click = bp(noise(int(0.03 * SR)), 1500, 6000) * np.exp(-np.arange(int(0.03 * SR)) / SR / 0.006)
    put(click, 1.44, 0.18)
    put(lp(noise(int(0.4 * SR)), 600) * np.exp(-np.arange(int(0.4 * SR)) / SR / 0.1), 1.45, 0.12)  # soil displacement
    # crash zoom into the skin
    put(whoosh(2.0, 200, 4000), 2.55, 0.16)
    put(whoosh(0.6, 3000, 300), 4.3, 0.10)
    # scene transitions
    for tt0 in (12.35, 19.55, 27.95, 35.95):
        put(whoosh(0.6, 300, 2500), tt0, 0.08)
    for tt0 in (14.85, 21.9):  # zoom into molecular scale
        put(whoosh(0.6, 400, 6000), tt0, 0.09)
    for tt0 in (17.85, 24.9):  # zoom out
        put(whoosh(0.6, 400, 6000, rev=True), tt0, 0.08)
    # microscopic fluid bed (cinematic interpretation, not literal cell sounds)
    n = int((44.6 - 4.6) * SR); tt = np.arange(n) / SR
    bed = lp(noise(n), 350) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.23 * tt) ** 2)
    bed *= np.minimum(1, np.minimum(tt / 0.8, (tt[-1] - tt) / 0.8))
    put(bed, 4.6, 0.10)
    for k in range(70):  # soft bubbles / molecular blips
        t0 = rng.uniform(4.8, 44)
        nn = int(0.09 * SR); ttt = np.arange(nn) / SR; f = rng.uniform(300, 900) * (1 + 1.5 * ttt / 0.09)
        put(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-ttt / 0.025), t0, 0.025, rng.uniform(-0.6, 0.6))
    # membrane disruption: delicate granular crackle
    for k in range(60):
        t0 = rng.uniform(16.0, 17.9) + 0 * k
        nn = int(0.012 * SR)
        put(hp(noise(nn), 2500) * np.exp(-np.arange(nn) / SR / 0.003), t0, 0.05 * rng.uniform(0.4, 1), rng.uniform(-0.7, 0.7))
    # basement-membrane fibre cleavage: soft plucks timed with the cut events
    sys.path.insert(0, os.path.join(EP, 'Animation')); sys.path.insert(0, os.path.join(EP, 'Assets'))
    from scene_vessel import EDGE_TC
    for tc in sorted(EDGE_TC[EDGE_TC < 24.9])[::2]:
        nn = int(0.2 * SR); ttt = np.arange(nn) / SR; f = rng.uniform(500, 800)
        put(np.sin(2 * np.pi * f * ttt) * np.exp(-ttt / 0.05) + 0.3 * bp(noise(nn), 1000, 3000) * np.exp(-ttt / 0.01),
            tc, 0.05, rng.uniform(-0.5, 0.5))
    # blood-flow pulse (low throb) during vascular & inflammatory scenes
    for a, b in ((19.8, 28.2), (36.2, 44.6)):
        tb = a
        while tb < b - 0.3:
            nn = int(0.4 * SR); ttt = np.arange(nn) / SR
            put(np.sin(2 * np.pi * 52 * ttt) * np.exp(-ttt / 0.1) * np.sin(np.pi * np.minimum(ttt / 0.03, 1) / 2), tb, 0.16)
            tb += 0.857
    # leakage swell
    put(lp(noise(int(2.5 * SR)), 900) * np.sin(np.pi * np.linspace(0, 1, int(2.5 * SR))), 25.3, 0.08)
    # nerve impulse pulses (soft, high) synced with the visual pulses
    u = 1.0
    while 36.2 + u < 44.6:
        for k in range(4):
            pass
        u += 0.42
    for k in range(18):
        t0 = 37.2 + k * 0.415
        nn = int(0.08 * SR); ttt = np.arange(nn) / SR
        put(np.sin(2 * np.pi * 1760 * ttt) * np.exp(-ttt / 0.02), t0, 0.02, 0.4)
    # reverse anatomical zoom
    put(whoosh(3.0, 200, 5000, rev=True), 44.6, 0.16)
    # antibody binding chimes
    from scene_urgency import AB_T
    for tb in AB_T:
        nn = int(0.8 * SR); ttt = np.arange(nn) / SR
        put((np.sin(2 * np.pi * 1174.7 * ttt) + 0.4 * np.sin(2 * np.pi * 1760 * ttt)) * np.exp(-ttt / 0.25), tb, 0.025,
            rng.uniform(-0.5, 0.5))
    # loop transition into the forest
    put(whoosh(0.8, 5000, 400), 54.9, 0.10)
    return S


# ------------------------------------------------------------------ narration & mix

def load_vo(path):
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-f', 's16le', '-ac', '1', '-ar', str(SR), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float64) / 32768.0


def envelope_follow(x, att=0.03, rel=0.35):
    a_a = np.exp(-1 / (att * SR)); a_r = np.exp(-1 / (rel * SR))
    lvl = np.abs(x)
    # block-wise peak then smooth (fast enough in numpy)
    hop = 240
    blk = np.array([lvl[i:i + hop].max() for i in range(0, len(lvl), hop)])
    out = np.zeros_like(blk); e = 0.0
    aa = a_a ** hop; ar = a_r ** hop
    for i, v in enumerate(blk):
        e = aa * e + (1 - aa) * v if v > e else ar * e + (1 - ar) * v
        out[i] = e
    return np.repeat(out, hop)[:len(x)]


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    vo = np.zeros(N)
    for k in range(7):
        x = load_vo(os.path.join(EP, 'Audio', 'Narration_Original', f'VOICE 0{k + 1}.mp3'))
        place(vo, x, VO_START[k])
    vo = vo / np.abs(vo).max() * 0.70           # narration peak ~ -3 dBFS
    mus = music(); fx = sfx()
    # presence EQ dip in the music (1.5-4 kHz) to leave room for the voice
    band = np.stack([bp(mus[:, c], 1500, 4000) for c in range(2)], 1)
    mus = mus - 0.45 * band
    # sidechain-style ducking driven by the narration envelope (attack 30 ms, release 350 ms)
    env = envelope_follow(vo)
    active = np.clip((db(env) + 40) / 12, 0, 1)        # 0 = silence, 1 = speech
    duck_db = -5.5 * active
    mus_g = 10 ** (duck_db / 20)
    # base music level ~16-18 dB under narration during speech
    mus_rms = np.sqrt(np.mean(mus ** 2)); vo_rms = np.sqrt(np.mean(vo[np.abs(vo) > 0.02] ** 2))
    target = vo_rms * 10 ** (-12.5 / 20)
    mus = mus * (target / mus_rms) * mus_g[:, None]
    fx = fx * (target / mus_rms) * 1.0 * (10 ** (-2.5 * active / 20))[:, None]
    mix = mus + fx + vo[:, None]
    pk = np.abs(mix).max()
    print('peak', pk, 'music under speech dB:', db(np.sqrt(np.mean((mus[active > 0.9]) ** 2)) / vo_rms))
    def w(name, x):
        wavfile.write(os.path.join(out_dir, name), SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    w('narration.wav', np.stack([vo, vo], 1)); w('music.wav', mus); w('sfx.wav', fx)
    w('mix_premaster.wav', mix / max(pk, 1.0) * 0.95)


if __name__ == '__main__':
    main(sys.argv[1])
