"""Pixel EP7 audio mix.

Buses: narration (original files, untouched voice), music, comedic/bio SFX,
ambience. Music is ducked by a narration-keyed envelope (attack ~30 ms,
release ~350 ms) and gets a dynamic 1.5-4 kHz dip while the narrator speaks.
Final: integrated loudness -14 LUFS, true peak <= -1 dBTP.
"""
import os
import sys
import subprocess
import json
import numpy as np
from scipy.signal import resample_poly, butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "Animation"))
sys.path.insert(0, os.path.join(ROOT, "Music"))
import timeline as TL
from music import SR, N, write_wav, fft_filter


def db(x):
    return 10 ** (x / 20)


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def load_mp3(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def envelope_follow(x, attack, release, hop):
    out = np.zeros_like(x)
    a_a = np.exp(-hop / attack)
    a_r = np.exp(-hop / release)
    v = 0.0
    for i, s in enumerate(x):
        a = a_a if s > v else a_r
        v = a * v + (1 - a) * s
        out[i] = v
    return out


def build():
    # ---------------- narration bus
    narr = np.zeros(N)
    for (fn, start, dur, text) in TL.NARRATION:
        x = load_mp3(os.path.join(TL.NARR_DIR, fn))
        i0 = int(round(start * SR))
        narr[i0:i0 + len(x)] += x[:N - i0]
    sos = butter(2, 70, "highpass", fs=SR, output="sos")
    narr = sosfiltfilt(sos, narr)
    # speech level reference (active speech only)
    hop = int(0.01 * SR)
    fr = np.sqrt(np.mean(narr[:len(narr) // hop * hop].reshape(-1, hop) ** 2, 1))
    active = fr > (fr.max() * 0.06)
    speech_rms = np.sqrt(np.mean(fr[active] ** 2))
    narr *= db(-18) / speech_rms                   # speech at -18 dBFS RMS
    # presence envelope (sidechain key) at 10 ms resolution
    pres = active.astype(float)
    pres = envelope_follow(pres, attack=0.03, release=0.35, hop=0.01)
    pres = np.clip(pres / 0.9, 0, 1)
    pres_s = np.interp(np.arange(N) / SR, (np.arange(len(pres)) + 0.5) * 0.01, pres)

    # ---------------- music bus
    music = np.load(os.path.join(ROOT, "Music", "music_mix.npy")).astype(np.float64)
    music /= np.sqrt(np.mean(music ** 2))
    music *= db(-18 - 12.5)                        # base: 12.5 dB under speech level
    band = np.stack([fft_filter(music[:, c], band=None, lo=1500, hi=4000) for c in range(2)], 1)
    rest = music - band
    band_gain = db(-2) * (1 - pres_s * (1 - db(-3.5)))     # static -2 dB + dynamic -3.5 dB presence dip
    duck = 1 - pres_s * (1 - db(-4.5))                     # broadband duck 4.5 dB when speaking
    music = (rest + band * band_gain[:, None]) * duck[:, None]
    # tame extreme lows / highs of the chiptune
    music = np.stack([fft_filter(music[:, c], lo=35, hi=12000) for c in range(2)], 1)

    # ---------------- sfx + ambience
    sfx = np.load(os.path.join(ROOT, "Sound_Effects", "sfx_bus.npy")).astype(np.float64)
    amb = np.load(os.path.join(ROOT, "Sound_Effects", "ambience_bus.npy")).astype(np.float64)
    sfx *= db(-18 - 3) / (np.max(np.abs(sfx)) + 1e-9) * 2.2
    sfx *= (1 - pres_s * (1 - db(-5)))                 # keep effects under the words
    amb *= db(-18 - 22) / (np.sqrt(np.mean(amb ** 2)) + 1e-9)

    stereo = lambda x: np.stack([x, x], 1)   # noqa
    buses = dict(narration=stereo(narr), music=music, sfx=stereo(sfx), ambience=stereo(amb))
    mix = sum(buses.values())
    return buses, mix, pres_s


def measure(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    tail = r[r.rfind("Summary:"):]
    I = float(tail.split("I:")[1].split("LUFS")[0])
    tp = float(tail.split("Peak:")[1].split("dBFS")[0])
    return I, tp


def true_peak_limit(x, ceiling_db=-1.2):
    """Simple look-ahead limiter driven by 4x oversampled peaks."""
    c = db(ceiling_db)
    up = np.max(np.abs(resample_poly(x, 4, 1, axis=0)), 1)
    pk = up.reshape(-1, 4).max(1)[:len(x)]
    g = np.minimum(1, c / np.maximum(pk, 1e-9))
    # smooth gain: instant attack (with 2 ms look-ahead), 80 ms release
    la = int(0.002 * SR)
    gmin = np.copy(g)
    for k in range(1, la + 1):
        gmin[:-k] = np.minimum(gmin[:-k], g[k:])
    rel = np.exp(-1 / (0.08 * SR))
    out = np.empty_like(gmin)
    v = 1.0
    for i in range(len(gmin)):
        v = gmin[i] if gmin[i] < v else rel * v + (1 - rel) * gmin[i]
        out[i] = v
    return x * out[:, None]


if __name__ == "__main__":
    buses, mix, pres = build()
    stems = os.path.join(HERE, "stems")
    os.makedirs(stems, exist_ok=True)
    for k, v in buses.items():
        write_wav(os.path.join(stems, f"ep7_{k}.wav"), v * 1.0)
    tmp = os.path.join(HERE, "_premix.wav")
    write_wav(tmp, mix)
    I, tp = measure(tmp)
    g = -14.0 - I
    mix2 = true_peak_limit(mix * db(g), -1.3)
    final = os.path.join(HERE, "ep7_final_mix.wav")
    write_wav(final, mix2)
    I2, tp2 = measure(final)
    # one corrective pass (limiting lowers loudness slightly)
    for _ in range(3):
        if abs(I2 + 14) <= 0.1:
            break
        g += (-14 - I2)
        mix2 = true_peak_limit(mix * db(g), -1.3)
        write_wav(final, mix2)
        I2, tp2 = measure(final)
        print("pass", g, I2, tp2)
    os.remove(tmp)
    # level report: music vs narration during speech / gaps
    hop = int(0.4 * SR)
    nar = buses["narration"][:, 0]
    mus = buses["music"].mean(1)
    sp = pres > 0.9
    gap = pres < 0.05
    rep = dict(integrated_lufs=I2, true_peak_dbtp=tp2,
               narration_rms_speech_db=rms_db(nar[sp]), music_rms_speech_db=rms_db(mus[sp]),
               music_rms_gaps_db=rms_db(mus[gap]),
               music_below_narration_in_speech_db=rms_db(nar[sp]) - rms_db(mus[sp]))
    json.dump(rep, open(os.path.join(HERE, "mix_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))
