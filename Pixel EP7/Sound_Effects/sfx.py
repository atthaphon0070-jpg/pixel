"""Synthesised comedic / biological sound effects for Pixel EP7.

Every effect is generated procedurally (original). Produces separate buses:
sfx (comedic + transitions + biological) and ambience.
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Animation"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Music"))
import timeline as TL
from music import SR, N, put, fft_filter, osc, write_wav, kick

rng = np.random.default_rng(99)


def tt(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return rng.standard_normal(int(d * SR))


def crunch(d=0.16, bright=1.0):
    t = tt(d)
    s = np.zeros_like(t)
    for k in range(10):
        i = int(rng.uniform(0, 0.6) * len(t))
        L = int(0.012 * SR)
        s[i:i + L] += rng.standard_normal(min(L, len(t) - i)) * np.exp(-np.arange(min(L, len(t) - i)) / (0.003 * SR))
    s = fft_filter(s + noise(d) * 0.3 * np.exp(-t * 30), lo=900 * bright, hi=9000)
    return s * np.exp(-t * 10)


def chew():
    t = tt(0.14)
    return fft_filter(noise(0.14), lo=300, hi=2500) * np.sin(np.pi * t / 0.14) ** 2 * 0.5


def whoosh(d=0.35, f0=400, f1=3000, up=True):
    t = tt(d)
    x = noise(d)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    # sweep approximated by summing band-filtered segments
    out = np.zeros_like(x)
    segs = 8
    for k in range(segs):
        fc = f0 * (f1 / f0) ** (k / (segs - 1)) if up else f1 * (f0 / f1) ** (k / (segs - 1))
        g = np.exp(-0.5 * (np.log(np.maximum(f, 1) / fc) / 0.5) ** 2)
        y = np.fft.irfft(X * g, len(x))
        w = np.exp(-0.5 * ((t - d * (k + 0.5) / segs) / (d / segs)) ** 2)
        out += y * w
    return out * np.sin(np.pi * t / d) ** 1.5


def boing(f=300, d=0.35, depth=0.5):
    t = tt(d)
    fr = f * (1 + depth * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 6)) * (1 + 0.6 * t)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 7)


def slide(f0, f1, d):
    t = tt(d)
    fr = f0 * (f1 / f0) ** (t / d)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.sin(np.pi * t / d) ** 0.5


def blip(f, d=0.08, kind="sq"):
    t = tt(d)
    return osc(kind, f * (1 + 0.5 * t / d), len(t), 0.5) * np.exp(-t * 30) * 0.5


def zap(d=0.25):
    t = tt(d)
    fr = 300 + 2200 * (t / d) ** 1.5
    s = osc("sq", fr, len(t), 0.3) * 0.4 + np.sin(2 * np.pi * np.cumsum(fr * 0.5) / SR) * 0.6
    return fft_filter(s, hi=5000) * np.exp(-t * 6)


def click():
    t = tt(0.05)
    return np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 120) + fft_filter(noise(0.05), lo=3000) * np.exp(-t * 200) * 0.5


def chime(f=1046.5, d=1.4):
    t = tt(d)
    mod = np.sin(2 * np.pi * f * 1.4 * t) * 2.0 * np.exp(-t * 3)
    s = np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 3.2)
    s += 0.5 * np.sin(2 * np.pi * f * 2.01 * t) * np.exp(-t * 5)
    return s * 0.5


def gulp():
    t = tt(0.22)
    fr = 180 + 160 * np.sin(np.pi * t / 0.22)
    return (np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.sin(np.pi * t / 0.22) ** 2 +
            fft_filter(noise(0.22), hi=600) * 0.3 * np.sin(np.pi * t / 0.22))


def pour(d=1.2, bright=1.0):
    t = tt(d)
    s = fft_filter(noise(d), lo=600 * bright, hi=6000 * bright) * 0.35
    for k in range(int(30 * d)):
        i = int(rng.uniform(0, d - 0.06) * SR)
        f = rng.uniform(500, 1400) * bright
        bt = tt(0.05)
        s[i:i + len(bt)] += np.sin(2 * np.pi * np.cumsum(f * (1 + 2 * bt / 0.05)) / SR) * np.exp(-bt * 60) * 0.6
    return s * np.sin(np.pi * t / d) ** 0.4


def alarm(d=1.6):
    t = tt(d)
    f = np.where((t * 4) % 1 < 0.5, 880, 660)
    s = osc("sq", f, len(t), 0.5) * 0.5
    return fft_filter(s, hi=3500) * np.minimum(1, (d - t) * 4)


def thump(f=55, d=0.5):
    t = tt(d)
    fr = f + 80 * np.exp(-t * 20)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 6)


def pop():
    t = tt(0.07)
    fr = 600 * (1 + 3 * t / 0.07)
    return np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-t * 50)


def splat():
    t = tt(0.35)
    return fft_filter(noise(0.35), lo=200, hi=3000) * np.exp(-t * 12) + thump(70, 0.35) * 0.6


def bubble_bed(d, rate=8, fmin=400, fmax=1200, lvl=0.25):
    s = np.zeros(int(d * SR))
    for k in range(int(rate * d)):
        i = int(rng.uniform(0, d - 0.08) * SR)
        f = rng.uniform(fmin, fmax)
        bt = tt(0.07)
        seg = np.sin(2 * np.pi * np.cumsum(f * (1 + 1.6 * bt / 0.07)) / SR) * np.exp(-bt * 45)
        s[i:i + len(bt)] += seg * lvl
    return s


def build():
    sfx = np.zeros(N)
    amb = np.zeros(N)

    def at(t, sig, g):
        put(sfx, t, sig * g)
    # ---- Scene 1: chili attack
    at(TL.T_BITE - 0.01, crunch(0.18), 0.9)
    at(TL.T_BITE, thump(50, 0.5), 0.8)
    for k in range(5):
        at(1.05 + k * TL.BEAT * 0.5 + rng.uniform(-0.02, 0.02), chew(), 0.45)
    at(TL.T_REACT - 0.02, boing(420, 0.3, 0.3), 0.33)
    at(TL.T_REACT, thump(45, 0.6), 0.75)
    at(TL.T_REACT + 0.05, slide(500, 1600, 0.25), 0.18)
    at(TL.T_ZOOM, whoosh(1.25, 200, 4000), 0.6)
    at(TL.T_MICRO - 0.05, pop(), 0.5)
    # ---- Scene 2: molecules
    for k, t0 in enumerate((5.0, 5.9, 6.8, 7.6, 8.9, 9.8)):
        at(t0, blip(880 * 2 ** (k % 3 / 12 * 4), 0.09, "tri"), 0.35)
    at(8.32, slide(300, 520, 0.18), 0.25)
    at(8.62, slide(330, 560, 0.18), 0.25)
    at(10.65, gulp(), 0.3)
    at(11.3, whoosh(1.0, 1500, 250, up=False), 0.5)
    # ---- Scene 3: TRPV1
    at(TL.T_BIND - 0.03, click(), 0.6)
    at(TL.T_BIND, zap(0.35), 0.45)
    for k in range(10):
        at(TL.T_BIND + 0.35 + k * 0.25, blip(1400 + 200 * (k % 3), 0.05, "sin"), 0.15)
    at(TL.T_ALARM, alarm(1.6), 0.16)
    at(TL.T_ALARM, thump(48, 0.7), 0.9)
    at(TL.T_ALARM + 0.32, boing(500, 0.25, 0.4), 0.35)
    at(TL.T_ALARM + 0.52, boing(620, 0.25, 0.4), 0.35)
    for b in (16.55, 16.75, 17.1, 17.3):
        at(b, zap(0.18), 0.2)
    # ---- Scene 4: neural
    at(TL.T_NEURAL, whoosh(0.5, 600, 5000), 0.6)
    for k in range(10):
        at(TL.T_NEURAL + 0.1 + k * 0.25, zap(0.12), 0.18)
    for k in range(4):
        at(TL.T_HEAD + 0.25 + k * 0.28, blip(700 + 120 * k, 0.07, "sq"), 0.15)
    at(TL.T_HEAD + 0.95, thump(40, 0.9), 0.6)
    at(24.2, pop(), 0.4)
    at(24.25, chime(1567.98, 0.6), 0.18)
    # ---- Scene 5: chaos
    for k in range(6):
        at(TL.T_CHAOS + 0.1 + k * 0.22, boing(300 + 80 * (k % 4), 0.25, 0.5), 0.25)
    for tt_ in (30.10, 30.95, 31.75):
        at(tt_, thump(80, 0.25), 0.35)
        at(tt_, whoosh(0.18, 2000, 600, up=False), 0.3)
    at(30.3, blip(1800, 0.06, "sin"), 0.2)          # sweat drip
    at(31.1, blip(1500, 0.06, "sin"), 0.2)          # tear drip
    at(31.95, slide(900, 500, 0.3), 0.15)           # sniffle-ish slide
    at(33.85, splat(), 0.5)
    at(33.9, slide(1200, 300, 0.5), 0.2)
    at(TL.T_REACH, whoosh(0.3, 400, 3500), 0.6)
    at(TL.T_REACH + 0.5, click(), 0.35)            # glass grab
    # ---- Scene 6: water vs milk
    at(TL.T_WATER_DRINK + 0.3, pour(1.1, 1.0), 0.35)
    for k in range(3):
        at(TL.T_WATER_DRINK + 0.45 + k * 0.4, gulp(), 0.45)
    at(TL.T_WATER_MICRO, whoosh(1.2, 250, 1500), 0.55)
    at(TL.T_WATER_MICRO, pour(1.5, 0.7), 0.3)
    at(38.7, slide(500, 350, 0.3), 0.15)           # "meh"
    at(TL.T_MILK_DRINK + 0.15, pour(0.8, 0.6), 0.3)
    for k in range(2):
        at(TL.T_MILK_DRINK + 0.35 + k * 0.38, gulp(), 0.3)
    at(TL.T_MILK_MICRO - 0.1, whoosh(0.9, 3000, 300, up=False), 0.32)
    at(TL.T_MILK_MICRO, pour(1.6, 0.5), 0.18)
    for k in range(5):
        at(41.75 + k * 0.32, pop(), 0.25)
    at(44.6, chime(1318.5, 1.2), 0.22)
    # ---- Scene 7: relief
    at(TL.T_CALM, whoosh(0.3, 1500, 500, up=False), 0.4)
    at(TL.T_CALM + 0.85, fft_filter(noise(0.6), lo=400, hi=2500) * np.sin(np.pi * tt(0.6) / 0.6) ** 2 * 0.3, 0.4)   # sigh puff
    at(TL.T_CALM + 1.0, chime(1046.5, 1.6), 0.25)
    at(TL.T_FACE_RELIEF, whoosh(0.25, 800, 2500), 0.35)
    at(TL.T_FACE_RELIEF + 0.3, chime(2093.0, 0.9), 0.12)
    # ---- Scene 8: loop
    at(TL.T_LOOP, whoosh(0.25, 2500, 700, up=False), 0.35)
    at(53.75, boing(700, 0.18, 0.2), 0.3)
    at(54.25, gulp(), 0.35)
    at(55.2, blip(1200, 0.07, "tri"), 0.2)

    # ---- ambience
    def bed(d, lo, hi, lvl):
        return fft_filter(noise(d), lo=lo, hi=hi) * lvl
    # face scenes: soft warm room tone; micro scenes: organic low rumble + bubbles
    micro = [(TL.T_MICRO, TL.T_NEURAL), (TL.T_NEURAL, TL.T_CHAOS), (TL.T_CHAOS, 29.05), (TL.T_WATER_MICRO, TL.T_MILK_DRINK),
             (TL.T_MILK_MICRO, TL.T_FACE_RELIEF)]
    for a, b in micro:
        d = b - a
        s = bed(d, 40, 300, 0.25) + bubble_bed(d, 6, 300, 900, 0.12)
        fade = np.minimum(1, np.minimum(tt(d) / 0.15, (d - tt(d)) / 0.15))
        put(amb, a, s * fade)
    room = bed(TL.TOTAL, 80, 1500, 0.04)
    amb += room[:N]
    return sfx, amb


if __name__ == "__main__":
    sfx, amb = build()
    np.save(os.path.join(HERE, "sfx_bus.npy"), sfx.astype(np.float32))
    np.save(os.path.join(HERE, "ambience_bus.npy"), amb.astype(np.float32))
    write_wav(os.path.join(HERE, "ep7_sfx.wav"), sfx / np.max(np.abs(sfx)) * 0.9)
    write_wav(os.path.join(HERE, "ep7_ambience.wav"), amb / np.max(np.abs(amb)) * 0.9)
    print("sfx ok")
