"""Master timeline for Pixel EP8. All times in seconds.

The video is exactly 32 musical bars long so the soundtrack loops seamlessly.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

FPS = 30
TOTAL_FRAMES = 1740                 # 58.0 s
DURATION = TOTAL_FRAMES / FPS
BARS = 32
BEATS = BARS * 4
BEAT = DURATION / BEATS             # 0.453125 s  (~132.4 BPM)
BAR = BEAT * 4
BPM = 60.0 / BEAT

# Low-resolution pixel canvas, upscaled x3 with nearest neighbour to 1080x1920
LW, LH = 360, 640
SCALE = 3
W, H = LW * SCALE, LH * SCALE

# Original narration: file, start time in the edit, measured duration
NARRATION = [
    ("VOICE 01.mp3", 0.30, 4.833),
    ("VOICE 02.mp3", 5.90, 4.049),
    ("VOICE 03.mp3", 11.30, 5.799),
    ("VOICE 04.mp3", 18.60, 5.329),
    ("VOICE 05.mp3", 31.10, 5.642),
    ("VOICE 06.mp3", 40.30, 5.799),
    ("VOICE 07.mp3", 49.25, 7.079),
]

# Subtitle cues: (narration index, local start, local end, text).
# Local times come from measured pauses in each file.
CUES = [
    (0, 0.00, 1.54, "How does an erection happen?"),
    (0, 2.05, 4.66, "It all begins with a signal\ninside your nervous system."),
    (1, 0.00, 3.85, "Sensory nerves can trigger an automatic\nresponse through the spinal cord."),
    (2, 0.00, 2.45, "A chemical messenger\ncalled nitric oxide"),
    (2, 2.45, 5.56, "helps smooth muscles relax\nand blood vessels widen."),
    (3, 0.00, 3.62, "Suddenly, more blood flows\ninto special spongy tissue,"),
    (3, 3.90, 5.10, "causing it to expand."),
    (4, 0.00, 3.55, "As the tissue expands,\nnearby veins become compressed,"),
    (4, 3.78, 5.43, "slowing the flow of blood out."),
    (5, 0.00, 3.32, "When the signals decrease,\nblood gradually flows out"),
    (5, 3.49, 5.63, "and the tissue returns\nto its resting state."),
    (6, 0.00, 3.80, "It's a natural body response that can\neven happen without sexual thoughts."),
    (6, 4.20, 6.95, "Amazing teamwork between\nnerves and blood vessels."),
]


def bars(n):
    return n * BAR


# Scene boundaries (aligned to bars where possible)
SCENES = [
    ("S1_signal_hook",   0.0,        bars(3)),     # 0.00 - 5.44
    ("S2_nervous",       bars(3),    bars(6)),     # 5.44 - 10.88
    ("S3_gates",         bars(6),    bars(10)),    # 10.88 - 18.13
    ("S4_rush",          bars(10),   bars(17)),    # 18.13 - 30.81
    ("S5_expansion",     bars(17),   bars(22)),    # 30.81 - 39.88
    ("S6_back_normal",   bars(22),   bars(27)),    # 39.88 - 48.94
    ("S7_reveal",        bars(27),   56.55),       # 48.94 - 56.55
    ("S8_loop",          56.55,      DURATION),    # 56.55 - 58.00
]


def subtitle_cues():
    out = []
    for idx, a, b, text in CUES:
        st = NARRATION[idx][1]
        out.append((st + a, st + b, text))
    return out
