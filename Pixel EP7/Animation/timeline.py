"""Pixel EP7 master timeline. All times in seconds.

The narration is the primary timing reference. Durations below are the
measured durations of the supplied files (ffprobe). The total length is
exactly 32 bars of 4/4 at ~134.97 BPM so the music loop and the picture
loop share the same boundary.
"""
import os

FPS = 30
TOTAL_FRAMES = 1707
TOTAL = TOTAL_FRAMES / FPS            # 56.9 s
BEATS = 128
BEAT = TOTAL / BEATS                  # 0.44453 s  (~134.97 BPM)
BPM = 60.0 / BEAT
BAR = BEAT * 4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NARR_DIR = os.path.join(ROOT, "Narration_Original")

# (file, start time in video, measured duration, transcript)
NARRATION = [
    ("VOICE 01.mp3", 0.25, 4.519, "One bite of a chili pepper, and suddenly your mouth feels like it's on fire!"),
    ("VOICE 02.mp3", 5.30, 6.922, "Meet capsaicin, the chemical responsible for that fiery sensation, and it's about to cause some serious confusion."),
    ("VOICE 03.mp3", 12.90, 6.609, "Capsaicin activates receptors called TRPV1, which normally detect potentially harmful heat."),
    ("VOICE 04.mp3", 20.60, 4.754, "Your nerves send burning pain signals to your brain, but there's no actual fire."),
    ("VOICE 05.mp3", 28.60, 5.878, "Your body reacts: sweat, tears, and even a runny nose. What a mess!"),
    ("VOICE 06.mp3", 37.60, 5.799, "Water may offer limited relief, but milk proteins and fats can help reduce the burning sensation."),
    ("VOICE 07.mp3", 46.80, 7.001, "That fiery feeling gradually fades. Your mouth wasn't actually on fire. So... ready for another bite?"),
]

# Subtitle cues (start, end, text) derived from forced-alignment word timings
# of each narration file (offsets added to the narration start).
def _c(vo, a, b, text):
    s = NARRATION[vo][1]
    return (round(s + a, 2), round(s + b, 2), text)

SUBS = [
    _c(0, 0.15, 1.60, "One bite of a chili pepper,"),
    _c(0, 1.60, 4.55, "and suddenly your mouth\nfeels like it's on fire!"),
    _c(1, 0.00, 3.98, "Meet capsaicin, the chemical\nresponsible for that fiery sensation,"),
    _c(1, 4.40, 6.95, "and it's about to cause\nsome serious confusion."),
    _c(2, 0.00, 3.70, "Capsaicin activates\nreceptors called TRPV1,"),
    _c(2, 3.70, 6.65, "which normally detect\npotentially harmful heat."),
    _c(3, 0.00, 3.22, "Your nerves send burning\npain signals to your brain,"),
    _c(3, 3.22, 4.80, "but there's no actual fire."),
    _c(4, 0.00, 1.60, "Your body reacts:"),
    _c(4, 1.60, 4.45, "sweat, tears,\nand even a runny nose."),
    _c(4, 4.70, 5.90, "What a mess!"),
    _c(5, 0.00, 2.10, "Water may offer limited relief,"),
    _c(5, 2.15, 5.85, "but milk proteins and fats can\nhelp reduce the burning sensation."),
    _c(6, 0.00, 2.70, "That fiery feeling gradually fades."),
    _c(6, 2.80, 4.95, "Your mouth wasn't\nactually on fire."),
    _c(6, 5.15, 7.05, "So... ready for another bite?"),
]

# Key story beats (global time)
T_BITE = BEAT * 2            # 0.889  bite crunch
T_REACT = BEAT * 5           # 2.223  eyes-wide reaction
T_ZOOM = 2.95                # crash zoom into mouth
T_MICRO = 4.25               # arrive at tongue surface
T_RECEPTOR = 12.45
T_BIND = 14.05
T_ALARM = 16.90
T_NEURAL = 20.45
T_HEAD = 23.00
T_CHAOS = 27.55
T_CELLPANIC = 30.45
T_FACE2 = 31.70
T_CELL2 = 33.35
T_REACH = 34.45
T_WATER_DRINK = 35.55
T_WATER_MICRO = 37.55
T_MILK_DRINK = 39.40
T_MILK_MICRO = 40.55
T_CALM = 46.05
T_FACE_RELIEF = 49.10
T_LOOP = 52.30
