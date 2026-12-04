"""Master timeline for Bio Pixel EP5 — splinter under the skin.

All times in seconds. The narration files are the timing reference: each
VOICE file is placed at VOICE_START[i] and never stretched or edited.
Word timings come from offline forced alignment of the original files.
"""

FPS = 30
DURATION = 58.0            # 29 bars at 120 BPM -> clean musical loop
BPM = 120.0
BEAT = 60.0 / BPM
W, H = 1080, 1920          # output
PW, PH = 360, 640          # native pixel-art canvas (3x nearest upscale)

IMPACT_T = 1.5             # splinter penetrates fingertip (on beat 4)
EXTRACT_T = 41.0           # splinter leaves the skin (on beat, in the narration pause)

# measured durations (ffprobe) of the untouched originals
VOICE_DUR = [6.034, 6.426, 4.519, 5.799, 6.113, 6.922, 6.844]
VOICE_START = [1.80, 8.00, 15.50, 20.60, 29.00, 38.00, 46.50]

# Accurate transcript (offline ASR + grammar-constrained alignment).
TRANSCRIPT = [
    "Ouch! A tiny piece of wood just invaded your body. But what happens beneath your skin?",
    "The splinter pierces your protective skin barrier, damaging nearby cells and triggering sensitive nerve endings.",
    "Injured cells release chemical signals, calling your immune system into action.",
    "Immune cells rush toward the injury, clearing damaged material and fighting any invading bacteria.",
    "But the wooden splinter can remain trapped, causing inflammation, swelling, and sometimes infection.",
    "Remove an exposed splinter with clean tweezers, then wash the area. Deep splinters may need medical care.",
    "Over time, surviving skin cells rebuild the damaged area. Your microscopic repair team gets to work.",
]

# Subtitle cues: (voice index, start within file, end within file, text)
CUES = [
    (0, 0.00, 0.70, "Ouch!"),
    (0, 1.05, 3.40, "A tiny piece of wood\njust invaded your body."),
    (0, 3.90, 6.03, "But what happens\nbeneath your skin?"),
    (1, 0.00, 2.70, "The splinter pierces your\nprotective skin barrier,"),
    (1, 2.90, 6.42, "damaging nearby cells and\ntriggering sensitive nerve endings."),
    (2, 0.00, 2.30, "Injured cells release\nchemical signals,"),
    (2, 2.40, 4.52, "calling your immune\nsystem into action."),
    (3, 0.00, 1.95, "Immune cells rush\ntoward the injury,"),
    (3, 2.15, 5.80, "clearing damaged material and\nfighting any invading bacteria."),
    (4, 0.00, 2.30, "But the wooden splinter\ncan remain trapped,"),
    (4, 2.45, 6.11, "causing inflammation, swelling,\nand sometimes infection."),
    (5, 0.00, 2.95, "Remove an exposed splinter\nwith clean tweezers,"),
    (5, 3.05, 4.25, "then wash the area."),
    (5, 4.65, 6.92, "Deep splinters may\nneed medical care."),
    (6, 0.00, 3.60, "Over time, surviving skin cells\nrebuild the damaged area."),
    (6, 4.05, 6.84, "Your microscopic repair\nteam gets to work."),
]


def cues_abs():
    out = []
    for vi, a, b, txt in CUES:
        s = VOICE_START[vi]
        out.append((s + a, s + b, txt))
    return out


# Scene boundaries (absolute seconds)
SCENES = [
    ("accident", 0.0, 4.0),
    ("intruder", 4.0, 12.0),
    ("alarm", 12.0, 18.0),
    ("immune", 18.0, 29.0),
    ("remains", 29.0, 38.0),
    ("extraction", 38.0, 46.0),
    ("repair", 46.0, 53.5),
    ("loop", 53.5, 58.0),
]
