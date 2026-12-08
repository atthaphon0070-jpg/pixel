"""BioPixel EP17 - master timeline.

All times are seconds on the ORIGINAL narration (Audio_Original/EP17_Narration.mp3,
52.04 s).  Sentence boundaries were measured with silence detection
(-38 dB / 0.18 s) and word onsets with an offline PocketSphinx alignment pass.
The narration is never edited; everything else is placed against it.
"""

FPS = 30
DURATION = 53.0            # narration 52.04 s + short musical tail
NARRATION = "Audio_Original/EP17_Narration.mp3"

# (start, end, speaker, text) -- one entry per spoken sentence
SENTENCES = [
    (0.05, 2.47, "N", "Millions of tiny swimmers\nrush forward."),
    (2.84, 6.38, "N", "But suddenly, our little hero crashes into a transparent wall!"),
    (6.70, 8.41, "HERO", "OUCH! Who put that there?!"),
    (8.81, 10.26, "N", "He's trapped inside a condom."),
    (10.69, 13.69, "N", "He swims left, right, and straight into the wall again."),
    (14.13, 15.61, "HERO", "Great. We're in prison."),
    (16.00, 18.36, "N", "Suddenly, the condom accidentally tears."),
    (18.65, 20.82, "N", "A powerful current carries him through the opening."),
    (21.24, 22.32, "HERO", "FREEDOM!"),
    (22.72, 24.95, "N", "Now inside the female reproductive tract…"),
    (24.95, 29.37, "N", "He dodges obstacles, passes through the cervix, and continues toward the fallopian tube."),
    (29.78, 33.45, "N", "Against incredible odds, he finally discovers a glowing egg."),
    (33.85, 34.87, "EGG", "What took you so long?"),
    (35.25, 36.93, "HERO", "Long story. There was a wall."),
    (37.37, 40.43, "N", "Their cell membranes fuse, and fertilization begins."),
    (40.85, 45.32, "N", "A broken condom can lead to an unintended pregnancy, although it doesn't happen every time."),
    (45.82, 46.87, "N", "Several weeks later…"),
    (47.26, 49.26, "N", "Two lines appear on a pregnancy test."),
    (49.62, 51.76, "N", "Well... that escape changed everything."),
]

# Phrase-level subtitle cues (start, end, text); "\n" forces a line break.
SUBS = [
    (0.05, 2.55, "Millions of tiny swimmers\nrush forward."),
    (2.84, 6.45, "But suddenly, our little hero crashes\ninto a transparent wall!"),
    (6.70, 7.42, "OUCH!"),
    (7.45, 8.60, "Who put that there?!"),
    (8.81, 10.40, "He's trapped inside a condom."),
    (10.69, 13.85, "He swims left, right, and straight\ninto the wall again."),
    (14.13, 15.75, "Great. We're in prison."),
    (16.00, 18.50, "Suddenly, the condom\naccidentally tears."),
    (18.65, 20.95, "A powerful current carries him\nthrough the opening."),
    (21.24, 22.45, "FREEDOM!"),
    (22.72, 24.93, "Now inside the female\nreproductive tract…"),
    (24.95, 26.25, "He dodges obstacles,"),
    (26.25, 27.50, "passes through the cervix,"),
    (27.50, 29.50, "and continues toward\nthe fallopian tube."),
    (29.78, 33.55, "Against incredible odds, he finally\ndiscovers a glowing egg."),
    (33.85, 35.00, "What took you so long?"),
    (35.25, 37.05, "Long story. There was a wall."),
    (37.37, 40.60, "Their cell membranes fuse,\nand fertilization begins."),
    (40.85, 43.70, "A broken condom can lead\nto an unintended pregnancy,"),
    (43.75, 45.50, "although it doesn't happen\nevery time."),
    (45.82, 47.05, "Several weeks later…"),
    (47.26, 49.45, "Two lines appear\non a pregnancy test."),
    (49.62, 52.00, "Well... that escape\nchanged everything."),
]

# Character lip-sync windows (mouth only moves for the speaking character)
HERO_TALK = [(6.70, 7.28), (7.49, 8.41), (14.13, 15.61), (21.24, 22.32),
             (35.25, 36.03), (36.24, 36.93)]
EGG_TALK = [(33.85, 34.87)]

# Scene table (start, end, id)
SCENES = [
    (0.00, 8.45, "s01_collision"),
    (8.45, 10.55, "s02_prison_reveal"),
    (10.55, 15.95, "s03_escape_plan"),
    (15.95, 22.40, "s04_accidental_tear"),
    (22.40, 24.95, "s05_anatomy"),
    (24.95, 29.70, "s06_obstacle_course"),
    (29.70, 37.37, "s07_golden_egg"),
    (37.37, 40.80, "s08_fertilization"),
    (40.80, 45.75, "s09_consequence"),
    (45.75, 53.00, "s10_two_lines"),
]

# Key action beats used by both picture and sound
IMPACT_1 = 4.45          # first crash into the barrier
BONK_L = 11.55           # "left"
BONK_R = 12.20           # "right"
BONK_U = 13.15           # "...into the wall again"
RUMBLE = 16.00           # "Suddenly"
TEAR = 17.55             # opening appears ("tears" ~17.8)
CURRENT = 18.65
EXIT = 20.55
FREEDOM = 21.24

SFX = [
    (0.00, "whoosh_long"), (3.90, "dash"), (IMPACT_1, "bonk_big"), (IMPACT_1 + 0.05, "boing"),
    (4.95, "zoom_cut"), (6.70, "accent_hit"),
    (8.45, "pullback"), (9.70, "label_pop"), (10.30, "zoom_in"),
    (11.10, "swish"), (BONK_L, "bonk"), (11.72, "swish"), (BONK_R, "bonk"),
    (12.40, "swish"), (BONK_U, "bonk_big"), (BONK_U + 0.05, "boing"),
    (14.10, "sad_slide"),
    (RUMBLE, "rumble"), (TEAR, "membrane_open"), (CURRENT, "current"),
    (EXIT, "whoosh_long"), (FREEDOM, "accent_hit"),
    (22.40, "zoom_cut"), (22.85, "label_pop"), (23.15, "label_pop"), (23.45, "label_pop"),
    (23.75, "label_pop"), (24.05, "label_pop"), (24.55, "crash_zoom"),
    (25.45, "dodge"), (25.95, "dodge"), (26.35, "label_pop"), (26.80, "whoosh_short"),
    (27.35, "dodge"), (27.55, "label_pop"), (27.85, "dodge"), (28.30, "whoosh_short"), (28.55, "label_pop"),
    (29.75, "shimmer"), (31.30, "shimmer"), (32.60, "zoom_cut"),
    (34.90, "pause_tick"), (36.95, "pause_tick"),
    (38.25, "fusion"), (39.05, "fusion_ring"), (39.60, "fusion_ring"),
    (40.85, "zoom_cut"), (41.25, "label_pop"), (42.20, "label_pop"), (43.00, "label_pop"),
    (43.80, "label_pop"), (44.50, "label_pop"),
    (45.80, "calendar"), (47.25, "zoom_cut"), (47.80, "line_blip"), (48.60, "line_blip"),
    (48.95, "surprise"), (49.62, "zoom_cut"),
]
