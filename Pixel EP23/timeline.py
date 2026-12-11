"""EP23 master timeline.

Speech segments were measured from EP23_Narration.mp3 with ffmpeg silencedetect
(-35 dB, 0.25 s). Each segment was matched, in order, to the script lines of the
production prompt. Automatic speech recognition was not available in the build
environment, so the wording comes from the script and the timing from the audio.
"""

AUDIO_DURATION = 54.67
VIDEO_DURATION = 55.60   # narration + short ending sting / final frame
FPS = 30

# (start, end, text, kind)  kind: N = narrator, H = hero dialogue
LINES = [
    (0.00, 2.62, "The little swimmer crash-lands in a toilet bowl.", "N"),
    (3.09, 6.64, "Oh come on... this is the worst vacation spot ever.", "H"),
    (7.13, 11.92, "Around him float chili pieces, basil leaves, corn kernels, and mystery debris.", "N"),
    (12.36, 14.68, "Why is there a whole salad in the toilet?!", "H"),
    (15.10, 16.86, "A strange bacterium pops up.", "N"),
    (17.31, 19.73, "Feces contain huge numbers of bacteria.", "N"),
    (20.05, 22.61, "Some, like E. coli, normally live in the gut.", "N"),
    (23.06, 25.77, "And somehow this place still has bad reviews.", "H"),
    (26.22, 29.93, "He jumps across a floating basil leaf and dodges a giant corn kernel.", "N"),
    (30.34, 35.91, "Some food, like corn shells and tough plant fibers, can pass through digestion without fully breaking down.", "N"),
    (36.38, 39.08, "Great. Even the vegetables survived better than me.", "H"),
    (39.57, 41.61, "Suddenly, everything starts spinning.", "N"),
    (42.11, 42.79, "The flush!", "N"),
    (43.16, 46.87, "The whole disgusting world gets sucked into a swirling vortex.", "N"),
    (47.30, 51.81, "I survived ants, monsters, and beer... just to die in a toilet?!", "H"),
    (52.22, 54.41, "Worst. Adventure. Ever.", "H"),
]

# Scene boundaries (seconds)
SCENES = [
    ("S01_worst_landing",      0.00,  7.13),
    ("S02_toilet_jungle",      7.13, 15.10),
    ("S03_meet_the_locals",   15.10, 25.95),
    ("S04_toilet_parkour",    25.95, 30.34),
    ("S05_science_swamp",     30.34, 39.40),
    ("S06_apocalypse_warning", 39.40, 43.16),
    ("S07_flush_vortex",      43.16, 47.30),
    ("S08_final_doom",        47.30, VIDEO_DURATION),
]


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "Subtitles", "Pixel_EP23_EN.srt"), "w") as f:
        for i, (a, b, txt, _) in enumerate(LINES, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b + 0.15)}\n{txt}\n\n")
    with open(os.path.join(here, "Audio_Original", "EP23_Master_Timeline.md"), "w") as f:
        f.write("# EP23 master timeline\n\nSource: Audio_Original/EP23_Narration.mp3, duration 54.67 s, mono 44.1 kHz.\n\n")
        f.write("Timing comes from silence detection on the recording. The wording follows the production script, "
                "because speech recognition was not available in the build environment.\n\n")
        f.write("| # | Start | End | Voice | Line |\n|---|---|---|---|---|\n")
        for i, (a, b, txt, k) in enumerate(LINES, 1):
            f.write(f"| {i} | {a:.2f} | {b:.2f} | {'Narrator' if k == 'N' else 'Hero'} | {txt} |\n")
        f.write("\n## Scenes\n\n| Scene | Start | End |\n|---|---|---|\n")
        for n, a, b in SCENES:
            f.write(f"| {n} | {a:.2f} | {b:.2f} |\n")
    print("ok")
