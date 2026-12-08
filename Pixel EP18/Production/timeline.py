# Sentence-level master timeline measured from Audio_Original/EP18_Narration.mp3 (51.49 s).
# Times in seconds; detected by silence analysis + speech recognition.
NARRATION_DURATION = 51.487
VIDEO_DURATION = 53.5          # narration + short comedic resolution / caption tail
FPS = 30

LINES = [  # start, end, speaker, text
    (0.00, 1.38, "narrator", "Everything seems peaceful."),
    (1.94, 4.67, "narrator", "Until a mysterious object descends from above."),
    (5.29, 7.02, "narrator", "The little swimmer looks up in horror."),
    (7.54, 9.38, "hero", "ALIENS! EVERYBODY RUN!"),
    (9.85, 12.59, "narrator", "He swims as fast as he can, dodging obstacles."),
    (12.99, 16.04, "narrator", "But the mysterious object catches him and sucks him inside."),
    (16.54, 18.15, "hero", "PLEASE DON'T EXPERIMENT ON ME!"),
    (18.73, 22.62, "narrator", "Through the transparent walls, he sees enormous creatures wearing masks."),
    (23.12, 25.68, "hero", "Yep... I'm definitely getting dissected."),
    (26.22, 26.69, "narrator", "But wait!"),
    (27.12, 28.09, "narrator", "These aren't aliens."),
    (28.50, 32.40, "narrator", "They're scientists performing a fertility treatment called ICSI."),
    (32.92, 36.77, "narrator", "A microscopic needle delivers a single sperm directly into an egg."),
    (37.28, 40.83, "narrator", "Suddenly, he finds himself facing a gigantic golden cell."),
    (41.41, 43.75, "hero", "Wait... I could've skipped all that swimming?!"),
    (44.35, 47.18, "narrator", "The next day, the scientists confirm fertilization."),
    (47.58, 48.86, "narrator", "Not an alien invasion."),
    (49.23, 51.49, "narrator", "Just the weirdest shortcut of his life."),
]
ICSI_WORD = 31.20   # the spoken word "ICSI" (energy analysis)
HERO_DIALOGUE = [(7.54, 9.38), (16.54, 18.15), (23.12, 25.68), (41.41, 41.82), (42.20, 43.75)]

# Subtitle cues (phrase level, <=2 lines)
SUBS = [
    (0.00, 1.60, "Everything seems peaceful."),
    (1.94, 4.85, "Until a mysterious object\ndescends from above."),
    (5.29, 7.20, "The little swimmer\nlooks up in horror."),
    (7.54, 8.40, "ALIENS!"),
    (8.40, 9.60, "EVERYBODY RUN!"),
    (9.85, 12.80, "He swims as fast as he can,\ndodging obstacles."),
    (12.99, 14.40, "But the mysterious object"),
    (14.40, 16.25, "catches him and\nsucks him inside."),
    (16.54, 18.35, "PLEASE DON'T\nEXPERIMENT ON ME!"),
    (18.73, 20.60, "Through the transparent walls,"),
    (20.60, 22.85, "he sees enormous creatures\nwearing masks."),
    (23.12, 25.90, "Yep... I'm definitely\ngetting dissected."),
    (26.22, 26.90, "But wait!"),
    (27.12, 28.30, "These aren't aliens."),
    (28.50, 30.30, "They're scientists performing"),
    (30.30, 32.60, "a fertility treatment\ncalled ICSI."),
    (32.92, 34.80, "A microscopic needle delivers"),
    (34.80, 37.00, "a single sperm\ndirectly into an egg."),
    (37.28, 41.05, "Suddenly, he finds himself facing\na gigantic golden cell."),
    (41.41, 42.10, "Wait..."),
    (42.20, 44.00, "I could've skipped\nall that swimming?!"),
    (44.35, 47.38, "The next day, the scientists\nconfirm fertilization."),
    (47.58, 49.05, "Not an alien invasion."),
    (49.23, 51.60, "Just the weirdest shortcut\nof his life."),
]
