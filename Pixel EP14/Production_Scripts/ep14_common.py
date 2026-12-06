"""BioPixel EP14 - Stuck Between Teeth : shared timeline, palette and pixel font.

All times are in seconds and were measured from the real narration
(forced alignment, see Subtitles/word_alignment.json).
"""

FPS = 30
END = 52.3            # narration ends at ~50.7 s; short chaotic tail after "over"
LOW_W, LOW_H = 180, 320   # pixel canvas (each pixel = 6x6 at 1080x1920)
OUT_W, OUT_H = 1080, 1920

# ---- story beats (from narration word timings) ----
T = dict(
    phew=4.45, finally1=5.35, safe=6.25,
    but=7.70, hiding=8.29, leftover=9.65, bacteria=11.11,
    suddenly=12.25, shadow=13.67, appears=14.14,
    wait=15.10, what=15.69,
    massive=17.13, toothpick=17.79, crashing=18.57, gap=19.43,
    dodges=21.50, hides=22.17, food_hide=23.13,
    pulls=24.45, away=24.76, somehow=25.55, survived=26.41,
    sci=27.25, food=27.63, plaque=28.68, collect=29.26, cavities=31.50,
    gum=32.23, clean=33.45, important=35.66, back=36.45,
    smiles=37.37, relief=38.09, finally2=38.97, over1=40.10,
    then=41.23, giant=42.16, floss=43.50, slides=43.85, teeth2=44.67,
    oh=45.48, comeon=46.15, andjust=47.08, vacation=48.59, over2=50.09,
)

# subtitles (exact narration, split for 2-line mobile readability)
CUES = [
    (0.00, 3.95, "One tiny swimmer gets trapped between two enormous teeth."),
    (4.35, 7.45, "“Phew… finally, a safe place!”"),
    (7.65, 9.60, "But this little hiding spot is full of"),
    (9.60, 12.00, "leftover food and hungry bacteria."),
    (12.15, 14.85, "Suddenly, a giant shadow appears…"),
    (15.00, 16.95, "Wait… what is that?!"),
    (17.05, 19.90, "A massive toothpick comes crashing into the gap!"),
    (20.15, 21.97, "The little swimmer desperately dodges"),
    (21.97, 23.70, "and hides behind a piece of food."),
    (23.85, 25.30, "The toothpick pulls away."),
    (25.45, 27.25, "Somehow… he survived."),
    (27.55, 30.45, "Food and bacterial plaque can collect between teeth,"),
    (30.50, 33.20, "increasing the risk of cavities and gum inflammation."),
    (33.35, 36.40, "That’s why cleaning between your teeth is so important."),
    (36.60, 38.75, "The little swimmer smiles with relief."),
    (38.85, 40.90, "“Finally, it’s over!”"),
    (41.15, 43.80, "Then a giant piece of dental floss"),
    (43.80, 45.30, "slides between the teeth."),
    (45.40, 46.80, "“Oh, COME ON!”"),
    (46.95, 50.85, "And just like that, his little vacation is officially over."),
]

# ---- palette ----
P = dict(
    void=(24, 8, 22), mouth=(70, 18, 38), mouth2=(104, 30, 52), palate=(150, 52, 72),
    light=(214, 120, 128),
    gapbg=(62, 16, 34), gapbg2=(84, 24, 44),
    en_hi=(255, 252, 240), en_lt=(246, 238, 218), en_md=(224, 212, 186),
    en_sh=(184, 176, 166), en_bl=(150, 158, 186), en_dk=(92, 80, 92),
    gum=(214, 92, 112), gum_dk=(160, 50, 80), gum_lt=(240, 142, 152), gum_red=(232, 40, 60),
    plq=(222, 198, 104), plq_dk=(178, 146, 66), plq_lt=(244, 226, 150),
    wet=(206, 232, 255), wet2=(150, 196, 236),
    fd_br=(156, 98, 50), fd_dk=(104, 62, 32), fd_lt=(204, 148, 86),
    leaf=(84, 160, 64), leaf_dk=(46, 104, 42), carrot=(236, 124, 40), carrot_dk=(180, 80, 30),
    bg1=(112, 204, 122), bg1d=(54, 136, 78), bp1=(176, 116, 216), bp1d=(108, 68, 152),
    bo1=(246, 170, 70), bo1d=(178, 100, 40),
    sw=(244, 247, 255), sw_hi=(255, 255, 255), sw_sh=(204, 212, 232), sw_ol=(36, 40, 66),
    cheek=(255, 160, 180), eye=(20, 20, 36),
    wood=(218, 172, 110), wood_lt=(240, 204, 146), wood_dk=(170, 124, 74), wood_ol=(96, 62, 36),
    fl=(240, 248, 255), fl_md=(186, 214, 240), fl_dk=(116, 148, 196), fl_ol=(60, 78, 120),
    ui_bg=(18, 22, 48), ui_grid=(30, 38, 74), ui_hi=(255, 236, 120), ui_red=(255, 76, 90),
    ui_grn=(110, 236, 130), white=(255, 255, 255), black=(0, 0, 0),
)

# ---- 5x7 pixel font for in-world labels ----
_G = {
    'A': [" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    'B': ["#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "],
    'C': [" ####", "#    ", "#    ", "#    ", "#    ", "#    ", " ####"],
    'D': ["#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### "],
    'E': ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"],
    'F': ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "],
    'G': [" ####", "#    ", "#    ", "#  ##", "#   #", "#   #", " ####"],
    'H': ["#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    'I': ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "#####"],
    'K': ["#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"],
    'L': ["#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"],
    'M': ["#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"],
    'N': ["#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"],
    'O': [" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    'P': ["#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "],
    'Q': [" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"],
    'R': ["#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"],
    'S': [" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "],
    'T': ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
    'U': ["#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    'V': ["#   #", "#   #", "#   #", "#   #", " # # ", " # # ", "  #  "],
    'W': ["#   #", "#   #", "#   #", "# # #", "# # #", "## ##", "#   #"],
    'Y': ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
    '+': ["     ", "  #  ", "  #  ", "#####", "  #  ", "  #  ", "     "],
    '!': ["  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "     ", "  #  "],
    '?': [" ### ", "#   #", "    #", "   # ", "  #  ", "     ", "  #  "],
    ' ': ["     "] * 7,
}


def text_width(s, sc=1):
    return (len(s) * 6 - 1) * sc


def pixel_text(img, x, y, s, col, sc=1, shadow=(0, 0, 0)):
    """Draw pixel-font text on a PIL image (low-res canvas)."""
    px = img.load()
    W, H = img.size
    for pass_, c, off in ((0, shadow, 1), (1, col, 0)):
        if c is None:
            continue
        cx = x
        for ch in s.upper():
            g = _G.get(ch, _G[' '])
            for r, row in enumerate(g):
                for k, v in enumerate(row):
                    if v == '#':
                        for a in range(sc):
                            for b in range(sc):
                                xx, yy = cx + k * sc + a + off, y + r * sc + b + off
                                if 0 <= xx < W and 0 <= yy < H:
                                    px[xx, yy] = c
            cx += 6 * sc


def ease(s):
    s = max(0.0, min(1.0, s))
    return s * s * (3 - 2 * s)


def lerp(a, b, s):
    return a + (b - a) * s


def seg(t, t0, t1):
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return max(0.0, min(1.0, (t - t0) / (t1 - t0)))
