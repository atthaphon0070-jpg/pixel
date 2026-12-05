"""English subtitles (SRT + ASS) and the Bio Pixel / By Boxer branding layer.
Timings come from word timestamps of the original narration (Audio_Original/EP13_Narration_transcript.json)."""
import os, sys

EP = sys.argv[1] if len(sys.argv) > 1 else '..'
DUR = 76.4
CUES = [
    (0.00, 3.42, "Robito, David, and Lisa are flying through the air"),
    (3.42, 5.90, "on another unexpected adventure!"),
    (6.14, 6.95, "But wait!"),
    (7.08, 9.10, "That's not where they're supposed to land!"),
    (9.28, 11.60, "The tiny swimmers land near an eyebrow"),
    (11.60, 15.20, "and the fluid begins sliding down toward the eye."),
    (15.52, 16.85, "David screams!"),
    (16.94, 18.60, "\"Wrong destination again!\""),
    (18.82, 21.20, "As the semen reaches the eye's surface,"),
    (21.38, 24.20, "the sensitive tissue may become irritated."),
    (24.46, 26.90, "Sensory nerves send warning signals to the brain,"),
    (27.04, 29.80, "causing a burning or stinging sensation."),
    (29.92, 32.90, "Tiny blood vessels in the conjunctiva may expand,"),
    (33.20, 35.30, "making the eye appear red."),
    (35.58, 39.30, "Meanwhile, the body's natural defense system kicks into action."),
    (39.60, 41.70, "Tears begin flowing and rapid blinking"),
    (41.70, 44.40, "helps wash away the unfamiliar fluid."),
    (44.62, 46.55, "Robito looks around in panic!"),
    (46.74, 48.35, "\"Why is everything flooding?\""),
    (48.54, 49.65, "Lisa replies,"),
    (49.78, 52.15, "\"The eye is trying to wash us away!\""),
    (52.38, 54.20, "If semen enters your eye,"),
    (54.36, 56.98, "rinse it immediately with clean water or saline"),
    (56.98, 58.44, "and don't rub it."),
    (58.44, 60.76, "Some sexually transmitted infections"),
    (60.76, 62.80, "can also affect the eyes."),
    (63.04, 64.70, "Seek medical advice if you're concerned"),
    (64.70, 68.90, "or if pain, redness, or blurred vision persists."),
    (69.12, 70.55, "And just like that,"),
    (70.68, 73.55, "another unexpected adventure comes to an end!"),
    (73.74, 76.35, "Definitely not the destination they imagined!"),
]


def srt_t(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def ass_t(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def wrap(s, n=28):
    """Balanced wrap into at most two lines."""
    if len(s) <= n:
        return [s]
    words = s.split()
    best = None
    for i in range(1, len(words)):
        a, b = ' '.join(words[:i]), ' '.join(words[i:])
        sc = max(len(a), len(b))
        if best is None or sc < best[0]:
            best = (sc, a, b)
    return [best[1], best[2]]


HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,Inter SemiBold,64,&H00FFFFFF,&H00FFFFFF,&H40000000,&H80000000,0,0,0,0,100,100,0,0,1,4,2,5,80,80,0,1
Style: Brand,Inter,64,&H00FFFFFF,&H00FFFFFF,&H90000000,&H70000000,-1,0,0,0,100,100,0,0,1,1.5,4,7,0,0,0,1
Style: Brand2,Inter SemiBold,38,&H00FFFFFF,&H00FFFFFF,&H90000000,&H70000000,0,0,0,0,100,100,1,0,1,1.2,3,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def main():
    sd = os.path.join(EP, 'Subtitles')
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, 'Pixel_EP13_The_Eye_Accident_EN.srt'), 'w') as f:
        for i, (a, b, s) in enumerate(CUES, 1):
            f.write(f"{i}\n{srt_t(a)} --> {srt_t(b)}\n" + '\n'.join(wrap(s)) + "\n\n")
    brand = (f"Dialogue: 2,{ass_t(0)},{ass_t(DUR + 1)},Brand,,0,0,0,,{{\\pos(60,96)}}Bio Pixel\n"
             f"Dialogue: 2,{ass_t(0)},{ass_t(DUR + 1)},Brand2,,0,0,0,,{{\\pos(63,172)}}By Boxer\n")
    with open(os.path.join(sd, 'EP13_branding_only.ass'), 'w') as f:
        f.write(HEADER + brand)
    with open(os.path.join(sd, 'EP13_subtitles_branding.ass'), 'w') as f:
        f.write(HEADER + brand)
        for a, b, s in CUES:
            f.write(f"Dialogue: 1,{ass_t(a)},{ass_t(b)},Sub,,0,0,0,,{{\\pos(540,1517)}}" + '\\N'.join(wrap(s)) + "\n")
    print(len(CUES), 'cues')


if __name__ == '__main__':
    main()
