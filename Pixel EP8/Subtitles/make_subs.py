"""Generate English SRT + styled ASS subtitles from the narration timeline."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Animation", "src"))
from timeline import subtitle_cues, ROOT  # noqa: E402


def ts(t, sep=","):
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = int(t % 60)
    ms = int(round((t - int(t)) * 1000))
    if ms == 1000:
        s, ms = s + 1, 0
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def ass_ts(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def main():
    cues = subtitle_cues()
    out = os.path.join(ROOT, "Subtitles")
    with open(os.path.join(out, "Pixel_EP08_Why_Do_Erections_Happen.en.srt"), "w") as f:
        for i, (a, b, text) in enumerate(cues, 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b + 0.12)}\n{text}\n\n")
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,Inter SemiBold,58,&H00F2F6FA,&H00F2F6FA,&H00140810,&H64000000,0,0,0,0,100,100,0.5,0,1,3.2,2,5,80,80,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(os.path.join(out, "Pixel_EP08_subtitles_burnin.ass"), "w") as f:
        f.write(head)
        for a, b, text in cues:
            f.write(f"Dialogue: 0,{ass_ts(a)},{ass_ts(b + 0.12)},Sub,,0,0,0,,{{\\pos(540,1517)}}"
                    f"{text.replace(chr(10), chr(92) + 'N')}\n")


if __name__ == "__main__":
    main()
