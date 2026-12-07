"""Premium single-line subtitles.

Every sentence is shown on ONE line. Long sentences are split at natural breaks into consecutive
single-line cues, each timed to the real spoken words (forced alignment). Only one line is on
screen at a time.

Outputs:
  Subtitles/BioPixel_Movie_EP01_The_Journey_of_Life.en.ass  - styled, animated (burned into the master)
  Subtitles/BioPixel_Movie_EP01_The_Journey_of_Life.en.srt  - plain single-line cues (for players/YouTube)

Look: Inter SemiBold, white on a soft rounded dark pill. Each line pops in (fade + scale 88% -> 104% -> 100%
with a small rise) and fades out gently. Character lines (the hero, bacterium, egg, father...) are tinted
warm gold so dialogue reads apart from narration.
"""
import json, os, re
from PIL import ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = 'BioPixel_Movie_EP01_The_Journey_of_Life'
TL = json.load(open(os.path.join(ROOT, 'Master_Timeline', 'master_timeline.json')))
FONT_PATH = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
FS = 46                     # font size (px at 1080p)
MAXW = 1180                 # max text width in px -> keeps one comfortable line
Y = 990                     # line centre (px)
PADX, PADY, RADIUS = 30, 15, 22
FONT = ImageFont.truetype(FONT_PATH, FS)


def tw(s):
    return FONT.getlength(s)


def split_words(words):
    """Split a token list into single lines no wider than MAXW, preferring punctuation breaks and
    balanced lengths."""
    text = ' '.join(words)
    if tw(text) <= MAXW:
        return [words]
    n = len(words)
    best = None
    for i in range(1, n):
        a, b = ' '.join(words[:i]), ' '.join(words[i:])
        if tw(a) > MAXW:
            break
        score = abs(tw(a) - tw(b))
        if re.search(r'[,;:.!?]$', words[i - 1]):
            score -= 260
        elif re.search(r'[—-]$', words[i - 1]) or words[i].lower() in ('and', 'but', 'to', 'which', 'where', 'while', 'with', 'from'):
            score -= 90
        if len(words[i:]) <= 1 or i <= 1:
            score += 400
        if best is None or score < best[0]:
            best = (score, i)
    i = best[1] if best else max(1, n // 2)
    return split_words(words[:i]) + split_words(words[i:])


def build_cues():
    cues = []
    for s in TL['sentences']:
        toks = s['text'].split()
        wts = s['words']
        k = 0
        for part in split_words(toks):
            ws = wts[k:k + len(part)]
            k += len(part)
            cues.append(dict(text=' '.join(part), start=ws[0][1], end=ws[-1][2], speaker=s['speaker'], sid=s['id']))
    # timing: lead-in 0.08 s, hold 0.35 s after the last word, never overlap (one line at a time),
    # minimum 0.9 s on screen when the gap allows
    for i, c in enumerate(cues):
        c['start'] = max(0.0, c['start'] - 0.08)
        nxt = cues[i + 1]['start'] - 0.08 if i + 1 < len(cues) else TL['duration']
        c['end'] = min(c['end'] + 0.35, nxt - 0.04)
        if c['end'] - c['start'] < 0.9:
            c['end'] = min(c['start'] + 0.9, nxt - 0.04)
    return cues


def ts_ass(t):
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000); m, cs = divmod(cs, 6000); s, cs = divmod(cs, 100)
    return f'{h}:{m:02d}:{s:02d}.{cs:02d}'


def ts_srt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def pill(w, h, r):
    """ASS vector drawing of a rounded rectangle (positive coords; \\an5 centres it)."""
    x0, y0, x1, y1 = 0.0, 0.0, w, h
    k = r * 0.5523
    f = lambda v: f'{v:.1f}'.rstrip('0').rstrip('.')
    return (f'm {f(x0 + r)} {f(y0)} l {f(x1 - r)} {f(y0)} b {f(x1 - r + k)} {f(y0)} {f(x1)} {f(y0 + r - k)} {f(x1)} {f(y0 + r)} '
            f'l {f(x1)} {f(y1 - r)} b {f(x1)} {f(y1 - r + k)} {f(x1 - r + k)} {f(y1)} {f(x1 - r)} {f(y1)} '
            f'l {f(x0 + r)} {f(y1)} b {f(x0 + r - k)} {f(y1)} {f(x0)} {f(y1 - r + k)} {f(x0)} {f(y1 - r)} '
            f'l {f(x0)} {f(y0 + r)} b {f(x0)} {f(y0 + r - k)} {f(x0 + r - k)} {f(y0)} {f(x0 + r)} {f(y0)}')


POP = r'\fscx88\fscy88\t(0,150,\fscx104\fscy104)\t(150,260,\fscx100\fscy100)'


def write_ass(cues, path):
    head = f"""[Script Info]
Title: BioPixel EP.01 - The Journey of Life (English)
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Line,Inter SemiBold,{FS},&H00FFFFFF,&H00FFFFFF,&H00140C10,&H96000000,0,0,0,0,100,100,0.4,0,1,1.2,0,5,0,0,0,1
Style: Pill,Inter SemiBold,{FS},&H5A120A12,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for c in cues:
        a, b = ts_ass(c['start']), ts_ass(c['end'])
        dur = int((c['end'] - c['start']) * 1000)
        fo = 180 if dur > 700 else 100
        w = tw(c['text']) + 2 * PADX
        h = FS * 1.12 + 2 * PADY
        mv = rf'\move(960,{Y + 14},960,{Y},0,220)'
        lines.append(f'Dialogue: 0,{a},{b},Pill,,0,0,0,,{{\\an5{mv}\\fad(140,{fo}){POP}\\blur1.2\\p1}}{pill(w, h, RADIUS)}{{\\p0}}')
        col = r'\1c&H9CE6FF&' if c['speaker'] != 'narrator' else ''
        text = c['text'].replace('{', '(').replace('}', ')')
        lines.append(f'Dialogue: 1,{a},{b},Line,,0,0,0,,{{\\an5{mv}\\fad(140,{fo}){POP}{col}\\blur0.4}}{text}')
    open(path, 'w', encoding='utf-8').write(head + '\n'.join(lines) + '\n')


def write_srt(cues, path):
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{ts_srt(c['start'])} --> {ts_srt(c['end'])}\n{c['text']}\n")
    open(path, 'w', encoding='utf-8').write('\n'.join(out))


def main():
    cues = build_cues()
    sub = os.path.join(ROOT, 'Subtitles')
    write_ass(cues, os.path.join(sub, NAME + '.en.ass'))
    write_srt(cues, os.path.join(sub, NAME + '.en.srt'))
    widest = max(cues, key=lambda c: tw(c['text']))
    print(len(cues), 'single-line cues; widest', int(tw(widest['text'])), 'px:', widest['text'])


if __name__ == '__main__':
    main()
