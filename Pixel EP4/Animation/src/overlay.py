"""Full-resolution overlays: branding, anatomical labels, depth bracket,
medical note and burned-in subtitles."""
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FW, FH = 1080, 1920
FONT_DIR = '/usr/share/fonts/opentype/inter/'
F_BRAND = ImageFont.truetype(FONT_DIR + 'Inter-Bold.otf', 38)
F_BY = ImageFont.truetype(FONT_DIR + 'Inter-Medium.otf', 25)
F_LABEL = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 32)
F_SUB = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 50)
F_WARN = ImageFont.truetype(FONT_DIR + 'Inter-Medium.otf', 42)

OFFWHITE = (246, 242, 234)
AMBER = (255, 190, 92)

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ subtitles
CHUNKS = [
    ["One accidental hit to your elbow", "and suddenly it feels like electricity", "is shooting through your entire arm,", "but why?"],
    ["Despite its name, the funny bone isn't actually a bone.", "It's where a major nerve called the ulnar nerve",
     "passes close to the surface of your elbow."],
    ["Unlike nerves protected by layers of muscle and fat,", "this part of the ulnar nerve has very little cushioning.",
     "A sudden impact can compress it against the bone."],
    ["That pressure triggers abnormal electrical signals inside the nerve.", "Your brain interprets these signals as a sudden shock,",
     "tingling, or even a burning sensation."],
    ["The ulnar nerve also carries sensation from your little finger", "and part of your ring finger.",
     "That's why hitting your elbow can make those fingers tingle."],
    ["With a minor bump, the irritation usually settles quickly.", "As nerve activity returns to normal,",
     "that strange electric sensation gradually fades away."],
    ["But if numbness, weakness, or pain continues, get it checked.", "Sometimes one tiny impact reveals",
     "just how sensitive your nervous system really is."],
]

def build_cues(words_path, v_start):
    words = json.load(open(words_path))
    cues = []
    for vi in range(7):
        ws = words[str(vi + 1)]
        idx = 0
        for ch in CHUNKS[vi]:
            n = len(ch.split())
            seg = ws[idx:idx + n]
            assert len(seg) == n, (vi, ch)
            cues.append([v_start[vi] + seg[0][1], v_start[vi] + seg[-1][2] + 0.35, ch])
            idx += n
        assert idx == len(ws), (vi, idx, len(ws))
    for i in range(len(cues) - 1):
        cues[i][1] = min(cues[i][1], cues[i + 1][0] - 0.04)
    return cues

def wrap(text, font, maxw):
    words = text.split()
    best = None
    # balanced 2-line split
    if font.getlength(text) <= maxw:
        return [text]
    for i in range(1, len(words)):
        a, b = ' '.join(words[:i]), ' '.join(words[i:])
        w = max(font.getlength(a), font.getlength(b))
        if best is None or w < best[0]:
            best = (w, [a, b])
    return best[1]

def write_srt(cues, path):
    def ts(x):
        ms = int(round(x * 1000))
        return '%02d:%02d:%02d,%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)
    with open(path, 'w') as f:
        for i, (a, b, txt) in enumerate(cues):
            f.write('%d\n%s --> %s\n%s\n\n' % (i + 1, ts(a), ts(b), '\n'.join(wrap(txt, F_SUB, 900))))

# ------------------------------------------------------------------ drawing
def _text(d, xy, txt, font, fill, alpha, stroke=3, shadow=True, anchor='la', spacing=0):
    a = int(255 * alpha)
    if a <= 0:
        return
    x, y = xy
    if shadow:
        d.text((x + 3, y + 4), txt, font=font, fill=(0, 0, 0, int(a * 0.45)), anchor=anchor,
               stroke_width=stroke, stroke_fill=(0, 0, 0, int(a * 0.45)))
    d.text((x, y), txt, font=font, fill=fill + (a,), anchor=anchor, stroke_width=stroke,
           stroke_fill=(10, 14, 16, int(a * 0.75)))

def draw_branding(d):
    _text(d, (72, 168), 'Bio Pixel', F_BRAND, OFFWHITE, 1.0, stroke=2)
    _text(d, (73, 216), 'By Boxer', F_BY, (232, 228, 220), 0.95, stroke=2)

OFFS = {'tr': (150, -150), 'tl': (-150, -150), 'br': (150, 150), 'bl': (-150, 150), 'r': (170, -40), 'l': (-170, -40)}

def draw_label(d, lab, up=3):
    a = lab['a']
    if a <= 0.01:
        return
    px, py = lab['pt'][0] * up, lab['pt'][1] * up
    if not (-50 < px < FW + 50 and -50 < py < FH + 50):
        return
    ox, oy = OFFS.get(lab.get('side', 'tr'), (150, -150))
    tw = F_LABEL.getlength(lab['text'])
    lx, ly = px + ox, py + oy
    # keep inside the safe area (away from branding and subtitles)
    lx = min(max(lx, 60 + (tw if ox < 0 else 0)), FW - 60 - (tw if ox > 0 else 0))
    ly = min(max(ly, 300), 1360)
    A = int(255 * a)
    d.line([(px, py), (lx, ly)], fill=(0, 0, 0, int(A * 0.5)), width=6)
    d.line([(px, py), (lx, ly)], fill=OFFWHITE + (int(A * 0.9),), width=3)
    ex = lx + (tw + 16 if ox >= 0 else -(tw + 16))
    d.line([(lx, ly), (ex, ly)], fill=(0, 0, 0, int(A * 0.5)), width=6)
    d.line([(lx, ly), (ex, ly)], fill=OFFWHITE + (int(A * 0.9),), width=3)
    r = 9
    d.ellipse([px - r - 3, py - r - 3, px + r + 3, py + r + 3], fill=(0, 0, 0, int(A * 0.4)))
    d.ellipse([px - r, py - r, px + r, py + r], outline=AMBER + (A,), width=4)
    d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=OFFWHITE + (A,))
    tx = lx + 8 if ox >= 0 else lx - 8 - tw
    _text(d, (tx, ly - 40), lab['text'], F_LABEL, OFFWHITE, a, stroke=3)

def draw_bracket(d, br, up=3):
    a = br['a']
    if a <= 0.01:
        return
    (x0, y0), (x1, y1) = br['p0'], br['p1']
    x0, y0, x1, y1 = x0 * up, y0 * up, x1 * up, y1 * up
    A = int(255 * a)
    vx, vy = x1 - x0, y1 - y0
    L = math.hypot(vx, vy) + 1e-6
    nx, ny = -vy / L * 14, vx / L * 14
    for (w, c) in ((7, (0, 0, 0, int(A * 0.5))), (3, AMBER + (A,))):
        d.line([(x0, y0), (x1, y1)], fill=c, width=w)
        d.line([(x0 - nx, y0 - ny), (x0 + nx, y0 + ny)], fill=c, width=w)
        d.line([(x1 - nx, y1 - ny), (x1 + nx, y1 + ny)], fill=c, width=w)
    if br.get('text'):
        tw = F_LABEL.getlength(br['text'])
        tx = min(max((x0 + x1) / 2 + 60, 60), FW - 60 - tw)
        ty = min(max((y0 + y1) / 2 + 90, 300), 1360)
        d.line([((x0 + x1) / 2, (y0 + y1) / 2), (tx - 6, ty)], fill=OFFWHITE + (int(A * 0.85),), width=3)
        _text(d, (tx, ty - 18), br['text'], F_LABEL, OFFWHITE, a)

def draw_warning(d, a):
    _text(d, (FW / 2, 330), 'Persistent numbness, weakness, or pain?', F_WARN, OFFWHITE, a, anchor='mm')
    _text(d, (FW / 2, 392), 'Get it checked.', F_WARN, OFFWHITE, a, anchor='mm')

def draw_subtitle(d, cues, t):
    for (a, b, txt) in cues:
        if a <= t < b:
            fade = min(1.0, (t - a) / 0.08, (b - t) / 0.08)
            lines = wrap(txt, F_SUB, 900)
            lh = 64
            base = 1532 - (len(lines) - 1) * lh  # last line centre ~80% height
            for i, ln in enumerate(lines):
                _text(d, (FW / 2, base + i * lh), ln, F_SUB, (255, 255, 255), fade, stroke=5, anchor='mm')
            return

_yy = np.arange(FH, dtype=np.float32)
SUB_SHADE = 1 - 0.32 * np.exp(-((_yy - 1500) / 150.0) ** 2)

def compose(img_u8, overlay, t, cues=None):
    """img_u8: HxWx3 full-res. returns (clean, subtitled) uint8 arrays"""
    base = Image.fromarray(img_u8).convert('RGBA')
    lay = Image.new('RGBA', (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for br in overlay.get('brackets', []):
        draw_bracket(d, br)
    for lab in overlay.get('labels', []):
        draw_label(d, lab)
    if overlay.get('warning', 0) > 0:
        draw_warning(d, overlay['warning'])
    draw_branding(d)
    clean = Image.alpha_composite(base, lay)
    out_clean = np.asarray(clean.convert('RGB'))
    if cues is None:
        return out_clean, None
    # soft legibility gradient behind the subtitle zone (no caption box)
    arr = np.asarray(clean.convert('RGB')).astype(np.float32)
    arr *= SUB_SHADE[:, None, None]
    clean = Image.fromarray(arr.astype(np.uint8)).convert('RGBA')
    lay2 = Image.new('RGBA', (FW, FH), (0, 0, 0, 0))
    draw_subtitle(ImageDraw.Draw(lay2), cues, t)
    sub = Image.alpha_composite(clean, lay2)
    return out_clean, np.asarray(sub.convert('RGB'))
