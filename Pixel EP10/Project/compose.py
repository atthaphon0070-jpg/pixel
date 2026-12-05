"""Full-resolution compositing: 2x nearest-neighbour pixel grid + crisp text layers."""
import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from timeline import VO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
FW, FH = 1080, 1920
F = '/usr/share/fonts/opentype/inter/'
_fonts = {}


def font(name, size):
    k = (name, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(F + name, size)
    return _fonts[k]


STYLE = {
    'title': ('Inter-Bold.otf', 52, 3),
    'label': ('Inter-SemiBold.otf', 40, 3),
    'small': ('Inter-SemiBold.otf', 34, 2),
    'name': ('Inter-ExtraBold.otf', 104, 4),
    'tag': ('Inter-SemiBold.otf', 28, 2),
    'count': ('Inter-Bold.otf', 46, 3),
    'scale': ('Inter-SemiBold.otf', 28, 2),
}


def _shadowed(layer, xy, text, f, fill, alpha, stroke, anchor='mm', spacing=0):
    sh = Image.new('L', layer.size, 0)
    d = ImageDraw.Draw(sh)
    d.text((xy[0] + 2, xy[1] + 3), text, font=f, fill=int(150 * alpha), anchor=anchor,
           stroke_width=stroke + 1, stroke_fill=int(150 * alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(4))
    layer.paste((8, 12, 26, 255), (0, 0), sh)
    d = ImageDraw.Draw(layer)
    d.text(xy, text, font=f, fill=fill + (int(255 * alpha),), anchor=anchor,
           stroke_width=max(1, stroke - 1), stroke_fill=(10, 16, 34, int(200 * alpha)))


def branding_layer():
    L = Image.new('RGBA', (FW, FH), (0, 0, 0, 0))
    _shadowed(L, (52, 50), 'Bio Pixel', font('Inter-Bold.otf', 56), (255, 255, 255), 1.0, 0, anchor='la')
    _shadowed(L, (55, 116), 'By Boxer', font('Inter-SemiBold.otf', 34), (255, 255, 255), 0.95, 0, anchor='la')
    return L


_BRAND = None


def subtitles_cues():
    """Cues from the narration's word timestamps (exact narration words)."""
    w = json.load(open(os.path.join(ROOT, 'Subtitles', 'narration_word_timestamps.json')))
    fix = {'Rubito,': 'ROBITO,', 'Robito,': 'ROBITO,', 'David,': 'DAVID,', 'Lisa,': 'LISA,', 'Lisa': 'LISA'}
    cues = []
    for i, (fname, off) in enumerate(VO):
        words = w[str(i + 1)]
        words = [[fix.get(x, x), a + off, b + off] for x, a, b in words]
        if words[0][0] == 'and':
            words[0][0] = 'And'
        cur = []
        for j, wd in enumerate(words):
            cur.append(wd)
            text = ' '.join(x[0] for x in cur)
            end_punct = wd[0][-1] in '.,?!'
            nxt = words[j + 1] if j + 1 < len(words) else None
            gap = (nxt[1] - wd[2]) if nxt else 9
            if (len(text) >= 30 and end_punct) or len(text) >= 44 or gap > 0.55 or nxt is None or \
                    (wd[0][-1] in '.?!'):
                cues.append([cur[0][1], wd[2], text])
                cur = []
    # merge orphan fragments ("each.", "months.") into the previous cue
    merged = []
    for c in cues:
        if merged and len(c[2]) < 12 and len(merged[-1][2]) + len(c[2]) < 80 and c[0] - merged[-1][1] < 0.4:
            merged[-1][1] = c[1]
            merged[-1][2] += ' ' + c[2]
        else:
            merged.append(c)
    cues = merged
    # timing: hold each cue until the next one (max +0.6s)
    for k in range(len(cues)):
        nxt = cues[k + 1][0] if k + 1 < len(cues) else cues[k][1] + 1.0
        cues[k][1] = min(nxt - 0.02, cues[k][1] + 0.6)
    return cues


def wrap2(text, f, maxw=900):
    d = ImageDraw.Draw(Image.new('L', (10, 10)))
    if d.textlength(text, font=f) <= maxw:
        return [text]
    words = text.split()
    best = None
    for k in range(1, len(words)):
        a, b = ' '.join(words[:k]), ' '.join(words[k:])
        m = max(d.textlength(a, font=f), d.textlength(b, font=f))
        if best is None or m < best[0]:
            best = (m, [a, b])
    return best[1]


CUES = None


def compose(pix, ov, t, subs=True):
    global _BRAND, CUES
    if _BRAND is None:
        _BRAND = branding_layer()
        CUES = subtitles_cues()
    arr = (np.clip(pix, 0, 1) * 255 + 0.5).astype(np.uint8)
    base = Image.fromarray(arr).resize((FW, FH), Image.NEAREST).convert('RGBA')
    L = Image.new('RGBA', (FW, FH), (0, 0, 0, 0))
    for o in ov:
        fname, size, stroke = STYLE[o['kind']]
        f = font(fname, size)
        x, y = o['x'] * 2, o['y'] * 2
        a = o['a']
        if o['kind'] == 'name':
            _shadowed(L, (x, y), o['text'], f, o['color'], a, stroke)
            d = ImageDraw.Draw(L)
            tw = d.textlength(o['text'], font=f)
            d.rectangle([x - tw / 2 * a, y + 62, x + tw / 2 * a, y + 68], fill=o['color'] + (int(220 * a),))
        elif o['kind'] == 'scale':
            d = ImageDraw.Draw(L)
            d.rectangle([x - 60, y + 26, x + 60, y + 32], fill=(242, 245, 247, int(230 * a)))
            _shadowed(L, (x, y), o['text'], f, (242, 245, 247), a, 1)
        else:
            anchor = 'rm' if o.get('align') == 'right' else 'mm'
            col = (120, 225, 245) if o['kind'] == 'tag' else o['color']
            _shadowed(L, (x, y), o['text'], f, col, a, stroke, anchor=anchor)
    if subs:
        for (a0, a1, text) in CUES:
            if a0 <= t < a1:
                f = font('Inter-SemiBold.otf', 50)
                lines = wrap2(text, f)
                y0 = 1517 - (len(lines) - 1) * 32
                for k, line in enumerate(lines):
                    _shadowed(L, (FW / 2, y0 + k * 64), line, f, (250, 250, 246), 1.0, 3)
                break
    out = Image.alpha_composite(base, L)
    out = Image.alpha_composite(out, _BRAND)
    return out.convert('RGB')


def write_srt(path):
    cues = subtitles_cues()

    def ts(x):
        h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
        return f'{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}'
    f = font('Inter-SemiBold.otf', 50)
    with open(path, 'w') as fh:
        for i, (a, b, text) in enumerate(cues):
            fh.write(f'{i + 1}\n{ts(a)} --> {ts(b)}\n' + '\n'.join(wrap2(text, f)) + '\n\n')


if __name__ == '__main__':
    write_srt(os.path.join(ROOT, 'Subtitles', 'Pixel_EP10_The_Birth_Of_Three_Swimmers.en.srt'))
    for c in subtitles_cues():
        print(round(c[0], 2), round(c[1], 2), c[2])
