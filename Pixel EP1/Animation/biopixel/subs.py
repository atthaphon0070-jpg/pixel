"""English subtitles generated from the narration transcript (word timestamps)."""
import json
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT_SUB = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
FONT_LAB = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
FONT_MED = '/usr/share/fonts/opentype/inter/Inter-Medium.otf'
FW, FH = 1080, 1920
SUB_CY = 1395          # caption centre (safe zone for Shorts / Reels / TikTok)
AMBER = (255, 184, 82)
TEAL = (128, 226, 206)
WARM_WORDS = {'flame', 'damage', 'heat', 'thermal', 'proteins', 'membranes', 'pain', 'receptors', 'electrical',
              'signals', 'brain', 'alarm', 'burning', 'sharp', 'pull', 'away', 'fast', 'blister', 'fluid', 'separate'}
COOL_WORDS = {'time-lapse', 'repair', 'immune', 'blood', 'flow', 'surviving', 'dividing', 'rebuild', 'time', 'lapse',
              'new', 'closes', 'whole', 'healing'}


PREFERRED_BREAKS = {('is', 'actually'), ('that', 'protects'), ('of', 'what'), ('to', 'rebuild')}


def build_cues(transcript_path, offsets):
    d = json.load(open(transcript_path))
    cues = []
    for i, off in enumerate(offsets, start=1):
        words = [(w[0].strip(), w[1] + off, w[2] + off) for w in d[str(i)]['words']]
        cur = []
        for j, w in enumerate(words):
            cur.append(w)
            txt = ' '.join(x[0] for x in cur)
            last = j == len(words) - 1
            nxt = words[j + 1][0].lower() if not last else ''
            nxt2 = words[j + 2][0].lower() if j + 2 < len(words) else ''
            end_sent = w[0][-1] in '.?!'
            end_clause = w[0][-1] in ',;:'
            to_sent = txt
            for k in range(j + 1, len(words)):
                to_sent += ' ' + words[k][0]
                if words[k][0][-1] in '.?!':
                    break
            to_clause = txt
            for k in range(j + 1, len(words)):
                to_clause += ' ' + words[k][0]
                if words[k][0][-1] in '.?!,;:':
                    break
            preferred = (nxt, nxt2) in PREFERRED_BREAKS
            brk = end_sent or last
            brk |= end_clause and len(txt) > 16 and len(to_sent) > 48
            brk |= preferred and len(to_clause) > 44
            brk |= (not end_clause) and len(to_clause) > 50 and len(txt) >= 34
            if brk:
                cues.append([cur[0][1], cur[-1][2], cur])
                cur = []
    # timing: hold each cue until shortly before the next one
    out = []
    for k, (s, e, ws) in enumerate(cues):
        nxt = cues[k + 1][0] if k + 1 < len(cues) else e + 1.0
        end = min(max(e + 0.35, s + 1.0), nxt - 0.09)
        wl = [w[0] for w in ws]
        for q in range(len(wl) - 1):
            if wl[q].lower() == 'time' and wl[q + 1].lower().startswith('lapse'):
                wl[q:q + 2] = ['time-' + wl[q + 1]]
                break
        out.append(dict(start=round(s - 0.05, 3), end=round(end, 3), words=wl))
    return out


def fmt_ts(x):
    ms = int(round(x * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def write_srt(cues, path):
    with open(path, 'w') as f:
        for i, c in enumerate(cues, 1):
            f.write(f"{i}\n{fmt_ts(c['start'])} --> {fmt_ts(c['end'])}\n{' '.join(c['words'])}\n\n")


def _color(word):
    k = re.sub(r'[^a-z]', '', word.lower())
    if k in WARM_WORDS:
        return AMBER
    if k in COOL_WORDS:
        return TEAL
    return (255, 255, 255)


def render_cue(words, size=56, maxw=860):
    font = ImageFont.truetype(FONT_SUB, size)
    space = font.getlength(' ')
    lines, cur, cw = [], [], 0
    for w in words:
        wl = font.getlength(w)
        if cur and cw + space + wl > maxw:
            lines.append(cur)
            cur, cw = [], 0
        cur.append(w)
        cw += (space if len(cur) > 1 else 0) + wl
    lines.append(cur)
    if len(lines) > 2:            # re-balance into two lines
        half = (len(words) + 1) // 2
        lines = [words[:half], words[half:]]
    lh = int(size * 1.28)
    widths = [sum(font.getlength(w) for w in l) + space * (len(l) - 1) for l in lines]
    bw = int(max(widths)) + 64
    bh = lh * len(lines) + 34
    img = Image.new('RGBA', (FW, bh + 40), (0, 0, 0, 0))
    box = Image.new('RGBA', img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(box)
    x0 = (FW - bw) // 2
    bd.rounded_rectangle([x0, 20, x0 + bw, 20 + bh], radius=26, fill=(14, 8, 12, 118))
    box = box.filter(ImageFilter.GaussianBlur(1.2))
    img.alpha_composite(box)
    shadow = Image.new('RGBA', img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    td = ImageDraw.Draw(img)
    y = 20 + 17
    for l, lw in zip(lines, widths):
        x = (FW - lw) / 2
        for w in l:
            sd.text((x + 2, y + 3), w, font=font, fill=(0, 0, 0, 170))
            x += font.getlength(w) + space
        y += lh
    shadow = shadow.filter(ImageFilter.GaussianBlur(3))
    img.alpha_composite(shadow)
    y = 20 + 17
    for l, lw in zip(lines, widths):
        x = (FW - lw) / 2
        for w in l:
            td.text((x, y), w, font=font, fill=_color(w) + (255,))
            x += font.getlength(w) + space
        y += lh
    return img


class Subtitler:
    def __init__(self, cues):
        self.cues = cues
        self.cache = {}

    def overlay(self, t):
        for i, c in enumerate(self.cues):
            if c['start'] <= t < c['end']:
                if i not in self.cache:
                    self.cache[i] = np.asarray(render_cue(c['words'])).astype(np.float32) / 255.0
                a = min(1.0, (t - c['start']) / 0.12, (c['end'] - t) / 0.12)
                return self.cache[i], a
        return None, 0.0


def composite_sub(frame, ov, a):
    """frame: HxWx3 uint8 (full res). ov: RGBA float."""
    h = ov.shape[0]
    y0 = SUB_CY - h // 2
    reg = frame[y0:y0 + h].astype(np.float32) / 255.0
    al = ov[..., 3:4] * a
    reg = reg * (1 - al) + ov[..., :3] * al
    frame[y0:y0 + h] = np.clip(reg * 255 + 0.5, 0, 255).astype(np.uint8)
    return frame


# ---------------------------------------------------------------- labels & banners
_fl = {}


def _font(path, size):
    k = (path, size)
    if k not in _fl:
        _fl[k] = ImageFont.truetype(path, size)
    return _fl[k]


def _tracked(draw, xy, text, font, fill, track):
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + track
    return x


def tracked_len(text, font, track):
    return sum(font.getlength(c) for c in text) + track * (len(text) - 1)


def draw_overlays(frame, labels, banners):
    """Scientific labels + time-lapse banner + safety note, drawn on the full-res frame."""
    if not labels and not banners:
        return frame
    img = Image.fromarray(frame).convert('RGBA')
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = _font(FONT_LAB, 34)
    for L in labels:
        a = L['alpha']
        ax, ay = L['anchor'][0] * 3 + 1.5, L['anchor'][1] * 3 + 1.5
        if not (-50 < ax < FW + 50 and -50 < ay < FH + 50):
            continue
        tw = tracked_len(L['text'], f, 4)
        dx = -170 if L['side'] == 'left' else 170
        lx = ax + dx
        ly = ay - 110
        if 1180 < ly < 1560:
            ly = 1180
        ly = min(max(ly, 140), FH - 140)
        bx0 = lx - tw - 34 if L['side'] == 'left' else lx
        bx0 = min(max(bx0, 40), FW - tw - 74)
        bx1 = bx0 + tw + 34
        acc = L['accent']
        al = int(255 * a)
        # leader line + anchor ring
        ex = bx1 if (bx0 + bx1) / 2 > ax else bx0
        ex = bx1 if L['side'] == 'left' else bx0
        d.line([(ax, ay), (ex, ly + 22)], fill=acc + (int(200 * a),), width=3)
        d.ellipse([ax - 8, ay - 8, ax + 8, ay + 8], outline=acc + (al,), width=3)
        d.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=(255, 255, 255, al))
        d.rounded_rectangle([bx0, ly, bx1, ly + 46], radius=10, fill=(12, 6, 10, int(150 * a)), outline=acc + (int(120 * a),), width=2)
        _tracked(d, (bx0 + 17, ly + 7), L['text'], f, (255, 255, 255, al), 4)
    for B in banners:
        a = B['alpha']
        al = int(255 * a)
        if B['kind'] == 'timelapse':
            fb = _font(FONT_LAB, 40)
            tw = tracked_len(B['text'], fb, 7)
            x0 = (FW - tw) / 2
            d.rounded_rectangle([x0 - 34, 196, x0 + tw + 34, 300], radius=18, fill=(10, 6, 10, int(140 * a)))
            _tracked(d, (x0, 210), B['text'], fb, (255, 255, 255, al), 7)
            px0, px1, py = x0, x0 + tw, 278
            d.line([(px0, py), (px1, py)], fill=(255, 255, 255, int(70 * a)), width=4)
            d.line([(px0, py), (px0 + (px1 - px0) * B['progress'], py)], fill=TEAL + (al,), width=4)
            cx = px0 + (px1 - px0) * B['progress']
            d.ellipse([cx - 7, py - 7, cx + 7, py + 7], fill=TEAL + (al,))
        else:
            fm = _font(FONT_MED, 34)
            y = 330
            ws = [fm.getlength(s) for s in B['text']]
            bw = max(ws) + 60
            d.rounded_rectangle([(FW - bw) / 2, y - 14, (FW + bw) / 2, y + 96], radius=16, fill=(10, 6, 10, int(130 * a)))
            for s, w in zip(B['text'], ws):
                d.text(((FW - w) / 2, y), s, font=fm, fill=(255, 236, 214, al))
                y += 44
    img.alpha_composite(ov)
    return np.asarray(img.convert('RGB')).copy()
