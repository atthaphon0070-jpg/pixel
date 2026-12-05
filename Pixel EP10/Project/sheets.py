"""Character model sheets + expression library (saved as reusable master assets)."""
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import core
from core import hexc, to_pil, NAVY, TEAL
from characters import CHARS, EXPR, draw_swimmer

ROOT = os.path.join(os.path.dirname(__file__), '..')
FONT_B = '/usr/share/fonts/opentype/inter/Inter-Bold.otf'
FONT_M = '/usr/share/fonts/opentype/inter/Inter-Medium.otf'


def bg():
    c = core.canvas(NAVY)
    d = np.hypot((core.XX - 270) / 540, (core.YY - 480) / 960)
    c += (TEAL * 0.35)[None, None, :] * np.clip(1 - d * 1.6, 0, 1)[..., None]
    return c


def cell(key, S, ang, yaw, expr, look=(0, 0), rear=False, tail_len=None, tail_t=0.15, w=270, h=320):
    """Render a single pose into a w x h tile (pixel grid)."""
    c = bg()
    draw_swimmer(c, key, 270 + (70 if yaw > 0.4 else 0), 480 - (0 if not rear else 60), S, ang=ang,
                 yaw=yaw, expr=expr, look=look, rear=rear, tail_len=tail_len, tail_t=tail_t,
                 tail_amp=0.08)
    x0 = 270 + (70 if yaw > 0.4 else 0) - w // 2 - (60 if yaw > 0.4 else 0)
    y0 = 480 - h // 2 - (0 if not rear else 60) + (30 if rear else 0)
    return c[y0:y0 + h, x0:x0 + w]


def label(im, txt, xy, size=22, fill=(242, 245, 247), font=FONT_B):
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font, size)
    d.text(xy, txt, font=f, fill=fill)


def model_sheet(key):
    C = CHARS[key]
    S = 62
    views = [('FRONT', dict(ang=0.0, yaw=0.0, expr='neutral')),
             ('SIDE', dict(ang=0.0, yaw=1.0, expr='neutral', look=(1, 0))),
             ('THREE-QUARTER', dict(ang=0.0, yaw=0.55, expr='neutral', look=(0.5, 0))),
             ('REAR', dict(ang=0.0, yaw=0.0, expr='neutral', rear=True))]
    exprs = ['neutral', 'happy', 'fear', 'surprise', 'determined']
    tw, th = 270, 300
    sc = 2
    sheet = Image.new('RGB', (tw * 5 * sc, (th * 2 + 70) * sc + 140), tuple((NAVY * 255).astype(int)))
    acc = tuple((C['accent'] * 255).astype(int))
    label(sheet, f"{C['name']}_MASTER", (40, 30), 64, acc)
    label(sheet, 'Tiny Swimmers Universe  |  BioPixel 3.0 character model sheet  |  locked design',
          (40, 110), 28, (200, 214, 230), FONT_M)
    for i, (nm, kw) in enumerate(views):
        tile = cell(key, S, tail_len=3.0 if kw.get('yaw', 0) > 0.4 else None, w=tw, h=th, **kw)
        im = to_pil(tile).resize((tw * sc, th * sc), Image.NEAREST)
        sheet.paste(im, (i * tw * sc, 170))
        label(sheet, nm, (i * tw * sc + 24, 180), 30)
    # colour / material reference column
    x0 = 4 * tw * sc + 30
    y = 200
    label(sheet, 'COLOR / MATERIAL', (x0, y), 28, acc); y += 50
    names = ['shadow', 'shadow-mid', 'base', 'light', 'highlight']
    for n, c in zip(names, C['ramp']):
        hx = '#%02X%02X%02X' % tuple((c * 255 + .5).astype(int))
        ImageDraw.Draw(sheet).rectangle([x0, y, x0 + 60, y + 40], fill=tuple((c * 255).astype(int)))
        label(sheet, f'{n}  {hx}', (x0 + 80, y + 6), 24, font=FONT_M); y += 52
    for n, c in (('accent / rim', C['accent']), ('iris', C['iris'][1]), ('brow', C['brow']),
                 ('outline', C['outline'])):
        hx = '#%02X%02X%02X' % tuple((c * 255 + .5).astype(int))
        ImageDraw.Draw(sheet).rectangle([x0, y, x0 + 60, y + 40], fill=tuple((c * 255).astype(int)))
        label(sheet, f'{n}  {hx}', (x0 + 80, y + 6), 24, font=FONT_M); y += 52
    yb = 170 + th * sc + 20
    for i, ex in enumerate(exprs):
        tile = cell(key, 84, 0.0, 0.0, ex, w=tw, h=th, tail_len=2.0)
        im = to_pil(tile).resize((tw * sc, th * sc), Image.NEAREST)
        sheet.paste(im, (i * tw * sc, yb))
        label(sheet, ex.upper(), (i * tw * sc + 24, yb + 10), 30)
    return sheet


def expression_sheet(key):
    C = CHARS[key]
    names = list(EXPR.keys())
    cols = 5
    rows = (len(names) + cols - 1) // cols
    tw, th, sc = 220, 230, 2
    sheet = Image.new('RGB', (tw * cols * sc, th * rows * sc + 110), tuple((NAVY * 255).astype(int)))
    label(sheet, f"{C['name']} - EXPRESSION LIBRARY", (30, 25), 54, tuple((C['accent'] * 255).astype(int)))
    for i, ex in enumerate(names):
        c = bg()
        draw_swimmer(c, key, 270, 470, 88, ang=0, yaw=0.0, expr=ex,
                     look=(0.4, -0.3) if ex in ('curious', 'wonder', 'confused') else (0, 0),
                     tail_len=1.5)
        tile = c[470 - 115:470 + 115, 270 - 110:270 + 110]
        im = to_pil(tile).resize((tw * sc, th * sc), Image.NEAREST)
        x, y = (i % cols) * tw * sc, (i // cols) * th * sc + 110
        sheet.paste(im, (x, y))
        label(sheet, ex.upper(), (x + 16, y + 10), 26)
    return sheet


def lineup():
    c = bg()
    for key, x, ex, lk in (('robito', 120, 'confident', (0.3, 0)), ('david', 270, 'happy', (0, 0)),
                           ('lisa', 420, 'smile', (-0.3, 0))):
        draw_swimmer(c, key, x, 420, 62, ang=0.0, yaw=0.0, expr=ex, look=lk, tail_len=4.6,
                     tail_t=0.2 + x / 500, tail_amp=0.1)
    im = to_pil(c).resize((1080, 1920), Image.NEAREST)
    label(im, 'TINY SWIMMERS - CHARACTER LINEUP', (60, 60), 44)
    for key, x in (('robito', 240), ('david', 540), ('lisa', 840)):
        C = CHARS[key]
        f = ImageFont.truetype(FONT_B, 48)
        d = ImageDraw.Draw(im)
        w = d.textlength(C['name'], font=f)
        d.text((x - w / 2, 1180), C['name'], font=f, fill=tuple((C['accent'] * 255).astype(int)))
    return im


if __name__ == '__main__':
    out = os.path.join(ROOT, 'Character_Master_Assets')
    for key in CHARS:
        nm = CHARS[key]['name']
        model_sheet(key).save(os.path.join(out, 'Character_Reference_Sheets', f'{nm}_MASTER_model_sheet.png'))
        expression_sheet(key).save(os.path.join(out, 'Expression_Library', f'{nm}_expression_library.png'))
    lineup().save(os.path.join(out, 'Character_Reference_Sheets', 'TINY_SWIMMERS_lineup.png'))
    print('ok')
