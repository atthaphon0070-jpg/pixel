"""Character reference sheets (design lock)."""
import os, sys
from PIL import Image
from bp.core import *
from bp.chars import *
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def save(cv, path):
    Image.fromarray(cv.a).resize((1920, 1080), Image.NEAREST).save(path)

def hero_sheet():
    cv = Canvas(); cv.a[:] = vgradient(C('#173450', '#1e4a6a', '#247b9b'))
    cv.text("WHITE HERO - EXPRESSION SHEET", 320, 8, hexc('#e6f4fc'), 2, align='center')
    ex = ['neutral', 'happy', 'surprised', 'scared', 'confused', 'smug', 'bored', 'sad', 'determined', 'wonder', 'tired', 'panic']
    for i, e in enumerate(ex):
        x = 85 + (i % 4) * 155; y = 75 + (i // 4) * 100
        draw_sperm(cv, x, y, 3.2, 0.4 + i, expr=e, tail_len=24)
        cv.text(e, x - 30, y + 26, hexc('#e6f4fc'))
    draw_sperm(cv, 560, 340, 1.0, 1, variant='companion', expr='serious')
    return cv

def cast_sheet():
    cv = Canvas(); cv.a[:] = vgradient(C('#3f365c', '#543c79', '#784b59'))
    cv.text("SUPPORTING CAST", 320, 8, hexc('#fff1be'), 2, align='center')
    draw_sperm(cv, 90, 90, 3.0, 2, variant='companion', expr='serious'); cv.text("FELLOW SWIMMER", 30, 120, (255,255,255))
    draw_bacterium(cv, 250, 95, 3.0, 1, expr='smug'); cv.text("FRIENDLY BACTERIUM", 190, 130, (255,255,255))
    draw_immune(cv, 470, 110, 70, 1); cv.text("IMMUNE CELL", 430, 190, (255,255,255))
    draw_egg(cv, 160, 270, 55, 1, face=1); cv.text("EGG CELL", 130, 345, (255,255,255))
    draw_baby(cv, 470, 280, 3.0, expr='confused', eyes=1); cv.text("NEWBORN", 445, 345, (255,255,255))
    return cv

def human_sheet():
    cv = Canvas(); cv.a[:] = vgradient(C('#f4c78b', '#ca8b83', '#784b59'))
    cv.text("THE COUPLE - DESIGN LOCK", 320, 6, hexc('#fff0d2'), 2, align='center')
    draw_person(cv, 'man', 60, 330, 2.2, facing=0)
    draw_person(cv, 'man', 150, 330, 2.2, facing=1, walk=0.25)
    draw_person(cv, 'woman', 250, 330, 2.2, facing=0)
    draw_person(cv, 'woman', 340, 330, 2.2, facing=-1, walk=0.6)
    for i, b in enumerate([0.15, 0.45, 0.8, 1.0]):
        draw_person(cv, 'woman', 420 + i * 58, 330, 1.6, facing=1, belly=b, outfit='woman_maternity')
    draw_bust(cv, 'man', 460, 70, 2.6, expr='smile', facing=0)
    draw_bust(cv, 'woman', 560, 70, 2.6, expr='laugh', facing=0)
    return cv

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else ROOT
    save(hero_sheet(), os.path.join(out, 'White_Hero', 'hero_expression_sheet.png'))
    save(cast_sheet(), os.path.join(out, 'Supporting_Swimmers', 'supporting_cast_sheet.png'))
    save(human_sheet(), os.path.join(out, 'Human_Characters', 'couple_reference_sheet.png'))
