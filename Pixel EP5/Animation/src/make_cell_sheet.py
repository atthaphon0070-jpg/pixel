"""Export the reusable cell-character sheet (all types x expressions)."""
import sys
from PIL import Image, ImageDraw
from cells import draw_cell, draw_bacterium, draw_debris, EXPR

def sheet(path, scale=3):
    kinds = ['kera', 'kera_basal', 'damaged', 'neut', 'macro', 'rbc', 'fibro']
    exprs = list(EXPR.keys())
    cw = 56
    im = Image.new('RGB', (cw * len(exprs) + 20, cw * (len(kinds) + 1) + 20), (40, 18, 34))
    d = ImageDraw.Draw(im, 'RGBA')
    for j, k in enumerate(kinds):
        for i, e in enumerate(exprs):
            r = {'macro': 21, 'rbc': 17, 'fibro': 17}.get(k, 19)
            lumps = ((0.5, 0.4, 0.35), (2.6, 0.5, 0.25)) if k == 'macro' else ()
            sx = 1.5 if k == 'fibro' else 1.0
            sy = 0.75 if k == 'fibro' else 1.0
            draw_cell(d, k, 10 + cw * i + cw / 2, 10 + cw * j + cw / 2, r, 1.0, phase=i + j,
                      expr=EXPR[e], lumps=lumps, sx=sx, sy=sy, crack=(k == 'damaged'))
    y = 10 + cw * len(kinds) + cw / 2
    for i in range(4):
        draw_bacterium(d, 40 + i * 50, y, 26, 0.4 * i, 1.0, i)
    for i in range(4):
        draw_debris(d, 260 + i * 30, y, 7, i)
    im.resize((im.width * scale, im.height * scale), Image.NEAREST).save(path)

if __name__ == '__main__':
    sheet(sys.argv[1])
