"""Export transparent sprites for every cell type x expression (reusable assets)."""
import os, sys
from PIL import Image, ImageDraw
from cells import draw_cell, draw_bacterium, draw_debris, EXPR

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for kind in ['kera', 'kera_basal', 'damaged', 'neut', 'macro', 'rbc', 'fibro']:
    for e in EXPR:
        im = Image.new('RGBA', (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(im, 'RGBA')
        r = {'macro': 22, 'rbc': 18, 'fibro': 17}.get(kind, 20)
        lumps = ((0.5, 0.4, 0.35), (2.6, 0.5, 0.25)) if kind == 'macro' else ()
        draw_cell(d, kind, 32, 32, r, 1.0, phase=1.0, expr=EXPR[e], lumps=lumps,
                  sx=1.5 if kind == 'fibro' else 1.0, sy=0.75 if kind == 'fibro' else 1.0, crack=kind == 'damaged')
        im.resize((192, 192), Image.NEAREST).save(f"{out}/{kind}_{e}.png")
im = Image.new('RGBA', (64, 64), (0, 0, 0, 0)); d = ImageDraw.Draw(im, 'RGBA')
draw_bacterium(d, 32, 32, 30, 0.3, 1.0, 0); im.resize((192, 192), Image.NEAREST).save(f"{out}/bacterium.png")
im = Image.new('RGBA', (32, 32), (0, 0, 0, 0)); d = ImageDraw.Draw(im, 'RGBA')
draw_debris(d, 16, 16, 9, 1.0); im.resize((96, 96), Image.NEAREST).save(f"{out}/debris.png")
print(len(os.listdir(out)))
