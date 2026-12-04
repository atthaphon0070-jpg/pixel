"""Exports reusable lead-character assets, expression sheets and the cover image."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
import engine
from engine import *

KEY = np.array([1.0, 0.0, 1.0], np.float32)

def sprite(kind, size=34, w=360, h=160, **kw):
    img = np.tile(KEY, (H, W, 1))
    s = new_swimmer(kind, 250, 80, 0.0, size=size, phase=1.2, **kw)
    draw_swimmer(img, Cam(W / 2, H / 2, 1.0), s)
    crop = img[0:h, 0:w]
    a = ~np.all(np.isclose(crop, KEY), axis=-1)
    rgba = np.dstack([crop, a.astype(np.float32)])
    return Image.fromarray((rgba * 255).astype(np.uint8), 'RGBA')

EXPR = {
    'neutral': dict(mouth='smile'),
    'excited': dict(mouth='grin', brow=0.7, open=1.25, brow_up=0.08),
    'surprised': dict(mouth='o', open=1.35, psize=0.55, brow_up=0.12),
    'scared': dict(mouth='o', open=1.4, psize=0.45, brow=-0.75, sweat=1.0),
    'dizzy': dict(mouth='wavy', dizzy=1.0, t=0.4),
    'determined': dict(mouth='flat', brow=0.9, open=0.9),
    'confused': dict(mouth='wavy', brow=-0.5, look=(-0.6, -0.4)),
    'tired': dict(mouth='flat', lid=0.45, brow=-0.3),
    'peaceful': dict(mouth='calm', open=0.05),
}
NAMES = {'A': 'Confident_Swimmer', 'B': 'Nervous_Swimmer', 'C': 'Clumsy_Swimmer'}

def main(root):
    for k, nm in NAMES.items():
        d = os.path.join(root, 'Swimmer_Characters')
        os.makedirs(d, exist_ok=True)
        sprite(k).resize((1080, 480), Image.NEAREST).save(os.path.join(d, f'Character_{k}_{nm}.png'))
        cols, cell = 3, (360, 160)
        sheet = Image.new('RGBA', (cell[0] * cols * 3, (cell[1] + 40) * 3 * 3 // 3 * 1), (30, 18, 32, 255))
        sheet = Image.new('RGBA', (cell[0] * 3, (cell[1] + 30) * 3), (30, 18, 32, 255))
        dr = ImageDraw.Draw(sheet)
        for i, (en, ex) in enumerate(EXPR.items()):
            sp = sprite(k, **ex)
            x, y = (i % 3) * cell[0], (i // 3) * (cell[1] + 30)
            sheet.alpha_composite(sp, (x, y + 20))
            dr.text((x + 10, y + 4), en.upper(), fill=(255, 255, 255, 255))
        d2 = os.path.join(root, 'Facial_Expressions')
        os.makedirs(d2, exist_ok=True)
        sheet.resize((sheet.width * 3, sheet.height * 3), Image.NEAREST).save(os.path.join(d2, f'Expressions_{k}_{nm}.png'))
    json.dump({'traits': {k: TRAITS[k] for k in 'ABC'}, 'expressions': {k: {a: (list(b) if isinstance(b, tuple) else b) for a, b in v.items()} for k, v in EXPR.items()},
               'notes': 'Procedural definition: engine.new_swimmer(kind, x, y, ang, size, **expression) + engine.draw_swimmer(img, cam, swimmer).'},
              open(os.path.join(root, 'Swimmer_Characters', 'character_definitions.json'), 'w'), indent=2)

if __name__ == '__main__':
    main(sys.argv[1])
