#!/usr/bin/env python3
"""Export reusable BioPixel EP16 assets (native pixel size + x3 previews)."""
import os
from PIL import Image
from pixlib import *
from envs import *
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def save(img, folder, name):
    p = os.path.join(ROOT, folder); os.makedirs(p, exist_ok=True)
    img.save(os.path.join(p, name + '.png'))
    img.resize((img.width * 3, img.height * 3), Image.NEAREST).save(os.path.join(p, name + '@3x.png'))
EXPR = ['neutral', 'excited', 'confused', 'curious', 'disgust', 'suspicious', 'surprise', 'fear', 'determined',
        'panic', 'frustrated', 'nervous', 'exhausted']
for ex in EXPR:
    spr, _ = hero_sprite(24, ex, mouth=0.7 if ex in ('frustrated',) else 0, t=0.4)
    save(spr, 'Character_Expressions', f'white_swimmer_{ex}')
for k in range(8):
    spr, _ = hero_sprite(12, 'neutral', t=k / 8 * 0.571)
    save(spr, 'White_Swimmer', f'white_swimmer_swim_{k:02d}')
for ex in ('grin', 'talk', 'panic', 'scream'):
    for col, cn in ((P['teal'], 'teal'), (P['moss'], 'moss')):
        b, _ = bact_sprite(40, 18, col, 0.3, ex, mouth=0.7, seed=2)
        save(b, 'Bacteria_Assets', f'bacterium_{cn}_{ex}')
for k in range(8):
    w, _ = wbc_sprite(48, k / 8 * 3.0, seed=1, expr='focused')
    save(w, 'White_Blood_Cells', f'white_blood_cell_{k:02d}')
for m in ('normal', 'clogged', 'inflamed'):
    save(Image.fromarray(cross_img(m)[0]), 'Hair_Follicle', f'skin_cross_section_{m}')
save(overview_img(), 'Human_Anatomy', 'neutral_clothed_overview')
img = Image.new('RGB', (W, H)); draw_skin(img, 200, 440, 0.0); save(img, 'Skin_Surface', 'skin_surface_side_view')
img = Image.new('RGB', (W, H)); draw_skin(img, 200, 600, 0.0, mound=lambda b: draw_mound(b, 205, 602, 270, 470, 0), hair_skip=(2, 3, 4, 5))
save(img, 'Skin_Surface', 'inflamed_bump_red_mountain')
for k in 'CDE':
    b, v = draw_micro(k, 600, 0.0)
    save(b, 'Inflamed_Follicle_Environment', f'micro_follicle_world_palette_{k}')
print('assets exported')
