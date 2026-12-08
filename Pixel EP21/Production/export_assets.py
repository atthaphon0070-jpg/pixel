"""Export reusable BioPixel 4.3 assets (expression library, dust mite cycle, environments)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp_lib import *
import ep21_scenes as SC
from ep21_env import *
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def up(img, k=3): return img.resize((img.width * k, img.height * k), Image.NEAREST)
SC.init_env()
# hero expression library
names = list(EXPR); cols = 6
sheet = Image.new('RGBA', (cols * 120, ((len(names) + cols - 1) // cols) * 110), (36, 46, 72, 255))
d = ImageDraw.Draw(sheet)
for i, n in enumerate(names):
    x, y = (i % cols) * 120 + 70, (i // cols) * 110 + 46
    paste(sheet, hero_sprite(22, f=1, t=1.0, ex=n), x, y)
    d.text((x - 60, y + 40), n, fill=(230, 230, 240))
up(sheet).save(f'{R}/Facial_Expressions/BioPixel43_hero_expression_library.png')
up(hero_sprite(30, f=1, t=0, ex='neutral'), 4).save(f'{R}/White_Swimmer/white_swimmer_neutral_x4.png')
strip = Image.new('RGBA', (8 * 150, 120), (0, 0, 0, 0))
for k in range(8): paste(strip, hero_sprite(20, f=1, t=k / 8 * 0.7, ex='neutral'), k * 150 + 100, 60)
up(strip).save(f'{R}/White_Swimmer/swim_tail_cycle_8f.png')
# dust mite: walk cycle + expressions
w = Image.new('RGBA', (8 * 200, 200), (0, 0, 0, 0))
for k in range(8): paste(w, mite_sprite(40, f=1, t=k * .1, walk=k / 8 * 6.283, ex='menace'), k * 200 + 100, 100)
up(w).save(f'{R}/Dust_Mite/dust_mite_walk_cycle_8f.png')
e = Image.new('RGBA', (len(MEXPR) * 200, 220), (0, 0, 0, 0)); d = ImageDraw.Draw(e)
for k, n in enumerate(MEXPR):
    paste(e, mite_sprite(40, f=-1, t=0, ex=n), k * 200 + 100, 100); d.text((k * 200 + 70, 200), n, fill=(255, 255, 255, 255))
up(e).save(f'{R}/Dust_Mite/dust_mite_expressions.png')
# environments
for k, folder in (('A', 'Bedsheet_Assets'), ('B', 'Fabric_Maze'), ('C', 'Fabric_Maze'), ('D', 'Chase_Animation'), ('V', 'Vacuum_Effects')):
    A = SC.ENV[k]; im = Image.fromarray(A['bg']).convert('RGBA')
    for L in ('far', 'mid', 'fg'):
        im.alpha_composite(A[L]); A[L].save(f'{R}/{folder}/area_{k}_layer_{L}.png')
    Image.fromarray(A['bg']).save(f'{R}/{folder}/area_{k}_layer_bg.png'); im.save(f'{R}/{folder}/area_{k}_composite.png')
SC.ENV['bedroom'].save(f'{R}/Bedroom_Environment/bedroom_human_scale.png')
SC.ENV['sheet'].save(f'{R}/Bedsheet_Assets/bedsheet_macro_weave.png')
v = SC.ENV['vac_h'].copy(); draw_vacuum(ImageDraw.Draw(v), 180, 430, 0, scale=1.1); v.save(f'{R}/Vacuum_Cleaner/vacuum_human_scale.png')
SC.ENV['comp'].save(f'{R}/Dust_Compartment/dust_compartment.png')
up(SC.ENV['lintc']).save(f'{R}/Dust_And_Lint/lint_cluster.png'); up(SC.ENV['pile']).save(f'{R}/Dust_And_Lint/lint_pile.png')
for k in (1, 2, 3): up(SC.ENV['flake%d' % k]).save(f'{R}/Skin_Flakes/skin_flake_{k}.png')
print('assets exported')
