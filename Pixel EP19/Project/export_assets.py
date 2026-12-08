"""Export reusable sprite sheets (native 1x pixels + 3x crisp) for future episodes."""
import sys
from bp import *
import env, scenes
ROOT = '/home/user/pixel/Pixel EP19/'

def save(img, path):
    img.save(ROOT + path + '_1x.png')
    img.resize((img.width * 3, img.height * 3), Image.NEAREST).save(ROOT + path + '_3x.png')

ex = list(EXPR)
img = Image.new('RGBA', (120 * 4, 80 * 3), (0, 0, 0, 0))
for i, e in enumerate(ex):
    draw_hero(img, 80 + (i % 4) * 120, 40 + (i // 4) * 80, s=1.6, expr=e, tail_phase=i)
save(img, 'White_Swimmer/hero_expressions')
img = Image.new('RGBA', (8 * 90, 70), (0, 0, 0, 0))
for f in range(8):
    draw_ant(img, 50 + f * 90, 60, 1.5, 1, f * math.pi / 4, f * 0.8, walk=1)
save(img, 'Worker_Ants/worker_walk_cycle_8f')
img = Image.new('RGBA', (4 * 110, 90), (0, 0, 0, 0))
for f in range(4):
    draw_ant(img, 55 + f * 110, 80, 1.9, 1, 0, f, kind='soldier', walk=0, mand=f / 3)
save(img, 'Defensive_Ants/defensive_ant_idle_4f')
img = Image.new('RGBA', (300, 140), (0, 0, 0, 0))
draw_ant(img, 110, 130, 2.6, 1, 0, 0.5, kind='queen', base=scenes.QUEEN_BASE, rim=scenes.GOLD, walk=0, mand=0.3)
save(img, 'Ant_Queen/queen_side')
img = Image.new('RGBA', (180, 170), (0, 0, 0, 0))
draw_ant_front(img, 90, 95, 2.2, base=scenes.QUEEN_BASE, rim=scenes.GOLD, glare=True, ant=1, mand=0.6)
save(img, 'Ant_Queen/queen_front_glare')
scenes.init()
Image.fromarray(env.COLONY).save(ROOT + 'Underground_Tunnels/colony_cross_section_1x.png')
Image.fromarray(env.TUNNEL).save(ROOT + 'Underground_Tunnels/tunnel_strip_1x.png')
Image.fromarray(env.CHAMBER).save(ROOT + 'Underground_Tunnels/queens_chamber_bg_1x.png')
Image.fromarray(env.ROOM).save(ROOT + 'Dining_Table/dining_room_insect_level_pano_1x.png')
im = Image.new('RGB', (W, H)); env.draw_table_wide(im, 0, 0, 1.15, 0); save(im, 'Dining_Table/table_overhead')
im = Image.new('RGB', (W, H)); env.draw_table_wide(im, 49, 17, 6, 0); save(im.crop((60, 140, 300, 340)), 'Condom_Box/generic_condom_box_overhead')
