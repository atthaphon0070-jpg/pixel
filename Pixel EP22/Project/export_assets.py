"""Export reusable sprites / plates for future episodes (x3 nearest = 1080p density)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pixlib import *
from scenes import *
import ep22
R = ep22.ROOT
up = lambda im: im.resize((im.width * 3, im.height * 3), Image.NEAREST)
EXPR = dict(neutral=E(), surprised=E(open=1.25, mouth='o', raise_=1, pupil=0.75), offended=E(brow=-1, mouth='frown', anger=True),
            smug=E(lid=0.4, mouth='smirk', brow1=0.5, brow2=-0.4), resort_bliss=E(happy_eyes=True, mouth='grin', blush=True),
            panic=E(open=1.25, brow=1, mouth='wavy', sweat=True, pupil=0.6), dazed=E(spiral=True, mouth='wavy'),
            sarcastic_admiration=E(look=(0.85, 0), brow1=0.7, brow2=-0.45, lid=0.25, mouth='smirk'),
            desperate_anger=E(brow=-1, anger=True, mouth='open', talk=0.8, open=1.15), side_eye_deadpan=E(lid=0.55, look=(0.95, 0.1), brow=-0.35, mouth='flat'),
            talk_open=E(talk=0.9, mouth='open'))
os.makedirs(f'{R}/Facial_Expressions', exist_ok=True)
for k, e in EXPR.items():
    spr, _ = hero_sprite(24, e, phase=1.0); up(spr).save(f'{R}/Facial_Expressions/hero_{k}.png')
for i in range(8):
    spr, _ = hero_sprite(24, E(), phase=i * math.pi / 4); up(spr).save(f'{R}/White_Swimmer/hero_tail_cycle_{i}.png')
for m in ('neutral', 'confused', 'awkward', 'happy', 'shock'):
    spr, _ = yeast_sprite(32, m); up(spr).save(f'{R}/Yeast_Character/yeast_{m}.png')
for r in (3, 6, 10, 18, 30, 60):
    b = Image.new('RGBA', (2 * r + 6, 2 * r + 6), (0, 0, 0, 0)); bubble(ImageDraw.Draw(b), r + 3, r + 3, r); up(b).save(f'{R}/Carbonation_Bubbles/bubble_r{r}.png')
saves = [('VIP_Karaoke_Room/room_wide_plate.png', 0.8), ('Beer_Glass/glass_closeup.png', 7.0), ('Golden_Ocean/golden_ocean_plate.png', 11.0),
         ('Fermentation_Visualization/fermentation_panel.png', 21.0), ('Golden_Tsunami/tsunami.png', 37.0), ('Digestive_Anatomy/cutaway_labeled.png', 41.6),
         ('Digestive_Anatomy/esophagus_tunnel.png', 47.0), ('Adult_Party_Characters/guest_drinking.png', 35.6), ('Neon_Lighting/vip_sign_closeup.png', 0.0),
         ('Pixel_Effects/jacuzzi_swirl.png', 30.4), ('Party_Table/table_glass_flight.png', 5.3), ('Camera_Sequences/crash_zoom.png', 8.6)]
for path, t in saves:
    up(ep22.frame_virtual(t)).save(f'{R}/{path}')
# karaoke room element sheet (sign close-up)
img, _ = room_scene(0.0, Cam(190, 95, 3.0)); up(img.convert('RGB')).save(f'{R}/Neon_Lighting/vip_sign_closeup.png')
