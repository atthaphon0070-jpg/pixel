"""Export reusable stills: character sheets, silhouettes, anatomy, environments, loop frames, cover."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from pixlib import *
from characters import draw_head, sprite, EXPR
from human import Cam, draw_profile, draw_face_front, draw_eye_section
from micro import draw_surface, draw_vessels
import scenes
EP = sys.argv[1] if len(sys.argv) > 1 else '..'
def up(im, k=3): return im.resize((im.width * k, im.height * k), Image.NEAREST)
def save(im, rel, k=3):
    p = os.path.join(EP, rel); os.makedirs(os.path.dirname(p), exist_ok=True); up(im, k).save(p)
# character masters + expression libraries (transparent sprites)
for who in ('robito', 'david', 'lisa'):
    save(sprite(who, 40, 'neutral', tail_ang=math.pi / 2 + 0.3, phase=1), f'Character_Assets/{who.upper()}_MASTER.png')
    sheet = Image.new('RGBA', (len(EXPR) * 70, 80), (0, 0, 0, 0))
    for i, e in enumerate(EXPR):
        draw_head(sheet, 35 + i * 70, 40, 26, who, e, tail=False)
    save(sheet, f'Pixel_Sprites/{who.upper()}_expressions_{"_".join(EXPR)}.png'.replace('_neutral_excited_confident_curious_surprised_shock_worried_panic_urgent_observe_defeated_dizzy_knowing_happy', ''))
    for m in (0.0, 0.4, 0.8):
        save(sprite(who, 40, 'urgent' if who == 'lisa' else 'panic', mouth=m, tail=None) if False else
             sprite(who, 40, 'urgent' if who == 'lisa' else 'panic', mouth=m), f'Character_Animation/{who.upper()}_mouth_{int(m*10)}.png')
img = to_img(vgrad(PAL['A'])); draw_profile(img, Cam(*scenes.CAM0)); save(img, 'Human_Silhouette/profile_wide.png')
img = to_img(vgrad(PAL['B'])); draw_face_front(img, Cam(0, 60, 1.0), {'R': {'glow': 1}}); save(img, 'Human_Silhouette/front_bust_eye_highlight.png')
img = to_img(vgrad(PAL['A'])); draw_profile(img, Cam(8, -20, 1.45), brain=1); save(img, 'Nerve_Visualization/profile_brain_cutaway.png')
save(scenes.render(21.0 + 1.3), 'Eye_Anatomy/eye_cross_section_labeled.png')
save(scenes.render(34.5), 'Eye_Anatomy/front_eye_redness.png')
save(scenes.render(12.8), 'Anatomical_Routes/eyebrow_to_eye_route.png')
save(scenes.render(4.9), 'Anatomical_Routes/airborne_route_eyebrow_impact.png')
save(scenes.render(23.5), 'Microscopic_Environments/ocular_surface_tear_film.png')
save(scenes.render(25.3), 'Nerve_Visualization/nerve_endings_pulses.png')
save(scenes.render(26.9), 'Nerve_Visualization/signal_path_to_brain.png')
save(scenes.render(32.9), 'Blood_Vessel_Animation/conjunctival_vessels_dilated.png')
save(scenes.render(45.0), 'Tear_Fluid_Effects/tear_flood.png')
save(scenes.render(38.7), 'Tear_Fluid_Effects/lacrimal_gland_tears.png')
for t, n in ((0.0, 'opening'), (2.5, 'tracking'), (16.0, 'david_reaction'), (22.7, 'crash_zoom'), (74.4, 'reverse_zoom')):
    save(scenes.render(t), f'Camera_Sequences/{n}_{t:05.1f}s.png')
save(scenes.render(0.0), 'Final/Pixel_EP13_opening_frame.png')
save(scenes.render((round(scenes.DUR * 30) - 1) / 30), 'Final/Pixel_EP13_final_loop_frame.png')
# cover: tracking shot with the trio
cov = scenes.render(2.75)
draw_text(cov, 180, 470, 'THE EYE ACCIDENT', WHITE, 3, center=True)
save(cov, 'Final/Pixel_EP13_cover.png')
print('assets exported')
