"""Export SRT, asset sheets and storyboard for EP14 (run after render)."""
import math, os, sys, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
from ep14_common import CUES, P
import render_video as R

root = sys.argv[1]
def ts(x):
    ms = int(round(x * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'
with open(os.path.join(root, 'Subtitles', 'Pixel_EP14_Stuck_Between_Teeth.en.srt'), 'w') as f:
    for i, (a, b, txt) in enumerate(CUES, 1):
        f.write(f'{i}\n{ts(a)} --> {ts(b)}\n{txt}\n\n')

def up(img, k=6): return img.resize((img.width * k, img.height * k), Image.NEAREST)
# character expressions
ex = ['happy', 'relief', 'gross', 'scared', 'shock', 'determined', 'smug', 'despair']
im = Image.new('RGB', (len(ex) * 40, 60), P['gapbg']); d = ImageDraw.Draw(im)
for i, e in enumerate(ex):
    R.draw_swimmer(d, 20 + i * 40, 18, 0.3, e, shades=0.001 if e == 'smug' else 0)
up(im).save(os.path.join(root, 'Character_Assets', 'swimmer_expression_sheet.png'))
# environment
W = R.World(); bg = W.bg.copy(); px = bg.load()
for (x, y, c) in W.plaque: px[x, y] = c
up(bg, 4).save(os.path.join(root, 'Tooth_Gap_Environment', 'tooth_gap_level_layout.png'))
# bacteria / food
im = Image.new('RGB', (90, 24), P['gapbg']); d = ImageDraw.Draw(im)
for i in range(3):
    R.draw_bacterium(d, 15 + i * 30, 12, i, 0.1, 0.0)
up(im, 8).save(os.path.join(root, 'Bacteria_Assets', 'bacteria_sheet.png'))
im = Image.new('RGB', (110, 30), P['gapbg']); d = ImageDraw.Draw(im)
for i, x in enumerate((18, 50, 75, 95)):
    R.draw_chunk(d, x, 15, i)
up(im, 8).save(os.path.join(root, 'Food_Debris', 'food_debris_sheet.png'))
im = Image.new('RGB', (60, 200), P['gapbg']); d = ImageDraw.Draw(im)
R.draw_toothpick(d, 30, 190, 0.0, 200)
up(im, 4).save(os.path.join(root, 'Toothpick_Attack', 'giant_toothpick.png'))
im = Image.new('RGB', (200, 40), P['gapbg']); d = ImageDraw.Draw(im)
R.draw_floss(d, 18, 0.0, 6)
up(im, 4).save(os.path.join(root, 'Dental_Floss', 'giant_floss_band.png'))
for t, name in ((27.9, 'mouth_silhouette'), (32.8, 'cross_section_risks'), (35.9, 'cross_section_clean')):
    up(R.science_frame(t)).save(os.path.join(root, 'Dental_Anatomy', f'{name}.png'))
# storyboard from the final render
final = os.path.join(root, 'Final', 'Pixel_EP14_Stuck_Between_Teeth.mp4')
times = [0.0, 3.5, 5.5, 10.0, 14.0, 16.0, 18.3, 19.5, 21.0, 22.6, 26.0, 27.9,
         30.0, 33.0, 35.8, 38.0, 42.5, 44.5, 46.0, 47.6, 49.2, 50.6, 51.6, 52.25]
tiles = []
for t in times:
    p = f'/tmp/_ep14_sb_{t}.png'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-ss', str(t), '-i', final, '-frames:v', '1', '-vf', 'scale=270:480', p], check=True)
    tiles.append((t, Image.open(p).copy())); os.remove(p)
sheet = Image.new('RGB', (270 * 6, 510 * 4), (10, 10, 20)); d = ImageDraw.Draw(sheet)
for i, (t, im) in enumerate(tiles):
    x, y = (i % 6) * 270, (i // 6) * 510
    sheet.paste(im, (x, y)); d.text((x + 8, y + 486), f'{t:05.2f}s', fill=(255, 255, 255))
sheet.save(os.path.join(root, 'Camera_Sequences', 'storyboard_contact_sheet.png'))
print('assets ok')
