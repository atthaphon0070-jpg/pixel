"""Reference sheets, MR_POOP_MASTER, facial-expression assets, cover image, SRT."""
import os, shutil
from ep12 import *

R = ROOT
def save(im, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    a = pixel_quantize(np.asarray(im).astype(np.float32), 30)
    Image.fromarray(upscale(a)).save(path)

def label(path, items):
    im = Image.open(path).convert('RGBA'); d = ImageDraw.Draw(im)
    for txt, x, y, s in items:
        draw_text_shadow(d, (x, y), txt, font('Inter-Bold.otf', s), anchor='mm', sh_off=3)
    im.convert('RGB').save(path)

bg = lambda: Image.new('RGB', (W, H), hexc('#16213b'))
# character turnarounds / reference sheets
for k in ('robito', 'david', 'lisa'):
    im = bg(); d = ImageDraw.Draw(im)
    draw_swimmer(d, k, 270, 300, 150, 0.4, face('neutral'), tail_len=3.6, auto_blink=False)
    for j, e in enumerate(['excited', 'confident', 'curious', 'fear', 'surprise', 'embarrassed', 'disappointed', 'happy', 'suspicious']):
        x, y = 90 + (j % 3) * 180, 640 + (j // 3) * 105
        draw_swimmer(d, k, x, y, 40, 0.4, face(e), tail_len=0.5, auto_blink=False)
    p = f'{R}/Character_Assets/{k.capitalize()}/{k.upper()}_reference_sheet.png'
    save(im, p); label(p, [(CHARS[k]['name'], 540, 70, 64)])
# expression library (facial animation assets)
names = list(EXPR.keys())
for k in ('robito', 'david', 'lisa'):
    im = bg(); d = ImageDraw.Draw(im)
    for j, e in enumerate(names):
        x, y = 95 + (j % 3) * 175, 110 + (j // 3) * 135
        draw_swimmer(d, k, x, y, 46, 0.4, face(e), tail_len=0.4, auto_blink=False)
    p = f'{R}/Facial_Animation/{k.upper()}_expressions.png'
    save(im, p)
    label(p, [(n, 190 + (j % 3) * 350, 340 + (j // 3) * 270, 26) for j, n in enumerate(names)])
# MR_POOP_MASTER
im = bg(); d = ImageDraw.Draw(im)
draw_poop(d, 270, 620, 520, 0.3, smile=1.0)
for j, (lab, kw) in enumerate((('smile', dict(smile=1.0)), ('talk', dict(mopen=0.8)), ('wave', dict(wave=1.0, mopen=0.3)))):
    draw_poop(d, 95 + j * 175, 900, 200, 0.2 + j, **kw)
p = f'{R}/Character_Assets/Mr_Poop/MR_POOP_MASTER.png'
save(im, p); label(p, [('MR. POOP', 540, 70, 64)])
shutil.copy(os.path.join(R, 'Source', 'bp_chars.py'), f'{R}/Character_Assets/Mr_Poop/MR_POOP_MASTER_rig.py')
shutil.copy(os.path.join(R, 'Source', 'bp_chars.py'), f'{R}/Character_Assets/BioPixel_character_rigs.py')
# cover image: the reveal moment
c, s = render_frame(int(44.6 * FPS))
im = Image.fromarray(c).convert('RGBA'); d = ImageDraw.Draw(im)
draw_text_shadow(d, (540, 360), "THE WRONG", font('Inter-ExtraBold.otf', 118), anchor='mm', outline=6, sh_off=6)
draw_text_shadow(d, (540, 490), "TUNNEL", font('Inter-ExtraBold.otf', 150), fill=(246, 185, 85), anchor='mm', outline=6, sh_off=6)
os.makedirs(f'{R}/Final', exist_ok=True)
im.convert('RGB').save(f'{R}/Final/Pixel_EP12_Cover.png')
write_srt(f'{R}/Subtitles/Pixel_EP12_The_Wrong_Tunnel.en.srt')
print('ok')
