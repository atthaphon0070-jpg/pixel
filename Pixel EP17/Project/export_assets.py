"""Export SRT subtitles, reusable sprite sheets and anatomical route assets."""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from PIL import Image, ImageDraw
import timeline as TL
from core import sperm, W, H
import scenes


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


with open(os.path.join(ROOT, "Subtitles", "Pixel_EP17_The_Great_Escape.en.srt"), "w", encoding="utf-8") as f:
    for i, (a, b, txt) in enumerate(TL.SUBS, 1):
        f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n\n")

EXPR = ['happy', 'smug', 'determined', 'shock', 'squash', 'dizzy', 'angry', 'annoyed', 'tired', 'panic', 'joy', 'wonder', 'content']
# hero expression sheet (transparent PNG, 1x pixel scale + 4x preview)
cell = 64
sheet = Image.new('RGBA', (cell * len(EXPR), cell * 2), (0, 0, 0, 0))
for i, e in enumerate(EXPR):
    for row, talk in enumerate((0.0, 1.0)):
        im = Image.new('RGB', (W, H), (255, 0, 255))
        sperm(im, 180, 300, 90, 22, 0.5, expr=e, talk=talk if e not in ('squash', 'dizzy') else 0, blink=False, tail_len=0.6)
        crop = im.crop((180 - 32, 300 - 32, 180 + 32, 300 + 32)).convert('RGBA')
        px = crop.load()
        for y in range(cell):
            for x in range(cell):
                if px[x, y][:3] == (255, 0, 255):
                    px[x, y] = (0, 0, 0, 0)
        sheet.paste(crop, (i * cell, row * cell))
os.makedirs(os.path.join(ROOT, "White_Swimmer"), exist_ok=True)
sheet.save(os.path.join(ROOT, "White_Swimmer", "hero_expressions_1x.png"))
sheet.resize((sheet.width * 4, sheet.height * 4), Image.NEAREST).save(os.path.join(ROOT, "White_Swimmer", "hero_expressions_4x.png"))
with open(os.path.join(ROOT, "White_Swimmer", "README.txt"), "w") as f:
    f.write("Columns (left to right): " + ", ".join(EXPR) + "\nRow 1: mouth closed, Row 2: talking mouth.\n"
            "The live rig (tail cycle, squash, blink, eye-tracking) is core.sperm() in Project/core.py.\n")
# swim cycle strip
strip = Image.new('RGB', (8 * 90, 120), (23, 45, 72))
for k in range(8):
    sperm(strip, 60 + k * 90, 60, 0, 12, k / 8 * (2 * math.pi / 15), expr='determined', blink=False)
strip.resize((strip.width * 3, strip.height * 3), Image.NEAREST).save(os.path.join(ROOT, "White_Swimmer", "swim_cycle_8f_3x.png"))
# key environment / anatomy stills (3x, no overlays)
outs = {"Female_Anatomy/route_diagram.png": 24.3, "Condom_Environment/condom_cutaway.png": 10.0,
        "Condom_Environment/dome_interior.png": 10.6, "Golden_Egg/golden_egg.png": 32.2,
        "Pregnancy_Test/test_closeup.png": 51.5, "Supporting_Swimmers/group_rush.png": 1.0}
for rel, t in outs.items():
    os.makedirs(os.path.join(ROOT, os.path.dirname(rel)), exist_ok=True)
    im, _ = scenes.render_canvas(t)
    im.resize((W * 3, H * 3), Image.NEAREST).save(os.path.join(ROOT, rel))
# standalone minimap (route insert)
im = Image.new('RGB', (W, H), (34, 22, 42))
scenes.minimap(im, 26.0, 0.5)
im.crop((258, 66, 356, 172)).resize((98 * 4, 106 * 4), Image.NEAREST).save(os.path.join(ROOT, "Female_Anatomy", "route_minimap_4x.png"))
print("assets exported")
