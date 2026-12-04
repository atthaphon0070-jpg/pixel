"""Character expression sheets + transparent reusable sprites."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from timeline import ROOT, LW, LH
import engine as E

FONT = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"


def canvas(bg):
    p = E.Painter(E.Cam(LW / 2, LH / 2, 1.0), bg=bg)
    return p


def save_sheet(p, items, path, title, bg):
    arr = p.finish(glow_blur=4, vignette=0.0)
    big = Image.fromarray(np.repeat(np.repeat(arr, 3, 0), 3, 1))
    d = ImageDraw.Draw(big)
    f = ImageFont.truetype(FONT, 34)
    ft = ImageFont.truetype(FONT, 48)
    d.text((40, 30), title, font=ft, fill=(255, 246, 228))
    for name, x, y in items:
        d.text((x * 3, y * 3), name, font=f, fill=(255, 240, 220), anchor="mm")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    big.save(path)


def sprite(draw_fn, size, path, bg=(255, 0, 255)):
    """Render a character on a key colour and export as transparent PNG (x3)."""
    p = E.Painter(E.Cam(size / 2, size / 2, 1.0), bg=bg)
    p.img = p.img.crop((0, 0, size, size)) if False else p.img
    draw_fn(p)
    arr = np.asarray(p.img)[:size, :size]
    a = np.where(np.all(arr == bg, axis=-1), 0, 255).astype(np.uint8)
    rgba = np.dstack([arr, a])
    big = np.repeat(np.repeat(rgba, 3, 0), 3, 1)
    Image.fromarray(big, "RGBA").save(path)


def main():
    bg = (40, 10, 22)
    # ---- red blood cells
    p = canvas(bg)
    names = [("leader_calm", "Leader"), ("leader_excited", "excited"), ("leader_curious", "curious"),
             ("nervous_calm", "Nervous"), ("nervous_shock", "shock"), ("nervous_worried", "worried"),
             ("clumsy_calm", "Clumsy"), ("clumsy_dizzy", "dizzy"), ("clumsy_oops", "oops"),
             ("nervous_relief", "relief"), ("happy", "happy"), ("plain_surprise", "surprise")]
    items = []
    for i, (ex, nm) in enumerate(names):
        cx, cy = 60 + (i % 3) * 120, 110 + (i // 3) * 130
        E.draw_rbc(p, cx, cy, 40, spin=0.0, tilt=0.15, expr=ex)
        items.append((nm, cx, cy + 52))
    # rotation study for the clumsy one
    for j in range(6):
        E.draw_rbc(p, 40 + j * 56, 610, 20, spin=j * 0.5, tilt=j * 0.28, expr=None)
    save_sheet(p, items, os.path.join(ROOT, "Red_Blood_Cells", "RBC_expression_sheet.png"),
               "Red Blood Cells — biconcave, no nucleus", bg)

    # ---- sponge tissue
    p = canvas((60, 18, 34))
    items = []
    for i, (ex, e) in enumerate([("relaxed", 0.0), ("surprised", 0.3), ("expanded", 1.0),
                                 ("uhoh", 0.8), ("relief", 0.1)]):
        cx, cy = 95 + (i % 2) * 170, 120 + (i // 2) * 200
        E.draw_sponge(p, cx, cy, 52, e=e, expr=ex, t=i)
        items.append((f"{ex} (fill {int(e*100)}%)", cx, cy + 88))
    save_sheet(p, items, os.path.join(ROOT, "Tissue_Models", "Sponge_tissue_expression_sheet.png"),
               "Expandable Tissue — analogy model", (60, 18, 34))

    # ---- neuron, NO, smooth muscle
    p = canvas((34, 10, 26))
    E.draw_neuron(p, 100, 150, 36, 0.0, "plain_happy", k_glow=0.6)
    E.draw_neuron(p, 270, 150, 36, 1.0, "plain_surprise", k_glow=1.0, dend_seed=5)
    for i, ex in enumerate(["plain_happy", "plain_surprise", "happy"]):
        E.draw_no(p, 70 + i * 110, 330, 22, ang=0.3 * i, expr=ex)
    for i, ten in enumerate([1.0, 0.5, 0.0]):
        E.draw_smc(p, 180, 440 + i * 60, 70, 13, 0.0, tension=ten, t=0.3)
    items = [("Sensory neuron", 100, 220), ("signal!", 270, 220), ("Nitric oxide (molecule)", 180, 380),
             ("smooth muscle: contracted", 180, 470), ("relaxing", 180, 530), ("relaxed", 180, 590)]
    save_sheet(p, items, os.path.join(ROOT, "Neuron_Characters", "Neuron_NO_SmoothMuscle_sheet.png"),
               "Signal crew", (34, 10, 26))

    # transparent sprites for reuse
    for ex in ["leader_calm", "leader_excited", "nervous_calm", "nervous_shock", "clumsy_calm", "clumsy_dizzy"]:
        sprite(lambda q, ex=ex: E.draw_rbc(q, 32, 32, 26, tilt=0.15, expr=ex), 64,
               os.path.join(ROOT, "Red_Blood_Cells", f"rbc_{ex}.png"))
    for ex, e in [("relaxed", 0), ("surprised", 0.3), ("expanded", 1), ("relief", 0.1)]:
        sprite(lambda q, ex=ex, e=e: E.draw_sponge(q, 80, 70, 48, e=e, expr=ex), 160,
               os.path.join(ROOT, "Tissue_Models", f"sponge_{ex}.png"))
    for ex in ["plain_happy", "plain_surprise"]:
        sprite(lambda q, ex=ex: E.draw_no(q, 32, 32, 16, expr=ex), 64,
               os.path.join(ROOT, "Molecular_Assets", f"nitric_oxide_{ex}.png"))
    sprite(lambda q: E.draw_neuron(q, 64, 64, 22, 0, "plain_happy"), 128,
           os.path.join(ROOT, "Neuron_Characters", "sensory_neuron.png"))


if __name__ == "__main__":
    main()
