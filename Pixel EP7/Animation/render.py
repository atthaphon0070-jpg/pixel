"""Render Pixel EP7 frames -> clean MP4 (branding + labels, no subtitles).

usage: python3 render.py [out.mp4] [--frames a:b] [--sheet png]
"""
import os
import sys
import subprocess
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline as TL
from bp_engine import compose_full, W, H, SCALE
import ep7_shots

FONT_DIR = "/usr/share/fonts/opentype/inter"
FW, FH = W * SCALE, H * SCALE
_fonts = {}


def font(name, size):
    k = (name, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    return _fonts[k]


def branding_layer():
    """Fixed top-left 'Bio Pixel / By Boxer' (independent of camera motion)."""
    im = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    sh = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    x, y = 54, 70
    for layer, col, off in ((sh, (0, 0, 0, 150), 3), (im, (250, 247, 240, 255), 0)):
        d = ImageDraw.Draw(layer)
        d.text((x + off, y + off), "Bio Pixel", font=font("Inter-Bold.otf", 58), fill=col)
        d.text((x + off + 2, y + 74 + off), "By Boxer", font=font("Inter-Medium.otf", 34), fill=col)
    from PIL import ImageFilter
    sh = sh.filter(ImageFilter.GaussianBlur(2.5))
    return Image.alpha_composite(sh, im)


BRAND = None


def draw_labels(img, labels):
    if not labels:
        return img
    base = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for L in labels:
        size = int(46 * L["size"])
        f = font("Inter-ExtraBold.otf", size)
        x, y = L["x"] * SCALE, L["y"] * SCALE
        a = int(255 * L["a"])
        bb = d.textbbox((0, 0), L["text"], font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        x = min(max(x, tw / 2 + 40), FW - tw / 2 - 40)
        tx, ty = x - tw / 2 - bb[0], y - th / 2 - bb[1]
        d.text((tx, ty), L["text"], font=f, fill=L["color"] + (a,), stroke_width=max(3, size // 9), stroke_fill=(20, 6, 10, int(a * 0.9)))
        if L.get("accent"):
            ac = L["accent"]
            d.rectangle((x - tw / 2, ty + bb[3] + 8, x - tw / 2 + tw * min(1, L["a"] * 1.4), ty + bb[3] + 14), fill=tuple(ac) + (a,))
    return np.asarray(Image.alpha_composite(base, over).convert("RGB"))


def frame(i):
    global BRAND
    if BRAND is None:
        BRAND = branding_layer()
    t = i / TL.FPS
    b, g, labels = ep7_shots.render(t)
    img = compose_full(b, g)
    img = draw_labels(img, labels)
    out = Image.alpha_composite(Image.fromarray(img).convert("RGBA"), BRAND).convert("RGB")
    return np.asarray(out)


def frame_bytes(i):
    return frame(i).tobytes()


def main():
    args = sys.argv[1:]
    if "--sheet" in args:
        out = args[args.index("--sheet") + 1]
        times = [float(x) for x in args[args.index("--times") + 1].split(",")]
        with Pool(4) as p:
            ims = p.map(frame, [int(round(t * TL.FPS)) for t in times])
        cols = 6
        th = [Image.fromarray(im).resize((FW // 5, FH // 5), Image.LANCZOS) for im in ims]
        rows = (len(th) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * FW // 5, rows * FH // 5))
        for k, im in enumerate(th):
            ImageDraw.Draw(im).text((8, 350), f"{times[k]:.2f}", fill=(255, 255, 0), font=font("Inter-Bold.otf", 22))
            sheet.paste(im, ((k % cols) * FW // 5, (k // cols) * FH // 5))
        sheet.save(out)
        return
    out = args[0] if args else os.path.join(TL.ROOT, "Render", "ep7_clean_noaudio.mp4")
    a, b = 0, TL.TOTAL_FRAMES
    if "--frames" in args:
        a, b = [int(x) for x in args[args.index("--frames") + 1].split(":")]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{FW}x{FH}", "-r", str(TL.FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(4) as p:
        for k, buf in enumerate(p.imap(frame_bytes, range(a, b), chunksize=4)):
            pr.stdin.write(buf)
            if k % 60 == 0:
                print(f"frame {a + k}/{b}", flush=True)
    pr.stdin.close()
    pr.wait()
    print("done", out)


if __name__ == "__main__":
    main()
