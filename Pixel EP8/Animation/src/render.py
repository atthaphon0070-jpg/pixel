"""Render Pixel EP8 frames -> clean video (no subtitles).

usage:
  python3 render.py preview 0.5 3.2 ...      # PNG stills into Render/preview
  python3 render.py sheet                    # contact sheet every second
  python3 render.py video [workers]          # full render -> Render/clean_video.mp4
"""
import os
import sys
import subprocess
import functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool

from timeline import ROOT, FPS, TOTAL_FRAMES, LW, LH, W, H, SCALE, SCENES
import scenes

FONT_B = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
FONT_M = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
RENDER = os.path.join(ROOT, "Render")


@functools.lru_cache(maxsize=256)
def text_sprite(text, size, color, bold=True, spacing=0.04):
    """RGBA sprite with soft dark shadow (no box)."""
    f = ImageFont.truetype(FONT_B if bold else FONT_M, size)
    tracking = int(size * spacing)
    widths = [f.getbbox(ch)[2] - f.getbbox(ch)[0] if ch != " " else size * 0.28 for ch in text]
    asc, desc = f.getmetrics()
    tw = int(sum(f.getlength(ch) for ch in text) + tracking * (len(text) - 1))
    pad = 14
    img = Image.new("RGBA", (tw + pad * 2, asc + desc + pad * 2), (0, 0, 0, 0))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    ds = ImageDraw.Draw(sh)
    x = pad
    for ch in text:
        ds.text((x + 3, pad + 3), ch, font=f, fill=(18, 6, 12, 200))
        d.text((x, pad), ch, font=f, fill=tuple(color) + (255,))
        x += f.getlength(ch) + tracking
    sh = sh.filter(ImageFilter.GaussianBlur(3))
    out = Image.alpha_composite(sh, img)
    return np.asarray(out).astype(np.float32)


def blit(frame, spr, cx, cy, alpha=1.0, anchor="center"):
    h, w = spr.shape[:2]
    if anchor == "center":
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
    else:
        x0, y0 = int(cx), int(cy)
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1c <= x0c or y1c <= y0c:
        return
    s = spr[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    a = s[..., 3:4] / 255.0 * alpha
    region = frame[y0c:y1c, x0c:x1c]
    frame[y0c:y1c, x0c:x1c] = region * (1 - a) + s[..., :3] * a


def branding(frame):
    blit(frame, text_sprite("Bio Pixel", 58, (247, 242, 234), True, 0.01), 44, 52, 1.0, anchor="tl")
    blit(frame, text_sprite("By Boxer", 34, (240, 232, 224), False, 0.02), 46, 118, 0.95, anchor="tl")


# transitions: (time, direction) — directional smear around cuts
CUTS = [(SCENES[1][1], 1), (SCENES[2][1], -1), (SCENES[4][1], -1), (SCENES[5][1], 1),
        (SCENES[6][1], -1), (SCENES[7][1], 1),
        (SCENES[3][1] + 3.05, 1), (SCENES[3][1] + 6.5, 1), (SCENES[3][1] + 9.65, -1),
        (SCENES[5][1] + 2.9, -1), (SCENES[5][1] + 6.0, 1), (SCENES[4][1] + 5.2, 1)]


def smear_amount(t):
    best, d = 0.0, 1
    for tc, dr in CUTS:
        dt = abs(t - tc)
        if dt < 0.12:
            k = (1 - dt / 0.12) ** 1.5
            if k > best:
                best, d = k, dr
    return best, d


def smear(arr, k, d):
    n = int(2 + 10 * k)
    step = max(1, int(4 * k)) * d
    acc = np.zeros_like(arr, dtype=np.float32)
    for i in range(n):
        acc += np.roll(arr, i * step, axis=1)
    return acc / n


def frame_at(fi, subtitles=False):
    t = fi / FPS
    p, si = scenes.render_scene(t)
    low = p.finish(glow_blur=5, vignette=0.32).astype(np.float32)
    k, d = smear_amount(t)
    if k > 0.02:
        low = smear(low, k, d)
    frame = np.repeat(np.repeat(low, SCALE, 0), SCALE, 1)
    for text, x, y, alpha, size, color in p.labels:
        a = max(0.0, min(1.0, alpha))
        if a > 0.01:
            blit(frame, text_sprite(text, size, tuple(color)), x * SCALE, y * SCALE, a)
    branding(frame)
    return np.clip(frame, 0, 255).astype(np.uint8)


def render_chunk(args):
    k, f0, f1 = args
    out = os.path.join(RENDER, f"chunk_{k:02d}.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "12",
           "-pix_fmt", "yuv420p", "-tune", "animation", out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        pr.stdin.write(frame_at(fi).tobytes())
    pr.stdin.close()
    pr.wait()
    return out


def main():
    os.makedirs(RENDER, exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "video"
    if mode == "preview":
        os.makedirs(os.path.join(RENDER, "preview"), exist_ok=True)
        for s in sys.argv[2:]:
            fi = int(round(float(s) * FPS))
            Image.fromarray(frame_at(fi)).save(os.path.join(RENDER, "preview", f"f_{float(s):06.2f}.png"))
    elif mode == "sheet":
        step = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
        t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
        t1 = float(sys.argv[4]) if len(sys.argv) > 4 else TOTAL_FRAMES / FPS
        ts = np.arange(t0, t1, step)
        cols = 6
        rows = int(np.ceil(len(ts) / cols))
        tw, th = 270, 480
        sheet = Image.new("RGB", (cols * tw, rows * (th + 24)), (10, 10, 10))
        d = ImageDraw.Draw(sheet)
        for i, t in enumerate(ts):
            im = Image.fromarray(frame_at(int(round(t * FPS)))).resize((tw, th), Image.LANCZOS)
            x, y = (i % cols) * tw, (i // cols) * (th + 24)
            sheet.paste(im, (x, y + 24))
            d.text((x + 6, y + 4), f"{t:.2f}s", fill=(255, 255, 0))
        sheet.save(os.path.join(RENDER, f"contact_{t0:05.1f}_{t1:05.1f}.png"))
    else:
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        nchunks = workers * 3
        bounds = np.linspace(0, TOTAL_FRAMES, nchunks + 1).astype(int)
        jobs = [(k, bounds[k], bounds[k + 1]) for k in range(nchunks)]
        with Pool(workers) as pool:
            outs = pool.map(render_chunk, jobs)
        lst = os.path.join(RENDER, "chunks.txt")
        with open(lst, "w") as fh:
            for o in outs:
                fh.write(f"file '{o}'\n")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                        "-c", "copy", os.path.join(RENDER, "clean_video_noaudio.mp4")], check=True)
        for o in outs:
            os.remove(o)
        os.remove(lst)


if __name__ == "__main__":
    main()
