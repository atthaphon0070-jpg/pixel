"""Upscale native pixel frames 3x (nearest), add branding / subtitles at
full resolution, encode H.264 + AAC.

usage: compose.py FRAMES_DIR AUDIO_WAV OUT_MP4 [--clean]
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from timeline import W, H, FPS, DURATION, cues_abs  # noqa: E402

FONT_DIR = '/usr/share/fonts/opentype/inter'
F_BOLD = os.path.join(FONT_DIR, 'Inter-Bold.otf')
F_MED = os.path.join(FONT_DIR, 'Inter-Medium.otf')
F_SEMI = os.path.join(FONT_DIR, 'Inter-SemiBold.otf')
TEXT = (250, 247, 240)


def text_layer(lines, font, center_x=None, left_x=None, top_y=None, center_y=None, spacing=1.18,
               shadow=(3, 3), shadow_blur=3, shadow_alpha=170, fill=TEXT, tracking=0):
    """Return (rgba ndarray, x0, y0) cropped to its bounding box."""
    asc, desc = font.getmetrics()
    lh = int((asc + desc) * spacing)
    widths = [font.getlength(l) + tracking * max(len(l) - 1, 0) for l in lines]
    bw = int(max(widths)) + 40
    bh = lh * len(lines) + 40
    im = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
    sh = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ds = ImageDraw.Draw(sh)
    for i, (l, w) in enumerate(zip(lines, widths)):
        x = 20 + (bw - 40 - w) / 2 if center_x is not None else 20
        y = 20 + i * lh
        if tracking:
            cx = x
            for ch in l:
                ds.text((cx + shadow[0], y + shadow[1]), ch, font=font, fill=(10, 6, 14, shadow_alpha))
                d.text((cx, y), ch, font=font, fill=fill + (255,))
                cx += font.getlength(ch) + tracking
        else:
            ds.text((x + shadow[0], y + shadow[1]), l, font=font, fill=(10, 6, 14, shadow_alpha))
            d.text((x, y), l, font=font, fill=fill + (255,))
    sh = sh.filter(ImageFilter.GaussianBlur(shadow_blur))
    out = Image.alpha_composite(sh, im)
    arr = np.asarray(out).astype(np.float32) / 255.0
    if center_x is not None:
        x0 = int(center_x - bw / 2)
    else:
        x0 = int(left_x - 20)
    if center_y is not None:
        y0 = int(center_y - bh / 2)
    else:
        y0 = int(top_y - 20)
    return arr, x0, y0


def branding():
    f1 = ImageFont.truetype(F_BOLD, 54)
    f2 = ImageFont.truetype(F_MED, 33)
    a1, x1, y1 = text_layer(['Bio Pixel'], f1, left_x=50, top_y=58, shadow=(2, 3), shadow_blur=2, shadow_alpha=150)
    a2, x2, y2 = text_layer(['By Boxer'], f2, left_x=52, top_y=126, shadow=(2, 2), shadow_blur=2, shadow_alpha=150)
    return [(a1, x1, y1), (a2, x2, y2)]


def subtitle_layers():
    out = []
    for (a, b, txt) in cues_abs():
        lines = txt.split('\n')[:2]
        size = 56
        while True:
            f = ImageFont.truetype(F_SEMI, size)
            if max(f.getlength(l) for l in lines) <= 940 or size <= 40:
                break
            size -= 2
        arr, x0, y0 = text_layer(lines, f, center_x=W / 2, center_y=int(H * 0.79), shadow=(3, 3),
                                 shadow_blur=4, shadow_alpha=225)
        out.append((a, b, arr, x0, y0))
    return out


def label_days():
    f = ImageFont.truetype(F_SEMI, 40)
    return text_layer(['DAYS LATER'], f, center_x=W / 2, top_y=300, tracking=6, shadow_alpha=160)


def blend(frame, layer, x0, y0, alpha=1.0):
    h, w = layer.shape[:2]
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb:
        return
    L = layer[ya - y0:yb - y0, xa - x0:xb - x0]
    a = L[..., 3:4] * alpha
    region = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = (region * (1 - a) + L[..., :3] * 255 * a).astype(np.uint8)


def write_srt(path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    with open(path, 'w') as f:
        for i, (a, b, txt) in enumerate(cues_abs(), 1):
            f.write(f"{i}\n{ts(a)} --> {ts(b)}\n{txt}\n\n")


def main(frames, audio, out, clean=False):
    n = int(round(DURATION * FPS))
    brand = branding()
    subs = [] if clean else subtitle_layers()
    days = label_days()
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-i', audio, '-map', '0:v', '-map', '1:a',
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '22', '-tune', 'animation', '-pix_fmt', 'yuv420p', '-profile:v', 'high',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
           '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-t', f'{DURATION:.3f}', '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        lo = np.asarray(Image.open(os.path.join(frames, f'f{i:05d}.png')).convert('RGB'))
        fr = np.repeat(np.repeat(lo, 3, 0), 3, 1).copy()
        if 46.3 <= t <= 49.6:
            a = min(1.0, (t - 46.3) / 0.25, (49.6 - t) / 0.3)
            blend(fr, days[0], days[1], days[2], a)
        for (a, b, arr, x0, y0) in subs:
            if a <= t < b:
                fade = min(1.0, (t - a) / 0.08, (b - t) / 0.08)
                blend(fr, arr, x0, y0, fade)
        for (arr, x0, y0) in brand:
            blend(fr, arr, x0, y0)
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()


if __name__ == '__main__':
    if sys.argv[1] == '--srt':
        write_srt(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], clean='--clean' in sys.argv)
