"""Master compositor: timeline dispatch, pixel-dither transitions, text overlays, encoding."""
import math
import os
import sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import *
from scenes import *

OUT_W, OUT_H = 1080, 1920
SCALE = 3
NF = int(round(DUR * FPS))
FONT_DIR = "/usr/share/fonts/opentype/inter/"


# ------------------------------------------------------------- timeline
def scene_frame(t, labels, particles):
    if t < T_S3:
        return render_mouth(t, labels)
    if t < T_S3B:
        return render_tongue(t - T_S3, labels)
    if t < T_S3C:
        return render_swallow_overview(t - T_S3B, labels)
    if t < T_S4B:
        return render_tunnel(t, labels)
    if t < T_S4C:
        return render_eso_side(t, labels)
    if t < T_S5:
        return render_tunnel(t, labels)
    if t < T_S6:
        return render_stomach(t, labels)
    if t < T_S7:
        return render_cells(t, labels, particles)
    if t < T_LOOPIN:
        return render_reveal(t, labels)
    return render_mouth(t - DUR, labels)


# (time, duration) of pixel-dither dissolves between cuts
CUTS = [(T_S3, 0.22), (T_S3B, 0.3), (T_S3C, 0.3), (T_S4B, 0.24), (T_S4C, 0.24), (T_S5, 0.2), (T_S6, 0.45), (T_S7, 0.6), (T_LOOPIN, 0.3)]


def frame(fi):
    t = fi / FPS
    labels = []
    particles = []
    img = scene_frame(t, labels, particles)
    for tc, d in CUTS:
        if tc - d / 2 <= t < tc + d / 2:
            p = (t - (tc - d / 2)) / d
            other_t = tc - 1e-3 if t >= tc else tc + 1e-3
            # render the other side frozen at the cut edge but still moving
            other_t = t - d / 2 - 1e-3 if t >= tc else t + d / 2 + 1e-3
            other_t = min(max(other_t, tc - d / 2), tc + d / 2)
            if t >= tc:
                other_t = min(other_t, tc - 1e-3)
            else:
                other_t = max(other_t, tc + 1e-3)
            ol, op_ = [], []
            other = scene_frame(other_t, ol, op_)
            if t < tc:
                a, b, pp = img, other, p
            else:
                a, b, pp = other, img, p
            # coarse 2x2-pixel dither dissolve
            th = np.kron(DITH[:H // 2, :W // 2], np.ones((2, 2), np.float32))
            m = th < pp
            out = a.copy()
            out[m] = b[m]
            img = out
            if t < tc:
                labels = labels if pp < 0.5 else ol
            else:
                labels = ol if pp < 0.5 else labels
            break
    if T_S5 - 0.12 < t < T_S5 + 0.25:   # single soft amber burst entering the stomach
        k = 1 - abs(t - T_S5 - 0.05) / 0.2
        k = clamp01(k) * 0.55
        img = img * (1 - k) + hexc("#f6d49a") * k
    img = np.clip(img, 0, 1)
    return (img * 255 + 0.5).astype(np.uint8), labels


# ------------------------------------------------------------- overlays
_font_cache = {}


def font(size, weight='SemiBold'):
    k = (size, weight)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(FONT_DIR + f"Inter-{weight}.otf", size)
    return _font_cache[k]


def text_layer(lines, size, weight, stroke, shadow=True, spacing=1.18, track=0):
    """Pre-render a centred text block to RGBA (white with dark outline + soft shadow)."""
    f = font(size, weight)
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * spacing)
    widths = [f.getlength(l) + track * max(len(l) - 1, 0) for l in lines]
    w = int(max(widths) + stroke * 2 + 24)
    h = int(lh * len(lines) + stroke * 2 + 24)
    base = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    sh = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    ds = ImageDraw.Draw(sh)
    for i, l in enumerate(lines):
        x = (w - widths[i]) / 2
        y = 12 + stroke + i * lh
        if track:
            for ch in l:
                d.text((x, y), ch, font=f, fill=(255, 252, 245, 255), stroke_width=stroke, stroke_fill=(20, 12, 24, 235))
                ds.text((x + 3, y + 4), ch, font=f, fill=(0, 0, 0, 150), stroke_width=stroke)
                x += f.getlength(ch) + track
        else:
            d.text((x, y), l, font=f, fill=(255, 252, 245, 255), stroke_width=stroke, stroke_fill=(20, 12, 24, 235))
            ds.text((x + 3, y + 4), l, font=f, fill=(0, 0, 0, 150), stroke_width=stroke)
    if shadow:
        sh = sh.filter(ImageFilter.GaussianBlur(4))
        sh.alpha_composite(base)
        base = sh
    return np.asarray(base).astype(np.float32) / 255.0


def blit(dst, layer, cx, cy, alpha=1.0, anchor='center'):
    h, w = layer.shape[:2]
    if anchor == 'center':
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
    else:
        x0, y0 = int(cx), int(cy)
    x1, y1 = x0 + w, y0 + h
    sx0, sy0 = max(0, -x0), max(0, -y0)
    x0c, y0c = max(x0, 0), max(y0, 0)
    x1c, y1c = min(x1, dst.shape[1]), min(y1, dst.shape[0])
    if x1c <= x0c or y1c <= y0c:
        return
    L = layer[sy0:sy0 + (y1c - y0c), sx0:sx0 + (x1c - x0c)]
    a = L[..., 3:4] * alpha
    region = dst[y0c:y1c, x0c:x1c].astype(np.float32)
    dst[y0c:y1c, x0c:x1c] = (region * (1 - a) + L[..., :3] * 255 * a).astype(np.uint8)


def branding_layer():
    f1 = font(60, 'Bold')
    f2 = font(36, 'SemiBold')
    w, h = 420, 170
    base = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    sh = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(base), ImageDraw.Draw(sh)
    for (txt, f, y) in (("Bio Pixel", f1, 10), ("By Boxer", f2, 84)):
        ds.text((14, y + 4), txt, font=f, fill=(0, 0, 0, 170))
        d.text((12, y), txt, font=f, fill=(255, 255, 255, 255))
    sh = sh.filter(ImageFilter.GaussianBlur(3))
    sh.alpha_composite(base)
    return np.asarray(sh).astype(np.float32) / 255.0


def wrap_two_lines(text, maxc=30):
    words = text.split()
    if len(text) <= maxc:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        sc = max(len(a), len(b))
        if best is None or sc < best[0]:
            best = (sc, [a, b])
    return best[1]


def load_subs(path):
    subs = []
    import re
    blocks = open(path, encoding='utf-8').read().strip().split("\n\n")
    for b in blocks:
        ls = b.strip().split("\n")
        m = re.match(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)", ls[1])
        g = [int(x) for x in m.groups()]
        t0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        t1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        subs.append((t0, t1, ls[2:]))
    return subs


class Overlay:
    def __init__(self, subs):
        self.brand = branding_layer()
        self.subs = [(a, b, text_layer(lines, 54, 'SemiBold', 4)) for a, b, lines in subs]
        self.lab_cache = {}

    def label(self, text, size, bold):
        k = (text, size, bold)
        if k not in self.lab_cache:
            self.lab_cache[k] = text_layer([text], int(size * 1.0), 'Bold' if bold else 'SemiBold', 3, track=4)
        return self.lab_cache[k]

    def apply(self, big, t, labels, with_subs=True):
        for lb in labels:
            L = self.label(lb['text'], lb['size'], lb.get('bold', False))
            blit(big, L, lb['x'] * SCALE, lb['y'] * SCALE, lb['alpha'])
        if with_subs:
            for a, b, L in self.subs:
                if a <= t < b:
                    blit(big, L, OUT_W / 2, OUT_H * 0.79)
        blit(big, self.brand, 44, 64, 1.0, anchor='tl')
        return big


def upscale(small):
    return np.repeat(np.repeat(small, SCALE, axis=0), SCALE, axis=1)


def _work(fi):
    return fi, frame(fi)


def ffmpeg_writer(path, crf=17):
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-x264-params", "keyint=60", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--clean', required=True)
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--end', type=float, default=DUR)
    ap.add_argument('--stills', default=None)
    a = ap.parse_args()
    ov = Overlay(load_subs(a.subs))
    f0, f1 = int(a.start * FPS), min(int(round(a.end * FPS)), NF)
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)
    w1 = ffmpeg_writer(a.out)
    w2 = ffmpeg_writer(a.clean)
    with Pool(4) as pool:
        for fi, (small, labels) in pool.imap(_work, range(f0, f1), chunksize=2):
            t = fi / FPS
            big = upscale(small)
            clean = big.copy()
            ov.apply(clean, t, labels, with_subs=False)
            ov.apply(big, t, labels, with_subs=True)
            w1.stdin.write(big.tobytes())
            w2.stdin.write(clean.tobytes())
            if a.stills and fi % 15 == 0:
                Image.fromarray(big).resize((540, 960), Image.NEAREST).save(f"{a.stills}/f{fi:05d}.png")
            if fi % 150 == 0:
                print("frame", fi, flush=True)
    for w in (w1, w2):
        w.stdin.close()
        w.wait()


if __name__ == '__main__':
    main()
