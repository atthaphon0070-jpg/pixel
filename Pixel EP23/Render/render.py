#!/usr/bin/env python3
"""Render EP23 frames -> silent H.264 segments (parallel) -> concat.

usage: render.py stills t1 t2 ...   |   render.py video [workers]
"""
import os, sys, subprocess, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from timeline import LINES, VIDEO_DURATION, FPS  # noqa
import scenes  # noqa
import direct  # noqa

NARR = os.path.join(ROOT, 'Audio_Original', 'EP23_Narration.mp3')
FONT_B = '/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf'
FONT_SB = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
FONT_M = '/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf'


def envelope():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', NARR, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    hop = 16000 // FPS
    n = len(a) // hop
    rms = np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1))
    rms = rms / (np.percentile(rms, 95) + 1e-9)
    # light smoothing, keep syllable motion
    out = np.convolve(rms, [0.25, 0.5, 0.25], 'same')
    return np.clip(out, 0, 1.4)


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size)


def make_brand():
    img = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f1, f2 = font(FONT_B, 66), font(FONT_M, 38)
    for (txt, f, y) in (("Bio Pixel", f1, 92), ("By Boxer", f2, 168)):
        for o in ((3, 4), (2, 3)):
            d.text((64 + o[0], y + o[1]), txt, font=f, fill=(0, 0, 0, 150))
        d.text((64, y), txt, font=f, fill=(255, 255, 255, 255))
    return img


def wrap(txt, f, maxw, d):
    words = txt.split()
    lines, cur = [], ''
    for w in words:
        cand = (cur + ' ' + w).strip()
        if d.textlength(cand, font=f) <= maxw:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) > 2:  # rebalance into two lines
        mid = len(words) // 2
        best = None
        for k in range(1, len(words)):
            a, b = ' '.join(words[:k]), ' '.join(words[k:])
            m = max(d.textlength(a, font=f), d.textlength(b, font=f))
            if best is None or m < best[0]:
                best = (m, [a, b])
        lines = best[1]
    elif len(lines) == 2:
        best = None
        for k in range(1, len(words)):
            a, b = ' '.join(words[:k]), ' '.join(words[k:])
            m = max(d.textlength(a, font=f), d.textlength(b, font=f))
            if best is None or m < best[0]:
                best = (m, [a, b])
        lines = best[1]
    return lines


def make_subs():
    out = []
    for a, b, txt, k in LINES:
        size = 58
        while True:
            f = font(FONT_SB, size)
            img = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            lines = wrap(txt, f, 930, d)
            if all(d.textlength(l, font=f) <= 960 for l in lines) or size < 40:
                break
            size -= 2
        lh = int(size * 1.22)
        y0 = int(1920 * 0.79) - (len(lines) * lh) // 2
        for i, l in enumerate(lines):
            w = d.textlength(l, font=f)
            d.text(((1080 - w) / 2, y0 + i * lh), l, font=f, fill=(255, 255, 255, 255),
                   stroke_width=5, stroke_fill=(12, 14, 18, 235))
        out.append((a, b + 0.15, img))
    return out


BRAND = None
SUBS = None


def compose(t):
    cv = direct.frame(t)
    big = np.repeat(np.repeat(cv, 3, 0), 3, 1)
    img = Image.fromarray(big, 'RGB')
    img.paste(BRAND, (0, 0), BRAND)
    for a, b, s in SUBS:
        if a <= t < b:
            img.paste(s, (0, 0), s)
    return img


def init():
    global BRAND, SUBS
    scenes.set_envelope(envelope(), LINES)
    BRAND = make_brand()
    SUBS = make_subs()


def render_segment(args):
    idx, f0, f1, path = args
    init()
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
           '-tune', 'animation', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        p.stdin.write(compose(fi / FPS).tobytes())
        if fi % 60 == 0:
            print(f'[seg {idx}] frame {fi}', flush=True)
    p.stdin.close()
    p.wait()
    return path


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'stills':
        init()
        od = os.path.join(ROOT, 'Render', 'stills')
        os.makedirs(od, exist_ok=True)
        for a in sys.argv[2:]:
            t = float(a)
            compose(t).resize((540, 960), Image.NEAREST).save(os.path.join(od, f't{t:06.2f}.png'))
        print('ok')
    else:
        from multiprocessing import Pool
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        nf = int(round(VIDEO_DURATION * FPS))
        segdir = os.path.join(ROOT, 'Render', 'segments')
        os.makedirs(segdir, exist_ok=True)
        bounds = [round(i * nf / nw) for i in range(nw + 1)]
        jobs = [(i, bounds[i], bounds[i + 1], os.path.join(segdir, f'seg{i:02d}.mp4')) for i in range(nw)]
        with Pool(nw) as pool:
            paths = pool.map(render_segment, jobs)
        lst = os.path.join(segdir, 'list.txt')
        with open(lst, 'w') as f:
            for p in paths:
                f.write(f"file '{p}'\n")
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                        os.path.join(ROOT, 'Render', 'EP23_video_silent.mp4')], check=True)
        print('done', nf, 'frames')
