#!/usr/bin/env python3
"""Pixel EP1 renderer.

usage:
  python3 render.py stills 0 5 12.5 ...        # preview PNGs -> Render/previews
  python3 render.py video [--start S --end E]  # full render -> Render/*.mp4 (clean + subtitled)
"""
import os
import sys
import subprocess
import time
import numpy as np
import cv2
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from biopixel.core import W, H, SCALE, BAYER, XS, YS, F32, hexc   # noqa: E402
from biopixel import timeline as TL                                   # noqa: E402
from biopixel import subs                                             # noqa: E402

FW, FH = W * SCALE, H * SCALE
VIGN = (1 - 0.38 * (((XS - W / 2) / (W * 0.62)) ** 2 + ((YS - H / 2) / (H * 0.62)) ** 2)).clip(0.45, 1).astype(F32)


def compose(t):
    img, glows, labels, banners, tl = TL.frame(t)
    img = img * VIGN[..., None] * (1 + tl)
    # bloom source: bright pixels + explicit light sources
    bright = np.clip(img - 0.62, 0, None)
    gl = np.zeros_like(img)
    for (x, y, r, col, s) in glows:
        g = np.exp(-(((XS - x) ** 2 + (YS - y) ** 2) / (r * r)) * 1.2) * s
        gl += g[..., None] * col
    # pixel-art quantisation (ordered dither) keeps every glow on the pixel grid
    q = np.floor(np.clip(img + gl * 0.35, 0, 1) * 40 + BAYER[..., None]) / 40
    base = (np.clip(q, 0, 1) * 255).astype(np.uint8)
    base = np.repeat(np.repeat(base, SCALE, 0), SCALE, 1)
    bl = cv2.GaussianBlur(bright, (0, 0), 3.0) * 0.55 + cv2.GaussianBlur(bright, (0, 0), 10.0) * 0.6 + gl * 0.35
    bl = cv2.resize(bl, (FW, FH), interpolation=cv2.INTER_LINEAR)
    out = np.clip(base.astype(F32) + bl * 255 * 0.85, 0, 255).astype(np.uint8)
    out = subs.draw_overlays(out, labels, banners)
    return out


def _work(i):
    t = i / TL.FPS
    return i, compose(t).tobytes()


def stills(times):
    from PIL import Image
    od = os.path.join(ROOT, 'Render', 'previews')
    os.makedirs(od, exist_ok=True)
    cues = subs.build_cues(os.path.join(ROOT, 'Subtitles', 'narration_transcript.json'), TL.VOICE_OFFSETS)
    st = subs.Subtitler(cues)
    for t in times:
        t0 = time.time()
        fr = compose(t)
        ov, a = st.overlay(t)
        if ov is not None:
            fr = subs.composite_sub(fr, ov, a)
        Image.fromarray(fr).save(os.path.join(od, f'p_{t:06.2f}.png'))
        print(f'{t:6.2f}s  {time.time() - t0:.2f}s')


def ffmpeg_writer(path, crf):
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{FW}x{FH}',
           '-r', str(TL.FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf),
           '-tune', 'animation', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def video(start=0.0, end=None, tag=''):
    end = TL.T_TOTAL if end is None else end
    f0, f1 = int(round(start * TL.FPS)), min(int(round(end * TL.FPS)), TL.N_FRAMES)
    rd = os.path.join(ROOT, 'Render')
    os.makedirs(rd, exist_ok=True)
    cues = subs.build_cues(os.path.join(ROOT, 'Subtitles', 'narration_transcript.json'), TL.VOICE_OFFSETS)
    st = subs.Subtitler(cues)
    clean = ffmpeg_writer(os.path.join(rd, f'video_clean{tag}.mp4'), 18)
    subd = ffmpeg_writer(os.path.join(rd, f'video_subtitled{tag}.mp4'), 18)
    t0 = time.time()
    with Pool(4) as pool:
        for i, buf in pool.imap(_work, range(f0, f1), chunksize=2):
            fr = np.frombuffer(buf, np.uint8).reshape(FH, FW, 3)
            clean.stdin.write(buf)
            ov, a = st.overlay(i / TL.FPS)
            if ov is not None:
                fr = subs.composite_sub(fr.copy(), ov, a)
            subd.stdin.write(fr.tobytes())
            if i % 60 == 0:
                el = time.time() - t0
                print(f'frame {i}/{f1}  {el:.0f}s elapsed', flush=True)
    for p in (clean, subd):
        p.stdin.close()
        p.wait()
    print('done', time.time() - t0)


if __name__ == '__main__':
    if sys.argv[1] == 'stills':
        stills([float(x) for x in sys.argv[2:]])
    else:
        args = sys.argv[2:]
        s = float(args[args.index('--start') + 1]) if '--start' in args else 0.0
        e = float(args[args.index('--end') + 1]) if '--end' in args else None
        tag = args[args.index('--tag') + 1] if '--tag' in args else ''
        video(s, e, tag)
