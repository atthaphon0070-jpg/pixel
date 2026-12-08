"""Render BioPixel EP.20 video frames (clean + subtitled) at 1080x1920 / 30 fps."""
import os, sys, json, subprocess, math
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scenes
from bp_gfx import W, H

FPS = scenes.FPS
N = int(round(scenes.DURATION * FPS))
OW, OH = 1080, 1920
NARR = os.path.join(ROOT, 'Audio_Original', 'EP20_Narration.mp3')

SUBS = json.load(open(os.path.join(HERE, 'subtitles.json')))


def narration_env():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', NARR, '-ac', '1', '-ar', '16000', '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    hop = 16000 // FPS
    n = len(a) // hop + 1
    env = np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    env = env / np.percentile(env, 95)
    return np.clip(env, 0, 1.2)


def init():
    scenes.ENV = narration_env()


def render_internal(i):
    T = i / FPS
    img = scenes.frame(T).convert('RGB')
    a = np.asarray(img)
    dx, dy = scenes.shake_offset(T)
    if dx or dy:
        p = 8
        pad = np.pad(a, ((p, p), (p, p), (0, 0)), mode='edge')
        a = pad[p - dy:p - dy + H, p - dx:p - dx + W]
    return np.ascontiguousarray(a).tobytes()


# ---------------------------------------------------------------- overlays
def text_layer(lines, fnt, stroke, fill=(255, 255, 255, 255), stroke_fill=(14, 16, 22, 255), spacing=10, shadow=None):
    d0 = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    boxes = [d0.textbbox((0, 0), l, font=fnt, stroke_width=stroke) for l in lines]
    lh = max(b[3] - b[1] for b in boxes)
    w = max(b[2] - b[0] for b in boxes) + 16
    h = lh * len(lines) + spacing * (len(lines) - 1) + 16
    img = Image.new('RGBA', (w, h))
    d = ImageDraw.Draw(img)
    y = 8
    for l, b in zip(lines, boxes):
        x = (w - (b[2] - b[0])) / 2 - b[0]
        if shadow:
            d.text((x + shadow, y - b[1] + shadow), l, font=fnt, fill=(0, 0, 0, 140), stroke_width=stroke, stroke_fill=(0, 0, 0, 140))
        d.text((x, y - b[1]), l, font=fnt, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        y += lh + spacing
    return img


def wrap(text, fnt, maxw):
    d0 = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    words = text.split()
    lines, cur = [], ''
    for w in words:
        t = (cur + ' ' + w).strip()
        if d0.textlength(t, font=fnt) <= maxw:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) == 2:  # balance two lines
        best = None
        for k in range(1, len(words)):
            a, b = ' '.join(words[:k]), ' '.join(words[k:])
            m = max(d0.textlength(a, font=fnt), d0.textlength(b, font=fnt))
            if m <= maxw and (best is None or m < best[0]):
                best = (m, [a, b])
        if best:
            lines = best[1]
    return lines


def build_overlays():
    sub_font = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-SemiBold.otf', 58)
    subs = []
    for s in SUBS:
        lines = wrap(s['text'], sub_font, 900)
        assert len(lines) <= 2, s
        im = text_layer(lines, sub_font, 5, spacing=8)
        x = (OW - im.size[0]) // 2
        y = int(OH * 0.79 - im.size[1] / 2)
        subs.append((s['start'], s['end'], x, y, np.asarray(im).astype(np.float32)))
    f1 = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Bold.otf', 66)
    f2 = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-SemiBold.otf', 38)
    b = Image.new('RGBA', (460, 170))
    d = ImageDraw.Draw(b)
    for (txt, f, y) in (('Bio Pixel', f1, 4), ('By Boxer', f2, 84)):
        d.text((8 + 3, y + 4), txt, font=f, fill=(0, 0, 0, 170), stroke_width=3, stroke_fill=(0, 0, 0, 110))
        d.text((8, y), txt, font=f, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(20, 22, 30, 150))
    brand = (52, 70, np.asarray(b).astype(np.float32))
    return subs, brand


def comp(frame, x, y, arr):
    h, w = arr.shape[:2]
    region = frame[y:y + h, x:x + w].astype(np.float32)
    a = arr[..., 3:4] / 255.0
    frame[y:y + h, x:x + w] = (region * (1 - a) + arr[..., :3] * a).astype(np.uint8)


def ffmpeg_out(path):
    return subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
                             '-tune', 'animation', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)


def main():
    out_dir = os.path.join(ROOT, 'Render')
    clean = ffmpeg_out(os.path.join(out_dir, 'EP20_video_clean_noaudio.mp4'))
    subbed = ffmpeg_out(os.path.join(out_dir, 'EP20_video_subtitled_noaudio.mp4'))
    subs, brand = build_overlays()
    stills = {int(t * FPS) for t in (0.3, 2.6, 4.5, 7.7, 12.9, 15.3, 19.6, 23.5, 25.4, 29.0, 31.0, 34.0, 36.5, 37.95,
                                      39.5, 41.9, 43.0, 45.0, 46.9, 47.8, 50.1, 52.0, 54.6)}
    with Pool(4, initializer=init) as pool:
        for i, buf in enumerate(pool.imap(render_internal, range(N), chunksize=6)):
            a = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            big = a.repeat(3, axis=0).repeat(3, axis=1)
            big = np.ascontiguousarray(big)
            comp(big, brand[0], brand[1], brand[2])
            clean.stdin.write(big.tobytes())
            T = i / FPS
            for (s0, s1, x, y, arr) in subs:
                if s0 <= T < s1:
                    comp(big, x, y, arr)
            subbed.stdin.write(big.tobytes())
            if i in stills:
                Image.fromarray(big).save(os.path.join(ROOT, 'Camera_Sequences', f'still_{T:05.2f}.png'))
            if i % 150 == 0:
                print('frame', i, '/', N, flush=True)
    for p in (clean, subbed):
        p.stdin.close()
        p.wait()
    print('done')


if __name__ == '__main__':
    main()
