"""BioPixel EP.21 renderer.
  python3 ep21_render.py preview 0.5 3.4 ...   -> contact sheet of given times
  python3 ep21_render.py frames                -> renders all low-res frames (multiprocess)
  python3 ep21_render.py encode                -> composites overlays at 1080x1920 and encodes
"""
import os
import sys
import json
import math
import subprocess
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ep21_scenes as SC

NARR = os.path.join(ROOT, 'Audio_Original', 'EP21_Narration.mp3')
FRAMES = os.path.join(ROOT, 'Render', 'frames')
FPS = 30
NFRAMES = int(round(SC.DURATION * FPS))
SCALE = 3

FONT_B = '/usr/share/fonts/opentype/inter/Inter-Bold.otf'
FONT_SB = '/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
FONT_M = '/usr/share/fonts/opentype/inter/Inter-Medium.otf'
FONT_XB = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'

# subtitle cues: phrase-level, timed from the word-level transcription of the original narration
CUES = [
    (0.00, 2.70, "The little swimmer crash-lands\non a bedsheet."),
    (2.95, 4.50, "Why is the floor\nmade of noodles?!"),
    (4.90, 8.30, "He explores a gigantic maze\nof fabric fibers."),
    (8.70, 11.65, "Suddenly, a hairy monster\nemerges from the shadows."),
    (11.90, 12.85, "Oh great."),
    (12.90, 14.55, "My day was going too well."),
    (14.70, 15.95, "It's a dust mite!"),
    (16.08, 19.65, "These tiny creatures live in bedding\nand feed on dead skin flakes."),
    (19.85, 21.60, "Their waste can trigger allergies."),
    (21.88, 23.25, "Eating dead skin?"),
    (23.35, 24.70, "Dude, get a hobby!"),
    (24.85, 26.30, "The monster charges."),
    (26.42, 28.88, "He dodges its legs,\nslides between the fibers,"),
    (28.90, 30.50, "and narrowly escapes."),
    (30.76, 33.15, "Too slow, you oversized\ndust nugget!"),
    (33.35, 36.90, "Suddenly, a terrifying roar\nshakes the entire world."),
    (37.08, 38.45, "A vacuum cleaner!"),
    (38.56, 41.35, "Both the swimmer and the monster\nare sucked inside."),
    (41.50, 43.30, "They stare awkwardly\nat each other."),
    (43.45, 44.40, "Fantastic."),
    (44.48, 45.58, "Now we're roommates."),
    (45.62, 47.30, "You're paying rent."),
]

def narration_pcm(sr=16000):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', NARR, '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768, sr

def mouth_env():
    x, sr = narration_pcm()
    hop = sr // FPS
    n = NFRAMES
    env = np.zeros(n)
    for i in range(n):
        seg = x[i * hop:(i * hop) + hop * 2]
        env[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    env = env / (np.percentile(env[env > 0], 95) + 1e-9)
    # map to mouth openness with a little quantisation -> snappy pixel lip flaps
    m = np.clip((env - .12) * 1.5, 0, 1)
    m = np.round(m * 4) / 4
    return m

def init_worker(m):
    SC.MOUTH = m
    SC.init_env()

def render_one(fi):
    arr, labels = SC.render(fi)
    Image.fromarray(arr).save(os.path.join(FRAMES, f'{fi:05d}.png'))
    with open(os.path.join(FRAMES, f'{fi:05d}.json'), 'w') as fh:
        json.dump(labels, fh)
    return fi

# ---------------------------------------------------------------------------
# full-resolution overlays
# ---------------------------------------------------------------------------
_FONTS = {}
def font(path, size):
    k = (path, size)
    if k not in _FONTS:
        _FONTS[k] = ImageFont.truetype(path, size)
    return _FONTS[k]

def draw_branding(img):
    d = ImageDraw.Draw(img)
    x, y = 58, 96
    for (txt, f, yy) in (("Bio Pixel", font(FONT_XB, 66), y), ("By Boxer", font(FONT_SB, 38), y + 78)):
        for dx, dy in ((4, 5), (3, 4), (2, 3)):
            d.text((x + dx, yy + dy), txt, font=f, fill=(0, 0, 0, 120))
        d.text((x, yy), txt, font=f, fill=(255, 255, 255, 255))

def draw_subtitle(img, t):
    for a, b, txt in CUES:
        if a <= t < b:
            break
    else:
        return
    d = ImageDraw.Draw(img)
    f = font(FONT_B, 52)
    lines = txt.split('\n')
    lh = 66
    cy = int(1920 * 0.79)
    y0 = cy - (len(lines) * lh) // 2
    pop = min(1.0, (t - a) / 0.08)
    for i, ln in enumerate(lines):
        w = d.textlength(ln, font=f)
        x = (1080 - w) / 2
        y = y0 + i * lh
        d.text((x, y), ln, font=f, fill=(255, 255, 255, int(255 * pop)), stroke_width=6, stroke_fill=(10, 12, 22, int(235 * pop)))

def draw_label(img, L, t):
    """retro game-style label: typewriter reveal, pixel border, pointer line"""
    if not (L['t0'] <= t < L['t1']):
        return
    d = ImageDraw.Draw(img)
    f = font(FONT_XB, 40)
    txt = L['text']
    n = int(min(len(txt), (t - L['t0']) / 0.025 + 1))
    shown = txt[:n]
    tw = d.textlength(txt, font=f)
    cx, cy = L['x'] * SCALE, L['y'] * SCALE
    w, h = tw + 56, 74
    x0, y0 = cx - w / 2, cy - h / 2
    x0 = max(30, min(1050 - w, x0))
    col = tuple(L['col'])
    fade = min(1, (L['t1'] - t) / .12)
    a = int(255 * fade)
    # pointer
    px, py = L['px'] * SCALE, L['py'] * SCALE
    ax = min(max(px, x0 + 24), x0 + w - 24)
    ay = y0 + h if py > cy else y0
    grow = min(1, (t - L['t0']) / .18)
    ex, ey = ax + (px - ax) * grow, ay + (py - ay) * grow
    d.line([(ax, ay), (ex, ey)], fill=(10, 12, 22, a), width=10)
    d.line([(ax, ay), (ex, ey)], fill=col + (a,), width=4)
    d.rectangle([ex - 8, ey - 8, ex + 8, ey + 8], fill=(10, 12, 22, a))
    d.rectangle([ex - 4, ey - 4, ex + 4, ey + 4], fill=col + (a,))
    # box (stepped pixel corners)
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(14, 16, 28, int(225 * fade)))
    for k in range(3):
        d.rectangle([x0 + k * 3, y0 + k * 3, x0 + w - k * 3, y0 + h - k * 3], outline=col + (a,) if k == 1 else (10, 12, 22, a), width=3)
    d.text((x0 + 28, y0 + 14), shown, font=f, fill=(255, 255, 255, a))
    if n < len(txt) and int(t * 20) % 2 == 0:
        cw = d.textlength(shown, font=f)
        d.rectangle([x0 + 30 + cw, y0 + 18, x0 + 48 + cw, y0 + 58], fill=col + (a,))

def compose_full(fi, subs=True):
    t = fi / FPS
    low = Image.open(os.path.join(FRAMES, f'{fi:05d}.png'))
    labels = json.load(open(os.path.join(FRAMES, f'{fi:05d}.json')))
    big = low.resize((1080, 1920), Image.NEAREST).convert('RGBA')
    ov = Image.new('RGBA', big.size, (0, 0, 0, 0))
    for L in labels:
        draw_label(ov, L, t)
    draw_branding(ov)
    if subs:
        draw_subtitle(ov, t)
    big.alpha_composite(ov)
    return big.convert('RGB')

def write_srt(path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    with open(path, 'w') as fh:
        for i, (a, b, txt) in enumerate(CUES, 1):
            fh.write(f"{i}\n{ts(a)} --> {ts(b)}\n{txt}\n\n")

# ---------------------------------------------------------------------------
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'preview':
        m = mouth_env()
        init_worker(m)
        times = [float(x) for x in sys.argv[3:]]
        out = sys.argv[2]
        cols = min(len(times), 6)
        rows = (len(times) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * 360, rows * 640))
        os.makedirs(FRAMES, exist_ok=True)
        for i, tt in enumerate(times):
            fi = int(round(tt * FPS))
            render_one(fi)
            big = compose_full(fi)
            sheet.paste(big.resize((360, 640), Image.BILINEAR), ((i % cols) * 360, (i // cols) * 640))
        sheet.save(out)
    elif mode == 'single':
        m = mouth_env()
        init_worker(m)
        os.makedirs(FRAMES, exist_ok=True)
        fi = int(round(float(sys.argv[3]) * FPS))
        render_one(fi)
        compose_full(fi).save(sys.argv[2])
    elif mode == 'frames':
        os.makedirs(FRAMES, exist_ok=True)
        m = mouth_env()
        np.save(os.path.join(ROOT, 'Render', 'mouth_env.npy'), m)
        SC.init_env()   # build once in the parent so forked workers share it
        SC.MOUTH = m
        with Pool(4, initializer=init_worker, initargs=(m,)) as p:
            for k, fi in enumerate(p.imap_unordered(render_one, range(NFRAMES), chunksize=8)):
                if k % 150 == 0:
                    print('frame', k, flush=True)
    elif mode == 'encode':
        audio = sys.argv[2]
        outs = [(os.path.join(ROOT, 'Final', 'Pixel_EP21_Monsters_Under_The_Bedsheet.mp4'), True),
                (os.path.join(ROOT, 'Final', 'Pixel_EP21_Monsters_Under_The_Bedsheet_CLEAN_no_subtitles.mp4'), False)]
        for path, subs in outs:
            cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', str(FPS), '-i', '-',
                   '-i', audio, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-tune', 'animation',
                   '-pix_fmt', 'yuv420p', '-r', str(FPS), '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-movflags', '+faststart',
                   '-t', str(SC.DURATION), path]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for fi in range(NFRAMES):
                p.stdin.write(compose_full(fi, subs).tobytes())
                if fi % 300 == 0:
                    print(path[-30:], fi, flush=True)
            p.stdin.close()
            p.wait()
        write_srt(os.path.join(ROOT, 'Subtitles', 'Pixel_EP21_Monsters_Under_The_Bedsheet_EN.srt'))
