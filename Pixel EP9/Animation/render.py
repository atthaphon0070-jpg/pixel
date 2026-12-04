"""BioPixel EP9 master renderer.

  python3 render.py frames OUT_DIR [start end]   -> internal 360x640 pixel frames (parallel, 4 workers)
  python3 render.py compose FRAME_DIR OUT.mp4 [--clean]  -> 1080x1920 30fps video (no audio), overlays
"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Assets')); sys.path.insert(0, HERE)
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FPS = 30
DUR = 57.6                     # 30 bars at 125 BPM -> musical loop closes exactly
NF = int(round(DUR * FPS))     # 1728 frames
FONT_B = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
FONT_R = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
VO_START = [0.45, 7.30, 13.10, 20.10, 28.40, 36.60, 45.40]


def frame_internal(t):
    from biopixel.core import over, ease, seg, zoom_blur, bloom, pixelize, W, H, col, clamp01
    import scene_strike as s1, scene_venom as s2, scene_cells as s3, scene_vessel as s4
    import scene_spread as s56, scene_urgency as s78

    def blend(fa, fb, a, b, zb=0.12):
        q = ease(seg(t, a, b))
        img = over(fa(t), fb(t), q)
        return zoom_blur(img, (W / 2, H / 2), zb * np.sin(np.pi * q)) if zb else img

    if t < 4.35:
        img = s1.render_forest_frame(t)
    elif t < 4.6:
        img = blend(s1.render_forest_frame, s2.render_s2, 4.35, 4.6, 0.08)
    elif t < 12.4:
        img = s2.render_s2(t)
    elif t < 12.75:
        img = blend(s2.render_s2, s3.render_s3, 12.4, 12.75)
    elif t < 19.6:
        img = s3.render_s3(t)
    elif t < 19.95:
        img = blend(s3.render_s3, s4.render_s4, 19.6, 19.95)
    elif t < 28.0:
        img = s4.render_s4(t)
    elif t < 28.4:
        img = blend(s4.render_s4, s56.render_s5, 28.0, 28.4)
    elif t < 36.0:
        img = s56.render_s5(t)
    elif t < 36.4:
        img = blend(s56.render_s5, s56.render_s6, 36.0, 36.4)
    elif t < 44.6:
        img = s56.render_s6(t)
    elif t < 55.0:
        img = s78.render_s7(t)
    else:
        img = s78.render_s8(t)
    img = np.nan_to_num(img)
    # global grade: gentle filmic shoulder + bloom (selective)
    img = bloom(img, thresh=0.78, s=5, k=0.35)
    img = img / (1 + 0.18 * img)
    img = clamp01((img - 0.02) * 1.08)
    return pixelize(img, 26)


def render_frames(out_dir, a, b):
    os.makedirs(out_dir, exist_ok=True)
    from multiprocessing import Pool
    todo = [i for i in range(a, b) if not os.path.exists(os.path.join(out_dir, f'f{i:05d}.png'))]
    with Pool(4) as pool:
        for k, _ in enumerate(pool.imap_unordered(_job, [(out_dir, i) for i in todo], chunksize=2)):
            if k % 50 == 0:
                print(f'{k}/{len(todo)} {time.strftime("%X")}', flush=True)


def _job(args):
    out_dir, i = args
    import warnings; warnings.filterwarnings('ignore')
    img = frame_internal(i / FPS)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(os.path.join(out_dir, f'f{i:05d}.png'))
    return i


# ------------------------------------------------------------------ overlays (full resolution)

def cues():
    words = json.load(open(os.path.join(HERE, '..', 'Subtitles', 'narration_transcript_words.json')))
    plan = {  # phrase splits (indices into word list, end-exclusive)
        'VOICE 01.mp3': [(0, 5), (5, 10), (10, 17)],
        'VOICE 02.mp3': [(0, 6), (6, 12)],
        'VOICE 03.mp3': [(0, 2), (2, 8), (8, 12)],
        'VOICE 04.mp3': [(0, 7), (7, 15)],
        'VOICE 05.mp3': [(0, 6), (6, 14)],
        'VOICE 06.mp3': [(0, 6), (6, 16)],
        'VOICE 07.mp3': [(0, 10), (10, 18)],
    }
    out = []
    for k, (fn, segs) in enumerate(plan.items()):
        w = words[fn]['words']
        for a, b in segs:
            text = ''.join(x[0] for x in w[a:b]).strip()
            out.append([VO_START[k] + w[a][1], VO_START[k] + w[b - 1][2] + 0.25, text])
    for i in range(len(out) - 1):  # no overlap, no flicker gaps < 0.3 s
        if out[i + 1][0] - out[i][1] < 0.3:
            out[i][1] = out[i + 1][0] - 0.02
    return out


LABELS = [  # t0, t1, text, x, y, size, anchor
    (6.3, 9.3, 'VENOM', 640, 860, 46, 'mm'),
    (15.7, 17.75, 'PHOSPHOLIPASE A2', 540, 400, 38, 'mm'),
    (22.8, 24.85, 'METALLOPROTEINASES', 540, 300, 38, 'mm'),
    (25.5, 27.1, 'CAPILLARY DAMAGE', 540, 1150, 40, 'mm'),
    (26.6, 28.0, 'FLUID LEAKAGE', 540, 1220, 40, 'mm'),
    (28.6, 35.9, 'TIME COMPRESSED', 1036, 76, 30, 'rm'),
    (32.0, 35.9, 'EFFECTS VARY BY SPECIES, DOSE & BITE SITE', 540, 1330, 30, 'mm'),
    (37.0, 39.7, 'INFLAMMATION', 540, 930, 42, 'mm'),
    (40.8, 43.5, 'PAIN SIGNALS', 770, 1180, 36, 'mm'),
    (47.6, 49.8, 'TIME COMPRESSED', 1036, 76, 30, 'rm'),
    (50.2, 51.7, 'ANTIVENOM', 876, 470, 34, 'mm'),
    (52.3, 54.95, 'ANTIVENOM NEUTRALIZES TOXINS', 540, 330, 36, 'mm'),
    (52.5, 54.95, 'IT CANNOT UNDO EXISTING DAMAGE', 540, 384, 30, 'mm'),
]
SAFETY = [(48.0, 55.0, 'KEEP STILL. SEEK EMERGENCY CARE.', 1190, 46),
          (50.6, 55.0, 'DO NOT CUT OR SUCK THE WOUND.', 1262, 40)]


def wrap(text, font, maxw, draw):
    words = text.split(); lines = ['']
    for w in words:
        trial = (lines[-1] + ' ' + w).strip()
        if draw.textlength(trial, font=font) <= maxw:
            lines[-1] = trial
        else:
            lines.append(w)
    if len(lines) == 2:  # balance the two lines
        best = None
        for i in range(1, len(words)):
            a, b = ' '.join(words[:i]), ' '.join(words[i:])
            m = max(draw.textlength(a, font=font), draw.textlength(b, font=font))
            if m <= maxw and (best is None or m < best[0]):
                best = (m, [a, b])
        if best:
            lines = best[1]
    return lines[:2]


def alpha_env(t, a, b, f=0.15):
    return max(0.0, min(1.0, (t - a) / f, (b - t) / f))


class Overlay:
    def __init__(self, subtitles=True):
        self.sub = subtitles
        self.cues = cues()
        self.fb = {s: ImageFont.truetype(FONT_B, s) for s in (30, 34, 36, 38, 40, 42, 46, 48, 54, 56, 58)}
        self.fbrand2 = ImageFont.truetype(FONT_R, 34)

    def text_layer(self, t):
        lay = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        items = []
        # branding: fixed top-left, independent of camera motion
        items.append(('Bio Pixel', (48, 52), self.fb[58], 1.0, 'la', (246, 244, 238)))
        items.append(('By Boxer', (50, 118), self.fbrand2, 1.0, 'la', (236, 232, 224)))
        for a, b, txt, x, y, sz, anc in LABELS:
            al = alpha_env(t, a, b, 0.2)
            if al > 0:
                items.append((' '.join(txt) if len(txt) < 14 else txt, (x, y), self.fb[sz], al * 0.95, anc, (255, 236, 200)))
        for a, b, txt, y, sz in SAFETY:
            al = alpha_env(t, a, b, 0.2)
            if al > 0:
                items.append((txt, (540, y), self.fb[sz], al, 'mm', (255, 255, 255)))
        if self.sub:
            for a, b, txt in self.cues:
                al = alpha_env(t, a, b, 0.08)
                if al > 0:
                    lines = wrap(txt, self.fb[56], 940, d)
                    yc = 1530
                    y0 = yc - (len(lines) - 1) * 33
                    for i, ln in enumerate(lines):
                        items.append((ln, (540, y0 + i * 66), self.fb[56], al, 'mm', (255, 255, 255)))
        # shadows first (soft), then text
        sh = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0)); ds = ImageDraw.Draw(sh)
        for txt, (x, y), f, al, anc, c in items:
            ds.text((x + 3, y + 4), txt, font=f, anchor=anc, fill=(0, 0, 0, int(200 * al)))
            if c == (255, 236, 200):  # science labels: extra soft halo for contrast on pale tissue
                for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
                    ds.text((x + dx, y + dy), txt, font=f, anchor=anc, fill=(30, 10, 0, int(170 * al)))
        sh = sh.filter(ImageFilter.GaussianBlur(3))
        for txt, (x, y), f, al, anc, c in items:
            d.text((x, y), txt, font=f, anchor=anc, fill=c + (int(255 * al),))
        return Image.alpha_composite(sh, lay)

    def apply(self, frame_small, t):
        big = frame_small.resize((1080, 1920), Image.NEAREST).convert('RGBA')
        return Image.alpha_composite(big, self.text_layer(t)).convert('RGB')


def compose(frame_dir, out, clean=False):
    import subprocess
    ov = Overlay(subtitles=not clean)
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920',
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '22', '-tune', 'animation',
                          '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    for i in range(NF):
        im = Image.open(os.path.join(frame_dir, f'f{i:05d}.png')).convert('RGB')
        p.stdin.write(ov.apply(im, i / FPS).tobytes())
    p.stdin.close(); p.wait()


def write_srt(path):
    def ts(x):
        h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
        return f'{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}'
    with open(path, 'w') as f:
        for i, (a, b, txt) in enumerate(cues(), 1):
            f.write(f'{i}\n{ts(a)} --> {ts(b)}\n{txt}\n\n')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'frames':
        a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        b = int(sys.argv[4]) if len(sys.argv) > 4 else NF
        render_frames(sys.argv[2], a, b)
    elif cmd == 'compose':
        compose(sys.argv[2], sys.argv[3], clean='--clean' in sys.argv)
    elif cmd == 'srt':
        write_srt(sys.argv[2])
