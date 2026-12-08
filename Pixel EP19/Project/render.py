"""Render BioPixel EP19 frames -> two H.264 video-only masters (with and without subtitles)."""
import sys, subprocess, math, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from bp import W, H, FPS
import scenes

ROOT = '/home/user/pixel/Pixel EP19'
NARR = ROOT + '/Audio_Original/EP19_Narration.mp3'
FW, FH = 1080, 1920
FONT_DIR = '/usr/share/fonts/opentype/inter/'

CUES = [
    (0.00, 3.05, "The little swimmer blasts out|and lands on a dining table."),
    (3.40, 5.75, "Boxes, food, crumbs..."),
    (6.00, 7.75, "...and a condom box nearby."),
    (8.05, 10.85, "Okay... this place|keeps getting weirder."),
    (11.22, 14.25, "Suddenly, a line of ants|stops and stares at him."),
    (14.65, 17.10, "Uh... why are they looking|at me like that?"),
    (17.45, 20.45, "In seconds, the ants grab him|and drag him away."),
    (20.72, 22.35, "HEY! THIS IS KIDNAPPING!"),
    (22.65, 24.15, "They pull him across the table,"),
    (24.15, 25.00, "over the edge,"),
    (25.00, 27.40, "and down into a dark|underground nest."),
    (27.72, 29.05, "Inside, he sees tunnels,"),
    (29.05, 31.15, "food chambers, eggs,"),
    (31.15, 32.95, "and endless marching ants."),
    (33.24, 35.80, "This is definitely|not a rescue mission."),
    (36.14, 38.85, "Then the ants carry him|into a giant chamber."),
    (39.13, 40.85, "At the center sits the queen."),
    (41.14, 42.02, "Huge."),
    (42.10, 42.98, "Hungry."),
    (43.03, 43.98, "Watching him."),
    (44.26, 45.70, "The little swimmer gulps."),
    (46.00, 48.15, "Oh no... I'm the dinner."),
    (48.44, 51.10, "The queen leans down|and swallows him whole."),
    (51.43, 53.30, "Worst abduction ever."),
]


def envelope():
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', NARR, '-ac', '1', '-ar', '44100', '-f', 'f32le', '-'],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    n = int(math.ceil(scenes.END * FPS)) + 2
    hop = 44100 // FPS
    env = np.zeros(n)
    for i in range(n):
        seg = x[i * hop:(i + 1) * hop + hop // 2]
        env[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    env = np.convolve(env, [0.25, 0.5, 0.25], 'same')
    out = np.zeros(n)
    for a, b in scenes.HERO_LINES:
        i0, i1 = int(a * FPS), int(b * FPS) + 1
        pk = np.percentile(env[i0:i1], 92) + 1e-6
        out[i0:i1] = np.clip(env[i0:i1] / pk, 0, 1)
    return out


def text_layer(lines, font, stroke, fill=(255, 255, 255, 255), sfill=(24, 14, 20, 235)):
    pass


def make_sub(txt):
    font = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 60)
    lines = txt.split('|')
    img = Image.new('RGBA', (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lh = 76
    cy = int(FH * 0.79)
    y = cy - lh * len(lines) // 2
    for ln in lines:
        w = d.textlength(ln, font=font)
        assert w < FW - 100, ln
        x = (FW - w) / 2
        d.text((x + 3, y + 5), ln, font=font, fill=(10, 6, 10, 140), stroke_width=5, stroke_fill=(10, 6, 10, 140))
        d.text((x, y), ln, font=font, fill=(255, 255, 255, 255), stroke_width=5, stroke_fill=(28, 16, 22, 255))
        y += lh
    return np.array(img)


def make_brand():
    img = Image.new('RGBA', (FW, FH), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f1 = ImageFont.truetype(FONT_DIR + 'Inter-ExtraBold.otf', 66)
    f2 = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 38)
    for (x, y, s, f) in ((60, 64, 'Bio Pixel', f1), (64, 142, 'By Boxer', f2)):
        d.text((x + 3, y + 4), s, font=f, fill=(12, 6, 12, 150))
        d.text((x, y), s, font=f, fill=(255, 255, 255, 255))
    return np.array(img)


def over(base, layer):
    a = layer[..., 3:4].astype(np.float32) / 255.0
    nz = layer[..., 3] > 0
    ys, xs = np.where(nz.any(1))[0], np.where(nz.any(0))[0]
    if len(ys) == 0:
        return base
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    b = base[y0:y1, x0:x1].astype(np.float32)
    base[y0:y1, x0:x1] = (b * (1 - a[y0:y1, x0:x1]) + layer[y0:y1, x0:x1, :3] * a[y0:y1, x0:x1]).astype(np.uint8)
    return base


def up(img):
    a = np.asarray(img)
    return np.repeat(np.repeat(a, 3, 0), 3, 1)


def enc(path):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{FW}x{FH}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE)


def main():
    scenes.init()
    scenes.ENVL = envelope()
    brand = make_brand()
    subs = [(a, b, make_sub(t)) for a, b, t in CUES]
    if len(sys.argv) > 1 and sys.argv[1] == 'sheet':
        times = [float(x) for x in sys.argv[2].split(',')]
        tiles = [np.asarray(scenes.frame(t)) for t in times]
        rows = [np.concatenate(tiles[i:i + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[i:i + 6])), 1) for i in range(0, len(tiles), 6)]
        Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[3])
        if len(sys.argv) > 4:
            t = float(sys.argv[4])
            f = over(up(scenes.frame(t)).copy(), brand)
            for a, b, s in subs:
                if a <= t < b:
                    f = over(f, s)
            Image.fromarray(f).save(sys.argv[5])
        return
    n = int(round(scenes.END * FPS))
    p1 = enc(ROOT + '/Render/video_subtitled.mp4')
    p2 = enc(ROOT + '/Render/video_clean.mp4')
    t0 = time.time()
    for i in range(n):
        t = i / FPS
        f = over(up(scenes.frame(t)).copy(), brand)
        p2.stdin.write(f.tobytes())
        for a, b, s in subs:
            if a <= t < b:
                f = over(f, s)
        p1.stdin.write(f.tobytes())
        if i % 150 == 0:
            print(f'frame {i}/{n}  {time.time() - t0:.0f}s', flush=True)
    for p in (p1, p2):
        p.stdin.close()
        p.wait()
    # SRT
    def ts(x):
        ms = int(round(x * 1000))
        return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}'
    with open(ROOT + '/Subtitles/Pixel_EP19_The_Ant_Abduction_EN.srt', 'w') as f:
        for i, (a, b, t) in enumerate(CUES, 1):
            f.write(f'{i}\n{ts(a)} --> {ts(b)}\n{t.replace("|", chr(10))}\n\n')
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
