"""Composite final 1080x1920 video: upscale pixel frames, branding, labels, subtitles; encode."""
import os, sys, json, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
FR = os.path.join(ROOT, 'Render', 'frames')
FPS, NF, SC = 30, 2280, 3
OW, OH = 1080, 1920
FONT = '/usr/share/fonts/opentype/inter/'

CUES = [
    (0.00, 1.95, "Today is the big day!"),
    (2.55, 5.32, "Robito, David, and Lisa are finally ready"),
    (5.32, 7.45, "for their extraordinary journey."),
    (8.00, 10.78, "Muscle contractions carry millions of tiny swimmers"),
    (10.78, 14.60, "through a long, winding passage called the vas deferens."),
    (15.04, 16.70, "The current grows stronger."),
    (17.06, 18.85, "David spins out of control."),
    (19.12, 20.90, "Robito tries to stay on course,"),
    (21.02, 23.90, "and Lisa struggles to stay close to her friends."),
    (24.40, 26.78, "Along the way, fluids from different glands"),
    (26.78, 30.30, "mix with the swimmers, creating what we call semen."),
    (30.82, 33.10, "After a wild journey through the final passage,"),
    (33.32, 35.20, "a bright light appears ahead."),
    (35.52, 36.45, "They made it!"),
    (36.58, 39.40, "Their greatest adventure is finally complete!"),
    (40.08, 42.70, "Wait, something doesn't look right."),
    (43.02, 44.10, "Where's the egg?"),
    (44.40, 46.40, "Where are all the other swimmers going?"),
    (46.78, 49.90, "Oh no, they're on a bathroom floor!"),
    (50.36, 51.75, "After all that effort,"),
    (51.90, 55.10, "their journey has ended somewhere they never expected."),
    (55.56, 58.18, "Outside the body, sperm survival depends"),
    (58.18, 59.90, "on the surrounding conditions."),
    (60.28, 63.70, "As the fluid dries, they lose their ability to survive."),
    (64.30, 66.60, "Not every journey ends in success."),
    (67.00, 69.30, "But at least Robito, David, and Lisa"),
    (69.30, 71.90, "stayed together until the very end."),
]


def shadowed(size, draw_fn, blur=6, off=(0, 3), shadow_a=180):
    """Build RGBA overlay: draw_fn(draw, fill) draws content; returns cropped RGBA + offset."""
    w, h = size
    mask = Image.new('L', size, 0)
    draw_fn(ImageDraw.Draw(mask), 255)
    sh = Image.new('L', size, 0)
    sh.paste(mask, off)
    sh = sh.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: min(255, int(v * shadow_a / 255 * 1.6)))
    return mask, sh


def make_text_block(lines, font, color, line_h, max_w=OW, blur=6, off=(0, 3), shadow_a=190, align='center'):
    pad = 24
    widths = [font.getbbox(l)[2] - font.getbbox(l)[0] for l in lines]
    bw = max(widths) + pad * 2
    bh = line_h * len(lines) + pad * 2
    def fn(d, fill):
        for i, l in enumerate(lines):
            x = pad + ((bw - 2 * pad - widths[i]) / 2 if align == 'center' else 0)
            d.text((x - font.getbbox(l)[0], pad + i * line_h), l, font=font, fill=fill)
    mask, sh = shadowed((bw, bh), fn, blur, off, shadow_a)
    rgba = np.zeros((bh, bw, 4), np.float32)
    m = np.asarray(mask, np.float32) / 255
    s = np.asarray(sh, np.float32) / 255
    a = m + s * (1 - m)
    col = np.asarray(color, np.float32)
    rgba[..., :3] = (col * m[..., None]) / np.maximum(a, 1e-6)[..., None]
    rgba[..., 3] = a
    return rgba


def wrap(text, font, maxw):
    words = text.split()
    lines, cur = [], ''
    for w in words:
        test = (cur + ' ' + w).strip()
        if font.getlength(test) <= maxw:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) == 2:
        # balance the two lines
        best = None
        ws = words
        for k in range(1, len(ws)):
            a, b = ' '.join(ws[:k]), ' '.join(ws[k:])
            m = max(font.getlength(a), font.getlength(b))
            if m <= maxw and (best is None or m < best[0]):
                best = (m, [a, b])
        if best:
            lines = best[1]
    return lines


def blend(frame, ov, x, y, alpha=1.0):
    h, w = ov.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(OW, x0 + w), min(OH, y0 + h)
    if xb <= xa or yb <= ya:
        return
    o = ov[ya - y0:yb - y0, xa - x0:xb - x0]
    a = o[..., 3:4] * alpha
    region = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = (region * (1 - a) + o[..., :3] * 255 * a).astype(np.uint8)


def main(only=None):
    labels = json.load(open(os.path.join(ROOT, 'Render', 'labels.json')))
    f_sub = ImageFont.truetype(FONT + 'Inter-SemiBold.otf', 54)
    f_bp = ImageFont.truetype(FONT + 'InterDisplay-Bold.otf', 62)
    f_bb = ImageFont.truetype(FONT + 'InterDisplay-Medium.otf', 34)
    f_lab = ImageFont.truetype(FONT + 'Inter-SemiBold.otf', 30)
    off_white = (0.965, 0.95, 0.92)
    brand1 = make_text_block(['Bio Pixel'], f_bp, off_white, 70, blur=5, off=(0, 3), shadow_a=150, align='left')
    brand2 = make_text_block(['By Boxer'], f_bb, off_white, 40, blur=4, off=(0, 2), shadow_a=150, align='left')
    cues = []
    for (a, b, txt) in CUES:
        lines = wrap(txt, f_sub, 900)
        assert len(lines) <= 2, txt
        cues.append((a, b, make_text_block(lines, f_sub, (1, 1, 1), 68, blur=6, off=(0, 3), shadow_a=200)))
    lab_cache = {}
    sub_center_y = int(OH * 0.79)
    outs = {}
    audio = os.path.join(ROOT, 'Audio_Mix', 'EP11_Mix_master.m4a')
    for key, path in (('subs', os.path.join(ROOT, 'Final', 'Pixel_EP11_The_Wrong_Destination.mp4')),
                      ('clean', os.path.join(ROOT, 'Final', 'Pixel_EP11_The_Wrong_Destination_CLEAN_no_subtitles.mp4'))):
        if only and key != only:
            continue
        cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{OW}x{OH}', '-r', str(FPS),
               '-i', '-', '-i', audio, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow',
               '-crf', '18', '-tune', 'animation', '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-level', '4.2',
               '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-shortest', '-movflags', '+faststart', path]
        outs[key] = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    stills = {int(36.7 * FPS): 'cover_raw', int(65.6 * FPS): 'emotional_raw'}
    for i in range(NF):
        t = i / FPS
        lo = np.asarray(Image.open(os.path.join(FR, 'f_%05d.png' % i)).convert('RGB'))
        fr = np.repeat(np.repeat(lo, SC, 0), SC, 1).copy()
        # science labels (part of the picture, both versions)
        for (txt, lx, ly, tx, ty, a) in labels.get(str(i), []):
            if txt not in lab_cache:
                lab_cache[txt] = make_text_block([' '.join(txt)], f_lab, (0.93, 0.99, 1.0), 36, blur=4,
                                                 off=(0, 2), shadow_a=170)
            ov = lab_cache[txt]
            im = Image.fromarray(fr)
            d = ImageDraw.Draw(im)
            X, Y, TX, TY = lx * SC, ly * SC, tx * SC, ty * SC
            c = tuple(int(v) for v in (np.array([235, 250, 255]) * a + fr[int(min(TY, OH - 1)), int(min(TX, OW - 1))] * (1 - a)))
            ov0 = lab_cache[txt]
            X = min(max(X, 20 + ov0.shape[1] / 2), OW - 20 - ov0.shape[1] / 2)
            ly2 = Y + (20 if TY > Y else -20)
            d.line((X, ly2, TX, TY), fill=c, width=3)
            d.ellipse((TX - 6, TY - 6, TX + 6, TY + 6), fill=c)
            fr = np.asarray(im).copy()
            bx = min(max(X - ov.shape[1] / 2, 20), OW - 20 - ov.shape[1])
            blend(fr, ov, bx, Y - ov.shape[0] / 2, a * 0.95)
        # branding (fixed top-left)
        blend(fr, brand1, 40, 52)
        blend(fr, brand2, 42, 52 + 66)
        if i in stills:
            Image.fromarray(fr).save(os.path.join(ROOT, 'Final', stills[i] + '.png'))
        if 'clean' in outs:
            outs['clean'].stdin.write(fr.tobytes())
        if 'subs' in outs:
            for (a, b, ov) in cues:
                if a <= t < b:
                    al = min(1.0, (t - a) / 0.1, (b - t) / 0.1)
                    blend(fr, ov, (OW - ov.shape[1]) / 2, sub_center_y - ov.shape[0] / 2, al)
            outs['subs'].stdin.write(fr.tobytes())
        if i % 300 == 0:
            print('frame', i, flush=True)
    for p in outs.values():
        p.stdin.close()
        p.wait()


def write_srt():
    def ts(x):
        ms = int(round(x * 1000))
        return '%02d:%02d:%02d,%03d' % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)
    f_sub = ImageFont.truetype(FONT + 'Inter-SemiBold.otf', 54)
    with open(os.path.join(ROOT, 'Subtitles', 'Pixel_EP11_The_Wrong_Destination.en.srt'), 'w') as f:
        for k, (a, b, txt) in enumerate(CUES, 1):
            f.write(f"{k}\n{ts(a)} --> {ts(b)}\n" + '\n'.join(wrap(txt, f_sub, 900)) + "\n\n")
    import shutil
    shutil.copy(os.path.join(ROOT, 'Subtitles', 'Pixel_EP11_The_Wrong_Destination.en.srt'),
                os.path.join(ROOT, 'Final', 'Pixel_EP11_The_Wrong_Destination.en.srt'))


if __name__ == '__main__':
    write_srt()
    main(sys.argv[1] if len(sys.argv) > 1 else None)
