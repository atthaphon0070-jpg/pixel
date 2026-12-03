"""Composite + encode. Usage: python3 render.py [--preview t1,t2,...] [--start s --end e]"""
import argparse
import os
import subprocess
import sys
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import W, H, SCALE, FPS, PX, PY  # noqa: E402
import timeline as TL  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
FW, FH = W * SCALE, H * SCALE
FONT_DIR = '/usr/share/fonts/opentype/inter/'
F_SUB = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 52)
F_LAB = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 29)
F_LAB_BIG = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 36)
F_BR1 = ImageFont.truetype(FONT_DIR + 'InterDisplay-SemiBold.otf', 40)
F_BR2 = ImageFont.truetype(FONT_DIR + 'Inter-Medium.otf', 23)
F_CAP = ImageFont.truetype(FONT_DIR + 'Inter-SemiBold.otf', 32)
TXT = (247, 242, 236)
SUB_CENTER_Y = 1475

# low-res vignette & edge masks
_r = np.hypot((PX - W / 2) / (W / 2), (PY - H / 2) / (H / 2)) / np.sqrt(2)
VIG = (1 - 0.42 * _r ** 2.4).astype(np.float32)[..., None]
EDGE = np.clip((_r - 0.35) / 0.6, 0, 1).astype(np.float32)[..., None]


def tracked_text(text, font, tracking, fill, pad=24, glow=None, shadow=0.55):
    """Render letter-spaced text to an RGBA float array with soft shadow/glow."""
    widths = [font.getlength(c) for c in text]
    tw = int(sum(widths) + tracking * (len(text) - 1)) + 2
    asc, desc = font.getmetrics()
    th = asc + desc
    im = Image.new('L', (tw + 2 * pad, th + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    x = pad
    for c, w in zip(text, widths):
        d.text((x, pad), c, font=font, fill=255)
        x += w + tracking
    a = np.asarray(im, np.float32) / 255
    sh = np.asarray(im.filter(ImageFilter.GaussianBlur(7)), np.float32) / 255
    rgba = np.zeros(a.shape + (4,), np.float32)
    col = np.array(fill, np.float32) / 255
    gcol = np.array(glow if glow else (0, 0, 0), np.float32) / 255
    sa = np.clip(sh * (shadow * 1.6), 0, 1)
    out_a = a + sa * (1 - a)
    rgba[..., :3] = (col * a[..., None] + gcol * (sa * (1 - a))[..., None]) / np.maximum(out_a, 1e-4)[..., None]
    rgba[..., 3] = out_a
    return rgba


def comp(dst, rgba, x, y, alpha=1.0):
    h, w = rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = src[..., 3:4] * alpha
    dst[y0:y1, x0:x1] = dst[y0:y1, x0:x1] * (1 - a) + src[..., :3] * a


# ---------------------------------------------------------------- static overlays
def make_branding():
    l1 = tracked_text('Bio Pixel', F_BR1, 0.5, TXT, pad=20, glow=(20, 10, 8), shadow=0.55)
    l2 = tracked_text('By Boxer', F_BR2, 2.2, (238, 228, 216), pad=20, glow=(20, 10, 8), shadow=0.55)
    return [(l1, 56 - 20, 92 - 20, 0.95), (l2, 58 - 20, 142 - 20, 0.85)]


BRAND = make_branding()
CAPTION = tracked_text('DAYS LATER', F_CAP, 7, TXT, pad=24, glow=(255, 200, 150), shadow=0.35)


def build_cues(maxc=40):
    words = TL.load_words()
    # 1) phrases split at punctuation / pauses / file boundaries
    phrases, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or w[0].endswith(('.', ',', '?', '!')) or nxt[3] != w[3] or nxt[1] - w[2] > 0.45:
            phrases.append(cur)
            cur = []
    # 2) split long phrases into balanced pieces
    pieces = []
    for ph in phrases:
        txt = ' '.join(x[0] for x in ph)
        if len(txt) <= maxc:
            pieces.append(ph)
            continue
        n = int(np.ceil(len(txt) / maxc))
        target = len(txt) / n
        acc, part = 0, []
        for w in ph:
            if part and acc + len(w[0]) > target * (len(pieces) * 0 + 1) and len(' '.join(x[0] for x in part)) >= target * 0.8:
                pieces.append(part)
                part, acc = [], 0
            part.append(w)
            acc += len(w[0]) + 1
        if part:
            pieces.append(part)
    # 3) merge short neighbours within the same narration file
    merged = []
    for pc in pieces:
        if merged:
            prev = merged[-1]
            ptxt = ' '.join(x[0] for x in prev)
            ctxt = ' '.join(x[0] for x in pc)
            if prev[-1][3] == pc[0][3] and (len(ptxt) < 16 or len(ctxt) < 12) and len(ptxt) + len(ctxt) + 1 <= maxc + 6 \
                    and pc[0][1] - prev[-1][2] < 0.45 and not ptxt.endswith('.'):
                merged[-1] = prev + pc
                continue
        merged.append(pc)
    out = []
    for j, c in enumerate(merged):
        text = ' '.join(x[0] for x in c)
        start = c[0][1] - 0.05
        end = c[-1][2] + 0.35
        if j + 1 < len(merged):
            end = min(end, merged[j + 1][0][1] - 0.07)
        ws = text.split(' ')
        lines = [text]
        if len(text) > 26:
            best = None
            for k in range(1, len(ws)):
                a, b = ' '.join(ws[:k]), ' '.join(ws[k:])
                score = abs(len(a) - len(b))
                if best is None or score < best[0]:
                    best = (score, [a, b])
            lines = best[1]
        out.append(dict(start=start, end=end, lines=lines))
    return out


MERGE_WITH_NEXT = ("A hangnail isn't part", "So if you see a")


def _merge_cues(cues):
    out = []
    i = 0
    while i < len(cues):
        c = cues[i]
        txt = ' '.join(c['lines'])
        if txt.startswith(MERGE_WITH_NEXT) and i + 1 < len(cues):
            n = cues[i + 1]
            full = txt + ' ' + ' '.join(n['lines'])
            if full.startswith('So if'):
                lines = ['So if you see a hangnail,', "cut it, don't pull it."]
            else:
                lines = [txt, ' '.join(n['lines'])]
            out.append(dict(start=c['start'], end=n['end'], lines=lines))
            i += 2
            continue
        out.append(c)
        i += 1
    return out


CUES = _merge_cues(build_cues())


def render_cue(lines):
    imgs = [tracked_text(l, F_SUB, 0.3, TXT, pad=26, shadow=0.75) for l in lines]
    lh = 64
    wmax = max(i.shape[1] for i in imgs)
    hh = imgs[0].shape[0] + lh * (len(imgs) - 1)
    canvas = np.zeros((hh, wmax, 4), np.float32)
    for k, im in enumerate(imgs):
        x = (wmax - im.shape[1]) // 2
        y = k * lh
        reg = canvas[y:y + im.shape[0], x:x + im.shape[1]]
        a = im[..., 3:4]
        reg[..., :3] = reg[..., :3] * (1 - a) + im[..., :3] * a
        reg[..., 3:4] = reg[..., 3:4] + a * (1 - reg[..., 3:4])
    return canvas


_cue_cache = {}


def cue_img(i):
    if i not in _cue_cache:
        _cue_cache[i] = render_cue(CUES[i]['lines'])
    return _cue_cache[i]


_lab_cache = {}


def lab_img(text, big):
    key = (text, big)
    if key not in _lab_cache:
        _lab_cache[key] = tracked_text(text, F_LAB_BIG if big else F_LAB, 4.5 if big else 3.5, TXT, pad=20,
                                       glow=(30, 10, 10), shadow=0.6)
    return _lab_cache[key]


# ---------------------------------------------------------------- labels (pixel leader + text)
def draw_label_lowres(low, lab):
    ax, ay = lab['anchor']
    a = lab['a']
    side = lab.get('side', 'auto')
    if side == 'auto':
        side = 'left' if ax > W * 0.55 else 'right'
    sgn = -1 if side == 'left' else 1
    big = lab.get('big', False)
    timg = lab_img(lab['text'], big)
    tw_low = (timg.shape[1] - 40) / SCALE
    diag = 18
    horiz = 16
    ex, ey = ax + sgn * diag, ay - diag
    hx = ex + sgn * horiz
    # keep text on-screen: shift elbow if needed
    margin = 14
    if sgn < 0 and hx - tw_low - 3 < margin:
        sgn = 1
        ex, hx = ax + diag, ax + diag + horiz
    if sgn > 0 and hx + tw_low + 3 > W - margin:
        sgn = -1
        ex, hx = ax - diag, ax - diag - horiz
    if ey < 70:
        ey = ay + diag
    col = np.array([0.97, 0.94, 0.89], np.float32)
    grow = min(1.0, a * 1.4)
    pts = []
    n1 = int(diag * 1.5)
    for k in range(n1):
        f = k / n1
        pts.append((ax + (ex - ax) * f, ay + (ey - ay) * f))
    for k in range(int(horiz)):
        pts.append((ex + sgn * k, ey))
    npts = int(len(pts) * grow)
    for (x, y) in pts[:npts]:
        ix, iy = int(x), int(y)
        if 0 <= ix < W and 0 <= iy < H:
            low[iy, ix] = low[iy, ix] * (1 - a) + col * a
    # anchor marker: small pixel ring
    for (dx, dy) in ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)):
        ix, iy = int(ax + dx), int(ay + dy)
        if 0 <= ix < W and 0 <= iy < H:
            low[iy, ix] = low[iy, ix] * (1 - a) + col * a
    tx_end = ex + sgn * horiz
    th_full = timg.shape[0]
    fy = int(ey * SCALE - th_full / 2)
    if sgn > 0:
        fx = int(tx_end * SCALE + 6 - 20)
    else:
        fx = int(tx_end * SCALE - 6 - (timg.shape[1] - 20))
    ta = float(np.clip((a - 0.35) / 0.65, 0, 1)) if grow < 1 else a
    return (timg, fx, fy, ta)


# ---------------------------------------------------------------- frame
def frame(i, with_subs=True):
    t = i / FPS
    img, emis, labels, fx = TL.scene(t)
    low = img * fx['exposure'] + emis
    src = emis + np.clip(img - 0.84, 0, None) * 0.5
    bloom = gaussian_filter(src, (3, 3, 0)) * 0.8 + gaussian_filter(src, (11, 11, 0)) * 0.7
    low = (low + bloom) * VIG
    rf = fx['redflash']
    if rf > 0:
        low = low + EDGE * rf * np.array([0.55, 0.04, 0.06], np.float32)
    texts = []
    for lab in labels:
        if lab['a'] > 0.01:
            texts.append(draw_label_lowres(low, lab))
    low = np.clip(low, 0, 1)
    full = np.repeat(np.repeat(low, SCALE, 0), SCALE, 1)
    for (rgba, x, y, a) in BRAND:
        comp(full, rgba, x, y, a)
    for (rgba, x, y, a) in texts:
        comp(full, rgba, x, y, a)
    if fx['caption'] > 0:
        a = fx['caption']
        cx = (FW - CAPTION.shape[1]) // 2
        comp(full, CAPTION, cx, 330, a)
        # pixel rules either side
        y = 330 + CAPTION.shape[0] // 2 - 2
        for x0 in (cx - 70, cx + CAPTION.shape[1] + 10):
            full[y:y + 3, x0:x0 + 60] = full[y:y + 3, x0:x0 + 60] * (1 - a) + np.array([0.97, 0.9, 0.8]) * a
    clean = (full * 255).astype(np.uint8)
    if not with_subs:
        return clean, None
    for k, c in enumerate(CUES):
        if c['start'] - 0.1 <= t <= c['end'] + 0.1:
            a = float(np.clip(min((t - c['start']) / 0.12, (c['end'] - t) / 0.12), 0, 1))
            if a > 0:
                ci = cue_img(k)
                comp(full, ci, (FW - ci.shape[1]) // 2, SUB_CENTER_Y - ci.shape[0] // 2, a)
    return clean, (full * 255).astype(np.uint8)


def _work(i):
    c, s = frame(i)
    return i, c.tobytes(), s.tobytes()


def ffmpeg_pipe(path):
    return subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{FW}x{FH}',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17',
                             '-tune', 'animation', '-pix_fmt', 'yuv420p', '-threads', '2', path], stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', default=None)
    ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--end', type=float, default=TL.DURATION)
    ap.add_argument('--out', default=os.path.join(ROOT, 'Render'))
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if args.preview:
        for ts in args.preview.split(','):
            i = int(round(float(ts) * FPS))
            c, s = frame(i)
            Image.fromarray(s).save(os.path.join(args.out, f'preview_{float(ts):06.2f}.png'))
        return
    f0, f1 = int(round(args.start * FPS)), int(round(args.end * FPS))
    p_clean = ffmpeg_pipe(os.path.join(args.out, 'video_clean.mp4'))
    p_subs = ffmpeg_pipe(os.path.join(args.out, 'video_subs.mp4'))
    with Pool(args.workers) as pool:
        for n, (i, c, s) in enumerate(pool.imap(_work, range(f0, f1), chunksize=2)):
            p_clean.stdin.write(c)
            p_subs.stdin.write(s)
            if n % 150 == 0:
                print(f'frame {i}/{f1}', flush=True)
    for p in (p_clean, p_subs):
        p.stdin.close()
        p.wait()


if __name__ == '__main__':
    main()
