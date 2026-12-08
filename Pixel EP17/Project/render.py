"""Render BioPixel EP17 picture: 360x640 pixel canvas -> crisp 3x integer
upscale -> 1080x1920 @30fps, with branding and (optionally) English subtitles.

Writes two silent H.264 masters:
  Render/video_subs.mp4   (branding + burned-in subtitles)
  Render/video_clean.mp4  (branding only, no subtitles)
Usage: python3 render.py [--preview T1,T2,...]
"""
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import timeline as TL  # noqa: E402

FW, FH = 1080, 1920
INTER_B = "/usr/share/fonts/opentype/inter/Inter-Bold.otf"
INTER_SB = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
NFRAMES = int(round(TL.DURATION * TL.FPS))


def narration_env():
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", os.path.join(ROOT, TL.NARRATION),
                          "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    hop = 48000 // TL.FPS
    n = NFRAMES
    env = np.zeros(n, np.float32)
    for i in range(n):
        seg = a[i * hop:(i + 1) * hop]
        env[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    ref = np.percentile(env[env > 1e-4], 95)
    return np.clip(env / ref, 0, 1) ** 0.7


# ------------------------------------------------------------------ overlays
def rgba_layer():
    return Image.new("RGBA", (FW, FH), (0, 0, 0, 0))


def branding_layer():
    L = rgba_layer()
    f1 = ImageFont.truetype(INTER_B, 70)
    f2 = ImageFont.truetype(INTER_SB, 40)
    sh = rgba_layer()
    ds = ImageDraw.Draw(sh)
    ds.text((58, 70), "Bio Pixel", font=f1, fill=(0, 0, 0, 170))
    ds.text((61, 152), "By Boxer", font=f2, fill=(0, 0, 0, 170))
    sh = sh.filter(ImageFilter.GaussianBlur(4))
    sh = Image.fromarray(np.roll(np.asarray(sh), (4, 4), (0, 1)))
    L.alpha_composite(sh)
    d = ImageDraw.Draw(L)
    d.text((54, 66), "Bio Pixel", font=f1, fill=(255, 255, 255, 255))
    d.text((57, 148), "By Boxer", font=f2, fill=(255, 255, 255, 240))
    return L


def wrap(text, font, maxw, d):
    out = []
    for para in text.split("\n"):
        words, line = para.split(), ""
        for w in words:
            cand = (line + " " + w).strip()
            if d.textlength(cand, font=font) <= maxw or not line:
                line = cand
            else:
                out.append(line)
                line = w
        out.append(line)
    return out[:2]


def sub_layer(text):
    L = rgba_layer()
    d = ImageDraw.Draw(L)
    f = ImageFont.truetype(INTER_SB, 54)
    lines = wrap(text, f, 960, d)
    lh = 70
    cy = int(FH * 0.79)
    y0 = cy - lh * len(lines) / 2
    for i, ln in enumerate(lines):
        d.text((FW / 2, y0 + i * lh + lh / 2), ln, font=f, anchor="mm", fill=(255, 255, 255, 255),
               stroke_width=5, stroke_fill=(14, 16, 30, 235))
    return L


def premult(layer):
    a = np.asarray(layer, np.float32)
    alpha = a[..., 3:4] / 255.0
    ys, xs = np.nonzero(a[..., 3] > 0)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return (y0, y1, x0, x1, (a[y0:y1, x0:x1, :3] * alpha[y0:y1, x0:x1]), 1 - alpha[y0:y1, x0:x1])


def comp(frame, ov):
    if ov is None:
        return
    y0, y1, x0, x1, rgb, inv = ov
    reg = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (reg * inv + rgb).astype(np.uint8)


# ------------------------------------------------------------------ frames
_ENV = None


def _init(env):
    import scenes
    scenes.ENV = env


def canvas_frame(i):
    import scenes
    t = i / TL.FPS
    img, (ox, oy) = scenes.render_canvas(t)
    a = np.asarray(img)
    if ox or oy:
        p = 8
        a = np.pad(a, ((p, p), (p, p), (0, 0)), mode="edge")
        a = a[p - oy:p - oy + 640, p - ox:p - ox + 360]
    return a.tobytes()


def ff(path):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{FW}x{FH}", "-r", str(TL.FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "medium", "-crf", "16", "-tune", "animation", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def main():
    env = narration_env()
    np.save(os.path.join(HERE, "narration_env.npy"), env)
    brand = premult(branding_layer())
    subs = [(a, b, premult(sub_layer(txt))) for a, b, txt in TL.SUBS]
    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        _init(env)
        os.makedirs(os.path.join(ROOT, "Render", "preview"), exist_ok=True)
        for ts in sys.argv[2].split(","):
            t = float(ts)
            a = np.frombuffer(canvas_frame(int(t * TL.FPS)), np.uint8).reshape(640, 360, 3)
            fr = np.repeat(np.repeat(a, 3, 0), 3, 1).copy()
            comp(fr, brand)
            for s0, s1, ov in subs:
                if s0 <= t < s1:
                    comp(fr, ov)
            Image.fromarray(fr).save(os.path.join(ROOT, "Render", "preview", f"f_{t:05.2f}.png"))
        return
    os.makedirs(os.path.join(ROOT, "Render"), exist_ok=True)
    p_sub = ff(os.path.join(ROOT, "Render", "video_subs.mp4"))
    p_cln = ff(os.path.join(ROOT, "Render", "video_clean.mp4"))
    with Pool(3, initializer=_init, initargs=(env,)) as pool:
        for i, buf in enumerate(pool.imap(canvas_frame, range(NFRAMES), chunksize=4)):
            t = i / TL.FPS
            a = np.frombuffer(buf, np.uint8).reshape(640, 360, 3)
            fr = np.repeat(np.repeat(a, 3, 0), 3, 1)
            comp(fr, brand)
            p_cln.stdin.write(fr.tobytes())
            for s0, s1, ov in subs:
                if s0 <= t < s1:
                    comp(fr, ov)
            p_sub.stdin.write(fr.tobytes())
            if i % 150 == 0:
                print(f"frame {i}/{NFRAMES}", flush=True)
    for p in (p_sub, p_cln):
        p.stdin.close()
        p.wait()
    print("done")


if __name__ == "__main__":
    main()
