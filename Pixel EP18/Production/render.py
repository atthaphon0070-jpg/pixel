"""Render EP.18: native 360x640 pixel frames -> crisp 3x upscale -> branding/subtitles -> H.264/AAC MP4."""
import os, sys, json, subprocess, multiprocessing as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from timeline import VIDEO_DURATION, FPS, SUBS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW, FH = 1080, 1920
NFR = int(round(VIDEO_DURATION * FPS))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _init():
    global scenes
    import scenes as sc
    sc.MOUTH_ENV = np.load(os.path.join(ROOT, "Audio_Mix", "mouth_env.npy"))
    scenes = sc


def _render(i):
    img = scenes.frame_at(i / FPS)
    a = np.asarray(img.convert("RGB"), np.uint8)
    return i, a


def text_layer(lines, size, stroke, col=(255, 255, 255), spacing=10):
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    while True:
        f = ImageFont.truetype(FONT, size)
        w = max(tmp.textbbox((0, 0), l, font=f, stroke_width=stroke)[2] for l in lines) + 2 * stroke + 8
        if w <= 1000:
            break
        size -= 2
    lh = size + spacing
    img = Image.new("RGBA", (w, lh * len(lines) + 2 * stroke + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for k, l in enumerate(lines):
        lw = d.textbbox((0, 0), l, font=f, stroke_width=stroke)[2]
        d.text(((w - lw) / 2, stroke + 2 + k * lh), l, font=f, fill=col + (255,), stroke_width=stroke,
               stroke_fill=(10, 12, 24, 235))
    return np.asarray(img, np.float32)


def branding():
    img = Image.new("RGBA", (420, 190), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f1, f2 = ImageFont.truetype(FONT, 62), ImageFont.truetype(FONT, 38)
    for (x, y, txt, f) in ((0, 0, "Bio Pixel", f1), (3, 76, "By Boxer", f2)):
        d.text((x + 4, y + 5), txt, font=f, fill=(8, 10, 22, 170), stroke_width=2, stroke_fill=(8, 10, 22, 170))  # soft shadow
        d.text((x, y), txt, font=f, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(16, 20, 40, 190))
    return np.asarray(img, np.float32)


def comp(frame, layer, x, y):
    h, w = layer.shape[:2]
    a = layer[:, :, 3:4] / 255.0
    region = frame[y:y + h, x:x + w].astype(np.float32)
    frame[y:y + h, x:x + w] = (region * (1 - a) + layer[:, :, :3] * a).astype(np.uint8)


def measure(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    js = json.loads(r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1])
    return float(js["input_i"]), float(js["input_tp"])


def master(src, dst):
    gain = -14.0 - measure(src)[0]
    for _ in range(4):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af",
                        f"volume={gain:.2f}dB,aresample=192000,alimiter=limit=0.80:attack=2:release=60:level=false,aresample=48000",
                        "-c:a", "pcm_s24le", dst], check=True)
        i, tp = measure(dst)
        print(f"master: gain {gain:.2f} dB -> {i:.2f} LUFS, {tp:.2f} dBTP")
        if abs(i + 14) < 0.3 and tp <= -1.0:
            break
        gain += -14.0 - i


def main():
    sub_layers = [(a, b, text_layer(t.split("\n"), 58, 5)) for a, b, t in SUBS]
    brand = branding()
    final_dir = os.path.join(ROOT, "Final"); rend = os.path.join(ROOT, "Render")
    os.makedirs(final_dir, exist_ok=True); os.makedirs(rend, exist_ok=True)
    out_sub = os.path.join(rend, "EP18_video_subtitled.mp4")
    out_clean = os.path.join(rend, "EP18_video_clean.mp4")
    enc = lambda out: subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                        "-s", f"{FW}x{FH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                        "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                                        "-tune", "animation", out], stdin=subprocess.PIPE)
    p_sub, p_clean = enc(out_sub), enc(out_clean)
    only = None
    with mp.Pool(4, initializer=_init) as pool:
        for i, a in pool.imap(_render, range(NFR), chunksize=4):
            big = np.repeat(np.repeat(a, 3, axis=0), 3, axis=1)   # crisp integer scaling
            comp(big, brand, 50, 56)
            p_clean.stdin.write(big.tobytes())
            t = i / FPS
            for (s, e, lay) in sub_layers:
                if s <= t < e:
                    h, w = lay.shape[:2]
                    comp(big, lay, (FW - w) // 2, int(FH * 0.79) - h // 2)
            p_sub.stdin.write(big.tobytes())
            if i % 150 == 0:
                print(f"frame {i}/{NFR}", flush=True)
                Image.fromarray(big).resize((540, 960), Image.NEAREST).save(os.path.join(rend, f"preview_{i:04d}.png"))
    for p in (p_sub, p_clean):
        p.stdin.close(); p.wait()

    # ---- loudness: gain to -14 LUFS, gentle oversampled peak limiting to keep <= -1 dBTP
    premix = os.path.join(ROOT, "Audio_Mix", "EP18_premix.wav")
    final_mix = os.path.join(ROOT, "Audio_Mix", "EP18_final_mix.wav")
    master(premix, final_mix)
    finals = {"Pixel_EP18_The_Alien_Abduction.mp4": out_sub, "Pixel_EP18_The_Alien_Abduction_CLEAN_no_subtitles.mp4": out_clean}
    for name, v in finals.items():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", v, "-i", final_mix, "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest",
                        os.path.join(final_dir, name)], check=True)
    print("done")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--audio-only":
        ROOTF = os.path.join(ROOT, "Audio_Mix")
        master(os.path.join(ROOTF, "EP18_premix.wav"), os.path.join(ROOTF, "EP18_final_mix.wav"))
    else:
        main()
