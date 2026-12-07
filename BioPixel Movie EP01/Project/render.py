"""Render BioPixel Movie EP01 picture.

  python3 render.py --stills 12.5 47.0 ...      # PNG previews (1920x1080) into Render/stills
  python3 render.py --chapters 1 2 -j 4         # render chapters to Render/chapter_XX.mkv (640x360 lossless)
  python3 render.py --all -j 4                  # every chapter
"""
import argparse, importlib, os, subprocess, sys, time
from multiprocessing import Pool
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp.core import Canvas, W, H, PW, PH, FPS, smooth, clamp
from bp.film import Timeline, Shot, brand, chapter_card, caption_lower, ROOT

CHAPTER_MODULES = ['ch01', 'ch02', 'ch03', 'ch04', 'ch05', 'ch06', 'ch07', 'ch08', 'ch09', 'ch10']
_TL = None
_SHOTS = None
_CH = None


def load():
    global _TL, _SHOTS, _CH
    if _SHOTS is not None:
        return _TL, _SHOTS, _CH
    _TL = Timeline()
    shots = []; chapters = []
    for i, m in enumerate(CHAPTER_MODULES):
        mod = importlib.import_module('chapters.' + m)
        ss = mod.shots(_TL)
        for s in ss:
            s.chapter = i + 1
        chapters.append((i + 1, mod.TITLE, ss[0].start))
        shots += ss
    shots.sort(key=lambda s: s.start)
    for a, b in zip(shots[:-1], shots[1:]):
        a.end = b.start
    shots[-1].end = _TL.duration
    _SHOTS = shots; _CH = chapters
    return _TL, _SHOTS, _CH


def find(shots, T):
    lo, hi = 0, len(shots) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if shots[mid].start <= T:
            lo = mid
        else:
            hi = mid - 1
    return lo


def draw_shot(sh, T):
    cv = Canvas()
    sh.fn(cv, T - sh.start, sh.end - sh.start, T)
    return cv


def frame(n):
    TL, shots, chs = load()
    T = n / FPS
    i = find(shots, T)
    sh = shots[i]
    cv = draw_shot(sh, T)
    if sh.xfade and i > 0 and T - sh.start < sh.xfade:
        prev = draw_shot(shots[i - 1], T)
        k = smooth((T - sh.start) / sh.xfade)
        prev.dissolve(cv, k)
        cv = prev
    # overlays
    for num, title, st in chs:
        chapter_card(cv, T - st - (0.9 if num == 1 else 0.5), num, title)
    if T < 5.2:
        caption_lower(cv, 'A FICTIONAL ADVENTURE INSPIRED BY HUMAN BIOLOGY', show=clamp((T - 0.6) / 0.8) * clamp((5.2 - T) / 0.6), y=H - 74)
    end_title = TL.duration - 6.2
    if T < end_title:
        brand(cv)
    if T < 0.5:
        cv.fade((0, 0, 0), 1 - T / 0.5)
    return cv.p


def render_range(args):
    a, b, out = args
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{PW}x{PH}',
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264rgb', '-crf', '6', '-preset', 'veryfast', out],
                         stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(frame(n).tobytes())
    p.stdin.close(); p.wait()
    return out, b - a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stills', nargs='*', type=float)
    ap.add_argument('--chapters', nargs='*', type=int)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('-j', type=int, default=4)
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    TL, shots, chs = load()
    if a.list:
        for s in shots:
            print(f'{s.start:8.2f} {s.end - s.start:6.2f} ch{s.chapter:02d} {s.name}')
        print(len(shots), 'shots')
        return
    if a.stills:
        od = os.path.join(ROOT, 'Render', 'stills'); os.makedirs(od, exist_ok=True)
        for T in a.stills:
            img = Image.fromarray(np.asarray(frame(int(round(T * FPS))))).resize((1920, 1080), Image.NEAREST)
            img.save(os.path.join(od, f'still_{T:07.2f}.png'))
        return
    chosen = list(range(1, 11)) if a.all else (a.chapters or [])
    total_frames = int(round(TL.duration * FPS))
    starts = [st for _, _, st in chs] + [TL.duration]
    jobs = []
    for c in chosen:
        f0 = int(round(starts[c - 1] * FPS)); f1 = int(round(starts[c] * FPS)) if c < 10 else total_frames
        n = f1 - f0
        k = max(1, min(a.j * 2, n // 120))
        cuts = [f0 + n * i // k for i in range(k + 1)]
        for i in range(k):
            jobs.append((cuts[i], cuts[i + 1], os.path.join(ROOT, 'Render', f'ch{c:02d}_part{i:02d}.mkv')))
    t0 = time.time()
    with Pool(a.j) as pool:
        for out, nf in pool.imap_unordered(render_range, jobs):
            print(f'{os.path.basename(out)} {nf} frames  {time.time() - t0:.0f}s', flush=True)
    for c in chosen:
        parts = sorted(p for p in os.listdir(os.path.join(ROOT, 'Render')) if p.startswith(f'ch{c:02d}_part'))
        lst = os.path.join(ROOT, 'Render', f'ch{c:02d}.txt')
        open(lst, 'w').write(''.join(f"file '{p}'\n" for p in parts))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                        os.path.join(ROOT, 'Render', f'chapter_{c:02d}.mkv')], check=True)
        for p in parts:
            os.remove(os.path.join(ROOT, 'Render', p))
        os.remove(lst)
        print('chapter', c, 'done')


if __name__ == '__main__':
    main()
