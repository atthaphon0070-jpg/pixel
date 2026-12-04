"""Render all native 360x640 frames (parallel).  usage: render_frames.py OUTDIR [start end]"""
import sys, os, time
from multiprocessing import Pool
import numpy as np
from PIL import Image
from timeline import FPS, DURATION

OUT = sys.argv[1]


def job(i):
    import director
    from common import to_u8
    path = os.path.join(OUT, f"f{i:05d}.png")
    if os.path.exists(path):
        return i
    t = i / FPS
    Image.fromarray(to_u8(director.frame(t))).save(path)
    return i


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    n = int(round(DURATION * FPS))
    a = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    b = int(sys.argv[3]) if len(sys.argv) > 3 else n
    t0 = time.time()
    with Pool(4) as p:
        for k, i in enumerate(p.imap_unordered(job, range(a, b), chunksize=4)):
            if k % 100 == 0:
                print(k, round(time.time() - t0), flush=True)
    print('done', round(time.time() - t0))
