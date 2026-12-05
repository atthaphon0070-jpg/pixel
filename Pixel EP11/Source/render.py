"""Render all low-res frames in parallel: Render/frames/f_XXXXX.png + labels.json"""
import os, sys, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import render_frame, T_END, FPS
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Render', 'frames')


def job(i):
    f, labels = render_frame(i)
    Image.fromarray(f).save(os.path.join(OUT, 'f_%05d.png' % i), compress_level=1)
    return i, [list(map(lambda v: float(v) if not isinstance(v, str) else v, l)) for l in labels if l[5] > 0]


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    n = int(round(T_END * FPS))
    rng = range(n) if len(sys.argv) < 3 else range(int(sys.argv[1]), int(sys.argv[2]))
    t0 = time.time()
    labels = {}
    with Pool(4) as p:
        for k, (i, l) in enumerate(p.imap_unordered(job, rng, chunksize=8)):
            if l:
                labels[i] = l
            if k % 300 == 0:
                print(k, '%.0fs' % (time.time() - t0), flush=True)
    lp = os.path.join(OUT, '..', 'labels.json')
    old = json.load(open(lp)) if os.path.exists(lp) and len(sys.argv) >= 3 else {}
    old.update({str(k): v for k, v in labels.items()})
    json.dump(old, open(lp, 'w'))
    print('done', n, 'frames in %.0fs' % (time.time() - t0))
