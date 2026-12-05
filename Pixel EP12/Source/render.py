"""Parallel renderer: python3 render.py [workers]
Writes Render/seg_XX_{clean,subs}.mp4 (near-lossless intermediates)."""
import os, sys, subprocess
from multiprocessing import Process
from ep12 import render_frame, NFRAMES, ROOT, OUT_W, OUT_H, FPS

def ff(path):
    return subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                             '-s', f'{OUT_W}x{OUT_H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                             '-preset', 'medium', '-crf', '12', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)

def work(k, a, b):
    rd = os.path.join(ROOT, 'Render')
    p1, p2 = ff(f'{rd}/seg_{k:02d}_clean.mp4'), ff(f'{rd}/seg_{k:02d}_subs.mp4')
    for i in range(a, b):
        c, s = render_frame(i)
        p1.stdin.write(c.tobytes()); p2.stdin.write(s.tobytes())
        if (i - a) % 100 == 0:
            print(f'worker {k}: {i - a}/{b - a}', flush=True)
    p1.stdin.close(); p2.stdin.close(); p1.wait(); p2.wait()

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    nseg = n * 2
    bounds = [round(NFRAMES * i / nseg) for i in range(nseg + 1)]
    jobs = list(range(nseg))
    # run in waves of n workers
    for w in range(0, nseg, n):
        ps = [Process(target=work, args=(k, bounds[k], bounds[k + 1])) for k in jobs[w:w + n]]
        [p.start() for p in ps]; [p.join() for p in ps]
    with open(os.path.join(ROOT, 'Render', 'list_clean.txt'), 'w') as f:
        f.writelines(f"file 'seg_{k:02d}_clean.mp4'\n" for k in jobs)
    with open(os.path.join(ROOT, 'Render', 'list_subs.txt'), 'w') as f:
        f.writelines(f"file 'seg_{k:02d}_subs.mp4'\n" for k in jobs)
    print('done', NFRAMES)
