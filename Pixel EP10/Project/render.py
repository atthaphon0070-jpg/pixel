"""Parallel renderer: frames -> chunked H.264 segments (subtitled + clean) -> concat."""
import os
import sys
import subprocess
import time
from multiprocessing import Pool
import numpy as np
from timeline import DURATION, FPS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SEG = os.path.join(ROOT, 'Render', 'segments')
os.makedirs(SEG, exist_ok=True)
NF = int(round(DURATION * FPS))
CHUNK = 120


def enc(path):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920',
                             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '14',
                             '-pix_fmt', 'yuv420p', '-g', '60', '-threads', '1', path], stdin=subprocess.PIPE)


def work(k):
    import scenes
    import compose
    a, b = k * CHUNK, min(NF, (k + 1) * CHUNK)
    ps = enc(os.path.join(SEG, f'subs_{k:03d}.mp4'))
    pc = enc(os.path.join(SEG, f'clean_{k:03d}.mp4'))
    for f in range(a, b):
        t = f / FPS
        pix, ov = scenes.render_frame(t)
        ps.stdin.write(np.asarray(compose.compose(pix, ov, t, subs=True)).tobytes())
        pc.stdin.write(np.asarray(compose.compose(pix, ov, t, subs=False)).tobytes())
        if f == NF - 1:
            compose.compose(pix, ov, t, subs=False).save(os.path.join(ROOT, 'Continuity', 'EP10_END_FRAME.png'))
    for p in (ps, pc):
        p.stdin.close()
        p.wait()
    return k


def concat(prefix, out):
    lst = os.path.join(SEG, f'{prefix}_list.txt')
    n = (NF + CHUNK - 1) // CHUNK
    with open(lst, 'w') as fh:
        for k in range(n):
            fh.write(f"file '{prefix}_{k:03d}.mp4'\n")
    subprocess.check_call(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out])


if __name__ == '__main__':
    import env
    env.build_anatomy_layer(); env.build_coil_layers(); env.build_section(); env.build_epididymis()
    n = (NF + CHUNK - 1) // CHUNK
    todo = [k for k in range(n) if '--all' in sys.argv or not os.path.exists(os.path.join(SEG, f'clean_{k:03d}.mp4'))]
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        todo = [int(x) for x in sys.argv[1:] if x.isdigit()]
    t0 = time.time()
    with Pool(4) as pool:
        for k in pool.imap_unordered(work, todo):
            print('chunk', k, 'done', round(time.time() - t0), 's', flush=True)
    concat('subs', os.path.join(ROOT, 'Render', 'video_subs.mp4'))
    concat('clean', os.path.join(ROOT, 'Render', 'video_clean.mp4'))
    print('frames', NF)
