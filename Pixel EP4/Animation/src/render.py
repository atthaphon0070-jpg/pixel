"""Parallel renderer.
usage:
  python render.py sheet OUT.png t1 t2 ...      contact sheet preview
  python render.py frames OUTDIR t1 t2 ...      full-res stills (subtitled)
  python render.py video                         full render -> Render/*.mp4 segments + concat
"""
import os
import sys
import subprocess
import time
import numpy as np
from multiprocessing import Process

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from engine import upscale
import timeline as T
import overlay as O

PROJ = os.path.abspath(os.path.join(HERE, '..', '..'))
RENDER = os.path.join(PROJ, 'Render')
CUES = O.build_cues(os.path.join(PROJ, 'Subtitles', 'narration_words.json'), T.V_START)

def frame_full(t):
    img, ov = T.render(t)
    big = upscale(img)
    return O.compose(big, ov, t, CUES)

def ffmpeg_writer(path):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920',
                             '-r', str(T.FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '15',
                             '-pix_fmt', 'yuv420p', '-tune', 'animation', path], stdin=subprocess.PIPE)

def worker(wid, f0, f1):
    pc = ffmpeg_writer(os.path.join(RENDER, 'seg_clean_%02d.mp4' % wid))
    ps = ffmpeg_writer(os.path.join(RENDER, 'seg_sub_%02d.mp4' % wid))
    t0 = time.time()
    for f in range(f0, f1):
        clean, sub = frame_full(f / T.FPS)
        pc.stdin.write(clean.tobytes())
        ps.stdin.write(sub.tobytes())
        if (f - f0) % 60 == 0:
            el = time.time() - t0
            print('[w%d] %d/%d  %.1fs' % (wid, f - f0, f1 - f0, el), flush=True)
    pc.stdin.close()
    ps.stdin.close()
    pc.wait()
    ps.wait()

def video(nw=4):
    os.makedirs(RENDER, exist_ok=True)
    N = T.N_FRAMES
    # balanced split (micro / transition frames are cheaper or dearer; even split is fine)
    nseg = nw * 3
    bounds = [round(i * N / nseg) for i in range(nseg + 1)]
    jobs = [(i, bounds[i], bounds[i + 1]) for i in range(nseg)]
    running = []
    while jobs or running:
        while jobs and len(running) < nw:
            j = jobs.pop(0)
            p = Process(target=worker, args=j)
            p.start()
            running.append(p)
        for p in running[:]:
            if not p.is_alive():
                p.join()
                running.remove(p)
        time.sleep(0.5)
    for kind in ('clean', 'sub'):
        lst = os.path.join(RENDER, 'list_%s.txt' % kind)
        with open(lst, 'w') as f:
            for i in range(nseg):
                f.write("file 'seg_%s_%02d.mp4'\n" % (kind, i))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                        os.path.join(RENDER, 'video_%s.mp4' % kind)], check=True)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'sheet':
        from PIL import Image
        out = sys.argv[2]
        ts = [float(x) for x in sys.argv[3:]]
        cols = 6
        rows = (len(ts) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * 270, rows * 480))
        for i, t in enumerate(ts):
            _, sub = frame_full(t)
            im = Image.fromarray(sub).resize((270, 480), Image.LANCZOS)
            sheet.paste(im, ((i % cols) * 270, (i // cols) * 480))
        sheet.save(out)
    elif mode == 'frames':
        from PIL import Image
        outd = sys.argv[2]
        os.makedirs(outd, exist_ok=True)
        for x in sys.argv[3:]:
            _, sub = frame_full(float(x))
            Image.fromarray(sub).save(os.path.join(outd, 'f_%06.2f.png' % float(x)))
    elif mode == 'video':
        video(int(os.environ.get('NW', '4')))
