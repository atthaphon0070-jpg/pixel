"""Render EP13: frames (360x640 pixel canvas) -> lossless master -> 1080x1920 H.264 deliverables.

Usage: python3 render.py <episode_dir>
"""
import os, sys, subprocess
from multiprocessing import Pool
import numpy as np

EP = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '..')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes
from scenes import render, FPS, DUR, W, H

NF = int(round(DUR * FPS))


def init():
    scenes.ENV[:] = 0
    env = np.load(os.path.join(EP, 'Audio_Mix', 'mouth_env.npy'))
    scenes.ENV[:len(env)] = env[:len(scenes.ENV)]


def frame(i):
    return render(i / FPS).tobytes()


def main():
    master = os.path.join(EP, 'Render', 'EP13_pixel_master_360x640.mkv')
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'ffv1', '-pix_fmt', 'rgb24', master],
                          stdin=subprocess.PIPE)
    with Pool(4, initializer=init) as p:
        for k, b in enumerate(p.imap(frame, range(NF), chunksize=8)):
            ff.stdin.write(b)
            if k % 300 == 0:
                print('frame', k, '/', NF, flush=True)
    ff.stdin.close()
    ff.wait()
    print('master done', master)


if __name__ == '__main__':
    main()
