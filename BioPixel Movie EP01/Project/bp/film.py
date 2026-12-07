"""Film framework: master timeline access, lip-sync envelope, shots, overlays."""
import json, math, os
import numpy as np
from .core import Canvas, W, H, FPS, hexc, clamp, smooth, text_width, BAYER

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Timeline:
    def __init__(self):
        d = json.load(open(os.path.join(ROOT, 'Master_Timeline', 'master_timeline.json')))
        self.duration = d['duration']
        self.sents = d['sentences']
        self.by = {s['id']: s for s in self.sents}
        envp = os.path.join(ROOT, 'Master_Timeline', 'lipsync_envelope.npy')
        if not os.path.exists(envp):
            from scipy.io import wavfile
            sr, a = wavfile.read(os.path.join(ROOT, 'Audio_Mix', 'narration_master.wav'))
            hop = sr // (FPS * 2)
            n = len(a) // hop
            r = np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1))
            r = r / (np.percentile(r, 97) + 1e-9)
            np.save(envp, r.astype(np.float32))
        self.env = np.load(envp)
        self.speaker_spans = [(s['start'], s['end'], s['speaker']) for s in self.sents if s['speaker'] != 'narrator']

    def s(self, sid, off=0.0):
        return self.by[sid]['start'] + off

    def e(self, sid, off=0.0):
        return self.by[sid]['end'] + off

    def w(self, sid, word, nth=0, end=False):
        k = 0
        for wd, a, b in self.by[sid]['words']:
            if wd == word.lower():
                if k == nth:
                    return b if end else a
                k += 1
        raise KeyError((sid, word))

    def talk(self, who, T):
        for a, b, sp in self.speaker_spans:
            if sp == who and a - 0.05 <= T <= b + 0.05:
                i = int(T * FPS * 2)
                if 0 <= i < len(self.env):
                    v = float(self.env[i])
                    return clamp((v - 0.12) * 1.5)
        return 0.0

    def speaking(self, who, T):
        return any(sp == who and a - 0.1 <= T <= b + 0.1 for a, b, sp in self.speaker_spans)


class Shot:
    def __init__(self, start, fn, name='', xfade=0.0, chapter=0, white=False):
        self.start = start; self.fn = fn; self.name = name; self.xfade = xfade
        self.chapter = chapter; self.white = white
        self.end = None


def blink_at(T, seed=0):
    """Natural blinks: ~every 3-4 s, 4 frames."""
    period = 3.1 + (seed % 5) * 0.37
    ph = (T + seed * 0.71) % period
    return 1.0 if ph < 0.12 else 0.0


# ---------------------------------------------------------------- overlays
def brand(cv, alpha=1.0):
    if alpha <= 0:
        return
    cv.text('BIO PIXEL', 10, 8, (255, 255, 255), 1, shadow=(20, 20, 30), alpha=None if alpha >= 1 else alpha)
    cv.text('BY BOXER', 10, 18, (225, 225, 235), 1, shadow=(20, 20, 30), alpha=None if alpha >= 1 else alpha)


def chapter_card(cv, t, num, title, dur=3.2):
    """Discreet chapter typography, top-right."""
    if not (0 <= t <= dur):
        return
    a = smooth(min(t / 0.4, (dur - t) / 0.5, 1.0))
    s1 = f'CHAPTER {num:02d}'
    w = max(text_width(s1), text_width(title))
    x = W - 12
    reveal = clamp(t / 0.6)
    cv.rect(x - w * reveal - 2, 8, x + 2, 9, (255, 230, 170))
    cv.text(s1, x, 13, (255, 230, 170), 1, align='right', shadow=(15, 10, 20), alpha=a)
    cv.text(title, x, 23, (255, 255, 255), 1, align='right', shadow=(15, 10, 20), alpha=a)


def time_marker(cv, txt, sub=None, show=1.0, x=None, y=None, col=(255, 241, 221)):
    """Embryology / pregnancy time indicator (pixel badge)."""
    if show <= 0:
        return
    x = W - 14 if x is None else x
    y = 40 if y is None else y
    w = text_width(txt, 2)
    a = smooth(clamp(show * 2))
    cv.rect(x - w - 8, y - 5, x + 4, y + 18, (30, 18, 30))
    cv.rect(x - w - 8, y - 5, x + 4, y - 4, (245, 198, 107))
    cv.text(txt, x - 2, y, col, 2, align='right', shadow=None, alpha=a if a < 1 else None)
    if sub:
        cv.text(sub, x - 2, y + 22, (230, 210, 220), 1, align='right', shadow=(10, 5, 10), alpha=a if a < 1 else None)


def caption_lower(cv, txt, show=1.0, y=None):
    """Small scientific caption, upper-centre (keeps subtitles' lower zone free)."""
    if show <= 0:
        return
    y = 44 if y is None else y
    w = text_width(txt)
    a = smooth(clamp(show * 2.5))
    cv.rect(W / 2 - w / 2 - 6, y - 4, W / 2 + w / 2 + 6, y + 10, (8, 10, 18), alpha=0.75)
    cv.text(txt, W / 2, y, (240, 244, 252), 1, align='center', shadow=None, alpha=a if a < 1 else None)
