"""Nervous-system overview: stylised front-view body silhouette, pain signal from right little toe to brain."""
import numpy as np
from bp_core import *

TEAL = C(0.03, 0.13, 0.15)
TEAL_L = C(0.20, 0.55, 0.55)


def body_sdf(X, Y):
    d = circ(X, Y / 1.12, 0, 120, 70)
    d = smin(d, cone(X, Y, 0, 190, 30, 0, 250, 34), 20)
    torso = cone(X, Y, 0, 300, 120, 0, 700, 100)
    d = smin(d, torso, 30)
    d = smin(d, cone(X, Y, 0, 720, 105, 0, 840, 110), 30)
    for s in (-1, 1):
        d = smin(d, cone(X, Y, s * 150, 300, 40, s * 190, 600, 30), 25)
        d = smin(d, cone(X, Y, s * 190, 600, 30, s * 205, 860, 24), 12)
        d = smin(d, circ(X, Y, s * 208, 900, 30), 10)
        d = smin(d, cone(X, Y, s * 60, 840, 62, s * 72, 1250, 44), 25)
        d = smin(d, cone(X, Y, s * 72, 1250, 44, s * 78, 1650, 30), 20)
        d = smin(d, cone(X, Y, s * 80, 1660, 30, s * 118, 1735, 22), 14)
    return d


def signal_path():
    # person's right foot appears on screen-left (front view)
    return [(-124, 1738), (-96, 1700), (-80, 1640), (-74, 1400), (-72, 1250), (-62, 1050), (-48, 860),
            (-16, 800), (0, 760), (0, 500), (0, 300), (0, 232), (0, 170), (0, 130)]


SIDE_NERVES = [[(78, 1660), (74, 1400), (72, 1250), (62, 1050), (48, 860), (16, 800)],
               [(0, 330), (-150, 360), (-185, 600), (-202, 860)],
               [(0, 330), (150, 360), (185, 600), (202, 860)],
               [(0, 450), (-90, 480)], [(0, 450), (90, 480)], [(0, 560), (-90, 590)], [(0, 560), (90, 590)]]


def render_body(cam, t, sig_s, flare):
    X, Y = cam.grid()
    d = body_sdf(X, Y)
    bg = mix(C(0.02, 0.05, 0.065), C(0.09, 0.02, 0.05), clamp01(Y / 1800))
    f1, f2, _ = voronoi(X / 120 + t * 0.05, Y / 120, 3)
    bg = bg + (smooth(0.1, 0, f2 - f1) * 0.04)[..., None] * C(0.4, 0.8, 0.8)
    inside = d < 0
    dots = (np.abs(((X + 1000) % 14) - 7) < 1.6) & (np.abs(((Y + 1000) % 14) - 7) < 1.6)
    fill = TEAL * (1 + 0.25 * smooth(-120, 0, d))[..., None]
    fill = np.where(dots[..., None], fill * 1.6 + 0.01, fill)
    rim = smooth(-6 / max(cam.zoom, 0.3), 0, d) * inside
    fill = mix(fill, TEAL_L, rim)
    img = np.where(inside[..., None], fill, bg)
    img = img + (smooth(40, 0, d) * (d > 0) * 0.12)[..., None] * C(0.3, 0.8, 0.8)
    # brain
    bd = circ(X, Y / 1.12, 0, 112, 52)
    folds = smooth(0.3, 0.0, np.abs(vnoise(X * 0.06, Y * 0.06, 5) - 0.5))
    bcol = mix(C(0.45, 0.20, 0.25), C(0.95, 0.55, 0.55), folds * 0.6) * (0.6 + 1.2 * flare)
    img = np.where((bd < 0)[..., None], bcol, img)
    img = img + (np.exp(-np.maximum(bd, 0) / 30) * flare * 0.8)[..., None] * C(1.0, 0.7, 0.4)
    # spine + nerves (dim)
    view = cam.view(30)
    dn, _ = poly_dist(X, Y, signal_path(), view, 10)
    img = mix(img, C(0.55, 0.42, 0.22), smooth(3.0, 1.5, dn) * 0.8)
    for p in SIDE_NERVES:
        dd, _ = poly_dist(X, Y, p, view, 10)
        img = mix(img, C(0.35, 0.30, 0.20), smooth(2.4, 1.0, dd) * 0.6)
    # vertebrae
    for y in range(260, 800, 26):
        dv = circ(X, Y, 0, y, 9)
        img = mix(img, C(0.75, 0.70, 0.55), smooth(1, -1, dv) * 0.7)
    # lit portion of path behind the pulse
    path = signal_path()
    L = poly_len(path)
    dl, sl = dn, None
    _, sl = poly_dist(X, Y, path, view, 10)
    lit = (sl < sig_s) * np.exp(-np.maximum(sig_s - sl, 0) / 500)
    img = img + (np.exp(-dl / 5) * lit)[..., None] * C(1.0, 0.65, 0.25) * 1.2
    return img


def draw_body_particles(buf, cam, t, sig_s, flare):
    path = signal_path()
    L = poly_len(path)
    if 0 <= sig_s <= L:
        for k in range(10):
            ss = sig_s - k * 14
            if ss < 0:
                continue
            (px, py), _ = poly_at(path, ss)
            sx, sy = cam.to_screen(px, py)
            glow(buf, sx, sy, 2.0 + 0.6 * k, C(1.0, 0.75, 0.35), (1 - k / 10) ** 1.5 * 1.2)
        (px, py), _ = poly_at(path, sig_s)
        sx, sy = cam.to_screen(px, py)
        glow(buf, sx, sy, 2.0, C(1.0, 1.0, 0.9), 2.0)
    if flare > 0:
        sx, sy = cam.to_screen(0, 115)
        glow(buf, sx, sy, 60 * cam.zoom + 8, C(1.0, 0.6, 0.3), flare * 0.5)
        for k in range(3):
            ph = (t * 1.6 + k / 3) % 1
            r = 60 + ph * 140
            for a in np.linspace(0, 6.28, 40, endpoint=False):
                sx, sy = cam.to_screen(np.cos(a) * r, 115 + np.sin(a) * r * 1.1)
                glow(buf, sx, sy, 1.2, C(1.0, 0.7, 0.4), flare * (1 - ph) * 0.35)
