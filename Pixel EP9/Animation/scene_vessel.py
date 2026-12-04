"""SCENE 04 — BLOOD VESSEL DAMAGE (Wow moment 04: capillary failure).

Track along a capillary (single-file erythrocytes) -> SVMPs reach the outer wall ->
molecular close-up of the collagen-IV basement-membrane lattice being cleaved ->
pull back: weakened wall opens locally, plasma leaks, a few RBCs extravasate, oedema grows.
"""
import numpy as np
from biopixel.core import *
from biopixel.cells import *
from biopixel.molecules import *
from biopixel.vessels import Vessel, C_SVMP

T4 = 19.8
VES = Vessel((-400.0, 250.0), (1.0, 0.1), r_lumen=54, seed=3)
Q_ALONG = 690.0
Q = VES.p0 + VES.d * Q_ALONG + VES.n * (54 + 9 + 6)
FIB4 = fibre_set(51, 40, (100, -100, 1100, 800), (150, 380), (4, 12), (1, 3))
FIB4_BG = fibre_set(52, 30, (0, -150, 1200, 850), (250, 600), (8, 20), (4, 7))
SVMP_SHAPE = (np.array([[-1.1, 0.0], [-0.45, 0.15], [0.25, -0.05], [0.85, 0.1], [-0.8, -0.35], [0.5, 0.35], [0.0, -0.4]]),
              np.array([0.5, 0.55, 0.5, 0.42, 0.3, 0.3, 0.28]))
rng = np.random.default_rng(61)
SV_START = Q + np.stack([rng.uniform(-220, 120, 6), rng.uniform(160, 380, 6)], 1)
SV_DOCK = Q + np.stack([np.linspace(-90, 90, 6), np.full(6, 8.0)], 1)
SV_ARR = np.array([1.6, 2.1, 1.8, 2.4, 2.0, 2.6])
NODES, EDGES = collagen_mesh(6, (-80, -80, 440, 720), 60.0)
# molecular-scale SVMP paths across the lattice (start, velocity, start time)
SV_PATHS = [(np.array([-40.0, 120.0]), np.array([95.0, 40.0]), 22.55), (np.array([400.0, 300.0]), np.array([-90.0, 25.0]), 22.75),
            (np.array([60.0, 640.0]), np.array([45.0, -120.0]), 22.6), (np.array([330.0, 0.0]), np.array([-30.0, 110.0]), 22.9)]


def edge_cut_times():
    tc = np.full(len(EDGES), 1e9)
    for ei, (a, b, _) in enumerate(EDGES):
        m = (NODES[a] + NODES[b]) / 2
        for s, v, t0 in SV_PATHS:
            tau = max(0.0, (m - s).dot(v) / v.dot(v))
            if tau > 3.5:
                continue
            d = np.linalg.norm(s + v * tau - m)
            if d < 40:
                tc[ei] = min(tc[ei], t0 + tau + 0.1)
    return tc


EDGE_TC = edge_cut_times()


def injury(t):
    return dict(along=Q_ALONG, w=26.0, open=ease(seg(t, 25.2, 26.4)), bm=ease(seg(t, 21.6, 25.3)))


def displaced(fibres, amt):
    out = []
    for f in fibres:
        x, y = f[0], f[1]
        dx = x - Q[0]; dy = y - Q[1]; d = np.hypot(dx, dy) + 1
        k = amt * 38 * np.exp(-d / 220) * (dy > -40)
        out.append((x + dx / d * k, y + dy / d * k) + tuple(f[2:]))
    return out


def tissue_view(t, cam):
    sw = ease(seg(t, 25.6, 28.2))
    img = ecm_backdrop(cam, t)
    img = draw_fibres(img, cam, displaced(FIB4_BG, sw), t, alpha=0.3, blur_s=3.5, color=col('b0707a'), wave_t=0.1)
    inj = injury(t)
    # extravasating erythrocytes (limited number) leave the flow
    ext = [(0, 25.9), (1, 26.5), (2, 27.2)]
    for (c_, a_, L_, W_, sd) in (((Q[0] - 260, Q[1] + 200), -0.3, 85, 15, 4), ((Q[0] + 170, Q[1] + 260), 0.4, 70, 13, 5),
                                 ((Q[0] - 60, Q[1] - 230), 0.15, 80, 14, 6), ((Q[0] - 520, Q[1] + 160), 0.6, 75, 13, 7)):
        img = fibroblast(img, cam, c_, a_, L_, W_, t, seed=sd, alpha=0.9)
    img = VES.render(img, cam, t, injury=inj, skip_rbc=(), front_alpha=0.22)
    # plasma leakage plume through the opened wall (oedema fluid)
    leak = ease(seg(t, 25.4, 28.2))
    if leak > 0:
        X, Y = cam.world_grid()
        dx = X - Q[0]; dy = Y - Q[1]
        R = 30 + 190 * leak
        f = np.exp(-((dx / (R * 0.9)) ** 2 + (np.maximum(dy, 0) / R) ** 2)) * (dy > -12)
        f = f * (0.7 + 0.5 * fbm(X * 0.02 + t * 0.2, Y * 0.02 - t * 0.3, 3, 71))
        img = warp(img, 3 * f * np.sin(Y * 0.05 + t * 2), 3 * f * np.cos(X * 0.05 + t * 1.7))
        img = over(img, col('f3a88e'), clamp01(f) * 0.42)
        rng_ = np.random.default_rng(77); n = 60
        pa = rng_.uniform(0, 6.28, n); pr = rng_.uniform(0, 1, n) ** 0.6 * R
        px = Q[0] + np.cos(pa) * pr * 0.9 + np.sin(t + pa * 5) * 6; py = Q[1] + np.abs(np.sin(pa)) * pr + t * 4 % 10
        sx, sy = cam.to_screen(px, py)
        img = splat(img, np.stack([sx, sy], 1), col('ffd9c4'), 1.2 * cam.zoom, 0.5 * leak)
        img = img + (np.exp(-((f - 0.25) / 0.08) ** 2) * 0.12)[..., None] * col('ffd2b8')
    for i, (k, t0) in enumerate(ext):
        q = seg(t, t0, t0 + 1.6)
        if q <= 0:
            continue
        a = Q_ALONG - 30 + i * 30 + q * 10
        p_in = VES.p0 + VES.d * a + VES.n * 20
        p_out = Q + np.array([-40 + i * 45, 60 + 50 * i])
        p = lerp(p_in, p_out, ease_io(q))
        sx, sy = cam.to_screen(*p)
        squeeze = np.exp(-((q - 0.25) / 0.12) ** 2)
        img = rbc(img, sx, sy, VES.rbc_r * cam.zoom * 0.95, 0.4 + 0.4 * squeeze, 0.6 + i, deform=0.5 + squeeze)
    # SVMP molecules approaching the outer wall
    u = t - T4
    for i in range(6):
        q = ease_io(seg(u, 0.0, SV_ARR[i]))
        p = lerp(SV_START[i], SV_DOCK[i], q) + np.array([np.sin(u * 1.2 + i) * 6, np.cos(u + i) * 5]) * (1 - q)
        sx, sy = cam.to_screen(*p)
        img = draw_protein(img, sx, sy, 10 * cam.zoom, SVMP_SHAPE, C_SVMP, rot=0.4 * i + u * 0.3 * (1 - q),
                           rim_col=col('ffe0a0'))
    img = draw_fibres(img, cam, displaced(FIB4, sw), t, alpha=0.7, color=C_COL, wave_t=0.2,
                      broken=lambda i, x, y: ease(seg(t, 25.0 + 0.1 * i % 1.0, 26.0)) * (np.hypot(x - Q[0], y - Q[1]) < 160) * (i % 3 == 0))
    return vignette(img, 0.55)


def mesh_view(t, zoom=1.0):
    m = t - 22.4
    cam = Cam(180 + 10 * m, 320, (1.0 + 0.06 * m) * zoom)
    X, Y = cam.world_grid()
    # endothelial cell surface behind the basement membrane (out of focus)
    f1, f2, cid, _, _ = voronoi(X / 160.0, Y / 120.0, 91)
    surf = mix(col('6a2a3a'), col('b46a74'), 0.5 + 0.4 * cid)
    surf = mix(surf, col('3a1220'), smoothstep(0.06, 0.0, f2 - f1))
    nuc = f1 < 0.25
    surf = mix(surf, col('5a3a70'), 0.6 * nuc)
    img = blur(surf, 4.0)
    # laminin / nidogen nodes and collagen IV lattice
    def cut(ei, mid):
        return clamp01((t - EDGE_TC[ei]) / 0.5)
    img = draw_mesh(img, NODES, EDGES, cam, t, cut=cut, color=col('f2c98e'), width=4.0)
    for k, (x, y) in enumerate(NODES):
        sx, sy = cam.to_screen(x, y)
        if -10 < sx < W + 10 and -10 < sy < H + 10:
            img = sphere(img, sx, sy, 4.2 * cam.zoom, col('e7b06a'), 0.95)
    for s, v, t0 in SV_PATHS:
        tau = t - t0
        if tau < -0.6:
            continue
        p = s + v * tau
        sx, sy = cam.to_screen(*p)
        img = draw_protein(img, sx, sy, 22 * cam.zoom, SVMP_SHAPE, C_SVMP, rot=np.arctan2(v[1], v[0]) + 0.3 * np.sin(t * 2),
                           rim_col=col('ffe6b0'), alpha=clamp01((tau + 0.6) / 0.4))
    # foreground DOF fibres
    fg = draw_fibres(np.zeros_like(img), Cam(180 + 25 * m, 320, 1.0), FIB4[:6], t, alpha=0.9, color=col('d08a80'))
    img = img + blur(fg, 5.0) * 0.5
    return vignette(img, 0.6)


def cam_vessel(t):
    if t < 23:
        # tracking along the flow, then crash in to the injured wall
        q = ease_io(seg(t, T4, 21.9))
        cx = lerp(Q[0] - 380, Q[0] - 40, q); cy = lerp(Q[1] - 60, Q[1] + 30, q); z = lerp(1.0, 1.25, q)
        q2 = ease_in(seg(t, 21.9, 22.45), 2.5)
        z = z * np.exp(np.log(8) * q2); cx = lerp(cx, Q[0], q2); cy = lerp(cy, Q[1], q2)
        return Cam(cx, cy, z)
    q = ease_out(seg(t, 24.9, 25.5), 2.5)
    z = lerp(10.0, 1.05, q); cx = lerp(Q[0], Q[0] - 20, q); cy = lerp(Q[1], Q[1] + 70, q)
    q3 = ease_io(seg(t, 25.5, 28.2))
    z = z * (1 + 0.12 * q3)
    return Cam(cx, cy - 20 + 10 * q3, z)


def render_s4(t):
    if t < 22.4:
        img = tissue_view(t, cam_vessel(t))
        a = seg(t, 22.2, 22.4)
        return zoom_blur(img, (W / 2, H / 2), 0.3 * a) if a > 0 else img
    if t < 24.95:
        img = mesh_view(t, zoom=1 + 1.2 * (1 - ease_out(seg(t, 22.4, 22.9), 3)))
        a = 1 - seg(t, 22.4, 22.6)
        return zoom_blur(img, (W / 2, H / 2), 0.3 * a) if a > 0 else img
    if t < 25.25:
        q = seg(t, 24.95, 25.25)
        return zoom_blur(over(mesh_view(t, 1 - 0.5 * q), tissue_view(t, cam_vessel(t)), ease(q)), (W / 2, H / 2), 0.15)
    return tissue_view(t, cam_vessel(t))
