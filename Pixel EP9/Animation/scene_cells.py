"""SCENE 03 — FIRST CELLULAR DAMAGE (Wow moment 03: membrane breakdown).

Tissue cells in ECM -> PLA2 molecules reach a skeletal muscle fibre -> extreme
zoom into the sarcolemma phospholipid bilayer -> gradual hydrolysis and local
loss of membrane integrity -> pull back to a locally injured fibre (not all cells).
"""
import numpy as np
from biopixel.core import *
from biopixel.cells import *
from biopixel.molecules import *

T3 = 12.6
MF_P0 = np.array([-60.0, 480.0]); MF_D = np.array([1.0, -0.42]); MF_D = MF_D / np.linalg.norm(MF_D)
MF_N = np.array([-MF_D[1], MF_D[0]]); MF_R = 74.0
ALONG_C = 250.0
P_CONTACT = MF_P0 + MF_D * ALONG_C - MF_N * MF_R
FIB_BG = fibre_set(31, 26, (-80, -60, 440, 700), (200, 500), (6, 16), (3, 6))
FIB_MID = fibre_set(32, 22, (-40, -20, 400, 420), (120, 300), (3, 9), (1, 2))
PLA2_SHAPE = protein_shape(41, 16, 0.42)
PLA2_SHAPE = (PLA2_SHAPE[0], PLA2_SHAPE[1] * 0.62)
rng = np.random.default_rng(43)
PLA2_START = np.stack([rng.uniform(-40, 220, 9), rng.uniform(-20, 220, 9)], 1)
PLA2_DOCK = np.array([MF_P0 + MF_D * (ALONG_C + k * 42) - MF_N * (MF_R + 5) for k in (-3, -2, -1, 0, 1, 2, 3, 4, 5)])
PLA2_ARR = rng.uniform(1.4, 2.6, 9); PLA2_ARR[3] = 2.0
MEM = Bilayer(y_mid=330.0)
MEM_BG = Bilayer(y_mid=330.0, spacing=15.0, x_range=(-200, 700), seed=9)


def damage_fn(t):
    if t < 18.0:
        amp = 0.0 if t < 15.0 else 0.15
        w = 30.0
    else:
        amp = lerp(0.3, 1.0, ease(seg(t, 18.0, 19.6))); w = lerp(40, 120, ease(seg(t, 18.0, 19.8)))
    return lambda along: amp * smoothstep(w, w * 0.35, np.abs(along - ALONG_C - 20))


def cell_view(t, cam):
    img = ecm_backdrop(cam, t)
    img = draw_fibres(img, cam, FIB_BG, t, alpha=0.35, blur_s=3.0 * cam.zoom ** 0.5, color=col('b0707a'), wave_t=0.15)
    dmg = damage_fn(t)
    img, mfm = muscle_fibre(img, cam, MF_P0, MF_D, MF_R, t, damage=dmg)
    # second fibre deeper (out of focus)
    img2, m2 = muscle_fibre(img.copy(), cam, MF_P0 + np.array([0, 210]), MF_D, MF_R * 0.9, t, phase=1.3)
    img = over(img, blur(img2, 2.0), blur(m2.astype(float), 2.0) * 0.85 * (~mfm))
    bleb = ease(seg(t, 18.5, 19.8)) * 0.9
    img = fibroblast(img, cam, (95, 170), -0.38, 95, 17, t, seed=1, bleb=bleb)
    img = fibroblast(img, cam, (300, 95), 0.25, 80, 14, t, seed=2)
    img = fibroblast(img, cam, (330, 330), -0.9, 55, 11, t, seed=3)
    img = draw_fibres(img, cam, FIB_MID, t, alpha=0.75, color=C_COL, wave_t=0.2)
    # membrane blebs on injured sarcolemma
    D = dmg(np.linspace(ALONG_C - 160, ALONG_C + 200, 14))
    for i, a_ in enumerate(np.linspace(ALONG_C - 160, ALONG_C + 200, 14)):
        if D[i] > 0.2:
            p = MF_P0 + MF_D * a_ - MF_N * (MF_R * (1 + 0.12 * D[i]) + 4)
            sx, sy = cam.to_screen(*p)
            r = (4 + 6 * hash2(i, 3, 2)) * D[i] * cam.zoom
            img = protein_blob(img, [(sx, sy)], [r], col('e8a0b0'), alpha=0.55)
    # PLA2 enzymes approaching / docked
    u = t - T3
    for i in range(9):
        q = ease_io(seg(u, 0.0, PLA2_ARR[i]))
        p = lerp(PLA2_START[i], PLA2_DOCK[i], q) + np.array([np.sin(u * 1.3 + i) * 5, np.cos(u * 1.1 + i) * 4]) * (1 - q)
        sx, sy = cam.to_screen(*p)
        img = draw_protein(img, sx, sy, 7.0 * cam.zoom, PLA2_SHAPE, C_PLA2, rot=u * 0.6 + i, rim_col=col('fff0b0'))
    # drifting interstitial fluid motes (depth)
    rng_ = np.random.default_rng(7)
    px = rng_.uniform(-100, 460, 50); py = rng_.uniform(-100, 740, 50); dz = rng_.uniform(0.7, 1.5, 50)
    sx = (px + t * 6 * dz - cam.cx) * cam.zoom * dz + W / 2; sy = (py - cam.cy) * cam.zoom * dz + H / 2
    img = splat(img, np.stack([sx, sy], 1), col('ffd8d0'), np.clip(1.0 * dz * cam.zoom, 0.6, 8), 0.25)
    return vignette(img, 0.55)


def membrane_view(t, zoom=1.0):
    m = t - 15.2
    zm = 1.9 * zoom
    ymem = H / 2 + 0 * zm
    # extracellular fluid above, muscle-cell cytoplasm (myofibrils, out of focus) below
    top = mix(col('120610'), col('2a0d18'), clamp01(YY / H))
    cyto = mix(col('3a0f1a'), col('5a1824'), 0.5 + 0.5 * np.sin(YY * 0.05 + 0.3 * np.sin(XX * 0.02)))
    img = np.where((YY > ymem)[..., None], cyto, top)
    img = blur(img, 6.0)
    # distant membrane curving away (depth layer)
    bg = MEM_BG.draw(img.copy(), t, zoom=0.7 * zoom, cx=180 + m * 12, cy=230, tint=0.4)
    img = blur(bg, 2.2)
    def hydro(lp):
        if lp['leaf'] != 'up':
            return -1.0
        d1 = abs(lp['x'] - 175)
        h1 = m - (0.55 + d1 / 55 * 0.3) if d1 < 120 else -1
        d2 = abs(lp['x'] - 250)
        h2 = m - (1.3 + d2 / 55 * 0.3) if d2 < 45 else -1
        return max(h1, h2)
    def disorder(x, leaf):
        d = abs(x - 175)
        if leaf == 'up':
            return clamp01((m - 0.9 - d / 120) / 0.8)
        return 0.6 * clamp01((m - 1.5 - d / 100) / 0.8)
    def gap(x, leaf):
        g = 20 * ease(seg(m, 1.3, 2.7))
        return g * np.sign(x - 175) * np.exp(-((x - 175) / 45) ** 2)
    cz = 1.0 + 0.1 * ease_io(seg(m, 0, 2.8))
    cx = 200 + 6 * np.sin(m * 0.5); cy = 330
    z = cz * zoom * 1.9
    img = MEM.draw(img, t, hydro=hydro, gap=gap, disorder=disorder, zoom=z, cx=cx, cy=cy)
    # ions (Ca2+) leaking through the disrupted region
    if m > 1.6:
        rng_ = np.random.default_rng(3)
        n = 18
        st = rng_.uniform(0, 1.4, n); xo = rng_.normal(175, 8, n)
        q = clamp01((m - 1.6 - st) / 1.0)
        y = lerp(260, 400, q); x = xo + np.sin(q * 6 + st * 9) * 4
        ok = (q > 0) & (q < 1)
        sx = (x - cx) * z + W / 2; sy = (y - cy) * z + H / 2
        for i in np.where(ok)[0]:
            img = sphere(img, sx[i], sy[i], 2.4 * z, C_ION, 0.9)
    # PLA2 enzymes docking on the outer leaflet (interfacial binding)
    for (xd, t0, t1, rot) in ((175, 0.0, 0.5, 0.3), (250, 0.7, 1.2, 1.7)):
        q = ease_out(seg(m, t0, t1), 2)
        y = lerp(150, 330 - 32 - 6.3 - 24, q); x = xd + (1 - q) * 20
        sx = (x - cx) * z + W / 2; sy = (y - cy) * z + H / 2
        img = draw_protein(img, sx, sy, 24 * z, PLA2_SHAPE, C_PLA2, rot=rot + m * 0.2 * (1 - q), rim_col=col('fff2c0'))
    # foreground out-of-focus motes (DOF)
    rng_ = np.random.default_rng(8)
    px = rng_.uniform(0, W, 14); py = rng_.uniform(0, H, 14)
    px = np.mod(px + m * 25, W)
    fg = np.zeros_like(img)
    fg = splat(fg, np.stack([px, py], 1), col('ffb59a'), rng_.uniform(5, 12, 14), 0.5)
    img = img + blur(fg, 4.0) * 0.5
    return vignette(img, 0.6)


def cam_cells(t):
    if t < 16:
        q = ease_io(seg(t, T3, 14.85))
        z = lerp(1.0, 1.35, q); cx = lerp(170, P_CONTACT[0] + 10, q); cy = lerp(330, P_CONTACT[1] + 40, q)
        q2 = ease_in(seg(t, 14.85, 15.4), 2.5)
        z = z * np.exp(np.log(9.0) * q2)
        cx = lerp(cx, P_CONTACT[0], q2); cy = lerp(cy, P_CONTACT[1], q2)
        return Cam(cx, cy, z)
    q = ease_out(seg(t, 17.85, 18.6), 2.5)
    z = lerp(9.0, 1.15, q)
    q3 = ease_io(seg(t, 18.6, 19.9))
    cx = lerp(P_CONTACT[0], P_CONTACT[0] - 10, q); cy = lerp(P_CONTACT[1], P_CONTACT[1] + 60, q)
    z = z * (1 - 0.06 * q3)
    return Cam(cx, cy, z)


def render_s3(t):
    if t < 15.15:
        cam = cam_cells(t)
        img = cell_view(t, cam)
        a = seg(t, 15.0, 15.15)
        if a > 0:
            img = zoom_blur(img, (W / 2, H / 2), 0.25 * a)
        return img
    if t < 17.85:
        img = membrane_view(t, zoom=1 + 1.5 * (1 - ease_out(seg(t, 15.15, 15.6), 3)))
        a = 1 - seg(t, 15.15, 15.35)
        if a > 0:
            img = zoom_blur(img, (W / 2, H / 2), 0.25 * a)
        return img
    if t < 18.1:
        q = seg(t, 17.85, 18.1)
        mem = membrane_view(t, zoom=1 - 0.6 * q)
        cell = cell_view(t, cam_cells(t))
        return zoom_blur(over(mem, cell, ease(q)), (W / 2, H / 2), 0.12)
    return cell_view(t, cam_cells(t))
