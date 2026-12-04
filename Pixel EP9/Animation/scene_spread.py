"""SCENE 05 — TISSUE BREAKDOWN AND SPREAD (time-compressed).
SCENE 06 — INFLAMMATORY RESPONSE.
"""
import numpy as np
from biopixel.core import *
from biopixel.cells import *
from biopixel.molecules import sphere
from biopixel.vessels import Vessel, C_SVMP
from biopixel.tissue import C_VEN, C_VEN_HI, C_VEN_GRN

# ----------------------------------------------------------------------------- scene 5
T5 = 28.2
CAP5 = Vessel((-500.0, 150.0), (1.0, 0.32), r_lumen=26, wall=6, bm=3, cell_len=80, seed=8, n_rbc=60, spacing=44, speed=110)
LYM_P0 = np.array([-500.0, -120.0]); LYM_D = np.array([1.0, 0.18]) / np.hypot(1, 0.18); LYM_R = 46
MF5 = [(np.array([-600.0, 560.0 + 130 * k]), np.array([1.0, -0.12]), 58 - 4 * k, 0.6 * k) for k in range(3)]
FIB5 = fibre_set(81, 60, (-500, -300, 1300, 1000), (150, 350), (4, 12), (1, 3))
FIB5_FG = fibre_set(82, 10, (-300, -200, 1200, 900), (300, 600), (10, 20), (6, 10))
VSRC = np.array([-120.0, 330.0])
HEM = [np.array([130.0, 260.0]), np.array([420.0, 345.0]), np.array([-60.0, 205.0])]
SV_SH = (np.array([[-1.1, 0.0], [-0.45, 0.15], [0.25, -0.05], [0.85, 0.1]]), np.array([0.5, 0.55, 0.5, 0.42]))


def venom_field(X, Y, t):
    R = lerp(220, 560, ease(seg(t, T5, 36.0)))
    d = np.hypot(X - VSRC[0], (Y - VSRC[1]) * 1.2)
    n = fbm(X * 0.004, Y * 0.004 + t * 0.02, 3, 91)
    return clamp01(1 - d / (R * (0.7 + 0.6 * n)))


def lymphatic(img, cam, t, venom=0.0):
    X, Y = cam.world_grid()
    rx = X - LYM_P0[0]; ry = Y - LYM_P0[1]
    al = rx * LYM_D[0] + ry * LYM_D[1]; pp = -rx * LYM_D[1] + ry * LYM_D[0]
    R = LYM_R * (1 + 0.12 * np.sin(al / 70))
    ap = np.abs(pp)
    inside = ap < R
    wall = inside & (ap > R - 3)
    img = over(img, col('efe6c8'), inside * 0.22)
    img = np.where(wall[..., None], img * 0.6 + col('f6efd6') * 0.4, img)
    # overlapping endothelial flaps -> primary valves
    ph = np.mod(al, 170.0)
    flap = inside & (np.abs(ap - (R - 3) + (ph - 20) * 0.55) < 2.2) & (ph > 20) & (ph < 70)
    img = np.where(flap[..., None], img * 0.5 + col('fff4dc') * 0.5, img)
    vs = np.sqrt(clamp01(1 - (pp / R) ** 2))
    img = np.where(inside[..., None], img * (0.85 + 0.25 * vs)[..., None], img)
    return img


def render_s5(t, cam=None):
    u = t - T5
    if cam is None:
        q = ease_io(seg(t, T5, 36.2))
        cam = Cam(lerp(-40, 380, q), lerp(150, 360, q), lerp(0.95, 1.1, q), rot=-0.05 + 0.08 * q)
    X, Y = cam.world_grid()
    V = venom_field(X, Y, t)
    img = ecm_backdrop(cam, t)
    img = draw_fibres(img, cam, FIB5, t, alpha=0.45, blur_s=2.5, color=col('b07078'), wave_t=0.1)
    for p0, d, R, ph in MF5:
        dd = d / np.linalg.norm(d)
        dmg = lambda al, p0=p0, dd=dd: 0.95 * venom_field(p0[0] + dd[0] * al, p0[1] + dd[1] * al, t) ** 0.7
        img, _ = muscle_fibre(img, cam, p0, d, R, t, damage=dmg, phase=ph)
    img = lymphatic(img, cam, t)
    for (c_, a_, L_, W_, sd) in (((60, 420), -0.2, 80, 14, 11), ((520, 80), 0.3, 75, 13, 12), ((300, 470), 0.5, 70, 12, 13),
                                 ((-260, 60), -0.5, 70, 12, 14)):
        Vc = venom_field(np.array(c_[0]), np.array(c_[1]), t)
        img = fibroblast(img, cam, c_, a_, L_, W_, t, seed=sd, bleb=float(Vc) * 0.9)
    img = CAP5.render(img, cam, t, injury=dict(along=760, w=22, open=ease(seg(t, 30.0, 32.0)), bm=1.0), front_alpha=0.2)
    # localized haemorrhage: small clusters of extravasated erythrocytes (time compressed)
    for i, h in enumerate(HEM):
        g = ease(seg(t, 29.2 + i * 1.2, 31.5 + i * 1.2))
        rng = np.random.default_rng(100 + i)
        for k in range(int(3 + 6 * g)):
            p = h + rng.normal(0, 22, 2)
            sx, sy = cam.to_screen(*p)
            img = rbc(img, sx, sy, 20 * cam.zoom, rng.uniform(0.2, 0.9), rng.uniform(0, 6.28), alpha=0.92)
    # oedema: refractive shimmer + fluid haze where venom has spread
    ed = V * ease(seg(t, 29.0, 34.0))
    img = warp(img, 2.5 * ed * np.sin(Y * 0.04 + t * 2.2), 2.5 * ed * np.cos(X * 0.04 + t * 1.8))
    img = over(img, col('f0b49a'), ed * 0.12)
    # venom haze + molecules; some enter lymphatic and capillary flow (spread)
    img = over(img, mix(C_VEN, C_VEN_GRN, 0.3), smoothstep(0.0, 0.6, V) * 0.32)
    img = img + (np.exp(-((V - 0.05) / 0.04) ** 2) * (V > 0) * 0.18)[..., None] * C_VEN_HI
    rng = np.random.default_rng(5)
    n = 160
    bx = rng.uniform(-500, 700, n); by = rng.uniform(-300, 900, n)
    mx = bx + np.sin(t * 0.8 + bx) * 8; my = by + np.cos(t * 0.7 + by) * 8
    vin = venom_field(mx, my, t)
    sx, sy = cam.to_screen(mx, my)
    ok = vin > 0.08
    img = splat(img, np.stack([sx[ok], sy[ok]], 1), C_VEN_HI, 2.2 * cam.zoom, 0.85)
    for k in range(14):  # carried downstream inside the vessels
        a = np.mod(k * 120 + u * 90, 1600) - 600
        for p0, dd, off in ((LYM_P0, LYM_D, 12 * np.sin(k)), (CAP5.p0, CAP5.d, 8 * np.cos(k))):
            nn = np.array([-dd[1], dd[0]])
            p = p0 + dd * a + nn * off
            sx, sy = cam.to_screen(*p)
            img = draw_protein(img, sx, sy, 8 * cam.zoom, SV_SH, C_SVMP, rot=k + u, alpha=0.9 * clamp01(u / 1.5))
    # foreground DOF fibres sweeping past (layered parallax)
    fcam = Cam(cam.cx * 1.4, cam.cy * 1.4, cam.zoom * 1.3, rot=cam.rot)
    img = draw_fibres(img, fcam, FIB5_FG, t, alpha=0.6, blur_s=6.0, color=col('7a3038'))
    return vignette(img, 0.55)


# ----------------------------------------------------------------------------- scene 6
T6 = 36.2
VEN6 = Vessel((-500.0, 170.0), (1.0, 0.0), r_lumen=110, wall=10, bm=4, cell_len=150, seed=12, n_rbc=70, spacing=34, speed=120)
VEN6.rbc_off = np.random.default_rng(13).normal(-20, 45, 70); VEN6.rbc_r = 24
INJ6 = np.array([60.0, 560.0])
NERVE = [np.array(p, float) for p in [(420, 760), (340, 640), (300, 540), (250, 470), (160, 420), (80, 380), (-40, 360)]]
NERVE_BR = [np.array(p, float) for p in [(300, 540), (230, 590), (150, 620)]]
FIB6 = fibre_set(121, 46, (-300, 300, 700, 1000), (150, 320), (4, 10), (1, 3))


def chaikin(pts, it=3):
    for _ in range(it):
        out = [pts[0]]
        for i in range(len(pts) - 1):
            out += [pts[i] * 0.75 + pts[i + 1] * 0.25, pts[i] * 0.25 + pts[i + 1] * 0.75]
        out.append(pts[-1]); pts = out
    return pts


NERVE = chaikin(NERVE); NERVE_BR = chaikin(NERVE_BR)


def polyline_pt(pts, q):
    L = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]
    tot = sum(L); s = q * tot
    for i, l in enumerate(L):
        if s <= l:
            return pts[i] + (pts[i + 1] - pts[i]) * (s / l)
        s -= l
    return pts[-1]


def neutrophil_track(t, k):
    """Rolling along the endothelium -> firm adhesion -> diapedesis -> chemotaxis to the injury."""
    wall_y = VEN6.p0[1] + 110 - 24
    if k == 0:
        t_adh, x_adh, t_tm = 38.2, 120.0, 39.6
    else:
        t_adh, x_adh, t_tm = 40.4, 230.0, 41.8
    if t < t_adh:
        x = x_adh - (t_adh - t) * 85 * (0.6 + 0.4 * (t_adh - t)); y = wall_y
        return np.array([x, y]), 0.0, 'roll'
    if t < t_tm:
        return np.array([x_adh, wall_y + 2]), 0.15, 'adhere'
    q = seg(t, t_tm, t_tm + 1.6)
    if q < 1:
        y = lerp(wall_y, wall_y + 70, ease_io(q))
        return np.array([x_adh + 5 * q, y]), np.sin(np.pi * q) * 1.0, 'transmigrate'
    q2 = ease_io(seg(t, t_tm + 1.6, t_tm + 4.5))
    p = lerp(np.array([x_adh + 5, wall_y + 70]), INJ6 + np.array([60 + 40 * k, -70 + 30 * k]), q2)
    return p, 0.25 * np.sin(t * 3), 'migrate'


def render_s6(t, cam=None):
    u = t - T6
    if cam is None:
        q = ease_io(seg(t, T6, 44.6))
        cam = Cam(lerp(140, 170, q), lerp(330, 390, q), lerp(1.0, 1.12, q), rot=lerp(0.05, -0.04, q))
    X, Y = cam.world_grid()
    img = ecm_backdrop(cam, t, base=col('2a0c10'), base2=col('5a1e1c'))
    sw = ease(seg(t, 38.5, 44.6))
    img = draw_fibres(img, cam, FIB6, t, alpha=0.5, color=col('d89a8e'), wave_t=0.15)
    # injured tissue (damaged muscle fibre) releasing inflammatory mediators
    dmg = lambda al: 0.85 * smoothstep(220, 60, np.abs(al - 420))
    img, _ = muscle_fibre(img, cam, np.array([-300.0, 640.0]), np.array([1.0, -0.08]), 62, t, damage=dmg)
    # chemokine / cytokine gradient: soft pulses radiating from the injury toward the vessel
    for k in range(5):
        ph = np.mod(u * 0.55 + k / 5, 1.0)
        rr = 40 + ph * 380
        d = np.hypot(X - INJ6[0], (Y - INJ6[1]) * 1.1)
        ring = np.exp(-((d - rr) / 14) ** 2) * (1 - ph) * 0.12
        img = img + ring[..., None] * col('ffae5a')
    rng = np.random.default_rng(31)
    n = 90
    a = rng.uniform(0, 6.28, n); sp = rng.uniform(0.4, 1.0, n); st = rng.uniform(0, 3, n)
    rr = np.mod(u * 60 * sp + st * 120, 420)
    px = INJ6[0] + np.cos(a) * rr * 0.9; py = INJ6[1] - np.abs(np.sin(a)) * rr
    sx, sy = cam.to_screen(px, py)
    img = splat(img, np.stack([sx, sy], 1), col('ffb460'), 1.4 * cam.zoom, 0.7 * (1 - rr / 420))
    # nociceptor: sensory nerve fibre with travelling action-potential pulses (pain)
    for line, w in ((NERVE, 3.2), (NERVE_BR, 2.0)):
        for i in range(len(line) - 1):
            for q in np.linspace(0, 1, 6):
                p = line[i] + (line[i + 1] - line[i]) * q
                sx, sy = cam.to_screen(*p)
                img = splat(img, [(sx, sy)], col('d9b45a'), w * cam.zoom, 0.9)
    if u > 1.0:
        for k in range(4):
            q = np.mod((u - 1.0) * 0.6 + k / 4, 1.0)
            p = polyline_pt(NERVE[::-1][::-1], 1 - q)  # from tissue toward the CNS (off-frame top-left)
            p = polyline_pt(list(reversed(NERVE)), q)
            sx, sy = cam.to_screen(*p)
            glow = np.zeros_like(img)
            glow = splat(glow, [(sx, sy)], col('ffe08a'), 9 * cam.zoom, 1.0)
            img = img + blur(glow, 4) * 0.9
            img = splat(img, [(sx, sy)], col('fff4c8'), 3.0 * cam.zoom, 1.0)
    # venule with increased permeability (plasma leaking) and leukocyte recruitment
    img = VEN6.render(img, cam, t, injury=dict(along=640, w=30, open=0.0, bm=0.0), front_alpha=0.2)
    for k in range(2):
        p, sq, mode = neutrophil_track(t, k)
        sx, sy = cam.to_screen(*p)
        img = neutrophil(img, sx, sy, 30 * cam.zoom, t, seed=k * 3 + 1, squeeze=sq, sq_dir=(0, 1))
    # extra rolling leukocytes upstream
    for k in range(2):
        x = np.mod(u * 70 + k * 300, 700) - 300
        sx, sy = cam.to_screen(x, VEN6.p0[1] + 86)
        img = neutrophil(img, sx, sy, 28 * cam.zoom, t, seed=7 + k)
    img = macrophage(img, *cam.to_screen(10 + 15 * np.sin(u * 0.4), 480), 48 * cam.zoom, t, seed=4)
    # oedema fluid accumulating
    leak = np.exp(-(((X - 120) / 260) ** 2 + ((Y - 420) / 200) ** 2)) * sw
    img = warp(img, 2.2 * leak * np.sin(Y * 0.05 + t * 2), 2.2 * leak * np.cos(X * 0.05 + t * 1.6))
    img = over(img, col('f2b8a0'), leak * 0.16)
    img = mix(img, img * col('ffb090') * 1.15, 0.25 * sw)
    return vignette(img, 0.55)
