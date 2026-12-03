"""Nervous-system world: pain signal -> spinal cord (reflex) -> brain.

Side view (face to the left). The fingertip & flame are shown in a circular
inset rendered live from the candle world so the reflex reads clearly.
"""
import numpy as np
from .core import *
from . import candle

TAU = 2 * np.pi
BGN = ramp('#07040a', '#0d0712', '#140a1a', '#1c0e22', '#26122a', '#311733')
BRAIN = ramp('#1e0c20', '#341434', '#4e1e48', '#6c2c5e', '#8e4076', '#b25a8c', '#d27ea4', '#ecaac0')
CORD = ramp('#24121e', '#3e1e30', '#5e3046', '#82485e', '#a86478', '#c88896', '#e4b0b4')
BONE = ramp('#120c10', '#1e161a', '#2c2226', '#3c3032', '#4e4040', '#62524e')
C_AMB = hexc('#ffb54a')
C_TEAL = hexc('#7fe0cc')

CORD_X = 140.0
INSET = (284.0, 372.0, 58.0)


def cord_x(y):
    return CORD_X + 3 * np.sin(y / 90.0)


SENS = bezier((INSET[0] - INSET[2] + 2, 382), (205, 384), (190, 346), (cord_x(352) + 10, 352), 40)
MOTOR = bezier((cord_x(394) + 10, 394), (185, 400), (205, 412), (INSET[0] - INSET[2] + 4, 404), 40)
INTER = bezier((cord_x(352) + 6, 352), (cord_x(360) - 4, 362), (cord_x(384) - 4, 384), (cord_x(394) + 6, 394), 20)
ASC = np.concatenate([
    np.stack([cord_x(np.linspace(352, 262, 30)) - 2, np.linspace(352, 262, 30)], 1),
    bezier((cord_x(262) - 2, 262), (150, 220), (160, 190), (162, 160), 20)[1:],
    bezier((162, 160), (164, 130), (172, 110), (182, 88), 16)[1:]])
CORTEX = (182.0, 88.0)
DRG = (196.0, 360.0)

_r = np.random.default_rng(9)
NPART = 40
PX = _r.uniform(0, 360, NPART)
PY = _r.uniform(0, 640, NPART)
PPH = _r.uniform(0, TAU, NPART)


def _brain_layers(X, Y, t, img, glow_amt):
    # cerebrum (side view, frontal lobe left)
    bx, by = 150.0, 150.0
    ex = (X - bx) / 116.0
    ey = (Y - by) / np.where(Y > by, 70.0, 86.0)
    q = np.abs(ex) ** 2.2 + np.abs(ey) ** 2.0
    temporal = ((X - 122) / 62.0) ** 2 + ((Y - 196) / 30.0) ** 2
    cere = (q < 1) | (temporal < 1)
    if cere.any():
        Xc, Yc = X[cere], Y[cere]
        n = fbm(Xc * 0.024, Yc * 0.024, 3, 2)
        val = np.sin(n * TAU * 6.0 + Xc * 0.05 + Yc * 0.02)
        nz = np.sqrt(np.clip(1 - np.minimum(q[cere], 1), 0, 1))
        v = 0.22 + 0.42 * nz + 0.22 * (val + 1) * 0.5 - 0.10 * (Yc - by) / 90 - 0.06 * (Xc - bx) / 120
        sul = val < -0.86
        v = np.where(sul, v - 0.30, v)
        folds = (val + 1) * 0.5
        col = dith(v, BRAIN, BAYER[cere])
        if glow_amt > 0:
            d = np.hypot(Xc - CORTEX[0], Yc - CORTEX[1])
            g = glow_amt * np.exp(-d / 34.0) * (0.75 + 0.25 * np.sin(t * 6))
            col += g[:, None] * C_AMB * 0.9 * (~sul)[:, None] + g[:, None] * C_AMB * 0.4
        img[cere] = col
    # cerebellum
    cb = (((X - 205) / 44.0) ** 2 + ((Y - 222) / 26.0) ** 2 < 1) & ~cere
    if cb.any():
        Xc, Yc = X[cb], Y[cb]
        q2 = ((Xc - 205) / 44.0) ** 2 + ((Yc - 222) / 26.0) ** 2
        fol = np.abs(np.sin(Yc * 0.75 + 6 * fbm(Xc * 0.04, Yc * 0.04, 2, 3)))
        v = 0.2 + 0.4 * np.sqrt(1 - q2) + 0.15 * fol
        v = np.where(fol < 0.2, v - 0.2, v)
        img[cb] = dith(v, BRAIN, BAYER[cb]) * np.array([0.92, 0.9, 1.0], F32)
    # brainstem
    d, tt = seg_dist(X, Y, 172, 196, cord_x(262), 262)
    bs = (d < 12 - tt * 2) & ~cere & ~cb
    if bs.any():
        v = 0.3 + 0.4 * np.sqrt(np.clip(1 - (d[bs] / 12) ** 2, 0, 1))
        img[bs] = dith(v, CORD, BAYER[bs])


def render(t, cam, S):
    img = np.zeros((H, W, 3), F32)
    X, Y = cam.world()
    # background fog with depth
    bx, by = cam.world(par=0.4)
    v = 0.25 + 0.3 * fbm(bx * 0.006 + t * 0.02, by * 0.006, 3, 4) + 0.2 * np.exp(-np.hypot(bx - 160, by - 260) / 260)
    img[:] = dith(v, BGN, BAYER)
    # faint body silhouette (back of head, neck, back)
    sil = np.abs(X - (210 + 40 * np.exp(-((Y - 150) / 120) ** 2) + 0.02 * (Y - 300))) < 1.2
    img[sil & (Y > 40)] += 0.05 * hexc('#c070a0')
    # vertebral column (behind the cord): bodies anterior, spinous processes posterior
    for k in range(12):
        y0 = 268 + k * 42
        cx = cord_x(y0 + 17)
        bq = ((X - (cx - 33)) / 17.0) ** 4 + ((Y - (y0 + 17)) / 16.0) ** 4
        body = bq < 1
        disc = (np.abs(X - (cx - 33)) < 15) & (np.abs(Y - (y0 + 38)) < 3.0)
        sq = ((X - (cx + 26)) / 9.0) ** 2 + ((Y - (y0 + 16)) / 12.0) ** 2
        spin = sq < 1
        if body.any():
            sh = 0.55 + 0.3 * np.sqrt(np.clip(1 - bq[body], 0, 1)) + 0.15 * fbm(X[body] * 0.1, Y[body] * 0.1, 2, k % 5)
            img[body] = img[body] * 0.45 + 0.55 * dith(sh, BONE, BAYER[body])
        if spin.any():
            sh = 0.4 + 0.35 * np.sqrt(np.clip(1 - sq[spin], 0, 1))
            img[spin] = img[spin] * 0.55 + 0.45 * dith(sh, BONE, BAYER[spin])
        if disc.any():
            img[disc] = img[disc] * 0.4 + 0.6 * dith(0.5 * np.ones(disc.sum(), F32), ramp('#14202a', '#1c2e38', '#284048', '#365458'), BAYER[disc])
    # spinal cord
    cxv = cord_x(Y)
    hw = 11.0 - 2.0 * smoothstep(300, 255, Y)
    cm = (np.abs(X - cxv) < hw) & (Y > 252)
    if cm.any():
        u = (X[cm] - cxv[cm]) / hw[cm]
        nz = np.sqrt(np.clip(1 - u ** 2, 0, 1))
        gray = np.abs(u) < 0.32 + 0.12 * np.sin(Y[cm] * 0.3)
        v = 0.22 + 0.55 * nz - 0.15 * gray + 0.06 * fbm(X[cm] * 0.2, Y[cm] * 0.05, 2, 1)
        img[cm] = dith(v, CORD, BAYER[cm])
    _brain_layers(X, Y, t, img, S['brain_glow'])
    # dorsal root ganglion
    dg = ((X - DRG[0]) / 9.0) ** 2 + ((Y - DRG[1]) / 6.0) ** 2 < 1
    if dg.any():
        img[dg] = dith(0.55 + 0.2 * np.ones(dg.sum(), F32), CORD, BAYER[dg])

    # nerve paths (screen space) with pulses
    def path_scr(pts):
        sx, sy = cam.screen(pts[:, 0], pts[:, 1])
        return np.stack([sx, sy], 1)
    w = max(0.8, 1.2 * cam.z)
    polyline(img, path_scr(SENS), w, hexc('#9c8052'), 0.9)
    polyline(img, path_scr(MOTOR), w, hexc('#6a9c90'), 0.9)
    polyline(img, path_scr(INTER), w * 0.8, hexc('#b89060'), 0.6 * S['arc_vis'])
    polyline(img, path_scr(ASC), w * 0.8, hexc('#c09060'), 0.35 + 0.4 * S['asc_vis'])
    if S['arc_glow'] > 0:
        for P_, c in ((SENS, C_AMB), (INTER, C_AMB), (MOTOR, C_TEAL)):
            polyline(img, path_scr(P_), w * 2.5, c, 0.18 * S['arc_glow'], mode='add', soft=2)
    for (path, s, amp, col) in S['pulses']:
        if amp <= 0 or s < 0 or s > 1.0:
            continue
        for k in range(7):
            p = path_point(path, s - k * 0.025)
            if s - k * 0.025 < 0:
                break
            sx, sy = cam.screen(p[0], p[1])
            a = amp * (1 - k / 7.0)
            blob(img, sx, sy, (2.6 - k * 0.25) * cam.z, col, a * 0.9, mode='add', soft=1.0)
        p = path_point(path, s)
        sx, sy = cam.screen(p[0], p[1])
        glow(img, sx, sy, 9 * cam.z, col, 0.6 * amp)
    # alarm rings from the cortex
    for (r0, a) in S['rings']:
        sx, sy = cam.screen(*CORTEX)
        rr = r0 * cam.z
        reg = region(sx, sy, rr + 3)
        if reg is None:
            continue
        x0, x1, y0, y1, xx, yy = reg
        d = np.abs(np.hypot(xx - sx, yy - sy) - rr)
        img[y0:y1, x0:x1] += (np.clip(1 - d / 1.6, 0, 1) * a)[..., None] * C_AMB * 0.7
    # drifting particles
    for i in range(NPART):
        x = PX[i] + 6 * np.sin(t * 0.3 + PPH[i])
        y = (PY[i] - t * 9) % 680 - 20
        sx, sy = cam.screen_par(x, y, 0.7)
        blob(img, sx, sy, 0.9, hexc('#c08ab0') * (0.4 + 0.3 * np.sin(t + PPH[i])), 0.6, mode='add')

    # circular inset: live fingertip + flame
    if S['inset'] > 0:
        ix, iy, ir = INSET
        sx, sy = cam.screen(ix, iy)
        R = ir * cam.z
        icam = Cam(188, 392, 0.46 * cam.z, sx, sy)
        sub, _ = candle.render(t, icam, S['inset_tip'], burn=S['inset_burn'], touch=S['inset_touch'])
        d = np.hypot(XS - sx, YS - sy)
        m = d < R
        a = S['inset']
        mm = m & dissolve_mask(a * 1.05, 7.0) if a < 1 else m
        img[mm] = sub[mm]
        ring = np.abs(d - R) < 1.0
        img[ring] = img[ring] * (1 - 0.8 * a) + 0.8 * a * hexc('#e8b070')
        sh = (d > R + 1) & (d < R + 6)
        img[sh] *= 1 - 0.35 * a
        glow(img, sx + 0.0 * R, sy + 0.0 * R, 6 * cam.z, hexc('#ff9a3c'), 0.0)
    return img


def path_screen_point(cam, path, s):
    p = path_point(path, s)
    return cam.screen(p[0], p[1])
