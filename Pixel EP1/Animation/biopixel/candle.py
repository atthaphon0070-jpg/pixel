"""External world: fingertip + candle flame (opening & closing composition).

All environmental animation is driven by functions that are exactly periodic
over the full film length T_LOOP, so the last frame flows into the first.
"""
import numpy as np
from .core import *

T_LOOP = 75.6
TAU = 2 * np.pi


def per(t, k, ph=0.0):
    return np.sin(TAU * k * t / T_LOOP + ph)


# ---------------------------------------------------------------- palettes
BG = ramp('#090605', '#100a08', '#170f0b', '#21150e', '#2d1c11', '#3c2514', '#4e3017')
SKIN = ramp('#170c0a', '#2c1610', '#4a2519', '#6c3826', '#925036', '#b86b48', '#d88c62', '#eeae80', '#fbd0a4')
NAIL = ramp('#241310', '#4a2c22', '#74463a', '#9c6656', '#c48a76', '#e4b4a0', '#f6d6c4')
WAX = ramp('#1e130e', '#36231a', '#5a3b28', '#85593a', '#b07e52', '#d4a774', '#ecca98', '#fbe6c0')
TABLE = ramp('#070504', '#0e0907', '#160e0a', '#20140d', '#2c1b10', '#3a2413')
FLAME = ramp('#7a1d06', '#b8380c', '#e8650f', '#f99a1c', '#fcc444', '#fde58a', '#fff6d6')
AMBER = hexc('#ffb347')
CRIMSON = hexc('#b3261e')

FLAME_BASE = np.array([180.0, 463.0])
REST_TIP = np.array([201.0, 318.0])
TOUCH_TIP = np.array([186.0, 404.0])
BURN_OFF = None
AX = np.array([0.40, -1.0]) / np.hypot(0.40, 1.0)          # up the finger
P1 = np.array([-AX[1], AX[0]])                              # pad side (right/down)
FR = 33.0                                                   # finger radius

_prng = np.random.default_rng(42)
N_P = 46
P_X = _prng.uniform(0, 360, N_P)
P_Y = _prng.uniform(0, 720, N_P)
P_M = _prng.integers(1, 4, N_P)          # integer loops per film -> periodic
P_K = _prng.integers(20, 60, N_P)
P_PH = _prng.uniform(0, TAU, N_P)
P_LAYER = _prng.choice([0.6, 1.0, 1.0, 1.0, 1.6], N_P)
BOKEH = [(40, 120, 16, 0.55), (300, 90, 22, 0.4), (86, 260, 10, 0.5), (318, 300, 13, 0.45),
         (30, 430, 20, 0.35), (330, 470, 15, 0.4), (250, 40, 9, 0.5), (120, 30, 12, 0.35)]


def flame_params(t, touch=0.0):
    flick = 1 + 0.06 * per(t, 173, 0) + 0.04 * per(t, 311, 1) + 0.025 * per(t, 523, 2)
    sway = 1.1 * per(t, 97, .3) + 0.6 * per(t, 229, 1.1) + 0.35 * per(t, 457, 2)
    sway += touch * 5.0
    hf = 70 * flick * (1 - 0.08 * touch)
    return flick, sway, hf


def finger_geom(X, Y, tip):
    ctip = tip + AX * FR * 0.95
    rx, ry = X - ctip[0], Y - ctip[1]
    u = rx * AX[0] + ry * AX[1]
    w = rx * P1[0] + ry * P1[1]
    r = FR * (1 + 0.035 * np.clip(u, 0, None) / FR)
    cap = u < 0
    q_cap = (u / (FR * 1.02)) ** 2 + (w / FR) ** 2
    q_sh = (w / r) ** 2
    q = np.where(cap, q_cap, q_sh)
    inside = q < 1
    nz = np.sqrt(np.clip(1 - q, 0, 1))
    nu = np.where(cap, u / (FR * 1.02), 0)
    nw = np.where(cap, w / FR, w / r)
    nx = nu * AX[0] + nw * P1[0]
    ny = nu * AX[1] + nw * P1[1]
    return inside, nx, ny, nz, u, w, r


def render(t, cam, tip, burn=0.0, touch=0.0, extra_light=1.0):
    """Returns (img HxWx3 float, glow_points list). """
    img = np.zeros((H, W, 3), F32)
    flick, sway, hf = flame_params(t, touch)
    fl_scr = cam.screen(FLAME_BASE[0], FLAME_BASE[1] - hf * 0.42)
    light = flick * extra_light

    # --- background (parallax 0.35)
    bx, by = cam.world(par=0.35)
    fx_b, fy_b = FLAME_BASE[0], FLAME_BASE[1] - 30
    d = np.sqrt((bx - fx_b) ** 2 * 0.8 + (by - fy_b) ** 2)
    v = 0.12 + 0.75 * np.exp(-d / 170.0) * light + 0.08 * fbm(bx * 0.01, by * 0.01 + 3, 3, 1)
    v += 0.05 * (1 - by / 640.0)
    img[:] = dith(v, BG, BAYER)
    for (x, y, r, a) in BOKEH:
        px, py = cam.screen_par(x, y, 0.35)
        rr = r * cam.z ** 0.35
        tw = 0.8 + 0.2 * per(t, 7 + int(r), x)
        blob(img, px, py, rr, hexc('#c27a2c') * 0.55, a * 0.5 * tw, soft=rr * 0.25)

    X, Y = cam.world()

    # --- table
    tab = Y > 584
    if tab.any():
        g = fbm(X[tab] * 0.02, Y[tab] * 0.25, 3, 2)
        refl = np.exp(-np.abs(X[tab] - 180) / 26) * np.exp(-(Y[tab] - 584) / 40) * light
        tv = 0.18 + 0.3 * g + 0.75 * refl + 0.25 * np.exp(-np.hypot(X[tab] - 180, (Y[tab] - 612) * 3) / 90)
        img[tab] = dith(tv, TABLE, BAYER[tab])

    # --- candle body
    hw = 38.0
    top = 470.0
    rel = (X - 180) / hw
    drip = np.zeros_like(X)
    for (dx, ln, wd) in ((-29, 26, 5.5), (-12, 13, 4.5), (24, 34, 6), (33, 9, 4)):
        e = np.clip(1 - ((X - 180 - dx) / wd) ** 2, 0, 1)
        drip = np.maximum(drip, np.sqrt(e) * ln)
    body = (np.abs(rel) < 1) & (Y > top + 7 * np.sqrt(np.clip(1 - rel ** 2, 0, 1)) - 0.0) & (Y < 612 + 7 * np.sqrt(np.clip(1 - rel ** 2, 0, 1)))
    topcap = (np.abs(rel) < 1) & ((Y - top) ** 2 / 49 + rel ** 2 < 1)
    dripm = (np.abs(rel) < 1.06) & (Y > top - 2) & (Y < top + 7 * np.sqrt(np.clip(1 - rel ** 2, 0, 1)) + drip + 3) & (drip > 0.5)
    cm = body | topcap | dripm
    if cm.any():
        r_ = np.clip(rel[cm], -1, 1)
        nzc = np.sqrt(np.clip(1 - r_ ** 2, 0, 1))
        dy = np.clip(Y[cm] - top, 0, None)
        lit = (0.25 + 0.75 * nzc) * np.exp(-dy / 85.0) * light
        sss = np.exp(-dy / 22.0) * 0.55 * light
        cv = 0.06 + 0.8 * lit + sss + 0.05 * fbm(X[cm] * 0.08, Y[cm] * 0.03, 2, 4)
        rim = topcap[cm]
        cv = np.where(rim, 0.82 + 0.15 * light - 0.25 * np.abs(r_), cv)
        dr = dripm[cm] & ~topcap[cm]
        cv = np.where(dr, cv + 0.12, cv)
        img[cm] = dith(cv, WAX, BAYER[cm])
        # melt pool
        pool = topcap & ((Y - top - 1) ** 2 / 20 + ((X - 180) / 30) ** 2 < 1)
        if pool.any():
            img[pool] = dith(0.88 + 0.1 * per(t, 41) * np.ones(pool.sum(), F32), WAX, BAYER[pool])

    # --- wick
    wk = (np.abs(X - 180.5 - (463 - Y) * 0.08) < 1.3) & (Y > 452) & (Y < 470)
    img[wk] = hexc('#140b08')
    wt = (np.abs(X - 181.5) < 1.6) & (np.abs(Y - 453.5) < 1.6)
    img[wt] = hexc('#ff7a2a')

    # --- finger
    inside, nx, ny, nz, u, w, r = finger_geom(X, Y, tip)
    if inside.any():
        m = inside
        Xm, Ym = X[m], Y[m]
        nzm = nz[m]
        pz = nzm * FR * 0.8
        lx = FLAME_BASE[0] - Xm
        ly = (FLAME_BASE[1] - 30) - Ym
        lz = 30 - pz
        ln = np.sqrt(lx * lx + ly * ly + lz * lz) + 1e-6
        diff = np.clip((nx[m] * lx + ny[m] * ly + nzm * lz) / ln, 0, 1)
        dist = np.sqrt(lx * lx + ly * ly)
        inten = light * 1.25 / (1 + (dist / 190.0) ** 2)
        shade = 0.10 + 0.85 * diff * inten + 0.12 * nzm + 0.10 * (diff ** 3) * inten
        sss = (1 - nzm) ** 1.4 * inten * 0.45
        # skin micro texture (stable in world space -> holds detail at macro zoom)
        tex = fbm(Xm * 0.35, Ym * 0.35, 4, 0) - 0.5
        shade += tex * 0.06
        # fingerprint ridges (become visible as camera pushes in)
        ridge_vis = sstep(1.8, 5.0, cam.z)
        if ridge_vis > 0:
            wc = tip + AX * FR * 0.9 + P1 * FR * 0.35
            rd = np.sqrt((Xm - wc[0]) ** 2 + ((Ym - wc[1]) * 1.25) ** 2)
            ph = rd / 2.3 + 2.2 * fbm(Xm * 0.08, Ym * 0.08, 2, 5)
            ridges = np.cos(ph * TAU)
            pad = smoothstep(-0.3, 0.4, w[m] / FR)
            shade += ridges * 0.11 * ridge_vis * (0.4 + 0.6 * pad)
            pores = (vnoise(Xm * 1.3, Ym * 1.3, 4) > 0.86) & (ridges > 0.6)
            shade = np.where(pores & (ridge_vis > 0.5), shade - 0.08, shade)
        # knuckle creases
        uu = u[m]
        crease = np.exp(-((uu - 2.45 * FR + 2.5 * np.sin(w[m] / 9)) / 1.3) ** 2) + \
            0.7 * np.exp(-((uu - 2.75 * FR + 2.0 * np.sin(w[m] / 7 + 1)) / 1.1) ** 2)
        shade -= crease * 0.12
        col = dith(shade, SKIN, BAYER[m])
        col = col + sss[:, None] * hexc('#c2301c') * 0.5
        # nail on the back (upper-left) edge
        wn = w[m] / np.where(uu < 0, FR, r[m])
        nail = (wn < -0.58) & (uu > -0.55 * FR) & (uu < 1.45 * FR)
        if nail.any():
            nv = shade[nail] * 1.0 + 0.06
            hl = np.exp(-((wn[nail] + 0.78) / 0.05) ** 2) * 0.12 * np.clip(inten[nail] * 3, 0, 1)
            free = uu[nail] < -0.42 * FR
            nv = nv + hl + np.where(free, 0.08, 0)
            col[nail] = dith(nv, NAIL, BAYER[m][nail])
            cut = np.abs(uu[nail] - 1.4 * FR) < 1.2
            col[nail] = np.where(cut[:, None], col[nail] * 0.6, col[nail])
        # burn mark (localised redness at contact point)
        if burn > 0:
            cp = tip + AX * 9.0 + P1 * 3.0
            g = np.exp(-((Xm - cp[0]) ** 2 + (Ym - cp[1]) ** 2) / (2 * 10.0 ** 2))
            core = np.exp(-((Xm - cp[0]) ** 2 + (Ym - cp[1]) ** 2) / (2 * 4.0 ** 2))
            a = np.clip(g * burn * 0.75, 0, 1)
            red = dith(np.clip(shade * 0.9 + 0.1, 0, 1), ramp('#2a0606', '#5a0f0c', '#8e1c14', '#bb3420', '#d85a34', '#ef8a5a'), BAYER[m])
            col = col * (1 - a[:, None]) + red * a[:, None]
            col += (core * burn * 0.12)[:, None] * hexc('#ffd0a0')
        img[m] = col

    # --- flame (drawn over; touches the finger tip briefly)
    fx0, fy0 = FLAME_BASE
    fy = (fy0 - Y) / hf
    reg = (fy > -0.2) & (fy < 1.15) & (np.abs(X - fx0) < 30)
    if reg.any():
        Xr, Yr, fyr = X[reg], Y[reg], fy[reg]
        scroll = t * 256 * 3 / T_LOOP
        nn = vnoise(Xr * 0.16, Yr * 0.10 + scroll, 2) - 0.5
        nn2 = vnoise(Xr * 0.33, Yr * 0.22 + scroll * 2, 3) - 0.5
        xc = fx0 + sway * np.clip(fyr, 0, 1) ** 2 * 3.0 + nn * 6 * np.clip(fyr, 0, 1) ** 1.5
        a_ = 0.24
        wm = 12.5 * (1 + 0.04 * per(t, 263, .7))
        hw_lo = wm * np.sqrt(np.clip(1 - ((fyr - a_) / (a_ + 0.09)) ** 2, 0, 1))
        hw_hi = wm * np.clip((1 - fyr) / (1 - a_), 0, 1) ** 0.85
        hwf = np.where(fyr < a_, hw_lo, hw_hi) * (1 + nn2 * 0.25)
        q = np.abs(Xr - xc) / np.maximum(hwf, 1e-3)
        fin = q < 1
        core = (1 - q) * (1 - 0.55 * np.clip(fyr, 0, 1)) + 0.25 * (1 - np.clip(fyr, 0, 1))
        fv = np.clip(0.18 + core * 0.95 + nn * 0.15, 0, 1)
        fc = dith(fv, FLAME, BAYER[reg])
        blue = np.clip(0.35 - fyr * 2.2, 0, 1) * np.clip(q * 1.4 - 0.2, 0, 1)
        fc = fc * (1 - blue[:, None]) + blue[:, None] * hexc('#3f5fd8') * 0.9
        cur = img[reg]
        cur[fin] = fc[fin]
        # soft outer halo (subtle)
        halo = np.clip(1.5 - q, 0, 1) * (~fin) * np.clip(1.1 - fyr, 0, 1)
        cur += (halo * 0.18)[:, None] * hexc('#ff8a2a')
        img[reg] = cur

    # --- floating dust particles (periodic)
    for i in range(N_P):
        par = P_LAYER[i]
        y = (P_Y[i] - P_M[i] * 720 * t / T_LOOP) % 720 - 40
        x = P_X[i] + 8 * per(t, P_K[i] * 0.2 // 1 + 1, P_PH[i])
        sx, sy = cam.screen_par(x, y, par)
        if not (-20 < sx < W + 20 and -20 < sy < H + 20):
            continue
        dd = np.hypot(x - 180, y - 430)
        b = np.clip(1.4 * np.exp(-dd / 160) * light, 0.05, 1)
        tw = 0.65 + 0.35 * per(t, P_K[i], P_PH[i])
        if par > 1.2:
            rr = 3.5 * cam.z ** 0.5
            blob(img, sx, sy, rr, hexc('#ffb866'), 0.22 * b * tw, soft=rr * 0.6, mode='add')
        elif par < 1:
            blob(img, sx, sy, 0.9, hexc('#d08a40') * b * tw, 0.5, mode='add')
        else:
            rr = 0.8 if i % 3 else 1.3
            blob(img, sx, sy, rr * max(1, cam.z ** 0.3), hexc('#ffcf8a') * b * tw, 0.8, mode='add')

    glows = [(fl_scr[0], fl_scr[1], 38 * cam.z ** 0.6, hexc('#ff9a3c'), 0.55 * flick),
             (fl_scr[0], fl_scr[1] + 10 * cam.z, 14 * cam.z ** 0.7, hexc('#ffd890'), 0.5 * flick)]
    return img, glows



def burn_center(tip):
    return tip + AX * 9.0 + P1 * 3.0
