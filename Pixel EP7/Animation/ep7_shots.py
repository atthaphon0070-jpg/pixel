"""Pixel EP7 - Why Does Spicy Food Feel Like Fire?  Shot definitions.

render(t) -> (base_rgb_lowres, glow_lowres, labels)
"""
import numpy as np
from bp_engine import *
from bp_human import *
from bp_bio import *
import timeline as TL

TOTAL = TL.TOTAL


# ============================================================ helpers ====
def shake(t, t0, amp, dur=0.45, seed=1):
    if t < t0 or t > t0 + dur:
        return 0.0, 0.0, 0.0
    k = 1 - (t - t0) / dur
    k = k * k
    return (amp * k * np.sin((t - t0) * 61 + seed), amp * k * np.sin((t - t0) * 47 + 2 * seed) * 0.8,
            0.012 * amp / 6 * k * np.sin((t - t0) * 37))


def speed_lines(c, t, amount, seed=0, col=(1, 1, 1), cx=0.0, cy=0.0):
    if amount <= 0.01:
        return
    cam = c.cam
    c.cam = Camera(0, 0, 1.0)
    r = np.random.default_rng(seed + int(t * 15))
    for i in range(int(26 * amount)):
        a = r.uniform(0, 2 * np.pi)
        r0 = r.uniform(150, 230)
        L = r.uniform(40, 140) * amount
        x0, y0 = cx + np.cos(a) * r0 * 0.75, cy + np.sin(a) * r0 * 1.35
        x1, y1 = cx + np.cos(a) * (r0 + L) * 0.75, cy + np.sin(a) * (r0 + L) * 1.35
        c.flat(lambda X, Y: sd_capsule(X, Y, x0, y0, x1, y1, 0.5, 1.4), (min(x0, x1) - 3, min(y0, y1) - 3, max(x0, x1) + 3, max(y0, y1) + 3),
               np.asarray(col, np.float32), 0.75)
    c.cam = cam


def burst(c, t, t0, x, y, n=14, seed=0, cols=None, spread=90, life=0.7, grav=160, size=2.5):
    dt = t - t0
    if dt < 0 or dt > life:
        return
    r = np.random.default_rng(seed)
    cols = cols or [hexc("#ffcf5a"), hexc("#ff7a2a"), hexc("#e0261f")]
    for i in range(n):
        a = r.uniform(0, 2 * np.pi)
        v = r.uniform(0.4, 1.0) * spread * 2.2
        px = x + np.cos(a) * v * dt
        py = y + np.sin(a) * v * dt + 0.5 * grav * dt * dt
        sz = size * (1 - dt / life) + 0.6
        col = cols[i % len(cols)]
        c.flat(lambda X, Y, px=px, py=py, sz=sz: sd_box(X, Y, px, py, sz, sz), (px - sz - 1, py - sz - 1, px + sz + 1, py + sz + 1), col)


def heat_haze(img, t, amp=1.5, y0=0, y1=H):
    out = img.copy()
    for yy in range(y0, y1):
        s = int(round(amp * np.sin(yy * 0.13 + t * 9)))
        if s:
            out[yy] = np.roll(img[yy], s, axis=0)
    return out


def grade_hot(k):
    def g(img):
        return np.clip(img * (1 + np.array([0.12, -0.02, -0.12]) * k), 0, 1)
    return g


def grade_cool(k):
    def g(img):
        return np.clip(img * (1 + np.array([-0.06, 0.03, 0.06]) * k) + np.array([0.0, 0.01, 0.02]) * k, 0, 1)
    return g


def label(labels, text, x, y, a, size=1.0, color=(255, 255, 255), accent=(255, 140, 60)):
    if a > 0.02:
        labels.append(dict(text=text, x=x, y=y, a=float(clamp(a)), size=size, color=color, accent=accent))


def fade_in_out(t, a, b, f=0.25):
    return float(clamp((t - a) / f) * clamp((b - t) / f))


# ------------------------------------------------------ hand choreography
CHILI_TIP_LOCAL = np.array(chili_pts()[12])     # point near tip that meets the lips


def pinch_for(tip, ang, sc):
    c_, s_ = np.cos(ang), np.sin(ang)
    lx, ly = CHILI_TIP_LOCAL * sc
    return tip[0] - (c_ * lx - s_ * ly), tip[1] - (s_ * lx + c_ * ly)


MOUTH_C = (0.0, 58.0)
SHOW = (122.0, 122.0, 1.45, 0.8)        # pinch x, y, angle, scale (hesitant display)
BITE_ANG, BITE_SC = 0.16, 0.8
BITE_P = pinch_for((MOUTH_C[0] + 6, MOUTH_C[1] + 2), BITE_ANG, BITE_SC)
CAM_A = (8.0, -4.0, 1.3)


def hand_A(t):
    """Opening hand path. t in [-1.2, 3]; negative t is the loop lead-in."""
    if t < 0.86:
        u = ease_io((t + 1.0) / 1.86)
        ox = lerp(SHOW[0], BITE_P[0], u)
        oy = lerp(SHOW[1], BITE_P[1], u) + np.sin(u * np.pi) * 30
        ang = lerp(SHOW[2], BITE_ANG, u)
        sc = lerp(SHOW[3], BITE_SC, u)
        return ox, oy, ang, sc, 1.0
    # after the bite: hold briefly, then pull away (bitten)
    k = ease_out((t - 0.93) / 0.7) if t > 0.93 else 0.0
    ox = BITE_P[0] + 18 * k + 50 * ease_in((t - 1.2) / 0.8)
    oy = BITE_P[1] + 40 * k + 220 * ease_in((t - 1.2) / 0.8)
    frac = 1.0 if t < 0.93 else 0.74
    return ox, oy, BITE_ANG + 0.25 * k, BITE_SC, frac


def face_A(t):
    conf = face_state(t=t, smile=0.38, brow=0.25, look=(0.25, 0.2))
    if t < 0.86:
        conf["open"] = 0.42 * smooth((t - 0.30) / 0.45)
        conf["look"] = (0.45, 0.45)
        return conf
    st = conf
    st["open"] = 0.04
    st["look"] = (0.0, 0.05)
    if t < 2.15:
        ch = np.abs(np.sin((t - 0.95) * np.pi * 2.25))
        st["open"] = 0.03 + 0.14 * ch * smooth((t - 0.95) / 0.1)
        st["cheeks"] = 0.55 + 0.3 * ch
        st["smile"] = 0.3 * (1 - smooth((t - 1.6) / 0.4))
        st["brow"] = 0.25 + 0.2 * np.sin(t * 6)
        st["squint"] = 0.25
        return st
    # reaction at T_REACT
    k = smooth((t - TL.T_REACT + 0.06) / 0.12)
    st.update(wide=k, brow=k * 1.2, open=lerp(0.06, 0.62, ease_out((t - TL.T_REACT) / 0.22)), smile=-0.1 * k,
              flush=smooth((t - TL.T_REACT) / 0.5) * 0.85, sweat=smooth((t - TL.T_REACT - 0.15) / 0.5) * 0.8,
              cheeks=0.2 * (1 - k), look=(0, -0.1))
    return st


# =================================================================== SHOTS
def shot_face_open(t):
    """Scene 01: chili attack (t is local = global time, may be negative)."""
    sx, sy, sr = shake(t, TL.T_REACT, 7, 0.5)
    punch = back_out(seg(t, TL.T_REACT, TL.T_REACT + 0.18), 2.2) * 0.42 if t > TL.T_REACT else 0.0
    bite_bump = 0.06 * np.exp(-((t - TL.T_BITE) / 0.06) ** 2)
    cx, cy, z = CAM_A
    z = z * (1 + bite_bump) + punch
    cy = cy + 14 * (punch / 0.42)
    c = Canvas(Camera(cx + sx, cy + sy, z, sr))
    draw_background(c, t, heat=smooth((t - TL.T_REACT) / 0.6) * 0.6)
    st = face_A(t)
    draw_face(c, st)
    ox, oy, ang, sc, frac = hand_A(t)
    if oy < 420:
        draw_hand_chili(c, ox, oy, ang, sc, chili=frac, t=t)
    burst(c, t, TL.T_BITE + 0.02, MOUTH_C[0] + 20, MOUTH_C[1], n=12, seed=5, spread=60, life=0.55, size=2.2)
    burst(c, t, TL.T_REACT, 0, 70, n=26, seed=9, spread=200, life=0.6, grav=40, size=3,
          cols=[hexc("#fff0a0"), hexc("#ffb040"), hexc("#ff5a2a")])
    speed_lines(c, t, 1.0 - seg(t, TL.T_REACT, TL.T_REACT + 0.45) if t > TL.T_REACT else 0.0, seed=3)
    b, g = c.finish(bloom=0.5, vignette=0.4, grade=grade_hot(smooth((t - TL.T_REACT) / 0.4) * 0.8))
    return b, g, []


def shot_crash(t):
    """Crash zoom through the mouth onto the tongue surface."""
    u = seg(t, TL.T_ZOOM, TL.T_MICRO)
    st = face_A(t)
    st.update(open=0.78, wide=1, brow=1.2, flush=0.85, sweat=0.8, cheeks=0)
    hx, my, rx, ry = mouth_geom(st)
    e = ease_in(u)
    z = lerp(1.8, 9.0, e)
    cy = lerp(-6 + 14, my + ry * 0.5, smooth(u * 1.6))
    c = Canvas(Camera(0, cy, z, 0.05 * e))
    draw_background(c, t, heat=0.6)
    draw_face(c, st)
    speed_lines(c, t, 0.5 + 0.8 * u, seed=11, col=(1, 0.85, 0.7))
    b, g = c.finish(bloom=0.5, vignette=0.5, grade=grade_hot(0.8))
    if u > 0.62:   # punch through into the micro world
        k = smooth((u - 0.62) / 0.38)
        mb, mg, _ = shot_tongue(TL.T_MICRO, zoom_mul=lerp(0.45, 1.0, k))
        b = b * (1 - k) + mb * k
        g = (g if g is not None else 0) * (1 - k) + (mg if mg is not None else 0) * k
    return b, g, []


# ----------------------------------------------------------- micro world
CELL_ROW = [(-300 + i * 64 + (i % 2) * 8, 238 + (i % 3) * 6, 33 + (i % 4) * 2) for i in range(14)]
PAPILLAE = [(-330 + i * 120, 206, 1.15 - 0.1 * (i % 2)) for i in range(8)]


def caps_rain(t, t0, n=9, seed=4):
    """Positions of capsaicin molecules drifting down to the surface."""
    r = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x0 = r.uniform(-260, 260)
        sp = r.uniform(26, 44)
        ph = r.uniform(0, 1.5)
        y = -420 + (t - t0 + ph) * sp * 3.0
        y = min(y, 168 + r.uniform(-10, 10))
        out.append((x0 + np.sin(t * 0.8 + i) * 12, y, r.uniform(-0.6, 0.6) + 0.2 * np.sin(t + i), r.uniform(0.55, 0.8)))
    return out


def draw_tongue_world(c, t, heat=0.0, cells_expr=None, rain=None, hero=None, nerve_glow=0.0, calm=0.0,
                      milk=0.0, water=0.0, skip_cells=()):
    top = lerp(lerp(hexc("#4a1020"), hexc("#5a1408"), heat), hexc("#cfd8cc"), calm)
    bot = lerp(lerp(hexc("#16040a"), hexc("#2a0804"), heat), hexc("#5a8a88"), calm)
    c.vgrad(top, bot)
    # far parallax papillae (dark, soft)
    farcol = lerp(lerp(PAPILLA * 0.45, PAPILLA * 0.55 + np.array([0.08, 0.02, 0]), heat), CELL_CALM * 0.7, calm)
    c.flat(lambda X, Y: 196 - Y, (-900, 180, 900, 260), farcol[1])
    for i in range(14):
        draw_fungiform(c, -560 + i * 85 + 40, 200 + (i % 2) * 6, 0.62, t, rmp=farcol, sway=2 * np.sin(t + i))
    # saliva film + drifting bubbles
    r = np.random.default_rng(2)
    for i in range(18):
        bx = r.uniform(-360, 360) + np.sin(t * 0.7 + i) * 10
        by = r.uniform(-420, 180) - (t * 12 + i * 30) % 120
        br = r.uniform(2, 6)
        c.flat(lambda X, Y, bx=bx, by=by, br=br: sd_ring(X, Y, bx, by, br, 0.6), (bx - br - 2, by - br - 2, bx + br + 2, by + br + 2),
               lerp(SALIVA, hexc("#ffffff"), calm), 0.55)
    # deep tissue + nerve endings below the epithelium
    tis = lerp(lerp(TISSUE, TISSUE * 1.1 + np.array([0.1, 0.03, 0]), heat), CELL_CALM, calm)
    c.shape(lambda X, Y: 205 - Y + 6 * np.sin(X * 0.03), (-700, 190, 700, 900), tis, depth=40, outline=False)
    pul = []
    for k in range(3):
        u = ((t * 0.9 + k / 3) % 1.0)
        pul.append((u, nerve_glow))
    for j, xb in enumerate((-230, -40, 170, 360)):
        pts = branch_pts(xb - 60, 720, xb + 10, 300, 50 * (-1) ** j)
        draw_nerve(c, pts, 6, t, pulses=[(1 - p[0], p[1]) for p in pul])
        for (dx, dy) in ((-34, 260), (40, 270)):
            draw_nerve(c, branch_pts(xb + 4, 330, xb + dx, dy, 10), 3.2, t, pulses=[(1 - (t * 1.4 + j * .3) % 1, nerve_glow)])
    # papillae
    pcol = lerp(lerp(PAPILLA, PAPILLA * 1.05 + np.array([0.1, 0.04, 0]), heat), CELL_CALM, calm)
    for i, (x, y, s) in enumerate(PAPILLAE):
        draw_fungiform(c, x, y, s, t, rmp=pcol, sway=3 * np.sin(t * 1.1 + i))
    for i in range(16):
        x = -340 + i * 46 + 23
        draw_filiform(c, x, 214, 0.9, rmp=pcol, lean=6 * np.sin(t + i))
    # capsaicin
    if rain:
        for i, (x, y, a, s) in enumerate(rain):
            draw_capsaicin(c, x, y, s, a, t, face=s > 0.7, mood=1, seed=i, glow=0.5)
    if hero:
        x, y, a, s = hero
        draw_capsaicin(c, x, y, s, a, t, face=True, mood=1, glow=0.8)
    # epithelial cell row
    ccol = lerp(CELL, CELL_CALM, calm)
    for i, (x, y, r_) in enumerate(CELL_ROW):
        if i in skip_cells:
            continue
        e = cells_expr(i, x, y) if cells_expr else expr()
        if e is None:
            continue
        draw_cell(c, x, y, r_, e, t, seed=i, rmp=ccol)


def shot_tongue(t, zoom_mul=1.0):
    """Scene 02: meet capsaicin (4.25-12.45)."""
    lt = t - TL.T_MICRO
    # camera: high & wide -> track hero down to the surface -> dive below
    cy = lerp(-30, 125, ease_io(lt / 6.0))
    z = lerp(0.85, 1.15, ease_io(lt / 6.0))
    cx = 40 * np.sin(lt * 0.35)
    if t > 11.3:
        k = ease_in((t - 11.3) / 1.15)
        cy = lerp(cy, 330, k)
        z = lerp(z, 2.6, k)
        cx = lerp(cx, -40, k)
    c = Canvas(Camera(cx, cy, z * zoom_mul, 0.02 * np.sin(lt * 0.5)))
    rain = caps_rain(t, TL.T_MICRO, 10)
    # hero molecule
    hy = lerp(-230, 150, ease_io(lt / 6.2))
    hx = 30 + 30 * np.sin(lt * 0.9)
    hero = (hx, hy, -0.25 + 0.15 * np.sin(lt * 1.3), 1.25)
    if t > 10.6:
        k = ease_in((t - 10.6) / 1.6)
        hero = (lerp(hx, -40, k), lerp(hy, 250, k), hero[2], 1.25)

    def ce(i, x, y):
        ag = seg(t, 8.0, 8.4)
        e = expr(look=(0, -0.2))
        if ag > 0:
            dx = hero[0] - x
            dy = hero[1] - y
            n = np.hypot(dx, dy) + 1e-6
            e = expr(look=(dx / n, dy / n), worry=0.8 * ag, mouth_o=0.0)
        if t > 9.7 and i in (4, 5, 6, 7):     # nervous eye contact between neighbours
            k = 1 if (i % 2 == 0) else -1
            e = expr(look=(k * 1.0, 0.1), worry=1, sweat=0.7 if i == 5 else 0, wide=0.4)
        if t > 11.0 and i in (5, 6):
            e = expr(look=(0, -1), wide=1, mouth_o=0.8)
        return e
    draw_tongue_world(c, t, heat=0.0, cells_expr=ce, rain=rain, hero=hero, nerve_glow=0.15)
    # question marks over confused cells
    labels = []
    if 8.3 < t < 10.2:
        for i in (3, 8):
            x, y, r_ = CELL_ROW[i]
            sx, sy = c.cam.to_screen(x, y - r_ - 22 - 3 * np.sin(t * 6 + i))
            labels.append(dict(text="?", x=sx, y=sy, a=fade_in_out(t, 8.3, 10.2, 0.15), size=1.5, color=(255, 230, 120), accent=None))
    sx, sy = c.cam.to_screen(hero[0], hero[1] - 40)
    label(labels, "CAPSAICIN", sx, sy, fade_in_out(t, 5.35, 8.0))
    b, g = c.finish(bloom=0.6, vignette=0.4)
    return b, g, labels


# ---------------------------------------------------------- receptor ----
RECEPTORS = [(-185, 0), (0, 0), (190, 0), (380, 0), (-375, 0)]


def bind_time(i):
    return {1: TL.T_BIND, 0: 16.55, 2: 16.75, 3: 17.3, 4: 17.1}[i]


def draw_receptor_world(c, t, heat=0.0, calm=0.0, open_fn=None, caps_fn=None, ions=0.0, pulses=0.0,
                        flames=0.0, alarm=0.0, rings=(), cell_e=None, milk=0.0, cell_pos=None):
    top = lerp(lerp(hexc("#3a0c1c"), hexc("#5a1a08"), heat), hexc("#d8dccd"), calm)
    mid = lerp(lerp(hexc("#2a0812"), hexc("#3a0c04"), heat), hexc("#9fc4bc"), calm)
    c.vgrad(top, mid)
    # cytoplasm of the nerve ending (below membrane): amber tint
    cyto = lerp(lerp(hexc("#3d2208"), hexc("#6a3206"), heat), hexc("#6f9e98"), calm)
    c.flat(lambda X, Y: 10 - Y, (-700, 0, 700, 900), cyto)
    # axon interior pulses
    for k in range(6):
        u = (t * 1.3 + k / 6) % 1.0
        px = lerp(-450, 650, u)
        if pulses > 0.01:
            c.soft(lambda X, Y, px=px: sd_ellipse(X, Y, px, 80, 30, 18), (px - 80, 30, px + 80, 140), hexc("#ffb43a") * pulses, 1, feather=14, glow=True)
            c.flat(lambda X, Y, px=px: sd_ellipse(X, Y, px, 80, 8, 4), (px - 12, 74, px + 12, 86), hexc("#fff0b0"), pulses)
    # extracellular epithelial cells peeking from above
    if cell_e is not None:
        pos = cell_pos or [(x, -150 - 10 * (i % 2)) for i, x in enumerate((-300, -150, 150, 300, 450, -450))]
        for i, (x, y) in enumerate(pos):
            e = cell_e(i)
            if e is not None:
                draw_cell(c, x, y, 46, e, t, seed=i + 20, rmp=lerp(CELL, CELL_CALM, calm))
    skip = [(rx - 34, rx + 34) for rx, ry in RECEPTORS]
    draw_membrane(c, 0, -700, 700, t, 1.4, warm=heat * (1 - calm), skip=skip)
    for i, (rx, ry) in enumerate(RECEPTORS):
        o = open_fn(i) if open_fn else 0.0
        draw_trpv1(c, rx, ry, 1.35, opn=o, heat=heat * o, t=t, bound=o > 0.3 and calm < 0.5,
                   eyes=None)
    if caps_fn:
        for item in caps_fn():
            draw_capsaicin(c, *item[:4], t=t, face=item[3] > 0.7, mood=1, glow=0.6)
    if ions > 0.01:
        for i, (rx, ry) in enumerate(RECEPTORS):
            o = open_fn(i) if open_fn else 0
            if o < 0.4:
                continue
            for k in range(7):
                u = (t * 0.9 + k / 7 + i * 0.13) % 1.0
                iy = lerp(-95, 120, u)
                ix = rx + np.sin(u * 9 + k) * (4 if -40 < iy < 40 else 14)
                draw_ion(c, ix, iy, 1.25, "ca" if k % 2 else "na")
    for (x, y, r_, a) in rings:
        draw_shock_ring(c, x, y, r_, 2.5, hexc("#ffb040"), a)
    if flames > 0.01:
        for k in range(7):
            fx = -330 + k * 110 + 10 * np.sin(t * 2 + k)
            fy = -230 + 18 * np.sin(t * 3 + k * 2)
            draw_flame(c, fx, fy, 1.1 * flames + 0.2 * np.sin(t * 5 + k) * flames, t, seed=k, alpha=min(1, flames))
    if alarm > 0.01:
        draw_alarm(c, c.cam.cx, c.cam.cy - 640 / c.cam.zoom * 0.33, 1.4 / c.cam.zoom * 1.2, t, on=alarm)


def receptor_open(t):
    def f(i):
        tb = bind_time(i)
        return ease_out((t - tb - 0.05) / 0.4) if t > tb else 0.0
    return f


def receptor_caps(t):
    """Capsaicin molecules approaching and binding to TRPV1 pockets."""
    out = []
    for i, (rx, ry) in enumerate(RECEPTORS):
        tb = bind_time(i)
        sx, sy = rx - 150, -260
        px, py = rx - 52, 6       # vanilloid pocket, inside the membrane
        u = ease_io((t - (tb - 1.6)) / 1.6)
        x = lerp(sx, px, u) + 25 * np.sin(u * np.pi) * (1 if i % 2 else -1)
        y = lerp(sy, py, u)
        a = lerp(0.6, 0.0, u)
        s = 1.0 if i == 1 else 0.8
        if t > tb - 1.6:
            out.append((x, y, s, a))
    return out


def shot_receptor(t):
    """Scene 03: the false fire alarm (12.45-20.45)."""
    lt = t - TL.T_RECEPTOR
    labels = []
    # camera: close on central receptor -> pull back wide at alarm
    z = lerp(2.0, 1.75, ease_io(lt / 4))
    cx, cy = lerp(-40, 0, ease_io(lt / 2.0)), -30
    if t > TL.T_ALARM:
        k = ease_out((t - TL.T_ALARM) / 0.6)
        z = lerp(z, 0.82, k)
        cy = lerp(cy, -40, k)
    pz = 0.25 * np.exp(-((t - TL.T_BIND - 0.05) / 0.08) ** 2)
    sx, sy, sr = shake(t, TL.T_ALARM, 8, 0.6, 3)
    sx2, sy2, _ = shake(t, TL.T_BIND, 4, 0.35, 5)
    c = Canvas(Camera(cx + sx + sx2, cy + sy + sy2, z * (1 + pz), sr))
    heat = smooth((t - TL.T_BIND) / 1.5) * 0.6 + smooth((t - TL.T_ALARM) / 0.6) * 0.4
    rings = []
    for i in range(5):
        tb = bind_time(i)
        for k in range(3):
            tt = t - tb - k * 0.45
            if 0 < tt < 1.2:
                rings.append((RECEPTORS[i][0], 0, 30 + tt * 240, (1 - tt / 1.2) * 0.8))
    flames = smooth((t - TL.T_ALARM - 0.2) / 0.5)

    def cell_e(i):
        if t < TL.T_ALARM + 0.15:
            return expr(look=(0.3 * np.sin(t), 1), worry=0.3)
        if t < TL.T_ALARM + 0.55:     # double take
            return expr(look=(-1 if i % 2 else 1, 0.3), worry=0.2)
        return expr(look=(0, -1) if i % 2 else (0, 1), wide=1, mouth_o=1, sweat=0.8)
    draw_receptor_world(c, t, heat=heat, open_fn=receptor_open(t), caps_fn=lambda: receptor_caps(t),
                        ions=1.0 if t > TL.T_BIND + 0.3 else 0, pulses=smooth((t - TL.T_BIND - 0.6) / 1.0),
                        flames=flames, alarm=1.0 if t > TL.T_ALARM + 0.1 else 0, rings=rings, cell_e=cell_e)
    sx_, sy_ = c.cam.to_screen(0, -100)
    label(labels, "TRPV1", sx_ + 0, sy_ - 0, fade_in_out(t, 15.0, 17.6), size=1.3)
    label(labels, "HEAT RECEPTOR", sx_, sy_ + 34, fade_in_out(t, 15.4, 17.6), size=0.8)
    b, g = c.finish(bloom=0.7, vignette=0.4, grade=grade_hot(heat * 0.9))
    if flames > 0.1:
        b = heat_haze(b, t, 1.2 * flames, 0, 300)
    return b, g, labels


# ------------------------------------------------------------ neural ----
def shot_neural(t):
    """Scene 04a: tracking shot along the nerve (20.45-23.0)."""
    lt = t - TL.T_NEURAL
    v = 520
    cx = lt * v
    c = Canvas(Camera(cx, 0, 1.15, -0.04))
    c.vgrad(hexc("#2a0a14"), hexc("#120308"))
    # far fibres (parallax)
    cam = c.cam
    c.cam = Camera(cx * 0.45, 0, 0.8, -0.04)
    for j in range(5):
        y = -260 + j * 130
        pts = [(cx * 0.45 - 400 + k * 80, y + 18 * np.sin(k * 0.8 + j)) for k in range(14)]
        draw_nerve(c, pts, 7, t, rmp=NERVE * 0.5, pulses=[(((lt * 1.8 + j * .2 + q / 3) % 1), 0.5) for q in range(3)])
    c.cam = cam
    # main axon bundle: myelinated fibres with nodes of Ranvier
    for j in range(4):
        y = -120 + j * 80
        x0 = cx - 400
        pts = [(x0 - (x0 % 60) + k * 60, y + 14 * np.sin((x0 - (x0 % 60) + k * 60) * 0.012 + j)) for k in range(16)]
        draw_nerve(c, pts, 10, t, myelin=True, pulses=[])
        # nodes of Ranvier (cyan sparkles)
        for k in range(16):
            nx = pts[k][0]
            if (nx // 60) % 3 == 0:
                c.flat(lambda X, Y, nx=nx, ny=pts[k][1]: sd_box(X, Y, nx, ny, 3, 17, 1.5), (nx - 5, pts[k][1] - 20, nx + 5, pts[k][1] + 20),
                       hexc("#7af0ff"), 0.8)
        # signal pulses moving faster than the camera
        for q in range(3):
            px = cx - 300 + ((lt * 900 + q * 260 + j * 90) % 780)
            py = y + 14 * np.sin(px * 0.012 + j)
            c.soft(lambda X, Y, px=px, py=py: sd_ellipse(X, Y, px, py, 46, 16), (px - 100, py - 50, px + 100, py + 50),
                   hexc("#ffb43a"), 1, feather=14, glow=True)
            c.flat(lambda X, Y, px=px, py=py: sd_ellipse(X, Y, px, py, 16, 5), (px - 20, py - 8, px + 20, py + 8), hexc("#fff3c0"))
            c.flat(lambda X, Y, px=px, py=py: sd_capsule(X, Y, px - 70, py, px - 18, py, 0.6, 3.5), (px - 75, py - 6, px - 10, py + 6), hexc("#ffcf6a"), 0.7)
    speed_lines(c, t, 0.55, seed=21, col=(1, 0.8, 0.5))
    labels = []
    label(labels, "SENSORY NERVE", W / 2, 470, fade_in_out(t, 20.9, 22.6), size=0.8, accent=(122, 240, 255))
    b, g = c.finish(bloom=0.8, vignette=0.45)
    return b, g, labels


def shot_head(t):
    """Scene 04b: signal to the brain (23.0-27.55)."""
    lt = t - TL.T_HEAD
    z = lerp(2.3, 1.02, ease_io(lt / 1.5))
    cx = lerp(-70, -12, ease_io(lt / 1.5))
    cy = lerp(60, -10, ease_io(lt / 1.5))
    if t > 26.6:
        k = ease_in((t - 26.6) / 0.95)
        z = lerp(z, 3.0, k)
        cx = lerp(cx, -150, k)
        cy = lerp(cy, 40, k)
    c = Canvas(Camera(cx, cy, z, 0.03 * np.sin(lt * 0.8)))
    c.vgrad(hexc("#24081a"), hexc("#0c0308"))
    pul = []
    for q in range(4):
        u = (lt * 0.9 - q * 0.28)
        if u > 0:
            pul.append((u % 1.0, 1.0))
    arrive = smooth((lt - 0.9) / 0.4)
    bg = arrive * (0.5 + 0.2 * np.sin(t * 2 * np.pi / TL.BEAT / 2))
    draw_head_section(c, 0, -40, 1.35, t, nerve_u=pul, brain_glow=bg)
    # warning rings around the brain (symbolic interpretation)
    for k in range(3):
        tt = (lt - 1.0 - k * 0.5) % 1.5
        if lt > 1.0:
            draw_shock_ring(c, 14, -115, 60 + tt * 110, 2, hexc("#ffa040"), 0.6 * (1 - tt / 1.5))
    labels = []
    # thermometer: real temperature stays normal
    tk = smooth((t - 24.15) / 0.35)
    if tk > 0:
        draw_thermo(c, -112, 150, 1.2 * back_out(tk), 0.42)
        sx, sy = c.cam.to_screen(-112, 175)
        label(labels, "37°C", sx + 54, sy - 40, fade_in_out(t, 24.3, 27.2), size=0.9, color=(150, 255, 220), accent=(47, 200, 160))
    sx, sy = c.cam.to_screen(14, -205)
    label(labels, "BRAIN: \"BURNING!\"", sx, max(sy, 150), fade_in_out(t, 23.95, 26.5), size=0.8, accent=(255, 160, 60))
    b, g = c.finish(bloom=0.6, vignette=0.45)
    return b, g, labels


# ------------------------------------------------------------- chaos ----
def chaos_face(t, cam, tears=0.0, runny=0.0, extra=None):
    c = Canvas(cam)
    draw_background(c, t, heat=0.7)
    pant = np.abs(np.sin(t * 7.5))
    st = face_state(t=t, open=0.35 + 0.25 * pant, wide=0.75, brow=0.9, worry=0.8, flush=1.0, sweat=1.0,
                    tears=tears, runny=runny, look=(0.15 * np.sin(t * 9), 0), smile=-0.35)
    if extra:
        st.update(extra)
    draw_face(c, st)
    return c, st


def shot_chaos(t):
    labels = []
    if t < 29.05:    # internal cell comedy
        lt = t - TL.T_CHAOS
        c = Canvas(Camera(20 * np.sin(lt * 2), 20, 1.0 + 0.04 * np.sin(lt * 6)))
        c.vgrad(hexc("#5a1408"), hexc("#2a0604"))
        for k in range(6):
            draw_flame(c, -260 + k * 105, -250 + 12 * np.sin(t * 3 + k), 0.9, t, seed=k + 3, alpha=1)
        draw_alarm(c, 0, -330, 1.2, t)
        for i, (x, y0, rr) in enumerate([(-130, -30, 46), (0, -60, 44), (130, -30, 46), (-75, 140, 60), (85, 150, 60)]):
            hop = np.abs(np.sin(t * 7 + i * 1.3)) * 34 - y0 + 150
            e = expr(wide=1, mouth_o=1 if i % 2 else 0, worry=1, sweat=1, dizzy=1 if i == 2 else 0,
                     look=(np.sin(t * 11 + i), np.cos(t * 9 + i)), squash=-0.25 * np.cos(t * 14 + i * 2.6))
            draw_cell(c, x, 150 - hop, rr, e, t, seed=i + 40)
        c.shape(lambda X, Y: 215 - Y, (-500, 205, 500, 700), TISSUE, depth=40, outline=False)
        b, g = c.finish(bloom=0.7, grade=grade_hot(0.9))
        b = heat_haze(b, t, 1.2, 0, 260)
        return b, g, labels
    if t < 30.10:    # wide flushed
        lt = t - 29.05
        sx, sy, sr = shake(t, 29.05, 5, 0.3)
        c, st = chaos_face(t, Camera(sx, -10 + sy, 1.3 + 0.05 * lt, sr))
    elif t < 30.95:  # sweat punch-in
        lt = t - 30.10
        z = 2.6 + 0.6 * back_out(seg(t, 30.10, 30.3))
        c, st = chaos_face(t, Camera(-40, -165 + 10 * lt, z), extra=dict(sweat=1.0))
    elif t < 31.75:  # tears
        z = 2.6 + 0.5 * back_out(seg(t, 30.95, 31.15))
        c, st = chaos_face(t, Camera(-30, -40, z), tears=1.0)
    elif t < 32.95:  # runny nose
        z = 2.9 + 0.5 * back_out(seg(t, 31.75, 31.95))
        c, st = chaos_face(t, Camera(0, 18, z), tears=1.0, runny=1.0)
    else:            # what a mess!
        lt = t - 32.95
        punch = back_out(seg(t, 33.85, 34.0)) * 0.35 if t > 33.85 else 0
        sx, sy, sr = shake(t, 33.85, 6, 0.4)
        c, st = chaos_face(t, Camera(sx, -10 + sy, 1.25 + punch, sr), tears=1.0, runny=1.0,
                           extra=dict(eyes=0.7 if t > 33.85 else 1.0, wide=0.3 if t > 33.85 else 0.8, squint=0.4 if t > 33.85 else 0))
        burst(c, t, 33.85, 0, -60, n=20, seed=31, spread=150, life=0.5, grav=30,
              cols=[hexc("#c8ecf8"), hexc("#86bfdc"), hexc("#ffffff")])
    b, g = c.finish(bloom=0.5, vignette=0.4, grade=grade_hot(0.8))
    return b, g, labels


def glass_drink_pose(tilt, rest=(140.0, 200.0, 0.0)):
    """Interpolate a held glass from a rest pose to the lips (rim on lower lip)."""
    a = lerp(rest[2], -0.55, tilt)
    hh = 72
    mouth = (2.0, 66.0)
    cx_ = mouth[0] - hh * np.sin(a) * 1.0 + 4
    cy_ = mouth[1] + hh * np.cos(a)
    return lerp(rest[0], cx_, tilt), lerp(rest[1], cy_, tilt), a


def shot_water(t):
    labels = []
    if t < TL.T_WATER_DRINK:     # rapid reach: glass swoops in from the right
        k = ease_out(seg(t, TL.T_REACH, TL.T_REACH + 0.5))
        c, st = chaos_face(t, Camera(lerp(70, 20, k), 30, 1.12), tears=0.8, runny=0.6,
                           extra=dict(look=(1, 0.7), wide=1.0))
        up = ease_io(seg(t, TL.T_REACH + 0.5, TL.T_WATER_DRINK))
        gx = lerp(300, 150, k)
        gy = lerp(300, 205, k) - 20 * up
        draw_glass(c, gx, gy, lerp(0.25, 0.0, k), 1.0, "water", 0.85, skin=SKIN_FLUSH * 0.7 + SKIN * 0.3)
        speed_lines(c, t, 0.7 * (1 - k), seed=41)
        b, g = c.finish(bloom=0.5, grade=grade_hot(0.7))
        return b, g, labels
    tilt = ease_io(seg(t, TL.T_WATER_DRINK, TL.T_WATER_DRINK + 0.35)) * (1 - ease_io(seg(t, 37.0, 37.5)))
    c = Canvas(Camera(15, 20, 1.18))
    draw_background(c, t, heat=0.6)
    gulp = 0.08 * np.abs(np.sin(t * 9)) * tilt
    st = face_state(t=t, open=0.32 * tilt + gulp, eyes=lerp(1, 0.05, tilt), squint=0.6 * tilt, brow=0.6, worry=0.9,
                    flush=lerp(0.95, 0.85, seg(t, 35.5, 37.5)), sweat=0.9, tears=0.6, smile=-0.2)
    draw_face(c, st)
    gx, gy, a = glass_drink_pose(tilt)
    draw_glass(c, gx, gy, a, 1.0, "water", lerp(0.85, 0.3, seg(t, 35.9, 37.0)), skin=SKIN_FLUSH * 0.7 + SKIN * 0.3)
    b, g = c.finish(bloom=0.5, grade=grade_hot(0.6))
    return b, g, labels


def shot_water_micro(t):
    """Water rinses across the surface, but capsaicin largely stays put."""
    lt = t - TL.T_WATER_MICRO
    c = Canvas(Camera(-30 + 25 * lt, 110, 1.45))
    wave = lerp(-420, 520, ease_io(lt / 1.3))

    def ce(i, x, y):
        if i in (5, 6):
            if lt < 0.9:
                return expr(look=(-1, -0.6), wide=0.5, smile=0.6)          # brief relief...
            return expr(look=(0.2, -1), worry=1.0, sweat=1.0, wide=0.6)    # ...nope, still hot
        return expr(look=(-1 if x > wave else 1, -0.3), worry=0.8, sweat=0.6)
    rain = [(x, min(y, 172), a, s) for (x, y, a, s) in caps_rain(t, 0, 12)]
    draw_tongue_world(c, t, heat=0.75, cells_expr=ce, rain=rain,
                      nerve_glow=0.85 - 0.35 * np.exp(-((lt - 0.7) / 0.35) ** 2))
    # water sheet: translucent blue flow front with streaks
    def water(X, Y):
        return X - wave - 25 * np.sin(Y * 0.05 + t * 5)
    c.soft(lambda X, Y: np.maximum(water(X, Y), Y - 300), (-900, -400, 900, 320), hexc("#2a9ef0"), 0.22, feather=10)
    c.flat(lambda X, Y: np.maximum(np.abs(water(X, Y)) - 2.0, Y - 300), (-900, -400, 900, 320), hexc("#c8f0ff"), 0.85)
    for k in range(20):
        bx = wave - 30 - (k * 67 % 520)
        by = -120 + k * 19
        c.flat(lambda X, Y, bx=bx, by=by: sd_capsule(X, Y, bx - 46, by, bx, by, 0.6, 1.8), (bx - 50, by - 4, bx + 4, by + 4), hexc("#e0f6ff"), 0.7)
    labels = []
    label(labels, "WATER", W / 2, 205, fade_in_out(t, 37.75, 39.25), size=1.0, color=(210, 242, 255), accent=(74, 180, 232))
    b, g = c.finish(bloom=0.5, grade=grade_hot(0.4))
    return b, g, labels


def shot_milk_drink(t):
    lt = t - TL.T_MILK_DRINK
    tilt = ease_io(seg(t, TL.T_MILK_DRINK + 0.1, TL.T_MILK_DRINK + 0.45))
    c = Canvas(Camera(15, 20, 1.18 + 0.12 * lt))
    draw_background(c, t, heat=0.5)
    gulp = 0.08 * np.abs(np.sin(t * 9)) * tilt
    st = face_state(t=t, open=0.32 * tilt + gulp, eyes=lerp(1, 0.05, tilt), squint=0.5 * tilt, brow=0.5, worry=0.7, flush=0.8, sweat=0.8,
                    tears=0.4, look=(0.8, 0.7) if tilt < 0.2 else (0, 0))
    draw_face(c, st)
    gx, gy, a = glass_drink_pose(tilt, rest=(150, 230, 0.0))
    draw_glass(c, gx, gy, a, 1.0, "milk", lerp(0.85, 0.6, seg(t, 39.7, 40.5)), skin=SKIN_FLUSH * 0.6 + SKIN * 0.4)
    b, g = c.finish(bloom=0.5, grade=grade_hot(0.5))
    return b, g, []


MILK_CELLS = [(-95, -150), (95, -158), (-230, -140), (230, -146)]


def shot_milk_micro(t):
    """Milk flood: proteins and fat droplets carry capsaicin away (illustrative)."""
    lt = t - TL.T_MILK_MICRO
    calm = smooth((t - 42.6) / 2.4)
    flood = ease_out(lt / 0.8)
    z = lerp(1.7, 1.25, ease_io(lt / 2.5))
    c = Canvas(Camera(0, lerp(-90, -60, ease_io(lt / 3)), z, 0.025 * np.sin(lt)))
    heat = (1 - calm) * 0.9

    def ofn(i):
        return 1.0 * (1 - smooth((t - 42.7 - i * 0.2) / 1.2))

    def carrier(i):
        rx = RECEPTORS[i][0]
        tl = 41.7 + (0.0 if i == 1 else 0.35 + 0.2 * i)
        a = ease_out((t - (tl - 0.9)) / 0.9)
        k = ease_io((t - tl) / 1.9)
        px, py = rx - 52, 6
        if t < tl:
            return lerp(rx - 230, px + 10, a), lerp(-300, py - 22, a), k, tl
        return lerp(px + 10, px + 140, k), lerp(py - 22, -340, k), k, tl

    def caps():
        out = []
        for i, (rx, ry) in enumerate(RECEPTORS):
            mx, my, k, tl = carrier(i)
            if t < tl:
                out.append((rx - 52, 6, 1.0 if i == 1 else 0.8, 0.0))
            else:
                out.append((mx - 6, my + 18, 0.8, 0.4 * k))
        return out

    def cell_e(i):
        if calm < 0.35:
            return expr(look=(0, 1), worry=1, sweat=0.8, wide=0.5)
        if calm < 0.75:
            return expr(look=(0.4, 0.8), smile=0.4, wide=0.3)
        return expr(smile=1, closed=1, look=(0, 0.3))
    draw_receptor_world(c, t, heat=heat, calm=calm, open_fn=ofn, caps_fn=caps, ions=1.0 if calm < 0.3 else 0,
                        pulses=(1 - calm), flames=max(0, 1 - lt / 0.7), cell_e=cell_e, cell_pos=MILK_CELLS)
    # milk flood: ivory haze + many casein micelles and fat globules
    milk_tint = lerp(hexc("#fff4dc"), hexc("#eaf6f0"), calm)
    front = lerp(-700, 600, flood)
    c.soft(lambda X, Y: np.maximum(Y - front, Y - (-14)), (-900, -900, 900, 0), milk_tint, 0.62, feather=26)
    c.soft(lambda X, Y: (Y - front) + 0 * X, (-900, -900, 900, 900), milk_tint, 0.10, feather=40)
    r = np.random.default_rng(12)
    for k in range(26):
        bx = r.uniform(-330, 330) + 25 * np.sin(t * 0.9 + k)
        by0 = r.uniform(-420, -40)
        by = lerp(by0 - 600, by0, flood) + 14 * np.cos(t * 0.7 + k)
        if by > -30:
            continue
        if k % 3 == 0:
            draw_fat(c, bx, by, r.uniform(12, 20), t)
        else:
            draw_micelle(c, bx, by, 1.25, t, seed=k)
    for i in range(len(RECEPTORS)):
        mx, my, k, tl = carrier(i)
        if t > tl - 0.9:
            if i % 2:
                draw_fat(c, mx, my, 20, t)
            else:
                draw_micelle(c, mx, my, 1.7, t, seed=40 + i)
    labels = []
    label(labels, "MILK PROTEINS", W * 0.3, 200, fade_in_out(t, 40.8, 43.2), size=0.85, color=(255, 250, 235), accent=(240, 226, 190))
    label(labels, "FATS", W * 0.76, 200, fade_in_out(t, 41.1, 43.2), size=0.85, color=(255, 246, 200), accent=(236, 214, 141))
    b, g = c.finish(bloom=0.5, vignette=0.35, grade=grade_cool(calm))
    return b, g, labels


CALM_CELLS = [(-70, -150), (75, -158), (-215, -140), (215, -150)]


def shot_calm(t):
    """Scene 07: the false alarm ends (46.05-49.10)."""
    lt = t - TL.T_CALM
    c = Canvas(Camera(-40 + 18 * lt, -70, lerp(1.55, 1.75, ease_io(lt / 3))))

    def cell_e(i):
        if i == 0:    # the previously frightened cell: relief + forehead wipe
            if lt < 0.8:
                return expr(look=(0.3, 0.6), worry=0.7, sweat=1.0, wide=0.3)
            if lt < 1.7:
                return expr(closed=1, smile=0.7, sweat=max(0, 1 - (lt - 0.8) * 1.6), squash=0.22 * np.sin((lt - 0.8) * 10))
            return expr(smile=1.0, look=(0.7, -0.2))
        if i == 1:
            return expr(smile=0.9, look=(-0.8, 0) if lt > 1.8 else (0, 0.5))
        return expr(smile=0.8, closed=1)
    draw_receptor_world(c, t, heat=0.0, calm=1.0, open_fn=lambda i: 0.0, pulses=0.3 * (1 - smooth(lt / 1.4)),
                        cell_e=cell_e, cell_pos=CALM_CELLS)
    r = np.random.default_rng(77)
    a = 1 - smooth(lt / 1.6)
    for k in range(22):     # last ember-sparkles of the symbolic heat dissolve
        if a <= 0:
            break
        px = r.uniform(-200, 160)
        py = r.uniform(-300, -40) - lt * 50
        c.flat(lambda X, Y, px=px, py=py: sd_box(X, Y, px, py, 1.4, 1.4), (px - 3, py - 3, px + 3, py + 3), hexc("#ffcf6a"), a)
    # the "wipe": a sweat drop flicked off the frightened cell
    if 0.8 < lt < 1.6:
        u = (lt - 0.8) / 0.8
        px = -70 + 52 + 70 * u
        py = -195 - 60 * np.sin(u * np.pi)
        c.shape(lambda X, Y: sd_circle(X, Y, px, py, 4), (px - 6, py - 6, px + 6, py + 6), ramp("#4f86a8", "#86bfdc", "#c8ecf8", "#ffffff"), depth=3)
    b, g = c.finish(bloom=0.4, vignette=0.3, grade=grade_cool(1.0))
    return b, g, []


def shot_relief(t):
    lt = t - TL.T_FACE_RELIEF
    c = Canvas(Camera(0, -6, lerp(1.2, 1.32, ease_io(lt / 3.2))))
    draw_background(c, t, heat=0.0)
    st = face_state(t=t, open=0.02, smile=lerp(0.2, 0.75, smooth(lt / 0.6)), eyes=0.45 if lt < 1.4 else 1.0,
                    flush=lerp(0.35, 0.05, smooth(lt / 2.5)), brow=0.15, look=(0, 0) if lt < 1.4 else (-0.2, 0.1),
                    sweat=0.25 * (1 - smooth(lt / 1.5)))
    draw_face(c, st)
    draw_glass(c, 150, 270 + 20 * smooth(lt / 1.5), 0.1, 1.0, "milk", 0.25)
    # sparkles of relief
    r = np.random.default_rng(5)
    for k in range(8):
        ph = (t * 0.8 + k / 8) % 1
        px = r.uniform(-140, 140)
        py = r.uniform(-230, 60) - ph * 30
        s_ = 3 * np.sin(ph * np.pi)
        c.flat(lambda X, Y, px=px, py=py, s_=s_: np.minimum(sd_box(X, Y, px, py, s_, 0.6), sd_box(X, Y, px, py, 0.6, s_)),
               (px - 5, py - 5, px + 5, py + 5), hexc("#c8fff0"))
    b, g = c.finish(bloom=0.4, vignette=0.35, grade=grade_cool(0.35))
    return b, g, []


def shot_loop(t):
    """Scene 08: hesitation over a new chili, then reset into the opening."""
    lt = t - TL.T_LOOP
    T_END = TOTAL - 1.2              # hand-off to the opening path (t = -1.2)
    # camera: medium -> comedic punch-in -> settle into the opening framing
    z = 1.15
    cx, cy = 0.0, 10.0
    p = 0.0
    if t > 53.75:
        p = back_out(seg(t, 53.75, 53.95), 2.0)
    z = z + 0.55 * p
    cy = cy - 30 * p
    k = ease_io(seg(t, 54.6, T_END))
    z = lerp(z, CAM_A[2], k)
    cx = lerp(cx, CAM_A[0], k)
    cy = lerp(cy, CAM_A[1], k)
    c = Canvas(Camera(cx, cy, z))
    draw_background(c, t, heat=0.0)
    # expression: side-eye hesitation -> gulp -> confident smirk
    hes = 1 - smooth(seg(t, 54.55, T_END - 0.1))
    st = face_state(t=t, smile=lerp(0.38, -0.25, hes), brow=lerp(0.25, 0.4, hes), worry=0.9 * hes,
                    look=(lerp(0.45, 0.9, hes), lerp(0.45, 0.4, hes)), sweat=0.35 * hes * (t < 54.9),
                    open=lerp(0.0, 0.08, hes), squint=0.0)
    if 53.95 < t < 54.45:      # glance at the viewer
        st["look"] = (0.0, 0.0)
        st["wide"] = 0.35
    if 54.2 < t < 54.35:
        st["eyes"] = 0.1
    draw_face(c, st)
    # hand presenting the new chili (enters, small nervous jiggle, then settles)
    ent = ease_out(seg(t, TL.T_LOOP, TL.T_LOOP + 0.55))
    jig = 2.0 * np.sin(t * 22) * hes * (1 - ent * 0) * (t > 52.9)
    ox = lerp(SHOW[0] + 60, SHOW[0], ent) + jig
    oy = lerp(SHOW[1] + 200, SHOW[1], ent)
    draw_hand_chili(c, ox, oy, SHOW[2], SHOW[3], chili=1.0, t=t)
    b, g = c.finish(bloom=0.5, vignette=0.4)
    return b, g, []


# ============================================================== timeline ==
SHOTS = [
    (0.0, TL.T_ZOOM, shot_face_open),
    (TL.T_ZOOM, TL.T_MICRO, shot_crash),
    (TL.T_MICRO, TL.T_RECEPTOR, shot_tongue),
    (TL.T_RECEPTOR, TL.T_NEURAL, shot_receptor),
    (TL.T_NEURAL, TL.T_HEAD, shot_neural),
    (TL.T_HEAD, TL.T_CHAOS, shot_head),
    (TL.T_CHAOS, TL.T_REACH, shot_chaos),
    (TL.T_REACH, TL.T_WATER_MICRO, shot_water),
    (TL.T_WATER_MICRO, TL.T_MILK_DRINK, shot_water_micro),
    (TL.T_MILK_DRINK, TL.T_MILK_MICRO, shot_milk_drink),
    (TL.T_MILK_MICRO, TL.T_CALM, shot_milk_micro),
    (TL.T_CALM, TL.T_FACE_RELIEF, shot_calm),
    (TL.T_FACE_RELIEF, TL.T_LOOP, shot_relief),
    (TL.T_LOOP, TOTAL - 1.2, shot_loop),
    (TOTAL - 1.2, TOTAL + 1, lambda t: shot_face_open(t - TOTAL)),
]

# whip-pan transitions (time, half-duration, direction)
WHIPS = [(TL.T_RECEPTOR, 0.12, 1), (TL.T_HEAD, 0.12, 1), (TL.T_CHAOS, 0.12, -1), (29.05, 0.1, 1),
         (TL.T_REACH, 0.1, 1), (TL.T_WATER_MICRO, 0.12, -1), (TL.T_MILK_DRINK, 0.1, 1),
         (TL.T_CALM, 0.12, -1), (TL.T_FACE_RELIEF, 0.12, 1), (TL.T_LOOP, 0.1, -1)]
# flash-dissolve (milk transition gets a soft ivory bloom)
FLASHES = [(TL.T_MILK_MICRO, 0.18, (1.0, 0.97, 0.9)), (TL.T_NEURAL, 0.12, (1.0, 0.8, 0.45))]


def pick(t):
    for a, b, f in SHOTS:
        if a <= t < b:
            return f
    return SHOTS[-1][2]


def smear(img, amount, direction):
    """Horizontal motion blur + offset for whip pans."""
    n = max(1, int(amount * 26))
    shift = int(direction * amount * 70)
    acc = np.zeros_like(img)
    for k in range(n):
        acc += np.roll(img, shift + direction * k * 3, axis=1)
    return acc / n


def render(t):
    f = pick(t)
    b, g, labels = f(t)
    if g is None:
        g = np.zeros_like(b)
    for (tw, d, dirn) in WHIPS:
        if tw - d <= t < tw:
            a = (t - (tw - d)) / d
            b = smear(b, a, -dirn)
            g = smear(g, a, -dirn)
            labels = []
        elif tw <= t < tw + d:
            a = 1 - (t - tw) / d
            b = smear(b, a, -dirn)
            g = smear(g, a, -dirn)
            labels = []
    for (tf, d, col) in FLASHES:
        if abs(t - tf) < d:
            a = (1 - abs(t - tf) / d) * 0.55
            b = b * (1 - a) + np.asarray(col, np.float32) * a
    return np.clip(b, 0, 1), np.clip(g, 0, 1.5), labels
