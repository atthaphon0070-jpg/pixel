"""EP6 scenes: mouth, tongue, swallow cutaway, esophagus, stomach, cell close-up, reveal, loop."""
import math
import numpy as np
from engine import *
from engine import _seg_dist

# =====================================================================
# Timeline (seconds, video time) — built around the measured narration
# =====================================================================
DUR = 58.0
T_S2, T_S3, T_S3B, T_S3C, T_S4, T_S4B, T_S4C, T_S5, T_S6, T_S7, T_S8 = (
    5.0, 13.9, 15.8, 17.9, 20.1, 22.9, 24.9, 27.3, 35.8, 45.0, 54.6)
T_LOOPIN = 56.55          # dissolve from the cutaway back into the mouth


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def shake_off(t, amt):
    if amt <= 0:
        return 0.0, 0.0
    return (amt * (vnoise(np.array(t * 23.0), np.array(3.3)) - 0.5) * 2,
            amt * (vnoise(np.array(5.1), np.array(t * 23.0)) - 0.5) * 2)


# =====================================================================
# MOUTH (scenes 1, 2 and the loop return)
# =====================================================================
LOWER = [(-300, 'm'), (-225, 'p'), (-150, 'c'), (-75, 'i'), (0, 'i'), (75, 'i'), (150, 'c'), (225, 'p'), (300, 'm')]
GAPS = [-262.5, -187.5, -112.5, -37.5, 37.5, 112.5, 187.5, 262.5]
C_GAP = -37.5
WEDGE_GAP = 112.5


def tooth_sdf(X, Y, xc, kind, upper=False):
    hw = {'i': 33.0, 'c': 31.0, 'p': 34.0, 'm': 36.0}[kind]
    yt, yg = (62.0, 185.0) if not upper else (-172.0, -290.0)
    lx = X - xc
    if upper:
        ly = (yt - Y)   # distance from tip going up
    else:
        ly = (Y - yt)
    span = abs(yg - yt)
    taper = 1 - 0.2 * np.clip(ly / span, 0, 1)
    tip = 0.0
    if kind == 'c':
        tip = 16.0 * np.clip(1 - (lx / hw) ** 2, 0, 1)
    elif kind == 'i':
        tip = 2.5 * np.sin(lx * 0.28) * np.clip(1 - (lx / hw) ** 2, 0, 1)   # subtle mamelons
    ly2 = ly + tip
    hh = span / 2 + 12
    cy = hh
    ax = np.abs(lx) / (hw * taper)
    ay = np.abs(ly2 - cy) / hh
    d = (ax ** 2.5 + ay ** 3.2) ** (1 / 2.8) - 1.0
    return d * hw


def mouth_far(cam, T, img):
    # --- far layer: throat, uvula, arches (parallax 0.3)
    X, Y = cam.layer(0.3)
    g = clamp01((Y + 260) / 300)
    col = shade(P['deep'], 0.15 + 0.5 * (1 - np.abs(X) / 300) * (1 - g * 0.6))
    # pharyngeal back wall glow
    pw = np.exp(-((X / 110) ** 2 + ((Y + 70) / 90) ** 2))
    col = shade(P['tissue'], 0.08 + 0.42 * pw + 0.06 * fbm(X * 0.05, Y * 0.05)) if False else col
    wallm = pw > 0.25
    wt = 0.12 + 0.35 * pw + 0.08 * (fbm(X * 0.04, Y * 0.04 + T * 0.1) - 0.5)
    col[wallm] = shade(P['tissue'], wt)[wallm]
    # palatoglossal arches (curtains)
    for sgn in (-1, 1):
        ax = sgn * X
        arch = ax - (128 + 0.0011 * (Y + 170) ** 2)
        m = (arch > 0)
        h = np.sqrt(clamp01(arch / 40)) * 10
        dif, sp = bump_light(h)
        col[m] = shade(P['tissue'], 0.15 + 0.38 * dif + 0.25 * sp)[m]
    # uvula (teardrop hanging)
    uy = Y + 175
    uq = np.clip(uy / 105, 0, 1)
    uw = 9 + 9 * np.abs(np.sin(np.pi * uq)) ** 0.6 * (0.55 + 0.45 * uq)
    uw = np.where(uq > 0.8, uw * np.sqrt(clamp01((1 - uq) / 0.2 + 0.05)), uw)
    um = (np.abs(X - 2 * math.sin(T * 1.3)) < uw) & (uy > 0) & (uy < 105)
    hu = np.sqrt(clamp01(1 - (np.abs(X) / np.maximum(uw, 1)) ** 2)) * 8
    dif, sp = bump_light(hu)
    col[um] = shade(P['tissue'], 0.3 + 0.55 * dif + 0.3 * sp)[um]
    img[:] = col
    # --- mid-far: tongue dorsum + palate (parallax 0.55)
    X, Y = cam.layer(0.55)
    tt = -40 + 0.0016 * X ** 2
    m = Y > tt
    pap = vnoise(X * 0.22, Y * 0.32)
    fung = (hash2(np.floor(X / 9), np.floor(Y / 7)) > 0.86).astype(np.float32)
    groove = np.exp(-(X / 7) ** 2) * clamp01((Y - tt) / 30)
    depth = clamp01((Y - tt) / 160)
    h = np.sqrt(clamp01((Y - tt) / 60)) * 26 + pap * 3 + fung * 2 - groove * 7
    dif, sp = bump_light(h * cam.zoom ** 0.55)
    tcol = shade(P['tongue'], 0.12 + 0.55 * dif * (0.5 + 0.5 * depth) + 0.4 * sp * depth)
    img[m] = tcol[m]
    # palate with rugae
    pt = -235 + 0.0009 * X ** 2
    m = Y < pt
    rug = np.sin((Y + 0.015 * X ** 2 * 0.5) * 0.14) * 0.5 + 0.5
    h = np.sqrt(clamp01((pt - Y) / 50)) * 20 + rug * 4 + 2 * fbm(X * 0.08, Y * 0.08)
    dif, sp = bump_light(h * cam.zoom ** 0.55)
    img[m] = shade(P['tissue'], 0.2 + 0.5 * dif + 0.35 * sp)[m]


def teeth_row(cam, X, Y, img, upper=False, T=0.0):
    dmin = np.full(X.shape, 1e9, np.float32)
    xs = [x + (37.5 if upper else 0) for x, _ in LOWER]
    kinds = [k for _, k in LOWER]
    for xc, kd in zip(xs, kinds):
        if np.abs(X - xc).min() > 60:
            continue
        d = tooth_sdf(X, Y, xc, kd if not upper else ('i' if kd == 'i' else kd), upper)
        dmin = np.minimum(dmin, d)
    inside = dmin < 0
    z = cam.zoom
    h = np.sqrt(clamp01(-dmin / 22)) * 22 * z
    detail = smooth(1.8, 3.5, z)
    enamel = (np.sin(Y * 1.1 + np.sin(X * 0.05) * 2) * 0.5 + 0.5) * detail * 1.2 + fbm(X * 0.6, Y * 0.6) * detail * 1.5
    dif, sp = bump_light(h + enamel * z * 0.3, spec_pow=30)
    cerv = clamp01((Y - 120) / 60) if not upper else clamp01((-Y - 230) / 60)
    t = 0.2 + 0.62 * dif - 0.18 * cerv + 0.45 * sp
    col = shade(P['tooth'], t)
    edge = inside & (dmin > -1.3 / z)
    col[edge] = shade(P['tooth'], 0.12 + 0 * t)[edge]
    img[inside] = col[inside]
    outl = (dmin >= 0) & (dmin < 1.2 / z)
    img[outl] = OUTLINE
    return dmin


def gums(cam, X, Y, img, upper=False):
    z = cam.zoom
    if not upper:
        gx = np.array(GAPS)
        dd = np.min(np.abs(X[..., None] - gx[None, None, :]), axis=-1) if X.size < 400000 else None
        gl = 182 - 34 * np.exp(-(dd / 15) ** 2) + 3 * np.sin(X * 0.05)
        m = Y > gl
        depth = (Y - gl)
    else:
        gx = np.array(GAPS) + 37.5
        dd = np.min(np.abs(X[..., None] - gx[None, None, :]), axis=-1)
        gl = -282 + 34 * np.exp(-(dd / 15) ** 2) + 3 * np.sin(X * 0.05)
        m = Y < gl
        depth = (gl - Y)
    h = np.sqrt(clamp01(depth / 30)) * 18 * z + fbm(X * 0.15, Y * 0.15) * 3 * z
    dif, sp = bump_light(h, spec_pow=18)
    col = shade(P['gum'], 0.18 + 0.58 * dif + 0.4 * sp)
    img[m] = col[m]
    edge = (depth > -1.2 / z) & (depth <= 0)
    img[edge] = OUTLINE


def saliva_surface(X, T):
    return 22 + 7 * np.sin(X * 0.027 - T * 2.0) + 4 * np.sin(X * 0.071 + T * 1.4)


def saliva_layer(cam, X, Y, img, T, flow=1.0):
    ys = saliva_surface(X, T)
    m = Y > ys
    z = cam.zoom
    tint = hexc("#9fd8e4")
    img[m] = img[m] * 0.74 + tint * 0.26
    st = vnoise(X * 0.035 - T * 1.7 * flow, Y * 0.13)
    st2 = vnoise(X * 0.09 - T * 3.0 * flow, Y * 0.35 + 7)
    hl = m & (st > 0.8) & (st2 > 0.62) & (DITH > 0.55) & (np.abs(np.sin(Y * 0.9 * z)) > 0.6)
    img[hl] = hexc("#d8f6fa")
    surf = np.abs(Y - ys) < 1.1 / z
    img[surf] = hexc("#eafcff")
    under = (Y - ys > 1.1 / z) & (Y - ys < 2.4 / z)
    img[under] = img[under] * 0.75 + hexc("#5fa0b0") * 0.25


def saliva_pocket(cam, X, Y, img, gx, gy, rx, ry, T):
    e = ((X - gx) / rx) ** 2 + ((Y - gy) / ry) ** 2
    m = e < 1
    img[m] = img[m] * 0.6 + hexc("#c8eef4") * 0.4
    rim = (e < 1) & (e > 0.82)
    img[rim] = img[rim] * 0.5 + hexc("#eafcff") * 0.5
    hl = (((X - gx + rx * 0.35) / (rx * 0.25)) ** 2 + ((Y - gy + ry * 0.4) / (ry * 0.18)) ** 2) < 1
    img[hl] = hexc("#ffffff")


def draw_strand(img, cam, p0, p1, sag, thick, T):
    """Elastic sticky strand between two world points (thin, restrained)."""
    n = 40
    ts = np.linspace(0, 1, n)
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + sag
    xs = (1 - ts) ** 2 * p0[0] + 2 * (1 - ts) * ts * mx + ts ** 2 * p1[0]
    ys = (1 - ts) ** 2 * p0[1] + 2 * (1 - ts) * ts * my + ts ** 2 * p1[1]
    wv = thick * (0.45 + 0.55 * (np.abs(ts - 0.5) * 2) ** 1.5)
    for x, y, w in zip(xs, ys, wv):
        sx, sy = cam.to_screen(x, y)
        r = max(w * cam.zoom, 0.7)
        draw_dot(img, sx, sy, r + 1, hexc("#4c7c8a"))
    for x, y, w in zip(xs, ys, wv):
        sx, sy = cam.to_screen(x, y)
        r = max(w * cam.zoom, 0.7)
        draw_dot(img, sx, sy, r, hexc("#bfeaf2"))
        if r > 1.5:
            draw_dot(img, sx - r * 0.3, sy - r * 0.35, max(r * 0.3, 0.6), hexc("#ffffff"))


def bubbles(cam, img, T, n=5, f=1.6):
    rng = np.random.default_rng(42)
    for i in range(n):
        bx = rng.uniform(-260, 260) - T * rng.uniform(5, 15)
        by = rng.uniform(-200, 260) - T * rng.uniform(8, 20)
        r = rng.uniform(10, 24)
        z = cam.zoom ** f
        sx = W / 2 + (bx - cam.cx * f) * z
        sy = H / 2 + (by - cam.cy * f) * z
        sx = (sx + 400) % (W + 200) - 100
        rr = r * z
        if rr > 60 or cam.zoom > 2.2:
            continue
        x0, x1 = int(max(sx - rr - 2, 0)), int(min(sx + rr + 2, W))
        y0, y1 = int(max(sy - rr - 2, 0)), int(min(sy + rr + 2, H))
        if x1 <= x0 or y1 <= y0:
            continue
        py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.sqrt((px - sx) ** 2 + (py - sy) ** 2)
        sub = img[y0:y1, x0:x1]
        ring = (d < rr) & (d > rr - max(1.0, rr * 0.08))
        sub[ring] = sub[ring] * 0.45 + hexc("#e6fbff") * 0.55
        inner = d < rr - 1
        sub[inner] = sub[inner] * 0.88 + hexc("#bfe6ee") * 0.12
        hl = ((px - (sx - rr * 0.45)) ** 2 + (py - (sy - rr * 0.5)) ** 2) < max(rr * 0.1, 1.0) ** 2
        sub[hl] = WHITE


# ---------------- character choreography in the mouth (mouth-local time T)
A_KEYS = [(-3.0, -290, 104), (-1.5, -200, 106), (0.0, -110, 104), (1.0, -50, 100), (1.8, -5, 92), (2.6, 18, 80),
          (4.0, 30, 70), (6.0, 55, 66), (8.0, 80, 62), (10.5, 115, 52), (11.9, 140, 38), (13.0, 152, 36), (13.9, 200, 36)]
B_KEYS = [(-3.0, -380, 70), (-1.5, -300, 72), (0.0, -215, 70), (0.9, -150, 64), (1.6, -110, 52), (2.4, -95, 40),
          (4.0, -80, 40), (6.0, -70, 42), (8.0, -62, 46), (10.6, -58, 44), (11.4, 30, 66), (11.9, 92, 60), (13.0, 98, 60), (13.9, 150, 60)]
C_KEYS = [(-3.0, -360, 120), (-1.5, -265, 118), (0.0, -175, 112), (0.7, -125, 96), (1.25, -88, 66),
          (1.7, -105, 36), (2.3, -62, 70), (2.85, -44, 92), (4.0, -42, 94)]


def _ang_from(vx, vy, default=0.0):
    if abs(vx) + abs(vy) < 1e-3:
        return default
    return math.atan2(vy, vx)


def mouth_cast(T):
    """Returns list of swimmer dicts (world coords) for mouth-local time T."""
    S = []
    # background swimmers flowing with the saliva current
    rng = np.random.default_rng(7)
    for i in range(16):
        x0 = rng.uniform(-420, 420)
        lane = rng.uniform(32, 160)
        v = rng.uniform(34, 52)
        ph = rng.uniform(0, 6.28)
        sz = rng.uniform(6.0, 7.5)
        x = (x0 + v * T + 480) % 960 - 480
        y = lane + 6 * math.sin(T * 1.7 + ph)
        if abs(x - WEDGE_GAP) < 30 and lane > 90:
            y -= 20
        S.append(new_swimmer('bg', x, y, 0.08 * math.sin(T * 2 + ph), size=sz, phase=T * 11 + ph,
                             look=(0.6, 0.2 * math.sin(ph)), mouth='smile' if i % 3 else 'o', amp=0.5))
    # two swimmers wedged between teeth (dazed)
    for k, (dx, dy, a) in enumerate(((-3, 120, -1.2), (5, 146, -1.9))):
        S.append(new_swimmer('bg', WEDGE_GAP + dx, dy, a, size=8.2, phase=T * 16 + k, amp=0.8, dizzy=1.0, t=T + k,
                             mouth='wavy', wedged=True))
    # leads
    ax, ay, avx, avy = catmull(T, A_KEYS)
    bx, by, bvx, bvy = catmull(T, B_KEYS)
    A = new_swimmer('A', ax, ay, _ang_from(avx, avy) * 0.5, size=13.5, phase=T * 13, mouth='smile', look=(1, 0))
    B = new_swimmer('B', bx, by, _ang_from(bvx, bvy) * 0.5, size=13.0, phase=T * 15 + 1, mouth='smile', look=(1, 0))
    # C: path, bonk, spin, stuck, tug, release
    REL = 10.85
    if T < 4.0:
        cx, cy, cvx, cvy = catmull(T, C_KEYS)
        cang = _ang_from(cvx, cvy) * 0.5
    elif T < REL:
        tug = smooth(5.6, 7.0, T) * (0.55 + 0.45 * math.sin((T - 5.6) * 7.5)) + smooth(9.4, 10.8, T) * 0.7
        cx, cy = -42 + 26 * tug, 94 - 12 * tug
        cang = -0.25 * tug
    else:
        u = T - REL
        # slingshot (overshoot) then join the line-up
        keys = [(0.0, -16, 82), (0.35, 40, 58), (0.8, 70, 50), (1.1, 48, 70), (2.0, 46, 84), (3.05, 100, 84)]
        cx, cy, cvx, cvy = catmull(u, keys)
        cang = _ang_from(cvx, cvy) * 0.4
    C = new_swimmer('C', cx, cy, cang, size=13.0, phase=T * 14 + 2, mouth='smile', look=(1, 0))
    # --- performances
    if T < 1.1:
        A['mouth'] = 'grin'
        C['mouth'] = 'smile'
    # bonk & spin
    if 1.2 <= T < 2.4:
        C['ang'] += ease_out((T - 1.2) / 1.1) * 4 * math.pi
        C['dizzy'] = 1.0
        C['mouth'] = 'o'
        C['t'] = T
        C['squash'] = 1.0 - 0.25 * math.exp(-((T - 1.27) / 0.05) ** 2)
    if 2.4 <= T < 4.4:
        C['dizzy'] = 1.0 - smooth(3.6, 4.4, T)
        C['t'] = T
        C['mouth'] = 'wavy'
        C['open'] = 1.15
    if 2.0 <= T < REL:
        C['curl'] = 0.35 * math.sin(T * 3) - 0.25
        C['amp'] = 0.9
        C['phase'] = T * 22
    if 4.4 <= T < REL:
        C['mouth'] = 'o' if (T % 2.2) < 1.1 else 'wavy'
        C['open'] = 1.25
        C['look'] = (0.8, 0.0) if T < 9.4 else (-0.7, 0.5)
        C['brow'] = -0.6
        if 9.4 < T < REL:
            C['open'] = 0.35          # squeezing with effort
            C['mouth'] = 'flat'
            C['brow'] = 0.6
    if REL <= T < REL + 0.9:
        C['ang'] += (T - REL) * 9.0
        C['mouth'] = 'o'
        C['open'] = 1.3
        C['psize'] = 0.6
    if REL + 0.9 <= T:
        C['mouth'] = 'wavy'
        C['dizzy'] = clamp01(1 - (T - REL - 0.9) / 1.2) * 1.0
        C['t'] = T
    # B: startled by C's bonk
    if T >= 1.3:
        B['open'] = 1.35
        B['psize'] = 0.55
        B['mouth'] = 'o'
        B['look'] = (-0.2, 0.8)
        B['sweat'] = 1.0
        B['brow'] = -0.7
        B['brow_up'] = 0.08
        B['ang'] = 0.25 * math.sin(T * 5) * 0.4 - 0.3
    if 1.3 <= T < 1.55:
        B['squash'] = 0.85
    if 5.0 <= T < REL:
        B['look'] = (-0.9, 0.6)
        B['ang'] = math.pi * 0.98 + 0.08 * math.sin(T * 4)   # turned to look at C
        B['mouth'] = 'o' if T < 8 else 'wavy'
    if REL <= T < REL + 0.9:
        B['ang'] = math.pi + (T - REL) * 8
        B['open'] = 1.4
        B['mouth'] = 'o'
    # A: looks back at the chaos, then keeps going with the flow
    if 2.0 <= T < 4.2:
        A['ang'] = math.pi * ease_io((T - 2.0) / 0.4) * (1 - ease_io((T - 3.6) / 0.5))
        A['look'] = (0.9, 0.3)
        A['brow'] = 0.0
        A['brow_up'] = 0.1
        A['mouth'] = 'o'
        A['open'] = 1.2
    if 4.2 <= T:
        A['mouth'] = 'smile'
        A['look'] = (1.0, -0.2)
    # line-up reaction shot (11.9..13.4)
    if REL + 1.05 <= T:
        A['ang'] = 0.0
        A['mouth'] = 'grin'
        A['brow'] = 0.75
        A['look'] = (1.0, 0.0)
        B['ang'] = 0.05 * math.sin(T * 9)
        B['mouth'] = 'wavy'
        B['look'] = (-0.3, -0.6)
        B['sweat'] = 1.0
        C['ang'] = 0.12 * math.sin(T * 3)
        if T > 12.6:
            A['look'] = (0.2, 0.5)
            B['look'] = (0.8, 0.2)
        if T > 12.9:
            A['open'] = 0.08 if (12.95 < T < 13.05) else 1.0     # blink
    if T > 13.3:
        for s in (A, B, C):
            s['open'] = 1.35
            s['mouth'] = 'o'
            s['psize'] = 0.6
    # blinks
    for s, off in ((A, 0.0), (B, 0.7)):
        if (T + off) % 3.1 < 0.08 and s['open'] <= 1.0:
            s['open'] = 0.06
    S += [B, C, A]
    return S


def mouth_cam(T):
    """Camera for mouth-local time T (also valid for negative T, used by the loop)."""
    if T < 0:
        q = clamp01(-T / 1.45)
        z = 1.4 + 3.0 * q ** 2
        return Cam(-40 + 30 * T - 10 * q ** 2, 70 + 24 * q ** 2, z, 0.0), 0.0
    shake = 0.0
    if T <= 1.2:
        cx, cy, z, rot = -40 + 30 * T, 70, 1.4, 0.0
    elif T <= 3.0:
        u = ease_io((T - 1.2) / 1.8)
        cx = lerp(-4, -30, u) if T > 1.2 else -4
        cx = lerp(-40 + 30 * 1.2, -32, u)
        cy, z, rot = 70 - 2 * u, 1.4 + 0.1 * u, -0.03 * u
    elif T <= 3.55:   # crash zoom
        u = ease_in((T - 3.0) / 0.55, 2.2)
        cx, cy, z, rot = lerp(-32, -36, u), lerp(68, 82, u), lerp(1.5, 3.7, u), lerp(-0.03, 0.04, u)
        shake = 3.0 * u
    elif T <= 7.05:
        u = ease_out((T - 3.55) / 1.4)
        cx, cy, z, rot = -36 + 6 * u + 2 * math.sin(T * 0.8), 82 - 6 * u, 3.7 - 0.45 * u, 0.04 - 0.06 * u + 0.015 * math.sin(T)
        shake = 2.0 * (1 - u)
    elif T <= 7.3:     # whip pan to the wedged pair
        u = ease_io((T - 7.05) / 0.25)
        cx, cy, z, rot = lerp(-30, 108, u), lerp(76, 112, u), lerp(3.25, 3.0, u), lerp(-0.02, 0.05, u)
    elif T <= 9.2:
        u = (T - 7.3) / 1.9
        cx, cy, z, rot = 108 + 4 * u, 112 + 4 * u, 3.0 + 0.35 * ease_io(u), 0.05 - 0.03 * u
    elif T <= 9.45:    # whip back
        u = ease_io((T - 9.2) / 0.25)
        cx, cy, z, rot = lerp(112, -28, u), lerp(116, 76, u), lerp(3.35, 3.0, u), lerp(0.02, -0.04, u)
    elif T <= 10.85:
        u = ease_io((T - 9.45) / 1.4)
        cx, cy, z, rot = -28 + 6 * u, 76, 3.0 + 0.55 * u, -0.04
        shake = 0.7 * u
    elif T <= 11.95:
        u = ease_io((T - 10.85) / 1.1)
        cx, cy, z, rot = lerp(-22, 92, u), lerp(76, 56, u), lerp(3.55, 2.45, u), lerp(-0.04, 0.0, u)
        shake = 2.5 * math.exp(-(T - 10.9) * 5)
    elif T <= 13.35:
        u = (T - 11.95) / 1.4
        cx, cy, z, rot = 92 + 6 * u, 56, 2.45 + 0.25 * u, 0.0
    else:
        u = ease_in((T - 13.35) / 0.6, 2)
        cx, cy, z, rot = 98 + 120 * u, 56 + 10 * u, 2.7 - 0.6 * u, 0.22 * u
        shake = 2 * u
    return Cam(cx, cy, z, rot), shake


def render_mouth(T, labels):
    cam, shk = mouth_cam(T)
    ox, oy = shake_off(T, shk)
    cam.cx += float(ox) / cam.zoom
    cam.cy += float(oy) / cam.zoom
    img = np.zeros((H, W, 3), np.float32)
    mouth_far(cam, T, img)
    X, Y = cam.grid()
    teeth_row(cam, X, Y, img, upper=True, T=T)
    gums(cam, X, Y, img, upper=True)
    teeth_row(cam, X, Y, img, upper=False, T=T)
    gums(cam, X, Y, img, upper=False)
    # saliva pockets in the gaps
    saliva_pocket(cam, X, Y, img, C_GAP, 112, 9, 26, T)
    saliva_pocket(cam, X, Y, img, WEDGE_GAP, 138, 9, 30, T)
    saliva_layer(cam, X, Y, img, T)
    cast = mouth_cast(T)
    # elastic sticky strand holding C (tail -> pocket)
    C = cast[-2]
    if 1.9 < T < 10.95:
        tx = C['x'] - math.cos(C['ang']) * C['size'] * 4.2
        ty = C['y'] - math.sin(C['ang']) * C['size'] * 4.2 + 6
        anc = (C_GAP - 1, 118)
        stretch = math.hypot(tx - anc[0], ty - anc[1])
        th = clamp01(1.6 - stretch / 45) * 3.2 + 0.6
        if T > 10.7:
            th *= clamp01((10.95 - T) / 0.25)
        draw_strand(img, cam, anc, (tx, ty), 4 + 3 * math.sin(T * 4), th, T)
    for s in cast:
        draw_swimmer(img, cam, s)
    # wedged swimmers: bonk stars
    for s in cast:
        if s.get('wedged'):
            sx, sy = cam.to_screen(s['x'], s['y'] - s['size'] * 1.2)
            star_burst(img, sx, sy, s['size'] * cam.zoom * 0.9, T + s['x'] * 0.01)
    if 1.25 < T < 3.2:
        sx, sy = cam.to_screen(C['x'], C['y'] - C['size'] * 1.3)
        star_burst(img, sx, sy, C['size'] * cam.zoom * 1.0, T)
    # saliva splash droplets on the bonk + on release
    for t0, (px0, py0) in ((1.25, (-86, 64)), (10.85, (-20, 84))):
        u = T - t0
        if 0 < u < 0.75:
            rng = np.random.default_rng(int(t0 * 10))
            for k in range(10):
                vx, vy = rng.uniform(-60, 60), rng.uniform(-110, -40)
                x, y = px0 + vx * u, py0 + vy * u + 160 * u * u
                sx, sy = cam.to_screen(x, y)
                r = max(1.0, 1.6 * cam.zoom * (1 - u))
                draw_dot(img, sx, sy, r + 0.8, hexc("#5f98a8"))
                draw_dot(img, sx, sy, r, hexc("#dff8fc"))
    bubbles(cam, img, T, n=3)
    # speed lines for crash zoom / whips / slide
    if 3.0 < T < 3.7:
        speed_lines(img, T, 1.0 - abs(T - 3.4) / 0.4, *cam.to_screen(-40, 90))
    for t0 in (7.05, 9.2):
        if t0 < T < t0 + 0.28:
            speed_lines(img, T, 1.0, radial=False, angle=math.pi if t0 < 9 else 0.0)
    if T > 13.4:
        speed_lines(img, T, clamp01((T - 13.4) * 2), radial=False, angle=0.2)
    # label: magnified view (scale cue)
    if 5.2 < T < 8.6:
        labels.append(dict(text='MAGNIFIED VIEW', x=W / 2, y=104, size=30, alpha=clamp01(min(T - 5.2, 8.6 - T) * 4)))
    return img


# =====================================================================
# SCENE 3a — low-angle tongue ride (perspective plane)
# =====================================================================
def render_tongue(u, labels):
    img = np.zeros((H, W, 3), np.float32)
    yh = 218 - 26 * u - 10 * math.sin(u * 3)
    vx = W / 2 + 18 * math.sin(u * 2.3)
    travel = 30 * u + 70 * u * u
    # ceiling (palate) above the horizon
    up = PY < yh
    dz = 2600 / (yh - PY + 2)
    wx = (PX - vx) * dz / 300
    rug = np.sin((dz + travel) * 0.12 + np.sin(wx * 0.04)) * 0.5 + 0.5
    fogc = clamp01(1 - dz / 900)
    col = shade(P['tissue'], (0.15 + 0.35 * rug) * fogc + 0.02)
    img[up] = col[up]
    # throat opening at the vanishing point
    tr = 22 + 34 * u * u
    d = np.sqrt(((PX - vx) / 1.25) ** 2 + (PY - (yh - 6)) ** 2)
    m = d < tr
    img[m] = shade(P['deep'], 0.1 + 0.6 * clamp01(d / tr) ** 3)[m]
    rim = (d >= tr) & (d < tr + 5)
    img[rim] = shade(P['tissue'], 0.55 + 0 * d)[rim]
    # uvula silhouette
    uy = PY - (yh - 6 - tr)
    uw = 6 * (1 + u) * np.sqrt(clamp01(uy / (tr * 0.75)))
    um = (np.abs(PX - vx) < uw) & (uy > 0) & (uy < tr * 0.75)
    img[um] = shade(P['tissue'], 0.42 + 0 * uy)[um]
    # tongue plane
    dn = PY >= yh
    z = 3600 / (PY - yh + 2)
    wx = (PX - vx) * z / 40
    wz = z + travel
    pap = vnoise(wx * 0.3, wz * 0.25)
    fung = (hash2(np.floor(wx / 6), np.floor(wz / 6)) > 0.9).astype(np.float32)
    groove = np.exp(-(wx / 5) ** 2)
    wave = np.exp(-((wz - (travel + 60 + 260 * ((u * 0.9) % 1))) / 40) ** 2)
    hgt = pap * 3 + fung * 3 - groove * 5 + wave * 8
    dif, sp = bump_light(hgt * clamp01(80 / z + 0.2), spec_pow=20)
    fog = clamp01(1 - z / 1400)
    t = (0.12 + 0.5 * dif + 0.2 * wave + 0.3 * sp) * fog + 0.04
    col = shade(P['tongue'], t)
    img[dn] = col[dn]
    # saliva sheet near camera flowing toward the throat
    sl = dn & (PY > yh + 60)
    st = vnoise(wx * 0.15, wz * 0.08)
    hl = sl & (st > 0.8) & (DITH > 0.75)
    img[sl] = img[sl] * 0.85 + hexc("#a8dce6") * 0.15
    img[hl] = hexc("#e2f8fc")
    # cast
    cam = Cam(W / 2, H / 2, 1.0)
    sw = []
    rng = np.random.default_rng(3)
    for i in range(6):
        k = (rng.uniform(0, 1) + u * 0.5) % 1.0
        y = yh + 10 + 120 * (1 - k) ** 2
        x = vx + rng.uniform(-120, 120) * (1 - k)
        sz = 2 + 6 * (1 - k)
        sw.append(new_swimmer('bg', x, y, math.atan2(yh - y, vx - x) + 0.4, size=sz, phase=u * 20 + i))
    bob = lambda f, a: a * math.sin(u * f)
    A = new_swimmer('A', 225 + bob(5, 6), 352 + bob(4, 5), -2.3, size=17, phase=u * 18, mouth='grin', brow=0.7, look=(1, -0.2))
    B = new_swimmer('B', 120 + bob(6, 5), 418 + bob(5, 6), -0.9 + bob(9, 0.15), size=16, phase=u * 22, mouth='o', open=1.35,
                    psize=0.55, sweat=1.0, brow=-0.7, look=(0.0, 1.0))
    C = new_swimmer('C', 240 + bob(4, 8), 470, u * 9.0, size=15, phase=u * 20, mouth='wavy', dizzy=1.0, t=u)
    for s in sw + [C, B, A]:
        draw_swimmer(img, cam, s)
    speed_lines(img, u, clamp01((u - 0.6) * 1.2), vx, yh)
    return img


# =====================================================================
# ANATOMY CUTAWAY (scene 3b overview + scene 7 reveal)
# =====================================================================
def tube_sdf(X, Y, pts, rads):
    d = np.full(X.shape, 1e9, np.float32)
    for i in range(len(pts) - 1):
        (ax, ay), (bx, by) = pts[i], pts[i + 1]
        dd, t = _seg_dist(X, Y, ax, ay, bx, by)
        dd = dd - (rads[i] + (rads[i + 1] - rads[i]) * t)
        d = np.minimum(d, dd)
    return d


def spline_pts(ctrl, n=24):
    ctrl = np.array(ctrl, np.float32)
    out = []
    for i in range(len(ctrl) - 1):
        p0 = ctrl[max(i - 1, 0)]
        p1, p2 = ctrl[i], ctrl[i + 1]
        p3 = ctrl[min(i + 2, len(ctrl) - 1)]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(ctrl[-1])
    return np.array(out)


ESO_PATH = spline_pts([(234, 196), (236, 260), (238, 330), (240, 400), (243, 436)], 10)
STOM_CTRL = [(244, 438), (266, 452), (280, 488), (276, 530), (248, 560), (205, 566), (176, 548), (164, 530)]
STOM_R = [8, 22, 31, 33, 30, 24, 15, 9]
STOM_PTS = spline_pts(STOM_CTRL, 8)
STOM_RAD = np.interp(np.linspace(0, len(STOM_R) - 1, len(STOM_PTS)), np.arange(len(STOM_R)), STOM_R)
FUNDUS = (262, 452)
INTEST = spline_pts([(164, 530), (150, 548), (160, 572), (215, 578), (262, 590), (250, 612), (190, 606), (130, 612), (110, 632), (150, 650)], 10)
PATH_PTS = np.concatenate([spline_pts([(122, 145), (165, 142), (205, 146), (226, 162), (232, 190)], 10), ESO_PATH,
                           spline_pts([(243, 436), (262, 470), (262, 515)], 8)])


def organ(img, d, pal, zoom, r0, base=0.18, amp=0.6, tex=None, spec=0.35, outline=True):
    m = d < 0
    if not m.any():
        return m
    h = np.sqrt(clamp01(-d / r0)) * r0 * zoom
    if tex is not None:
        h = h + tex * zoom
    dif, sp = bump_light(h, spec_pow=22)
    col = shade(pal, base + amp * dif + spec * sp)
    img[m] = col[m]
    if outline:
        e = (d >= 0) & (d < 1.0 / zoom)
        img[e] = OUTLINE
    return m


def render_cutaway(cam, T, swallow, labels, show_labels=0.0, path_glow=0.0, swimmers=None, churn=0.0, title=0.0):
    img = np.zeros((H, W, 3), np.float32)
    X, Y = cam.grid()
    z = cam.zoom
    # backdrop
    g = clamp01(Y / 700)
    img[:] = shade(P['body'], 0.05 + 0.25 * g + 0.15 * fbm(X * 0.01, Y * 0.01 + T * 0.02))
    motes = (hash2(np.floor(PX / 2), np.floor((PY + T * 6) / 2)) > 0.997)
    img[motes] = hexc("#4a3a60")
    # body silhouette (soft organic union)
    head = np.sqrt(((X - 192) / 80) ** 2 + ((Y - 108) / 84) ** 2) * 80 - 80
    face = np.sqrt(((X - 140) / 44) ** 2 + ((Y - 140) / 50) ** 2) * 44 - 44
    nose = np.sqrt(((X - 104) / 9) ** 2 + ((Y - 118) / 13) ** 2) * 9 - 9
    chin = np.sqrt(((X - 136) / 26) ** 2 + ((Y - 182) / 16) ** 2) * 20 - 20
    neck = np.maximum(np.abs(X - 214) - 38, np.abs(Y - 250) - 70)
    torso = np.maximum(np.abs(X - 186) - 150, np.abs(Y - 520) - 260)
    torso = np.where((np.abs(X - 186) - 150 > -60) & (Y < 330),
                     np.sqrt(np.maximum(np.abs(X - 186) - 90, 0) ** 2 + np.maximum(330 - Y, 0) ** 2) - 60 + 0 * X, torso)
    body = smin(smin(smin(smin(head, face, 14), nose, 6), chin, 10), smin(neck, torso, 30), 22)
    bm = body < 0
    bl = shade(P['body'], 0.55 + 0.35 * clamp01(-body / 40) * 0 + 0.3 * (1 - clamp01(-body / 25)))
    img[bm] = bl[bm]
    rim = (body >= -1.2 / z) & (body < 0.6 / z)
    img[rim] = hexc("#7a66a8")
    # diaphragm (faint dome)
    dia = np.abs(Y - (418 - 0.0022 * (X - 186) ** 2)) < 0.9 / z
    img[dia & bm & (np.abs(X - 186) < 140)] = hexc("#4a3a6a")
    # nasal cavity
    nas = np.sqrt(((X - 158) / 42) ** 2 + ((Y - 110) / 8) ** 2) * 8 - 8
    img[(nas < 0)] = shade(P['body'], 0.15 + 0 * X)[nas < 0]
    # oral cavity
    sw = swallow
    oc = np.sqrt(((X - 160) / 44) ** 2 + ((Y - 142) / (10 - 5 * sw)) ** 2) * 9 - 9
    img[oc < 0] = shade(P['deep'], 0.45 + 0 * X)[oc < 0]
    # pharynx lumen + wall
    ph_pts = [(222, 104), (230, 140), (233, 170), (234, 200)]
    phw = tube_sdf(X, Y, ph_pts, [12, 14, 14, 11])
    organ(img, phw, P['tissue'], z, 6, base=0.22, amp=0.45)
    phl = tube_sdf(X, Y, ph_pts, [6, 7, 7, 5])
    img[phl < 0] = shade(P['deep'], 0.4 + 0 * X)[phl < 0]
    # trachea / larynx (airway, in front of the esophagus)
    tr_pts = [(210, 196), (209, 260), (207, 330), (206, 380)]
    trw = tube_sdf(X, Y, tr_pts, [8, 8, 8, 7])
    rings = (np.sin(Y * 0.9) > 0.2).astype(np.float32)
    organ(img, trw, P['cart'], z, 4, base=0.15, amp=0.45, tex=rings * 0.8)
    trl = tube_sdf(X, Y, tr_pts, [3.5, 3.5, 3.5, 3])
    img[trl < 0] = shade(P['cart'], 0.05 + 0 * X)[trl < 0]
    # esophagus (behind the airway)
    ew = tube_sdf(X, Y, ESO_PATH, [9] * len(ESO_PATH))
    organ(img, ew, P['eso'], z, 5, base=0.25, amp=0.5, tex=(np.sin(Y * 0.7) > 0.6) * 0.6)
    el = tube_sdf(X, Y, ESO_PATH, [2.6] * len(ESO_PATH))
    img[el < 0] = shade(P['eso'], 0.08 + 0 * X)[el < 0]
    # stomach
    breathe = 1.0 + 0.04 * churn * math.sin(T * 6)
    sd = tube_sdf(X, Y, STOM_PTS, STOM_RAD * breathe)
    fund = np.sqrt((X - FUNDUS[0]) ** 2 + (Y - FUNDUS[1]) ** 2) - 20 * breathe
    sd = smin(sd, fund, 10)
    rug = np.sin((X * 0.25 + Y * 0.55) + 1.5 * np.sin(X * 0.08 + T * churn * 3)) * 0.5 + 0.5
    organ(img, sd, P['stom'], z, 16, base=0.2, amp=0.55, tex=rug * 2.0)
    sl = sd < -6
    fl = sl & (Y > 505 + 3 * np.sin(X * 0.1 + T * 2))
    img[fl] = img[fl] * 0.5 + shade(P['gastric'], 0.5 + 0.3 * vnoise(X * 0.2, Y * 0.2 + T))[fl] * 0.5
    # small intestine (continues beyond, dimmed)
    it = tube_sdf(X, Y, INTEST, [7] * len(INTEST))
    m = it < 0
    if m.any():
        dim = shade(P['stom'], 0.3 + 0.25 * clamp01(-it / 7))
        img[m] = (dim * 0.55 + img * 0.45)[m]
    # tongue
    tg = np.sqrt(((X - 160) / 44) ** 2 + ((Y - (162 - 6 * sw)) / 20) ** 2) * 20 - 20
    tb = np.sqrt(((X - (200 + 4 * sw)) / 20) ** 2 + ((Y - (176 - 4 * sw)) / 27) ** 2) * 20 - 20
    tng = smin(tg, tb, 8)
    pap = vnoise(X * 0.5, Y * 0.5)
    organ(img, tng, P['tongue'], z, 10, base=0.2, amp=0.55, tex=pap * 0.6)
    # palate + soft palate (elevates during swallow)
    hp = tube_sdf(X, Y, [(122, 131), (160, 127), (196, 128)], [2.6, 3.2, 3.2])
    organ(img, hp, P['tissue'], z, 2, base=0.45, amp=0.4)
    spe = (224, 146 - 18 * sw)
    sp_ = tube_sdf(X, Y, [(196, 129), ((196 + spe[0]) / 2 + 2, (129 + spe[1]) / 2 + 4 * (1 - sw)), spe], [3.8, 3.6, 2.6])
    organ(img, sp_, P['tissue'], z, 3, base=0.3, amp=0.5)
    # epiglottis (tilts down to cover the airway)
    ang = lerp(-1.25, 0.55, sw)
    ex0, ey0 = 214, 194
    ex1, ey1 = ex0 + 16 * math.cos(ang - math.pi / 2 + 0.0) * 1, ey0 + 16 * math.sin(ang - math.pi / 2)
    ep = tube_sdf(X, Y, [(ex0, ey0), (ex1, ey1)], [3.2, 2.2])
    organ(img, ep, P['tissue'], z, 2.5, base=0.4, amp=0.5)
    # lips + teeth
    for (lx, ly) in ((116, 137), (116, 151)):
        lp = np.sqrt(((X - lx) / 8) ** 2 + ((Y - ly) / 6) ** 2) * 6 - 6
        organ(img, lp, P['gum'], z, 4, base=0.3, amp=0.5)
    for (tx, ty) in ((125, 136), (125, 149)):
        td = np.maximum(np.abs(X - tx) - 3.5, np.abs(Y - ty) - 3.2) - 0.8
        organ(img, td, P['tooth'], z, 2, base=0.35, amp=0.5)
    # animated pathway (mouth -> throat -> esophagus -> stomach)
    if path_glow > 0:
        n = len(PATH_PTS)
        k = int(n * clamp01(path_glow))
        for i in range(0, k, 2):
            px_, py_ = PATH_PTS[i]
            sx, sy = cam.to_screen(px_, py_)
            on = ((i * 0.12 - T * 3.0) % 1.0) < 0.5
            draw_dot(img, sx, sy, max(0.9, 0.9 * z ** 0.5), hexc("#fff2c8") if on else hexc("#f2b45a"))
        if k > 1:
            hx, hy = cam.to_screen(*PATH_PTS[k - 1])
            draw_dot(img, hx, hy, 2.2 * z ** 0.5, WHITE)
    if swimmers:
        for s in swimmers:
            draw_swimmer(img, cam, s)
    # labels
    if show_labels > 0:
        L = [('MOUTH', (120, 150), (62, 196)), ('THROAT', (228, 150), (300, 160)),
             ('ESOPHAGUS', (238, 330), (306, 300)), ('STOMACH', (270, 500), (300, 600 - 40))]
        for i, (txt, anchor, lab) in enumerate(L):
            a = clamp01(show_labels * 4 - i * 0.8)
            if a <= 0:
                continue
            ax_, ay_ = cam.to_screen(*anchor)
            lx_, ly_ = lab
            if txt == 'STOMACH':
                lx_, ly_ = 290, 588
            if txt == 'MOUTH':
                lx_, ly_ = 66, 214
            draw_line(img, ax_, ay_, lx_, ly_ - 6, hexc("#d8cce8"), dash=(3, 0.6))
            draw_dot(img, ax_, ay_, 1.5, WHITE)
            labels.append(dict(text=txt, x=lx_, y=ly_, size=30, alpha=a))
    if title > 0:
        labels.append(dict(text='DIGESTIVE SYSTEM', x=W / 2, y=92, size=44, alpha=title, bold=True))
    return img


def render_swallow_overview(u, labels):
    """Scene 3b: brief accurate swallowing overview (tongue push, soft palate up, epiglottis down)."""
    sw = smooth(0.1, 0.8, u)
    cam = Cam(lerp(190, 222, ease_io(u / 2.1)), lerp(190, 205, ease_io(u / 2.1)), lerp(1.55, 2.3, ease_io(u / 2.1)), 0.0)
    # bolus with tiny swimmers moving along the pathway
    k = clamp01((u - 0.2) / 1.7)
    idx = int(lerp(4, 40, ease_io(k)))
    bx, by = PATH_PTS[min(idx, len(PATH_PTS) - 1)]
    sws = []
    rng = np.random.default_rng(9)
    for i in range(7):
        j = max(idx - i * 1, 0)
        x, y = PATH_PTS[j]
        x += rng.uniform(-3, 3)
        y += rng.uniform(-2, 2)
        nxt = PATH_PTS[min(j + 2, len(PATH_PTS) - 1)]
        a = math.atan2(nxt[1] - y, nxt[0] - x)
        kind = 'ABC'[i] if i < 3 else 'bg'
        sws.append(new_swimmer(kind, x, y, a, size=2.4, phase=u * 25 + i, eyes=False))
    img = render_cutaway(cam, u, sw, labels, swimmers=sws)
    # bolus glow
    sx, sy = cam.to_screen(bx, by)
    a = clamp01(min(u * 4, (2.1 - u) * 4))
    if u > 0.35:
        labels.append(dict(text='AIRWAY CLOSED', x=96, y=430, size=28, alpha=a))
        labels.append(dict(text='ESOPHAGUS', x=296, y=470, size=28, alpha=a))
        ax_, ay_ = cam.to_screen(209, 236)
        draw_line(img, ax_, ay_, 120, 418, hexc("#d8cce8"), dash=(3, 0.6))
        ex_, ey_ = cam.to_screen(236, 262)
        draw_line(img, ex_, ey_, 290, 458, hexc("#d8cce8"), dash=(3, 0.6))
    return img


# =====================================================================
# TUNNEL (pharynx slide + esophagus roller coaster + LES approach)
# =====================================================================
def render_tunnel(t, labels):
    """t = video time from T_S3C to T_S5 (excluding side-view window)."""
    u = t - T_S3C
    img = np.zeros((H, W, 3), np.float32)
    roll = 0.0
    if t > T_S4:
        v = t - T_S4
        roll = 0.55 * math.sin(v * 1.6) + 0.25 * math.sin(v * 3.3)
    else:
        roll = 0.25 * math.sin(u * 2.0)
    vx = W / 2 + 40 * math.sin(u * 1.3) + 25 * math.sin(u * 2.9)
    vy = H * 0.42 + 30 * math.sin(u * 1.7)
    speed = 60 + 50 * smooth(0, 1.2, u) + 30 * math.sin(u * 3.0) ** 2
    travel = 60 * u + 25 * u * u
    dx = PX - vx
    dy = PY - vy
    r = np.sqrt(dx * dx + dy * dy) + 0.5
    a = np.arctan2(dy, dx) + roll
    F = 150.0
    z1 = F / r
    trav = travel / 25.0
    w = z1 + trav
    P_ = 2.2
    ring = np.exp(-((((w - t * 0.9) % P_) - P_ / 2) ** 2) / 0.06)
    z2 = F * (1 - 0.28 * ring) / r
    w = 3.2 * np.log(z2 + 0.3) + trav
    folds = np.sin(a * 9 + 0.9 * np.sin(w * 1.3) + 0.8 * vnoise(a * 3, w * 0.8)) * 0.5 + 0.5
    hgt = folds * 3 + ring * 7 + fbm(a * 8, w * 3.0) * 2.5
    dif, sp = bump_light(hgt * np.clip(r / 50, 0.15, 2.5), L=(0.2, -0.5, 0.85), spec_pow=14)
    fog = np.exp(-z2 * 0.22)
    blend = smooth(T_S4 - 0.6, T_S4 + 0.6, t)
    pal_a, pal_b = P['tissue'], P['eso']
    tt = (0.08 + 0.5 * dif * (0.45 + 0.55 * folds) + 0.3 * sp + 0.1 * ring) * fog * 0.92
    col = shade(pal_a, tt) * (1 - blend) + shade(pal_b, tt) * blend
    img[:] = col
    # amber highlights from ahead + cyan wet glints
    gl = (sp > 0.7) & (fog > 0.35) & (DITH > 0.6)
    img[gl] = AMBER if t > T_S4 + 1 else hexc("#f6c2c0")
    cg = (sp > 0.9) & (fog > 0.5) & (DITH > 0.8)
    img[cg] = CYAN
    # fluid stream along the bottom of the tunnel
    fa = np.cos(a - math.pi / 2 - roll * 0)
    fm = (fa > 0.9) & (fog > 0.05) & (fog < 0.75)
    st = vnoise(a * 10, w * 2.0 - t * 4)
    img[fm & (st > 0.74) & (DITH > 0.6)] = hexc("#dff6fa")
    # vanishing point: darkness, then amber stomach glow ahead (LES)
    glow_amt = smooth(T_S4C - 0.2, T_S5 - 0.2, t)
    c = clamp01(1 - r / (14 + 110 * glow_amt)) * glow_amt
    img[:] = img * (1 - c[..., None] * 0.9) + shade(P['deep'], 0.0 * c)[...] * c[..., None] * 0.9 * (1 - glow_amt) \
        + shade(P['gastric'], c * 0.9)[...] * c[..., None] * 0.9 * glow_amt
    # LES sphincter face
    if t > T_S4C:
        v = t - T_S4C
        dL = max(80 - 34 * v - 6 * v * v, 0.4)
        R = F / dL
        q = r / R
        opn = 0.05 + 0.75 * smooth(0.6, 2.3, v)
        m = q < 1
        rf = np.sin(a * 11 + q * 3) * 0.5 + 0.5
        hh = (np.sqrt(clamp01(q - opn)) * 6 + rf * 3) * clamp01((q - opn) * 6)
        dif2, sp2 = bump_light(hh * 2, L=(0, 0, 1))
        sph = shade(P['eso'], (0.25 + 0.5 * dif2 + 0.3 * sp2) * clamp01(0.4 + 0.6 * (1 - q)) + 0.1)
        tm = m & (q >= opn)
        img[tm] = sph[tm]
        om = m & (q < opn)
        img[om] = shade(P['gastric'], 0.65 + 0.35 * (1 - q / max(opn, 1e-3)))[om]
        e = m & (np.abs(q - opn) < 0.02)
        img[e] = OUTLINE
    # characters riding the flow
    cam = Cam(W / 2, H / 2, 1.0)
    bob = lambda f, am, ph=0: am * math.sin(u * f + ph)
    pull = math.atan2(vy - 360, vx - 180)
    surge = 0.0
    if t > T_S4:
        surge = math.sin((t - T_S4) * 2.2) ** 8
    A = new_swimmer('A', 196 + bob(2.1, 22), 300 + bob(2.7, 14) - 14 * surge, pull + bob(3, 0.2), size=17, phase=u * 20,
                    mouth='grin', brow=0.6, look=(1, -0.2), brow_up=0.08)
    B = new_swimmer('B', 120 + bob(1.7, 16, 1), 372 + bob(2.3, 12, 2), pull + 0.3 + bob(5, 0.25), size=16, phase=u * 26,
                    mouth='o', open=1.35, psize=0.5, sweat=1.0, brow=-0.75, look=(0.2, 0.8))
    C = new_swimmer('C', 236 + bob(1.4, 20, 2), 432 + bob(2.0, 10, 1), u * 5.0, size=15, phase=u * 22,
                    mouth='o', dizzy=1.0, t=u, open=1.2)
    if t < T_S4:
        A['mouth'] = 'grin'
        A['open'] = 1.25
    if t > T_S4C + 0.6:
        A['mouth'] = 'smile'
        A['look'] = (0.0, -1.0)
        B['look'] = (0.0, -1.0)
    sws = []
    rng = np.random.default_rng(5)
    for i in range(5):
        ph = rng.uniform(0, 1)
        k = (ph + u * 0.35) % 1.0
        rr = 30 + 230 * k ** 1.6
        aa = rng.uniform(0, 6.28) + u * 0.3
        sws.append(new_swimmer('bg', vx + rr * math.cos(aa), vy + rr * math.sin(aa) * 1.2, aa + math.pi, size=2 + 9 * k ** 1.5,
                               phase=u * 20 + i))
    for s in sws + [C, B, A]:
        draw_swimmer(img, cam, s)
    speed_lines(img, t, 0.6 + 0.4 * surge, vx, vy)
    if T_S4 + 0.5 < t < T_S4B:
        labels.append(dict(text='PERISTALSIS', x=W / 2, y=112, size=40, alpha=clamp01(min(t - T_S4 - 0.5, T_S4B - t) * 4), bold=True))
    return img


def render_eso_side(t, labels):
    """Scene 4b: longitudinal cutaway — a contraction wave pushes the bolus down."""
    u = t - T_S4B
    img = np.zeros((H, W, 3), np.float32)
    bolus_y = 120 + 150 * u
    cam = Cam(0, bolus_y + 40, 1.0, 0.0)
    X, Y = cam.grid()
    yc = bolus_y - 70                       # contraction just behind (above) the bolus
    sq = np.exp(-((Y - yc) / 38) ** 2)
    sq2 = np.exp(-((Y - (yc - 260)) / 38) ** 2)
    bulge = np.exp(-((Y - bolus_y) / 55) ** 2)
    win = 70 - 52 * np.maximum(sq, sq2) + 10 * bulge + 3 * np.sin(Y * 0.07)
    ax_ = np.abs(X)
    # background (surrounding tissue)
    img[:] = shade(P['deep'], 0.25 + 0.3 * fbm(X * 0.02, Y * 0.02))
    # mucosa + muscle layers
    muc = (ax_ > win) & (ax_ < win + 14)
    mus = (ax_ >= win + 14) & (ax_ < win + 52)
    d_m = ax_ - win
    hm = np.sqrt(clamp01(d_m / 14)) * 6 + 2 * np.sin(Y * 0.3 + X * 0.05)
    dif, sp = bump_light(hm)
    img[muc] = shade(P['eso'], 0.35 + 0.45 * dif + 0.35 * sp)[muc]
    stri = (np.sin(Y * 0.55) * 0.5 + 0.5) * 0.8 + 0.2 * fbm(X * 0.1, Y * 0.1)
    act = np.maximum(sq, sq2)
    mt = 0.25 + 0.35 * stri + 0.35 * act
    img[mus] = shade(P['muscle'], mt)[mus]
    outer = (ax_ >= win + 52) & (ax_ < win + 54)
    img[outer | ((d_m > -1) & (d_m < 0.8))] = OUTLINE
    # lumen
    lum = ax_ < win
    img[lum] = shade(P['eso'], 0.06 + 0.1 * clamp01(1 - ax_ / 70))[lum]
    # bolus (saliva) with swimmers
    bm = lum & (((X / np.maximum(win - 2, 1)) ** 2 + ((Y - bolus_y) / 60) ** 2) < 1)
    img[bm] = img[bm] * 0.5 + hexc("#9fd0dc") * 0.5
    hl = bm & (vnoise(X * 0.2, Y * 0.1 - u * 3) > 0.72) & (DITH > 0.4)
    img[hl] = hexc("#e2f8fc")
    # arrows showing the push direction
    for k in range(3):
        ay = yc - 40 + ((u * 120 + k * 60) % 180)
        for sgn in (-1, 1):
            sx, sy = cam.to_screen(sgn * 120, ay)
            for j in range(6):
                draw_line(img, sx - 6 + j * 0, sy + j, sx + 6, sy + j, hexc("#f2b45a")) if False else None
            pts = [(sx - 7, sy - 4), (sx, sy + 4), (sx + 7, sy - 4)]
            draw_line(img, *pts[0], *pts[1], hexc("#f2b45a"), w=2)
            draw_line(img, *pts[1], *pts[2], hexc("#f2b45a"), w=2)
    sws = []
    for i, (kind, dx, dy) in enumerate((('A', 0, 10), ('B', -22, -14), ('C', 20, -26), ('bg', -10, 30), ('bg', 18, 16), ('bg', -26, 8))):
        sws.append(new_swimmer(kind, dx + 3 * math.sin(u * 4 + i), bolus_y + dy, math.pi / 2 + 0.3 * math.sin(u * 3 + i),
                               size=7.5 if kind != 'bg' else 5, phase=u * 20 + i, mouth='o', open=1.2,
                               dizzy=1.0 if kind == 'C' else 0.0, t=u))
    for s in sws:
        draw_swimmer(img, cam, s)
    labels.append(dict(text='PERISTALSIS', x=W / 2, y=112, size=40, alpha=clamp01(min(u * 5, (T_S4C - t) * 5)), bold=True))
    return img


# =====================================================================
# STOMACH (scene 5)
# =====================================================================
LES_POS = (0.0, -430.0)
POOL_Y = 150.0


def stomach_cast(t):
    u = t - T_S5
    S = []
    fall = clamp01(u / 2.5)
    for i, (kind, dx, sz) in enumerate((('A', 20, 11.5), ('B', -30, 11.0), ('C', 50, 11.0))):
        delay = 0.15 * i
        f = clamp01((u - delay) / 2.6)
        y = lerp(LES_POS[1] + 20, POOL_Y - 6, ease_in(f, 1.7))
        x = dx * f * 1.6 + 8 * math.sin(u * 2 + i)
        land = u - delay - 2.6
        if land > 0:
            y = POOL_Y - 6 + 4 * math.sin(u * 2.2 + i) + 6 * math.exp(-land * 3) * math.sin(land * 12)
            x = dx * 1.6 + 10 * math.sin(u * 0.7 + i)
        ang = math.pi / 2 * (1 - smooth(0, 1, land if land > 0 else -1)) + 0.1 * math.sin(u * 3 + i)
        if kind == 'C' and land < 0:
            ang = u * 6
        s = new_swimmer(kind, x, y, ang, size=sz, phase=u * (14 - 6 * smooth(4, 8, u)) + i, t=u)
        S.append(s)
    A, B, C = S
    # expressions: optimism -> concern
    A.update(mouth='grin', brow=0.6, look=(0.6, -0.6), open=1.2)
    B.update(mouth='o', open=1.3, psize=0.6, brow=-0.6, look=(-0.6, -0.4))
    C.update(mouth='o', dizzy=1.0 if u < 3.0 else 0.0, open=1.2)
    if u > 2.8:
        A.update(mouth='smile', open=0.12 if u < 4.6 else 1.0, lid=0.0, look=(0.0, -1.0))   # floating, relaxed "pool day"
        A['ang'] = -0.15 + 0.1 * math.sin(u * 2)
        B.update(look=(1.0, 0.2) if (u % 1.4) < 0.7 else (-1.0, 0.2), mouth='wavy', sweat=1.0)
        C.update(mouth='smile', look=(0.5, -0.8))
    if u > 4.6:
        A.update(mouth='flat', brow=-0.2, look=(-0.6, 0.6), open=1.25)
        C.update(mouth='o', look=(-0.8, 0.4), open=1.3, brow=-0.5)
    if u > 6.0:
        A.update(mouth='o', brow=-0.6, psize=0.6)
        B.update(mouth='o', psize=0.5, open=1.4)
        C.update(mouth='wavy', brow=-0.6)
    for s in S:
        s['amp'] = 0.55 - 0.2 * smooth(5, 8.5, u)
    # bg swimmers falling in
    rng = np.random.default_rng(11)
    for i in range(9):
        d0 = rng.uniform(0.3, 2.5)
        f = clamp01((u - d0) / 2.4)
        if f <= 0:
            continue
        dx = rng.uniform(-200, 200)
        y = lerp(LES_POS[1] + 15, POOL_Y + rng.uniform(-10, 40), ease_in(f, 1.5))
        S.append(new_swimmer('bg', dx * f + 10 * math.sin(u + i), y, math.pi / 2 * (1 - f) + rng.uniform(-0.4, 0.4),
                             size=rng.uniform(6, 8), phase=u * 12 + i, mouth='o'))
    return S[3:] + S[:3]


def stomach_cam(t):
    u = t - T_S5
    if u < 0.7:
        q = ease_out(u / 0.7, 2)
        return Cam(0, lerp(-400, -330, q), lerp(3.2, 2.2, q), 0.0)
    if u < 3.2:
        q = ease_io((u - 0.7) / 2.5)
        return Cam(lerp(0, 10, q), lerp(-330, -40, q), lerp(2.2, 0.62, q ** 0.7), lerp(0.0, -0.08, q))
    if u < 5.6:
        q = ease_io((u - 3.2) / 2.4)
        return Cam(lerp(10, 25, q), lerp(-40, 60, q), lerp(0.62, 1.1, q), lerp(-0.08, 0.05, q))
    q = ease_io((u - 5.6) / 2.9)
    return Cam(lerp(25, 30, q), lerp(60, 130, q), lerp(1.1, 2.6, q), lerp(0.05, 0.0, q))


def render_stomach(t, labels):
    u = t - T_S5
    cam = stomach_cam(t)
    img = np.zeros((H, W, 3), np.float32)
    # back wall with huge rugae (parallax 0.45)
    X, Y = cam.layer(0.45)
    ru = np.sin(X * 0.035 + 1.8 * np.sin(Y * 0.012 + u * 0.4) + 0.8 * fbm(X * 0.01, Y * 0.01)) * 0.5 + 0.5
    hgt = ru ** 2 * 14 + fbm(X * 0.05, Y * 0.05) * 3
    dif, sp = bump_light(hgt * cam.zoom ** 0.45, spec_pow=16)
    fog = clamp01(0.55 + 0.45 * (1 - np.abs(Y + 40) / 600))
    img[:] = shade(P['stom'], (0.08 + 0.42 * dif + 0.25 * sp) * fog)
    # atmospheric haze
    hz = vnoise(X * 0.004 + u * 0.05, Y * 0.006)
    img[:] = img * (0.85 + 0.15 * hz[..., None]) + hexc("#a8503a") * (0.12 * hz[..., None])
    # side walls (mid layer)
    X, Y = cam.grid()
    br = 1 + 0.025 * math.sin(u * 1.6)
    e = np.sqrt((X / (360 * br)) ** 2 + ((Y + 40) / (520 * br)) ** 2)
    wall = e > 1
    fold = np.sin(np.arctan2(Y + 40, X) * 26 + 2 * np.sin(e * 6 + u * 0.8)) * 0.5 + 0.5
    hw = np.sqrt(clamp01((e - 1) * 6)) * 18 * cam.zoom + fold * 5 * cam.zoom
    dif, sp = bump_light(hw, spec_pow=20)
    img[wall] = shade(P['stom'], 0.18 + 0.5 * dif + 0.4 * sp)[wall]
    img[(e > 1) & (e < 1 + 1.2 / (400 * cam.zoom))] = OUTLINE
    # LES opening in the ceiling
    ld = np.sqrt(((X - LES_POS[0]) / 46) ** 2 + ((Y - LES_POS[1]) / 26) ** 2)
    lm = ld < 1.6
    ra = np.arctan2(Y - LES_POS[1], X - LES_POS[0])
    hl_ = (np.sin(ra * 12) * 0.5 + 0.5) * 3 + np.sqrt(clamp01(ld - 0.45)) * 8
    dif, sp = bump_light(hl_ * cam.zoom, spec_pow=18)
    img[lm] = shade(P['eso'], 0.25 + 0.45 * dif + 0.3 * sp)[lm]
    op = 0.45 * (1 - smooth(1.5, 4.0, u)) + 0.08
    img[ld < op] = shade(P['deep'], 0.2 + 0 * X)[ld < op]
    # suspended digestive material (muted blobs) + atmospheric motes
    rng = np.random.default_rng(21)
    for i in range(14):
        bx = rng.uniform(-300, 300) + 12 * math.sin(u * 0.4 + i)
        by = rng.uniform(-300, 300) + 8 * math.sin(u * 0.5 + i * 2)
        br_ = rng.uniform(8, 22)
        sx, sy = cam.to_screen(bx, by)
        rr = br_ * cam.zoom
        if -rr < sx < W + rr and -rr < sy < H + rr and rr < 220:
            x0, x1 = int(max(sx - rr * 1.4, 0)), int(min(sx + rr * 1.4, W))
            y0, y1 = int(max(sy - rr * 1.4, 0)), int(min(sy + rr * 1.4, H))
            if x1 > x0 and y1 > y0:
                py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                d = np.sqrt((px - sx) ** 2 + (py - sy) ** 2) / rr + 0.35 * (vnoise(px / rr * 2 + i * 5, py / rr * 2) - 0.5)
                m = d < 1
                hh = np.sqrt(clamp01(1 - d)) * rr
                dd, ss = bump_light(hh)
                sub = img[y0:y1, x0:x1]
                c = shade(P['gastric'], 0.15 + 0.45 * dd + 0.25 * ss, DITH[y0:y1, x0:x1])
                sub[m] = sub[m] * 0.35 + c[m] * 0.65
    # gastric fluid pool
    ys = POOL_Y + 6 * np.sin(X * 0.03 - u * 1.5) + 4 * np.sin(X * 0.011 + u * 0.9)
    pm = (Y > ys) & ~wall
    dep = clamp01((Y - ys) / 300)
    fl = shade(P['gastric'], 0.55 - 0.4 * dep + 0.06 * vnoise(X * 0.03 + u * 0.3, Y * 0.05))
    img[pm] = img[pm] * 0.35 + fl[pm] * 0.65
    sf = (np.abs(Y - ys) < 1.2 / cam.zoom) & ~wall
    img[sf] = hexc("#f6d08a")
    cau = pm & (vnoise(X * 0.06 - u * 0.8, Y * 0.12) > 0.82) & (DITH > 0.7) & (dep < 0.25)
    img[cau] = hexc("#f2c070")
    # symbolic acid (H+) sparks and enzyme particles
    acid_amt = smooth(2.0, 4.5, u)
    rng = np.random.default_rng(33)
    for i in range(int(70 * acid_amt)):
        px0 = rng.uniform(-340, 340)
        py0 = rng.uniform(-60, 420)
        x = px0 + 10 * math.sin(u * 1.3 + i)
        y = py0 - (u * 18 + i * 7) % 300 * 0.3
        sx, sy = cam.to_screen(x, y)
        if 0 <= sx < W - 2 and 1 <= sy < H - 2:
            c = hexc("#e8f4d8") if i % 2 else hexc("#fff0c0")
            r = 1 if cam.zoom < 1.5 else 2
            for dx_, dy_ in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
                xi, yi = int(sx + dx_), int(sy + dy_)
                if 0 <= xi < W and 0 <= yi < H:
                    img[yi, xi] = c
    enz_amt = smooth(3.0, 5.5, u)
    for i in range(int(16 * enz_amt)):
        px0 = rng.uniform(-240, 260)
        py0 = rng.uniform(40, 300)
        # drift toward the characters near the end
        tx, ty = 30, POOL_Y
        k = smooth(5.5, 8.5, u) * 0.55
        x = lerp(px0, tx + (px0 - tx) * 0.25, k) + 8 * math.sin(u * 1.1 + i)
        y = lerp(py0, ty + (py0 - ty) * 0.25, k) + 6 * math.cos(u * 0.9 + i)
        draw_enzyme(img, cam, x, y, 7.0, u * 4 + i)
    cast = stomach_cast(t)
    for s in cast:
        draw_swimmer(img, cam, s)
    return img


def draw_enzyme(img, cam, x, y, r, ph):
    """Symbolic digestive enzyme: a soft lavender protein blob with an opening 'active site'."""
    sx, sy = cam.to_screen(x, y)
    rr = r * cam.zoom
    if not (-rr < sx < W + rr and -rr < sy < H + rr) or rr < 1:
        return
    x0, x1 = int(max(sx - rr - 2, 0)), int(min(sx + rr + 2, W))
    y0, y1 = int(max(sy - rr - 2, 0)), int(min(sy + rr + 2, H))
    if x1 <= x0 or y1 <= y0:
        return
    py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = px - sx, py - sy
    d = np.sqrt(dx * dx + dy * dy) / rr
    a = np.arctan2(dy, dx)
    lump = 1 + 0.12 * np.sin(a * 5 + ph)
    gap = 0.35 + 0.25 * (0.5 + 0.5 * math.sin(ph * 1.7))
    cut = np.abs(((a - ph * 0.3) + math.pi) % (2 * math.pi) - math.pi) < gap
    m = (d < lump) & ~cut
    o = (d < lump + 1.2 / rr) & ~m & ~cut
    sub = img[y0:y1, x0:x1]
    hh = np.sqrt(clamp01(1 - d)) * rr
    dd, ss = bump_light(hh)
    pal = ramp_arr(["#3a2848", "#5c4070", "#80609a", "#a488bc", "#c8b0d8"])
    c = shade(pal, 0.2 + 0.6 * dd + 0.3 * ss, DITH[y0:y1, x0:x1])
    sub[o] = OUTLINE
    sub[m] = c[m]


# =====================================================================
# SCENE 6 — cellular-scale breakdown (gentle, time compressed)
# =====================================================================
def render_cells(t, labels, particles):
    u = t - T_S6
    img = np.zeros((H, W, 3), np.float32)
    cam = Cam(W / 2, H / 2 + 8 * math.sin(u * 0.4) - 14 * smooth(6.5, 9.2, u), 1.0 + 0.05 * u / 9 - 0.25 * smooth(7, 9.2, u), 0.02 * math.sin(u * 0.3))
    X, Y = cam.grid()
    # fluid backdrop with soft bokeh
    g = clamp01((Y + 100) / 800)
    img[:] = shade(P['gastric'], 0.12 + 0.28 * g + 0.18 * fbm(X * 0.006 + u * 0.03, Y * 0.006))
    rug = np.sin(X * 0.02 + 2 * np.sin(Y * 0.01)) * 0.5 + 0.5
    img[:] = img * (0.85 + 0.15 * rug[..., None])
    rng = np.random.default_rng(55)
    for i in range(18):
        bx, by = rng.uniform(0, W), rng.uniform(0, H)
        bx += 6 * math.sin(u * 0.5 + i)
        by -= (u * 6 + i * 13) % 50
        r = rng.uniform(4, 12)
        draw_dot(img, bx, by, r, img[int(min(max(by, 0), H - 1)), int(min(max(bx, 0), W - 1))] * 1.25)
    # characters (large) — movement slows, then gentle breakdown
    slow = 1 - smooth(0.2, 1.6, u)
    dis = smooth(2.6, 7.4, u)
    lay = [('A', 196, 178, -0.2, 34), ('B', 140, 310, -0.05, 33), ('C', 214, 432, 0.12, 32)]
    for i, (kind, x, y, ang, sz) in enumerate(lay):
        x0 = x + 5 * math.sin(u * 0.8 + i) * (0.4 + slow)
        y0 = y + 4 * math.cos(u * 0.7 + i) - 6 * smooth(3, 8, u)
        s = new_swimmer(kind, x0, y0, ang + 0.04 * math.sin(u + i), size=sz, phase=(u * 10) * slow + i * 1.3 + 2.0 * (1 - slow) * 0,
                        amp=0.15 + 0.45 * slow, t=u)
        s['amp'] = 0.12 + 0.43 * slow
        s['phase'] = 6 * (u - (u - 1.6) * (u > 1.6)) * (1.0) + i
        # expressions: confused -> tired -> peaceful
        if u < 1.2:
            s.update(mouth='wavy', brow=-0.5, look=(-0.5, -0.3), open=1.1)
        elif u < 2.6:
            s.update(mouth='flat', brow=-0.3, lid=0.35, look=(0, 0.4), open=1.0)
        else:
            s.update(mouth='calm', open=0.05, brow=-0.15)
        delay = i * 0.45
        s['dissolve'] = smooth(2.6 + delay, 7.2 + delay * 0.5, u)
        s['fade'] = smooth(1.0, 5.0, u)
        draw_swimmer(img, cam, s, particles=particles)
    # acid sparks + enzymes nudging membranes
    rng = np.random.default_rng(66)
    for i in range(60):
        x = rng.uniform(0, W) + 10 * math.sin(u * 1.5 + i)
        y = (rng.uniform(0, H) - u * 14 * (0.5 + rng.uniform(0, 1))) % H
        c = hexc("#e8f4d8") if i % 2 else hexc("#fff0c0")
        xi, yi = int(x), int(y)
        for dx_, dy_ in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= xi + dx_ < W and 0 <= yi + dy_ < H:
                img[yi + dy_, xi + dx_] = c
    for i, (ex, ey) in enumerate(((120, 150), (282, 240), (80, 400), (300, 380), (250, 520))):
        k = smooth(0.0, 3.0, u)
        draw_enzyme(img, cam, ex + 14 * math.sin(u * 0.9 + i) * (1 - k * 0.5), ey + 10 * math.cos(u * 0.7 + i), 12, u * 3 + i)
    draw_particles(img, particles, u)
    if 0.6 < u < 7.6:
        labels.append(dict(text='TIME COMPRESSED', x=W / 2, y=104, size=30, alpha=clamp01(min(u - 0.6, 7.6 - u) * 3)))
    return img


# =====================================================================
# SCENE 7 + 8 — scientific reveal, then the loop return
# =====================================================================
def reveal_cam(t):
    if t < T_S8:
        u = t - T_S7
        q = ease_out(u / 2.6, 3)
        z = math.exp(lerp(math.log(14.0), math.log(1.0), q))
        cx = lerp(262, 186, q)
        cy = lerp(512, 306, q)
        return Cam(cx + 2 * math.sin(u * 0.6), cy + 2 * math.cos(u * 0.5), z, lerp(0.25, 0.0, q))
    u = t - T_S8
    q = ease_in(u / (T_LOOPIN + 0.35 - T_S8), 2.6)
    z = math.exp(lerp(0.0, math.log(22.0), q))
    return Cam(lerp(186, 150, ease_io(min(u / 1.2, 1))), lerp(330, 142, ease_io(min(u / 1.2, 1))), z, 0.0)


def render_reveal(t, labels):
    cam = reveal_cam(t)
    u = t - T_S7
    show = clamp01((u - 1.2) / 1.6) if t < T_S8 else clamp01(1 - (t - T_S8) * 2.5)
    pg = clamp01((u - 0.9) / 2.2)
    churn = smooth(2.6, 3.4, u) * (1 - smooth(5.0, 6.0, u))
    title = clamp01((u - 0.6) * 3) if t < T_S8 else clamp01(1 - (t - T_S8) * 3)
    img = render_cutaway(cam, t, 0.0, labels, show_labels=show, path_glow=pg, churn=churn, title=title)
    if t > T_S8:
        speed_lines(img, t, clamp01((t - T_S8) * 1.2), *cam.to_screen(150, 142))
    return img
