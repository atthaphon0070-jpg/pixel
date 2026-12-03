"""Top-down close-up: right hand resting palm-down on the wooden table.
Palm down, fingers pointing away from the viewer -> thumb on the LEFT,
little finger on the RIGHT."""
import math
import numpy as np
from engine import *
from world_arm import SKIN, WOOD

WRIST = np.array([186.0, 408.0])
FING = {  # knuckle x, knuckle y, length, radius, base angle (deg from vertical)
    'index': (150.0, 302.0, 74.0, 10.6, -8),
    'middle': (176.0, 293.0, 82.0, 11.0, -1.5),
    'ring': (202.0, 298.0, 77.0, 10.6, 5),
    'little': (226.0, 314.0, 60.0, 9.4, 13),
}

def finger_geom(name, t, flex):
    kx, ky, ln, r, a0 = FING[name]
    i = ['index', 'middle', 'ring', 'little'].index(name)
    ph = t * 2.4 - i * 0.55
    f = flex * (0.5 + 0.5 * math.sin(ph))
    spread = flex * 2.5 * math.sin(ph * 0.5 + 1)
    ang = math.radians(a0 + spread)
    d = np.array([math.sin(ang), -math.cos(ang)])
    # flexion foreshortens the finger seen from above
    L1 = ln * 0.45 * (1 - 0.18 * f)
    L2 = ln * 0.30 * (1 - 0.55 * f)
    L3 = ln * 0.25 * (1 - 0.85 * f)
    k = np.array([kx, ky])
    j1 = k + d * L1
    j2 = j1 + d * L2
    tip = j2 + d * L3
    return [(k, j1, r, r * 0.95), (j1, j2, r * 0.95, r * 0.88), (j2, tip, r * 0.88, r * 0.8)], f

def thumb_geom(t, flex):
    ph = t * 2.4 + 0.8
    f = flex * (0.5 + 0.5 * math.sin(ph))
    b = np.array([146.0, 380.0])
    j = b + np.array([-26.0, -26.0 + 4 * f])
    tip = j + np.array([-11.0 + 6 * f, -26.0 + 8 * f])
    return [(b, j, 13.5, 11.5), (j, tip, 11.5, 10.0)]

def draw_hand_scene(fr, cam, X, Y, t, st):
    """st: tingle, calm, flex, feedback"""
    z = cam.zoom
    # tabletop (top view planks along y)
    seam = np.abs(((X + 30) % 92) - 46) > 45.2
    grain = noise(X * 0.6, Y * 0.04, 1.0, 1)
    warp = noise(X * 0.05, Y * 0.01, 1.0, 0)
    rings = 0.5 + 0.5 * np.sin(X * 0.55 + warp * 16 + grain * 3)
    light = np.exp(-(((X - 250) / 230) ** 2 + ((Y - 160) / 300) ** 2))
    v = 0.28 + 0.16 * rings + 0.1 * (grain - 0.5) + 0.3 * light - 0.2 * seam
    fr.C[:] = ramp(v, WOOD)
    # mug (top view) bottom-right, cropped
    dm, mu, mv = circle(X, Y, 330, 520, 46)
    fr.put((dm + 8) < 0, hexc('0e0604'), 0.35)
    fr.put(dm < 0, ramp(0.5 + 0.4 * clamp01(-(mu + mv) * 0.5), [hexc('8a8476'), hexc('d8d0bc'), hexc('f6f0e0')]), 1)
    dc, cu, cv = circle(X, Y, 330, 520, 37)
    fr.put(dc < 0, ramp(0.35 + 0.25 * np.sin(np.hypot(cu, cv) * 10 + t), [hexc('1a0c06'), hexc('3a1e10'), hexc('5a3218')]), 1)
    flex = st.get('flex', 0.0)
    segs = []
    for nm in FING:
        g, f = finger_geom(nm, t, flex)
        segs.append((nm, g, f))
    th = thumb_geom(t, flex)
    # soft shadow
    def hand_sdf(ox, oy):
        d, _, _, _ = capsule(X - ox, Y - oy, (186, 640), WRIST, 36, 32)
        dp, _, _ = ellipse(X - ox, Y - oy, 188, 350, 52, 54)
        d = smin(d, dp, 14)
        for (nm, g, f) in segs:
            for (a, b, ra, rb) in g:
                dd, _, _, _ = capsule(X - ox, Y - oy, a, b, ra, rb)
                d = smin(d, dd, 3)
        for (a, b, ra, rb) in th:
            dd, _, _, _ = capsule(X - ox, Y - oy, a, b, ra, rb)
            d = smin(d, dd, 6)
        return d
    dsh = hand_sdf(-9, 11)
    fr.put(dsh < 0, hexc('1a0a04'), 0.45)
    fr.put((dsh > 0) & (dsh < 4), hexc('1a0a04'), 0.2)
    # forearm + palm (dorsal)
    d1, h1, s1, n1 = capsule(X, Y, (186, 640), WRIST, 36, 32)
    dp, pu, pv = ellipse(X, Y, 188, 350, 52, 54)
    dhand = smin(d1, dp, 14)
    df1 = cyl_shade(s1, n1)[0]
    dfp, _, _ = sph_shade(pu * 0.7, pv * 0.6)
    w = clamp01(0.5 + (d1 - dp) / 14)
    diff = df1 * (1 - w) + dfp * w
    tex = noise(X, Y, 0.6, 2)
    col = ramp(0.25 + 0.6 * diff + 0.06 * (tex - 0.5), SKIN)
    # tendons on the back of the hand
    for (nm, g, f) in segs:
        k = g[0][0]
        tdd, th_, ts_, tn_ = capsule(X, Y, (187, 400), k, 2.6, 2.2)
        col = np.where(((tdd < 0) & (dp < 0))[..., None], col * (1.04 + 0.04 * f), col)
    fr.put(dhand < 0, col, 1)
    fr.outline(dhand, z, hexc('3a1a10'), 0.8)
    # thumb
    for (a, b, ra, rb) in th:
        dd, hh, s, n = capsule(X, Y, a, b, ra, rb)
        fr.put(dd < 0, ramp(0.25 + 0.6 * cyl_shade(s, n)[0], SKIN), 1)
        fr.outline(dd, z, hexc('3a1a10'), 0.8)
    a, b, ra, rb = th[-1]
    dn_, _, _, _ = capsule(X, Y, b - (b - a) * 0.28, b - (b - a) * 0.05, ra * 0.55, rb * 0.55)
    fr.put(dn_ < 0, hexc('f0c0b0'), 0.9)
    # fingers
    fmask = {}
    for (nm, g, f) in segs:
        dfin = np.full(X.shape, 1e9, np.float32)
        for j, (a, b, ra, rb) in enumerate(g):
            dd, hh, s, n = capsule(X, Y, a, b, ra, rb)
            c = ramp(0.25 + 0.6 * cyl_shade(s, n)[0] - 0.12 * f * (j > 0), SKIN)
            fr.put(dd < 0, c, 1)
            # knuckle crease
            kd = np.hypot(X - a[0], Y - a[1])
            fr.put((dd < 0) & (np.abs(kd - ra * 0.9) < 0.6 / z + 0.15) & (j > 0), hexc('8a4a32'), 0.6)
            dfin = np.minimum(dfin, dd)
        fr.outline(dfin, z, hexc('3a1a10'), 0.9)
        a, b, ra, rb = g[-1]
        nl = np.linalg.norm(b - a) + 1e-6
        dn_, _, _, _ = capsule(X, Y, b - (b - a) / nl * min(nl * 0.7, 9), b - (b - a) / nl * 1.5, rb * 0.62, rb * 0.55)
        fr.put(dn_ < 0, hexc('f2c8b8'), 0.9)
        fr.outline(dn_, z, hexc('b07a6a'), 0.6)
        fmask[nm] = (dfin < 0, g)
    # knuckle highlights
    for (nm, g, f) in segs:
        k = g[0][0]
        dk, ku, kv = circle(X, Y, k[0], k[1] + 4, 6.5)
        fr.put(dk < 0, hexc('f4c4a0'), 0.25)
    # tingling on little finger + ulnar half of ring finger
    tg = st.get('tingle', 0.0)
    calm = st.get('calm', 0.0)
    if tg > 0:
        little = fmask['little'][0]
        rm, rg = fmask['ring']
        k = rg[0][0]
        tip = rg[-1][1]
        dirv = (tip - k) / (np.linalg.norm(tip - k) + 1e-6)
        side = (X - k[0]) * dirv[1] * -1 + (Y - k[1]) * dirv[0]
        ring_half = rm & (side < 0)   # toward the little finger (right)
        reg = little | ring_half
        gold = hexc('ffc23a') * (1 - calm) + hexc('5ae0c8') * calm
        fr.put(reg, gold, 0.4 * tg)
        fr.glow(reg * 0.35 * tg, gold)
        sp = hash1(np.floor(X * 0.9) * 13.1 + np.floor(Y * 0.9) * 7.7 + math.floor(t * 14) * 3.3)
        spark = reg & (sp > 1 - 0.25 * tg)
        fr.put(spark, hexc('fff6d0'), 1.0)
        fr.glow(spark * 0.6 * tg, gold)
    fb = st.get('feedback', 0.0)
    if fb > 0:
        for (nm, g, f) in segs:
            tip = g[-1][1]
            dd = np.hypot(X - tip[0], Y - tip[1])
            ph = (t * 0.9 + ['index', 'middle', 'ring', 'little'].index(nm) * 0.2) % 1.0
            ring = np.abs(dd - (6 + ph * 22)) < 0.7 / z + 0.3
            fr.put(ring, hexc('8af0e0'), fb * (1 - ph) * 0.8)
            fr.glow(ring * fb * (1 - ph) * 0.3, hexc('5ae0c8'))
    # warm light grade
    lightm = np.exp(-(((X - 260) / 260) ** 2 + ((Y - 120) / 320) ** 2))
    fr.C *= (0.8 + 0.35 * lightm)[..., None]
