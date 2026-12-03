"""Semi-transparent body: brain, spinal cord, ulnar nerve route, hand sensory map.

Figure faces the viewer; its RIGHT arm is on the viewer's left, palm forward
(anatomical position): thumb lateral (viewer-left), little finger medial
(toward the body, viewer-right).  Ulnar nerve runs on the medial side and
passes behind the medial epicondyle.
"""
import math
import numpy as np
from engine import *

HEAD = (236.0, 78.0, 34.0, 42.0)
SH_R = np.array([170.0, 168.0])
ELB = np.array([131.0, 272.0])
WRI = np.array([115.0, 358.0])
_fd = (WRI - ELB) / np.linalg.norm(WRI - ELB)
FA = _fd                                   # forearm axis (down)
LAT = np.array([FA[1], -FA[0]])            # lateral (thumb side, viewer-left)
if LAT[0] > 0:
    LAT = -LAT
MED = -LAT

def hp(a, l):
    """hand-local point: a along axis from wrist, l lateral(+)/medial(-)"""
    return WRI + FA * a + LAT * l

PALM_C = hp(24, 0)
KNUCK_A = 46.0
FINGERS = {  # name: (lateral offset at knuckle, length, radius, splay)
    'index': (11.8, 33.0, 4.0, 0.08),
    'middle': (4.0, 37.0, 4.2, 0.02),
    'ring': (-3.9, 34.5, 4.0, -0.04),
    'little': (-11.3, 27.5, 3.5, -0.11),
}

def finger_seg(name, curl=0.0):
    off, ln, r, spl = FINGERS[name]
    base = hp(KNUCK_A - 3, off)
    ang = math.atan2(FA[1], FA[0]) - spl
    d = np.array([math.cos(ang), math.sin(ang)])
    tip = base + d * ln
    return base, tip, r

NERVE_PATH = [(236, 92), (232, 130), (229, 160), (222, 178), (200, 190), (178, 204),
              (165, 222), (157, 245), (146, 262), tuple(ELB + MED * 7 + FA * 2),
              tuple(ELB + MED * 6 + FA * 26), tuple(WRI + MED * 6 - FA * 14), tuple(hp(10, -9)),
              tuple(hp(28, -11)), tuple(hp(KNUCK_A, -11.4)), tuple(hp(KNUCK_A + 22, -11.8 - 2.2))]
NERVE_B = Tube(NERVE_PATH, [2.2, 2.4, 2.4, 2.0, 1.9, 1.9, 1.9, 1.9, 1.9, 2.0, 1.8, 1.6, 1.5, 1.3, 1.1, 0.9], n=10)
_rb = finger_seg('ring')
RING_BR = Tube([tuple(hp(28, -10)), tuple(hp(KNUCK_A - 2, -6.0)), tuple(hp(KNUCK_A + 20, -6.3))], [1.1, 1.0, 0.8], n=8)

def _u_near(p):
    d = np.hypot(NERVE_B.P[:, 0] - p[0], NERVE_B.P[:, 1] - p[1])
    return float(NERVE_B.cum[np.argmin(d)])

U_ELB = _u_near(ELB + MED * 7)
U_NECK = _u_near((222, 178))
U_BRAIN = 0.0

def palm_sdf(X, Y):
    rel_l = (X - WRI[0]) * LAT[0] + (Y - WRI[1]) * LAT[1]
    rel_a = (X - WRI[0]) * FA[0] + (Y - WRI[1]) * FA[1]
    # rounded rectangle in hand-local coords (a: 2..46, l: -15..15)
    qa = np.abs(rel_a - 24) - 19
    ql = np.abs(rel_l - 0.5) - 13.5
    return np.hypot(np.maximum(qa, 0), np.maximum(ql, 0)) + np.minimum(np.maximum(qa, ql), 0) - 3.5

def body_sdf(X, Y):
    hx, hy, hrx, hry = HEAD
    dh, _, _ = ellipse(X, Y, hx, hy, hrx, hry)
    dj, _, _ = ellipse(X, Y, hx - 2, hy + 22, hrx * 0.72, hry * 0.55)
    dh = smin(dh, dj, 8)
    dn, _, _, _ = capsule(X, Y, (233, 112), (229, 168), 14, 17)
    # torso: shoulder girdle, chest, waist, other arm
    dt2, _, _, _ = capsule(X, Y, (176, 184), (300, 186), 16, 17)
    dch, _, _ = ellipse(X, Y, 236, 262, 66, 92)
    dab, _, _, _ = capsule(X, Y, (234, 300), (232, 520), 56, 50)
    dt1 = smin(dch, dab, 30)
    dla, _, _, _ = capsule(X, Y, (306, 190), (336, 330), 17, 13)
    dt1 = smin(dt1, dla, 10)
    du, _, _, _ = capsule(X, Y, SH_R, ELB, 17, 13.5)
    df, _, _, _ = capsule(X, Y, ELB, WRI, 13, 9.5)
    d = smin(dh, dn, 10)
    d = smin(d, smin(dt1, dt2, 20), 18)
    d = smin(d, du, 10)
    d = smin(d, df, 6)
    dp = palm_sdf(X, Y)
    d = smin(d, dp, 6)
    for nm in FINGERS:
        b, tp, r = finger_seg(nm)
        dd, _, _, _ = capsule(X, Y, b, tp, r, r * 0.85)
        d = smin(d, dd, 2.5)
    th0 = hp(10, 14)
    th1 = hp(30, 26)
    dth, _, _, _ = capsule(X, Y, th0, th1, 5.5, 4.4)
    d = smin(d, dth, 4)
    return d

def hand_region(X, Y):
    """masks: little finger, ulnar half of ring finger, ulnar palm strip"""
    b, tp, r = finger_seg('little')
    dl, hl, sl, _ = capsule(X, Y, b, tp, r + 0.6, r * 0.85 + 0.6)
    little = dl < 0
    b, tp, r = finger_seg('ring')
    dr, hr, sr, nr = capsule(X, Y, b, tp, r + 0.6, r * 0.85 + 0.6)
    # side toward the little finger = medial
    side = (X - b[0]) * MED[0] + (Y - b[1]) * MED[1]
    proj = (X - b[0]) * (tp - b)[0] / np.linalg.norm(tp - b) + (Y - b[1]) * (tp - b)[1] / np.linalg.norm(tp - b)
    ring_half = (dr < 0) & ((side - proj * 0.0) > 0)
    # palm ulnar strip
    rel_l = (X - WRI[0]) * LAT[0] + (Y - WRI[1]) * LAT[1]
    rel_a = (X - WRI[0]) * FA[0] + (Y - WRI[1]) * FA[1]
    dp = palm_sdf(X, Y)
    palm = (dp < 0) & (rel_l < -4.0) & (rel_a > 8)
    return little, ring_half, palm

def draw_body(fr, cam, X, Y, t, st):
    """st: pulses [(u, w, col, amp)], brain (0..1 glow), tingle (0..1), hl_little, hl_ring,
    elbow_flash, calm"""
    z = cam.zoom
    # background
    g = clamp01(SY / H)
    bg = ramp(0.3 + 0.3 * g + 0.15 * noise(X, Y, 0.02, 0), [hexc('020a0e'), hexc('061a20'), hexc('0b2a2e')])
    fr.C[:] = bg
    # faint scan grid
    grid = ((np.abs((X % 20) - 10) > 9.7 - 0.0) | (np.abs((Y % 20) - 10) > 9.7)) & (z > 0)
    fr.put(grid, hexc('0f3a3e'), 0.25)
    d = body_sdf(X, Y)
    inside = d < 0
    rim = np.exp(-((d + 1.2) / 1.6) ** 2)
    fill = ramp(0.3 + 0.25 * noise(X, Y, 0.08, 0) + 0.25 * clamp01(-d / 30), [hexc('0a1e22'), hexc('12343a'), hexc('1c4a4e')])
    fr.put(inside, fill, 0.75)
    fr.put(rim > 0.35, hexc('6ad8d0'), 0.55)
    fr.glow(rim * 0.12, hexc('3ab8c0'))
    # skeleton (faint)
    for (a, b, ra, rb) in [(SH_R + FA * 2, ELB - (ELB - SH_R) * 0.04, 4.0, 4.6), (ELB + LAT * 3, WRI + LAT * 4, 3.0, 2.6),
                           (ELB + MED * 3, WRI + MED * 3, 3.2, 2.4)]:
        dd, _, s, n = capsule(X, Y, a, b, ra, rb)
        df_, _, _, _ = cyl_shade(s, n)
        fr.put(dd < 0, ramp(0.3 + 0.5 * df_, BONE_T), 0.35)
    # medial epicondyle knob
    ek = ELB + MED * 6.5 - FA * 3
    de, _, _ = circle(X, Y, ek[0], ek[1], 4.2)
    fr.put(de < 0, hexc('d8ccb0'), 0.45)
    # spine dots
    for k in range(14):
        vy = 165 + k * 16
        dv, _, _ = ellipse(X, Y, 227, vy, 8, 5.5)
        fr.put(dv < 0, hexc('8aa8a0'), 0.18)
    # brain
    hx, hy, hrx, hry = HEAD
    db, bu, bv = ellipse(X, Y, hx, hy - 8, hrx - 6, hry - 16)
    gy = 0.5 + 0.5 * np.sin(noise(X, Y, 0.35, 1) * 26)
    bc = ramp(0.25 + 0.45 * gy + 0.2 * (1 - np.sqrt(np.clip(bu * bu + bv * bv, 0, 1))), [hexc('3a1a2a'), hexc('8a4a5e'), hexc('d890a0'), hexc('ffd0d8')])
    bglow = st.get('brain', 0.0)
    fr.put(db < 0, bc, 0.9)
    if bglow > 0:
        # somatosensory strip
        strip = (db < 0) & (np.abs((X - hx) * 0.8 + (Y - (hy - 8)) * 0.3) < 5)
        fr.put(strip, hexc('ffd27a'), bglow * 0.9)
        fr.glow((db < 0) * bglow * 0.35, hexc('ffb050'))
    # cord
    cd, _, cs, cn = capsule(X, Y, (234, 100), (227, 470), 3.2, 3.0)
    fr.put(cd < 0, ramp(0.4 + 0.4 * cyl_shade(cs, cn)[0], NERV_B), 0.75)
    # nerve
    nd, nu, ns, nn = NERVE_B.eval(X, Y)
    calm = st.get('calm', 0.0)
    diff = cyl_shade(ns, nn)[0]
    nc = ramp(0.3 + 0.6 * diff, NERV_B)
    fr.put(nd < 0, nc, 1.0)
    fr.glow(sstep(1.5, -1, nd) * 0.25, hexc('ffa040'))
    rd, ru, rs, rn = RING_BR.eval(X, Y)
    fr.put(rd < 0, ramp(0.3 + 0.6 * cyl_shade(rs, rn)[0], NERV_B), 1.0)
    for (pu, pw, pcol, pamp) in st.get('pulses', []):
        e = np.exp(-((nu - pu) / pw) ** 2) * pamp * sstep(3.0, -0.5, nd)
        fr.put(e > 0.2, pcol, 0.9)
        fr.glow(e * 1.3, pcol)
    for (pu, pw, pcol, pamp) in st.get('cord_pulses', []):
        cd2, ch, _, _ = capsule(X, Y, (234, 100), (227, 470), 3.2, 3.0)
        e = np.exp(-((ch * 370 - pu) / pw) ** 2) * pamp * sstep(2.5, -0.5, cd2)
        fr.put(e > 0.2, pcol, 0.9)
        fr.glow(e * 1.3, pcol)
    # elbow flash
    ef = st.get('elbow_flash', 0.0)
    if ef > 0:
        dd = np.hypot(X - (ELB + MED * 9)[0], Y - (ELB + MED * 9)[1])
        fr.glow(np.exp(-(dd / 9.0) ** 2) * ef * 1.5, hexc('ff8a30'))
        ring = np.exp(-((dd - (1 - ef) * 30) / 1.6) ** 2) * ef
        fr.put(ring > 0.3, hexc('ffd08a'), 0.8)
    # sensory distribution highlight
    little, ring_half, palm = hand_region(X, Y)
    hl = st.get('hl_little', 0.0)
    hr = st.get('hl_ring', 0.0)
    tg = st.get('tingle', 0.0)
    gold = hexc('ffc23a') * (1 - calm) + hexc('5ae0c8') * calm
    if hl > 0:
        fr.put(little, gold, 0.55 * hl)
        fr.glow(little * 0.45 * hl, gold)
    if hr > 0:
        fr.put(ring_half, gold, 0.55 * hr)
        fr.glow(ring_half * 0.45 * hr, gold)
        fr.put(palm, gold, 0.22 * hr)
        fr.glow(palm * 0.12 * hr, gold)
    if tg > 0:
        reg = little | ring_half
        sp = hash1(np.floor(X * 1.3) * 13.1 + np.floor(Y * 1.3) * 7.7 + math.floor(t * 18) * 3.3)
        spark = reg & (sp > 1 - 0.22 * tg)
        fr.put(spark, hexc('fff6d0'), 1.0)
        fr.glow(spark * 0.8 * tg, hexc('ffe080') * (1 - calm) + hexc('a0fff0') * calm)
    # hand outline accent (fingers separation lines)
    for nm in FINGERS:
        b, tp, r = finger_seg(nm)
        dd, _, _, _ = capsule(X, Y, b, tp, r, r * 0.85)
        fr.outline(dd, z, hexc('6ad8d0'), 0.5)
    return nd

BONE_T = [hexc('3a4a44'), hexc('8a9a88'), hexc('d8e0cc')]
NERV_B = [hexc('6a3a10'), hexc('c07a26'), hexc('f6b848'), hexc('ffe8a0')]
