"""Room / table / mug / arm world + layered elbow anatomy (medial view).

All anatomy is authored in the coordinates of the IMPACT POSE.  Other poses
used while anatomy is visible are rigid transforms of that pose, so the skin,
muscles, bones and ulnar nerve always line up.
"""
import math
import numpy as np
from engine import *

# ------------------------------------------------------------------ pose
S0 = np.array([20.0, 190.0])
E0 = np.array([150.0, 378.0])
LU = float(np.hypot(*(E0 - S0)))
THU0 = math.atan2(E0[1] - S0[1], E0[0] - S0[0])
LF = 104.0
THF0 = math.radians(-8.0)
JOINT0 = THF0 - THU0
TABLE_Y = 402.5
TABLE_X = 137.0
CONTACT = np.array([139.5, 401.5])

def make_pose(sx, sy, thu, thf, wrist=0.0, curl=0.25, spread=0.0):
    S = np.array([sx, sy])
    E = S + LU * np.array([math.cos(thu), math.sin(thu)])
    Wr = E + LF * np.array([math.cos(thf), math.sin(thf)])
    return dict(S=S, E=E, W=Wr, thu=thu, thf=thf, wrist=wrist, curl=curl, spread=spread)

POSE_IMPACT = make_pose(S0[0], S0[1], THU0, THF0, 0.05, 0.35)

def rigid_pose(dx, dy, drot, wrist=0.05, curl=0.35):
    """impact pose rotated by drot about E0 and translated"""
    c, s = math.cos(drot), math.sin(drot)
    def tr(p):
        q = p - E0
        return E0 + np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]]) + np.array([dx, dy])
    S = tr(S0)
    return dict(S=S, E=E0 + np.array([dx, dy]), W=None, thu=THU0 + drot, thf=THF0 + drot,
                wrist=wrist, curl=curl, spread=0.0, rigid=(dx, dy, drot))

def finish_pose(p):
    if p.get('W') is None:
        p['W'] = p['E'] + LF * np.array([math.cos(p['thf']), math.sin(p['thf'])])
    return p

# opening motion (t in seconds, impact at T_IMP)
T_IMP = 1.32

def pose_at(t):
    """Accident choreography.  t<0 is used by the loop-return ending."""
    if t < T_IMP:
        # elbow swinging down-left into the table edge, accelerating
        k = (t + 2.6) / (T_IMP + 2.6)        # 0 at t=-2.6 .. 1 at impact
        k = min(max(k, 0), 1)
        e = k ** 2.2
        thu = mix(math.radians(36), THU0, e)
        thf = mix(math.radians(-24), THF0, e ** 0.8)
        sy = mix(180.0, S0[1], e)
        sx = mix(28.0, S0[0], e)
        p = make_pose(sx, sy, thu, thf, wrist=mix(-0.15, 0.05, e), curl=mix(0.3, 0.35, e))
        return p
    dt = t - T_IMP
    # recoil: elbow pops up, forearm flexes, then settles to rigid pose
    pop = math.exp(-dt * 7) * math.sin(min(dt * 18, math.pi)) if dt < 0.18 else 0
    rec = ss(0.0, 0.28, dt) * (1 - ss(0.5, 1.4, dt))
    settle = ss(0.5, 1.4, dt)
    thu = THU0 - math.radians(6) * rec
    flex = math.radians(-34) * rec
    sy = S0[1] - 12 * rec - 3 * pop
    p = make_pose(S0[0] - 4 * rec, sy, thu, THF0 + flex - math.radians(4) * rec,
                  wrist=0.05 - 0.2 * rec, curl=0.35 + 0.45 * rec)
    if settle > 0:
        r = rigid_pose(0, -10, math.radians(-2.0))
        r = finish_pose(r)
        for key in ('S', 'E', 'W'):
            p[key] = p[key] * (1 - settle) + r[key] * settle
        p['thu'] = mix(p['thu'], r['thu'], settle)
        p['thf'] = mix(p['thf'], r['thf'], settle)
        p['wrist'] = mix(p['wrist'], r['wrist'], settle)
        p['curl'] = mix(p['curl'], r['curl'], settle)
        if settle >= 1:
            p['rigid'] = r['rigid']
    return p

SETTLED = finish_pose(rigid_pose(0, -10, math.radians(-2.0)))

# ------------------------------------------------------------------ anatomy (impact coords)
def _u():
    return np.array([math.cos(THU0), math.sin(THU0)])

def _f():
    return np.array([math.cos(THF0), math.sin(THF0)])

U_DIR = _u()
F_DIR = _f()
POST_U = np.array([-U_DIR[1], U_DIR[0]])           # lower-left side of upper arm (posterior)
if POST_U[1] < 0:
    POST_U = -POST_U
F_DOWN = np.array([-F_DIR[1], F_DIR[0]])
if F_DOWN[1] < 0:
    F_DOWN = -F_DOWN

def A_up(s, off):
    return S0 + U_DIR * s + POST_U * off

def A_fo(s, off):
    return E0 + F_DIR * s + F_DOWN * off

P_DIR = (U_DIR - F_DIR) / np.linalg.norm(U_DIR - F_DIR)      # posterior elbow direction

def A_el(along_u, post):
    return E0 - U_DIR * along_u + P_DIR * post

NERVE_PTS = [A_up(-40, 4), A_up(40, 4.5), A_up(110, 6.0), A_up(165, 9.5), A_el(26, 17),
             A_el(9, 19.2), A_el(-3, 19.0), A_fo(22, 15.0), A_fo(50, 12.0), A_fo(85, 10.5),
             A_fo(112, 9.0), A_fo(140, 7.0)]
NERVE = Tube(NERVE_PTS, [3.0, 3.1, 3.2, 3.4, 3.6, 3.7, 3.7, 3.6, 3.3, 3.0, 2.7, 2.4], n=10)

def _nerve_u_near(p):
    d = np.hypot(NERVE.P[:, 0] - p[0], NERVE.P[:, 1] - p[1])
    return float(NERVE.cum[np.argmin(d)])

U_IMPACT = _nerve_u_near(A_el(3, 19.2))

BONES = dict(
    humerus=(A_up(10, -1), A_el(10, 0), 7.0, 8.6),
    ulna=(A_fo(4, 5.5), A_fo(110, 4.0), 5.6, 3.3),
    radius=(A_fo(9, -7.0), A_fo(112, -4.8), 4.8, 4.0),
)
_EPI = A_el(8, 10.5)
MED_EPI = (float(_EPI[0]), float(_EPI[1]), 6.4)
CONDYLE = (float(E0[0]), float(E0[1]), 12.5, 9.0, THU0 + math.pi / 2)
_OLE_A = A_fo(6, 6.0)
_OLE_B = A_el(-2, 14.5)
TROCHLEA = (float(E0[0]), float(E0[1]), 8.0)

MUSCLES = [
    # name, centre, rx, ry, angle, colour tint
    ('triceps', A_up(118, 10.5), 92, 11.0, THU0, 1.0),
    ('biceps', A_up(128, -10.5), 82, 12.0, THU0, 1.08),
    ('brachialis', A_up(196, -5), 30, 8.0, THU0 + 0.2, 0.9),
    ('flexors', A_fo(55, 7.5), 52, 8.0, THF0, 1.0),
    ('extensors', A_fo(58, -6.5), 54, 8.0, THF0, 0.92),
]

def to_anat(X, Y, pose):
    rg = pose.get('rigid')
    if rg is None:
        return X, Y
    dx, dy, dr = rg
    c, s = math.cos(-dr), math.sin(-dr)
    qx = X - (E0[0] + dx)
    qy = Y - (E0[1] + dy)
    return E0[0] + c * qx - s * qy, E0[1] + s * qx + c * qy

def anat_to_world(x, y, pose):
    rg = pose.get('rigid')
    if rg is None:
        return x, y
    dx, dy, dr = rg
    c, s = math.cos(dr), math.sin(dr)
    qx, qy = x - E0[0], y - E0[1]
    return E0[0] + dx + c * qx - s * qy, E0[1] + dy + s * qx + c * qy

# ------------------------------------------------------------------ palettes
SKIN = [hexc('3a1c14'), hexc('7a3e2c'), hexc('b86a4c'), hexc('dc9670'), hexc('f2c09a')]
SLEEVE = [hexc('0c1a1f'), hexc('163038'), hexc('22505a'), hexc('3a7680')]
WOOD = [hexc('2a140a'), hexc('4e2812'), hexc('7a421e'), hexc('a2602c'), hexc('c9874a')]
BONE = [hexc('5a5040'), hexc('a99a80'), hexc('e0d6bf'), hexc('fbf5e6')]
MUSC = [hexc('2a070c'), hexc('5c1420'), hexc('8e2a34'), hexc('c25a5c'), hexc('e89a8e')]
FAT = [hexc('7a5a2a'), hexc('c9a24e'), hexc('ecd27e'), hexc('fff0b0')]
NERV = [hexc('4a2408'), hexc('a2581a'), hexc('e09a32'), hexc('ffd36a'), hexc('fff3c4')]
NERV_CALM = [hexc('0e3a3a'), hexc('2b7c72'), hexc('6cc0a8'), hexc('e8d68a'), hexc('fff6d6')]
TEAL_BG = hexc('06161a')

# ------------------------------------------------------------------ drawing
def draw_room(fr, cam, X, Y, t, a=1.0, shake_t=None):
    # parallax background camera
    bz = cam.zoom ** 0.3
    bc = Cam(180 + (cam.cx - 180) * 0.3, 320 + (cam.cy - 320) * 0.3, bz, cam.rot, cam.shx * 0.5, cam.shy * 0.5)
    BX, BY = bc.grid()
    g = clamp01((BY - 60) / 520)
    wall = ramp(0.55 - g * 0.45 + (noise(BX, BY, 0.03, 0) - 0.5) * 0.12,
                [hexc('0d0908'), hexc('1c1310'), hexc('2e1f18'), hexc('4a3020')])
    # lamp glow top-right
    lg = np.exp(-(((BX - 330) / 170) ** 2 + ((BY - 40) / 210) ** 2))
    wall = wall + lg[..., None] * hexc('5a3416') * 0.9
    # wall panels
    pan = (np.abs(((BX + 40) % 120) - 60) < 1.2) & (BY < 330)
    wall = np.where(pan[..., None], wall * 0.78, wall)
    fr.put(np.ones_like(X, bool), wall, a)
    # bokeh
    for i, (bx, by, br, c) in enumerate([(300, 120, 16, hexc('ffb45a')), (60, 70, 11, hexc('ffcf88')),
                                          (250, 40, 9, hexc('ff9a4a')), (20, 220, 13, hexc('7fd0d0')),
                                          (340, 250, 8, hexc('ffd09a'))]):
        tw = 0.75 + 0.25 * math.sin(t * 1.3 + i * 2)
        d, _, _ = circle(BX, BY, bx, by, br)
        m = sstep(1.5, -1.5, d) * 0.22 * tw
        fr.put(m, c, a)
        fr.glow(m * 0.25 * a, c)

def draw_table(fr, cam, X, Y, t, a=1.0, ghost_dy=0.0, mug=True, wob=0.0):
    ty = TABLE_Y - ghost_dy
    # under-table shadow
    # floor + table apron + leg (no black void under the table)
    fl = clamp01((Y - (ty + 26)) / 220)
    fr.put(Y > ty + 26, ramp(0.25 + 0.35 * fl + 0.1 * noise(X * 0.02, Y * 0.2, 1.0, 1), [hexc('0a0605'), hexc('1a100c'), hexc('2c1a12')]), a)
    m_ap = (Y > ty + 26) & (Y < ty + 52) & (X > TABLE_X + 14)
    fr.put(m_ap, ramp(0.2 + 0.12 * noise(X * 0.03, Y * 0.8, 1.0, 1), WOOD), a)
    fr.put(m_ap & (Y < ty + 28.5), hexc('120806'), a * 0.8)
    m_leg = (Y > ty + 52) & (X > TABLE_X + 18) & (X < TABLE_X + 40)
    fr.put(m_leg, ramp(0.16 + 0.25 * clamp01((X - TABLE_X - 18) / 22), WOOD), a)
    fr.put((Y > ty + 26) & (Y < ty + 60) & (X > TABLE_X - 6) & (X < TABLE_X + 14), hexc('0c0605'), a * 0.5)
    # top surface (receding)
    far_y = ty - 50
    edge_x = TABLE_X + (ty - Y) * 0.22
    m_top = (Y <= ty) & (Y > far_y) & (X >= edge_x)
    persp = clamp01((Y - far_y) / 50)
    gy = (Y - far_y) / (0.35 + persp)
    warp = noise(X * 0.02, gy * 0.15, 1.0, 0)
    grain = noise(X * 0.012, gy * 1.6, 1.0, 1)
    rings = 0.5 + 0.5 * np.sin(gy * 1.7 + warp * 14 + grain * 3)
    seam = (np.abs(((gy + 4) % 26) - 13) > 12.4)
    v = 0.36 + 0.3 * persp + 0.16 * rings + 0.12 * (grain - 0.5) - 0.18 * seam
    # light pool from lamp
    v += 0.18 * np.exp(-(((X - 300) / 120) ** 2 + ((Y - far_y - 15) / 50) ** 2))
    topc = ramp(v, WOOD)
    fr.put(m_top, topc, a)
    # bevel highlight on the near edge and the edge the elbow hits
    m_bev = (Y <= ty) & (Y > ty - 1.6 / cam.zoom - 0.6) & (X >= edge_x)
    fr.put(m_bev, hexc('e8a868'), a * 0.9)
    m_bev2 = (Y <= ty) & (Y > far_y) & (X >= edge_x) & (X < edge_x + 1.4 / cam.zoom + 0.5)
    fr.put(m_bev2, hexc('d89458'), a * 0.8)
    # front slab face
    m_face = (Y > ty) & (Y <= ty + 26) & (X >= TABLE_X)
    g2 = noise(X * 0.03, Y * 0.9, 1.0, 1)
    v2 = 0.3 + 0.14 * (0.5 + 0.5 * np.sin(Y * 1.1 + g2 * 12)) - 0.14 * clamp01((Y - ty) / 26)
    fr.put(m_face, ramp(v2, WOOD), a)
    # corner rounding shading
    m_cor = (X >= TABLE_X) & (X < TABLE_X + 2.0 / cam.zoom + 0.6) & (Y > ty) & (Y <= ty + 26)
    fr.put(m_cor, hexc('2a140a'), a * 0.8)
    if mug:
        draw_mug(fr, cam, X, Y, t, ty, a, wob)

def draw_mug(fr, cam, X, Y, t, ty, a, wob):
    cx, base = 322.0, ty - 14
    ang = wob
    c, s = math.cos(ang), math.sin(ang)
    qx, qy = X - cx, Y - base
    lx = c * qx + s * qy
    ly = -s * qx + c * qy
    w2, h = 23.0, 58.0
    body = (np.abs(lx) < w2) & (ly < 0) & (ly > -h)
    # rounded base
    body &= ~((ly > -4) & (np.abs(lx) > w2 - 4 + (ly + 4)))
    sh = clamp01(0.5 - lx / w2 * 0.55) ** 0.8
    mc = ramp(0.25 + sh * 0.7, [hexc('3c3a36'), hexc('8a8476'), hexc('d8d0bc'), hexc('f6f0e0')])
    band = (ly < -36) & (ly > -42)
    mc = np.where(band[..., None], mc * hexc('5ab0a8') * 1.2, mc)
    # handle (toward the arm)
    hd = np.abs(np.hypot(lx + w2 + 2, ly + 30) - 11) - 3.2
    handle = (hd < 0) & (lx < -w2 + 1)
    fr.put(handle, ramp(0.3 + 0.5 * clamp01(-(ly + 30) / 14 + 0.5), [hexc('5a554c'), hexc('c8c0aa'), hexc('ece4d0')]), a)
    fr.put(body, mc, a)
    # rim + coffee
    rim, _, _ = ellipse(lx, ly, 0, -h, w2, 5.5)
    fr.put(rim < 0, hexc('efe6d2'), a)
    cof, cu, cv = ellipse(lx, ly, 0, -h + 0.8, w2 - 2.5, 4.2)
    rip = 0.5 + 0.5 * np.sin(np.hypot(cu, cv) * 14 - t * 20) * min(1.0, abs(wob) * 30)
    fr.put(cof < 0, ramp(0.3 + 0.3 * rip - cv * 0.2, [hexc('1a0c06'), hexc('3a1e10'), hexc('6a3a1e')]), a)
    # steam
    for i in range(3):
        ph = t * 0.6 + i * 0.33
        for j in range(6):
            k = (ph + j / 6) % 1.0
            sx_ = cx - 8 + i * 8 + math.sin(k * 7 + i) * 5
            sy_ = base - h - 6 - k * 70
            d, _, _ = circle(X, Y, sx_, sy_, 2.0 + k * 3)
            fr.put(d < 0, hexc('e8dccc'), a * 0.12 * (1 - k) * math.sin(k * math.pi))

def skin_sdf(X, Y, pose, press=0.0):
    S, E, Wr = pose['S'], pose['E'], pose['W']
    du, hu, su, nu = capsule(X, Y, S, E, 23.5, 20.0)
    df, hf, sf, nf = capsule(X, Y, E, Wr, 18.5, 12.5)
    post = (np.array([math.cos(pose['thu']), math.sin(pose['thu'])]) -
            np.array([math.cos(pose['thf']), math.sin(pose['thf'])]))
    post /= np.linalg.norm(post) + 1e-9
    oc = E + post * 10.0
    do, ox, oy = circle(X, Y, oc[0], oc[1], 17.0)
    d = smin(smin(du, df, 8.0), do, 6.0)
    return d, (du, hu, su, nu), (df, hf, sf, nf), (do, ox, oy)

def hand_parts(pose):
    """side-view reaching hand; returns list of capsules (a,b,ra,rb,shade)"""
    Wr = pose['W']
    ang = pose['thf'] + pose['wrist']
    d = np.array([math.cos(ang), math.sin(ang)])
    n = np.array([d[1], -d[0]])   # dorsal side (up)
    parts = []
    K = Wr + d * 30
    parts.append((Wr - d * 2, K - d * 3, 13.0, 11.5, 1.0))
    curl = pose['curl']
    for i, (off, ln, r, sh) in enumerate([(3.5, 25, 4.6, 0.75), (-0.5, 27, 4.8, 0.88), (-4.0, 26, 4.6, 1.0), (-7.0, 20, 4.0, 0.82)]):
        base = K + n * off
        a1 = ang + curl * (0.55 + 0.12 * i)
        d1 = np.array([math.cos(a1), math.sin(a1)])
        j1 = base + d1 * ln * 0.55
        a2 = a1 + curl * 1.1
        d2 = np.array([math.cos(a2), math.sin(a2)])
        tip = j1 + d2 * ln * 0.5
        parts.append((base, j1, r, r * 0.92, sh))
        parts.append((j1, tip, r * 0.92, r * 0.8, sh))
    # thumb
    tb = Wr + d * 12 + n * 8
    ta = ang - 0.55 + curl * 0.3
    td = np.array([math.cos(ta), math.sin(ta)])
    parts.append((tb, tb + td * 20, 6.0, 4.6, 1.05))
    return parts

def draw_skin(fr, cam, X, Y, pose, t, a=1.0, press=0.0, rim=1.0):
    d, U, F, O = skin_sdf(X, Y, pose, press)
    if press > 0:
        slab = (X > TABLE_X - 4) & (Y > TABLE_Y - press * 9.0)
        d = np.where(slab, np.maximum(d, 0.5), d)
    m = d < 0
    du, hu, su, nu = U
    df, hf, sf, nf = F
    diff_u, rim_u, sp_u, _ = cyl_shade(su, nu)
    diff_f, rim_f, sp_f, _ = cyl_shade(sf, nf)
    w = clamp01(0.5 + (du - df) / 10.0)
    diff = diff_u * (1 - w) + diff_f * w
    rimv = rim_u * (1 - w) + rim_f * w
    spec = sp_u * (1 - w) + sp_f * w
    tex = noise(X, Y, 0.5, 2) - 0.5
    v = 0.22 + 0.62 * diff + 0.06 * tex
    sc = ramp(v, SKIN) + (spec * 0.12)[..., None]
    sc = sc + (rimv * rim * 0.35)[..., None] * hexc('ffb060')
    # sleeve on upper arm
    sleeve = (hu < 0.36 + 0.012 * np.sin(su * 3)) & (du < 1.5)
    folds = 0.5 + 0.5 * np.sin(hu * 60 + su * 3 + noise(X, Y, 0.08, 0) * 6)
    slc = ramp(0.2 + 0.55 * diff_u + 0.12 * folds, SLEEVE)
    if not hasattr(cam, '_no_hand'):
        pass
    fr.put(m, sc, a)
    msl = sleeve & (d < 0.8)
    fr.put(msl, slc, a)
    fr.outline(d, cam.zoom, hexc('2a120c'), a * 0.9)
    # hand
    hd = np.full(X.shape, 1e9, np.float32)
    hcol = np.zeros(X.shape + (3,), np.float32)
    for (pa, pb, ra, rb, shade) in hand_parts(pose):
        dd, hh, s, n = capsule(X, Y, pa, pb, ra, rb)
        df_, _, _, _ = cyl_shade(s, n)
        c = ramp(0.2 + 0.62 * df_ * shade, SKIN)
        mm = dd < hd
        hcol = np.where(mm[..., None], c, hcol)
        # finger separation lines
        hcol = np.where(((dd < 0) & (dd > -0.9 / cam.zoom) & (hd < 0))[..., None], hcol * 0.7, hcol)
        hd = np.minimum(hd, dd)
    fr.put(hd < 0, hcol, a)
    fr.outline(hd, cam.zoom, hexc('2a120c'), a * 0.9)
    return d

def draw_other_hand(fr, cam, X, Y, k, pose, a=1.0):
    """the other hand reaching in to clutch the upper elbow, k in [0,1]"""
    if k <= 0:
        return
    E = pose['E']
    target = E + np.array([-12.0, -22.0])
    start = np.array([-90.0, 330.0])
    P = start + (target - start) * ease_out(k)
    fore_a = P + np.array([-130.0, 120.0])
    dd, hh, s, n = capsule(X, Y, fore_a, P, 17, 14)
    diff, _, _, _ = cyl_shade(s, n)
    fr.put(dd < 0, ramp(0.18 + 0.5 * diff, SKIN), a)
    fr.outline(dd, cam.zoom, hexc('2a120c'), a)
    pd, pu, pv = ellipse(X, Y, P[0] + 6, P[1] + 2, 17, 12, 0.5)
    df_, sp, _ = sph_shade(pu, pv)
    fr.put(pd < 0, ramp(0.25 + 0.6 * df_, SKIN), a)
    fr.outline(pd, cam.zoom, hexc('2a120c'), a)
    grip = ease_io(k)
    for i in range(4):
        b = P + np.array([14 + i * 1.5, -4 + i * 6.0])
        tip = b + np.array([12 + 4 * grip, 8 + 8 * grip])
        fd, fh, fs, fn = capsule(X, Y, b, tip, 4.6, 3.8)
        fdf, _, _, _ = cyl_shade(fs, fn)
        fr.put(fd < 0, ramp(0.25 + 0.6 * fdf, SKIN), a)
        fr.outline(fd, cam.zoom, hexc('2a120c'), a)

def nerve_colors(hot, calm):
    pal = [NERV[i] * (1 - calm) + NERV_CALM[i] * calm for i in range(5)]
    if hot > 0:
        pal = [p * (1 - hot * 0.35) + hexc('ff4a2a') * hot * 0.35 * (i / 4 + 0.3) for i, p in enumerate(pal)]
    return pal

def draw_anatomy(fr, cam, X, Y, pose, t, st):
    """layered cutaway. st keys: tissue, bone, nerve, muscle, fat, press, hot, calm,
    pulses(list of (u, width, colour, amp)), glow, bone_hi, epi_hi, tissue_dim"""
    AX, AY = to_anat(X, Y, pose)
    z = cam.zoom
    press = st.get('press', 0.0)
    dskin, _, _, _ = skin_sdf(AX, AY, POSE_IMPACT)
    if press > 0:
        slab = (AX > TABLE_X - 4) & (AY > TABLE_Y - press * 9.0)
        dskin = np.where(slab, np.maximum(dskin, 0.5), dskin)
    inside = dskin < 0
    # soft-tissue displacement toward the bone under pressure
    if press > 0:
        g = np.exp(-(((AX - CONTACT[0]) / 15.0) ** 2 + ((AY - (CONTACT[1] - 4)) / 9.0) ** 2))
        SY_ = AY + press * 4.5 * g
    else:
        g = None
        SY_ = AY
    # base tissue
    ta = st.get('tissue', 0.0)
    if np.any(np.asarray(ta) > 0):
        tn = noise(AX, AY, 0.25, 0)
        tc = ramp(0.25 + 0.35 * tn + 0.2 * clamp01(-dskin / 25), [hexc('1a0608'), hexc('3c1016'), hexc('5c2026'), hexc('844038')])
        tc = tc * st.get('tissue_dim', 1.0)
        fr.put(inside, tc, ta)
    ba = st.get('bone', 0.0)
    if np.any(np.asarray(ba) > 0):
        hi = st.get('bone_hi', 0.0)
        def bone_col(diff, spec, deep=1.0):
            c = ramp(0.12 + 0.6 * diff * deep, BONE) + (spec * 0.15)[..., None]
            tx = noise(AX, AY, 0.6, 1)
            c = c * (0.92 + 0.12 * tx)[..., None]
            return c
        # radius (deeper, dim)
        a_, b_, ra, rb = BONES['radius']
        d, h, s, n = capsule(AX, AY, a_, b_, ra, rb)
        df_, _, sp, _ = cyl_shade(s, n)
        fr.put(d < 0, bone_col(df_, sp, 0.62) * 0.8, ba)
        fr.outline(d, z, hexc('2a2218'), ba * 0.8)
        # humerus shaft + distal flare (one smooth bone)
        a_, b_, ra, rb = BONES['humerus']
        d1, h, s, n = capsule(AX, AY, a_, b_, ra, rb)
        d2, u, v = ellipse(AX, AY, *CONDYLE)
        d = smin(d1, d2, 6.0)
        df1, _, sp1, _ = cyl_shade(s, n)
        df2, sp2, _ = sph_shade(u * 0.8, v * 0.8)
        wgt = clamp01(0.5 + (d1 - d2) / 6.0)
        c = bone_col(df1 * (1 - wgt) + df2 * wgt, sp1 * (1 - wgt) + sp2 * wgt)
        fr.put(d < 0, c, ba)
        fr.outline(d, z, hexc('2a2218'), ba)
        tx_, ty_, tr_ = TROCHLEA
        # articular surface hint (joint line)
        # ulna with olecranon hook wrapping the trochlea
        a_, b_, ra, rb = BONES['ulna']
        d1, h, s, n = capsule(AX, AY, a_, b_, ra, rb)
        d2, h2, s2, n2 = capsule(AX, AY, _OLE_A, _OLE_B, 7.2, 6.0)
        d = smin(d1, d2, 4.0)
        # trochlear notch: carve the part overlapping the trochlea centre
        dn, _, _ = circle(AX, AY, tx_, ty_, tr_ - 1.5)
        d = np.maximum(d, -dn)
        df1, _, sp1, _ = cyl_shade(s, n)
        df2, _, sp2, _ = cyl_shade(s2, n2)
        wgt = clamp01(0.5 + (d1 - d2) / 4.0)
        c = bone_col(df1 * (1 - wgt) + df2 * wgt, sp1 * (1 - wgt) + sp2 * wgt)
        c = np.where((np.abs(s) < 0.15)[..., None] & (wgt < 0.5)[..., None], c * 0.94, c)
        fr.put(d < 0, c, ba)
        fr.outline(d, z, hexc('2a2218'), ba)
        # medial epicondyle
        ex, ey, er = MED_EPI
        d, u, v = ellipse(AX, AY, ex, ey, er * 1.05, er * 0.85, THU0)
        df_, sp, _ = sph_shade(u * 0.75, v * 0.75)
        c = bone_col(df_ * 0.9 + 0.08, sp)
        ehi = st.get('epi_hi', 0.0)
        if ehi > 0:
            c = c + ehi * 0.08 * hexc('fff0c0')
        fr.put(d < 0, c, ba)
        fr.outline(d, z, hexc('2a2218'), ba)
        if hi > 0:
            fr.glow(sstep(0.5, -2, d) * hi * 0.12, hexc('fff0c8'))
    na = st.get('nerve', 0.0)
    nd = None
    if np.any(np.asarray(na) > 0):
        NX_, NY_ = AX, SY_
        if press > 0:
            # flatten the nerve against the epicondyle (vertical squash around its axis)
            yc = 393.0
            gx = np.exp(-((AX - CONTACT[0]) / 17.0) ** 2)
            sq = 1 + 1.25 * press * gx
            NY_ = yc - 1.2 * press * gx + (SY_ - yc) * sq
            NX_ = CONTACT[0] + (AX - CONTACT[0]) * (1 - 0.12 * press * gx)
        nd, nu, ns, nn = NERVE.eval(NX_, NY_)
        diff, rim, spec, nz = cyl_shade(ns, nn)
        fib = 0.5 + 0.5 * np.sin(ns * 11 + noise(nu * 0.2, ns * 3, 1.0, 1) * 4)
        pal = nerve_colors(st.get('hot', 0.0), st.get('calm', 0.0))
        v = 0.18 + 0.6 * diff + 0.12 * fib
        nc = ramp(v, pal) + (spec * 0.35)[..., None] * pal[4]
        # pulses
        emi = np.zeros(X.shape, np.float32)
        pc = np.zeros(X.shape + (3,), np.float32)
        for (pu, pw, pcol, pamp) in st.get('pulses', []):
            e = np.exp(-((nu - pu) / pw) ** 2) * pamp
            emi += e
            pc += e[..., None] * np.asarray(pcol, np.float32)
        m = nd < 0
        fr.put(m, nc, na)
        fr.outline(nd, z, pal[0] * 0.6, na)
        gl = st.get('glow', 0.0) * min(1.0, 3.2 / z)
        if gl > 0:
            fr.glow(sstep(1.0, -1.5, nd) * gl * na * (0.6 + 0.4 * diff), pal[3] * 0.6)
        if len(st.get('pulses', [])):
            fr.put(m, clamp01(pc / np.maximum(emi[..., None], 1e-4)), clamp01(emi) * na * 0.8)
            fr.glow(sstep(2.5, -1.0, nd) * na * clamp01(emi) * 1.2 * min(1.0, 4.0 / z), clamp01(pc / np.maximum(emi[..., None], 1e-4)))
    ma = st.get('muscle', 0.0)
    if np.any(np.asarray(ma) > 0):
        for (name, c0, rx, ry, ang, tint) in MUSCLES:
            d, u, v = ellipse(AX, SY_, c0[0], c0[1], rx, ry, ang)
            df_, sp, _ = sph_shade(u * 0.35, v)
            fib = 0.5 + 0.5 * np.sin(v * ry * 1.7 + noise(u * 4, v * 2, 3.0, 1) * 5)
            c = ramp(0.15 + 0.55 * df_ + 0.18 * fib, MUSC) * tint + (sp * 0.2)[..., None]
            m = (d < 0) & inside
            fr.put(m, c, ma)
            fr.outline(np.where(inside, d, 1.0), z, hexc('1a0306'), ma * 0.8)
    fa = st.get('fat', 0.0)
    if np.any(np.asarray(fa) > 0):
        thin = np.exp(-(((AX - CONTACT[0]) / 22.0) ** 2 + ((AY - CONTACT[1]) / 16.0) ** 2))
        th = 5.5 - 3.9 * thin
        band = (dskin < 0) & (dskin > -th)
        cell = noise(AX, SY_, 0.9, 1)
        lob = 0.5 + 0.5 * np.sin(cell * 18)
        c = ramp(0.25 + 0.4 * lob + 0.25 * clamp01(-dskin / th), FAT)
        fr.put(band, c, fa)
    return dskin, nd

def nerve_screen_point(u, pose, cam):
    x, y = NERVE.point_at(u)
    wx, wy = anat_to_world(x, y, pose)
    return cam.to_screen(wx, wy)

def anat_screen(x, y, pose, cam):
    wx, wy = anat_to_world(x, y, pose)
    return cam.to_screen(wx, wy)

def draw_ripples(fr, cam, X, Y, pose, age, inside_mask, strength=1.0):
    AX, AY = to_anat(X, Y, pose)
    r = np.hypot(AX - CONTACT[0], AY - CONTACT[1])
    out = np.zeros(X.shape, np.float32)
    for k in range(3):
        rr = (age - k * 0.12) * 70.0
        if rr <= 0:
            continue
        fade = math.exp(-(age - k * 0.12) * 3.2) * strength
        ring = np.exp(-((r - rr) / (0.9 / cam.zoom + 0.6)) ** 2) * fade
        out += ring
    out *= inside_mask
    fr.put(out > 0.25, hexc('ffd08a'), 0.55)
    fr.glow(out * 0.5, hexc('ff9a40'))

def draw_force_arrows(fr, cam, X, Y, pose, k):
    if k <= 0:
        return
    AX, AY = to_anat(X, Y, pose)
    for i, off in enumerate((-13, 0, 13)):
        cx = CONTACT[0] + off
        cy = CONTACT[1] + 16 - 6 * k + (i == 1) * -3
        # chevron pointing up
        dx = AX - cx
        dy = AY - cy
        ch = (np.abs(dy + np.abs(dx) * 0.9) < 1.2) & (np.abs(dx) < 5)
        fr.put(ch, hexc('ffb060'), k)
        fr.glow(ch.astype(np.float32) * k * 0.4, hexc('ff7a30'))
