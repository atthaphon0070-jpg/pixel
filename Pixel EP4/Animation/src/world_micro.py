"""Microscopic nerve world: cut face of the ulnar nerve + 3D fly-through inside a fascicle.

Geometry is analytic: every axon is a cylinder parallel to the z axis; rays are
intersected exactly (ray/circle in xy), so the camera can fly between axons.
"""
import math
import numpy as np
from engine import *

F_PX = 250.0          # focal length in pixels
RN = 40.0             # nerve radius (face units)
RF0 = 14.0            # central fascicle radius

FASC = [(0.0, 0.0, RF0), (-23.0, -12.0, 9.0), (20.0, -17.0, 10.0), (25.0, 11.0, 8.5),
        (-18.0, 19.0, 10.0), (3.0, 27.0, 7.0), (-30.0, 4.0, 6.0), (7.0, -29.0, 6.5)]

def _make_axons(seed=3):
    r = np.random.default_rng(seed)
    ax = []
    tries = 0
    while len(ax) < 95 and tries < 20000:
        tries += 1
        rad = r.uniform(0.75, 1.75)
        ang = r.uniform(0, 2 * math.pi)
        dist = math.sqrt(r.uniform(0, 1)) * (RF0 - rad - 0.6)
        x, y = dist * math.cos(ang), dist * math.sin(ang)
        if math.hypot(x, y) < 1.7 + rad:        # clear flight channel
            continue
        if all(math.hypot(x - a[0], y - a[1]) > rad + a[2] + 0.35 for a in ax):
            ax.append((x, y, rad))
    A = np.array(ax, np.float32)
    n = len(A)
    props = dict(
        x=A[:, 0], y=A[:, 1], r=A[:, 2],
        node_off=r.uniform(0, 30, n).astype(np.float32),
        node_L=r.uniform(16, 24, n).astype(np.float32),
        spd=r.uniform(55, 95, n).astype(np.float32),
        sp=r.uniform(40, 90, n).astype(np.float32),
        ph=r.uniform(0, 200, n).astype(np.float32),
        cyan=(r.uniform(0, 1, n) < 0.38),
        hue=r.uniform(0, 1, n).astype(np.float32),
        act=r.uniform(0.4, 1.0, n).astype(np.float32),
    )
    return props

AX = _make_axons()
N_AX = len(AX['x'])

_rp = np.random.default_rng(9)
FIBRILS = [(float(_rp.uniform(-12, 12)), float(_rp.uniform(-12, 12))) for _ in range(40)]
FIBRILS = [(x, y) for (x, y) in FIBRILS if math.hypot(x, y) < 12.5 and math.hypot(x, y) > 2.0
           and all(math.hypot(x - AX['x'][i], y - AX['y'][i]) > AX['r'][i] + 0.4 for i in range(N_AX))][:14]
PART = _rp.uniform(0, 1, (220, 4)).astype(np.float32)

MYELIN = [hexc('1e140c'), hexc('5a3e22'), hexc('a8803e'), hexc('e8c880'), hexc('fff2d0')]
MYELIN_CALM = [hexc('071818'), hexc('17403c'), hexc('3c7a6c'), hexc('98bc94'), hexc('e0ecd0')]
AMBER = hexc('ffb238')
CYAN = hexc('46e6ff')
BG_MICRO = hexc('04121a')

def face_color(PX, PY, t, burst=1.0, calm=0.0):
    """2D cut-face of the whole nerve. returns colour, emissive, inside-mask"""
    r = np.hypot(PX, PY)
    th = np.arctan2(PY, PX)
    C = np.zeros(PX.shape + (3,), np.float32)
    C[:] = BG_MICRO
    E = np.zeros(PX.shape, np.float32)
    inside = r < RN
    # epineurial tissue with polygonal fat cells (voronoi edges)
    e1, e2 = voronoi2(PX, PY, 3.2)
    edge = clamp01((e2 - e1) * 1.6)
    tis = ramp(0.2 + 0.55 * edge + 0.1 * noise(PX, PY, 0.4, 0), [hexc('4a2a18'), hexc('a07a44'), hexc('e2c886'), hexc('fff0c4')])
    C = np.where(inside[..., None], tis, C)
    # outer epineurium sheath (dense wavy collagen)
    ep = (r > RN - 3.6) & inside
    wav = 0.5 + 0.5 * np.sin(th * 90 + noise(PX, PY, 0.5, 0) * 8 + r * 2.2)
    C = np.where(ep[..., None], ramp(0.3 + 0.5 * wav, [hexc('6a3a14'), hexc('c07a2c'), hexc('f0b868'), hexc('ffe0a0')]), C)
    # tiny vessels in the epineurium (no blood cells inside axons)
    for (vx, vy, vr) in [(-8, -18, 1.4), (14, 3, 1.1), (-12, 6, 1.0), (31, -6, 1.3), (-4, 33, 1.0)]:
        dv = np.hypot(PX - vx, PY - vy)
        C = np.where((dv < vr)[..., None], hexc('7a1a20'), C)
        C = np.where(((dv < vr + 0.35) & (dv >= vr))[..., None], hexc('c86a5a'), C)
    PX_full, PY_full, C_full, E_full = PX, PY, C, E
    for k, (fx, fy, fr_) in enumerate(FASC):
        dfull = np.hypot(PX_full - fx, PY_full - fy)
        infull = dfull < fr_
        if not infull.any():
            continue
        rows = np.where(infull.any(1))[0]
        cols = np.where(infull.any(0))[0]
        sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        PX, PY = PX_full[sl], PY_full[sl]
        C, E = C_full[sl], E_full[sl]
        d = dfull[sl]
        inf = d < fr_
        peri = inf & (d > fr_ - 1.1)
        endo = ramp(0.35 + 0.25 * noise(PX, PY, 1.3, 0), [hexc('2a0e18'), hexc('4a1a26'), hexc('6a2a34')])
        C = np.where(inf[..., None], endo, C)
        C = np.where(peri[..., None], hexc('f0b4a0'), C)
        if k == 0:
            # explicit axons
            for i in range(N_AX):
                da = np.hypot(PX - AX['x'][i], PY - AX['y'][i])
                ri = AX['r'][i]
                m_my = (da < ri) & (da > ri * 0.62)
                m_ax = da <= ri * 0.62
                if not (m_my.any() or m_ax.any()):
                    continue
                sh = clamp01(0.55 - (PX - AX['x'][i] + PY - AX['y'][i]) / ri * 0.3)
                C = np.where(m_my[..., None], ramp(0.35 + 0.55 * sh, MYELIN), C)
                fl = burst * max(0.0, math.sin(t * AX['spd'][i] * 0.11 + AX['ph'][i])) ** 6
                acol = CYAN if AX['cyan'][i] else AMBER
                C = np.where(m_ax[..., None], hexc('2a1830') * (1 - fl) + acol * fl, C)
                E = E + m_ax * fl * 1.0
            C_full[sl] = C
            E_full[sl] = E
            continue
        else:
            # procedural axons for other fascicles (jittered grid)
            cs = 2.6
            gx = np.floor((PX + 500) / cs)
            gy = np.floor((PY + 500) / cs)
            best = np.full(PX.shape, 9.0, np.float32)
            br = np.ones(PX.shape, np.float32)
            bid = np.zeros(PX.shape, np.float32)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    cx_ = gx + ox
                    cy_ = gy + oy
                    hid = cx_ * 57.0 + cy_ * 131.0 + k * 7.0
                    jx = (cx_ + 0.2 + 0.6 * hash1(hid)) * cs - 500
                    jy = (cy_ + 0.2 + 0.6 * hash1(hid + 3.1)) * cs - 500
                    rr = 0.55 + 0.55 * hash1(hid + 7.7)
                    dd = np.hypot(PX - jx, PY - jy) / rr
                    m = dd < best
                    best = np.where(m, dd, best)
                    br = np.where(m, rr, br)
                    bid = np.where(m, hid, bid)
            okf = inf & (d < fr_ - 1.3)
            m_my = okf & (best < 1) & (best > 0.6)
            m_ax = okf & (best <= 0.6)
            C = np.where(m_my[..., None], ramp(np.full(PX.shape, 0.7, np.float32), MYELIN), C)
            fl = burst * np.clip(np.sin(t * 7 + hash1(bid) * 40), 0, 1) ** 8
            C = np.where(m_ax[..., None], hexc('2a1830') * (1 - fl[..., None]) + AMBER * fl[..., None], C)
            E = E + m_ax * fl * 0.8
        C_full[sl] = C
        E_full[sl] = E
    PX, PY, C, E = PX_full, PY_full, C_full, E_full
    if calm > 0:
        C = C * (1 - calm * 0.35) + calm * 0.35 * (C.mean(-1, keepdims=True) * hexc('7ac8c0'))
    return C, E, inside

def render_micro(fr, cam3, t, st):
    """cam3: dict(x,y,z, roll, lx, ly)   st: burst, calm, pulse_amp, pulse_speed"""
    cx, cy, cz = cam3['x'], cam3['y'], cam3['z']
    roll = cam3.get('roll', 0.0)
    shx, shy = cam3.get('shx', 0.0), cam3.get('shy', 0.0)
    sx = (SX - W / 2 - shx) / F_PX
    sy = (SY - H / 2 - shy) / F_PX
    c, s = math.cos(roll), math.sin(roll)
    dx = c * sx - s * sy + cam3.get('lx', 0.0)
    dy = s * sx + c * sy + cam3.get('ly', 0.0)
    calm = st.get('calm', 0.0)
    burst = st.get('burst', 1.0)
    C = np.empty((H, W, 3), np.float32)
    C[:] = BG_MICRO
    E3 = np.zeros((H, W, 3), np.float32)
    face_a = 0.0
    if cz < 0:
        tf = -cz
        PX = cx + dx * tf
        PY = cy + dy * tf
        FC, FE, inside = face_color(PX, PY, t, burst, calm)
        face_a = min(1.0, -cz / 1.2)
        # faint nerve body glow behind the face
        rr = np.hypot(PX, PY)
        halo = np.exp(-((rr - RN) / 4.0) ** 2) * 0.35 * (~inside)
        E3 += halo[..., None] * hexc('ff9a40') * (1 - calm) + halo[..., None] * hexc('40c0b0') * calm
        E3 += (FE[..., None] * AMBER) * face_a
    if face_a < 1.0:
        oz = max(cz, 0.0)
        a2 = dx * dx + dy * dy + 1e-9
        best_t = np.full(dx.shape, 1e9, np.float32)
        best_i = np.full(dx.shape, -1, np.int32)
        for i in range(N_AX):
            ox = cx - AX['x'][i]
            oy = cy - AX['y'][i]
            b = 2 * (dx * ox + dy * oy)
            cc = ox * ox + oy * oy - AX['r'][i] ** 2
            disc = b * b - 4 * a2 * cc
            ok = disc > 0
            tt = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a2), 1e9)
            tt = np.where(tt > 0, tt, 1e9)
            m = tt < best_t
            best_t = np.where(m, tt, best_t)
            best_i = np.where(m, i, best_i)
        # fibrils
        fib_t = np.full(dx.shape, 1e9, np.float32)
        for (fx, fy) in FIBRILS:
            ox, oy = cx - fx, cy - fy
            b = 2 * (dx * ox + dy * oy)
            cc = ox * ox + oy * oy - 0.13 ** 2
            disc = b * b - 4 * a2 * cc
            tt = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a2), 1e9)
            fib_t = np.minimum(fib_t, np.where(tt > 0, tt, 1e9))
        # perineurium wall (exit)
        b = 2 * (dx * cx + dy * cy)
        cc = cx * cx + cy * cy - RF0 * RF0
        disc = b * b - 4 * a2 * cc
        wall_t = (-b + np.sqrt(np.maximum(disc, 0))) / (2 * a2)
        hit_ax = best_t < wall_t
        T = np.where(hit_ax, best_t, wall_t)
        zh = oz + T
        hx = cx + dx * T
        hy = cy + dy * T
        idx = np.clip(best_i, 0, N_AX - 1)
        axx, axy, axr = AX['x'][idx], AX['y'][idx], AX['r'][idx]
        nx = (hx - axx) / axr
        ny = (hy - axy) / axr
        dl = np.sqrt(a2)
        facing = np.clip(-(nx * dx + ny * dy) / dl, 0, 1)
        # myelin internodes & nodes of Ranvier
        L = AX['node_L'][idx]
        ph = (zh + AX['node_off'][idx]) % L
        nodeband = np.minimum(ph, L - ph)
        is_node = nodeband < 0.55
        near_node = np.exp(-(nodeband / 2.2) ** 2)
        ang = np.arctan2(ny, nx)
        lam = 0.5 + 0.5 * np.sin(ang * 10 + zh * 0.6)
        mpal = [MYELIN[k] * (1 - calm) + MYELIN_CALM[k] * calm for k in range(5)]
        v = 0.06 + 0.55 * facing ** 1.3 + 0.07 * lam + 0.22 * (facing ** 18)
        # myelin taper toward node
        v = v * (0.75 + 0.25 * np.clip(nodeband / 2.0, 0, 1))
        col_ax = ramp(v, mpal)
        col_ax = np.where(is_node[..., None], ramp(0.2 + 0.45 * facing, [hexc('1a0a1a'), hexc('5a2a4a'), hexc('a05a6a')]), col_ax)
        # pulses (saltatory: brightest at nodes)
        spd = AX['spd'][idx] * st.get('pulse_speed', 1.0)
        spc = AX['sp'][idx] * st.get('pulse_spacing', 1.0)
        pp = (zh - t * spd + AX['ph'][idx]) % spc
        pd = np.minimum(pp, spc - pp)
        act = AX['act'][idx] * st.get('pulse_amp', 1.0)
        pulse = np.exp(-(pd / 4.5) ** 2) * act * (0.3 + 0.9 * near_node) * 1.5
        pcol = np.where(AX['cyan'][idx][..., None], CYAN, AMBER)
        if calm > 0:
            pcol = pcol * (1 - calm) + calm * np.where(AX['cyan'][idx][..., None], hexc('5ae0c8'), hexc('f0d070'))
        # wall
        wang = np.arctan2(hy, hx)
        wtex = noise(wang * 20, zh * 0.4, 1.0, 1)
        col_wall = ramp(0.2 + 0.3 * wtex, [hexc('1a0812'), hexc('4a1a2a'), hexc('8a4a50')])
        col = np.where(hit_ax[..., None], col_ax, col_wall)
        fog = np.exp(-T / (34.0 - 6 * calm))
        rimc = (1 - facing) ** 3 * hit_ax * 0.25
        col = col + rimc[..., None] * (hexc('3ab0c0') * (1 - calm) + hexc('60d0b0') * calm)
        fogc = BG_MICRO * (1 - calm) + hexc('06201e') * calm
        col = col * fog[..., None] + fogc * (1 - fog[..., None])
        pulse = np.where(hit_ax, pulse, 0) * fog
        col = col + pulse[..., None] * pcol * 0.9
        E3 += pulse[..., None] * pcol * 0.8
        # fibrils in front
        fm = fib_t < T
        ffog = np.exp(-fib_t / 40.0)
        col = np.where(fm[..., None], col * (1 - 0.6 * ffog[..., None]) + hexc('c89a7a') * 0.6 * ffog[..., None], col)
        # volumetric haze toward the vanishing point
        haze = np.exp(-(dx * dx + dy * dy) * 30) * 0.12
        col = col + haze[..., None] * (hexc('ff9a40') * (1 - calm) + hexc('40c8b8') * calm) * st.get('pulse_amp', 1.0)
        C = col
    if face_a > 0:
        C = C * (1 - face_a) + FC * face_a
    fr.C[:] = C
    fr.E += E3
    # particles
    for k in range(len(PART)):
        px_, py_, pz_, pc_ = PART[k]
        if face_a > 0.5:
            break
        ang = px_ * 2 * math.pi
        rad = 1.5 + py_ * 11
        wx = rad * math.cos(ang) + 0.3 * math.sin(t + k)
        wy = rad * math.sin(ang) + 0.3 * math.cos(t * 0.7 + k)
        zz = (pz_ * 120 - (cz - 0)) % 120 + 0.5
        rx_ = wx - cx
        ry_ = wy - cy
        c2, s2 = math.cos(-roll), math.sin(-roll)
        qx = (rx_ / zz - cam3.get('lx', 0.0))
        qy = (ry_ / zz - cam3.get('ly', 0.0))
        sx_ = (c2 * qx - s2 * qy) * F_PX + W / 2 + shx
        sy_ = (s2 * qx + c2 * qy) * F_PX + H / 2 + shy
        if 0 <= sx_ < W - 2 and 0 <= sy_ < H - 2:
            sz = 1 if zz > 14 else 2
            ff = math.exp(-zz / 50)
            pc = (CYAN if pc_ < 0.4 else AMBER) * (1 - calm) + hexc('9ae8d0') * calm
            ix, iy = int(sx_), int(sy_)
            fr.C[iy:iy + sz, ix:ix + sz] += pc * 0.5 * ff
            fr.E[iy:iy + sz, ix:ix + sz] += pc * 0.25 * ff

def axon_screen(i, z, cam3):
    """screen position of axon i at depth z (for labels)"""
    zz = z - cam3['z']
    if zz <= 0.1:
        return None
    qx = (AX['x'][i] - cam3['x']) / zz - cam3.get('lx', 0.0)
    qy = (AX['y'][i] - cam3['y']) / zz - cam3.get('ly', 0.0)
    c, s = math.cos(-cam3.get('roll', 0.0)), math.sin(-cam3.get('roll', 0.0))
    return ((c * qx - s * qy) * F_PX + W / 2, (s * qx + c * qy) * F_PX + H / 2)

def face_screen(px, py, cam3):
    zz = -cam3['z']
    if zz <= 0.05:
        return None
    qx = (px - cam3['x']) / zz - cam3.get('lx', 0.0)
    qy = (py - cam3['y']) / zz - cam3.get('ly', 0.0)
    c, s = math.cos(-cam3.get('roll', 0.0)), math.sin(-cam3.get('roll', 0.0))
    return ((c * qx - s * qy) * F_PX + W / 2, (s * qx + c * qy) * F_PX + H / 2)
