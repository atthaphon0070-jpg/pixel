"""Microscopic world: artistic cross-section of fingertip skin.

One persistent world is used for scenes 02, 03, 05, 06, 07 and the return,
so cells, vessels and nerves stay consistent while the camera travels.
World units ~ pixels at zoom 1. x=0 is the centre of the burn, y=0 the skin
surface, y grows downward.
"""
import numpy as np
from .core import *

TAU = 2 * np.pi

# ---------------------------------------------------------------- palettes
EPI_H = ramp('#22091a', '#3d1229', '#5c1d3a', '#7e2c4c', '#a2435f', '#c36277', '#dc8a92', '#efb3b0')
EPI_D = ramp('#18060c', '#2c0a12', '#440f18', '#5e161c', '#7a1e20', '#962a24', '#ae3c2a', '#c4583a')
EPI_N = ramp('#251020', '#432036', '#6a3550', '#93526a', '#ba7684', '#d99ea0', '#f0c4b8', '#fde2d0')
NUC = ramp('#12061c', '#220c32', '#361650', '#4e2470', '#6a3a8c', '#8a58a6')
NUC_N = ramp('#0e1a24', '#18303e', '#24485a', '#346672', '#4c8a8c', '#70b0a8')
SC = ramp('#2c1018', '#4c2028', '#70383a', '#965a52', '#bc8270', '#dcae94', '#f0cfb4')
SC_D = ramp('#1a0806', '#34120a', '#58200e', '#7e3414', '#a44e20', '#c87032')
DERM = ramp('#160610', '#260a18', '#3a1022', '#50182e', '#6a223a', '#862e46', '#a24256', '#bd5c68')
DERM_I = ramp('#1e0608', '#340a0e', '#4e1014', '#6c1a1a', '#8c2620', '#ac3a2a', '#c85438', '#de7650')
FAT = ramp('#1c0e0a', '#301a12', '#4a2a1a', '#664026', '#845a36', '#a27a4c', '#c09c66')
RBC = ramp('#2e0306', '#52080c', '#7c1014', '#a81c1c', '#cc3328', '#e65a44', '#f48a6a')
NERVE = ramp('#24141c', '#382230', '#4e3438', '#6a4c44', '#8a6a56', '#a8886a', '#c8aa84')
AIR = ramp('#0a0507', '#12080a', '#1c0d0e', '#281310', '#361a12', '#482414')
IMM = ramp('#0c2428', '#143a3e', '#1e5456', '#2e7470', '#46958c', '#68b6a8', '#98d6c6', '#d0f2e6')

C_MEMB = hexc('#f6c6c8')
C_TEAL = hexc('#86dccb')
C_AMBER = hexc('#ffb54a')
C_HEAT = hexc('#ff7a26')
C_FLUID = hexc('#f2d39a')


# ---------------------------------------------------------------- geometry
def y_surf(x):
    return 2.2 * np.sin(x / 11.0) + 1.2 * np.sin(x / 4.7 + 1.0)


def y_dej(x):
    flat = 1 - 0.8 * np.exp(-(np.asarray(x, float) / 85.0) ** 4)
    return 128 + (15 * np.sin(x / 33.0 + 0.6) + 6 * np.sin(x / 12.5 + 1.3)) * flat


RB = 90.0            # blister half-width


def lift_shape(x):
    q = np.clip(1 - (x / RB) ** 2, 0, 1)
    return q ** 1.3


def damage_P(x, y):
    return np.sqrt((x / 120.0) ** 2 + ((y + 12) / 198.0) ** 2)


def damage(x, y, hr):
    if hr <= 0:
        return np.zeros_like(x)
    return smoothstep(hr, hr - 0.14, damage_P(x, y))


# ---------------------------------------------------------------- static rasters (vessels / nerves)
RX0, RY0, RRES = -520.0, -100.0, 2.0
RW, RH = int(1040 * RRES), int(1200 * RRES)


def _raster_paths(paths, maxr):
    dist = np.full((RH, RW), 1e4, F32)
    sval = np.zeros((RH, RW), F32)
    rad = np.zeros((RH, RW), F32)
    kind = np.zeros((RH, RW), np.int8)
    for (pts, s0, r, k) in paths:
        pts = np.asarray(pts, float)
        seg = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1))
        cum = s0 + np.concatenate([[0], np.cumsum(seg)])
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            pad = r + 4
            gx0 = int(max(0, (min(ax, bx) - pad - RX0) * RRES))
            gx1 = int(min(RW, (max(ax, bx) + pad - RX0) * RRES + 1))
            gy0 = int(max(0, (min(ay, by) - pad - RY0) * RRES))
            gy1 = int(min(RH, (max(ay, by) + pad - RY0) * RRES + 1))
            if gx0 >= gx1 or gy0 >= gy1:
                continue
            yy, xx = np.mgrid[gy0:gy1, gx0:gx1].astype(F32)
            wx = xx / RRES + RX0
            wy = yy / RRES + RY0
            d, tt = seg_dist(wx, wy, ax, ay, bx, by)
            cur = dist[gy0:gy1, gx0:gx1]
            better = d < cur
            cur[better] = d[better]
            sval[gy0:gy1, gx0:gx1][better] = (cum[i] + tt * seg[i])[better]
            rad[gy0:gy1, gx0:gx1][better] = r
            kind[gy0:gy1, gx0:gx1][better] = k
    return dist, sval, rad, kind


def _build():
    rng = np.random.default_rng(5)
    vpaths = []
    xs = np.arange(-520, 521, 4.0)
    art = np.stack([xs, 262 + 4 * np.sin(xs / 50.0)], 1)
    ven = np.stack([xs[::-1], 286 + 4 * np.sin(xs[::-1] / 45.0 + 1)], 1)
    vpaths.append((art, 0, 4.5, 0))
    vpaths.append((ven, 0, 5.5, 1))
    # capillary loops in dermal papillae
    xx = np.arange(-520, 520, 0.5)
    yd = y_dej(xx)
    mins = [xx[i] for i in range(1, len(xx) - 1) if yd[i] < yd[i - 1] and yd[i] <= yd[i + 1]]
    loops = []
    for xm in mins:
        top = y_dej(xm) + 12
        w = 4.5 + rng.uniform(-0.5, 1)
        up = bezier((xm - 7, 262 + 4 * np.sin((xm - 7) / 50)), (xm - 9, 220), (xm - w - 2, top + 30), (xm - w, top + 3), 18)
        arc_t = np.linspace(np.pi, 0, 9)
        arc = np.stack([xm + w * np.cos(arc_t), top + 3 - w * 0.9 * np.sin(arc_t)], 1)
        dn = bezier((xm + w, top + 3), (xm + w + 2, top + 30), (xm + 9, 230), (xm + 7, 286 + 4 * np.sin((xm + 7) / 45 + 1)), 18)
        pts = np.concatenate([up, arc[1:], dn[1:]])
        vpaths.append((pts, rng.uniform(0, 50), 2.6, 2))
        loops.append((xm, top))
    # deep vessels
    xs2 = np.arange(-520, 521, 5.0)
    vpaths.append((np.stack([xs2, 612 + 8 * np.sin(xs2 / 90.0)], 1), 0, 10.5, 0))
    vpaths.append((np.stack([xs2[::-1], 646 + 8 * np.sin(xs2[::-1] / 80.0 + 2)], 1), 0, 12.5, 1))
    # connecting vessels plexus -> deep
    for xc in (-300, -140, 60, 230, 400):
        vpaths.append((bezier((xc, 286), (xc + 20, 380), (xc - 25, 520), (xc + 10, 612), 24), 0, 3.6, 0))
    vd = _raster_paths(vpaths, 13)

    # nerves: free nerve endings in the epidermis converging into a trunk
    endings = [(-66, 0), (-24, 0), (14, 0), (54, 0)]
    junction = np.array([-14.0, 330.0])
    trunk = np.concatenate([
        bezier(junction, (-30, 380), (-70, 430), (-110, 520), 30),
        bezier((-110, 520), (-140, 590), (-150, 700), (-185, 800), 30)[1:],
        bezier((-185, 800), (-210, 880), (-215, 960), (-230, 1090), 30)[1:]])
    npaths = []
    ends = []
    L0 = 0
    branches = []
    for i, (xe, _) in enumerate(endings):
        ye = y_dej(xe) - 48 + 6 * np.sin(i * 2.1)
        pts = bezier((xe, ye), (xe + 3 * np.sin(i), ye + 40), (xe * 0.6 - 10, 250), junction, 40)
        wig = np.sin(np.linspace(0, 1, 40) * TAU * 2.5 + i) * 4 * np.sin(np.linspace(0, np.pi, 40))
        pts[:, 0] += wig
        branches.append(pts)
        ends.append((xe, ye))
        L0 = max(L0, path_len(pts))
    for pts in branches:
        npaths.append((pts, L0 - path_len(pts), 0.85, 0))
    npaths.append((trunk, L0, 3.2, 1))
    nd = _raster_paths(npaths, 5)
    return vd, nd, loops, ends, L0, trunk, branches


_VD, _ND, LOOPS, ENDINGS, NL0, TRUNK, BRANCHES = _build()
NERVE_TOTAL = NL0 + path_len(TRUNK)


def _sample(field, X, Y):
    gx = np.clip(np.rint((X - RX0) * RRES).astype(np.int64), 0, RW - 1)
    gy = np.clip(np.rint((Y - RY0) * RRES).astype(np.int64), 0, RH - 1)
    out = field[gy, gx]
    oob = (X < RX0) | (X > RX0 + RW / RRES) | (Y < RY0) | (Y > RY0 + RH / RRES)
    return out, oob


def nerve_point(s, branch=2):
    """World position at nerve parameter s along branch -> trunk."""
    if s <= NL0:
        pts = BRANCHES[branch]
        off = NL0 - path_len(pts)
        return path_point(pts, (s - off) / path_len(pts))
    return path_point(TRUNK, (s - NL0) / path_len(TRUNK))


# ---------------------------------------------------------------- particle sets (deterministic)
_r = np.random.default_rng(77)
N_DEB = 70
DEB_X = _r.uniform(-84, 84, N_DEB)
DEB_DY = _r.uniform(-22, 16, N_DEB)
DEB_R = _r.choice([0.8, 1.0, 1.4, 1.8], N_DEB)
DEB_PH = _r.uniform(0, TAU, N_DEB)
N_IMM = 15
IMM_T0 = 51.2 + np.sort(_r.uniform(0, 2.6, N_IMM))
IMM_LOOP = []
for i in range(N_IMM):
    cand = [l for l in LOOPS if abs(l[0]) < 110]
    IMM_LOOP.append(min(cand, key=lambda l: abs(l[0] - (-82 + 164 * i / (N_IMM - 1)))))
IMM_TX = np.linspace(-82, 82, N_IMM) + _r.uniform(-6, 6, N_IMM)
IMM_TY = _r.uniform(-14, 8, N_IMM)
IMM_R = _r.uniform(6.0, 8.5, N_IMM)
IMM_PH = _r.uniform(0, TAU, N_IMM)
# assign debris to nearest immune cell target, staggered clearing times
DEB_OWNER = np.array([np.argmin(np.abs(IMM_TX - x)) for x in DEB_X])
DEB_TC = IMM_T0[DEB_OWNER] + 2.0 + _r.uniform(0.0, 6.0, N_DEB)
N_FG = 26
FG_X = _r.uniform(-260, 260, N_FG)
FG_Y = _r.uniform(-120, 760, N_FG)
FG_R = _r.uniform(2.5, 7, N_FG)
FG_PH = _r.uniform(0, TAU, N_FG)
N_PL = 40
PL_X = _r.uniform(-80, 80, N_PL)
PL_T = _r.uniform(0, 1, N_PL)
PL_PH = _r.uniform(0, TAU, N_PL)
MITO = [(-1, 14, 0.0), (-1, 38, 0.9), (1, 22, 0.5), (1, 46, 1.4), (-1, 62, 1.8), (1, 70, 0.2)]


def imm_pos(i, t):
    """Immune cell world position + scale (0 before emerging)."""
    lx, ltop = IMM_LOOP[i]
    sx, sy = lx + 4, ltop + 10
    tx = IMM_TX[i]
    tyb = y_dej(tx) + IMM_TY[i]
    u = (t - IMM_T0[i]) / 3.2
    if u < 0:
        return sx, sy, 0.0
    e = ease(u)
    x = lerp(sx, tx, e) + 3 * np.sin(t * 1.7 + IMM_PH[i]) * e
    y = lerp(sy, tyb, e) + 2 * np.cos(t * 1.3 + IMM_PH[i]) * e
    sc = min(1.0, u * 3.0)
    return x, y, sc


# ---------------------------------------------------------------- epidermis cells
def epi_cells(Xe, Ye, ysurf, ydej, bay, t, S):
    """Xe/Ye: unlifted world coords of epidermis pixels. Returns colours."""
    hr = S['hr']
    f = np.clip((Ye - ysurf) / np.maximum(ydej - ysurf, 1), 0, 1)
    sxq = 1 + 0.85 * (1 - f) ** 2
    Xq = Xe / sxq
    wob_d = (lambda px, py: 0.22 * damage(px, py, hr)) if hr > 0 else None
    F1, F2, ID, dx, dy, SX, SY = voronoi(Xq, Ye, 14.0, 11, t * 0.6, wob=0.05, wobfn=wob_d)
    dx = dx * sxq
    dpix = damage(Xe, Ye, hr)
    dcell = np.clip(0.75 * damage(SX * sxq, SY, hr) + 0.25 * dpix, 0, 1) if hr > 0 else dpix
    newm = S['_new']                                  # 0..1 freshly regenerated tissue
    dcell = dcell * (1 - newm)
    e = F2 - F1
    rnd = hrand(ID, 3)
    dome = np.clip(e / 7.0, 0, 1)
    gran = vnoise(Xe * 0.9, Ye * 0.9 + t * 0.3, 1) - 0.5
    shade = 0.36 + 0.34 * np.sqrt(dome) - 0.022 * (dx * 0.6 + dy * 0.8) + 0.10 * (rnd - 0.5) + 0.06 * gran
    shade += 0.10 * (1 - f) - 0.12 * smoothstep(0.82, 1.0, f)          # basal cells darker
    # thermal damage: cells shrink, lose shape, darken
    shade = shade - 0.12 * dcell
    ch = dith(shade, EPI_H, bay)
    cdmg = dith(shade * 0.92 + 0.05 * dcell, EPI_D, bay)
    cnew = dith(shade + 0.04, EPI_N, bay)
    heal = S['heal']
    base_h = ch * (1 - heal)[:, None] + cnew * heal[:, None]
    col = base_h * (1 - dcell[:, None]) + cdmg * dcell[:, None]
    col = col * (1 - newm[:, None]) + cnew * newm[:, None]
    # nucleus
    rn = 3.7 * (1 - 0.45 * dcell)
    nd = np.sqrt((dx / 1.15) ** 2 + (dy / 0.92) ** 2)
    nuc = nd < rn
    frag = vnoise(Xe * 1.1 + 40, Ye * 1.1, 2) < 0.25 + 0.6 * dcell
    nuc &= ~(frag & (dcell > 0.45))
    if nuc.any():
        nv = 0.25 + 0.55 * (1 - nd[nuc] / rn[nuc]) - 0.25 * dcell[nuc] - 0.04 * (dx[nuc] + dy[nuc]) / 3
        cn = dith(nv, NUC, bay[nuc])
        cnn = dith(nv + 0.1, NUC_N, bay[nuc])
        nw = newm[nuc][:, None] * 0.6
        col[nuc] = cn * (1 - nw) + cnn * nw
        nucl = nuc & (nd < 1.0) & (dcell < 0.4)
        col[nucl] = col[nucl] * 0.6 + 0.4 * hexc('#c8a0e0')
    # membranes: crisp & bright when healthy, gapped & broken when damaged
    gap = 1.0 + 1.6 * dcell
    memb = e < 1.05
    interst = (e < gap) & ~memb
    broken = vnoise(Xe * 0.5, Ye * 0.5 + 9, 4) < dcell * 0.75
    mcol = C_MEMB * (1 - heal)[:, None] + C_TEAL * 0.9 * heal[:, None]
    mcol = mcol * (1 - newm[:, None]) + (C_TEAL * 0.85 + 0.15 * C_MEMB) * newm[:, None]
    ma = (0.55 - 0.3 * dcell) * (~broken)
    m2 = memb
    col[m2] = col[m2] * (1 - ma[m2][:, None]) + mcol[m2] * ma[m2][:, None]
    col[interst] = col[interst] * 0.7 + 0.3 * hexc('#3a0c14') 
    col[memb & broken] = col[memb & broken] * 0.45
    return col, dcell


def sc_cells(Xe, Ye, ysurf, bay, t, S):
    F1, F2, ID, dx, dy, SX, SY = voronoi(Xe / 4.2, (Ye - ysurf) * 1.3, 5.0, 23, 0.0, wob=0.0)
    e = F2 - F1
    rnd = hrand(ID, 2)
    v = 0.45 + 0.25 * rnd + 0.2 * np.clip(e, 0, 1) - 0.15 * ((Ye - ysurf) / 9)
    d = damage(Xe, Ye, S['hr']) * (1 - S['_new'])
    c = dith(v, SC, bay) * (1 - d[:, None]) + dith(v * 0.9, SC_D, bay) * d[:, None]
    c[e < 0.35] *= 0.55
    return c


# ---------------------------------------------------------------- main render
def render(t, cam, S):
    img = np.zeros((H, W, 3), F32)
    X, Y = cam.world()
    if S.get('haze', 0) > 0:
        hz = S['haze']
        X = X + hz * 1.6 * np.sin(Y * 0.16 + t * 7.0) * smoothstep(240, 0, Y)
        Y = Y + hz * 1.0 * np.sin(X * 0.11 + t * 5.3) * smoothstep(240, 0, Y)
    ys = y_surf(X)
    yd = y_dej(X)
    L = S['lift']
    Lx = L * lift_shape(X) if L > 0 else np.zeros_like(X)
    # coordinates inside the lifted roof
    roof_zone = Y < yd - Lx
    Ye = np.where(roof_zone, Y + Lx, Y)
    air = roof_zone & (Ye < ys)
    sc = roof_zone & (Ye >= ys) & (Ye < ys + 9)
    epi = roof_zone & (Ye >= ys + 9)
    cavity = (~roof_zone) & (Y < yd)
    derm = Y >= yd
    hr = S['hr']
    # regeneration: new tissue spreading in from surviving wound edges
    Rf = S['rf']
    new_sheet = smoothstep(Rf, Rf + 14, np.abs(X)) * S['regen_on']
    new_full = S['roof_gone']          # 0..1 dissolve of dead roof -> new epidermis (time-lapse)

    # --- air above the skin
    if air.any():
        a_y = Y[air]
        v = 0.28 + 0.32 * smoothstep(-220, 0, a_y) + 0.12 * fbm(X[air] * 0.01, a_y * 0.02 + t * 0.05, 2, 3)
        heat_air = S['heat_air']
        v = v + heat_air * 0.5 * smoothstep(-160, 0, a_y) * (0.8 + 0.2 * np.sin(X[air] * 0.05 + t * 3))
        img[air] = dith(v, AIR, BAYER[air])
        if heat_air > 0:
            img[air] += (heat_air * 0.35 * smoothstep(-200, 0, a_y) * np.exp(-np.abs(X[air]) / 140))[:, None] * C_HEAT

    # --- epidermis (roof or intact)
    S['_new'] = np.zeros(1, F32)
    if epi.any():
        Xe, Yv = X[epi], Ye[epi]
        dead_new = np.zeros_like(Xe)
        if new_full > 0:
            front = (1 - new_full) * (RB + 40) + 6 * (BAYER[epi] - 0.5) + 10 * (vnoise(Xe * 0.1, Yv * 0.1, 2) - 0.5) - 0.25 * (Yv - 60)
            dead_new = ((np.abs(Xe) > front) | (new_full >= 1)).astype(F32)
        S['_new'] = dead_new
        S['heal'] = np.full_like(Xe, S['heal_g'])
        col, dc = epi_cells(Xe, Yv, ys[epi], yd[epi], BAYER[epi], t, S)
        img[epi] = col
    if sc.any():
        S['_new'] = np.zeros(sc.sum(), F32)
        if new_full > 0:
            front = (1 - new_full) * (RB + 40) + 6 * (BAYER[sc] - 0.5) + 10 * (vnoise(X[sc] * 0.1, Ye[sc] * 0.1, 2) - 0.5) - 0.25 * (Ye[sc] - 60)
            S['_new'] = ((np.abs(X[sc]) > front) | (new_full >= 1)).astype(F32)
        img[sc] = sc_cells(X[sc], Ye[sc], ys[sc], BAYER[sc], t, S)

    # --- dermis
    if derm.any():
        Xd, Yd = X[derm], Y[derm]
        ydd = yd[derm]
        bd = BAYER[derm]
        w1 = fbm(Xd * 0.012, Yd * 0.03, 3, 1)
        fib = np.sin(Yd * 0.33 + w1 * 26 + Xd * 0.02)
        bundle = fbm(Xd * 0.025, Yd * 0.06, 3, 2)
        pap = np.exp(-(Yd - ydd) / 38.0)
        v = 0.26 + 0.16 * fib * (0.4 + bundle) + 0.12 * (fbm(Xd * 0.08, Yd * 0.08, 2, 3) - 0.5) + 0.16 * pap
        v -= 0.10 * smoothstep(300, 700, Yd)
        dd = damage(Xd, Yd, hr) * (1 - S['derm_clear'])
        infl = S['infl'] * np.exp(-np.abs(Xd) / 150) * np.exp(-np.clip(Yd - ydd, 0, None) / 160)
        c = dith(v, DERM, bd)
        ci = dith(v + 0.05, DERM_I, bd)
        cd = dith(v * 0.85, EPI_D, bd)
        hg = S['heal_g']
        cn = dith(v + 0.06, ramp('#1e0c16', '#341424', '#4e2034', '#6a3046', '#884458', '#a65e6c', '#c47e84', '#dca2a0'), bd)
        c = c * (1 - hg) + cn * hg
        c = c * (1 - infl[:, None]) + ci * infl[:, None]
        c = c * (1 - dd[:, None] * 0.85) + cd * dd[:, None] * 0.85
        # fibroblasts
        F1, F2, ID, dx, dy, SX, SY = voronoi(Xd, Yd, 34.0, 5, t * 0.3, wob=0.05)
        fb = (hrand(ID, 1) < 0.4) & (((dx / 6.0) ** 2 + (dy / 1.8) ** 2) < 1)
        c[fb] = c[fb] * 0.4 + dith(0.55 * np.ones(fb.sum(), F32), NUC, bd[fb]) * 0.6
        # fat lobules deeper
        fat = Yd > 690 + 30 * np.sin(Xd / 70)
        if fat.any():
            F1, F2, ID, dx, dy, SX, SY = voronoi(Xd[fat], Yd[fat], 40.0, 9, t * 0.2, wob=0.03)
            e = F2 - F1
            fv = 0.35 + 0.35 * np.clip(e / 16, 0, 1) - 0.01 * (dx + dy) + 0.1 * (hrand(ID, 2) - 0.5)
            fc = dith(fv, FAT, bd[fat])
            fc[e < 2.0] = fc[e < 2.0] * 0.5
            c[fat] = fc
        # vessels
        vdist, oob = _sample(_VD[0], Xd, Yd)
        vin = (vdist < 15) & ~oob
        if vin.any():
            idx = np.nonzero(vin)[0]
            vd_ = vdist[idx]
            vs, _ = _sample(_VD[1], Xd[idx], Yd[idx])
            vr, _ = _sample(_VD[2], Xd[idx], Yd[idx])
            vk, _ = _sample(_VD[3], Xd[idx], Yd[idx])
            dil = 1 + S['dilate'] * np.where(vk == 2, 0.45, 0.2) * np.exp(-np.abs(Xd[idx]) / 170)
            R = vr * dil
            inside = vd_ < R
            ii = idx[inside]
            vd2, vs2, R2, vk2 = vd_[inside], vs[inside], R[inside], vk[inside]
            spacing = np.where(vk2 == 2, 7.5, 9.0)
            ph = (vs2 - S['flow'] * t) / spacing
            fr = ph - np.floor(ph)
            along = (fr - 0.5) * spacing
            lane = np.where(vk2 == 2, 0, np.sign(np.sin(np.floor(ph) * 2.7)) * R2 * 0.35)
            q = (along / (spacing * 0.36)) ** 2 + ((vd2 - np.abs(lane)) / (np.minimum(R2, 4.2) * 0.95)) ** 2
            rbc = q < 1
            rv = np.where(rbc, 0.62 + 0.22 * (1 - np.clip(q, 0, 1)) - 0.08 * (along / spacing), 0.30 + 0.12 * (vd2 / R2))
            vc = dith(rv, RBC, bd[ii])
            wall = vd2 > R2 - 1.3
            vc[wall] = vc[wall] * 0.65 + 0.35 * hexc('#c76272')
            vein = (vk2 == 1)
            vc[vein] = vc[vein] * np.array([0.78, 0.72, 0.95], F32)
            c[ii] = vc
            # subtle luminous halo around vessels
            halo = (~inside) & (vd_ < R + 3.0)
            c[idx[halo]] += 0.05 * hexc('#ff6a6a')
        # nerves
        ndist, noob = _sample(_ND[0], Xd, Yd)
        nin = (ndist < 6) & ~noob
        if nin.any():
            idx = np.nonzero(nin)[0]
            nr, _ = _sample(_ND[2], Xd[idx], Yd[idx])
            ins = ndist[idx] < nr
            ii = idx[ins]
            ns, _ = _sample(_ND[1], Xd[ii], Yd[ii])
            nk, _ = _sample(_ND[3], Xd[ii], Yd[ii])
            nv = 0.45 + 0.35 * (1 - ndist[ii] / nr[ins])
            node = (nk == 1) & (np.abs(((ns / 16.0) % 1) - 0.5) > 0.46)
            nv = nv - 0.3 * node
            nc = dith(nv, NERVE, bd[ii])
            pulse = _pulse(ns, S)
            nc = nc + pulse[:, None] * hexc('#fff0c0') * 1.2
            c[ii] = nc
            halo = (~ins) & (ndist[idx] < nr + 2.5)
            hh = idx[halo]
            if hh.size:
                ns2, _ = _sample(_ND[1], Xd[hh], Yd[hh])
                c[hh] += (0.04 + _pulse(ns2, S) * 0.6)[:, None] * C_AMBER
        img[derm] = c

    # --- nerve endings inside the epidermis (drawn through cells)
    # sample nerve raster for the epidermis region too (endings climb above the DEJ)
    em = epi & (Ye > 40)
    if em.any():
        Xe, Yv = X[em], Ye[em]
        ndist, noob = _sample(_ND[0], Xe, Yv)
        nr, _ = _sample(_ND[2], Xe, Yv)
        ins = (ndist < nr) & ~noob
        if ins.any():
            ns, _ = _sample(_ND[1], Xe[ins], Yv[ins])
            nv = 0.55 + 0.3 * (1 - ndist[ins] / nr[ins])
            nc = dith(nv, NERVE, BAYER[em][ins]) + _pulse(ns, S)[:, None] * hexc('#fff0c0') * 1.2
            sub = img[em]
            roofed = (np.abs(Xe[ins]) < RB) & (L > 0.5)
            nc[roofed] = sub[ins][roofed]           # endings inside a lifted roof are hidden
            sub[ins] = nc
            img[em] = sub

    # --- blister cavity: fluid + regenerating sheet on the floor
    if cavity.any():
        Xc, Yc = X[cavity], Y[cavity]
        ydc = yd[cavity]
        bc = BAYER[cavity]
        depth = ydc - Yc                      # 0 at floor .. Lx at roof
        Lc = Lx[cavity]
        v = 0.30 + 0.15 * fbm(Xc * 0.03, Yc * 0.05 + t * 0.15, 2, 4) + 0.10 * (depth / np.maximum(Lc, 1))
        v = v + 0.12
        fc = dith(v, ramp('#3a1a18', '#5a3022', '#7e4c2e', '#a06c3c', '#c0904e', '#dcb46a', '#f0d494'), bc)
        under = dith(0.35 + 0.2 * fbm(Xc * 0.05, Yc * 0.05, 2, 1), DERM, bc)
        fc = fc * 0.62 + under * 0.38
        caust = np.abs(np.sin(fbm(Xc * 0.04 + t * 0.2, Yc * 0.06, 2, 5) * 18)) < 0.12
        fc = fc + caust[:, None] * 0.18 * C_FLUID
        sp = (vnoise(Xc * 0.6 + t * 1.5, Yc * 0.6 - t * 2.0, 1) > 0.93)
        fc = fc + sp[:, None] * 0.25 * C_FLUID
        roof_rim = (Lc - depth) < 1.5
        floor_rim = depth < 1.2
        fc[roof_rim] = fc[roof_rim] * 0.5 + 0.5 * hexc('#ffd2a0')
        fc[floor_rim] = fc[floor_rim] * 0.6 + 0.4 * hexc('#e88a70')
        # new keratinocyte sheet migrating over the floor
        hn = 18 * new_sheet[cavity]
        ns_ = depth < hn
        if ns_.any():
            S['_new'] = np.ones(ns_.sum(), F32)
            S['heal'] = np.full(ns_.sum(), 1.0, F32)
            off = np.sign(Xc[ns_]) * (RB - Rf) * 0.6
            ccol, _ = epi_cells(Xc[ns_] + off, Yc[ns_], ydc[ns_] - 20, ydc[ns_], bc[ns_], t, dict(S, hr=0))
            fc[ns_] = ccol
        img[cavity] = fc

    return img


def _pulse(ns, S):
    p = np.zeros(ns.shape, F32)
    for (sp, amp) in S.get('pulses', []):
        p += amp * np.exp(-((ns - sp) / 9.0) ** 2)
    return p


# ---------------------------------------------------------------- overlays (screen space)
def overlays(img, t, cam, S):
    z = cam.z
    hr = S['hr']
    # heat: glowing front + warm interior (restrained, localised)
    if S['heat_glow'] > 0:
        X, Y = cam.world()
        P = damage_P(X, Y)
        n = fbm(X * 0.02 + t * 0.4, Y * 0.02 - t * 0.6, 2, 2)
        g = S['heat_glow'] * (np.exp(-((P - hr) / 0.10) ** 2) * 0.55 + 0.30 * smoothstep(hr, 0, P)) * (0.7 + 0.6 * n)
        g = g * smoothstep(-60, 0, Y)
        img += g[..., None] * C_HEAT * 0.55
        img += (g ** 2)[..., None] * C_AMBER * 0.25
    # separation crack along the DEJ
    if S['crack'] > 0:
        for side in (-1, 1):
            xs = np.linspace(0, side * RB * S['crack'], 30)
            pts = [cam.screen(x, y_dej(x) - S['lift'] * lift_shape(x) * 0 - 1) for x in xs]
            polyline(img, pts, 0.7 * max(1, z * 0.5), C_AMBER * 0.8, alpha=0.8 * (1 - S['lift'] / 30), mode='add')
    # plasma leaking from capillaries into the blister
    if S['plasma'] > 0:
        for i in range(N_PL):
            u = (t * 0.45 + PL_T[i]) % 1.0
            x = PL_X[i] + 3 * np.sin(t * 2 + PL_PH[i])
            y0 = y_dej(x) + 22
            y1 = y_dej(x) - S['lift'] * lift_shape(x) * (0.2 + 0.7 * PL_T[i])
            y = lerp(y0, y1, u)
            sx, sy = cam.screen(x, y)
            a = S['plasma'] * np.sin(np.pi * u)
            blob(img, sx, sy, 0.9 * max(1, z * 0.6), C_FLUID, 0.75 * a)
    # debris from damaged cells, cleared by immune cells
    if S['debris'] > 0:
        for i in range(N_DEB):
            x = DEB_X[i] + 1.5 * np.sin(t * 0.8 + DEB_PH[i])
            y = y_dej(x) + DEB_DY[i] - (S['lift'] * lift_shape(x) * 0.5 if DEB_DY[i] < 0 else 0) + np.cos(t * 0.6 + DEB_PH[i])
            tc = DEB_TC[i]
            a = S['debris']
            if t > tc - 0.7:
                ix, iy, _ = imm_pos(DEB_OWNER[i], t)
                k = ease((t - (tc - 0.7)) / 0.7)
                x, y = lerp(x, ix, k), lerp(y, iy, k)
                a *= (1 - ease((t - tc) / 0.4)) if t > tc else 1
            if a <= 0.01:
                continue
            sx, sy = cam.screen(x, y)
            blob(img, sx, sy, DEB_R[i] * max(1, z * 0.55), hexc('#3a120c') if i % 3 else hexc('#7a3416'), a)
    # immune cells
    if S['immune'] > 0:
        for i in range(N_IMM):
            x, y, sc = imm_pos(i, t)
            if sc <= 0:
                continue
            _immune_cell(img, cam, x, y, IMM_R[i] * sc, t, IMM_PH[i], S['immune'] * sc)
    # dividing cells at the regeneration front
    if S['mitosis'] > 0:
        for (side, off, ph) in MITO:
            x = side * (S['rf'] + off)
            if abs(x) > RB + 40:
                continue
            y = y_dej(x) - S['lift'] * lift_shape(x) * 0 - 8
            p = ((t * 0.42 + ph) % 1.0)
            _mitosis(img, cam, x, y, p, S['mitosis'])
    # protein unfolding close-up
    if S['proteins'] > 0:
        _proteins(img, cam, t, S)
    # nerve-ending activation rings
    if S['nerve_flash'] > 0:
        for (xe, ye) in ENDINGS:
            sx, sy = cam.screen(xe, ye)
            k = S['nerve_flash']
            glow(img, sx, sy, 6 * z, C_AMBER, 0.9 * k)
            ring_r = (1 - k) * 18 * z + 4
            _ring(img, sx, sy, ring_r, 0.8, C_AMBER, 0.6 * k)
    # out-of-focus foreground particles (parallax 1.5 => depth)
    for i in range(N_FG):
        x = FG_X[i] + 6 * np.sin(t * 0.3 + FG_PH[i])
        y = FG_Y[i] + 8 * np.cos(t * 0.25 + FG_PH[i])
        sx, sy = cam.screen_par(x, y, 1.45, ref=(0, 120))
        if -30 < sx < W + 30 and -30 < sy < H + 30:
            r = FG_R[i] * cam.z ** 0.5
            col = C_TEAL * 0.5 if (S['heal_g'] > 0.3 and i % 2) else hexc('#ff9aa8') * 0.5
            blob(img, sx, sy, r, col, 0.16, soft=r * 0.7, mode='add')


def _ring(img, x, y, r, w, col, a):
    reg = region(x, y, r + w + 2)
    if reg is None:
        return
    x0, x1, y0, y1, xx, yy = reg
    d = np.abs(np.sqrt((xx - x) ** 2 + (yy - y) ** 2) - r)
    img[y0:y1, x0:x1] += (np.clip(1 - d / (w + 0.5), 0, 1) * a)[..., None] * col


def _immune_cell(img, cam, x, y, r, t, ph, a):
    sx, sy = cam.screen(x, y)
    R = r * cam.z
    reg = region(sx, sy, R * 1.4 + 3)
    if reg is None:
        return
    x0, x1, y0, y1, xx, yy = reg
    dx, dy = xx - sx, yy - sy
    th = np.arctan2(dy, dx)
    rr = R * (1 + 0.13 * np.sin(3 * th + ph + t * 1.8) + 0.07 * np.sin(5 * th - t * 2.3 + ph * 2))
    d = np.sqrt(dx * dx + dy * dy)
    ins = d < rr
    q = np.clip(d / rr, 0, 1)
    v = 0.35 + 0.45 * np.sqrt(1 - q ** 2) - 0.12 * (dx + dy) / max(R, 1)
    bay = BAYER[y0:y1, x0:x1]
    col = dith(v, IMM, bay)
    # lobed nucleus
    for k in range(3):
        ang = ph + k * 2.1 + t * 0.4
        cx, cy = sx + np.cos(ang) * R * 0.32, sy + np.sin(ang) * R * 0.32
        nd = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        nuc = nd < R * 0.27
        col[nuc] = dith(0.3 + 0.4 * (1 - nd[nuc] / (R * 0.27)), NUC, bay[nuc])
    gran = (vnoise(xx * 0.8 + ph * 10, yy * 0.8, 3) > 0.82) & (q < 0.85)
    col[gran] = col[gran] * 0.6 + 0.4 * hexc('#e8fff4')
    rim = ins & (q > 0.86)
    col[rim] = col[rim] * 0.4 + 0.6 * hexc('#bff5e6')
    reg_img = img[y0:y1, x0:x1]
    m = ins.astype(F32) * a
    reg_img[:] = reg_img * (1 - m[..., None]) + col * m[..., None]
    halo = np.clip(1 - (d - rr) / (R * 0.5 + 1), 0, 1) * (~ins)
    reg_img += (halo * 0.18 * a)[..., None] * C_TEAL


def _mitosis(img, cam, x, y, p, a):
    sx, sy = cam.screen(x, y)
    R = 6.8 * cam.z
    sep = R * 0.95 * ease((p - 0.45) / 0.45)
    reg = region(sx, sy, R * 2.4 + 3)
    if reg is None:
        return
    x0, x1, y0, y1, xx, yy = reg
    stretch = 1 + 0.25 * ease((p - 0.3) / 0.3)
    d1 = np.sqrt(((xx - sx + sep) / stretch) ** 2 + (yy - sy) ** 2) - R * (0.85 if sep > 0 else 1)
    d2 = np.sqrt(((xx - sx - sep) / stretch) ** 2 + (yy - sy) ** 2) - R * (0.85 if sep > 0 else 1)
    k = R * 0.6 * (1 - ease((p - 0.75) / 0.25)) + 0.5
    hmin = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0, 1)
    d = d2 * (1 - hmin) + d1 * hmin - k * hmin * (1 - hmin)
    ins = d < 0
    bay = BAYER[y0:y1, x0:x1]
    v = 0.45 + 0.4 * np.clip(-d / R, 0, 1)
    col = dith(v, EPI_N, bay)
    # chromosomes: metaphase plate -> two sets
    if p < 0.45:
        chrom = (np.abs(xx - sx) < 0.9) & (np.abs(yy - sy) < R * 0.5) & (p > 0.12)
        nucl = (np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2) < R * 0.4) & (p <= 0.12)
        col[nucl] = hexc('#4c8a8c')
    else:
        off = R * 0.15 + sep * 0.75
        chrom = ((np.abs(np.abs(xx - sx) - off) < 1.0) & (np.abs(yy - sy) < R * 0.42))
    col[chrom] = hexc('#ffd27a')
    rim = ins & (d > -1.3)
    col[rim] = col[rim] * 0.35 + 0.65 * C_TEAL
    reg_img = img[y0:y1, x0:x1]
    m = ins.astype(F32) * a
    reg_img[:] = reg_img * (1 - m[..., None]) + col * m[..., None]
    halo = np.clip(1 - d / (R * 0.6), 0, 1) * (~ins)
    reg_img += (halo * 0.12 * a)[..., None] * C_TEAL


PROT_CELL = (30.0, 56.0)


def _proteins(img, cam, t, S):
    """Folded protein ribbons inside one cell lose their shape as heat rises."""
    u = S['unfold']
    a = S['proteins']
    cx, cy = PROT_CELL
    rng = np.random.default_rng(3)
    sx, sy = cam.screen(cx, cy)
    _ring(img, sx, sy, 7.5 * cam.z, 0.8, lerp(hexc('#9fe8d8'), hexc('#ffa040'), u), 0.35 * a)
    for k in range(5):
        ox, oy = rng.uniform(-2.5, 2.5), rng.uniform(-2.0, 2.0)
        ang = rng.uniform(0, TAU)
        s = np.linspace(0, 1, 60)
        # folded: compact helix bundle ; unfolded: loose wandering strand
        fx = 1.1 * np.cos(s * TAU * 3 + ang) + (s - 0.5) * 1.6
        fy = 1.1 * np.sin(s * TAU * 3 + ang) * 0.6 + np.sin(s * TAU * 1.5) * 0.6
        ux = (s - 0.5) * 8.0 + 0.6 * np.sin(s * 23 + t * 3 + k)
        uy = 1.5 * np.sin(s * 7 + k + t * 1.7) + 0.5 * np.sin(s * 19 - t * 2)
        ca, sa = np.cos(ang), np.sin(ang)
        px = lerp(fx, ux, u)
        py = lerp(fy, uy, u)
        wx = cx + ox + px * ca - py * sa
        wy = cy + oy + px * sa + py * ca
        pts = np.stack(cam.screen(wx, wy), 1)
        col = lerp(hexc('#9fe8d8'), hexc('#ffa040'), u)
        polyline(img, pts, 0.75, col, alpha=0.95 * a)
