"""Tiny Swimmers Universe - locked character masters (ROBITO, DAVID, LISA).

Every character is a sperm-cell silhouette (oval head, short midpiece with a
mitochondrial helix, one long flagellum) with a fictional, procedurally rigged
face. All proportions below are the LOCKED design values - do not change them
between scenes or episodes without creative approval.
"""
import numpy as np
from core import (XX, YY, W, H, hexc, lerp, smooth, blend, add, tube_polyline,
                  SAPPHIRE, AMBER, ORCHID, glow)


def ramp(*hexes):
    return np.stack([hexc(h) for h in hexes])


CHARS = {
    'robito': dict(
        name='ROBITO',
        a=1.00, b=0.76, taper=0.16,          # slightly elongated oval head
        ramp=ramp('#3E5677', '#6F87A8', '#A9BED6', '#DCE6F0', '#F7FAFC'),
        accent=SAPPHIRE, accent_dark=hexc('#1F4E96'),
        iris=(hexc('#8CC8FF'), hexc('#3A86E8'), hexc('#173E7A')),
        sclera=hexc('#F4F9FF'), brow=hexc('#22406F'), outline=hexc('#0C1830'),
        mouth=hexc('#2A2140'), tongue=hexc('#E07A8E'), blush=hexc('#F2A3B4'),
        eye_rx=0.235, eye_ry=0.315, eye_sep=0.37, eye_y=-0.06,
        brow_w=0.085, brow_len=1.25, brow_base=(0.0, 0.25, 0.0),   # (raise, tilt, curve offset)
        mouth_w=0.20, mouth_y=0.44, m_tilt=0.0, lashes=False, blush_base=0.0,
        tail_len=4.6, tail_freq=1.55,
    ),
    'david': dict(
        name='DAVID',
        a=0.93, b=0.88, taper=0.08,          # wider, rounder head
        ramp=ramp('#6B573D', '#A08865', '#D4C19E', '#F0E5CD', '#FFF8EA'),
        accent=AMBER, accent_dark=hexc('#B5741C'),
        iris=(hexc('#FFD889'), hexc('#E39A2E'), hexc('#714510')),
        sclera=hexc('#FFFBF2'), brow=hexc('#6A4217'), outline=hexc('#22160E'),
        mouth=hexc('#3A1E1C'), tongue=hexc('#E77D7A'), blush=hexc('#F5A58E'),
        eye_rx=0.265, eye_ry=0.34, eye_sep=0.38, eye_y=-0.05,
        brow_w=0.065, brow_len=1.15, brow_base=(0.12, -0.1, 0.1),
        mouth_w=0.24, mouth_y=0.46, m_tilt=0.22, lashes=False, blush_base=0.1,
        tail_len=4.3, tail_freq=1.8,
    ),
    'lisa': dict(
        name='LISA',
        a=1.00, b=0.79, taper=0.12,          # elegant oval head
        ramp=ramp('#5C4D76', '#9384AD', '#C8BBDA', '#EDE6F4', '#FFFBFF'),
        accent=ORCHID, accent_dark=hexc('#B0529B'),
        iris=(hexc('#D2ADFF'), hexc('#8B58DE'), hexc('#43207C')),
        sclera=hexc('#FBF8FF'), brow=hexc('#5B2F64'), outline=hexc('#1D1130'),
        mouth=hexc('#3B1838'), tongue=hexc('#E681A6'), blush=hexc('#F3A6CC'),
        eye_rx=0.24, eye_ry=0.315, eye_sep=0.365, eye_y=-0.06,
        brow_w=0.05, brow_len=1.2, brow_base=(0.05, -0.05, 0.25),
        mouth_w=0.18, mouth_y=0.44, m_tilt=0.0, lashes=True, blush_base=0.25,
        tail_len=4.7, tail_freq=1.45,
    ),
    # generic background swimmers / cells: neutral pearl, no identity accent
    'generic': dict(
        name='GENERIC',
        a=1.0, b=0.72, taper=0.15,
        ramp=ramp('#5D6E8C', '#8C9CB6', '#BCC8D8', '#E3EAF2', '#F7FAFC'),
        accent=hexc('#7FCFE0'), accent_dark=hexc('#4C8FA6'),
        iris=(hexc('#AAB4C8'), hexc('#6E7A92'), hexc('#2E3850')),
        sclera=hexc('#F4F9FF'), brow=hexc('#2E3850'), outline=hexc('#141E36'),
        mouth=hexc('#2A2140'), tongue=hexc('#E07A8E'), blush=hexc('#F2A3B4'),
        eye_rx=0.2, eye_ry=0.28, eye_sep=0.35, eye_y=-0.06,
        brow_w=0.06, brow_len=1.1, brow_base=(0, 0, 0),
        mouth_w=0.2, mouth_y=0.44, m_tilt=0.0, lashes=False, blush_base=0.0,
        tail_len=4.5, tail_freq=1.5,
    ),
}

# ---- expression rig ---------------------------------------------------------------
_N = dict(lid=0.92, lid_tilt=0.0, low=0.05, brow_y=0.0, brow_tilt=0.0, brow_curve=0.25,
          m_curve=0.25, m_open=0.0, m_w=1.0, m_round=0.0, pupil=1.0, blush=0.0, asym=0.0,
          squash=0.0)


def _e(**kw):
    d = dict(_N)
    d.update(kw)
    return d


EXPR = {
    'neutral': _e(),
    'blink': _e(lid=0.0, low=0.05),
    'half': _e(lid=0.5, brow_y=-0.1),
    'smile': _e(lid=0.86, low=0.2, brow_y=0.12, m_curve=0.75, blush=0.35),
    'happy': _e(lid=0.88, low=0.34, brow_y=0.3, brow_tilt=-0.1, m_curve=1.0, m_open=0.6, blush=0.65),
    'excited': _e(lid=1.12, low=0.08, brow_y=0.65, brow_curve=0.45, m_curve=1.0, m_open=0.85,
                  pupil=1.18, blush=0.55),
    'surprise': _e(lid=1.22, low=0.0, brow_y=0.95, brow_curve=0.5, m_curve=0.0, m_open=0.75,
                   m_round=1.0, m_w=0.6, pupil=0.72),
    'fear': _e(lid=1.2, low=0.0, lid_tilt=-0.25, brow_y=0.75, brow_tilt=-0.95, brow_curve=-0.1,
               m_curve=-0.8, m_open=0.45, m_w=1.0, pupil=0.5),
    'sad': _e(lid=0.66, lid_tilt=-0.35, brow_y=0.1, brow_tilt=-0.75, m_curve=-0.6, pupil=1.05),
    'concern': _e(lid=0.88, lid_tilt=-0.15, brow_y=0.22, brow_tilt=-0.5, m_curve=-0.3, m_w=0.8),
    'determined': _e(lid=0.74, lid_tilt=0.32, low=0.16, brow_y=-0.35, brow_tilt=0.65,
                     brow_curve=0.1, m_curve=0.45, m_w=0.9),
    'confident': _e(lid=0.82, lid_tilt=0.15, low=0.12, brow_y=-0.1, brow_tilt=0.35,
                    m_curve=0.7, m_w=1.0),
    'confused': _e(lid=0.92, brow_y=0.25, asym=0.8, m_curve=-0.25, m_w=0.7),
    'curious': _e(lid=1.02, brow_y=0.42, asym=0.3, m_curve=0.25, m_open=0.18, m_round=0.7,
                  m_w=0.5, pupil=1.12),
    'relief': _e(lid=0.55, lid_tilt=-0.1, brow_y=0.15, brow_tilt=-0.3, m_curve=0.6),
    'embarrassed': _e(lid=0.78, low=0.26, brow_y=0.25, brow_tilt=-0.45, m_curve=0.5, m_w=0.75,
                      blush=1.0),
    'nervous': _e(lid=1.04, brow_y=0.45, brow_tilt=-0.5, m_curve=-0.15, m_open=0.28, m_w=0.95,
                  pupil=0.8),
    'wonder': _e(lid=1.1, low=0.0, brow_y=0.55, brow_curve=0.45, m_curve=0.45, m_open=0.4,
                 m_round=0.35, pupil=1.25, blush=0.2),
    'dizzy': _e(lid=0.78, brow_y=0.3, asym=1.0, m_curve=-0.1, m_open=0.3, m_w=0.8,
                m_round=0.0, pupil=0.7),
}


def mix_expr(a, b, t):
    ea = EXPR[a] if isinstance(a, str) else a
    eb = EXPR[b] if isinstance(b, str) else b
    t = float(smooth(t))
    out = {k: ea[k] + (eb[k] - ea[k]) * t for k in ea}
    # keep the round "o" mouth from popping between shapes
    return out


class Track:
    """Keyframed expression / look / pose track with anticipation & procedural blinks."""

    def __init__(self, keys, blink_seed=0, blink_every=3.2, trans=0.28):
        self.keys = sorted(keys, key=lambda k: k[0])  # (time, expr_name)
        self.trans = trans
        r = np.random.default_rng(blink_seed)
        self.blinks = list(np.cumsum(r.uniform(blink_every * 0.6, blink_every * 1.4, 60)))

    def expr(self, t):
        ks = self.keys
        cur = ks[0][1]
        for i in range(len(ks)):
            if t >= ks[i][0]:
                cur_i = i
        e = EXPR[ks[0][1]]
        if t < ks[0][0]:
            e = dict(EXPR[ks[0][1]])
        else:
            i = max(j for j in range(len(ks)) if t >= ks[j][0])
            prev = ks[i - 1][1] if i > 0 else ks[i][1]
            p = (t - ks[i][0]) / self.trans
            e = mix_expr(prev, ks[i][1], p)
            # anticipation: a small squint/dip right before a big change
            if i > 0 and ks[i][1] in ('surprise', 'excited', 'fear', 'wonder') and p < 0.35:
                e['lid'] *= 0.8
        e = dict(e)
        # procedural blink
        for b in self.blinks:
            if b - 0.09 <= t <= b + 0.09:
                k = 1 - abs(t - b) / 0.09
                e['lid'] = e['lid'] * (1 - k)
                break
            if b > t + 1:
                break
        return e


# ---- drawing ------------------------------------------------------------------------
def _ramp_color(rmp, v, by=None, bx=None):
    """v in [0,1] -> 5-step ramp colour, Bayer-dithered at band transitions."""
    f = v * 4.0
    if by is not None:
        from core import BAYER
        th = BAYER[by.astype(np.int32) % 8, bx.astype(np.int32) % 8] * 0.55
        f = f + th
    idx = np.clip(np.floor(f + 0.5), 0, 4).astype(np.int32)
    return rmp[idx]


def _seg_dist(px, py, pts):
    best = np.full(px.shape, 1e9, np.float32)
    tpar = np.zeros(px.shape, np.float32)
    n = len(pts) - 1
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy + 1e-6
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
        d = np.hypot(px - ax - t * vx, py - ay - t * vy)
        m = d < best
        best = np.where(m, d, best)
        tpar = np.where(m, (i + t) / n, tpar)
    return best, tpar


def draw_swimmer(dst, key, x, y, S, ang=0.0, yaw=0.6, expr=None, look=(0.0, 0.0),
                 tail_t=0.0, tail_amp=0.12, tail_len=None, tail_bend=0.0,
                 face=True, rear=False, shadow=0.35, rim_amt=1.0, scale_y=1.0,
                 detail=1.0, light=(-0.55, -0.7, 0.55)):
    """Draw one Tiny Swimmer.

    x, y   : head centre (pixel grid)
    S      : head half-length in pixels
    ang    : direction the head points (radians, 0 = right)
    yaw    : 0 = facing camera, 1 = full profile
    expr   : expression dict (see EXPR) or name
    look   : gaze (-1..1, -1..1) in screen space
    tail_t : flagellum phase (cycles)
    """
    C = CHARS[key]
    if expr is None:
        expr = EXPR['neutral']
    elif isinstance(expr, str):
        expr = EXPR[expr]
    flip = np.cos(ang) < 0
    ang_l = (np.pi - ang) if flip else ang
    ca, sa = np.cos(ang_l), np.sin(ang_l)
    ay_ = abs(yaw)
    A = S * (C['b'] + (C['a'] - C['b']) * ay_) * (1 + expr.get('squash', 0) * 0.1)
    B = S * C['b'] * scale_y * (1 - expr.get('squash', 0) * 0.08)
    ow = 2.0 if S >= 22 else 1.0

    def to_img(u, v):
        ix = u * ca - v * sa
        iy = u * sa + v * ca
        if flip:
            ix = -ix
        return x + ix, y + iy

    # light in local frame
    Lx, Ly, Lz = light
    if flip:
        Lx = -Lx
    Lu = Lx * ca + Ly * sa
    Lv = -Lx * sa + Ly * ca
    Ln = np.array([Lu, Lv, Lz], np.float32)
    Ln /= np.linalg.norm(Ln)

    # ---- contact shadow / ambient occlusion for figure-ground separation
    if shadow > 0:
        y0, y1, x0, x1 = max(0, int(y - B * 2.2)), min(H, int(y + B * 2.4)), \
            max(0, int(x - A * 2.2)), min(W, int(x + A * 2.2))
        if y1 > y0 and x1 > x0:
            d = np.hypot((XX[y0:y1, x0:x1] - x) / (A * 2.0), (YY[y0:y1, x0:x1] - y - B * 0.15) / (B * 2.0))
            dst[y0:y1, x0:x1] *= (1 - shadow * np.clip(1 - d, 0, 1) ** 1.5)[..., None]
        glow(dst, x, y, max(A, B) * 2.3, C['accent'], 0.10 * rim_amt, 2.0)

    # ---- flagellum + midpiece (drawn behind the head)
    if tail_len is None:
        tail_len = C['tail_len']
    if rear:
        base = np.array([0.0, 0.0])
        d = np.array([0.0, 1.0])
    else:
        base = np.array([-A * 0.86 * ay_, 0.0])
        d = np.array([-ay_ - 1e-3, 0.8 * (1 - ay_)])
        d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    fore = 0.45 + 0.55 * ay_ if not rear else 0.55
    Lt = tail_len * S * fore
    N = max(14, int(min(64, Lt / 4)))
    s = np.linspace(0, 1, N)
    mid_frac = 0.13
    env = smooth(s / mid_frac) * (0.18 + 0.82 * s)
    wave = tail_amp * S * 1.6 * env * np.sin(2 * np.pi * (C['tail_freq'] * s - tail_t))
    bend = tail_bend * S * 1.4 * s ** 2
    loc = base[None, :] + d[None, :] * (s * Lt)[:, None] + nrm[None, :] * (wave + bend)[:, None]
    pts = np.array([to_img(u, v) for u, v in loc])
    r_mid = max(1.2, B * 0.17)
    r_tail0, r_tail1 = max(0.8, B * 0.085), max(0.55, B * 0.03)
    rad = np.where(s < mid_frac, r_mid * (1 - 0.25 * s / mid_frac),
                   lerp(r_tail0, r_tail1, np.clip((s - mid_frac) / (1 - mid_frac), 0, 1)))
    rmp = C['ramp']
    res = tube_polyline(dst, pts, rad + (ow * 0.5 if S >= 22 else 0.4), rmp[3], rmp[1],
                        outline=C['outline'] if S >= 8 else None, hi=rmp[4] if S >= 14 else None)
    # mitochondrial helix on the midpiece (accent colour = character identity)
    if S >= 10:
        k_mid = int(np.searchsorted(s, mid_frac)) + 1
        mp = pts[:k_mid + 1]
        y0 = int(max(0, mp[:, 1].min() - r_mid - 2)); y1 = int(min(H, mp[:, 1].max() + r_mid + 3))
        x0 = int(max(0, mp[:, 0].min() - r_mid - 2)); x1 = int(min(W, mp[:, 0].max() + r_mid + 3))
        if y1 > y0 and x1 > x0:
            px = XX[y0:y1, x0:x1]; py = YY[y0:y1, x0:x1]
            dd, tp = _seg_dist(px, py, mp)
            # signed offset for helix
            a0 = mp[0]; a1 = mp[-1]
            ax_ = (a1 - a0) / (np.linalg.norm(a1 - a0) + 1e-6)
            off = ((px - a0[0]) * -ax_[1] + (py - a0[1]) * ax_[0]) / r_mid
            m = dd < r_mid - ow * 0.8
            hel = np.sin(tp * 2 * np.pi * 4.5 + off * 2.4) > 0.35
            sel = m & hel & (tp > 0.12)
            reg = dst[y0:y1, x0:x1]
            col = np.where((off < 0)[..., None], C['accent'], C['accent_dark'])
            reg[sel] = lerp(reg[sel], col[sel], 0.85)

    # ---- head -------------------------------------------------------------------
    R = max(A, B) + ow + 2
    y0, y1, x0, x1 = (max(0, int(y - R)), min(H, int(y + R + 1)),
                      max(0, int(x - R)), min(W, int(x + R + 1)))
    if y1 <= y0 or x1 <= x0:
        return pts
    px = XX[y0:y1, x0:x1] - x
    py = YY[y0:y1, x0:x1] - y
    if flip:
        px = -px
    u = px * ca + py * sa
    v = -px * sa + py * ca
    taper = 1 - C['taper'] * np.clip(-u / A, 0, 1) * ay_
    nu = u / A
    nv = v / (B * taper)
    k = np.sqrt(nu * nu + nv * nv)
    sd = (k - 1) * min(A, B)
    inside = sd <= 0
    if not inside.any():
        return pts
    nz = np.sqrt(np.clip(1 - k * k, 0, 1))
    lam = np.clip(nu * Ln[0] + nv * Ln[1] + nz * Ln[2], 0, 1)
    val = 0.18 + 0.82 * lam
    # subtle subsurface warmth near the silhouette
    col = _ramp_color(rmp, val, YY[y0:y1, x0:x1], XX[y0:y1, x0:x1])
    # acrosome cap (front of the head) - translucent accent tint
    cap_dir = np.array([ay_, -(1 - ay_)]) / max(1e-6, np.hypot(ay_, 1 - ay_))
    capv = nu * cap_dir[0] + nv * cap_dir[1]
    cap = (capv > 0.62) & inside
    col = np.where(cap[..., None], lerp(col, C['accent'], 0.32), col)
    # rim light (character accent colour) on the side away from the key light
    fres = np.clip(1 - nz, 0, 1) ** 1.6
    rimdir = np.clip(-(nu * Ln[0] + nv * Ln[1]) * 0.9 + 0.25, 0, 1)
    rim = np.floor(fres * rimdir * 3.2) / 3
    col = col + C['accent'][None, None, :] * (rim * 0.55 * rim_amt)[..., None]
    # specular highlight cluster
    hv = np.clip(nu * Ln[0] + nv * Ln[1] + nz * Ln[2], 0, 1)
    spec = (hv > 0.965) & inside
    col[spec] = 1.0
    # outline
    ring = inside & (sd > -ow)
    col[ring] = C['outline']
    reg = dst[y0:y1, x0:x1]
    reg[inside] = np.clip(col[inside], 0, 1)

    if rear or not face or S < 9:
        return pts

    # ---- face ----------------------------------------------------------------------
    fu = yaw * 0.3 * A
    # face frame stays (nearly) upright: it only tilts a little with the body
    tilt = float(np.clip(np.arctan2(sa, ca), -0.45, 0.45))
    ct, st = np.cos(tilt), np.sin(tilt)
    fxi = px - fu * ca
    fyi = py - fu * sa
    fx = fxi * ct + fyi * st
    fy = -fxi * st + fyi * ct
    lx, ly = look
    if flip:
        lx = -lx
    lu = lx * ct + ly * st
    lv = -lx * st + ly * ct
    fm = inside & (sd < -ow)  # paint only inside the outline
    e = expr
    sep = C['eye_sep'] * B * (1 - 0.28 * ay_)
    erx0, ery = C['eye_rx'] * B, C['eye_ry'] * B
    eyc = C['eye_y'] * B
    skin_lid = _ramp_color(rmp, np.clip(val + 0.05, 0, 1))
    eye_records = []
    for side in (-1, 1):  # -1: back-side eye, +1: front-side eye
        sc = 1 - 0.22 * ay_ * (side < 0) + 0.06 * ay_ * (side > 0)
        erx = erx0 * sc
        ecx = side * sep
        ex = (fx - ecx) / erx
        ey = (fy - eyc) / ery
        rr = ex * ex + ey * ey
        inner = -ex * side  # >0 towards face centre
        lidl = (1 - 2 * e['lid']) + 0.22 * ex * ex + e['lid_tilt'] * 0.55 * (inner + 0.2)
        lowl = 1 - 2 * e['low'] * (1 - 0.35 * ex * ex)
        vis = (rr <= 1) & (ey >= lidl) & (ey <= lowl) & fm
        # sclera with lid shadow band
        scl = np.where(((ey - lidl) < 0.32)[..., None], lerp(C['sclera'], rmp[2], 0.45), C['sclera'])
        reg[vis] = scl[vis]
        # iris
        icx = ecx + lu * erx * 0.42
        icy = eyc + lv * ery * 0.32 + ery * 0.06
        ri = erx * 0.86
        di = np.hypot(fx - icx, fy - icy) / ri
        iris = vis & (di <= 1)
        ib = np.clip((fy - icy) / ri * 0.5 + 0.5, 0, 1)
        icol = np.where((ib > 0.58)[..., None], C['iris'][0], C['iris'][1])
        icol = np.where((di > 0.8)[..., None], C['iris'][2], icol)
        icol = np.where(((fy - icy) < -ri * 0.35)[..., None], lerp(C['iris'][1], C['iris'][2], 0.55), icol)
        reg[iris] = icol[iris]
        pupil = vis & (di <= 0.46 * e['pupil'])
        reg[pupil] = hexc('#0A0F22')
        # highlights (eye reflections)
        h1 = vis & (np.hypot(fx - (icx - ri * 0.34), fy - (icy - ri * 0.38)) <= max(1.0, ri * 0.24))
        h2 = vis & (np.hypot(fx - (icx + ri * 0.36), fy - (icy + ri * 0.34)) <= max(0.6, ri * 0.11))
        reg[h1] = 1.0
        reg[h2] = lerp(np.ones(3, np.float32), C['iris'][0], 0.3)
        # eye outline (only where not hidden by the lids)
        ringe = fm & (rr > 1) & (rr <= (1 + ow * 1.2 / erx) ** 2) & (ey >= lidl - 0.1) & (ey <= lowl + 0.1)
        reg[ringe] = C['outline']
        # upper lid / lash line
        lt = 0.11 * (2.2 / max(2.2, ery * 0.12))
        closed = e['lid'] < 0.35
        lidc = np.minimum(lidl, 0.5 + 0.28 * ex * ex) if closed else lidl
        span = (np.abs(ex) <= 0.95) if closed else (rr <= 1.12)
        lash = fm & span & (np.abs(ey - lidc) <= max(0.09, ow * 0.75 / ery)) & (lidl > -1.08)
        reg[lash] = C['outline']
        if e['low'] > 0.14:
            ll = fm & (rr <= 1.05) & (np.abs(ey - lowl) <= max(0.06, 0.6 / ery)) & (lowl < 0.98)
            reg[ll] = lerp(C['outline'], rmp[1], 0.4)
        if C['lashes'] and e['lid'] > 0.25 and side > -2:
            # two small lash flicks at the outer upper corner
            ox = ecx + side * erx * 0.92
            oy = eyc + ery * (lidl_at := (1 - 2 * e['lid']) + 0.22 * 0.85 + e['lid_tilt'] * 0.55 * (-0.85 + 0.2)) * 0.95
            for j, (dx, dy) in enumerate(((0.35, -0.32), (0.18, -0.5))):
                pa = [(ox - side * erx * 0.15 * j, oy + ery * 0.05 * j),
                      (ox + side * erx * dx, oy + ery * dy)]
                dd, _ = _seg_dist(fx, fy, pa)
                reg[fm & (dd <= max(0.7, ow * 0.6))] = C['outline']
        eye_records.append((ecx, erx, side))
        # brows
        by = eyc - ery - B * 0.11 - e['brow_y'] * B * 0.085 - C['brow_base'][0] * B * 0.05
        tilt = e['brow_tilt'] + C['brow_base'][1]
        curve = e['brow_curve'] + C['brow_base'][2]
        asy = e['asym'] * (0.10 * B) * side
        blen = erx * C['brow_len']
        bp = []
        for tt in np.linspace(-1, 1, 7):  # -1 inner, +1 outer
            bxp = ecx + side * tt * blen
            byp = by - curve * B * 0.055 * (1 - tt * tt) + tilt * B * 0.075 * (-tt) - asy
            bp.append((bxp, byp))
        dd, tp = _seg_dist(fx, fy, bp)
        thick = C['brow_w'] * B * (1.0 - 0.45 * tp) + 0.4
        bm = fm & (dd <= thick)
        reg[bm] = C['brow']
    # blush (pixel dither)
    bl = e['blush'] + C['blush_base']
    if bl > 0.05:
        for ecx, erx, side in eye_records:
            bx_ = ecx + side * erx * 0.25
            byy = eyc + ery * 1.12
            db = ((fx - bx_) / (erx * 0.85)) ** 2 + ((fy - byy) / (ery * 0.32)) ** 2
            chk = ((XX[y0:y1, x0:x1].astype(np.int32) + YY[y0:y1, x0:x1].astype(np.int32)) % 2 == 0)
            mb = fm & (db < 1) & (chk | (db < 0.35 * min(1, bl)))
            reg[mb] = lerp(reg[mb], C['blush'], min(1.0, 0.45 + 0.4 * bl))
    # mouth
    my = C['mouth_y'] * B
    mw = C['mouth_w'] * B * e['m_w']
    mx = fx
    xn = np.clip(mx / mw, -1.5, 1.5)
    h = 0.11 * B
    c = e['m_curve']
    y0l = my + c * h * (0.5 - xn * xn) + C['m_tilt'] * xn * 0.06 * B + e['asym'] * 0.04 * B * xn
    mth = max(1.0, 0.03 * B)
    if e['m_round'] > 0.5:
        ry_ = max(1.5, e['m_open'] * 0.17 * B)
        rx_ = mw * 0.75
        dm = ((mx) / rx_) ** 2 + ((fy - my - ry_ * 0.2) / ry_) ** 2
        inside_m = fm & (dm <= 1)
        reg[inside_m] = C['mouth']
        rim_m = fm & (dm > 1) & (dm <= (1 + mth / max(rx_, 1)) ** 2 * 1.15)
        reg[rim_m] = C['outline']
        tg = inside_m & (fy > my + ry_ * 0.55)
        reg[tg] = C['tongue']
    elif e['m_open'] > 0.08:
        y1l = y0l + e['m_open'] * 0.26 * B * np.sqrt(np.clip(1 - xn * xn, 0, 1))
        inm = fm & (np.abs(xn) <= 1) & (fy >= y0l) & (fy <= y1l)
        reg[inm] = C['mouth']
        tg = inm & (fy >= y1l - e['m_open'] * 0.1 * B)
        reg[tg] = C['tongue']
        teeth = inm & (fy <= y0l + max(1.0, 0.045 * B)) & (np.abs(xn) < 0.6) & (c > 0.3)
        reg[teeth] = hexc('#FFFFFF')
        edge = fm & (np.abs(xn) <= 1.08) & (((np.abs(fy - y0l) <= mth) & (np.abs(xn) <= 1.08)) |
                                            ((np.abs(fy - y1l) <= mth * 0.9) & (np.abs(xn) <= 1)))
        reg[edge & ~inm] = C['outline']
        reg[edge & (np.abs(fy - y0l) <= mth * 0.6)] = C['outline']
    else:
        line = fm & (np.abs(xn) <= 1) & (np.abs(fy - y0l) <= mth)
        reg[line] = C['outline']
        # tiny corner dimples for smiles
        if c > 0.4:
            for sgn in (-1, 1):
                dc = np.hypot(mx - sgn * mw * 1.02, fy - (my + c * h * (0.5 - 1) - mth))
                reg[fm & (dc <= mth * 0.9)] = C['outline']
    return pts
