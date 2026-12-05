"""BioPixel 3.0 procedural pixel-art engine.

Internal canvas is 360x640 (9:16). Everything is drawn with hard-edged
masks so that a 3x nearest-neighbour upscale gives crisp 1080x1920 pixel art.
"""
import math
import numpy as np
from scipy import ndimage

W, H = 360, 640
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
XX += 0.5
YY += 0.5


def hexc(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def mix(a, b, t):
    return a + (b - a) * t


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def ease_io(t):
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = min(max(t, 0.0), 1.0)
    return t ** 3


def lin(t, a, b):
    """0..1 progress of t across [a,b]."""
    return min(max((t - a) / (b - a), 0.0), 1.0)


def hash2(x, y, seed=0):
    """Deterministic pseudo-random in [0,1) for integer-ish arrays."""
    v = np.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453
    return v - np.floor(v)


def region(cx, cy, rx, ry):
    x0 = int(max(0, math.floor(cx - rx)))
    x1 = int(min(W, math.ceil(cx + rx)))
    y0 = int(max(0, math.floor(cy - ry)))
    y1 = int(min(H, math.ceil(cy + ry)))
    if x1 <= x0 or y1 <= y0:
        return None
    return (slice(y0, y1), slice(x0, x1)), XX[y0:y1, x0:x1], YY[y0:y1, x0:x1]


def paint(img, sl, mask, color, alpha=1.0):
    sub = img[sl]
    a = mask.astype(np.float32) * alpha
    if np.ndim(color) == 1:
        sub += (np.asarray(color, np.float32) - sub) * a[..., None]
    else:
        sub += (color - sub) * a[..., None]


def add_light(img, sl, amount, color):
    img[sl] += amount[..., None] * np.asarray(color, np.float32)


# ---------------------------------------------------------------------------
# polyline distance (used for tails, brows, mouths)
# ---------------------------------------------------------------------------
def polyline_dist(X, Y, P):
    best = np.full(X.shape, 1e9, np.float32)
    bu = np.zeros(X.shape, np.float32)
    n = len(P) - 1
    for i in range(n):
        ax, ay = P[i]
        bx, by = P[i + 1]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy + 1e-9
        t = np.clip(((X - ax) * vx + (Y - ay) * vy) / L2, 0, 1)
        dx = X - (ax + t * vx)
        dy = Y - (ay + t * vy)
        d = np.sqrt(dx * dx + dy * dy)
        m = d < best
        best = np.where(m, d, best)
        bu = np.where(m, (i + t) / n, bu)
    return best, bu


# ---------------------------------------------------------------------------
# CHARACTERS
# ---------------------------------------------------------------------------
CHARS = {
    'robito': dict(
        accent=hexc('#2F6BFF'), accent2=hexc('#86AEFF'), dark=hexc('#0C1A4F'),
        iris=hexc('#2C86FF'), iris_dark=hexc('#0B3A9E'), body=hexc('#DDE8FF'),
        shadow=hexc('#9DB3E6'), w=1.0, h=1.16, erx=0.25, ery=0.33, ex=0.37,
        feature='fin', brow_w=0.085),
    'david': dict(
        accent=hexc('#F0A21E'), accent2=hexc('#FFD47E'), dark=hexc('#4F2D06'),
        iris=hexc('#D58A1C'), iris_dark=hexc('#7A4508'), body=hexc('#FFF0D6'),
        shadow=hexc('#E3C18C'), w=1.09, h=1.07, erx=0.27, ery=0.31, ex=0.39,
        feature='tuft', brow_w=0.08),
    'lisa': dict(
        accent=hexc('#E356C9'), accent2=hexc('#FFAEEA'), dark=hexc('#561049'),
        iris=hexc('#9B5BFF'), iris_dark=hexc('#4B1FA8'), body=hexc('#FFE6F6'),
        shadow=hexc('#E3B2D9'), w=0.96, h=1.13, erx=0.27, ery=0.36, ex=0.36,
        feature='bow', brow_w=0.065),
}

EXPR = {
    'neutral':    dict(mouth=0.30, open=0.0, brow_in=0.0, brow_up=0.0, lid=0.10, lid_tilt=0.0, squint=0.0, look=(0, 0), pupil=1.0),
    'excited':    dict(mouth=0.95, open=0.55, brow_in=0.15, brow_up=0.55, lid=0.0, lid_tilt=0.0, squint=0.25, look=(0, -0.2), pupil=1.05),
    'focused':    dict(mouth=0.45, open=0.0, brow_in=-0.55, brow_up=0.0, lid=0.18, lid_tilt=-0.1, squint=0.1, look=(0, -0.5), pupil=1.0),
    'determined': dict(mouth=0.15, open=0.12, brow_in=-0.9, brow_up=-0.1, lid=0.14, lid_tilt=-0.2, squint=0.15, look=(0, -0.6), pupil=1.0),
    'wobbly':     dict(mouth=-0.2, open=0.45, brow_in=0.7, brow_up=0.6, lid=0.0, lid_tilt=0.0, squint=0.0, look=(0.3, 0.1), pupil=0.8),
    'scared':     dict(mouth=-0.45, open=0.75, brow_in=0.95, brow_up=0.9, lid=0.0, lid_tilt=0.0, squint=0.0, look=(0, 0), pupil=0.7),
    'curious':    dict(mouth=0.35, open=0.12, brow_in=0.25, brow_up=0.45, lid=0.05, lid_tilt=0.0, squint=0.0, look=(0.6, -0.3), pupil=1.1),
    'hopeful':    dict(mouth=0.7, open=0.2, brow_in=0.45, brow_up=0.4, lid=0.05, lid_tilt=0.15, squint=0.2, look=(0, -0.5), pupil=1.15),
    'triumph':    dict(mouth=1.0, open=0.7, brow_in=0.1, brow_up=0.5, lid=0.0, lid_tilt=0.0, squint=0.5, look=(0, -0.4), pupil=1.1),
    'terrified_happy': dict(mouth=0.75, open=0.85, brow_in=0.9, brow_up=0.85, lid=0.0, lid_tilt=0.0, squint=0.0, look=(0, -0.3), pupil=0.75),
    'blank':      dict(mouth=0.05, open=0.05, brow_in=0.2, brow_up=0.5, lid=0.0, lid_tilt=0.0, squint=0.0, look=(0, 0), pupil=0.85),
    'confused':   dict(mouth=-0.15, open=0.08, brow_in=0.45, brow_up=0.3, lid=0.1, lid_tilt=0.1, squint=0.0, look=(-0.7, 0), pupil=0.9, brow_skew=0.5),
    'worried':    dict(mouth=-0.35, open=0.1, brow_in=0.85, brow_up=0.35, lid=0.12, lid_tilt=0.3, squint=0.0, look=(0, 0.1), pupil=0.95),
    'disappointed': dict(mouth=-0.3, open=0.0, brow_in=0.55, brow_up=0.0, lid=0.42, lid_tilt=0.35, squint=0.0, look=(0, 0.6), pupil=1.0),
    'dejected':   dict(mouth=-0.5, open=0.0, brow_in=0.7, brow_up=-0.05, lid=0.5, lid_tilt=0.45, squint=0.0, look=(0.1, 0.8), pupil=1.0),
    'sad':        dict(mouth=-0.55, open=0.0, brow_in=1.0, brow_up=0.15, lid=0.42, lid_tilt=0.55, squint=0.0, look=(0, 0.55), pupil=1.15),
    'sad_soft':   dict(mouth=-0.25, open=0.0, brow_in=0.9, brow_up=0.1, lid=0.5, lid_tilt=0.5, squint=0.0, look=(0.15, 0.35), pupil=1.2),
    'tender':     dict(mouth=0.18, open=0.0, brow_in=0.75, brow_up=0.05, lid=0.52, lid_tilt=0.45, squint=0.15, look=(0, 0.2), pupil=1.2),
    'peace':      dict(mouth=0.22, open=0.0, brow_in=0.5, brow_up=0.0, lid=1.0, lid_tilt=0.3, squint=0.2, look=(0, 0.3), pupil=1.0),
}


def expr(a, b=None, t=0.0, **over):
    ea = dict(EXPR['neutral'])
    ea.update(EXPR[a])
    if b is not None:
        eb = dict(EXPR['neutral'])
        eb.update(EXPR[b])
        t = ease(t)
        out = {}
        for k in set(ea) | set(eb):
            va, vb = ea.get(k, 0.0), eb.get(k, 0.0)
            if isinstance(va, tuple) or isinstance(vb, tuple):
                va = va if isinstance(va, tuple) else (0, 0)
                vb = vb if isinstance(vb, tuple) else (0, 0)
                out[k] = (va[0] + (vb[0] - va[0]) * t, va[1] + (vb[1] - va[1]) * t)
            else:
                out[k] = va + (vb - va) * t
        ea = out
    ea.update(over)
    return ea


def blink_amount(t, seed):
    """Natural blink schedule: returns lid closure 0..1."""
    rng = np.random.RandomState(seed)
    times = np.cumsum(rng.uniform(2.2, 4.2, 40)) - 1.0
    d = np.min(np.abs(times - t))
    return float(max(0.0, 1.0 - d / 0.075)) if d < 0.075 else 0.0


DEFAULT_ENV = dict(key=(1.0, 1.0, 1.0), rim=hexc('#6FF3FF'), rim_amt=0.55,
                   amb=0.0, glow=0.0, glow_col=hexc('#FFF2C4'))


def _rot(lx, ly, ang):
    c, s = math.cos(ang), math.sin(ang)
    return lx * c - ly * s, lx * s + ly * c


def draw_char(img, name, x, y, s, st=None, env=None, ang=0.0, t=0.0,
              tail_amp=1.0, tail_speed=9.0, tail_len=3.4, bend=0.0,
              turn=0.0, squash=0.0, alpha=1.0, blink=0.0, tear=0.0,
              tear_flow=0.0, sweat=0.0, wet=0.0, blush=0.0, dim=0.0,
              draw_tail=True):
    """Draw a character. (x,y)=head centre, s=head half-width in px.
    ang rotates the body (0 = head up, tail down)."""
    C = CHARS[name]
    st = st or expr('neutral')
    env = env or DEFAULT_ENV
    ot = max(1.0, round(s * 0.075))
    of = max(1.0, round(s * 0.042))
    hw, hh = C['w'] * s, C['h'] * s
    key = np.asarray(env['key'], np.float32)

    def shade(col):
        c = col * key
        if dim:
            g = c.mean()
            c = mix(c, np.array([g, g, g], np.float32), dim * 0.5) * (1 - dim * 0.25)
        return c

    dark = shade(C['dark'])
    acc = shade(C['accent'])
    acc2 = shade(C['accent2'])
    body = shade(C['body'])
    shad = shade(C['shadow'])

    ca, sa = math.cos(ang), math.sin(ang)
    # -------------------------------------------------------------- tail
    if draw_tail and tail_len > 0:
        N = 28
        u = np.linspace(0, 1, N)
        along = hh * 0.92 + u * tail_len * s
        phase = t * tail_speed
        lat = (tail_amp * s * 0.42 * np.sin(2 * math.pi * 1.15 * u - phase) * (0.15 + 0.85 * u)
               + bend * s * 1.6 * u ** 2)
        px = x + (-lat) * ca - along * (-sa)
        py = y + (-lat) * sa + along * ca
        # body axis: local +y (down) maps to screen (-sin, cos)?? keep consistent with head
        px = x + lat * ca - along * sa
        py = y + lat * sa + along * ca
        P = np.stack([px, py], 1)
        pad = s * 0.35 + 3
        reg = region((px.min() + px.max()) / 2, (py.min() + py.max()) / 2,
                     (px.max() - px.min()) / 2 + pad, (py.max() - py.min()) / 2 + pad)
        if reg is not None:
            sl, X, Y = reg
            d, uu = polyline_dist(X, Y, P)
            r = s * (0.21 * (1 - uu) ** 0.9 + 0.04) + 0.45
            r = np.where(uu < 0.12, s * 0.22 + 0.45, r)
            m_out = d < r + ot
            m_in = d < r
            fade = np.clip(1.25 - uu * 0.7, 0, 1)
            paint(img, sl, m_out, dark, alpha * fade)
            tcol = np.where((uu < 0.12)[..., None], acc[None, None, :],
                            mix(mix(body, acc, 0.45), acc2, np.clip(uu * 1.2, 0, 1)[..., None]))
            paint(img, sl, m_in, tcol, alpha * fade)
            # tail sheen line
            m_sh = m_in & (d < r * 0.35) & (uu > 0.12)
            paint(img, sl, m_sh, np.minimum(body * 1.08, 1), alpha * 0.55 * fade)
            # midpiece rings
            m_ring = m_in & (uu < 0.12) & (np.sin(uu * 160) > 0.55)
            paint(img, sl, m_ring, mix(acc, dark, 0.35), alpha)

    # -------------------------------------------------------------- head
    R = max(hw, hh) * 1.55 + ot + 4
    reg = region(x, y - s * 0.15, R, R)
    if reg is None:
        return
    sl, X, Y = reg
    dx, dy = X - x, Y - y
    # local coords: ly positive toward tail
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca
    lx = lx / (1 + squash)
    ly = ly / (1 - squash * 0.8)
    nx = lx / hw
    taper = 1 - 0.10 * np.clip(ly / hh, 0, 1)
    nx = nx / taper
    ny = ly / hh
    rr = nx * nx + ny * ny
    head = rr <= 1.0
    edge_ot = ot / s
    head_o = rr <= (1 + edge_ot * 1.15) ** 2

    # identity features behind the head outline
    feat = C['feature']
    fm_o = np.zeros_like(head)
    fm_i = np.zeros_like(head)
    fcol = acc
    if feat == 'fin':
        # swept quiff crest on top of the cap (Robito)
        for (ox, oy, rot, ra, rb) in ((-0.05, -1.02, -0.9, 0.16, 0.46), (0.22, -0.98, -0.5, 0.13, 0.34)):
            qx, qy = _rot(lx - ox * s, ly - oy * hh, rot)
            e = (qx / (ra * s)) ** 2 + (qy / (rb * s)) ** 2
            fm_o |= e <= (1 + edge_ot * 2.6) ** 2
            fm_i |= e <= 1
    elif feat == 'tuft':
        for (ox, oy, rad) in ((-0.26, -0.98, 0.2), (0.02, -1.08, 0.24), (0.3, -0.97, 0.19)):
            e = ((lx - ox * s) ** 2 + (ly - oy * hh) ** 2) / (rad * s) ** 2
            fm_o |= e <= (1 + edge_ot * 2.2) ** 2
            fm_i |= e <= 1
    paint(img, sl, fm_o, dark, alpha)
    paint(img, sl, fm_i, acc, alpha)
    # feature highlight
    if feat in ('fin', 'tuft'):
        paint(img, sl, fm_i & (ly < -hh * 1.02) & (lx < 0.15 * s), acc2, alpha)

    paint(img, sl, head_o, dark, alpha)
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    L = np.array([-0.45, -0.62, 0.65])
    L = L / np.linalg.norm(L)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    band = np.floor(diff * 4.0 + 0.35) / 4.0
    band = np.clip(band, 0.25, 1.0)
    hcol = mix(shad[None, None, :], body[None, None, :], band[..., None])
    # acrosome cap (identity colour)
    cap = ny < (-0.55 + 0.16 * nx * nx)
    capcol = mix(mix(acc, dark, 0.25)[None, None, :], acc2[None, None, :],
                 np.clip(band * 1.15 - 0.1, 0, 1)[..., None])
    hcol = np.where(cap[..., None], capcol, hcol)
    paint(img, sl, head, hcol, alpha)
    # cap edge line
    capedge = head & (np.abs(ny - (-0.55 + 0.16 * nx * nx)) < (0.55 * ot / hh)) & (rr < 0.96)
    paint(img, sl, capedge, mix(acc, dark, 0.45), alpha * 0.9)
    # specular
    spec = head & (((nx + 0.38) / 0.2) ** 2 + ((ny + 0.55) / 0.12) ** 2 <= 1)
    paint(img, sl, spec, np.array([1, 1, 1], np.float32), alpha * 0.85)
    # rim light from environment
    rim = head & (rr > (1 - 1.3 * edge_ot) ** 2) & ((nx * 0.7 + ny * 0.7) > -0.1)
    paint(img, sl, rim, np.asarray(env['rim'], np.float32), alpha * env['rim_amt'])
    if env.get('glow', 0) > 0:
        g = head_o & (rr > (1 - 3.0 * edge_ot) ** 2)
        paint(img, sl, g, np.asarray(env['glow_col'], np.float32), alpha * env['glow'])

    # -------------------------------------------------------------- face
    fx = (lx - turn * 0.26 * s) / (1 - 0.18 * abs(turn))
    fy = ly
    lookx, looky = st.get('look', (0, 0))
    lid_base = st.get('lid', 0.0)
    closure = np.clip(lid_base + blink * (1 - lid_base), 0, 1)
    brow_in = st.get('brow_in', 0.0)
    brow_up = st.get('brow_up', 0.0)
    brow_skew = st.get('brow_skew', 0.0)
    squint = st.get('squint', 0.0)
    lid_tilt = st.get('lid_tilt', 0.0)
    pupil = st.get('pupil', 1.0)
    erx, ery = C['erx'] * s, C['ery'] * s
    eyey = -0.01 * hh
    white = shade(np.array([1.0, 1.0, 1.0], np.float32)) * 0.97 + 0.03
    for side in (-1, 1):
        ex = side * C['ex'] * s * C['w']
        sizef = 1 - 0.12 * turn * side * -1 if turn else 1
        rx_, ry_ = erx * sizef, ery * sizef
        qx = fx - ex
        qy = fy - eyey
        e = (qx / rx_) ** 2 + (qy / ry_) ** 2
        sclera = e <= 1
        e_o = e <= (1 + of / min(rx_, ry_) * 1.0) ** 2
        paint(img, sl, e_o & head, dark, alpha)
        paint(img, sl, sclera, white, alpha)
        # wet sheen on lower eye
        if wet > 0:
            ws = sclera & (qy > ry_ * 0.45) & (e > 0.55)
            paint(img, sl, ws, hexc('#CFF6FF') * key, alpha * wet * 0.9)
        # iris
        ix = lookx * rx_ * 0.42
        iy = looky * ry_ * 0.38
        ri = rx_ * 0.74
        ie = ((qx - ix) ** 2 + (qy - iy) ** 2) / (ri * ri)
        iris = sclera & (ie <= 1)
        icol = mix(shade(C['iris_dark'])[None, None, :], shade(C['iris'])[None, None, :],
                   np.clip((qy - iy) / ri * 0.6 + 0.65, 0, 1)[..., None])
        paint(img, sl, iris, icol, alpha)
        paint(img, sl, iris & (ie > 0.78), shade(C['iris_dark']) * 0.8, alpha)
        pr = ri * 0.44 * pupil
        pe = ((qx - ix) ** 2 + (qy - iy) ** 2) / (pr * pr)
        paint(img, sl, sclera & (pe <= 1), shade(np.array([0.04, 0.03, 0.08], np.float32)), alpha)
        # highlights
        hl = ((qx - ix + ri * 0.36) ** 2 + (qy - iy + ri * 0.4) ** 2) <= (ri * 0.3) ** 2
        paint(img, sl, sclera & hl, np.array([1, 1, 1], np.float32), alpha)
        hl2 = ((qx - ix - ri * 0.33) ** 2 + (qy - iy - ri * 0.36) ** 2) <= (ri * 0.13) ** 2
        paint(img, sl, sclera & hl2, np.array([1, 1, 1], np.float32), alpha * 0.85)
        # upper lid
        outer = side * qx / rx_
        ylid = -ry_ + 2 * ry_ * closure + lid_tilt * ry_ * 0.55 * (outer + 0.0) * min(1.0, closure * 3 + 0.4)
        lidm = e_o & (qy < ylid)
        lidcol = mix(shad, body, 0.55)
        paint(img, sl, lidm & head, lidcol, alpha)
        lidline = e_o & (np.abs(qy - ylid) < of * 0.9) & (e < 1.15) & head
        if closure > 0.02:
            paint(img, sl, lidline, dark, alpha)
        # lower lid / happy squint
        if squint > 0:
            ylow = ry_ * (1 - 1.1 * squint) + (qx / rx_) ** 2 * ry_ * 0.6 * squint
            lowm = e_o & (qy > ylow) & head
            paint(img, sl, lowm, mix(shad, body, 0.7), alpha)
            paint(img, sl, e_o & (np.abs(qy - ylow) < of * 0.7) & (e < 1.1) & head,
                  mix(dark, shad, 0.4), alpha * 0.8)
        # lashes (Lisa)
        if name == 'lisa':
            for k in (0, 1):
                lx0 = ex + side * rx_ * (0.55 + 0.3 * k)
                ly0 = eyey + ylid if np.isscalar(ylid) else eyey - ry_ * (0.75 - 0.3 * k) + 2 * ry_ * closure
                ly0 = eyey - ry_ * (0.8 - 0.35 * k) + 2 * ry_ * closure * (0.9 - 0.2 * k)
                P = np.array([[lx0, ly0], [lx0 + side * s * 0.13, ly0 - s * (0.09 - 0.03 * k)]])
                dd, _ = polyline_dist(fx, fy, P)
                paint(img, sl, dd < max(0.6, of * 0.6), dark, alpha)
        # brow
        bw = 0.24 * s
        by = eyey - ry_ - 0.17 * s - brow_up * 0.12 * s + closure * 0.05 * s
        skew = brow_skew * side * 0.1 * s
        inner_y = by - brow_in * 0.13 * s + skew
        outer_y = by + brow_in * 0.05 * s + skew
        bx_in = ex - side * bw * 0.85
        bx_out = ex + side * bw * 0.95
        mid_y = (inner_y + outer_y) / 2 - 0.03 * s
        P = np.array([[bx_in, inner_y], [ex, mid_y], [bx_out, outer_y]])
        dd, _ = polyline_dist(fx, fy, P)
        paint(img, sl, (dd < max(0.75, C['brow_w'] * s)) & head_o, dark, alpha)

    # blush
    if blush > 0:
        for side in (-1, 1):
            bm = ((fx - side * 0.58 * s) / (0.15 * s)) ** 2 + ((fy - 0.36 * hh) / (0.08 * s)) ** 2 <= 1
            paint(img, sl, bm & head, hexc('#FF8FB5') * key, alpha * blush * 0.5)

    # mouth
    mouth = st.get('mouth', 0.3)
    mopen = st.get('open', 0.0)
    mw = 0.22 * s * (1 + 0.35 * mopen)
    my = 0.56 * hh
    mxs = np.clip(fx / mw, -1, 1)
    inside_x = np.abs(fx) <= mw
    bow = (1 - mxs * mxs)
    yu = my + mouth * 0.15 * s * bow - mopen * 0.06 * s * bow
    yl = my + (mouth * 0.15 * s + mopen * 0.3 * s) * bow
    if mopen > 0.05:
        mm = inside_x & (fy >= yu) & (fy <= yl)
        paint(img, sl, mm & head, shade(hexc('#4A0F22')), alpha)
        tongue = mm & (fy > yl - (yl - yu) * 0.42) & (np.abs(fx) < mw * 0.6)
        paint(img, sl, tongue & head, shade(hexc('#FF6E8E')), alpha)
        mo = (np.abs(fx) <= mw + of) & (fy >= yu - of * 0.8) & (fy <= yl + of * 0.8) & ~mm
        mo &= (np.abs(fx) <= mw + of * 0.7)
        mo &= ((fy - yu) > -of) & ((fy - yl) < of)
        paint(img, sl, mo & head, dark, alpha)
    else:
        xs = np.linspace(-mw, mw, 9)
        ys = my + mouth * 0.15 * s * (1 - (xs / mw) ** 2)
        dd, _ = polyline_dist(fx, fy, np.stack([xs, ys], 1))
        paint(img, sl, (dd < max(0.7, of * 0.85)) & head, dark, alpha)

    # tear (restrained): glistening drop under outer corner of right eye
    if tear > 0:
        for side in (1,):
            tx = side * (C['ex'] * s + erx * 0.55)
            ty = eyey + ery * 0.95 + tear_flow * 0.55 * s
            tr = 0.075 * s + 0.6
            tm = ((fx - tx) / tr) ** 2 + ((fy - ty) / (tr * 1.35)) ** 2 <= 1
            tip = (np.abs(fx - tx) < tr * (1 - (ty - tr * 1.2 - fy) / (tr * 1.4))) & (fy < ty) & (fy > ty - tr * 2.6)
            paint(img, sl, (tm | tip) & head, hexc('#BFF4FF') * key, alpha * tear)
            paint(img, sl, ((fx - tx + tr * 0.3) ** 2 + (fy - ty + tr * 0.2) ** 2 <= (tr * 0.35) ** 2) & head,
                  np.array([1, 1, 1], np.float32), alpha * tear)
    if sweat > 0:
        sx, sy = 0.95 * hw, -0.45 * hh
        sr = 0.11 * s + 0.6
        sm = ((lx - sx) / sr) ** 2 + ((ly - sy) / (sr * 1.3)) ** 2 <= 1
        sm |= (np.abs(lx - sx) < sr * (1 - (sy - ly) / (sr * 2.4))) & (ly < sy) & (ly > sy - sr * 2.4)
        paint(img, sl, sm, hexc('#9DE8FF') * key, alpha * sweat)

    # bow (Lisa) in front
    if feat == 'bow':
        bx, byy = 0.55 * s, -0.86 * hh
        qx, qy = _rot(lx - bx, ly - byy, 0.35)
        lob = (((np.abs(qx) - 0.2 * s) / (0.19 * s)) ** 2 + (qy / (0.15 * s * (0.6 + np.abs(qx) / (0.4 * s)))) ** 2) <= 1
        lob_o = (((np.abs(qx) - 0.2 * s) / (0.19 * s + ot)) ** 2 + (qy / (0.15 * s * (0.6 + np.abs(qx) / (0.4 * s)) + ot)) ** 2) <= 1
        knot = (qx / (0.08 * s)) ** 2 + (qy / (0.09 * s)) ** 2 <= 1
        knot_o = (qx / (0.08 * s + ot)) ** 2 + (qy / (0.09 * s + ot)) ** 2 <= 1
        paint(img, sl, lob_o | knot_o, dark, alpha)
        paint(img, sl, lob, acc, alpha)
        paint(img, sl, lob & (qy < -0.03 * s), acc2, alpha)
        paint(img, sl, knot, mix(acc, dark, 0.2), alpha)


def draw_mini(img, x, y, s, ang, phase, col, alpha=1.0, tail_len=3.0, tail_amp=1.0):
    """Background swimmer without face (crowd)."""
    ca, sa = math.cos(ang), math.sin(ang)
    hw, hh = s, s * 1.2
    if s < 0.9:
        # just a dot + short tail
        ix, iy = int(x), int(y)
        if 0 <= ix < W and 0 <= iy < H:
            img[iy, ix] += (col - img[iy, ix]) * alpha
        return
    N = 10
    u = np.linspace(0, 1, N)
    along = hh * 0.9 + u * tail_len * s
    lat = tail_amp * s * 0.45 * np.sin(2 * math.pi * 1.1 * u - phase) * (0.2 + 0.8 * u)
    px = x + lat * ca - along * sa
    py = y + lat * sa + along * ca
    P = np.stack([px, py], 1)
    pad = s * 0.4 + 2
    reg = region((px.min() + px.max()) / 2, (py.min() + py.max()) / 2,
                 (px.max() - px.min()) / 2 + pad, (py.max() - py.min()) / 2 + pad)
    if reg is not None:
        sl, X, Y = reg
        d, uu = polyline_dist(X, Y, P)
        r = s * 0.2 * (1 - uu) + 0.42
        paint(img, sl, d < r, col, alpha * (1 - uu * 0.6))
    reg = region(x, y, hh + 2, hh + 2)
    if reg is None:
        return
    sl, X, Y = reg
    dx, dy = X - x, Y - y
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca
    e = (lx / hw) ** 2 + (ly / hh) ** 2
    paint(img, sl, e <= 1, col, alpha)
    paint(img, sl, (e <= 1) & (lx < -0.1 * hw) & (ly < -0.2 * hh), np.minimum(col * 1.25, 1), alpha * 0.8)


# ---------------------------------------------------------------------------
# PARTICLES / FX
# ---------------------------------------------------------------------------
class Particles:
    def __init__(self, n, seed, depth=(0.3, 1.0)):
        r = np.random.RandomState(seed)
        self.x0 = r.uniform(0, 1, n)
        self.y0 = r.uniform(0, 1, n)
        self.z = r.uniform(depth[0], depth[1], n)
        self.ph = r.uniform(0, 6.28, n)
        self.sz = r.uniform(0, 1, n)
        self.hue = r.uniform(0, 1, n)

    def draw(self, img, t, vx, vy, cols, alpha=1.0, streak=0.0, sway=6.0, size_big=0.0):
        z = self.z
        x = (self.x0 * (W + 40) + vx * t * z + np.sin(t * 0.9 + self.ph) * sway * z) % (W + 40) - 20
        y = (self.y0 * (H + 40) + vy * t * z) % (H + 40) - 20
        ci = (self.hue * len(cols)).astype(int) % len(cols)
        col = np.asarray(cols, np.float32)[ci]
        a = alpha * (0.35 + 0.65 * z)
        twk = 0.65 + 0.35 * np.sin(t * 3.0 + self.ph * 5)
        a = a * twk
        nseg = int(max(1, streak))
        for k in range(nseg):
            fx = x - vx * z * k * 0.012
            fy = y - vy * z * k * 0.012
            ix = fx.astype(int)
            iy = fy.astype(int)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            ak = (a * (1 - k / (nseg + 0.5)))[ok]
            img[iy[ok], ix[ok]] += (col[ok] - img[iy[ok], ix[ok]]) * ak[:, None]
            big = ok & (z > 0.8) & (self.sz > 1 - size_big)
            for ox, oy in ((1, 0), (0, 1), (1, 1)):
                jx, jy = ix + ox, iy + oy
                okb = big & (jx < W) & (jy < H)
                img[jy[okb], jx[okb]] += (col[okb] - img[jy[okb], jx[okb]]) * (a * (1 - k / (nseg + 0.5)))[okb][:, None] * 0.8


def bokeh(img, t, seed, n, col, alpha, vy=-30, rmin=6, rmax=16):
    r = np.random.RandomState(seed)
    xs = r.uniform(0, W, n)
    ys = r.uniform(0, H, n)
    rs = r.uniform(rmin, rmax, n)
    ph = r.uniform(0, 6.28, n)
    for i in range(n):
        x = (xs[i] + math.sin(t * 0.5 + ph[i]) * 10) % W
        y = (ys[i] + vy * t * (0.6 + rs[i] / rmax)) % (H + 2 * rmax) - rmax
        reg = region(x, y, rs[i] + 1, rs[i] + 1)
        if reg is None:
            continue
        sl, X, Y = reg
        d = np.sqrt((X - x) ** 2 + (Y - y) ** 2) / rs[i]
        m = (d <= 1).astype(np.float32) * (0.6 + 0.4 * (d > 0.8))
        img[sl] += m[..., None] * np.asarray(col, np.float32) * alpha * (0.6 + 0.4 * math.sin(t * 2 + ph[i]))


# ---------------------------------------------------------------------------
# GRADING / POST
# ---------------------------------------------------------------------------
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16.0
BAYER = np.tile(BAYER4, (H // 4, W // 4))


def bloom(img, thr=0.75, amount=0.6, radius=6, tint=None):
    lum = img.max(axis=2)
    b = np.clip((lum - thr) / (1 - thr + 1e-6), 0, 1)[..., None] * img
    small = b[::2, ::2]
    small = ndimage.gaussian_filter(small, sigma=(radius / 2, radius / 2, 0))
    up = np.repeat(np.repeat(small, 2, 0), 2, 1)
    if tint is not None:
        up = up * np.asarray(tint, np.float32)
    return img + up * amount


def grade(img, sat=1.0, tint=(1, 1, 1), contrast=1.0, bright=0.0, lift=(0, 0, 0),
          vignette=0.3, gamma=1.0):
    g = img.mean(axis=2, keepdims=True)
    img = g + (img - g) * sat
    img = img * np.asarray(tint, np.float32)
    img = (img - 0.5) * contrast + 0.5 + bright
    img = img + np.asarray(lift, np.float32) * (1 - img)
    if gamma != 1.0:
        img = np.clip(img, 0, None) ** gamma
    if vignette:
        vx = (XX / W - 0.5) * 1.6
        vy = (YY / H - 0.5) * 1.25
        v = 1 - vignette * np.clip(vx * vx + vy * vy, 0, 1.5) ** 1.2
        img = img * v[..., None]
    return img


def finalize(img, levels=40):
    img = np.clip(img, 0, 1)
    q = np.floor(img * (levels - 1) + BAYER[..., None]) / (levels - 1)
    return (np.clip(q, 0, 1) * 255 + 0.5).astype(np.uint8)
