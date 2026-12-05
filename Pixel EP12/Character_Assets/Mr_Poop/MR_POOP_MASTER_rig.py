"""BioPixel 3.1 character rigs: ROBITO, DAVID, LISA (Tiny Swimmers) and MR_POOP_MASTER.

All characters are procedural vector rigs rasterised straight into the pixel
canvas, so close-ups stay sharp.  A face is driven by a parameter dict
(see FACE_DEFAULT / EXPR) which can be interpolated between expressions.
"""
import math
from bp_core import *

OUTLINE = hexc('#141a2e')

# ------------------------------------------------------------ character specs
CHARS = {
    'robito': dict(
        name='ROBITO',
        body=[hexc('#7d8cab'), hexc('#c3cfe3'), hexc('#e9eff8'), hexc('#f4f8fd'), hexc('#ffffff')],
        accent=hexc('#317DC5'), accent2=hexc('#7cc0ff'),
        iris=hexc('#2f86e0'), iris_dk=hexc('#123e7a'),
        aspect=0.76,              # rx/ry -> slightly elongated oval head
        brow_w=0.15, brow_len=0.36, brow_col=hexc('#22406e'),
        lashes=False, tuft='swoop', blush_col=hexc('#f29aa5')),
    'david': dict(
        name='DAVID',
        body=[hexc('#8a6c4a'), hexc('#d3b993'), hexc('#f4e6cb'), hexc('#fff5e2'), hexc('#ffffff')],
        accent=hexc('#e39a2d'), accent2=hexc('#ffc96b'),
        iris=hexc('#d98a1c'), iris_dk=hexc('#6b3a08'),
        aspect=0.98,              # wider, rounder head
        brow_w=0.11, brow_len=0.34, brow_col=hexc('#6a4216'),
        lashes=False, tuft='curl', blush_col=hexc('#f28f7a')),
    'lisa': dict(
        name='LISA',
        body=[hexc('#7a6a92'), hexc('#c4b6d8'), hexc('#efe8f6'), hexc('#fbf8ff'), hexc('#ffffff')],
        accent=hexc('#d66fc9'), accent2=hexc('#b49af0'),
        iris=hexc('#8c50dc'), iris_dk=hexc('#3c1a70'),
        aspect=0.82,              # refined oval
        brow_w=0.07, brow_len=0.32, brow_col=hexc('#5a3a7a'),
        lashes=True, tuft='gem', blush_col=hexc('#f59ac8')),
}

FACE_DEFAULT = dict(brow_raise=0.0, brow_tilt=0.0, lid=0.18, lid_tilt=0.0, lid_bot=0.0,
                    pupil=1.0, lx=0.0, ly=0.0, smile=0.3, mopen=0.0, mwidth=1.0,
                    blush=0.0, sparkle=0.0, happy=0.0, wavy=0.0, sweat=0.0, teeth=0.0)

EXPR = {
    'neutral':     dict(),
    'excited':     dict(brow_raise=0.6, lid=0.0, pupil=1.15, smile=1.0, mopen=0.55, mwidth=1.15, sparkle=1),
    'confident':   dict(brow_raise=0.1, brow_tilt=-0.45, lid=0.32, smile=0.85, mwidth=1.05, teeth=1.0, mopen=0.18),
    'curious':     dict(brow_raise=0.45, brow_tilt=0.25, lid=0.05, pupil=1.1, smile=0.1, mopen=0.1, mwidth=0.6),
    'confused':    dict(brow_raise=0.2, brow_tilt=0.6, lid=0.15, smile=-0.2, mwidth=0.7, wavy=0.6),
    'fear':        dict(brow_raise=0.8, brow_tilt=0.9, lid=0.0, pupil=0.6, smile=-0.6, mopen=0.3, mwidth=0.9, wavy=0.8, sweat=1),
    'surprise':    dict(brow_raise=1.0, brow_tilt=0.2, lid=0.0, pupil=0.75, smile=0.0, mopen=0.75, mwidth=0.6),
    'horrified':   dict(brow_raise=1.0, brow_tilt=0.85, lid=0.0, lid_bot=0.0, pupil=0.45, smile=-0.4, mopen=1.0, mwidth=0.75, sweat=1),
    'embarrassed': dict(brow_raise=0.25, brow_tilt=0.8, lid=0.3, pupil=0.9, smile=-0.05, mwidth=0.7, wavy=1.0, blush=1.0, sweat=1),
    'disappointed': dict(brow_raise=-0.1, brow_tilt=0.75, lid=0.5, pupil=0.9, smile=-0.7, mwidth=0.8),
    'frustrated':  dict(brow_raise=-0.15, brow_tilt=-0.15, lid=0.55, lid_tilt=0.0, smile=-0.25, mwidth=0.8),
    'happy':       dict(brow_raise=0.35, lid=0.0, smile=1.0, mopen=0.3, mwidth=1.1, happy=1.0),
    'suspicious':  dict(brow_raise=-0.2, brow_tilt=-0.5, lid=0.5, lid_bot=0.25, lid_tilt=0.25, smile=-0.15, mwidth=0.55, lx=0.4),
    'hopeful':     dict(brow_raise=0.7, brow_tilt=0.3, lid=0.0, pupil=1.35, smile=0.85, mopen=0.4, mwidth=0.9, sparkle=1),
    'awkward':     dict(brow_raise=0.3, brow_tilt=0.7, lid=0.25, smile=0.35, mwidth=1.1, wavy=0.8, blush=0.6, sweat=1),
    'sigh':        dict(brow_raise=0.1, brow_tilt=0.55, lid=0.75, smile=-0.2, mopen=0.25, mwidth=0.5),
    'tired':       dict(brow_raise=-0.1, brow_tilt=0.6, lid=0.55, smile=-0.35, mwidth=0.7),
    'gentle':      dict(brow_raise=0.25, brow_tilt=0.45, lid=0.3, smile=0.45, mwidth=0.85),
    'determined':  dict(brow_raise=0.0, brow_tilt=-0.6, lid=0.25, smile=0.6, mwidth=1.0, teeth=1.0, mopen=0.15),
}


def face(*names_weights, **over):
    """face('excited') or face(('fear',0.5),('neutral',0.5), lx=..)"""
    f = dict(FACE_DEFAULT)
    if len(names_weights) == 1 and isinstance(names_weights[0], str):
        f.update(EXPR[names_weights[0]])
    elif names_weights:
        acc = {k: 0.0 for k in FACE_DEFAULT}
        for n, w in names_weights:
            e = dict(FACE_DEFAULT)
            e.update(EXPR[n])
            for k in acc:
                acc[k] += e[k] * w
        f = acc
    f.update(over)
    return f


def blend_face(f1, f2, t):
    t = clamp(t)
    return {k: f1[k] + (f2[k] - f1[k]) * t for k in f1}


def blink_amount(t, seed=0, period=3.1):
    """Natural blinks: ~every 2.5-4s, 0.15s long."""
    ph = (t + seed * 1.37) % period
    if ph < 0.16:
        return math.sin(ph / 0.16 * math.pi)
    return 0.0


# ------------------------------------------------------------------- swimmer
def draw_tail(d, x0, y0, ang, L, w0, t, col_a, col_b, amp=0.22, freq=2.2, speed=9.0, phase=0.0,
              wild=0.0, outline=True):
    n = max(12, int(L / 3))
    pts, ws, cols = [], [], []
    ca, sa = math.cos(ang), math.sin(ang)
    for i in range(n + 1):
        s = i / n
        dd = s * L
        a = amp * L * (s ** 0.9) * math.sin(freq * 2 * math.pi * s - speed * t + phase)
        if wild:
            a += wild * L * 0.25 * s * math.sin(1.3 * 2 * math.pi * s - 17 * t + 1.7)
        px = x0 + ca * dd - sa * a
        py = y0 + sa * dd + ca * a
        pts.append((px, py))
        ws.append(max(0.6, w0 * (1 - s) ** 0.85 + 0.5))
        cols.append(mix(col_a, col_b, s ** 0.7))
    if outline:
        thick_path(d, pts, [w + 1.2 for w in ws], OUTLINE)
    for i in range(n):
        dd_ = [pts[i], pts[i + 1]]
        w = max(1, int(round(ws[i] * 2)))
        d.line(dd_, fill=cols[i], width=w)
        disc(d, pts[i][0], pts[i][1], ws[i], cols[i])
    # spine highlight
    for i in range(0, int(n * 0.6)):
        if ws[i] > 2.2:
            d.line([pts[i], pts[i + 1]], fill=mix(cols[i], (255, 255, 255), 0.55), width=max(1, int(ws[i] * 0.5)))


def shaded_ellipse(d, cx, cy, rx, ry, rot, bands, light=(-0.45, -0.6), outline=OUTLINE, ow=1.5, accent=None):
    """Banded (cel/pixel) shading for an organic rounded volume."""
    if outline is not None:
        poly(d, ell_pts(cx, cy, rx + ow, ry + ow, rot), outline)
    if accent is not None:   # coloured rim light on the shadow side
        poly(d, ell_pts(cx, cy, rx, ry, rot), accent)
        poly(d, ell_pts(cx + light[0] * rx * 0.10, cy + light[1] * ry * 0.10, rx * 0.95, ry * 0.95, rot), bands[0])
    else:
        poly(d, ell_pts(cx, cy, rx, ry, rot), bands[0])
    fs = [0.92, 0.80, 0.55, 0.20]
    for i, f in enumerate(fs):
        off = (1 - f) * 0.55
        poly(d, ell_pts(cx + light[0] * rx * off, cy + light[1] * ry * off, rx * f, ry * f, rot), bands[i + 1])


def draw_swimmer(d, key, x, y, s, t, f=None, tilt=0.0, tail_ang=None, tail_len=6.5,
                 tail_amp=0.2, tail_speed=9.0, tail_wild=0.0, blink_seed=0, light=(-0.45, -0.6),
                 glow=None, face_on=True, auto_blink=True, mouth_extra=0.0, sil=None):
    """Draw a hero swimmer. (x,y)=head centre, s=head half-height in px."""
    C = CHARS[key]
    if f is None:
        f = face('neutral')
    rx, ry = s * C['aspect'], s
    if tail_ang is None:
        tail_ang = tilt + math.pi / 2
    fr = Frame(x, y, rx, ry, tilt)
    # tail from back of head
    nx, ny = fr.p(0, 0.92)
    if sil is not None:
        draw_tail(d, nx, ny, tail_ang, s * tail_len, s * 0.2, t, sil, sil, amp=tail_amp,
                  speed=tail_speed, wild=tail_wild, phase=blink_seed, outline=False)
        poly(d, ell_pts(x, y, rx, ry, tilt), sil)
        return
    draw_tail(d, nx, ny, tail_ang, s * tail_len, s * 0.22, t, C['body'][2], C['accent'],
              amp=tail_amp, speed=tail_speed, wild=tail_wild, phase=blink_seed)
    # midpiece / neck
    mx, my = fr.p(0, 0.98)
    poly(d, ell_pts(mx, my, rx * 0.34 + 1, ry * 0.2 + 1, tilt), OUTLINE)
    poly(d, ell_pts(mx, my, rx * 0.34, ry * 0.2, tilt), mix(C['body'][1], C['accent'], 0.45))
    # head
    shaded_ellipse(d, x, y, rx, ry, tilt, C['body'], light=light, ow=max(1.2, s * 0.05), accent=C['accent'])
    # acrosome cap tint (biological detail -> sapphire/amber/orchid identity)
    if s > 6:
        capf = Frame(x, y, rx, ry, tilt)
        cap = []
        for i in range(25):
            a = math.pi + i / 24 * math.pi
            cap.append(capf.p(math.cos(a) * 0.93, math.sin(a) * 0.93))
        for i in range(25):
            a = 2 * math.pi - i / 24 * math.pi
            cap.append(capf.p(math.cos(a) * 0.9, -0.55 + math.sin(a) * 0.12 + 0.0))
        poly(d, cap, mix(C['body'][3], C['accent2'], 0.28))
    # specular highlight
    hx, hy = fr.p(-0.42, -0.55)
    poly(d, ell_pts(hx, hy, rx * 0.16, ry * 0.09, tilt - 0.6), (255, 255, 255))
    if s > 9:
        draw_tuft(d, C, fr, s, t, tilt)
    if face_on and s > 4:
        ff = dict(f)
        if auto_blink:
            b = blink_amount(t, blink_seed)
            ff['lid'] = ff['lid'] + (1 - ff['lid']) * b
        ff['mopen'] = clamp(ff['mopen'] + mouth_extra, 0, 1.2)
        draw_face(d, C, fr, s, ff, t)
    if glow is not None:
        pass


def draw_tuft(d, C, fr, s, t, tilt):
    k = C['tuft']
    if k == 'swoop':      # Robito: confident swept sapphire crest
        pts = [fr.p(-0.55, -0.78), fr.p(-0.2, -1.12), fr.p(0.35, -1.18), fr.p(0.7, -0.98),
               fr.p(0.35, -1.0), fr.p(0.0, -0.9)]
        poly(d, pts, C['accent'], OUTLINE, max(1, int(s * 0.04)))
        hl = [fr.p(-0.3, -0.9), fr.p(0.1, -1.1), fr.p(0.35, -1.1)]
        d.line(hl, fill=C['accent2'], width=max(1, int(s * 0.06)))
    elif k == 'curl':     # David: messy amber cowlick (three bouncy strands)
        wob = math.sin(t * 6) * 0.06
        for j, (bu, lean, ln) in enumerate(((-0.12, -0.35, 0.34), (0.04, 0.1, 0.42), (0.18, 0.5, 0.3))):
            pts = []
            for i in range(9):
                a = i / 8
                pts.append(fr.p(bu + lean * a * 0.5 + math.sin(a * 4 + j + wob * 8) * 0.04,
                                -0.9 - ln * a))
            d.line(pts, fill=OUTLINE, width=max(3, int(s * 0.12)), joint="curve")
            d.line(pts, fill=C['accent'], width=max(1, int(s * 0.07)), joint="curve")
    elif k == 'gem':      # Lisa: small orchid gem / bow at side
        cx, cy = fr.p(0.62, -0.62)
        r = s * 0.13
        for sgn in (-1, 1):
            p = [(cx, cy), fr.p(0.62 + sgn * 0.28, -0.82), fr.p(0.62 + sgn * 0.3, -0.45)]
            poly(d, p, C['accent'], OUTLINE, max(1, int(s * 0.035)))
        disc(d, cx, cy, r * 0.8 + 1, OUTLINE)
        disc(d, cx, cy, r * 0.8, C['accent2'])
        disc(d, cx - r * 0.25, cy - r * 0.25, max(0.8, r * 0.25), (255, 255, 255))


def draw_eye(d, C, fr, cu, cv, eu, ev, f, side, s, t):
    """eye centre (cu,cv), radii eu,ev in head-local normalised units."""
    lw = max(1, int(round(s * 0.045)))
    n = 40
    base = [(cu + math.cos(a) * eu, cv + math.sin(a) * ev)
            for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    skin = C['body'][2]
    if f['happy'] > 0.5:   # closed happy arcs ^ ^
        arc = [fr.p(cu + math.cos(a) * eu * 0.9, cv + 0.15 * ev - math.sin(a) * ev * 0.55)
               for a in np.linspace(0.15, math.pi - 0.15, 12)]
        d.line(arc, fill=OUTLINE, width=max(2, int(s * 0.08)), joint="curve")
        return
    # sclera
    poly(d, fr.pts([(u + (u - cu) * 0.12, v + (v - cv) * 0.12) for u, v in base]), OUTLINE)
    poly(d, fr.pts(base), (250, 252, 255))
    # sclera shading at top
    poly(d, fr.pts([(u, min(v, cv - ev * 0.55)) for u, v in base]), (214, 222, 236))
    # iris + pupil
    ir = eu * 0.66
    ix = cu + f['lx'] * eu * 0.36
    iy = cv + f['ly'] * ev * 0.36 + ev * 0.04
    irs = [(ix + math.cos(a) * ir, iy + math.sin(a) * ir * (ev / eu) * 0.98)
           for a in np.linspace(0, 2 * math.pi, 36, endpoint=False)]
    # clip iris to eye ellipse
    def inside(u, v):
        return ((u - cu) / eu) ** 2 + ((v - cv) / ev) ** 2 <= 1.0
    irs_c = [(u, v) if inside(u, v) else
             (cu + (u - cu) / math.sqrt(((u - cu) / eu) ** 2 + ((v - cv) / ev) ** 2),
              cv + (v - cv) / math.sqrt(((u - cu) / eu) ** 2 + ((v - cv) / ev) ** 2)) for u, v in irs]
    poly(d, fr.pts(irs_c), C['iris_dk'])
    irs2 = [(ix + (u - ix) * 0.84, iy + (v - iy) * 0.84) for u, v in irs_c]
    poly(d, fr.pts(irs2), C['iris'])
    irs3 = [(ix + (u - ix) * 0.55, iy + (v - iy) * 0.55 + ir * 0.18) for u, v in irs_c]
    poly(d, fr.pts(irs3), mix(C['iris'], (255, 255, 255), 0.28))
    pr = ir * 0.48 * f['pupil']
    pp = [(ix + math.cos(a) * pr, iy + math.sin(a) * pr * (ev / eu)) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    poly(d, fr.pts(pp), (12, 12, 22))
    # highlights
    hx, hy = fr.p(ix - ir * 0.35, iy - ir * 0.42 * (ev / eu))
    disc(d, hx, hy, max(1.0, s * eu * 0.22), (255, 255, 255))
    hx, hy = fr.p(ix + ir * 0.35, iy + ir * 0.35 * (ev / eu))
    disc(d, hx, hy, max(0.6, s * eu * 0.09), (255, 255, 255))
    if f['sparkle'] > 0.5 and s > 14:
        sx, sy = fr.p(ix + ir * 0.1, iy - ir * 0.05)
        r = s * eu * 0.12 * (1 + 0.3 * math.sin(t * 12))
        d.line([(sx - r * 2, sy), (sx + r * 2, sy)], fill=(255, 255, 255), width=1)
        d.line([(sx, sy - r * 2), (sx, sy + r * 2)], fill=(255, 255, 255), width=1)
    # eyelids (skin polygon clipped to eye shape)
    lid = clamp(f['lid'])
    tilt = f['lid_tilt'] * side       # positive -> outer corner lower (suspicious squint)
    if lid > 0.01:
        def cut(u):
            return cv - ev + 2 * ev * lid + tilt * (u - cu) / eu * ev * 0.5 * (1 if lid < 0.98 else 0)
        lidp = [(u, min(v, cut(u))) for u, v in base]
        poly(d, fr.pts(lidp), mix(skin, C['body'][1], 0.35))
        line = [(u, cut(u)) for u in np.linspace(cu - eu * 0.98, cu + eu * 0.98, 10)]
        line = [(u, v) for u, v in line if inside(u, v * 0.999 + cv * 0.001) or lid > 0.97]
        if len(line) > 1:
            d.line(fr.pts(line), fill=OUTLINE, width=lw + 1)
    if f['lid_bot'] > 0.01:
        lb = clamp(f['lid_bot'])
        cutb = cv + ev - 2 * ev * lb * 0.5
        lidp = [(u, max(v, cutb)) for u, v in base]
        poly(d, fr.pts(lidp), mix(skin, C['body'][1], 0.25))
    # upper lid outline / lashes
    top = [(cu + math.cos(a) * eu * 1.02, cv + math.sin(a) * ev * 1.02) for a in np.linspace(math.pi * 1.08, math.pi * 1.92, 10)]
    d.line(fr.pts(top), fill=OUTLINE, width=lw + 1, joint="curve")
    if C['lashes'] and s > 10:
        oc = cu + side * eu
        for k in range(3):
            a0 = (math.pi * 1.85 - k * 0.22) if side > 0 else (math.pi * 1.15 + k * 0.22)
            u0, v0 = cu + math.cos(a0) * eu, cv + math.sin(a0) * ev
            u1, v1 = u0 + side * eu * (0.28 - k * 0.05), v0 - ev * (0.18 + k * 0.05)
            d.line([fr.p(u0, v0), fr.p(u1, v1)], fill=OUTLINE, width=lw)


def draw_face(d, C, fr, s, f, t):
    eu, ev = 0.30, 0.27 / C['aspect'] * 0.86
    ev = min(ev, 0.34)
    eu = eu / C['aspect'] * 0.82 if C['aspect'] < 0.9 else eu * 0.92
    cvy = -0.1
    sep = 0.36
    for side in (-1, 1):
        draw_eye(d, C, fr, side * sep, cvy, eu, ev, f, side, s, t)
    # brows
    bw = C['brow_w'] * (1.15 if C['name'] == 'ROBITO' else 1.0)
    for side in (-1, 1):
        cu = side * sep
        bv = cvy - ev - 0.13 - f['brow_raise'] * 0.12
        L = C['brow_len']
        tilt = f['brow_tilt'] * 0.14      # +: inner end up (worry)
        inner = (cu - side * L * 0.5, bv - tilt)
        outer = (cu + side * L * 0.5, bv + tilt * 0.6 + 0.02)
        mid = (cu, bv - 0.04 - (0.03 if C['name'] == 'LISA' else 0.0))
        pts = [inner, mid, outer]
        top = [(u, v - bw * 0.5) for u, v in pts]
        bot = [(u, v + bw * 0.5 * (0.6 if i == 2 else 1.0)) for i, (u, v) in enumerate(pts)]
        poly(d, fr.pts(top + bot[::-1]), C['brow_col'], OUTLINE, 1)
    # blush
    if f['blush'] > 0.05:
        for side in (-1, 1):
            bx, by = fr.p(side * 0.55, 0.28)
            col = mix(C['body'][2], C['blush_col'], 0.65 * f['blush'])
            poly(d, ell_pts(bx, by, fr.sx * 0.16, fr.sy * 0.07, fr.rot), col)
            if s > 20:
                for k in range(3):
                    hx, hy = fr.p(side * 0.55 - 0.08 + k * 0.08, 0.28)
                    d.line([(hx + 1, hy - 2), (hx - 1, hy + 2)], fill=mix(col, OUTLINE, 0.3), width=1)
    # sweat drop
    if f['sweat'] > 0.5 and s > 12:
        sx, sy = fr.p(0.86, -0.55 + 0.05 * math.sin(t * 3))
        r = s * 0.1
        poly(d, [(sx, sy - r * 2.2), (sx - r, sy), (sx + r, sy)], (120, 200, 255), OUTLINE, 1)
        disc(d, sx, sy + r * 0.2, r, (150, 215, 255))
        disc(d, sx - r * 0.3, sy - r * 0.1, max(0.6, r * 0.3), (255, 255, 255))
    draw_mouth(d, C, fr, s, f, t)


def draw_mouth(d, C, fr, s, f, t):
    mv = 0.46
    w = 0.30 * f['mwidth']
    sm = f['smile']
    op = clamp(f['mopen'], 0, 1.2)
    lw = max(1, int(round(s * 0.06)))
    n = 14
    us = np.linspace(-w, w, n)

    def upper(u):
        k = (u / w) ** 2
        y = mv - sm * 0.12 * (1 - k) * -1 * -1  # smile raises corners
        y = mv + sm * 0.10 * (1 - k) - sm * 0.05
        if f['wavy'] > 0:
            y += f['wavy'] * 0.03 * math.sin(u / w * math.pi * 2.0 + t * 4)
        return y

    if op < 0.06:
        pts = fr.pts([(u, upper(u)) for u in us])
        d.line(pts, fill=OUTLINE, width=lw + 1, joint="curve")
        # smile corners
        if sm > 0.5 and s > 14:
            for sg in (-1, 1):
                d.line(fr.pts([(sg * w, upper(sg * w)), (sg * (w + 0.04), upper(sg * w) - 0.05)]), fill=OUTLINE, width=lw)
        return
    depth = 0.30 * op + 0.02
    top = [(u, upper(u) - 0.02 * op) for u in us]
    bot = []
    for u in us[::-1]:
        k = (u / w) ** 2
        bot.append((u, upper(u) + depth * (1 - k) ** 0.8 + 0.01))
    mouth = top + bot
    poly(d, fr.pts(mouth), OUTLINE)
    inner = [(u * 0.9, v + (0.01 if i < n else -0.01)) for i, (u, v) in enumerate(mouth)]
    poly(d, fr.pts(inner), (92, 22, 38))
    # tongue
    if op > 0.25:
        tv = upper(0) + depth * 0.72
        tong = [(math.cos(a) * w * 0.55, tv + math.sin(a) * depth * 0.32) for a in np.linspace(math.pi, 2 * math.pi, 10)]
        tong += [(w * 0.5, tv + depth * 0.2), (-w * 0.5, tv + depth * 0.2)]
        tong = [(u, min(v, upper(u) + depth * (1 - (u / w) ** 2) ** 0.8)) for u, v in tong]
        poly(d, fr.pts(tong), (232, 98, 120))
    # teeth
    if f['teeth'] > 0.5 or op > 0.35:
        tt = [(u * 0.82, upper(u * 0.82) - 0.005) for u in np.linspace(-w, w, 8)]
        tb = [(u, v + min(0.06, depth * 0.35)) for u, v in tt[::-1]]
        poly(d, fr.pts(tt + tb), (250, 248, 240))


# ------------------------------------------------------------------ MR. POOP
POOP = dict(
    bands=[hexc('#3e2414'), hexc('#5e3720'), hexc('#855335'), hexc('#a8714a'), hexc('#dbae72')],
    crease=hexc('#2e190d'), iris=hexc('#5a3a1e'), cheek=hexc('#d98c6e'))


def draw_poop(d, x, y, S, t, eyes=1.0, smile=1.0, mopen=0.0, lx=0.0, ly=0.0, sil=None,
              breathe=True, brow=0.0, blink_seed=3, wave=0.0, glow_eyes=0.0):
    """MR_POOP_MASTER. (x,y)=bottom centre, S=total height in px."""
    sq = 1 + (0.025 * math.sin(t * 2.4) if breathe else 0)
    sy = S * sq
    sx = S / sq ** 0.5
    tiers = [  # (v_center, rx, ry)  in units of S (v negative = up)
        (-0.17, 0.50, 0.19),
        (-0.40, 0.41, 0.17),
        (-0.60, 0.30, 0.14),
        (-0.75, 0.18, 0.10),
    ]
    sway = math.sin(t * 1.7) * 0.012
    light = (-0.5, -0.65)
    for i, (v, rx, ry) in enumerate(tiers):
        cx = x + sway * S * i * 1.5
        cy = y + v * sy
        if sil is not None:
            poly(d, ell_pts(cx, cy, rx * sx + 2, ry * sy + 2, 0), sil)
            continue
        shaded_ellipse(d, cx, cy, rx * sx, ry * sy, 0, POOP['bands'], light=light, ow=max(2, S * 0.008))
        # soft crease under each tier
        if i < 3:
            nv = tiers[i + 1]
            crease = [(x + sway * S * (i + 1) * 1.5 + math.cos(a) * nv[1] * sx * 1.02,
                       y + nv[0] * sy + math.sin(a) * nv[2] * sy * 1.0 + nv[2] * sy * 0.08)
                      for a in np.linspace(0.12 * math.pi, 0.88 * math.pi, 18)]
            d.line(crease, fill=POOP['crease'], width=max(2, int(S * 0.012)))
    # swirl tip
    tipx = x + sway * S * 6
    tipy = y - 0.83 * sy
    tip = []
    for i in range(16):
        a = i / 15
        tip.append((tipx + math.sin(a * 3.0 + t * 1.5) * S * 0.03 * (1 - a) + a * S * 0.07,
                    tipy - a * S * 0.13))
    if sil is not None:
        d.line(tip, fill=sil, width=max(2, int(S * 0.08)))
        if glow_eyes > 0:
            for sg in (-1, 1):
                ex, ey = x + sg * S * 0.14, y - 0.43 * sy
                disc(d, ex, ey, S * 0.025 * glow_eyes, (255, 214, 140))
        return
    widths = [max(1.0, S * (0.055 * (1 - i / 16) + 0.012)) for i in range(16)]
    thick_path(d, tip, [w + 2 for w in widths], OUTLINE)
    thick_path(d, tip, widths, POOP['bands'][2])
    thick_path(d, tip[:10], [w * 0.4 for w in widths[:10]], POOP['bands'][4])
    # gentle surface speckle (fibre texture, tasteful)
    rng = np.random.default_rng(55)
    for k in range(int(14 * (S / 400) + 4)):
        ti = rng.integers(0, 3)
        v, rx, ry = tiers[ti]
        a = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(0.2, 0.85)
        px = x + sway * S * ti * 1.5 + math.cos(a) * rx * sx * rr
        py = y + v * sy + math.sin(a) * ry * sy * rr
        col = POOP['bands'][3]
        disc(d, px, py, max(0.6, S * 0.004), col)
    # ---- face
    fx = x + sway * S * 1.5
    fy = y - 0.40 * sy
    eye_r = S * 0.085
    for sg in (-1, 1):
        ex, ey = fx + sg * S * 0.15, fy - S * 0.005
        bl = blink_amount(t, blink_seed, 3.7)
        op = clamp(eyes * (1 - bl))
        if op < 0.08:
            d.line([(ex - eye_r, ey), (ex + eye_r, ey + (S * 0.01))], fill=OUTLINE, width=max(2, int(S * 0.012)))
        else:
            ery = eye_r * 1.12 * op
            poly(d, ell_pts(ex, ey, eye_r + 2, ery + 2), OUTLINE)
            poly(d, ell_pts(ex, ey, eye_r, ery), (252, 248, 240))
            if op > 0.3:
                ir = eye_r * 0.62
                ix, iy = ex + lx * eye_r * 0.35, ey + ly * eye_r * 0.3 + eye_r * 0.06
                irp = ell_pts(ix, iy, ir, min(ir, ery * 0.9))
                poly(d, irp, (40, 22, 10))
                poly(d, ell_pts(ix, iy, ir * 0.85, min(ir, ery * 0.9) * 0.85), POOP['iris'])
                poly(d, ell_pts(ix, iy + ir * 0.15, ir * 0.5, min(ir, ery) * 0.45), (138, 92, 52))
                disc(d, ix, iy, ir * 0.42, (16, 10, 6))
                disc(d, ix - ir * 0.38, iy - ir * 0.4, max(1.0, ir * 0.28), (255, 255, 255))
                disc(d, ix + ir * 0.3, iy + ir * 0.3, max(0.7, ir * 0.12), (255, 255, 255))
            # lid line
            top = ell_pts(ex, ey, eye_r + 1, ery + 1)
            top = [p for p in top if p[1] < ey - ery * 0.3]
            if len(top) > 2:
                top.sort()
                d.line(top, fill=OUTLINE, width=max(2, int(S * 0.012)))
        # friendly brows
        by = ey - eye_r * 1.55 - brow * S * 0.03
        bp = [(ex - sg * eye_r * 0.9, by + S * 0.012), (ex, by - S * 0.018), (ex + sg * eye_r * 0.9, by + S * 0.004)]
        d.line(bp, fill=OUTLINE, width=max(3, int(S * 0.026)), joint="curve")
        d.line(bp, fill=POOP['crease'], width=max(2, int(S * 0.016)), joint="curve")
        # rosy cheeks
        cx_, cy_ = fx + sg * S * 0.27, fy + S * 0.1
        poly(d, ell_pts(cx_, cy_, S * 0.05, S * 0.025), mix(POOP['bands'][3], POOP['cheek'], 0.8))
    # mouth (big warm smile)
    my = y - 0.23 * sy
    w = S * 0.17
    op = clamp(mopen)
    sm = smile
    us = np.linspace(-1, 1, 18)
    upper = [(fx + u * w, my - sm * S * 0.03 * (u * u) + sm * S * 0.0) for u in us]
    depth = S * (0.025 + 0.11 * op) * max(0.2, sm if sm > 0 else 0.2)
    lower = [(fx + u * w, my - sm * S * 0.03 * (u * u) + depth * (1 - u * u) ** 0.7 + S * 0.01 * sm) for u in us[::-1]]
    if op < 0.04 and sm < 0.3:
        d.line(upper, fill=OUTLINE, width=max(2, int(S * 0.012)))
    else:
        poly(d, upper + lower, OUTLINE)
        inner = [(px + (fx - px) * 0.06, py + (1 if i < 18 else -1)) for i, (px, py) in enumerate(upper + lower)]
        poly(d, inner, (96, 30, 30))
        if op > 0.2:
            ty = my + depth * 0.65
            poly(d, ell_pts(fx, ty, w * 0.45, depth * 0.3), (226, 104, 110))
        tb = [(fx + u * w * 0.8, my - sm * S * 0.03 * (u * u * 0.64) + 1) for u in np.linspace(-1, 1, 10)]
        tt = [(px, py + S * 0.022 * min(1, 0.4 + op)) for px, py in tb[::-1]]
        poly(d, tb + tt, (250, 246, 232))
    # little waving nub-hand
    if wave > 0:
        hx = x + S * 0.5
        hy = y - 0.3 * sy
        a = -0.6 - 0.5 * math.sin(t * 9) * wave
        pts = [(hx, hy), (hx + math.cos(a) * S * 0.16, hy + math.sin(a) * S * 0.16)]
        d.line(pts, fill=OUTLINE, width=int(S * 0.07))
        d.line(pts, fill=POOP['bands'][2], width=int(S * 0.05))
        disc(d, pts[1][0], pts[1][1], S * 0.045, OUTLINE)
        disc(d, pts[1][0], pts[1][1], S * 0.035, POOP['bands'][3])
