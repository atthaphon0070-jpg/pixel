"""Tiny Swimmers — ROBITO, DAVID, LISA — procedural 8-bit sprites.

Sprites are drawn natively at canvas resolution for any size, so the pixel
grid stays identical across close-ups and wide shots.  Rotation (David's
tumbling) uses nearest-neighbour on the sprite layer.
"""
import math
from PIL import Image, ImageDraw
from pixlib import hexc, ell, rect, INK, WHITE, clamp

CHAR = {
    'robito': dict(ratio=0.80, base=hexc('#F4F4EE'), shade=hexc('#BFC6DA'), out=hexc('#232A4A'),
                   acc=hexc('#2E6FE0'), acc2=hexc('#8FB8FF'), eye=hexc('#2E6FE0'), eye2=hexc('#8FB8FF')),
    'david': dict(ratio=0.98, base=hexc('#FFF0D2'), shade=hexc('#E0BF8A'), out=hexc('#4A3320'),
                  acc=hexc('#F2A81D'), acc2=hexc('#FFD36B'), eye=hexc('#D88A12'), eye2=hexc('#FFD36B')),
    'lisa': dict(ratio=0.74, base=hexc('#FAF3F8'), shade=hexc('#D6C2DE'), out=hexc('#3D2A4A'),
                 acc=hexc('#E388BB'), acc2=hexc('#B69CE8'), eye=hexc('#8A4FD8'), eye2=hexc('#C9A6FF')),
}

# expression presets: brow tilt (+ = inner end down / determined), brow raise, eye open,
# pupil scale, mouth, sweat, lid (upper-lid droop 0..1)
EXPR = {
    'neutral':   dict(tilt=0.0, raise_=0.0, open=1.0, pupil=1.0, mouth='smile_small', sweat=False, lid=0.0),
    'excited':   dict(tilt=0.25, raise_=0.15, open=1.1, pupil=1.0, mouth='grin', sweat=False, lid=0.0, sparkle=True),
    'confident': dict(tilt=0.45, raise_=0.0, open=1.0, pupil=1.0, mouth='smirk', sweat=False, lid=0.25),
    'curious':   dict(tilt=-0.1, raise_=0.25, open=1.05, pupil=1.0, mouth='o_small', sweat=False, lid=0.0, one_brow=True),
    'surprised': dict(tilt=-0.2, raise_=0.45, open=1.25, pupil=0.75, mouth='o', sweat=False, lid=0.0),
    'shock':     dict(tilt=-0.35, raise_=0.6, open=1.4, pupil=0.5, mouth='scream', sweat=True, lid=0.0),
    'worried':   dict(tilt=-0.55, raise_=0.2, open=1.05, pupil=0.85, mouth='wavy', sweat=True, lid=0.0),
    'panic':     dict(tilt=-0.6, raise_=0.5, open=1.35, pupil=0.5, mouth='scream', sweat=True, lid=0.0),
    'urgent':    dict(tilt=-0.35, raise_=0.3, open=1.2, pupil=0.8, mouth='open', sweat=False, lid=0.0),
    'observe':   dict(tilt=0.2, raise_=0.1, open=0.95, pupil=1.0, mouth='flat', sweat=False, lid=0.2, one_brow=True),
    'defeated':  dict(tilt=-0.5, raise_=-0.05, open=0.8, pupil=0.9, mouth='frown', sweat=True, lid=0.55),
    'dizzy':     dict(tilt=-0.3, raise_=0.2, open=1.0, pupil=1.0, mouth='wavy', sweat=True, lid=0.0, dizzy=True),
    'knowing':   dict(tilt=0.3, raise_=0.05, open=0.9, pupil=1.0, mouth='smirk', sweat=False, lid=0.45, one_brow=True),
    'happy':     dict(tilt=0.0, raise_=0.2, open=1.0, pupil=1.0, mouth='grin', sweat=False, lid=0.0, closed_happy=True),
}


def _tail(d, x, y, ang, length, R, phase, c, wiggle=1.0):
    """Tail extends from (x,y) in direction ang."""
    n = max(8, int(length / 2))
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for i in range(n + 1):
        u = i / n
        amp = R * 0.35 * u * wiggle
        off = math.sin(u * 7.0 - phase) * amp
        px = x + ca * length * u - sa * off
        py = y + sa * length * u + ca * off
        pts.append((px, py))
    w0 = max(2, R * 0.28)
    # outline pass then body pass, tapering
    for k in range(n):
        u = k / n
        w = max(1, w0 * (1 - u * 0.8))
        d.line([pts[k], pts[k + 1]], fill=c['out'], width=int(round(w + 2)))
    for k in range(n):
        u = k / n
        w = max(1, w0 * (1 - u * 0.8))
        col = c['base'] if (k // 3) % 4 else c['acc2']
        d.line([pts[k], pts[k + 1]], fill=col, width=int(round(w)))


def _eye(d, ex, ey, rx, ry, c, e, look, side, blink):
    open_ = e['open'] * (1 - blink)
    if e.get('dizzy'):
        # spiral-ish dizzy eye
        ell(d, ex, ey, rx + 1, ry + 1, fill=c['out'])
        ell(d, ex, ey, rx, ry, fill=WHITE)
        for k in range(3):
            r = max(1, rx * (0.8 - k * 0.28))
            ell(d, ex + (k % 2) * 0.5, ey, r, r * ry / rx, outline=c['eye'])
        return
    if e.get('closed_happy') or open_ < 0.15:
        # closed eye: arc (happy = upside-down U)
        w = max(1, int(rx * 0.35))
        if e.get('closed_happy'):
            d.arc([ex - rx, ey - ry * 0.6, ex + rx, ey + ry * 0.8], 200, 340, fill=c['out'], width=w)
        else:
            d.line([(ex - rx, ey), (ex + rx, ey)], fill=c['out'], width=w)
        return
    ryo = ry * open_
    ell(d, ex, ey, rx + 1, ryo + 1, fill=c['out'])
    ell(d, ex, ey, rx, ryo, fill=WHITE)
    # iris + pupil
    ir = rx * 0.68
    lx = ex + look[0] * rx * 0.35
    ly = ey + look[1] * ryo * 0.35
    ell(d, lx, ly, ir, min(ir * 1.1, ryo * 0.95), fill=c['eye'])
    ell(d, lx - ir * 0.2, ly - ir * 0.25, ir * 0.55, ir * 0.45, fill=c['eye2'])
    ell(d, lx, ly, ir * 0.62, ir * 0.62, fill=c['eye'])
    pr = max(1, ir * 0.48 * e['pupil'])
    ell(d, lx, ly, pr, pr, fill=INK)
    hs = max(1, rx * 0.28)
    rect(d, lx - ir * 0.55, ly - ir * 0.6, lx - ir * 0.55 + hs, ly - ir * 0.6 + hs, WHITE)
    if e.get('sparkle') and rx > 4:
        d.point((round(lx + ir * 0.4), round(ly + ir * 0.35)), fill=WHITE)
    # upper lid droop
    lid = e['lid']
    if lid > 0:
        top = ey - ryo - 1
        rect(d, ex - rx - 1, top, ex + rx + 1, top + (2 * ryo + 2) * lid * 0.8, c['base'])
        d.line([(ex - rx - 1, top + (2 * ryo + 2) * lid * 0.8), (ex + rx + 1, top + (2 * ryo + 2) * lid * 0.8)],
               fill=c['out'], width=max(1, int(rx * 0.25)))


def draw_head(img, x, y, R, who, expr='neutral', mouth=0.0, look=(0, 0), blink=0.0, tail_ang=math.pi / 2,
              tail_len=None, phase=0.0, wiggle=1.0, jitter=0, t=0.0, tail=True):
    """Draw a swimmer whose head centre is (x,y) with head half-height R."""
    c = CHAR[who]
    e = dict(EXPR[expr]) if isinstance(expr, str) else expr
    d = ImageDraw.Draw(img)
    rx, ry = R * c['ratio'], R
    if tail:
        L = tail_len if tail_len is not None else R * 4.2
        sx = x + math.cos(tail_ang) * ry * 0.92
        sy = y + math.sin(tail_ang) * ry * 0.92
        # midpiece
        mx, my = x + math.cos(tail_ang) * ry * 1.12, y + math.sin(tail_ang) * ry * 1.12
        _tail(d, mx, my, tail_ang, L, R, phase, c, wiggle)
        ell(d, (sx + mx) / 2, (sy + my) / 2, R * 0.30 + 1, R * 0.30 + 1, fill=c['out'])
        ell(d, (sx + mx) / 2, (sy + my) / 2, R * 0.30, R * 0.30, fill=c['acc'])
    # head body with crescent shading
    ell(d, x, y, rx + 1, ry + 1, fill=c['out'])
    if R >= 10:
        ell(d, x, y, rx + 2, ry + 2, outline=c['out'])
    ell(d, x, y, rx, ry, fill=c['shade'])
    ell(d, x - rx * 0.10, y - ry * 0.10, rx * 0.88, ry * 0.88, fill=c['base'])
    # accents (identity)
    if who == 'robito':
        # sapphire headband
        by = y - ry * 0.62
        bh = max(1, R * 0.14)
        for yy in range(int(by), int(by + bh) + 1):
            dy = (yy - y) / ry
            if abs(dy) < 1:
                hw = rx * math.sqrt(1 - dy * dy) - 0.5
                d.line([(x - hw, yy), (x + hw, yy)], fill=c['acc'])
        if R >= 8:
            d.line([(x - rx * 0.3, by), (x + rx * 0.1, by)], fill=c['acc2'])
    elif who == 'david':
        # amber cowlick tuft + cheeks
        tx, ty = x + rx * 0.1, y - ry
        tw = max(1, R * 0.12)
        d.line([(tx, ty + 1), (tx + R * 0.15, ty - R * 0.25), (tx + R * 0.35, ty - R * 0.2)], fill=c['out'],
               width=int(tw + 2))
        d.line([(tx, ty + 1), (tx + R * 0.15, ty - R * 0.25), (tx + R * 0.35, ty - R * 0.2)], fill=c['acc'],
               width=int(tw))
        if R >= 6:
            for s in (-1, 1):
                ell(d, x + s * rx * 0.62, y + ry * 0.28, rx * 0.16, ry * 0.08, fill=c['acc2'])
    elif who == 'lisa':
        # orchid bow top-right + lavender rim
        bx, by = x + rx * 0.55, y - ry * 0.78
        bs = max(1.5, R * 0.18)
        d.polygon([(bx, by), (bx - bs * 1.6, by - bs), (bx - bs * 1.6, by + bs)], fill=c['out'])
        d.polygon([(bx, by), (bx + bs * 1.6, by - bs), (bx + bs * 1.6, by + bs)], fill=c['out'])
        d.polygon([(bx, by), (bx - bs * 1.3, by - bs * 0.6), (bx - bs * 1.3, by + bs * 0.6)], fill=c['acc'])
        d.polygon([(bx, by), (bx + bs * 1.3, by - bs * 0.6), (bx + bs * 1.3, by + bs * 0.6)], fill=c['acc'])
        ell(d, bx, by, max(1, bs * 0.4), max(1, bs * 0.4), fill=c['acc2'])
    # highlight
    hs = max(1, R * 0.16)
    rect(d, x - rx * 0.55, y - ry * 0.55, x - rx * 0.55 + hs, y - ry * 0.55 + hs * 1.4, WHITE)
    if R < 4:
        return
    # eyes
    jx = jitter
    ex_off = rx * 0.40
    erx = max(1.5, rx * 0.27)
    ery = max(1.5, ry * 0.25)
    ey = y - ry * 0.02
    for side in (-1, 1):
        _eye(d, x + side * ex_off + jx, ey, erx, ery, c, e, look, side, blink)
        if who == 'lisa' and R >= 8 and e['open'] * (1 - blink) > 0.15 and not e.get('dizzy'):
            # lashes
            lxp = x + side * ex_off + side * erx
            d.line([(lxp, ey - ery * 0.6), (lxp + side * erx * 0.5, ey - ery * 1.1)], fill=c['out'],
                   width=max(1, int(R * 0.06)))
    # brows
    bw = max(1, int(round(R * 0.09)))
    for side in (-1, 1):
        if e.get('one_brow') and side == 1:
            raise_ = e['raise_'] + 0.35
            tilt = -0.2
        else:
            raise_ = e['raise_']
            tilt = e['tilt']
        bx = x + side * ex_off
        by = ey - ery * e['open'] - ry * (0.12 + 0.18 * raise_)
        half = erx * 1.05
        inner = (bx - side * half, by + tilt * ry * 0.18)
        outer = (bx + side * half, by - tilt * ry * 0.12)
        d.line([inner, outer], fill=c['out'], width=bw + (1 if R > 20 else 0))
    # mouth
    mx, my = x, y + ry * 0.50
    mw = rx * 0.42
    mt = e['mouth']
    lw = max(1, int(R * 0.07))
    if mouth > 0.05 or mt in ('scream', 'open', 'o'):
        m = max(mouth, {'scream': 0.9, 'open': 0.55, 'o': 0.45}.get(mt, 0.0) if mouth <= 0.05 else 0)
        oh = max(1.5, ry * 0.30 * m)
        ow = mw * (0.75 + 0.35 * m) if mt != 'o' else mw * 0.6
        ell(d, mx, my + oh * 0.3, ow + 1, oh + 1, fill=c['out'])
        ell(d, mx, my + oh * 0.3, ow, oh, fill=hexc('#5A1E36'))
        if oh > 2:
            ell(d, mx, my + oh * 0.3 + oh * 0.55, ow * 0.6, oh * 0.4, fill=hexc('#E86A8A'))
            if R > 12:
                rect(d, mx - ow * 0.5, my + oh * 0.3 - oh + 1, mx + ow * 0.5, my + oh * 0.3 - oh + max(1, R * 0.05),
                     WHITE)
    elif mt == 'grin':
        d.chord([mx - mw, my - ry * 0.18, mx + mw, my + ry * 0.22], 0, 180, fill=c['out'])
        d.chord([mx - mw + 1, my - ry * 0.18 + 1, mx + mw - 1, my + ry * 0.22 - 1], 0, 180, fill=hexc('#5A1E36'))
        if R > 10:
            rect(d, mx - mw * 0.6, my + 1, mx + mw * 0.6, my + max(1, R * 0.06), WHITE)
    elif mt in ('smile_small', 'smirk'):
        if mt == 'smirk':
            d.line([(mx - mw * 0.7, my), (mx + mw * 0.3, my + ry * 0.04), (mx + mw * 0.8, my - ry * 0.08)],
                   fill=c['out'], width=lw)
        else:
            d.arc([mx - mw * 0.7, my - ry * 0.12, mx + mw * 0.7, my + ry * 0.10], 20, 160, fill=c['out'], width=lw)
    elif mt == 'frown':
        d.arc([mx - mw * 0.6, my, mx + mw * 0.6, my + ry * 0.22], 200, 340, fill=c['out'], width=lw)
    elif mt == 'wavy':
        n = 6
        pts = [(mx - mw + 2 * mw * i / n, my + (1 if i % 2 else -1) * max(1, ry * 0.04)) for i in range(n + 1)]
        d.line(pts, fill=c['out'], width=lw)
    elif mt == 'o_small':
        ell(d, mx, my, max(1, mw * 0.25), max(1, ry * 0.08), fill=c['out'])
    else:  # flat
        d.line([(mx - mw * 0.5, my), (mx + mw * 0.5, my)], fill=c['out'], width=lw)
    if e.get('sweat') and R >= 7:
        sx_, sy_ = x + rx * 0.95, y - ry * 0.45 + (t * 20 % 6)
        ell(d, sx_, sy_, max(1, R * 0.10) + 1, max(1, R * 0.15) + 1, fill=hexc('#15516B'))
        ell(d, sx_, sy_, max(1, R * 0.10), max(1, R * 0.15), fill=hexc('#73DEF3'))


def sprite(who, R, expr='neutral', mouth=0.0, look=(0, 0), blink=0.0, tail_ang=math.pi / 2, phase=0.0, rot=0.0,
           wiggle=1.0, t=0.0, tail_len=None):
    """Render a swimmer on a transparent layer, optionally rotated (nearest)."""
    L = tail_len if tail_len is not None else R * 4.2
    size = int((R * 1.3 + L) * 2 + 8)
    lay = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw_head(lay, size / 2, size / 2, R, who, expr, mouth, look, blink, tail_ang, L, phase, wiggle, t=t)
    if rot:
        lay = lay.rotate(math.degrees(rot), resample=Image.NEAREST)
    return lay


def paste_sprite(img, lay, x, y):
    img.paste(lay, (int(round(x - lay.width / 2)), int(round(y - lay.height / 2))), lay)
