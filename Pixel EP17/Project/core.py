"""BioPixel 4.2 core: 360x640 pixel canvas, ordered dithering, pixel light,
pixel text and the white-swimmer character rig."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 360, 640
SCALE = 3
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
_B4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16 + 1 / 32
BAY = np.tile(_B4, (H // 4, W // 4))

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(FONT_B, size)
    return _fonts[size]


def hx(s):
    s = s.lstrip('#')
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def eout(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ein(t):
    t = clamp(t)
    return t ** 3


def seg(t, a, b):
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


# ---------------------------------------------------------------- palettes
PAL = {
    'A': [hx('#172D48'), hx('#467A9E'), hx('#96D5E8'), hx('#EFF8FF')],
    'B': [hx('#362444'), hx('#B85159'), hx('#F19C42'), hx('#FFE5AB')],
    'C': [hx('#183F46'), hx('#367D87'), hx('#81C8BC'), hx('#CBF3EA')],
    'D': [hx('#552D49'), hx('#B75D7D'), hx('#DE9A9B'), hx('#F4C0A5')],
    'E': [hx('#42325B'), hx('#9973B5'), hx('#F3C45C'), hx('#FFF3C5')],
    'F': [hx('#D9B7A3'), hx('#7198B2'), hx('#C8758A'), hx('#F7F7F2')],
}


def darker(c, k):
    return tuple(int(v * k) for v in c)


# ---------------------------------------------------------------- dithering
def grad(stops, tmap):
    """Ordered-dither a 0..1 map across a list of palette stops."""
    P = np.array(stops, np.float32)
    n = len(stops)
    v = np.clip(tmap, 0, 0.9999) * (n - 1)
    i = np.floor(v).astype(np.int32)
    f = v - i
    i = np.minimum(i + (f > BAY).astype(np.int32), n - 1)
    return P[i]


def vgrad(stops, y0=0, y1=H, wobble=None):
    t = (YY - y0) / float(y1 - y0)
    if wobble is not None:
        t = t + wobble
    return grad(stops, t)


def light(arr, mask, color, levels=4, strength=1.0):
    """Dithered, posterised blend of colour into arr where mask (0..1)."""
    q = np.floor(np.clip(mask * strength, 0, 1) * levels + BAY) / levels
    q = np.clip(q, 0, 1)[..., None]
    arr *= (1 - q)
    arr += np.array(color, np.float32) * q
    return arr


def radial(cx, cy, r, ry=None):
    ry = ry or r
    return np.clip(1 - np.sqrt(((XX - cx) / r) ** 2 + ((YY - cy) / ry) ** 2), 0, 1)


def to_img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB')


def to_arr(img):
    return np.asarray(img, dtype=np.float32).copy()


def dither_paste(base, over, alpha):
    """Dissolve 'over' into 'base' with an ordered-dither mask (pixel fade)."""
    if alpha >= 0.999:
        return over
    if alpha <= 0.001:
        return base
    m = (BAY < alpha)
    a = np.asarray(base).copy()
    b = np.asarray(over)
    a[m] = b[m]
    return Image.fromarray(a)


# ---------------------------------------------------------------- pixel text
def ptext(d, xy, text, size=11, fill=(255, 255, 255), anchor='la', outline=(16, 20, 36), shadow=True):
    d.fontmode = '1'
    f = font(size)
    x, y = xy
    if outline is not None:
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            d.text((x + dx, y + dy), text, font=f, fill=outline, anchor=anchor)
        if shadow:
            d.text((x + 1, y + 2), text, font=f, fill=outline, anchor=anchor)
    d.text((x, y), text, font=f, fill=fill, anchor=anchor)


def label(d, x, y, text, t, t0, size=10, fill=(255, 255, 255), anchor='mm', bg=None):
    """Pop-in label (scales by revealing characters)."""
    if t < t0:
        return
    k = clamp((t - t0) / 0.18)
    n = max(1, int(round(len(text) * k)))
    ptext(d, (x, y), text[:n], size=size, fill=fill, anchor=anchor)


# ---------------------------------------------------------------- shapes
def ellipse_pts(cx, cy, rx, ry, ang=0.0, n=40):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        lx, ly = rx * math.cos(a), ry * math.sin(a)
        pts.append((cx + lx * c + ly * s, cy - lx * s + ly * c))
    return pts


def disc(d, x, y, r, fill, outline=None):
    if outline is not None:
        d.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=outline)
    d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def star_burst(d, x, y, r, col, k=6, rot=0.0):
    for i in range(k):
        a = rot + i * 2 * math.pi / k
        d.line([(x + math.cos(a) * r * 0.45, y + math.sin(a) * r * 0.45),
                (x + math.cos(a) * r, y + math.sin(a) * r)], fill=col, width=2)


def pixel_star(d, x, y, s, col):
    x, y = int(x), int(y)
    d.rectangle([x - s, y, x + s, y], fill=col)
    d.rectangle([x, y - s, x, y + s], fill=col)
    if s > 2:
        d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=col)


# ---------------------------------------------------------------- swimmer rig
OUT = hx('#172D48')
PEARL = hx('#EFF8FF')
SHADE = hx('#B4C7DA')
SHADE2 = hx('#8199B3')
MOUTH = hx('#3B1F35')
TONGUE = hx('#E07A8A')
EYEW = (255, 255, 255)
PUPIL = hx('#14223A')


def sperm(img, x, y, ang, s, t, expr='happy', talk=0.0, look=None, squash=0.0,
          tail_amp=1.0, face=1.0, seed=0.0, tail_len=4.6, blink=True, tint=None,
          light_col=None, outline=OUT):
    """Draw the white swimmer.  ang: degrees, 0 = facing right, 90 = up.
    The face is always drawn upright (BioPixel convention)."""
    d = ImageDraw.Draw(img)
    c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    dx, dy = c, -sn                # forward on screen
    px, py = sn, c                 # perpendicular
    rx = s * (1 - 0.32 * squash)
    ry = s * 0.80 * (1 + 0.30 * squash)
    pearl = PEARL if tint is None else mix(PEARL, tint, 0.35)
    shade = SHADE if tint is None else mix(SHADE, tint, 0.35)
    shade2 = SHADE2 if tint is None else mix(SHADE2, tint, 0.35)

    # tail ----------------------------------------------------------------
    n = max(8, int(s * tail_len / 1.6))
    pts = []
    for i in range(n + 1):
        u = i / n
        a = rx * 0.80 + u * s * tail_len
        amp = s * 0.55 * tail_amp * (u ** 0.85)
        l = amp * math.sin(u * 7.0 - t * 15 + seed)
        pts.append((x - a * dx + l * px, y - a * dy + l * py))
    wmax = max(1.0, s * 0.30)
    if s >= 3:
        for i in range(n):
            w = max(1, int(round(wmax * (1 - i / n) + 0.6)))
            d.line([pts[i], pts[i + 1]], fill=outline, width=w + 2)
    for i in range(n):
        w = max(1, int(round(wmax * (1 - i / n) + 0.2)))
        d.line([pts[i], pts[i + 1]], fill=pearl if i < n * 0.6 else shade, width=w)
    # midpiece
    mx, my = x - rx * 0.85 * dx, y - rx * 0.85 * dy
    if s >= 4:
        d.polygon(ellipse_pts(mx, my, s * 0.42 + 1, s * 0.27 + 1, ang, 16), fill=outline)
        d.polygon(ellipse_pts(mx, my, s * 0.42, s * 0.27, ang, 16), fill=shade)

    # head ----------------------------------------------------------------
    if s >= 3:
        d.polygon(ellipse_pts(x, y, rx + 1.2, ry + 1.2, ang, 44), fill=outline)
    d.polygon(ellipse_pts(x, y, rx, ry, ang, 44), fill=shade2 if s >= 5 else pearl)
    if s >= 5:
        d.polygon(ellipse_pts(x - s * 0.06, y - s * 0.08, rx * 0.93, ry * 0.90, ang, 44), fill=shade)
        d.polygon(ellipse_pts(x - s * 0.13, y - s * 0.16, rx * 0.80, ry * 0.76, ang, 44), fill=pearl)
        hlx, hly = x - s * 0.42, y - s * 0.46
        d.ellipse([hlx - s * 0.13, hly - s * 0.08, hlx + s * 0.13, hly + s * 0.08], fill=(255, 255, 255))
    if light_col is not None and s >= 5:
        # rim light from a coloured source (bottom-right rim)
        for k in range(10, 34):
            a = 2 * math.pi * k / 44
            lx, ly = rx * math.cos(a), ry * math.sin(a)
            qx, qy = x + lx * c + ly * sn, y - lx * sn + ly * c
            if qy > y - s * 0.1:
                d.point((qx, qy), fill=light_col)

    if face > 0 and s >= 4:
        if face >= 0.999:
            draw_face(d, x + dx * rx * 0.10, y + dy * rx * 0.10 - s * 0.02, s, expr, t, talk, look or (dx, dy), seed, blink)
        else:
            tmp = img.copy()
            draw_face(ImageDraw.Draw(tmp), x + dx * rx * 0.10, y + dy * rx * 0.10, s, expr, t, talk, look or (dx, dy), seed, blink)
            img.paste(dither_paste(img, tmp, face))
    elif s >= 2.5 and s < 4:
        d.point((x - 1, y - 1), fill=PUPIL)
        d.point((x + 1, y - 1), fill=PUPIL)


def draw_face(d, cx, cy, s, expr, t, talk, look, seed, blink=True):
    er = max(1.0, s * 0.25)
    ery = er * 1.2
    es = s * 0.34
    ey = cy - s * 0.12
    lx, ly = look
    ll = math.hypot(lx, ly) or 1
    lx, ly = lx / ll, ly / ll
    blinking = blink and ((t * 1.0 + seed * 0.37) % 3.1) < 0.09
    big = expr in ('shock', 'panic', 'wonder')
    k = 1.22 if big else 1.0
    lw = max(1, int(round(s * 0.08)))
    for side in (-1, 1):
        ex = cx + side * es
        if expr == 'joy':
            # ^ ^ closed happy eyes
            d.line([(ex - er, ey + er * 0.3), (ex, ey - er * 0.5), (ex + er, ey + er * 0.3)], fill=PUPIL, width=lw + 1)
            continue
        if expr in ('squash', 'dizzy'):
            if expr == 'squash':      # > <
                sgn = -side
                d.line([(ex - er * sgn, ey - er * 0.7), (ex + er * 0.6 * sgn, ey), (ex - er * sgn, ey + er * 0.7)], fill=PUPIL, width=lw + 1)
            else:                     # spiral-ish X eyes
                d.line([(ex - er * .8, ey - er * .8), (ex + er * .8, ey + er * .8)], fill=PUPIL, width=lw + 1)
                d.line([(ex - er * .8, ey + er * .8), (ex + er * .8, ey - er * .8)], fill=PUPIL, width=lw + 1)
            continue
        if blinking or expr == 'content':
            if expr == 'content':
                d.arc([ex - er, ey - er * 0.6, ex + er, ey + er * 0.9], 200, 340, fill=PUPIL, width=lw + 1)
            else:
                d.line([(ex - er, ey), (ex + er, ey)], fill=PUPIL, width=lw + 1)
            continue
        rx_, ry_ = er * k, ery * k
        d.ellipse([ex - rx_ - 1, ey - ry_ - 1, ex + rx_ + 1, ey + ry_ + 1], fill=PUPIL)
        d.ellipse([ex - rx_, ey - ry_, ex + rx_, ey + ry_], fill=EYEW)
        pr = er * {'shock': 0.32, 'panic': 0.30, 'wonder': 0.62}.get(expr, 0.52)
        ox, oy = lx * er * 0.38, ly * er * 0.38
        pxx, pyy = ex + ox, ey + oy + (er * 0.05)
        d.ellipse([pxx - pr, pyy - pr * 1.1, pxx + pr, pyy + pr * 1.1], fill=PUPIL)
        if s >= 7:
            hr = max(1, pr * 0.38)
            d.ellipse([pxx - pr * 0.5 - hr, pyy - pr * 0.55 - hr, pxx - pr * 0.5 + hr, pyy - pr * 0.55 + hr], fill=(255, 255, 255))
            if expr == 'wonder':
                d.point((pxx + pr * 0.4, pyy + pr * 0.4), fill=(255, 255, 255))
        if expr in ('annoyed', 'tired'):
            lid = 0.55 if expr == 'annoyed' else 0.45
            d.rectangle([ex - rx_ - 1, ey - ry_ - 1, ex + rx_ + 1, ey - ry_ + 2 * ry_ * lid], fill=PEARL)
            d.line([(ex - rx_, ey - ry_ + 2 * ry_ * lid), (ex + rx_, ey - ry_ + 2 * ry_ * lid)], fill=PUPIL, width=lw)
    # brows
    if s >= 6:
        by = ey - ery * k - s * 0.16
        for side in (-1, 1):
            ex = cx + side * es
            inner, outer = 0.0, 0.0
            if expr in ('annoyed', 'angry', 'determined'):
                inner, outer = s * 0.12, -s * 0.06
            elif expr in ('shock', 'panic', 'wonder'):
                inner, outer = -s * 0.10, -s * 0.06
            elif expr in ('tired', 'worried'):
                inner, outer = -s * 0.10, s * 0.06
            elif expr in ('smug', 'happy', 'joy', 'content'):
                inner, outer = -s * 0.02, -s * 0.02
            x_in, x_out = ex - side * er * 0.9, ex + side * er * 0.9
            d.line([(x_in, by + inner), (x_out, by + outer)], fill=PUPIL, width=lw)
    # mouth
    my = cy + s * 0.36
    mw = s * 0.30
    base = {
        'happy': 'smile', 'joy': 'open', 'shock': 'o', 'panic': 'wavy', 'squash': 'wavy', 'dizzy': 'wavy',
        'annoyed': 'flat', 'tired': 'flat', 'determined': 'grin', 'wonder': 'o', 'angry': 'frown',
        'smug': 'smirk', 'worried': 'frown', 'content': 'smile',
    }.get(expr, 'smile')
    if talk > 0.15:
        oh = s * (0.10 + 0.24 * talk)
        ow = mw * (0.9 if expr != 'joy' else 1.3)
        d.ellipse([cx - ow - 1, my - oh * 0.5 - 1, cx + ow + 1, my + oh + 1], fill=PUPIL)
        d.ellipse([cx - ow, my - oh * 0.5, cx + ow, my + oh], fill=MOUTH)
        if oh > 3:
            d.ellipse([cx - ow * 0.5, my + oh * 0.35, cx + ow * 0.5, my + oh], fill=TONGUE)
        return
    if base == 'smile':
        d.arc([cx - mw, my - mw * 0.9, cx + mw, my + mw * 0.6], 20, 160, fill=PUPIL, width=lw)
    elif base == 'smirk':
        d.line([(cx - mw, my + 1), (cx + mw * 0.4, my + 1), (cx + mw, my - mw * 0.4)], fill=PUPIL, width=lw)
    elif base == 'open':
        d.chord([cx - mw * 1.3, my - mw * 0.6, cx + mw * 1.3, my + mw * 1.2], 0, 180, fill=MOUTH, outline=PUPIL)
        if s >= 8:
            d.chord([cx - mw * 0.6, my + mw * 0.2, cx + mw * 0.6, my + mw * 1.1], 180, 360, fill=TONGUE)
    elif base == 'grin':
        d.chord([cx - mw * 1.1, my - mw * 0.5, cx + mw * 1.1, my + mw * 0.8], 0, 180, fill=(255, 255, 255), outline=PUPIL)
    elif base == 'o':
        r = max(1, mw * 0.45)
        d.ellipse([cx - r - 1, my - r - 1, cx + r + 1, my + r * 1.4 + 1], fill=PUPIL)
        d.ellipse([cx - r, my - r, cx + r, my + r * 1.4], fill=MOUTH)
    elif base == 'flat':
        d.line([(cx - mw * 0.8, my), (cx + mw * 0.8, my)], fill=PUPIL, width=lw)
    elif base == 'frown':
        d.arc([cx - mw, my, cx + mw, my + mw * 1.2], 200, 340, fill=PUPIL, width=lw)
    elif base == 'wavy':
        pts = [(cx - mw + i * mw / 3, my + (1 if i % 2 else -1) * max(1, s * 0.05)) for i in range(7)]
        d.line(pts, fill=PUPIL, width=lw)
    # sweat drop
    if expr in ('panic', 'tired', 'worried') and s >= 10:
        sx, sy = cx + s * 0.75, cy - s * 0.45 + (t * 20 % 4)
        d.polygon([(sx, sy - s * 0.18), (sx - s * 0.1, sy + s * 0.05), (sx + s * 0.1, sy + s * 0.05)], fill=hx('#96D5E8'))
        d.ellipse([sx - s * 0.1, sy - s * 0.04, sx + s * 0.1, sy + s * 0.14], fill=hx('#96D5E8'))


# ---------------------------------------------------------------- particles
class Field:
    """Deterministic particle field (fluid specks / debris)."""

    def __init__(self, n, seed, size=(1, 2)):
        r = np.random.default_rng(seed)
        self.x = r.uniform(0, W, n)
        self.y = r.uniform(0, H, n)
        self.z = r.uniform(0.3, 1.0, n)
        self.p = r.uniform(0, 6.28, n)
        self.s = r.integers(size[0], size[1] + 1, n)

    def draw(self, d, t, vx, vy, col, col2=None, trail=0.0):
        for i in range(len(self.x)):
            z = self.z[i]
            x = (self.x[i] + vx * t * z + 4 * math.sin(t * 1.3 + self.p[i])) % (W + 20) - 10
            y = (self.y[i] + vy * t * z + 3 * math.cos(t * 1.1 + self.p[i])) % (H + 20) - 10
            c = col if (col2 is None or z > 0.65) else col2
            sz = max(1, int(self.s[i] * (0.6 + z * 0.6)))
            if trail > 0:
                L = trail * z
                ln = math.hypot(vx, vy) or 1
                d.line([(x, y), (x - vx / ln * L, y - vy / ln * L)], fill=c, width=max(1, sz - 1))
            d.rectangle([x, y, x + sz - 1, y + sz - 1], fill=c)


def shake_offset(t, events):
    """events: list of (t0, frames, amplitude). Deterministic integer offsets."""
    ox = oy = 0
    for t0, frames, amp in events:
        dt = t - t0
        dur = frames / 30.0
        if 0 <= dt < dur:
            k = 1 - dt / dur
            f = int(dt * 30)
            ox += int(round(amp * k * (1 if f % 2 == 0 else -1)))
            oy += int(round(amp * k * 0.6 * (1 if (f // 2) % 2 == 0 else -1)))
    return ox, oy
