"""BioPixel 4.2 — shared pixel-art library (EP16).
Everything is drawn natively on a 360x640 virtual canvas (1 px = 3x3 output px).
No anti-aliasing, no smoothing filters: all shapes are hard-edged pixels."""
import math
import numpy as np
from PIL import Image, ImageDraw

W, H, S, FPS = 360, 640, 3, 30


# ------------------------------------------------------------------ helpers
def hx(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, f):
    f = max(0.0, min(1.0, f))
    return tuple(int(round(a[i] + (b[i] - a[i]) * f)) for i in range(3))


def mul(c, f):
    return tuple(max(0, min(255, int(round(v * f)))) for v in c)


def cl(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lin(a, b, t):
    if b == a:
        return 1.0 if t >= b else 0.0
    return cl((t - a) / (b - a))


def ss(a, b, t):
    x = lin(a, b, t)
    return x * x * (3 - 2 * x)


def eo(x):
    return 1 - (1 - x) ** 3


def ei(x):
    return x ** 3


def lerp(a, b, f):
    return a + (b - a) * f


def hr(a, b=0.0, c=0.0):
    """deterministic hash random in [0,1)"""
    x = math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453
    return x - math.floor(x)


# ------------------------------------------------------------------ palettes (BioPixel 4.2 colour script)
P = dict(
    peach=hx('#E4A887'), brown=hx('#B97C65'), pearl=hx('#F4F4EC'), cool=hx('#566780'),
    burg=hx('#632C40'), red=hx('#C95550'), coral=hx('#EF8270'), gold=hx('#F3D99D'),
    maroon=hx('#492B3E'), amber=hx('#D6A34C'), moss=hx('#658F52'), teal=hx('#559C92'),
    violet=hx('#302B50'), crimson=hx('#BC4C59'), ice=hx('#A5DAED'), pearl2=hx('#F2F5F7'),
    midnight=hx('#241D36'), orange=hx('#F08A3E'), bcrimson=hx('#DF5351'), wwhite=hx('#FFF0D6'),
)

# ------------------------------------------------------------------ ordered dithering
B4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0


def bayer(h, w):
    return np.tile(B4, (h // 4 + 1, w // 4 + 1))[:h, :w]


def dith(field, stops):
    field = np.clip(field, 0, 1)
    n = len(stops) - 1
    p = field * n
    i = np.clip(np.floor(p).astype(int), 0, max(n - 1, 0))
    f = p - i
    idx = np.where(f > bayer(*field.shape), i + 1, i)
    idx = np.clip(idx, 0, n)
    return np.array(stops, dtype=np.uint8)[idx]


def vgrad(w, h, stops):
    return dith(np.repeat(np.linspace(0, 1, h)[:, None], w, 1), stops)


def vignette(strength=0.45, cx=0.5, cy=0.42):
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx / W - cx) * 1.25) ** 2 + ((yy / H - cy) * 0.8) ** 2)
    v = 1 - strength * np.clip(r * 1.6, 0, 1) ** 2
    # quantise into 4 bands with dithering -> pixel-art style light falloff
    lv = np.floor(v * 8 + bayer(H, W)) / 8
    return np.clip(lv, 0, 1.2).astype(np.float32)


# ------------------------------------------------------------------ sprite placement
def place(base, spr, anchor, x, y, flip=False, rot=0.0, alpha=1.0):
    if flip:
        spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
        anchor = (spr.width - anchor[0], anchor[1])
    if rot:
        ax, ay = anchor
        R = int(math.ceil(max(math.hypot(ax, ay), math.hypot(spr.width - ax, ay),
                              math.hypot(ax, spr.height - ay),
                              math.hypot(spr.width - ax, spr.height - ay)))) + 1
        sq = Image.new('RGBA', (2 * R, 2 * R), (0, 0, 0, 0))
        sq.paste(spr, (int(R - ax), int(R - ay)))
        spr = sq.rotate(rot, resample=Image.NEAREST)
        anchor = (R, R)
    if alpha < 1:
        spr = spr.copy()
        a = np.array(spr.getchannel('A'), dtype=np.float32) * alpha
        # dithered transparency keeps hard pixels
        a = np.where(a / 255.0 > bayer(spr.height, spr.width), 255, 0).astype(np.uint8)
        spr.putalpha(Image.fromarray(a))
    base.paste(spr, (int(round(x - anchor[0])), int(round(y - anchor[1]))), spr)


def e(d, cx, cy, rx, ry, **kw):
    """ellipse by centre/radii"""
    rx = max(rx, 0.5)
    ry = max(ry, 0.5)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], **kw)


# ------------------------------------------------------------------ tiny bitmap glyphs (pixel FX text)
GLYPH = {
    '?': ["01110", "10001", "00001", "00110", "00100", "00000", "00100"],
    '!': ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
}


def glyph(d, x, y, ch, sc, col, out=None):
    g = GLYPH[ch]
    if out:
        for j, row in enumerate(g):
            for i, v in enumerate(row):
                if v == '1':
                    d.rectangle([x + i * sc - 1, y + j * sc - 1, x + i * sc + sc, y + j * sc + sc], fill=out)
    for j, row in enumerate(g):
        for i, v in enumerate(row):
            if v == '1':
                d.rectangle([x + i * sc, y + j * sc, x + i * sc + sc - 1, y + j * sc + sc - 1], fill=col)


# ================================================================== THE WHITE SWIMMER (hero)
HO = hx('#2B3350')      # outline
HF = hx('#F4F4EC')      # pearl white
HS = hx('#C9D1DD')      # light blue-grey shade
HS2 = hx('#97A3BA')     # deep shade
HHI = (255, 255, 255)
PUP = hx('#1A1F33')
MOUTH = hx('#5A1F33')
TONGUE = hx('#E0707A')
SWEAT = hx('#8FD3F0')

BROWS = {  # (outer_dy, inner_dy) in units of r*0.12 ; negative = up
    'neutral': (0, 0), 'confused': None, 'excited': (-1.6, -1.8), 'surprise': (-2.6, -2.6),
    'fear': (0.6, -2.0), 'panic': (0.6, -2.6), 'determined': (-0.8, 1.2), 'frustrated': (-1.6, 1.9),
    'disgust': None, 'suspicious': (0.7, 0.7), 'curious': (-1.4, -0.9), 'exhausted': (1.2, -0.3),
    'nervous': (0.4, -1.6), 'happy': (-1.2, -1.2),
}
LIDS = {'suspicious': 0.48, 'disgust': 0.38, 'exhausted': 0.62, 'frustrated': 0.42, 'determined': 0.22,
        'nervous': 0.12}
PUPS = {'surprise': 0.30, 'fear': 0.28, 'panic': 0.24, 'excited': 0.62, 'curious': 0.55, 'happy': 0.55}


def hero_sprite(r, expr='neutral', mouth=0.0, t=0.0, look=(0.0, 0.0), tail_amp=1.0, tail_len=4.4,
                blink=0.0, squash=(1.0, 1.0), tail_stretch=1.0, extras=True):
    """Returns (RGBA image, anchor=head centre). Character faces right."""
    a = r * 1.22 * squash[0]
    b = r * squash[1]
    L = r * tail_len * tail_stretch
    pad = int(r * 0.9) + 4
    Wd = int(a * 2 + L + pad * 2)
    Hd = int(b * 2 + r * 2.2 + pad * 2)
    img = Image.new('RGBA', (Wd, Hd), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = Wd - a - pad
    cy = Hd / 2 + r * 0.15
    # ---- tail
    n = max(6, int(L))
    pts = []
    for i in range(n + 1):
        s = i / n
        x = cx - a * 0.82 - s * L
        y = cy + r * 0.12 + math.sin(s * 5.2 - t * 11.0) * r * 0.62 * tail_amp * (s ** 0.9)
        th = max(0.55, r * 0.20 * (1 - s) ** 0.8 + 0.45)
        pts.append((x, y, th, s))
    for x, y, th, s in pts:
        e(d, x, y, th + 1, th + 1, fill=HO)
    for x, y, th, s in pts:
        e(d, x, y, th, th, fill=mix(HF, HS, 0.25 + s * 0.6))
    # neck / midpiece
    e(d, cx - a * 0.78, cy + r * 0.12, r * 0.42 + 1, r * 0.34 + 1, fill=HO)
    e(d, cx - a * 0.78, cy + r * 0.12, r * 0.42, r * 0.34, fill=HS)
    # ---- head (layered crescent shading, light from top-front)
    e(d, cx, cy, a + 1, b + 1, fill=HO)
    e(d, cx, cy, a, b, fill=HS2)
    e(d, cx + r * 0.06, cy - r * 0.08, a - r * 0.10, b - r * 0.10, fill=HS)
    e(d, cx + r * 0.12, cy - r * 0.16, a - r * 0.22, b - r * 0.22, fill=HF)
    e(d, cx + a * 0.42, cy - b * 0.58, max(1, r * 0.22), max(0.6, r * 0.11), fill=HHI)
    if r >= 14:
        e(d, cx + a * 0.66, cy - b * 0.36, max(1, r * 0.06), max(1, r * 0.06), fill=HHI)
    # ---- face
    fx = cx + a * 0.30
    ey = cy - r * 0.16
    er = max(1.6, r * 0.29)
    pupr = PUPS.get(expr, 0.48)
    eyes = [(fx - r * 0.40, er * 0.92), (fx + r * 0.34, er)]
    lid = LIDS.get(expr, 0.0)
    lid = max(lid, blink)
    for k, (ex, rr) in enumerate(eyes):
        if expr == 'exhausted' and blink < 0.5:
            # spiral-ish dizzy eyes
            e(d, ex, ey, rr + 1, rr + 1, fill=HO)
            e(d, ex, ey, rr, rr, fill=HHI)
            d.arc([ex - rr * 0.7, ey - rr * 0.7, ex + rr * 0.7, ey + rr * 0.7], 0, 300, fill=PUP,
                  width=max(1, int(r * 0.06)))
            e(d, ex, ey, max(0.6, rr * 0.18), max(0.6, rr * 0.18), fill=PUP)
            continue
        e(d, ex, ey, rr + 1, rr * 1.12 + 1, fill=HO)
        e(d, ex, ey, rr, rr * 1.12, fill=HHI)
        pr = max(0.8, rr * pupr * 1.15)
        px = ex + look[0] * rr * 0.42
        py = ey + look[1] * rr * 0.42 + rr * 0.05
        e(d, px, py, pr, pr * 1.1, fill=PUP)
        if r >= 7:
            e(d, px - pr * 0.35, py - pr * 0.4, max(0.5, pr * 0.28), max(0.5, pr * 0.28), fill=HHI)
        if lid > 0.01:
            yl = ey - rr * 1.12 - 1 + lid * (2 * rr * 1.12 + 2)
            d.rectangle([ex - rr - 1, ey - rr * 1.12 - 2, ex + rr + 1, yl], fill=HF)
            d.line([(ex - rr - 1, yl), (ex + rr + 1, yl)], fill=HO, width=max(1, int(r * 0.09)))
    # brows
    bw = max(1, int(round(r * 0.12)))
    u = r * 0.12
    by = ey - er * 1.12 - r * 0.20
    br = BROWS.get(expr, (0, 0))
    for k, (ex, rr) in enumerate(eyes):
        if expr == 'confused':
            o, i_ = ((-2.6, -1.6) if k == 0 else (0.3, 0.6))
        elif expr == 'disgust':
            o, i_ = ((0.2, 1.0) if k == 0 else (-1.8, -0.8))
        else:
            o, i_ = br
        if k == 0:
            p1, p2 = (ex - rr, by + o * u), (ex + rr * 0.9, by + i_ * u)
        else:
            p1, p2 = (ex - rr * 0.9, by + i_ * u), (ex + rr, by + o * u)
        d.line([p1, p2], fill=HO, width=bw)
    # mouth
    mx = fx - r * 0.05
    my = cy + r * 0.44
    mw = r * 0.30
    lw = max(1, int(r * 0.08))
    if expr == 'frustrated' and mouth > 0.05:
        hh = r * (0.16 + 0.40 * mouth)
        d.rounded_rectangle([mx - r * 0.46, my - hh * 0.4, mx + r * 0.46, my + hh], radius=max(1, int(r * 0.12)),
                            fill=MOUTH, outline=HO, width=lw)
        d.rectangle([mx - r * 0.38, my - hh * 0.4 + lw, mx + r * 0.38, my - hh * 0.4 + lw + max(1, r * 0.08)],
                    fill=HHI)
    elif mouth > 0.06:
        ww = mw * (0.85 + 0.5 * mouth)
        hh = max(1.2, r * (0.10 + 0.36 * mouth))
        e(d, mx, my + hh * 0.3, ww + 1, hh + 1, fill=HO)
        e(d, mx, my + hh * 0.3, ww, hh, fill=MOUTH)
        if hh > 3:
            e(d, mx + ww * 0.15, my + hh * 0.85, ww * 0.55, hh * 0.38, fill=TONGUE)
    else:
        if expr in ('excited', 'happy', 'curious', 'neutral', 'determined'):
            d.arc([mx - mw, my - mw * 0.7, mx + mw, my + mw * 0.55], 20, 160, fill=HO, width=lw)
        elif expr in ('surprise', 'fear', 'panic'):
            e(d, mx, my + r * 0.05, max(1, r * 0.11) + 1, max(1, r * 0.14) + 1, fill=HO)
            e(d, mx, my + r * 0.05, max(0.6, r * 0.11), max(0.6, r * 0.14), fill=MOUTH)
        elif expr in ('disgust', 'nervous', 'exhausted', 'frustrated'):
            pts_m = [(mx - mw + i * (2 * mw) / 6, my + math.sin(i * 1.9) * r * 0.06) for i in range(7)]
            d.line(pts_m, fill=HO, width=lw)
        elif expr == 'confused':
            d.line([(mx - mw * 0.8, my + r * 0.05), (mx + mw * 0.8, my - r * 0.06)], fill=HO, width=lw)
        else:
            d.line([(mx - mw * 0.8, my), (mx + mw * 0.8, my)], fill=HO, width=lw)
    # extras
    if extras and r >= 9:
        if expr in ('fear', 'panic', 'nervous'):
            sx, sy = cx + a * 0.95, cy - b * 0.65
            q = max(1.5, r * 0.13)
            d.polygon([(sx, sy - q * 2.2), (sx - q, sy), (sx + q, sy)], fill=HO)
            e(d, sx, sy + q * 0.3, q + 1, q + 1, fill=HO)
            d.polygon([(sx, sy - q * 1.8), (sx - q + 1, sy), (sx + q - 1, sy)], fill=SWEAT)
            e(d, sx, sy + q * 0.3, q, q, fill=SWEAT)
        if expr == 'frustrated':
            vx, vy = cx + a * 0.25, cy - b * 0.80
            q = max(2, int(r * 0.13))
            col = hx('#E0444E')
            for sgx, sgy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                d.line([(vx + sgx * q * 0.4, vy + sgy * q * 0.4), (vx + sgx * q * 1.6, vy + sgy * q * 0.6)],
                       fill=col, width=max(1, q // 2))
    return img, (cx, cy)


# ================================================================== BACTERIUM
BOUT_DARK = 0.40


def bact_sprite(L, R, col, t, expr='grin', mouth=0.0, look=(0.0, 0.0), seed=0, face=True, squash=1.0):
    pad = int(R * 0.7) + 4
    Wd = int(L + 2 * R + 2 * pad)
    Hd = int(2 * R + 2 * pad)
    img = Image.new('RGBA', (Wd, Hd), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = Wd / 2, Hd / 2
    wob = math.sin(t * 7 + seed) * R * 0.07
    out = mul(col, BOUT_DARK)
    sh = mul(col, 0.74)
    hi = mix(col, (255, 255, 255), 0.38)
    Ls = L * (1 + 0.04 * math.sin(t * 5 + seed)) * squash
    Rv = R / max(0.6, squash ** 0.5)
    # pili (fine hair-like appendages)
    for k in range(14):
        ang = k / 14 * 2 * math.pi + seed
        bx = cx + math.cos(ang) * (Ls / 2 + R * 0.8)
        byy = cy + math.sin(ang) * Rv * 0.92
        ln = R * (0.35 + 0.15 * math.sin(t * 9 + k))
        d.line([(bx, byy), (bx + math.cos(ang) * ln + math.sin(t * 6 + k) * 1.5,
                            byy + math.sin(ang) * ln)], fill=out, width=1)
    box = [cx - Ls / 2 - R, cy - Rv + wob, cx + Ls / 2 + R, cy + Rv - wob]
    d.rounded_rectangle(box, radius=int(R), fill=out)
    d.rounded_rectangle([box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1], radius=int(R) - 1, fill=sh)
    d.rounded_rectangle([box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1 - Rv * 0.35],
                        radius=int(R * 0.85), fill=col)
    d.rounded_rectangle([box[0] + R * 0.45, box[1] + Rv * 0.22, box[0] + R * 0.45 + Ls * 0.45,
                         box[1] + Rv * 0.22 + max(1, Rv * 0.2)], radius=1, fill=hi)
    for k in range(4):
        sx = cx - Ls * 0.4 + hr(seed, k) * Ls * 0.5
        sy = cy + (hr(seed, k, 2) - 0.3) * Rv * 0.9
        e(d, sx, sy, max(0.6, R * 0.1), max(0.6, R * 0.08), fill=sh)
    if face:
        fx = cx + Ls * 0.18
        ey = cy - Rv * 0.22
        er = max(1.5, R * 0.30)
        pupr = {'panic': 0.28, 'scared': 0.30, 'scream': 0.26}.get(expr, 0.55)
        for k, ex in enumerate((fx - R * 0.45, fx + R * 0.42)):
            e(d, ex, ey, er + 1, er * 1.15 + 1, fill=out)
            e(d, ex, ey, er, er * 1.15, fill=(255, 255, 255))
            pr = max(0.8, er * pupr)
            px, py = ex + look[0] * er * 0.4, ey + look[1] * er * 0.4
            e(d, px, py, pr, pr * 1.1, fill=hx('#132018'))
            if R > 8:
                e(d, px - pr * 0.3, py - pr * 0.4, max(0.5, pr * 0.3), max(0.5, pr * 0.3), fill=(255, 255, 255))
            if expr in ('grin', 'talk'):  # mischievous half lids
                yl = ey - er * 1.15 + er * 0.75 + (0.5 if k else -0.5) * er * 0.5
                d.polygon([(ex - er - 1, ey - er * 1.3), (ex + er + 1, ey - er * 1.3),
                           (ex + er + 1, yl + (-er * 0.3 if k == 0 else er * 0.3)),
                           (ex - er - 1, yl + (er * 0.3 if k == 0 else -er * 0.3))], fill=col)
                d.line([(ex - er - 1, yl + (er * 0.3 if k == 0 else -er * 0.3)),
                        (ex + er + 1, yl + (-er * 0.3 if k == 0 else er * 0.3))], fill=out, width=max(1, int(R * 0.09)))
        # brows
        bw = max(1, int(R * 0.1))
        if expr in ('grin', 'talk'):
            d.line([(fx - R * 0.8, ey - er * 1.7), (fx - R * 0.15, ey - er * 2.2)], fill=out, width=bw)
            d.line([(fx + R * 0.1, ey - er * 2.4), (fx + R * 0.8, ey - er * 1.9)], fill=out, width=bw)
        elif expr in ('panic', 'scared', 'scream'):
            d.line([(fx - R * 0.8, ey - er * 1.5), (fx - R * 0.15, ey - er * 2.3)], fill=out, width=bw)
            d.line([(fx + R * 0.1, ey - er * 2.3), (fx + R * 0.8, ey - er * 1.5)], fill=out, width=bw)
        mx, my = fx - R * 0.02, cy + Rv * 0.38
        if expr == 'grin' or (expr == 'talk' and mouth < 0.08):
            mw = R * 0.75
            d.chord([mx - mw, my - R * 0.42, mx + mw, my + R * 0.40], 0, 180, fill=out)
            d.chord([mx - mw + 1, my - R * 0.42 + 1, mx + mw - 1, my + R * 0.40 - 1], 0, 180, fill=MOUTH)
            d.rectangle([mx - mw * 0.75, my - 1 + R * 0.0, mx + mw * 0.75, my + max(1, R * 0.10)], fill=(255, 255, 255))
            for k in range(-2, 3):
                d.line([(mx + k * mw * 0.3, my), (mx + k * mw * 0.3, my + max(1, R * 0.10))], fill=hx('#C8C8C0'))
        elif expr == 'talk' or expr == 'scream':
            mo = max(mouth, 0.35 if expr == 'scream' else mouth)
            ww = R * (0.45 + 0.25 * mo)
            hh = max(1.5, R * (0.12 + 0.5 * mo))
            e(d, mx, my + hh * 0.2, ww + 1, hh + 1, fill=out)
            e(d, mx, my + hh * 0.2, ww, hh, fill=MOUTH)
            d.rectangle([mx - ww * 0.6, my + hh * 0.2 - hh, mx + ww * 0.6, my + hh * 0.2 - hh + max(1, R * 0.1)],
                        fill=(255, 255, 255))
            if hh > 3:
                e(d, mx, my + hh * 0.8, ww * 0.5, hh * 0.35, fill=TONGUE)
        else:
            e(d, mx, my, max(1, R * 0.18) + 1, max(1, R * 0.24) + 1, fill=out)
            e(d, mx, my, max(1, R * 0.18), max(1, R * 0.24), fill=MOUTH)
    return img, (cx, cy)


# ================================================================== WHITE BLOOD CELL
WBC_OUT = hx('#4E7FA0')
WBC_CYT = hx('#CFE3EE')
WBC_CEN = P['pearl2']
WBC_NUC = hx('#8B7CC4')
WBC_NUC_O = hx('#574A8C')
WBC_GRAN = hx('#A9C3D8')


def wbc_sprite(R, t, seed=0, reach=None, eyes=True, look=(0.0, 0.0), squash=(1.0, 1.0), expr='calm'):
    pad = int(R * 0.75) + 4
    size = int(2 * (R + pad))
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = cy = size / 2
    N = 64
    rad = []
    for k in range(N):
        th = 2 * math.pi * k / N
        rr = R * (1 + 0.07 * math.sin(3 * th + t * 2.1 + seed) + 0.05 * math.sin(5 * th - t * 3.3 + seed * 2)
                  + 0.025 * math.sin(9 * th + t * 5 + seed))
        if reach:
            ang, amt = reach
            dd = math.cos(th - ang)
            if dd > 0:
                rr += R * amt * dd ** 8
        rad.append((th, rr))

    def poly(sh):
        return [(cx + (rr - sh) * math.cos(th) * squash[0], cy + (rr - sh) * math.sin(th) * squash[1]) for th, rr in rad]

    d.polygon(poly(-1), fill=WBC_OUT)
    d.polygon(poly(1), fill=WBC_CYT)
    d.polygon([(cx + (x - cx) * 0.80 - R * 0.06, cy + (y - cy) * 0.80 - R * 0.08) for x, y in poly(1)], fill=WBC_CEN)
    for k in range(22):
        ang = hr(seed, k) * 6.283 + t * 0.3
        dist = R * (0.35 + 0.5 * hr(seed, k, 1))
        gx = cx + math.cos(ang) * dist * squash[0]
        gy = cy + math.sin(ang) * dist * squash[1]
        d.point((gx, gy), fill=WBC_GRAN)
        if R > 40:
            d.point((gx + 1, gy), fill=WBC_GRAN)
    # multi-lobed nucleus
    for k in range(3):
        ang = k * 2.1 + t * 0.4 + seed
        nx = cx - R * 0.18 + math.cos(ang) * R * 0.22
        ny = cy + R * 0.18 + math.sin(ang) * R * 0.16
        e(d, nx, ny, R * 0.21 + 1, R * 0.17 + 1, fill=WBC_NUC_O)
    for k in range(3):
        ang = k * 2.1 + t * 0.4 + seed
        nx = cx - R * 0.18 + math.cos(ang) * R * 0.22
        ny = cy + R * 0.18 + math.sin(ang) * R * 0.16
        e(d, nx, ny, R * 0.21, R * 0.17, fill=WBC_NUC)
        e(d, nx - R * 0.05, ny - R * 0.05, R * 0.07, R * 0.05, fill=mix(WBC_NUC, (255, 255, 255), 0.35))
    if eyes:
        er = max(2, R * 0.10)
        for ex in (cx + R * 0.10, cx + R * 0.42):
            ey = cy - R * 0.32
            e(d, ex, ey, er + 1, er * 1.2 + 1, fill=WBC_OUT)
            e(d, ex, ey, er, er * 1.2, fill=(255, 255, 255))
            e(d, ex + look[0] * er * 0.4, ey + look[1] * er * 0.4, er * 0.5, er * 0.6, fill=hx('#1D2540'))
        bw = max(1, int(R * 0.04))
        if expr == 'focused':
            d.line([(cx + R * 0.0, cy - R * 0.50), (cx + R * 0.2, cy - R * 0.45)], fill=WBC_OUT, width=bw)
            d.line([(cx + R * 0.32, cy - R * 0.45), (cx + R * 0.52, cy - R * 0.50)], fill=WBC_OUT, width=bw)
    return img, (cx, cy)


# ================================================================== HAIR strand
HAIR = hx('#5A3A2C')
HAIR_O = hx('#33201A')
HAIR_HI = hx('#8A5E45')


def draw_hair(d, x0, y0, hgt, lean, th, t, phase=0.0, col=HAIR, out=HAIR_O, hi=HAIR_HI):
    pts = []
    n = max(6, int(hgt / 8))
    for i in range(n + 1):
        s = i / n
        x = x0 + lean * s * s * hgt * 0.45 + math.sin(t * 1.3 + phase) * 2.5 * s * s
        y = y0 - hgt * s
        pts.append((x, y))
    d.line(pts, fill=out, width=th + 2, joint='curve')
    d.line(pts, fill=col, width=th, joint='curve')
    if th >= 3:
        d.line([(x - th * 0.3, y) for x, y in pts[1:]], fill=hi, width=1)


# ------------------------------------------------------------------ robust integer pixel rectangles
_orig_rect = ImageDraw.ImageDraw.rectangle


def _safe_rect(self, xy, *a, **k):
    if len(xy) == 4 and not isinstance(xy[0], (tuple, list)):
        x0, y0, x1, y1 = [int(math.floor(v)) for v in xy]
        xy = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return _orig_rect(self, xy, *a, **k)


ImageDraw.ImageDraw.rectangle = _safe_rect
