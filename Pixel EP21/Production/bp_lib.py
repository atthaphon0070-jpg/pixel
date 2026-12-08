"""BioPixel 4.3 core pixel-art library (EP.21).

Everything is drawn procedurally at the 360x640 working canvas and later
integer-scaled x3 to 1080x1920 with nearest-neighbour, so every pixel stays a
crisp square.  No anti-aliasing is used anywhere in sprite drawing.
"""
import math
import random
import numpy as np
from PIL import Image, ImageDraw

W, H = 360, 640

# --------------------------------------------------------------------------
# small math helpers
# --------------------------------------------------------------------------
def clamp(v, a=0.0, b=1.0):
    return a if v < a else b if v > b else v

def lerp(a, b, t):
    return a + (b - a) * t

def smooth(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)

def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3

def ease_in(t):
    t = clamp(t)
    return t ** 3

def ease_io(t):
    t = clamp(t)
    return 4 * t ** 3 if t < .5 else 1 - (-2 * t + 2) ** 3 / 2

def back_out(t, s=1.9):
    t = clamp(t) - 1
    return t * t * ((s + 1) * t + s) + 1

def seg(t, a, b):
    """0..1 progress of t inside [a,b]."""
    if b <= a:
        return 1.0 if t >= b else 0.0
    return clamp((t - a) / (b - a))

def keys(t, kf, fn=smooth):
    """Keyframe interpolation. kf = [(time, value), ...] values may be tuples."""
    if t <= kf[0][0]:
        return kf[0][1]
    for (t0, v0), (t1, v1) in zip(kf, kf[1:]):
        if t <= t1:
            u = fn(seg(t, t0, t1))
            if isinstance(v0, tuple):
                return tuple(lerp(a, b, u) for a, b in zip(v0, v1))
            return lerp(v0, v1, u)
    return kf[-1][1]

def mixc(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))

def hexc(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def darker(c, k=0.7):
    return tuple(int(v * k) for v in c)

def lighter(c, k=0.3):
    return tuple(int(v + (255 - v) * k) for v in c)

# --------------------------------------------------------------------------
# ordered dithering
# --------------------------------------------------------------------------
BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], float) / 16 + 1 / 32

def bayer_tile(w, h):
    return np.tile(BAYER4, (h // 4 + 1, w // 4 + 1))[:h, :w]

def dither_gradient(w, h, stops, vertical=True, levels=None):
    """Banded, ordered-dithered gradient through a list of palette colours."""
    stops = [np.array(c, float) for c in stops]
    n = len(stops) - 1
    if vertical:
        tt = np.repeat(np.linspace(0, 1, h)[:, None], w, 1)
    else:
        tt = np.repeat(np.linspace(0, 1, w)[None, :], h, 0)
    f = tt * n
    i = np.clip(np.floor(f).astype(int), 0, n - 1)
    fr = f - i
    # quantise the fractional step into 4 bands then dither between them
    q = 4
    band = np.floor(fr * q)
    sub = fr * q - band
    use_hi = sub > bayer_tile(w, h)
    lvl = (band + use_hi) / q
    pal = np.stack(stops)
    a = pal[i]
    b = pal[np.clip(i + 1, 0, n)]
    out = a + (b - a) * lvl[..., None]
    return out.astype(np.uint8)

def dither_mix(base, color, amount):
    """Blend colour into base array using per-pixel amount (HxW, 0..1), quantised + dithered."""
    q = 4
    a = np.clip(amount, 0, 1) * q
    band = np.floor(a)
    sub = a - band
    h, w = amount.shape
    lvl = (band + (sub > bayer_tile(w, h))) / q
    out = base.astype(float) + (np.array(color, float) - base) * lvl[..., None]
    return out.astype(np.uint8)

def radial(w, h, cx, cy, r, power=1.5):
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(r, 1)
    return np.clip(1 - d, 0, 1) ** power

_VIG = {}
def vignette(arr, strength=0.45, color=(8, 8, 16)):
    key = arr.shape
    if key not in _VIG:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.sqrt(((xx - w / 2) / (w * .62)) ** 2 + ((yy - h / 2) / (h * .62)) ** 2)
        _VIG[key] = np.clip((d - 0.55) / 0.6, 0, 1)
    return dither_mix(arr, color, _VIG[key] * strength)

# --------------------------------------------------------------------------
# drawing primitives
# --------------------------------------------------------------------------
def disc(d, x, y, r, fill, outline=None):
    r = max(r, 0.5)
    box = [round(x - r), round(y - r), round(x + r), round(y + r)]
    d.ellipse(box, fill=fill, outline=outline)

def ell(d, x, y, rx, ry, fill, outline=None, width=1):
    d.ellipse([round(x - rx), round(y - ry), round(x + rx), round(y + ry)], fill=fill, outline=outline, width=width)

def thick_line(d, pts, w, fill, outline=None):
    pts = [(round(a), round(b)) for a, b in pts]
    if outline:
        d.line(pts, fill=outline, width=w + 2, joint='curve')
        for p in pts:
            disc(d, p[0], p[1], (w + 2) / 2 - .5, outline)
    d.line(pts, fill=fill, width=w, joint='curve')
    for p in pts:
        disc(d, p[0], p[1], w / 2 - .5, fill)

def bezier(pts, n=60):
    """Catmull-Rom spline through control points -> dense list."""
    P = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n):
            t = k / n
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    out.append(pts[-1])
    return out

def resample(path, step=1.5):
    out = [path[0]]
    acc = 0
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        dd = math.hypot(x1 - x0, y1 - y0)
        if dd == 0:
            continue
        acc += dd
        while acc >= step:
            acc -= step
            u = 1 - acc / dd
            out.append((lerp(x0, x1, u), lerp(y0, y1, u)))
    return out

# --------------------------------------------------------------------------
# yarn / fibre drawing: twisted multi-filament ropes  ("noodles")
# --------------------------------------------------------------------------
def fiber_pal(base, outline=None, rim=None):
    base = tuple(base)
    return dict(o=outline or darker(base, .28), d=darker(base, .62), b=base,
                l=lighter(base, .28), h=lighter(base, .6), rim=rim)

def draw_yarn(d, ctrl, r, pal, nfil=3, twist=0.13, seed=0, step=1.4, taper=False):
    rnd = random.Random(seed)
    pts = resample(bezier(ctrl, 40), step)
    if len(pts) < 2:
        return
    n = len(pts)
    def rad(i):
        if not taper:
            return r
        u = i / (n - 1)
        return r * (0.35 + 0.65 * math.sin(math.pi * clamp(u * 1.0)) ** 0.4)
    # outline + body (gap shadow)
    for i, (x, y) in enumerate(pts):
        disc(d, x, y, rad(i) + 1, pal['o'])
    for i, (x, y) in enumerate(pts):
        disc(d, x, y, rad(i), pal['d'])
    ph0 = rnd.random() * 6.28
    norms = []
    for i in range(n):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1
        norms.append((-dy / L, dx / L))
    for front in (False, True):
        for fi in range(nfil):
            for i, (x, y) in enumerate(pts):
                ph = i * step * twist + ph0 + fi * 2 * math.pi / nfil
                z = math.cos(ph)
                if (z > 0) != front:
                    continue
                rr = rad(i)
                off = math.sin(ph) * rr * 0.5
                nx, ny = norms[i]
                fx, fy = x + nx * off, y + ny * off
                rf = rr * 0.52
                if front:
                    disc(d, fx, fy, rf, pal['b'])
                else:
                    disc(d, fx, fy, rf * .9, mixc(pal['d'], pal['b'], .35))
            if front:
                for i, (x, y) in enumerate(pts):
                    ph = i * step * twist + ph0 + fi * 2 * math.pi / nfil
                    if math.cos(ph) < 0.55:
                        continue
                    rr = rad(i)
                    off = math.sin(ph) * rr * 0.5
                    nx, ny = norms[i]
                    disc(d, x + nx * off - rr * .12, y + ny * off - rr * .2, rr * .2, pal['l'])
    # sparse specular glints along top edge
    for i in range(0, n, 9):
        x, y = pts[i]
        if rnd.random() < .5:
            d.point((round(x - rad(i) * .2), round(y - rad(i) * .55)), fill=pal['h'])
    if pal.get('rim'):
        for i, (x, y) in enumerate(pts):
            if i % 2 == 0:
                d.point((round(x), round(y - rad(i))), fill=pal['rim'])

def draw_lint(d, cx, cy, R, cols, n=40, seed=0, lw=1):
    rnd = random.Random(seed)
    for k in range(n):
        a0 = rnd.random() * 6.28
        rr = R * (0.2 + 0.8 * rnd.random() ** .6)
        x0 = cx + math.cos(a0) * rr * rnd.random()
        y0 = cy + math.sin(a0) * rr * rnd.random() * .75
        L = R * (0.5 + rnd.random())
        a = rnd.random() * 6.28
        curl = (rnd.random() - .5) * .25
        pts = []
        x, y = x0, y0
        for i in range(int(L / 2)):
            pts.append((round(x), round(y)))
            a += curl
            x += math.cos(a) * 2
            y += math.sin(a) * 2
        col = cols[k % len(cols)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=lw)

def draw_flake(d, cx, cy, R, seed=0, fill=(214, 196, 168), edge=(250, 238, 214), line=(160, 128, 104), alpha=200):
    """Shed skin flake: thin plate built from flat polygonal (corneocyte-like) cells."""
    rnd = random.Random(seed)
    pts = []
    k = 11
    for i in range(k):
        a = i / k * 6.28 + rnd.random() * .3
        rr = R * (0.7 + 0.35 * rnd.random())
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr * .62))
    f = fill + (alpha,) if len(fill) == 3 else fill
    d.polygon(pts, fill=f, outline=line + (255,))
    # inner cell plates
    for j in range(5):
        a = rnd.random() * 6.28
        rr = R * .45 * rnd.random()
        x, y = cx + math.cos(a) * rr, cy + math.sin(a) * rr * .6
        poly = []
        for i in range(6):
            aa = i / 6 * 6.28 + .3
            poly.append((x + math.cos(aa) * R * .28, y + math.sin(aa) * R * .18))
        d.polygon(poly, outline=line + (150,))
    # curled lit edge
    for i in range(k // 2 - 1):
        d.line([pts[i], pts[i + 1]], fill=edge + (255,), width=1)

# --------------------------------------------------------------------------
# sprite compositing helpers
# --------------------------------------------------------------------------
def paste(canvas, spr, x, y):
    """paste RGBA sprite with its centre at (x,y)"""
    canvas.alpha_composite(spr, (int(round(x - spr.width / 2)), int(round(y - spr.height / 2)))) if canvas.mode == 'RGBA' else \
        canvas.paste(spr, (int(round(x - spr.width / 2)), int(round(y - spr.height / 2))), spr)

def rot_nearest(spr, deg):
    if abs(deg) < 0.5:
        return spr
    return spr.rotate(deg, resample=Image.NEAREST, expand=True)

# --------------------------------------------------------------------------
# EYES (shared by hero + mite)  -- per pixel numpy for clean lids
# --------------------------------------------------------------------------
def draw_eye(arr, cx, cy, rx, ry, look=(0, 0), lid=0.0, lid_tilt=0.0, pupil=0.48,
             skin=(244, 242, 236), outline=(34, 40, 58), white=(255, 255, 255), pcol=(24, 26, 40),
             happy=False, lower=0.0, iris=None):
    """Draw an expressive eye into RGBA numpy array.
    lid: 0 open .. 1 closed (upper lid).  lid_tilt: + = inner corner lower (angry) in eye-local units.
    lower: lower lid raise 0..1 (smug/squint).  happy: draws ^ arc."""
    h, w = arr.shape[:2]
    x0, x1 = int(math.floor(cx - rx - 2)), int(math.ceil(cx + rx + 2))
    y0, y1 = int(math.floor(cy - ry - 2)), int(math.ceil(cy + ry + 2))
    x0c, x1c, y0c, y1c = max(x0, 0), min(x1, w - 1), max(y0, 0), min(y1, h - 1)
    if x1c <= x0c or y1c <= y0c:
        return
    yy, xx = np.mgrid[y0c:y1c + 1, x0c:x1c + 1]
    nx = (xx + .5 - cx) / rx
    ny = (yy + .5 - cy) / ry
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    ring = (r2 <= (1 + 1.0 / min(rx, ry)) ** 2) & ~inside
    sub = arr[y0c:y1c + 1, x0c:x1c + 1]
    if happy:
        # ^ shaped closed happy eye
        band = (np.abs(ny + 0.1 - (np.abs(nx) * 0.9 - 0.1) * -1 * -1 + 0) < 0)  # placeholder
        arc = np.abs((ny + 0.05) - (-0.75 + 0.9 * nx * nx)) < (1.6 / ry)
        m = arc & (np.abs(nx) < 0.95)
        sub[m] = outline + (255,)
        return
    sub[ring] = outline + (255,)
    sub[inside] = white + (255,)
    # pupil
    px = cx + look[0] * rx * 0.42
    py = cy + look[1] * ry * 0.38
    pr = max(pupil * min(rx, ry), 1.0)
    pin = ((xx + .5 - px) ** 2 + ((yy + .5 - py) * 1.0) ** 2 <= pr * pr) & inside
    if iris is not None:
        iin = ((xx + .5 - px) ** 2 + (yy + .5 - py) ** 2 <= (pr * 1.35) ** 2) & inside
        sub[iin] = iris + (255,)
    sub[pin] = pcol + (255,)
    # catch light
    hx, hy = int(round(px - pr * .45)), int(round(py - pr * .45))
    if y0c <= hy <= y1c and x0c <= hx <= x1c and pr >= 1.5:
        if inside[hy - y0c, hx - x0c]:
            sub[hy - y0c, hx - x0c] = (255, 255, 255, 255)
    # lids
    if lid > 0.01 or lower > 0.01:
        side = 1 if cx > 0 else 1
        lid_y = -1 + 2 * lid + lid_tilt * nx
        upper = (ny < lid_y) & (inside | ring)
        lowm = (ny > 1 - 2 * lower) & (inside | ring)
        sub[upper] = skin + (255,)
        sub[lowm] = skin + (255,)
        # lid lines
        line_u = (np.abs(ny - lid_y) < (1.2 / ry)) & inside if lid > 0.01 else np.zeros_like(inside)
        line_l = (np.abs(ny - (1 - 2 * lower)) < (1.2 / ry)) & inside if lower > 0.01 else np.zeros_like(inside)
        sub[line_u | line_l] = outline + (255,)
        # keep ring only where eye visible
        sub[ring & (upper | lowm)] = skin + (255,)

# --------------------------------------------------------------------------
# HERO  -- the iconic pearl-white swimmer
# --------------------------------------------------------------------------
HERO_PAL = dict(o=(30, 36, 54), base=(246, 244, 238), shade=(184, 196, 212), shade2=(128, 144, 170),
                hi=(255, 255, 255), mouth=(64, 28, 44), tongue=(226, 112, 126), teeth=(255, 255, 255),
                brow=(40, 46, 66), blush=(240, 168, 176))

# expression library: eyes(lidL,lidR,tiltL,tiltR,lowerL,lowerR,pupil,scale), look, brows(angleL,angleR,raiseL,raiseR), mouth
EXPR = {
    'neutral':   dict(lid=(.15, .15), tilt=(0, 0), lower=(0, 0), pupil=.5, esc=1.0, brow=(0, 0, 0, 0), mouth='smile', mo=0),
    'happy':     dict(lid=(0, 0), tilt=(0, 0), lower=(.25, .25), pupil=.5, esc=1.0, brow=(-8, -8, .15, .15), mouth='grin', mo=.6),
    'wheee':     dict(lid=(0, 0), tilt=(0, 0), lower=(0, 0), pupil=.42, esc=1.15, brow=(-12, -12, .35, .35), mouth='open', mo=.9),
    'confused':  dict(lid=(.05, .35), tilt=(0, .3), lower=(0, .1), pupil=.5, esc=1.05, brow=(-18, 14, .45, -.05), mouth='wavy', mo=.2),
    'curious':   dict(lid=(.2, .2), tilt=(0, 0), lower=(0, 0), pupil=.55, esc=1.0, brow=(-6, -6, .2, .2), mouth='o', mo=.3),
    'yuck':      dict(lid=(.55, .55), tilt=(.3, .3), lower=(.25, .25), pupil=.45, esc=.95, brow=(18, 18, -.1, -.1), mouth='tongue', mo=.6),
    'smug':      dict(lid=(.45, .45), tilt=(-.25, .25), lower=(.18, .18), pupil=.5, esc=1.0, brow=(-14, 10, .35, .05), mouth='smirk', mo=0),
    'whistle':   dict(lid=(1, 1), tilt=(0, 0), lower=(0, 0), pupil=.5, esc=1.0, brow=(-10, -10, .3, .3), mouth='o', mo=.18),
    'sarcastic': dict(lid=(.55, .55), tilt=(0, 0), lower=(.1, .1), pupil=.45, esc=1.0, brow=(6, -10, 0, .2), mouth='flat', mo=0),
    'eyeroll':   dict(lid=(.45, .45), tilt=(0, 0), lower=(0, 0), pupil=.45, esc=1.0, brow=(-4, -4, .3, .3), mouth='flat', mo=0, look=(0.2, -1)),
    'shock':     dict(lid=(0, 0), tilt=(0, 0), lower=(0, 0), pupil=.22, esc=1.28, brow=(-16, -16, .6, .6), mouth='scream', mo=1.0),
    'panic':     dict(lid=(0, 0), tilt=(0, 0), lower=(0, 0), pupil=.26, esc=1.2, brow=(-22, -22, .5, .5), mouth='wavy', mo=.7),
    'awkward':   dict(lid=(.1, .1), tilt=(0, 0), lower=(0, 0), pupil=.3, esc=1.1, brow=(-20, -20, .45, .45), mouth='teeth', mo=.5),
    'judge':     dict(lid=(.5, .3), tilt=(-.2, .1), lower=(.15, 0), pupil=.42, esc=1.0, brow=(14, -18, -.05, .5), mouth='disgust', mo=.3),
    'determined':dict(lid=(.3, .3), tilt=(.4, .4), lower=(0, 0), pupil=.48, esc=1.0, brow=(22, 22, -.05, -.05), mouth='teeth', mo=.3),
    'victory':   dict(lid=(.4, .4), tilt=(-.2, .2), lower=(.3, .3), pupil=.5, esc=1.0, brow=(-16, -16, .5, .5), mouth='grin', mo=.8),
    'worried':   dict(lid=(.15, .15), tilt=(-.35, -.35), lower=(0, 0), pupil=.36, esc=1.05, brow=(-24, -24, .3, .3), mouth='frown', mo=.2),
    'terrified': dict(lid=(0, 0), tilt=(0, 0), lower=(0, 0), pupil=.2, esc=1.3, brow=(-26, -26, .7, .7), mouth='scream', mo=.8),
    'dizzy':     dict(lid=(.3, .3), tilt=(0, 0), lower=(0, 0), pupil=.4, esc=1.0, brow=(0, 0, .1, .1), mouth='wavy', mo=.3, spin=True),
    'defeated':  dict(lid=(.62, .62), tilt=(-.15, -.15), lower=(.12, .12), pupil=.42, esc=.95, brow=(-6, -6, -.12, -.12), mouth='flat', mo=0),
    'deadpan':   dict(lid=(.5, .5), tilt=(0, 0), lower=(0, 0), pupil=.45, esc=1.0, brow=(0, 0, 0, 0), mouth='flat', mo=0),
    'strain':    dict(lid=(.7, .7), tilt=(.5, .5), lower=(.3, .3), pupil=.4, esc=.95, brow=(24, 24, -.1, -.1), mouth='teeth', mo=.6),
}

def expr_blend(a, b, u):
    A, B = EXPR[a], EXPR[b]
    out = {}
    for k in A:
        va, vb = A[k], B.get(k, A[k])
        if isinstance(va, tuple):
            out[k] = tuple(lerp(x, y, u) for x, y in zip(va, vb))
        elif isinstance(va, (int, float)) and not isinstance(va, bool):
            out[k] = lerp(va, vb, u)
        else:
            out[k] = va if u < .5 else vb
    for k in B:
        if k not in out:
            out[k] = B[k]
    return out

def hero_sprite(s, f=1, t=0.0, ex='neutral', look=(0, 0), talk=0.0, sx=1.0, sy=1.0,
                tail_angle=0.0, tail_curl=0.0, tail_wave=1.0, tail_speed=9.0, tail_len=2.7,
                blink=False, pal=HERO_PAL, droop=0.0, outline=None):
    """Return RGBA sprite of the swimmer with the head centre at sprite centre.
    f: facing (+1 right, -1 left). ex: expression name or dict. talk: 0..1 mouth openness override."""
    if isinstance(ex, str):
        ex = EXPR[ex]
    P = dict(pal)
    if outline:
        P['o'] = outline
    a = s * sx
    b = s * .80 * sy
    L = s * tail_len
    size = int((a + L + 6) * 2 + 8)
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = cy = size / 2
    # ---- tail -----------------------------------------------------------
    base_ang = (math.pi if f > 0 else 0.0) + (tail_angle * (1 if f > 0 else -1))
    n = max(int(L / 1.2), 10)
    pts = []
    x, y = cx - f * a * 0.86, cy + b * 0.05
    ang = base_ang
    for i in range(n):
        u = i / (n - 1)
        wav = tail_wave * 0.9 * math.sin(t * tail_speed - u * 7.5) * (0.15 + u) * 0.35
        curl_now = tail_curl * (1 if f > 0 else -1)
        a_i = base_ang + curl_now * u + wav + droop * u * (1 if f > 0 else -1)
        x += math.cos(a_i) * L / n
        y += math.sin(a_i) * L / n
        pts.append((x, y, u))
    def tr(u):
        return max(s * 0.24 * (1 - u) ** 1.25 + (0.6 if u < .97 else 0.4), 0.55)
    for (x, y, u) in pts:
        disc(d, x, y, tr(u) + 1, P['o'])
    for (x, y, u) in pts:
        disc(d, x, y, tr(u), P['shade'])
    for (x, y, u) in pts:
        if tr(u) > 1.4:
            disc(d, x, y - tr(u) * .3, tr(u) * .55, P['base'])
    # midpiece collar
    mx, my, _ = pts[min(2, len(pts) - 1)]
    # ---- head -----------------------------------------------------------
    ell(d, cx, cy, a + 1, b + 1, P['o'])
    ell(d, cx, cy, a, b, P['shade'])
    ell(d, cx + f * a * .05, cy - b * .1, a * .93, b * .86, P['base'])
    # shade crescent lower back
    ell(d, cx - f * a * .55, cy + b * .55, a * .35, b * .22, P['shade'])
    ell(d, cx - f * a * .7, cy + b * .42, a * .14, b * .18, mixc(P['shade'], P['shade2'], .4))
    # highlight
    ell(d, cx - f * a * .38, cy - b * .55, a * .2, b * .1, P['hi'])
    arr = np.array(img)
    # ---- eyes -----------------------------------------------------------
    esc = ex.get('esc', 1.0)
    erx, ery = s * .3 * esc, s * .37 * esc * (sy ** .5)
    ex_off = s * .19 * f
    eyes = [(cx + ex_off - s * .33, cy - b * .18), (cx + ex_off + s * .33, cy - b * .18)]
    lk = ex.get('look', look) if look == (0, 0) else look
    lids = ex['lid']
    if blink:
        lids = (1, 1)
    for k, (exx, eyy) in enumerate(eyes):
        tilt = ex['tilt'][k] * (1 if k == 1 else -1)  # mirror
        lid = clamp(lids[k], 0, 1)
        if lid >= .97:
            # closed eye: curved line
            d2 = None
            ww = int(erx)
            for xx_ in range(-ww, ww + 1):
                yy_ = int(round(eyy + abs(xx_) * .25 - ery * .05 + (0 if ex.get('mouth') != 'o' else 0)))
                if 0 <= yy_ < arr.shape[0]:
                    arr[yy_, int(round(exx + xx_))] = P['o'] + (255,)
            continue
        draw_eye(arr, exx, eyy, erx, ery, look=lk, lid=lid, lid_tilt=tilt, pupil=ex['pupil'],
                 skin=P['base'], outline=P['o'], lower=ex['lower'][k])
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # ---- brows ----------------------------------------------------------
    bl = ex['brow']
    if s >= 7:
        for k, (exx, eyy) in enumerate(eyes):
            angd = bl[k] * (1 if k == 0 else -1)
            raise_ = bl[2 + k]
            by = eyy - ery - s * .1 - raise_ * s * .28
            hw = erx * 1.0
            dy = math.tan(math.radians(angd)) * hw
            wdt = 2 if s >= 12 else 1
            d.line([(round(exx - hw), round(by - dy)), (round(exx + hw), round(by + dy))], fill=P['brow'], width=wdt)
    # ---- mouth ----------------------------------------------------------
    mx, my = cx + f * s * .2, cy + b * .5
    mw = s * .3
    shape = ex['mouth']
    mo = ex['mo'] if talk <= 0.01 else max(ex['mo'] * .4, talk)
    o = P['o']
    if talk > 0.05 and shape in ('smile', 'flat', 'smirk', 'frown', 'wavy', 'disgust', 'teeth', 'tongue'):
        shape = shape + '_talk'
    if shape == 'smile':
        d.arc([round(mx - mw), round(my - mw * .7), round(mx + mw), round(my + mw * .45)], 20, 160, fill=o, width=1 if s < 16 else 2)
    elif shape in ('grin', 'open', 'scream', 'o') or shape.endswith('_talk'):
        base = shape.replace('_talk', '')
        if base == 'o':
            rw, rh = mw * .45, mw * (.35 + .5 * mo)
        elif base == 'scream':
            rw, rh = mw * .85, mw * (.6 + .9 * mo)
        elif base == 'grin':
            rw, rh = mw * 1.0, mw * (.35 + .5 * mo)
        else:
            rw, rh = mw * (.65 + .2 * mo), mw * (.15 + .9 * mo)
        if base == 'smirk':
            rw *= .8
        if base == 'disgust':
            rw *= .7
        rh = max(rh, 1.2)
        if base == 'grin':
            d.chord([round(mx - rw), round(my - rh), round(mx + rw), round(my + rh)], 0, 180, fill=P['mouth'], outline=o)
            d.rectangle([round(mx - rw * .7), round(my), round(mx + rw * .7), round(my + max(rh * .25, 1))], fill=P['teeth'])
        else:
            ell(d, mx, my + rh * .2, rw, rh, P['mouth'], outline=o)
            if rh > 3:
                ell(d, mx, my + rh * .7, rw * .55, rh * .3, P['tongue'])
            if base in ('teeth',):
                d.rectangle([round(mx - rw * .8), round(my + rh * .2 - rh * .6), round(mx + rw * .8), round(my + rh * .2 - rh * .25)], fill=P['teeth'])
    elif shape == 'smirk':
        d.line([(round(mx - mw * .8), round(my + 1)), (round(mx + mw * .3), round(my + 1)), (round(mx + mw * .95), round(my - mw * .45))], fill=o, width=1 if s < 16 else 2)
    elif shape == 'flat':
        d.line([(round(mx - mw * .7), round(my)), (round(mx + mw * .7), round(my))], fill=o, width=1 if s < 16 else 2)
    elif shape == 'frown':
        d.arc([round(mx - mw * .8), round(my), round(mx + mw * .8), round(my + mw * 1.1)], 200, 340, fill=o, width=1 if s < 16 else 2)
    elif shape == 'wavy':
        pts_ = []
        for i in range(9):
            u = i / 8
            pts_.append((round(mx - mw + 2 * mw * u), round(my + math.sin(u * 4 * math.pi) * max(mw * .18, 1))))
        d.line(pts_, fill=o, width=1 if s < 16 else 2)
    elif shape == 'teeth':
        rw, rh = mw * 1.0, mw * (.3 + .3 * mo)
        d.rectangle([round(mx - rw), round(my - rh), round(mx + rw), round(my + rh)], fill=P['teeth'], outline=o)
        d.line([(round(mx - rw), round(my)), (round(mx + rw), round(my))], fill=o)
        for k in range(-2, 3):
            d.line([(round(mx + k * rw / 2.5), round(my - rh)), (round(mx + k * rw / 2.5), round(my + rh))], fill=o)
    elif shape == 'disgust':
        d.line([(round(mx - mw * .9), round(my + mw * .2)), (round(mx - mw * .2), round(my - mw * .15)), (round(mx + mw * .4), round(my + mw * .15)), (round(mx + mw * .9), round(my - mw * .1))], fill=o, width=1 if s < 16 else 2)
    elif shape == 'tongue':
        d.line([(round(mx - mw * .7), round(my)), (round(mx + mw * .7), round(my))], fill=o, width=1 if s < 16 else 2)
        ell(d, mx + mw * .2, my + mw * .35, mw * .3, mw * .35, P['tongue'], outline=o)
    return img

def hero_mouth_from_env(env_val, gate=0.08):
    return clamp((env_val - gate) * 2.6)

# --------------------------------------------------------------------------
# DUST MITE  (Dermatophagoides-inspired; 8 legs, setae, gnathosoma)
# --------------------------------------------------------------------------
MITE_PAL = dict(o=(42, 26, 36), d=(122, 82, 70), b=(200, 181, 154), l=(226, 210, 184), hi=(244, 232, 210),
                rim=(234, 194, 124), leg=(176, 150, 120), legd=(118, 86, 72), seta=(90, 62, 54),
                eye=(255, 250, 236), pupil=(30, 18, 24), mouth=(70, 30, 40))

MEXPR = {
    'menace':  dict(lid=(.35, .35), tilt=(.55, .55), pupil=.35, brow=(28, 28), mouth='grit', mo=.5),
    'angry':   dict(lid=(.4, .4), tilt=(.7, .7), pupil=.4, brow=(34, 34), mouth='grit', mo=.8),
    'chew':    dict(lid=(.3, .3), tilt=(0, 0), pupil=.45, brow=(0, 0), mouth='chew', mo=.5),
    'blank':   dict(lid=(.25, .25), tilt=(0, 0), pupil=.28, brow=(-4, -4), mouth='flat', mo=0),
    'hurt':    dict(lid=(.35, .1), tilt=(.2, -.2), pupil=.3, brow=(-14, 18), mouth='o', mo=.4),
    'scared':  dict(lid=(0, 0), tilt=(0, 0), pupil=.2, brow=(-26, -26), mouth='o', mo=.9),
    'confused':dict(lid=(.1, .45), tilt=(0, .2), pupil=.32, brow=(-18, 14), mouth='wavy', mo=.2),
    'annoyed': dict(lid=(.55, .55), tilt=(.3, .3), pupil=.4, brow=(20, 20), mouth='flat', mo=0),
    'dizzy':   dict(lid=(.3, .3), tilt=(0, 0), pupil=.3, brow=(0, 0), mouth='wavy', mo=.2),
}

def mite_sprite(S, f=1, t=0.0, walk=0.0, ex='menace', look=(0, 0), legs_spread=1.0, body_bob=True,
                lean=0.0, pal=MITE_PAL, blink=False, legs_up=0.0, talk=0.0, rim=True, shadow_only=False):
    """3/4 top view mite, facing f. S = body half-length (px). walk = gait phase (radians).
    Returns RGBA sprite centred on body centre."""
    if isinstance(ex, str):
        ex = MEXPR[ex]
    P = dict(pal)
    if shadow_only:
        for k in P:
            P[k] = (14, 10, 16)
    a, b = S, S * .78
    pad = int(S * 2.6)
    size = int(2 * pad)
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = size / 2, size / 2 + S * .1
    bob = math.sin(walk * 2) * S * .03 if body_bob else 0
    cy += bob
    lw = max(int(S * .13), 2)
    # leg anchors along the body side: 4 per side; far side (top) and near side (bottom)
    anchors = [-.55, -.25, .25, .55]
    thetas = [38, 72, 112, 148]
    def leg(side, k, front_layer):
        th = math.radians(thetas[k])
        dx_, dy_ = math.cos(th) * f, side * math.sin(th) * .55
        ax = cx + f * a * math.cos(th) * .72
        ay = cy + (b * .42 if side > 0 else -b * .3)
        phase = walk + k * math.pi / 2 + (math.pi if side < 0 else 0)
        stride = math.sin(phase) * S * .22 * f
        lift = max(0, math.cos(phase)) * S * .14
        sp = legs_spread
        l1, l2, l3 = S * .46 * sp, S * .46 * sp, S * .26 * sp
        knee = (ax + dx_ * l1 * 1.15 + stride * .5, ay + dy_ * l1 - S * (.08 if side > 0 else .42) - lift - legs_up * S * .4)
        foot = (ax + dx_ * (l1 + l2) * 1.1 + stride, ay + dy_ * (l1 + l2) + S * (.42 if side > 0 else .12) - lift - legs_up * S * .9)
        tip = (foot[0] + dx_ * l3 * .7, foot[1] + S * .16 - legs_up * S * .3)
        col = P['leg'] if front_layer else P['legd']
        thick_line(d, [(ax, ay), knee], lw, col, P['o'])
        thick_line(d, [knee, foot], max(lw - 1, 2), col, P['o'])
        thick_line(d, [foot, tip], max(lw - 2, 1), col, P['o'])
        for (jx, jy) in (knee, foot):
            disc(d, jx, jy, max(lw * .55, 1), mixc(col, P['hi'], .3) if front_layer else col)
            sl = S * .17
            d.line([(round(jx), round(jy)), (round(jx + dx_ * sl), round(jy - sl))], fill=P['seta'], width=1)
        disc(d, tip[0], tip[1], max(lw * .45, 1), P['o'])
        return tip
    # far legs behind body
    for k in range(4):
        leg(-1, k, False)
    # long posterior setae (behind)
    for i, sang in enumerate((-.35, .1, .5)):
        bx, by = cx - f * a * .9, cy + b * (i - 1) * .3
        L = S * (1.15 if i != 1 else .9)
        ang = (math.pi if f > 0 else 0) + sang * (1 if f > 0 else -1)
        wob = math.sin(t * 3 + i) * .08
        pts = [(bx, by), (bx + math.cos(ang + wob) * L * .5, by + math.sin(ang + wob) * L * .5 - S * .05),
               (bx + math.cos(ang + wob * 2) * L, by + math.sin(ang + wob * 2) * L + S * .1)]
        d.line([(round(x), round(y)) for x, y in pts], fill=P['seta'], width=max(1, lw // 2))
    # gnathosoma (mouthparts) in front
    gx, gy = cx + f * a * 1.0, cy + b * .18
    ell(d, gx, gy, S * .26 + 1, S * .2 + 1, P['o'])
    ell(d, gx, gy, S * .26, S * .2, P['d'])
    chew = math.sin(t * 22) if ex.get('mouth') == 'chew' else 0
    for sd in (-1, 1):
        px_ = gx + f * S * .22
        py_ = gy + sd * S * (.1 + .04 * chew)
        ell(d, px_, py_, S * .12 + 1, S * .07 + 1, P['o'])
        ell(d, px_, py_, S * .12, S * .07, P['leg'])
    # body
    ell(d, cx, cy, a + 2, b + 2, P['o'])
    ell(d, cx, cy, a, b, P['d'])
    ell(d, cx + f * a * .04, cy - b * .12, a * .93, b * .82, P['b'])
    ell(d, cx + f * a * .1, cy - b * .3, a * .62, b * .45, P['l'])
    # cuticle striations (fine fingerprint-like grooves)
    for k in range(5):
        rr = .35 + k * .12
        d.arc([round(cx - a * rr * 1.4), round(cy - b * rr * .9 - b * .1), round(cx + a * rr * 1.4), round(cy + b * rr * 1.5)],
              200 if f > 0 else 200, 340, fill=mixc(P['b'], P['d'], .45), width=1)
    # dorsal shield hint (propodosoma division)
    d.arc([round(cx - a * .2), round(cy - b * .9), round(cx + a * 1.3 * 1), round(cy + b * .8)], 120, 240,
          fill=mixc(P['b'], P['d'], .5), width=1) if f > 0 else d.arc([round(cx - a * 1.3), round(cy - b * .9), round(cx + a * .2), round(cy + b * .8)], -60, 60, fill=mixc(P['b'], P['d'], .5), width=1)
    # highlight
    ell(d, cx + f * a * .15, cy - b * .55, a * .28, b * .1, P['hi'])
    # rim light
    if rim and not shadow_only:
        d.arc([round(cx - a), round(cy - b), round(cx + a), round(cy + b)], 200, 330, fill=P['rim'], width=1)
    # short body bristles all around
    rnd = random.Random(7)
    for i in range(22):
        ang = i / 22 * 6.28 + .1
        bx, by = cx + math.cos(ang) * a, cy + math.sin(ang) * b
        L = S * (.12 + .1 * rnd.random())
        wob = math.sin(t * 5 + i) * .15
        ex_, ey_ = bx + math.cos(ang + wob) * L, by + math.sin(ang + wob) * L
        d.line([(round(bx), round(by)), (round(ex_), round(ey_))], fill=P['seta'], width=1)
    # near legs in front of body
    for k in range(4):
        leg(1, k, True)
    arr = np.array(img)
    # cartoon eyes (fictional character design)
    if not shadow_only or True:
        er = S * .17
        e_cx = cx + f * a * .55
        e_cy = cy - b * .28
        lids = ex['lid'] if not blink else (1, 1)
        for k, off in enumerate((-.32, .32)):
            exx = e_cx + off * S * .9 * (1 if f > 0 else 1)
            ecol = (255, 210, 120) if shadow_only else P['eye']
            if lids[k] >= .97:
                for xx_ in range(-int(er), int(er) + 1):
                    yy_ = int(round(e_cy + abs(xx_) * .2))
                    arr[yy_, int(round(exx + xx_))] = P['o'] + (255,)
                continue
            draw_eye(arr, exx, e_cy, er, er * 1.1, look=look, lid=lids[k], lid_tilt=ex['tilt'][k] * (-1 if k == 0 else 1),
                     pupil=ex['pupil'], skin=P['b'] if not shadow_only else (14, 10, 16), outline=P['o'],
                     white=ecol, pcol=P['pupil'] if not shadow_only else (120, 20, 20))
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img)
        # brows
        if not shadow_only:
            for k, off in enumerate((-.32, .32)):
                exx = e_cx + off * S * .9
                angd = ex['brow'][k] * (1 if k == 0 else -1)
                by = e_cy - er * 1.35
                hw = er * 1.1
                dy = math.tan(math.radians(angd)) * hw
                d.line([(round(exx - hw), round(by - dy)), (round(exx + hw), round(by + dy))], fill=P['o'], width=max(2, int(S * .05)))
        # mouth (on the gnathosoma front)
        if not shadow_only:
            mx, my = gx + f * S * .05, gy + S * .02
            m = ex['mouth']
            mo = max(ex['mo'], talk)
            if m == 'grit':
                rw, rh = S * .16, S * (.05 + .05 * mo)
                d.rectangle([round(mx - rw), round(my - rh), round(mx + rw), round(my + rh)], fill=(250, 244, 230), outline=P['o'])
                d.line([(round(mx - rw), round(my)), (round(mx + rw), round(my))], fill=P['o'])
            elif m == 'o':
                ell(d, mx, my, S * .07, S * (.05 + .08 * mo), P['mouth'], outline=P['o'])
            elif m == 'chew':
                hh = S * (.03 + .05 * abs(chew))
                ell(d, mx, my, S * .1, hh, P['mouth'], outline=P['o'])
            elif m == 'wavy':
                pts_ = [(round(mx - S * .14 + i * S * .035), round(my + math.sin(i * 1.6) * S * .025)) for i in range(9)]
                d.line(pts_, fill=P['o'], width=1)
            else:
                d.line([(round(mx - S * .12), round(my)), (round(mx + S * .12), round(my))], fill=P['o'], width=max(1, int(S * .04)))
    return img

# --------------------------------------------------------------------------
# FX
# --------------------------------------------------------------------------
def fx_question(d, x, y, s=1, col=(255, 255, 255), o=(30, 36, 54)):
    pat = ["0110", "1001", "0001", "0010", "0100", "0000", "0100"]
    for j, row in enumerate(pat):
        for i, ch in enumerate(row):
            if ch == '1':
                d.rectangle([x + i * s - 1, y + j * s - 1, x + i * s + s, y + j * s + s], fill=o)
    for j, row in enumerate(pat):
        for i, ch in enumerate(row):
            if ch == '1':
                d.rectangle([x + i * s, y + j * s, x + i * s + s - 1, y + j * s + s - 1], fill=col)

def fx_exclaim(d, x, y, s=1, col=(255, 220, 90), o=(30, 36, 54)):
    pat = ["1", "1", "1", "1", "0", "1"]
    for j, row in enumerate(pat):
        if row == '1':
            d.rectangle([x - 1, y + j * s - 1, x + s, y + j * s + s], fill=o)
    for j, row in enumerate(pat):
        if row == '1':
            d.rectangle([x, y + j * s, x + s - 1, y + j * s + s - 1], fill=col)

def fx_sweat(d, x, y, s=3, col=(150, 210, 245), o=(30, 36, 54)):
    d.polygon([(x, y - s * 1.6), (x - s, y), (x + s, y)], fill=o)
    disc(d, x, y + 1, s + .5, o)
    d.polygon([(x, y - s * 1.3), (x - s + 1, y), (x + s - 1, y)], fill=col)
    disc(d, x, y + 1, s - .5, col)
    d.point((round(x - s * .3), round(y)), fill=(255, 255, 255))

def fx_lines(d, x, y, r, n=6, L=6, col=(255, 255, 255), start=-2.6, spread=2.2, w=1):
    for i in range(n):
        a = start + spread * i / max(n - 1, 1)
        d.line([(round(x + math.cos(a) * r), round(y + math.sin(a) * r)),
                (round(x + math.cos(a) * (r + L)), round(y + math.sin(a) * (r + L)))], fill=col, width=w)

def fx_sparkle(d, x, y, r, col=(255, 244, 190)):
    r = int(r)
    d.line([(x - r, y), (x + r, y)], fill=col)
    d.line([(x, y - r), (x, y + r)], fill=col)
    if r > 2:
        d.point((x, y), fill=(255, 255, 255))

def fx_note(d, x, y, col=(255, 255, 255), o=(30, 36, 54)):
    for c, off in ((o, 1), (col, 0)):
        pass
    disc(d, x, y + 6, 2.5, o)
    d.line([(x + 2, y + 6), (x + 2, y - 2)], fill=o, width=3)
    disc(d, x, y + 6, 1.5, col)
    d.line([(x + 2, y + 5), (x + 2, y - 1)], fill=col, width=1)
    d.line([(x + 2, y - 1), (x + 5, y + 1)], fill=col, width=1)

def fx_dots(d, x, y, n, col=(255, 255, 255), o=(30, 36, 54)):
    for i in range(n):
        d.rectangle([x + i * 6 - 1, y - 1, x + i * 6 + 3, y + 3], fill=o)
        d.rectangle([x + i * 6, y, x + i * 6 + 2, y + 2], fill=col)

def fx_bubble(d, x, y, w, h, fill=(250, 250, 250), o=(30, 36, 54), tail=(0, 1)):
    d.rounded_rectangle([x - w // 2 - 1, y - h // 2 - 1, x + w // 2 + 1, y + h // 2 + 1], radius=4, fill=o)
    d.rounded_rectangle([x - w // 2, y - h // 2, x + w // 2, y + h // 2], radius=3, fill=fill)
    tx = x + tail[0] * w * .25
    d.polygon([(tx - 3, y + h // 2 - 1), (tx + 3, y + h // 2 - 1), (tx - 2 * tail[0] + 2, y + h // 2 + 6)], fill=fill, outline=None)

def fx_steam(d, x, y, t, col=(240, 240, 240)):
    for i in range(3):
        u = (t * 2 + i / 3) % 1
        disc(d, x + math.sin(u * 6 + i) * 2, y - u * 14, 1.5 + u * 2.5, col)

class Particles:
    """Deterministic particle field: positions computed analytically from time."""
    def __init__(self, n, seed, area, vel=(0, 0), jitter=4, size=(1, 2), cols=((255, 255, 255),), life=None, twinkle=False):
        rnd = random.Random(seed)
        self.p = []
        x0, y0, x1, y1 = area
        for i in range(n):
            self.p.append(dict(x=rnd.uniform(x0, x1), y=rnd.uniform(y0, y1), ph=rnd.random() * 6.28,
                               sp=rnd.uniform(.5, 1.5), s=rnd.randint(size[0], size[1]), c=cols[i % len(cols)]))
        self.area, self.vel, self.jit, self.tw = area, vel, jitter, twinkle

    def draw(self, d, t, ox=0, oy=0, vel=None, wrap=True, speedmul=1.0):
        vx, vy = vel or self.vel
        x0, y0, x1, y1 = self.area
        for p in self.p:
            x = p['x'] + vx * t * p['sp'] * speedmul + math.sin(t * 1.3 + p['ph']) * self.jit - ox
            y = p['y'] + vy * t * p['sp'] * speedmul + math.cos(t * 1.1 + p['ph']) * self.jit - oy
            if wrap:
                x = x0 + (x - x0) % (x1 - x0)
                y = y0 + (y - y0) % (y1 - y0)
            if self.tw and math.sin(t * 6 + p['ph'] * 3) < -.6:
                continue
            s = p['s']
            if s <= 1:
                d.point((round(x), round(y)), fill=p['c'])
            else:
                d.rectangle([round(x), round(y), round(x) + s - 1, round(y) + s - 1], fill=p['c'])
