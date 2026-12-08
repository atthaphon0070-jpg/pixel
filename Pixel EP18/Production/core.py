"""BioPixel 4.2 core: palettes, ordered dithering, pixel text, hero sprite."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 360, 640          # virtual pixel canvas
SCALE = 3                # integer upscale -> 1080 x 1920
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def hx(s):
    s = s.lstrip('#')
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def mix(c1, c2, f):
    return tuple(int(round(a + (b - a) * f)) for a, b in zip(c1, c2))


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x ** 3


def seg(t, a, b):
    return clamp((t - a) / (b - a))


# ---------------------------------------------------------------- palettes
PAL_A = [hx(c) for c in ["#0A1228", "#101C38", "#1A3557", "#285779", "#3F86AA", "#60B8DA", "#A3D9EE", "#E8F6FF"]]
PAL_B = [hx(c) for c in ["#0C0820", "#180F35", "#2C1D5A", "#573691", "#7E47B8", "#A75BE2", "#3BA7A0", "#62F5DA", "#C6FFF4"]]
PAL_C = [hx(c) for c in ["#121326", "#222440", "#3A2C5A", "#6B2A52", "#B33359", "#FF7848", "#FFC875", "#FFE9B8"]]
PAL_D = [hx(c) for c in ["#16263A", "#253B50", "#3E5A72", "#4A6E86", "#70A4BC", "#95C2D4", "#B6DFEB", "#DCEFF6", "#F2F8FF"]]
PAL_E = [hx(c) for c in ["#1E1330", "#38264F", "#5A3D73", "#9172B5", "#C89A4A", "#F3C65D", "#FFE08A", "#FFF2B8"]]
PAL_FIELD = PAL_D + [hx(c) for c in ["#E9DDB0", "#CDB98A", "#9C8A62", "#6B5E48"]]
PAL_LAB = PAL_D + [hx(c) for c in ["#5E9DB5", "#3C7690", "#7C8CD8", "#525FA8", "#D9A988", "#A8765E", "#FFFFFF", "#2B3140"]]

# hero colours (never dithered: drawn after quantisation)
PEARL = hx("#E8F6FF"); WHITE = (255, 255, 255); SHADE = hx("#A9BED3"); SHADE2 = hx("#7B93B0")
OUTL = hx("#1B2338"); PUPIL = hx("#0E1222"); MOUTH = hx("#3A1530"); TONGUE = hx("#D25A6E")
SWEAT = hx("#8FE3FF"); BLUSH = hx("#F2A6B8")

BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) / 16.0
BAYER = np.tile(BAYER4, (H // 4, W // 4))


def quantize(img, pal, spread=34.0):
    """Ordered-dither an RGB image (PIL or array) to palette -> PIL image."""
    a = np.asarray(img, np.float32)[:, :, :3]
    hh, ww = a.shape[:2]
    b = BAYER[:hh, :ww] if (hh, ww) == (H, W) else np.tile(BAYER4, (hh // 4 + 1, ww // 4 + 1))[:hh, :ww]
    d = a + ((b - 0.5) * spread)[:, :, None]
    p = np.asarray(pal, np.float32)
    # luminance-weighted distance
    wts = np.array([0.30, 0.59, 0.11], np.float32) * 3
    dist = (((d[:, :, None, :] - p[None, None]) ** 2) * wts).sum(-1)
    idx = dist.argmin(-1)
    return Image.fromarray(p[idx].astype(np.uint8))


def vgrad(cols, h=H, w=W):
    """Smooth vertical gradient through list of (pos, colour)."""
    ys = np.linspace(0, 1, h)
    out = np.zeros((h, w, 3), np.float32)
    pos = [p for p, _ in cols]
    for ch in range(3):
        out[:, :, ch] = np.interp(ys, pos, [c[ch] for _, c in cols])[:, None]
    return out


def radial(cx, cy, r, col, strength=1.0, h=H, w=W):
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    f = np.clip(1 - d, 0, 1) ** 1.6 * strength
    return f[:, :, None] * np.array(col, np.float32)[None, None]


def add_glow(arr, cx, cy, r, col, strength=1.0):
    arr += radial(cx, cy, r, col, strength)
    return arr


_font_cache = {}


def font(size):
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(FONT_BOLD, size)
    return _font_cache[size]


def pixel_text(img, text, xy, size, col, shadow=(16, 18, 34), anchor="mm", outline=True):
    """Crisp (non-antialiased) text at native pixel resolution."""
    d = ImageDraw.Draw(img)
    d.fontmode = "1"
    f = font(size)
    x, y = xy
    if outline:
        for ox, oy in [(-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, 1), (1, -1), (-1, -1), (0, 2), (1, 2), (-1, 2)]:
            d.text((x + ox, y + oy), text, font=f, fill=shadow, anchor=anchor)
    d.text((x, y), text, font=f, fill=col, anchor=anchor)


def disc(d, x, y, r, fill):
    if r < 0.75:
        d.point((round(x), round(y)), fill=fill)
    else:
        d.ellipse([round(x - r), round(y - r), round(x + r), round(y + r)], fill=fill)


# ---------------------------------------------------------------- hero sprite
EXPR = {
    #            pupil  lid  lowlid  brow(lift, tilt)  mouth
    "relaxed":   (0.55, 0.30, 0.0, (0.05, 0.0), "smirk"),
    "smug":      (0.52, 0.38, 0.0, (0.10, -0.15), "smirk"),
    "curious":   (0.55, 0.0, 0.0, (0.25, 0.10), "o"),
    "confused":  (0.50, 0.10, 0.0, (0.20, 0.35), "wavy"),
    "terror":    (0.26, 0.0, 0.0, (0.45, 0.45), "open"),
    "panic":     (0.30, 0.0, 0.0, (0.40, 0.45), "open"),
    "suspicious": (0.48, 0.42, 0.18, (-0.05, -0.20), "flat"),
    "surprise":  (0.38, 0.0, 0.0, (0.55, 0.0), "o"),
    "resigned":  (0.42, 0.52, 0.0, (0.05, 0.30), "flat"),
    "amazed":    (0.64, 0.0, 0.0, (0.40, 0.10), "grin"),
    "disbelief": (0.34, 0.0, 0.0, (0.45, 0.50), "open"),
    "pleading":  (0.68, 0.0, 0.0, (0.35, 0.50), "open"),
    "neutral":   (0.52, 0.0, 0.0, (0.10, 0.0), "smile"),
}


def swimmer(L, t=0.0, expr="neutral", mouth=0.0, tail_speed=1.0, tail_amp=1.0, blink=0.0,
             look=(0.0, 0.0), face=True, tint=None, sweat=False, tears=False, asym_brow=False,
             tail_freeze=None, sparkle=False):
    """Return (RGBA image facing right, (head_cx, head_cy)) for a sperm sprite with head length L px."""
    L = max(8, int(L))
    tail_len = 2.5 * L
    pad = 6
    Wd = int(L * 0.55 + tail_len + L * 0.6 + pad * 2)
    Hd = int(L * 1.7 + pad * 2)
    hxc = Wd - int(L * 0.55) - pad
    hyc = Hd // 2
    a, b = L * 0.5, L * 0.41
    ow = max(1, round(L / 34))
    pearl = PEARL if tint is None else tint
    img = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # ---- tail (behind head)
    phase = (t * 10.0 * tail_speed) if tail_freeze is None else tail_freeze
    pts = []
    n = int(tail_len * 1.3)
    neck = hxc - a + 1
    for i in range(n + 1):
        s = i / n
        x = neck - s * tail_len
        amp = 0.26 * L * tail_amp * (s ** 0.9)
        y = hyc + amp * math.sin(2 * math.pi * (s * tail_len / (1.15 * L)) - phase)
        r = (0.15 * L if s < 0.10 else 0.10 * L * (1 - s) + 0.45)
        pts.append((x, y, r))
    for x, y, r in pts:
        disc(d, x, y, r + ow, OUTL + (255,))
    for x, y, r in pts:
        if r >= 1.0:
            disc(d, x, y, r, (SHADE if r < 0.11 * L else pearl) + (255,))
    for x, y, r in pts[: int(n * 0.6)]:
        if r > 1.6:
            disc(d, x, y - r * 0.35, max(0.5, r * 0.35), pearl + (255,))

    # ---- head (numpy shading)
    yy, xx = np.mgrid[0:Hd, 0:Wd].astype(np.float32)
    nx, ny = (xx - hxc) / a, (yy - hyc) / b
    # slightly egg shaped: narrower at back
    nxe = np.where(nx < 0, nx * 1.08, nx)
    r2 = nxe ** 2 + ny ** 2
    inside = r2 <= 1.0
    inner = ((xx - hxc) / (a - ow)) ** 2 * np.where(nx < 0, 1.08 ** 2, 1) + ((yy - hyc) / (b - ow)) ** 2 <= 1.0
    arr = np.array(img)
    v = ny * 0.85 - nx * 0.30
    bay = np.tile(BAYER4, (Hd // 4 + 1, Wd // 4 + 1))[:Hd, :Wd]
    col = np.zeros((Hd, Wd, 3), np.float32) + np.array(pearl)
    sh = v + (bay - 0.5) * 0.28 > 0.30
    sh2 = v + (bay - 0.5) * 0.22 > 0.78
    col[sh] = SHADE
    col[sh2] = SHADE2
    hl = ((nx - 0.10) / 0.36) ** 2 + ((ny + 0.50) / 0.17) ** 2 < 1
    col[hl] = WHITE
    rim = (nx > 0.55) & (ny < -0.1) & inner & (r2 > 0.80)
    col[rim] = WHITE
    m = inner
    arr[m, :3] = col[m].astype(np.uint8)
    arr[m, 3] = 255
    edge = inside & ~inner
    arr[edge] = OUTL + (255,)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)

    if face:
        pup, lid, lowlid, (blift, btilt), mshape = EXPR.get(expr, EXPR["neutral"])
        lid = max(lid, blink)
        eyes = [(hxc + 0.08 * L, hyc - 0.07 * L, 0.175 * L, 1), (hxc + 0.33 * L, hyc - 0.09 * L, 0.145 * L, -1)]
        lw = max(1, round(L / 26))
        for k, (ex, ey, er, side) in enumerate(eyes):
            er = max(1.6, er)
            # sclera + outline
            disc(d, ex, ey, er + lw, OUTL + (255,))
            disc(d, ex, ey, er, WHITE + (255,))
            # pupil
            pr = max(0.8, er * pup)
            px = ex + look[0] * (er - pr) * 0.9
            py = ey + look[1] * (er - pr) * 0.9
            disc(d, px, py, pr, PUPIL + (255,))
            if er >= 3:
                disc(d, px - pr * 0.35, py - pr * 0.4, max(0.5, pr * 0.32), WHITE + (255,))
                if sparkle or pup > 0.6:
                    disc(d, px + pr * 0.35, py + pr * 0.35, max(0.5, pr * 0.16), WHITE + (255,))
            # lids
            if lid > 0.02:
                top = ey - er - lw
                bot = ey - er + 2 * er * lid
                d.rectangle([ex - er - lw, top, ex + er + lw, bot], fill=pearl + (255,))
                d.line([ex - er, bot, ex + er, bot], fill=OUTL + (255,), width=lw)
            if lowlid > 0.02:
                top = ey + er - 2 * er * lowlid
                d.rectangle([ex - er - lw, top, ex + er + lw, ey + er + lw], fill=pearl + (255,))
                d.line([ex - er, top, ex + er, top], fill=OUTL + (255,), width=lw)
            # brows: inner end is toward the other eye (k==0 -> right end inner)
            if L >= 14:
                lift = blift
                tilt = btilt
                if asym_brow and k == 1:
                    lift, tilt = blift + 0.35, -0.2
                by = ey - er * (1.45 + lift)
                inner_dy = -tilt * er * 0.8
                if k == 0:
                    p1, p2 = (ex - er * 0.9, by), (ex + er * 0.8, by + inner_dy)
                else:
                    p1, p2 = (ex - er * 0.8, by + inner_dy), (ex + er * 0.9, by)
                d.line([p1, p2], fill=OUTL + (255,), width=max(1, round(L / 18)))
        # mouth
        mx, my = hxc + 0.24 * L, hyc + 0.21 * L
        mw = 0.11 * L
        if mshape in ("open",) or mouth > 0.12:
            mo = max(mouth, 0.55 if mshape == "open" else mouth)
            w2 = mw * (0.9 + 0.5 * mo)
            h2 = 0.03 * L + 0.17 * L * mo
            bbox = [mx - w2, my - h2 * 0.5, mx + w2, my + h2 * 1.1]
            d.ellipse([bbox[0] - lw, bbox[1] - lw, bbox[2] + lw, bbox[3] + lw], fill=OUTL + (255,))
            d.ellipse(bbox, fill=MOUTH + (255,))
            if h2 > 3:
                d.ellipse([mx - w2 * 0.6, my + h2 * 0.35, mx + w2 * 0.6, my + h2 * 1.05], fill=TONGUE + (255,))
                d.rectangle([mx - w2 * 0.55, my - h2 * 0.5 + 1, mx + w2 * 0.55, my - h2 * 0.5 + max(1, h2 * 0.14)], fill=WHITE + (255,))
        elif mshape == "o":
            r = max(1.2, 0.055 * L)
            disc(d, mx, my, r + lw, OUTL + (255,)); disc(d, mx, my, r, MOUTH + (255,))
        elif mshape == "grin":
            d.chord([mx - mw * 1.2, my - mw * 0.9, mx + mw * 1.2, my + mw * 0.9], 0, 180, fill=OUTL + (255,))
            d.chord([mx - mw * 1.2 + lw, my - mw * 0.9 + lw, mx + mw * 1.2 - lw, my + mw * 0.9 - lw], 0, 180, fill=MOUTH + (255,))
            if L > 30:
                d.ellipse([mx - mw * 0.6, my + mw * 0.3, mx + mw * 0.6, my + mw * 0.85], fill=TONGUE + (255,))
        elif mshape == "smirk":
            d.line([(mx - mw, my), (mx + mw * 0.3, my + mw * 0.25), (mx + mw, my - mw * 0.45)], fill=OUTL + (255,), width=lw)
        elif mshape == "smile":
            d.arc([mx - mw, my - mw * 0.8, mx + mw, my + mw * 0.6], 20, 160, fill=OUTL + (255,), width=lw)
        elif mshape == "flat":
            d.line([(mx - mw * 0.9, my + mw * 0.1), (mx + mw * 0.9, my - mw * 0.05)], fill=OUTL + (255,), width=lw)
        elif mshape == "wavy":
            pts = [(mx - mw + i * mw / 3, my + (mw * 0.22 if i % 2 else -mw * 0.22)) for i in range(7)]
            d.line(pts, fill=OUTL + (255,), width=lw)
        if L >= 40 and expr in ("amazed", "pleading", "relaxed", "smug"):
            disc(d, hxc + 0.05 * L, hyc + 0.14 * L, 0.05 * L, BLUSH + (255,))
        if sweat and L >= 18:
            for k, (sx, sy) in enumerate([(-0.15, -0.52), (-0.35, -0.42)]):
                cx, cy = hxc + sx * L, hyc + sy * L + (t * 40 + k * 7) % (0.25 * L)
                r = max(1, 0.05 * L)
                d.polygon([(cx, cy - 2.2 * r), (cx - r, cy), (cx + r, cy)], fill=SWEAT + (255,))
                disc(d, cx, cy, r, SWEAT + (255,))
        if tears and L >= 30:
            for ex, ey, er, side in eyes[:1]:
                yv = (t * 60) % (0.4 * L)
                disc(d, ex - er * 0.5, ey + er + yv, max(1, 0.035 * L), SWEAT + (255,))
                d.line([(ex - er * 0.6, ey + er * 0.7), (ex - er * 0.6, ey + er + yv)], fill=SWEAT + (255,), width=max(1, round(L / 40)))
    return img, (hxc, hyc)


def place(dst, sprite_and_anchor, x, y, angle=0.0, flip=False, sx=1.0, sy=1.0, alpha=1.0):
    """Paste sprite so its head centre lands at (x, y). angle in degrees (ccw)."""
    spr, (ax, ay) = sprite_and_anchor
    if flip:
        spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
        ax = spr.width - 1 - ax
    if sx != 1.0 or sy != 1.0:
        nw, nh = max(1, int(spr.width * sx)), max(1, int(spr.height * sy))
        ax, ay = ax * nw / spr.width, ay * nh / spr.height
        spr = spr.resize((nw, nh), Image.NEAREST)
    if angle:
        cx, cy = spr.width / 2, spr.height / 2
        r = spr.rotate(angle, resample=Image.NEAREST, expand=True)
        th = math.radians(angle)
        dx, dy = ax - cx, ay - cy
        rx = dx * math.cos(th) + dy * math.sin(th)
        ry = -dx * math.sin(th) + dy * math.cos(th)
        ax, ay = r.width / 2 + rx, r.height / 2 + ry
        spr = r
    if alpha < 1.0:
        a = np.array(spr)
        a[:, :, 3] = (a[:, :, 3] * clamp(alpha)).astype(np.uint8)
        # keep pixel crispness: threshold alpha with bayer for dissolve
        spr = Image.fromarray(a)
    dst.alpha_composite(spr, (int(round(x - ax)), int(round(y - ay)))) if dst.mode == "RGBA" else \
        dst.paste(spr, (int(round(x - ax)), int(round(y - ay))), spr)


def dissolve(spr_anchor, amount):
    """Pixel dissolve (ordered) instead of soft alpha: amount 0=visible,1=gone."""
    spr, anc = spr_anchor
    a = np.array(spr)
    hh, ww = a.shape[:2]
    b = np.tile(BAYER4, (hh // 4 + 1, ww // 4 + 1))[:hh, :ww]
    a[b < amount, 3] = 0
    return Image.fromarray(a), anc


class Particles:
    def __init__(self, n, seed, zmin=0.3, zmax=1.0, w=W, h=H):
        rng = np.random.default_rng(seed)
        self.x = rng.uniform(0, w, n); self.y = rng.uniform(0, h, n)
        self.z = rng.uniform(zmin, zmax, n); self.ph = rng.uniform(0, 6.28, n)
        self.k = rng.integers(0, 3, n); self.w, self.h = w, h

    def positions(self, t, camx=0.0, camy=0.0, vx=0.0, vy=-3.0, wob=3.0):
        x = (self.x + (vx * t - camx) * self.z + wob * np.sin(t * 0.8 + self.ph)) % (self.w + 20) - 10
        y = (self.y + (vy * t - camy) * self.z + wob * np.cos(t * 0.6 + self.ph)) % (self.h + 20) - 10
        return x, y
