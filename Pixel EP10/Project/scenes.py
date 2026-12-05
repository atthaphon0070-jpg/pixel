"""EP.10 - The Birth of Three Swimmers: shot-by-shot animation.

render_frame(t) -> (pixel_frame 540x960 float RGB, overlays list)
Timeline is driven by the measured narration (see timeline.py).
"""
import numpy as np
from PIL import Image
from scipy import ndimage
import core
from core import (W, H, XX, YY, hexc, lerp, smooth, seg, ease_io, ease_out, ease_in, blend, add,
                  glow, soft_disc, shaded_ellipse, tube_polyline, particles, grade, pixelate_quantize,
                  noise, blur, from_pil, NAVY, TEAL, CYAN, PEARL, PINK, BURG, SAPPHIRE, AMBER, ORCHID)
from characters import CHARS, EXPR, Track, draw_swimmer, mix_expr
import env
from timeline import VO, T

# --------------------------------------------------------------------------------------
# layers + mip sampling (prevents shimmering when zoomed out)
# --------------------------------------------------------------------------------------
_L = {}


class Mip:
    def __init__(self, im):
        self.levels = [im]
        for i in range(3):
            w, h = self.levels[-1].size
            self.levels.append(self.levels[-1].resize((max(1, w // 2), max(1, h // 2)), Image.LANCZOS))

    def view(self, cx, cy, zoom, ang=0.0, resample=Image.BILINEAR):
        f = 1
        lvl = 0
        while lvl < 3 and zoom * f * 2 <= 1.25:
            f *= 2
            lvl += 1
        im = core.affine_sample(self.levels[lvl], cx / f, cy / f, zoom * f, ang, resample=resample)
        arr = np.asarray(im, np.float32) / 255.0
        if arr.shape[2] == 4:
            return arr[..., :3], arr[..., 3]
        return arr, None


def layers():
    if not _L:
        an, am = env.build_anatomy_layer()
        _L['anat'] = Mip(an); _L['anat_meta'] = am
        cl = env.build_coil_layers()
        _L['coils'] = [Mip(c) for c in cl]
        sec, sm = env.build_section()
        sa = np.asarray(sec.convert('RGBA')).copy()
        yy, xx = np.mgrid[0:sa.shape[0], 0:sa.shape[1]]
        rr = np.hypot(xx - env.SEC_C, yy - env.SEC_C)
        sa[..., 3] = (np.clip((1180 - rr) / 120, 0, 1) * 255).astype(np.uint8)
        _L['sec'] = Mip(Image.fromarray(sa, 'RGBA')); _L['sec_meta'] = sm
        ep, em = env.build_epididymis()
        _L['epi'] = Mip(ep); _L['epi_meta'] = em
    return _L


def comp(dst, rgb, a, amount=1.0):
    if a is None:
        dst[:] = lerp(dst, rgb, amount)
    else:
        dst += (rgb - dst) * (a * amount)[..., None]


def beams(dst, t, color=CYAN, amount=0.10, ang=0.35, n=3, seed=3):
    r = np.random.default_rng(seed)
    c, s = np.cos(ang), np.sin(ang)
    proj = XX * c + YY * s
    for i in range(n):
        pos = r.uniform(-200, 900) + np.sin(t * 0.3 + i) * 40
        w = r.uniform(18, 60)
        b = np.exp(-((proj - pos) / w) ** 2) * (0.4 + 0.6 * (1 - YY / H))
        dst += np.asarray(color)[None, None, :] * (b * amount * r.uniform(0.5, 1))[..., None]


def gradient_bg(top, bottom, mid=None):
    k = (YY / H)[..., None]
    c = lerp(np.asarray(top), np.asarray(bottom), k)
    return c.astype(np.float32)


def post(img, levels=26, sat=1.05, contrast=1.04, vignette=0.38, lift=(0, 0, 0)):
    img = grade(img, lift=lift, sat=sat, contrast=contrast, vignette=vignette)
    return np.clip(pixelate_quantize(img, levels=levels, dither=0.9), 0, 1)


def label(ov, text, x, y, a=1.0, kind='label', color=(242, 245, 247), size=None, align='center'):
    if a <= 0.01:
        return
    ov.append(dict(kind=kind, text=text, x=float(x), y=float(y), a=float(np.clip(a, 0, 1)),
                   color=tuple(int(c) for c in color), size=size, align=align))


def fade_win(t, a, b, f=0.25):
    """1 inside [a,b] with fades."""
    return float(smooth((t - a) / f) * smooth((b - t) / f))


def c255(c):
    return tuple(int(v * 255) for v in c)


# --------------------------------------------------------------------------------------
# SHOT A - pearlescent microscopy opening (0 - 3.35)
# --------------------------------------------------------------------------------------
def micro_fluid(t, zoom=1.0, cx=0.0, cy=0.0):
    u = (XX - W / 2) / (2.6 * zoom) + 40 + cx + t * 5
    v = (YY - H / 2) / (2.6 * zoom) + 20 + cy + t * 2
    n1 = noise(u, v, 0)
    n2 = noise(u * 0.6 + 7 + t * 2, v * 0.6 - t * 1.6, 1)
    base = lerp(NAVY, TEAL, (n1 * 0.9)[..., None])
    film = 0.5 + 0.5 * np.cos(2 * np.pi * (n2[..., None] * 1.6 + np.array([0.0, 0.33, 0.67])))
    pearl = lerp(PEARL, film.astype(np.float32), 0.35)
    caust = smooth(1 - np.abs(n1 - 0.5) * 3.2) ** 2
    caust2 = smooth(1 - np.abs(n2 - 0.55) * 4) ** 2
    sheen = smooth((n2 - 0.35) * 2.5)
    img = base * 0.85 + pearl * (0.22 * caust + 0.16 * caust2 + 0.22 * sheen)[..., None]
    img += CYAN * (0.05 * n2)[..., None]
    return img


GEN_SW = None


def generic_swimmers(img, t, zoom=1.0, n=16, seed=5, alpha=1.0):
    r = np.random.default_rng(seed)
    for i in range(n):
        x0, y0 = r.uniform(20, W - 20), r.uniform(60, H - 120)
        ang = r.uniform(-np.pi, np.pi)
        sp = r.uniform(10, 22)
        x = x0 + np.cos(ang) * sp * t
        y = y0 + np.sin(ang) * sp * t
        x = (x - W / 2) * zoom + W / 2
        y = (y - H / 2) * zoom + H / 2
        if not (-40 < x < W + 40 and -40 < y < H + 40):
            continue
        S = r.uniform(4.5, 8) * zoom
        draw_swimmer(img, 'generic', x, y, S, ang=ang, yaw=1.0, face=False, tail_t=t * 2.2 + r.random(),
                     tail_amp=0.2, shadow=0.15, rim_amt=0.4)


def shot_micro(t, ov):
    # continuous slow push (never slow motion), then crash zoom from 3.0 s
    crash = ease_in(seg(t, 2.85, 3.9))
    zoom = (1.0 + 0.06 * t) * (1 + 14 * crash)
    img = micro_fluid(t, zoom)
    if crash > 0:  # radial zoom streaks
        acc = img.copy()
        for k in range(1, 5):
            z2 = zoom * (1 - 0.06 * k * crash)
            acc += micro_fluid(t, z2)
        img = acc / 5
    # microscope field of view
    d = np.hypot((XX - W / 2) / (W * 0.62), (YY - H * 0.47) / (H * 0.45))
    img *= (1 - 0.55 * smooth((d - 0.82) * 4))[..., None]
    img = post(img, vignette=0.2)
    if crash < 0.6:
        generic_swimmers(img, t, zoom=1 + 0.06 * t + 3 * crash)
    # out-of-focus pearl bokeh (foreground)
    r = np.random.default_rng(11)
    for i in range(7):
        x = r.uniform(0, W) + np.sin(t * 0.6 + i) * 20
        y = r.uniform(0, H) - t * 12
        rad = r.uniform(18, 46) * (1 + 3 * crash)
        soft_disc(img, (x - W / 2) * (1 + 2 * crash) + W / 2, (y - H / 2) * (1 + 2 * crash) + H / 2, rad,
                  PEARL, 0.06, soft=rad * 0.5)
    # flash into the match cut
    if crash > 0:  # speed lines of the crash zoom
        ang = np.arctan2(YY - H / 2, XX - W / 2)
        rr = np.hypot(XX - W / 2, YY - H / 2)
        streak = (np.sin(ang * 70) > 0.93) * np.clip((rr - 80) / 300, 0, 1)
        img += (PEARL * 0.5)[None, None, :] * (streak * crash)[..., None]
    img += (0.45 * smooth((t - 3.55) / 0.35))
    label(ov, '10 µm', 70, 690, fade_win(t, 0.15, 2.8) * 0.85, kind='scale')
    return img


# --------------------------------------------------------------------------------------
# SHOT B - anatomical reveal of the testis (3.9 - 10.0)
# --------------------------------------------------------------------------------------
def anatomy_bg(t):
    img = gradient_bg(hexc('#0D1830'), hexc('#1D1636'))
    beams(img, t, CYAN, 0.06)
    return img


def shot_anatomy(t, ov):
    L = layers()
    m = L['anat_meta']
    cx, cy = m['testis'][0], m['testis'][1]
    tx, ty = m['tubule'][len(m['tubule']) // 2]
    p = seg(t, 3.85, 7.6)
    e = ease_out(p)
    # orbit: from deep inside a lobule (match cut) out to the whole organ
    zoom = np.exp(lerp(np.log(4.2), np.log(0.40), e))
    vx = lerp(tx, cx + 140, e)
    vy = lerp(ty, cy - 140, e)
    ang = lerp(0.9, 0.0, e)
    # dive towards a lobule (7.6 - 10.0)
    q = ease_in(seg(t, 7.7, 10.0))
    if q > 0:
        zoom = np.exp(lerp(np.log(0.40), np.log(3.6), q))
        vx = lerp(cx + 140, tx, smooth(q * 1.4))
        vy = lerp(cy - 140, ty, smooth(q * 1.4))
        ang = lerp(0.0, -0.35, q)
    img = anatomy_bg(t)
    rgb, a = L['anat'].view(vx, vy, zoom, ang)
    comp(img, rgb, a)
    particles(img, t, 50, 7, PEARL, speed=(0, -8), depth_alpha=0.25)
    img = post(img)
    # flash from the match cut
    img += 0.45 * (1 - smooth((t - 3.9) / 0.35))
    img += 0.25 * smooth((t - 9.75) / 0.25)
    sx, sy = W / 2 + (cx - vx) * zoom, H / 2 + (cy - vy) * zoom
    label(ov, 'TESTIS', W * 0.3, 160, fade_win(t, 5.2, 9.0) * (zoom < 0.8), kind='title')
    return img


# --------------------------------------------------------------------------------------
# SHOT C - the factory of life: coiled seminiferous tubules in depth (10.0 - 15.6)
# --------------------------------------------------------------------------------------
def shot_coils(t, ov):
    L = layers()
    lt = t - 10.0
    img = gradient_bg(hexc('#2A1534'), hexc('#0E1A33'))
    beams(img, t, PINK, 0.05, ang=-0.5, seed=5)
    beams(img, t, CYAN, 0.07, ang=0.4, seed=8)
    push = ease_io(seg(t, 10.0, 15.6))
    orbit = np.sin(lt * 0.35) * 0.18
    specs = [(0.42, 0.55, 0.30), (0.62, 0.95, 0.55), (0.9, 1.6, 1.0)]
    for li, (z0, z1, par) in enumerate(specs):
        mip = L['coils'][li]
        w, h = mip.levels[0].size
        z = z0 * np.exp(push * np.log(z1 / z0)) * (1 + 0.6 * smooth((t - 14.6) / 1.0) * (li == 2))
        vx = w / 2 + np.sin(lt * 0.4 + li) * 160 * par + push * 220 * par
        vy = h / 2 - lt * 40 * par
        rgb, a = mip.view(vx, vy, z, orbit * (0.6 + 0.4 * par))
        if li < 2:
            rgb = blur(rgb, 1.6 - li * 0.8)
            a = ndimage.gaussian_filter(a, 1.6 - li * 0.8)
        comp(img, rgb, a)
        if li == 1:
            particles(img, t, 60, 12, PEARL, speed=(0, -10), depth_alpha=0.35, size=(0.6, 1.6))
    img = post(img)
    particles(img, t, 18, 13, PEARL, speed=(2, -18), depth_alpha=0.18, size=(2.5, 5))
    img += 0.35 * (1 - smooth((t - 10.0) / 0.3))
    img = np.clip(img + 0.5 * smooth((t - 15.3) / 0.3), 0, 1.2)
    label(ov, 'SEMINIFEROUS TUBULES', W / 2, 150, fade_win(t, 11.7, 15.3))
    return img


# --------------------------------------------------------------------------------------
# SHOT D - cross-section of one tubule, the epithelium (15.6 - 21.7)
# --------------------------------------------------------------------------------------
FORE = [('robito', SAPPHIRE), ('david', AMBER), ('lisa', ORCHID)]


def section_view(t, vx, vy, zoom, ang):
    L = layers()
    rgb, a = L['sec'].view(vx, vy, zoom, ang)
    bg = lerp(hexc('#1A1A3A'), hexc('#3B1E3E'), noise(XX / 3 + vx * zoom / 3, YY / 3 + vy * zoom / 3, 1)[..., None])
    comp(bg, rgb, a)
    return bg


def sec_to_screen(px, py, vx, vy, zoom, ang):
    dx, dy = (px - vx) * zoom, (py - vy) * zoom
    c, s = np.cos(-ang), np.sin(-ang)
    return W / 2 + dx * c - dy * s, H / 2 + dx * s + dy * c


def shot_section(t, ov):
    C = env.SEC_C
    a_w = np.pi / 2 + 0.07   # target region on the wall (bottom of the ring)
    p1 = ease_io(seg(t, 15.6, 18.6))
    p2 = ease_io(seg(t, 19.0, 21.7))
    zoom = np.exp(lerp(np.log(0.235), np.log(1.05), p1))
    rad_t = lerp(0, env.SEC_RB - 260, p1)
    rad_t = lerp(rad_t, env.SEC_RL + 120, p2)
    zoom = zoom * (1 + 0.25 * p2)
    ang = lerp(0.25, 0.0, p1) + 0.03 * np.sin(t * 0.5)
    vx = C + np.cos(a_w) * rad_t
    vy = C + np.sin(a_w) * rad_t
    img = section_view(t, vx, vy, zoom, ang)
    img = img * 0.92 + 0.04
    particles(img, t, 30, 21, PEARL, speed=(0, -5), depth_alpha=0.2)
    img = post(img)
    # foreshadowing: three spermatogonia lineages with identity accents
    k = fade_win(t, 16.6, 21.8, 0.6)
    if k > 0:
        for i, (key, col) in enumerate(FORE):
            aa = a_w + (i - 1) * 0.05
            rr = env.SEC_RB - 30
            sx, sy = sec_to_screen(C + np.cos(aa) * rr, C + np.sin(aa) * rr, vx, vy, zoom, ang)
            pul = 0.6 + 0.4 * np.sin(t * 4 + i * 2)
            glow(img, sx, sy, 40 * zoom + 18, col, 0.9 * k * pul, 1.6)
            soft_disc(img, sx, sy, max(2.0, 8 * zoom), lerp(col, PEARL, 0.3), 0.9 * k)
    img += 0.4 * (1 - smooth((t - 15.6) / 0.3))
    img = np.clip(img + 0.55 * smooth((t - 21.4) / 0.3), 0, 1.3)
    label(ov, 'SPERMATOGONIA', W / 2, 640, fade_win(t, 17.0, 18.9) * 0.95)
    return img


# --------------------------------------------------------------------------------------
# SHOT E - meiosis at molecular scale (21.6 - 28.9)
# --------------------------------------------------------------------------------------
_rng_ch = np.random.default_rng(23)
CH_LEN = 11.0 - np.arange(23) * 0.26
CH_START = _rng_ch.uniform(-1, 1, (46, 2))
CH_ANG = _rng_ch.uniform(0, np.pi, 46)
CH_ASSORT = _rng_ch.integers(0, 2, 23)   # independent assortment in meiosis I
MAT = hexc('#F28FAE')
PAT = hexc('#6FD8F2')


def smin(a, b, k):
    k = max(k, 1e-3)
    m = np.minimum(a, b)
    return m - k * np.log(np.exp(-(a - m) / k) + np.exp(-(b - m) / k))


def cells_blob(img, groups, t, tint=(0.93, 0.78, 0.86), rim=CYAN, alpha=0.5):
    """groups: list of [(cx, cy, r), (cx, cy, r), k] pairs pinching apart (k->0 = separated)."""
    sdf = np.full((H, W), 1e9, np.float32)
    for g in groups:
        (x1, y1, r1), (x2, y2, r2), k = g
        d1 = np.hypot(XX - x1, YY - y1) - r1
        d2 = np.hypot(XX - x2, YY - y2) - r2
        sd = smin(d1, d2, k)
        sdf = np.minimum(sdf, sd)
    inside = sdf < 0
    wob = noise(XX / 2.5 + t * 4, YY / 2.5, 2)
    fill = np.clip(-sdf / 60, 0, 1)
    col = lerp(hexc('#3A2550'), hexc('#7B4C78'), (0.3 + 0.7 * wob)[..., None])
    img[inside] = lerp(img[inside], col[inside], alpha * (0.6 + 0.4 * fill[inside])[:, None])
    edge = (sdf < 0) & (sdf > -3.5)
    img[edge] = lerp(img[edge], np.asarray(rim), 0.65)
    outer = (sdf >= 0) & (sdf < 6)
    img[outer] += (np.asarray(rim) * 0.18 * (1 - sdf[outer] / 6)[:, None])
    return sdf


def draw_chromatid(img, x, y, ang, L, col, w=3.2):
    d = np.array([np.cos(ang), np.sin(ang)]) * L / 2
    n = np.array([-d[1], d[0]]) * 0.06
    pts = np.array([[x - d[0], y - d[1]], [x + n[0], y + n[1]], [x + d[0], y + d[1]]])
    tube_polyline(img, pts, w, col, col * 0.45, outline=hexc('#120A1E'), hi=lerp(col, np.ones(3), 0.6))


def draw_x(img, x, y, ang, L, col, rep=1.0, sep=0.0, sep_dir=(0, 1)):
    """Replicated chromosome = two sister chromatids joined at a centromere."""
    if rep <= 0.02:
        draw_chromatid(img, x, y, ang, L, col)
        return
    spread = 0.38 * rep
    ox, oy = sep_dir[0] * sep, sep_dir[1] * sep
    draw_chromatid(img, x - ox, y - oy, ang - spread, L, col)
    draw_chromatid(img, x + ox, y + oy, ang + spread, L * (0.4 + 0.6 * rep), col)


def shot_meiosis(t, ov):
    img = gradient_bg(hexc('#120F2C'), hexc('#1B1033'))
    nb = noise(XX / 3.5 + t * 3, YY / 3.5, 3)
    img += (TEAL * 0.18 * nb)[..., None].transpose(0, 1, 2) if False else (TEAL[None, None, :] * (0.16 * nb)[..., None])
    beams(img, t, hexc('#9B6BD8'), 0.05, ang=0.6, seed=2)
    particles(img, t, 60, 31, PEARL, speed=(0, -4), depth_alpha=0.18, size=(0.6, 1.4))
    cx, cy = W / 2, H * 0.46
    # timing (absolute seconds)
    rep = smooth(seg(t, 22.5, 23.5))
    pair = ease_io(seg(t, 23.6, 24.5))
    a1 = ease_io(seg(t, 24.5, 25.6))         # anaphase I / cytokinesis
    m2 = ease_io(seg(t, 25.7, 26.3))         # metaphase II alignment
    a2 = ease_io(seg(t, 26.3, 27.3))         # anaphase II / cytokinesis
    cond = ease_io(seg(t, 27.3, 28.2))       # chromatin gathers into spermatid nuclei
    cam = 1 + 0.06 * np.sin(t * 0.7)
    R0 = 205
    D1, R1, D2, R2, K = 135, 128, 132, 96, 1.7
    # ---- membranes
    sep1 = D1 * a1
    if a2 <= 0:
        groups = [[(cx - sep1, cy, lerp(R0, R1, a1)), (cx + sep1, cy, lerp(R0, R1, a1)), lerp(60, 0.5, a1)]]
        if a1 >= 1:
            groups = [[(cx - sep1, cy, R1), (cx - sep1, cy, R1), 1],
                      [(cx + sep1, cy, R1), (cx + sep1, cy, R1), 1]]
    else:
        sep2 = D2 * a2
        rr = lerp(R1, R2, a2)
        groups = [[(cx + sx * D1, cy - sep2, rr), (cx + sx * D1, cy + sep2, rr), lerp(50, 0.5, a2)]
                  for sx in (-1, 1)]
    cells_blob(img, groups, t)
    # spindle fibres during the divisions
    for (on, poles, aligned) in ((pair * (1 - a1 * 0.7) * (a2 == 0), [(cx - 150, cy), (cx + 150, cy)], 'v'),):
        pass
    # ---- chromosome positions
    pos = []
    for i in range(23):
        for h in range(2):  # homolog: 0 maternal, 1 paternal
            idx = i * 2 + h
            col = MAT if h == 0 else PAT
            L = CH_LEN[i] * K
            # free in the nucleus
            fx = cx + CH_START[idx, 0] * 135 + np.sin(t * 0.8 + idx) * 3
            fy = cy + CH_START[idx, 1] * 135 + np.cos(t * 0.7 + idx * 2) * 3
            fa = CH_ANG[idx] + t * 0.1
            # metaphase I plate (homologs pair side by side)
            side = (1 if (h ^ CH_ASSORT[i]) else -1)
            py_ = cy + (i - 11) * 15.5
            px_ = cx + side * 14
            x = lerp(fx, px_, pair); y = lerp(fy, py_, pair); a = lerp(fa, np.pi / 2 * 0 + 0.0, pair)
            # anaphase I: homologs to their own cell
            x = lerp(x, cx + side * (D1 + ((i % 3) - 1) * 18), a1)
            y = lerp(y, cy + ((i // 3) - 3.5) * 22 + ((i % 3) == 1) * 8, a1)
            # metaphase II: align on a horizontal plate within each cell
            cellx = cx + side * D1
            mx_ = cellx + ((i % 12) - 5.5) * 19
            my_ = cy + (i // 12 - 0.5) * 30
            x = lerp(x, mx_, m2); y = lerp(y, my_, m2)
            a = lerp(a, np.pi / 2, m2)
            pos.append((x, y, a, L, col, side, i))
    sep_ch = D2 * a2
    for (x, y, a, L, col, side, i) in pos:
        if a2 <= 0:
            draw_x(img, x, y, a, L, col, rep=rep, sep=0)
        else:
            # sister chromatids separate up/down into two daughter cells
            for d in (-1, 1):
                yy = y + d * sep_ch
                tx = cx + side * D1 + ((i % 6) - 2.5) * 12
                ty = cy + d * D2 + (i // 6 - 1.5) * 12
                xx_ = lerp(x, tx, cond)
                yy_ = lerp(yy, ty, cond)
                draw_chromatid(img, xx_, yy_, lerp(a, np.pi / 2 + i, cond), L * lerp(1, 0.6, cond), col)
    # spindle fibres (faint)
    spk = (pair * (1 - a1)) + (m2 * (1 - a2)) * 0.8
    if spk > 0.05:
        poles = [(cx - 215, cy), (cx + 215, cy)] if a1 < 0.5 else \
            [(cx + sx * D1, cy + sy * 120) for sx in (-1, 1) for sy in (-1, 1)]
        for (x, y, a, L, col, side, i) in pos[::3]:
            for (px_, py_) in poles:
                if (px_ - cx) * side < 0 and a1 < 0.5:
                    continue
                if a1 >= 0.5 and (px_ - cx) * side < 0:
                    continue
                pts = np.array([[px_, py_], [x, y]])
                tube_polyline(img, pts, 0.6, hexc('#B8F2FF'), hexc('#6AA9C8'), alpha=0.35 * spk)
    img = post(img, levels=28)
    # spermatid identity glows (three future heroes + one other)
    if cond > 0:
        k = smooth((t - 27.6) / 0.6)
        cols = [SAPPHIRE, AMBER, ORCHID, None]
        cpos = [(cx - D1, cy - D2), (cx + D1, cy - D2), (cx - D1, cy + D2), (cx + D1, cy + D2)]
        for (px_, py_), col in zip(cpos, cols):
            if col is not None:
                glow(img, px_, py_, 95, col, 0.35 * k, 2.2)
    img += 0.5 * (1 - smooth((t - 21.65) / 0.3))
    # labels
    label(ov, 'MEIOSIS', W / 2, 115, fade_win(t, 22.9, 26.25, 0.2), kind='title')
    label(ov, 'MEIOSIS — 23 CHROMOSOMES', W / 2, 115, fade_win(t, 26.3, 28.9, 0.2), kind='title')
    label(ov, '46 chromosomes', W / 2, 172, fade_win(t, 21.9, 23.5, 0.2), kind='small')
    label(ov, 'DNA copied: 2 chromatids each', W / 2, 172, fade_win(t, 23.55, 25.6, 0.2), kind='small')
    if t > 25.6:
        if a2 <= 0.05:
            for sx in (-1, 1):
                label(ov, '23', cx + sx * D1, cy - R1 - 28, fade_win(t, 25.65, 26.4, 0.15), kind='count')
        else:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    label(ov, '23', cx + sx * D1, cy + sy * D2 + (sy * (R2 + 24)), fade_win(t, 27.0, 28.85, 0.2),
                          kind='count')
    return img


# --------------------------------------------------------------------------------------
# SHOT F - Sertoli cells support (28.9 - 33.15)
# --------------------------------------------------------------------------------------
def sertoli_scene(t, cam_x=0.0, zoom=1.0, spermatid_state=0.0):
    """Procedural close-up of a Sertoli cell nursing developing spermatids."""
    lt = t
    img = gradient_bg(hexc('#3B1C3E'), hexc('#221432'))
    # deep tissue backdrop from the section layer, blurred (depth of field)
    L = layers()
    C = env.SEC_C
    rgb, _ = L['sec'].view(C + 80 + cam_x * 0.3, C + env.SEC_RB - 300, 0.9 * zoom, 0.0)
    img = lerp(img, blur(rgb, 3.0) * 0.7, 0.75)
    beams(img, t, hexc('#FFD9E2'), 0.06, ang=0.25, seed=4)
    # Sertoli cell column (pale, tall, irregular) spanning the frame vertically
    sx = W / 2 + cam_x
    wob = noise(YY / 4 + 3 + XX * 0, XX * 0 + lt * 4, 1) - 0.5
    half_w = 95 * zoom + 50 * wob * zoom + 25 * np.sin(YY / 90 + lt * 0.4) * zoom
    d = np.abs(XX - sx) - half_w
    inside = d < 0
    tex = noise(XX / 1.2 + 2, YY / 1.2 + lt * 3, 2)
    col = lerp(hexc('#D9A3B4'), hexc('#F2D0D8'), (0.3 + 0.7 * tex)[..., None])
    col *= (0.85 + 0.15 * np.clip(1 + d / (80 * zoom), 0, 1))[..., None]
    img[inside] = lerp(img[inside], col[inside], 0.78)
    edge = (d < 0) & (d > -3)
    img[edge] = lerp(img[edge], hexc('#B07C92'), 0.8)
    # Sertoli nucleus (pale, irregular, with nucleolus) near the base
    ny = H * 0.78
    shaded_ellipse(img, sx + 6, ny, 62 * zoom, 92 * zoom, 0.15, hexc('#D7B6E2'), hexc('#7A5994'),
                   outline=hexc('#3A2448'), light=(-0.5, -0.7, 0.55))
    shaded_ellipse(img, sx + 14, ny - 10, 15 * zoom, 15 * zoom, 0, hexc('#5A2460'), hexc('#2E1236'))
    return img, sx


ST_POS = [(-150, 300), (150, 470), (-140, 620)]  # three hero spermatids (relative to Sertoli centre x)


def shot_sertoli(t, ov):
    p = ease_io(seg(t, 28.9, 33.3))
    cam_x = lerp(40, -20, p)
    zoom = lerp(0.95, 1.08, p)
    img, sx = sertoli_scene(t, cam_x, zoom)
    # neutral spermatids also nestled along the Sertoli cell
    r = np.random.default_rng(8)
    others = [(r.choice([-1, 1]) * r.uniform(120, 200), r.uniform(120, 900)) for _ in range(9)]
    for (dx, y) in others:
        shaded_ellipse(img, sx + dx * zoom, y, 34 * zoom, 32 * zoom, 0, hexc('#F3C2CD'), hexc('#9C5A72'),
                       outline=hexc('#5A2A48'))
        shaded_ellipse(img, sx + dx * zoom, y, 16 * zoom, 16 * zoom, 0, hexc('#8E4E86'), hexc('#3F2045'))
    for i, ((dx, y), (key, col)) in enumerate(zip(ST_POS, FORE)):
        x = sx + dx * zoom
        yy = y + np.sin(t * 1.2 + i) * 4
        glow(img, x, yy, 70, col, 0.35, 2)
        shaded_ellipse(img, x, yy, 40 * zoom, 38 * zoom, 0, hexc('#F7D3DA'), hexc('#9C5A72'),
                       outline=hexc('#5A2A48'), rim=col, rim_amt=0.8)
        shaded_ellipse(img, x, yy, 19 * zoom, 19 * zoom, 0, hexc('#9A5A92'), hexc('#3F2045'), rim=col, rim_amt=0.5)
        soft_disc(img, x - 10, yy - 14, 4, lerp(col, PEARL, 0.5), 0.95)  # acrosomal vesicle
    # nutrients: glowing particles flowing from the Sertoli cytoplasm into the germ cells
    k = smooth((t - 29.2) / 0.5)
    for j in range(46):
        tgt = ST_POS[j % 3]
        ph = (t * 0.55 + j * 0.137) % 1.0
        x0, y0 = sx + np.sin(j * 1.7) * 60, H * 0.72 - (j * 37) % 300
        x1, y1 = sx + tgt[0] * zoom, tgt[1]
        x = lerp(x0, x1, ph) + np.sin(ph * 6 + j) * 12
        y = lerp(y0, y1, ph)
        col = [CYAN, hexc('#FFE3A8'), PEARL][j % 3]
        soft_disc(img, x, y, 2.2, col, 0.9 * k * np.sin(ph * np.pi))
    img = post(img, levels=26)
    img += 0.35 * (1 - smooth((t - 28.9) / 0.3))
    label(ov, 'SERTOLI CELL', sx + 6, H * 0.78 - 125, fade_win(t, 29.0, 32.9), kind='label')
    label(ov, 'nutrients + protection', W / 2, 150, fade_win(t, 30.2, 32.9), kind='small')
    return img


# --------------------------------------------------------------------------------------
# SHOT G - spermiogenesis: building a swimmer (33.15 - 44.55)
# --------------------------------------------------------------------------------------
SP_X = [100, 270, 440]


def shot_spermio(t, ov):
    p_head = ease_io(seg(t, 34.6, 36.3))
    p_tail = ease_io(seg(t, 36.4, 38.2))
    p_mito = ease_io(seg(t, 38.0, 39.8))
    p_cyto = ease_io(seg(t, 39.6, 41.3))
    p_orbit = ease_io(seg(t, 41.2, 44.55))
    zoom = lerp(1.0, 1.12, p_orbit)
    img, sx = sertoli_scene(t * 0.5, -10, 0.9)
    img = blur(img, 2.0) * 0.55 + gradient_bg(hexc('#1A1236'), hexc('#10142E')) * 0.45
    beams(img, t, hexc('#C9A7FF'), 0.06, ang=0.3, seed=9)
    particles(img, t, 50, 41, PEARL, speed=(0, -5), depth_alpha=0.22)
    img = post(img, levels=26)
    for i, (key, col) in enumerate(FORE):
        C = CHARS[key]
        bx = W / 2 + (SP_X[i] - W / 2) * zoom + np.sin(t * 0.8 + i) * 3
        by = 330 + 30 * np.sin(i * 1.3) + np.cos(t * 0.6 + i) * 3
        S_head = 42 * zoom
        # round spermatid cytoplasm (moves down the tail and is shed as a residual body)
        cyto_y = by + lerp(24, 260, p_cyto) * 1.0
        cyto_r = lerp(80, 36, p_cyto) * zoom
        cyto_a = 1 - smooth((t - 41.0) / 0.8)
        glow(img, bx, by, 120, col, 0.25 + 0.15 * p_orbit, 2)
        if p_head < 1:
            # nucleus condensing + acrosome cap forming
            rx = lerp(36, S_head * C['b'], p_head)
            ry = lerp(36, S_head * C['a'], p_head)
            shaded_ellipse(img, bx, by + lerp(20, 0, p_head), cyto_r, cyto_r * 0.96, 0, hexc('#F7D3DA'),
                           hexc('#9C5A72'), outline=hexc('#5A2A48'), alpha=0.9)
            ncol = lerp(hexc('#8E4E86'), C['ramp'][3], p_head)
            nsh = lerp(hexc('#3F2045'), C['ramp'][0], p_head)
            shaded_ellipse(img, bx, by, rx, ry, 0, ncol, nsh, outline=C['outline'], rim=col, rim_amt=0.6 * p_head)
            # acrosomal vesicle flattening into a cap over the front of the nucleus
            cap_r = lerp(7, rx * 0.95, p_head)
            shaded_ellipse(img, bx, by - ry * lerp(1.4, 0.72, p_head), cap_r, lerp(7, ry * 0.35, p_head), 0,
                           lerp(PEARL, col, 0.6), col * 0.6, outline=C['outline'], alpha=0.95)
        else:
            tail_len = lerp(0.2, C['tail_len'] * 0.95, p_tail)
            draw_swimmer(img, key, bx, by, S_head, ang=-np.pi / 2, yaw=1.0, expr='blink', face=p_orbit > 0.3,
                         tail_len=tail_len, tail_t=t * 0.3 + i * 0.3, tail_amp=0.05, shadow=0.0,
                         rim_amt=0.8 + 0.6 * p_orbit)
            # mitochondria gather and spiral around the midpiece
            if 0 < p_mito < 1:
                for j in range(14):
                    ang0 = j / 14 * 2 * np.pi + t * 2
                    r0 = lerp(70, 6, p_mito) * zoom
                    yy = by + S_head * C['a'] * 0.9 + 10 + j * 1.6 + lerp(30 * np.sin(j), 0, p_mito)
                    soft_disc(img, bx + np.cos(ang0) * r0, yy + np.sin(ang0) * r0 * 0.4, 2.6,
                              lerp(col, PEARL, 0.2), 0.95)
            # residual cytoplasm, sliding down and shed
            if cyto_a > 0.02:
                shaded_ellipse(img, bx + 6 * p_cyto, cyto_y, cyto_r, cyto_r * 0.95, 0, hexc('#F7D3DA'),
                               hexc('#9C5A72'), outline=hexc('#5A2A48'), alpha=lerp(0.55, 0.85, p_cyto) * cyto_a)
    img += 0.35 * (1 - smooth((t - 33.15) / 0.3))
    # labels (small, minimal)
    label(ov, 'WEEKS LATER', W / 2, 110, fade_win(t, 33.5, 36.2, 0.25), kind='title')
    label(ov, '▶▶ TIME-LAPSE', 470, 30, fade_win(t, 33.4, 44.4, 0.25), kind='tag', align='right')
    label(ov, 'HEAD + ACROSOME', W / 2, 640, fade_win(t, 34.8, 36.4, 0.2), kind='small')
    label(ov, 'TAIL (FLAGELLUM)', W / 2, 640, fade_win(t, 36.6, 38.0, 0.2), kind='small')
    label(ov, 'MITOCHONDRIA → MIDPIECE', W / 2, 640, fade_win(t, 38.1, 39.7, 0.2), kind='small')
    label(ov, 'EXCESS CYTOPLASM SHED', W / 2, 640, fade_win(t, 39.8, 41.3, 0.2), kind='small')
    label(ov, '≈ 2–3 MONTHS', W / 2, 110, fade_win(t, 41.3, 44.4, 0.25), kind='title')
    label(ov, 'spermatogenesis, start to finish', W / 2, 165, fade_win(t, 41.5, 44.4, 0.25), kind='small')
    return img


# --------------------------------------------------------------------------------------
# shared lumen backdrop for the character scenes
# --------------------------------------------------------------------------------------
def lumen_bg(t, tint=CYAN, cam=(0.0, 0.0), dof=3.5, wall=0.55, zoom=1.2):
    L = layers()
    C = env.SEC_C
    rad = env.SEC_RL + 380 / zoom - 120
    rgb, _ = L['sec'].view(C + cam[0], C - rad + cam[1], zoom, 0.0)
    img = blur(rgb, dof)
    fluid = gradient_bg(hexc('#14294A'), hexc('#1E1838'))
    m = (1 - smooth((YY - H * 0.18) / (H * 0.42)))[..., None] * wall * 1.6
    img = lerp(fluid, img, np.clip(m, 0, 1))
    img += np.asarray(tint)[None, None, :] * (0.08 * (1 - YY / H))[..., None]
    beams(img, t, tint, 0.07, ang=0.35, seed=6)
    return img


def wall_swimmers(img, t, zoom=1.0, pan=0.0, n=26, seed=3, y_wall=250, S=11, anchor=(W / 2, 330),
                  anchor_scr=(W / 2, 330)):
    """Elongated spermatids attached at the wall (heads up), tails into the lumen."""
    r = np.random.default_rng(seed)
    xs = np.linspace(-80, W + 80, n) + r.normal(0, 6, n)
    for i, x0 in enumerate(xs):
        ys = y_wall + r.uniform(-25, 25)
        x = (x0 + pan - anchor[0]) * zoom + anchor_scr[0]
        y = (ys - anchor[1]) * zoom + anchor_scr[1]
        if not (-80 < x < W + 80) or abs(x0 + pan - W / 2 - 0) < 130 and abs(ys - 330) < 60 and S > 10:
            continue
        draw_swimmer(img, 'generic', x, y, S * zoom, ang=-np.pi / 2 + r.normal(0, 0.12), yaw=1.0, face=False,
                     tail_t=t * 0.25 + r.random(), tail_amp=0.05, shadow=0.1, rim_amt=0.2)


# --------------------------------------------------------------------------------------
# SHOT H - among millions -> meet our three little heroes (44.55 - 49.4)
# --------------------------------------------------------------------------------------
HERO_X = [-36, 0, 36]


def shot_among(t, ov):
    p = ease_io(seg(t, 44.55, 47.3))
    q = ease_io(seg(t, 47.3, 49.45))
    zoom = lerp(1.0, 1.3, p) * np.exp(q * np.log(3.2))
    pan = lerp(-200, 0, p)
    anc_s = (W / 2, lerp(330, 450, q))
    img = lumen_bg(t, CYAN, cam=(pan * 0.4, 0), dof=3.0, zoom=1.1)
    img = post(img, levels=24)
    wall_swimmers(img, t, zoom * 0.85, pan * 0.85, n=14, seed=4, y_wall=240, S=8, anchor_scr=anc_s)
    wall_swimmers(img, t, zoom, pan, n=18, seed=5, y_wall=320, S=12, anchor_scr=anc_s)
    for i, (key, col) in enumerate(FORE):
        x = (HERO_X[i] + pan) * zoom + anc_s[0]
        y = (330 + (i == 1) * -12 - 330) * zoom + anc_s[1]
        pul = 0.6 + 0.4 * np.sin(t * 3 + i)
        draw_swimmer(img, key, x, y, 14 * zoom, ang=-np.pi / 2, yaw=0.0, expr='blink', face=True,
                     tail_t=t * 0.3 + i, tail_amp=0.05, shadow=0.25, rim_amt=1.0 + 0.6 * pul, tail_len=3.6)
    img += 0.3 * (1 - smooth((t - 44.55) / 0.3))
    img += 0.25 * smooth((t - 49.2) / 0.25)
    return img


# --------------------------------------------------------------------------------------
# hero close-ups (ROBITO / DAVID / LISA)
# --------------------------------------------------------------------------------------
TR_ROBITO = Track([(49.35, 'blink'), (49.8, 'half'), (50.05, 'neutral'), (50.5, 'curious'),
                   (51.05, 'determined')], blink_seed=1, blink_every=9)
TR_DAVID = Track([(51.9, 'neutral'), (52.15, 'surprise'), (52.75, 'dizzy'), (53.35, 'confused'),
                  (53.75, 'embarrassed'), (54.3, 'happy')], blink_seed=2, blink_every=2.7)
TR_LISA = Track([(54.8, 'neutral'), (55.15, 'curious'), (55.9, 'wonder'), (56.6, 'neutral'),
                 (56.95, 'smile')], blink_seed=3, blink_every=3.4)


def closeup_bg(t, tint, cam):
    img = lumen_bg(t, tint, cam=cam, dof=5.0, wall=0.5, zoom=1.6)
    # out-of-focus generic swimmers far behind
    r = np.random.default_rng(int(tint[0] * 100))
    for i in range(5):
        x = r.uniform(0, W) + np.sin(t * 0.4 + i) * 20 + cam[0] * 0.3
        y = r.uniform(100, 600)
        soft_disc(img, x, y, r.uniform(8, 16), PEARL, 0.10, soft=8)
    img = post(img, levels=22, vignette=0.45)
    return img


def shot_robito(t, ov):
    lt = t - 49.4
    e = TR_ROBITO.expr(t)
    look = (0.0, 0.0)
    if t > 50.3:
        look = (np.sin((t - 50.3) * 3.2) * 0.9, -0.2)
    if t > 51.05:
        look = (lerp(look[0], -0.25, smooth((t - 51.05) / 0.3)), lerp(-0.2, 0.05, smooth((t - 51.05) / 0.3)))
    img = closeup_bg(t, SAPPHIRE, (lt * 30, 0))
    push = ease_out(seg(t, 49.4, 52.0))
    S = lerp(108, 124, push)
    x = W / 2 + 10 + lerp(30, -10, push)
    y = 430 - 6 * np.sin(lt * 2)
    draw_swimmer(img, 'robito', x, y, S, ang=-1.95 + 0.04 * np.sin(lt * 1.5), yaw=0.32, expr=e, look=look,
                 tail_t=lt * 0.6, tail_amp=0.05, rim_amt=1.3, shadow=0.35)
    particles(img, t, 14, 51, PEARL, speed=(-6, -10), depth_alpha=0.35, size=(1.2, 2.6))
    img += 0.18 * (1 - smooth((t - 49.4) / 0.2))
    label(ov, 'ROBITO', W / 2, 150, fade_win(t, 49.75, 51.85, 0.2), kind='name', color=c255(SAPPHIRE))
    return img


def shot_david(t, ov):
    lt = t - 52.0
    e = TR_DAVID.expr(t)
    # fluid shift spins him unexpectedly; overshoot and settle
    spin = 2.6 * np.exp(-lt * 3.2) * np.cos(lt * 7)
    look = (0, 0)
    if 52.75 < t < 53.35:
        look = (np.sin(lt * 18) * 0.5, np.cos(lt * 18) * 0.3)   # dizzy eyes
    elif 53.35 <= t < 53.75:
        look = (-0.9 if t < 53.55 else 0.3, 0.0)                 # double take
    img = closeup_bg(t, AMBER, (-lt * 40, 0))
    x = W / 2 + 25 * np.exp(-lt * 2) * np.sin(lt * 9) - 10
    y = 440 + 8 * np.sin(lt * 2.4)
    S = 120
    e = dict(e)
    if t < 52.6:
        e['squash'] = 0.6 * np.exp(-lt * 6) * np.sin(lt * 20)
    draw_swimmer(img, 'david', x, y, S, ang=-np.pi / 2 + 0.25 + spin * 0.35, yaw=0.2, expr=e, look=look,
                 tail_t=lt * 0.9, tail_amp=0.09 + 0.1 * np.exp(-lt * 2), rim_amt=1.3, shadow=0.35)
    # fluid streaks
    k = np.exp(-lt * 2.5)
    for j in range(10):
        yy = 150 + j * 70
        xx = ((lt * 900 + j * 133) % (W + 300)) - 150
        pts = np.array([[xx - 80, yy], [xx, yy + 6]])
        tube_polyline(img, pts, 1.2, PEARL, CYAN, alpha=0.5 * k)
    img += 0.18 * (1 - smooth((t - 52.0) / 0.2))
    label(ov, 'DAVID', W / 2, 150, fade_win(t, 52.25, 54.75, 0.2), kind='name', color=c255(AMBER))
    return img


def shot_lisa(t, ov):
    lt = t - 54.9
    e = TR_LISA.expr(t)
    # she tracks a drifting particle, then notices her companions (off-screen right)
    px = lerp(80, 470, seg(t, 55.0, 56.6))
    py = 260 + 60 * np.sin(lt * 1.3)
    if t < 56.6:
        look = ((px - W / 2) / 220, (py - 420) / 300)
    else:
        look = (lerp(0.5, 0.8, smooth((t - 56.6) / 0.3)), 0.05)
    img = closeup_bg(t, ORCHID, (lt * 15, 0))
    glow(img, px, py, 26, PEARL, 0.6, 2)
    soft_disc(img, px, py, 3.5, hexc('#FFF4D6'), 0.95)
    push = ease_out(seg(t, 54.9, 57.5))
    S = lerp(112, 122, push)
    draw_swimmer(img, 'lisa', W / 2 - 10, 440 + 5 * np.sin(lt * 1.6), S, ang=-1.2 - 0.03 * np.sin(lt), yaw=0.3,
                 expr=e, look=look, tail_t=lt * 0.5, tail_amp=0.05, rim_amt=1.3, shadow=0.35)
    img += 0.18 * (1 - smooth((t - 54.9) / 0.2))
    label(ov, 'LISA', W / 2, 150, fade_win(t, 55.15, 57.4, 0.2), kind='name', color=c255(ORCHID))
    return img


# --------------------------------------------------------------------------------------
# SHOT K - friendship beat + spermiation (57.5 - 61.35)
# --------------------------------------------------------------------------------------
G_R = Track([(57.4, 'confident'), (57.75, 'curious'), (58.5, 'smile'), (59.4, 'excited'),
             (60.4, 'determined')], blink_seed=4, blink_every=2.9)
G_D = Track([(57.4, 'happy'), (57.95, 'surprise'), (58.6, 'nervous'), (59.4, 'excited'),
             (60.4, 'happy')], blink_seed=5, blink_every=2.4)
G_L = Track([(57.4, 'neutral'), (58.25, 'smile'), (59.4, 'happy'), (60.4, 'smile')],
            blink_seed=6, blink_every=3.1)


def shot_group(t, ov):
    lt = t - 57.5
    rel = ease_io(seg(t, 59.2, 61.35))   # spermiation: release into the lumen
    img = lumen_bg(t, CYAN, cam=(0, -rel * 60), dof=3.2, wall=0.55, zoom=1.35)
    img = post(img, levels=24)
    # the Sertoli apical surface (top) they are being released from
    wall_y = 170 - rel * 120
    band = np.clip((wall_y - YY) / 40 + 1, 0, 1) * (0.9 + 0.1 * noise(XX / 1.2, YY / 1.2, 1))
    img[:] = lerp(img, hexc('#E9BFCB'), band[..., None] * 0.85)
    wall_swimmers(img, t, 1.0, 0, n=9, seed=12, y_wall=wall_y + 30, S=10, anchor=(0, 0), anchor_scr=(0, 0))
    # cytoplasmic bits released
    if rel > 0:
        for j in range(12):
            ph = ((t - 59.2) * 0.6 + j * 0.08)
            soft_disc(img, 40 + j * 40, wall_y + 20 + ph * 140, 3, hexc('#F3C2CD'), 0.7 * (1 - rel * 0.6))
    S = 58
    ys = 470 + rel * 60
    pos = [(W / 2 - 150, ys + 10), (W / 2, ys - 15), (W / 2 + 150, ys + 10)]
    # Robito -> David, David surprised, Lisa smiles reassuringly
    look_r = (0.9, 0.1) if 57.75 < t < 59.4 else (0.1, -0.1)
    look_d = (-0.8, 0.0) if 57.95 < t < 58.9 else ((0.7, 0) if 58.9 <= t < 59.4 else (0, -0.1))
    look_l = (-0.85, 0.0) if 58.2 < t < 59.6 else (-0.1, -0.1)
    for (key, tr, lk, (x, y), ph) in (('robito', G_R, look_r, pos[0], 0), ('david', G_D, look_d, pos[1], 1),
                                      ('lisa', G_L, look_l, pos[2], 2)):
        bob = np.sin(t * 2 + ph) * 3
        draw_swimmer(img, key, x, y + bob, S, ang=-np.pi / 2 + (ph - 1) * 0.1, yaw=0.0, expr=tr.expr(t),
                     look=lk, tail_t=lt * 0.4 + ph, tail_amp=0.05, rim_amt=1.1, shadow=0.3, tail_len=3.6)
    # "formation complete" shimmer ring
    k = seg(t, 58.5, 59.4)
    if 0 < k < 1:
        rr = 60 + k * 300
        ring = np.abs(np.hypot(XX - W / 2, YY - ys) - rr) < 3
        img[ring] = lerp(img[ring], PEARL, 0.6 * (1 - k))
    img += 0.3 * (1 - smooth((t - 57.5) / 0.25))
    label(ov, 'SPERMIATION', W / 2, 115, fade_win(t, 59.5, 61.3), kind='small')
    label(ov, 'released into the tubule', W / 2, 160, fade_win(t, 59.7, 61.3), kind='small')
    return img


# --------------------------------------------------------------------------------------
# SHOT L - not ready to swim yet: carried by fluid (61.35 - 65.6)
# --------------------------------------------------------------------------------------
N_R = Track([(61.3, 'determined'), (63.55, 'surprise'), (63.95, 'concern'), (64.9, 'smile')],
            blink_seed=7, blink_every=2.6)
N_D = Track([(61.3, 'neutral'), (62.1, 'confused'), (63.0, 'nervous'), (64.0, 'embarrassed'),
             (64.9, 'relief')], blink_seed=8, blink_every=2.2)
N_L = Track([(61.3, 'curious'), (63.0, 'wonder'), (64.6, 'smile')], blink_seed=9, blink_every=3.0)


def shot_problem(t, ov):
    lt = t - 61.35
    flow = lt * 45
    img = lumen_bg(t, TEAL, cam=(flow, 0), dof=4.0, wall=0.4, zoom=1.3)
    # flow lines (fluid transport), left -> right
    img = post(img, levels=24)
    for j in range(22):
        yy = 80 + (j * 41) % 820
        xx = ((lt * (110 + 30 * (j % 4)) + j * 97) % (W + 200)) - 100
        pts = np.array([[xx - 40, yy], [xx, yy + 2]])
        tube_polyline(img, pts, 1.0, hexc('#CFF6FF'), CYAN, alpha=0.35)
    drift = lt * 14
    # Robito: determined effort - lively tail, but no real forward progress
    rx, ry = 150 + drift, 300
    eff = 1 - smooth((t - 63.6) / 0.4)
    draw_swimmer(img, 'robito', rx, ry + np.sin(lt * 6) * 2, 50, ang=0.08 * np.sin(lt * 5), yaw=0.75,
                 expr=N_R.expr(t), look=(0.6, 0) if t < 63.6 else ((-0.7, 0.4) if t < 64.9 else (0.2, 0.5)),
                 tail_t=lt * (2.6 * eff + 0.3), tail_amp=0.06 + 0.07 * eff, rim_amt=1.0, shadow=0.25, tail_len=4.0)
    # David: awkward floppy tail, small involuntary rotation
    dx, dy = 300 + drift * 0.8, 470
    flop = np.sin(lt * 2.2) * 0.7 * smooth((t - 62.0) / 0.4)
    draw_swimmer(img, 'david', dx, dy, 50, ang=0.25 * np.sin(lt * 1.7) + 0.2 * (t > 62.0), yaw=0.7,
                 expr=N_D.expr(t), look=(-0.8, 0.2) if 62.1 < t < 63.0 else ((-0.5, -0.4) if t > 64.0 else (0, 0)),
                 tail_t=lt * 0.4, tail_amp=0.05, tail_bend=flop, rim_amt=1.0, shadow=0.25, tail_len=3.8)
    # Lisa: watches the fluid carrying them
    lx, ly = 180 + drift * 0.9, 640
    draw_swimmer(img, 'lisa', lx, ly, 48, ang=-0.05, yaw=0.75, expr=N_L.expr(t),
                 look=((np.sin(lt * 1.4) * 0.8, 0.3) if t < 64.6 else (0.4, -0.6)),
                 tail_t=lt * 0.25, tail_amp=0.04, rim_amt=1.0, shadow=0.25, tail_len=4.0)
    img += 0.3 * (1 - smooth((t - 61.35) / 0.25))
    label(ov, 'NOT YET ABLE TO SWIM', W / 2, 115, fade_win(t, 63.6, 65.5), kind='small')
    label(ov, 'carried along by fluid  →', W / 2, 160, fade_win(t, 63.9, 65.5), kind='small')
    return img


# --------------------------------------------------------------------------------------
# SHOT M - tunnel ride: rete testis -> efferent ductules (65.6 - 68.0)
# --------------------------------------------------------------------------------------
def tunnel(t, cx, cy, section_mix, speed=1.0, ang_off=0.0):
    dx, dy = XX - cx, (YY - cy) * 0.9
    r = np.hypot(dx, dy) + 1
    a = np.arctan2(dy, dx) + ang_off
    depth = 120.0 / r
    u = (a / (2 * np.pi)) * 128
    v = depth * 26 + t * 30 * speed
    n = noise(u, v, 0)
    cells = (np.sin(u * 1.6) * np.sin(v * 0.9) * 0.5 + 0.5)
    cilia = (np.sin(u * 11 + np.sin(v * 3) * 2) * 0.5 + 0.5) ** 3
    rete = lerp(hexc('#1E6B86'), hexc('#8FE3EF'), (n * 0.6 + cells * 0.4)[..., None])
    eff = lerp(hexc('#7A3C68'), hexc('#F1B9C9'), (n * 0.5 + cells * 0.3)[..., None])
    eff = lerp(eff, hexc('#FFF0F4'), (cilia * 0.35)[..., None])
    col = lerp(rete, eff, section_mix)
    grooves = (np.sin(v * 0.8) * 0.5 + 0.5) ** 6
    col *= (1 - 0.35 * grooves)[..., None]
    fog = np.clip(depth / 3.2, 0, 1)
    glowc = lerp(hexc('#BDF4FF'), hexc('#FFE1EA'), section_mix)
    col = lerp(col, glowc, (fog ** 2)[..., None]) * (0.25 + 0.75 * np.clip(r / 70, 0, 1))[..., None]
    col += glowc * (np.clip(1 - r / 60, 0, 1) ** 2 * 0.8)[..., None]
    return col


def shot_tunnel(t, ov):
    lt = t - 65.6
    mix = smooth((t - 66.7) / 0.5)
    cx = W / 2 + 30 * np.sin(lt * 1.3)
    cy = H * 0.45 + 20 * np.cos(lt * 1.1)
    img = tunnel(t, cx, cy, mix, speed=1.4, ang_off=lt * 0.2)
    img = post(img, levels=24, vignette=0.3)
    # the three swimmers carried passively (tails trailing, barely moving)
    for i, (key, col) in enumerate(FORE):
        a0 = i * 2.1 + lt * 0.6
        x = W / 2 + np.cos(a0) * 70 + (i - 1) * 40
        y = 560 + np.sin(a0) * 40 + i * 50
        draw_swimmer(img, key, x, y, 34, ang=-np.pi / 2 + np.sin(lt + i) * 0.4, yaw=0.0, expr='wonder' if i != 1 else 'nervous',
                     look=((cx - x) / 300, (cy - y) / 300), tail_t=lt * 0.3 + i, tail_amp=0.05, rim_amt=1.0,
                     shadow=0.2, tail_len=3.0)
    img += 0.4 * (1 - smooth((t - 65.6) / 0.25))
    img += 0.4 * smooth((t - 67.8) / 0.2)
    label(ov, 'RETE TESTIS', W / 2, 115, fade_win(t, 65.75, 66.85, 0.2), kind='title')
    label(ov, 'EFFERENT DUCTULES', W / 2, 115, fade_win(t, 66.95, 67.95, 0.2), kind='title')
    return img


# --------------------------------------------------------------------------------------
# SHOT N - route map on the anatomy (68.0 - 70.45)
# --------------------------------------------------------------------------------------
def route_points(m):
    tub = np.array(m['tubule'])
    rete = np.array(m['rete'])
    eff = np.array(m['efferent'][4])
    epi = np.array(m['epididymis'])
    path = np.concatenate([tub[-12:], [rete], eff[::3], epi[4:20]], 0)
    return path


def shot_route(t, ov):
    L = layers()
    m = L['anat_meta']
    path = route_points(m)
    p = ease_io(seg(t, 68.0, 70.45))
    epi = np.array(m['epididymis'])
    tx, ty = lerp(np.array(m['rete']) + np.array([-60, 120]), (np.array(m['rete']) + epi[10]) / 2, p)
    zoom = lerp(0.40, 0.50, p)
    img = anatomy_bg(t)
    rgb, a = L['anat'].view(tx, ty, zoom, 0.0)
    comp(img, rgb, a)
    img = post(img)
    # glowing route
    prog = smooth(seg(t, 68.1, 69.6))
    n = max(2, int(len(path) * prog))
    sp = np.array([sec for sec in path[:n]])
    scr = np.stack([W / 2 + (sp[:, 0] - tx) * zoom, H / 2 + (sp[:, 1] - ty) * zoom], 1)
    if len(scr) > 1:
        tube_polyline(img, scr, 3.6, hexc('#FFFFFF'), CYAN, outline=hexc('#0A2238'), alpha=1.0)
        for i, col in enumerate((SAPPHIRE, AMBER, ORCHID)):
            hx, hy = scr[-1]
            glow(img, hx + (i - 1) * 6, hy, 30, col, 0.8, 2)
    # epididymis highlight
    k = smooth((t - 68.9) / 0.4)
    epis = np.stack([W / 2 + (epi[:, 0] - tx) * zoom, H / 2 + (epi[:, 1] - ty) * zoom], 1)
    for q in epis[::10]:
        glow(img, q[0], q[1], 70 * zoom, CYAN, 0.18 * k, 2)
    img += 0.35 * (1 - smooth((t - 68.0) / 0.25))
    label(ov, 'EPIDIDYMIS', epis[10][0] - 10, epis[10][1] - 90 * zoom, fade_win(t, 68.95, 70.4, 0.2), kind='title')
    label(ov, 'tubules → rete testis → efferent ductules →', W / 2, 115, fade_win(t, 68.15, 69.0, 0.2), kind='small')
    return img


# --------------------------------------------------------------------------------------
# finale - the entrance to the epididymis
# --------------------------------------------------------------------------------------
def portal(img, t, cx, cy, R, intensity=1.0):
    """Entrance of the epididymal duct: an organic tube opening with a lit interior."""
    d = np.hypot((XX - cx) / R, (YY - cy) / (R * 0.82))
    inside = d < 1
    if inside.any():
        tun = tunnel(t * 0.4, cx, cy, 0.0, speed=0.6)
        tun = lerp(tun, tun * np.array([0.8, 1.05, 1.1]), 0.5)
        img[inside] = lerp(img[inside], tun[inside], 0.92)
    rim = (d >= 0.93) & (d < 1.25)
    if rim.any():
        nn = noise(XX / 0.9 + 1, YY / 0.9, 2)
        sh = np.clip((XX - cx) / R * -0.5 + (YY - cy) / R * -0.6, -1, 1) * 0.5 + 0.5
        rc = lerp(hexc('#235873'), hexc('#A9EAF2'), (sh * 0.7 + nn * 0.3)[..., None])
        a = np.clip((1.25 - d) / 0.1, 0, 1) * np.clip((d - 0.93) / 0.03, 0, 1)
        img[rim] = lerp(img[rim], rc[rim], a[rim][:, None])
        # cilia fringe
        ang = np.arctan2(YY - cy, XX - cx)
        cil = rim & (d < 1.0) & (np.sin(ang * 90) > 0.6)
        img[cil] = lerp(img[cil], hexc('#E6FBFF'), 0.6)
    glow(img, cx, cy, R * 0.9, hexc('#BDF4FF'), 0.25 * intensity, 2)


F_R = Track([(70.3, 'determined'), (71.4, 'confident'), (72.6, 'determined'), (78.3, 'confident'),
             (78.6, 'determined'), (80.3, 'determined')], blink_seed=11, blink_every=2.8)
F_D = Track([(70.3, 'nervous'), (71.6, 'surprise'), (72.0, 'nervous'), (72.9, 'excited'), (78.9, 'nervous'),
             (79.4, 'excited'), (80.3, 'happy')], blink_seed=12, blink_every=2.3)
F_L = Track([(70.3, 'curious'), (72.2, 'smile'), (73.2, 'happy'), (79.6, 'smile'), (80.3, 'wonder')],
            blink_seed=13, blink_every=3.3)


def finale_trio(img, t, S, cx, cy, spread=150, look_mode='talk'):
    pos = [(cx - spread, cy + 12), (cx, cy - 18), (cx + spread, cy + 12)]
    lt = t - 70.4
    looks = {'robito': (0.1, -0.3), 'david': (0, -0.3), 'lisa': (-0.1, -0.3)}
    if look_mode == 'talk':
        if 71.1 < t < 71.9:
            looks['david'] = (-0.85, 0); looks['robito'] = (0.85, 0.05)
        if 72.2 < t < 73.4:
            looks['lisa'] = (-0.85, 0.05); looks['david'] = (0.85, 0)
        if 78.2 < t < 78.9:
            looks['robito'] = (0.0, 0.1)
        if 78.9 < t < 79.6:
            looks['david'] = (0, 0.1); looks['robito'] = (0.8, 0)
        if 79.6 < t < 80.3:
            looks['lisa'] = (0, 0.1); looks['david'] = (0.85, 0)
    for (key, tr, (x, y), ph) in (('robito', F_R, pos[0], 0), ('david', F_D, pos[1], 1), ('lisa', F_L, pos[2], 2)):
        hl = 0.0
        if key == 'robito':
            hl = fade_win(t, 78.3, 79.1, 0.15)
        if key == 'david':
            hl = fade_win(t, 79.1, 79.75, 0.15)
        if key == 'lisa':
            hl = fade_win(t, 79.7, 80.5, 0.15)
        draw_swimmer(img, key, x, y + np.sin(t * 1.8 + ph) * 3, S * (1 + 0.06 * hl), ang=-np.pi / 2 + (ph - 1) * 0.12,
                     yaw=0.0, expr=tr.expr(t), look=looks[key], tail_t=lt * 0.35 + ph, tail_amp=0.05,
                     rim_amt=1.1 + 1.0 * hl, shadow=0.3, tail_len=3.4)


def entrance_bg(t, cam_y=0.0, R=170, cy=300):
    img = gradient_bg(hexc('#0E1B33'), hexc('#1C1638'))
    # surrounding epididymal tissue
    n = noise(XX / 3 + 5, YY / 3 + cam_y / 3, 1)
    tissue = lerp(hexc('#16364A'), hexc('#2E6278'), n[..., None])
    img = lerp(img, tissue, 0.6)
    beams(img, t, hexc('#BDF4FF'), 0.08, ang=0.35, seed=10)
    portal(img, t, W / 2, cy + cam_y, R)
    particles(img, t, 40, 61, PEARL, speed=(0, -6), depth_alpha=0.3)
    return img


def shot_finale_a(t, ov):
    """70.4 - 74.0: hero framing in front of the entrance."""
    p = ease_out(seg(t, 70.4, 74.0))
    img = entrance_bg(t, cam_y=-20 * p, R=lerp(150, 175, p))
    img = post(img, levels=24, vignette=0.42)
    finale_trio(img, t, lerp(56, 62, p), W / 2, 600 - 10 * p)
    img += 0.3 * (1 - smooth((t - 70.4) / 0.25))
    return img


def shot_pullback(t, ov):
    """74.0 - 77.9: pull back to reveal the scale of the coiled epididymis."""
    L = layers()
    m = L['epi_meta']
    ex, ey = m['entrance']
    p = ease_io(seg(t, 74.0, 77.9))
    zoom = np.exp(lerp(np.log(1.15), np.log(0.27), p))
    vx = lerp(ex, 1000, p)
    vy = lerp(ey + 60, 1500, p)
    img = gradient_bg(hexc('#0D1A30'), hexc('#1A1434'))
    beams(img, t, CYAN, 0.08, seed=14)
    rgb, a = L['epi'].view(vx, vy, zoom, lerp(0.2, 0.0, p))
    comp(img, rgb, a)
    particles(img, t, 60, 71, PEARL, speed=(0, -5), depth_alpha=0.25)
    img = post(img, levels=26)
    sx, sy = W / 2 + (ex - vx) * zoom, H / 2 + (ey - vy) * zoom
    # the three heroes at the entrance (scale with the camera)
    for i, (key, col) in enumerate(FORE):
        S = 14 * zoom
        x = sx + (i - 1) * 34 * zoom
        y = sy + 60 * zoom
        if S >= 3:
            draw_swimmer(img, key, x, y, S, ang=-np.pi / 2, yaw=0.0, expr='determined', face=S > 9,
                         tail_t=t * 0.3 + i, tail_amp=0.05, shadow=0.2, rim_amt=1.2, tail_len=3.0)
        glow(img, x, y, 14 + 10 * (1 - p), col, 0.9, 2)
    img += 0.3 * (1 - smooth((t - 74.0) / 0.25))
    label(ov, 'STAGE 1: FORMATION ✓', W / 2, 115, fade_win(t, 75.1, 77.85, 0.25), kind='title')
    label(ov, 'next: maturation in the epididymis', W / 2, 165, fade_win(t, 75.6, 77.85, 0.25), kind='small')
    return img


def shot_finale_b(t, ov):
    """77.9 - 80.6: 'But can Robito, David, and Lisa...' - each reacts when named."""
    p = ease_out(seg(t, 77.9, 80.6))
    img = entrance_bg(t, cam_y=-30, R=180)
    img = post(img, levels=24, vignette=0.42)
    pan = 0
    if t > 78.3:
        pan = lerp(0, 1, smooth((t - 78.3) / 0.4)) * 60
    if t > 79.1:
        pan = lerp(60, 0, smooth((t - 79.1) / 0.3))
    if t > 79.7:
        pan = lerp(0, -60, smooth((t - 79.7) / 0.3))
    finale_trio(img, t, 66, W / 2 + pan, 600)
    img += 0.3 * (1 - smooth((t - 77.9) / 0.25))
    return img


def shot_finale_c(t, ov):
    """80.6 - end: they turn toward the entrance; the camera pushes toward the next world."""
    p = ease_in(seg(t, 80.6, 84.6)) * 0.6 + ease_io(seg(t, 80.6, 84.6)) * 0.4
    R = lerp(180, 290, p)
    img = entrance_bg(t, cam_y=lerp(-30, 10, p), R=R, cy=300)
    img = post(img, levels=24, vignette=0.42)
    S = lerp(56, 66, p)
    cy = lerp(585, 615, p)
    spread = lerp(150, 175, p)
    pos = [(W / 2 - spread, cy + 10), (W / 2, cy - 20), (W / 2 + spread, cy + 10)]
    for (key, (x, y), ph) in (('robito', pos[0], 0), ('david', pos[1], 1), ('lisa', pos[2], 2)):
        draw_swimmer(img, key, x, y + np.sin(t * 1.6 + ph) * 3, S, ang=0.0, yaw=0.0, rear=True,
                     tail_t=t * 0.3 + ph, tail_amp=0.05, rim_amt=1.6, shadow=0.3, tail_len=3.6)
    img += 0.3 * (1 - smooth((t - 80.6) / 0.25))
    return img


# --------------------------------------------------------------------------------------
SHOTS = [
    (0.0, 3.9, shot_micro),
    (3.9, 10.0, shot_anatomy),
    (10.0, 15.6, shot_coils),
    (15.6, 21.65, shot_section),
    (21.65, 28.9, shot_meiosis),
    (28.9, 33.15, shot_sertoli),
    (33.15, 44.55, shot_spermio),
    (44.55, 49.4, shot_among),
    (49.4, 52.0, shot_robito),
    (52.0, 54.9, shot_david),
    (54.9, 57.5, shot_lisa),
    (57.5, 61.35, shot_group),
    (61.35, 65.6, shot_problem),
    (65.6, 68.0, shot_tunnel),
    (68.0, 70.45, shot_route),
    (70.45, 74.0, shot_finale_a),
    (74.0, 77.9, shot_pullback),
    (77.9, 80.6, shot_finale_b),
    (80.6, 99.0, shot_finale_c),
]


def render_frame(t):
    ov = []
    for a, b, fn in SHOTS:
        if a <= t < b:
            img = fn(t, ov)
            break
    return np.clip(img, 0, 1), ov
