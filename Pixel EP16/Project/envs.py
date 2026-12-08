"""BioPixel EP16 — environments: skin surface, inflamed mound, body overview,
skin cross-section and the fictional microscopic follicle world."""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from pixlib import *

# ================================================================== SCALE 02 — external skin (side view)
SKY = [hx('#FBEBDD'), hx('#F7DDCB'), hx('#F0C7AE'), hx('#E9B699')]


@lru_cache(None)
def sky_img(variant=0):
    if variant == 1:  # dim, inflamed-zone haze
        return vgrad(W, H, [hx('#F3D3C4'), hx('#EBB8A6'), hx('#DD9C8C'), hx('#C9807A')])
    if variant == 2:  # pressure darkness
        return vgrad(W, H, [hx('#4A3048'), hx('#6A3C4E'), hx('#8C4E56'), hx('#A8645E')])
    return vgrad(W, H, SKY)


GROUND_W = 2600
GROUND_D = 260


@lru_cache(None)
def ground_tex():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:GROUND_D, 0:GROUND_W]
    field = np.clip(0.06 + (yy / GROUND_D) * 1.25 + rng.normal(0, 0.035, yy.shape), 0, 1)
    stops = [hx('#F7CDB1'), P['peach'], hx('#D99A7D'), P['brown'], hx('#94614F'), hx('#6E4539')]
    arr = dith(field, stops)
    m = (((xx + yy * 2) % 52 < 1) | ((xx - yy * 2) % 66 < 1)) & (yy > 6) & (yy < 70)
    arr[m] = hx('#C98B70')
    edge = (2.0 * np.sin(np.arange(GROUND_W) / 41.0) + 1.4 * np.sin(np.arange(GROUND_W) / 13.0 + 1)).astype(int) + 4
    alpha = np.where(yy >= edge[None, :], 255, 0).astype(np.uint8)
    rim = (yy == edge[None, :]) | (yy == edge[None, :] + 1)
    arr[rim] = hx('#FBDCC6')
    arr[(yy == edge[None, :] + 2)] = hx('#E9B394')
    img = Image.fromarray(np.dstack([arr, alpha]), 'RGBA')
    d = ImageDraw.Draw(img)
    pores = []
    x = 40
    r2 = np.random.default_rng(11)
    while x < GROUND_W - 40:
        y = int(edge[x]) + 3
        w_ = int(r2.integers(4, 8))
        e(d, x, y + 1, w_, 2, fill=hx('#9C6552'))
        e(d, x, y + 1, w_ - 2, 1, fill=hx('#6E4539'))
        d.line([(x - w_ + 1, y + 3), (x + w_ - 1, y + 3)], fill=hx('#F3C5A9'))
        pores.append((x, y, bool(r2.random() < 0.62), float(r2.uniform(150, 330)), float(r2.uniform(-0.5, 0.6)),
                      int(r2.integers(3, 6))))
        x += int(r2.integers(55, 110))
    return img, edge, pores


def draw_skin(base, camx, gy, t, hair_scale=1.0, far=True, sky=0, dust=True, mound=None, hair_skip=()):
    """camx: world x at screen left. gy: screen y of skin surface."""
    base.paste(Image.fromarray(sky_img(sky)), (0, 0))
    d = ImageDraw.Draw(base)
    # far hairs (parallax 0.45, lighter)
    if far:
        for k in range(14):
            wx = k * 97 + 30
            sx = (wx - camx * 0.45) % (W + 200) - 100
            draw_hair(d, sx, gy + 2, 140 + 90 * hr(k, 3), (hr(k, 4) - 0.5), 2, t, k,
                      col=hx('#C59680'), out=hx('#B78670'), hi=hx('#D5A792'))
    # dust motes
    if dust:
        for k in range(26):
            px = (hr(k, 1) * (W + 60) - camx * 0.6 + t * (6 + 8 * hr(k, 2))) % (W + 60) - 30
            py = (hr(k, 5) * gy + math.sin(t * 0.8 + k) * 6)
            c = hx('#FFF6EC') if k % 3 else hx('#E8C2AA')
            d.rectangle([px, py, px + (1 if k % 4 else 2) - 1, py + (1 if k % 4 else 2) - 1], fill=c)
    if mound is not None:
        mound(base)
    tex, edge, pores = ground_tex()
    ox = int(camx)
    crop = tex.crop((ox, 0, ox + W, GROUND_D))
    base.paste(crop, (0, int(gy) - 4), crop)
    if gy - 4 + GROUND_D < H:
        d.rectangle([0, gy - 4 + GROUND_D, W, H], fill=hx('#6E4539'))
    # near hairs rooted in pores
    for i, (px, py, has, hgt, lean, th) in enumerate(pores):
        if not has or i in hair_skip:
            continue
        sx = px - camx
        if -120 < sx < W + 120:
            draw_hair(d, sx, gy - 4 + py - 1, hgt * hair_scale, lean, max(2, int(th * hair_scale)), t, i)
    return d


# ------------------------------------------------------------------ the inflamed "red mountain"
@lru_cache(64)
def mound_arr(hw, h, press=0):
    """returns RGBA numpy of an inflamed bump, width 2*hw, height h+6 ; base at bottom row."""
    hw = int(hw)
    h = int(h)
    Wm = 2 * hw
    Hm = h + 8
    yy, xx = np.mgrid[0:Hm, 0:Wm]
    dx = (xx - hw + 0.5) / hw
    prof = h * np.clip(1 - dx ** 2, 0, 1) ** 1.45
    if press:
        prof = prof * (1 - 0.18 * press * np.exp(-(dx / 0.35) ** 2))
    top = (Hm - 2) - prof
    inside = yy >= top
    red = np.clip(1.25 * (1 - np.abs(dx) ** 1.6), 0, 1)
    hfrac = np.clip((Hm - 2 - yy) / max(h, 1), 0, 1)
    slope = np.gradient(prof[0])
    light = np.clip(0.5 + 0.9 * np.tanh(slope[None, :] * 0.8) * 0.5 - (1 - hfrac) * 0.15, 0, 1)
    # colour index: redness determines hue ramp, light picks within ramp
    stops_dark = [hx('#B97C65'), hx('#B5525A'), P['burg'], hx('#4F2234')]
    stops_mid = [P['peach'], P['red'], hx('#A8404B'), P['burg']]
    stops_lit = [hx('#F2BB9C'), P['coral'], P['red'], hx('#A8404B')]
    cd = dith(red, stops_dark)
    cm = dith(red, stops_mid)
    cli = dith(red, stops_lit)
    th = bayer(Hm, Wm)
    sel = np.where(light[..., None] > 0.62 + (th[..., None] - 0.5) * 0.25, cli,
                   np.where(light[..., None] > 0.32 + (th[..., None] - 0.5) * 0.25, cm, cd))
    rim = inside & (yy < top + 2)
    sel[rim] = np.where((red[rim] > 0.5)[:, None], np.array(P['coral'], np.uint8)[None, :],
                        np.array(hx('#F7CDB1'), np.uint8)[None, :])
    alpha = np.where(inside, 255, 0).astype(np.uint8)
    return np.dstack([sel, alpha]).astype(np.uint8)


def draw_mound(base, cx, gy, hw, h, t, press=0.0, hair=True, opening=True, glow=0.0):
    arr = mound_arr(int(hw), int(h), round(press, 2))
    img = Image.fromarray(arr, 'RGBA')
    x0 = int(cx - hw)
    y0 = int(gy - arr.shape[0] + 3)
    base.paste(img, (x0, y0), img)
    d = ImageDraw.Draw(base)
    topy = gy - h * (1 - 0.18 * press) + 4
    # skin furrows on the mound
    for k in range(6):
        fx = cx + (k - 2.5) * hw * 0.28
        dxn = (fx - cx) / hw
        fy = gy - h * max(0, 1 - dxn ** 2) ** 1.45 + 10 + k % 2 * 6
        if fy < gy - 8:
            d.arc([fx - 10, fy, fx + 10, fy + 8], 200, 340, fill=mul(P['red'], 0.82))
    # hairs on slopes
    if hair:
        for k, side in enumerate((-0.72, -0.45, 0.5, 0.78)):
            hx_ = cx + side * hw
            hy_ = gy - h * max(0, 1 - side ** 2) ** 1.45 + 3
            draw_hair(d, hx_, hy_, h * 0.55 + 30, side * 1.2, max(2, int(hw / 90)), t, k)
    if opening:
        # pale-gold whitehead at the summit + follicle opening with hair shaft
        ww = max(6, hw * 0.16)
        e(d, cx, topy + ww * 0.25, ww + 1, ww * 0.45 + 1, fill=hx('#C9A65A'))
        e(d, cx, topy + ww * 0.25, ww, ww * 0.45, fill=P['gold'])
        e(d, cx - ww * 0.3, topy + ww * 0.12, ww * 0.35, ww * 0.12, fill=hx('#FFF6DA'))
        e(d, cx + ww * 0.15, topy + ww * 0.28, max(2, ww * 0.28), max(1, ww * 0.13), fill=hx('#5A2A36'))
        draw_hair(d, cx + ww * 0.15, topy + ww * 0.25, h * 0.7 + 20, 0.5, max(2, int(hw / 80)), t, 9)
    return topy


# ================================================================== SCALE 01 — neutral body overview
@lru_cache(None)
def overview_img():
    bg = Image.fromarray(vgrad(W, H, [hx('#3E4C66'), P['cool'], hx('#6E7F98'), hx('#7F8EA6')]))
    d = ImageDraw.Draw(bg)
    for k in range(0, H, 16):
        d.line([(0, k), (W, k)], fill=hx('#5C6D88') if k % 32 else hx('#62738E'))
    cx = 180
    SK = hx('#B97C65'); SKS = hx('#97604F'); SKO = hx('#4A2F2A')
    SH = hx('#3D4A6B'); SHL = hx('#55648A'); SHO = hx('#1E2436')
    # legs
    for sgn in (-1, 1):
        lx = cx + sgn * 48
        d.polygon([(lx - 44, 380), (lx + 44, 380), (lx + 36, 660), (lx - 34, 660)], fill=SKO)
        d.polygon([(lx - 42, 380), (lx + 42, 380), (lx + 34, 660), (lx - 32, 660)], fill=SK)
        d.polygon([(lx + sgn * 20, 380), (lx + sgn * 42, 380), (lx + sgn * 34, 660), (lx + sgn * 14, 660)], fill=SKS)
    # torso (back view, simplified, clothed)
    d.polygon([(cx - 70, 40), (cx + 70, 40), (cx + 84, 150), (cx - 84, 150)], fill=SKO)
    d.polygon([(cx - 68, 40), (cx + 68, 40), (cx + 82, 150), (cx - 82, 150)], fill=SK)
    d.line([(cx, 46), (cx, 146)], fill=SKS, width=2)  # spine groove
    # shorts
    pts = [(cx - 86, 140), (cx + 86, 140), (cx + 100, 250), (cx + 98, 400), (cx + 6, 410), (cx, 360),
           (cx - 6, 410), (cx - 98, 400), (cx - 100, 250)]
    d.polygon([(x, y + 1) for x, y in pts], fill=SHO)
    d.polygon(pts, fill=SH)
    d.polygon([(cx - 80, 160), (cx - 20, 160), (cx - 26, 380), (cx - 90, 380)], fill=SHL)
    d.rectangle([cx - 86, 140, cx + 86, 156], fill=hx('#2C3550'))
    d.line([(cx, 158), (cx, 356)], fill=SHO, width=1)  # seam
    d.line([(cx + 60, 176), (cx + 60, 230)], fill=hx('#2C3550'), width=1)  # pocket
    d.line([(cx + 60, 176), (cx + 88, 176)], fill=hx('#2C3550'), width=1)
    return bg


# ================================================================== SCALE 03a — skin cross-section diagram
XS = dict(top=176, cx=180, x0=20, x1=340, de=410, hy=478)


@lru_cache(None)
def cross_img(mode):
    top, cx, x0, x1, de, hy = XS['top'], XS['cx'], XS['x0'], XS['x1'], XS['de'], XS['hy']
    bg = vgrad(W, H, [hx('#191B2C'), hx('#22223A'), hx('#191B2C')])
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)
    for x in range(0, W, 20):
        d.line([(x, 0), (x, H)], fill=hx('#1E2236'))
    for y in range(0, H, 20):
        d.line([(0, y), (W, y)], fill=hx('#1E2236'))
    bump = {'normal': 8, 'clogged': 14, 'inflamed': 34}[mode]
    bw = 105 if mode != 'inflamed' else 130

    def surf(x):
        dx = (x - cx) / bw
        return top - bump * max(0, 1 - dx * dx) ** 2

    arr = np.array(img)
    yy, xx = np.mgrid[0:H, 0:W]
    s = np.array([surf(x) for x in range(W)])[None, :]
    depth = yy - s
    inside = (xx >= x0) & (xx <= x1) & (depth >= 0) & (yy <= hy)
    epi = inside & (depth < 24)
    derm = inside & (depth >= 24) & (yy < de)
    hypo = inside & (yy >= de)
    rng = np.random.default_rng(5)
    nz = rng.normal(0, 0.06, (H, W))
    arr[epi] = dith(np.clip(depth / 24 + nz, 0, 1), [hx('#F6CFB6'), P['peach'], hx('#D9927B')])[epi]
    arr[derm] = dith(np.clip(0.5 + nz * 3, 0, 1), [hx('#E7A291'), hx('#DC9284'), hx('#CF8379')])[derm]
    arr[hypo] = dith(np.clip(0.45 + nz * 2, 0, 1), [hx('#F6DFA8'), P['gold'], hx('#E2C383')])[hypo]
    # inflammation tint
    if mode in ('clogged', 'inflamed'):
        k = 0.35 if mode == 'clogged' else 0.85
        rad = 95 if mode == 'clogged' else 140
        dist = np.sqrt((xx - cx) ** 2 + ((yy - 250) * 0.9) ** 2)
        a = np.clip(1 - dist / rad, 0, 1) * k
        target = np.array(P['crimson'], np.float32)
        tint = inside & (a > bayer(H, W) * 0.9)
        f = arr.astype(np.float32)
        f[tint] = f[tint] * 0.45 + target * 0.55
        arr = f.astype(np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # collagen fibres
    for k in range(16):
        y = 240 + k * 10 + (k % 3) * 3
        pts = [(x, y + 3 * math.sin(x / 11 + k)) for x in range(x0 + 4, x1 - 4, 4)]
        d.line(pts, fill=hx('#EDB0A0') if mode != 'inflamed' else hx('#E0948C'))
    # fat cells
    for k in range(18):
        fx = x0 + 10 + k * 18 + (k % 2) * 6
        for j in range(3):
            fy = de + 10 + j * 22 + (k % 2) * 8
            if fy < hy - 6:
                d.ellipse([fx - 8, fy - 8, fx + 8, fy + 8], outline=hx('#D2AE6C'))
    # epidermis top rim
    d.line([(x, surf(x)) for x in range(x0, x1 + 1)], fill=hx('#FBE0CE'), width=1)
    d.line([(x, surf(x) - 1) for x in range(x0, x1 + 1)], fill=hx('#7A4B45'), width=1)
    # follicle canal
    ty = surf(cx)
    canal = []
    for y in range(int(ty), 372):
        f_ = (y - ty) / (372 - ty)
        canal.append((y, 11 - 4 * f_))
    sheath = hx('#A9565A') if mode != 'inflamed' else hx('#93404E')
    for y, w_ in canal:
        d.line([(cx - w_ - 3, y), (cx + w_ + 3, y)], fill=sheath)
    for y, w_ in canal:
        d.line([(cx - w_, y), (cx + w_, y)], fill=hx('#F3C9B2'))
    e(d, cx, 384, 18, 16, fill=sheath)
    e(d, cx, 384, 15, 13, fill=hx('#C26B62'))
    e(d, cx, 390, 7, 6, fill=hx('#EE9A88'))
    # sebaceous gland
    gx, gy = cx - 40, 262
    for ox, oy, rr in ((0, 0, 11), (-12, 8, 9), (-6, -10, 9), (-16, -4, 8), (4, 12, 8)):
        e(d, gx + ox, gy + oy, rr + 1, rr + 1, fill=hx('#9A6B2A'))
    for ox, oy, rr in ((0, 0, 11), (-12, 8, 9), (-6, -10, 9), (-16, -4, 8), (4, 12, 8)):
        e(d, gx + ox, gy + oy, rr, rr, fill=hx('#E8BE62'))
        e(d, gx + ox - 2, gy + oy - 2, rr * 0.45, rr * 0.45, fill=hx('#F6DC98'))
    d.line([(gx + 8, gy - 4), (cx - 9, gy - 18)], fill=hx('#E8BE62'), width=5)
    # hair shaft
    hpts = [(cx + 1 + 0.002 * (380 - y) ** 1.6 * (1 if y < ty else 0), y) for y in range(380, int(ty) - 70, -3)]
    d.line(hpts, fill=HAIR_O, width=6)
    d.line(hpts, fill=HAIR, width=4)
    labels = dict(surface=(x1 - 40, surf(x1 - 40)), follicle=(cx + 9, 330), gland=(gx - 14, gy),
                  shaft=(hpts[-12][0], hpts[-12][1]), bulb=(cx + 14, 388))
    if mode in ('clogged', 'inflamed'):
        # plug of oil + dead skin cells blocking the canal
        rr = np.random.default_rng(9)
        for y, w_ in canal:
            if y < ty + 78:
                for x in range(int(cx - w_), int(cx + w_) + 1):
                    v = rr.random()
                    c = hx('#E8BE62') if v < 0.42 else (hx('#EADBC4') if v < 0.8 else hx('#C9A87E'))
                    d.point((x, y), fill=c)
        for k in range(7):  # flakes outlines
            fy = ty + 8 + k * 10
            d.line([(cx - 8, fy), (cx + 8, fy + 2)], fill=hx('#9C7F68'))
        for k in range(8):  # bacteria
            bx_ = cx - 6 + hr(k, 1) * 12
            by_ = ty + 12 + hr(k, 2) * 60
            d.rectangle([bx_, by_, bx_ + 2, by_ + 1], fill=P['moss'] if k % 2 else P['teal'])
        labels['plug'] = (cx + 11, ty + 36)
        labels['oil'] = (cx - 9, ty + 20)
    if mode == 'inflamed':
        # pustule: pale-gold collection near the top (stylised, non-graphic)
        e(d, cx, ty + 16, 30, 17, fill=hx('#C9A65A'))
        e(d, cx, ty + 16, 28, 15, fill=P['gold'])
        for k in range(14):
            px_ = cx - 22 + hr(k, 7) * 44
            py_ = ty + 8 + hr(k, 8) * 16
            d.ellipse([px_ - 2, py_ - 2, px_ + 2, py_ + 2], outline=hx('#D8BC7A'), fill=hx('#FBEBC0'))
        # white blood cells migrating in
        for k in range(16):
            ang = hr(k, 3) * 6.28
            dist = 34 + hr(k, 4) * 60
            wx_ = cx + math.cos(ang) * dist * 1.2
            wy_ = 270 + math.sin(ang) * dist
            if surf(wx_) + 10 < wy_ < de - 6:
                e(d, wx_, wy_, 5, 5, fill=hx('#6C9AB8'))
                e(d, wx_, wy_, 4, 4, fill=hx('#EAF4F8'))
                d.point((wx_ - 1, wy_ + 1), fill=WBC_NUC)
                d.point((wx_ + 1, wy_), fill=WBC_NUC)
        labels['pus'] = (cx + 26, ty + 12)
        labels['inflam'] = (cx + 70, 300)
        labels['wbc'] = (cx - 70, 300)
    # scanner frame
    fr = hx('#7FA8C9')
    d.rectangle([x0 - 4, top - 84, x1 + 4, hy + 4], outline=hx('#3A4766'))
    for (ax, ay, sx_, sy_) in ((x0 - 4, top - 84, 1, 1), (x1 + 4, top - 84, -1, 1), (x0 - 4, hy + 4, 1, -1),
                               (x1 + 4, hy + 4, -1, -1)):
        d.line([(ax, ay), (ax + sx_ * 14, ay)], fill=fr, width=2)
        d.line([(ax, ay), (ax, ay + sy_ * 14)], fill=fr, width=2)
    return np.array(img), labels


def follicle_entry_y(mode):
    top, cx = XS['top'], XS['cx']
    bump = {'normal': 8, 'clogged': 14, 'inflamed': 34}[mode]
    return top - bump


# ================================================================== SCALE 03b — fictional microscopic follicle world
MPAL = {
    'C': dict(bg=[hx('#3A2132'), P['maroon'], hx('#5A3447'), hx('#3A2132')], blob=hx('#5E384B'),
              wall=hx('#2C1A28'), wall2=hx('#3A2333'), rim=P['amber'], rim2=hx('#9C5B3E'),
              flake=hx('#D9BFA8'), flake_sh=hx('#A88D7E'), flake_o=hx('#5E4350'),
              seb=P['amber'], seb_hi=P['gold'], seb_o=hx('#7A4F2A'), b1=P['moss'], b2=P['teal'],
              parts=[P['amber'], P['gold'], P['coral']], vig=0.5),
    'D': dict(bg=[hx('#221E3C'), P['violet'], hx('#3F3563'), hx('#221E3C')], blob=hx('#463A6C'),
              wall=hx('#1C1830'), wall2=hx('#2A2346'), rim=P['crimson'], rim2=hx('#7A3A5A'),
              flake=hx('#CDBCCB'), flake_sh=hx('#8F7FA0'), flake_o=hx('#3D3358'),
              seb=hx('#C99A4A'), seb_hi=hx('#EFD49A'), seb_o=hx('#6A4630'), b1=P['moss'], b2=P['teal'],
              parts=[P['ice'], P['pearl2'], P['crimson']], vig=0.5),
    'E': dict(bg=[hx('#1A1428'), P['midnight'], hx('#3A2240'), hx('#1A1428')], blob=hx('#46284A'),
              wall=hx('#140D1E'), wall2=hx('#221530'), rim=P['orange'], rim2=P['bcrimson'],
              flake=hx('#E6C6AE'), flake_sh=hx('#A88072'), flake_o=hx('#4A2A3A'),
              seb=hx('#E0A048'), seb_hi=P['wwhite'], seb_o=hx('#7A3F2A'), b1=P['moss'], b2=P['teal'],
              parts=[P['orange'], P['bcrimson'], P['wwhite']], vig=0.55),
}
FAR_W = W + 900
MID_W = W + 1700


@lru_cache(None)
def micro_layers(key):
    p = MPAL[key]
    rng = np.random.default_rng(21)
    far = Image.fromarray(vgrad(FAR_W, H, p['bg']))
    d = ImageDraw.Draw(far)
    for k in range(90):  # distant cells / tissue
        x = rng.uniform(0, FAR_W)
        y = rng.uniform(60, 560)
        r = rng.uniform(10, 34)
        d.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], outline=p['blob'])
        if k % 3 == 0:
            d.ellipse([x - r * 0.3, y - r * 0.25, x + r * 0.3, y + r * 0.25], fill=p['blob'])
    mid = Image.new('RGBA', (MID_W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(mid)
    # keratin flakes (dead skin cells) in stacks
    for k in range(46):
        x = rng.uniform(0, MID_W)
        y = rng.uniform(150, 480)
        n = int(rng.integers(2, 6))
        for j in range(n):
            w_ = rng.uniform(22, 46)
            h_ = rng.uniform(6, 10)
            ox = rng.uniform(-6, 6)
            oy = -j * (h_ - 2)
            pts = [(x + ox - w_ / 2, y + oy), (x + ox - w_ / 2 + 5, y + oy - h_ / 2), (x + ox + w_ / 2 - 3, y + oy - h_ / 2 - 1),
                   (x + ox + w_ / 2, y + oy + 1), (x + ox + w_ / 2 - 5, y + oy + h_ / 2), (x + ox - w_ / 2 + 4, y + oy + h_ / 2)]
            d.polygon(pts, fill=p['flake_o'])
            d.polygon([(px_, py_ - 1) for px_, py_ in pts[:3]] + [(px_ - 1, py_ - 1) for px_, py_ in pts[3:]], fill=p['flake'])
            d.line([pts[4], pts[5]], fill=p['flake_sh'])
            e(d, x + ox, y + oy, 2, 1, fill=p['flake_sh'])
    # sebum globules (oil)
    for k in range(30):
        x = rng.uniform(0, MID_W)
        y = rng.uniform(140, 500)
        r = rng.uniform(5, 20)
        e(d, x, y, r + 1, r + 1, fill=p['seb_o'])
        e(d, x, y, r, r, fill=p['seb'])
        e(d, x + r * 0.15, y + r * 0.2, r * 0.75, r * 0.7, fill=mul(p['seb'], 0.85))
        e(d, x - r * 0.35, y - r * 0.4, r * 0.3, r * 0.18, fill=p['seb_hi'])
        d.point((x + r * 0.4, y - r * 0.5), fill=(255, 255, 255))
    # bacterial colonies
    for k in range(16):
        x = rng.uniform(0, MID_W)
        y = rng.uniform(170, 470)
        for j in range(int(rng.integers(6, 15))):
            bx = x + rng.normal(0, 9)
            by = y + rng.normal(0, 6)
            c = p['b1'] if rng.random() < 0.5 else p['b2']
            d.rounded_rectangle([bx - 3, by - 2, bx + 3, by + 2], radius=2, fill=mul(c, 0.45))
            d.rounded_rectangle([bx - 2, by - 1, bx + 2, by + 1], radius=1, fill=c)
    return far, mid, vignette(p['vig'])


def wall_edges(xw, seed=0):
    yt = 92 + 14 * np.sin(xw / 47.0 + seed) + 8 * np.sin(xw / 19.0 + 2 * seed) + 4 * np.sin(xw / 7.3)
    yb = 562 + 12 * np.sin(xw / 53.0 + 1 + seed) + 8 * np.sin(xw / 23.0 + 3) + 4 * np.sin(xw / 8.1 + 1)
    return yt, yb


def draw_micro(key, cam, t, squeeze=0.0, wobble=0.0, camy=0.0, walls=True):
    far, mid, vig = micro_layers(key)
    p = MPAL[key]
    base = Image.new('RGB', (W, H))
    fx = int(cam * 0.35) % (FAR_W - W)
    base.paste(far.crop((fx, 0, fx + W, H)), (0, int(camy * 0.35)))
    if camy:
        base.paste(far.crop((fx, 0, fx + W, H)), (0, int(camy * 0.35) - H))
    mx = int(cam * 0.7) % (MID_W - W)
    mc = mid.crop((mx, 0, mx + W, H))
    base.paste(mc, (0, int(camy * 0.7)), mc)
    if camy:
        base.paste(mc, (0, int(camy * 0.7) - H), mc)
    d = ImageDraw.Draw(base)
    if walls:
        xs = np.arange(-4, W + 8, 4)
        xw = xs + cam
        yt, yb = wall_edges(xw)
        yt = yt + squeeze * 120 + wobble * 6 * np.sin(xw / 15.0 + t * 20)
        yb = yb - squeeze * 120 - wobble * 6 * np.sin(xw / 17.0 + t * 23)
        top = [(int(x), int(y)) for x, y in zip(xs, yt)]
        bot = [(int(x), int(y)) for x, y in zip(xs, yb)]
        d.polygon([(-4, -4)] + top + [(W + 8, -4)], fill=p['wall'])
        d.polygon([(-4, H + 4)] + bot + [(W + 8, H + 4)], fill=p['wall'])
        d.line([(x, y - 5) for x, y in top], fill=p['wall2'], width=3)
        d.line([(x, y + 5) for x, y in bot], fill=p['wall2'], width=3)
        d.line(top, fill=p['rim2'], width=3)
        d.line(bot, fill=p['rim2'], width=3)
        d.line([(x, y + 1) for x, y in top], fill=p['rim'], width=1)
        d.line([(x, y - 1) for x, y in bot], fill=p['rim'], width=1)
        # wall cells texture (world-locked)
        k0 = int(cam // 26)
        for k in range(k0 - 1, k0 + W // 26 + 2):
            sx = k * 26 - cam + hr(k, 1) * 10
            i = int(np.clip((sx + 4) // 4, 0, len(top) - 1))
            ty_ = top[i][1] - 12 - hr(k, 2) * 30
            by_ = bot[i][1] + 12 + hr(k, 3) * 30
            e(d, sx, ty_, 6, 4, outline=p['wall2'])
            e(d, sx + 7, by_, 6, 4, outline=p['wall2'])
    return base, vig


def particles(d, t, n, seed, cols, vx=-8.0, vy=-4.0, area=(0, 80, W, 540), size=1, speed=1.0, cam=0.0):
    x0, y0, x1, y1 = area
    ww, hh = x1 - x0, y1 - y0
    for k in range(n):
        sp = 0.5 + hr(seed, k)
        px = x0 + (hr(seed, k, 1) * ww + (vx * sp * t - cam) * speed) % ww
        py = y0 + (hr(seed, k, 2) * hh + vy * sp * t * speed + math.sin(t * 2 + k) * 3) % hh
        c = cols[k % len(cols)]
        s = size + (1 if k % 5 == 0 else 0)
        d.rectangle([px, py, px + s - 1, py + s - 1], fill=c)
