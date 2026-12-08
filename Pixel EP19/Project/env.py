"""BioPixel EP19 environments: dining room, table surfaces, floor, route, colony, tunnels, queen's chamber."""
import math
import numpy as np
from PIL import Image, ImageDraw
from bp import *

RNG = np.random.default_rng(19)

# ================================================================ DINING ROOM PANORAMA (insect-level, out of focus)
TABLE_LINE = 470  # y of the table horizon inside the panorama


def build_room_pano(w=1600):
    a = vgrad(H, w, [(0, hx('#5a3a2c')), (0.35, hx('#a0683f')), (0.62, hx('#d8a060')), (0.74, hx('#c58a52')), (1, hx('#6e4632'))], levels=5)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img, 'RGBA')
    # window with warm daylight + mullions
    for wx in (90, 900):
        R(d, wx, 60, wx + 220, 330, (245, 233, 206, 255))
        glow = radial(H, w, wx + 110, 195, 260)
        arr = np.array(img)
        dither_blend(arr, glow * 0.55, hx('#F5E9CE'))
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img, 'RGBA')
        R(d, wx, 60, wx + 220, 330, (250, 240, 214, 255))
        R(d, wx + 106, 60, wx + 114, 330, (196, 140, 92, 255))
        R(d, wx, 190, wx + 220, 198, (196, 140, 92, 255))
        R(d, wx - 8, 52, wx + 228, 60, (150, 98, 66, 255))
        R(d, wx - 8, 330, wx + 228, 340, (150, 98, 66, 255))
        # curtain
        R(d, wx - 30, 40, wx + 10, 360, (134, 62, 52, 255))
        R(d, wx + 210, 40, wx + 250, 360, (134, 62, 52, 255))
        for k in range(4):
            R(d, wx - 26 + k * 10, 40, wx - 24 + k * 10, 360, (110, 48, 42, 255))
            R(d, wx + 214 + k * 10, 40, wx + 216 + k * 10, 360, (110, 48, 42, 255))
    # pendant lamps
    for lx in (520, 1300):
        L(d, [(lx, 0), (lx, 70)], (60, 40, 30, 255), 2)
        P(d, [(lx - 40, 110), (lx - 18, 70), (lx + 18, 70), (lx + 40, 110)], (70, 52, 40, 255))
        arr = np.array(img)
        dither_blend(arr, radial(H, w, lx, 120, 150) * 0.7, hx('#FFE0A2'))
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img, 'RGBA')
        E(d, lx, 112, 22, 6, (255, 240, 200, 255))
    # framed picture
    R(d, 1100, 120, 1210, 210, (90, 60, 40, 255))
    R(d, 1106, 126, 1204, 204, (120, 150, 120, 255))
    P(d, [(1106, 204), (1140, 160), (1170, 190), (1204, 150), (1204, 204)], (80, 110, 80, 255))
    # wainscot band below window line
    R(d, 0, 380, w, 386, (120, 76, 50, 255))
    # giant table-top objects (insect scale) sitting on the table line
    # glass
    gx = 300
    d.rectangle([gx, TABLE_LINE - 300, gx + 96, TABLE_LINE], fill=(200, 220, 228, 90))
    d.rectangle([gx + 10, TABLE_LINE - 290, gx + 18, TABLE_LINE - 10], fill=(255, 255, 255, 150))
    d.rectangle([gx + 78, TABLE_LINE - 290, gx + 82, TABLE_LINE - 10], fill=(255, 255, 255, 90))
    d.rectangle([gx, TABLE_LINE - 120, gx + 96, TABLE_LINE], fill=(232, 190, 120, 70))  # juice
    R(d, gx - 2, TABLE_LINE - 302, gx + 98, TABLE_LINE - 299, (225, 236, 240, 255))
    # plate rim
    d.ellipse([560, TABLE_LINE - 40, 860, TABLE_LINE + 22], fill=(238, 234, 222, 255))
    d.ellipse([590, TABLE_LINE - 30, 830, TABLE_LINE + 10], fill=(214, 206, 192, 255))
    d.ellipse([640, TABLE_LINE - 30, 760, TABLE_LINE - 14], fill=(170, 90, 50, 255))  # food
    # generic condom box (side view, insect scale)
    bx = 1020
    R(d, bx, TABLE_LINE - 150, bx + 200, TABLE_LINE, (196, 40, 64, 255))
    R(d, bx, TABLE_LINE - 150, bx + 200, TABLE_LINE - 140, (230, 80, 100, 255))
    R(d, bx, TABLE_LINE - 92, bx + 200, TABLE_LINE - 56, (250, 246, 238, 255))
    ptext(d, bx + 100 - ptext_w('CONDOMS', 4) // 2, TABLE_LINE - 84, 'CONDOMS', (196, 40, 64, 255), 4)
    R(d, bx + 196, TABLE_LINE - 150, bx + 200, TABLE_LINE, (140, 24, 44, 255))
    # takeout food container
    P(d, [(1290, TABLE_LINE - 130), (1470, TABLE_LINE - 130), (1450, TABLE_LINE), (1310, TABLE_LINE)], (226, 214, 190, 255))
    R(d, 1290, TABLE_LINE - 138, 1470, TABLE_LINE - 128, (206, 192, 164, 255))
    R(d, 1350, TABLE_LINE - 100, 1410, TABLE_LINE - 70, (170, 60, 40, 255))
    arr = np.array(img).astype(np.int16)
    # soften the far background by darkening edges (depth)
    return arr.astype(np.uint8)


def build_wood(w=1024, h=256, base=hx('#A66A42')):
    rng = np.random.default_rng(3)
    a = np.zeros((h, w, 3), np.float32)
    a[:] = base
    yy, xx = np.mgrid[0:h, 0:w]
    grain = np.sin(yy * 0.9 + np.sin(xx * 0.013 + yy * 0.05) * 3.0 + np.sin(xx * 0.004) * 6)
    band = (grain > 0.82)
    band2 = (grain < -0.9)
    a[band] = shade(base, 0.8)
    a[band2] = mix(base, hx('#E4B46D'), 0.35)
    # knots
    for _ in range(6):
        kx, ky = rng.integers(0, w), rng.integers(0, h)
        r = np.sqrt(((xx - kx) / 6.0) ** 2 + ((yy - ky) / 2.5) ** 2)
        a[(r > 1.2) & (r < 2.2)] = shade(base, 0.62)
        a[r < 1.0] = shade(base, 0.55)
    # plank seams
    for sx in range(0, w, 256):
        a[:, sx:sx + 2] = hx('#4B302B')
    # dithered speckle
    m = rng.random((h, w)) > 0.97
    a[m] = a[m] * 0.88
    return a.astype(np.uint8)


ROOM = None
WOOD = None
FLOORWOOD = None


def init():
    global ROOM, WOOD, FLOORWOOD
    ROOM = build_room_pano()
    WOOD = build_wood()
    FLOORWOOD = build_wood(base=hx('#6c4a36'))


def room_bg(arr, scroll, yshift=0, ytop=0, ybot=H, dark=0.0):
    pw = ROOM.shape[1]
    xs = (np.arange(W) + int(scroll)) % pw
    ys = np.clip(np.arange(ytop, ybot) - int(yshift), 0, H - 1)
    arr[ytop:ybot] = ROOM[ys][:, xs]
    if dark > 0:
        arr[ytop:ybot] = (arr[ytop:ybot] * (1 - dark)).astype(np.uint8)


def surface(arr, yg, scroll, tex=None, light=1.0, depth=120):
    """Perspective table/floor surface from screen row yg downwards."""
    tex = WOOD if tex is None else tex
    th, tw = tex.shape[:2]
    yg = int(yg)
    if yg >= H:
        return
    y0 = max(0, yg)
    rows = np.arange(y0, H)
    dz = (rows - yg + 4).astype(np.float32)
    k = 1.0 + dz / depth * 1.8  # closer rows move faster, texture stretched
    trow = (np.log1p(dz) * 40).astype(int) % th
    for i, y in enumerate(rows):
        xs = ((np.arange(W) - W / 2) / k[i] + scroll * 1.0 + W / 2).astype(int) % tw
        arr[y] = tex[trow[i], xs]
    # front lighting falloff toward horizon (dithered haze)
    hz = np.clip(1 - (rows - yg) / 40.0, 0, 1)[:, None] * np.ones((1, W))
    sub = arr[y0:H]
    m = hz * 0.55 > bayer(len(rows), W)
    sub[m] = (sub[m] * 0.82 + np.array(hx('#E4B46D')) * 0.18).astype(np.uint8)
    if light != 1.0:
        arr[y0:H] = np.clip(arr[y0:H] * light, 0, 255).astype(np.uint8)
    # horizon rim line
    if yg >= 0:
        arr[yg] = mix(hx('#F5E9CE'), hx('#A66A42'), 0.5)


# ================================================================ WIDE TABLE (overhead 3/4, procedural zoom)
TABLE_OBJS = None


def draw_table_wide(img, cx, cy, z, t, hero_pos=(0, 0), hero_draw=None):
    """Overhead view in table units. (cx,cy) world point at screen centre, z = px per unit."""
    d = ImageDraw.Draw(img, 'RGBA')

    def S(x, y):
        return (W / 2 + (x - cx) * z, H * 0.42 + (y - cy) * z)

    arr = np.array(img)
    # floor tiles
    fx0, fy0 = S(-1000, -1000)
    tile = 30 * z
    for yy in range(H):
        pass
    img.paste((54, 40, 38), [0, 0, W, H])
    d = ImageDraw.Draw(img, 'RGBA')
    if tile >= 3:
        ox, oy = S(0, 0)
        i0 = int(math.floor(-ox / tile)) - 1
        j0 = int(math.floor(-oy / tile)) - 1
        for i in range(i0, i0 + int(W / tile) + 3):
            for j in range(j0, j0 + int(H / tile) + 3):
                c = (62, 46, 42) if (i + j) % 2 else (70, 52, 46)
                R(d, ox + i * tile, oy + j * tile, ox + (i + 1) * tile - 1, oy + (j + 1) * tile - 1, c)
    # table shadow + top
    x0, y0 = S(-120, -170)
    x1, y1 = S(120, 170)
    d.rectangle([x0 + 6 * z, y0 + 8 * z, x1 + 6 * z, y1 + 8 * z], fill=(20, 12, 14, 150))
    R(d, x0, y0, x1, y1 + 6 * z, hx('#6e4228'))  # front edge thickness
    R(d, x0, y0, x1, y1, hx('#A66A42'))
    # wood grain lines (planks along x)
    step = 6
    for k in range(-170, 171, step):
        gy = S(0, k)[1]
        if -2 <= gy <= H + 2 and (gy - y0) > 0:
            col = hx('#8f5a37') if (k // step) % 3 else hx('#b97c50')
            L(d, [(x0, gy), (x1, gy)], col, 1)
            if z > 2.5:
                # subtle wavy grain
                for gxk in range(-120, 121, 12):
                    sx, sy = S(gxk, k + 2.5)
                    R(d, sx, sy, sx + z * 3, sy, hx('#96603b'))
    for k in range(-170, 171, 48):
        gy = S(0, k)[1]
        L(d, [(x0, gy), (x1, gy)], hx('#4B302B'), max(1, z * 0.4))
    # objects
    def plate(px, py, r, food=None):
        a, b = S(px, py)
        E(d, a + 2 * z, b + 3 * z, r * z, r * z * 0.92, (60, 30, 20, 120))
        E(d, a, b, r * z, r * z * 0.92, (238, 234, 224), (150, 140, 128))
        E(d, a, b, r * z * 0.7, r * z * 0.64, (222, 214, 200))
        if food:
            for fx_, fy_, fr, fc in food:
                E(d, a + fx_ * z, b + fy_ * z, fr * z, fr * z * 0.8, fc, shade(fc, 0.6))
    plate(-60, -90, 34, [(-6, -4, 12, (180, 92, 48)), (10, 8, 9, (110, 150, 70)), (8, -12, 6, (230, 200, 120))])
    plate(55, 100, 30, [(0, 0, 14, (200, 140, 70)), (-10, 10, 5, (170, 60, 40))])
    plate(-50, 110, 26, [(0, 2, 10, (240, 220, 170))])
    # glass
    a, b = S(70, -110)
    E(d, a + 2 * z, b + 2 * z, 12 * z, 11 * z, (40, 20, 10, 110))
    E(d, a, b, 12 * z, 11 * z, (200, 226, 236), (120, 150, 160))
    E(d, a, b, 9 * z, 8 * z, (230, 180, 100))
    E(d, a - 4 * z, b - 4 * z, 2 * z, 2 * z, (255, 255, 255))
    # food containers (takeout boxes)
    for (bx_, by_, w_, h_) in ((-95, 10, 34, 26), (80, -30, 28, 34)):
        p0 = S(bx_, by_)
        p1 = S(bx_ + w_, by_ + h_)
        R(d, p0[0] + 2 * z, p0[1] + 3 * z, p1[0] + 2 * z, p1[1] + 3 * z, (40, 20, 10, 110))
        R(d, p0[0], p0[1], p1[0], p1[1], (226, 214, 190))
        R(d, p0[0], p0[1], p1[0], p0[1] + 3 * z, (206, 192, 164))
        R(d, p0[0] + 6 * z, p0[1] + 8 * z, p1[0] - 6 * z, p1[1] - 6 * z, (200, 110, 60))
    # bread / snack fragments + crumbs + sauce marks
    a, b = S(-20, 30)
    E(d, a, b, 14 * z, 9 * z, (214, 160, 92), (120, 76, 40))
    E(d, a - 2 * z, b - 2 * z, 10 * z, 6 * z, (238, 210, 150))
    for (sx_, sy_, sr) in ((25, -20, 5), (-30, -30, 3.5), (-75, 55, 4)):
        a, b = S(sx_, sy_)
        E(d, a, b, sr * z, sr * z * 0.6, (150, 40, 30, 200))
        E(d, a + sr * z * 0.8, b + sr * z * 0.3, sr * z * 0.35, sr * z * 0.3, (150, 40, 30, 200))
    for i in range(40):
        rr = np.random.default_rng(100 + i)
        px, py = rr.uniform(-100, 100), rr.uniform(-140, 140)
        a, b = S(px, py)
        cr = max(0.6, rr.uniform(0.6, 1.6) * z)
        if -10 < a < W + 10 and -10 < b < H + 10:
            draw_crumb(d, a, b, cr, seed=i)
    # generic condom box (overhead 3/4)
    bxw, byw = 32, 6
    p0 = S(bxw, byw)
    p1 = S(bxw + 34, byw + 22)
    dz = 8 * z
    R(d, p0[0] + 3 * z, p0[1] + 3 * z, p1[0] + 3 * z, p1[1] + 3 * z + dz, (40, 20, 10, 120))
    R(d, p0[0], p0[1] + dz, p1[0], p1[1] + dz, (150, 26, 46))  # front face
    R(d, p0[0], p0[1], p1[0], p1[1], (196, 40, 64))  # top
    R(d, p0[0], p0[1] + (p1[1] - p0[1]) * 0.32, p1[0], p0[1] + (p1[1] - p0[1]) * 0.7, (250, 246, 238))
    sc = max(1, int((p1[0] - p0[0]) / 32))
    tw = ptext_w('CONDOMS', sc)
    ptext(d, (p0[0] + p1[0]) / 2 - tw / 2, (p0[1] + p1[1]) / 2 - 2.5 * sc, 'CONDOMS', (196, 40, 64), sc)
    # hero
    hx_, hy_ = S(*hero_pos)
    if hero_draw:
        hero_draw(img, hx_, hy_, z)
    return S


# ================================================================ UNDERGROUND COLONY (cross-section)
CW, CH = 400, 1240
COLONY = None
COLONY_FG = None
COLONY_PATHS = []
BROOD = []
FOOD = []
GUARDS = []


def _carve():
    m = Image.new('L', (CW, CH), 0)
    d = ImageDraw.Draw(m)
    paths = []

    def tunnel(pts, w=16):
        w = int(w * 1.6)
        d.line(pts, fill=255, width=w, joint='curve')
        for p in pts:
            d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=255)
        paths.append(pts)

    # entrance shaft from surface
    tunnel([(200, 30), (200, 70), (170, 110), (215, 160), (190, 210), (200, 250)], 18)
    # gallery A (entrance tunnels)
    tunnel([(20, 260), (110, 252), (200, 258), (290, 250), (380, 262)], 18)
    tunnel([(110, 252), (90, 300), (110, 350)], 14)
    tunnel([(290, 250), (320, 320), (300, 420)], 14)
    # food chamber (B)
    d.ellipse([30, 330, 200, 450], fill=255)
    # brood chamber (C)
    d.ellipse([200, 430, 390, 560], fill=255)
    # gallery 2 – the marching highway
    tunnel([(115, 445), (120, 520), (60, 600), (130, 650)], 14)
    tunnel([(0, 660), (130, 650), (260, 664), (400, 652)], 18)
    tunnel([(300, 555), (330, 610), (320, 658)], 14)
    # deeper network
    tunnel([(70, 660), (40, 740), (90, 820), (60, 900)], 14)
    tunnel([(330, 660), (360, 750), (300, 830), (340, 900)], 14)
    tunnel([(0, 905), (120, 900), (230, 910), (400, 898)], 16)
    d.ellipse([130, 740, 260, 830], fill=255)  # storage chamber
    tunnel([(200, 830), (200, 900)], 14)
    tunnel([(200, 905), (180, 980), (220, 1050), (200, 1110)], 16)
    d.ellipse([70, 1080, 330, 1230], fill=255)  # glow of a great chamber far below
    return np.array(m) > 0, paths


def build_colony():
    global COLONY, COLONY_FG, COLONY_PATHS, BROOD, FOOD, GUARDS
    rng = np.random.default_rng(7)
    soil = vgrad(CH, CW, [(0, hx('#5a4030')), (0.25, hx('#795237')), (0.6, hx('#4f3a2e')), (1, hx('#2a1e1c'))], levels=10).astype(np.float32)
    yy, xx = np.mgrid[0:CH, 0:CW]
    strata = (np.sin(yy * 0.12 + np.sin(xx * 0.03) * 2 + np.sin(xx*0.011+yy*0.02)*3) > 0.95) & (bayer(CH, CW) > 0.4)
    soil[strata] *= 0.92
    spk = rng.random((CH, CW))
    soil[spk > 0.985] = soil[spk > 0.985] * 1.18
    soil[spk < 0.012] = soil[spk < 0.012] * 0.7
    img = Image.fromarray(np.clip(soil, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # pebbles
    for _ in range(140):
        px, py = rng.uniform(0, CW), rng.uniform(40, CH)
        r = rng.uniform(1.5, 5)
        c = mix(hx('#795237'), hx('#B9773E'), rng.uniform(0, 0.6))
        E(d, px, py, r * 1.3, r, shade(c, 0.75), shade(c, 0.5))
        E(d, px - r * 0.3, py - r * 0.3, r * 0.6, r * 0.4, c)
    mask, paths = _carve()
    COLONY_PATHS = paths
    arr = np.array(img).astype(np.float32)
    # tunnel interior: dark with warm amber glow (artistic convention, not literal lamps)
    inner = vgrad(CH, CW, [(0, hx('#4a3428')), (1, hx('#2a1c1a'))], levels=8).astype(np.float32)
    glow = np.zeros((CH, CW))
    for (gx, gy, gr, gs) in ((115, 395, 120, 0.8), (295, 495, 140, 1.0), (200, 660, 200, 0.6), (200, 1160, 220, 0.9), (200, 255, 160, 0.6), (195, 785, 100, 0.6)):
        glow = np.maximum(glow, radial(CH, CW, gx, gy, gr) * gs)
    g = (glow[..., None] * np.array(hx('#B9773E'), np.float32))
    inner = inner * (1 - glow[..., None] * 0.6) + g * 0.6
    # brood chamber softer pinkish-gold light
    bglow = radial(CH, CW, 295, 500, 110)
    inner = inner * (1 - bglow[..., None] * 0.5) + bglow[..., None] * np.array(hx('#EAC078'), np.float32) * 0.5
    # quantise interior to keep the pixel look
    inner = (np.floor(inner / 12 + bayer(CH, CW)[..., None]) * 12)
    arr[mask] = inner[mask]
    # ceiling shadow / floor highlight / rim
    up = np.roll(mask, 2, axis=0)
    dn = np.roll(mask, -2, axis=0)
    ceil = mask & ~up
    floor = mask & ~dn
    arr[ceil] *= 0.6
    arr[floor] = arr[floor] * 0.5 + np.array(hx('#EAC078')) * 0.35
    rim = (~mask) & (np.roll(mask, 1, 0) | np.roll(mask, -1, 0) | np.roll(mask, 1, 1) | np.roll(mask, -1, 1))
    arr[rim] = arr[rim] * 0.55 + np.array(hx('#B9773E')) * 0.45
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # surface strip: floor + baseboard edge
    R(d, 0, 0, CW, 22, hx('#6c4a36'))
    R(d, 0, 22, CW, 26, hx('#4B302B'))
    R(d, 188, 18, 212, 32, hx('#1c1416'))
    # roots
    for (rx0, ry0, ln, sd) in ((40, 26, 300, 1), (330, 26, 260, 2), (250, 26, 160, 3), (120, 26, 120, 4), (370, 500, 200, 5)):
        r2 = np.random.default_rng(sd)
        x_, y_ = rx0, ry0
        ang = math.pi / 2 + r2.uniform(-0.3, 0.3)
        for i in range(int(ln / 4)):
            nx = x_ + math.cos(ang) * 4
            ny = y_ + math.sin(ang) * 4
            wdt = max(1, 4 - i * 4 / (ln / 4))
            L(d, [(x_, y_), (nx, ny)], hx('#8a6a4a'), wdt)
            L(d, [(x_ + 1, y_), (nx + 1, ny)], hx('#5a4030'), 1)
            if r2.random() < 0.08:
                bx_, by_, ba = nx, ny, ang + r2.choice([-0.9, 0.9])
                for j in range(8):
                    L(d, [(bx_, by_), (bx_ + math.cos(ba) * 3, by_ + math.sin(ba) * 3)], hx('#8a6a4a'), 1)
                    bx_ += math.cos(ba) * 3
                    by_ += math.sin(ba) * 3
            x_, y_ = nx, ny
            ang += r2.uniform(-0.25, 0.25)
            ang = min(max(ang, 0.6), 2.5)
    # food chamber contents (seeds, crumbs, grain heap)
    FOOD = []
    for i in range(26):
        px = rng.uniform(55, 175)
        py = 440 - rng.uniform(0, 26) * (1 - abs(px - 115) / 70)
        if rng.random() < 0.5:
            E(d, px, py, 3.2, 2.0, (222, 190, 120), (110, 80, 50))
            R(d, px - 1, py - 1, px, py - 1, (250, 230, 170))
        else:
            draw_crumb(d, px, py, rng.uniform(2.5, 4.5), seed=i + 50)
    # brood: eggs (pile), larvae, pupae
    for i in range(22):
        draw_egg(d, rng.uniform(215, 270), 548 - rng.uniform(0, 14), 1.0)
    BROOD = [(rng.uniform(280, 330), 548 - rng.uniform(0, 10)) for _ in range(7)]
    for i in range(6):
        draw_pupa(d, 342 + (i % 3) * 13, 548 - (i // 3) * 10, 1.0)
    # storage chamber seeds
    for i in range(16):
        px = rng.uniform(150, 240)
        E(d, px, 822 - rng.uniform(0, 12), 3, 2, (200, 170, 110), (100, 70, 40))
    COLONY = np.array(img)
    # foreground layer: dark soil chunks & roots (for parallax)
    fg = Image.new('RGBA', (CW, CH + 400), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg)
    for i in range(18):
        px, py = rng.uniform(-30, CW + 30), rng.uniform(0, CH + 400)
        r = rng.uniform(18, 40)
        E(fd, px, py, r, r * 0.8, (28, 20, 18, 255))
        E(fd, px - r * 0.2, py - r * 0.3, r * 0.6, r * 0.3, (48, 34, 28, 255))
    COLONY_FG = fg
    GUARDS = [(150, 660, 1), (255, 664, -1), (60, 905, 1), (345, 900, -1)]


def path_point(pts, u):
    """Point and heading along a polyline at arclength fraction u."""
    segs = []
    tot = 0
    for a, b in zip(pts[:-1], pts[1:]):
        l = math.hypot(b[0] - a[0], b[1] - a[1])
        segs.append((a, b, l))
        tot += l
    s = (u % 1.0) * tot
    for a, b, l in segs:
        if s <= l:
            f = s / max(l, 1e-6)
            return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), math.atan2(b[1] - a[1], b[0] - a[0]), tot
        s -= l
    a, b, l = segs[-1]
    return b, math.atan2(b[1] - a[1], b[0] - a[0]), tot


_SPR_CACHE = {}


def ant_rot(img, x, y, s, angle, phase=0, ant=0, kind='worker', carry=None, base=None):
    """Draw side-view ant rotated to follow a tunnel heading (radians, screen coords)."""
    face = 1
    a = angle
    if math.cos(a) < 0:
        face = -1
        a = a - math.pi
    sz = int(70 * s) + 8
    tmp = Image.new('RGBA', (sz * 2, sz * 2), (0, 0, 0, 0))
    draw_ant(tmp, sz, sz + 5 * s, s, face, phase, ant, kind, base=base, carry=carry)
    deg = -math.degrees(a)
    if abs(deg) > 3:
        tmp = tmp.rotate(deg, resample=Image.NEAREST, center=(sz, sz))
    img.paste(tmp, (int(x - sz), int(y - sz)), tmp)


# ================================================================ TUNNEL STRIP (side view close)
TUNNEL = None


def build_tunnel(w=1400):
    rng = np.random.default_rng(11)
    a = vgrad(H, w, [(0, hx('#2c201c')), (0.5, hx('#392B25')), (1, hx('#241a18'))], levels=6).astype(np.float32)
    img = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(img)
    # far tunnel openings in back wall
    for i in range(9):
        cx = 80 + i * 150 + rng.uniform(-30, 30)
        cy = rng.uniform(250, 390)
        E(d, cx, cy, rng.uniform(22, 40), rng.uniform(16, 26), (24, 16, 16), (110, 74, 50))
    arr = np.array(img).astype(np.float32)
    glow = np.zeros((H, w))
    for i in range(6):
        glow = np.maximum(glow, radial(H, w, 120 + i * 230, 360, 170) * 0.7)
    arr = arr * (1 - glow[..., None] * 0.4) + glow[..., None] * np.array(hx('#B9773E')) * 0.4
    arr = np.floor(arr / 10 + bayer(H, w)[..., None]) * 10
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # ceiling + floor soil masses with bumpy edges
    ceil = [(x, 150 + 18 * math.sin(x * 0.02) + 9 * math.sin(x * 0.07)) for x in range(0, w + 8, 8)]
    flo = [(x, 470 + 10 * math.sin(x * 0.017 + 1) + 6 * math.sin(x * 0.09)) for x in range(0, w + 8, 8)]
    P(d, [(0, 0)] + ceil + [(w, 0)], hx('#5a4030'))
    P(d, [(0, H)] + flo + [(w, H)], hx('#795237'))
    L(d, ceil, hx('#B9773E'), 2)
    L(d, flo, hx('#EAC078'), 2)
    for _ in range(260):
        px = rng.uniform(0, w)
        py = rng.uniform(0, 140) if rng.random() < 0.5 else rng.uniform(490, H)
        r = rng.uniform(1, 4)
        E(d, px, py, r * 1.3, r, shade(hx('#795237'), rng.uniform(0.6, 1.2)))
    # hanging roots
    for i in range(10):
        rx0 = rng.uniform(0, w)
        y0 = 150
        pts = [(rx0, y0 - 20)]
        for j in range(12):
            pts.append((pts[-1][0] + rng.uniform(-4, 4), pts[-1][1] + 7))
        L(d, pts, hx('#8a6a4a'), 2)
    return np.array(img)


def tunnel_floor_y(x):
    return 470 + 10 * math.sin(x * 0.017 + 1) + 6 * math.sin(x * 0.09)


# ================================================================ QUEEN'S CHAMBER
CHAMBER = None


def build_chamber():
    rng = np.random.default_rng(23)
    a = vgrad(H, W, [(0, hx('#140e18')), (0.3, hx('#261C2C')), (0.7, hx('#3a2028')), (1, hx('#1a1018'))], levels=8).astype(np.float32)
    arr = a
    glow = radial(H, W, 200, 380, 260)
    arr = arr * (1 - glow[..., None] * 0.55) + glow[..., None] * np.array(hx('#792F3D'), np.float32) * 0.55
    g2 = radial(H, W, 200, 340, 120)
    arr = arr * (1 - g2[..., None] * 0.35) + g2[..., None] * np.array(hx('#A76B36'), np.float32) * 0.35
    arr = np.floor(arr / 9 + bayer(H, W)[..., None]) * 9
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # great arches (soil ribs)
    for k, (rx, ry, col) in enumerate(((210, 330, hx('#2a1a20')), (175, 290, hx('#3a2228')), (140, 250, hx('#4a2a2e')))):
        cx, cy = 180, 480
        pts_o = [(cx + math.cos(a_) * (rx + 26), cy - math.sin(a_) * (ry + 26)) for a_ in np.linspace(0, math.pi, 40)]
        pts_i = [(cx + math.cos(a_) * rx, cy - math.sin(a_) * ry) for a_ in np.linspace(math.pi, 0, 40)]
        P(d, pts_o + pts_i, col)
        L(d, pts_i, hx('#A76B36') if k == 2 else shade(hx('#792F3D'), 0.8), 1)
    # outer soil frame
    P(d, [(0, 0), (W, 0), (W, 160), (330, 120), (250, 70), (130, 70), (40, 130), (0, 180)], hx('#1a1218'))
    # hanging root silhouettes
    for i in range(7):
        rx0 = 30 + i * 50 + rng.uniform(-10, 10)
        pts = [(rx0, 60)]
        for j in range(int(rng.uniform(8, 18))):
            pts.append((pts[-1][0] + rng.uniform(-3, 3), pts[-1][1] + 7))
        L(d, pts, (34, 22, 26), 3)
        L(d, pts, (58, 34, 36), 1)
    # tiered floor + central mound
    P(d, [(0, H), (0, 520), (80, 500), (140, 470), (260, 470), (320, 500), (W, 520), (W, H)], hx('#2e1c22'))
    L(d, [(0, 520), (80, 500), (140, 470), (260, 470), (320, 500), (W, 520)], hx('#A76B36'), 1)
    E(d, 200, 470, 110, 26, hx('#3c2228'))
    E(d, 200, 462, 96, 16, hx('#4a2a2e'))
    L(d, [(104, 462), (296, 462)], hx('#FFD477'), 1)
    return np.array(img)


# ================================================================ UNDER-TABLE WALL (tall, for edge reveal / leg descent / floor)
WALL = None
WALL_BASE = 1300  # baseboard top row in WALL


def build_wall(h=1800):
    a = vgrad(h, W, [(0, hx('#7a5038')), (0.5, hx('#5a3a2c')), (1, hx('#3a2620'))], levels=8)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    for x in range(8, W, 30):
        for y in range(0, WALL_BASE, 2):
            if (y // 2 + x) % 3 == 0:
                d.point((x, y), fill=hx('#6a4432'))
    # chair rail
    R(d, 0, 420, W, 432, hx('#8a5a3c'))
    R(d, 0, 420, W, 422, hx('#C99060'))
    R(d, 0, 432, W, 434, hx('#3a2620'))
    # wall outlet
    R(d, 250, 820, 290, 880, hx('#d8ccb4'))
    R(d, 252, 822, 288, 878, hx('#ece2cc'))
    for oy in (836, 860):
        R(d, 262, oy, 264, oy + 6, hx('#3a2620'))
        R(d, 276, oy, 278, oy + 6, hx('#3a2620'))
    # chair leg silhouette in the distance
    R(d, 40, 0, 58, WALL_BASE + 40, hx('#2e1e1a'))
    R(d, 42, 0, 44, WALL_BASE + 40, hx('#4a3026'))
    # baseboard
    R(d, 0, WALL_BASE, W, WALL_BASE + 52, hx('#5a3c2c'))
    R(d, 0, WALL_BASE, W, WALL_BASE + 3, hx('#B9773E'))
    R(d, 0, WALL_BASE + 49, W, WALL_BASE + 52, hx('#2a1c18'))
    R(d, 0, WALL_BASE + 52, W, h, hx('#2a1c18'))
    return np.array(img)
