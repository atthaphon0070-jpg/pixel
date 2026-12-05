"""Human figure + eye anatomy in 8-bit style (profile, front face, eye cross-section)."""
import math
import numpy as np
from PIL import Image, ImageDraw
from pixlib import *


class Cam:
    def __init__(self, cx, cy, z, ox=0, oy=0):
        self.cx, self.cy, self.z, self.ox, self.oy = cx, cy, z, ox, oy

    def __call__(self, x, y):
        return (W / 2 + (x - self.cx) * self.z + self.ox, H / 2 + (y - self.cy) * self.z + self.oy)

    def pts(self, P):
        return [self(x, y) for x, y in P]

    def s(self, v):
        return v * self.z


def _rng_list(seed, n, *ranges):
    r = np.random.default_rng(seed)
    return [tuple(r.uniform(a, b) for a, b in ranges) for _ in range(n)]


# =============================================================== PROFILE
PROFILE_SKIN = [(-22, -122), (20, -130), (60, -120), (90, -94), (104, -56), (105, -15), (97, 22), (82, 52),
                (72, 78), (74, 150), (-8, 150), (-12, 92), (-22, 74), (-38, 68), (-50, 60), (-55, 48), (-51, 41),
                (-56, 35), (-52, 30), (-57, 25), (-55, 18), (-60, 14), (-70, 8), (-69, 3), (-61, -12), (-52, -18),
                (-57, -24), (-58, -34), (-55, -62), (-44, -98)]
PROFILE_HAIR = [(-46, -96), (-30, -122), (5, -136), (48, -132), (86, -112), (108, -76), (114, -36), (110, 4),
                (100, 36), (86, 60), (78, 40), (70, 14), (58, -4), (44, -20), (40, -42), (20, -66), (-6, -82),
                (-30, -90)]
PROFILE_BODY = [(-8, 140), (-60, 160), (-120, 196), (-150, 260), (-160, 330), (200, 330), (190, 250),
                (160, 190), (110, 160), (74, 140)]
EYE_P = (-44, -11)       # eye in profile
BROW_P = [(-56, -24), (-48, -28), (-38, -29), (-30, -26)]


def draw_profile(img, cam, eye_open=1.0, wince=0.0, glow=None, brain=0.0, rim=PAL['A'][2]):
    arr = np.asarray(img).copy()
    # body (shirt)
    bm = poly_mask(cam.pts(PROFILE_BODY))
    val = (XX - cam(0, 0)[0]) / max(1, cam.s(160)) + 1.3 + (YY - cam(0, 150)[1]) / max(1, cam.s(400))
    shade_fill(arr, bm, SHIRT, np.clip(2.2 - val, 0, 2))
    # skin with front-lit shading
    sm = poly_mask(cam.pts(PROFILE_SKIN))
    fx = cam(-70, 0)[0]
    v = 3.0 - (XX - fx) / max(1, cam.s(150)) * 2.4
    shade_fill(arr, sm, SKIN, np.clip(v, 1, 3))
    # hair
    hm = poly_mask(cam.pts(PROFILE_HAIR))
    hv = 2.0 - (XX - cam(-40, 0)[0]) / max(1, cam.s(160)) * 2 + (YY - cam(0, -130)[1]) / max(1, cam.s(400))
    shade_fill(arr, hm, HAIR, np.clip(hv, 0, 2))
    img.paste(to_img(arr))
    d = ImageDraw.Draw(img)
    # rim light on the front edge of the face (from droplet light)
    d.line(cam.pts(PROFILE_SKIN[11:] + [PROFILE_SKIN[0]]), fill=SKIN[3], width=1)
    # outline
    d.line(cam.pts(PROFILE_SKIN[10:] + [PROFILE_SKIN[0]]), fill=SKIN[0], width=1)
    # ear
    ex, ey = cam(30, 0)
    ell(d, ex, ey, cam.s(10), cam.s(16), fill=SKIN[1], outline=SKIN[0])
    ell(d, ex - cam.s(1), ey, cam.s(5), cam.s(9), fill=SKIN[0])
    # lips
    d.line(cam.pts([(-57, 26), (-53, 30), (-56, 34)]), fill=hexc('#B5545E'), width=max(1, int(cam.s(3))))
    d.line(cam.pts([(-52, 30), (-40, 31)]), fill=SKIN[0], width=1)
    # nostril
    nx, ny = cam(-62, 10)
    d.point((round(nx), round(ny)), fill=SKIN[0])
    # eye (side view)
    e_open = eye_open * (1 - 0.7 * wince)
    x0, y0 = cam(-52, -11)
    x1, y1 = cam(-38, -12)
    h = cam.s(4.5) * e_open
    if e_open > 0.15:
        d.polygon([(x0, y0), ((x0 + x1) / 2, y0 - h), (x1, y1), ((x0 + x1) / 2, y0 + h * 0.8)], fill=WHITE)
        ix, iy = cam(-47, -11)
        ell(d, ix, iy, cam.s(3), min(cam.s(3.5), h), fill=IRIS[1])
        ell(d, ix - cam.s(0.6), iy, cam.s(1.5), min(cam.s(1.5), h), fill=INK)
        d.line([(x0 - 1, y0 - 1), ((x0 + x1) / 2, y0 - h - 1), (x1, y1)], fill=HAIR[0], width=max(1, int(cam.s(1.6))))
        # lashes
        for k in range(4):
            u = 0.15 + k * 0.2
            lx, ly = lerp(x0, x1, u), y0 - h * math.sin(math.pi * u) - 1
            d.line([(lx, ly), (lx - cam.s(3), ly - cam.s(2.5))], fill=HAIR[0])
    else:
        d.line([(x0, y0), ((x0 + x1) / 2, y0 + cam.s(1.5)), (x1, y1)], fill=HAIR[0], width=max(1, int(cam.s(1.6))))
    # eyebrow (individual hairs)
    by = cam.s(4) * wince
    pts = [(cam(x, y)[0], cam(x, y)[1] + by) for x, y in BROW_P]
    d.line(pts, fill=HAIR[0], width=max(2, int(cam.s(5))))
    if cam.z > 1.5:
        for k in range(18):
            u = k / 17
            bx = lerp(-57, -30, u)
            byy = -27 - 2.5 * math.sin(math.pi * u)
            p0 = cam(bx, byy + 2)
            p1 = cam(bx + 4, byy - 3)
            d.line([(p0[0], p0[1] + by), (p1[0], p1[1] + by)], fill=HAIR[1] if k % 3 else HAIR[2])
    if glow is not None:
        gx, gy = cam(*EYE_P)
        r = cam.s(14) + 2 * math.sin(glow * 8)
        d.ellipse([gx - r, gy - r, gx + r, gy + r], outline=PAL['B'][2])
        d.ellipse([gx - r - 2, gy - r - 2, gx + r + 2, gy + r + 2], outline=PAL['B'][1])
    if brain > 0:
        # brain outline (cut-away) inside the skull
        bx, by_ = cam(28, -66)
        lay = img.copy()
        dl = ImageDraw.Draw(lay)
        ell(dl, bx, by_, cam.s(66), cam.s(48), fill=hexc('#E9A3B0'), outline=hexc('#8E3A55'))
        r = np.random.default_rng(3)
        for k in range(14):
            a = r.uniform(0, 6.28)
            rr = r.uniform(0.2, 0.8)
            cx_, cy_ = bx + math.cos(a) * cam.s(66) * rr, by_ + math.sin(a) * cam.s(48) * rr
            dl.arc([cx_ - cam.s(10), cy_ - cam.s(6), cx_ + cam.s(10), cy_ + cam.s(6)], r.uniform(0, 180),
                   r.uniform(200, 360), fill=hexc('#B5546E'))
        # brainstem
        dl.polygon(cam.pts([(40, -30), (58, -24), (56, 30), (42, 30)]), fill=hexc('#D9879A'), outline=hexc('#8E3A55'))
        img.paste(bayer_dissolve(img, lay, brain))


def profile_points():
    return dict(eye=EYE_P, brow=(-46, -28))


# =============================================================== FRONT FACE
EYE_C = {'L': (-42, 0), 'R': (42, 0)}   # 'R' = screen-right = affected eye
_VESSELS = {}


def _vessels(side):
    if side in _VESSELS:
        return _VESSELS[side]
    r = np.random.default_rng(11 if side == 'R' else 12)
    out = []
    for k in range(9):
        start_left = k % 2 == 0
        x = (-24 if start_left else 24) + r.uniform(-2, 2)
        y = r.uniform(-6, 6)
        pts = [(x, y)]
        dx = 1 if start_left else -1
        for s in range(5):
            x += dx * r.uniform(2.5, 4.5)
            y += r.uniform(-2.5, 2.5)
            pts.append((x, y))
        out.append(pts)
    _VESSELS[side] = out
    return out


def draw_eye_front(img, cam, side, open_=1.0, red=0.0, tear=0.0, look=(0, 0), glow=0.0, wet=0.0, t=0.0):
    cx, cy = EYE_C[side]
    s = 1 if side == 'R' else -1
    hw, hh = 25, 12
    d = ImageDraw.Draw(img)
    n = 16
    up, lo = [], []
    for i in range(n + 1):
        u = i / n
        x = cx - hw + 2 * hw * u
        # asymmetric almond: peak toward inner side
        k = math.sin(math.pi * u) ** 0.85
        up.append((x, cy - hh * k * open_ - (1 - open_) * 0))
        lo.append((x, cy + hh * 0.75 * math.sin(math.pi * u) ** 1.1 * max(open_, 0.0)))
    # eyelid skin above (crease)
    crease = [(cx - (hw + 2) * math.cos(a), cy - 3 - (hh + 6) * math.sin(a) ** 0.8) for a in np.linspace(0.05, 3.09, 14)]
    d.line(cam.pts(crease), fill=SKIN[1], width=max(1, int(cam.s(1.6))))
    if open_ > 0.06:
        almond = cam.pts(up + lo[::-1])
        m = poly_mask(almond)
        lay = img.copy()
        dl = ImageDraw.Draw(lay)
        sc = mix((250, 246, 240), (246, 170, 170), red * 0.55)
        dl.polygon(almond, fill=sc)
        # shadow under upper lid
        dl.line(cam.pts([(x, y + 2.5) for x, y in up]), fill=mix((214, 206, 214), (222, 140, 150), red * 0.6),
                width=max(1, int(cam.s(4))))
        # vessels (redness)
        if red > 0.05:
            vs = _vessels(side)
            nv = int(len(vs) * clamp(red * 1.3))
            vcol = mix((230, 120, 130), (200, 50, 70), clamp(red))
            for pts in vs[:nv]:
                P = [(cx + x, cy + y) for x, y in pts]
                dl.line(cam.pts(P), fill=vcol, width=max(1, int(cam.s(0.5 + red * 0.9))))
        ix, iy = cam(cx + look[0] * 8, cy + look[1] * 4)
        ir = cam.s(10.5)
        ell(dl, ix, iy, ir + 1, ir + 1, fill=IRIS[0])
        ell(dl, ix, iy, ir, ir, fill=IRIS[1])
        ell(dl, ix + ir * 0.15, iy + ir * 0.2, ir * 0.7, ir * 0.6, fill=IRIS[2])
        ell(dl, ix, iy, ir * 0.62, ir * 0.62, fill=IRIS[1])
        ell(dl, ix, iy, ir * 0.42, ir * 0.42, fill=INK)
        hs = max(1, cam.s(3))
        rect(dl, ix - ir * 0.5, iy - ir * 0.55, ix - ir * 0.5 + hs, iy - ir * 0.55 + hs, WHITE)
        if cam.z > 2:
            rect(dl, ix + ir * 0.35, iy + ir * 0.3, ix + ir * 0.35 + hs * 0.5, iy + ir * 0.3 + hs * 0.5, WHITE)
        # caruncle (pink inner corner)
        inner = cx - s * hw
        ell(dl, *cam(inner + s * 3.5, cy + 1), cam.s(3), cam.s(4), fill=hexc('#E59AA0'))
        # wet tear film sheen
        if wet > 0:
            for k in range(int(4 * wet) + 1):
                xx = cx - hw * 0.6 + k * 9 + (t * 20) % 9
                p0 = cam(xx, cy - hh * 0.35)
                d2 = cam.s(3)
                dl.line([p0, (p0[0] + d2, p0[1])], fill=PAL['D'][3])
        arr = np.where(m[..., None], np.asarray(lay), np.asarray(img))
        img.paste(to_img(arr))
        d = ImageDraw.Draw(img)
        # lower lid line
        d.line(cam.pts(lo), fill=SKIN[1], width=max(1, int(cam.s(1.5))))
        # tear meniscus
        if tear > 0:
            d.line(cam.pts([(x, y + 1) for x, y in lo[2:-2]]), fill=PAL['D'][2], width=max(1, int(cam.s(1 + tear * 1.5))))
    # upper lid line + lashes
    lw = max(1, int(cam.s(2.2)))
    d.line(cam.pts(up), fill=HAIR[0], width=lw)
    for i in range(1, n):
        u = i / n
        x, y = up[i]
        outer = (u if s > 0 else 1 - u)
        L = 4 + 5 * outer
        ang = -math.pi / 2 + s * (0.2 + 0.9 * outer)
        if open_ <= 0.06:
            ang = math.pi / 2 + s * (-0.2 - 0.6 * outer)
            L *= 0.8
        p0 = cam(x, y)
        p1 = cam(x + math.cos(ang) * L, y + math.sin(ang) * L)
        d.line([p0, p1], fill=HAIR[0], width=max(1, int(cam.s(0.9))))
    # tears running down
    if tear > 0.3:
        k = int((tear - 0.3) / 0.7 * 3) + 1
        for j in range(k):
            ph = (t * 0.7 + j * 0.37) % 1
            tx = cx + s * (hw - 4) - j * 6 * s
            ty = cy + 10 + ph * 45
            px, py = cam(tx, ty)
            pixel_drop(d, px, py, max(1, cam.s(2.5)), body=PAL['D'][2], shade=PAL['D'][1], hi=WHITE,
                       out=PAL['D'][0], tail=1.0, ang=-math.pi / 2)
    if glow > 0:
        gx, gy = cam(cx, cy)
        r = cam.s(34) + 2 * math.sin(t * 8)
        for k, col in enumerate((PAL['B'][2], PAL['B'][1])):
            rr = r + k * 2
            d.ellipse([gx - rr, gy - rr * 0.7, gx + rr, gy + rr * 0.7], outline=col)


BROW = {'L': [(-70, -24), (-56, -32), (-36, -31), (-18, -24)], 'R': [(18, -24), (36, -31), (56, -32), (70, -24)]}


def draw_brow(img, cam, side, low=0.0, knit=0.0):
    d = ImageDraw.Draw(img)
    pts = BROW[side]
    s = 1 if side == 'R' else -1
    P = []
    for i, (x, y) in enumerate(pts):
        inner = 1 - i / 3 if s > 0 else i / 3
        P.append((x - s * knit * 4 * inner, y + low * (4 + 5 * inner)))
    d.line(cam.pts(P), fill=HAIR[0], width=max(2, int(cam.s(7))))
    if cam.z > 1.2:
        r = np.random.default_rng(5 if side == 'R' else 6)
        nh = 46
        for k in range(nh):
            u = r.uniform(0, 1)
            # position along brow polyline
            seg_i = min(2, int(u * 3))
            f = u * 3 - seg_i
            x = lerp(P[seg_i][0], P[seg_i + 1][0], f)
            y = lerp(P[seg_i][1], P[seg_i + 1][1], f) + r.uniform(-3.5, 3.5)
            outer = u if s > 0 else 1 - u
            ang = -math.pi / 2 + s * (0.9 + 0.5 * outer) + r.uniform(-0.2, 0.2)
            L = r.uniform(5, 9)
            col = HAIR[1] if k % 3 else HAIR[2]
            d.line([cam(x, y), cam(x + math.cos(ang) * L, y + math.sin(ang) * L)], fill=col,
                   width=max(1, int(cam.s(1.0))))


def draw_face_front(img, cam, st=None, t=0.0):
    st = st or {}
    arr = np.asarray(img).copy()
    # shoulders + neck
    body = [(-210, 330), (-190, 240), (-120, 200), (-44, 180), (-40, 120), (40, 120), (44, 180), (120, 200),
            (190, 240), (210, 330)]
    bm = poly_mask(cam.pts(body))
    shade_fill(arr, bm, SHIRT, np.clip(2 - np.abs(XX - cam(0, 0)[0]) / max(1, cam.s(200)) * 2, 0, 2))
    nm = poly_mask(cam.pts([(-40, 100), (40, 100), (42, 185), (0, 200), (-42, 185)]))
    shade_fill(arr, nm, SKIN, np.full((H, W), 1.4))
    # back hair
    hm = poly_mask(cam.pts([(math.cos(a) * 112, -20 + math.sin(a) * 125) for a in np.linspace(0, 2 * math.pi, 40)]))
    shade_fill(arr, hm, HAIR, np.full((H, W), 0.6))
    # face oval with dithered side shading
    fm = poly_mask(cam.pts([(math.cos(a) * 92, 18 + math.sin(a) * (122 if math.sin(a) > 0 else 128))
                            for a in np.linspace(0, 2 * math.pi, 48)]))
    ccx = cam(-20, 0)[0]
    v = 3.0 - np.abs(XX - ccx) / max(1, cam.s(95)) * 1.7 - np.clip((YY - cam(0, 90)[1]) / max(1, cam.s(120)), 0, 1)
    shade_fill(arr, fm, SKIN, np.clip(v, 1, 3))
    img.paste(to_img(arr))
    d = ImageDraw.Draw(img)
    # ears
    for s in (-1, 1):
        ex, ey = cam(s * 94, 12)
        ell(d, ex, ey, cam.s(9), cam.s(18), fill=SKIN[2], outline=SKIN[0])
    # fringe
    fr = [(-100, -30), (-96, -80), (-60, -128), (0, -142), (60, -128), (98, -80), (100, -30), (86, -56),
          (60, -84), (20, -92), (-20, -86), (-62, -76), (-88, -52)]
    d.polygon(cam.pts(fr), fill=HAIR[1], outline=HAIR[0])
    d.line(cam.pts([(-50, -118), (-20, -96)]), fill=HAIR[2], width=max(1, int(cam.s(2))))
    d.line(cam.pts([(10, -130), (40, -100)]), fill=HAIR[2], width=max(1, int(cam.s(2))))
    # nose
    d.line(cam.pts([(-6, 8), (-10, 44), (-14, 54)]), fill=SKIN[1], width=max(1, int(cam.s(2))))
    d.line(cam.pts([(-14, 56), (0, 60), (14, 56)]), fill=SKIN[1], width=max(1, int(cam.s(2))))
    # mouth
    mt = st.get('mouth', 'neutral')
    if mt == 'grimace':
        d.line(cam.pts([(-26, 92), (-12, 88), (12, 89), (26, 94)]), fill=hexc('#8E3A4A'), width=max(1, int(cam.s(3))))
        d.line(cam.pts([(-20, 92), (20, 92)]), fill=WHITE, width=max(1, int(cam.s(2))))
    elif mt == 'o':
        ell(d, *cam(0, 92), cam.s(8), cam.s(9), fill=hexc('#6E2A3A'), outline=hexc('#B5545E'))
    else:
        d.line(cam.pts([(-24, 90), (-8, 93), (8, 93), (24, 90)]), fill=hexc('#B5545E'), width=max(1, int(cam.s(3))))
    # brows + eyes
    for side in ('L', 'R'):
        es = st.get(side, {})
        draw_brow(img, cam, side, low=st.get('wince', 0) * (1.0 if side == 'R' else 0.6), knit=st.get('wince', 0))
        draw_eye_front(img, cam, side, open_=es.get('open', 1.0), red=es.get('red', 0.0), tear=es.get('tear', 0.0),
                       look=st.get('look', (0, 0)), glow=es.get('glow', 0.0), wet=es.get('wet', 0.0), t=t)
    if st.get('wince', 0) > 0.3:
        # sting ticks (yellow pixel marks, not fire)
        d = ImageDraw.Draw(img)
        for k in range(3):
            a = -0.9 + k * 0.45
            x0, y0 = cam(42 + math.cos(a) * 40, math.sin(a) * 32)
            x1, y1 = cam(42 + math.cos(a) * 50, math.sin(a) * 40)
            d.line([(x0, y0), (x1, y1)], fill=PAL['C'][3], width=max(1, int(cam.s(1.5))))


# =============================================================== EYE CROSS-SECTION (side view, facing left)
def draw_eye_section(img, cam, blink=0.0, tear=0.3, drop=None, red=0.0, t=0.0, particles=None, gland_glow=0.0,
                     nerves=0.0):
    d = ImageDraw.Draw(img)
    O = (0, 0)
    R = 100
    # orbit fat / socket background
    ell(d, *cam(10, 0), cam.s(150), cam.s(150), fill=hexc('#3A2A3E'))
    ell(d, *cam(10, 0), cam.s(138), cam.s(138), fill=hexc('#E9C9A0'))
    # dithered fat texture
    # optic nerve
    d.polygon(cam.pts([(92, -14), (175, -10), (175, 16), (92, 14)]), fill=hexc('#F3D36B'), outline=hexc('#8E6A20'))
    # sclera
    ell(d, *cam(*O), cam.s(R + 2), cam.s(R + 2), fill=hexc('#20304A'))
    ell(d, *cam(*O), cam.s(R), cam.s(R), fill=PAL['B'][3])
    ell(d, *cam(*O), cam.s(R - 9), cam.s(R - 9), fill=hexc('#C8584E'))   # choroid
    ell(d, *cam(*O), cam.s(R - 13), cam.s(R - 13), fill=hexc('#F2A25E'))  # retina
    ell(d, *cam(*O), cam.s(R - 16), cam.s(R - 16), fill=hexc('#BFE4EF'))  # vitreous
    # dithered vitreous shading
    # cornea bulge (front = left)
    cpts = [(-60 - 54 * math.cos(a) * 1.0, 62 * math.sin(a)) for a in np.linspace(-1.05, 1.05, 30)]
    d.polygon(cam.pts(cpts), fill=PAL['B'][2], outline=hexc('#20304A'))
    # anterior chamber
    d.polygon(cam.pts([(-104, -40), (-78, -52), (-78, 52), (-104, 40)]), fill=hexc('#D8F2FA'))
    # iris + lens
    d.line(cam.pts([(-78, -58), (-78, -12)]), fill=hexc('#6B4426'), width=max(2, int(cam.s(6))))
    d.line(cam.pts([(-78, 12), (-78, 58)]), fill=hexc('#6B4426'), width=max(2, int(cam.s(6))))
    ell(d, *cam(-64, 0), cam.s(13), cam.s(34), fill=hexc('#F4F0D8'), outline=hexc('#A89A60'))
    # tear film on cornea (cyan line in front)
    tf = [(-60 - (54 + 3 + tear * 3) * math.cos(a), (62 + 3) * math.sin(a)) for a in np.linspace(-1.1, 1.1, 30)]
    d.line(cam.pts(tf), fill=PAL['D'][2], width=max(1, int(cam.s(2 + tear * 3))))
    # conjunctiva: lines the sclera front + inside of eyelids (pink)
    conj_col = mix(hexc('#F08098'), hexc('#D83A52'), red)
    up_conj = [(-96, -60), (-84, -80), (-66, -96), (-50, -112), (-66, -118), (-92, -110), (-112, -96)]
    lo_conj = [(-96, 60), (-84, 80), (-66, 96), (-50, 112), (-66, 118), (-92, 110), (-112, 96)]
    d.line(cam.pts(up_conj), fill=conj_col, width=max(1, int(cam.s(3))))
    d.line(cam.pts(lo_conj), fill=conj_col, width=max(1, int(cam.s(3))))
    # lacrimal gland (above outer eye)
    gx, gy = -40, -128
    gcol = mix(hexc('#E0A0B4'), hexc('#FFD6E6'), gland_glow)
    for k, (ox, oy) in enumerate([(0, 0), (-12, 4), (12, 4), (-6, -8), (8, -8), (0, 10)]):
        ell(d, *cam(gx + ox, gy + oy), cam.s(9), cam.s(7), fill=gcol, outline=hexc('#8E3A55'))
    if gland_glow > 0:
        r = cam.s(30) + 2 * math.sin(t * 9)
        cx_, cy_ = cam(gx, gy)
        d.ellipse([cx_ - r, cy_ - r * 0.7, cx_ + r, cy_ + r * 0.7], outline=PAL['D'][2])
    # eyelids: blink moves upper lid down over cornea
    top_tip = lerp(-48, 6, blink)
    bot_tip = lerp(48, 8, blink * 0.35)
    upper = [(-60, -150), (-110, -140), (-138, -100), (-140, -60 + 56 * blink), (-126, top_tip), (-108, top_tip - 4),
             (-104, -62 + 60 * blink), (-90, -96), (-60, -118)]
    lower = [(-60, 150), (-110, 140), (-138, 100), (-138, 62 - 6 * blink * 0.35), (-124, bot_tip),
             (-108, bot_tip + 4), (-104, 64), (-90, 96), (-60, 118)]
    for P in (upper, lower):
        d.polygon(cam.pts(P), fill=SKIN[2], outline=SKIN[0])
    # lid skin shading line
    d.line(cam.pts([(-138, -100), (-140, -60 + 56 * blink)]), fill=SKIN[3], width=max(1, int(cam.s(2))))
    # lashes
    for k in range(5):
        y0 = top_tip + 1
        p0 = cam(-126 - k * 2, y0)
        d.line([p0, cam(-150 - k * 3, y0 - 10 + k * 3)], fill=HAIR[0], width=max(1, int(cam.s(1.6))))
        p0 = cam(-124 - k * 2, bot_tip)
        d.line([p0, cam(-146 - k * 2, bot_tip + 8 + k * 2)], fill=HAIR[0], width=max(1, int(cam.s(1.4))))
    # sensory nerve to cornea (yellow) when requested
    if nerves > 0:
        path = [(-100, -20), (-80, -70), (-30, -105), (40, -96), (120, -60), (180, -40)]
        d.line(cam.pts(path), fill=hexc('#F6C945'), width=max(1, int(cam.s(2))))
    if drop is not None:
        x, y, r = drop
        px, py = cam(x, y)
        pixel_drop(d, px, py, cam.s(r), body=hexc('#F6EEF2'), shade=hexc('#D9BED6'))
    if particles:
        for (x, y) in particles:
            px, py = cam(x, y)
            rect(d, px, py, px + 1, py + 1, hexc('#F3D6E6'))
