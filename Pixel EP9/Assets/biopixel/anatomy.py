"""BioPixel external-world assets: forest floor, grass, human lower leg, trail shoe, pit viper.

All shapes are continuous implicit/organic surfaces evaluated in world space and
lit through height-field normals before the pixel treatment (no block geometry,
no seams, no joints).
"""
import numpy as np
from PIL import Image, ImageDraw
from .core import *

# ======================================================================= palette
SKIN = col('c58a63'); SKIN_DK = col('8f5a3e'); SKIN_SSS = col('c0412e'); SKIN_RIM = col('ffd9a8')
SOCK = col('c9c6bd'); SHOE = col('3b3f3a'); SHOE_PANEL = col('5d6447'); SOLE = col('a08766')
SN_BASE = col('8d7a55'); SN_DARK = col('3e2f1f'); SN_PALE = col('d8c9a0'); SN_BELLY = col('e2d6b0')
FANG = col('f1ead8'); MOUTH = col('a8716c')


# ======================================================================= leg

def rf(s):
    """Anterior (shin) half-width along the shank. s: 0 ankle -> 1 knee."""
    return 1.55 * (19.0 + 15.0 * smoothstep(0.0, 0.55, s) + 3.0 * s + 2.5 * np.exp(-((s - 0.02) / 0.03) ** 2))


def rb(s):
    """Posterior half-width: Achilles tendon -> gastrocnemius belly -> popliteal."""
    return 1.55 * (21.0 + 13.0 * s + 27.0 * np.exp(-((s - 0.66) / 0.21) ** 2))


LEG_L = 560.0


class LegPose:
    def __init__(self, ankle=(0.0, 470.0), theta=0.0, pitch=0.0, swell=0.0, bruise=0.0,
                 marks=False, dent=0.0, bite_s=0.145, sock=True):
        self.A = np.array(ankle, float); self.theta = theta; self.pitch = pitch
        self.swell = swell; self.bruise = bruise; self.marks = marks; self.dent = dent
        self.bite_s = bite_s; self.sock = sock

    @property
    def u(self):  # ankle -> knee
        return np.array([np.sin(self.theta), -np.cos(self.theta)])

    @property
    def n(self):  # anterior direction
        return np.array([np.cos(self.theta), np.sin(self.theta)])

    def bite_point(self):
        s = self.bite_s
        return self.A + self.u * s * LEG_L + self.n * (rf(s) - 0.5)


def leg_fields(X, Y, pose):
    rx = X - pose.A[0]; ry = Y - pose.A[1]
    u = pose.u; n = pose.n
    along = rx * u[0] + ry * u[1]
    perp = rx * n[0] + ry * n[1]
    s = along / LEG_L
    sc = np.clip(s, 0, 1.2)
    front = rf(sc)
    back = rb(sc)
    # time-compressed swelling around the bite (local oedema)
    if pose.swell > 0:
        sw = pose.swell * np.exp(-((sc - pose.bite_s) / 0.16) ** 2)
        front = front + 12.0 * sw; back = back + 12.0 * sw
    # fang contact skin displacement
    if pose.dent > 0:
        front = front - pose.dent * 4.0 * np.exp(-((sc - pose.bite_s) / 0.018) ** 2)
    inside = (perp <= front) & (perp >= -back) & (along >= -6) & (along <= LEG_L * 1.3)
    # round the ankle bottom so it blends into the foot
    uc = np.where(perp >= 0, perp / front, perp / back)
    uc = np.clip(uc, -1, 1)
    return inside, uc, sc, along, perp, front, back


def skin_albedo(X, Y, zoom=1.0, seed=3):
    b = fbm(X * 0.035, Y * 0.035, 3, seed)
    fine = fbm(X * 0.6, Y * 0.6, 3, seed + 9)
    alb = SKIN * (0.9 + 0.18 * b)[..., None]
    alb = mix(alb, SKIN_DK, 0.25 * smoothstep(0.55, 0.8, b))
    det = clamp01((zoom - 2.0) / 6.0)
    if det > 0:
        f1, f2, cid, _, _ = voronoi(X * 1.6, Y * 1.6, seed + 4)
        crease = smoothstep(0.0, 0.09, f2 - f1)  # skin micro-relief (dermatoglyphic mesh)
        pore = 1 - 0.35 * (f1 < 0.11)
        alb = alb * (1 - det * (0.18 * (1 - crease) + 0.08 * fine))[..., None] * \
            (1 - det * (1 - pore) * 0.6)[..., None]
    return alb


def render_leg(img, cam, pose, t=0.0, light=None, rim_k=0.55, ret_mask=False):
    X, Y = cam.world_grid()
    inside, uc, sc, along, perp, front, back = leg_fields(X, Y, pose)
    if not inside.any():
        return (img, inside) if ret_mask else img
    z = cam.zoom
    r = np.where(perp >= 0, front, back)
    # continuous elliptical cross-section (no seam between shin and calf halves)
    hgt = np.sqrt(np.maximum((front - perp) * (perp + back), 0)) * 0.95
    # anatomy: tibial crest, gastrocnemius heads, Achilles groove
    hgt += 2.5 * np.exp(-((uc - 0.72) / 0.12) ** 2) * smoothstep(0.1, 0.4, sc)
    hgt += 4.0 * np.exp(-((uc + 0.45) / 0.3) ** 2) * np.exp(-((sc - 0.62) / 0.18) ** 2)
    hgt -= 1.8 * np.exp(-((uc + 0.25) / 0.15) ** 2) * np.exp(-((sc - 0.08) / 0.07) ** 2)
    det = clamp01((z - 1.5) / 5.0)
    hgt += (fbm(X * 0.4, Y * 0.4, 3, 11) - 0.5) * (0.6 + 1.6 * det)
    if det > 0:
        f1, f2, _, _, _ = voronoi(X * 1.6, Y * 1.6, 7)
        hgt += det * 0.35 * smoothstep(0.0, 0.1, f2 - f1)
    hgt = np.where(inside, hgt, 0) * z
    alb = skin_albedo(X, Y, z)
    # subtle venous tint near ankle, warmer shin
    alb = mix(alb, col('9a7a80'), 0.12 * np.exp(-((sc - 0.1) / 0.08) ** 2) * clamp01(-uc))
    if pose.sock:
        sock = (sc < 0.075)
        knit = 0.92 + 0.08 * np.sin(along * 1.6) * np.sin(perp * 1.1)
        alb = np.where(sock[..., None], SOCK * knit[..., None], alb)
    if pose.bruise > 0:
        bp = pose.bite_point(); d = np.sqrt((X - bp[0]) ** 2 + (Y - bp[1]) ** 2)
        br = pose.bruise * np.exp(-(d / 46.0) ** 2) * (0.75 + 0.25 * fbm(X * 0.08, Y * 0.08, 2, 5))
        alb = mix(alb, col('7e3f55'), 0.7 * br)
        alb = mix(alb, col('c4554a'), 0.25 * pose.bruise * np.exp(-(d / 14.0) ** 2))
    if pose.marks:
        bp = pose.bite_point()
        for k in (-1, 1):
            mp = bp + pose.u * k * 2.6 - pose.n * 1.0
            d = np.sqrt((X - mp[0]) ** 2 + (Y - mp[1]) ** 2)
            alb = mix(alb, col('d07b6e'), 0.6 * np.exp(-(d / 1.9) ** 2))
            alb = mix(alb, col('5a1f1f'), smoothstep(0.85, 0.45, d))
    L = LIGHT if light is None else light
    shaded = shade(hgt, alb, strength=1.0 / max(z, 1e-3) * 1.6, light=L, amb=0.24, wrap=0.45,
                   spec=0.10, shin=14, sss_col=SKIN_SSS, sss=0.55)
    # warm forest back-rim on the calf (left) edge
    rim = clamp01(-uc - 0.55) / 0.45 * rim_k
    shaded = shaded + (rim ** 2)[..., None] * SKIN_RIM * 0.6
    img = np.where(inside[..., None], shaded, img)
    return (img, inside) if ret_mask else img


def render_shoe(img, cam, pose):
    X, Y = cam.world_grid()
    ang = pose.theta + pose.pitch
    fx = np.array([np.cos(ang), np.sin(ang)]); fy = np.array([-np.sin(ang), np.cos(ang)])
    rx = X - pose.A[0]; ry = Y - pose.A[1]
    SS = 1.5
    lx = np.where(rx * fx[0] + ry * fx[1] > 30, 20 + (rx * fx[0] + ry * fx[1] - 30) / SS * 0.62, (rx * fx[0] + ry * fx[1]) / SS)
    ly = (rx * fy[0] + ry * fy[1]) / SS   # ly > 0 toward the sole
    sole_y = 50.0
    top = np.where(lx < 22, -30.0 + 0.0 * lx, -30.0 + (lx - 22) * 0.42)
    top = np.minimum(top + 0.0, sole_y - 14)
    heel = -34.0; toe = 112.0
    inside = (lx > heel) & (lx < toe) & (ly < sole_y) & (ly > top)
    # rounded heel / toe
    toe_c = (lx - (toe - 22)) ** 2 / 22 ** 2 + (ly - (sole_y - 18)) ** 2 / 24 ** 2
    inside &= ~((lx > toe - 22) & (toe_c > 1) & (ly < sole_y - 18))
    heel_c = (lx - (heel + 14)) ** 2 / 14 ** 2 + (ly - (sole_y - 30)) ** 2 / 46 ** 2
    inside &= ~((lx < heel + 14) & (heel_c > 1))
    if not inside.any():
        return img
    z = cam.zoom * SS
    dist = ndimage.distance_transform_edt(inside) / z
    hgt = np.sqrt(clamp01(dist / 14.0)) * 14 * z
    alb = np.broadcast_to(SHOE, img.shape).copy()
    panel = (ly > top + 10) & (ly < sole_y - 14) & (np.sin(lx * 0.09) > 0.1)
    alb[panel] = SHOE_PANEL * 0.75
    sole = ly > sole_y - 9
    alb[sole] = SOLE * 0.9
    lace = (lx > 24) & (lx < 64) & (ly < top + 5) & (np.sin(lx * 0.7) > 0.8)
    alb[lace] = col('6f6a5c')
    collar = (lx < 22) & (ly < top + 6)
    alb[collar] = SHOE * 0.7
    sh = shade(hgt, alb, strength=1.0 / z, amb=0.22, wrap=0.3, spec=0.18, shin=30)
    return np.where(inside[..., None], sh, img)


# ======================================================================= snake

class SnakeState:
    """Pit-viper pose: coiled posterior body, S-curved neck, articulated head."""

    def __init__(self, coil_c, head_pos, head_dir, gape=0.0, fang_erect=0.0, strike=0.0,
                 lift=1.0, flick=0.0, scale=2.4):
        self.coil_c = np.array(coil_c, float); self.head_pos = np.array(head_pos, float)
        self.head_dir = np.array(head_dir, float) / np.linalg.norm(head_dir)
        self.gape = gape; self.fang = fang_erect; self.strike = strike; self.lift = lift
        self.k = scale


def snake_path(st):
    C = st.coil_c
    pts = []; rad = []
    # tail -> coil (1.35 turns, foreshortened ellipse on the ground plane)
    nC = 150
    for i in range(nC):
        a = i / (nC - 1)
        phi = -1.1 + a * 2 * np.pi * 1.32
        rx = (34 + 30 * a) * st.k; ry = rx * 0.27
        p = C + np.array([rx * np.cos(phi), ry * np.sin(phi)])
        r = (1.6 + 8.6 * smoothstep(0.0, 0.45, a)) * st.k
        pts.append(p); rad.append(r)
    end = pts[-1]
    # neck: S-curve at rest, straight when striking
    hb = st.head_pos - st.head_dir * 2.0 * st.k
    rest_c1 = end + np.array([-110, 10]) * st.lift + np.array([0, -60]) * (1 - st.lift)
    rest_c2 = hb + np.array([70, 95]) * st.lift + np.array([60, 10]) * (1 - st.lift)
    s_c1 = end + (hb - end) * 0.33; s_c2 = end + (hb - end) * 0.66
    c1 = lerp(rest_c1, s_c1, st.strike); c2 = lerp(rest_c2, s_c2, st.strike)
    nN = 70
    for i in range(1, nN):
        a = i / (nN - 1)
        p = ((1 - a) ** 3) * end + 3 * ((1 - a) ** 2) * a * c1 + 3 * (1 - a) * a * a * c2 + a ** 3 * hb
        pts.append(p); rad.append(lerp(10.2, 5.6, a) * st.k)
    pts = np.array(pts); rad = np.array(rad)
    seg_len = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    depth = np.zeros(len(pts))
    for i in range(nC):
        a = i / (nC - 1); phi = -1.1 + a * 2 * np.pi * 1.32
        depth[i] = np.sin(phi) + a * 0.15
    depth[nC:] = 1.3
    return pts, rad, seg_len, depth


def render_snake_body(img, cam, st, shadow=True):
    pts, rad, sl, depth = snake_path(st)
    sp_x, sp_y = cam.to_screen(pts[:, 0], pts[:, 1]); srad = rad * cam.zoom
    tang = np.gradient(pts, axis=0); tang /= np.linalg.norm(tang, axis=1)[:, None] + 1e-9
    perp = np.stack([-tang[:, 1], tang[:, 0]], 1)
    perp[perp[:, 1] < 0] *= -1  # point "down" (toward belly) in screen
    sbuf = np.full((H, W), -1.0); vbuf = np.zeros((H, W)); pxb = np.zeros((H, W)); pyb = np.zeros((H, W))
    rbuf = np.zeros((H, W))
    order = np.argsort(depth, kind='stable')
    if shadow:
        sh = np.zeros((H, W))
        for i in range(0, len(pts), 3):
            if i >= 150:
                break
            x, y = sp_x[i], sp_y[i] + srad[i] * 0.9
            r = srad[i] * 1.5
            x0, x1 = int(max(0, x - r * 2)), int(min(W, x + r * 2 + 1))
            y0, y1 = int(max(0, y - r)), int(min(H, y + r + 1))
            if x0 < x1 and y0 < y1:
                d = ((XX[y0:y1, x0:x1] - x) / (r * 1.6)) ** 2 + ((YY[y0:y1, x0:x1] - y) / (r * 0.45)) ** 2
                sh[y0:y1, x0:x1] = np.maximum(sh[y0:y1, x0:x1], clamp01(1 - d))
        img = img * (1 - 0.55 * blur(sh, 2.0 * cam.zoom ** 0.5))[..., None]
    for i in order:
        x, y, r = sp_x[i], sp_y[i], max(srad[i], 0.6)
        x0, x1 = int(max(0, np.floor(x - r - 1))), int(min(W, np.ceil(x + r + 2)))
        y0, y1 = int(max(0, np.floor(y - r - 1))), int(min(H, np.ceil(y + r + 2)))
        if x0 >= x1 or y0 >= y1:
            continue
        dx = XX[y0:y1, x0:x1] - x; dy = YY[y0:y1, x0:x1] - y
        m = dx * dx + dy * dy <= r * r
        v = (dx * perp[i, 0] + dy * perp[i, 1]) / r
        s = sl[i] + (dx * tang[i, 0] + dy * tang[i, 1]) / cam.zoom
        sbuf[y0:y1, x0:x1] = np.where(m, s, sbuf[y0:y1, x0:x1])
        vbuf[y0:y1, x0:x1] = np.where(m, v, vbuf[y0:y1, x0:x1])
        pxb[y0:y1, x0:x1] = np.where(m, perp[i, 0], pxb[y0:y1, x0:x1])
        pyb[y0:y1, x0:x1] = np.where(m, perp[i, 1], pyb[y0:y1, x0:x1])
        rbuf[y0:y1, x0:x1] = np.where(m, rad[i], rbuf[y0:y1, x0:x1])
    mask = sbuf >= 0
    if not mask.any():
        return img
    v = np.clip(vbuf, -1, 1); nz = np.sqrt(clamp01(1 - v * v))
    nx = pxb * v; ny = pyb * v
    # scale micro-relief
    f1, f2, cid, _, _ = voronoi(sbuf / 1.7, v * rbuf / 1.3, 21)
    scale_dome = 1 - 0.5 * f1
    edge = smoothstep(0.0, 0.12, f2 - f1)
    # dorsal pattern: dark hourglass saddles outlined in pale scales
    ph = np.mod(sbuf / 19.0, 1.0)
    dd = np.abs(ph - 0.5) * 2 + 0.75 * np.abs(v + 0.35)
    alb = np.broadcast_to(SN_BASE, img.shape) * (0.92 + 0.16 * cid)[..., None]
    alb = mix(alb, SN_PALE, smoothstep(0.62, 0.55, dd) * 0.7)
    alb = mix(alb, SN_DARK, smoothstep(0.52, 0.46, dd))
    alb = mix(alb, SN_DARK * 1.2, 0.5 * (np.abs(np.mod(sbuf / 19.0 + 0.5, 1.0) - 0.5) < 0.08) * (v > 0.1) * (v < 0.45))
    alb = mix(alb, SN_BELLY, smoothstep(0.55, 0.75, v))
    alb = alb * (0.78 + 0.22 * edge)[..., None] * (0.9 + 0.1 * scale_dome)[..., None]
    ndl = clamp01((nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2] + 0.25) / 1.25)
    hv = LIGHT + np.array([0, 0, 1]); hv /= np.linalg.norm(hv)
    sp = clamp01(nx * hv[0] + ny * hv[1] + nz * hv[2]) ** 22 * 0.32 * scale_dome
    out = alb * (0.22 + 0.78 * ndl)[..., None] + sp[..., None] + ((1 - nz) ** 3 * 0.25)[..., None] * col('ffe2b0')
    return np.where(mask[..., None], out, img)


def head_profile(lx, ly, L):
    """Pit-viper head in profile: deep jaw at the back, tapering snout. Returns inside mask, height."""
    a = lx / L
    ap = np.clip(a, 0, 1.2)
    hh_top = 6.2 - 2.4 * ap ** 1.4 + 0.8 * np.exp(-((a - 0.62) / 0.08) ** 2)  # supraocular bulge
    hh_bot = 5.6 - 2.4 * ap ** 1.2 + 1.2 * np.exp(-((a - 0.18) / 0.15) ** 2)
    snout = (a > 0.9) & (((a - 0.9) / 0.1) ** 2 + (ly / np.where(ly < 0, hh_top, hh_bot) + 0.0) ** 2 > 1.0)
    inside = (a >= -0.05) & (a <= 1.0) & (ly > -hh_top) & (ly < hh_bot) & ~snout
    hgt = np.sqrt(clamp01(1 - (ly / np.where(ly < 0, hh_top, hh_bot)) ** 2)) * 6.0
    return inside, hgt


def render_snake_head(img, cam, st, alpha=1.0):
    L = 26.0; k = st.k
    d = st.head_dir; nrm = np.array([-d[1], d[0]])
    if nrm[1] < 0:
        nrm = -nrm
    hb = st.head_pos
    c = cam.to_screen(*(hb + d * L * 0.5 * k)); R = L * k * 0.9 * cam.zoom
    x0, x1 = int(max(0, c[0] - R)), int(min(W, c[0] + R + 1))
    y0, y1 = int(max(0, c[1] - R)), int(min(H, c[1] + R + 1))
    if x0 >= x1 or y0 >= y1:
        return img
    sub = (slice(y0, y1), slice(x0, x1))
    X, Y = cam.world_grid(); X = X[sub]; Y = Y[sub]
    rx = X - hb[0]; ry = Y - hb[1]
    lx = (rx * d[0] + ry * d[1]) / k; ly = (rx * nrm[0] + ry * nrm[1]) / k
    hinge = np.array([0.16 * L, 2.0])
    ga = np.radians(70.0) * st.gape
    def rot(px, py, ang):
        c_, s_ = np.cos(ang), np.sin(ang)
        qx = px - hinge[0]; qy = py - hinge[1]
        return c_ * qx - s_ * qy + hinge[0], s_ * qx + c_ * qy + hinge[1]
    # upper head rotates up (negative ly), lower jaw rotates down
    ux, uy = rot(lx, ly, ga * 0.38)
    jx, jy = rot(lx, ly, -ga * 0.62)
    up_in, up_h = head_profile(ux, uy, L); up_in &= uy < 1.6
    lo_in, lo_h = head_profile(jx, jy, L); lo_in &= (jy >= 1.6) & (jx < 0.95 * L)
    mouth = np.zeros_like(up_in)
    if st.gape > 0.05:
        # mouth lining visible between the jaws
        ang = np.arctan2(ly - hinge[1], lx - hinge[0])
        rr = np.sqrt((lx - hinge[0]) ** 2 + (ly - hinge[1]) ** 2)
        mouth = (ang < ga * 0.62) & (ang > -ga * 0.38) & (rr < 0.8 * L) & (lx > hinge[0])
    out = img[sub].copy()
    z = cam.zoom * k
    for inside, hgt, hx, hy, part in ((lo_in, lo_h, jx, jy, 'lo'), (up_in, up_h, ux, uy, 'up')):
        if not inside.any():
            continue
        a = hx / L
        f1, f2, cid, _, _ = voronoi(hx / 1.5, hy / 1.5, 33)
        alb = np.broadcast_to(SN_BASE, hx.shape + (3,)) * (0.9 + 0.15 * cid)[..., None]
        if part == 'up':
            # postocular stripe from eye to jaw angle, pale labials, darker crown
            stripe = np.abs(hy - (-1.2 + (0.62 - a) * 4.5)) < 1.3
            alb = mix(alb, SN_DARK, 0.85 * (stripe & (a < 0.62) & (a > 0.05)))
            alb = mix(alb, SN_PALE, 0.7 * (hy > 0.4))
            alb = mix(alb, SN_BASE * 0.7, 0.4 * (hy < -4.0))
        else:
            alb = mix(alb, SN_BELLY, 0.75)
        alb = alb * (0.8 + 0.2 * smoothstep(0.0, 0.12, f2 - f1))[..., None]
        sh = shade(hgt * z, alb, strength=1.0 / z * 0.9, amb=0.25, wrap=0.3, spec=0.3, shin=26)
        if part == 'up':
            # eye: vertical pupil, amber iris; heat-sensing pit; nostril
            de = np.sqrt((hx - 0.64 * L) ** 2 + (hy + 2.4) ** 2)
            eye = de < 1.9
            iris = mix(col('b48a3a'), col('4d3a1c'), clamp01(de / 1.9))
            sh = np.where(eye[..., None], iris, sh)
            pupil = (np.abs(hx - 0.64 * L) < 0.35) & (np.abs(hy + 2.4) < 1.5)
            sh = np.where(pupil[..., None], col('0c0907'), sh)
            gl = np.sqrt((hx - 0.64 * L + 0.6) ** 2 + (hy + 3.1) ** 2) < 0.45
            sh = np.where(gl[..., None], col('fff3d8'), sh)
            pit = np.sqrt((hx - 0.81 * L) ** 2 + (hy + 0.4) ** 2) < 0.9
            sh = np.where(pit[..., None], col('1b130c'), sh)
            nos = np.sqrt((hx - 0.93 * L) ** 2 + (hy + 1.7) ** 2) < 0.6
            sh = np.where(nos[..., None], col('22170e'), sh)
        out = np.where(inside[..., None], sh, out)
    if mouth.any():
        mo = shade(np.zeros(mouth.shape), np.broadcast_to(MOUTH, out.shape), amb=0.5)
        out = np.where((mouth & ~up_in & ~lo_in)[..., None], mo * 0.85, out)
    img = img.copy()
    img[sub] = over(img[sub], out, alpha * (up_in | lo_in | mouth))
    # fangs (hinged maxilla rotates them forward as the mouth opens)
    if st.fang > 0.02:
        for k, off in ((0, 0.0), (1, 0.9)):
            base_l = np.array([0.84 * L + off, 1.4])
            fa = np.radians(-150 + 115 * st.fang)  # folded back -> erect forward/down
            pts = []
            for j in range(6):
                q = j / 5
                ln = 7.0 * q
                ang = fa + np.radians(25) * q
                bl = base_l + np.array([np.cos(ang), np.sin(ang)]) * ln
                # rotate with upper jaw
                bx, by = bl - hinge
                c_, s_ = np.cos(-ga * 0.38), np.sin(-ga * 0.38)
                wx = c_ * bx - s_ * by + hinge[0]; wy = s_ * bx + c_ * by + hinge[1]
                w = hb + (d * wx + nrm * wy) * k
                pts.append(cam.to_screen(*w))
            pts = np.array(pts)
            for j in range(5):
                r = max(0.5, (1.0 - j / 5) * 0.9 * cam.zoom * k)
                for q in np.linspace(0, 1, 4):
                    p = pts[j] * (1 - q) + pts[j + 1] * q
                    img = splat(img, [p], FANG * (0.95 - 0.1 * k), r, alpha * 0.98)
    return img


# ======================================================================= forest environment

def _blades(seed, n, xr, yr, hr, wr):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(*xr, n); ys = rng.uniform(*yr, n)
    hs = rng.uniform(*hr, n); ws = rng.uniform(*wr, n)
    lean = rng.normal(0, 0.35, n); ph = rng.uniform(0, 6.28, n)
    shade_ = rng.uniform(0.6, 1.15, n); hue = rng.uniform(0, 1, n)
    o = np.argsort(ys)
    return [a[o] for a in (xs, ys, hs, ws, lean, ph, shade_, hue)]


BLADES_FAR = _blades(1, 900, (-500, 1300), (395, 520), (30, 95), (1.0, 2.2))
BLADES_MID = _blades(2, 900, (-500, 1300), (540, 700), (70, 230), (2.0, 4.0))
BLADES_FG = _blades(3, 110, (-500, 1300), (760, 940), (260, 520), (7, 14))


def draw_grass(img, cam, blades, t, parallax=1.0, alpha_blur=0.0, push=None, dark=1.0, tint=None):
    xs, ys, hs, ws, lean, ph, sh, hue = blades
    lay = Image.new('RGB', (W, H)); msk = Image.new('L', (W, H))
    dl = ImageDraw.Draw(lay); dm = ImageDraw.Draw(msk)
    zc = 1 + (cam.zoom - 1) * parallax
    cx = cam.cx * parallax; cy = cam.cy
    base_dark = col('1f3317'); base_mid = col('4f7a2c'); tip = col('b5c15a'); dry = col('a08a4c')
    for i in range(len(xs)):
        bx = (xs[i] - cx) * zc + cam.sx; by = (ys[i] - cy) * zc + cam.sy
        hgt = hs[i] * zc
        if bx < -hgt or bx > W + hgt or by - hgt > H + 50 or by < -50:
            continue
        sway = np.sin(t * 1.9 + ph[i] + xs[i] * 0.013) * 0.13 + lean[i]
        if push is not None:
            px, py, pr, pk = push
            dxp = xs[i] - px
            if abs(dxp) < pr and abs(ys[i] - py) < 40:
                sway += pk * np.sign(dxp + 1e-3) * (1 - abs(dxp) / pr)
        prev = (bx, by)
        nseg = 5
        c_t = mix(base_mid, dry, 0.45 * (hue[i] > 0.78)) if hue[i] > 0.78 else mix(base_mid, tip, hue[i] * 0.5)
        for k in range(1, nseg + 1):
            q = k / nseg
            x = bx + np.sin(sway * q * 1.3) * hgt * q * 0.9
            y = by - np.cos(sway * q * 0.9) * hgt * q
            c = mix(base_dark, c_t, q ** 0.7) * sh[i] * dark
            if tint is not None:
                c = c * tint
            w = max(1, int(round(ws[i] * zc * (1 - q * 0.75))))
            cc = tuple(int(v) for v in clamp01(c) * 255)
            dl.line([prev, (x, y)], fill=cc, width=w); dm.line([prev, (x, y)], fill=255, width=w)
            if k == nseg - 1 and w >= 2:
                hl = tuple(int(v) for v in clamp01(c * 1.35 + 0.05) * 255)
                dl.line([(prev[0] + 0.6, prev[1]), (x + 0.6, y)], fill=hl, width=1)
            prev = (x, y)
    L = np.asarray(lay, float) / 255.0; M = np.asarray(msk, float) / 255.0
    if alpha_blur > 0:
        L = blur(L * M[..., None], alpha_blur); M = blur(M, alpha_blur)
        L = L / np.maximum(M[..., None], 1e-3)
    return over(img, L, M)


def forest_background(cam, t):
    """Deep forest backdrop with canopy light, trunks, bokeh and light shafts (parallax)."""
    p = 0.18; zc = 1 + (cam.zoom - 1) * 0.12
    X = (XX - cam.sx) / zc + cam.cx * p; Y = (YY - cam.sy) / zc + cam.cy
    sky = mix(col('0d1a10'), col('2c4a24'), clamp01(1 - (Y + 150) / 650.0))
    sky = sky + col('7d8f3a')[None, None] * 0.25 * clamp01(fbm(X * 0.006, Y * 0.01, 3, 2) - 0.45)[..., None] * 3
    img = sky.copy()
    rng = np.random.default_rng(7)
    for i in range(16):
        tx = rng.uniform(-300, 900); tw = rng.uniform(16, 60); dk = rng.uniform(0.35, 0.8)
        wob = 6 * np.sin(Y * 0.01 + i)
        m = np.abs(X - tx - wob) < tw / 2
        tc = col('1a1510') * dk + col('39301f') * (1 - dk) * 0.5
        bark = 0.85 + 0.15 * fbm(X * 0.08, Y * 0.02, 2, i)
        img = np.where(m[..., None], tc * bark[..., None], img)
    # bokeh of sunlight through canopy
    bk = np.zeros((H, W))
    for i in range(26):
        bx = rng.uniform(-200, 800); by = rng.uniform(-250, 300); br = rng.uniform(6, 16)
        sx = (bx - cam.cx * p) * zc + cam.sx; sy = (by - cam.cy) * zc + cam.sy
        d = np.sqrt((XX - sx) ** 2 + (YY - sy) ** 2) / (br * zc)
        bk += clamp01(1.2 - d) * rng.uniform(0.3, 0.8)
    img = img + bk[..., None] * col('d9c27a') * 0.35
    img = blur(img, 2.2)
    return img


def ground_plane(img, cam, horizon=430.0):
    X, Y = cam.world_grid()
    below = Y > horizon
    d = np.maximum(Y - horizon + 30, 1)
    gx = X * 3.0 / d; gz = 3600.0 / d   # physically consistent low-camera foreshortening
    n1 = fbm(gx * 0.9, gz * 0.9, 4, 41)
    f1, f2, cid, _, _ = voronoi(gx * 4.5 + 0.6 * fbm(gx * 6, gz * 6, 2, 3), gz * 4.5, 42)
    soil = mix(col('2a1e14'), col('5a4329'), n1)
    n2 = fbm(gx * 4.0, gz * 4.0, 3, 47)
    leaf = (cid > 0.6) & (f1 < 0.22 + 0.25 * n2) & (n1 > 0.4)
    lc = mix(col('35261a'), col('5e4a2e'), cid * 0.8 + 0.2 * n2)
    soil = np.where(leaf[..., None], lc * (0.7 + 0.5 * (1 - f1))[..., None], soil)
    hgt = (n1 * 6 + (leaf * (0.4 - f1)) * 8) * cam.zoom
    gsh = shade(hgt, soil, strength=0.6, amb=0.35, wrap=0.4, spec=0.04)
    haze = clamp01((Y - horizon) / 80.0)
    gsh = mix(col('22301c'), gsh, haze)
    return np.where(below[..., None], gsh, img)
