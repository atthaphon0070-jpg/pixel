"""BioPixel reusable tissue assets: skin cross-section, venom plume system.

World units in the section ~ 6 um.  Surface at y = 0, depth increases downward.
"""
import numpy as np
from .core import *
from .anatomy import skin_albedo

C_EPI = col('e3b9a5'); C_BASAL = col('a86f5c'); C_CORN = col('efd6bf'); C_NUC = col('5b3a6b')
C_DERM = col('d98f91'); C_COLL = col('f2c4b8'); C_FIBRO = col('7b4a72')
C_FAT = col('efe2c6'); C_SEPT = col('d79a8e'); C_FASCIA = col('efe2d4')
C_MUS = col('9e2f33'); C_MUS_LT = col('c9545a'); C_BLOOD = col('a4161f'); C_RBC = col('d42a2f')
C_NERVE = col('e8c66a'); C_VEN = col('f0b240'); C_VEN_HI = col('fff1a8'); C_VEN_GRN = col('c9cf5a')


def layer_bounds(X):
    ye = 16 + 5 * np.sin(X / 11.0) * (0.6 + 0.6 * fbm(X * 0.02, 1.0 + 0 * X, 2, 4)) + 5 * (fbm(X * 0.05, 0.0 * X, 2, 1) - 0.5)
    yd = 125 + 34 * (fbm(X * 0.012, 3.0 + 0 * X, 3, 2) - 0.5)
    yh = 268 + 40 * (fbm(X * 0.009, 7.0 + 0 * X, 3, 3) - 0.5)
    return ye, yd, yh


def skin_section(X, Y, t=0.0, zoom=1.0, swell=0.0, inflame=0.0):
    """Returns albedo (H,W,3), height (H,W) in world units, emissive (H,W,3)."""
    ye, yd, yh = layer_bounds(X)
    alb = np.zeros(X.shape + (3,)); hgt = np.zeros(X.shape); emi = np.zeros(X.shape + (3,))
    det = clamp01((zoom - 1.5) / 4.0)
    # oedema: tissue spacing expands (sample coordinates contract around origin)
    if swell > 0:
        r = np.sqrt(X ** 2 + (Y - 120) ** 2)
        k = 1 - 0.12 * swell * np.exp(-(r / 220) ** 2)
        X = X * k; Y = 120 + (Y - 120) * k

    # ------------------------------------------------ epidermis
    epi = (Y >= 0) & (Y < ye)
    f1, f2, cid, cx, cy = voronoi(X / 5.0, Y / (2.2 + 1.6 * clamp01(Y / 16.0)), 101)
    edge = smoothstep(0.0, 0.12, f2 - f1)
    cell = mix(C_EPI, C_BASAL, smoothstep(0.65, 1.0, Y / np.maximum(ye, 1)))
    cell = cell * (0.9 + 0.12 * cid)[..., None]
    nuc = (f1 < 0.2) & (Y > 4)
    cell = mix(cell, C_NUC, 0.75 * nuc)
    corn = Y < 3.2
    cell = np.where(corn[..., None], C_CORN * (0.9 + 0.1 * np.sin(Y * 3.0))[..., None], cell)
    alb = np.where(epi[..., None], cell * (0.75 + 0.25 * edge)[..., None], alb)
    hgt = np.where(epi, 1.8 * (1 - f1) * edge, hgt)

    # ------------------------------------------------ dermis (papillary + reticular)
    der = (Y >= ye) & (Y < yd)
    warp_ = fbm(X * 0.02, Y * 0.02, 3, 111)
    w = Y + 9 * np.sin(X / 23.0 + warp_ * 5) + 4 * np.sin(X / 7.0 + Y * 0.05)
    bundle = smoothstep(0.15, 0.55, np.sin(w * 0.34) * 0.5 + 0.5) * smoothstep(ye + 12, ye + 30, Y)
    fibril = 0.5 + 0.5 * np.sin(w * 2.7 + X * 0.05)
    loose = 0.5 + 0.5 * np.sin((X * 0.6 + Y * 0.9 + warp_ * 20))
    dcol = mix(C_DERM * 0.85, C_COLL, 0.7 * bundle * (0.8 + 0.2 * fibril * det + 0.2 * (1 - det)))
    dcol = mix(dcol, C_COLL * 0.95, 0.25 * loose * (1 - smoothstep(ye + 12, ye + 30, Y)))
    dh = bundle * (2.5 + 0.8 * fibril * det) + 0.4 * loose
    # fibroblasts: spindle cells aligned with collagen
    g1, g2, gid, gx, gy = voronoi(X / 34.0, Y / 22.0, 121)
    ex = (X - gx * 34.0) / 5.0; ey = (Y - gy * 22.0) / 1.5
    fib = (ex * ex + ey * ey < 1) & (gid < 0.35)
    dcol = mix(dcol, C_FIBRO, 0.85 * fib); dh = np.where(fib, dh + 1.5 * np.sqrt(clamp01(1 - ex * ex - ey * ey)), dh)
    alb = np.where(der[..., None], dcol, alb); hgt = np.where(der, dh, hgt)

    # papillary capillary loops (hairpin loops in dermal papillae)
    ph = np.mod(X / (2 * np.pi * 11.0) + 0.25, 1.0) - 0.5
    lx = ph * 2 * np.pi * 11.0
    loop = (np.abs(np.abs(lx) - 2.2) < 1.3) & (Y > ye - 2) & (Y < ye + 22) & (np.sin(X / 11.0) > -2)
    loop &= (Y > 8) & (np.abs(lx) < 3.6) & (hash2(np.floor(X / 69.1).astype(int), 0 * X.astype(int), 3) < 0.0)
    alb = np.where(loop[..., None], C_BLOOD * (0.9 + 0.3 * (np.sin(Y * 1.5 - t * 6) > 0.4))[..., None], alb)
    hgt = np.where(loop, hgt + 1.2, hgt)

    # horizontal sub-papillary plexus + deeper vessels (cross-sections)
    vessels = [((70.0, 92.0), 10.0, 2.0), ((-95.0, 104.0), 13.0, 1.2), ((150.0, 230.0), 16.0, 2.5),
               ((-40.0, 300.0), 7.0, 1.6), ((10.0, 118.0), 5.0, 1.0)]
    for (vx, vy), vr, wall in vessels:
        d = np.sqrt((X - vx) ** 2 + (Y - vy) ** 2)
        vm = d < vr
        lum = d < vr - wall
        rb = 0.5 + 0.5 * np.sin(X * 1.1 + t * 3) * np.sin(Y * 1.3)
        vc = np.where(lum[..., None], mix(C_BLOOD, C_RBC, rb), C_SEPT * 1.05)
        alb = np.where(vm[..., None], vc, alb)
        hgt = np.where(vm, np.sqrt(clamp01(1 - (d / vr) ** 2)) * vr * 0.5, hgt)
    plex = (np.abs(Y - (yd - 14 + 6 * np.sin(X / 37.0))) < 1.5) & (fbm(X * 0.02, 5.0 + 0 * X, 2, 9) > 0.42)
    alb = np.where(plex[..., None], C_BLOOD * 1.05, alb); hgt = np.where(plex, hgt + 1.0, hgt)

    # sensory nerve fibre branching toward the epidermis
    nx_ = 40 + 18 * np.sin(Y / 40.0)
    nerve = (np.abs(X - nx_) < 1.6) & (Y > ye) & (Y < 260)
    br = (np.abs(X - (nx_ - (Y - 60) * 0.7)) < 1.1) & (Y > ye) & (Y < 60)
    nm = nerve | br
    alb = np.where(nm[..., None], C_NERVE * 0.9, alb); hgt = np.where(nm, hgt + 1.3, hgt)

    # ------------------------------------------------ hypodermis (adipose)
    hyp = (Y >= yd) & (Y < yh)
    a1, a2, aid, ax, ay = voronoi(X / 27.0, Y / 23.0, 131)
    wall = smoothstep(0.0, 0.06, a2 - a1)
    inner = clamp01(1 - a1 * 1.25)
    fat = mix(C_SEPT * 1.1, mix(C_FAT * 0.78, C_FAT * 1.05, inner ** 0.7) * (0.92 + 0.12 * aid)[..., None], wall)
    # flattened adipocyte nuclei pressed against the membrane
    an = (a2 - a1 < 0.09) & (a2 - a1 > 0.02) & (np.abs(np.arctan2(Y / 23.0 - ay, X / 27.0 - ax) - (aid * 6 - 3)) < 0.25)
    fat = mix(fat, C_NUC, 0.7 * an)
    # septal capillaries
    sv = (a2 - a1 < 0.035) & (fbm(X * 0.05, Y * 0.05, 2, 133) > 0.62)
    fat = np.where(sv[..., None], C_BLOOD, fat)
    alb = np.where(hyp[..., None], fat, alb)
    hgt = np.where(hyp, np.sqrt(inner) * 10 * wall, hgt)
    emi = np.where(hyp[..., None], (wall * inner ** 2 * 0.10)[..., None] * col('fff0c0'), emi)  # translucency

    # ------------------------------------------------ fascia + skeletal muscle
    fas = (Y >= yh) & (Y < yh + 7)
    alb = np.where(fas[..., None], C_FASCIA * (0.9 + 0.1 * np.sin(X * 0.4))[..., None], alb)
    hgt = np.where(fas, 1.5, hgt)
    mus = Y >= yh + 7
    row = (Y - yh) / 17.0 + 0.9 * fbm(X * 0.006, Y * 0.008, 3, 141)
    fv = np.mod(row, 1.0); fid = np.floor(row)
    cyl = np.sqrt(clamp01(1 - (2 * fv - 1) ** 2))
    stri = 0.5 + 0.5 * np.sin(X * 1.15 + fid * 1.7)
    mcol = mix(C_MUS, C_MUS_LT, 0.25 * stri + 0.1)
    mcol = mcol * (0.88 + 0.12 * hash2(fid.astype(int), 0 * fid.astype(int), 9))[..., None]
    endo = (fv < 0.06) | (fv > 0.94) | ((np.mod(fid, 5) == 0) & (fv < 0.12))
    mcol = np.where(endo[..., None], C_SEPT * 0.8, mcol)
    mn = (np.abs(fv - 0.12) < 0.06) & (np.mod(X + fid * 37, 60) < 7)
    mcol = mix(mcol, C_NUC, 0.8 * mn)
    alb = np.where(mus[..., None], mcol, alb)
    hgt = np.where(mus, cyl * 7 + 0.3 * stri * det, hgt)

    # inflammation tint (hyperaemia)
    if inflame > 0:
        r = np.sqrt(X ** 2 + (Y - 120) ** 2)
        k = inflame * np.exp(-(r / 200) ** 2)
        alb = mix(alb, alb * col('ff8a6a') * 1.1, 0.5 * k)
    return alb, hgt, emi


def render_section(cam, t, top_mode='surface', swell=0.0, inflame=0.0, light=None):
    X, Y = cam.world_grid()
    alb, hgt, emi = skin_section(X, Y, t, cam.zoom, swell, inflame)
    img = shade(hgt * cam.zoom, alb, strength=0.5, amb=0.3, wrap=0.5, spec=0.18, shin=18,
                sss=0.35, sss_col=col('b03a3a'), rim=0.25, rim_col=col('ffd0c0'))
    img = img + emi
    # cinematic light falloff (artistic visualisation light, not tissue emission)
    lp = np.exp(-(((XX - W * 0.38) / (W * 0.9)) ** 2 + ((YY - H * 0.35) / (H * 0.7)) ** 2))
    img = img * (0.55 + 0.55 * lp)[..., None]
    above = Y < 0
    if above.any():
        if top_mode == 'surface':
            # outer skin surface seen at a grazing angle (cut-away block)
            d = -Y
            sx = X; sz = d * 3.2
            sa = skin_albedo(sx, sz, zoom=cam.zoom * 2, seed=3)
            sh = np.clip(1.0 - d / 900.0, 0.35, 1.0)
            hh = fbm(sx * 0.3, sz * 0.3, 3, 8) * 3
            ss = shade(hh * cam.zoom, sa, strength=0.6, amb=0.35, wrap=0.5, spec=0.12)
            ss = ss * sh[..., None] * 0.85
            img = np.where(above[..., None], ss, img)
        else:
            img = np.where(above[..., None], col('120a0c'), img)
        # bright cut edge
        edge = np.abs(Y) < 1.0 / cam.zoom * 1.2
        img = np.where(edge[..., None], img * 1.35 + 0.08, img)
    return img


# ======================================================================= venom system

class VenomPlume:
    """Venom deposit from the fang orifice spreading through interstitial spaces."""

    def __init__(self, origin=(-4.0, 205.0), seed=9, n=420):
        self.o = np.array(origin, float)
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0, 2 * np.pi, n)
        self.rad = np.sqrt(rng.uniform(0, 1, n))
        self.ph = rng.uniform(0, 6.28, n); self.sz = rng.uniform(0.6, 1.4, n)
        self.kind = rng.uniform(0, 1, n)
        lobes = rng.uniform(0, 2 * np.pi, 7)
        self.lobes = lobes; self.lobe_r = rng.uniform(0.5, 1.1, 7)

    def radius(self, age):
        return 0 if age <= 0 else 95 * np.sqrt(min(age, 9.0) / 9.0) + 8 * min(age, 0.5) / 0.5

    def field(self, X, Y, age):
        R = self.radius(age)
        if R <= 0:
            return np.zeros_like(X)
        dx = X - self.o[0]; dy = (Y - self.o[1]) * 1.25   # spreads more laterally along fascial planes
        a = np.arctan2(dy, dx)
        lob = 1.0
        for la, lr in zip(self.lobes, self.lobe_r):
            lob = lob + 0.18 * lr * np.cos(a - la) ** 8
        n = fbm(X * 0.03 + age * 0.05, Y * 0.03, 3, 77)
        r = np.sqrt(dx * dx + dy * dy) / (R * lob * (0.75 + 0.5 * n))
        return clamp01(1 - r)

    def particles(self, age):
        R = self.radius(age)
        r = self.rad * R * 1.05
        wob = 3 * np.sin(age * 1.7 + self.ph)
        x = self.o[0] + np.cos(self.ang) * r + wob
        y = self.o[1] + np.sin(self.ang) * r * 0.8 + 2 * np.cos(age * 1.3 + self.ph)
        return x, y


def draw_venom(img, cam, plume, age, strength=1.0, particles=True, mol_scale=0.45):
    if age <= 0:
        return img
    X, Y = cam.world_grid()
    V = plume.field(X, Y, age)
    a = smoothstep(0.0, 0.45, V) * 0.42 * strength
    tint = mix(C_VEN, C_VEN_GRN, 0.35 * fbm(X * 0.05, Y * 0.05, 2, 3))
    img = img * (1 - a[..., None] * 0.35) + tint * a[..., None] * 0.8
    # selective luminescent outline of the diffusion front
    edge = np.exp(-((V - 0.06) / 0.05) ** 2) * (V > 0) * 0.5 * strength
    img = img + edge[..., None] * C_VEN_HI * 0.55
    if particles:
        px, py = plume.particles(age)
        sx, sy = cam.to_screen(px, py)
        r = np.clip(mol_scale * cam.zoom * plume.sz, 0.6, 9)
        ok = (sx > -10) & (sx < W + 10) & (sy > -10) & (sy < H + 10)
        cols = np.where(plume.kind[:, None] > 0.7, C_VEN_GRN[None], C_VEN_HI[None] * 0.95)
        img = splat(img, np.stack([sx[ok], sy[ok]], 1), cols[ok], r[ok], 0.85 * strength)
        if cam.zoom > 3:  # molecular lumps (protein-like) at high magnification
            for dx_, dy_ in ((0.5, 0.3), (-0.4, 0.45)):
                img = splat(img, np.stack([sx[ok] + dx_ * r[ok], sy[ok] + dy_ * r[ok]], 1),
                            cols[ok] * 0.8, r[ok] * 0.6, 0.8 * strength)
    return img
