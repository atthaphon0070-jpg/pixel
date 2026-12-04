"""BioPixel reusable cellular assets: ECM backdrop, collagen fibres, skeletal muscle fibre,
fibroblast, capillary with endothelium/basement membrane, red & white blood cells.
No faces, no limbs: realism comes from morphology, light and motion only.
"""
import numpy as np
from PIL import Image, ImageDraw
from .core import *

C_ECM_BG = col('230a10'); C_ECM2 = col('4a1820'); C_COL = col('e8b9a6')
C_MF = col('8e2430'); C_MF_LT = col('c4505a'); C_SARCO = col('ffc4c0')
C_CYTO = col('d9a3a8'); C_NUCL = col('6a3a78'); C_NUCLEOLUS = col('3b1d4a')
C_ENDO = col('e0a0a4'); C_BM = col('f0c98a'); C_PLASMA = col('e88a7c'); C_RBC = col('c3121e')
C_NEUT = col('e9dfe8'); C_NEUT_NUC = col('8a5f9e'); C_MACRO = col('e3b8bf')


def fibre_set(seed, n, box, length=(120, 400), wav=(4, 14), width=(1, 3)):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = rng.uniform(box[0], box[2]); y = rng.uniform(box[1], box[3])
        a = rng.normal(-0.4, 0.5); L = rng.uniform(*length); A = rng.uniform(*wav)
        w = rng.uniform(*width); ph = rng.uniform(0, 6.28); c = rng.uniform(0.6, 1.1)
        out.append((x, y, a, L, A, w, ph, c))
    return out


def draw_fibres(img, cam, fibres, t, alpha=0.85, blur_s=0.0, color=C_COL, broken=None, wave_t=0.0):
    lay = Image.new('RGB', (W, H)); msk = Image.new('L', (W, H))
    dl = ImageDraw.Draw(lay); dm = ImageDraw.Draw(msk)
    for i, (x, y, a, L, A, w, ph, c) in enumerate(fibres):
        d = np.array([np.cos(a), np.sin(a)]); nrm = np.array([-d[1], d[0]])
        n = 24; pts = []
        brk = broken(i, x, y) if broken else 0.0
        for k in range(n + 1):
            q = k / n - 0.5
            p = np.array([x, y]) + d * q * L + nrm * A * np.sin(q * L / 26.0 + ph + wave_t * t)
            pts.append(cam.to_screen(*p))
        wz = max(1, int(round(w * cam.zoom ** 0.85)))
        cc = tuple(int(v) for v in clamp01(color * c) * 255)
        hl = tuple(int(v) for v in clamp01(color * c * 1.25 + 0.06) * 255)
        if brk > 0:  # fibre severed: two halves recoil away from the cut
            m = n // 2; gap = int(brk * n * 0.35)
            segs = [pts[:max(1, m - gap)], pts[min(n, m + gap):]]
        else:
            segs = [pts]
        for sgp in segs:
            if len(sgp) < 2:
                continue
            dl.line(sgp, fill=cc, width=wz); dm.line(sgp, fill=int(255 * alpha * (1 - 0.5 * brk)), width=wz)
            if wz >= 3:
                dl.line([(p[0] - 0.7, p[1] - 0.7) for p in sgp], fill=hl, width=max(1, wz // 3))
    L_ = np.asarray(lay, float) / 255.0; M = np.asarray(msk, float) / 255.0
    if blur_s > 0:
        L_ = blur(L_ * M[..., None], blur_s); M = blur(M, blur_s); L_ = L_ / np.maximum(M[..., None], 1e-3)
    return over(img, L_, M)


def ecm_backdrop(cam, t, tone=1.0, base=None, base2=None):
    X, Y = cam.world_grid()
    n = fbm(X * 0.006 + t * 0.02, Y * 0.006, 4, 301)
    img = mix(base if base is not None else C_ECM_BG, base2 if base2 is not None else C_ECM2, smoothstep(0.3, 0.8, n))
    # out-of-focus deep structures (cells in other focal planes)
    f1, f2, cid, _, _ = voronoi(X * 0.004 + 3.1, Y * 0.004, 303)
    deep = smoothstep(0.55, 0.2, f1) * (cid > 0.5)
    img = img + deep[..., None] * col('5a2330') * 0.35
    return blur(img * tone, 2.0)


def muscle_fibre(img, cam, p0, d, R, t, damage=None, phase=0.0):
    """Skeletal muscle fibre (myocyte) segment: sarcomere banding, myofibrils, peripheral nuclei,
    translucent sarcolemma.  damage(along) -> 0..1 local injury (PLA2 myotoxicity)."""
    X, Y = cam.world_grid()
    d = np.asarray(d, float) / np.linalg.norm(d); nrm = np.array([-d[1], d[0]])
    rx = X - p0[0]; ry = Y - p0[1]
    along = rx * d[0] + ry * d[1]; perp = rx * nrm[0] + ry * nrm[1]
    D = damage(along) if damage is not None else np.zeros_like(along)
    Rl = R * (1 + 0.025 * np.sin(along / 90.0)) * (1 + 0.12 * D)
    Rl = Rl + D * 6 * (fbm(along * 0.06, perp * 0.02 + t * 0.3, 2, 311) - 0.5) * 2
    u = perp / Rl
    m = np.abs(u) < 1
    if not m.any():
        return img, m
    h = np.sqrt(clamp01(1 - u * u)) * Rl
    jit = D * 5 * (fbm(along * 0.05, perp * 0.05, 2, 313) - 0.5)
    sarc = np.sin((along + jit * 6) * 2 * np.pi / 9.0 + phase)
    zline = np.abs(np.sin((along + jit * 6) * np.pi / 9.0 + phase / 2)) < 0.12
    order = 1 - D
    band = 0.5 + 0.5 * sarc * order
    myof = 0.5 + 0.5 * np.sin(perp * 1.1 + 0.3 * np.sin(along * 0.02))
    alb = mix(C_MF, C_MF_LT, 0.45 * band + 0.12 * myof)
    alb = mix(alb, C_MF * 0.6, 0.35 * zline * order)
    # hypercontraction clumps & loss of cross-striation in injured region
    clump = smoothstep(0.55, 0.8, fbm(along * 0.04, perp * 0.04, 3, 317)) * D
    alb = mix(alb, col('4e1024'), 0.75 * clump)
    alb = mix(alb, col('b0687a'), 0.25 * D * (1 - clump))
    # peripheral nuclei (flattened, just under the sarcolemma)
    nu = ((np.mod(along + 40, 150) - 75) / 22) ** 2 + ((np.abs(u) - 0.82) / 0.09) ** 2 < 1
    alb = mix(alb, C_NUCL, 0.8 * nu)
    h = h + 3 * nu + 1.2 * band * order
    sh = shade(h * cam.zoom, alb, strength=0.35 / max(cam.zoom, 0.5) * cam.zoom ** 0.3, amb=0.26, wrap=0.5,
               spec=0.22, shin=22, sss=0.4, sss_col=col('ff5a5a'), rim=0.9, rim_col=C_SARCO * 0.8)
    # membrane blebs on the injured surface
    img = np.where(m[..., None], sh, img)
    return img, m


def cell_sdf_spindle(X, Y, c, ang, L, Wd, seed=0, t=0.0, bleb=0.0):
    d = np.array([np.cos(ang), np.sin(ang)]); nrm = np.array([-d[1], d[0]])
    rx = X - c[0]; ry = Y - c[1]
    a = (rx * d[0] + ry * d[1]) / L; b = (rx * nrm[0] + ry * nrm[1])
    # spindle body with tapering processes
    half = Wd * np.clip(1 - np.abs(a) ** 1.6, 0, 1) ** 1.2 + 1.2
    wob = 1 + 0.12 * (fbm(a * 3 + t * 0.2, 1.0 + 0 * a, 2, seed) - 0.5) + bleb * 0.45 * (vnoise(a * 9, b * 0.2 + t, seed + 5) > 0.6)
    half = half * wob
    inside = (np.abs(a) < 1) & (np.abs(b) < half)
    u = b / np.maximum(half, 1e-3)
    return inside, u, a, half


def fibroblast(img, cam, c, ang, L, Wd, t, seed=0, bleb=0.0, alpha=1.0):
    X, Y = cam.world_grid()
    inside, u, a, half = cell_sdf_spindle(X, Y, c, ang, L, Wd, seed, t, bleb)
    if not inside.any():
        return img
    h = np.sqrt(clamp01(1 - u * u)) * half
    gran = fbm(X * 0.25, Y * 0.25, 2, seed + 3)
    alb = mix(C_CYTO * 0.8, C_CYTO, gran)
    # nucleus + nucleolus
    nd = (a / 0.32) ** 2 + (u / 0.62) ** 2
    nuc = nd < 1
    alb = mix(alb, C_NUCL, 0.85 * nuc)
    alb = mix(alb, C_NUCLEOLUS, 0.9 * (((a - 0.06) / 0.07) ** 2 + ((u + 0.1) / 0.18) ** 2 < 1))
    h = h + 4 * np.sqrt(clamp01(1 - nd))
    # rough ER / mitochondria granules
    gr = (vnoise(X * 0.6, Y * 0.6, seed + 9) > 0.78) & ~nuc
    alb = mix(alb, col('b56a7a'), 0.5 * gr)
    alb = mix(alb, col('8a5a70'), 0.4 * bleb * (vnoise(X * 0.15, Y * 0.15, seed) > 0.55))
    sh = shade(h * cam.zoom, alb, strength=0.3 * cam.zoom ** 0.2, amb=0.3, wrap=0.6, spec=0.25, shin=20,
               sss=0.4, sss_col=col('ff9090'), rim=1.0, rim_col=col('ffd8dc'))
    return over(img, sh, inside * 0.92 * alpha)


# ======================================================================= proteins (metaball molecules)

def protein_blob(img, centers, radii, color, light_k=1.0, alpha=1.0, rim_col=None, pad=6):
    """Protein-inspired lumpy molecule rendered as a shaded metaball surface in screen space."""
    centers = np.asarray(centers, float); radii = np.asarray(radii, float)
    x0 = int(max(0, np.floor((centers[:, 0] - radii).min() - pad))); x1 = int(min(W, np.ceil((centers[:, 0] + radii).max() + pad)))
    y0 = int(max(0, np.floor((centers[:, 1] - radii).min() - pad))); y1 = int(min(H, np.ceil((centers[:, 1] + radii).max() + pad)))
    if x0 >= x1 or y0 >= y1:
        return img
    sx = XX[y0:y1, x0:x1]; sy = YY[y0:y1, x0:x1]
    f = np.zeros(sx.shape)
    for (cx, cy), r in zip(centers, radii):
        f += np.exp(-((sx - cx) ** 2 + (sy - cy) ** 2) / (r * r))
    m = f > 0.45
    if not m.any():
        return img
    h = np.sqrt(np.maximum(f - 0.45, 0)) * radii.mean() * 1.4
    sub = img[y0:y1, x0:x1]
    sh = shade(h, np.broadcast_to(color, sub.shape), strength=1.0 * light_k, amb=0.3, wrap=0.4, spec=0.45, shin=30,
               rim=0.7, rim_col=rim_col if rim_col is not None else color * 1.3)
    img = img.copy()
    img[y0:y1, x0:x1] = over(sub, sh, m * alpha)
    return img


def protein_shape(seed, n=8, spread=0.55):
    rng = np.random.default_rng(seed)
    offs = rng.normal(0, spread, (n, 2)); rad = rng.uniform(0.45, 0.75, n)
    offs[0] = 0; rad[0] = 0.8
    return offs, rad


def draw_protein(img, cx, cy, size, shape, color, rot=0.0, alpha=1.0, rim_col=None):
    offs, rad = shape
    c, s = np.cos(rot), np.sin(rot)
    pts = np.stack([cx + size * (c * offs[:, 0] - s * offs[:, 1]), cy + size * (s * offs[:, 0] + c * offs[:, 1])], 1)
    return protein_blob(img, pts, rad * size, color, alpha=alpha, rim_col=rim_col)


# ======================================================================= blood cells

def rbc(img, cx, cy, r, tilt, rot, alpha=1.0, color=C_RBC, deform=0.0):
    """Biconcave anucleate erythrocyte. tilt: 0 face-on .. 1 edge-on.  Pallor centre, no nucleus."""
    x0 = int(max(0, cx - r - 2)); x1 = int(min(W, cx + r + 3)); y0 = int(max(0, cy - r - 2)); y1 = int(min(H, cy + r + 3))
    if x0 >= x1 or y0 >= y1:
        return img
    sx = XX[y0:y1, x0:x1] - cx; sy = YY[y0:y1, x0:x1] - cy
    c, s = np.cos(rot), np.sin(rot)
    lx = c * sx + s * sy; ly = -s * sx + c * sy
    sq = max(1 - tilt * 0.72, 0.28)
    lx = lx * (1 + deform * 0.25 * np.sign(lx) * (lx > 0))
    rr2 = (lx / r) ** 2 + (ly / (r * sq)) ** 2
    m = rr2 < 1
    if not m.any():
        return img
    rr = np.sqrt(np.minimum(rr2, 1))
    # Evans-Fung biconcave thickness profile
    th = np.sqrt(clamp01(1 - rr * rr)) * (0.21 + 2.0 * rr * rr - 1.12 * rr ** 4)
    h = th * r * (0.9 if tilt < 0.6 else 1.2)
    alb = np.broadcast_to(color, (y1 - y0, x1 - x0, 3)) * (0.75 + 0.35 * clamp01(th / 0.9))[..., None]
    sh = shade(h, alb, strength=0.6, amb=0.25, wrap=0.4, spec=0.4, shin=26, sss=0.6, sss_col=col('ff3a2a'),
               rim=0.4, rim_col=col('ff8a7a'))
    img = img.copy()
    img[y0:y1, x0:x1] = over(img[y0:y1, x0:x1], sh, m * alpha)
    return img


def neutrophil(img, cx, cy, r, t, seed=0, squeeze=0.0, sq_dir=(1, 0), alpha=1.0):
    """Neutrophil: ruffled spherical leukocyte, granular cytoplasm, 3-5 lobed nucleus."""
    x0 = int(max(0, cx - r * 1.8)); x1 = int(min(W, cx + r * 1.8)); y0 = int(max(0, cy - r * 1.8)); y1 = int(min(H, cy + r * 1.8))
    if x0 >= x1 or y0 >= y1:
        return img
    sx = XX[y0:y1, x0:x1] - cx; sy = YY[y0:y1, x0:x1] - cy
    d = np.array(sq_dir, float); d /= np.linalg.norm(d)
    a = sx * d[0] + sy * d[1]; b = -sx * d[1] + sy * d[0]
    a = a / (1 + squeeze * 0.8); b = b * (1 + squeeze * 0.5)
    ang = np.arctan2(b, a)
    ruff = 1 + 0.025 * np.sin(ang * 9 + t * 2 + seed) + 0.015 * np.sin(ang * 17 - t * 3) + 0.04 * np.sin(ang * 2 + seed)
    rr = np.sqrt(a * a + b * b) / (r * ruff)
    m = rr < 1
    if not m.any():
        return img
    r0 = np.sqrt(a * a + b * b) / (r * 1.04)
    h = np.sqrt(clamp01(1 - r0 * r0)) * r
    gran = vnoise((XX[y0:y1, x0:x1]) * 0.9, YY[y0:y1, x0:x1] * 0.9, seed)
    alb = np.broadcast_to(C_NEUT, sx.shape + (3,)) * (0.88 + 0.12 * gran)[..., None]
    # multilobed nucleus
    nl = np.zeros(sx.shape)
    # segmented nucleus: 3-4 lobes joined by thin chromatin strands along a curved path
    rng_ = np.random.default_rng(seed)
    path = [(r * 0.42 * np.cos(seed + 2.2 * q), r * 0.30 * np.sin(1.3 * seed + 2.6 * q)) for q in np.linspace(0, 1, 4)]
    for i, (lx_, ly_) in enumerate(path):
        rl = r * rng_.uniform(0.17, 0.23)
        nl = np.maximum(nl, clamp01(1 - ((a - lx_) ** 2 + (b - ly_) ** 2) / rl ** 2))
        if i:
            px, py = path[i - 1]
            for q in np.linspace(0, 1, 6):
                cx_, cy_ = px + (lx_ - px) * q, py + (ly_ - py) * q
                nl = np.maximum(nl, clamp01(1 - ((a - cx_) ** 2 + (b - cy_) ** 2) / (r * 0.06) ** 2))
    alb = mix(alb, C_NEUT_NUC, 0.6 * smoothstep(0.0, 0.3, nl))
    h = h + nl * r * 0.15
    sh = shade(h, alb, strength=0.7, amb=0.3, wrap=0.5, spec=0.3, shin=20, sss=0.3, sss_col=col('ffb0c8'),
               rim=0.8, rim_col=col('f6eaff'))
    img = img.copy()
    img[y0:y1, x0:x1] = over(img[y0:y1, x0:x1], sh, m * alpha)
    return img


def macrophage(img, cx, cy, r, t, seed=0, alpha=1.0):
    """Tissue macrophage: large irregular cell with ruffled membrane and extending pseudopodia,
    vacuolated cytoplasm and an eccentric kidney-shaped nucleus."""
    rng = np.random.default_rng(seed)
    n = 14
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 0.4, n)
    ext = 0.55 + 0.25 * np.sin(t * 0.9 + rng.uniform(0, 6.28, n)) + rng.uniform(0, 0.3, n)
    pts = [(cx, cy)] + [(cx + np.cos(a) * r * e, cy + np.sin(a) * r * e * 0.85) for a, e in zip(ang, ext)]
    rad = [r * 0.85] + [r * rng.uniform(0.28, 0.42) for _ in range(n)]
    img = protein_blob(img, pts, rad, C_MACRO * 0.92, alpha=alpha * 0.95, rim_col=col('fff0f6'))
    # vacuoles + nucleus (drawn as soft shaded inclusions)
    for k in range(6):
        a = rng.uniform(0, 6.28); d = rng.uniform(0.2, 0.55) * r
        img = protein_blob(img, [(cx + np.cos(a) * d, cy + np.sin(a) * d)], [r * 0.12], col('f4e6c8'), alpha=alpha * 0.55)
    img = protein_blob(img, [(cx - r * 0.2, cy - r * 0.05), (cx + r * 0.05, cy + r * 0.12)], [r * 0.3, r * 0.26],
                       col('7a5a92'), alpha=alpha * 0.85)
    return img
