"""BioPixel molecular assets: shaded atoms/spheres, phospholipid bilayer with PLA2 hydrolysis,
collagen-IV basement-membrane mesh, IgG antibodies.  Stylised but structurally faithful."""
import numpy as np
from PIL import Image, ImageDraw
from .core import *
from .cells import protein_blob, protein_shape, draw_protein

C_HEAD = col('e98a78'); C_PHOS = col('f4c27a'); C_TAIL = col('efe3b6'); C_PLA2 = col('e2a23a')
C_ION = col('7fc4ff'); C_TMP = col('7d6aa8')


def sphere(img, cx, cy, r, color, alpha=1.0, spec=0.45):
    x0 = int(max(0, cx - r - 1)); x1 = int(min(W, cx + r + 2)); y0 = int(max(0, cy - r - 1)); y1 = int(min(H, cy + r + 2))
    if x0 >= x1 or y0 >= y1 or alpha <= 0.01:
        return img
    sx = XX[y0:y1, x0:x1] - cx; sy = YY[y0:y1, x0:x1] - cy
    rr = (sx * sx + sy * sy) / (r * r)
    m = rr < 1
    nz = np.sqrt(clamp01(1 - rr)); nx = sx / r; ny = sy / r
    ndl = clamp01((nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2] + 0.3) / 1.3)
    hv = LIGHT + np.array([0, 0, 1.0]); hv /= np.linalg.norm(hv)
    sp = clamp01(nx * hv[0] + ny * hv[1] + nz * hv[2]) ** 30 * spec
    c = color * (0.25 + 0.8 * ndl)[..., None] + sp[..., None] + ((1 - nz) ** 3 * 0.25)[..., None] * color
    img[y0:y1, x0:x1] = over(img[y0:y1, x0:x1], c, m * alpha)
    return img


def wavy_tail(p0, direction, L, ph, kinks=0.0, n=7):
    d = np.asarray(direction, float); d /= np.linalg.norm(d); nrm = np.array([-d[1], d[0]])
    pts = []
    for k in range(n + 1):
        q = k / n
        off = np.sin(q * 6.0 + ph) * 1.6 + kinks * np.sin(q * 3.1 + ph * 2) * 6
        pts.append(np.asarray(p0) + d * q * L + nrm * off)
    return pts


class Bilayer:
    """Two-leaflet phospholipid membrane in screen space."""

    def __init__(self, y_mid=320.0, spacing=15.0, x_range=(-30, 400), head_r=6.3, tail_len=25.0, seed=4):
        rng = np.random.default_rng(seed)
        xs = np.arange(x_range[0], x_range[1], spacing)
        self.lip = []
        for leaf, sgn in (('up', -1), ('lo', 1)):
            for x in xs:
                xx = x + (spacing / 2 if leaf == 'lo' else 0) + rng.normal(0, 1.0)
                self.lip.append(dict(x=xx, leaf=leaf, sgn=sgn, ph=rng.uniform(0, 6.28), jit=rng.normal(0, 1.2),
                                     fa_dir=rng.uniform(-1, 1), wob=rng.uniform(0.6, 1.4)))
        self.y_mid = y_mid; self.head_r = head_r; self.tail_len = tail_len

    def draw(self, img, t, hydro=lambda lip: -1.0, gap=lambda x, leaf: 0.0, disorder=lambda x, leaf: 0.0,
             zoom=1.0, cx=180.0, cy=320.0, alpha=1.0, tint=1.0):
        lay = Image.new('RGB', (W, H)); msk = Image.new('L', (W, H))
        dl = ImageDraw.Draw(lay); dm = ImageDraw.Draw(msk)
        heads = []
        hr = self.head_r * zoom; tl = self.tail_len * zoom
        free_fa = []
        for lp in self.lip:
            x = lp['x']; sgn = lp['sgn']
            dis = disorder(x, lp['leaf']); g = gap(x, lp['leaf'])
            x_shift = g
            hy = self.y_mid + sgn * (self.tail_len + self.head_r + 1.5) + lp['jit'] + dis * 6 * np.sin(t * 2 + lp['ph'])
            hx = x + x_shift + 1.2 * np.sin(t * 1.3 + lp['ph']) * lp['wob'] + dis * 5 * np.cos(t * 1.7 + lp['ph'])
            tilt = dis * 0.6 * np.sin(lp['ph'] * 3)
            sx = (hx - cx) * zoom + W / 2; sy = (hy - cy) * zoom + H / 2
            tdir = np.array([np.sin(tilt), -sgn * np.cos(tilt)])
            hyd = hydro(lp)  # time since hydrolysis (<0 = intact)
            for k, off in enumerate((-2.6, 2.6)):
                base = np.array([sx + off * zoom, sy]) + tdir * hr * 0.8
                if k == 1 and hyd >= 0:
                    # sn-2 fatty acid released by PLA2: drifts away from the membrane
                    q = ease_out(min(hyd / 1.2, 1.0), 2)
                    drift = np.array([lp['fa_dir'] * 50, sgn * 70]) * q * zoom
                    base = base + drift
                    tdd = -tdir + np.array([lp['fa_dir'] * q, 0])
                    pts = wavy_tail(base, tdd, tl * 0.95, lp['ph'] + t * 3, kinks=q)
                    free_fa.append((pts, 1 - 0.6 * q))
                    continue
                pts = wavy_tail(base, tdir, tl, lp['ph'] + off + t * 1.5, kinks=dis * 0.7)
                pts = [tuple(p) for p in pts]
                wz = max(1, int(round(2.2 * zoom)))
                c = tuple(int(v) for v in clamp01(C_TAIL * 0.85 * tint) * 255)
                dl.line(pts, fill=c, width=wz); dm.line(pts, fill=255, width=wz)
            heads.append((sx, sy, hr * (0.92 if hyd >= 0 else 1.0), hyd >= 0))
        for pts, a in free_fa:
            pts = [tuple(p) for p in pts]
            c = tuple(int(v) for v in clamp01(col('f6d27a') * tint) * 255)
            wz = max(1, int(round(2.2 * zoom)))
            dl.line(pts, fill=c, width=wz); dm.line(pts, fill=int(255 * a), width=wz)
        L_ = np.asarray(lay, float) / 255.0; M = np.asarray(msk, float) / 255.0
        img = over(img, L_, M * alpha)
        for sx, sy, r, lyso in heads:
            img = sphere(img, sx, sy, r, (mix(C_HEAD, col('c0708a'), 0.5) if lyso else C_HEAD) * tint, alpha)
            img = sphere(img, sx - r * 0.25, sy - r * 0.25, r * 0.42, C_PHOS * tint, alpha * 0.9, spec=0.6)
        return img


def collagen_mesh(seed=6, box=(-60, -60, 420, 700), step=44.0):
    """Irregular polygonal collagen IV network: nodes + edges (basement-membrane lattice)."""
    rng = np.random.default_rng(seed)
    xs = np.arange(box[0], box[2], step); ys = np.arange(box[1], box[3], step * 0.86)
    nodes = []
    idx = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            idx[(i, j)] = len(nodes)
            nodes.append((x + (j % 2) * step / 2 + rng.normal(0, step * 0.18), y + rng.normal(0, step * 0.18)))
    edges = []
    for (i, j), a in idx.items():
        for di, dj in ((1, 0), (0, 1), (1 if j % 2 else 0, 1), (-1 if j % 2 == 0 else 0, 1)):
            b = idx.get((i + di, j + dj))
            if b is not None and rng.uniform() < 0.9:
                edges.append((a, b, rng.uniform(0, 6.28)))
    return np.array(nodes), edges


def draw_mesh(img, nodes, edges, cam, t, cut=lambda e, mid: 0.0, color=col('f0c98a'), width=3.0, alpha=1.0):
    lay = Image.new('RGB', (W, H)); msk = Image.new('L', (W, H))
    dl = ImageDraw.Draw(lay); dm = ImageDraw.Draw(msk)
    hl_lay = []
    for ei, (a, b, ph) in enumerate(edges):
        pa = np.array(nodes[a]); pb = np.array(nodes[b])
        mid = (pa + pb) / 2
        c = cut(ei, mid)  # 0 intact .. 1 cleaved & recoiled
        nrm = np.array([-(pb - pa)[1], (pb - pa)[0]]); nrm /= np.linalg.norm(nrm) + 1e-9
        def P(q):
            p = pa + (pb - pa) * q + nrm * np.sin(q * np.pi * 2 + ph + t * 0.8) * 2.5
            return cam.to_screen(*p)
        if c <= 0:
            segs = [[P(q) for q in np.linspace(0, 1, 9)]]
        else:
            rec = 0.5 - 0.42 * ease_out(c, 2)
            segs = [[P(q) for q in np.linspace(0, rec, 6)], [P(q) for q in np.linspace(1 - rec, 1, 6)]]
        wz = max(1, int(round(width * cam.zoom)))
        cc = tuple(int(v) for v in clamp01(color * (1 - 0.35 * min(c, 1))) * 255)
        hl = tuple(int(v) for v in clamp01(color * 1.3 + 0.1) * 255)
        for sgp in segs:
            sgp = [tuple(p) for p in sgp]
            dl.line(sgp, fill=cc, width=wz); dm.line(sgp, fill=int(255 * (1 - 0.45 * min(c, 1))), width=wz)
            if wz >= 3:
                dl.line([(p[0] - wz * 0.25, p[1] - wz * 0.25) for p in sgp], fill=hl, width=max(1, wz // 3))
    L_ = np.asarray(lay, float) / 255.0; M = np.asarray(msk, float) / 255.0
    img = over(img, L_, M * alpha)
    return img


def antibody(img, cx, cy, size, rot, color=col('8fc8e8'), alpha=1.0):
    """IgG: two Fab arms + Fc stem built from immunoglobulin-domain beads (Y shape)."""
    c, s = np.cos(rot), np.sin(rot)
    def R(x, y):
        return cx + size * (c * x - s * y), cy + size * (s * x + c * y)
    beads = []
    for k in range(2):                      # Fc stem
        beads.append((R(0, 0.55 + k * 0.5), 0.33))
    for sgn in (-1, 1):                     # Fab arms
        for k in range(2):
            beads.append((R(sgn * (0.35 + k * 0.42), -0.2 - k * 0.42), 0.32))
    beads.append((R(0, 0.05), 0.25))        # hinge
    pts = np.array([b[0] for b in beads]); rad = np.array([b[1] for b in beads]) * size
    return protein_blob(img, pts, rad, color, alpha=alpha, rim_col=col('e6f6ff'))
