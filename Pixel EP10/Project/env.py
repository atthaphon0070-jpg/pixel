"""Biological environment layers (prerendered once, cached as reusable assets).

All anatomy is organic tissue - no machinery. Colour is artistic (BioPixel
palette) while the anatomical relationships stay recognisable.
"""
import os
import json
import numpy as np
from PIL import Image
from scipy import ndimage
from core import (hexc, lerp, smooth, tube_polyline, shaded_ellipse, soft_disc, glow, grid,
                  NAVY, TEAL, CYAN, PEARL, PINK, BURG, NOISE)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ENV_DIR = os.path.join(ROOT, 'Biological_Environments')
CACHE = os.path.join(ROOT, 'Render', 'layer_cache')
os.makedirs(CACHE, exist_ok=True)

# tissue colours
CYTO = hexc('#E7AFB8')       # epithelium cytoplasm (warm biological pink)
CYTO_D = hexc('#9C5A72')
SERT = hexc('#F1D3D6')       # Sertoli cytoplasm (paler)
SERT_D = hexc('#B98597')
NUC = hexc('#7A3F70')        # nuclei
NUC_D = hexc('#3F2045')
CHROM = hexc('#2E1634')
TUB = hexc('#EBB3B4')        # tubule exterior
TUB_D = hexc('#8C4A62')
TUB_HI = hexc('#FFE4E0')
OUT_T = hexc('#3A1C34')
RBC = hexc('#C2414F')
RBC_D = hexc('#6E1D33')
LEY = hexc('#D89A6A')
EPI = hexc('#9FD3D9')        # epididymis duct tint (cool, to separate it from the testis)
EPI_D = hexc('#2E6B80')


def big_noise(h, w, scale, k=0):
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    return ndimage.map_coordinates(NOISE[k], [(gy / scale).ravel(), (gx / scale).ravel()], order=1,
                                   mode='wrap').reshape(h, w)


def save_rgba(rgb, a, path):
    arr = np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)[..., None]], axis=2)
    Image.fromarray((arr * 255 + 0.5).astype(np.uint8), 'RGBA').save(path)


def coil_path(rng, x0, y0, n, step, inside, curv=0.16, heading=None, steer=0.25):
    """Smooth random coil confined by an `inside(x, y)` predicate."""
    pts = [(x0, y0)]
    th = rng.uniform(0, 2 * np.pi) if heading is None else heading
    w = 0.0
    x, y = x0, y0
    for i in range(n):
        w = 0.86 * w + rng.normal(0, curv)
        th += w
        nx, ny = x + np.cos(th) * step, y + np.sin(th) * step
        tries = 0
        while not inside(nx, ny) and tries < 12:
            th += steer * (1 if rng.random() < 0.5 else -1) * 3
            nx, ny = x + np.cos(th) * step, y + np.sin(th) * step
            tries += 1
        if tries >= 12:
            break
        x, y = nx, ny
        pts.append((x, y))
    p = np.array(pts, np.float32)
    if len(p) > 5:
        p = ndimage.gaussian_filter1d(p, 1.2, axis=0, mode='nearest')
    return p


# =====================================================================================
# E2 - clinical anatomical cutaway of the testis (+ rete testis, efferent ductules,
#      epididymis). Also used as the route map.
# =====================================================================================
def build_anatomy_layer(force=False):
    path = os.path.join(CACHE, 'anatomy.png')
    meta_p = os.path.join(CACHE, 'anatomy.json')
    if os.path.exists(path) and not force:
        return Image.open(path).convert('RGBA'), json.load(open(meta_p))
    Wl, Hl = 1600, 2200
    rgb = np.zeros((Hl, Wl, 3), np.float32)
    a = np.zeros((Hl, Wl), np.float32)
    rng = np.random.default_rng(22)
    gx, gy = grid(0, Hl, 0, Wl)
    cx, cy, rx, ry = 650, 1230, 500, 690
    ang = -0.10
    c, s = np.cos(ang), np.sin(ang)
    u = ((gx - cx) * c + (gy - cy) * s) / rx
    v = (-(gx - cx) * s + (gy - cy) * c) / ry
    rr = u * u + v * v
    body = rr <= 1
    n1 = big_noise(Hl, Wl, 9, 1)
    base = lerp(hexc('#341830'), hexc('#5E2948'), n1[..., None])
    rgb[body] = base[body]
    a[body] = 1

    def in_body(x, y, m=0.93):
        uu = ((x - cx) * c + (y - cy) * s) / rx
        vv = (-(x - cx) * s + (y - cy) * c) / ry
        return uu * uu + vv * vv < m * m

    mx, my = cx + 360, cy - 230   # mediastinum / rete testis (posterior-superior)
    n_lob = 11
    sept_angles = np.linspace(np.pi * 0.40, np.pi * 1.66, n_lob + 1)
    tex = 0.86 + 0.28 * big_noise(Hl, Wl, 2.2, 2)
    tubules = []
    for i in range(n_lob):
        a0, a1 = sept_angles[i] + 0.035, sept_angles[i + 1] - 0.035

        def inside(x, y, a0=a0, a1=a1):
            th = np.arctan2(y - my, x - mx) % (2 * np.pi)
            d = np.hypot(x - mx, y - my)
            return in_body(x, y, 0.91) and a0 <= th <= a1 and d > 150
        for k in range(14):
            th0 = rng.uniform(a0, a1)
            d0 = rng.uniform(250, 1000)
            x0, y0 = mx + np.cos(th0) * d0, my + np.sin(th0) * d0
            if not inside(x0, y0):
                continue
            p = coil_path(rng, x0, y0, 300, 6.0, inside, curv=0.3)
            if len(p) > 4:
                tube_polyline(rgb, p, 8.0, TUB, TUB_D, outline=OUT_T, hi=TUB_HI, tex=tex)
                tubules.append(p[::4].tolist())
    for th in sept_angles:
        pts = []
        for d in np.linspace(140, 1400, 200):
            x, y = mx + np.cos(th) * d, my + np.sin(th) * d
            if not in_body(x, y, 0.975):
                break
            pts.append((x + np.sin(d * 0.03) * 5, y + np.cos(d * 0.025) * 4))
        if len(pts) > 2:
            tube_polyline(rgb, np.array(pts), 3.0, hexc('#C98DAA'), hexc('#6C3557'))
    # straight tubules converge into the rete testis network
    rete_pts = []
    for k in range(30):
        x0 = mx + rng.uniform(-110, 30); y0 = my + rng.uniform(-160, 170)
        p = coil_path(rng, x0, y0, 26, 6,
                      lambda x, y: np.hypot((x - mx) / 0.8, y - my) < 180 and in_body(x, y, 0.99), curv=0.4)
        if len(p) > 3:
            tube_polyline(rgb, p, 4.2, hexc('#86DDEA'), hexc('#1E5D77'), outline=hexc('#0F2238'))
    rete_center = (mx - 20, my)
    # tunica albuginea
    ring = body & (rr > 0.95)
    sh = np.clip(-u * 0.7 - v * 0.7, 0, 1)
    rgb[ring] = lerp(hexc('#A85C7C'), hexc('#F2C9D3'), np.broadcast_to(sh[..., None], rgb.shape))[ring]
    rgb[body & (rr > 0.991)] = OUT_T
    # ---- epididymis: caput (top) - corpus - cauda (bottom) along the posterior border
    N = 140
    tt = np.linspace(0, 1, N)
    ys = cy - ry * 1.02 + (ry * 1.85) * tt
    xb = cx + rx * np.sqrt(np.clip(1 - ((ys - cy) / ry) ** 2, 0.02, 1)) * 0.97
    wid = 120 - 72 * smooth(tt * 3) + 38 * smooth((tt - 0.78) * 5)
    epi = np.stack([xb + wid * 0.55 - 30 * (tt < 0.12) * (1 - tt / 0.12), ys], 1).astype(np.float32)
    em = np.zeros((Hl, Wl), np.float32)
    tube_polyline(rgb, epi, wid, hexc('#3F7F95'), hexc('#173A54'), outline=OUT_T, mask_out=em)
    a = np.maximum(a, em)
    # dense coiled duct inside the epididymis envelope
    tex2 = 0.85 + 0.3 * big_noise(Hl, Wl, 2.0, 3)
    for j in range(5):
        k0 = int(j * N / 5)

        def inside_e(x, y):
            xi, yi = int(x), int(y)
            return 0 <= xi < Wl and 0 <= yi < Hl and em[yi, xi] > 0 and \
                np.min(np.hypot(epi[:, 0] - x, epi[:, 1] - y) - wid) < -14
        p = coil_path(rng, epi[k0 + 3, 0], epi[k0 + 3, 1], 420, 6.0, inside_e, curv=0.3)
        if len(p) > 4:
            tube_polyline(rgb, p, 7.0, EPI, EPI_D, outline=hexc('#0E2133'), hi=hexc('#E6FBFF'), tex=tex2)
    # ductus deferens leaving the cauda
    dd = np.stack([np.linspace(epi[-1, 0] + 30, epi[-1, 0] + 170, 40),
                   epi[-1, 1] - 40 - 1000 * np.linspace(0, 1, 40) ** 1.2], 1)
    dd[:, 0] += 25 * np.sin(np.linspace(0, 6, 40))
    tube_polyline(rgb, dd, 16, hexc('#4D8FA3'), hexc('#173A54'), outline=OUT_T, hi=hexc('#BEEFF7'))
    dmask = np.zeros((Hl, Wl), np.float32)
    tube_polyline(np.zeros_like(rgb), dd, 16, PEARL, PEARL, mask_out=dmask)
    a = np.maximum(a, dmask)
    # efferent ductules: rete testis -> caput epididymidis
    eff = []
    for k in range(9):
        y0 = my - 130 + k * 26
        p0 = np.array([mx + 60, y0]); p1 = epi[8 + k * 2] - np.array([60, 0])
        n = 40
        ts = np.linspace(0, 1, n)[:, None]
        p = p0 + (p1 - p0) * ts
        p[:, 1] += np.sin(ts[:, 0] * np.pi * 7 + k) * 9 * np.sin(ts[:, 0] * np.pi)
        tube_polyline(rgb, p, 5.0, hexc('#9BE3EE'), hexc('#226683'), outline=hexc('#0E2133'))
        m2 = np.zeros((Hl, Wl), np.float32)
        eff.append(p.tolist())
    # efferent region alpha
    ex0, ex1 = int(mx + 40), int(epi[10, 0])
    a[int(my - 160):int(my + 140), ex0:ex1] = np.maximum(a[int(my - 160):int(my + 140), ex0:ex1],
                                                          (rgb[int(my - 160):int(my + 140), ex0:ex1].sum(2) > 0.05))
    meta = dict(size=[Wl, Hl], testis=[cx, cy, rx, ry, ang], rete=list(rete_center),
                epididymis=epi.tolist(), efferent=eff, tubule=tubules[3])
    save_rgba(rgb, a, path)
    json.dump(meta, open(meta_p, 'w'))
    Image.open(path).save(os.path.join(ENV_DIR, 'Anatomy', 'testis_epididymis_cutaway.png'))
    return Image.open(path).convert('RGBA'), meta


# =====================================================================================
# E3 - coiled seminiferous tubules in depth (3 parallax layers)
# =====================================================================================
def build_coil_layers(force=False):
    out = []
    specs = [  # (radius, n_tubes, fog, seed, size)
        (11, 26, 0.62, 31, (1500, 2400)),
        (19, 16, 0.28, 32, (1700, 2700)),
        (32, 13, 0.0, 33, (2000, 3200)),
    ]
    for li, (r, n, fog, seed, (Wl, Hl)) in enumerate(specs):
        path = os.path.join(CACHE, f'coils_{li}.png')
        if os.path.exists(path) and not force:
            out.append(Image.open(path).convert('RGBA'))
            continue
        rng = np.random.default_rng(seed)
        rgb = np.zeros((Hl, Wl, 3), np.float32)
        a = np.zeros((Hl, Wl), np.float32)
        tex = 0.84 + 0.32 * big_noise(Hl, Wl, max(1.5, r / 5), li)
        for k in range(n):
            x0, y0 = rng.uniform(0.1, 0.9) * Wl, rng.uniform(0.08, 0.92) * Hl
            p = coil_path(rng, x0, y0, int(3600 / r * 6), r * 0.6,
                          lambda x, y: 0.03 * Wl < x < 0.97 * Wl and 0.03 * Hl < y < 0.97 * Hl,
                          curv=0.09 + 0.5 / r)
            if len(p) < 5:
                continue
            base = lerp(TUB, hexc('#F6C9C2'), rng.random() * 0.5)
            tube_polyline(rgb, p, r, base, TUB_D, outline=OUT_T if r > 15 else hexc('#55253F'),
                          hi=TUB_HI, mask_out=a, tex=tex)
        # cell-surface speckle (germ cells visible through the tubule wall)
        if r > 15:
            sp = big_noise(Hl, Wl, r / 6, 2)
            spots = (sp > 0.68) & (a > 0)
            rgb[spots] = lerp(rgb[spots], hexc('#B76781'), 0.5)
        # depth fog toward deep navy/teal
        fogc = lerp(NAVY, TEAL, 0.35)
        rgb = lerp(rgb, fogc[None, None, :], fog)
        save_rgba(rgb, a, path)
        out.append(Image.open(path).convert('RGBA'))
    Image.open(os.path.join(CACHE, 'coils_2.png')).save(
        os.path.join(ENV_DIR, 'Anatomy', 'seminiferous_tubules_coil_near.png'))
    return out


# =====================================================================================
# E4 - seminiferous tubule cross-section (seminiferous epithelium)
# =====================================================================================
SEC_N = 2400
SEC_C = SEC_N / 2
SEC_RB = 900     # basement membrane radius
SEC_RL = 330     # lumen radius


def build_section(force=False):
    path = os.path.join(CACHE, 'section.png')
    meta_p = os.path.join(CACHE, 'section.json')
    if os.path.exists(path) and not force:
        return Image.open(path).convert('RGB'), json.load(open(meta_p))
    N = SEC_N
    rng = np.random.default_rng(44)
    gx, gy = grid(0, N, 0, N)
    dx, dy = gx - SEC_C, gy - SEC_C
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    n1 = big_noise(N, N, 7, 0)
    n2 = big_noise(N, N, 2.5, 1)
    # interstitial tissue
    rgb = lerp(hexc('#1A1A3A'), hexc('#3B1E3E'), (n1 * 0.8 + n2 * 0.2)[..., None]).astype(np.float32)
    fib = (np.sin(th * 40 + n1 * 25 + n2 * 10) * 0.5 + 0.5) * (r > SEC_RB)
    rgb += (hexc('#552D46') * 0.10)[None, None, :] * fib[..., None]
    # capillaries with red blood cells outside the basement membrane
    for k in range(7):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = SEC_RB + rng.uniform(80, 220)
        ts = np.linspace(0, rng.uniform(0.5, 0.9), 60)
        p = np.stack([SEC_C + np.cos(a0 + ts) * (rad + 30 * np.sin(ts * 9)),
                      SEC_C + np.sin(a0 + ts) * (rad + 30 * np.sin(ts * 9))], 1)
        tube_polyline(rgb, p, 20, hexc('#6E2A45'), hexc('#2C1230'), outline=hexc('#1A0C20'))
        for q in p[::4]:
            shaded_ellipse(rgb, q[0] + rng.normal(0, 4), q[1] + rng.normal(0, 4), 9, 6, rng.uniform(0, 3),
                           RBC, RBC_D, outline=hexc('#4A0F22'))
    # Leydig cells (interstitial, hormone-producing) in small clusters
    for k in range(40):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = SEC_RB + rng.uniform(60, 400)
        x0, y0 = SEC_C + np.cos(a0) * rad, SEC_C + np.sin(a0) * rad
        for j in range(rng.integers(2, 5)):
            x, y = x0 + rng.normal(0, 22), y0 + rng.normal(0, 22)
            shaded_ellipse(rgb, x, y, 17, 14, rng.uniform(0, 3), LEY, hexc('#7A4632'), outline=hexc('#2A1420'))
            shaded_ellipse(rgb, x + 3, y - 2, 6, 6, 0, hexc('#5A2E3E'), hexc('#2A1420'))
    # epithelium (between basement membrane and lumen)
    epi = (r <= SEC_RB) & (r >= SEC_RL - 10)
    rr_ = np.clip((r - SEC_RL) / (SEC_RB - SEC_RL), 0, 1)
    ecol = lerp(hexc('#E7A9B6'), hexc('#C47D93'), rr_[..., None]) * (0.88 + 0.22 * n2[..., None])
    rgb[epi] = ecol[epi]
    # Sertoli cells: tall columns from the basement membrane to the lumen
    n_s = 22
    s_angles = np.sort(rng.uniform(0, 2 * np.pi, n_s) * 0 + np.linspace(0, 2 * np.pi, n_s, endpoint=False)
                       + rng.normal(0, 0.04, n_s))
    sert_cols = []
    for sa in s_angles:
        dth = np.angle(np.exp(1j * (th - sa)))
        width = (0.045 + 0.02 * np.sin(r * 0.03 + sa * 5)) * (SEC_RB / np.maximum(r, 1)) ** 0.6
        m = epi & (np.abs(dth) < width) & (r < SEC_RB - 6)
        rgb[m] = lerp(rgb[m], SERT * (0.92 + 0.12 * n2[m][:, None]), 0.75)
        edge = epi & (np.abs(np.abs(dth) - width) < 0.004) & (r < SEC_RB - 6)
        rgb[edge] = lerp(rgb[edge], SERT_D, 0.6)
        # Sertoli nucleus: pale, irregular oval near the base, with a prominent nucleolus
        nr = SEC_RB - 95
        nx, ny = SEC_C + np.cos(sa) * nr, SEC_C + np.sin(sa) * nr
        shaded_ellipse(rgb, nx, ny, 34, 21, sa, hexc('#C9A7D1'), hexc('#6E4C84'), outline=hexc('#3A2448'))
        shaded_ellipse(rgb, nx + np.cos(sa) * 2, ny + np.sin(sa) * 2, 7, 7, 0, hexc('#4A2050'), NUC_D)
        sert_cols.append(float(sa))
    sert_arr = np.array(s_angles)

    def near_sert(a, rad, tol=0.06):
        d = np.abs(np.angle(np.exp(1j * (sert_arr - a))))
        return d.min() < tol * (SEC_RB / rad) ** 0.6

    # spermatogonia on the basement membrane
    for k in range(150):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = SEC_RB - rng.uniform(22, 38)
        if near_sert(a0, rad, 0.04):
            continue
        x, y = SEC_C + np.cos(a0) * rad, SEC_C + np.sin(a0) * rad
        shaded_ellipse(rgb, x, y, 24, 18, a0 + np.pi / 2, hexc('#E2A3B4'), CYTO_D, outline=hexc('#4A2240'))
        shaded_ellipse(rgb, x, y, 14, 11, a0 + np.pi / 2, hexc('#6A3266'), NUC_D)
    # primary spermatocytes: large, with thread-like chromatin
    for k in range(220):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(SEC_RB - 240, SEC_RB - 80)
        if near_sert(a0, rad):
            continue
        x, y = SEC_C + np.cos(a0) * rad, SEC_C + np.sin(a0) * rad
        rc = rng.uniform(34, 42)
        shaded_ellipse(rgb, x, y, rc, rc * 0.92, a0, hexc('#F0BBC6'), CYTO_D, outline=hexc('#5A2A48'))
        shaded_ellipse(rgb, x, y, rc * 0.62, rc * 0.58, a0, hexc('#9A5A8E'), hexc('#4E2652'))
        for q in range(9):
            t0 = rng.uniform(0, 2 * np.pi); t1 = t0 + rng.uniform(0.6, 1.6)
            ts = np.linspace(t0, t1, 6)
            rr2 = rc * rng.uniform(0.15, 0.48)
            p = np.stack([x + np.cos(ts) * rr2, y + np.sin(ts) * rr2], 1)
            tube_polyline(rgb, p, 1.6, CHROM, CHROM)
    # round spermatids near the lumen
    for k in range(380):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(SEC_RL + 95, SEC_RL + 260)
        if near_sert(a0, rad, 0.045):
            continue
        x, y = SEC_C + np.cos(a0) * rad, SEC_C + np.sin(a0) * rad
        shaded_ellipse(rgb, x, y, 20, 19, 0, hexc('#F7CBD2'), CYTO_D, outline=hexc('#5A2A48'))
        shaded_ellipse(rgb, x, y, 10, 10, 0, hexc('#8E4E86'), NUC_D)
        # acrosomal granule
        soft_disc(rgb, x - np.cos(a0) * 8, y - np.sin(a0) * 8, 2.5, hexc('#F3E3FF'), 0.9)
    # elongating spermatids: heads embedded towards the basement, tails into the lumen
    tails = []
    for k in range(260):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(SEC_RL + 15, SEC_RL + 70)
        x, y = SEC_C + np.cos(a0) * rad, SEC_C + np.sin(a0) * rad
        L = rng.uniform(150, 260)
        ts = np.linspace(0, 1, 20)
        dirx, diry = -np.cos(a0), -np.sin(a0)
        wob = np.sin(ts * 6 + rng.uniform(0, 6)) * 10 * ts
        p = np.stack([x + dirx * L * ts - diry * wob, y + diry * L * ts + dirx * wob], 1)
        tails.append(p)
        tube_polyline(rgb, p, np.linspace(2.4, 1.0, 20), hexc('#E9EEF5'), hexc('#7C86A6'))
        shaded_ellipse(rgb, x, y, 9, 5.5, a0, hexc('#F4F6FA'), hexc('#7E7AA8'), outline=hexc('#2B2448'))
    # lumen
    lum = r < SEC_RL - 10
    lcol = lerp(hexc('#16314F'), hexc('#2A5470'), (1 - r / SEC_RL)[..., None] * 0.6 + n1[..., None] * 0.3)
    rgb[lum] = lerp(rgb[lum], lcol[lum], 0.78)
    for p in tails:  # redraw tail ends over the lumen tint
        m = np.hypot(p[:, 0] - SEC_C, p[:, 1] - SEC_C) < SEC_RL - 8
        if m.sum() > 2:
            tube_polyline(rgb, p[m], 1.1, hexc('#DCE6F0'), hexc('#7C86A6'), alpha=0.8)
    # basement membrane + peritubular myoid cells
    bm = np.abs(r - SEC_RB) < 5
    rgb[bm] = lerp(hexc('#2E7F9A'), CYAN, np.clip(np.sin(th * 3) * 0.5 + 0.5, 0, 1)[bm][:, None] * 0.7)
    rgb[np.abs(r - SEC_RB - 6) < 1.5] = hexc('#14243C')
    for k in range(70):
        a0 = rng.uniform(0, 2 * np.pi)
        rad = SEC_RB + 16
        shaded_ellipse(rgb, SEC_C + np.cos(a0) * rad, SEC_C + np.sin(a0) * rad, 30, 6, a0 + np.pi / 2,
                       hexc('#B48AA8'), hexc('#4B2A4E'), outline=hexc('#20122A'))
    rgb = np.clip(rgb, 0, 1)
    Image.fromarray((rgb * 255 + .5).astype(np.uint8)).save(path)
    meta = dict(n=N, rb=SEC_RB, rl=SEC_RL, sertoli=sert_cols)
    json.dump(meta, open(meta_p, 'w'))
    Image.open(path).resize((1200, 1200), Image.LANCZOS).save(
        os.path.join(ENV_DIR, 'Anatomy', 'seminiferous_tubule_cross_section.png'))
    return Image.open(path).convert('RGB'), meta


# =====================================================================================
# E11 - epididymis (densely coiled duct) for the finale
# =====================================================================================
def build_epididymis(force=False):
    path = os.path.join(CACHE, 'epididymis.png')
    meta_p = os.path.join(CACHE, 'epididymis.json')
    if os.path.exists(path) and not force:
        return Image.open(path).convert('RGBA'), json.load(open(meta_p))
    Wl, Hl = 2000, 3000
    rng = np.random.default_rng(77)
    rgb = np.zeros((Hl, Wl, 3), np.float32)
    a = np.zeros((Hl, Wl), np.float32)
    N = 200
    tt = np.linspace(0, 1, N)
    spine = np.stack([1000 + 260 * np.sin(tt * np.pi * 1.1 + 0.3) - 200 * tt, 380 + 2300 * tt], 1)
    wid = 330 - 200 * smooth(tt * 2.6) + 90 * smooth((tt - 0.78) * 5)

    def inside(x, y):
        d = np.hypot(spine[:, 0] - x, spine[:, 1] - y) - wid
        return d.min() < -10
    tex = 0.84 + 0.32 * big_noise(Hl, Wl, 4, 3)
    # one long continuous duct, coiled back and forth (start = entrance at the caput)
    entrance = (float(spine[0, 0] - 40), float(spine[0, 1] - 200))
    pts = [np.array([[entrance[0], entrance[1]], [spine[2, 0], spine[2, 1]]])]
    seg_starts = []
    for j in range(26):
        k0 = int(j * (N - 1) / 26)
        p = coil_path(rng, spine[k0, 0] + rng.normal(0, 20), spine[k0, 1], 600, 8, inside, curv=0.22)
        if len(p) > 4:
            tube_polyline(rgb, p, 24, EPI, EPI_D, outline=hexc('#0B1D2E'), hi=hexc('#E9FCFF'), mask_out=a, tex=tex)
    # incoming efferent duct towards the entrance
    p = np.stack([np.linspace(entrance[0] - 420, entrance[0], 50),
                  entrance[1] + 40 * np.sin(np.linspace(0, 5, 50))], 1)
    tube_polyline(rgb, p, 26, hexc('#A5E6EF'), hexc('#226683'), outline=hexc('#0B1D2E'), hi=hexc('#F0FFFF'),
                  mask_out=a)
    save_rgba(rgb, a, path)
    meta = dict(size=[Wl, Hl], entrance=list(entrance), spine=spine.tolist())
    json.dump(meta, open(meta_p, 'w'))
    Image.open(path).save(os.path.join(ENV_DIR, 'Anatomy', 'epididymis_coiled_duct.png'))
    return Image.open(path).convert('RGBA'), meta


if __name__ == '__main__':
    import time
    import sys
    f = '--force' in sys.argv
    for fn in (build_anatomy_layer, build_coil_layers, build_section, build_epididymis):
        t = time.time()
        fn(force=f)
        print(fn.__name__, round(time.time() - t, 1), 's')
