"""BioPixel 3.1 environments A-E. Each returns a float32 HxWx3 background;
foreground particles/organisms are drawn by separate helpers onto PIL."""
from bp_core import *
from bp_chars import OUTLINE

NZ1 = fft_noise(512, 512, 2.4, 1)
NZ2 = fft_noise(512, 512, 1.6, 2)
NZ3 = fft_noise(256, 256, 3.0, 3)


# ------------------------------------------------------------- PHASE A: duct
def env_duct(t, scroll, zoom=1.0, cx=W / 2, contraction=1.0, lumen=(0.2, 0.8)):
    """Clinical cut-away of the ductus (vas) deferens: layered muscular wall,
    peristaltic contraction waves travelling upward, luminous fluid lumen."""
    y = (YY - H / 2) / zoom + H / 2
    x = (XX - cx) / zoom
    wave = np.zeros_like(y)
    for k, ph in enumerate((0.0, 0.45, 0.8)):
        yc = ((ph * 1.0 - t * 0.9) % 1.0) * (H * 1.6) - H * 0.3
        wave += np.exp(-((y - yc) / 70) ** 2) * contraction
    half = W * (lumen[1] - lumen[0]) / 2 * (1 - 0.28 * wave) + 8 * np.sin(y * 0.02 + scroll * 0.01)
    dist = np.abs(x) - half            # >0 inside wall
    n1 = tile_sample(NZ1, 0, scroll * 0.5, scale=1.0)
    n2 = tile_sample(NZ2, 100, scroll * 0.5, scale=2.0)
    # lumen fluid
    lum = grad_map(np.clip(1 - np.abs(x) / (half + 1), 0, 1) * 0.7 + n2 * 0.3,
                   [(0, hexc('#14335e')), (0.45, hexc('#1f5c9a')), (0.8, hexc('#3aa6d8')), (1, hexc('#7fe3f6'))])
    # wall layers: epithelium -> lamina propria -> inner longitudinal -> circular -> outer longitudinal
    dd = dist + n1 * 10 - 5
    stri = 0.5 + 0.5 * np.sin((y + scroll * 0.5) * 0.35 + n1 * 3)       # circular muscle striation
    wall = grad_map(np.clip(dd / 120, 0, 1),
                    [(0.0, hexc('#9fe7ff')), (0.06, hexc('#e9a7c3')), (0.16, hexc('#b8607f')),
                     (0.3, hexc('#7a3c66')), (0.55, hexc('#4c2d5f')), (0.8, hexc('#2a2650')), (1.0, hexc('#101C36'))])
    band = (dd > 40) & (dd < 90)
    wall = np.where(band[..., None], wall * (0.82 + 0.25 * stri[..., None]), wall)
    wall *= (0.85 + 0.3 * n2[..., None])
    # contraction highlight on wall (muscle tension glows warm)
    wall += (wave[..., None] * np.clip(1 - dd[..., None] / 60, 0, 1)) * np.array(hexc('#F6B955'), np.float32) * 0.35
    img = np.where((dist > 0)[..., None], wall, lum)
    # edge rim (cutaway plane)
    edge = np.exp(-(dist / 2.5) ** 2)[..., None]
    img = img * (1 - edge * 0.6) + edge * 0.6 * np.array(hexc('#51D8F2'), np.float32)
    return img, half


# ---------------------------------------------------- PHASE A: great chamber
class Crowd:
    """Thousands of instanced background swimmers."""

    def __init__(self, n=2600, seed=7, xr=(-0.3, 1.3)):
        r = np.random.default_rng(seed)
        self.x = r.uniform(xr[0], xr[1], n)
        self.y = r.uniform(0, 1, n)
        self.z = r.uniform(0.15, 1.0, n) ** 1.6     # depth 0 far ... 1 near
        self.ph = r.uniform(0, 6.28, n)
        self.sp = r.uniform(0.8, 1.2, n)
        order = np.argsort(self.z)
        for a in ('x', 'y', 'z', 'ph', 'sp'):
            setattr(self, a, getattr(self, a)[order])

    def draw(self, d, t, speed=0.25, zoom=1.0, cx=0.5, cy=0.5, tint=(255, 255, 255), far=(40, 80, 130),
             angle=-math.pi / 2, max_size=7.0, alpha_fn=None, drift_x=0.0):
        ca, sa = math.cos(angle), math.sin(angle)
        for i in range(len(self.x)):
            z = self.z[i]
            par = 0.35 + 0.65 * z
            yy = (self.y[i] - t * speed * self.sp[i] * par) % 1.2 - 0.1
            xx = self.x[i] + math.sin(t * 2 + self.ph[i]) * 0.006 + drift_x * par
            px = (xx - cx) * W * zoom * (0.6 + 0.4 * par) + W / 2
            py = (yy - cy) * H * zoom * (0.6 + 0.4 * par) + H / 2
            if px < -20 or px > W + 20 or py < -40 or py > H + 40:
                continue
            s = max(0.6, max_size * z * zoom)
            col = mix(far, tint, z)
            if s < 1.6:
                d.point((px, py), fill=col)
                d.line([(px, py), (px - ca * s * 5, py - sa * s * 5)], fill=mix(far, col, 0.6))
                continue
            # tail
            L = s * 6
            pts = []
            for k in range(7):
                q = k / 6
                w = math.sin(q * 6 - t * 14 + self.ph[i]) * s * 0.9 * q
                pts.append((px - ca * L * q - sa * w, py - sa * L * q + ca * w))
            d.line(pts, fill=mix(far, col, 0.75), width=max(1, int(s * 0.35)))
            d.ellipse((px - s * 0.7, py - s * 0.9, px + s * 0.7, py + s * 0.9), fill=col)
            if s > 3:
                d.point((px - s * 0.25, py - s * 0.35), fill=(255, 255, 255))


def env_chamber(t, scroll=0.0, zoom=1.0, gold=1.0):
    """Huge luminous reproductive-tract chamber: navy depth, side folds, god-rays."""
    y = YY / H
    base = grad_map(np.clip(y, 0, 1), [(0, hexc('#1d3f73')), (0.45, hexc('#122a52')), (1, hexc('#0b142b'))])
    n = tile_sample(NZ1, 0, scroll * 0.3, scale=1.6 * zoom)
    xn = np.abs(XX - W / 2) / (W / 2)
    wallm = np.clip((xn - 0.55 - 0.25 * (n - 0.5)) * 3.0, 0, 1)
    folds = 0.5 + 0.5 * np.sin((YY / zoom + scroll * 0.6) * 0.045 + n * 6)
    wallc = grad_map(folds * 0.8 + n * 0.2, [(0, hexc('#152a55')), (0.6, hexc('#317DC5')), (0.9, hexc('#51D8F2')), (1, hexc('#c9f6ff'))])
    img = base * (1 - wallm[..., None]) + wallc * wallm[..., None] * (0.55 + 0.45 * wallm[..., None])
    # god rays from top centre
    ang = np.arctan2(XX - W * 0.5, YY + 200)
    rays = (0.5 + 0.5 * np.sin(ang * 22 + t * 0.6)) * (0.5 + 0.5 * np.sin(ang * 9 - t * 0.4))
    fall = np.clip(1 - YY / (H * 0.9), 0, 1) ** 1.5
    img += (rays * fall)[..., None] * np.array(hexc('#F6B955'), np.float32) * 0.22 * gold
    img += (np.exp(-radial(W / 2, -80, 380) ** 2))[..., None] * np.array(hexc('#ffd88a'), np.float32) * 0.45 * gold
    # suspended particles (static tex scrolled)
    return img


# ------------------------------------------------------- PHASE B: new tunnel
def env_tunnel(t, travel, vx=W / 2, vy=H * 0.38, twist=0.0, bright=1.0):
    dx, dy = XX - vx, YY - vy
    r = np.sqrt(dx * dx + dy * dy) + 1
    a = np.arctan2(dy, dx) + twist
    lr = np.log(r)
    u = (a / (2 * np.pi) * 512 * 2) % 512
    v = (-lr * 110 + travel * 2) % 512
    tex = NZ2[v.astype(np.int32) % 512, u.astype(np.int32) % 512]
    ph = -lr * 16 + travel * 0.06 + tex * 2.2 + 0.5 * np.sin(a * 5)
    rings = np.clip(np.sin(ph) * 1.6, -1, 1) * 0.5 + 0.5          # crisp circular folds
    shade = 0.5 + 0.5 * np.cos(ph)
    plica = 0.5 + 0.5 * np.sin(a * 11 + tex * 3)
    val = rings * 0.45 + shade * 0.2 + tex * 0.2 + plica * 0.15
    img = grad_map(val, [(0, hexc('#2a1430')), (0.3, hexc('#48243F')), (0.55, hexc('#704B81')),
                         (0.8, hexc('#C97B83')), (1, hexc('#f2b8a8'))])
    fog = np.exp(-r / 120.0)[..., None]
    img = img * (1 - fog) + fog * np.array(hexc('#284B50'), np.float32) * 1.4
    img *= bright * (0.55 + 0.45 * np.clip(r / 300, 0, 1))[..., None]
    return img


def env_sidewall_b(t, pan):
    """Side view of the unfamiliar tunnel: soft violet folds w/ parallax."""
    img = grad_map(np.clip(YY / H, 0, 1), [(0, hexc('#3b1f3a')), (0.5, hexc('#48243F')), (1, hexc('#1c1426'))])
    for k, (sp, amp, col, y0) in enumerate(((0.3, 60, '#5a3266', 0.15), (0.6, 80, '#704B81', 0.85), (1.0, 90, '#C97B83', 1.02))):
        n = tile_sample(NZ2, pan * sp, k * 90, scale=1.5)
        edge = H * y0 + np.sin((XX + pan * sp) * 0.012 + k) * amp + (n - 0.5) * 60
        if y0 < 0.5:
            m = (YY < edge + H * 0.1)
        else:
            m = (YY > edge)
        c = grad_map(n, [(0, hexc(col)), (1, mix(hexc(col), hexc('#f2c0b0'), 0.4))])
        img = np.where(m[..., None], c * (0.7 + 0.15 * k), img)
    fog = np.array(hexc('#284B50'), np.float32)
    img = img * 0.85 + fog * 0.15
    return img


# --------------------------------------------- PHASE C: rectal mucosa (crypts)
def make_crypt_tex(size=512, seed=4):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    best = np.full((size, size), 1e9, np.float32)
    second = np.full((size, size), 1e9, np.float32)
    step = 34
    pts = []
    for gy in range(0, size + step, step):
        for gx in range(0, size + step, step):
            ox = (gy // step % 2) * step / 2
            pts.append(((gx + ox + r.uniform(-5, 5)) % size, (gy + r.uniform(-5, 5)) % size))
    for px, py in pts:
        ddx = np.minimum(np.abs(xx - px), size - np.abs(xx - px))
        ddy = np.minimum(np.abs(yy - py), size - np.abs(yy - py))
        dd = np.sqrt(ddx * ddx + ddy * ddy)
        m = dd < best
        second = np.where(m, best, np.minimum(second, dd))
        best = np.where(m, dd, best)
    return best, second


CRYPT_D, CRYPT_D2 = make_crypt_tex()


def env_mucosa(t, panx, pany, scale=1.0, fold_amt=1.0, palette='C'):
    d1 = tile_sample(CRYPT_D, panx, pany, scale=scale)
    d2 = tile_sample(CRYPT_D2, panx, pany, scale=scale)
    n = tile_sample(NZ1, panx * 0.7, pany * 0.7, scale=scale * 0.8)
    edge = np.clip((d2 - d1) / 6, 0, 1)                  # cell borders
    pit = np.clip(1 - d1 / 9, 0, 1)                      # crypt opening
    rim = np.exp(-((d1 - 11) / 3.5) ** 2)                # goblet-cell ring
    fold = 0.5 + 0.5 * np.sin((YY / scale + pany) * 0.012 + n * 5) * fold_amt
    v = 0.45 + 0.25 * fold + 0.15 * rim - 0.5 * pit + 0.1 * (n - 0.5) - 0.12 * (1 - edge)
    stops = [(0, hexc('#1d2a22')), (0.25, hexc('#344A3D')), (0.5, hexc('#71845A')),
             (0.68, hexc('#9c7a50')), (0.85, hexc('#C97B83')), (1, hexc('#e8c4a0'))]
    img = grad_map(np.clip(v, 0, 1), stops)
    # goblet cell sheen
    img += (rim * 40)[..., None] * np.array([0.6, 0.8, 0.7], np.float32)
    return img


class Bacteria:
    """Scientifically-inspired gut microbes: rods (bacilli), cocci chains, spirilla."""

    COLS = [hexc('#71845A'), hexc('#3f8f86'), hexc('#C97B83'), hexc('#9aa85f'), hexc('#704B81'), hexc('#d6b06a')]

    def __init__(self, n=90, seed=21):
        r = np.random.default_rng(seed)
        self.items = []
        for i in range(n):
            self.items.append(dict(
                kind=r.choice(['rod', 'rod', 'cocci', 'spiral', 'rod2']),
                x=r.uniform(-0.1, 1.1), y=r.uniform(-0.1, 1.1), z=r.uniform(0.2, 1.0) ** 1.3,
                rot=r.uniform(0, 6.28), spin=r.uniform(-0.6, 0.6), ph=r.uniform(0, 6.28),
                col=self.COLS[r.integers(0, len(self.COLS))], size=r.uniform(0.8, 1.3)))
        self.items.sort(key=lambda b: b['z'])

    def draw(self, d, t, zoom=1.0, panx=0.0, pany=0.0, fog=(30, 40, 35), only=None, minz=0.0, maxz=1.1):
        for b in self.items:
            if not (minz <= b['z'] < maxz):
                continue
            z = b['z']
            par = 0.3 + 0.7 * z
            x = ((b['x'] - panx * par + math.sin(t * 0.7 + b['ph']) * 0.01) % 1.3 - 0.15)
            y = ((b['y'] - pany * par + math.cos(t * 0.5 + b['ph']) * 0.01) % 1.3 - 0.15)
            px, py = x * W, y * H
            s = (6 + 26 * z) * zoom * b['size']
            rot = b['rot'] + t * b['spin']
            col = mix(fog, b['col'], 0.35 + 0.65 * z)
            hi = mix(col, (255, 250, 230), 0.45)
            dk = mix(col, (10, 12, 10), 0.5)
            c, s_ = math.cos(rot), math.sin(rot)
            k = b['kind']
            if k in ('rod', 'rod2'):
                L = s * (1.3 if k == 'rod' else 0.9)
                p0 = (px - c * L, py - s_ * L)
                p1 = (px + c * L, py + s_ * L)
                w = s * 0.42
                d.line([p0, p1], fill=OUTLINE if z > 0.5 else dk, width=int(w * 2 + 2))
                disc(d, *p0, w + 1, OUTLINE if z > 0.5 else dk)
                disc(d, *p1, w + 1, OUTLINE if z > 0.5 else dk)
                d.line([p0, p1], fill=col, width=int(w * 2))
                disc(d, *p0, w, col)
                disc(d, *p1, w, col)
                d.line([(p0[0] - s_ * w * 0.4, p0[1] - c * w * -0.4), (p1[0] - s_ * w * 0.4, p1[1] + c * w * 0.4)],
                       fill=hi, width=max(1, int(w * 0.5)))
                if z > 0.55 and k == 'rod':   # flagellum
                    fl = [(p1[0] + c * q * s * 1.6 + -s_ * math.sin(q * 9 - t * 10) * s * 0.2,
                           p1[1] + s_ * q * s * 1.6 + c * math.sin(q * 9 - t * 10) * s * 0.2) for q in np.linspace(0, 1, 8)]
                    d.line(fl, fill=dk, width=1)
            elif k == 'cocci':
                for j in range(4):
                    qx = px + c * (j - 1.5) * s * 0.7 + math.sin(j * 1.7) * s * 0.15
                    qy = py + s_ * (j - 1.5) * s * 0.7 + math.cos(j * 2.1) * s * 0.15
                    disc(d, qx, qy, s * 0.4 + 1, OUTLINE if z > 0.5 else dk)
                    disc(d, qx, qy, s * 0.4, col)
                    disc(d, qx - s * 0.12, qy - s * 0.12, max(0.7, s * 0.13), hi)
            else:   # spirillum
                pts = []
                for q in np.linspace(-1, 1, 16):
                    w = math.sin(q * 8 + t * 4 + b['ph']) * s * 0.25
                    pts.append((px + c * q * s * 1.5 - s_ * w, py + s_ * q * s * 1.5 + c * w))
                d.line(pts, fill=OUTLINE if z > 0.5 else dk, width=int(s * 0.32 + 2))
                d.line(pts, fill=col, width=max(1, int(s * 0.32)))


def env_encounter(t, glow=1.0, cam_y=0.0, zoom=1.0, warm=0.0):
    """Mr. Poop's home: a wide olive-brown rectal ampulla with soft folds and backlight."""
    y = (YY + cam_y) / H
    img = grad_map(np.clip(y, 0, 1.2), [(0, hexc('#1f2a22')), (0.5, hexc('#344A3D')), (0.9, hexc('#3a2c22')), (1.2, hexc('#24170f'))])
    n = tile_sample(NZ1, 40, cam_y * 0.4, scale=1.4 * zoom)
    n2 = tile_sample(NZ2, 0, cam_y * 0.4 + t * 6, scale=2.0)
    # Houston-valve shelves (transverse folds) as layered bands
    for k, (yc, amp, col) in enumerate(((0.12, 50, '#4a5c44'), (0.32, 60, '#5c6a4a'), (0.78, 70, '#5a3d2a'))):
        e = H * yc - cam_y * (0.4 + 0.2 * k) + np.sin(XX * 0.01 + k * 2) * amp + (n - 0.5) * 80
        th = 46 + 20 * k
        m = np.clip(1 - np.abs(YY - e) / th, 0, 1)
        c = grad_map(n2, [(0, hexc(col)), (1, mix(hexc(col), hexc('#DBAE72'), 0.35))])
        img = img * (1 - m[..., None] * 0.8) + c * m[..., None] * 0.8
    img *= (0.75 + 0.35 * n[..., None])
    # warm backlight
    g = np.exp(-radial(W / 2, H * 0.55 - cam_y, 330) ** 2)[..., None]
    img += g * np.array(hexc('#DBAE72'), np.float32) * 0.55 * glow
    img = img * (1 - warm * 0.25) + warm * 0.25 * np.array(hexc('#855335'), np.float32)
    return img


# ------------------------------------------------------- PHASE E: interior
def env_interior(t, orbit=0.0, zoom=1.0, focus_blur=0.0):
    """Warm living room at golden hour (back layers; foreground drawn separately)."""
    par = orbit
    img = grad_map(np.clip(YY / H, 0, 1), [(0, hexc('#c98f6d')), (0.5, hexc('#B87D66')), (0.8, hexc('#8a5a48')), (1, hexc('#5e3c31'))])
    # window with sunlight
    wx0 = 330 - par * 60
    wx1 = wx0 + 190
    wy0, wy1 = 120, 520
    win = (XX > wx0) & (XX < wx1) & (YY > wy0) & (YY < wy1)
    sky = grad_map(np.clip((YY - wy0) / (wy1 - wy0), 0, 1), [(0, hexc('#FFE8C9')), (1, hexc('#f6c58f'))])
    img = np.where(win[..., None], sky, img)
    # mullions
    mull = ((np.abs(XX - (wx0 + wx1) / 2) < 4) | (np.abs(YY - (wy0 + wy1) / 2) < 4)) & win
    frame = (((XX > wx0 - 10) & (XX < wx1 + 10) & (YY > wy0 - 10) & (YY < wy1 + 10)) & ~win)
    img = np.where((mull | frame)[..., None], np.array(hexc('#f3ddc0'), np.float32), img)
    # sunbeam
    beam = np.clip(1 - np.abs((XX - wx0 + (YY - wy0) * 0.55) - 80) / 160, 0, 1) * (YY > wy0) * np.clip(1 - (YY - 500) / 600, 0, 1)
    img += (beam ** 1.5)[..., None] * np.array(hexc('#FFE8C9'), np.float32) * 0.35
    # shelf + picture frames on left wall
    sx = 40 - par * 40
    shelf = (XX > sx) & (XX < sx + 190) & (np.abs(YY - 300) < 5)
    img = np.where(shelf[..., None], np.array(hexc('#6e4434'), np.float32), img)
    for i, (bx, bw, bh, col) in enumerate(((sx + 10, 18, 60, '#C88F8B'), (sx + 30, 14, 52, '#7a9a8c'), (sx + 46, 20, 64, '#e2c08a'),
                                           (sx + 70, 16, 48, '#8a6fa0'), (sx + 130, 46, 40, '#EAB78A'))):
        bk = (XX > bx) & (XX < bx + bw) & (YY > 295 - bh) & (YY < 295)
        img = np.where(bk[..., None], np.array(hexc(col), np.float32) * (0.85 + 0.15 * ((XX - bx) < 3))[..., None], img)
    # lamp bokeh
    for (lx, ly, lr) in ((90 - par * 30, 520, 40), (150 - par * 30, 600, 18), (470 - par * 70, 640, 26)):
        img += (np.exp(-radial(lx, ly, lr) ** 2))[..., None] * np.array(hexc('#ffd59a'), np.float32) * 0.5
    # sofa back
    sofa = (YY > 690 + np.abs(XX - 270) * 0.02) & (YY < 960)
    sofac = grad_map(np.clip((YY - 690) / 270, 0, 1), [(0, hexc('#C88F8B')), (0.3, hexc('#a86f6c')), (1, hexc('#5a3a38'))])
    img = np.where(sofa[..., None], sofac, img)
    img = vignette(img, 0.35)
    return img


def dust(d, t, n=60, seed=3, col=(255, 236, 200), region=(0, 0, W, H)):
    r = np.random.default_rng(seed)
    xs = r.uniform(region[0], region[2], n)
    ys = r.uniform(region[1], region[3], n)
    ph = r.uniform(0, 6.28, n)
    for i in range(n):
        x = xs[i] + math.sin(t * 0.4 + ph[i]) * 14
        y = ys[i] - (t * 6 + ph[i] * 20) % 60 + 30
        a = 0.5 + 0.5 * math.sin(t * 1.5 + ph[i])
        d.point((x, y), fill=mix((180, 130, 100), col, a))


class Motes:
    """Crisp suspended particles (pixel-art sparkles), parallax scrolled."""

    def __init__(self, n=140, seed=9):
        r = np.random.default_rng(seed)
        self.x, self.y = r.uniform(0, 1, n), r.uniform(0, 1, n)
        self.z = r.uniform(0.2, 1, n)
        self.ph = r.uniform(0, 6.28, n)

    def draw(self, d, t, dx=0.0, dy=0.0, col=(220, 240, 255), dark=(40, 60, 90), size=1.0):
        for i in range(len(self.x)):
            z = self.z[i]
            x = ((self.x[i] + dx * z + 0.01 * math.sin(t + self.ph[i])) % 1.0) * W
            y = ((self.y[i] + dy * z) % 1.0) * H
            c = mix(dark, col, z * (0.6 + 0.4 * math.sin(t * 2 + self.ph[i])))
            r = z * 1.6 * size
            if r < 1.0:
                d.point((x, y), fill=c)
            else:
                disc(d, x, y, r, c)
