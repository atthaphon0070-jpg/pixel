"""Organic 3D hand rendered by SDF ray-marching, then mapped through
pixel-art palettes with ordered dithering.

The hand is a single continuous implicit surface: every phalanx is a
round cone and all parts are joined with smooth-minimum blending, so
there are no seams, gaps or mechanical joints anywhere.  Units: mm.
Right hand, palm down, fingers pointing +z, thumb on the -x side.
"""
import numpy as np
from common import (clamp, sstep, hexpal, ramp, bayer, fbm, vnoise, lerp,
                    ease_out, ease_io)

# ------------------------------------------------------------- palettes
SKIN = hexpal('#2a1414', '#4a2220', '#6e3528', '#8f4a36', '#b06447', '#c97e5c',
              '#dc9a76', '#e9b392', '#f3cbae', '#fbe2cc')
NAIL = hexpal('#5a2c2a', '#80423c', '#a65e52', '#c47e6e', '#d99a88', '#e9b6a4', '#f5d3c4', '#fcebe2')
WOOD = hexpal('#1d0f08', '#2f190c', '#452512', '#5c3318', '#74421f', '#8c5428',
              '#a56a35', '#bd8446', '#d29f5e', '#e4bb7c')
SPLINT = hexpal('#3a2410', '#5e3c1a', '#86592a', '#ab7a3e', '#c99a58', '#e2bf80', '#f2dcaa')
METAL = hexpal('#1b2230', '#2e3a4e', '#46566e', '#64778f', '#8a9db3', '#b4c4d4', '#e2ecf4', '#ffffff')

LIGHT = np.array([0.55, 0.75, 0.35])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
RIM = np.array([-0.3, 0.35, -0.9])
RIM = RIM / np.linalg.norm(RIM)


# ------------------------------------------------------------- math
def norm(v):
    return v / np.linalg.norm(v)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_axis(axis, a):
    axis = norm(axis)
    x, y, z = axis
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _rc_exact(px, py, pz, a, b, r1, r2):
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pax, pay, paz = px - a[0], py - a[1], pz - a[2]
    y = pax * ba[0] + pay * ba[1] + paz * ba[2]
    z = y - l2
    xx = pax * l2 - y * ba[0]
    xy = pay * l2 - y * ba[1]
    xz = paz * l2 - y * ba[2]
    x2 = xx * xx + xy * xy + xz * xz
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - r1
    d1 = np.sqrt(x2 + z2) * il2 - r2
    d2 = np.sqrt(x2 + y2) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))


def sd_round_cone(p, a, b, r1, r2, flat=1.0, up=None, cull=None):
    """iq round cone; optional flattening along 'up' axis.  With cull, points
    farther than cull from the bounding sphere get the (safe) sphere bound."""
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    if flat != 1.0 and up is not None:
        mid = (a + b) * 0.5
        hgt = (px - mid[0]) * up[0] + (py - mid[1]) * up[1] + (pz - mid[2]) * up[2]
        f = (flat - 1.0) * hgt
        px, py, pz = px + f * up[0], py + f * up[1], pz + f * up[2]
    if cull is not None:
        mid = (a + b) * 0.5
        R = 0.5 * float(np.linalg.norm(b - a)) + max(r1, r2)
        ds = np.sqrt((px - mid[0]) ** 2 + (py - mid[1]) ** 2 + (pz - mid[2]) ** 2) - R
        m = ds < cull
        d = ds.copy()
        if m.any():
            d[m] = _rc_exact(px[m], py[m], pz[m], a, b, r1, r2)
    else:
        d = _rc_exact(px, py, pz, a, b, r1, r2)
    if flat != 1.0:
        d = d / flat
    return d


# ------------------------------------------------------------- hand model
FINGERS = {
    # name: mcp(x,y,z), spread(rad), lengths, radii(mcp,pip,dip,tip)
    'index': ((-25.0, 14.0, 46.0), -0.10, (42.0, 25.0, 19.5), (8.6, 7.7, 6.8, 6.0)),
    'middle': ((-8.0, 14.5, 50.0), -0.02, (46.0, 29.0, 20.5), (8.9, 8.0, 7.0, 6.2)),
    'ring': ((8.5, 14.0, 47.0), 0.07, (43.0, 27.0, 20.0), (8.5, 7.6, 6.7, 5.9)),
    'pinky': ((23.5, 13.0, 40.0), 0.18, (33.0, 20.0, 18.0), (7.4, 6.6, 5.9, 5.3)),
}
REST_FLEX = {'index': (0.02, 0.07, 0.05), 'middle': (0.02, 0.075, 0.05),
             'ring': (0.025, 0.075, 0.05), 'pinky': (0.03, 0.08, 0.05)}


class Pose:
    def __init__(self):
        self.pos = np.zeros(3)        # hand translation
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.curl = 0.0               # extra flexion 0..1
        self.index_ext = 0.0          # index extends while others curl (holding pose)
        self.dent = 0.0               # skin dimple at contact (mm)
        self.dent_pt = None           # world point of dimple
        self.splinter = 'table'       # 'table' | 'embedded' | 'none'
        self.pull = 0.0               # extraction amount (mm along axis)
        self.redness = 0.0
        self.tweezers = None          # dict(open, tip, axis)
        self.splinter_world = None    # computed
        self.spl_local = None


def build_hand(pose):
    """Return primitive list [(a,b,r1,r2,group,finger,seg,up,flat,k)] in world space and frames."""
    R = rot_y(pose.yaw) @ rot_x(-pose.pitch) @ rot_z(pose.roll)
    T = pose.pos
    W = lambda v: R @ np.asarray(v, float) + T
    prims = []
    frames = {}
    up_w = R @ np.array([0, 1.0, 0])
    # forearm + wrist + palm volume (flattened)
    prims.append((W((0, 16, -60)), W((0, 27, -240)), 22.0, 29.0, 'arm', None, 0, up_w, 1.55, 14))
    prims.append((W((-18, 13, -38)), W((18, 13, -40)), 13.0, 13.0, 'palm', None, 0, up_w, 1.3, 12))
    for name, (m, spread, L, rad) in FINGERS.items():
        mw = W(m)
        heel = W((m[0] * 0.55, 13.0, -34.0))
        prims.append((heel, mw, 14.0, rad[0] + 1.6, 'palm', None, 0, up_w, 1.35, 12))
    # knuckle bar for a continuous dorsum
    prims.append((W(FINGERS['index'][0]), W(FINGERS['pinky'][0]), 9.0, 8.4, 'palm', None, 0, up_w, 1.15, 10))
    # fingers
    for fi, (name, (m, spread, L, rad)) in enumerate(FINGERS.items()):
        flex = np.array(REST_FLEX[name])
        c = pose.curl
        if name == 'index':
            c = c * (1 - pose.index_ext)
        flex = flex + c * np.array([0.35, 0.75, 0.45])
        p = np.asarray(m, float)
        ang = 0.0
        lat = np.array([np.cos(spread), 0, -np.sin(spread)])
        base_dir = np.array([np.sin(spread), 0, np.cos(spread)])
        for s in range(3):
            ang += flex[s]
            d = rot_axis(lat, ang) @ base_dir
            q = p + L[s] * d
            prims.append((W(p), W(q), rad[s], rad[s + 1], 'finger', name, s, R @ np.cross(d, lat), 1.12, 2.5))
            frames[(name, s)] = (W(p), W(q), R @ d, R @ lat, R @ np.cross(d, lat), rad[s], rad[s + 1])
            p = q
    # thumb (rolled so its nail faces outward)
    tb = [np.array((-21.0, 13.0, -22.0)), np.array((-41.0, 12.5, 6.0))]
    tdir = norm(np.array((-0.55, -0.02, 0.83)))
    tb.append(tb[-1] + 29.0 * tdir)
    tdir2 = norm(np.array((-0.38, -0.07, 0.91)) + pose.curl * np.array((0.3, -0.2, 0)))
    tb.append(tb[-1] + 24.0 * tdir2)
    trad = (12.0, 10.0, 8.8, 7.6, 6.8)
    roll_up = norm(np.array((-0.75, 0.65, 0.05)))
    for s in range(3):
        a, b = tb[s], tb[s + 1]
        d = norm(b - a)
        lat = norm(np.cross(roll_up, d))
        prims.append((W(a), W(b), trad[s], trad[s + 1], 'thumb' if s else 'palm', 'thumb', s,
                      R @ np.cross(d, lat), 1.12, 6 if s == 0 else 2.5))
        frames[('thumb', s)] = (W(a), W(b), R @ d, R @ lat, R @ np.cross(d, lat), trad[s], trad[s + 1])
    return prims, frames, R


SPL_LEN = 15.0


def splinter_geom(pose, frames, t_table_base, t_table_tip):
    """Return splinter segment (base, tip) world points."""
    if pose.splinter == 'table':
        return t_table_base, t_table_tip
    if pose.splinter == 'none':
        return None
    # embedded: fixed in index distal frame (local coords captured at impact)
    a, b, d, lat, upv, r1, r2 = frames[('index', 2)]
    bl, tl = pose.spl_local
    L = lambda v: b + d * v[0] + lat * v[1] + upv * v[2]
    base, tip = L(bl), L(tl)
    axis = norm(base - tip)
    return base + axis * pose.pull, tip + axis * pose.pull


class HandScene:
    """Holds the per-frame geometry and evaluates the SDF."""

    def __init__(self, pose, spl_table):
        self.pose = pose
        self.prims, self.frames, self.R = build_hand(pose)
        self.spl = splinter_geom(pose, self.frames, *spl_table)
        a, b, d, lat, upv, r1, r2 = self.frames[('index', 2)]
        self.tip_index = b + d * r2 * 0.6
        pts = np.array([p[0] for p in self.prims] + [p[1] for p in self.prims])
        self.bmin = pts.min(0) - 35
        self.bmax = pts.max(0) + 35
        self.bmax[1] = max(self.bmax[1], 80)
        if self.spl is not None:
            self.bmin = np.minimum(self.bmin, np.minimum(*self.spl) - 5)
            self.bmax = np.maximum(self.bmax, np.maximum(*self.spl) + 5)
        tw = pose.tweezers
        self.tw_prims = []
        if tw is not None:
            tip, axis, opn = tw['tip'], norm(tw['axis']), tw['open']
            side = norm(np.cross(axis, np.array([0, 1.0, 0])) + np.array([0, 0.2, 0]))
            for sgn in (-1, 1):
                t0 = tip + side * sgn * (0.6 + opn)
                t1 = tip + axis * 34 + side * sgn * (2.5 + opn * 2.2)
                t2 = tip + axis * 110 + side * sgn * 6.5
                self.tw_prims.append((t0, t1, 0.65, 1.5))
                self.tw_prims.append((t1, t2, 1.5, 2.4))
            self.bmin = np.minimum(self.bmin, tip - 140)
            self.bmax = np.maximum(self.bmax, tip + 140)

    def sdf(self, p, want_mat=False):
        d_arm = None
        groups = {}
        for (a, b, r1, r2, g, f, s, up, flat, k) in self.prims:
            d = sd_round_cone(p, a, b, r1, r2, flat, up, cull=k + 34.0)
            key = f if f is not None else 'palm'
            if key not in groups:
                groups[key] = d
            else:
                groups[key] = smin(groups[key], d, k)
        dh = groups['palm']
        for key, d in groups.items():
            if key == 'palm':
                continue
            dh = smin(dh, d, 7.0 if key != 'thumb' else 6.0)
        # subtle skin dimple where the splinter presses
        if self.pose.dent > 0 and self.pose.dent_pt is not None:
            q = p - self.pose.dent_pt
            dh = dh + self.pose.dent * np.exp(-np.einsum('ij,ij->i', q, q) / 9.0)
        d = dh
        mat = np.zeros(len(p), np.int8)
        if self.spl is not None:
            base, tip = self.spl
            axis = norm(base - tip)
            upv = norm(np.cross(axis, np.cross(np.array([0, 1.0, 0]), axis)) + 1e-6)
            ds = sd_round_cone(p, tip, base, 0.08, 0.95, 2.4, upv, cull=10.0)
            mat = np.where(ds < d, 1, mat).astype(np.int8)
            d = np.minimum(d, ds)
        for (a, b, r1, r2) in self.tw_prims:
            dt = sd_round_cone(p, a, b, r1, r2, 1.6, np.array([0, 1.0, 0]))
            mat = np.where(dt < d, 2, mat).astype(np.int8)
            d = np.minimum(d, dt)
        if want_mat:
            return d, mat, dh
        return d

    def normal(self, p):
        e = 0.08
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float)
        n = np.zeros_like(p)
        for kk in k:
            n += kk * self.sdf(p + kk * e)[:, None]
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)

    def segment_info(self, p):
        """nearest finger segment -> (name, seg, axial t, dorsal cos)."""
        best = np.full(len(p), 1e9)
        name = np.full(len(p), '', dtype=object)
        seg = np.zeros(len(p), int)
        tt = np.zeros(len(p))
        dors = np.zeros(len(p))
        lateral = np.zeros(len(p))
        for (fname, s), (a, b, d, lat, upv, r1, r2) in self.frames.items():
            dist = sd_round_cone(p, a, b, r1, r2)
            m = dist < best
            best = np.where(m, dist, best)
            L = np.linalg.norm(b - a)
            u = (p - a) @ d / L
            rel = (p - a) - np.outer(u * L, d)
            rn = np.linalg.norm(rel, axis=1) + 1e-6
            cosd = (rel @ upv) / rn
            cl = (rel @ lat) / rn
            name = np.where(m, fname, name)
            seg = np.where(m, s, seg)
            tt = np.where(m, u, tt)
            dors = np.where(m, cosd, dors)
            lateral = np.where(m, cl, lateral)
        return name, seg, tt, dors, lateral, best


# ------------------------------------------------------------- camera
class Cam:
    def __init__(self, pos, target, fov_deg=50.0, roll=0.0):
        self.pos = np.asarray(pos, float)
        self.target = np.asarray(target, float)
        self.fov = np.radians(fov_deg)
        self.roll = roll


def ray_dirs(cam, w, h, shake=(0, 0), distort=0.0):
    f = norm(cam.target - cam.pos)
    r = norm(np.cross(np.array([0, 1.0, 0]), f))
    u = np.cross(f, r)
    if cam.roll:
        R = rot_axis(f, cam.roll)
        r, u = R @ r, R @ u
    th = np.tan(cam.fov / 2)
    ys, xs = np.mgrid[0:h, 0:w]
    sx = (xs + 0.5 - w / 2 + shake[0]) / (h / 2)
    sy = -(ys + 0.5 - h / 2 + shake[1]) / (h / 2)
    if distort:
        rr = sx * sx + sy * sy
        sx = sx * (1 + distort * rr)
        sy = sy * (1 + distort * rr)
    d = f[None, None] + (sx[..., None] * r[None, None] + sy[..., None] * u[None, None]) * th
    d = d / np.linalg.norm(d, axis=2, keepdims=True)
    return d.reshape(-1, 3)


# ------------------------------------------------------------- table
def table_color(x, z, lightf, dith, t=0.0):
    plank_w = 74.0
    px = (x + 17.0) / plank_w
    pid = np.floor(px)
    fx = px - pid
    warp = fbm(x * 0.03 + pid * 7.1, z * 0.006, 3, seed=3) * 14.0
    grain = np.sin((x + warp) * 0.55 + pid * 3.3 + 0.8 * np.sin(z * 0.013 + pid)) * 0.5 + 0.5
    rings = np.sin((x + warp * 2.2) * 0.16 + z * 0.002) * 0.5 + 0.5
    fib = vnoise(x * 1.3, z * 0.05, seed=9)
    rough = vnoise(x * 0.35, z * 0.35, seed=4)
    tone = 0.42 + 0.14 * np.sin(pid * 12.9) + 0.18 * grain * rings + 0.16 * (fib - 0.5) + 0.08 * (rough - 0.5)
    seam = sstep(0.0, 0.035, fx) * sstep(1.0, 0.965, fx)
    v = tone * lightf * (0.35 + 0.65 * seam)
    return ramp(WOOD, v, dith, 1.0)


# ------------------------------------------------------------- renderer
def render(cam, scene, w, h, t, shake=(0, 0), distort=0.0, effects=None):
    dith = bayer(h, w).reshape(-1)
    D = ray_dirs(cam, w, h, shake, distort)
    O = cam.pos
    N = len(D)
    # table plane y=0
    tpl = np.where(D[:, 1] < -1e-4, -O[1] / np.minimum(D[:, 1], -1e-4), 1e9)
    # slab test against scene bounds
    inv = 1.0 / np.where(np.abs(D) < 1e-9, 1e-9, D)
    t0 = (scene.bmin - O) * inv
    t1 = (scene.bmax - O) * inv
    tn = np.max(np.minimum(t0, t1), axis=1)
    tf = np.min(np.maximum(t0, t1), axis=1)
    hit = np.zeros(N, bool)
    th = np.full(N, 1e9)
    active = np.nonzero((tf > np.maximum(tn, 0)) & (np.maximum(tn, 0) < tpl))[0]
    tt = np.maximum(tn[active], 0.05) if len(active) else np.zeros(0)
    tmax = np.minimum(tf[active], tpl[active]) if len(active) else np.zeros(0)
    for it in range(96):
        if len(active) == 0:
            break
        p = O + D[active] * tt[:, None]
        d = scene.sdf(p)
        eps = 0.004 * tt + 0.01
        done = d < eps
        if done.any():
            idx = active[done]
            hit[idx] = True
            th[idx] = tt[done]
        tt = tt + np.maximum(d, 0.02) * 0.92
        keep = (~done) & (tt < tmax)
        active, tt, tmax = active[keep], tt[keep], tmax[keep]

    img = np.zeros((N, 3))
    # ---------------- background (beyond table / sky): warm bokeh room
    bg = np.nonzero((~hit) & (tpl > 5e8))[0]
    if len(bg):
        dy = D[bg, 1]
        dx = D[bg, 0]
        g = clamp(0.5 + dy * 2)
        col = np.stack([0.10 + 0.10 * g, 0.06 + 0.05 * g, 0.07 + 0.08 * g], 1)
        # bokeh discs
        dz = D[bg, 2]
        az = np.arctan2(dx, dz)
        for (bx, by, br, bc) in [(-0.35, 0.10, 0.022, (1.0, 0.7, 0.35)), (0.12, 0.16, 0.03, (1.0, 0.55, 0.3)),
                                 (0.40, 0.07, 0.018, (0.4, 0.8, 0.9)), (-0.08, 0.24, 0.016, (1.0, 0.85, 0.5)),
                                 (0.28, 0.27, 0.024, (1.0, 0.6, 0.4)), (-0.5, 0.3, 0.02, (0.5, 0.9, 0.8)),
                                 (0.6, 0.18, 0.026, (1.0, 0.75, 0.45))]:
            dd = np.sqrt((az * 0.8 - bx) ** 2 + (dy - by) ** 2)
            col += np.array(bc)[None] * (clamp((br - dd) / 0.012) * 0.16)[:, None]
        img[bg] = np.floor(col * 14 + dith[bg, None]) / 14
    # ---------------- table
    tb = np.nonzero((~hit) & (tpl < 5e8))[0]
    if len(tb):
        P = O + D[tb] * tpl[tb, None]
        dist = tpl[tb]
        # key pool of light + far haze
        pool = np.exp(-((P[:, 0] - scene.pose.pos[0] + 10) ** 2 + (P[:, 2] - scene.pose.pos[2] - 40) ** 2) / (2 * 260.0 ** 2))
        lightf = 0.45 + 0.75 * pool
        # contact AO + soft shadow from the hand
        sd0 = scene.sdf(P + np.array([0, 0.5, 0]))
        ao = clamp(0.35 + sd0 / 9.0)
        sh = np.ones(len(tb))
        near = np.nonzero(sd0 < 70)[0]
        if len(near):
            Ps = P[near] + np.array([0, 0.6, 0])
            s = np.full(len(near), 1.0)
            tr = np.full(len(near), 1.0)
            for _ in range(22):
                q = Ps + LIGHT[None] * tr[:, None]
                dd = scene.sdf(q)
                s = np.minimum(s, 6.0 * dd / tr)
                tr = tr + np.clip(dd, 0.8, 9.0)
            sh[near] = clamp(s) * 0.75 + 0.25
        lf = lightf * ao * (0.45 + 0.55 * sh)
        fog = clamp((dist - 260) / 700)
        col = table_color(P[:, 0], P[:, 2], lf, dith[tb], t)
        col = col * (1 - fog[:, None] * 0.75) + np.array([0.16, 0.09, 0.08]) * fog[:, None] * 0.75
        img[tb] = col
    # ---------------- hand / splinter / tweezers
    hi = np.nonzero(hit)[0]
    if len(hi):
        P = O + D[hi] * th[hi, None]
        _, mat, dh = scene.sdf(P, want_mat=True)
        Nn = scene.normal(P)
        V = -D[hi]
        ndl = Nn @ LIGHT
        # ambient occlusion
        ao = np.ones(len(hi))
        for k, step in enumerate((1.5, 3.5, 7.0, 12.0)):
            dd = scene.sdf(P + Nn * step)
            ao -= (step - dd) / step * (0.5 ** k) * 0.55
        ao = clamp(ao, 0.2, 1)
        # self shadow (short)
        sh = np.ones(len(hi))
        tr = np.full(len(hi), 2.0)
        s = np.ones(len(hi))
        for _ in range(16):
            dd = scene.sdf(P + Nn * 1.2 + LIGHT[None] * tr[:, None])
            s = np.minimum(s, 2.6 * dd / tr)
            tr = tr + np.clip(dd, 0.5, 6.0)
        sh = clamp(s) * 0.7 + 0.3
        rim = clamp(1 - np.einsum('ij,ij->i', Nn, V)) ** 2.5
        Hh = LIGHT[None] + V
        Hh /= np.linalg.norm(Hh, axis=1, keepdims=True)
        spec = clamp(np.einsum('ij,ij->i', Nn, Hh)) ** 28
        out = np.zeros((len(hi), 3))
        # ---- skin
        m0 = np.nonzero(mat == 0)[0]
        if len(m0):
            Ps = P[m0]
            name, seg, ax, dors, lat, _ = scene.segment_info(Ps)
            wrap = clamp((ndl[m0] + 0.45) / 1.45)
            v = 0.10 + 0.70 * wrap * sh[m0] * ao[m0] + 0.18 * rim[m0] + 0.20 * spec[m0] * sh[m0]
            # skin micro texture with LOD fade (pixel footprint)
            foot = th[hi][m0] * (cam.fov / h)
            fine = clamp((0.25 - foot) / 0.15)
            pores = vnoise(Ps[:, 0] * 5.0 + Ps[:, 1] * 2.7, Ps[:, 2] * 5.0 - Ps[:, 1] * 2.1, 7)
            mott = vnoise(Ps[:, 0] * 0.25 + Ps[:, 1] * 0.2, Ps[:, 2] * 0.25, 8)
            v = v - 0.018 * fine * clamp((pores - 0.72) * 8) + 0.04 * (mott - 0.5)
            # fingerprint-like ridges on the pad (only visible when very close)
            fr = clamp((0.06 - foot) / 0.04)
            ridge = np.sin(np.linalg.norm(Ps - scene.tip_index + np.array([0, 3, 0]), axis=1) * 12.0)
            v = v - 0.05 * fr * (ridge > 0.4) * (dors < 0.2)
            # natural knuckle folds on the dorsal side at PIP / DIP
            fold = np.zeros(len(m0))
            isf = (name != 'thumb') & (name != '')
            for jn, jt in ((1, 0.0), (2, 0.0)):
                mm = isf & (seg == jn)
                band = np.abs(ax - jt)
                fold += mm * (dors > 0.72) * (np.abs(lat) < 0.5) * (np.sin(band * 60) > 0.6) * (band < 0.09) * 0.06
            v = v - fold
            col = ramp(SKIN, v, dith[hi][m0], 1.0)
            # subsurface warmth at thin edges + pinker fingertips
            warm = rim[m0] * 0.10 + isf * (seg == 2) * 0.05
            col = col + np.array([0.10, -0.02, -0.03])[None] * warm[:, None]
            # inflammation / redness at the entry point
            if scene.pose.redness > 0:
                dd = np.linalg.norm(Ps - scene.tip_index, axis=1)
                rd = np.exp(-dd * dd / 30.0) * scene.pose.redness
                col = col * (1 - 0.35 * rd[:, None]) + np.array([0.85, 0.25, 0.25])[None] * 0.35 * rd[:, None]
            # nails: dorsal side of distal segments
            l2 = (lat / 0.62) ** 2
            nbase = 0.30 + 0.10 * l2
            nail = (seg == 2) & (dors > 0.45) & (ax > nbase) & (ax < 1.10 - 0.08 * l2) & (np.abs(lat) < 0.62)
            nail &= (name != '')
            nm = np.nonzero(nail)[0]
            if len(nm):
                nv = 0.12 + 0.55 * wrap[nm] * ao[m0][nm] * sh[m0][nm] + 0.55 * spec[m0][nm] * sh[m0][nm]
                lun = ((ax[nm] < nbase[nm] + 0.09) & (np.abs(lat[nm]) < 0.42)) * 0.16
                free = (ax[nm] > 1.01 - 0.08 * l2[nm]) * 0.12
                edge = ((np.abs(lat[nm]) > 0.54) | (ax[nm] < nbase[nm] + 0.025)) * -0.2
                col[nm] = ramp(NAIL, nv + lun + free + edge, dith[hi][m0][nm], 1.0)
            out[m0] = col
        # ---- splinter
        m1 = np.nonzero(mat == 1)[0]
        if len(m1):
            base, tip = scene.spl
            axis = norm(base - tip)
            Ps = P[m1]
            u = (Ps - tip) @ axis
            perp = Ps - tip - np.outer(u, axis)
            gr = vnoise(perp[:, 0] * 6 + perp[:, 2] * 6, u * 0.6, 2)
            v = 0.15 + 0.6 * clamp((ndl[m1] + 0.3) / 1.3) * sh[m1] + 0.25 * (gr - 0.5) + 0.25 * spec[m1] + 0.15 * rim[m1]
            out[m1] = ramp(SPLINT, v, dith[hi][m1], 1.0)
        # ---- tweezers
        m2 = np.nonzero(mat == 2)[0]
        if len(m2):
            refl = 0.5 + 0.5 * np.sin(Nn[m2, 1] * 4 + Nn[m2, 0] * 2)
            v = 0.15 + 0.35 * clamp(ndl[m2]) + 0.35 * refl * 0.6 + 0.7 * spec[m2] + 0.3 * rim[m2]
            out[m2] = ramp(METAL, v, dith[hi][m2], 1.0)
        img[hi] = out
    return img.reshape(h, w, 3), th.reshape(h, w), hit.reshape(h, w)


def project(cam, pts, w, h):
    """World -> screen coordinates (for particles/effects)."""
    f = norm(cam.target - cam.pos)
    r = norm(np.cross(np.array([0, 1.0, 0]), f))
    u = np.cross(f, r)
    if cam.roll:
        R = rot_axis(f, cam.roll)
        r, u = R @ r, R @ u
    th = np.tan(cam.fov / 2)
    q = np.atleast_2d(pts) - cam.pos
    z = q @ f
    x = (q @ r) / (z * th)
    y = (q @ u) / (z * th)
    return np.stack([x * h / 2 + w / 2, -y * h / 2 + h / 2], 1), z


def to_local(frames, pts):
    a, b, d, lat, upv, r1, r2 = frames[('index', 2)]
    return [np.array([(p - b) @ d, (p - b) @ lat, (p - b) @ upv]) for p in pts]


def contact_point(pose, y=3.4):
    """Front surface point of the index fingertip at height y (world)."""
    sc = HandScene(pose, (np.zeros(3), np.ones(3)))
    sc.spl = None
    a, b, d, lat, upv, r1, r2 = sc.frames[('index', 2)]
    p = np.array([[b[0] + d[0] * 2, y, b[2] + 15.0]])
    for _ in range(80):
        dd = sc.sdf(p)
        p[0, 2] -= max(dd[0], 0.02)
        if dd[0] < 0.01:
            break
    return p[0]
