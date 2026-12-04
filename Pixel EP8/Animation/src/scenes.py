"""Scene choreography for Pixel EP8 — Why do erections happen?"""
import math
import numpy as np

import engine as E
from engine import (Cam, Painter, clamp, lerp, smooth, seg, ease_in_out, ease_out, ease_in,
                    ease_out_back, mix, hexc, bezier, path_point, sub_path, TAU,
                    draw_rbc, draw_rbc_simple, draw_sponge, draw_nerve, draw_pulse, draw_neuron,
                    draw_no, draw_smc, RBC, RBC_VEIN, GOLD, GOLD_GLOW, CYAN, CYAN_GLOW)
from timeline import LW, LH, SCENES, BEAT, BAR, DURATION

# ------------------------------------------------------------------ textures
TEX = 256
_F1 = E.fbm(TEX, 5, 11, 4)
_F2 = E.fbm(TEX, 4, 23, 8)
_D1, _EDGE = E.cells_tex(TEX, 36, 5)
TEX_TISSUE = np.clip(0.55 * _F1 + 0.45 * (1 - np.clip(_EDGE * 3.0, 0, 1)) * 0.9 + 0.1 * _F2, 0, 1)
TEX_WALL = np.clip(0.5 * _F2 + 0.5 * np.clip(_D1 * 1.4, 0, 1), 0, 1)

# colour script ramps (dark -> light)
PAL_REST = [hexc(c) for c in ("2a0a18", "4a1428", "6e2238", "93344a", "b8505e", "d47676", "eaa092")]
PAL_NEURAL = [hexc(c) for c in ("12040e", "220818", "3a0e22", "52162c", "6c2034", "8a3040", "a8484c")]
PAL_NO = [hexc(c) for c in ("0a0c1e", "131a32", "1e2a48", "2c3c5c", "40506e", "5a6a84", "7a8a9e")]
PAL_RUSH = [hexc(c) for c in ("1a0206", "34060e", "520a16", "741220", "961c2a", "b83038", "d8504a")]
PAL_RELAX = [hexc(c) for c in ("1a1a24", "2a2a36", "3c3a46", "564c58", "70606a", "8e7c80", "b0a09a")]
PAL_TEAL = [hexc(c) for c in ("0c1c20", "14282e", "1e383e", "2a4a50", "3c5e62", "567678", "7a9692")]

PLASMA = hexc("5a0e1a")
PLASMA_D = hexc("3e0812")


def scene_bounds(name):
    for n, a, b in SCENES:
        if n == name:
            return a, b
    raise KeyError(name)


# ------------------------------------------------------------------ helpers
def kf(t, keys):
    """Keyframes: [(time, (vals...), ease)], ease applies to the segment ending at that key."""
    if t <= keys[0][0]:
        return keys[0][1]
    for i in range(1, len(keys)):
        t1, v1 = keys[i][0], keys[i][1]
        if t <= t1:
            t0, v0 = keys[i - 1][0], keys[i - 1][1]
            ez = keys[i][2] if len(keys[i]) > 2 else "io"
            f = (t - t0) / max(1e-6, t1 - t0)
            f = {"io": ease_in_out, "in": lambda x: ease_in(x, 3), "out": lambda x: ease_out(x, 3),
                 "lin": lambda x: x, "s": smooth, "back": ease_out_back,
                 "in2": lambda x: ease_in(x, 2), "out2": lambda x: ease_out(x, 2)}[ez](f)
            return tuple(lerp(a, b, f) for a, b in zip(v0, v1))
    return keys[-1][1]


def shake(t, t0, dur=0.25, amp=3.0):
    f = seg(t, t0, t0 + dur)
    if f <= 0 or f >= 1:
        return 0.0, 0.0
    a = amp * (1 - f) ** 2
    return a * math.sin(t * 91.0), a * math.cos(t * 77.0)


def bg_texture(p, pal, scale=0.55, parallax=0.5, drift=(0.0, 0.0), tex=None, contrast=1.0, bias=0.0):
    X, Y = p.cam.grid(parallax)
    tex = TEX_TISSUE if tex is None else tex
    ix = (np.floor((X + drift[0]) * scale)).astype(int) % TEX
    iy = (np.floor((Y + drift[1]) * scale)).astype(int) % TEX
    v = tex[iy, ix]
    v = np.clip((v - 0.5) * contrast + 0.5 + bias, 0, 1)
    p.set_array(E.ramp(pal, v))


def specks(p, t, seed, n, color, parallax=1.3, area=900, size=(0.8, 2.2), drift=(8, -4)):
    """Floating particles at a different depth for layered parallax."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-area, area, n)
    ys = rng.uniform(-area, area, n)
    ss = rng.uniform(*size, n)
    cam = p.cam
    z = 1 + (cam.z - 1) * parallax
    c, s = math.cos(cam.rot), math.sin(cam.rot)
    for x, y, r in zip(xs, ys, ss):
        wx = (x + drift[0] * t - cam.x * parallax + area) % (2 * area) - area
        wy = (y + drift[1] * t - cam.y * parallax + area) % (2 * area) - area
        dx, dy = wx * z, wy * z
        sx = dx * c - dy * s + LW / 2 + cam.sx
        sy = dx * s + dy * c + LH / 2 + cam.sy
        if -5 < sx < LW + 5 and -5 < sy < LH + 5:
            R = r * z
            p.d.ellipse([sx - R, sy - R, sx + R, sy + R], fill=color)


def wobble_line(x0, x1, y, amp, t, seed=0, n=40, freq=0.02, speed=1.0):
    pts = []
    for i in range(n + 1):
        x = lerp(x0, x1, i / n)
        pts.append((x, y + amp * (math.sin(x * freq + seed + t * speed) * 0.6 +
                                  math.sin(x * freq * 2.3 + seed * 2 - t * speed * 0.7) * 0.4)))
    return pts


VWALL = dict(out=hexc("3a0a16"), adv=hexc("d88a8a"), media=hexc("c05a5e"), intima=hexc("f2b0a4"),
             hl=hexc("ffd6c8"))
VWALL_TEAL = dict(out=hexc("142a30"), adv=hexc("9ab4b0"), media=hexc("6a8a8e"), intima=hexc("c8e0d8"),
                  hl=hexc("eef8f0"))


def vessel_h(p, x0, x1, yc, half, t, wall=VWALL, plasma=PLASMA, wt=14, seed=0, amp=3.0):
    """Horizontal blood vessel segment (side view) with layered organic wall."""
    top = wobble_line(x0, x1, yc - half, amp, t, seed)
    bot = wobble_line(x0, x1, yc + half, amp, t, seed + 3)
    p.poly(top + bot[::-1], plasma)
    # lumen depth shading
    mid = wobble_line(x0, x1, yc + half * 0.35, amp * 0.5, t, seed + 1)
    p.poly(mid + bot[::-1], PLASMA_D if plasma == PLASMA else mix(plasma, (0, 0, 0), 0.3))
    for edge, sgn in ((top, -1), (bot, 1)):
        outer = [(x, y + sgn * wt * 0.5) for x, y in edge]
        p.line(outer, wt + 2, wall["out"])
        p.line(outer, wt, wall["media"])
        p.line([(x, y + sgn * wt * 0.85) for x, y in edge], wt * 0.35, wall["adv"])
        p.line([(x, y + sgn * 1.5) for x, y in edge], 2.2, wall["intima"])
    p.line([(x, y + wt * 0.15) for x, y in wobble_line(x0, x1, yc - half - wt * 0.6, amp, t, seed)], 1.5, wall["hl"])


def flow_cells(p, t, seed, n, x0, x1, yc, half, speed, r=7.0, pal=RBC, tumble=1.0, cull=None):
    rng = np.random.default_rng(seed)
    span = x1 - x0
    base = rng.uniform(0, span, n)
    lane = rng.uniform(-0.8, 0.8, n)
    spd = speed * rng.uniform(0.75, 1.15, n) * (1 - 0.35 * lane ** 2)  # faster in the centre (laminar)
    ph = rng.uniform(0, TAU, n)
    rr = r * rng.uniform(0.85, 1.1, n)
    out = []
    for i in range(n):
        x = x0 + (base[i] + spd[i] * t) % span
        y = yc + lane[i] * half * 0.8 + math.sin(t * 2 + ph[i]) * half * 0.05
        if cull and not cull(x, y):
            continue
        out.append((x, y, rr[i], ph[i] + t * tumble * (0.6 + 0.6 * math.sin(ph[i])),
                    0.6 * math.sin(t * tumble * 1.3 + ph[i])))
    for x, y, rr_, sp, tl in out:
        draw_rbc_simple(p, x, y, rr_, sp, tl, pal)


def trio_positions(x, y, r, t, spread=1.0):
    """Leader in front, nervous in the middle, clumsy at the back (flow +x)."""
    return {
        "leader": (x + r * 2.6 * spread, y - r * 0.4 + math.sin(t * 3.1) * r * 0.12),
        "nervous": (x, y + r * 0.6 + math.sin(t * 3.7 + 1) * r * 0.1 + math.sin(t * 40) * r * 0.03),
        "clumsy": (x - r * 2.5 * spread, y - r * 0.2 + math.sin(t * 2.6 + 2) * r * 0.15),
    }


def draw_trio(p, x, y, r, t, ex, spins=None, tilts=None, spread=1.0, pal=RBC, order=("clumsy", "nervous", "leader")):
    pos = trio_positions(x, y, r, t, spread)
    spins = spins or {}
    tilts = tilts or {}
    for k in order:
        px, py = pos[k]
        sp = spins.get(k, 0.05 * math.sin(t * 2 + len(k)))
        tl = tilts.get(k, 0.12)
        draw_rbc(p, px, py, r * (1.08 if k == "leader" else 1.0), sp, tl, ex.get(k), pal=pal)
    return pos


# ------------------------------------------------------------------ anatomy pieces
def spinal_xsec(p, cx, cy, sc, reveal, t, active=0.0):
    """Simplified sacral spinal cord cross-section (clinical style)."""
    rv = smooth(reveal)
    if rv <= 0:
        return
    bgc = hexc("2a0a1c")
    white = mix(bgc, hexc("ead8c8"), rv)
    whited = mix(bgc, hexc("b89a94"), rv)
    grey = mix(bgc, hexc("9a6070"), rv)
    greyl = mix(bgc, hexc("c08090"), rv)
    # meninges / outer contour
    p.ellipse(cx, cy, 118 * sc, 88 * sc, 0, mix(bgc, hexc("6a3a48"), rv))
    p.ellipse(cx, cy, 112 * sc, 82 * sc, 0, whited)
    p.ellipse(cx - 6 * sc, cy - 6 * sc, 104 * sc, 74 * sc, 0, white)
    # anterior median fissure
    p.poly([(cx - 4 * sc, cy + 84 * sc), (cx + 4 * sc, cy + 84 * sc), (cx, cy + 52 * sc)], whited)
    # butterfly-shaped grey matter (organic, smooth)
    def wing(side):
        pts = []
        for i in range(36):
            a = TAU * i / 36
            # lobed outline: dorsal horn (up-out), ventral horn (down-out)
            r = 1.0 + 0.35 * math.cos(2 * a) + 0.12 * math.sin(a * 3)
            x = cx + side * (30 + 26 * math.cos(a) * r) * sc
            y = cy + (40 * math.sin(a) * (1.1 if math.sin(a) > 0 else 1.25)) * sc
            pts.append((x, y))
        return pts
    for side in (-1, 1):
        p.poly(wing(side), grey)
        hx = cx + side * 42 * sc
        p.ellipse(hx, cy - 30 * sc, 10 * sc, 18 * sc, side * 0.4, greyl)
    p.ellipse(cx, cy, 24 * sc, 10 * sc, 0, grey)
    p.circle(cx, cy, 3.5 * sc, mix(bgc, hexc("3a1020"), rv))
    if active > 0:
        p.glow(cx + 40 * sc, cy, 40 * sc, GOLD_GLOW, 0.35 * active)


def brain_icon(p, x, y, s, k, t):
    col = mix(hexc("3a1428"), hexc("e8b8c0"), k)
    pts = []
    for i in range(48):
        a = TAU * i / 48
        r = 1 + 0.08 * math.sin(a * 7) + 0.05 * math.sin(a * 13)
        pts.append((x + math.cos(a) * 34 * s * r, y + math.sin(a) * 24 * s * r * (0.85 if math.sin(a) > 0 else 1)))
    p.poly(pts, mix(hexc("2a0a1c"), hexc("6a3a4a"), k))
    p.poly([(x + (a - x) * 0.92, y + (b - y) * 0.92) for a, b in pts], col)
    p.line([(x, y - 22 * s), (x, y + 18 * s)], 1.2, mix(col, (60, 20, 40), 0.6))
    for j in range(3):
        yy = y - 12 * s + j * 11 * s
        p.line(bezier((x - 28 * s, yy), (x - 18 * s, yy - 8 * s), (x - 10 * s, yy + 8 * s), (x - 4 * s, yy), 8),
               1.0, mix(col, (60, 20, 40), 0.5))
        p.line(bezier((x + 28 * s, yy), (x + 18 * s, yy - 8 * s), (x + 10 * s, yy + 8 * s), (x + 4 * s, yy), 8),
               1.0, mix(col, (60, 20, 40), 0.5))


def artery_xsec(p, cx, cy, Rl, tension, t, Rout=150, wall=VWALL, nsmc=16, heroes=None, ex=None,
                cell_pal=RBC, crowd=14, seed=3, flow_k=1.0):
    """Artery seen in cross-section: adventitia, smooth-muscle media, intima, lumen.
    The outer radius is fixed; relaxation thins the media and widens the lumen."""
    Rm_out = Rout * 0.88
    # adventitia (fibrous)
    p.circle(cx, cy, Rout + 2, wall["out"])
    p.circle(cx, cy, Rout, wall["adv"])
    for i in range(28):
        a = TAU * i / 28 + 0.1 * math.sin(i)
        p.line([(cx + math.cos(a) * Rm_out * 1.02, cy + math.sin(a) * Rm_out * 1.02),
                (cx + math.cos(a + 0.12) * Rout * 0.98, cy + math.sin(a + 0.12) * Rout * 0.98)], 1.0,
               mix(wall["adv"], wall["out"], 0.25))
    # media: smooth muscle ring
    p.circle(cx, cy, Rm_out, mix(wall["media"], wall["out"], 0.35))
    p.circle(cx, cy, Rm_out - 1.5, wall["media"])
    rows = 2
    thick = Rm_out - Rl - 4
    for row in range(rows):
        rr = Rl + 4 + thick * (row + 0.5) / rows
        n = nsmc + row * 4
        for i in range(n):
            a = TAU * (i + 0.5 * row) / n + 0.03 * math.sin(t + i)
            L = TAU * rr / n * 0.62
            T = max(2.0, thick / rows * 0.36)
            draw_smc(p, cx + math.cos(a) * rr, cy + math.sin(a) * rr, L, T, a + math.pi / 2,
                     tension=tension, t=t + i)
    # intima / endothelium
    p.circle(cx, cy, Rl + 3.2, wall["intima"])
    p.circle(cx, cy, Rl + 1.2, mix(wall["intima"], wall["media"], 0.5))
    # lumen
    p.circle(cx, cy, Rl, PLASMA if cell_pal is RBC else mix(PLASMA, hexc("2a3040"), 0.5))
    p.circle(cx + Rl * 0.15, cy + Rl * 0.15, Rl * 0.75, PLASMA_D if cell_pal is RBC else hexc("261c28"))
    # streaming specks (flow toward viewer)
    rng = np.random.default_rng(seed)
    for i in range(int(26 * flow_k)):
        a = rng.uniform(0, TAU)
        f = (rng.uniform(0, 1) + t * (0.6 + 0.8 * flow_k)) % 1.0
        r_ = Rl * 0.9 * f ** 1.5
        p.circle(cx + math.cos(a) * r_, cy + math.sin(a) * r_, 0.5 + 1.5 * f, mix(PLASMA, hexc("d06060"), f))
    # crowd cells inside lumen
    for i in range(crowd):
        a = rng.uniform(0, TAU) + t * 0.3 * rng.uniform(-1, 1)
        d = Rl * 0.75 * math.sqrt(rng.uniform(0.05, 1))
        rr = Rl * 0.12 * rng.uniform(0.8, 1.2)
        x = cx + math.cos(a) * d
        y = cy + math.sin(a) * d
        draw_rbc_simple(p, x, y, rr, a + t * rng.uniform(-1, 1), 0.5 * math.sin(t * 1.4 + i), cell_pal)
    if heroes:
        hx, hy, hr = heroes
        draw_trio(p, cx + hx, cy + hy, hr, t, ex or {}, spread=0.85, pal=cell_pal)


def erectile_xsec(p, cx, cy, R, e, t, vein_flow=1.0, label_k=0.0, inflow_k=1.0):
    """Clinical cross-section of erectile tissue: tunica (fibrous), trabeculae,
    cavernous spaces (sinusoids), central artery, subtunical venules."""
    tun = hexc("efe2cc")
    tun_d = hexc("b8a48e")
    trab = hexc("c86a72")
    trab_d = hexc("8a3a4a")
    Rt = R * (1 + 0.08 * e)
    p.circle(cx, cy, Rt + 3, hexc("4a2a2a"))
    p.circle(cx, cy, Rt, tun_d)
    p.circle(cx, cy, Rt - 2, tun)
    # fibrous hatch
    for i in range(48):
        a = TAU * i / 48
        p.line([(cx + math.cos(a) * (Rt - 9), cy + math.sin(a) * (Rt - 9)),
                (cx + math.cos(a + 0.05) * (Rt - 2), cy + math.sin(a + 0.05) * (Rt - 2))], 1, tun_d)
    Ri = Rt - 11
    p.circle(cx, cy, Ri, trab_d)
    p.circle(cx, cy, Ri - 1.5, trab)
    # sinusoids on jittered rings
    rng = np.random.default_rng(42)
    sinus = []
    for ring, n in ((0.22, 6), (0.45, 11), (0.66, 16)):
        for i in range(n):
            a = TAU * i / n + rng.uniform(-0.15, 0.15) + ring
            d = Ri * (ring + rng.uniform(-0.03, 0.03))
            sinus.append((cx + math.cos(a) * d, cy + math.sin(a) * d, rng.uniform(0.75, 1.15), rng.uniform(0, 6)))
    for x, y, s, ph in sinus:
        base = Ri * 0.072 * s
        r = base * (0.55 + 0.95 * e)
        col = mix(hexc("8a3a4a"), hexc("b0182c"), smooth(e * 1.3))
        pts = []
        for k in range(16):
            a = TAU * k / 16
            w = 1 + 0.18 * math.sin(3 * a + ph) * (1 - 0.6 * e)
            pts.append((x + math.cos(a) * r * w, y + math.sin(a) * r * w * 0.9))
        p.poly(pts, hexc("5a1a2a"))
        p.poly([(x + (a - x) * 0.86, y + (b - y) * 0.86) for a, b in pts], col)
        if e > 0.2:
            p.circle(x - r * 0.3, y - r * 0.3, r * 0.25, mix(col, hexc("ff7070"), 0.5))
    # central (cavernous) artery
    ar = Ri * 0.075 * (1 + 0.35 * e)
    p.circle(cx, cy, ar + 3, hexc("f2b0a4"))
    p.circle(cx, cy, ar, hexc("d0283a"))
    p.glow(cx, cy, ar * 3, hexc("ff4040"), 0.5 * e * inflow_k * (0.75 + 0.25 * math.sin(t * 8)))
    # subtunical venules: compressed between expanding sinusoids and tunica
    veins = []
    for i in range(12):
        a = TAU * i / 12 + 0.13
        d = Ri - 5
        x, y = cx + math.cos(a) * d, cy + math.sin(a) * d
        ry = lerp(5.0, 1.3, smooth(e))
        p.ellipse(x, y, 9, ry + 1.2, a + math.pi / 2, hexc("2a2440"))
        p.ellipse(x, y, 9, ry, a + math.pi / 2, hexc("6a5ab0"))
        veins.append((x, y, a))
    return sinus, veins, Ri


def tunnel(p, t, travel, cxy=(0, 0), roll=0.0, pal=PAL_RUSH, radius=1.0, glow_k=1.0):
    """Roller-coaster POV inside a blood vessel (demo-style tunnel mapping)."""
    yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
    dx = xx - (LW / 2 + cxy[0])
    dy = yy - (LH / 2 + cxy[1])
    dist = np.sqrt(dx * dx + dy * dy) + 1e-3
    ang = np.arctan2(dy, dx) + roll
    depth = 2600.0 * radius / dist
    u = (ang / TAU * TEX * 2).astype(int) % TEX
    v = (depth + travel).astype(int) % TEX
    tex = TEX_WALL[v, u]
    shade = np.clip(dist / (LH * 0.55), 0, 1) ** 0.7
    val = np.clip(tex * 0.55 + shade * 0.65 - 0.12, 0, 1)
    col = E.ramp(pal, val)
    # lumen fog toward the centre
    fog = np.clip(1 - dist / 160.0, 0, 1)[..., None] ** 1.5
    col = col * (1 - fog) + np.array(hexc("5c0c18"), np.float32) * fog
    p.set_array(col)
    p.glow(p.cam.x + cxy[0] / p.cam.z, p.cam.y + cxy[1] / p.cam.z, 70, hexc("ff7050"), 0.45 * glow_k)


def tunnel_project(cxy, a, r_frac, z, roll):
    R = 2600.0 / max(z, 1e-3)
    aa = a - roll
    return (LW / 2 + cxy[0] + math.cos(aa) * R * r_frac * 0.16,
            LH / 2 + cxy[1] + math.sin(aa) * R * r_frac * 0.16, R * 0.16)


# ======================================================================
# SCENE 1 — THE SIGNAL HOOK (0.00 - 5.44)
# ======================================================================
S1_NERVE = bezier((330, -470), (170, -230), (-230, -40), (-120, 230), 60)
S1_VESSEL_Y = 300


def s1_cam(t):
    keys = [(-2.0, (-6, 14, 1.12, 0.0)),
            (0.0, (0, 8, 1.25, 0.0), "lin"),
            (1.0, (10, -14, 1.32, -0.02), "io"),
            (2.0, (40, -40, 1.25, -0.02), "io")]
    if t <= 2.0:
        return kf(t, keys)
    # crash zoom + signal tracking
    u = s1_pulse_u(t)
    px, py, ang = path_point(S1_NERVE, u)
    if t <= 2.35:
        f = ease_in(seg(t, 2.0, 2.35), 2)
        return (lerp(40, px, f), lerp(-40, py, f), lerp(1.25, 4.2, f), lerp(-0.02, 0.12, f))
    if t <= 3.15:
        f = seg(t, 2.35, 3.15)
        return (px, py, lerp(4.2, 3.4, f), lerp(0.12, -0.08, smooth(f)))
    hx = s1_hero_x(t)
    if t <= 3.75:
        f = ease_in_out(seg(t, 3.15, 3.75))
        return (lerp(px, hx + 10, f), lerp(py, S1_VESSEL_Y, f), lerp(3.4, 2.1, f), lerp(-0.08, 0.0, f))
    if t <= 4.15:
        return (hx + 10, S1_VESSEL_Y, 2.1, 0.0)
    # comedic punch-in on the nervous cell
    f = ease_out(seg(t, 4.15, 4.3), 3)
    nx, ny = trio_positions(hx, S1_VESSEL_Y, 15, t)["nervous"]
    z = lerp(2.1, 5.2, f)
    g = ease_in(seg(t, 5.1, 5.44), 2)
    return (lerp(hx + 10, nx, f) + g * 140, lerp(S1_VESSEL_Y, ny - 2, f), z, 0.0)


def s1_pulse_u(t):
    if t < 0.35:
        return -1
    if t < 1.0:
        return lerp(0.0, 0.3, ease_out(seg(t, 0.35, 1.0), 2))
    if t < 2.0:
        return lerp(0.3, 0.55, seg(t, 1.0, 2.0))
    return lerp(0.55, 1.0, ease_in_out(seg(t, 2.0, 3.15)))


def s1_hero_x(t):
    return -170 + 46 * t


def s1_world(p, t, sponge_expr=None):
    """Opening composition (also used by the loop transition)."""
    cam = p.cam
    bg_texture(p, PAL_REST, scale=0.55, parallax=0.55, drift=(t * 4, t * 2))
    specks(p, t, 1, 70, hexc("c87a80"), parallax=0.35, size=(0.6, 1.4))
    k_neural = smooth(seg(t, 0.3, 1.2)) * (1 - smooth(seg(t, 3.4, 4.4)))
    draw_nerve(p, S1_NERVE, 11, glow_k=k_neural)
    # branch fibres
    for i, (u, a) in enumerate(((0.25, 0.9), (0.5, -1.2), (0.72, 1.4))):
        x, y, ang = path_point(S1_NERVE, u)
        q = (x + math.cos(ang + a) * 90, y + math.sin(ang + a) * 90)
        draw_nerve(p, bezier((x, y), (x + math.cos(ang) * 30, y + math.sin(ang) * 30), q, q, 12), 5, myelin=False)
    # vessel with flowing cells
    vessel_h(p, -700, 700, S1_VESSEL_Y, 46, t)
    hx = s1_hero_x(t)
    flow_cells(p, t, 3, 46, -700, 700, S1_VESSEL_Y, 46, 46, r=13,
               cull=lambda x, y: abs(x - hx) > 70 or abs(y - S1_VESSEL_Y) > 30)
    # sponge tissue character
    if sponge_expr is None:
        sponge_expr = "relaxed"
        if 1.05 < t < 3.3:
            sponge_expr = "surprised"
    look = (0.0, 0.0)
    if 0.5 < t < 3.3:
        look = (0.6, -0.6) if t < 1.6 else (-0.4, 0.5)
    hop = 0.0
    if 1.05 < t < 1.6:
        hop = -10 * math.sin(math.pi * seg(t, 1.05, 1.6))
    draw_sponge(p, 0, 10 + hop, 70, e=0.0, expr=sponge_expr, t=t,
                breathe=0.015 * math.sin(t * TAU / (BAR)), look=look)
    # heroes
    ex = {"leader": "leader_calm", "nervous": "nervous_calm", "clumsy": "clumsy_calm"}
    if t > 3.85:
        ex = {"leader": "leader_curious", "nervous": "nervous_shock", "clumsy": "clumsy_oops"}
    spins = {"clumsy": 0.4 * math.sin(t * 2.2)}
    draw_trio(p, hx, S1_VESSEL_Y, 15, t, ex, spins=spins)
    # signal
    u = s1_pulse_u(t)
    if u >= 0:
        draw_pulse(p, S1_NERVE, u, 7)
        if 0.35 < t < 0.9:
            x, y, _ = path_point(S1_NERVE, u)
            p.glow(x, y, 60 * (1 - seg(t, 0.35, 0.9)) + 20, GOLD_GLOW, 0.6)


def scene1(t):
    x, y, z, r = s1_cam(t)
    sx, sy = shake(t, 1.0, 0.3, 3) if t < 2 else shake(t, 4.15, 0.3, 4)
    p = Painter(Cam(x, y, z, r, sx, sy))
    s1_world(p, t)
    return p


# ======================================================================
# SCENE 2 — THE NERVOUS SYSTEM (5.44 - 10.88)
# ======================================================================
S2_AFF = bezier((250, 560), (330, 300), (230, -10), (150, -96), 50) + \
    bezier((150, -96), (110, -110), (70, -70), (44, -36), 12)[1:]
S2_INTER = bezier((44, -36), (50, -20), (46, -6), (40, 6), 8)
S2_EFF = bezier((40, 6), (62, 40), (80, 70), (100, 86), 10) + \
    bezier((100, 86), (190, 170), (60, 420), (-60, 640), 50)[1:]
S2_VESSEL_Y = 700


def scene2(t):
    a, b = scene_bounds("S2_nervous")
    lt = t - a
    # pulse timing
    ua = lerp(0, 1, ease_in_out(seg(lt, 0.25, 2.6)))
    ui = seg(lt, 2.6, 3.0)
    ue = lerp(0, 1, ease_in_out(seg(lt, 3.0, 4.9)))
    if lt < 1.4:
        px, py, _ = path_point(S2_AFF, ua)
        f = ease_out(seg(lt, 0, 0.5))
        cam = (lerp(260, px, f), lerp(540, py, f), lerp(3.0, 2.4, f), lerp(0.25, 0.05, f))
    elif lt < 2.4:
        px, py, _ = path_point(S2_AFF, ua)
        f = ease_in_out(seg(lt, 1.4, 2.4))
        cam = (lerp(px, 40, f), lerp(py, 30, f), lerp(2.4, 1.05, f), lerp(0.05, 0.0, f))
    elif lt < 3.5:
        cam = (40 + 8 * seg(lt, 2.4, 3.5), 30, 1.05 + 0.08 * seg(lt, 2.4, 3.5), 0.0)
    else:
        px, py, _ = path_point(S2_EFF, ue)
        f = ease_in_out(seg(lt, 3.5, 4.3))
        g = ease_in_out(seg(lt, 4.6, 5.44))
        cx = lerp(48, px, f)
        cy = lerp(30, py, f)
        cam = (lerp(cx, -40, g), lerp(cy, S2_VESSEL_Y - 10, g), lerp(1.13, 2.2, f) + 0.4 * g,
               lerp(0.0, -0.1, f) * (1 - g))
    sx, sy = shake(lt, 0.25, 0.25, 3)
    p = Painter(Cam(*cam, sx, sy))
    bg_texture(p, PAL_NEURAL, scale=0.5, parallax=0.5, drift=(lt * 6, -lt * 10))
    specks(p, lt, 2, 80, hexc("6a2a3c"), parallax=0.3, size=(0.6, 1.6), drift=(3, -14))
    specks(p, lt, 3, 20, hexc("ffcf7a"), parallax=1.6, size=(0.6, 1.4), drift=(-6, -30))
    reveal = seg(lt, 1.3, 2.4)
    # descending pathway from the brain (brain-mediated influence also exists)
    bk = smooth(seg(lt, 1.8, 2.6)) * (0.6 + 0.4 * smooth(seg(lt, 2.9, 3.4)))
    if bk > 0:
        brain_icon(p, 0, -300, 1.2, bk, lt)
        for j in range(9):
            y0 = -268 + j * 22
            p.line([(-8, y0), (-8, y0 + 11)], 2, mix(hexc("2a0a1c"), hexc("d8a0b0"), bk * 0.8))
        if lt > 2.9:
            yb = lerp(-270, -90, (lt - 2.9) % 1.0)
            p.glow(-8, yb, 14, hexc("ffb0d0"), 0.4 * bk)
    spinal_xsec(p, 0, 0, 1.0, reveal, lt, active=smooth(seg(lt, 2.5, 3.2)) * (1 - seg(lt, 4.5, 5.2)))
    # vessel at the bottom (continuity into scene 3)
    vessel_h(p, -500, 400, S2_VESSEL_Y, 44, lt)
    flow_cells(p, lt, 7, 30, -500, 400, S2_VESSEL_Y, 44, 38, r=12,
               cull=lambda x, y: abs(x + 40) > 70 or abs(y - S2_VESSEL_Y) > 30)
    # afferent and efferent nerves
    draw_nerve(p, S2_AFF, 8, glow_k=1.0 if 0.2 < lt < 2.7 else 0.2)
    draw_nerve(p, S2_EFF, 8, glow_k=1.0 if 3.0 < lt < 5.0 else 0.2)
    p.line(S2_INTER, 3, E.NERVE["body"])
    # sensory neuron character at the nerve ending
    nexp = "plain_surprise" if 0.1 < lt < 1.2 else "plain_happy"
    draw_neuron(p, 252, 572, 24, lt, nexp, k_glow=1.0 - seg(lt, 0.2, 1.0), axon_dir=-1.4)
    # pulses
    if 0.25 < lt < 2.7:
        draw_pulse(p, S2_AFF, ua, 6)
    if 2.6 <= lt <= 3.05:
        draw_pulse(p, S2_INTER, ui, 5)
    if 3.0 < lt < 5.1:
        draw_pulse(p, S2_EFF, ue, 6, color=hexc("ffe890"), gcol=hexc("ffa040"))
    # comedic reaction: heroes look up at the passing signal
    hx = -40
    ex = {"leader": "leader_curious", "nervous": "nervous_worried", "clumsy": "clumsy_calm"}
    if lt > 4.6:
        ex = {"leader": "leader_excited", "nervous": "nervous_shock", "clumsy": "clumsy_oops"}
    draw_trio(p, hx, S2_VESSEL_Y, 14, lt, ex, spins={"clumsy": 0.3 * math.sin(lt * 3)})
    p.label("NERVOUS SYSTEM", 180, 92, alpha=seg(lt, 1.6, 2.0) * (1 - seg(lt, 4.3, 4.7)), size=44)
    p.label("SACRAL SPINAL CORD", 180, 122, alpha=seg(lt, 2.0, 2.4) * (1 - seg(lt, 4.3, 4.7)) * 0.9,
            size=30, color=(255, 220, 170))
    p.label("BRAIN", 0, -300 + 44, alpha=bk * (1 - seg(lt, 3.6, 4.0)) * 0.85, size=26, world=True,
            color=(255, 210, 225))
    return p


# ======================================================================
# SCENE 3 — OPEN THE GATES (10.88 - 18.13)
# ======================================================================
S3_TERM = (70, -232)


def s3_state(lt):
    relax = ease_in_out(seg(lt, 2.95, 5.0))
    Rl = lerp(48, 92, relax)
    return relax, Rl


def no_particles(lt, n=26, seed=9):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        t0 = 0.4 + i * 0.12 + rng.uniform(0, 0.1)
        age = lt - t0
        if age < 0:
            continue
        a = rng.uniform(-0.9, 0.9) + math.pi / 2 + 0.3
        tgt_a = rng.uniform(0, TAU)
        tgt_r = 110
        sx_, sy_ = S3_TERM[0] + math.cos(a) * 10, S3_TERM[1] + math.sin(a) * 10
        tx, ty = math.cos(tgt_a) * tgt_r * 0.7 + 10, math.sin(tgt_a) * tgt_r * 0.55 - 30
        f = ease_out(clamp(age / 2.2), 2)
        wob = math.sin(age * 7 + i) * 8 * (1 - f)
        x = lerp(sx_, tx, f) + wob
        y = lerp(sy_, ty, f) + math.cos(age * 6 + i) * 5 * (1 - f)
        fade = 1 - seg(age, 2.0, 2.8)
        if fade <= 0:
            continue
        out.append((x, y, i, fade, age))
    return out


def scene3(t):
    a, b = scene_bounds("S3_gates")
    lt = t - a
    relax, Rl = s3_state(lt)
    # camera: terminal close-up -> follow NO -> full artery -> push into lumen
    keys = [(0.0, (S3_TERM[0] + 10, S3_TERM[1] + 20, 2.8, 0.08)),
            (0.9, (S3_TERM[0] - 5, S3_TERM[1] + 40, 3.0, 0.03), "out"),
            (2.4, (30, -120, 2.1, -0.04), "io"),
            (3.4, (0, -40, 1.12, 0.0), "io"),
            (5.3, (0, -20, 1.18, 0.03), "io"),
            (6.3, (6, 0, 2.6, 0.0), "io"),
            (6.85, (6, 0, 2.75, 0.0), "lin"),
            (7.25, (0, 0, 9.0, 0.3), "in")]
    cam = kf(lt, keys)
    sx, sy = shake(lt, 3.05, 0.35, 3)
    p = Painter(Cam(*cam, sx, sy))
    pal = PAL_NO if lt < 3.2 else [mix(c1, c2, smooth(seg(lt, 3.2, 5.0))) for c1, c2 in zip(PAL_NO, PAL_RUSH)]
    bg_texture(p, pal, scale=0.5, parallax=0.5, drift=(lt * 3, lt * 5))
    specks(p, lt, 4, 50, hexc("4a6a8a") if lt < 3.5 else hexc("8a3a4a"), parallax=0.3, size=(0.6, 1.4))
    # artery cross-section
    if lt < 3.2:
        ex = {"leader": "leader_calm", "nervous": "nervous_calm", "clumsy": "clumsy_calm"}
    elif lt < 5.6:
        ex = {"leader": "leader_excited", "nervous": "nervous_shock", "clumsy": "clumsy_oops"}
    else:
        ex = {"leader": "leader_excited", "nervous": "plain_surprise", "clumsy": "happy"}
    hr = lerp(9, 13, relax)
    artery_xsec(p, 0, 0, Rl, 1 - relax, lt, Rout=150, heroes=(-2, Rl * 0.05, hr), ex=ex,
                crowd=int(lerp(8, 18, relax)), flow_k=lerp(0.4, 1.4, relax))
    # widening "gate" ring wave (metaphor, not literal anatomy)
    wf = seg(lt, 3.0, 4.4)
    if 0 < wf < 1:
        p.glow(0, 0, Rl + 40 * wf, hexc("40d0ff"), 0.25 * (1 - wf))
    # nerve terminal (varicosity) delivering the signal
    nerve = bezier((330, -420), (240, -330), (130, -260), S3_TERM, 30)
    draw_nerve(p, nerve, 9, glow_k=0.6)
    p.circle(*S3_TERM, 15, E.NERVE["out"])
    p.circle(*S3_TERM, 13.5, E.NERVE["body"])
    p.circle(S3_TERM[0] - 4, S3_TERM[1] - 5, 5, E.NERVE["light"])
    if lt < 1.0:
        draw_pulse(p, nerve, ease_out(seg(lt, 0.0, 0.6)), 6)
    p.glow(*S3_TERM, 30, CYAN_GLOW, 0.5 * (1 - seg(lt, 3.5, 4.5)))
    # nitric oxide molecules diffusing locally to smooth muscle
    for x, y, i, fade, age in no_particles(lt):
        hero = i == 0
        r = 9 if hero else 5.5
        expr = None
        if hero:
            expr = "plain_happy" if age < 1.2 else "happy"
        draw_no(p, x, y, r, ang=age * 2 + i, expr=expr, k=fade)
        if age > 1.7:
            p.glow(x, y, 20, hexc("ffd25a"), 0.6 * (1 - seg(age, 1.7, 2.6)))
    # extra NO from the endothelium during relaxation
    if 3.0 < lt < 6.5:
        for j in range(10):
            ang = TAU * j / 10 + lt * 0.2
            f = (lt * 0.8 + j * 0.17) % 1.0
            rr = Rl + 4 + f * 28
            draw_no(p, math.cos(ang) * rr, math.sin(ang) * rr, 3.5, ang, expr=None, k=0.6 * (1 - f))
    p.label("NITRIC OXIDE", 180, 92, alpha=seg(lt, 0.5, 0.9) * (1 - seg(lt, 2.9, 3.3)), size=44,
            color=(190, 245, 255))
    p.label("SMOOTH MUSCLE RELAXATION", 180, 92, alpha=seg(lt, 3.3, 3.7) * (1 - seg(lt, 5.9, 6.3)), size=40)
    p.label("cGMP ↑", 180, 122, alpha=seg(lt, 2.4, 2.8) * (1 - seg(lt, 5.0, 5.4)) * 0.9, size=30,
            color=(255, 222, 150))
    return p


# ======================================================================
# SCENE 4 — THE BLOOD CELL RUSH (18.13 - 30.81)
# ======================================================================
def s4_tunnel(p, lt, dur):
    speed = lerp(260, 620, smooth(seg(lt, 0, 2.0)))
    travel = speed * lt + 120 * lt * lt
    cxy = (60 * math.sin(lt * 1.3), 90 * math.sin(lt * 0.9 + 0.5))
    roll = 0.5 * math.sin(lt * 0.9) + lt * 0.35
    tunnel(p, lt, travel, cxy, roll, PAL_RUSH)
    # flying cells (instanced)
    rng = np.random.default_rng(5)
    items = []
    n = 60
    for i in range(n):
        a = rng.uniform(0, TAU)
        rf = rng.uniform(0.15, 0.9)
        z0 = rng.uniform(0, 1)
        z = ((z0 - (speed * lt + 120 * lt * lt) / 3000.0 * rng.uniform(0.8, 1.2)) % 1.0) * 30 + 0.6
        items.append((z, a, rf, rng.uniform(0, TAU), None))
    # heroes approaching the camera
    hz = lerp(26, 0.9, ease_in(seg(lt, 0.8, 2.9), 1.6))
    if lt < 3.0:
        items += [(hz, 2.0, 0.35, 0.0, "leader"), (hz + 0.5, 2.55, 0.25, 0.0, "nervous"),
                  (hz + 1.1, 1.55, 0.32, 0.0, "clumsy")]
    items.sort(key=lambda q: -q[0])
    for z, a, rf, ph, who in items:
        sx_, sy_, R = tunnel_project(cxy, a, rf, z, roll)
        r = R * 0.22 if who is None else R * 0.3
        if r < 0.7 or r > 220:
            continue
        cam = p.cam
        wx = cam.x + (sx_ - LW / 2) / cam.z
        wy = cam.y + (sy_ - LH / 2) / cam.z
        rr = r / cam.z
        if who is None:
            draw_rbc_simple(p, wx, wy, rr, ph + lt * 2, 0.4 * math.sin(ph + lt * 3))
            if r > 6:
                p.glow(wx, wy, rr * 1.4, hexc("ff5040"), 0.12)
        else:
            ex = {"leader": "leader_excited", "nervous": "nervous_shock", "clumsy": "clumsy_dizzy"}[who]
            spin = lt * 6 if who == "clumsy" else 0.15 * math.sin(lt * 4)
            draw_rbc(p, wx, wy, rr, spin, 0.1, ex)
    # speed lines (plasma streaks)
    for i in range(24):
        a = TAU * i / 24 + roll * 0.1
        f = (lt * 2.2 + i * 0.37) % 1.0
        r0 = 30 + f * 260
        x0 = LW / 2 + cxy[0] + math.cos(a) * r0
        y0 = LH / 2 + cxy[1] + math.sin(a) * r0
        x1 = LW / 2 + cxy[0] + math.cos(a) * (r0 + 20 + 40 * f)
        y1 = LH / 2 + cxy[1] + math.sin(a) * (r0 + 20 + 40 * f)
        p.d.line([(x0, y0), (x1, y1)], fill=mix(hexc("7a1a26"), hexc("ffb0a0"), f * 0.6), width=1)


S4_BRANCH_Y = 0


def s4_side(p, lt):
    """Side tracking shot through a widening artery that branches into cavernous spaces."""
    hx = 120 * lt
    bg_texture(p, PAL_RUSH, scale=0.5, parallax=0.45, drift=(0, 0), contrast=0.9, bias=-0.05)
    specks(p, lt, 6, 60, hexc("a03040"), parallax=0.25, size=(0.8, 2.0), drift=(-40, 0))
    x0, x1 = p.cam.x - 400, p.cam.x + 400
    half = 58
    # branches peeling off the main vessel
    for k in range(-1, 3):
        bx = (math.floor(p.cam.x / 340) + k) * 340 + 120
        for sgn in (-1, 1):
            pts = bezier((bx, sgn * half * 0.6), (bx + 80, sgn * (half + 30)), (bx + 120, sgn * 160),
                         (bx + 240, sgn * 260), 20)
            p.line(pts, 34, VWALL["out"])
            p.line(pts, 30, VWALL["media"])
            p.line(pts, 20, PLASMA)
            for j in range(3):
                f = ((lt * 1.4 + j / 3 + bx * 0.01) % 1.0)
                q = path_point(pts, f)
                draw_rbc_simple(p, q[0], q[1], 6, q[2], 0.8)
    vessel_h(p, x0, x1, 0, half, lt, amp=4, wt=16)
    flow_cells(p, lt, 11, 70, x0 - (x0 % 1600), x0 - (x0 % 1600) + 2400, 0, half, 150, r=12, tumble=1.5)
    # heroes with physical comedy
    bump = seg(lt, 1.3, 1.6)
    ex = {"leader": "leader_excited", "nervous": "nervous_worried", "clumsy": "clumsy_calm"}
    spins = {"clumsy": 0.0, "leader": 0.05 * math.sin(lt * 5)}
    tilts = {"clumsy": 0.12}
    if lt > 1.1:
        spins["clumsy"] = (lt - 1.1) * 7.0 if lt < 2.0 else 6.3 + 0.3 * math.sin(lt * 3)
        tilts["clumsy"] = 0.12 + 0.9 * math.sin(math.pi * seg(lt, 1.1, 2.1))
    if 1.3 < lt < 2.4:
        ex["nervous"] = "nervous_shock"
        ex["clumsy"] = "clumsy_dizzy"
    if lt > 2.4:
        ex = {"leader": "leader_excited", "nervous": "nervous_worried", "clumsy": "clumsy_oops"}
    spread = 1.0 - 0.55 * math.sin(math.pi * bump)
    draw_trio(p, hx, 6, 16, lt, ex, spins=spins, tilts=tilts, spread=spread)
    if 1.35 < lt < 1.75:
        p.glow(hx - 22, 6, 20, hexc("fff0c0"), 0.8 * (1 - seg(lt, 1.35, 1.75)))
    return hx


def s4_caverns(p, lt, e):
    """Inside the spongy tissue: cavernous spaces fill and expand."""
    bg_texture(p, [hexc(c) for c in ("2a0812", "4a1020", "6e1c2e", "93344a", "b8505e", "d47676", "eaa092")],
               scale=0.7, parallax=0.6, contrast=1.1)
    rng = np.random.default_rng(17)
    path = bezier((-300, 0), (-100, -200), (150, 220), (420, -40), 60)
    cav = []
    for i in range(30):
        x = rng.uniform(-420, 520)
        y = rng.uniform(-320, 320)
        cav.append((x, y, rng.uniform(40, 70), rng.uniform(0, 6)))
    for i in range(10):
        q = path_point(path, i / 9)
        cav.append((q[0], q[1], 72, i))
    for x, y, r, ph in cav:
        rr = r * (0.55 + 0.6 * e)
        pts = []
        for k in range(28):
            a = TAU * k / 28
            w = 1 + 0.12 * math.sin(3 * a + ph + lt * 0.5) * (1 - 0.5 * e) + 0.06 * math.sin(5 * a - ph)
            pts.append((x + math.cos(a) * rr * w, y + math.sin(a) * rr * w * 0.85))
        p.poly(pts, hexc("e8848a"))
        p.poly([(x + (a - x) * 0.9, y + (b - y) * 0.9) for a, b in pts], hexc("6a1222"))
        p.poly([(x + (a - x) * 0.86 + 3, y + (b - y) * 0.86 + 4) for a, b in pts],
               mix(hexc("7a2a3a"), hexc("8a0e1e"), smooth(e)))
    # cells streaming along the path through connected spaces
    for i in range(46):
        f = (i / 46 + lt * 0.16) % 1.0
        q = path_point(path, f)
        off = math.sin(i * 12.9) * 40
        draw_rbc_simple(p, q[0] - math.sin(q[2]) * off, q[1] + math.cos(q[2]) * off, 11, i + lt * 2,
                        0.5 * math.sin(i + lt * 2))
    return path


def scene4(t):
    a, b = scene_bounds("S4_rush")
    lt = t - a
    T1, T2, T3 = 3.05, 6.5, 9.65
    if lt < T1:
        roll = 0.0
        p = Painter(Cam(0, 0, 1.0, 0.0))
        s4_tunnel(p, lt, T1)
        p.label("BLOOD IN", 180, 92, alpha=seg(lt, 0.6, 1.0) * (1 - seg(lt, 2.7, 3.0)), size=44,
                color=(255, 214, 200))
        return p
    if lt < T2:
        st = lt - T1
        hx = 120 * st
        # whip pan in, fast tracking with controlled roll
        whip = 1 - ease_out(seg(st, 0, 0.35), 3)
        z = 1.55 + 0.35 * smooth(seg(st, 2.4, 3.0)) - 0.25 * smooth(seg(st, 0.9, 1.3)) * (1 - smooth(seg(st, 1.8, 2.2)))
        roll = 0.08 * math.sin(st * 2.0)
        if 1.3 < st < 1.75:
            z += 0.9 * math.sin(math.pi * seg(st, 1.3, 1.75))
        sx, sy = shake(st, 1.35, 0.3, 4)
        p = Painter(Cam(hx - 10 + 260 * whip, 6, z, roll, sx, sy))
        s4_side(p, st)
        p.label("BLOOD IN", 180, 92, alpha=seg(st, 0.3, 0.6) * (1 - seg(st, 3.0, 3.4)), size=44,
                color=(255, 214, 200))
        return p
    if lt < T3:
        st = lt - T2
        e = lerp(0.15, 0.75, smooth(seg(st, 0.0, 3.0)))
        path = bezier((-300, 0), (-100, -200), (150, 220), (420, -40), 60)
        f = lerp(0.05, 0.8, ease_in_out(seg(st, 0, 3.15)))
        hx, hy, ang = path_point(path, f)
        roll = 0.25 * math.sin(st * 1.7) + ang * 0.25
        z = 1.9 + 0.5 * math.sin(st * 1.3)
        whip = 1 - ease_out(seg(st, 0, 0.3), 3)
        p = Painter(Cam(hx + 220 * whip, hy, z, roll))
        s4_caverns(p, st, e)
        ex = {"leader": "leader_excited", "nervous": "nervous_shock" if st < 1.6 else "plain_surprise",
              "clumsy": "clumsy_dizzy" if st < 2.0 else "happy"}
        draw_trio(p, hx - 10, hy, 15, st, ex, spins={"clumsy": st * 4, "nervous": 0.3 * math.sin(st * 9)},
                  tilts={"clumsy": 0.2 + 0.6 * abs(math.sin(st * 2))})
        return p
    # rapid reverse zoom out of the porous network -> sponge character expanding
    st = lt - T3
    dur = b - a - T3
    f = ease_out(seg(st, 0, 1.2), 3)
    z = lerp(7.0, 1.35, f)
    p = Painter(Cam(lerp(-40, 0, f), lerp(34, 10, f), z, lerp(0.4, 0.0, f)))
    bg_texture(p, PAL_REST, scale=0.55, parallax=0.55, drift=(st * 4, 0))
    specks(p, st, 8, 60, hexc("c87a80"), parallax=0.35, size=(0.6, 1.4))
    e = lerp(0.2, 0.55, smooth(seg(st, 0.2, dur)))
    expr = "surprised" if st < 2.0 else "uhoh"
    draw_sponge(p, 0, 10, 70, e=e, expr=expr, t=t, look=(0.3, -0.3))
    # cells streaming in toward the tissue (arterial inflow)
    for i in range(16):
        f2 = (i / 16 + st * 0.5) % 1.0
        ang = -2.4 + 0.25 * math.sin(i * 3.1)
        r0 = lerp(260, 80, f2)
        draw_rbc_simple(p, math.cos(ang) * r0, 10 + math.sin(ang) * r0 * 0.7, 8, i + st * 3, 0.5)
    return p


# ======================================================================
# SCENE 5 — THE EXPANSION (30.81 - 39.88)
# ======================================================================
def scene5(t):
    a, b = scene_bounds("S5_expansion")
    lt = t - a
    if lt < 5.2:
        e = lerp(0.35, 1.0, ease_in_out(seg(lt, 0.0, 3.6)))
        keys = [(0.0, (0, 0, 2.6, 0.15)),
                (0.8, (0, 0, 1.45, 0.0), "out"),
                (1.9, (0, 0, 1.4, 0.0), "lin"),
                (2.9, (0, -118, 4.0, 0.0), "io"),
                (4.3, (12, -122, 4.4, 0.03), "lin"),
                (5.2, (0, -40, 1.5, 0.0), "io")]
        cam = kf(lt, keys)
        sx, sy = shake(lt, 2.05, 0.25, 2)
        p = Painter(Cam(*cam, sx, sy))
        bg_texture(p, [hexc(c) for c in ("1a0a14", "2a1020", "3a1628", "4a1e32", "5c283c", "703448", "884454")],
                   scale=0.5, parallax=0.4)
        sinus, veins, Ri = erectile_xsec(p, 0, 0, 120, e, lt)
        # inflow arrow and outflow trickle
        art_k = seg(lt, 0.3, 0.8) * (1 - seg(lt, 4.9, 5.2))
        if art_k > 0:
            for j in range(5):
                f = (lt * 1.2 + j / 5) % 1.0
                r = lerp(4, 40, f)
                for k in range(6):
                    an = TAU * k / 6 + j
                    p.circle(math.cos(an) * r, math.sin(an) * r, 1.6, mix(hexc("ff5050"), hexc("8a0e1e"), f))
        # draining cells in venules slow down as they are compressed
        speed = lerp(1.0, 0.15, smooth(e))
        for i, (x, y, an) in enumerate(veins):
            f = (lt * speed * 0.8 + i * 0.37) % 1.0
            off = (f - 0.5) * 16
            p.circle(x - math.sin(an) * off, y + math.cos(an) * off, 1.4, hexc("c8c0ff"))
        p.label("ERECTILE TISSUE", 180, 92, alpha=seg(lt, 0.4, 0.8) * (1 - seg(lt, 1.9, 2.2)), size=40)
        p.label("BLOOD IN", 0, 22, alpha=seg(lt, 0.5, 0.9) * (1 - seg(lt, 1.9, 2.2)), size=34, world=True,
                color=(255, 200, 190))
        p.label("VEINS COMPRESSED", 180, 92, alpha=seg(lt, 2.4, 2.8) * (1 - seg(lt, 4.6, 5.0)), size=40,
                color=(210, 200, 255))
        p.label("REDUCED BLOOD OUT", 180, 124, alpha=seg(lt, 4.0, 4.3) * (1 - seg(lt, 4.8, 5.1)), size=30,
                color=(210, 200, 255))
        if 2.6 < lt < 4.9:
            # compression arrows from sinusoids toward the tunica
            k = seg(lt, 2.6, 3.0) * (1 - seg(lt, 4.6, 4.9))
            for j in (-1, 0, 1):
                x = j * 22
                p.line([(x, -78), (x, -98)], 2.0, mix(hexc("3a1020"), hexc("ffe0c0"), k))
                p.poly([(x - 4, -96), (x + 4, -96), (x, -103)], mix(hexc("3a1020"), hexc("ffe0c0"), k))
        return p
    # comparison: resting vs expanded, analogy model
    st = lt - 5.2
    dur = b - a - 5.2
    f = ease_out(seg(st, 0, 0.6), 3)
    p = Painter(Cam(0, 0, lerp(2.2, 1.0, f), lerp(-0.2, 0.0, f)))
    bg_texture(p, PAL_REST, scale=0.55, parallax=0.5, drift=(st * 5, 0))
    specks(p, st, 9, 60, hexc("c87a80"), parallax=0.35, size=(0.6, 1.4))
    # left: resting reference, right: expanded
    draw_sponge(p, -2, -150, 56, e=0.0, expr="relaxed", t=st)
    e = lerp(0.6, 1.0, ease_out_back(seg(st, 0.2, 1.0)))
    react = "surprised" if st < 1.4 else "expanded"
    draw_sponge(p, 0, 90, 66, e=e, expr=react, t=st, look=(0, -0.4) if st < 1.4 else (0, 0))
    # blood in / reduced out arrows
    for j in range(3):
        f2 = (st * 1.4 + j / 3) % 1.0
        draw_rbc_simple(p, lerp(-170, -110, f2), lerp(150, 110, f2), 6, j + st, 0.3)
    for j in range(2):
        f2 = (st * 0.35 + j / 2) % 1.0
        p.circle(lerp(110, 170, f2), lerp(110, 150, f2), 2.2, hexc("b0a8ff"))
    p.line([(-170, 172), (-118, 132)], 3, hexc("ff7a6a"))
    p.poly([(-112, 124), (-124, 128), (-116, 138)], hexc("ff7a6a"))
    p.line([(116, 128), (164, 164)], 1.2, hexc("a8a0ff"))
    p.label("RESTING", -2, -150 + 70, alpha=seg(st, 0.3, 0.6), size=30, world=True, color=(255, 225, 215))
    p.label("EXPANDED", 0, 90 + 106, alpha=seg(st, 0.5, 0.8), size=34, world=True, color=(255, 225, 215))
    p.label("BLOOD IN", -150, 180, alpha=seg(st, 0.6, 0.9), size=28, world=True, color=(255, 190, 180))
    p.label("REDUCED BLOOD OUT", 125, 182, alpha=seg(st, 0.8, 1.1), size=24, world=True, color=(205, 200, 255))
    # the trio peeks out of the tissue (comic beat)
    if st > 2.2:
        k = ease_out_back(seg(st, 2.2, 2.6))
        draw_trio(p, -6, 245 - 20 * k, 11, st, {"leader": "leader_excited", "nervous": "plain_surprise",
                                                  "clumsy": "happy"}, spread=0.9)
    return p


# ======================================================================
# SCENE 6 — BACK TO NORMAL (39.88 - 48.94)
# ======================================================================
def scene6(t):
    a, b = scene_bounds("S6_back_normal")
    lt = t - a
    if lt < 2.9:
        # signals fade, smooth muscle regains tone, artery narrows
        tension = ease_in_out(seg(lt, 0.6, 2.6))
        Rl = lerp(92, 52, tension)
        keys = [(0.0, (0, -170, 1.9, -0.06)), (1.2, (0, -90, 1.35, 0.0), "io"), (2.9, (0, -30, 1.2, 0.02), "io")]
        p = Painter(Cam(*kf(lt, keys)))
        bg_texture(p, [mix(c1, c2, smooth(seg(lt, 0, 2.0))) for c1, c2 in zip(PAL_RUSH, PAL_RELAX)],
                   scale=0.5, parallax=0.5, drift=(lt * 3, 0))
        specks(p, lt, 10, 50, hexc("8a7a80"), parallax=0.3, size=(0.6, 1.4))
        artery_xsec(p, 0, 0, Rl, tension, lt, Rout=150, heroes=(-2, 4, lerp(13, 10, tension)),
                    ex={"leader": "leader_calm", "nervous": "nervous_calm", "clumsy": "clumsy_calm"},
                    crowd=int(lerp(18, 8, tension)), flow_k=lerp(1.4, 0.5, tension))
        nerve = bezier((330, -420), (240, -330), (130, -260), (70, -232), 30)
        draw_nerve(p, nerve, 9, glow_k=0.25 * (1 - tension))
        # weaker, slower pulses
        for j in range(2):
            u = ((lt * 0.5 + j * 0.5) % 1.0)
            draw_pulse(p, nerve, u, 4, k=0.6 * (1 - seg(lt, 0.3, 2.2)))
        for x, y, i, fade, age in no_particles(lt + 1.0, n=8, seed=13):
            draw_no(p, x, y, 5, ang=age, expr=None, k=fade * (1 - seg(lt, 0.2, 1.8)))
        p.label("SIGNALS DECREASE", 180, 92, alpha=seg(lt, 0.3, 0.7) * (1 - seg(lt, 2.4, 2.8)), size=40,
                color=(230, 240, 235))
        return p
    if lt < 6.0:
        # venous drainage restored: cells flow out calmly
        st = lt - 2.9
        hx = -55 * st
        whip = 1 - ease_out(seg(st, 0, 0.35), 3)
        p = Painter(Cam(hx - 20 - 240 * whip, 0, 1.75 + 0.15 * smooth(seg(st, 1.5, 3.1)), -0.04))
        bg_texture(p, PAL_TEAL, scale=0.5, parallax=0.45, drift=(-st * 6, 0))
        specks(p, st, 11, 60, hexc("8ab0a8"), parallax=0.3, size=(0.6, 1.4), drift=(-10, 0))
        # venules reopening upstream (top) joining the vein
        for k in range(3):
            bx = hx + 140 - k * 160
            pts = bezier((bx + 160, -260), (bx + 120, -140), (bx + 60, -80), (bx, -40), 16)
            w = lerp(6, 22, smooth(seg(st, 0.2 + k * 0.3, 1.6 + k * 0.3)))
            p.line(pts, w + 4, VWALL_TEAL["out"])
            p.line(pts, w, hexc("4a3a58"))
            for j in range(2):
                q = path_point(pts, (st * 0.5 + j / 2 + k * 0.3) % 1.0)
                draw_rbc_simple(p, q[0], q[1], 6, q[2], 0.6, RBC_VEIN)
        x0 = p.cam.x - 400
        vessel_h(p, x0, x0 + 800, 0, 52, st, wall=VWALL_TEAL, plasma=hexc("3a2232"), amp=3, wt=12)
        span0 = x0 - (x0 % 1600) - 1600
        flow_cells(p, st, 21, 50, span0, span0 + 3200, 0, 52, -60, r=12, pal=RBC_VEIN, tumble=0.5)
        ex = {"leader": "plain_happy", "nervous": "nervous_relief", "clumsy": "clumsy_calm"}
        if st > 1.8:
            ex["clumsy"] = "happy"
        draw_trio(p, hx, 4, 15, st, ex, spins={"clumsy": math.pi + 0.5 * math.sin(st * 1.5),
                                                "leader": math.pi, "nervous": math.pi},
                  tilts={"clumsy": 0.3 * math.sin(st * 2)}, pal=RBC_VEIN)
        p.label("BLOOD FLOWS OUT", 180, 92, alpha=seg(st, 0.3, 0.7) * (1 - seg(st, 2.7, 3.1)), size=40,
                color=(220, 245, 240))
        return p
    # sponge returns to rest with relief
    st = lt - 6.0
    dur = b - a - 6.0
    e = lerp(0.9, 0.0, ease_in_out(seg(st, 0.0, 2.4)))
    f = ease_out(seg(st, 0, 0.5), 3)
    p = Painter(Cam(0, lerp(-30, 5, f), lerp(2.2, 1.3, f), lerp(0.15, 0.0, f)))
    pal = [mix(c1, c2, smooth(seg(st, 0, 2.5))) for c1, c2 in zip(PAL_RELAX, PAL_REST)]
    bg_texture(p, pal, scale=0.55, parallax=0.55, drift=(st * 4, 0))
    specks(p, st, 12, 60, hexc("c8a0a0"), parallax=0.35, size=(0.6, 1.4))
    expr = "uhoh" if st < 0.5 else ("relief" if st < 2.8 else "relaxed")
    draw_sponge(p, 0, 10, 70, e=e, expr=expr, t=st)
    # sigh puffs
    if 0.7 < st < 2.4:
        for j in range(3):
            g = seg(st, 0.7 + j * 0.2, 1.9 + j * 0.2)
            if 0 < g < 1:
                p.circle(70 + g * 50 + j * 6, -20 - g * 40 - j * 10, 3 + 5 * g, mix(hexc("fff4e8"), hexc("c09090"), g))
    # cells draining out at the bottom
    vessel_h(p, -500, 500, 170, 30, st, wall=VWALL_TEAL, plasma=hexc("3a2232"), amp=2, wt=10)
    flow_cells(p, st, 31, 26, -500, 500, 170, 30, -50, r=9, pal=RBC_VEIN, tumble=0.5)
    return p


# ======================================================================
# SCENE 7 — THE SCIENTIFIC REVEAL (48.94 - 56.55)
# ======================================================================
S7_NERVE = bezier((22, -380), (110, -250), (-40, -120), (70, -40), 40)
S7_ART = bezier((-260, -100), (-150, -60), (-90, 40), (-30, 70), 30)
S7_VEIN = bezier((30, 140), (90, 200), (200, 220), (300, 330), 30)


def scene7(t):
    a, b = scene_bounds("S7_reveal")
    lt = t - a
    keys = [(0.0, (0, -380, 2.4, 0.1)),
            (2.2, (0, -95, 0.74, 0.0), "io"),
            (4.3, (0, -80, 0.77, 0.0), "lin"),
            (5.2, (0, 30, 1.3, 0.0), "io"),
            (7.61, (0, 20, 1.36, 0.0), "lin")]
    p = Painter(Cam(*kf(lt, keys)))
    bg_texture(p, [hexc(c) for c in ("1e0a1a", "2e1024", "421a30", "58243c", "703048", "8a4054", "a65662")],
               scale=0.5, parallax=0.5, drift=(lt * 4, lt * 2))
    specks(p, lt, 14, 70, hexc("a06070"), parallax=0.3, size=(0.6, 1.4))
    # chain: brain (dashed) + spinal cord -> nerve -> NO -> artery smooth muscle -> tissue -> vein
    brain_icon(p, 150, -500, 0.9, 0.9, lt)
    for j in range(5):
        p.line([(130 - j * 22, -478 + j * 14), (120 - j * 22, -472 + j * 14)], 2, hexc("d8a0b0"))
    aff = bezier((-110, -230), (-150, -300), (-90, -400), (-30, -405), 24)
    draw_nerve(p, aff, 6, glow_k=0.4)
    spinal_xsec(p, 0, -400, 0.55, 1.0, lt, active=0.6)
    seq = (lt * 0.55) % 1.0
    draw_nerve(p, S7_NERVE, 7, glow_k=0.6)
    draw_pulse(p, S7_NERVE, seg(seq, 0.0, 0.3), 5)
    # NO cloud near the vessel
    for j in range(7):
        an = TAU * j / 7 + lt * 0.8
        draw_no(p, 70 + math.cos(an) * 26, -40 + math.sin(an) * 16, 6, an, expr="happy" if j == 0 else None,
                k=0.5 + 0.5 * smooth(seg(seq, 0.25, 0.45)))
    # artery feeding the tissue, with relaxed smooth muscle along its wall
    p.line(S7_ART, 30, VWALL["out"])
    p.line(S7_ART, 27, VWALL["media"])
    for i in range(8):
        q = path_point(S7_ART, (i + 0.5) / 8)
        draw_smc(p, q[0] + math.sin(q[2]) * 12, q[1] - math.cos(q[2]) * 12, 9, 2.6, q[2], tension=0.1, t=lt)
    p.line(S7_ART, 18, PLASMA)
    for i in range(6):
        q = path_point(S7_ART, (i / 6 + lt * 0.45) % 1.0)
        draw_rbc_simple(p, q[0], q[1], 6, q[2] + lt, 0.4)
    p.line(S7_VEIN, 22, VWALL_TEAL["out"])
    p.line(S7_VEIN, 14, hexc("4a3a58"))
    for i in range(4):
        q = path_point(S7_VEIN, (i / 4 + lt * 0.3) % 1.0)
        draw_rbc_simple(p, q[0], q[1], 5, q[2], 0.4, RBC_VEIN)
    e = 0.45 + 0.35 * math.sin(lt * 1.3)
    expr = "expanded" if lt < 4.5 else "relief"
    draw_sponge(p, 20, 90, 62, e=max(0, e), expr=expr, t=lt)
    # characters together: teamwork
    happy = lt > 4.3
    draw_neuron(p, -110, -218, 20, lt, "happy" if happy else "plain_happy", k_glow=0.4)
    hop = abs(math.sin(lt * TAU / (BEAT * 2))) * 8 if happy else 0
    draw_trio(p, -150, 230 - hop, 15, lt,
              {"leader": "happy" if happy else "leader_calm", "nervous": "happy" if happy else "nervous_calm",
               "clumsy": "happy" if happy else "clumsy_calm"},
              spins={"clumsy": 0.4 * math.sin(lt * 4)}, spread=0.95)
    # travelling highlight through the whole system
    for path, s0, s1, col in ((S7_NERVE, 0.0, 0.3, GOLD_GLOW), (S7_ART, 0.35, 0.6, hexc("ff4040")),
                              (S7_VEIN, 0.75, 1.0, hexc("80a0ff"))):
        f = seg(seq, s0, s1)
        if 0 < f < 1:
            q = path_point(path, f)
            p.glow(q[0], q[1], 24, col, 0.7)
    p.label("NEUROVASCULAR RESPONSE", 180, 92, alpha=seg(lt, 0.8, 1.2) * (1 - seg(lt, 7.2, 7.6)), size=40)
    p.label("A body reflex — not a sign of desire or consent", 180, 124,
            alpha=seg(lt, 1.6, 2.0) * (1 - seg(lt, 7.2, 7.6)) * 0.95, size=27, color=(255, 225, 215))
    return p


# ======================================================================
# SCENE 8 — SEAMLESS LOOP (56.55 - 58.00)
# ======================================================================
def scene8(t):
    a, b = scene_bounds("S8_loop")
    tl = t - DURATION          # negative local time leading into frame 0
    f = ease_in_out(seg(t, a, b - 0.25))
    x0, y0, z0, r0 = s1_cam(tl)
    cam = Cam(lerp(0, x0, f), lerp(-140, y0, f), lerp(0.55, z0, f), lerp(-0.6, r0, f))
    p = Painter(cam)
    s1_world(p, tl, sponge_expr="relaxed")
    return p


SCENE_FUNCS = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8]


def render_scene(t):
    for i, (name, a, b) in enumerate(SCENES):
        if a <= t < b or i == len(SCENES) - 1:
            return SCENE_FUNCS[i](t), i
    return scene1(t), 0
