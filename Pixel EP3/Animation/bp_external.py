"""External real-world scene: dim room, wooden floor, chair, bare right foot (lateral view)."""
import numpy as np
from bp_core import *

FLOOR_Y = 468.0      # wall / floor line
SOLE_Y = 578.0       # foot sole contact depth
LEG_X0, LEG_X1 = 250.0, 274.0   # chair front leg faces
TOE_TIP_LX = 216.0
FX_HIT = LEG_X0 - TOE_TIP_LX     # foot anchor x at contact
FX_BACK = FX_HIT - 118.0
T_IMP = 1.5                      # gait time of impact

# skin palette
SK_MID = C(0.80, 0.56, 0.43)
SK_SH = C(0.40, 0.22, 0.20)
SK_HI = C(0.98, 0.80, 0.64)
SK_SSS = C(0.80, 0.34, 0.30)
WOOD_D = C(0.20, 0.11, 0.065)
WOOD_M = C(0.40, 0.24, 0.13)
WOOD_L = C(0.62, 0.40, 0.22)


def gait(g):
    """Foot pose for gait time g (g=0 is the first frame; g=T_IMP impact)."""
    g0 = -0.75
    if g <= g0:
        s = 0.0
    else:
        s = min((g - g0) / (T_IMP - g0), 1.0)
    f = s ** 1.65
    fx = FX_BACK + (FX_HIT - FX_BACK) * f
    lift = 15.0 * np.sin(np.pi * s) ** 1.3 if 0 < s < 1 else 0.0
    pitch = -0.07 * np.sin(np.pi * s) if 0 < s < 1 else 0.0
    squash = 0.0
    if g > T_IMP:
        dt = g - T_IMP
        fx = FX_HIT - 7.0 * (1 - np.exp(-dt * 30)) - 16.0 * sm(0.08, 0.7, dt)
        lift = 20.0 * sm(0.04, 0.32, dt) * (1 - 0.55 * sm(0.9, 2.6, dt))
        pitch = -0.10 * sm(0.03, 0.3, dt) * (1 - 0.6 * sm(1.0, 2.6, dt))
        squash = np.exp(-dt * 40) * 1.0
        # pain tremble
        lift += 1.2 * np.sin(dt * 47) * np.exp(-dt * 0.8) * (dt > 0.1)
    return dict(fx=fx, lift=lift, pitch=pitch, squash=squash)


def foot_local_sdfs(lx, ly, squash):
    """Return SDF layers in foot-local coords (ly negative = up)."""
    # far toes (big toe + middle toes, behind the little toe)
    big = cone(lx, ly, 176, -31, 14, 208, -32, 12)
    big = smin(big, cone(lx, ly, 176, -25, 12, 204, -24, 10), 3)
    # foot body
    heel = circ(lx, ly, 36, -30, 30)
    sole = cone(lx, ly, 36, -18, 18, 178, -15, 15)
    dors = cone(lx, ly, 58, -74, 35, 172, -30, 17)
    leg = cone(lx, ly, 56, -84, 33, 48, -520, 40)
    mall = circ(lx, ly, 62, -92, 12)
    body = smin(heel, sole, 10)
    body = smin(body, dors, 18)
    body = smin(body, leg, 14)
    body = smin(body, mall, 6)
    fourth = cone(lx, ly, 178, -21, 11, 203, -20, 9.5)
    body = smin(body, fourth, 5)
    # little toe (front, lateral)
    tip = TOE_TIP_LX - 11 - 4 * squash
    little = cone(lx, ly, 184, -13, 12.5, tip, -11, 10.5 + 1.5 * squash)
    return big, body, little, fourth


def shade_layer(d, base, light_dir=(-0.55, -0.7), roundness=14.0, sss=0.35):
    gy, gx = np.gradient(d)
    n = np.sqrt(gx * gx + gy * gy) + 1e-6
    gx, gy = gx / n, gy / n
    h = np.sqrt(clamp01(-d / roundness))
    nz = h
    nxy = np.sqrt(clamp01(1 - nz * nz))
    nx, ny = gx * nxy, gy * nxy
    L = np.array([light_dir[0], light_dir[1], 0.55]); L = L / np.linalg.norm(L)
    diff = clamp01(nx * L[0] + ny * L[1] + nz * L[2])
    col = mix(SK_SH, base, smooth(0.0, 0.55, diff))
    col = mix(col, SK_HI, smooth(0.72, 1.0, diff) * 0.55)
    rim = smooth(-4.0, 0.0, d) * clamp01(gx * 0.8 + 0.3)
    col = mix(col, SK_SSS, rim * sss)
    return col


def render_external(cam, g, fx=None, impact_dt=None, pain=0.0, ripple=None, t=0.0, heal=0.0):
    """Render the room. g=gait time (also drives ambient motion for a seamless loop)."""
    X, Y = cam.grid()
    if ripple is not None:  # shockwave displacement around impact point
        px, py, rdt, amp = ripple
        dx, dy = X - px, Y - py
        r = np.sqrt(dx * dx + dy * dy) + 1e-3
        front = 260 * rdt
        w = np.exp(-((r - front) / 26) ** 2) * amp * np.exp(-rdt * 3.0)
        disp = np.sin((r - front) * 0.22) * w
        X = X + dx / r * disp
        Y = Y + dy / r * disp
    st = gait(g)
    if impact_dt is not None and impact_dt >= 0:
        pass
    leg_vib = 0.0
    if impact_dt is not None and 0 <= impact_dt < 1.2:
        leg_vib = 2.2 * np.sin(impact_dt * 70) * np.exp(-impact_dt * 5)

    img = np.zeros((H, W, 3), F32)
    # ---------------- wall
    lamp = np.exp(-(((X - 20) / 260) ** 2 + ((Y - 120) / 330) ** 2))
    wall = mix(C(0.055, 0.05, 0.058), C(0.30, 0.195, 0.13), lamp * 0.9)
    pl = fbm(X * 0.035, Y * 0.035, 3, 5)
    wall = wall * (0.88 + 0.22 * pl)[..., None]
    # wainscot panel lines
    panel = (np.abs(((X + 30) % 150) - 75) > 73.5) & (Y > 300)
    wall = np.where(panel[..., None], wall * 0.72, wall)
    rail = smooth(1.5, 0.0, np.abs(Y - 300))
    wall = mix(wall, wall * 1.6 + 0.03, rail)
    img[:] = wall
    # baseboard
    bb = (Y > FLOOR_Y - 24) & (Y <= FLOOR_Y)
    bbc = mix(C(0.13, 0.085, 0.06), C(0.26, 0.17, 0.11), lamp * 0.8)
    bbc = np.where((np.abs(Y - (FLOOR_Y - 23)) < 1.2)[..., None], bbc * 1.7, bbc)
    img = np.where(bb[..., None], bbc, img)
    # ---------------- floor
    fl = Y > FLOOR_Y
    dep = 2600.0 / (Y - FLOOR_Y + 9.0)            # depth
    fxw = (X - 180) * dep / 120.0                  # floor-space x
    plank = np.floor(dep / 11.0)
    pf = (dep / 11.0) - plank
    ph = hash1(plank.astype(np.int64), 3)
    grain = fbm(fxw * 0.012 + ph * 40, dep * 0.25, 3, 9)
    wood = mix(C(0.17, 0.095, 0.055), C(0.42, 0.25, 0.135), clamp01(0.35 + 0.5 * ph + 0.5 * (grain - 0.5)))
    wood = wood * (0.85 + 0.3 * vnoise(fxw * 0.05, plank * 3.1, 2))[..., None]
    seam = smooth(0.09 * (1 + dep / 60), 0.0, np.minimum(pf, 1 - pf))
    jx = ((fxw + ph * 500) % 420)
    seam = np.maximum(seam, smooth(1.4 * (1 + dep / 150), 0.0, np.minimum(jx, 420 - jx)) * 0.8)
    wood = wood * (1 - 0.65 * seam)[..., None]
    sheen = np.exp(-(((X - 60) / 230) ** 2 + ((Y - 600) / 150) ** 2)) * 0.25 + lamp * 0.25
    wood = wood * (0.55 + sheen)[..., None] + C(0.10, 0.06, 0.03) * sheen[..., None]
    far = smooth(FLOOR_Y + 60, FLOOR_Y, Y)
    wood = wood * (1 - 0.55 * far)[..., None]
    img = np.where(fl[..., None], wood, img)

    # ---------------- chair (behind foot)
    vib = leg_vib
    # back leg
    bl = (np.abs(X - 340) < 7.5) & (Y > 228) & (Y < 506)
    blc = mix(C(0.10, 0.06, 0.04), C(0.22, 0.13, 0.075), smooth(334, 345, X))
    img = np.where(bl[..., None], blc, img)
    # floor contact shadows
    sh = np.exp(-(((X - 340) / 22) ** 2 + ((Y - 507) / 4) ** 2)) * 0.6
    sh += np.exp(-(((X - 262 - vib) / 34) ** 2 + ((Y - 584) / 6) ** 2)) * 0.75
    img = img * (1 - sh)[..., None]
    # stretcher between legs
    st_m = (Y > 412) & (Y < 421) & (X > LEG_X1 + vib - 2) & (X < 336)
    stc = mix(C(0.18, 0.10, 0.06), C(0.36, 0.22, 0.12), smooth(421, 412, Y))
    img = np.where(st_m[..., None], stc, img)
    # seat slab + apron
    seat = (Y > 210) & (Y < 236) & (X > 232 + vib * 0.3)
    sg = fbm(X * 0.02, Y * 0.3, 2, 21)
    seatc = mix(WOOD_D, WOOD_M, clamp01(0.3 + 0.7 * sg))
    seatc = np.where((Y < 214)[..., None], WOOD_L * 1.05, seatc)          # top edge highlight
    seatc = np.where((Y > 228)[..., None], seatc * 0.6, seatc)            # apron shadow
    seatc = np.where((np.abs(X - 233 - vib * 0.3) < 1.5)[..., None], WOOD_L * 0.9, seatc)
    img = np.where(seat[..., None], seatc, img)
    # front leg (square, slight taper)
    hw = 12.0 - 1.5 * clamp01((Y - 236) / 346)
    lx0 = LEG_X0 + vib + (12.0 - hw)
    lx1 = lx0 + 2 * hw
    leg = (X >= lx0) & (X < lx1) & (Y > 236) & (Y < 584)
    u = (X - lx0) / (2 * hw)
    lg = fbm(X * 0.15, Y * 0.012, 3, 33)
    legc = mix(WOOD_D, WOOD_M, clamp01(0.25 + 0.8 * lg))
    legc = mix(legc, WOOD_L, smooth(0.0, 0.22, u) * smooth(0.36, 0.22, u) * 0.85 * (0.5 + lamp))
    legc = legc * (1 - 0.55 * smooth(0.6, 1.0, u))[..., None]
    legc = np.where((u < 0.06)[..., None], WOOD_L * 1.1, legc)
    legc = np.where((Y > 574)[..., None], C(0.07, 0.05, 0.045), legc)  # felt pad
    # impact heat at contact point
    if impact_dt is not None and 0 <= impact_dt < 1.0:
        hot = np.exp(-(((X - lx0) / 6) ** 2 + ((Y - 562) / 10) ** 2)) * np.exp(-impact_dt * 4)
        legc = legc + hot[..., None] * C(1.0, 0.6, 0.25)
    img = np.where(leg[..., None], legc, img)

    # ---------------- foot
    fxv = st['fx'] if fx is None else fx
    lift = st['lift']; pitch = st['pitch']
    ax, ay = fxv + 168, SOLE_Y - lift  # rotate about ball of foot
    c, s = np.cos(-pitch), np.sin(-pitch)
    rx, ry = X - ax, Y - ay
    lx = rx * c - ry * s + 168
    ly = rx * s + ry * c
    # cast shadow on floor
    shw = np.exp(-(((X - (fxv + 110)) / 115) ** 2 + ((Y - (SOLE_Y + 4)) / (7 + lift * 0.3)) ** 2))
    img = img * (1 - 0.6 * shw * (1 - lift / 45))[..., None]
    big, body, little, fourth = foot_local_sdfs(lx, ly, st['squash'])
    breath = 0.0
    # far toes (darker)
    m = big < 0
    if m.any():
        col = shade_layer(big, SK_MID * 0.72, roundness=9) * 0.82
        col = mix(col, SK_SH * 0.5, smooth(-1.4, 0.0, big))
        img = np.where(m[..., None], col, img)
    # body + leg
    m = body < 0
    col = shade_layer(body, SK_MID, roundness=22)
    # 4th toe crease
    col = mix(col, SK_SH * 0.8, smooth(1.6, 0.0, np.abs(fourth)) * (lx > 158) * 0.65)
    # skin micro texture (visible on close zoom)
    tex = fbm(X * 0.9, Y * 0.9, 2, 77) - 0.5
    tex2 = np.sin((X + Y * 0.3) * 4.0 + vnoise(X * 0.6, Y * 0.6, 4) * 6) * 0.5
    zf = clamp01((cam.zoom - 2.5) / 6)
    col = col * (1 + (tex * 0.12 + tex2 * 0.05 * zf))[..., None]
    # jeans
    jeans = ly < -168
    den = mix(C(0.07, 0.09, 0.15), C(0.17, 0.22, 0.33), clamp01(0.4 + 0.6 * (fbm((lx + ly) * 0.25, (lx - ly) * 0.05, 2, 8))))
    den = den * (0.6 + 0.6 * smooth(90, 20, lx))[..., None]
    cuff = (ly < -168) & (ly > -196)
    den = np.where(cuff[..., None], den * 1.35 + 0.02, den)
    den = np.where((np.abs(ly + 168) < 1.3)[..., None], C(0.05, 0.06, 0.1), den)
    col = np.where(jeans[..., None], den, col)
    col = mix(col, SK_SH * 0.45, smooth(-1.3, 0.0, body))  # pixel outline
    img = np.where(m[..., None], col, img)
    # little toe
    m = little < 0
    lt = shade_layer(little, SK_MID * 1.02, roundness=9, sss=0.5)
    redness = clamp01(pain)
    lt = mix(lt, C(0.92, 0.30, 0.28), redness * 0.55 * smooth(-12, -1, little))
    lt = lt * (1 + tex * 0.1)[..., None]
    # toenail
    nd = np.sqrt(((lx - (TOE_TIP_LX - 15)) / 7.5) ** 2 + ((ly + 20.5) / 3.6) ** 2)
    nail = nd < 1
    nc = mix(C(0.95, 0.80, 0.74), C(1.0, 0.93, 0.88), smooth(0.9, 0.2, nd))
    lt = np.where(nail[..., None], nc, lt)
    lt = mix(lt, SK_SH * 0.4, smooth(-1.3, 0.0, little))
    img = np.where(m[..., None], lt, img)

    # pain throb glow around toe (additive)
    toe_cx, toe_cy = fxv + 196, SOLE_Y - lift - 13
    if pain > 0:
        throb = 0.6 + 0.4 * np.sin(t * 10.5) ** 2
        gl = np.exp(-(((X - toe_cx) ** 2 + (Y - toe_cy) ** 2) / (2 * 16 ** 2)))
        img = img + gl[..., None] * C(1.0, 0.25, 0.12) * (pain * 0.55 * throb)

    # floating dust in lamp light (function of g -> loops seamlessly)
    out = img
    return out, dict(toe=(toe_cx, toe_cy), fx=fxv, lift=lift, X=X, Y=Y)


def dust(buf, cam, g, n=26):
    rng = np.random.RandomState(4)
    for i in range(n):
        x0 = rng.uniform(-40, 420); y0 = rng.uniform(150, 560)
        sp = rng.uniform(4, 10); ph = rng.uniform(0, 6.28)
        x = x0 + np.sin(g * 0.35 + ph) * 14 + g * sp * 0.6
        y = y0 + np.cos(g * 0.27 + ph) * 10 - g * sp * 0.4
        sx, sy = cam.to_screen(x, y)
        a = 0.10 + 0.08 * np.sin(g * 1.3 + ph)
        glow(buf, sx, sy, 0.9 * cam.zoom ** 0.3, C(1.0, 0.8, 0.55), a)
