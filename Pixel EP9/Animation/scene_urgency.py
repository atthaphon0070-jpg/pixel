"""SCENE 07 — MEDICAL URGENCY (Wow moment 05: from cells back to the body).
SCENE 08 — SEAMLESS LOOP (texture match-cut back to the opening forest frame).
"""
import numpy as np
from biopixel.core import *
from biopixel.anatomy import *
from biopixel.cells import *
from biopixel.molecules import antibody, sphere
from biopixel.tissue import render_section, draw_venom, C_VEN
import scene_spread, scene_strike, scene_venom
from scene_cells import PLA2_SHAPE
from scene_vessel import SVMP_SHAPE

T7 = 44.6
TEND = 57.6
C_PLA2 = col('e2a23a'); C_SVMP = col('e8913a')


def lying_pose(t, swell=None, bruise=None):
    sw = ease(seg(t, 47.4, 49.6)) if swell is None else swell
    br = ease(seg(t, 47.8, 49.8)) * 0.9 if bruise is None else bruise
    return LegPose((0.0, 0.0), -0.93, 0.0, swell=sw, bruise=br, marks=True)


BITE7 = lying_pose(50.0).bite_point()


def floor_topdown(cam, t):
    X, Y = cam.world_grid()
    n = fbm(X * 0.01, Y * 0.01, 4, 401)
    f1, f2, cid, _, _ = voronoi(X / 13.0 + 0.4 * fbm(X * 0.05, Y * 0.05, 2, 9), Y / 10.0, 402)
    soil = mix(col('2b1f15'), col('5a4329'), n)
    leaf = (cid > 0.5) & (f1 < 0.30 + 0.25 * vnoise(X * 0.2, Y * 0.2, 7))
    lc = mix(col('3a2814'), col('6e5430'), cid)
    soil = np.where(leaf[..., None], lc * (0.75 + 0.4 * (1 - f1))[..., None], soil)
    h = n * 8 + leaf * (0.45 - f1) * 10
    img = shade(h * cam.zoom, soil, strength=0.5, amb=0.35, wrap=0.4, spec=0.05)
    gr = fbm(X * 0.03, Y * 0.03, 3, 405) * (fbm(X * 0.004, Y * 0.004, 2, 406) > 0.55)
    img = mix(img, col('3a5a26'), smoothstep(0.55, 0.7, gr) * 0.7)
    return img


def glove(img, cam, t, arrive):
    if arrive <= 0:
        return img
    pose = lying_pose(t)
    base = pose.A + pose.u * 330 + pose.n * 80
    base = base + pose.n * 260 * (1 - ease_out(arrive, 3))
    d = -pose.n; side = pose.u
    beads = []; rads = []
    for k in range(5):  # palm
        p = base + d * (k * 8) + side * ((k % 2) * 8 - 4)
        beads.append(p); rads.append(22)
    for f in range(4):  # fingers wrap gently over the shin, away from the bite
        off = (f - 1.5) * 15
        for k in range(7):
            beads.append(base + d * (32 + k * 8) + side * (off + k * 0.8)); rads.append(8.5 - k * 0.5)
    for k in range(5):  # thumb
        beads.append(base + d * (6 + k * 7) + side * (-30 - k * 5)); rads.append(8.5)
    for k in range(6):  # forearm sleeve entering from frame edge
        beads.append(base - d * (34 + k * 40) + side * (k * 4)); rads.append(30 + k * 2)
    pts = np.array([cam.to_screen(*b) for b in beads]); r = np.array(rads) * cam.zoom
    img = protein_blob(img, pts[-6:], r[-6:], col('1d2638'), alpha=1.0, rim_col=col('45536a'))
    img = protein_blob(img, pts[:-6], r[:-6], col('7d9cc4'), alpha=1.0, rim_col=col('dbe8f7'))
    return img


def exterior(t, cam, clinical=False):
    pose = lying_pose(t)
    if clinical:
        X, Y = cam.world_grid()
        folds = 0.5 + 0.5 * np.sin((X * 0.7 + Y * 0.3) / 40 + 2 * fbm(X * 0.004, Y * 0.004, 3, 411))
        sheet = mix(col('b9cfd2'), col('eef4f2'), folds)
        img = shade(folds * 18 * cam.zoom, sheet, strength=0.4, amb=0.45, wrap=0.5, spec=0.06)
        img = img * col('c8f0ee')[None, None]
    else:
        img = floor_topdown(cam, t)
    X, Y = cam.world_grid()
    # soft shadow under the leg
    sh_pose = LegPose(pose.A + np.array([26, 30]), pose.theta, pose.pitch, swell=pose.swell)
    ins, *_ = leg_fields(X, Y, sh_pose)
    img = img * (1 - 0.45 * blur(ins.astype(float), 8 * cam.zoom ** 0.5))[..., None]
    img = render_leg(img, cam, pose, t, rim_k=0.25)
    if clinical:
        # blanket over the foot (shoe removed / covered); bite site left visible for monitoring
        rx = X - pose.A[0]; ry = Y - pose.A[1]
        al = rx * pose.u[0] + ry * pose.u[1]
        cover = al < 30 + 8 * np.sin((rx * pose.n[0] + ry * pose.n[1]) / 30)
        f2 = 0.5 + 0.5 * np.sin((rx * pose.n[0] + ry * pose.n[1]) / 22 + al / 60)
        bl = shade((f2 * 20 + np.clip(al - 30, -60, 0) * -0.2) * cam.zoom, np.broadcast_to(col('d9ecee'), img.shape),
                   strength=0.5, amb=0.45, wrap=0.5)
        img = np.where(cover[..., None], bl * col('d0f2f0'), img)
    else:
        img = render_shoe(img, cam, pose)
    return img


def iv_overlay(img, t):
    # antivenom infusion: bag + drip chamber + line (artistic, no brand), monitor glow out of focus
    u = t - 49.8; bx = 292
    bag = ((XX - bx) / 44) ** 2 + ((YY - 78) / 66) ** 4 < 1
    img = over(img, col('e8f6f6'), bag * 0.55)
    img = over(img, col('c9eef0'), (bag & (YY > 46)) * 0.4)
    img = np.where((bag & (np.abs(XX - bx) < 28) & (np.abs(YY - 84) < 8))[..., None], col('ffffff') * 0.92, img)
    ch = (np.abs(XX - bx) < 7) & (YY > 146) & (YY < 178)
    img = over(img, col('e6fafa'), ch * 0.6)
    dy = np.mod(u * 1.6, 1.0)
    img = splat(img, [(bx, 152 + dy * 20)], col('bff3ff'), 2.2, 0.9)
    tube = np.abs(XX - (bx - (YY - 178) * 0.5 - 16 * np.sin((YY - 178) / 90))) < 1.6
    tube &= (YY > 178) & (YY < 430)
    img = over(img, col('e0f4f4'), tube * 0.7)
    return img


rng = np.random.default_rng(91)
TOX = [(rng.uniform(30, 330), rng.uniform(80, 560), rng.uniform(0, 6.28), int(rng.uniform(0, 2))) for _ in range(9)]
AB_T = np.linspace(52.2, 54.0, 9) + rng.uniform(-0.2, 0.2, 9)
AB_FROM = [(rng.uniform(-80, 440), rng.choice([-90, 730])) for _ in range(9)]
FIB_MATCH = [(40 + 22 * i + rng.uniform(-6, 6), 700.0, -np.pi / 2 + rng.normal(0, 0.12), rng.uniform(380, 640), rng.uniform(3, 9),
              rng.uniform(2, 4), rng.uniform(0, 6.28), rng.uniform(0.7, 1.1)) for i in range(16)]


def antibody_view(t, zoom=1.0):
    u = t - 51.8
    img = mix(col('041a1e'), col('0d343a'), clamp01(YY / H))
    # existing tissue damage remains in the background (antivenom does not repair it)
    cam = Cam(180 + u * 6, 320, 0.55 * zoom)
    dmg = lambda al: 0.8 * smoothstep(300, 80, np.abs(al - 400))
    bg, m = muscle_fibre(np.zeros_like(img), cam, np.array([-300.0, 760.0]), np.array([1.0, -0.15]), 90, t, damage=dmg)
    img = over(img, blur(bg, 3) * 0.6, blur(m.astype(float), 3) * 0.6)
    # organic fibres that later match-cut into grass blades
    fc = Cam(180, 320 + u * 4, 1.0 * zoom)
    img = draw_fibres(img, fc, FIB_MATCH, t, alpha=0.55, blur_s=2.0, color=col('2f6a4e'))
    for i, (x, y, rot, kind) in enumerate(TOX):
        tb = AB_T[i]
        x = x + 12 * np.sin(t * 0.7 + i); y = y + 10 * np.cos(t * 0.6 + i)
        bound = clamp01((t - tb) / 0.3)
        c = mix(C_PLA2 if kind == 0 else C_SVMP, col('6d7f80'), 0.6 * bound)
        shp = PLA2_SHAPE if kind == 0 else SVMP_SHAPE
        sx, sy = (x - 180) * zoom + W / 2, (y - 320) * zoom + H / 2
        img = draw_protein(img, sx, sy, 16 * zoom, shp, c, rot=rot + t * 0.3 * (1 - bound))
        # antibody approaches and binds via a Fab arm
        q = ease_io(clamp01((t - (tb - 1.1)) / 1.1))
        if q > 0:
            fx, fy = AB_FROM[i]
            ang = np.arctan2(y - fy, x - fx)
            tgt = np.array([x, y]) - np.array([np.cos(ang), np.sin(ang)]) * 44
            ax, ay = lerp(np.array([fx, fy]), tgt, q)
            img = antibody(img, (ax - 180) * zoom + W / 2, (ay - 320) * zoom + H / 2, 34 * zoom, ang + np.pi / 2 + np.pi,
                           alpha=0.95)
            if bound > 0:
                g = np.zeros_like(img)
                g = splat(g, [(sx, sy)], col('9fe6ff'), 26 * zoom, 0.5 * bound * (1 - clamp01((t - tb - 0.3) / 0.6)))
                img = img + blur(g, 6)
    return vignette(img, 0.5)


def render_s7(t):
    # --- reverse zoom: inflamed microscopic tissue -> cross-section -> skin surface -> whole leg
    if t < 45.35:
        q = ease_in(seg(t, T7, 45.35), 2)
        c0 = Cam(170, 390, 1.12 * np.exp(np.log(0.3) * q), rot=-0.04)
        img = scene_spread.render_s6(t, cam=c0)
        img = zoom_blur(img, (W / 2, H / 2), 0.2 * q)
        if t > 45.05:
            sec = section_rev(t)
            img = over(img, sec, ease(seg(t, 45.05, 45.35)))
        return img
    if t < 46.95:
        img = section_rev(t)
        if t > 46.75:
            ex = exterior(t, cam_ext(t))
            img = over(img, ex, ease(seg(t, 46.75, 46.95)))
        return img
    if t < 49.8:
        img = exterior(t, cam_ext(t))
        img = glove(img, cam_ext(t), t, seg(t, 48.1, 48.9))
        return vignette(img, 0.45)
    if t < 51.8:
        cam = Cam(BITE7[0] - 60, BITE7[1] - 20, 0.85 + 0.05 * seg(t, 49.8, 51.8))
        img = exterior(t, cam, clinical=True)
        img = iv_overlay(img, t)
        if t < 50.05:
            prev = vignette(glove(exterior(t, cam_ext(t)), cam_ext(t), t, 1.0), 0.45)
            img = over(prev, img, ease(seg(t, 49.8, 50.05)))
        if t > 51.6:
            img = over(img, antibody_view(t), ease(seg(t, 51.6, 51.8)))
        return vignette(img, 0.4)
    return antibody_view(t)


def section_rev(t):
    q = ease_out(seg(t, 45.05, 46.2), 2)
    z = np.exp(lerp(np.log(7.0), 0.0, q))
    cx = lerp(30, 0, q); cy = lerp(180, 165, q)
    q2 = ease_io(seg(t, 46.15, 46.85))
    cy = lerp(cy, -430, q2); z = z * lerp(1.0, 1.25, q2)
    cam = Cam(cx, cy, z)
    sw = 1.0
    img = render_section(cam, t, 'surface', swell=sw, inflame=1.0)
    img = draw_venom(img, cam, scene_venom.PLUME, 9.0, strength=0.6)
    return vignette(img, 0.5)


def cam_ext(t):
    q = ease_out(seg(t, 46.75, 47.9), 2.5)
    z = np.exp(lerp(np.log(45.0), np.log(0.95), q))
    cx = lerp(BITE7[0], BITE7[0] - 90, q); cy = lerp(BITE7[1], BITE7[1] - 120, q)
    q2 = ease_io(seg(t, 47.9, 49.8))
    z = z * (1 + 0.15 * q2); cx = lerp(cx, BITE7[0] - 50, q2); cy = lerp(cy, BITE7[1] - 70, q2)
    return Cam(cx, cy, z)


def render_s8(t):
    """Match cut: vertical organic fibres -> grass blades; restore the exact opening composition."""
    tl = t - TEND  # forest-local time, reaches 0 exactly at the loop point
    forest = scene_strike.render_forest_frame(tl, extra_dof=0.0)
    if t >= 55.6:
        return forest
    q = seg(t, 55.0, 55.6)
    ab = antibody_view(t, zoom=1.0 - 0.35 * ease_in(q, 2))
    X, Y = XX, YY
    n = fbm(X * 0.02, Y * 0.01, 3, 501)
    mask = smoothstep(1.0 - ease(q) * 1.3, 1.15 - ease(q) * 1.3, n + (1 - Y / H) * 0.15)
    img = over(ab, forest, mask)
    return zoom_blur(img, (W / 2, H * 0.6), 0.12 * np.sin(np.pi * q))
