"""Shot director: maps every frame time to camera, scene, transition and FX.
Produces the native 360x640 pixel-art frame (no text overlays)."""
import numpy as np
from PIL import Image, ImageDraw
from common import (clamp, sstep, ease_io, ease_out, ease_in, lerp, keyframes, pulse, blur, bayer,
                    vignette, posterize)
from timeline import PW, PH, IMPACT_T, EXTRACT_T
import hand3d as H
import shots_macro as SM
import micro as M

VIG = vignette(PH, PW, 0.42)

# --------------------------------------------------------------- micro camera path
MKEYS = [
    (3.55, (262, 70, 4.6, 0.25)),
    (4.0, (255, 105, 2.4, 0.15)),
    (5.6, (300, 235, 1.7, 0.05)),
    (6.2, (300, 255, 1.6, 0.05)),
    (7.4, (262, 420, 0.62, 0.0)),
    (8.2, (262, 420, 0.62, 0.0)),
    (9.2, (248, 150, 1.45, -0.28)),
    (10.2, (262, 140, 1.5, -0.32)),
    (11.2, (318, 225, 1.95, -0.08)),
    (12.0, (312, 195, 2.1, 0.0)),
    (12.4, (318, 150, 2.3, 0.0)),
    (13.3, (330, 175, 2.2, 0.05)),
    (13.75, (520, 640, 1.3, 0.1)),        # whip pan following the nerve signal
    (14.4, (300, 600, 0.5, 0.0)),
    (15.2, (300, 600, 0.5, 0.0)),
    (15.9, (300, 215, 1.8, 0.0)),
    (17.0, (320, 260, 1.5, 0.0)),
    (18.0, (330, 560, 1.0, 0.0)),
    (18.8, (80, 696, 2.0, 0.0)),          # track the first neutrophil rolling in
    (20.3, (290, 690, 2.0, 0.0)),
    (21.6, (420, 672, 1.6, 0.0)),
    (22.3, (450, 660, 2.0, 0.0)),
    (23.4, (452, 632, 2.0, 0.0)),
    (23.8, (300, 150, 2.2, 0.0)),         # whip up to the macrophage
    (24.9, (288, 138, 2.35, 0.0)),
    (25.4, (250, 62, 2.3, 0.0)),
    (26.6, (240, 72, 2.2, 0.0)),
    (27.8, (300, 250, 0.9, -0.15)),
    (29.0, (300, 270, 0.85, 0.12)),
    (31.6, (290, 260, 0.8, 0.0)),
    (32.4, (345, 320, 1.7, 0.55)),        # low-angle scale contrast at the tip
    (34.6, (330, 300, 1.5, 0.45)),
    (35.6, (240, 90, 1.8, 0.05)),
    (38.0, (235, 80, 2.1, 0.0)),
    (40.9, (240, 115, 1.25, 0.0)),
    (41.75, (232, 95, 1.0, 0.0)),
    (45.6, (205, 30, 3.4, 0.0)),
    (46.4, (240, 150, 1.4, 0.0)),
    (50.0, (250, 165, 1.15, 0.0)),
    (53.5, (240, 120, 1.55, 0.0)),
    (54.5, (245, 170, 0.72, 0.0)),
    (55.4, (215, 30, 0.40, 0.0)),
]
WHIPS = [(13.3, 13.75), (23.4, 23.8)]
_seg_ease = {13.75: ease_in, 23.8: ease_in}


def mcam(t):
    # find segment for custom whip easing (fast, accelerating)
    v = None
    for (a, b) in WHIPS:
        if a <= t <= b:
            ka = keyframes(a, MKEYS)
            kb = keyframes(b, MKEYS)
            u = float(ease_io(clamp((t - a) / (b - a))))
            v = ka * (1 - u) + kb * u
    if v is None:
        v = keyframes(t, MKEYS)
    return M.MCam(v[0], v[1], v[2], v[3])


def whip_amount(t):
    for (a, b) in WHIPS:
        if a - 0.02 <= t <= b + 0.02:
            u = (t - a) / (b - a)
            return float(np.sin(np.pi * clamp(u)))
    return 0.0


def micro_frame(t, shake=(0, 0)):
    cam = mcam(t)
    img = M.draw_micro(cam, t, shake)
    img = M.dust_layer(img, cam, t)
    w = whip_amount(t)
    if w > 0.05:
        dt = 1 / 30.0
        c0, c1 = mcam(t - dt), mcam(t + dt)
        vel = (c1.w2s(c0.c) - c1.w2s(c1.c))  # screen-space motion
        n = 7
        acc = np.zeros_like(img)
        for k in range(n):
            sh = vel * (k / (n - 1) - 0.5) * 1.6 * w
            acc += np.roll(np.roll(img, int(sh[1]), 0), int(sh[0]), 1)
        img = acc / n
    return img, cam


# --------------------------------------------------------------- impact FX
RNG = np.random.default_rng(11)
CHIPS = [(RNG.uniform(0, 2 * np.pi), RNG.uniform(60, 230), RNG.uniform(0, 1), RNG.integers(1, 3)) for _ in range(46)]


def impact_fx(img, center, t):
    out = img.copy()
    u = t - IMPACT_T
    if u < 0 or u > 0.8:
        return out
    cx, cy = center
    ys, xs = np.mgrid[0:PH, 0:PW]
    rr = np.hypot(xs - cx, ys - cy)
    fl = pulse(t, IMPACT_T, 0.10)
    out += (np.exp(-(rr / 46.0) ** 2) * fl * 0.9)[..., None] * np.array([1.0, 0.95, 0.8])
    ring = np.exp(-((rr - u * 420) / 6.0) ** 2) * max(0, 1 - u / 0.35) * 0.5
    out += ring[..., None] * np.array([1.0, 0.85, 0.6])
    for (a, sp, kind, sz) in CHIPS:
        x = cx + np.cos(a) * sp * u
        y = cy + np.sin(a) * sp * u + 260 * u * u
        if 0 <= x < PW - 2 and 0 <= y < PH - 2 and u < 0.6:
            col = np.array([0.85, 0.62, 0.32]) if kind < 0.6 else np.array([1.0, 0.95, 0.7])
            out[int(y):int(y) + sz, int(x):int(x) + sz] = col * (1 - u / 0.6) + out[int(y):int(y) + sz, int(x):int(x) + sz] * (u / 0.6)
    return out


def iris(outer, inner, center, radius):
    """Anatomical cutaway: inner world revealed inside a ring of skin layers."""
    ys, xs = np.mgrid[0:PH, 0:PW]
    rr = np.hypot(xs - center[0], ys - center[1])
    out = outer.copy()
    m = rr < radius
    out[m] = inner[m]
    for (w0, w1, col) in ((0, 3, (0.98, 0.86, 0.72)), (3, 6, (0.94, 0.55, 0.50)), (6, 9, (0.55, 0.18, 0.28))):
        ring = (rr >= radius + w0) & (rr < radius + w1)
        out[ring] = col
    return out


# --------------------------------------------------------------- hand shots
def accident_frame(t):
    pose = SM.accident_pose(t)
    sc = H.HandScene(pose, SM.TABLE_SPL)
    if t < 3.0:
        cam = SM.accident_cam(t, pose)
        e = 0.0
    else:
        cam, e = SM.crash_cam(t, pose, sc)
    # directional camera shake after the impact (pixels, along the hit direction)
    u = t - IMPACT_T
    shake = (0.0, 0.0)
    dist = 0.0
    if 0 <= u < 1.2:
        amp = 11 * np.exp(-u * 5.0)
        shake = (amp * np.sin(u * 70) * 0.45, amp * np.sin(u * 55 + 1))
        dist = 0.32 * pulse(t, IMPACT_T, 0.18)
    img, _, _ = H.render(cam, sc, PW, PH, t, shake=shake, distort=dist)
    if 1.3 < t < 2.4:
        cpt, _ = H.project(cam, sc.spl[1] if pose.splinter == 'table' else SM.entry_point(sc), PW, PH)
        img = impact_fx(img, (cpt[0][0] - shake[0], cpt[0][1] - shake[1]), t)
    return img, cam, sc, e


def extraction_frame(t):
    pose = SM.extraction_pose(t)
    sc = H.HandScene(pose, SM.TABLE_SPL)
    tw = SM.tweezer_state(t, sc)
    if tw is not None:
        pose.tweezers = tw
        sc = H.HandScene(pose, SM.TABLE_SPL)
    cam, E = SM.extraction_cam(t)
    u = t - EXTRACT_T
    shake = (0, 0)
    if 0 <= u < 0.5:
        a = 4 * np.exp(-u * 8)
        shake = (a * np.sin(u * 60), a * np.cos(u * 47))
    img, _, _ = H.render(cam, sc, PW, PH, t, shake=shake)
    # cleaning: gentle water stream + bubbles over the fingertip
    if 41.8 < t < 44.7:
        img = water_fx(img, cam, E, t)
    if 0 <= u < 0.35:
        q, _ = H.project(cam, E, PW, PH)
        ys, xs = np.mgrid[0:PH, 0:PW]
        rr = np.hypot(xs - q[0][0], ys - q[0][1])
        img = img + (np.exp(-(rr / 30) ** 2) * 0.35 * (1 - u / 0.35))[..., None] * np.array([1, 0.95, 0.8])
    return img, cam, sc, E


def water_fx(img, cam, E, t):
    q, _ = H.project(cam, E + np.array([0, 6, 0]), PW, PH)
    cx, cy = q[0]
    a = float(sstep(41.8, 42.2, t) * (1 - sstep(44.2, 44.7, t)))
    ys, xs = np.mgrid[0:PH, 0:PW]
    w = 34 + 6 * np.sin(ys * 0.05 + t * 8)
    band = (np.abs(xs - cx - (ys - cy) * 0.12) < w) & (ys < cy + 30)
    flow = (np.sin(ys * 0.22 - t * 40 + xs * 0.1) * 0.5 + 0.5) ** 4
    out = img.copy()
    k = band * (0.22 + 0.35 * flow) * a
    out = out * (1 - k[..., None] * 0.5) + np.array([0.75, 0.92, 1.0]) * k[..., None]
    # splash droplets and soap bubbles around the fingertip
    rng = np.random.default_rng(int(t * 30))
    for _ in range(int(18 * a)):
        ang = rng.uniform(np.pi * 0.9, np.pi * 2.1)
        rad = rng.uniform(20, 90)
        x, y = int(cx + np.cos(ang) * rad), int(cy + 20 + np.sin(ang) * rad * 0.5)
        if 1 <= x < PW - 2 and 1 <= y < PH - 2:
            out[y - 1:y + 2, x - 1:x + 2] = out[y - 1:y + 2, x - 1:x + 2] * 0.4 + np.array([0.85, 0.95, 1.0]) * 0.6
            out[y - 1, x - 1] = 1.0
    return np.clip(out, 0, 1)


def visible_point(origin, aim, sc):
    dirv = H.norm(aim - origin)
    p = origin.copy()
    for _ in range(200):
        dd = sc.sdf(p[None])[0]
        if dd < 0.02:
            break
        p = p + dirv * max(dd, 0.02)
    return p


def loop_frame(t):
    pose, s = SM.healed_pose(t)
    pose.redness = 0.0
    sc = H.HandScene(pose, SM.TABLE_SPL)
    cam_open = SM.accident_cam(s, pose)
    # fingertip entry point on the healed finger
    a, b, d, lat, upv, r1, r2 = sc.frames[('index', 2)]
    bl, tl = SM.SPL_LOCAL
    L = lambda v: b + d * v[0] + lat * v[1] + upv * v[2]
    # visible skin point on the front of the healed fingertip (ray-cast from the opening camera)
    E = visible_point(cam_open.pos, b + d * r2 * 0.3, sc)
    k = float(ease_io(clamp((t - 55.25) / 1.75)))
    dirv = H.norm(cam_open.pos - E)
    dist_open = np.linalg.norm(cam_open.pos - E)
    dist = dist_open * (0.04 ** (1 - k))
    pos_close = E + dirv * dist
    if t >= 57.0:
        cam = cam_open
    else:
        pos = pos_close if k < 1 else cam_open.pos
        tgt = lerp(E, cam_open.target, float(ease_in(k)))
        cam = H.Cam(pos, tgt, lerp(24.0, np.degrees(cam_open.fov), k), cam_open.roll)
    img, _, _ = H.render(cam, sc, PW, PH, t)
    return img, cam, E


# --------------------------------------------------------------- master
def frame(t):
    if t < 3.55:
        img, cam, sc, e = accident_frame(t)
    elif t < 4.0:
        ext, cam, sc, e = accident_frame(t)
        mic, _ = micro_frame(t)
        q, _ = H.project(cam, SM.entry_point(sc), PW, PH)
        u = (t - 3.55) / 0.45
        img = iris(ext, mic, q[0], 760 * float(ease_in(u)) + 4)
    elif t < 38.0:
        shake = (0, 0)
        u = t - 6.0
        if 0 <= u < 0.6:
            a = 6 * np.exp(-u * 7)
            shake = (a * np.sin(u * 60), a * np.cos(u * 45))
        img, _ = micro_frame(t, shake)
    elif t < 40.95:
        img, *_ = extraction_frame(t)
    elif t < 41.75:
        img, _ = micro_frame(t)
    elif t < 45.6:
        img, *_ = extraction_frame(t)
    elif t < 46.0:
        ext, cam, sc, E = extraction_frame(t)
        mic, _ = micro_frame(t)
        q, _ = H.project(cam, E, PW, PH)
        u = (t - 45.6) / 0.4
        img = iris(ext, mic, q[0], 760 * float(ease_in(u)) + 4)
    elif t < 55.25:
        img, _ = micro_frame(t)
    elif t < 55.75:
        ext, cam, E = loop_frame(t)
        mic, _ = micro_frame(min(t, 55.4))
        q, _ = H.project(cam, E, PW, PH)
        u = (t - 55.25) / 0.5
        img = iris(ext, mic, q[0], 760 * (1 - float(ease_out(u))))
    else:
        img, *_ = loop_frame(t)
    img = np.clip(img, 0, 1) * VIG[..., None]
    return posterize(img, 48)
