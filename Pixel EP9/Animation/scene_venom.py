"""SCENE 02 — VENOM ENTERS THE TISSUE.

Camera tilts from the outer skin surface down onto the anatomical cut face,
the fang (symbolic, slightly translucent replay) deposits venom subcutaneously,
then a continuous push-in follows the plume into the interstitial spaces.
"""
import numpy as np
from biopixel.core import *
from biopixel.tissue import *

T0 = 4.6
PLUME = VenomPlume(origin=(-4.0, 200.0))
C_FANG = col('f6e4c2')


def fang_layer(img, cam, depth_frac):
    """Curved viper fang shaft entering through the bite; depth_frac 0..1 of full insertion."""
    if depth_frac <= 0.01:
        return img
    X, Y = cam.world_grid()
    tip_y = 205 * depth_frac
    # centreline: gentle curve, tip slightly anterior
    s = clamp01((Y - (tip_y - 620)) / 620.0)
    cx = -4 + 30 * (1 - s) ** 2
    halfw = 40 * (1 - s) ** 0.7 + 0.5
    d = (X - cx) / halfw
    m = (np.abs(d) < 1) & (Y < tip_y) & (Y > tip_y - 620)
    if not m.any():
        return img
    h = np.sqrt(clamp01(1 - d * d)) * halfw
    alb = np.broadcast_to(C_FANG, img.shape) * (0.92 + 0.08 * np.sin(Y * 0.15))[..., None]
    sh = shade(h * cam.zoom, alb, strength=0.5, amb=0.35, wrap=0.3, spec=0.5, shin=40,
               rim=0.4, rim_col=col('fff6e0'))
    # discharge orifice near the tip (anterior face)
    orif = (np.abs(Y - (tip_y - 34)) < 9) & (d > 0.05) & (d < 0.75)
    sh = np.where(orif[..., None], col('6a4b2a'), sh)
    return over(img, sh, 0.9 * m)


def interstitial_flow(img, cam, t, age):
    """Venom molecules streaming through the spaces between cells (adipocyte septa / ECM)."""
    if cam.zoom < 1.8 or age <= 0:
        return img
    X, Y = cam.world_grid()
    a1, a2, _, _, _ = voronoi(X / 27.0, Y / 23.0, 131)
    gap = np.exp(-((a2 - a1) / 0.05) ** 2)
    V = PLUME.field(X, Y, age)
    k = clamp01((cam.zoom - 1.8) / 2.0)
    # flowing molecular dots along the intercellular channels
    flow = vnoise(X * 0.9 - t * 1.6, Y * 0.9 + t * 0.7, 55)
    dots = (flow > 0.80) * gap * smoothstep(0.0, 0.25, V)
    halo = blur(dots, 1.2 + cam.zoom * 0.08)
    img = img + (halo * 0.9 * k)[..., None] * C_VEN
    img = over(img, mix(C_VEN_HI, C_VEN, 0.3), clamp01(dots * 1.2) * k * 0.9)
    # amber film filling the interstitial fluid where venom has arrived
    img = over(img, C_VEN * 0.9, (gap * smoothstep(0.0, 0.3, V) * 0.45 * k))
    return img


def cam_s2(t):
    u = t - T0
    # tilt from skin surface down onto the cut face
    q = ease_io(seg(u, 0.0, 1.1))
    cy = lerp(-430.0, 165.0, q); cx = lerp(-1.0, 0.0, q)
    z = lerp(1.25, 1.0, q)
    # slow hold -> push into the plume edge -> interstitial space
    q2 = ease_io(seg(u, 3.0, 5.6))
    z = z * np.exp(np.log(2.6) * q2)
    cx = lerp(cx, 30.0, q2); cy = lerp(cy, 170.0, q2)
    q3 = ease_in(seg(u, 5.6, 8.0), 1.6)
    z = z * np.exp(np.log(4.2) * q3)
    cx = lerp(cx, 38.0, q3); cy = lerp(cy, 182.0, q3)
    drift = np.array([np.sin(u * 0.7) * 3, np.cos(u * 0.5) * 2]) / z
    return Cam(cx + drift[0], cy + drift[1], z)


def render_s2(t, cam=None, plume_age=None):
    u = t - T0
    cam = cam or cam_s2(t)
    img = render_section(cam, t, 'surface')
    # fang: arrives inserted (time-compressed replay of the bite), then withdraws
    ins = 1.0 - ease_io(seg(u, 1.6, 2.6))
    img = fang_layer(img, cam, ins)
    age = (u - 0.6) if plume_age is None else plume_age
    img = draw_venom(img, cam, PLUME, age * 1.0)
    img = interstitial_flow(img, cam, t, age)
    # suspended micro-particles in interstitial fluid with parallax (depth)
    rng = np.random.default_rng(12)
    n = 70
    px = rng.uniform(-200, 260, n); py = rng.uniform(-50, 420, n); dz = rng.uniform(0.6, 1.6, n)
    px = px + np.sin(t * 0.5 + px) * 4; py = py - t * 2
    sx = (px - cam.cx) * cam.zoom * dz + W / 2; sy = (py - cam.cy) * cam.zoom * dz + H / 2
    ok = (sx > 0) & (sx < W) & (sy > 0) & (sy < H)
    img = splat(img, np.stack([sx[ok], sy[ok]], 1), col('ffe9d8'), np.clip(0.4 * cam.zoom * dz[ok], 0.6, 5), 0.25)
    # depth of field when deep in the tissue
    if cam.zoom > 3:
        fg = blur(img, (cam.zoom - 3) * 0.25)
        m = clamp01(np.abs(YY - H * 0.48) / (H * 0.5)) ** 1.5
        img = over(img, fg, m)
    img = vignette(img, 0.5)
    return img
