"""SCENE 01 — THE STRIKE (and the loop-return forest shot / clinical leg shots).

Low-angle tracking dolly through forest-floor vegetation, real-time defensive
strike, impact punch-in with directional shake, then a crash zoom into the bite.
"""
import numpy as np
from biopixel.core import *
from biopixel.anatomy import *

T_CONTACT = 1.44   # fang contact lands on a musical beat (125 BPM, beat 3)
T_STRIKE0 = 1.28
T_RELEASE = 1.56
T_BACK = 1.86


def leg_pose_s1(t):
    if t < -1.6:  # swing phase entering the stride (used by the loop return)
        q = (-1.6 - t)
        A = (-170.0 * q, 470.0 - 70.0 * np.sin(min(q / 0.6, 1.0) * np.pi / 2))
        th = np.radians(-16 - 18 * q); pitch = np.radians(-10 - 6 * q)
        return LegPose(A, th, pitch)
    tt = min(t, T_CONTACT)
    th = np.radians(-16 + 6.0 * (tt + 1.6))
    pitch = np.radians(-10 * (1 - ease((tt + 1.6) / 0.8)))
    # reflexive flinch after the bite (small, natural)
    if t > T_CONTACT:
        f = np.exp(-((t - 1.75) / 0.22) ** 2)
        th += np.radians(-2.5) * f
    dent = 0.0
    if T_CONTACT - 0.02 < t < T_RELEASE + 0.06:
        dent = np.sin(np.pi * seg(t, T_CONTACT - 0.02, T_RELEASE + 0.06))
    p = LegPose((0.0, 470.0), th, pitch, dent=dent, marks=t > T_RELEASE + 0.02)
    return p


B_HIT = leg_pose_s1(T_CONTACT).bite_point()
HEAD_REST = B_HIT + np.array([150.0, 58.0])
DIR_REST = np.array([-1.0, -0.28])
COIL_C = np.array([B_HIT[0] + 285.0, 612.0])


def snake_state_s1(t):
    k = 2.4
    L = 26 * k
    d_strike = (B_HIT - HEAD_REST); d_strike /= np.linalg.norm(d_strike)
    hb_hit = B_HIT - d_strike * L * 0.93
    off = np.zeros(2); lift = 1.0
    # subtle breathing / tongue-free idle sway
    idle = np.array([np.sin(t * 2.1) * 2.0, np.sin(t * 1.3) * 1.5])
    if t < T_STRIKE0:
        hp = HEAD_REST + idle; dr = DIR_REST; s = 0.0; gape = 0.0
    elif t < T_CONTACT:
        q = ease_in(seg(t, T_STRIKE0, T_CONTACT), 2)
        hp = lerp(HEAD_REST, hb_hit, q); dr = lerp(DIR_REST, d_strike, q); s = q
        gape = ease(seg(t, T_STRIKE0, T_STRIKE0 + 0.1))
    elif t < T_RELEASE:
        hp = hb_hit + d_strike * 3.0 * np.sin(np.pi * seg(t, T_CONTACT, T_RELEASE)); dr = d_strike; s = 1.0; gape = 0.9
    elif t < T_BACK:
        q = ease_out(seg(t, T_RELEASE, T_BACK), 2)
        hp = lerp(hb_hit, HEAD_REST, q); dr = lerp(d_strike, DIR_REST, q); s = 1 - q
        gape = 0.9 * (1 - ease(seg(t, T_RELEASE, T_RELEASE + 0.2)))
    else:
        hp = HEAD_REST + idle; dr = DIR_REST; s = 0.0; gape = 0.0
    # defensive disengagement: the snake withdraws away from the person
    if t > 2.0:
        q = ease_io(seg(t, 2.0, 4.6))
        off = np.array([210.0, 25.0]) * q; lift = 1 - 0.75 * q
        hp = hp + np.array([60, 55]) * q
    dr = dr / np.linalg.norm(dr)
    return SnakeState(COIL_C + off, hp + off, dr, gape=gape, fang_erect=gape, strike=s, lift=lift, scale=k)


def cam_s1(t):
    z0 = 0.62
    cx = 150 + 20.0 * min(t, T_CONTACT) + 8 * ease_out(seg(t, T_CONTACT, 2.2)); cy = 420.0; z = z0
    sx_, sy_ = W / 2, H / 2
    shake = np.zeros(2)
    if t > T_CONTACT:
        # punch-in toward bite
        q = ease_out(seg(t, T_CONTACT, T_CONTACT + 0.16), 3)
        z = lerp(z0, 0.95, q)
        cx = lerp(cx, B_HIT[0] + 40, q); cy = lerp(cy, B_HIT[1] + 40, q)
        # directional shake along the strike axis (decaying)
        a = np.exp(-(t - T_CONTACT) / 0.11) * (t < T_CONTACT + 0.45)
        shake = np.array([-1.0, 0.25]) * np.sin((t - T_CONTACT) * 70) * 9 * a
        # settle then crash zoom (exponential) into the bite site
        q2 = seg(t, 2.55, 4.45)
        if q2 > 0:
            e = ease_in(q2, 2.2)
            z = 0.95 * np.exp(np.log(70 / 0.95) * e)
            cx = lerp(B_HIT[0] + 40, B_HIT[0] - 1.0, ease_out(q2, 2)); cy = lerp(B_HIT[1] + 40, B_HIT[1], ease_out(q2, 2))
    c = Cam(cx + shake[0] / max(z, 1), cy + shake[1] / max(z, 1), z, sx=sx_, sy=sy_)
    return c


def render_forest_frame(t, cam=None, snake=True, leg_pose=None, extra_dof=0.0):
    cam = cam or cam_s1(t)
    img = forest_background(cam, t)
    img = ground_plane(img, cam, horizon=380.0)
    # god rays through canopy
    img = img + god_rays(img, (40, 40), k=0.25, thresh=0.35)[..., None] * col('e6d18c')
    img = draw_grass(img, cam, BLADES_FAR, t, parallax=1.0, dark=0.75, alpha_blur=0.6 * cam.zoom ** 0.5)
    pose = leg_pose or leg_pose_s1(t)
    # contact shadows
    X, Y = cam.world_grid()
    sh = clamp01(1 - ((X - pose.A[0] - 120) / 240) ** 2 - ((Y - 552) / 22) ** 2)
    img = img * (1 - 0.55 * sh)[..., None]
    img = render_leg(img, cam, pose, t)
    img = render_shoe(img, cam, pose)
    img = draw_grass(img, cam, BLADES_MID, t, parallax=1.0, push=(pose.A[0] + 100, 540, 180, 0.5))
    if snake:
        st = snake_state_s1(t)
        img = render_snake_body(img, cam, st)
        if T_STRIKE0 < t < T_RELEASE + 0.1:  # brief motion trails during the strike
            for k_, a_ in ((2, 0.18), (1, 0.32)):
                img = render_snake_head(img, cam, snake_state_s1(t - k_ / 75.0), alpha=a_)
        img = render_snake_head(img, cam, st)
        # soil particle displacement at strike
        if T_CONTACT - 0.05 < t < T_CONTACT + 0.7:
            rng = np.random.default_rng(5); q = t - (T_CONTACT - 0.05)
            n = 40
            ox = st.coil_c[0] - 120 + rng.uniform(-60, 60, n); oy = 600 + rng.uniform(-10, 10, n)
            vx = rng.uniform(-90, 90, n); vy = rng.uniform(-260, -90, n)
            px = ox + vx * q; py = oy + vy * q + 0.5 * 900 * q * q
            sx, sy = cam.to_screen(px, py)
            ok = py < 620
            img = splat(img, np.stack([sx[ok], sy[ok]], 1), col('5c4630'), max(0.8, 1.2 * cam.zoom), 0.9 * (1 - q / 0.7))
    img = draw_grass(img, cam, BLADES_FG, t, parallax=1.35, alpha_blur=4.0 + extra_dof, dark=0.5)
    # atmospheric depth
    img = mix(img, col('1c2a18'), 0.10)
    return img
