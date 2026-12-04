"""Human-scale shots: the accident, the extraction/cleaning and the loop return."""
import numpy as np
from hand3d import (Pose, HandScene, Cam, render, norm, contact_point, to_local, build_hand,
                    project)
from common import clamp, ease_out, ease_in, ease_io, sstep, lerp, keyframes
from timeline import IMPACT_T, EXTRACT_T

V = 130.0          # slide speed mm/s
TC = 1.32          # first contact
T_PIERCE = 1.40
ADV = 5.0          # finger travel after contact (mm)
REST_Y = -1.5

_rest = Pose()
_rest.pos = np.array([0.0, REST_Y, ADV])
# contact point and table splinter: tip touches the skin when the hand is at z = 0
_p0 = Pose(); _p0.pos = np.array([0.0, REST_Y, 0.0])
C = contact_point(_p0, y=3.4)
SPL_DIR = norm(np.array([0.10, -0.205, 1.0]))
SPL_LEN = 18.0
TABLE_TIP = C.copy()
TABLE_BASE = C + SPL_DIR * SPL_LEN
TABLE_SPL = (TABLE_BASE, TABLE_TIP)
# local splinter coordinates captured at impact (hand advanced ADV mm)
_imp = Pose(); _imp.pos = np.array([0.0, REST_Y, ADV])
_, _frames_imp, _ = build_hand(_imp)
SPL_LOCAL = to_local(_frames_imp, [TABLE_BASE, TABLE_TIP])


def hand_z(t):
    if t < TC:
        return V * (t - TC)
    return ADV * float(ease_out((t - TC) / (IMPACT_T - TC)))


def accident_pose(t):
    p = Pose()
    p.spl_local = SPL_LOCAL
    z = hand_z(min(t, IMPACT_T))
    p.pos = np.array([0.0, REST_Y, z])
    # gentle natural motion while sliding (no robotic stiffness)
    p.yaw = 0.015 * np.sin(t * 2.1)
    p.roll = 0.01 * np.sin(t * 1.7 + 1)
    if t < IMPACT_T:
        p.splinter = 'table'
        adv = max(0.0, z)
        if TC <= t:
            p.dent_pt = TABLE_TIP
            if t < T_PIERCE:
                p.dent = min(adv, 2.0)
            else:
                p.dent = 2.0 * float(np.exp(-(t - T_PIERCE) / 0.05)) + 0.6
    else:
        p.splinter = 'embedded'
        u = (t - IMPACT_T)
        r = float(ease_out(u / 0.26))
        trem = 0.6 * np.sin(u * 2 * np.pi * 11) * np.exp(-u * 2.2)
        p.pos = np.array([0.0 + 2 * r, REST_Y + 24 * r + trem, ADV - 30 * r])
        p.pitch = 0.20 * r
        p.yaw = 0.05 * r
        p.curl = 0.30 * r
        p.index_ext = 0.65
        p.redness = 0.35 * float(clamp((t - 1.7) / 1.5))
        p.dent_pt = None
    return p


def accident_cam(t, pose):
    """Low-angle macro tracking shot from front-left."""
    hz = hand_z(min(t, TC))
    off = np.array([-75.0, 112.0, 285.0])
    tgt = np.array([-12.0, 4.0, 92.0])
    pos = np.array([0, 0, hz]) + off
    target = np.array([0, 0, hz]) + tgt
    fov = 46.0
    roll = -0.42
    if t >= IMPACT_T:
        # punch-in towards the impact then controlled orbit to profile view
        u = t - IMPACT_T
        pin = float(ease_out(u / 0.12))
        orb = float(ease_io(clamp((u - 0.35) / 1.1)))
        ang = -0.55 * orb
        rel = off - tgt
        c, s = np.cos(ang), np.sin(ang)
        rel = np.array([c * rel[0] + s * rel[2], rel[1] + 15 * orb, -s * rel[0] + c * rel[2]])
        tgt2 = lerp(tgt, C + np.array([0, 10, -12]), 0.7 * orb + 0.3 * pin) + np.array([0, 0, hz]) + (pose.pos - np.array([0, REST_Y, ADV])) * 0.85
        pos = tgt2 + rel * (1 - 0.32 * pin - 0.18 * orb)
        target = tgt2
        fov = 46.0 - 8.0 * pin
        roll = -0.42 + 0.25 * orb
    return Cam(pos, target, fov, roll)


def entry_point(scene):
    base, tip = scene.spl
    return tip + norm(base - tip) * 5.0


def crash_cam(t, pose, scene):
    """3.0 -> 3.95: extreme crash zoom down to the entry point."""
    c0 = accident_cam(2.999, pose)
    E = entry_point(scene)
    u = clamp((t - 3.0) / 0.95)
    e = float(u ** 2.2)
    dist0 = np.linalg.norm(c0.pos - E)
    dist = dist0 * (0.04 ** e)
    dirv = norm(c0.pos - E)
    pos = E + dirv * dist
    target = lerp(c0.target, E, float(ease_out(clamp(u * 2.5))))
    return Cam(pos, target, 38.0 - 14.0 * e, c0.roll), e


# ------------------------------------------------------------- extraction
def extraction_pose(t):
    """Hand resting on the table, index fingertip with splinter facing camera."""
    p = Pose()
    p.spl_local = SPL_LOCAL
    p.splinter = 'embedded'
    p.pos = np.array([0.0, 22.0, -20.0])
    p.pitch = 0.20
    p.yaw = 0.05
    p.curl = 0.30
    p.index_ext = 0.65
    p.redness = 0.45 if t < EXTRACT_T else 0.45 - 0.2 * float(clamp((t - EXTRACT_T) / 4))
    pull_t0 = EXTRACT_T - 0.45
    if t >= pull_t0:
        p.pull = 22.0 * float(ease_in(clamp((t - pull_t0) / 0.45)) if t < EXTRACT_T else 1.0) + \
            (60.0 * float(ease_out(clamp((t - EXTRACT_T) / 0.6))) if t >= EXTRACT_T else 0)
        if t > EXTRACT_T + 0.55:
            p.splinter = 'none'
    return p


def tweezer_state(t, scene):
    """Tweezers approach, grasp the exposed end, pull along the entry axis."""
    if scene.spl is None:
        base_now = None
    base, tip = scene.spl if scene.spl is not None else (None, None)
    if t < 38.4 or t > EXTRACT_T + 0.55 or base is None:
        return None
    axis = norm(base - tip)
    grip = base - axis * 4.0           # grab near the exposed end
    side = norm(np.cross(axis, np.array([0, 1.0, 0])))
    appr = 1 - float(ease_out(clamp((t - 38.4) / 1.2)))
    cam, _ = extraction_cam(t)
    f = norm(cam.target - cam.pos)
    rgt = norm(np.cross(np.array([0, 1.0, 0]), f))
    upc = np.cross(f, rgt)
    tw_axis = norm(upc * 0.85 + rgt * 0.55 - f * 0.25)
    tipw = grip - upc * 0.8 + tw_axis * 70 * appr + side * 10 * appr
    opn = 2.6 * (1 - float(sstep(39.7, 40.0, t)))
    return {'tip': tipw, 'axis': tw_axis, 'open': opn}


_EXT = {}


def _ext_geom():
    if not _EXT:
        pose = extraction_pose(39.0)
        sc = HandScene(pose, TABLE_SPL)
        base, tip = sc.spl
        ax = norm(base - tip)
        _EXT['mid'] = (base + tip) / 2
        _EXT['ax'] = ax
        _EXT['side'] = norm(np.cross(ax, np.array([0, 1.0, 0])))
        _EXT['E'] = tip + ax * 5.5
    return _EXT


def extraction_cam(t):
    g = _ext_geom()
    mid, ax, side, E = g['mid'], g['ax'], g['side'], g['E']
    k = keyframes(t, [(38.0, (72.0, 0.0)), (39.8, (44.0, 0.0)), (EXTRACT_T, (40.0, 0.0)), (41.75, (52.0, 0.0)),
                      (44.4, (56.0, 0.15)), (45.6, (16.0, 1.0)), (46.0, (9.0, 1.0))])
    dist, push = float(k[0]), float(k[1])
    dirv = norm(side * 55 + np.array([0, 40.0, 0]) + ax * 25)
    focus = lerp(mid - ax * 3, E, push)
    pos = focus + dirv * dist
    return Cam(pos, focus, 40.0), E


# ------------------------------------------------------------- loop return
def loop_s(t):
    """Opening-shot time parameter for the loop return (ends at t-58)."""
    if t >= 57.0:
        return t - 58.0
    if t >= 56.2:
        return -1.0 - (0.64 - (t - 56.2) ** 2) / 1.6
    return -1.4


def healed_pose(t):
    s = loop_s(t)
    p = accident_pose(s)
    return p, s
