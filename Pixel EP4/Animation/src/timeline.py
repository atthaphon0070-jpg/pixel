"""Director: maps time -> rendered low-res frame + overlay instructions.
All timings are locked to the narration (word timestamps measured with Whisper)."""
import math
import numpy as np
from engine import *
import world_arm as A
import world_micro as M
import world_body as B
import world_hand as HW

FPS = 30
V_START = [0.60, 8.45, 17.75, 27.30, 37.55, 46.20, 56.75]
T_END = 71.0
N_FRAMES = int(round(T_END * FPS))

AMB = hexc('ffb238')
CYN = hexc('46e6ff')
RED = hexc('ff5a2a')

# ------------------------------------------------------------- key anatomical points
P_CONTACT_A = A.A_el(3, 19.2)          # nerve under the epicondyle, at the hit point
P_SKIN_A = A.A_el(3, 27.5)             # skin surface at the hit point

def W_(p, pose=None):
    return A.anat_to_world(p[0], p[1], pose or A.SETTLED)

def ck(keys, t):
    """keyframed camera: keys = [(t, cx, cy, zoom, rot)] with smooth easing"""
    if t <= keys[0][0]:
        return keys[0][1:]
    for i in range(len(keys) - 1):
        t0, t1 = keys[i][0], keys[i + 1][0]
        if t0 <= t <= t1:
            k = ease_io((t - t0) / (t1 - t0))
            a, b = keys[i][1:], keys[i + 1][1:]
            # zoom interpolated geometrically
            z = math.exp(mix(math.log(a[2]), math.log(b[2]), k))
            return (mix(a[0], b[0], k), mix(a[1], b[1], k), z, mix(a[3], b[3], k))
    return keys[-1][1:]

def dissolve_mask(k, seed=0.0):
    """pixel dissolve: True where the incoming frame shows"""
    thr = 0.55 * BAYER + 0.45 * noise(SX + seed * 50, SY, 0.08, 0)
    thr = (thr - thr.min()) / (thr.max() - thr.min())
    return thr < k

def pulses_from(emits, t, u0, speed=260.0, width=7.0, cols=(AMB, CYN), both=True, life=1.4, umax=None):
    out = []
    for i, te in enumerate(emits):
        dt = t - te
        if 0 <= dt < life:
            amp = math.exp(-dt * 1.1)
            c = cols[i % len(cols)]
            out.append((u0 + speed * dt, width, c, amp))
            if both:
                out.append((u0 - speed * dt, width, c, amp))
    return out

def cam_open(s):
    """opening camera (s = time relative to loop start); gentle drift toward the elbow"""
    k = (s + 2.6) / 3.92
    return Cam(mix(196, 186, k), mix(330, 342, k), mix(1.24, 1.36, k), 0.0)

# ====================================================================== SEGMENT A/B/C/F/H (arm world)
def arm_frame(t, fr, overlay, mode):
    st = dict()
    pose = A.SETTLED
    room_a = 1.0
    skin_a = 1.0
    table_a = 1.0
    press = 0.0
    shx = shy = 0.0
    wob = 0.0
    other = 0.0
    ghost = 0.0
    ghost_dy = 0.0
    fx_impact = None
    ripple_age = None
    arrows = 0.0
    if mode == 'A':
        if t < 2.72:
            pose = A.pose_at(t)
        if t < 2.55:
            cam = cam_open(t)
            if t >= A.T_IMP:
                dt = t - A.T_IMP
                pin = math.exp(-dt * 5) * (1 - math.exp(-dt * 60))
                cam = Cam(mix(cam.cx, 160, 0.25 * pin + 0.6 * ss(0.5, 1.2, dt)),
                          mix(cam.cy, 380, 0.25 * pin + 0.5 * ss(0.5, 1.2, dt)),
                          cam.zoom * (1 + 0.12 * pin) * (1 + 0.1 * ss(0.4, 1.2, dt)), 0)
                shy = 7.0 * math.exp(-dt * 9) * math.sin(dt * 62)
                shx = -3.0 * math.exp(-dt * 10) * math.sin(dt * 47 + 1)
                press = 0.55 * math.exp(-dt * 25)
                wob = 0.05 * math.exp(-dt * 4) * math.sin(dt * 28)
                fx_impact = dt
                other = ss(0.3, 0.75, dt) * (1 - ss(1.45, 1.65, dt))
        else:
            # rapid zoom to the collision point, transparent reveal of the compressed nerve
            c0 = cam_open(2.55)
            c0 = (mix(c0.cx, 160, 0.6), mix(c0.cy, 380, 0.5), c0.zoom * 1.1, 0.0)
            pc = W_(P_CONTACT_A)
            pe = W_(A.E0 + A.F_DIR * 40)
            keys = [(2.55,) + c0,
                    (3.9, pc[0] + 4, pc[1] - 14, 4.6, 0.0),
                    (4.5, pc[0] + 8, pc[1] - 18, 4.2, 0.0),
                    (5.7, pe[0] - 30, pe[1] - 40, 1.75, 0.0),
                    (7.3, pe[0] - 34, pe[1] - 30, 2.0, 0.0),
                    (8.45, pc[0] + 6, pc[1] - 26, 2.3, 0.0)]
            cx, cy, z, r = ck(keys, t)
            cam = Cam(cx, cy, z, r)
            dt = t - A.T_IMP
            other = ss(0.3, 0.75, dt) * (1 - ss(1.45, 1.65, dt))
            rev = ss(2.95, 3.75, t)
            back = ss(7.2, 8.3, t)
            room_a = 1 - rev * (1 - back)
            skin_a = 1 - 0.78 * rev * (1 - back)
            table_a = 1 - 0.65 * rev * (1 - back)
            st.update(tissue=0.55 * rev * (1 - back), bone=0.9 * rev * (1 - back), nerve=rev * (1 - back),
                      glow=0.9 * rev, hot=0.8 * (1 - ss(5.5, 7.5, t)))
            press = 0.8 * ss(2.9, 3.4, t) * (1 - ss(4.6, 5.4, t))
            emits = [4.05, 4.4, 4.75, 5.1, 5.45]
            st['pulses'] = pulses_from(emits, t, A.U_IMPACT, speed=300, width=9)
            if 3.3 < t < 4.6:
                st['pulses'] = st['pulses'] + [(A.U_IMPACT, 10, RED, 0.6 + 0.4 * math.sin(t * 40))]
            if 3.4 < t < 5.0:
                overlay['labels'].append(dict(text='ULNAR NERVE', pt=A.nerve_screen_point(A.U_IMPACT + 10, pose, cam),
                                              side='br', a=ss(3.5, 3.8, t) * (1 - ss(4.6, 4.95, t))))
    elif mode == 'B':
        pc = W_(P_CONTACT_A)
        keys = [(8.45, pc[0] + 6, pc[1] - 26, 2.3, 0.0), (12.0, pc[0] - 2, pc[1] - 30, 2.55, 0.0),
                (14.6, pc[0] + 2, pc[1] - 20, 3.1, 0.0), (17.75, pc[0] - 30, pc[1] - 60, 3.0, 0.0)]
        cam = Cam(*ck(keys, t))
        X, Y = cam.grid()
        wf = noise(X, Y, 0.12, 0) * 0.5 + ((X - 60) * 0.55 + (Y - 300) * 0.3) / 260.0
        def wipe(t0, t1):
            k = (t - t0) / (t1 - t0)
            return clamp01((wf - (k * 1.6 - 0.3)) * 6.0)        # 1 = layer present
        skin_k = wipe(10.0, 10.9)
        fat_k = wipe(10.85, 11.7)
        mus = 1 - 0.7 * ss(11.7, 12.5, t)
        room_a = 1 - ss(10.0, 11.0, t)
        table_a = 1 - 0.75 * ss(10.0, 11.0, t)
        skin_a = skin_k + 0.22 * ss(14.8, 15.4, t) * (1 - skin_k)
        st.update(tissue=0.85, bone=1.0 * (1 - skin_k * fat_k * 0) , muscle=mus * np.ones_like(X), fat=fat_k,
                  nerve=ss(13.1, 13.9, t), glow=0.7 * ss(13.4, 14.2, t), bone_hi=ss(11.7, 12.1, t) * (1 - ss(12.6, 13.2, t)),
                  epi_hi=ss(12.3, 12.6, t))
        # nerve hidden while the bone is shown, then emerges
        emits = [14.1, 14.5, 15.0, 15.6, 16.2, 16.8]
        st['pulses'] = pulses_from(emits, t, A.U_IMPACT, speed=180, width=8, life=1.6)
        # labels
        if 9.6 < t < 14.0:
            frac = ss(12.9, 13.7, t)
            p0 = W_(P_SKIN_A)
            p1 = W_(P_CONTACT_A)
            pt = cam.to_screen(mix(p0[0], p1[0], frac), mix(p0[1], p1[1], frac))
            overlay['labels'].append(dict(text='FUNNY BONE', pt=pt, side='bl', a=ss(9.65, 9.95, t) * (1 - ss(13.6, 13.95, t))))
        if 12.3 < t < 17.7:
            e = A.MED_EPI
            overlay['labels'].append(dict(text='MEDIAL EPICONDYLE', pt=A.anat_screen(e[0], e[1] - 2, pose, cam), side='tr',
                                          a=ss(12.35, 12.65, t) * (1 - ss(17.3, 17.65, t))))
        if 13.95 < t < 17.7:
            overlay['labels'].append(dict(text='ULNAR NERVE', pt=A.nerve_screen_point(A.U_IMPACT + 14, pose, cam), side='br',
                                          a=ss(14.0, 14.3, t) * (1 - ss(17.3, 17.65, t))))
        if 14.9 < t < 17.4:
            overlay['brackets'].append(dict(p0=cam.to_screen(*W_(A.A_el(3, 22.6))), p1=cam.to_screen(*W_(P_SKIN_A)),
                                            a=ss(14.95, 15.3, t) * (1 - ss(17.0, 17.35, t))))
    elif mode == 'C':
        pc = W_(P_CONTACT_A)
        pu = W_(A.A_up(118, 9))
        keys = [(17.75, pc[0] - 30, pc[1] - 60, 3.0, 0.0), (18.3, pu[0] + 8, pu[1], 3.4, 0.0),
                (20.1, pu[0] + 22, pu[1] + 14, 3.6, 0.0), (21.6, pc[0] + 2, pc[1] - 6, 4.6, 0.0),
                (24.2, pc[0] + 2, pc[1] - 3, 5.0, 0.0), (26.6, pc[0] + 1, pc[1] - 4, 5.4, 0.0),
                (27.3, pc[0] + 0, pc[1] + 1, 16.0, 0.0)]
        cx, cy, z, r = ck(keys, t)
        room_a = 0.0
        skin_a = 0.3
        hitt = 24.3
        if t >= hitt:
            dt = t - hitt
            shy = 5.0 * math.exp(-dt * 9) * math.sin(dt * 60)
            ripple_age = dt
        cam = Cam(cx, cy, z, r, shx, shy)
        press = ss(hitt - 0.06, hitt + 0.08, t) * (1 - 0.85 * ss(26.4, 27.0, t))
        press *= 1 + 0.06 * math.sin(t * 30) * (t > hitt + 0.1) * (t < 26.4)
        ghost = ss(23.3, 23.8, t)
        ghost_dy = -14 * (1 - ss(hitt - 0.25, hitt, t)) + 0  # slab comes up from below
        table_a = 0.0
        arrows = ss(hitt, hitt + 0.15, t) * (1 - ss(26.3, 26.8, t))
        cush = ss(18.0, 18.6, t) * (1 - ss(20.2, 21.0, t))
        st.update(tissue=0.9, bone=1.0, nerve=1.0, glow=0.25 + 0.5 * press,
                  muscle=0.3 + 0.6 * cush, fat=0.55 + 0.45 * cush, hot=press, epi_hi=0.3)
        emits = [hitt + 0.05, hitt + 0.3, hitt + 0.55, hitt + 0.85, hitt + 1.2, hitt + 1.6, hitt + 2.0]
        st['pulses'] = pulses_from(emits, t, A.U_IMPACT, speed=140, width=6, life=1.6)
        if 18.2 < t < 20.8:
            overlay['labels'].append(dict(text='MUSCLE + FAT', pt=cam.to_screen(*W_(A.A_up(112, -2))), side='tr',
                                          a=ss(18.25, 18.55, t) * (1 - ss(20.4, 20.75, t))))
        if 21.3 < t < 23.9:
            overlay['brackets'].append(dict(p0=cam.to_screen(*W_(A.A_el(3, 22.6))), p1=cam.to_screen(*W_(P_SKIN_A)),
                                            a=ss(21.35, 21.7, t) * (1 - ss(23.5, 23.85, t)), text='LITTLE CUSHIONING'))
    elif mode == 'F':
        pc = W_(P_CONTACT_A)
        keys = [(46.2, pc[0] + 2, pc[1] - 8, 3.4, 0.0), (48.8, pc[0] + 1, pc[1] - 4, 4.6, 0.0),
                (49.9, pc[0] + 0, pc[1] + 1, 14.0, 0.0)]
        cam = Cam(*ck(keys, t))
        room_a = 0.0
        skin_a = 0.3
        table_a = 0.0
        ghost = 1 - ss(46.3, 47.6, t)
        ghost_dy = -20 * ss(46.3, 47.4, t)
        press = 0.25 * (1 - ss(46.3, 47.0, t))
        calm = ss(46.8, 49.5, t)
        st.update(tissue=0.9, bone=1.0, nerve=1.0, glow=0.3 - 0.15 * calm, muscle=0.3, fat=0.55, hot=0.6 * (1 - ss(46.4, 48.0, t)),
                  calm=calm)
        emits = [46.25, 46.6, 47.0, 47.5, 48.1, 48.9]
        st['pulses'] = pulses_from(emits, t, A.U_IMPACT, speed=110, width=6, life=1.4,
                                   cols=(AMB * (1 - calm) + hexc('5ae0c8') * calm, CYN))
        st['pulses'] = [(u, w, c, a * (1 - 0.7 * calm)) for (u, w, c, a) in st['pulses']]
    elif mode == 'H':
        # reverse anatomical zoom back to the room and the opening composition
        pc = W_(P_CONTACT_A)
        if t < 68.4:
            keys = [(63.9, pc[0], pc[1] + 1, 16.0, 0.0), (65.2, pc[0] + 2, pc[1] - 6, 4.6, 0.0),
                    (66.6, pc[0] + 8, pc[1] - 26, 2.3, 0.0), (68.4, 188, 344, 1.45, 0.0)]
            cam = Cam(*ck(keys, t))
        else:
            c1 = cam_open(t - T_END)
            k = ss(68.4, 70.0, t)
            cam = Cam(mix(188, c1.cx, k), mix(344, c1.cy, k), math.exp(mix(math.log(1.45), math.log(c1.zoom), k)), 0)
        w = ss(68.6, 69.8, t)
        if w > 0:
            p1 = A.pose_at(t - T_END)
            pose = dict(p1)
            for key in ('S', 'E', 'W'):
                pose[key] = A.SETTLED[key] * (1 - w) + p1[key] * w
            for key in ('thu', 'thf', 'wrist', 'curl'):
                pose[key] = mix(A.SETTLED[key], p1[key], w)
            pose['rigid'] = None if w > 0.0 else A.SETTLED['rigid']
        mus = ss(64.6, 65.5, t)
        fat = ss(65.3, 66.0, t)
        skin_a = 0.3 + 0.7 * ss(65.9, 66.7, t)
        room_a = ss(66.3, 67.3, t)
        table_a = 0.25 + 0.75 * room_a
        calm = 1 - ss(66.5, 68.0, t)
        st.update(tissue=0.9 * (1 - ss(66.4, 66.8, t)), bone=1.0 * (1 - ss(66.4, 66.8, t)), nerve=1.0 * (1 - ss(66.4, 66.8, t)),
                  glow=0.1, muscle=mus * (1 - ss(66.4, 66.8, t)), fat=fat * (1 - ss(66.4, 66.8, t)), calm=calm)
        st['pulses'] = pulses_from([63.9, 64.5, 65.1], t, A.U_IMPACT, speed=120, width=6, life=1.5,
                                   cols=(hexc('5ae0c8'), hexc('f0d070')))
        if pose.get('rigid') is None and w < 1e-6:
            pose = A.SETTLED
    # ---------------------------------------------------------------- draw
    X, Y = cam.grid()
    fr.C[:] = A.TEAL_BG
    # interior background (dark teal with drifting particles)
    pn = noise(X + t * 3, Y - t * 5, 0.06, 0)
    fr.C[:] = ramp(0.2 + 0.5 * pn, [hexc('03100f'), hexc('06191c'), hexc('0b2a2c')])
    sp = (hash1(np.floor(X * 0.5) * 3.1 + np.floor(Y * 0.5) * 17.3) > 0.996)
    fr.put(sp, hexc('3a8a86'), 0.6)
    if np.any(np.asarray(room_a) > 0):
        sub = Frame()
        A.draw_room(sub, cam, X, Y, t)
        fr.C += (sub.C - fr.C) * (np.asarray(room_a, np.float32)[..., None] if np.ndim(room_a) else room_a)
        fr.E += sub.E * (room_a if np.ndim(room_a) == 0 else np.asarray(room_a)[..., None])
    if table_a > 0:
        A.draw_table(fr, cam, X, Y, t, a=table_a, wob=wob)
    if ghost > 0:
        A.draw_table(fr, cam, X, Y, t, a=ghost * 0.55, ghost_dy=ghost_dy + 9.0 * press if False else ghost_dy, mug=False)
    anat_on = any(np.any(np.asarray(st.get(k, 0)) > 0) for k in ('tissue', 'bone', 'nerve', 'muscle', 'fat'))
    if anat_on:
        dskin, nd = A.draw_anatomy(fr, cam, X, Y, pose, t, dict(st, press=press))
        if ripple_age is not None and ripple_age < 1.4:
            A.draw_ripples(fr, cam, X, Y, pose, ripple_age, (dskin < 0).astype(np.float32))
        A.draw_force_arrows(fr, cam, X, Y, pose, arrows)
    if np.any(np.asarray(skin_a) > 0):
        A.draw_skin(fr, cam, X, Y, pose, t, a=skin_a, press=press)
    if other > 0:
        A.draw_other_hand(fr, cam, X, Y, other, pose, a=1.0)
    if fx_impact is not None:
        impact_fx(fr, cam, X, Y, fx_impact, pose)
    overlay['grade'] = None
    return fr

def impact_fx(fr, cam, X, Y, dt, pose):
    cx, cy = A.CONTACT[0] - 1, A.CONTACT[1]
    sx, sy = cam.to_screen(cx, cy)
    r = np.hypot(SX - sx, SY - sy)
    if dt < 0.16:
        k = 1 - dt / 0.16
        fl = np.exp(-(r / (14 + 30 * (1 - k))) ** 2) * k
        fr.glow(fl * 2.2, hexc('fff0c8'))
        # pixel starburst
        ang = np.arctan2(SY - sy, SX - sx)
        rays = (np.abs(np.sin(ang * 4 + 0.3)) > 0.93) & (r < 10 + 70 * (dt / 0.16)) & (r > 6) & (SY < sy + 4)
        fr.put(rays, hexc('ffe6b0'), 0.85 * k)
    if dt < 0.45:
        rr = 8 + dt * 260
        k = 1 - dt / 0.45
        ring = (np.abs(r - rr) < 1.6) & (SY < sy + 2)
        fr.put(ring, hexc('ffd8a0'), 0.8 * k)
        ring2 = (np.abs(r - rr * 0.62) < 1.0) & (SY < sy + 2)
        fr.put(ring2, hexc('ffb060'), 0.5 * k)
    # dust specks from the table edge
    if dt < 0.7:
        rng = np.random.default_rng(5)
        for i in range(16):
            vx = rng.uniform(-90, 90)
            vy = rng.uniform(-120, -30)
            px = sx + vx * dt * cam.zoom * 0.6
            py = sy + 4 + (vy * dt + 160 * dt * dt) * cam.zoom * 0.6
            ix, iy = int(px), int(py)
            if 0 <= ix < W - 1 and 0 <= iy < H - 1:
                fr.C[iy:iy + 2, ix:ix + 2] = fr.C[iy:iy + 2, ix:ix + 2] * 0.3 + hexc('e8c098') * 0.7 * (1 - dt / 0.7)

# ====================================================================== micro
def micro_frame(t, fr, overlay, mode):
    if mode == 'D':
        if t < 29.95:
            k = (t - 27.3) / (29.95 - 27.3)
            cz = -150 * (1 - ease_io(k)) ** 2.2 - 0.0
            cz = min(cz, -0.01)
            cam3 = dict(x=0.25 * k, y=-0.15 * k, z=cz, roll=0.25 * k)
        else:
            dt = t - 29.95
            cz = 24 * dt + 2.2 * dt * dt
            cam3 = dict(x=0.25 + 0.35 * math.sin(dt * 0.7), y=-0.15 + 0.3 * math.sin(dt * 0.5 + 1), z=cz,
                        roll=0.25 + dt * 0.12, lx=0.03 * math.sin(dt * 0.6), ly=0.02 * math.cos(dt * 0.45))
        shock = math.exp(-max(0, t - 33.62) * 5) * (t > 33.62)
        cam3['shx'] = 3 * shock * math.sin(t * 70)
        cam3['shy'] = 3 * shock * math.cos(t * 63)
        burn = ss(35.6, 36.2, t)
        st = dict(burst=1.0, pulse_amp=1.0 + 1.2 * shock + 0.3 * burn, pulse_speed=1.0 + 0.4 * ss(34.3, 34.8, t),
                  pulse_spacing=1.0 - 0.45 * ss(34.3, 34.8, t))
        M.render_micro(fr, cam3, t, st)
        if burn > 0:
            fr.C = fr.C * (1 - 0.12 * burn) + 0.12 * burn * hexc('ff6a3a') * fr.C.mean(-1, keepdims=True) * 2
        if 27.9 < t < 29.4:
            p = M.face_screen(-23, -12, cam3)
            if p:
                overlay['labels'].append(dict(text='NERVE FASCICLES', pt=p, side='tr', a=ss(27.95, 28.25, t) * (1 - ss(29.0, 29.35, t))))
        if 30.6 < t < 32.6:
            # label a visible axon
            best = None
            for i in range(M.N_AX):
                for zz in (cam3['z'] + 16, cam3['z'] + 22):
                    p = M.axon_screen(i, zz, cam3)
                    if p and 70 < p[0] < 290 and 140 < p[1] < 430:
                        best = p
                        break
                if best:
                    break
            if best:
                overlay['labels'].append(dict(text='MYELINATED AXONS', pt=best, side='tr', a=ss(30.65, 30.95, t) * (1 - ss(32.2, 32.55, t)), sticky=True))
    elif mode == 'F2':      # calming fibers
        dt = t - 49.6
        cam3 = dict(x=0.2 + 0.3 * math.sin(dt * 0.4), y=0.1, z=320 + 9 * dt, roll=1.2 + dt * 0.05)
        calm = 1.0
        st = dict(burst=0.4, calm=calm, pulse_amp=0.9 - 0.6 * ss(50.5, 53.0, t), pulse_speed=0.45, pulse_spacing=1.8)
        M.render_micro(fr, cam3, t, st)
    elif mode == 'H1':      # reverse out of the fascicle and nerve
        dt = t - 61.3
        k = clamp01(dt / 2.6)
        cz = mix(40, -170, ease_io(k) ** 1.4)
        cam3 = dict(x=0.2 * (1 - k), y=0.0, z=cz, roll=0.6 * (1 - k))
        st = dict(burst=0.3, calm=1.0 - 0.3 * k, pulse_amp=0.5, pulse_speed=0.5, pulse_spacing=1.6)
        M.render_micro(fr, cam3, t, st)
    return fr

# ====================================================================== body
def body_frame(t, fr, overlay):
    hand_c = B.hp(40, -1)
    elb = B.ELB + B.MED * 5
    keys = [(37.3, elb[0], elb[1], 3.4, 0.0), (39.2, 196, 262, 1.08, 0.0), (39.9, 196, 262, 1.08, 0.0),
            (40.7, hand_c[0] + 4, hand_c[1] - 6, 2.7, 0.0), (42.5, hand_c[0] + 2, hand_c[1] - 4, 2.9, 0.0),
            (43.4, 150, 318, 1.45, 0.0), (46.2, 156, 312, 1.55, 0.0)]
    cam = Cam(*ck(keys, t))
    X, Y = cam.grid()
    st = {}
    # signals from the elbow up to the cord and brain
    pul = []
    for te in (37.9, 38.15, 38.4, 38.65, 43.3, 43.55, 43.8):
        dt = t - te
        if 0 <= dt < 1.6:
            u = B.U_ELB - 230 * dt
            if u > B.U_NECK:
                pul.append((u, 7, AMB if int(te * 4) % 2 else CYN, 1.0))
            else:
                # travel up the cord toward the brain
                du = (B.U_NECK - u)
                cu = max(0.0, 80 - du * 1.0)
                if cu > 0:
                    st.setdefault('cord_pulses', []).append((cu, 7, AMB, 1.0))
    st['pulses'] = pul
    st['brain'] = ss(39.0, 39.5, t) * (1 - ss(41.5, 42.5, t)) + ss(44.0, 44.4, t) * (1 - ss(45.4, 46.2, t))
    st['hl_little'] = ss(40.05, 40.45, t)
    st['hl_ring'] = ss(41.55, 41.95, t)
    st['tingle'] = 0.6 * ss(40.1, 40.5, t) * (1 - ss(42.6, 43.2, t)) + ss(44.5, 44.9, t)
    st['elbow_flash'] = max(0.0, 1 - (t - 43.25) / 0.6) if t > 43.25 else 0.0
    if t < 38.0:
        st['elbow_flash'] = max(st['elbow_flash'], 1 - ss(37.3, 38.0, t))
    B.draw_body(fr, cam, X, Y, t, st)
    if 37.7 < t < 39.7:
        p = B.NERVE_B.point_at(B.U_ELB - 70)
        overlay['labels'].append(dict(text='ULNAR NERVE', pt=cam.to_screen(*p), side='tl', a=ss(37.75, 38.05, t) * (1 - ss(39.35, 39.7, t))))
    if 40.05 < t < 42.6:
        b, tp, r = B.finger_seg('little')
        p = (b + tp) / 2
        overlay['labels'].append(dict(text='LITTLE FINGER', pt=cam.to_screen(*p), side='r', a=ss(40.1, 40.4, t) * (1 - ss(42.25, 42.6, t))))
    if 41.55 < t < 42.6:
        b, tp, r = B.finger_seg('ring')
        p = (b + tp) / 2 + B.MED * 1.8
        overlay['labels'].append(dict(text='RING FINGER (HALF)', pt=cam.to_screen(*p), side='bl', a=ss(41.6, 41.9, t) * (1 - ss(42.25, 42.6, t))))
    if 44.55 < t < 46.0:
        b, tp, r = B.finger_seg('little')
        overlay['labels'].append(dict(text='TINGLING', pt=cam.to_screen(*tp), side='r', a=ss(44.6, 44.9, t) * (1 - ss(45.7, 46.0, t))))
    return fr

# ====================================================================== hand
def hand_frame(t, fr, overlay):
    keys = [(52.9, 190, 318, 1.55, 0.0), (56.75, 192, 330, 1.38, 0.0), (61.6, 190, 322, 1.48, 0.0)]
    cam = Cam(*ck(keys, t))
    X, Y = cam.grid()
    st = dict(tingle=0.85 * (1 - ss(53.6, 55.8, t)), calm=0.6 + 0.4 * ss(53.0, 54.5, t),
              flex=0.25 + 0.75 * ss(56.6, 57.6, t), feedback=ss(57.0, 57.6, t) * (1 - ss(60.8, 61.3, t)))
    HW.draw_hand_scene(fr, cam, X, Y, t, st)
    w = ss(57.05, 57.45, t) * (1 - ss(60.95, 61.3, t))
    if w > 0:
        overlay['warning'] = w
    return fr

# ====================================================================== master
def segment(t):
    if t < 8.45:
        return ('arm', 'A')
    if t < 17.75:
        return ('arm', 'B')
    if t < 27.3:
        return ('arm', 'C')
    if t < 37.55:
        return ('micro', 'D')
    if t < 46.2:
        return ('body', None)
    if t < 49.6:
        return ('arm', 'F')
    if t < 53.2:
        return ('micro', 'F2')
    if t < 61.3:
        return ('hand', None)
    if t < 63.9:
        return ('micro', 'H1')
    return ('arm', 'H')

# transitions: (t0, t1, from-time-sampler, to-time-sampler)
TRANSITIONS = [
    (27.05, 27.45, 'arm:C', 'micro:D'),
    (37.3, 37.75, 'micro:D', 'body'),
    (46.05, 46.45, 'body', 'arm:F'),
    (49.45, 49.8, 'arm:F', 'micro:F2'),
    (53.0, 53.45, 'micro:F2', 'hand'),
    (61.15, 61.5, 'hand', 'micro:H1'),
    (63.7, 64.1, 'micro:H1', 'arm:H'),
]

def render_world(spec, t, overlay):
    fr = Frame()
    if spec.startswith('arm'):
        arm_frame(t, fr, overlay, spec.split(':')[1])
    elif spec.startswith('micro'):
        micro_frame(t, fr, overlay, spec.split(':')[1])
    elif spec == 'body':
        body_frame(t, fr, overlay)
    elif spec == 'hand':
        hand_frame(t, fr, overlay)
    return fr

def render(t):
    overlay = dict(labels=[], brackets=[], warning=0.0)
    for (t0, t1, a, b) in TRANSITIONS:
        if t0 <= t < t1:
            k = (t - t0) / (t1 - t0)
            oa = dict(labels=[], brackets=[], warning=0.0)
            ob = dict(labels=[], brackets=[], warning=0.0)
            fa = render_world(a, t, oa)
            fb = render_world(b, t, ob)
            m = dissolve_mask(ease_io(k), t0)
            fa.C = np.where(m[..., None], fb.C, fa.C)
            fa.E = np.where(m[..., None], fb.E, fa.E)
            # whoosh flash at the midpoint
            fl = math.exp(-((k - 0.5) / 0.18) ** 2) * 0.1
            fa.E += fl * hexc('ffd8a0') * np.exp(-(((SX - W / 2) / 160) ** 2 + ((SY - H / 2) / 260) ** 2))[..., None]
            overlay['labels'] = (oa['labels'] if k < 0.5 else ob['labels'])
            img = finish(fa, vignette=0.4)
            return img, overlay
    kind, mode = segment(t)
    spec = kind + (':' + mode if mode else '')
    fr = render_world(spec, t, overlay)
    img = finish(fr, vignette=0.4)
    return img, overlay
