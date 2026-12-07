"""CHAPTER 06 - THE LAST SURVIVORS  (B34-B53)"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm, draw_immune, draw_sperm_simple
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower
from chapters.common import *

TITLE = 'THE LAST SURVIVORS'
SW = dict(col=(240, 232, 245), out=(70, 50, 100))


def flow_arrows(cv, t, x0, y0, x1, y1, col, n=6):
    for i in range(n):
        ph = (t * .6 + i / n) % 1
        x = x0 + (x1 - x0) * ph; y = y0 + (y1 - y0) * ph + 10 * math.sin(ph * 6 + i)
        a = math.atan2(y1 - y0, x1 - x0)
        cv.line(x, y, x - 10 * math.cos(a - .5), y - 10 * math.sin(a - .5), col, 2)
        cv.line(x, y, x - 10 * math.cos(a + .5), y - 10 * math.sin(a + .5), col, 2)


def fork_bg(cv, t, pan=0.0, glow_side=0.0):
    env.uterus_bg(cv, t, pan=pan)
    for sd, x in ((-1, 150), (1, 490)):
        cv.ellipse(x, 140, 70, 90, hexc('#18213D'))
        cv.ellipse(x, 140, 56, 76, hexc('#0e1428'))
        if sd == 1 and glow_side:
            cv.glow(x, 140, 70, hexc('#F5C66B'), .5 * glow_side)
    cv.poly([(250, 40), (390, 40), (350, 260), (290, 260)], hexc('#543C79'))


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w
    talk = lambda T: TL.talk('hero', T)

    # 1. beyond the cervix: the uterus
    def uterus_map(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        an.female_schematic(cv, 320, 150, 2.4, t, hl='uterus', prog=0.24 + 0.18 * smooth(t / d),
                            labels=[('uterus', 'UTERUS', 90, -60, (t - .2) / .6)])
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('B34', -0.15), uterus_map, 'map uterus', xfade=0.3))

    def uterus_reveal(cv, t, d, T):
        env.uterus_bg(cv, t, pan=t * 20, panY=-30 + t * 15)
        crowd(cv, t, 30, 60, vx=20, s=(0.3, 0.6), **SW)
        draw_sperm(cv, 320, 230, 1.2, t, expr='wonder')
        cv.vignette(.35)
    S.append(Shot(s('B34', 2.3), uterus_reveal, 'uterus vast', xfade=0.3))

    # 2. "Wow... this place is huge!"
    def huge(cv, t, d, T):
        k = smooth(t / d)
        env.uterus_bg(cv, t, pan=60 + t * 10)
        draw_sperm(cv, 320, 220 + 10 * k, 4.6 - 2.6 * k, t, expr='wonder', talk=talk(T), look=(0, -1), blink=blink_at(T))
        cv.vignette(.35)
    S.append(Shot(s('B35', -0.2), huge, 'this place is huge'))

    # 3. contractions and fluid movement transport some swimmers
    def transport(cv, t, d, T):
        env.uterus_bg(cv, t, pan=100 + t * 50, pulse=1.5)
        flow_arrows(cv, t, 40, 200, 600, 150, hexc('#F2AE5D'), 8)
        crowd(cv, t, 50, 61, vx=110, vy=-8, s=(0.6, 1.2), **SW)
        draw_sperm(cv, 300 + t * 15, 200, 2.4, t, expr='happy', tail_amp=1.5)
        caption_lower(cv, 'MUSCULAR CONTRACTIONS + FLUID MOVEMENT', show=(t - .3) / .5, y=36)
    S.append(Shot(s('B36', -0.2), transport, 'transport'))

    # 4. another obstacle appears (a shadow)
    def obstacle(cv, t, d, T):
        env.uterus_bg(cv, t, pan=220)
        crowd(cv, t, 20, 62, vx=30, s=(0.6, 1.0), **SW)
        draw_sperm(cv, 260, 220, 3.6, t, expr='surprised' if t > .8 else 'happy', look=(1, -.5) if t > .8 else (0, 0), blink=blink_at(T))
        k = smooth(t / d)
        cv.a[:, :int(W * k * .4) + 1] = cv.a[:, :int(W * k * .4) + 1]  # noop keeps layout explicit
        shx = W + 120 - 300 * k
        cv.ellipse(shx, 180, 220, 200, (14, 10, 30), alpha=.6)
    S.append(Shot(s('B37', -0.2), obstacle, 'shadow'))

    # 5. the giant immune cell (low-angle reveal, WOW 07)
    def immune_reveal(cv, t, d, T):
        env.uterus_bg(cv, t, pan=240, panY=-20)
        k = smooth(t / 1.5)
        draw_immune(cv, 380 + 40 * math.sin(t * .5), 140 - 20 * k, 150 + 30 * k, t)
        draw_sperm(cv, 140, 320, 1.6, t, expr='scared', look=(1, -1))
        an.label(cv, 'IMMUNE CELL (WHITE BLOOD CELL)', 330, 260, 380, 320, show=(t - 1.0) / .6)
        cv.vignette(.35)
        apply_shake(cv, *shake(T, [(s('B38', .1), 8, 3)]))
    S.append(Shot(s('B38', -0.2), immune_reveal, 'immune reveal'))

    # 6. stares / "Please tell me you're friendly."
    def stare(cv, t, d, T):
        env.uterus_bg(cv, T * .5, pan=260)
        draw_immune(cv, 560, 160, 190, T)
        ex = 'scared' if T < s('B40') else 'happy'
        draw_sperm(cv, 230, 220, 5.4, T, expr=ex, talk=talk(T), look=(1, -.4), tail_amp=1.0, blink=blink_at(T))
        if T >= s('B40'):
            cv.ellipse(205, 180, 3, 4, hexc('#9fd8f5'))
    S.append(Shot(s('B39', -0.2), stare, 'stare + friendly?'))

    # 7. it continues moving toward the surrounding sperm (normal clearance, non-graphic)
    def clearance(cv, t, d, T):
        env.uterus_bg(cv, t, pan=280)
        k = t / d
        ix = 520 - 120 * k
        draw_immune(cv, ix, 180, 120, t, reach=(-1, 0), reach_amt=.6 + .3 * math.sin(t * 2))
        r = np.random.default_rng(63)
        for i in range(14):
            x = 150 + r.random() * 260; y = 90 + r.random() * 180
            dx = ix - x; dy = 180 - y
            dist = math.hypot(dx, dy)
            if dist < 120 * (1 + .3):
                continue
            draw_sperm_simple(cv, x + 15 * math.sin(t + i), y, 1.0, math.atan2(dy, dx), t + i, **SW)
        caption_lower(cv, 'CLEARING SPERM IS A NORMAL BODY PROCESS', show=(t - .4) / .5, y=36)
    S.append(Shot(s('B41', -0.2), clearance, 'clearance'))

    # 8. "Okay. Definitely not friendly!"
    def not_friendly(cv, t, d, T):
        env.uterus_bg(cv, t, pan=300)
        draw_immune(cv, 600, 180, 200, t, reach=(-1, 0), reach_amt=.5)
        draw_sperm(cv, 250, 200, 5.6, t, expr='panic', talk=talk(T), look=(1, 0), tail_mode='chaotic')
        apply_shake(cv, *shake(T, [(s('B42', .05), 5, 3)]))
    S.append(Shot(s('B42', -0.2), not_friendly, 'not friendly'))

    # 9. dodging chase into a narrow passage (arcade action)
    def chase(cv, t, d, T):
        k = t / d
        pan = 320 + t * 260
        env.uterus_bg(cv, t, pan=pan, pulse=1)
        # cellular pillars
        for i in range(7):
            ox = (i * 160 - t * 300) % 1100 - 100
            top = i % 2
            for j in range(3):
                cv.shaded_ellipse(ox, (40 + j * 40) if top else (H - 40 - j * 40), 30, 26, C('#18213D', '#3a2c62', '#543C79', '#7a4a88'), outline=hexc('#0e1428'))
        ix = 80 + 30 * math.sin(t * 2) - 200 * smooth((k - .75) / .25)
        draw_immune(cv, ix, 180, 130, t, reach=(1, 0), reach_amt=.7)
        hy = 180 + 70 * math.sin(t * 3.2)
        hx = 380 + 40 * math.sin(t * 1.3) + 200 * ease_in((k - .8) / .2)
        draw_sperm(cv, hx, hy, 2.8, t, ang=.5 * math.cos(t * 3.2), expr='panic', tail_mode='fast')
        speedlines(cv, t, hexc('#A64C78'), 30, 64, speed=700)
        if k > .8:  # narrow passage closes behind him
            cv.rect(0, 0, W, 120 * smooth((k - .8) / .2), hexc('#18213D'))
            cv.rect(0, H - 120 * smooth((k - .8) / .2), W, H, hexc('#18213D'))
        apply_shake(cv, *shake(T, [(s('B43', .9), 5, 3), (s('B43', 2.4), 5, 3)]))
    S.append(Shot(s('B43', -0.25), chase, 'chase'))

    # 10. more difficult / many cleared / only a small fraction (counter)
    def counter(cv, t, d, T):
        env.uterus_bg(cv, t * .5, pan=700 + t * 10)
        cv.fade((14, 10, 30), .35)
        k = clamp(t / d)
        n = int(60 * (1 - k) ** 1.5) + 3
        crowd(cv, t, n, 66, vx=25, s=(0.6, 1.1), **SW)
        draw_sperm(cv, 320, 230, 2.2, t, expr='tired' if k > .3 else 'determined', tail_amp=1.0, tail_freq=.6)
        if T > s('B45'):
            labels = [('MILLIONS', s('B45')), ('THOUSANDS', s('B45', 1.8)), ('A FEW HUNDRED', s('B46', .3))]
            for i, (txt, t0) in enumerate(labels):
                if T > t0:
                    a = smooth((T - t0) / .3)
                    x = 120 + i * 200
                    cv.text(txt, x, 60, (255, 230, 200) if i < 2 else hexc('#F2AE5D'), 1, align='center')
                    if i < 2 and T > labels[i + 1][1]:
                        cv.text('>', x + 100, 60, (200, 180, 200), 1, align='center')
        if T > s('B46'):
            an.caption_box(cv, 'ONLY A SMALL FRACTION REACH THE FALLOPIAN TUBES', 320, H - 74, show=(T - s('B46')) / .5)
    S.append(Shot(s('B44', -0.2), counter, 'cleared counter', xfade=0.4))

    # 11. exhausted
    def exhausted(cv, t, d, T):
        env.uterus_bg(cv, t * .3, pan=760)
        cv.fade((14, 10, 30), .45)
        draw_sperm(cv, 320, 200, 6.0, t, expr='tired', tail_amp=.8, tail_freq=.35, look=(0, .4))
        cv.vignette(.5)
    S.append(Shot(s('B47', -0.25), exhausted, 'exhausted', xfade=0.3))

    # 12. his tail continued beating (close on tail, slow but steady)
    def tail_beat(cv, t, d, T):
        env.uterus_bg(cv, t * .3, pan=780)
        cv.fade((14, 10, 30), .45)
        draw_sperm(cv, 620, 190, 6.0, t, expr='determined', tail_amp=2.0, tail_freq=.55, tail_len=40)
        cv.vignette(.5)
    S.append(Shot(s('B48', -0.2), tail_beat, 'tail beating'))

    # 13. destination impossibly far; quick memory of his first clumsy spin
    def far(cv, t, d, T):
        env.uterus_bg(cv, t * .3, pan=800 + t * 4)
        cv.fade((14, 10, 30), .4)
        cv.glow(560, 100, 30, hexc('#F5C66B'), .6)
        cv.disc(560, 100, 3, hexc('#FFF1BE'))
        draw_sperm(cv, 140, 270, 1.3, t, expr='determined', tail_amp=1.4)
        def memory(cv, x, y, r):
            draw_sperm(cv, x + 6, y, 1.1, t, ang=t * 6, expr='panic', tail_mode='chaotic', tail_len=14)
        thought(cv, 210, 200, 26, smooth((t - .4) / .4), memory)
        cv.vignette(.5)
    S.append(Shot(s('B49', -0.2), far, 'impossibly far'))

    # 14. the passage divides (two paths map)
    def two_paths_map(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        N = an.female_schematic(cv, 320, 150, 2.4, t, prog=0.5 + .05 * smooth(t / d))
        for sd in ('L', 'R'):
            an.highlight(cv, *N['tube%s1' % sd], 6, t)
        an.label(cv, 'FALLOPIAN TUBES', N['tubeR1'][0], N['tubeR1'][1], N['tubeR1'][0] + 30, N['tubeR1'][1] - 40, show=(t - .4) / .6)
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('B50', -0.2), two_paths_map, 'two paths map', xfade=0.3))

    # 15. "Great. Another decision." / looks left, looks right
    def decision(cv, t, d, T):
        fork_bg(cv, T, pan=900)
        lk = (0, -.2)
        if s('B52') <= T < w('B52', 'right'):
            lk = (-1, -.2)
        elif T >= w('B52', 'right'):
            lk = (1, -.2)
        draw_sperm(cv, 320, 300, 3.6, T, expr='bored' if T < s('B52') else 'confused', talk=talk(T), look=lk, blink=blink_at(T),
                   dir=1 if lk[0] >= 0 else -1)
    S.append(Shot(s('B51', -0.2), decision, 'decision'))

    # 16. turns left, changes his mind, follows the fluid toward the other passage
    def follow_flow(cv, t, d, T):
        k = t / d
        fork_bg(cv, T, pan=900, glow_side=smooth((k - .5) / .3))
        flow_arrows(cv, t, 300, 300, 490, 170, hexc('#F2AE5D'), 6) if k > .35 else None
        if k < .3:
            x = 320 - 60 * smooth(k / .3); y = 300 - 30 * smooth(k / .3); dr = -1; ex = 'smug'
        elif k < .45:
            x = 260; y = 270; dr = -1 if (k - .3) < .07 else 1; ex = 'confused'
        else:
            kk = smooth((k - .45) / .55)
            x = 260 + 230 * kk; y = 270 - 110 * kk; dr = 1; ex = 'determined'
        draw_sperm(cv, x, y, 3.0 - 1.2 * max(0, (k - .45) / .55), T, dir=dr, expr=ex, blink=blink_at(T))
        if .3 < k < .45:
            cv.text('HMM...', 260, 220, (255, 240, 220), 1, align='center')
        caption_lower(cv, 'FLUID MOVEMENT HELPS TRANSPORT SPERM', show=(k - .5) / .1, y=36)
    S.append(Shot(s('B53', -0.2), follow_flow, 'follow the fluid'))
    return S
