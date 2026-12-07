"""CHAPTER 05 - THE MUCUS MAZE  (B19-B33)"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower
from chapters.common import *

TITLE = 'THE MUCUS MAZE'
MAZE_SW = dict(col=(235, 250, 245), out=(40, 90, 90))


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w
    talk = lambda T: TL.talk('hero', T)
    ctalk = lambda T: TL.talk('companion', T)

    # 1. passage into the cervix (navigation)
    def cervix_map(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        an.female_schematic(cv, 320, 150, 2.4, t, hl='cervix', prog=0.12 + 0.12 * smooth(t / d),
                            labels=[('cervix', 'CERVIX', -110, -10, (t - .8) / .6)])
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('B19', -0.15), cervix_map, 'map cervix', xfade=0.3))

    # 2. the entrance: not easy
    def entrance(cv, t, d, T):
        env.maze_bg(cv, t, pan=0)
        cv.fade((10, 30, 34), .3)
        draw_sperm(cv, 200 + 20 * smooth(t / d), 200, 4.0, t, expr='scared', look=(1, -.3), tail_amp=1.2, blink=blink_at(T))
        cv.text('GULP', 250, 130, (220, 250, 240), 1)
    S.append(Shot(s('B20', -0.2), entrance, 'entrance', xfade=0.25))

    # 3. complicated network of cervical mucus (pan reveal)
    def network(cv, t, d, T):
        env.maze_bg(cv, t, pan=t * 60)
        crowd(cv, t, 30, 50, vx=25, s=(0.5, 0.9), **MAZE_SW)
        draw_sperm(cv, 260, 220, 1.8, t, expr='wonder', look=(1, -.4), blink=blink_at(T))
        an.label(cv, 'CERVICAL MUCUS', 420, 120, 470, 60, show=(t - .6) / .6)
    S.append(Shot(s('B21', -0.25), network, 'mucus network'))

    # 4. an enormous living maze (camera cranes up/out)
    def living_maze(cv, t, d, T):
        env.maze_bg(cv, t, pan=300 + t * 20, panY=t * 40)
        env.maze_landmark(cv, 470 - t * 20, 120 + t * 8, t, 1.2)
        draw_sperm(cv, 200, 260 - t * 10, 1.2, t, expr='wonder')
        cv.vignette(.35)
    S.append(Shot(s('B22', -0.2), living_maze, 'living maze'))

    # 5. introduces the fellow swimmer
    def meet(cv, t, d, T):
        env.maze_bg(cv, t, pan=420)
        k = smooth((t - .4) / .6)
        draw_sperm(cv, 430, 200, 4.0, t, dir=-1, variant='companion', expr='serious', look=(-1, 0), blink=blink_at(T, 3))
        draw_sperm(cv, 210, 205, 4.0, t, dir=1 if k > .5 else -1, expr='smug' if k > .5 else 'neutral', look=(1, 0), blink=blink_at(T))
    S.append(Shot(s('B23', -0.2), meet, 'meet companion', xfade=0.25))

    # 6. "Follow me. I have an excellent sense of direction."
    def follow(cv, t, d, T):
        env.maze_bg(cv, t, pan=440)
        draw_sperm(cv, 250, 200, 5.4, t, expr='smug', talk=talk(T), look=(.5, -.4), blink=blink_at(T))
        draw_sperm(cv, 520, 190, 3.2, t, dir=-1, variant='companion', expr='serious' if t < 1.2 else 'annoyed', look=(-1, 0), blink=blink_at(T, 3))
    S.append(Shot(s('B24', -0.2), follow, 'follow me'))

    # 7. navigation montage: passing the same landmark (WOW 06)
    def montage(cv, t, d, T):
        loop = d / 3
        n = int(t // loop); tt = t % loop
        pan = 600 + n * 37
        env.maze_bg(cv, t, pan=pan + tt * 40)
        lx = 520 - tt / loop * 600
        env.maze_landmark(cv, lx, 150, t, 1.3)
        hx = 140 + tt / loop * 280
        draw_sperm(cv, hx, 220, 2.8, t, expr='smug', tail_amp=2.5, tail_freq=1.3)
        draw_sperm(cv, hx - 110, 230, 2.8, t, variant='companion', expr=['serious', 'annoyed', 'annoyed'][min(n, 2)], tail_amp=2.5, tail_freq=1.3,
                   look=(.4, -.6) if tt > loop * .5 else (1, 0))
        # map insert with looping route
        cv.rect(470, 40, 620, 140, (10, 30, 34)); cv.rect(470, 40, 620, 41, hexc('#81C8BC'))
        cx, cy = 545, 95
        pts = []
        for i in range(int(60 * (n + tt / loop) / 3) + 1):
            a = i / 20 * 6.283
            pts.append((cx + 32 * math.cos(a) + i * .15, cy + 22 * math.sin(a)))
        if len(pts) > 1:
            cv.polyline(pts, hexc('#FFD07B'))
        cv.disc(cx + 32, cy, 3, hexc('#f6ffb8'))
        cv.text(f'LAP {n + 1}', 478, 46, hexc('#CBF3EA'))
        if tt < .35:
            cv.text(f'{n + 1}', lx, 100, (255, 255, 255), 3, align='center', shadow=(10, 30, 30))
    S.append(Shot(s('B25', -0.25), montage, 'lost montage', xfade=0.2))

    # 8. "We've passed this spot three times!"
    def three(cv, t, d, T):
        env.maze_bg(cv, t, pan=720)
        env.maze_landmark(cv, 330, 90, t, 1.1)
        draw_sperm(cv, 430, 210, 5.4, t, dir=-1, variant='companion', expr='annoyed', talk=ctalk(T), look=(-1, 0), blink=blink_at(T, 3))
        draw_sperm(cv, 160, 230, 3.0, t, expr='neutral', look=(1, -.6))
        apply_shake(cv, *shake(T, [(s('B26', .9), 4, 2)]))
    S.append(Shot(s('B26', -0.2), three, 'three times'))

    # 9. "Exactly. I'm checking for shortcuts."
    def shortcuts(cv, t, d, T):
        env.maze_bg(cv, t, pan=740)
        draw_sperm(cv, 230, 205, 5.6, t, expr='smug', talk=talk(T), look=(-.6, -.6), blink=blink_at(T))
        draw_sperm(cv, 500, 200, 3.2, t, dir=-1, variant='companion', expr='annoyed', look=(-1, 0), blink=1 if 1.0 < t < 1.6 else 0)
        if t > 1.0:
            cv.text('...', 500, 150, (230, 250, 245), 2)
    S.append(Shot(s('B27', -0.2), shortcuts, 'shortcuts'))

    # 10. around ovulation mucus becomes more favourable (fibres align into channels)
    def ovulation_mucus(cv, t, d, T):
        k = smooth(t / d)
        env.maze_bg(cv, t, pan=800 + t * 30, clarity=k)
        crowd(cv, t, 20 + int(30 * k), 51, vx=20 + 120 * k, s=(0.5, 1.0), jitter=.4 * (1 - k), **MAZE_SW)
        caption_lower(cv, 'AROUND OVULATION, CERVICAL MUCUS BECOMES MORE FAVORABLE', show=(t - .3) / .5, y=36)
    S.append(Shot(s('B28', -0.2), ovulation_mucus, 'mucus changes', xfade=0.25))

    # 11. some pass, many never make it beyond
    def some_pass(cv, t, d, T):
        env.maze_bg(cv, t, pan=900 + t * 30, clarity=.8)
        crowd(cv, t, 30, 52, vx=160, s=(0.6, 1.0), **MAZE_SW)
        crowd(cv, t, 30, 53, vx=4, s=(0.6, 1.0), limp_frac=1.0, col=(150, 190, 185), out=(30, 70, 70), jitter=.1)
    S.append(Shot(s('B29', -0.2), some_pass, 'some pass'))

    # 12. finds a passage
    def found(cv, t, d, T):
        env.maze_bg(cv, t, pan=1000, clarity=.6)
        cv.glow(520, 180, 90, hexc('#f2ffd8'), .7)
        cv.ellipse(520, 180, 30, 46, hexc('#f6ffe8'))
        draw_sperm(cv, 330, 190, 4.2, t, expr='happy', look=(1, 0), blink=blink_at(T))
        cv.text('!', 340, 120, (255, 255, 255), 3)
    S.append(Shot(s('B30', -0.2), found, 'passage found', xfade=0.25))

    # 13. companion disappeared into the crowd
    def gone(cv, t, d, T):
        env.maze_bg(cv, t, pan=1000, clarity=.6)
        crowd(cv, t, 40, 54, vx=180, s=(0.8, 1.4), **MAZE_SW)
        k = t / d
        draw_sperm(cv, 330, 190, 4.2, t, dir=-1 if k > .25 else 1, expr='happy' if k < .4 else 'sad', look=(-1, 0) if k < .7 else (-.3, .4),
                   blink=blink_at(T))
        if k < .3:
            cv.text('HEY, LOOK!', 300, 120, (255, 255, 255), 1)
    S.append(Shot(s('B31', -0.2), gone, 'companion gone'))

    # 14. completely alone (emotional pause)
    def alone(cv, t, d, T):
        env.maze_bg(cv, t * .3, pan=1050, clarity=.6)
        cv.fade((10, 20, 26), .55)
        cv.glow(320, 220, 70, hexc('#CBF3EA'), .3)
        draw_sperm(cv, 320, 220, 1.6 + .4 * smooth(t / d), t, expr='lonely', tail_amp=.6, tail_freq=.3, blink=blink_at(T))
        cv.vignette(.6)
    S.append(Shot(s('B32', -0.2), alone, 'alone', xfade=0.4))

    # 15. but he kept moving
    def kept(cv, t, d, T):
        env.maze_bg(cv, t, pan=1050 + t * 60, clarity=.7)
        cv.fade((10, 20, 26), .35 * (1 - t / d))
        draw_sperm(cv, 300 + 120 * ease_in(t / d), 220, 2.4, t, expr='determined', tail_amp=2.5, tail_freq=1.2)
    S.append(Shot(s('B33', -0.15), kept, 'kept moving'))
    return S
