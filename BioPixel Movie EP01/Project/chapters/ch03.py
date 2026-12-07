"""CHAPTER 03 - THE GREAT DEPARTURE  (A25-A39)"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm, draw_person, draw_head
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower
from chapters.common import *

TITLE = 'THE GREAT DEPARTURE'
DUCT = C('#2a1f3e', '#3d2e5c', '#5a4680', '#7a66a8')


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w
    talk = lambda T: TL.talk('hero', T)

    # 1. one evening: hands, embrace, a brief kiss, camera drifts away to the window
    def evening(cv, t, d, T):
        k = t / d
        pan = smooth((k - .62) / .38) * 240
        env.bedroom_evening(cv, t)
        sub = Canvas(cv.a.copy())
        if pan:
            cv.a[:] = np.roll(cv.a, -int(pan), 1)
            env.window(cv, 380 - int(pan), 60, 560 - int(pan), 210, 'night', t)
            env.window(cv, 600 - int(pan) + 240, 60, 780 - int(pan) + 240, 210, 'night', t)
        cx = 250 - pan
        close = smooth(k / .35)
        hug = smooth((k - .3) / .2)
        wx = cx - 34 + 14 * close; mx = cx + 34 - 14 * close
        draw_person(cv, 'woman', wx, 318, 1.9, t, facing=1, outfit='woman_autumn', expr='kiss' if hug > .6 else 'content',
                    arms='hug' if hug > .5 else 'hold', head_tilt=.15 * hug, blink=blink_at(T, 1))
        draw_person(cv, 'man', mx, 318, 2.0, t, facing=-1, outfit='man_autumn', expr='kiss' if hug > .6 else 'content',
                    arms='hug_l' if hug > .5 else 'hold_l', head_tilt=-.12 * hug, blink=blink_at(T, 2))
        if hug > .6:
            cv.disc(cx, 150, 3, hexc('#ffb0b8'))
        cv.add_light(80 - pan, 190, 200, (70, 40, 20), .5)
        cv.vignette(.45)
        if k > .85:
            cv.fade((8, 10, 20), (k - .85) / .15 * .7)
    S.append(Shot(s('A25', -0.3), evening, 'intimate evening (tasteful)', xfade=0.4))

    # 2. muscular contractions begin (schematic, neutral)
    def contractions_map(cv, t, d, T):
        an.hud_bg(cv, t)
        an.male_schematic(cv, 340, 160, 2.2, t, hl='vas2', prog=0.14 + 0.05 * smooth(t / d))
        for i in range(4):
            ph = (t * 1.5 + i / 4) % 1
            p = an.male_nodes(340, 160, 2.2)
            a, b = p['vas1'], p['vas3']
            cv.ring(a[0] + (b[0] - a[0]) * ph, a[1] + (b[1] - a[1]) * ph, 6, 1, hexc('#FFD07B'))
        caption_lower(cv, 'MUSCULAR CONTRACTIONS', show=(t - .3) / .5, y=36)
        hud_frame(cv)
    S.append(Shot(s('A26', -0.25), contractions_map, 'contractions map', xfade=0.3))

    def contractions(cv, t, d, T):
        k = t / d
        env.duct_tunnel(cv, t, 40 + 60 * k * k * t, cols=C('#14304a', '#1e4a6a', '#2a6a8a', '#4a94b0'), pulse=1)
        crowd(cv, t, 60, 12, vx=20 + 80 * k, s=(0.6, 1.4), y0=60, y1=300, jitter=.3)
        apply_shake(cv, *shake(T, [(s('A26', 1.5), 5, 2), (s('A26', 3.2), 5, 2)]))
    S.append(Shot(s('A26', 1.8), contractions, 'walls contract', xfade=0.25))

    # 3. caught in the enormous current (WOW 03)
    def current(cv, t, d, T):
        hit = 0.9
        v = 0 if t < hit else 1
        env.duct_tunnel(cv, t, 100 + (t - hit) * 700 * v, cols=DUCT, pulse=1, speed_lines=v)
        crowd(cv, t, 80, 14, vx=60 + 600 * v, s=(0.7, 1.6), y0=50, y1=310)
        if t < hit:
            draw_sperm(cv, 320, 185, 3.4, t, expr='bored', tail_amp=.6, tail_freq=.2, blink=1 if t < .6 else 0)
            cv.text('Z', 360, 140 - t * 20, (220, 230, 250), 1)
        else:
            tt = t - hit
            draw_sperm(cv, 320 + 30 * math.sin(tt * 4), 185 + 25 * math.sin(tt * 6), 3.4, t, ang=tt * 9, expr='panic', tail_mode='chaotic')
            speedlines(cv, t, (200, 190, 240), 40, 4, dir=-1)
        apply_shake(cv, *shake(T, [(s('A27', -0.15) + hit, 9, 5)]))
    S.append(Shot(s('A27', -0.15), current, 'swept away'))

    # 4. "Wait! Nobody told me we were leaving today!" tracking close-up
    def wait_cry(cv, t, d, T):
        env.duct_tunnel(cv, t, 300 + t * 800, cols=DUCT, pulse=1, speed_lines=1)
        crowd(cv, t, 30, 15, vx=900, s=(1.0, 2.0), y0=40, y1=320)
        draw_sperm(cv, 300 + 10 * math.sin(t * 5), 180 + 8 * math.sin(t * 7), 5.6, t, ang=.25 * math.sin(t * 6), expr='panic', talk=talk(T),
                   tail_mode='chaotic', look=(-1, 0))
        speedlines(cv, t, (230, 220, 255), 30, 5, dir=-1, speed=1200)
        apply_shake(cv, *shake(T, [(s('A28'), 4, 2), (s('A28', 1.2), 4, 2)]))
    S.append(Shot(s('A28', -0.2), wait_cry, 'nobody told me'))

    # 5. vas deferens: map then tumbling passage
    def vas_map(cv, t, d, T):
        an.hud_bg(cv, t)
        an.male_schematic(cv, 340, 160, 2.2, t, hl='vas2', prog=0.2 + 0.32 * smooth(t / d),
                          labels=[('vas2', 'VAS DEFERENS', -90, -30, (t - .2) / .6)])
        hud_frame(cv)
    S.append(Shot(s('A29', -0.2), vas_map, 'vas deferens map', xfade=0.25))

    def vas_tumble(cv, t, d, T):
        env.duct_tunnel(cv, t, 400 + t * 600, cols=DUCT, pulse=1, speed_lines=.8)
        crowd(cv, t, 50, 16, vx=650, s=(0.7, 1.6), y0=50, y1=310)
        draw_sperm(cv, 320, 180 + 30 * math.sin(t * 3), 3.4, t, ang=t * 7, expr='scared', tail_mode='chaotic')
    S.append(Shot(s('A29', 1.6), vas_tumble, 'tumbling'))

    # 6. gland fluids join: semen
    def glands(cv, t, d, T):
        an.hud_bg(cv, t)
        an.male_schematic(cv, 340, 160, 2.2, t, prog=0.55 + 0.12 * smooth(t / d), glands=1.0,
                          labels=[('vesicle', 'SEMINAL VESICLES', 40, -30, (t - .2) / .6),
                                  ('prostate', 'PROSTATE', 60, 30, (t - .7) / .6)])
        an.caption_box(cv, 'SPERM + FLUIDS FROM GLANDS = SEMEN', 320, H - 74, show=(t - 1.4) / .5)
        hud_frame(cv)
    S.append(Shot(s('A30', -0.2), glands, 'glands semen', xfade=0.25))

    # 7. stronger and stronger
    def stronger(cv, t, d, T):
        k = t / d
        env.duct_tunnel(cv, t, 600 + t * (900 + 800 * k), cols=C('#2a1f3e', '#3d2e5c', '#4a6a9a', '#81C8BC'), pulse=2, speed_lines=1.4)
        crowd(cv, t, 90, 17, vx=900 + 900 * k, s=(0.7, 1.6), y0=40, y1=320, col=(235, 245, 250))
        speedlines(cv, t, (200, 240, 235), 50, 6, dir=-1, speed=1500)
        draw_sperm(cv, 340, 190, 3.0, t, ang=t * 10, expr='panic', tail_mode='chaotic')
        apply_shake(cv, *shake(T, [(s('A31', 0.4), 6, 3), (s('A31', 1.4), 8, 4)]))
    S.append(Shot(s('A31', -0.2), stronger, 'stronger'))

    # 8. everyone seemed to know where they were going (neat formation)
    def formation(cv, t, d, T):
        env.duct_tunnel(cv, t, 800 + t * 300, cols=C('#2a1f3e', '#3d2e5c', '#4a6a9a', '#81C8BC'), speed_lines=.4)
        for i in range(7):
            for j in range(5):
                x = 80 + i * 80 + (j % 2) * 40 + 4 * math.sin(t * 2 + i)
                y = 90 + j * 48
                draw_sperm(cv, x, y, 1.5, t + i + j, expr='serious', variant='extra', tail_len=26, look=(1, 0))
    S.append(Shot(s('A32', -0.2), formation, 'formation'))

    # 9. everyone except him (facing the wrong way)
    def except_him(cv, t, d, T):
        env.duct_tunnel(cv, t, 900 + t * 300, cols=C('#2a1f3e', '#3d2e5c', '#4a6a9a', '#81C8BC'), speed_lines=.4)
        for i in range(7):
            for j in range(5):
                if (i, j) == (3, 2):
                    continue
                x = 80 + i * 80 + (j % 2) * 40 + 4 * math.sin(t * 2 + i)
                draw_sperm(cv, x, 90 + j * 48, 1.5, t + i + j, expr='serious', variant='extra', tail_len=26,
                           look=(-1, 0) if t > .6 and abs(i - 3) < 2 else (1, 0))
        draw_sperm(cv, 340 + 4 * math.sin(t * 2), 186, 2.6, t, dir=-1, expr='confused', tail_len=30, blink=blink_at(T))
        cv.glow(340, 186, 40, (255, 255, 255), .25)
    S.append(Shot(s('A33', -0.25), except_him, 'except him'))

    # 10. "Does anybody have a map?"
    def map_q(cv, t, d, T):
        env.duct_tunnel(cv, t, 1000 + t * 200, cols=C('#2a1f3e', '#3d2e5c', '#4a6a9a', '#81C8BC'))
        draw_sperm(cv, 300, 200, 6.0, t, dir=-1, expr='confused', talk=talk(T), look=(.4, -.6), tail_amp=1.4)

        def mp(cv, x, y, r):
            cv.rect(x - 14, y - 10, x + 14, y + 10, hexc('#f4e2b0'))
            for k in range(3):
                cv.line(x - 14 + k * 9, y - 10, x - 14 + k * 9, y + 10, hexc('#c9a870'))
            cv.polyline([(x - 10, y + 6), (x - 2, y - 2), (x + 4, y + 3), (x + 10, y - 6)], hexc('#b94d37'))
            cv.text('?', x + 7, y - 9, hexc('#b94d37'))
        thought(cv, 440, 100, 26, smooth(t / .4), mp)
    S.append(Shot(s('A34', -0.2), map_q, 'map?'))

    # 11. carried toward a different world: route end, neutral medical dissolve male -> female
    def carried(cv, t, d, T):
        k = t / d
        an.hud_bg(cv, t, 'blue' if k < .5 else 'pink')
        if k < .45:
            an.male_schematic(cv, 340, 160, 2.2, t, prog=0.7 + 0.3 * smooth(k / .4),
                              labels=[('urethra2', 'URETHRA', -70, 40, (t - .2) / .6)])
        else:
            kk = smooth((k - .45) / .25)
            tmp = Canvas(cv.a.copy())
            an.body_silhouette(tmp, 320, 340, 300, 'male')
            an.body_silhouette(cv, 320, 340, 300, 'female')
            tmp.dissolve(cv, kk)
            cv.a[:] = tmp.a
            if kk >= 1:
                x, y = an.pelvis_point(320, 340, 300)
                an.highlight(cv, x, y - 4, 8, t, hexc('#FFD07B'))
                an.label(cv, 'FEMALE REPRODUCTIVE TRACT', x, y - 4, x + 80, y - 70, show=(k - .72) / .2)
        an.caption_box(cv, 'A COMPLETELY DIFFERENT BIOLOGICAL WORLD', 320, H - 74, show=(k - .5) / .15)
        hud_frame(cv, hexc('#63CFEB') if k < .5 else hexc('#f0a8c0'))
    S.append(Shot(s('A35', -0.2), carried, 'route to new world', xfade=0.25))

    # 12. millions of tiny swimmers (huge wide)
    def millions(cv, t, d, T):
        cv.a[:] = vgradient(C('#1e1028', '#3a2248', '#5a2a4a', '#814F63'), 0, H, noise=.1, ox=t * 10)
        crowd(cv, t, 260, 18, vx=70, vy=-6, s=(0.35, 1.0), y0=20, y1=340, jitter=.3, col=(240, 230, 240), out=(110, 80, 110))
        cv.vignette(.4)
    S.append(Shot(s('A36', -0.25), millions, 'millions', xfade=0.25))

    # 13. one uncertain destination
    def destination(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        an.female_schematic(cv, 320, 170, 2.3, t)
        k = smooth(t / .5)
        cv.text('?', 320, 40, hexc('#FFD07B'), int(2 + 3 * k), align='center', shadow=(20, 10, 20))
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('A37', -0.2), destination, 'uncertain destination', xfade=0.25))

    # 14. one extremely confused little adventurer
    def confused(cv, t, d, T):
        cv.a[:] = vgradient(C('#1e1028', '#3a2248', '#5a2a4a', '#814F63'), 0, H, noise=.1, ox=t * 10)
        crowd(cv, t, 60, 19, vx=90, s=(0.6, 1.2), y0=20, y1=340, dim=((30, 16, 40), .4))
        z = 5.0 + 1.5 * smooth(t / d)
        draw_sperm(cv, 330, 190, z, t, dir=-1, expr='confused', look=(.5, -.5), tail_amp=1.4, blink=blink_at(T))
        cv.text('?', 400, 100, (255, 255, 255), 3, shadow=(30, 10, 30))
    S.append(Shot(s('A38', -0.15), confused, 'confused adventurer'))

    # 15. his greatest journey had officially begun
    def begun(cv, t, d, T):
        cv.a[:] = vgradient(C('#1e1028', '#3a2248', '#5a2a4a', '#814F63'), 0, H, noise=.1, ox=t * 30)
        crowd(cv, t, 70, 20, vx=200, s=(0.6, 1.4), y0=20, y1=340)
        k = t / d
        turn = k > .25
        draw_sperm(cv, 300 + 120 * ease_in((k - .5) / .5), 190, 4.0, t, dir=1 if turn else -1,
                   expr='determined' if turn else 'confused', tail_amp=3, tail_freq=1.3 if turn else .5, blink=blink_at(T))
        if k > .5:
            speedlines(cv, t, (255, 230, 240), 20, 7, dir=-1)
        if k > .88:
            cv.fade((255, 255, 255), (k - .88) / .12)
    S.append(Shot(s('A39', -0.2), begun, 'journey begun'))
    return S
