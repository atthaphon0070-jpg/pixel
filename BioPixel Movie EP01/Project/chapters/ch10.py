"""CHAPTER 10 - HELLO, WORLD!  (C44-end): birth (respectful, off-screen), newborn, recap, finale + end title"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_person, draw_bust, draw_head, draw_baby, draw_sperm, draw_egg
from bp import env, anatomy as an
from bp.embryo import draw_embryo, draw_fetus, womb, cord
from bp.film import Shot, blink_at, caption_lower, time_marker
from chapters.common import *
from chapters.ch08 import cluster

TITLE = 'HELLO, WORLD!'
SKIN = C('#c88a6a', '#e8b08c', '#f6c9a6', '#ffe0c4')


def wall_clock(cv, x, y, r, hours):
    cv.disc(x, y, r + 2, hexc('#3a3a44')); cv.disc(x, y, r, (250, 250, 246))
    for k in range(12):
        a = k / 12 * 6.283
        cv.px(x + (r - 3) * math.cos(a), y + (r - 3) * math.sin(a), hexc('#3a3a44'))
    ah = hours / 12 * 6.283 - 1.5708; am = (hours % 1) * 6.283 - 1.5708
    cv.line(x, y, x + r * .5 * math.cos(ah), y + r * .5 * math.sin(ah), hexc('#1a1420'), 2)
    cv.line(x, y, x + r * .8 * math.cos(am), y + r * .8 * math.sin(am), hexc('#1a1420'))


def space_bg(cv, t, cols):
    cv.a[:] = radial(cols, 320, 180, 460, noise=.1)
    env.particles_bg(cv, t, [hexc('#FFF1BE'), hexc('#A479B1'), hexc('#8ac8f0')], 70, 6, 5)


def hospital_bed(cv, x0, x1, y):
    cv.rect(x0, y, x1, y + 50, hexc('#e8eef2')); cv.rect(x0, y, x1, y + 6, hexc('#ffffff'))
    cv.rect(x0 - 6, y - 40, x0, y + 70, hexc('#8a9aa6')); cv.rect(x1, y - 10, x1 + 6, y + 70, hexc('#8a9aa6'))


def mother_with_baby(cv, T, t, x, y, u, expr='cry_happy', baby_expr='calm', tears=.6, baby_eyes=0.0):
    draw_bust(cv, 'woman', x, y, u, outfit='woman_gown', t=t, facing=1, expr=expr, tears=tears, blink=blink_at(T, 1),
              look=(.6, .8), tilt=.12)
    # arms cradling (sleeves) + baby
    bx, by = x + 9 * u, y + 25 * u
    draw_baby(cv, bx, by, u * .95, t, expr=baby_expr, eyes=baby_eyes)
    cv.capsule(x - 9 * u, y + 30 * u, bx + 8 * u, by + 9 * u, 3.6 * u + 1, hexc('#1a1420'))
    cv.capsule(x - 9 * u, y + 30 * u, bx + 8 * u, by + 9 * u, 3.6 * u, hexc('#b8d0dc'))
    cv.disc(bx + 9 * u, by + 8 * u, 2.4 * u, SKIN[2])


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w

    # 1. around forty weeks: night, she wakes
    def arrived(cv, t, d, T):
        env.bedroom_evening(cv, t)
        draw_person(cv, 'woman', 260, 330, 2.1, t, facing=1, outfit='woman_maternity', belly=1.0,
                    expr='surprise' if t > 1.6 else 'content', arms='belly', blink=blink_at(T, 1))
        time_marker(cv, 'WEEK 40', '(ABOUT 38 WEEKS AFTER FERTILIZATION)', show=(t - .2) / .5)
    S.append(Shot(s('C44', -0.15), arrived, 'week 40', xfade=0.3))

    # 2. contractions began (bust, pulse rings, he supports)
    def contractions(cv, t, d, T):
        cv.fill(hexc('#2a2034'))
        cv.add_light(420, 60, 200, (80, 60, 40), .5)
        wave = pulse(t, .6) ** 3
        draw_bust(cv, 'man', 430, 150, 5.0, outfit='man_home', t=t, facing=-1, expr='worry', look=(-1, .3), blink=blink_at(T, 2))
        draw_bust(cv, 'woman', 250, 165, 5.4, outfit='woman_maternity', t=t, facing=1, expr='pain' if wave > .3 else 'worry',
                  blink=blink_at(T, 1))
        for k in range(3):
            r = 20 + ((t * 30 + k * 20) % 60)
            cv.ring(250, 330, r, 1, (255, 200, 200), alpha=max(0, .6 - r / 120))
    S.append(Shot(s('C45', -0.2), contractions, 'contractions'))

    # 3. at the hospital: excitement + fear (corridor walk)
    def hospital(cv, t, d, T):
        env.hospital_corridor(cv, t, pan=t * 30)
        draw_person(cv, 'woman', 280, 330, 1.9, t, facing=1, walk=t * .7, outfit='woman_maternity', belly=1.0, expr='worry', arms='belly')
        draw_person(cv, 'man', 335, 330, 2.0, t, facing=1, walk=t * .7 + .5, outfit='man_autumn', expr='worry', arms='hold_l')
        cv.rect(450, 270, 488, 300, hexc('#814F63'))
        cv.text('!', 360, 150, (255, 230, 120), 2); cv.text('?', 250, 150, (180, 220, 255), 2)
    S.append(Shot(s('C46', -0.2), hospital, 'hospital', xfade=0.3))

    # 4. hours passed (he waits; clock spins; window night -> dawn)
    def hours(cv, t, d, T):
        k = clamp(t / d)
        env.interior(cv, ('#b8cad0', '#d6e2e6'), ('#8aa0a8', '#6a8088'), 284)
        cv.rect(440, 60, 590, 190, lerpc(hexc('#1b2140'), hexc('#f0b080'), k))
        cv.rect(436, 56, 594, 60, (240, 240, 240)); cv.rect(436, 190, 594, 194, (240, 240, 240)); cv.rect(513, 60, 517, 190, (240, 240, 240))
        wall_clock(cv, 300, 90, 26, 1 + 7 * smooth(k))
        cv.rect(120, 250, 380, 262, hexc('#5a6a74'))
        draw_person(cv, 'man', 240, 330, 2.0, t, facing=1, sit=True, outfit='man_autumn', expr='worry', arms='chest',
                    blink=blink_at(T, 2), bob=.6 * math.sin(t * 5))
    S.append(Shot(s('C47', -0.25), hours, 'hours passed', xfade=0.3))

    # 5. silence ... then a cry fills the room (door from corridor)
    t_cry = w('C48', 'cry')

    def cry(cv, t, d, T):
        env.hospital_corridor(cv, 0, pan=0)
        cv.rect(250, 70, 390, 300, hexc('#6a8a9a')); cv.rect(258, 78, 382, 300, hexc('#8ab0c0'))
        cv.rect(300, 110, 340, 150, (210, 236, 246))
        cv.text('DELIVERY ROOM', 320, 60, hexc('#3a4a54'), 1, align='center', shadow=None)
        stood = T > t_cry + .2
        draw_person(cv, 'man', 180, 340, 2.2, t, facing=1, outfit='man_autumn', expr='surprise' if stood else 'worry',
                    arms='reach' if stood else 'chest', blink=blink_at(T, 2))
        if T > t_cry:
            k = clamp((T - t_cry) / .4)
            cv.add_light(320, 130, 160 * k, (255, 240, 200), .7)
            cv.text('WAAAH!', 320, 30 + 4 * math.sin(T * 30), (255, 250, 240), 3, align='center', shadow=(60, 70, 90))
        if T < t_cry:
            cv.fade((0, 0, 0), .25)
    S.append(Shot(s('C48', -0.9), cry, 'a cry', xfade=0.5))

    # 6. the baby had arrived (delivery room, morning light)
    def baby_arrived(cv, t, d, T):
        env.delivery_room(cv, t, light=1)
        hospital_bed(cv, 150, 470, 250)
        mother_with_baby(cv, T, t, 260, 170, 4.0, expr='cry_happy', baby_expr='cry' if t < 1.0 else 'calm')
        draw_person(cv, 'man', 520, 340, 2.2, t, facing=-1, outfit='man_autumn', expr='smile', arms='chest', blink=blink_at(T, 2))
        cv.add_light(530, 110, 220, (255, 220, 160), .4)
    S.append(Shot(s('C49', -0.2), baby_arrived, 'baby arrived', xfade=0.6, white=False))

    # 7. mother holds newborn close
    def hold(cv, t, d, T):
        cv.a[:] = radial(C('#fff0dc', '#f4d6c0', '#d8b8b0'), 400, 80, 460)
        mother_with_baby(cv, T, t, 280, 120, 6.2, expr='content', tears=.4)
    S.append(Shot(s('C50', -0.2), hold, 'hold close', xfade=0.3))

    # 8. father smiled through tears
    def father(cv, t, d, T):
        cv.a[:] = radial(C('#fff0dc', '#e8d0c0', '#b8a0a8'), 200, 60, 460)
        draw_bust(cv, 'man', 320, 150, 7.0, outfit='man_autumn', t=t, facing=0, expr='smile', tears=clamp(t / 1.0), blink=blink_at(T, 2))
    S.append(Shot(s('C51', -0.2), father, 'father tears'))

    # 9. tiny hand wraps around his finger
    def finger(cv, t, d, T):
        cv.a[:] = radial(C('#fbe6d0', '#f0c8b0', '#c89a90'), 320, 180, 400)
        k = smooth(clamp((T - w('C52', 'wrapped')) / .8))
        # father's finger from the right
        cv.capsule(700, 220, 330, 190, 26, hexc('#1a1420')); cv.capsule(700, 220, 330, 190, 25, hexc('#d8a080'))
        cv.ellipse(338, 186, 10, 7, hexc('#f0c0a8'))
        # baby hand from the left
        hx = 200 + 90 * smooth(clamp(t / 1.2))
        cv.capsule(-40, 250, hx, 215, 30, hexc('#1a1420')); cv.capsule(-40, 250, hx, 215, 29, hexc('#f4c8b0'))
        for i in range(4):
            a = -0.9 + i * .45
            fx0, fy0 = hx + 18 * math.cos(a), 205 + 18 * math.sin(a)
            fx1 = fx0 + 26 * (1 - k) * math.cos(a) + k * (20 + i * 4)
            fy1 = fy0 + 26 * (1 - k) * math.sin(a) - k * (30 - i * 4)
            cv.capsule(fx0, fy0, fx1, fy1, 8, hexc('#1a1420')); cv.capsule(fx0, fy0, fx1, fy1, 7, hexc('#ffd8c0'))
        if k > .9:
            cv.glow(330, 195, 60, hexc('#ffe6a3'), .4)
    S.append(Shot(s('C52', -0.2), finger, 'finger grasp', xfade=0.3))

    # 10. opens its eyes: wonderfully confused expression
    def eyes(cv, t, d, T):
        cv.a[:] = radial(C('#fff6e8', '#f4dcc8', '#d8b8b0'), 320, 160, 420)
        op = T > w('C53', 'opened')
        conf = T > w('C53', 'confused')
        draw_baby(cv, 320, 170, 13, t, expr='confused' if conf else 'calm', eyes=1.0 if op else 0.0)
    S.append(Shot(s('C53', -0.2), eyes, 'confused baby'))

    # 11. somehow it looked familiar (split: baby | our hero)
    def familiar(cv, t, d, T):
        cv.a[:] = radial(C('#fff6e8', '#f4dcc8', '#d8b8b0'), 160, 180, 360)
        draw_baby(cv, 160, 170, 9, t, expr='confused', eyes=1.0)
        k = smooth(clamp(t / .6))
        x0 = int(320 + 320 * (1 - k))
        sub = Canvas()
        space_bg(sub, t, C('#2a2048', '#3F365C', '#5a4a7a'))
        draw_sperm(sub, 500, 185, 5.0, t, expr='confused', look=(-.5, -.3), tail_amp=1.2, blink=blink_at(T, 3))
        cv.a[:, x0:] = sub.a[:, x0:]
        cv.rect(x0 - 2, 0, x0 + 1, H, (255, 241, 221))
    S.append(Shot(s('C54', -0.2), familiar, 'familiar', xfade=0.2))

    # 12. recap montage: cells -> fertilization -> development -> pregnancy -> birth
    t55 = s('C55')
    marks = [t55, w('C55', 'incredible'), w('C55', 'development'), w('C55', 'pregnancy'), w('C55', 'birth'), w('C55', 'countless')]

    def recap(cv, t, d, T):
        i = max(k for k in range(len(marks)) if T >= marks[k] - .05) if T >= marks[0] - .05 else 0
        lt = T - marks[i]
        if i == 0:      # millions of cells
            space_bg(cv, T, C('#1a2a48', '#203a5a', '#2a4a6a'))
            crowd(cv, T, 70, 5, vx=80, s=(0.5, 1.0))
            draw_sperm(cv, 320, 190, 3.6, T, expr='determined', tail_mode='fast')
            lab = 'MILLIONS OF CELLS'
        elif i == 1:    # fertilization
            env.egg_space(cv, T)
            draw_egg(cv, 360, 180, 110, T, face=.6, eyes_open=1.0)
            draw_sperm(cv, 210 + 30 * smooth(lt / 1.2), 180, 2.6, T, expr='joy', tail_mode='fast')
            if lt > 1.2:
                cv.add_light(250, 180, 160, (255, 240, 200), clamp((lt - 1.2) / .5))
            lab = 'FERTILIZATION'
        elif i == 2:    # development
            env.embryo_space(cv, T)
            n = [2, 4, 8, 16][min(3, int(lt / .5))]
            cluster(cv, 320, 180, n, 70, T)
            lab = 'DEVELOPMENT'
        elif i == 3:    # pregnancy
            env.womb_bg(cv, T)
            pc = womb(cv, 320, 185, 150, T)
            ns = draw_fetus(cv, 305, 185 + 9 * 3.6, 3.6, 26, T, kick=(T % 1.6) / 1.6)
            cord(cv, pc, ns, T)
            lab = 'PREGNANCY'
        elif i == 4:    # birth
            cv.a[:] = radial(C('#fff0dc', '#f4d6c0', '#d8b8b0'), 400, 80, 460)
            mother_with_baby(cv, T, T, 280, 120, 6.2, expr='content', tears=.3)
            lab = 'BIRTH'
        else:           # countless events working together: 2x2 grid
            space_bg(cv, T, C('#2a2048', '#3F365C', '#5a4a7a'))
            for j, (gx, gy) in enumerate(((160, 95), (480, 95), (160, 265), (480, 265))):
                cv.rect(gx - 150, gy - 80, gx + 150, gy + 80, (20, 14, 30))
                cv.rect(gx - 147, gy - 77, gx + 147, gy + 77, [hexc('#203a5a'), hexc('#4a3a60'), hexc('#a8687a'), hexc('#f4d6c0')][j])
            draw_sperm(cv, 160, 95, 2.2, T, expr='happy')
            draw_egg(cv, 480, 95, 50, T, face=.6, eyes_open=1.0)
            cluster(cv, 160, 265, 16, 44, T)
            draw_baby(cv, 480, 260, 4.5, T, expr='smile', eyes=1.0)
            lab = None
        if lab:
            an.caption_box(cv, lab, 320, 34, show=lt / .3, scale=2)
    S.append(Shot(t55 - 0.2, recap, 'recap', xfade=0.4))

    # 13. not by one little swimmer alone: 23 + 23 chromosomes
    t56 = s('C56')

    def genes(cv, t, d, T):
        space_bg(cv, T, C('#2a2048', '#3F365C', '#5a4a7a'))
        if T < w('C56', 'genetic'):
            draw_sperm(cv, 320, 190, 4.0, t, expr='smug' if t > .8 else 'neutral', tail_amp=1.5, blink=blink_at(T, 3))
            cv.text('JUST ME?', 360, 120, (255, 240, 220), 1) if t > .8 else None
            return
        lt = T - w('C56', 'genetic')
        k = smooth(clamp((lt - 2.2) / 1.6))
        draw_bust(cv, 'woman', 110, 130, 3.6, outfit='woman_home', t=t, facing=1, expr='smile', blink=blink_at(T, 1))
        draw_bust(cv, 'man', 530, 125, 3.8, outfit='man_home', t=t, facing=-1, expr='smile', blink=blink_at(T, 2))
        n = min(23, lt * 20)
        chromosome_grid(cv, 200 + 80 * k, 250, n, hexc('#f4a6b8'), t=t)
        chromosome_grid(cv, 440 - 80 * k, 250, n, hexc('#8ac8f0'), t=t)
        cv.text('23', 200 + 80 * k, 200, hexc('#f4a6b8'), 2, align='center')
        cv.text('23', 440 - 80 * k, 200, hexc('#8ac8f0'), 2, align='center')
        if k > .95:
            cv.text('= 46', 320, 310, (255, 241, 221), 2, align='center')
            draw_baby(cv, 320, 120, 4.2, t, expr='smile', eyes=1.0)
    S.append(Shot(t56 - 0.2, genes, 'genes', xfade=0.4))

    # 14. a little adventure became something greater: family at sunrise window (to the end)
    t57 = s('C57')
    t_end_title = e('C62') + 0.5

    def family(cv, t, d, T):
        env.interior(cv, ('#e8c8b0', '#f6dcc4'), ('#a07a68', '#7a5a4a'), 284)
        env.window(cv, 170, 40, 470, 250, 'sunrise', T, frame=hexc('#f0e6da'))
        cv.add_light(320, 140, 320, (255, 200, 130), .55)
        z = 1 + .25 * smooth(clamp((T - s('C61')) / 3.0))
        def P(x, y):
            return 320 + (x - 320) * z, 180 + (y - 180) * z
        mx, my = P(275, 345); fx, fy = P(375, 345)
        draw_person(cv, 'man', fx, fy, 2.3 * z, T, facing=-1, outfit='man_home', expr='smile', arms='hug_l', blink=blink_at(T, 2))
        draw_person(cv, 'woman', mx, my, 2.2 * z, T, facing=1, outfit='woman_home', expr='content', arms='cradle', blink=blink_at(T, 1))
        bx, by = P(296, 214)
        draw_baby(cv, bx, by, 3.3 * z, T, expr='smile' if T > s('C61') else 'calm', eyes=1.0 if T > s('C58') else 0.0)
        # heartbeat on "a new heartbeat"
        if s('C59') - .1 < T < s('C60'):
            cv.glow(bx, by + 10 * z, 30 * z, hexc('#ff8090'), .4 * pulse(T, 1.6) ** 4)
        # hero cameo silhouette fading out on "little adventure"
        if T < s('C58'):
            a = 1 - smooth(clamp((T - t57) / 3.5))
            if a > 0:
                draw_sperm(cv, 520, 90, 2.0, T, expr='happy', alpha=a * .8)
        # end title
        if T > t_end_title:
            lt = T - t_end_title
            cv.fade((10, 8, 16), .7 * smooth(clamp(lt / 1.2)))
            if lt < 3.2:
                a = smooth(clamp(lt / .8)) * (1 - smooth(clamp((lt - 2.6) / .6)))
                cv.text('THE JOURNEY OF LIFE', W / 2, 160, (255, 241, 221), 3, align='center', shadow=(40, 20, 30), alpha=a)
            else:
                a = smooth(clamp((lt - 3.2) / .8)) * (1 - smooth(clamp((lt - 6.2) / .6)))
                cv.text('BIOPIXEL', W / 2, 150, (255, 241, 221), 3, align='center', shadow=(40, 20, 30), alpha=a)
                cv.text('BY BOXER', W / 2, 180, (245, 198, 107), 2, align='center', shadow=(40, 20, 30), alpha=a)
            cv.fade((0, 0, 0), smooth(clamp((T - (TL.duration - 1.0)) / .9)))
    S.append(Shot(t57 - 0.2, family, 'family sunrise', xfade=0.8))
    return S
