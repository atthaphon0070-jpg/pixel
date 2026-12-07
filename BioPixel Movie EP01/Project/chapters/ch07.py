"""CHAPTER 07 - THE GOLDEN EGG  (B54-B87): ovulation, reveal, fertilization"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm, draw_egg, draw_sperm_simple, HERO_COLS
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower
from chapters.common import *

TITLE = 'THE GOLDEN EGG'
GOLD = hexc('#F5C66B'); WARM = hexc('#FFF1BE')
SW = dict(col=(245, 238, 230), out=(90, 70, 90))


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w
    talk = lambda T: TL.talk('hero', T)
    etalk = lambda T: TL.talk('egg', T)

    # 1. ovulation: the ovary releases an egg
    def ovulation(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        N = an.female_schematic(cv, 320, 150, 2.4, t, hl='ovaryR')
        ox, oy = N['ovaryR']; fx, fy = N['tubeR2']
        k = smooth((t - .6) / 1.2)
        ex, ey = ox + (fx - ox) * k * .6, oy + (fy - oy) * k * .6 - 8 * math.sin(k * 3.14)
        cv.glow(ex, ey, 20, GOLD, .9)
        cv.disc(ex, ey, 4, WARM)
        if .2 < t < 1.0:
            burst(cv, ox, oy, t - .2, .5, GOLD, 10, 18)
        an.label(cv, 'OVARY', ox, oy, ox + 40, oy + 50, show=(t - .2) / .6)
        an.caption_box(cv, 'OVULATION: AN EGG IS RELEASED', 320, H - 74, show=(t - 1.0) / .5)
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('B54', -0.15), ovulation, 'ovulation', xfade=0.3))

    # 2. the egg waits in the fallopian tube
    def egg_in_tube(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        N = an.female_schematic(cv, 320, 150, 2.4, t)
        fx, fy = N['tubeR2']; ax, ay = N['ampullaR']
        k = smooth(t / (d * .7))
        ex, ey = fx + (ax - fx) * k, fy + (ay - fy) * k
        cv.glow(ex, ey, 20, GOLD, .9); cv.disc(ex, ey, 4, WARM)
        an.label(cv, 'FALLOPIAN TUBE', ax, ay, ax + 10, ay - 50, show=(t - .2) / .6)
        an.caption_box(cv, 'FERTILIZATION COMMONLY OCCURS HERE', 320, H - 74, show=(t - 1.0) / .5)
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('B55', -0.2), egg_in_tube, 'egg in tube'))

    # 3. capacitation
    def capacitation(cv, t, d, T):
        k = t / d
        env.oviduct_bg(cv, t, pan=t * 90, warm=0)
        crowd(cv, t, 8, 70, vx=60, s=(0.7, 1.1), y0=80, y1=280, **SW)
        draw_sperm(cv, 320, 180, 4.2, t, expr='determined', tail_mode='fast' if k > .5 else 'normal', tail_amp=3,
                   membrane_shimmer=smooth(k / .4), blink=blink_at(T))
        an.label(cv, 'CAPACITATION', 340, 160, 420, 90, show=(t - .6) / .6)
        caption_lower(cv, 'MEMBRANE + MOVEMENT CHANGES', show=(t - 2.0) / .5, y=60)
    S.append(Shot(s('B56', -0.2), capacitation, 'capacitation', xfade=0.3))

    def prepare(cv, t, d, T):
        env.oviduct_bg(cv, t, pan=600 + t * 110, warm=.3)
        draw_sperm(cv, 300, 190, 3.2, t, expr='determined', tail_mode='fast', tail_amp=3, membrane_shimmer=1.0)
        speedlines(cv, t, hexc('#A479B1'), 14, 71, speed=500)
        an.caption_box(cv, 'PREPARING FOR POSSIBLE FERTILIZATION', 320, H - 74, show=(t - .3) / .5)
    S.append(Shot(s('B57', -0.2), prepare, 'prepare'))

    # 4. he didn't understand any of that
    def shrug(cv, t, d, T):
        env.oviduct_bg(cv, t, pan=900 + t * 20, warm=.3)
        draw_sperm(cv, 320, 200, 5.4, t, expr='confused', look=(.3, -.8), tail_amp=1.0, blink=blink_at(T))
        for i, txt in enumerate(('CAPACITATION?', 'MEMBRANE?', '?')):
            a = smooth((t - i * .3) / .3)
            if a > 0:
                cv.text(txt, 380 + i * 30, 100 + i * 25 - 8 * a, (240, 230, 255), 1)
    S.append(Shot(s('B58', -0.2), shrug, 'did not understand'))

    # 5. something extraordinary was waiting
    def waiting(cv, t, d, T):
        env.oviduct_bg(cv, t, pan=950 + t * 70, warm=.8)
        cv.glow(640, 180, 160, GOLD, .5 + .2 * t / d)
        draw_sperm(cv, 300, 190, 3.8, t, expr='determined', tail_amp=2.8, tail_freq=1.2, glow=.0)
    S.append(Shot(s('B59', -0.2), waiting, 'extraordinary waiting'))

    # 6. and then he saw it (close-up, golden light on his face)
    def saw_it(cv, t, d, T):
        env.egg_space(cv, t)
        cv.fade((30, 20, 40), .3)
        cv.glow(640, 180, 260, GOLD, .7)
        draw_sperm(cv, 260, 190, 7.0, t, expr='wonder', look=(1, -.1), tail_amp=.4, tail_freq=.2)
        cv.add_light(400, 180, 300, (90, 60, 10), .6)
    S.append(Shot(s('B60', -0.6), saw_it, 'saw it', xfade=0.3))

    # 7. the grand reveal (WOW 08)
    def reveal(cv, t, d, T):
        k = ease_io(t / d)
        env.egg_space(cv, t, pan=-k * 40)
        R = 320 - 170 * k
        draw_egg(cv, 360 + 60 * (1 - k), 180, R, t)
        draw_sperm(cv, 80 + 20 * k, 300, 1.4 + .6 * (1 - k), t, expr='wonder', look=(1, -.6), tail_amp=.5)
        an.label(cv, 'EGG CELL', 360 + 60 * (1 - k) - R * .6, 180 + R * .6, 200, 340, show=(t - 2.4) / .6)
    S.append(Shot(s('B61', -0.2), reveal, 'egg reveal', xfade=0.4))

    # 8. golden light fills the world
    def golden(cv, t, d, T):
        env.egg_space(cv, t, pan=-40)
        draw_egg(cv, 360, 180, 150, t, glow=1.3)
        for i in range(20):
            a = i / 20 * 6.283 + t * .1
            cv.line(360 + 170 * math.cos(a), 180 + 170 * math.sin(a), 360 + (230 + 20 * math.sin(t * 2 + i)) * math.cos(a),
                    180 + (230 + 20 * math.sin(t * 2 + i)) * math.sin(a), hexc('#FFD9A0'))
        draw_sperm(cv, 100, 300, 1.4, t, expr='wonder', look=(1, -.6), tail_amp=.5)
    S.append(Shot(s('B62', -0.2), golden, 'golden light'))

    # 9. stopped in amazement / "Wait... that's what we've been looking for?"
    def amazement(cv, t, d, T):
        env.egg_space(cv, T * .5, pan=-60)
        draw_egg(cv, 560, 180, 200, T)
        draw_sperm(cv, 230, 200, 6.0, T, expr='wonder', talk=talk(T), look=(1, -.3), tail_amp=.4, tail_freq=.2, blink=blink_at(T))
        cv.add_light(400, 180, 300, (80, 55, 10), .5)
    S.append(Shot(s('B63', -0.2), amazement, 'amazement + wait'))

    # 10. other swimmers approaching
    def approaching(cv, t, d, T):
        env.egg_space(cv, t, pan=-40)
        draw_egg(cv, 360, 180, 110, t)
        r = np.random.default_rng(72)
        for i in range(12):
            a = r.random() * 6.283
            dist = 300 - 100 * t / d - 30 * r.random()
            x = 360 + dist * math.cos(a); y = 180 + dist * .75 * math.sin(a)
            draw_sperm_simple(cv, x, y, 1.2, a + math.pi, t + i, **SW)
        draw_sperm(cv, 90, 290, 1.6, t, expr='surprised', look=(1, -.5))
    S.append(Shot(s('B65', -0.2), approaching, 'others approach'))

    # 11. protective structures (corona radiata, zona pellucida)
    def protective(cv, t, d, T):
        env.egg_space(cv, t, pan=-20)
        draw_egg(cv, 470, 200, 170, t)
        draw_sperm(cv, 150 + 60 * smooth(t / 1.5), 220, 2.6, t, expr='determined', tail_amp=3, tail_freq=1.3)
        an.label(cv, 'CORONA RADIATA (CELLS)', 300, 120, 200, 60, show=(t - .6) / .6)
        an.label(cv, 'ZONA PELLUCIDA', 300, 250, 180, 320, show=(t - 1.6) / .6)
    S.append(Shot(s('B66', -0.2), protective, 'protective layers'))

    # 12. more than swimming fast (fast ones bounce off the cell layer)
    def not_fast(cv, t, d, T):
        env.egg_space(cv, t, pan=-20)
        draw_egg(cv, 470, 180, 170, t)
        for i in range(4):
            ph = (t * .8 + i / 4) % 1
            y = 90 + i * 55
            x = 120 + ph * 260 if ph < .6 else 120 + .6 * 260 - (ph - .6) * 200
            draw_sperm_simple(cv, x, y, 1.4, 0 if ph < .6 else math.pi * .9, t + i, mode='fast', **SW)
            if .58 < ph < .66:
                stars_impact(cv, x + 8, y, t, n=4, r=7)
        an.caption_box(cv, 'SPEED ALONE IS NOT ENOUGH', 320, H - 74, show=(t - .3) / .5)
    S.append(Shot(s('B67', -0.2), not_fast, 'not just speed'))

    # 13. moves through the surrounding cells to the outer layer (close)
    def through_cells(cv, t, d, T):
        env.egg_space(cv, t, pan=-60)
        cv.fade((60, 40, 30), .25)
        r = np.random.default_rng(73)
        for i in range(16):
            x = (r.random() * 800 - t * 30) % 800 - 80; y = r.random() * H
            cv.shaded_ellipse(x, y, 34, 30, C('#a86a4a', '#d79a6e', '#f1c39a', '#ffe3c4'), outline=hexc('#6d3d2c'))
        cv.rect(560, 0, W, H, hexc('#fff6dc'), alpha=.5)
        draw_sperm(cv, 250 + 200 * smooth(t / d), 180 + 40 * math.sin(t * 2), 3.4, t, expr='determined', tail_amp=2.6, tail_freq=1.2)
    S.append(Shot(s('B68', -0.2), through_cells, 'through corona'))

    # 14. the acrosome reaction
    def acrosome(cv, t, d, T):
        cv.a[:] = vgradient(C('#3F365C', '#5a3e6a', '#A479B1', '#fff6dc'), 0, H)
        cv.rect(470, 0, W, H, hexc('#f4dca8'))
        cv.rect(462, 0, 470, H, hexc('#fff6dc'))
        k = smooth(t / (d * .7))
        hx = 380 + 40 * k
        draw_sperm(cv, hx, 180, 6.0, t, expr='determined', tail_amp=1.6, acrosome=k, blink=blink_at(T))
        if k > .3:
            for i in range(10):  # enzyme wisps
                ph = (t * .9 + i / 10) % 1
                a = (i / 10 - .5) * 2
                cv.px(hx + 40 + ph * 40, 180 + a * 30 * ph, hexc('#9fe3ff'))
                cv.px(hx + 41 + ph * 40, 180 + a * 30 * ph, hexc('#ffffff'))
        an.label(cv, 'ACROSOME REACTION', hx + 25, 160, hx - 80, 70, show=(t - .6) / .6)
        caption_lower(cv, 'ENZYMES HELP THE SPERM CROSS THE OUTER LAYER', show=(t - 2.4) / .5, y=H - 74)
    S.append(Shot(s('B69', -0.2), acrosome, 'acrosome reaction', xfade=0.3))

    # 15. right time, right conditions
    def right_time(cv, t, d, T):
        env.egg_space(cv, t, pan=-40)
        draw_egg(cv, 470, 180, 170, t, glow=1.2)
        draw_sperm(cv, 305 + 20 * smooth(t / d), 180, 1.8, t, expr='determined', tail_amp=1.4, acrosome=1)
        for i, txt in enumerate(('RIGHT TIME', 'RIGHT CONDITIONS')):
            if t > .3 + i * 1.4:
                cv.text(txt, 120, 80 + i * 18, hexc('#FFF1BE'), 1)
                cv.text('+', 110, 80 + i * 18, hexc('#7ad0a0'), 1)
    S.append(Shot(s('B70', -0.2), right_time, 'right time'))

    # 16. membrane fusion
    def fusion(cv, t, d, T):
        cv.a[:] = radial(C('#fff1be', '#f5c66b', '#e2a450', '#7a4b2a'), 640, 180, 600)
        k = smooth(t / (d * .7))
        x = 520 - 60 * k
        cv.ring(640, 180, 160, 4, hexc('#fff6dc'))
        draw_sperm(cv, x, 180, 5.0, t, expr='peace' if k > .6 else 'determined', tail_amp=1.0, tail_freq=.4, acrosome=1)
        if k > .5:
            cv.glow(x + 30, 180, 60 * k, (255, 255, 255), .7)
        an.label(cv, 'MEMBRANE FUSION', x + 30, 180, x - 60, 90, show=(t - 1.2) / .6)
    S.append(Shot(s('B71', -0.2), fusion, 'membrane fusion', xfade=0.3))

    # 17-20. imaginary moment: the conversation (fantasy framing, soft edges)
    def moment(cv, t, d, T):
        cv.a[:] = radial(C('#fff1be', '#f5c66b', '#a479b1', '#3F365C'), 320, 180, 420)
        particles_glow = env.particles_bg(cv, T, [WARM, GOLD], 60, 74, 3)
        face = smooth((T - s('B72', .8)) / 1.0)
        draw_egg(cv, 470, 190, 150, T, corona=.5, face=face, talk=etalk(T), eyes_open=1.0 if T > s('B73', 1.0) else 0.0, glow=.8)
        ex = 'wonder'
        if s('B73') <= T < s('B74'):
            ex = 'happy'
        elif s('B74') <= T < s('B75'):
            ex = 'surprised'
        elif T >= s('B75'):
            ex = 'smug'
        draw_sperm(cv, 230, 200, 4.4, T, expr=ex, talk=talk(T), look=(1, -.2), tail_amp=.6, tail_freq=.3, blink=blink_at(T))
        cv.vignette(.5)
        if T < s('B72', 1.0):
            cv.text('AN IMAGINARY MOMENT', 320, 40, hexc('#fff1dd'), 1, align='center')
    S.append(Shot(s('B72', -0.2), moment, 'imaginary conversation', xfade=0.6))

    # 21. block to polyspermy (zona reaction ripples, others can't bind)
    def polyspermy(cv, t, d, T):
        env.egg_space(cv, t, pan=-40)
        draw_egg(cv, 340, 180, 140, t, zona_wave=t * .9)
        r = np.random.default_rng(75)
        for i in range(10):
            a = r.random() * 6.283
            dist = 175 + 20 * abs(math.sin(t * 3 + i))
            draw_sperm_simple(cv, 340 + dist * math.cos(a), 180 + dist * math.sin(a), 1.2, a + math.pi, t + i, **SW)
        an.label(cv, 'BLOCK TO POLYSPERMY', 450, 90, 500, 40, show=(t - .5) / .6)
        caption_lower(cv, 'CHANGES PREVENT ADDITIONAL SPERM FROM ENTERING', show=(t - 1.4) / .5, y=H - 74)
    S.append(Shot(s('B76', -0.2), polyspermy, 'polyspermy block', xfade=0.4))

    # 22. journey over / not simply a victory (pull back, calm)
    def over(cv, t, d, T):
        env.egg_space(cv, t)
        z = 150 - 30 * smooth(t / d)
        draw_egg(cv, 320, 180, z, t, corona=.7, glow=1.1)
        draw_sperm(cv, 320 - z * 1.02, 180, 1.4, t, expr='peace', tail_amp=.3, tail_freq=.2, alpha=None)
        cv.vignette(.4)
    S.append(Shot(s('B77', -0.2), over, 'journey over'))

    # 23. genetic information from both parents (pronuclei)
    def genetics(cv, t, d, T):
        cv.a[:] = radial(C('#ffe6a3', '#f5c66b', '#b9773b', '#3F365C'), 320, 180, 380)
        cv.ring(320, 180, 170, 3, hexc('#fff6dc'))
        k = T
        b80, b81, b82 = s('B80'), s('B81'), s('B82')
        merge = smooth((T - b82) / 1.2)
        sep = 110 * (1 - merge)
        bx, gx = 320 - sep, 320 + sep
        cv.disc(bx, 180, 60, hexc('#3a4a7a'), alpha=.6 * (1 - merge) + .1)
        cv.disc(gx, 180, 60, hexc('#8a5a2a'), alpha=.6 * (1 - merge) + .1)
        if merge < 1:
            chromosome_grid(cv, bx, 180, 23 * clamp((T - b80) / 1.4), hexc('#8ad8ef'), cols=5, s=1.3, gap=19, dim=(150, 130, 120))
            chromosome_grid(cv, gx, 180, 23 * clamp((T - b81) / 1.0), hexc('#ffb0c8'), cols=5, s=1.3, gap=19, dim=(150, 130, 120))
            cv.text('FATHER 23', bx, 100, hexc('#E6F4FC'), 1, align='center')
            cv.text('MOTHER 23', gx, 100, hexc('#fff1dd'), 1, align='center')
        if merge > 0:
            cv.disc(320, 180, 90 * merge, hexc('#6a4a6a'), alpha=.6)
            rows = 6
            for i in range(46):
                r_, c_ = divmod(i, 8)
                x = 320 + (c_ - 3.5) * 18; y = 180 + (r_ - 2.5) * 20
                col = hexc('#8ad8ef') if i % 2 == 0 else hexc('#ffb0c8')
                chromosome(cv, x, y, 1.3 * merge, col, ang=.5 + .2 * math.sin(i))
            cv.text('46 CHROMOSOMES', 320, 300, hexc('#FFF1BE'), 2, align='center', alpha=merge if merge < 1 else None)
        if T < b80:
            caption_lower(cv, 'GENETIC INFORMATION FROM BOTH PARENTS', show=(T - s('B79')) / .5, y=36)
    S.append(Shot(s('B78', -0.25), over, 'not simply a victory'))
    S.append(Shot(s('B79', -0.2), genetics, 'genetics 23+23=46', xfade=0.4))

    # 24. the familiar shape disappears (gentle light, no graphic imagery)
    def disappears(cv, t, d, T):
        env.egg_space(cv, t)
        draw_egg(cv, 400, 180, 160, t, corona=.6, glow=1.2)
        k = smooth(t / (d * .8))
        draw_sperm(cv, 250, 180, 2.4, t, expr='peace', tail_amp=.3, tail_freq=.2, alpha=1 - k)
        for i in range(int(30 * k)):
            a = i * 2.4
            r_ = 10 + i * 2 + t * 10
            cv.px(250 + r_ * math.cos(a) - i * 2, 180 + r_ * .5 * math.sin(a), WARM)
        cv.glow(250, 180, 50, (255, 255, 255), .7 * k)
    S.append(Shot(s('B83', -0.2), disappears, 'shape disappears', xfade=0.4))

    def ended(cv, t, d, T):
        env.egg_space(cv, t)
        draw_egg(cv, 320, 180, 150, t, corona=.5, glow=1.3)
        cv.glow(320, 180, 120, (255, 255, 255), .5)
        cv.vignette(.45)
    S.append(Shot(s('B84', -0.2), ended, 'adventure ended', xfade=0.3))

    # 25. zygote: a single cell with potential
    def zygote(cv, t, d, T):
        env.embryo_space(cv, t)
        k = smooth(t / 1.5)
        draw_egg(cv, 320, 180, 120, t, corona=.3 * (1 - k), glow=1.0)
        cv.disc(320, 180, 24, hexc('#a06a8a'), alpha=.6)
        if T > s('B86'):
            an.label(cv, 'ZYGOTE', 380, 130, 450, 70, show=(T - s('B86')) / .6)
            time_m = (T - s('B86')) / .5
            from bp.film import time_marker
            time_marker(cv, 'DAY 0', 'FERTILIZATION', show=time_m)
        if T > s('B87', 2.2):
            cv.fade((255, 255, 255), (T - s('B87', 2.2)) / (e('B87') - s('B87', 2.2) + 1.2))
    S.append(Shot(s('B85', -0.2), zygote, 'zygote', xfade=0.5))
    return S
