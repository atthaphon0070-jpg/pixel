"""CHAPTER 08 - A NEW BEGINNING  (C00-C15)"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_person, draw_bust, draw_head
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower, time_marker
from chapters.common import *

TITLE = 'A NEW BEGINNING'
CELL = C('#b9773b', '#e2a450', '#f5c66b', '#ffe6a3', '#fff1be')
ZONA = hexc('#fff6dc')


def cluster(cv, cx, cy, n, R, t, split=1.0):
    """Cleavage-stage embryo inside the zona: n = 1,2,4,8,16+ cells."""
    cv.disc(cx, cy, R * 1.12, hexc('#e9cf9a'), alpha=.45)
    cv.ring(cx, cy, R * 1.1, max(1, R * .03), ZONA)
    if n == 1:
        cv.shaded_ellipse(cx, cy, R, R, CELL, outline=hexc('#7a4b2a'))
        return
    if n == 2:
        pts = [(-.5, 0), (.5, 0)]; r = .62
    elif n == 4:
        pts = [(-.45, -.42), (.45, -.42), (-.45, .42), (.45, .42)]; r = .5
    elif n == 8:
        pts = [(math.cos(a) * .52, math.sin(a) * .52) for a in np.linspace(0, 6.283, 7)[:-1]] + [(-.12, 0), (.14, .05)]
        pts = pts[:8]; r = .4
    else:
        rr = np.random.default_rng(3)
        pts = [(math.cos(a) * d, math.sin(a) * d) for a, d in zip(rr.random(n) * 6.283, np.sqrt(rr.random(n)) * .7)]; r = .3
    for i, (px, py) in enumerate(pts):
        f = .4 + .6 * split
        cv.shaded_ellipse(cx + px * R * f, cy + py * R * f, R * r * (1.08 - .08 * split), R * r, CELL, outline=hexc('#7a4b2a'))


def blastocyst(cv, cx, cy, R, t, hatched=0.0):
    if hatched < 1:
        cv.ring(cx, cy, R * 1.12, max(1, R * .03), ZONA)
    cv.disc(cx, cy, R, hexc('#f4d8a8'), alpha=.6)
    n = 26
    for i in range(n):
        a = i / n * 6.283
        cv.shaded_ellipse(cx + R * .9 * math.cos(a), cy + R * .9 * math.sin(a), R * .16, R * .12, CELL, outline=hexc('#7a4b2a'))
    for i in range(7):  # inner cell mass
        a = -1.2 + i * .35
        cv.shaded_ellipse(cx + R * .62 * math.cos(a), cy + R * .62 * math.sin(a), R * .16, R * .15, C('#8a4a5a', '#c0707a', '#f0a0a0', '#ffd0c8'), outline=hexc('#5a2a3a'))


def test_stick(cv, x, y, s, lines=1, k2=0.0):
    cv.poly([(x - 40 * s, y - 9 * s), (x + 40 * s, y - 9 * s), (x + 46 * s, y), (x + 40 * s, y + 9 * s), (x - 40 * s, y + 9 * s)], (248, 248, 250), outline=hexc('#5a5a6a'))
    cv.rect(x - 40 * s, y - 9 * s, x - 18 * s, y + 9 * s, hexc('#a8c4d8'))
    cv.rect(x - 6 * s, y - 5 * s, x + 22 * s, y + 5 * s, hexc('#e8e4f0'))
    cv.rect(x + 12 * s, y - 4 * s, x + 14 * s, y + 4 * s, hexc('#c8506a'))  # control line
    if k2 > 0:
        cv.rect(x + 3 * s, y - 4 * s, x + 5 * s, y + 4 * s, hexc('#c8506a'), alpha=k2)


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w

    # 1. the fertilized cell begins to divide -> 2 -> 4 -> 8  (WOW 10)
    def division(cv, t, d, T):
        env.embryo_space(cv, T)
        if T < s('C01'):
            n = 1; sp = 1; lab = ('DAY 0', 'ZYGOTE')
            k = clamp((T - s('C00', 1.5)) / 1.5)
            if k > 0:
                cluster(cv, 320, 180, 1, 100, T)
                cv.line(320, 180 - 100 * k, 320, 180 + 100 * k, hexc('#b9773b'), 2)
            else:
                cluster(cv, 320, 180, 1, 100, T)
        else:
            if T < s('C02'):
                n = 2; sp = smooth((T - s('C01')) / .5)
            elif T < s('C03'):
                n = 4; sp = smooth((T - s('C02')) / .5)
            else:
                n = 8; sp = smooth((T - s('C03')) / .5)
            cluster(cv, 320, 180, n, 100, T, sp)
            lab = ('DAY 1-3', f'{n} CELLS')
        time_marker(cv, *lab, show=1.0)
        if T < s('C00', .4):
            cv.fade((255, 255, 255), 1 - (T - s('C00', -0.9)) / 1.3)
    S.append(Shot(s('C00', -0.9), division, 'cell division'))

    # 2. travels toward the uterus (map) - not implanting in the tube
    def travel(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        N = an.female_schematic(cv, 320, 150, 2.4, t, labels=[('uterus', 'UTERUS', 90, 70, (t - 1.6) / .6)])
        k = smooth(t / (d * .9))
        path = [N['ampullaR'], N['tubeR1'], N['tubeR0'], N['uterus']]
        seg_ = min(2, int(k * 3)); kk = k * 3 - seg_
        a, b = path[seg_], path[seg_ + 1]
        ex, ey = a[0] + (b[0] - a[0]) * kk, a[1] + (b[1] - a[1]) * kk
        cv.glow(ex, ey, 16, hexc('#FFD9C0'), .8); cv.disc(ex, ey, 4, hexc('#fff1dd'))
        time_marker(cv, 'DAY 3-4', 'MORULA', show=1.0)
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('C04', -0.3), travel, 'travel to uterus', xfade=0.3))

    # 3. blastocyst
    def blast(cv, t, d, T):
        env.embryo_space(cv, t)
        k = smooth(t / 1.0)
        if k < 1:
            cluster(cv, 320, 180, 16, 100, t)
            cv.fade(tuple(int(c) for c in cv.a[5, 5]), 0)
        blastocyst(cv, 320, 180, 100 * (0.6 + .4 * k) if k >= 1 else 100, t)
        an.label(cv, 'INNER CELL MASS', 360, 140, 470, 80, show=(t - 1.2) / .6)
        time_marker(cv, 'DAY 5', 'BLASTOCYST', show=1.0)
    S.append(Shot(s('C05', -0.2), blast, 'blastocyst', xfade=0.4))

    # 4. implantation in the uterine lining (endometrium)
    def implant(cv, t, d, T):
        env.embryo_space(cv, T)
        k = smooth((T - s('C06')) / 5.0)
        env.endometrium(cv, T, 250)
        by = 150 + 130 * k
        blastocyst(cv, 320, by, 70, T, hatched=1)
        env.endometrium(cv, T, int(250 + 70 * (1 - k)) if k > .6 else H) if False else None
        if k > .5:  # lining grows around it
            for i in range(-3, 4):
                cv.shaded_ellipse(320 + i * 22, 262 - (1 - abs(i) / 4) * 18 * (k - .5) * 2, 13, 10, C('#6a2e46', '#8a3e58', '#b0586a', '#d47e84'), outline=hexc('#4a1e30'))
        an.label(cv, 'ENDOMETRIUM (UTERINE LINING)', 500, 290, 420, 220, show=(T - s('C06', .6)) / .6)
        if T > s('C07'):
            an.caption_box(cv, 'IMPLANTATION', 320, 40, show=(T - s('C07')) / .4, scale=2)
        time_marker(cv, 'DAY ~6-10', 'APPROXIMATE', show=1.0, y=80 if T > s('C07') else 40)
    S.append(Shot(s('C06', -0.2), implant, 'implantation', xfade=0.4))

    # 5. reverse zoom back to the human world: ordinary morning
    def ordinary(cv, t, d, T):
        env.kitchen(cv, t)
        draw_person(cv, 'man', 430, 330, 1.9, t, facing=-1, outfit='man_home', expr='smile', blink=blink_at(T, 2), arms='reach_l')
        draw_person(cv, 'woman', 540, 330, 1.8, t, facing=-1, outfit='woman_home', expr='laugh' if t > 2 else 'smile', blink=blink_at(T, 1), arms='gesture_l')
        cv.rect(470, 232, 482, 240, (250, 245, 235))
        if t < .5:
            cv.fade((255, 230, 220), 1 - t / .5)
        cv.vignette(.25)
    S.append(Shot(s('C08', -0.3), ordinary, 'ordinary lives', xfade=0.4))

    # 6. one morning something changed: she looks at the calendar
    def changed(cv, t, d, T):
        env.kitchen(cv, t)
        draw_person(cv, 'woman', 440, 330, 2.0, t, facing=1, outfit='woman_home', expr='worry' if t > .9 else 'neutral', look=(.8, -.8), blink=blink_at(T, 1))
        cv.vignette(.3)
    S.append(Shot(s('C09', -0.25), changed, 'something changed'))

    # 7. period is late: calendar close-up
    def calendar(cv, t, d, T):
        cv.a[:] = vgradient(C('#e9d2b4', '#f4e2c8'))
        cv.rect(120, 40, 520, 330, (252, 249, 242)); cv.rect(120, 40, 520, 90, hexc('#b94d37'))
        cv.text('THIS MONTH', 320, 58, (255, 245, 230), 2, align='center', shadow=None)
        for i in range(5):
            for j in range(7):
                n = i * 7 + j + 1
                if n > 31:
                    continue
                x, y = 134 + j * 54, 100 + i * 45
                cv.rect(x, y, x + 46, y + 38, hexc('#efe6d8'))
                cv.text(str(n), x + 4, y + 4, hexc('#6a5a4a'))
                if n == 12:
                    cv.ring(x + 23, y + 19, 18, 2, hexc('#c8506a'))
                if 12 < n <= 12 + int(clamp(t / (d * .8)) * 8):
                    cv.line(x + 8, y + 10, x + 38, y + 32, hexc('#8a8a9a'), 2)
        cv.text('LATE!', 470, 300, hexc('#c8506a'), 2, align='center', alpha=clamp(t - 1.0))
    S.append(Shot(s('C10', -0.2), calendar, 'calendar late', xfade=0.25))

    # 8. she takes a test; silence; and there it was. positive.
    def test(cv, t, d, T):
        cv.a[:] = vgradient(C('#e8d6c8', '#d6b8a8'))
        cv.add_light(320, 100, 300, (40, 30, 20), .5)
        # hands holding the test
        k2 = smooth((T - s('C12', .2)) / .8)
        cv.ellipse(170, 200, 40, 26, hexc('#f0c3a0')); cv.ellipse(470, 196, 34, 24, hexc('#f0c3a0'))
        test_stick(cv, 320, 190, 3.2, k2=k2)
        cv.ellipse(170, 200, 40, 26, hexc('#f0c3a0'), alpha=0)
        if T > s('C13'):
            cv.text('POSITIVE', 320, 260, hexc('#c8506a'), 2, align='center', alpha=smooth((T - s('C13')) / .4))
        if T < s('C12'):
            cv.text('...', 320, 110, (120, 100, 100), 2, align='center')
        cv.vignette(.4)
    S.append(Shot(s('C11', -0.25), test, 'pregnancy test', xfade=0.25))

    # 9. neither knew what to say (two close-ups, stunned)
    def stunned(cv, t, d, T):
        env.living_room(cv, t, evening=False)
        cv.fade((240, 220, 210), .3)
        draw_bust(cv, 'woman', 220, 160, 5.0, outfit='woman_home', t=t, facing=1, expr='surprise', look=(.8, 0), blink=blink_at(T, 1))
        draw_bust(cv, 'man', 430, 155, 5.2, outfit='man_home', t=t, facing=-1, expr='surprise', look=(-.8, 0), blink=blink_at(T + 1.1, 2))
        cv.vignette(.35)
    S.append(Shot(s('C14', -0.2), stunned, 'speechless'))

    # 10. smiles, laughter, tears: embrace
    def joy(cv, t, d, T):
        env.living_room(cv, t, evening=False)
        cv.glow(320, 150, 200, hexc('#fff1dd'), .5)
        ex_w = 'smile' if T < w('C15', 'laughter') else ('laugh' if T < w('C15', 'tears') else 'cry_happy')
        draw_person(cv, 'woman', 300, 340, 2.2, t, facing=1, outfit='woman_home', expr=ex_w, arms='hug', head_tilt=.1,
                    tears=1.0 if ex_w == 'cry_happy' else 0, blush=.6)
        draw_person(cv, 'man', 350, 340, 2.3, t, facing=-1, outfit='man_home', expr='laugh' if ex_w != 'smile' else 'smile', arms='hug_l',
                    tears=.6 if ex_w == 'cry_happy' else 0)
        for i in range(8):
            ph = (t * .4 + i / 8) % 1
            hx = 325 + 60 * math.sin(i * 2.1 + t); hy = 120 - ph * 90
            cv.disc(hx - 1.5, hy, 1.8, hexc('#ffb0b8')); cv.disc(hx + 1.5, hy, 1.8, hexc('#ffb0b8')); cv.px(hx, hy + 2, hexc('#ffb0b8'))
        cv.vignette(.3)
    S.append(Shot(s('C15', -0.25), joy, 'smiles laughter tears', xfade=0.3))
    return S
