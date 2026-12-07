"""CHAPTER 04 - THE ACID DESERT  (B00-B18)"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm, draw_bacterium, draw_sperm_simple
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower
from chapters.common import *

TITLE = 'THE ACID DESERT'
PINK = C('#3a1a2a', '#5a2a3a', '#8a4050', '#b86a72')


def tissue(cv, t, pan=0.0):
    cv.a[:] = vgradient([PINK[2], PINK[1], PINK[0], PINK[1], PINK[2]], 0, H, noise=.12, ox=pan * .3)
    for i in range(-1, 14):
        x = i * 52 - pan % 52
        cv.shaded_ellipse(x, 16, 30, 22, PINK, outline=hexc('#2a0e1a'))
        cv.shaded_ellipse(x + 26, H - 16, 30, 22, PINK, outline=hexc('#2a0e1a'))


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w
    talk = lambda T: TL.talk('hero', T)
    btalk = lambda T: TL.talk('bacterium', T)

    # 1. opens his eyes
    def eyes_open(cv, t, d, T):
        tissue(cv, t)
        cv.glow(320, 180, 200, hexc('#ffd0c0'), .3)
        k = smooth((t - .4) / 1.0)
        draw_sperm(cv, 330, 190, 7.0, t, expr='surprised' if k > .9 else 'neutral', blink=1 - k, tail_amp=.6, look=(0, 0))
        # eyelid-shaped vignette opening (POV feel)
        hgt = int(H / 2 * (1 - k))
        cv.rect(0, 0, W, hgt, (0, 0, 0)); cv.rect(0, H - hgt, W, H, (0, 0, 0))
    S.append(Shot(s('B00', -0.6), eyes_open, 'opens eyes', white=True))

    # 2. something was different: looks around
    def different(cv, t, d, T):
        tissue(cv, t, pan=20 * math.sin(t))
        lk = -1 if t < d / 2 else 1
        draw_sperm(cv, 330, 190, 5.0, t, expr='scared', look=(lk, -.2), tail_amp=.8, blink=blink_at(T))
    S.append(Shot(s('B01', -0.2), different, 'something different'))

    # 3. the familiar world had disappeared: wide, tiny hero
    def disappeared(cv, t, d, T):
        tissue(cv, t, pan=t * 8)
        crowd(cv, t, 30, 40, vx=20, s=(0.4, 0.8), col=(235, 225, 230), out=(120, 80, 100))
        draw_sperm(cv, 320, 185, 1.5, t, expr='scared', tail_amp=1.5)
        cv.vignette(.5)
    S.append(Shot(s('B02', -0.2), disappeared, 'world disappeared'))

    # 4. anatomical overview: inside the female reproductive tract
    def overview(cv, t, d, T):
        an.hud_bg(cv, t, 'pink')
        an.female_schematic(cv, 320, 150, 2.4, t, hl='vagina1', prog=0.12 * smooth(t / 2),
                            labels=[('vagina1', 'VAGINA', -110, 20, (t - .3) / .6)])
        hud_frame(cv, hexc('#f0a8c0'))
    S.append(Shot(s('B03', -0.25), overview, 'map vagina', xfade=0.25))

    def tract_crowd(cv, t, d, T):
        tissue(cv, t, pan=40 + t * 20)
        crowd(cv, t, 90, 41, vx=40, s=(0.6, 1.3), y0=40, y1=320, col=(240, 232, 236), out=(120, 80, 100))
        draw_sperm(cv, 330, 180, 2.4, t, expr='neutral', look=(-.5, 0), blink=blink_at(T))
    S.append(Shot(s('B03', 2.6), tract_crowd, 'millions in tract', xfade=0.25))

    # 5. reality -> fantasy: the desert (WOW 04)
    def desert_reveal(cv, t, d, T):
        k = smooth(t / 1.2)
        tmp = Canvas()
        tissue(tmp, t, pan=100)
        env.desert_bg(cv, t, pan=t * 10)
        if k < 1:
            tmp.dissolve(cv, k)
            cv.a[:] = tmp.a
        draw_sperm(cv, 300, 300, 1.2, t, expr='wonder', tail_amp=1)
        crowd(cv, t, 25, 42, vx=10, s=(0.4, 0.8), y0=270, y1=340, col=(245, 230, 220), out=(110, 60, 60))
        caption_lower(cv, 'FANTASY VIEW: THE DESERT REPRESENTS AN ACIDIC ENVIRONMENT', show=(t - 1.3) / .5, y=36)
        cv.vignette(.3)
    S.append(Shot(s('B04', -0.25), desert_reveal, 'desert reveal'))

    # 6. "Okay... definitely not home."
    def not_home(cv, t, d, T):
        env.desert_bg(cv, t, pan=60 + t * 6)
        draw_sperm(cv, 300, 220, 5.4, t, expr='bored' if t > 1.0 else 'surprised', talk=talk(T), look=(.6, -.4), tail_amp=1.0, blink=blink_at(T))
        cv.vignette(.3)
    S.append(Shot(s('B05', -0.2), not_home, 'not home'))

    # 7. acidic environment (pH gauge)
    def acid(cv, t, d, T):
        env.desert_bg(cv, t, pan=100 + t * 8)
        crowd(cv, t, 20, 43, vx=15, s=(0.6, 1.0), y0=250, y1=340, col=(245, 230, 220), out=(110, 60, 60))
        # pH scale panel
        k = smooth((t - .3) / .6)
        x0, y0 = 40, 60
        cv.rect(x0 - 6, y0 - 14, x0 + 230, y0 + 60, (30, 12, 20), alpha=.85 * k + .1)
        cols = [hexc(c) for c in ('#d03030', '#e06030', '#e8a030', '#e8d040', '#a8d040', '#50c060', '#40b0a0', '#4080d0', '#5050c0', '#7040b0')]
        for i, c in enumerate(cols):
            cv.rect(x0 + i * 22, y0 + 10, x0 + i * 22 + 20, y0 + 22, c)
        cv.text('pH SCALE', x0, y0 - 8, (255, 230, 200))
        cv.text('ACIDIC', x0, y0 + 28, hexc('#ff8a6a')); cv.text('NEUTRAL', x0 + 125, y0 + 28, hexc('#a8e0a0'))
        mk = x0 + 22 * 3.2 * k
        cv.poly([(mk - 5, y0 + 2), (mk + 5, y0 + 2), (mk, y0 + 9)], (255, 255, 255))
        cv.text('~3.8-4.5', mk - 10, y0 + 40, (255, 255, 255))
        an.caption_box(cv, 'HELPS PROTECT THE BODY AGAINST HARMFUL MICROORGANISMS', 320, H - 74, show=(t - 2.0) / .5)
        cv.vignette(.3)
    S.append(Shot(s('B06', -0.2), acid, 'acidity'))

    # 8. seminal fluid buffers - temporarily
    def buffer(cv, t, d, T):
        env.desert_bg(cv, t, pan=140 + t * 8)
        k = t / d
        sh = smooth(k / .2) * (1 - smooth((k - .7) / .3))
        crowd(cv, t, 30, 44, x0=180, x1=460, y0=160, y1=290, vx=12, s=(0.6, 1.1), col=(245, 235, 230), out=(110, 60, 60), limp_frac=.3 * smooth((k - .6) / .4))
        draw_sperm(cv, 320, 225, 2.4, t, expr='happy' if sh > .5 else 'scared', blink=blink_at(T))
        if sh > 0:
            cv.ellipse(320, 230, 170 * sh, 90 * sh, hexc('#81C8BC'), alpha=.25)
            x0_, y0_, m, u, v = cv.ellipse_mask(320, 230, 170 * sh, 90 * sh)
            if m is not None:
                edge = m & ((u * u + v * v) > .9)
                cv.mask_apply(x0_, y0_, edge, hexc('#CBF3EA'))
        an.label(cv, 'SEMINAL FLUID: TEMPORARY BUFFER', 460, 170, 500, 100, show=(t - .6) / .6)
        cv.vignette(.3)
    S.append(Shot(s('B07', -0.2), buffer, 'buffer'))

    # 9. swimmers losing their ability to move (non-graphic)
    def losing(cv, t, d, T):
        env.desert_bg(cv, t, pan=180 + t * 4)
        crowd(cv, t, 40, 45, vx=12, s=(0.7, 1.3), y0=150, y1=340, col=(245, 235, 230), out=(110, 60, 60), limp_frac=.65)
        draw_sperm(cv, 330, 220, 3.2, t, expr='sad', look=(-.8, .4), tail_amp=1.4, blink=blink_at(T))
        cv.vignette(.4)
    S.append(Shot(s('B08', -0.2), losing, 'losing motility'))

    # 10. searching for a safer route
    def search(cv, t, d, T):
        pan = 220 + 160 * ease_io(t / d)
        env.desert_bg(cv, t, pan=pan)
        draw_sperm(cv, 320, 240, 3.0, t, expr='determined', look=(math.sin(t * 3), -.3), tail_amp=2, blink=blink_at(T))
        cv.vignette(.3)
    S.append(Shot(s('B09', -0.2), search, 'search route'))

    # 11. a strange green bacterium appears from behind a giant cellular structure
    def bac_appear(cv, t, d, T):
        env.desert_bg(cv, t, pan=380)
        k = t / d
        # giant cellular structure
        for j in range(6):
            cv.shaded_ellipse(440 + (j % 2) * 10, 300 - j * 30, 70 - j * 6, 22, C('#572838', '#8a3a3a', '#b94d37', '#e78a35'), outline=hexc('#3a1a28'))
        bx = 450 - 150 * smooth((k - .35) / .35)
        peek = smooth((k - .15) / .2)
        if peek > 0:
            draw_bacterium(cv, bx + 60 * (1 - peek), 170, 2.6, t, expr='smug', dir=-1, look=(-1, .3), blink=blink_at(T, 4))
            for j in range(3):  # re-draw front part of structure to hide him while peeking
                if k < .35:
                    cv.shaded_ellipse(450, 170 - 30 + j * 30, 52, 26, C('#572838', '#8a3a3a', '#b94d37', '#e78a35'), outline=hexc('#3a1a28'))
        draw_sperm(cv, 170, 240, 2.6, t, expr='surprised' if k > .4 else 'determined', look=(1, -.3) if k > .4 else (0, 0))
        an.label(cv, 'LACTOBACILLUS: PART OF THE NORMAL MICROBIOTA', bx, 150, bx - 40, 70, show=(k - .6) / .3)
        cv.vignette(.3)
    S.append(Shot(s('B10', -0.2), bac_appear, 'bacterium appears'))

    # 12-16. conversation (WOW 05): two-character framing
    def convo(cv, t, d, T):
        env.desert_bg(cv, T * .5, pan=420)
        cv.fade((60, 20, 30), .15)
        hero_expr = 'neutral'
        if TL.s('B12') - .1 <= T < TL.s('B13') - .1:
            hero_expr = 'confused'
        elif TL.s('B13') - .1 <= T < TL.s('B14'):
            hero_expr = 'sad'
        elif T >= TL.s('B14'):
            hero_expr = 'bored'
        lk = (math.sin(T * 4), -.3) if TL.s('B12') <= T < TL.s('B13') else (1, 0)
        laugh = 1.0 if TL.s('B14') <= T < TL.s('B15') + .3 else 0.0
        leave = smooth((T - TL.s('B15', 1.0)) / 1.2)
        draw_bacterium(cv, 430 + 200 * leave, 175, 4.2, T, expr='laugh' if laugh else 'smug', talk=btalk(T), dir=-1, laugh=laugh,
                       blink=blink_at(T, 4), look=(-1, .2))
        draw_sperm(cv, 170, 210, 4.6, T, expr=hero_expr, talk=talk(T), look=lk, tail_amp=1.0, blink=blink_at(T))
        cv.vignette(.35)
    S.append(Shot(s('B11', -0.3), convo, 'bacterium dialogue', xfade=0.25))

    def bac_close(cv, t, d, T):
        env.desert_bg(cv, T * .5, pan=470)
        cv.fade((60, 20, 30), .15)
        draw_bacterium(cv, 330, 190, 7.5, T, expr='laugh', talk=btalk(T), dir=-1, laugh=1.0 if t < .5 else 0)
        cv.vignette(.35)
    S.append(Shot(s('B14', -0.1), bac_close, 'bacterium laughs'))
    S.append(Shot(s('B15', 0.9), convo, 'good luck - leaves'))

    # 17. powerful currents sweep the area (storm starts)
    def storm_start(cv, t, d, T):
        env.desert_bg(cv, t, pan=500 + t * 120, storm=smooth(t / 1.5))
        crowd(cv, t, 30, 46, vx=200 + 300 * t, s=(0.6, 1.2), y0=100, y1=340, col=(245, 235, 230), out=(110, 60, 60))
        draw_sperm(cv, 300 + t * 20, 220, 3.0, t, ang=.3 * math.sin(t * 8), expr='scared', tail_mode='chaotic' if t > 1 else 'normal')
        speedlines(cv, t, hexc('#FFD07B'), int(10 + 30 * smooth(t / 2)), 8)
        apply_shake(cv, *shake(T, [(s('B16', .4), 8, 4), (s('B16', 1.6), 6, 3)]))
    S.append(Shot(s('B16', -0.2), storm_start, 'storm'))

    # 18. thrown forward, spinning between enormous structures (action)
    def storm_action(cv, t, d, T):
        pan = 700 + t * 420
        env.desert_bg(cv, t, pan=pan, storm=1.0)
        # foreground obstacles rushing past
        for i in range(6):
            ox = (i * 230 - t * 520) % 1400 - 200
            top = i % 2 == 0
            for j in range(4):
                yy = (60 + j * 34) if top else (H - 40 - j * 34)
                cv.shaded_ellipse(ox + (j % 2) * 10, yy, 34 - j * 3, 18, C('#3a1a28', '#572838', '#8a3a3a', '#b94d37'), outline=hexc('#240c16'))
        y = 185 + 60 * math.sin(t * 2.6)
        draw_sperm(cv, 280 + 30 * math.sin(t * 1.7), y, 3.2, t, ang=t * 8, expr='panic', tail_mode='chaotic')
        speedlines(cv, t, hexc('#FFD07B'), 40, 9, speed=1300)
        hits = [s('B17', 0.8), s('B17', 2.1), s('B17', 3.4)]
        apply_shake(cv, *shake(T, [(h, 6, 4) for h in hits]))
        for h in hits:
            burst(cv, 300, y, T - h, .25, hexc('#FFD07B'))
    S.append(Shot(s('B17', -0.15), storm_action, 'storm action'))

    # 19. "Worst vacation ever!"
    def worst(cv, t, d, T):
        env.desert_bg(cv, t, pan=1500 + t * 300, storm=.8)
        draw_sperm(cv, 320, 190, 5.6, t, ang=.4 * math.sin(t * 7), expr='annoyed', talk=talk(T), tail_mode='chaotic', look=(-.6, 0))
        speedlines(cv, t, hexc('#FFD07B'), 30, 10, speed=1100)
        apply_shake(cv, *shake(T, [(s('B18', .1), 4, 2)]))
    S.append(Shot(s('B18', -0.2), worst, 'worst vacation'))
    return S
