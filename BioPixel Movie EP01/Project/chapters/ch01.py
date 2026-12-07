"""CHAPTER 01 - WHEN TWO WORLDS MEET  (A00-A07)"""
import math
from bp.core import *
from bp.chars import draw_person, draw_bust, draw_head
from bp import env
from bp.film import Shot, blink_at

TITLE = 'WHEN TWO WORLDS MEET'


def shots(TL):
    S = []
    s = TL.s

    # 1. establishing street at golden hour; she walks in from the left, he from the right
    def street_wide(cv, t, d, T):
        pan = 40 + t * 14
        env.city_street(cv, t, pan, 'golden')
        k = t / d
        wx = 60 + k * 150; mx = 600 - k * 150
        draw_person(cv, 'woman', wx, 296, 1.25, t, facing=1, walk=t * 1.4, expr='smile', blink=blink_at(T, 1))
        draw_person(cv, 'man', mx, 296, 1.3, t, facing=-1, walk=t * 1.35 + .3, expr='neutral', blink=blink_at(T, 2))
        env.foreground_leaves(cv, t, pan, C('#4a2a2a', '#6a3a30', '#7a4a32'), side='both', density=.8)
        cv.vignette(.3)
    S.append(Shot(0.0, street_wide, 'street establishing'))

    # 2. medium: closer, both checking phone / looking ahead, about to cross paths
    def approach(cv, t, d, T):
        pan = 120 + t * 10
        env.city_street(cv, t + 3, pan, 'golden', peds=False)
        k = t / d
        draw_person(cv, 'woman', 150 + k * 110, 330, 2.0, t, facing=1, walk=t * 1.3, expr='neutral',
                    blink=blink_at(T, 1), look=(.6, .4), arms='book')
        cv.rect(150 + k * 110 - 4, 236, 150 + k * 110 + 6, 250, hexc('#3a6a9a'))  # her book
        draw_person(cv, 'man', 500 - k * 100, 330, 2.1, t, facing=-1, walk=t * 1.3 + .5, expr='neutral',
                    blink=blink_at(T, 2), look=(-.5, .3))
        env.foreground_leaves(cv, t, pan, C('#4a2a2a', '#6a3a30'), side='right', density=.6)
        cv.vignette(.3)
    S.append(Shot(s('A01', -0.2), approach, 'approach', xfade=0.35))

    # 3. the chance encounter: shoulder bump, book drops
    def bump(cv, t, d, T):
        env.city_street(cv, t + 6, 220, 'golden', peds=False)
        hit = 0.35
        k = min(t, hit) / hit
        wx = 260 + k * 30 - (0 if t < hit else min(8, (t - hit) * 40))
        mx = 380 - k * 30 + (0 if t < hit else min(8, (t - hit) * 40))
        surprised = t > hit
        draw_person(cv, 'woman', wx, 340, 2.3, t, facing=1, walk=None if surprised else t * 1.3,
                    expr='surprise' if surprised else 'neutral', blink=0, look=(.8, 0))
        draw_person(cv, 'man', mx, 340, 2.4, t, facing=-1, walk=None if surprised else t * 1.3,
                    expr='surprise' if surprised else 'neutral', look=(-.8, 0))
        # falling book
        if t > hit:
            u = t - hit
            bx = wx + 30 + u * 20; by = min(332, 240 + 300 * u * u)
            cv.poly([(bx - 8, by - 5), (bx + 8, by - 7), (bx + 9, by + 4), (bx - 7, by + 6)], hexc('#3a6a9a'), outline=hexc('#1a1420'))
            if by >= 332:
                cv.rect(bx - 6, by - 2, bx + 6, by, (240, 230, 210))
        if hit < t < hit + 0.15:
            cv.text('!', wx + 2, 150, (255, 255, 255), 3, shadow=(40, 20, 20))
            cv.text('!', mx - 8, 150, (255, 255, 255), 3, shadow=(40, 20, 20))
        apply_shake(cv, *shake(T, [(s('A02', -0.2) + hit, 5, 3)]))
        cv.vignette(.3)
    S.append(Shot(s('A02', -0.2), bump, 'chance encounter'))

    # 4. a simple smile: two-shot close-up, eye contact, soft light
    def smile(cv, t, d, T):
        env.sky(cv, C('#f6d49a', '#F4C78B', '#e8a87c', '#CA8B83'), H)
        cv.glow(320, 120, 200, hexc('#fff0d2'), .5)
        env.foreground_leaves(cv, t, -40, C('#c98a7c', '#e8a87c'), side='both', density=.5)
        k = smooth(t / 0.8)
        draw_bust(cv, 'woman', 210, 150, 5.2, t=t, facing=1, expr='smile' if t > 0.3 else 'neutral', look=(.8, 0),
                  blink=blink_at(T, 1), blush=k * .8)
        draw_bust(cv, 'man', 430, 145, 5.4, t=t, facing=-1, expr='smile' if t > 0.5 else 'neutral', look=(-.8, 0),
                  blink=blink_at(T + 1.3, 2), blush=k * .4)
        cv.add_light(320, 60, 260, (60, 40, 10), .5)
        cv.vignette(.35)
    S.append(Shot(s('A03', -0.3), smile, 'simple smile', xfade=0.25))

    # 5. conversation in the cafe; light shifts from afternoon to dusk
    def cafe(cv, t, d, T):
        k = t / d
        env.interior(cv, ('#7a4a3a', '#a3685e'), ('#4a2e26', '#2e1c18'), 280)
        view_col = lerpc(hexc('#F4C78B'), hexc('#5a3a68'), k)
        cv.rect(90, 50, 550, 200, view_col)
        env._buildings(cv, 0, .5, 200, lerpc(hexc('#c98a7c'), hexc('#3a2a48'), k), hexc('#ffe3a6'), lerpc(hexc('#a5636a'), hexc('#2a2040'), k), 5, 40, 120, lit=.1 + .5 * k)
        for x in (90, 320, 550):
            cv.rect(x - 4, 46, x + 4, 204, hexc('#4a2e26'))
        cv.rect(86, 44, 554, 50, hexc('#4a2e26')); cv.rect(86, 200, 554, 206, hexc('#4a2e26'))
        env.lamp(cv, 320, 70, True) if k > .5 else None
        draw_person(cv, 'woman', 220, 330, 1.9, t, facing=1, sit=True, expr='laugh' if (t % 1.6) < .6 else 'smile',
                    blink=blink_at(T, 1), arms='reach')
        draw_person(cv, 'man', 420, 330, 2.0, t, facing=-1, sit=True, expr='smile' if (t % 1.6) < .9 else 'laugh',
                    blink=blink_at(T, 2), arms='gesture_l')
        for cx0 in (196, 444):
            cv.rect(cx0 - 22, 288, cx0 + 22, 294, hexc('#5a3422')); cv.rect(cx0 - 20, 294, cx0 - 16, 330, hexc('#4a2a1a'))
            cv.rect(cx0 + 16, 294, cx0 + 20, 330, hexc('#4a2a1a'))
        cv.rect(250, 262, 390, 270, hexc('#6a4228')); cv.rect(314, 270, 326, 330, hexc('#4a2e1c'))
        for cx in (290, 350):
            cv.rect(cx - 6, 252, cx + 6, 262, (250, 245, 235)); cv.rect(cx + 6, 255, cx + 9, 259, (250, 245, 235))
            for j in range(3):
                yy = 246 - j * 6 - (t * 12 % 6)
                cv.px(cx - 2 + 3 * math.sin(t * 3 + j), yy, (255, 255, 255))
        cv.add_light(320, 150, 300, (40, 25, 5), .4 + .3 * k)
        cv.vignette(.35)
    S.append(Shot(s('A04', -0.25), cafe, 'cafe conversation', xfade=0.3))

    # 6. Days became weeks: park bench at sunset
    def park(cv, t, d, T):
        env.park_sunset(cv, t, pan=t * 6)
        draw_person(cv, 'woman', 305 - t * 6, 322, 1.25, t, facing=1, sit=True, outfit='woman_summer', expr='smile', blink=blink_at(T, 1),
                    head_tilt=.15)
        draw_person(cv, 'man', 355 - t * 6, 322, 1.3, t, facing=-1, sit=True, outfit='man_summer', expr='smile', blink=blink_at(T, 2),
                    arms='hold_l')
        env.particles_bg(cv, t, [hexc('#FFF0D2')], 20, 3, 4)
        cv.vignette(.3)
    S.append(Shot(s('A05', -0.12), park, 'park sunset', xfade=0.3))

    # 7. Weeks became months: autumn walk, leaves falling
    def autumn(cv, t, d, T):
        pan = 300 + t * 30
        env.city_street(cv, t, pan, 'autumn', peds=False, cafe_x=900)
        draw_person(cv, 'woman', 280, 300, 1.4, t, facing=1, walk=t * 1.2, outfit='woman_autumn', expr='laugh' if t > .6 else 'smile',
                    blink=blink_at(T, 1), arms='hold')
        draw_person(cv, 'man', 330, 300, 1.48, t, facing=1, walk=t * 1.2 + .5, outfit='man_autumn', expr='smile',
                    blink=blink_at(T, 2), arms='hold_l')
        env.falling_leaves(cv, t, C('#e78a35', '#b94d37', '#ffd07b'), 26)
        cv.vignette(.3)
    S.append(Shot(s('A06', -0.15), autumn, 'autumn walk', xfade=0.3))

    # 8. laughter under one umbrella in the rain
    def rainy(cv, t, d, T):
        pan = 500 + t * 12
        env.city_street(cv, t, pan, 'rain', peds=False, cafe_x=760)
        env.rain(cv, t)
        draw_person(cv, 'woman', 300, 320, 1.6, t, facing=1, walk=t * 1.1, outfit='woman_autumn', expr='laugh', blink=0)
        draw_person(cv, 'man', 352, 320, 1.7, t, facing=-1, walk=t * 1.1 + .4, outfit='man_autumn', expr='laugh',
                    arms='umbrella_l')
        ux, uy = 330, 128
        cv.poly([(ux - 60, uy + 14), (ux, uy - 14), (ux + 60, uy + 14)], hexc('#b94d37'), outline=hexc('#1a1420'))
        for j in range(-2, 3):
            cv.line(ux, uy - 14, ux + j * 30, uy + 14, hexc('#7a2f24'))
        cv.line(ux, uy - 14, ux + 2, uy + 70, hexc('#2a2028'), 2)
        for k in range(6):  # puddle ripples
            ph = (t * .8 + k / 6) % 1
            cv.ellipse(80 + k * 97, 345, 4 + ph * 14, 1 + ph * 3, hexc('#8a9ac8'), alpha=1 - ph)
        cv.vignette(.35)
    S.append(Shot(s('A07', -0.25), rainy, 'rain umbrella', xfade=0.3))

    # 9. candle-lit dinner, sharing dreams (thought bubbles)
    def dinner(cv, t, d, T):
        env.interior(cv, ('#2a1a28', '#4a2a38'), ('#2a1a20', '#160e12'), 290)
        for k in range(5):
            cv.add_light(80 + k * 120, 60, 40, (70, 50, 20), .5)
        cv.rect(180, 250, 460, 260, hexc('#e8d8c0')); cv.rect(186, 260, 454, 300, hexc('#d8c4a8'))
        draw_person(cv, 'woman', 210, 340, 1.9, t, facing=1, sit=True, outfit='woman_summer', expr='smile', blink=blink_at(T, 1),
                    look=(.5, -.2), arms='reach')
        draw_person(cv, 'man', 430, 340, 2.0, t, facing=-1, sit=True, outfit='man_default', expr='smile', blink=blink_at(T, 2))
        cv.rect(318, 222, 322, 250, (250, 245, 230))
        fl = 0.8 + 0.2 * math.sin(t * 20)
        cv.ellipse(320, 216, 2.5, 5 * fl, hexc('#ffd07b')); cv.px(320, 214, (255, 255, 255))
        cv.add_light(320, 220, 160, (120, 80, 20), .7)
        # dream bubbles: a home, the sea, a little garden of stars
        for i, (bx, by, icon) in enumerate([(240, 70, 'house'), (400, 60, 'star'), (320, 36, 'heart')]):
            sh = smooth((t - 0.3 - i * .45) / .4)
            if sh <= 0:
                continue
            cv.disc(bx, by, 22 * sh + 1, hexc('#1a1420')); cv.disc(bx, by, 22 * sh, (250, 244, 236))
            cv.disc(bx - 14, by + 26, 4 * sh, (250, 244, 236)); cv.disc(bx - 20, by + 36, 2.5 * sh, (250, 244, 236))
            if sh > .8:
                if icon == 'house':
                    cv.poly([(bx - 10, by), (bx, by - 10), (bx + 10, by)], hexc('#b94d37')); cv.rect(bx - 8, by, bx + 8, by + 10, hexc('#e0a542'))
                    cv.rect(bx - 2, by + 4, bx + 2, by + 10, hexc('#5a3a32'))
                elif icon == 'star':
                    for k in range(5):
                        a = k * 1.2566 - 1.57
                        cv.line(bx, by, bx + 10 * math.cos(a), by + 10 * math.sin(a), hexc('#f5c66b'), 2)
                else:
                    cv.disc(bx - 4, by - 2, 5, hexc('#dc5a6a')); cv.disc(bx + 4, by - 2, 5, hexc('#dc5a6a'))
                    cv.poly([(bx - 9, by), (bx + 9, by), (bx, by + 10)], hexc('#dc5a6a'))
        cv.vignette(.4)
    S.append(Shot(s('A07', 1.35), dinner, 'dinner dreams', xfade=0.3))

    # 10. holding hands at a sunset viewpoint -> they fall in love (slow push-in on him)
    def sunset_love(cv, t, d, T):
        k = smooth(t / d)
        env.sky(cv, C('#3c3a6a', '#784B59', '#CA8B83', '#F4C78B', '#ffe0a0'), 260, sun=(320, 236, 26, hexc('#ffd08a')))
        ys = 262 + 6 * np.sin(np.arange(W) * .02)
        for x in range(W):
            cv.a[int(ys[x]):, x] = hexc('#3a2238')
        u = 1.6 + k * .5
        draw_person(cv, 'woman', 300 - k * 10, 330 + k * 30, u, t, facing=1, outfit='woman_default', expr='content',
                    arms='hold', head_tilt=.12)
        draw_person(cv, 'man', 344 + k * 10, 330 + k * 30, u * 1.04, t, facing=-1, outfit='man_default', expr='content',
                    arms='hold_l')
        for i in range(8):  # rising heart sparkles
            ph = (t * .5 + i / 8) % 1
            hx = 322 + 30 * math.sin(i * 2.3 + t); hy = 200 - ph * 120
            if ph < .9:
                cv.disc(hx - 1.5, hy, 1.6, hexc('#ffb0b8')); cv.disc(hx + 1.5, hy, 1.6, hexc('#ffb0b8'))
                cv.px(hx, hy + 2, hexc('#ffb0b8'))
        cv.glow(320, 236, 140, hexc('#ffe0a0'), .35)
        cv.vignette(.35)
    S.append(Shot(s('A07', 2.75), sunset_love, 'sunset in love', xfade=0.35))
    return S
