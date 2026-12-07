"""CHAPTER 09 - NINE MONTHS OF LOVE  (C16-C43): dual-world pregnancy time-lapse"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_person, draw_bust, draw_head
from bp import env, anatomy as an
from bp.embryo import draw_embryo, draw_fetus, womb, cord
from bp.film import Shot, blink_at, caption_lower, time_marker
from chapters.common import *

TITLE = 'NINE MONTHS OF LOVE'
GA_NOTE = 'PREGNANCY WEEKS ARE COUNTED FROM THE LAST PERIOD'


def belly_for(week):
    return clamp((week - 8) / 30.0) ** 0.9


def cutaway(cv, x, y, r, show, painter):
    """Circular pixel-art cutaway window into the biological world."""
    if show <= 0:
        return
    rr = r * smooth(show)
    sub = Canvas()
    painter(sub)
    x0, y0, m, _, _ = cv.ellipse_mask(x, y, rr, rr)
    if m is not None:
        reg = cv.a[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        src = sub.a[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        reg[m] = src[m]
    cv.ring(x, y, rr, 2, (255, 241, 221))


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w

    def womb_scene(cv, t, week, kick=0.0, head_down=False, labels=()):
        env.womb_bg(cv, t)
        R = 150
        pc = womb(cv, 320, 185, R, t)
        sc = 2.6 + 1.9 * clamp((week - 10) / 26)
        if week < 10:
            ns = (320, 185)
            draw_embryo(cv, 320, 195, 2.2 + .4 * (week - 4), week, t, beat=pulse(t, 2.2))
        else:
            ns = draw_fetus(cv, 305, 185 + (-1 if head_down else 1) * 9 * sc, sc, week, t, kick=kick, head_down=head_down)
        cord(cv, pc, ns, t, 1.0)
        return pc, ns

    # 1. inside her body (camera approaches -> cutaway) + gestational-age clarification
    def inside(cv, t, d, T):
        env.living_room(cv, t, evening=False)
        k = smooth(t / d)
        draw_person(cv, 'woman', 320, 340 + 120 * k, 2.0 + 1.6 * k, t, facing=1, outfit='woman_home', belly=.02, expr='content', arms='belly')
        cutaway(cv, 345, 220, 70, (t - .8) / .6, lambda c: womb_scene(c, t, 4.5))
        time_marker(cv, 'WEEK 4', None, show=(t - .5) / .5)
        caption_lower(cv, GA_NOTE, show=(t - .6) / .5, y=H - 74)
    S.append(Shot(s('C16', -0.2), inside, 'into the womb', xfade=0.35))

    # 2. foundations of brain, spinal cord, heart (week 6)
    def early(cv, t, d, T):
        womb_scene(cv, t, 6.0)
        an.label(cv, 'NEURAL TUBE: BRAIN + SPINAL CORD', 330, 150, 400, 60, show=(T - w('C17', 'brain')) / .6)
        an.label(cv, 'HEART', 322, 197, 200, 290, show=(T - w('C17', 'heart')) / .6)
        time_marker(cv, 'WEEK 6', '(~4 WEEKS AFTER FERTILIZATION)', show=1)
    S.append(Shot(s('C17', -0.25), early, 'organ foundations', xfade=0.35))

    # 3. tiny heart starts beating
    def heart(cv, t, d, T):
        env.womb_bg(cv, t)
        b = pulse(t, 2.3) ** 4
        draw_embryo(cv, 300, 190, 4.6, 6.5, t, beat=b)
        # heartbeat trace
        for x in range(380, 620):
            ph = ((x - 380) / 60 - t * 2.3) % 1
            y = 300 - (24 if ph < .05 else (-8 if .05 < ph < .1 else 0))
            cv.px(x, y, hexc('#ffe0e0'))
        cv.glow(309, 199, 30, hexc('#ff7080'), .5 * b)
        time_marker(cv, 'WEEK 6', None, show=1)
    S.append(Shot(s('C18', -0.1), heart, 'heartbeat'))

    # 4. week by week more recognisable (week 8)
    def wk8(cv, t, d, T):
        womb_scene(cv, t, 6.5 + 1.5 * smooth(t / d))
        time_marker(cv, f'WEEK {6 + int(2 * smooth(t / d)) if t < d * .9 else 8}', 'EMBRYO', show=1)
    S.append(Shot(s('C19', -0.2), wk8, 'week 8', xfade=0.3))

    # 5. embryonic -> fetal stage
    def fetal(cv, t, d, T):
        womb_scene(cv, t, 9 + 3 * smooth(t / d) if t > .6 else 8)
        an.caption_box(cv, 'EMBRYO -> FETUS', 320, 36, show=(t - .3) / .5, scale=2)
        time_marker(cv, 'WEEK 12', 'FETUS', show=(t - .5) / .4, y=70)
    S.append(Shot(s('C20', -0.2), fetal, 'fetal stage', xfade=0.3))

    # 6. placenta & umbilical cord exchange (no direct blood mixing)
    def placenta(cv, t, d, T):
        pc, ns = womb_scene(cv, t, 14)
        pts = cord(cv, pc, ns, t)
        for i in range(5):
            ph = (t * .5 + i / 5) % 1
            j = int(ph * (len(pts) - 1)); x, y = pts[j]
            cv.disc(x, y, 3, hexc('#ff6a6a') if i % 2 else hexc('#f5c66b'))
            j2 = int((1 - ph) * (len(pts) - 1)); x2, y2 = pts[j2]
            cv.disc(x2 + 6, y2, 2, hexc('#7a8aa8'))
        an.label(cv, 'PLACENTA', pc[0], pc[1], 80, 60, show=(T - s('C21')) / .6)
        an.label(cv, 'UMBILICAL CORD', pts[5][0], pts[5][1], 500, 70, show=(T - s('C21', .8)) / .6)
        cv.rect(440, 226, 630, 298, (40, 16, 26), alpha=.8)
        for i, (txt, col) in enumerate((('> OXYGEN', '#ff8a8a'), ('> NUTRIENTS', '#f5c66b'), ('< WASTE', '#a8b8d8'))):
            if T > w('C21', ['oxygen', 'nutrients', 'waste'][i]):
                cv.text(txt, 450, 232 + i * 12, hexc(col))
        if T > w('C21', 'between'):
            cv.text('BLOODS DO NOT MIX', 450, 272, (240, 230, 235))
            cv.text('(EXCHANGE ACROSS A BARRIER)', 450, 283, (200, 180, 190))
        time_marker(cv, 'WEEK 14', None, show=1, y=40)
    S.append(Shot(s('C21', -0.2), placenta, 'placenta', xfade=0.3))

    # 7. outside the womb life changes too (reverse zoom)
    def outside(cv, t, d, T):
        env.living_room(cv, t, evening=False)
        k = 1 - smooth(t / 1.2)
        draw_person(cv, 'woman', 300, 330 + 120 * k, 2.0 + 1.4 * k, t, facing=1, outfit='woman_maternity', belly=belly_for(14), expr='content', arms='belly')
        draw_person(cv, 'man', 380, 330 + 120 * k, 2.1 + 1.4 * k, t, facing=-1, outfit='man_home', expr='smile')
        time_marker(cv, 'WEEK 14', None, show=1)
    S.append(Shot(s('C22', -0.2), outside, 'outside world', xfade=0.35))

    # 8. changes in her body (mirror, week 16)
    def changes(cv, t, d, T):
        env.interior(cv, ('#d6b8c0', '#ecd2d8'), ('#9a7480', '#7a5868'), 290)
        cv.rect(380, 60, 520, 290, hexc('#5a3a40')); cv.rect(386, 66, 514, 284, hexc('#c8dce6'))
        draw_person(cv, 'woman', 260, 330, 2.1, t, facing=1, outfit='woman_maternity', belly=belly_for(16), expr='content', arms='belly', look=(.4, .6))
        # mirror reflection
        draw_person(cv, 'woman', 450, 290, 1.4, t, facing=-1, outfit='woman_maternity', belly=belly_for(16), expr='content', arms='belly_l')
        cv.rect(386, 66, 514, 284, hexc('#e8f4fa'), alpha=.25)
        time_marker(cv, 'WEEK 16', None, show=1)
    S.append(Shot(s('C23', -0.2), changes, 'body changes'))

    # 9. difficult mornings (morning sickness; he brings tea)
    def mornings(cv, t, d, T):
        env.kitchen(cv, t)
        draw_person(cv, 'woman', 300, 330, 2.0, t, facing=1, outfit='woman_home', belly=belly_for(16), expr='sick', arms='belly')
        draw_person(cv, 'man', 450 - 40 * smooth(t / 1.0), 330, 2.1, t, facing=-1, outfit='man_home', expr='worry', arms='reach_l',
                    walk=t * 1.3 if t < 1.0 else None)
        cv.rect(370 - 40 * smooth(t / 1.0), 238, 382 - 40 * smooth(t / 1.0), 248, (250, 245, 235))
        cv.text('~', 300, 120, hexc('#8ac08a'), 2)
    S.append(Shot(s('C24', -0.2), mornings, 'difficult mornings'))

    # 10. exhausting days (nap on sofa, blanket)
    def tired(cv, t, d, T):
        env.living_room(cv, t, evening=True)
        cv.ellipse(270, 238, 26, 18, hexc('#f0c3a0'))
        draw_head(cv, 'woman', 190, 228, 1.9, t, facing=1, expr='sleep', back_hair=True)
        k = smooth(t / 1.0)
        cv.poly([(205, 222 + 10 * (1 - k)), (390, 222 + 10 * (1 - k)), (395, 272), (205, 272)], hexc('#9ab8a8'), outline=hexc('#1a1420'))
        draw_person(cv, 'man', 430, 330, 2.0, t, facing=-1, outfit='man_home', expr='content', arms='reach_l')
        cv.text('Z', 175, 190 - (t * 12 % 20), (230, 230, 250), 1); cv.text('Z', 165, 175 - (t * 12 % 20), (230, 230, 250), 1)
    S.append(Shot(s('C25', -0.2), tired, 'exhausting days'))

    # 11. appointments / ultrasound
    def appointment(cv, t, d, T):
        env.clinic(cv, t)
        env.ultrasound_screen(cv, 450, 80, 150, 110, t, week=20, show=1)
        draw_person(cv, 'woman', 260, 330, 1.9, t, facing=1, outfit='woman_maternity', belly=belly_for(20), expr='smile', arms='belly')
        draw_person(cv, 'man', 330, 330, 2.0, t, facing=1, outfit='man_default', expr='smile', arms='hold_l')
        time_marker(cv, 'WEEK 20', None, show=1, x=430)
    S.append(Shot(s('C26', -0.2), appointment, 'appointment', xfade=0.3))

    def ultrasound(cv, t, d, T):
        cv.fill((14, 16, 22))
        env.ultrasound_screen(cv, 160, 50, 320, 230, t, week=20, show=smooth((t - .3) / 1.0))
        cv.add_light(320, 180, 300, (20, 30, 30), .5)
        time_marker(cv, 'WEEK 20', 'ULTRASOUND', show=1)
    S.append(Shot(s('C27', -0.2), ultrasound, 'ultrasound', xfade=0.3))

    def see_together(cv, t, d, T):
        cv.fill((18, 22, 30))
        draw_bust(cv, 'woman', 240, 170, 5.0, outfit='woman_maternity', t=t, facing=1, expr='cry_happy', tears=.8, blink=blink_at(T, 1))
        draw_bust(cv, 'man', 420, 160, 5.2, outfit='man_default', t=t, facing=-1, expr='smile', tears=.4, look=(-1, 0), blink=blink_at(T, 2))
        cv.add_light(320, 160, 280, (40, 70, 70), .6)
    S.append(Shot(s('C28', -0.2), see_together, 'see together'))

    # 12. months passed (seasons in the window)
    def months(cv, t, d, T):
        k = t / d
        env.interior(cv, ('#d6b8a8', '#ecd2c0'), ('#9a7460', '#7a5848'), 290)
        cv.rect(170, 50, 470, 230, lerpc(hexc('#8fc0e8'), hexc('#e0e8f0'), k))
        for i in range(30):
            x = 170 + (i * 37) % 300; y = 50 + ((i * 53 + t * 80) % 180)
            cv.px(x, y, (255, 255, 255) if k > .5 else hexc('#e78a35'))
        cv.rect(166, 46, 474, 50, hexc('#5a3a32')); cv.rect(166, 230, 474, 234, hexc('#5a3a32')); cv.rect(318, 50, 322, 230, hexc('#5a3a32'))
        time_marker(cv, f'WEEK {20 + int(4 * k)}', None, show=1)
    S.append(Shot(s('C29', -0.15), months, 'months passed', xfade=0.25))

    # 13. arms & legs (fetus week 24)
    def limbs(cv, t, d, T):
        womb_scene(cv, t, 24, kick=(t % 1.5) / 1.5 if t > .8 else 0)
        time_marker(cv, 'WEEK 24', None, show=1)
    S.append(Shot(s('C30', -0.2), limbs, 'limbs', xfade=0.3))

    # 14. tiny fingers and toes (close-up hand)
    def fingers(cv, t, d, T):
        env.womb_bg(cv, t)
        cx, cy = 320, 200
        cv.shaded_ellipse(cx, cy, 50, 40, C('#a8585a', '#d48478', '#f0aa98', '#ffd2c0'), outline=hexc('#6a2a3a'))
        for i in range(4):
            a = -2.2 + i * .35 + .05 * math.sin(t * 2 + i)
            cv.capsule(cx + 40 * math.cos(a), cy + 34 * math.sin(a), cx + 78 * math.cos(a), cy + 70 * math.sin(a), 9, hexc('#6a2a3a'))
            cv.capsule(cx + 40 * math.cos(a), cy + 34 * math.sin(a), cx + 78 * math.cos(a), cy + 70 * math.sin(a), 8, hexc('#f0aa98'))
        cv.capsule(cx + 30, cy + 20, cx + 70, cy + 40, 10, hexc('#6a2a3a')); cv.capsule(cx + 30, cy + 20, cx + 70, cy + 40, 9, hexc('#f0aa98'))
        cv.capsule(cx - 40, cy + 10, cx - 120, cy + 30, 22, hexc('#6a2a3a')); cv.capsule(cx - 40, cy + 10, cx - 120, cy + 30, 21, hexc('#d48478'))
        time_marker(cv, 'WEEK 24', None, show=1)
    S.append(Shot(s('C31', -0.2), fingers, 'fingers'))

    # 15. she begins feeling movement
    def feel(cv, t, d, T):
        env.living_room(cv, t, evening=False)
        surprised = t > 1.0
        draw_person(cv, 'woman', 320, 340, 2.4, t, facing=1, outfit='woman_maternity', belly=belly_for(24), arms='belly',
                    expr='surprise' if surprised and t < 2.0 else ('smile' if surprised else 'content'), look=(.3, .7))
        if surprised:
            cv.text('!', 360, 150, (255, 255, 255), 2)
        time_marker(cv, 'WEEK 24', None, show=1)
    S.append(Shot(s('C32', -0.2), feel, 'first feeling', xfade=0.3))

    # 16-19. the first movement together (evening, hand on belly) - "Did you feel that?"
    def together(cv, t, d, T):
        env.living_room(cv, T, evening=True)
        k = smooth((T - s('C33')) / 2.5)
        kick_t = T - w('C34', 'movement')
        draw_person(cv, 'woman', 280, 330, 2.2, T, facing=1, sit=True, outfit='woman_maternity', belly=belly_for(26),
                    expr='laugh' if T > s('C36') else ('surprise' if 0 < kick_t < 1.2 else 'content'), arms='belly', blink=blink_at(T, 1))
        draw_person(cv, 'man', 380, 330, 2.3, T, facing=-1, sit=True, outfit='man_home',
                    expr='laugh' if T > s('C36') else ('surprise' if 0 < kick_t < 1.0 else 'smile'), talk=TL.talk('father', T),
                    arms=dict(l=(-0.1 + 1.1 * k, 0.3), r=(0.1, -0.12)), blink=blink_at(T, 2))
        if 0 < kick_t < .5:
            cv.ring(302, 266, 6 + kick_t * 20, 1, (255, 240, 230))
        cv.add_light(80, 170, 240, (70, 45, 20), .5)
        time_marker(cv, 'WEEK 26', None, show=1)
    S.append(Shot(s('C33', -0.2), together, 'hand on belly', xfade=0.3))

    def kick_cut(cv, t, d, T):
        womb_scene(cv, t, 26, kick=clamp((t - .4) / .6))
        cv.vignette(.4)
    S.append(Shot(s('C34', 0.25), kick_cut, 'kick cutaway'))
    S.append(Shot(s('C35', -0.3), together, 'did you feel that'))

    # 20. seventh month, eighth month (walking, belly grows)
    def growing(cv, t, d, T):
        week = 28 if T < s('C38') else 32
        env.park_sunset(cv, t, pan=t * 15) if week == 28 else env.city_street(cv, t, 200 + t * 20, 'golden', peds=False)
        draw_person(cv, 'woman', 290, 320, 1.7, t, facing=1, walk=t * .9, outfit='woman_maternity', belly=belly_for(week), expr='smile', arms='hold')
        draw_person(cv, 'man', 340, 320, 1.8, t, facing=1, walk=t * .9 + .5, outfit='man_autumn', expr='smile', arms='hold_l')
        time_marker(cv, f'WEEK {week}', 'MONTH 7' if week == 28 else 'MONTH 8', show=1)
    S.append(Shot(s('C37', -0.2), growing, 'month 7'))
    S.append(Shot(s('C38', -0.2), growing, 'month 8'))

    # 21. continued growing, organs mature, head-down position
    def mature(cv, t, d, T):
        hd = t > d * .5
        womb_scene(cv, t, 32 + 4 * smooth(t / d), head_down=hd)
        an.caption_box(cv, 'ORGANS KEEP MATURING FOR LIFE OUTSIDE THE WOMB', 320, H - 74, show=(t - .4) / .5)
        time_marker(cv, 'WEEK 32' if t < d * .5 else 'WEEK 36', None, show=1)
    S.append(Shot(s('C39', -0.2), mature, 'organs mature', xfade=0.3))

    # 22. preparing a little room: tiny bed, tiny clothes, a world of possibilities
    def room(cv, t, d, T):
        prog = 0.2
        if T > s('C41'):
            prog = .5
        if T > s('C42'):
            prog = .8
        env.nursery(cv, T, prog)
        if T > s('C43'):
            draw_person(cv, 'woman', 250, 340, 2.0, T, facing=1, outfit='woman_maternity', belly=belly_for(36), expr='content', arms='belly')
            draw_person(cv, 'man', 310, 340, 2.1, T, facing=1, outfit='man_home', expr='smile', arms='hold_l')
            cv.rect(560, 280, 610, 320, hexc('#814F63')); cv.rect(575, 272, 595, 280, hexc('#5a3040'))
            cv.text('HOSPITAL BAG', 585, 262, (90, 70, 70), 1, align='center', shadow=None)
        else:
            draw_person(cv, 'man', 300, 340, 2.0, T, facing=1, outfit='man_home', expr='smile', arms='reach')
        time_marker(cv, 'WEEK 36', None, show=1)
    S.append(Shot(s('C40', -0.2), room, 'nursery', xfade=0.3))
    return S
