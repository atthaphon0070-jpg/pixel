"""CHAPTER 02 - THE LITTLE HERO IS BORN  (A08-A24)"""
import math
import numpy as np
from bp.core import *
from bp.chars import draw_sperm, draw_sperm_simple, draw_person, HERO_COLS, HERO_OUT
from bp import env, anatomy as an
from bp.film import Shot, blink_at, caption_lower
from chapters.common import *

TITLE = 'THE LITTLE HERO IS BORN'
FAC_CELLS = C('#173450', '#247B9B', '#46a8c8', '#8ad8ef')


def shots(TL):
    S = []
    s, e, w = TL.s, TL.e, TL.w
    talk = lambda T: TL.talk('hero', T)

    # 1. human -> medical silhouette (match cut) -> highlight testes
    def to_hud(cv, t, d, T):
        an.hud_bg(cv, t)
        k = smooth(t / 1.2)
        z = 1 + 1.6 * smooth((t - 1.6) / (d - 1.6))
        h = 260 * z
        px, py = 320, 330 + (h - 260) * 0.62
        if k < 1:
            # the man's figure dissolving into the scan silhouette
            tmp = Canvas(cv.a.copy())
            env.sky(tmp, C('#3c3a6a', '#784B59', '#CA8B83', '#F4C78B'), 260)
            draw_person(tmp, 'man', 320, 338, 2.6, t, facing=0, expr='content')
            tmp.dissolve(cv, k)
            cv.a[:] = tmp.a
        an.body_silhouette(cv, px, py, h, 'male') if k > 0.3 else None
        if k >= 1:
            ox, oy = an.pelvis_point(px, py, h)
            an.highlight(cv, ox - 0 * z, oy + 4 * z, 5 * z, t)
            an.label(cv, 'TESTES', ox, oy + 4 * z, ox + 70, oy - 40, show=(t - 1.3) / .8)
            hud_frame(cv)
    S.append(Shot(s('A08', -0.4), to_hud, 'match cut to anatomy', xfade=0.0))

    # 2. crash zoom into the seminiferous tubules
    def tubules(cv, t, d, T):
        z = 0.45 + 2.3 * ease_io(t / d)
        env.tubule_field(cv, t, zoom=z, glow_idx=(0, 0))
        if t < .35:
            cv.fade((255, 255, 255), 1 - t / .35)
        an.label(cv, 'SEMINIFEROUS TUBULES', 320, 180 - 0, 430, 70, show=(t - .6) / 1.0)
        an.caption_box(cv, 'THOUSANDS OF TINY WINDING TUBES', 320, H - 74, show=(t - 1.5) / .6) if t < d - .5 else None
        hud_frame(cv)
    S.append(Shot(s('A09', -0.25), tubules, 'zoom tubules'))

    # 3. the living factory: meiosis 46 -> 23
    def factory_meiosis(cv, t, d, T):
        env.factory_bg(cv, t, pan=t * 12)
        crowd(cv, t, 20, 5, y0=10, y1=110, vx=8, s=(0.5, 0.9), dim=((23, 52, 80), .5), col=(200, 230, 245))
        k = t / d
        cx, cy = 320, 170
        if k < 0.33:
            cell_round(cv, cx, cy, 30, FAC_CELLS + [hexc('#E6F4FC')])
            cv.text('46', cx, cy - 4, (255, 255, 255), 2, align='center', shadow=(10, 30, 50))
        elif k < 0.62:
            sp = smooth((k - .33) / .12) * 38
            for dx in (-1, 1):
                cell_round(cv, cx + dx * sp, cy, 24, FAC_CELLS + [hexc('#E6F4FC')])
                cv.text('46', cx + dx * sp, cy - 4, (255, 255, 255), 1, align='center', shadow=(10, 30, 50))
        else:
            sp = smooth((k - .62) / .12)
            for i, (dx, dy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
                x = cx + dx * (38 + sp * 20); y = cy + dy * sp * 34
                cell_round(cv, x, y, 18, FAC_CELLS + [hexc('#E6F4FC')])
                cv.text('23', x, y - 3, hexc('#FFD07B'), 1, align='center', shadow=(10, 30, 50))
        caption_lower(cv, 'MEIOSIS: 46 CHROMOSOMES -> 23 PER SPERM CELL', show=(t - .4) / .5, y=36)
    S.append(Shot(s('A10', -0.2), factory_meiosis, 'factory meiosis', xfade=0.3))

    # 4. among them, one unusual little swimmer (round spermatid opens its eyes)
    def spot(cv, t, d, T):
        env.factory_bg(cv, t, pan=40 + t * 6)
        r = np.random.default_rng(3)
        for i in range(14):
            x = 40 + i * 44 + 6 * math.sin(i); y = 150 + 30 * math.sin(i * 1.7)
            sc = 0.9 + .3 * r.random()
            if i == 7:
                continue
            draw_sperm(cv, x, y, sc, t + i, expr='neutral', show_face=False, tail_len=18 + 10 * r.random(), tail_amp=1.5)
        k = smooth(t / 1.0)
        cv.fade((10, 20, 35), .45 * k)
        cv.glow(340, 170, 60, hexc('#E6F4FC'), .5 * k)
        cell_round(cv, 340, 170, 16, HERO_COLS, nucleus=False, out=HERO_OUT)
        if t > 1.6:
            op = smooth((t - 1.6) / .3)
            for ex in (334, 346):
                cv.ellipse(ex, 168, 3.2, 4.0 * op, HERO_OUT)
                cv.ellipse(ex, 168, 2.4, 3.2 * op, (255, 255, 255))
                if op > .6:
                    cv.disc(ex + 1, 169, 1.3, (20, 26, 44))
    S.append(Shot(s('A11', -0.25), spot, 'the unusual one', xfade=0.25))

    # 5. head takes shape
    def head_shape(cv, t, d, T):
        env.factory_bg(cv, t, pan=60)
        cv.fade((10, 20, 35), .45)
        cv.glow(320, 175, 80, hexc('#E6F4FC'), .5)
        k = smooth(t / (d * .8))
        draw_sperm(cv, 320, 175, 4.2 * (0.85 + .15 * k), t, expr='surprised' if k > .7 else 'neutral', squash=0.7 + 0.3 * k,
                   tail_len=1, blink=blink_at(T), look=(0.3, 0))
        cv.text('...', 360, 130, (230, 240, 250), 1)
    S.append(Shot(s('A12', -0.1), head_shape, 'head forms'))

    # 6. tail grows
    def tail_grow(cv, t, d, T):
        env.factory_bg(cv, t, pan=60)
        cv.fade((10, 20, 35), .45)
        cv.glow(360, 175, 80, hexc('#E6F4FC'), .5)
        k = smooth(t / d)
        draw_sperm(cv, 380, 175, 3.6, t, expr='surprised', tail_len=2 + 34 * k, tail_amp=1.5, look=(-1, .2))
        for i in range(3):
            cv.px(380 - (8 + 34 * k) * 3.6 - 4, 175 + 3 * math.sin(t * 9 + i), (255, 255, 200))
    S.append(Shot(s('A13', -0.1), tail_grow, 'tail grows'))

    # 7. everything seemed perfect
    def perfect(cv, t, d, T):
        env.factory_bg(cv, t, pan=60 + t * 4)
        cv.fade((10, 20, 35), .35)
        draw_sperm(cv, 360, 170, 3.8, t, expr='happy', tail_amp=1.4, tail_freq=.4, blink=blink_at(T))
        for i in range(4):
            a = t * 2 + i * 1.57
            stars_impact(cv, 360 + 50 * math.cos(a), 150 + 20 * math.sin(a), t, n=1, r=0)
    S.append(Shot(s('A14', -0.15), perfect, 'perfect'))

    # 8. until he tried to move: tail flails (anticipation)
    def try_move(cv, t, d, T):
        env.factory_bg(cv, t, pan=60)
        cv.fade((10, 20, 35), .3)
        k = t / d
        draw_sperm(cv, 360 + 3 * math.sin(t * 30) * k, 170, 3.8, t, expr='determined' if k < .5 else 'surprised',
                   tail_mode='chaotic' if k > .45 else 'normal', tail_amp=2 + 2 * k, look=(-0.6, 0))
        if k > .45:
            cv.text('?!', 400, 120, (255, 255, 255), 2, shadow=(10, 20, 40))
    S.append(Shot(s('A15', -0.2), try_move, 'tries to move'))

    # 9. "Whoa! How do you control this thing?" - spinning, wild tail (WOW 02)
    def whoa(cv, t, d, T):
        env.factory_bg(cv, t * 3, pan=60 + 30 * math.sin(t * 3))
        cv.fade((10, 20, 35), .25)
        x = 320 + 70 * math.sin(t * 2.2); y = 175 + 30 * math.sin(t * 3.1)
        draw_sperm(cv, x, y, 3.6, t, ang=math.sin(t * 5) * 0.9, expr='panic', talk=talk(T), tail_mode='chaotic', tail_amp=4)
        speedlines(cv, t, (140, 200, 230), 14, 3, dir=1, speed=300)
        apply_shake(cv, *shake(T, [(s('A16'), 4, 2)]))
    S.append(Shot(s('A16', -0.25), whoa, 'whoa'))

    # 10. spun around, bumped into another cell, pretended nothing happened
    def bump(cv, t, d, T):
        env.factory_bg(cv, t, pan=100)
        cv.fade((10, 20, 35), .25)
        hit = w('A17', 'bumped') - s('A17') + 0.15
        pret = w('A17', 'pretended') - s('A17')
        cell_round(cv, 470, 175, 34, FAC_CELLS + [hexc('#E6F4FC')])
        # the bumped cell's reaction
        if t > hit:
            cv.ellipse(462, 165, 3, 3.5, (255, 255, 255)); cv.ellipse(478, 165, 3, 3.5, (255, 255, 255))
            cv.disc(463, 166, 1.4, (20, 26, 44)); cv.disc(477, 166, 1.4, (20, 26, 44))
            cv.line(470 - 5, 186, 470 + 5, 186, (20, 40, 60))
        if t < hit:
            k = t / hit
            x = 220 + 200 * k; y = 175 + 20 * math.sin(k * 9)
            draw_sperm(cv, x, y, 3.0, t, ang=k * 12.0, expr='scared', tail_mode='chaotic')
        elif t < pret:
            kk = t - hit
            x = 420 - 40 * ease_out(kk / .4); y = 175
            draw_sperm(cv, x, y, 3.0, t, ang=-0.3 * math.exp(-kk * 4) * math.sin(kk * 20), expr='surprised', tail_mode='limp')
            stars_impact(cv, 446, 160, t, n=5, r=12)
            burst(cv, 440, 175, kk, .2)
        else:
            draw_sperm(cv, 380, 178, 3.0, t, expr='smug', look=(-1, -.5), tail_amp=1.0, tail_freq=.3)
            for i in range(3):  # innocent whistle notes
                ph = (t * .8 + i / 3) % 1
                cv.text('~', 330 - ph * 20, 140 - ph * 30, (220, 240, 255), 1, shadow=None)
        apply_shake(cv, *shake(T, [(s('A17') + hit, 6, 4)]))
    S.append(Shot(s('A17', -0.15), bump, 'bump'))

    # 11. "Yep. Completely intentional." close-up
    def intentional(cv, t, d, T):
        env.factory_bg(cv, t, pan=140)
        cv.fade((10, 20, 35), .3)
        draw_sperm(cv, 330, 185, 6.2, t, expr='smug', talk=talk(T), tail_amp=1.0, tail_freq=.3, look=(.4, -.2), blink=blink_at(T))
        cell_round(cv, 560, 150, 40, FAC_CELLS + [hexc('#E6F4FC')])
        cv.text('...', 548, 96, (230, 240, 250), 2, shadow=(10, 20, 40))
    S.append(Shot(s('A18', -0.15), intentional, 'intentional'))

    # 12. weeks pass: maturation time-lapse
    def weeks(cv, t, d, T):
        env.factory_bg(cv, t * 6, pan=160 + t * 30)
        k = t / d
        crowd(cv, t, 30, 8, vx=10, s=(0.6, 1.1), y0=40, y1=300, dim=((23, 52, 80), .5) if k < .5 else None)
        draw_sperm(cv, 320, 180, 3.0 + k * .6, t, expr='determined', tail_amp=2.2, blink=blink_at(T))
        an.caption_box(cv, 'SPERM DEVELOPMENT TAKES ABOUT TWO MONTHS', 320, 40, show=(t - .3) / .5)
        cv.text(f'WEEK {1 + int(k * 9)}', 320, 300, (230, 240, 250), 2, align='center', shadow=(10, 20, 40))
    S.append(Shot(s('A19', -0.2), weeks, 'weeks pass', xfade=0.3))

    # 13. 23 chromosomes inside the head
    def chromos(cv, t, d, T):
        env.factory_bg(cv, 3, pan=200)
        cv.fade((8, 16, 30), .55)
        draw_sperm(cv, 200, 190, 6.6, t, expr='wonder', tail_amp=1.0, tail_freq=.3, look=(1, -.3), blink=blink_at(T))
        # cutaway panel
        cv.rect(330, 70, 600, 290, (12, 24, 40)); cv.rect(330, 70, 600, 72, hexc('#63CFEB'))
        cv.line(250, 170, 330, 120, hexc('#63CFEB'))
        n = 23 * clamp((t - .3) / (d * .7))
        chromosome_grid(cv, 465, 175, n, hexc('#8ad8ef'), cols=6, s=2.1, gap=34)
        cv.text('23 CHROMOSOMES', 465, 80, hexc('#FFD07B'), 1, align='center', shadow=None)
        cv.text("FROM THE FATHER", 465, 274, (200, 220, 235), 1, align='center', shadow=None)
    S.append(Shot(s('A20', -0.15), chromos, 'chromosomes', xfade=0.25))

    # 14. midpiece full of mitochondria: energy
    def mito(cv, t, d, T):
        env.factory_bg(cv, 3, pan=240)
        cv.fade((8, 16, 30), .45)
        k = clamp(t / d)
        draw_sperm(cv, 470, 170, 7.0, t, expr='determined' if k > .55 else 'surprised', tail_amp=1.0 + 2 * k, tail_freq=.3 + k,
                   blink=blink_at(T))
        # magnifier on midpiece
        mx, my = 470 - 7 * 7 * .92 - 3.6 * 7 / 2, 170
        cv.ring(mx, my, 34, 2, hexc('#FFD07B'))
        cv.line(mx - 24, my + 24, mx - 70, my + 80, hexc('#FFD07B'), 3)
        for i in range(8):  # spiral of mitochondria
            a = i / 8 * 6.283 + t * 2
            px = mx - 22 + i * 6; py = my + 7 * math.sin(a)
            cv.ellipse(px, py, 4, 2.4, hexc('#e78a35'), ang=a * .3)
            cv.ellipse(px, py, 2.4, 1.2, hexc('#FFD07B'), ang=a * .3)
        if k > .4:
            for i in range(6):  # energy flowing to tail
                ph = (t * 2 + i / 6) % 1
                cv.disc(mx - 30 - ph * 160, my + 10 * math.sin(ph * 12 + t * 13), 2, hexc('#fff1be'))
        an.label(cv, 'MITOCHONDRIA', mx, my - 30, mx - 40, my - 90, show=(t - .4) / .8)
        an.caption_box(cv, 'ENERGY FOR MOVEMENT', 160, H - 74, show=(t - 2.0) / .5)
    S.append(Shot(s('A21', -0.15), mito, 'mitochondria', xfade=0.25))

    # 15. route: testis -> epididymis (anatomical navigation)
    def to_epi(cv, t, d, T):
        an.hud_bg(cv, t)
        an.male_schematic(cv, 340, 160, 2.2, t, hl='epididymis' if t > 1.2 else 'testis', prog=0.14 * smooth(t / 2.2),
                          labels=[('testis', 'TESTIS', -60, 40, (t - .2) / .6), ('epididymis', 'EPIDIDYMIS', -70, -40, (t - 1.0) / .6)])
        hud_frame(cv)
    S.append(Shot(s('A22', -0.15), to_epi, 'route epididymis', xfade=0.3))

    # 16. inside the epididymis, surrounded by millions
    def epi(cv, t, d, T):
        env.duct_tunnel(cv, t, 40 + t * 8, cols=C('#14304a', '#1e4a6a', '#2a6a8a', '#4a94b0'))
        crowd(cv, t, 70, 12, vx=6, s=(0.6, 1.4), y0=60, y1=300, jitter=.4)
        draw_sperm(cv, 320, 185, 2.6, t, expr='neutral', tail_amp=1.6, look=(-.6, 0), blink=blink_at(T))
        caption_lower(cv, 'EPIDIDYMIS: SPERM CONTINUE TO MATURE', show=(t - .3) / .5, y=36)
    S.append(Shot(s('A22', 3.2), epi, 'epididymis crowd', xfade=0.3))

    # 17. waiting for something exciting
    def waiting(cv, t, d, T):
        env.duct_tunnel(cv, t * .2, 120, cols=C('#14304a', '#1e4a6a', '#2a6a8a', '#4a94b0'))
        crowd(cv, t * .2, 40, 13, vx=2, s=(0.8, 1.5), y0=60, y1=300, jitter=.1, mode='limp')
        draw_sperm(cv, 320, 190, 4.0, t, expr='bored', tail_amp=0.6, tail_freq=.2, look=(.8, -.6))
        for i in range(3):  # ticking clock icon
            cv.ring(420, 110, 14, 2, (230, 240, 250))
        a = t * 4
        cv.line(420, 110, 420 + 10 * math.sin(a), 110 - 10 * math.cos(a), (255, 208, 123))
        cv.text('Z', 200 + 6 * math.sin(t * 2), 150 - (t * 15 % 30), (200, 220, 235), 1)
    S.append(Shot(s('A23', -0.12), waiting, 'waiting'))

    # 18. "Is this seriously all we do around here?" - background swimmers react silently
    def bored(cv, t, d, T):
        env.duct_tunnel(cv, t * .2, 160, cols=C('#14304a', '#1e4a6a', '#2a6a8a', '#4a94b0'))
        for i, (x, y) in enumerate(((120, 120), (530, 130), (140, 270), (520, 280))):
            look = (1 if x < 320 else -1, .3 if y < 180 else -.3) if t > 0.8 else (0, 0)
            draw_sperm(cv, x, y, 1.9, t + i, dir=1 if x < 320 else -1, expr='bored' if t < 1.2 else 'serious', look=look,
                       tail_amp=.6, tail_freq=.2, variant='extra')
        draw_sperm(cv, 320, 195, 5.6, t, expr='bored', talk=talk(T), tail_amp=0.8, tail_freq=.3, look=(.2, -.3), blink=blink_at(T))
    S.append(Shot(s('A24', -0.15), bored, 'is this seriously'))
    return S
