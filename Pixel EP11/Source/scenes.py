"""EP.11 'The Wrong Destination' — shot list timed to the narration.

Every shot is a function of global time t (seconds) returning
(float image, post-settings dict, labels list)."""
import math
import numpy as np
from engine import (W, H, XX, YY, hexc, mix, ease, ease_io, ease_out, ease_in, lin,
                    draw_char, draw_mini, expr, blink_amount, Particles, bokeh,
                    bloom, grade, finalize, region, paint)
from envs import (TEAL, ADVENT, GOLD, bg_tunnel, tunnel_streaks, tunnel_crowd,
                  bg_passage, passage_walls, inlet_jets, passage_crowd, Cam, F_PX,
                  bathroom, droplet_surface, glint)

T_END = 76.0
FPS = 30

ENV_TEAL = dict(key=(1.0, 1.0, 1.0), rim=hexc('#7DF6FF'), rim_amt=0.5, glow=0.0, glow_col=hexc('#FFF2C4'))
ENV_ADV = dict(key=(1.0, 0.98, 0.96), rim=hexc('#FFB27A'), rim_amt=0.5, glow=0.0, glow_col=hexc('#FFF2C4'))
ENV_BATH = dict(key=(0.86, 0.9, 0.97), rim=hexc('#E4F0FF'), rim_amt=0.35, glow=0.0, glow_col=hexc('#FFFFFF'))
ENV_SAD = dict(key=(0.78, 0.83, 0.93), rim=hexc('#C4D6EA'), rim_amt=0.3, glow=0.0, glow_col=hexc('#FFFFFF'))


def env_gold(g):
    return dict(key=(1.0, 0.96, 0.86), rim=hexc('#FFF6D6'), rim_amt=0.55, glow=g * 0.6, glow_col=hexc('#FFF0C0'))


SEEDS = {'robito': 11, 'david': 23, 'lisa': 37}

P_DUST = Particles(260, 1)
P_FINE = Particles(420, 2, depth=(0.2, 0.7))
P_GOLD = Particles(320, 4)
P_SPEED = Particles(160, 6, depth=(0.5, 1.0))
P_SWIRL = Particles(200, 8)

DUST_TEAL = [hexc('#BFFFF5'), hexc('#7FE9FF'), hexc('#FFE7BA')]
DUST_ADV = [hexc('#FFD3A0'), hexc('#9FF1FF'), hexc('#FFB58A')]
DUST_GOLD = [hexc('#FFF6D8'), hexc('#FFE19A'), hexc('#FFFFFF')]


def bob(t, i, amp=3.0, f=2.2):
    return math.sin(t * f + i * 2.1) * amp, math.cos(t * f * 0.8 + i * 1.3) * amp * 0.7


def ch(img, name, x, y, s, st, t, env, **kw):
    kw.setdefault('blink', blink_amount(t, SEEDS[name]))
    draw_char(img, name, x, y, s, st, env=env, t=t, **kw)


def post(**kw):
    d = dict(bloom_thr=0.88, bloom_amt=0.4, sat=1.1, tint=(1, 1, 1), contrast=1.05,
             bright=0.0, lift=(0, 0, 0), vignette=0.35, white=0.0, black=0.0,
             black_col=(0.03, 0.05, 0.07))
    d.update(kw)
    return d


# ---------------------------------------------------------------------------
# continuous tunnel distance so cuts inside the body feel like one ride
# ---------------------------------------------------------------------------
def zoff_at(t):
    return 1.6 * t


def cu_background(t, pal, cy=110, light=0.0, dark=0.75, speed=520, dust=DUST_TEAL):
    bg = bg_tunnel(t, 180 + 14 * math.sin(t * 0.8), cy, zoff_at(t), pal, light=light,
                   pulse=1.0, detail=0.55) * dark
    P_SPEED.draw(bg, t, 0, speed, dust, alpha=0.55, streak=7)
    bokeh(bg, t, 31, 7, dust[0], 0.05, vy=speed * 0.25, rmin=8, rmax=20)
    return bg


# ============================================================== SCENE 01
def s01_hook(t):
    lt = t - 0.0
    cx = 180 + 18 * math.sin(t * 0.9)
    cy = 225 + 10 * math.sin(t * 0.7)
    img = bg_tunnel(t, cx, cy, zoff_at(t), TEAL, pulse=1.0, light=0.04)
    tunnel_crowd(img, t, cx, cy, 0.42, 26, hexc('#E2FFFB'), seed=5, alpha=0.7)
    tunnel_streaks(img, t, cx, cy, 0.9, 320, DUST_TEAL, alpha=0.8)
    k = 1 + 0.10 * lt
    base = (180, 430)
    form = {'robito': (0, -12, 20), 'david': (-80, 38, 18), 'lisa': (78, 26, 18)}
    for i, n in enumerate(('david', 'lisa', 'robito')):
        fx, fy, s = form[n]
        bx, by = bob(t, i, 4)
        x = base[0] + fx * k + bx
        y = base[1] + fy * k + by
        if n == 'robito':
            st = expr('excited', 'triumph', 0.3 + 0.3 * math.sin(t * 2))
            ang = 0.06 * math.sin(t * 2)
        elif n == 'david':
            st = expr('excited', 'wobbly', 0.5 + 0.5 * math.sin(t * 3))
            ang = 0.28 * math.sin(t * 5.5)
        else:
            st = expr('curious', 'hopeful', lin(t, 0.6, 1.8), look=(0.4, -0.7))
            ang = -0.06 * math.sin(t * 2)
        ch(img, n, x, y, s * k, st, t, ENV_TEAL, ang=ang, tail_speed=13, sweat=0.8 if n == 'david' else 0)
    return img, post(sat=1.15, tint=(0.96, 1.03, 1.06), bloom_amt=0.55), []


def s01_cu(t, name, t0, t1):
    lt = (t - t0) / (t1 - t0)
    img = cu_background(t, TEAL)
    s = 60 + 5 * lt
    x, y = 180 + math.sin(t * 2.5) * 4, 300 + math.cos(t * 2) * 3
    if name == 'robito':
        st = expr('excited', 'focused', lin(lt, 0.45, 0.9))
        ch(img, name, x, y, s, st, t, ENV_TEAL, ang=0.04 * math.sin(t * 3), tail_speed=13)
    elif name == 'david':
        st = expr('wobbly', 'excited', lin(lt, 0.55, 1.0))
        ch(img, name, x, y, s, st, t, ENV_TEAL, ang=0.22 * math.sin(t * 7), tail_speed=14,
           sweat=1.0, squash=0.05 * math.sin(t * 14))
    else:
        st = expr('curious', 'hopeful', lin(lt, 0.4, 0.95), look=(0.55, -0.6))
        ch(img, name, x, y, s, st, t, ENV_TEAL, ang=-0.05, tail_speed=11, blush=0.3)
    return img, post(sat=1.15, tint=(0.96, 1.03, 1.06)), []


def s01_reveal(t):
    lt = lin(t, 4.75, 7.85)
    cx = 180 + 12 * math.sin(t * 0.6)
    cy = 260 - 20 * ease_io(lt)
    img = bg_tunnel(t, cx, cy, zoff_at(t), TEAL, pulse=1.0, light=0.12 * lt, radius=150 + 40 * lt)
    tunnel_crowd(img, t, cx, cy, 0.25, 70, hexc('#DFFFFA'), seed=9, alpha=0.75, smax=5)
    tunnel_streaks(img, t, cx, cy, 0.5, 260, DUST_TEAL, alpha=0.6)
    p = ease_io(lt)
    form = {'robito': (0, -10), 'david': (-60, 30), 'lisa': (60, 20)}
    for i, n in enumerate(('david', 'lisa', 'robito')):
        fx, fy = form[n]
        sc = 1 - 0.55 * p
        bx, by = bob(t, i, 3)
        x = mix(180, cx, p * 0.85) + fx * sc + bx
        y = mix(470, cy + 60, p) + fy * sc + by
        s = 17 * sc + 0.0
        st = expr('excited', 'focused', p) if n == 'robito' else (
            expr('excited', 'wobbly', 0.4) if n == 'david' else expr('hopeful', look=(0, -0.8)))
        ch(img, n, x, y, s, st, t, ENV_TEAL, ang=(0.25 * math.sin(t * 5) if n == 'david' else 0.0),
           tail_speed=12)
    return img, post(sat=1.15, tint=(0.96, 1.03, 1.06), bloom_amt=0.55), []


# ============================================================== SCENE 02
VAS_PAL = TEAL.lerp(ADVENT, 0.45)


def camy_vas(t):
    return -95 * (t - 7.85)


def trio_in_passage(img, t, camy, zoom, base_y, s, perist, pspeed, exprs, env, spread=34,
                    offsets=None, angs=None, tail_speed=12, extra=None):
    out = {}
    order = ('david', 'lisa', 'robito')
    rel = offsets or {'robito': (0, -20), 'david': (-spread, 22), 'lisa': (spread, 16)}
    for i, n in enumerate(order):
        fx, fy = rel[n]
        sy = base_y + fy
        wy = (sy - H / 2) / zoom + H / 2 + camy
        xl, xr, bul = passage_walls(np.array([wy]), t, perist, pspeed)
        cxw = (xl[0] + xr[0]) / 2
        push = bul[0] * 0.35
        x = (cxw - W / 2) * zoom + W / 2 + fx * zoom * 0.0 + fx
        bx, by = bob(t, i, 2.5)
        x += bx
        y = sy + by - push * zoom
        sq = min(0.12, bul[0] / 200)
        a = angs[n] if angs else 0.05 * math.sin(t * 2 + i)
        kw = dict(extra.get(n, {})) if extra else {}
        ch(img, n, x, y, s, exprs[n], t, env, ang=a, squash=sq, tail_speed=tail_speed, **kw)
        out[n] = (x, y)
    return out


def s02_vas(t):
    lt = lin(t, 7.85, 14.6)
    camy = camy_vas(t)
    zoom = 1.0 + 0.18 * ease_io(lt)
    img, _ = bg_passage(t, camy, VAS_PAL, perist=24, pspeed=170, zoom=zoom)
    passage_crowd(img, t, camy, 46, hexc('#E4FBFF'), seed=7, speed=70, zoom=zoom, perist=24, pspeed=170)
    P_DUST.draw(img, t, 0, -50, DUST_TEAL, alpha=0.7, sway=4)
    ex = {'robito': expr('focused', look=(0, -0.7)),
          'david': expr('excited', 'wobbly', 0.5 + 0.5 * math.sin(t * 2.5)),
          'lisa': expr('curious', look=(-0.5 * math.sin(t * 0.8), -0.4))}
    trio_in_passage(img, t, camy, zoom, 400, 15 * zoom, 24, 170, ex, ENV_ADV,
                    angs={'robito': 0.0, 'david': 0.18 * math.sin(t * 4), 'lisa': 0.05})
    a = lin(t, 10.6, 11.2) * (1 - lin(t, 14.0, 14.5))
    labels = [('VAS DEFERENS', 300, 150, 262, 205, a)]
    return img, post(sat=1.15, contrast=1.08, tint=(0.98, 1.0, 1.04)), labels


def s02_surge(t):
    lt = lin(t, 14.6, 17.0)
    zoom = 1.55
    camy = camy_vas(14.6) - (95 * (t - 14.6) + 60 * (t - 14.6) ** 2)
    shake = 1.6 * math.sin(t * 37) * math.exp(-((t - 15.4) ** 2) / 0.2)
    img, _ = bg_passage(t, camy, VAS_PAL.lerp(ADVENT, 0.3), perist=36, pspeed=230, zoom=zoom,
                        cxo=shake)
    passage_crowd(img, t, camy, 30, hexc('#E4FBFF'), seed=8, speed=160, zoom=zoom, perist=36, pspeed=230)
    P_SPEED.draw(img, t, 0, 380 + 200 * lt, DUST_ADV, alpha=0.6, streak=5)
    ex = {'robito': expr('focused', 'wobbly', lin(t, 15.1, 15.6) * 0.7),
          'david': expr('wobbly', 'scared', lin(t, 15.0, 15.5)),
          'lisa': expr('curious', 'worried', lin(t, 15.0, 15.7))}
    trio_in_passage(img, t, camy, zoom, 360, 15 * zoom, 36, 230, ex, ENV_ADV, spread=50,
                    angs={'robito': 0.1 * math.sin(t * 5), 'david': 0.3 * math.sin(t * 6),
                          'lisa': -0.12 * math.sin(t * 5)}, tail_speed=16,
                    extra={'david': dict(sweat=1.0)})
    return img, post(sat=1.18, contrast=1.1, tint=(1.0, 0.99, 1.02)), []


def passage_cu_bg(t, zoom, pal, speed=420, dir_x=0.0):
    camy = camy_vas(t)
    img, _ = bg_passage(t, camy, pal, perist=30, pspeed=200, zoom=zoom)
    img = img * 0.85
    P_SPEED.draw(img, t, dir_x, speed, DUST_ADV, alpha=0.6, streak=6)
    bokeh(img, t, 41, 6, hexc('#FFD3A0'), 0.05, vy=120, rmin=8, rmax=18)
    return img


def s02_david_spin(t):
    lt = lin(t, 17.0, 18.95)
    img = passage_cu_bg(t, 2.4, VAS_PAL.lerp(ADVENT, 0.4))
    # swirl of particles around David
    cx, cy = 180, 300
    rng = np.random.RandomState(5)
    n = 90
    a0 = rng.uniform(0, 6.28, n)
    r0 = rng.uniform(70, 150, n)
    ang = a0 + t * 5.0 * (110 / r0)
    xs = cx + np.cos(ang) * r0
    ys = cy + np.sin(ang) * r0 * 0.8
    for k in range(4):
        a2 = ang - k * 0.05
        ix = (cx + np.cos(a2) * r0).astype(int)
        iy = (cy + np.sin(a2) * r0 * 0.8).astype(int)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        img[iy[ok], ix[ok]] += (hexc('#FFE3B8') - img[iy[ok], ix[ok]]) * (0.6 - k * 0.13)
    # Robito and Lisa reacting in the background
    ch(img, 'robito', 292, 128, 18, expr('worried', look=(-0.8, 0.6)), t, ENV_ADV, tail_speed=12, ang=-0.2)
    ch(img, 'lisa', 70, 170, 17, expr('scared', look=(0.8, 0.5)), t, ENV_ADV, tail_speed=12, ang=0.25)
    spin = 2 * math.pi * 2.25 * ease_io(lin(lt, 0.0, 0.82))
    dz = 1 - lin(lt, 0.82, 1.0)
    lookc = (math.cos(t * 9) * 0.8 * dz, math.sin(t * 9) * 0.6 * dz)
    st = expr('scared', 'wobbly', lin(lt, 0.8, 1.0), look=lookc, pupil=0.7)
    ch(img, 'david', cx + 6 * math.sin(t * 5), cy, 44, st, t, ENV_ADV, ang=spin + 0.15 * math.sin(t * 6),
       tail_speed=18, bend=1.2 * math.sin(t * 4) * dz, sweat=1.0)
    return img, post(sat=1.18, contrast=1.1), []


def s02_robito_course(t):
    lt = lin(t, 18.95, 20.95)
    img = passage_cu_bg(t, 2.2, VAS_PAL.lerp(ADVENT, 0.4), speed=520, dir_x=-90)
    s = 52 + 5 * ease_io(lt)
    st = expr('determined', look=(0.0, -0.75))
    ch(img, 'robito', 182 + 3 * math.sin(t * 6), 300 + 2 * math.sin(t * 9), s, st, t, ENV_ADV,
       ang=0.06 * math.sin(t * 3.0) - 0.05, tail_speed=19, tail_amp=1.2, bend=0.25)
    # David tumbling past in the background
    p = lin(lt, 0.1, 0.9)
    if 0 < p < 1:
        ch(img, 'david', mix(-30, 390, p), mix(140, 90, p), 16, expr('scared'), t, ENV_ADV,
           ang=t * 9, tail_speed=18, sweat=1.0)
    return img, post(sat=1.18, contrast=1.1), []


def s02_lisa_struggle(t):
    lt = t - 20.95
    zoom = 1.45
    camy = camy_vas(t)
    img, _ = bg_passage(t, camy, VAS_PAL.lerp(ADVENT, 0.35), perist=30, pspeed=200, zoom=zoom)
    passage_crowd(img, t, camy, 26, hexc('#E4FBFF'), seed=12, speed=120, zoom=zoom, perist=30, pspeed=200)
    P_SPEED.draw(img, t, 0, 300, DUST_ADV, alpha=0.5, streak=4)
    back = ease_io(lin(t, 22.35, 23.5))     # friends come back
    regroup = ease_io(lin(t, 22.6, 23.8))
    ry = mix(215, 300, back)
    ly = mix(450, 360, regroup) + 6 * math.sin(t * 7) * (1 - regroup)
    lx = mix(220, 205, regroup) + 10 * math.sin(t * 2.6) * (1 - regroup)
    look_r = (mix(0, 0.5, back), mix(-0.6, 0.85, lin(t, 22.0, 22.5)))
    st_r = expr('determined', 'hopeful', lin(t, 22.2, 22.8), look=look_r) if t > 22.0 else expr('determined')
    st_d = expr('wobbly', 'worried', lin(t, 22.2, 22.7), look=(0.5, 0.85)) if t > 22.0 else expr('wobbly')
    st_l = expr('worried', 'hopeful', lin(t, 23.2, 23.9), look=(0, -0.8))
    if t > 23.6:
        st_r = expr('hopeful', 'excited', lin(t, 23.6, 24.1), look=(0.4, 0.4))
        st_d = expr('worried', 'excited', lin(t, 23.6, 24.1), look=(0.6, 0.4))
    ch(img, 'david', mix(110, 135, back), ry + 25, 21, st_d, t, ENV_ADV, ang=0.2 * math.sin(t * 5) * (1 - back),
       tail_speed=15)
    ch(img, 'robito', mix(200, 170, back), ry - 5, 22, st_r, t, ENV_ADV, ang=mix(0, 0.25, back) * (1 - regroup),
       tail_speed=15, turn=0.4 * back * (1 - regroup))
    ch(img, 'lisa', lx, ly, 21, st_l, t, ENV_ADV, ang=-0.1 * math.sin(t * 4) * (1 - regroup), tail_speed=18,
       tail_amp=1.25, sweat=0.7 * (1 - regroup), blush=0.3 * regroup)
    return img, post(sat=1.15, contrast=1.08), []


# ============================================================== SCENE 03
MIX_PAL = ADVENT.lerp(TEAL, 0.3)


def camy_mix(t):
    return -60 * (t - 24.25) - 2000


def s03_glands(t):
    lt = lin(t, 24.25, 27.8)
    camy = camy_mix(t)
    c0 = camy_mix(24.25)
    il = c0 + 210
    ir = c0 + 70
    aL = ease(lin(t, 24.35, 25.0))
    aR = ease(lin(t, 26.2, 26.9))
    gold = hexc('#FFD27A')
    pearl = hexc('#FFF4E2')
    inl = [(il, -1, gold, aL), (ir, 1, pearl, aR)]
    mixamt = 0.55 * ease(lin(t, 24.6, 27.8))
    pal = MIX_PAL.lerp(GOLD, 0.12 * mixamt)
    img, _ = bg_passage(t, camy, pal, perist=14, pspeed=150, mixamt=mixamt, inlets=inl)
    inlet_jets(img, t, camy, inl, 14, 150)
    passage_crowd(img, t, camy, 40, hexc('#EFFBFF'), seed=14, speed=80, perist=14, pspeed=150)
    P_GOLD.draw(img, t, 0, -70, DUST_GOLD, alpha=0.5 * mixamt + 0.15)
    ex = {'robito': expr('focused', 'determined', lin(t, 26.5, 27.0), look=(0, -0.8)),
          'david': expr('excited', 'wobbly', lin(t, 26.6, 27.2)),
          'lisa': expr('curious', look=(-0.9 if t < 26.2 else 0.9, -0.1))}
    trio_in_passage(img, t, camy, 1.0, 330, 15, 14, 150, ex, ENV_ADV, spread=36,
                    angs={'robito': 0.0, 'david': 0.2 * math.sin(t * 5) * lin(t, 26.6, 27.2), 'lisa': 0.05})
    yl = il - camy
    yr = ir - camy
    xl, _, _ = passage_walls(np.array([il]), t, 14, 150)
    _, xr, _ = passage_walls(np.array([ir]), t, 14, 150)
    labels = [('SEMINAL VESICLES', 118, yl - 52, xl[0] + 4, yl - 16, aL * (1 - lin(t, 27.5, 27.8))),
              ('PROSTATE', 262, yr + 52, xr[0] - 4, yr + 20, aR * (1 - lin(t, 27.5, 27.8)))]
    return img, post(sat=1.12, contrast=1.06, tint=(1.03, 1.0, 0.97)), labels


def s03_mix_trio(t):
    lt = lin(t, 27.8, 30.7)
    camy = camy_mix(t) * 1.0
    zoom = 2.6
    img, _ = bg_passage(t, camy, MIX_PAL.lerp(GOLD, 0.1), perist=14, pspeed=150, mixamt=0.6, zoom=zoom)
    img = img * 0.95
    P_GOLD.draw(img, t, 0, -160, DUST_GOLD, alpha=0.8, streak=3, size_big=0.4)
    bokeh(img, t, 51, 9, hexc('#FFE6B0'), 0.07, vy=-60, rmin=8, rmax=20)
    nod = math.sin(lin(t, 28.1, 28.7) * math.pi) * 8
    ch(img, 'robito', 180, 235 + nod, 34, expr('determined', 'focused', lin(t, 29.4, 30.0), look=(0, -0.7)),
       t, ENV_ADV, ang=0.02, tail_speed=14)
    wob = 0.3 * math.sin(t * 4.5)
    ch(img, 'david', 92 + 8 * math.sin(t * 3), 372 + 5 * math.sin(t * 5), 30,
       expr('scared', 'wobbly', 0.5 + 0.5 * math.sin(t * 2)), t, ENV_ADV, ang=wob, tail_speed=16,
       sweat=1.0, bend=0.6 * math.sin(t * 3))
    lk = math.sin(t * 0.9)
    ch(img, 'lisa', 268, 360, 30, expr('curious', look=(lk, -0.2)), t, ENV_ADV, ang=-0.08 + 0.05 * lk,
       tail_speed=12, turn=0.3 * lk)
    return img, post(sat=1.1, contrast=1.05, tint=(1.04, 1.0, 0.95), bloom_amt=0.6), []


# ============================================================== SCENE 04
def final_zoff(t):
    # accelerating ride
    x = t - 30.7
    return zoff_at(30.7) + 1.8 * x + 0.35 * x * x


def s04_final_passage(t):
    lt = lin(t, 30.7, 33.2)
    cx = 180 + 25 * math.sin(t * 1.3)
    cy = 220 + 12 * math.sin(t * 1.1)
    pal = ADVENT.lerp(GOLD, 0.15 * lt)
    img = bg_tunnel(t, cx, cy, final_zoff(t), pal, pulse=1.6, light=0.06 + 0.1 * lt, twist=1.2)
    tunnel_crowd(img, t, cx, cy, 0.7, 20, hexc('#FFF4E6'), seed=17, alpha=0.6)
    tunnel_streaks(img, t, cx, cy, 1.3 + lt, 380, DUST_ADV, alpha=0.85, length=1.5)
    form = {'robito': (180, 410, 21), 'david': (100, 455, 19), 'lisa': (262, 445, 19)}
    for i, n in enumerate(('david', 'lisa', 'robito')):
        x, y, s = form[n]
        bx, by = bob(t, i, 5, 4)
        st = {'robito': expr('focused', 'hopeful', 0.35, look=(0, -0.8)),
              'david': expr('terrified_happy', look=(0, -0.6)),
              'lisa': expr('hopeful', look=(0, -0.8))}[n]
        ch(img, n, x + bx, y + by, s, st, t, ENV_ADV, ang=0.12 * math.sin(t * 4 + i), tail_speed=17,
           sweat=0.8 if n == 'david' else 0)
    return img, post(sat=1.15, contrast=1.1, tint=(1.03, 1.0, 0.97), bloom_amt=0.6), []


def s04_light(t):
    lt = lin(t, 33.2, 35.45)
    cx, cy = 180 + 10 * math.sin(t), 190
    light = 0.18 + 0.5 * ease_io(lt)
    pal = ADVENT.lerp(GOLD, 0.15 + 0.5 * lt)
    img = bg_tunnel(t, cx, cy, final_zoff(t), pal, pulse=1.0, light=light, twist=1.0)
    tunnel_streaks(img, t, cx, cy, 1.6, 300, DUST_GOLD, alpha=0.7, length=1.6)
    k = 1 + 0.16 * ease_io(lt)
    form = {'robito': (180, 420, 22), 'david': (98, 462, 20), 'lisa': (264, 452, 20)}
    g = 0.25 + 0.5 * lt
    for i, n in enumerate(('david', 'lisa', 'robito')):
        x, y, s = form[n]
        x = 180 + (x - 180) * k
        y = 400 + (y - 400) * k
        bx, by = bob(t, i, 3, 3)
        st = {'robito': expr('focused', 'triumph', lin(t, 33.6, 34.4), look=(0, -0.9)),
              'david': expr('terrified_happy', 'excited', lin(t, 34.0, 34.8), look=(0, -0.9)),
              'lisa': expr('hopeful', look=(0, -0.95))}[n]
        ch(img, n, x + bx, y + by, s * k, st, t, env_gold(g), tail_speed=14, blush=0.4 if n == 'lisa' else 0)
    return img, post(sat=1.08, contrast=1.08, tint=(1.06, 1.01, 0.93), bloom_amt=0.6, bloom_thr=0.8), []


def s04_made_it(t):
    lt = lin(t, 35.45, 37.9)
    img = bg_tunnel(t, 180, 95, final_zoff(t), GOLD.lerp(ADVENT, 0.25), light=0.72 + 0.08 * lt, detail=0.5)
    P_GOLD.draw(img, t, 0, 300, DUST_GOLD, alpha=0.8, streak=4, size_big=0.5)
    bokeh(img, t, 61, 8, hexc('#FFF1C8'), 0.09, vy=90, rmin=8, rmax=22)
    k = 1 + 0.05 * lt
    g = 0.85
    pop = 1 + 0.08 * math.exp(-((t - 35.6) ** 2) / 0.02)
    ch(img, 'david', 78, 352, 42 * k, expr('excited', 'triumph', lin(t, 35.5, 35.9), look=(0.3, -0.5)), t,
       env_gold(g), ang=0.12, tail_speed=12)
    ch(img, 'lisa', 284, 348, 42 * k, expr('hopeful', 'triumph', lin(t, 35.6, 36.1), look=(-0.3, -0.5),
                                            squint=0.6), t, env_gold(g), ang=-0.12, tail_speed=12, blush=0.5)
    ch(img, 'robito', 181, 282, 48 * k * pop, expr('triumph', look=(0, -0.3)), t, env_gold(g),
       tail_speed=13)
    return img, post(sat=1.05, contrast=1.05, tint=(1.07, 1.02, 0.92), bloom_amt=0.6, bloom_thr=0.82), []


def s04_into_light(t):
    lt = lin(t, 37.9, 39.95)
    cx, cy = 180, 250
    light = 0.78 + 0.35 * ease_in(lt)
    img = bg_tunnel(t, cx, cy, final_zoff(t) + 2.5 * lt * lt, GOLD.lerp(ADVENT, 0.15), light=light, twist=0.6)
    tunnel_streaks(img, t, cx, cy, 2.2, 360, DUST_GOLD, alpha=0.8, length=2.0)
    p = ease_in(lt)
    form = {'robito': (0, -6), 'david': (-46, 20), 'lisa': (46, 14)}
    for i, n in enumerate(('david', 'lisa', 'robito')):
        fx, fy = form[n]
        sc = 1 - 0.8 * p
        x = 180 + fx * sc + bob(t, i, 2)[0]
        y = mix(430, cy + 10, p) + fy * sc
        st = expr('triumph', look=(0, -1))
        ch(img, n, x, y, 18 * sc, st, t, env_gold(0.9), tail_speed=16)
    white = ease_in(lin(t, 39.15, 39.85))
    return img, post(sat=1.05, tint=(1.07, 1.02, 0.92), bloom_amt=0.7, bloom_thr=0.78, white=white), []


# ============================================================== SCENE 05 (bathroom)
POS0 = {'robito': (-1.6, -0.15), 'lisa': (0.0, 0.1), 'david': (1.6, -0.25)}
CH_R = 0.55     # character head half-width in mm (stylised)


def draw_trio_world(img, cam, t, pos, exprs, env, z=0.72, kw=None, scale=1.0):
    items = []
    for n, (wx, wy) in pos.items():
        x, y, d = cam.project((wx, wy, z))
        items.append((d, n, x, y))
    items.sort(reverse=True)
    out = {}
    for d, n, x, y in items:
        if d <= 0.5:
            continue
        s = CH_R * F_PX / d * scale
        k = dict(kw.get(n, {})) if kw else {}
        k.setdefault('tail_len', 2.6)
        ch(img, n, x, y, s, exprs[n], t, env, **k)
        out[n] = (x, y, s)
    return out


def bath_post(sad=0.0, **kw):
    base = dict(sat=mix(0.8, 0.62, sad), tint=(mix(0.94, 0.86, sad), mix(0.98, 0.93, sad), mix(1.05, 1.09, sad)),
                contrast=mix(1.03, 0.98, sad), lift=(0.01 * sad, 0.02 * sad, 0.04 * sad),
                vignette=mix(0.35, 0.5, sad), bloom_thr=0.9, bloom_amt=0.35)
    base.update(kw)
    return post(**base)


def others_on_trickle(img, cam, t, t0, n=9, alpha=1.0):
    """Other swimmers carried away along the wet film toward the drain."""
    path = np.array([[-3.5, 0.6], [-18, 5], [-45, 14], [-90, 40], [-150, 120], [-215, 300], [-250, 410]])
    seg = np.sqrt(((path[1:] - path[:-1]) ** 2).sum(1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    rng = np.random.RandomState(77)
    starts = np.sort(rng.uniform(0, 1.6, n))
    offs = rng.uniform(-0.8, 0.8, n)
    for i in range(n):
        lt = t - t0 - starts[i]
        if lt < 0:
            # waiting inside the droplet edge
            wx, wy = -2.2 - 0.4 * (i % 3), -1.2 + 0.6 * (i % 4) + offs[i]
        else:
            dist = 6 * lt + 4 * lt * lt
            k = np.searchsorted(cum, dist) - 1
            if k >= len(seg):
                continue
            k = max(k, 0)
            f = (dist - cum[k]) / seg[k]
            wx, wy = path[k] + (path[k + 1] - path[k]) * f
            wy += offs[i] * 0.5
        x, y, d = cam.project((wx, wy, 0.4))
        if d <= 0.5:
            continue
        s = CH_R * 0.45 * F_PX / d
        draw_mini(img, x, y, s, math.atan2(-(wx + 3), 4) * 0.5 - 0.6, t * 9 + i, hexc('#C9D3DC'),
                  alpha * min(1.0, max(0.0, 1.2 - lt * 0.15)) if lt > 0 else alpha * 0.9, tail_len=2.6)


def s05_droplet(t):
    lt = t - 39.95
    pan = ease_io(lin(t, 44.3, 45.6))
    D = mix(23, 19.5, ease_io(lin(t, 39.95, 44.0)))
    cam = Cam(D, 9, az=-8 * pan, target=(mix(0, -2.0, pan), mix(0, 0.3, pan), 0.8))
    img, floor, info = bathroom(cam, t, trickle=1.0, aperture=1.2)
    img *= 0.8
    if t > 43.6:
        others_on_trickle(img, cam, t, 44.2)
    land = math.exp(-lt * 9)
    sq = -0.18 * land * math.cos(lt * 30)
    ex = {}
    if t < 41.3:
        a = lin(t, 40.3, 41.2)
        ex = {'robito': expr('triumph', 'blank', a), 'david': expr('triumph', 'blank', a),
              'lisa': expr('triumph', 'blank', a)}
    else:
        lx = math.sin((t - 41.3) * 2.6) * 0.8 * (1 - lin(t, 42.6, 43.0))
        ex = {'robito': expr('blank', 'confused', lin(t, 41.3, 42.0), look=(lx, 0.1)),
              'david': expr('blank', 'worried', lin(t, 41.5, 42.2), look=(-lx, 0.2)),
              'lisa': expr('blank', 'curious', lin(t, 41.5, 42.2), look=(lx * 0.6, -0.1))}
    turn_r = 0.0
    if 42.95 <= t < 44.4:
        k = lin(t, 42.95, 44.4)
        turn_r = 0.7 * math.sin(k * 2 * math.pi)
        ex['robito'] = expr('confused', look=(turn_r * 1.2, 0))
    if t >= 44.3:
        k = lin(t, 44.3, 44.9)
        ex['david'] = expr('worried', 'blank', 0.3, look=(-0.9, 0.2), brow_up=0.6)
        ex['lisa'] = expr('curious', 'worried', k, look=(-0.9, 0.1))
        ex['robito'] = expr('confused', look=(-0.9, 0.1))
    kw = {n: dict(squash=sq, tail_amp=0.6, tail_speed=7, turn=(turn_r if n == 'robito' else 0.0)) for n in POS0}
    draw_trio_world(img, cam, t, POS0, ex, ENV_BATH, kw=kw)
    droplet_surface(img, info, t, shimmer=0.6)
    flash = math.exp(-lt * 7) * 0.9
    return img, bath_post(0.0, white=flash), []


def keep_cam(D, el, az, ox=-0.035, oy=0.07, z0=0.8, p=1.0):
    """Camera that keeps the droplet in frame at any distance."""
    tgt = (mix(0, ox * D, p), mix(0, oy * D, p), mix(z0, 0.0, p))
    return Cam(D, el, az=az, target=tgt)


def reveal_cam(t):
    p = ease_io(lin(t, 47.25, 50.0))
    D = math.exp(mix(math.log(19.5), math.log(800), p))
    el = mix(9, 60, ease_io(lin(t, 47.25, 49.6)))
    az = mix(-8, -4, p)
    cam = keep_cam(D, el, az, p=ease_io(lin(t, 47.25, 48.4)))
    # blend from the droplet-shot framing
    return cam, p


def s05_reveal(t):
    cam, p = reveal_cam(t)
    img, floor, info = bathroom(cam, t, trickle=1.0, aperture=mix(1.2, 0.2, p))
    img *= mix(0.8, 0.84, p)
    others_on_trickle(img, cam, t, 44.2, alpha=1 - p)
    st = expr('scared', pupil=0.6, look=(0, -0.2))
    jump = math.exp(-((t - 46.95) ** 2) / 0.02) * 0.15
    kw = {n: dict(squash=-jump, tail_amp=0.5, tail_speed=6) for n in POS0}
    if p < 0.6:
        draw_trio_world(img, cam, t, POS0, {n: st for n in POS0}, ENV_BATH, kw=kw)
    else:
        for n, (wx, wy) in POS0.items():
            x, y, d = cam.project((wx, wy, 0.9))
            c = {'robito': hexc('#2F6BFF'), 'david': hexc('#F0A21E'), 'lisa': hexc('#E356C9')}[n]
            ix, iy = int(x), int(y)
            if 0 <= ix < W and 0 <= iy < H:
                img[iy, ix] = mix(img[iy, ix], c, 0.9)
    droplet_surface(img, info, t, shimmer=0.4 * (1 - p))
    x, y, d = cam.project((0, 0, 1.5))
    glint(img, x - 2, y - 2, 2 + 4 * p, 0.9 * p)
    return img, bath_post(0.25 * p), []


# ============================================================== SCENE 06 (realisation)
def cu_bath(t, target_name, D, el, az, exprs, sad, extra_kw=None, pos=None, drop_R=5.0, milk=1.0):
    pos = pos or POS0
    wx, wy = pos[target_name]
    cam = Cam(D, el, az=az, target=(wx, wy, 1.0))
    img, floor, info = bathroom(cam, t, trickle=1.0, aperture=1.4, drop_R=drop_R, milk=milk,
                                light_dim=0.2 * sad)
    img *= mix(0.8, 0.7, sad)
    env = ENV_SAD if sad > 0.5 else ENV_BATH
    kw = {n: dict(tail_amp=mix(0.55, 0.35, sad), tail_speed=mix(6, 4, sad), dim=0.25 * sad) for n in pos}
    if extra_kw:
        for n, d in extra_kw.items():
            kw[n].update(d)
    draw_trio_world(img, cam, t, pos, exprs, env, kw=kw)
    droplet_surface(img, info, t, shimmer=0.3 * (1 - sad), spec_amt=0.6)
    return img


def s06_robito(t):
    sad = lin(t, 50.3, 52.0) * 0.6
    ex = {'robito': expr('hopeful', 'blank', lin(t, 50.45, 50.95), look=(0, 0)),
          'david': expr('worried'), 'lisa': expr('worried')}
    if t > 51.0:
        ex['robito'] = expr('blank', 'disappointed', lin(t, 51.0, 51.8))
    img = cu_bath(t, 'robito', mix(7.6, 7.0, lin(t, 50.3, 52.05)), 6, -6, ex, sad)
    return img, bath_post(0.55 + 0.3 * lin(t, 50.3, 52.05)), []


def s06_david(t):
    sad = 0.6 + 0.1 * lin(t, 52.05, 53.55)
    k = lin(t, 52.05, 52.95)
    look = (math.sin((t - 52.05) * 9) * 0.85 * (1 - k), 0.2)
    ex = {'david': expr('worried', 'dejected', lin(t, 52.8, 53.4), look=look if k < 1 else (0.1, 0.8)),
          'robito': expr('disappointed'), 'lisa': expr('worried')}
    img = cu_bath(t, 'david', mix(7.4, 6.9, lin(t, 52.05, 53.55)), 6, 4, ex, sad,
                  extra_kw={'david': dict(turn=0.35 * math.sin((t - 52.05) * 9) * (1 - k))})
    return img, bath_post(0.8), []


def s06_lisa(t):
    sad = 0.75 + 0.25 * lin(t, 53.55, 57.3)
    a = lin(t, 53.7, 55.3)
    st = expr('worried', 'sad', a)
    lb = max(0.0, 1 - abs(t - 55.9) / 0.22)   # one long, slow blink
    wet = lin(t, 54.5, 56.2)
    ex = {'lisa': st, 'robito': expr('disappointed', look=(0.8, 0.2)), 'david': expr('dejected', look=(0.7, 0.3))}
    img = cu_bath(t, 'lisa', mix(7.3, 5.9, ease_io(lin(t, 53.55, 57.3))), 6, 8, ex, sad,
                  extra_kw={'lisa': dict(blink=lb, wet=wet, tear=0.75 * lin(t, 56.3, 57.0))})
    return img, bath_post(0.95), []


# ============================================================== SCENE 07 (science)
POS_END = {'robito': (-1.02, 0.2), 'david': (1.02, 0.2), 'lisa': (0.0, -0.25)}


def dry_state(t):
    return ease_io(lin(t, 57.3, 66.0))


def pos_lerp(p):
    return {n: (mix(POS0[n][0], POS_END[n][0], p), mix(POS0[n][1], POS_END[n][1], p)) for n in POS0}


def s07_drying(t):
    p = dry_state(t)
    lt = lin(t, 57.3, 63.9)
    cam = Cam(mix(21, 15.5, ease_io(lt)), mix(16, 12, lt), az=mix(5, -3, lt), target=(0, 0, 0.7))
    R = mix(5.0, 3.75, p)
    img, floor, info = bathroom(cam, t, drop_R=R, drop_h=R * mix(0.45, 0.33, p), milk=mix(1.0, 0.35, p),
                                light_dim=0.2 + 0.25 * p, residue=p * 0.85, residue_R=5.0, trickle=1.0,
                                aperture=1.0)
    img *= 0.7
    pos = pos_lerp(ease_io(lin(t, 57.8, 62.5)))
    amp = mix(0.5, 0.22, p)
    ex = {'robito': expr('disappointed', 'worried', lin(t, 58.5, 59.5), look=(0.6, 0.2)),
          'david': expr('dejected', 'worried', lin(t, 59.0, 60.0), look=(-0.4, 0.2)),
          'lisa': expr('sad', 'sad_soft', lin(t, 59.0, 61.0))}
    kw = {n: dict(tail_amp=amp, tail_speed=mix(5, 2.5, p), dim=0.3) for n in POS0}
    draw_trio_world(img, cam, t, pos, ex, ENV_SAD, kw=kw)
    droplet_surface(img, info, t, shimmer=0.25 * (1 - p), spec_amt=mix(0.8, 0.45, p))
    return img, bath_post(1.0), []


# ============================================================== SCENE 08 (ending)
def s08_lisa_together(t):
    p = dry_state(t)
    lt = lin(t, 63.9, 67.0)
    R = mix(5.0, 3.75, p)
    cam = Cam(mix(9.6, 8.6, ease_io(lt)), 7, az=0, target=(0, -0.1, 1.0))
    img, floor, info = bathroom(cam, t, drop_R=R, drop_h=R * mix(0.45, 0.33, p), milk=mix(1.0, 0.35, p),
                                light_dim=0.45, residue=p * 0.85, aperture=1.5)
    img *= 0.68
    lean = ease_io(lin(t, 64.2, 65.6))
    ex = {'lisa': expr('sad_soft', 'sad', 0.4, look=(0, 0.6)),
          'robito': expr('worried', 'tender', lean, look=(0.85, 0.3)),
          'david': expr('worried', 'tender', lean, look=(-0.85, 0.3))}
    flow = lin(t, 64.7, 67.0)
    kw = {'lisa': dict(tear=0.8, tear_flow=flow * 0.7, wet=1.0, tail_amp=0.18, tail_speed=2, dim=0.25),
          'robito': dict(ang=0.16 * lean, tail_amp=0.2, tail_speed=2, dim=0.3, turn=0.25 * lean),
          'david': dict(ang=-0.16 * lean, tail_amp=0.2, tail_speed=2, dim=0.3, turn=-0.25 * lean)}
    draw_trio_world(img, cam, t, POS_END, ex, ENV_SAD, kw=kw)
    droplet_surface(img, info, t, shimmer=0.0, spec_amt=0.45)
    return img, bath_post(1.0), []


def s08_together(t):
    lt = lin(t, 67.0, 71.6)
    R = 3.75
    cam = Cam(mix(15.5, 13.5, ease_io(lt)), 9, az=0, target=(0, 0.15, 0.95))
    img, floor, info = bathroom(cam, t, drop_R=R, drop_h=R * 0.33, milk=0.35, light_dim=0.45,
                                residue=0.85, aperture=1.4)
    img *= 0.68
    smile = lin(t, 69.3, 70.2)
    close = ease_io(lin(t, 70.7, 71.55))
    ex = {'lisa': expr('sad_soft', 'tender', smile, look=(0, 0.3)),
          'robito': expr('tender', look=(0.5, 0.2)), 'david': expr('tender', look=(-0.5, 0.2))}
    for n in ex:
        ex[n]['lid'] = mix(ex[n]['lid'], 1.0, close)
    kw = {'lisa': dict(tear=0.6 * (1 - smile * 0.5), tear_flow=0.7, wet=0.8, tail_amp=0.12, tail_speed=1.5, dim=0.25),
          'robito': dict(ang=0.16, tail_amp=0.12, tail_speed=1.5, dim=0.3, turn=0.25),
          'david': dict(ang=-0.16, tail_amp=0.12, tail_speed=1.5, dim=0.3, turn=-0.25)}
    draw_trio_world(img, cam, t, POS_END, ex, ENV_SAD, kw=kw)
    droplet_surface(img, info, t, shimmer=0.0, spec_amt=0.4)
    return img, bath_post(1.0), []


def s08_pullback(t):
    p = ease_io(lin(t, 71.6, 75.6))
    D = math.exp(mix(math.log(13.5), math.log(950), p))
    cam = keep_cam(D, mix(9, 58, ease_io(lin(t, 71.6, 75.0))), mix(0, 6, p), ox=0.03, oy=0.06, z0=0.95,
                   p=ease_io(lin(t, 71.6, 72.8)))
    img, floor, info = bathroom(cam, t, drop_R=3.75, drop_h=3.75 * 0.33, milk=0.35,
                                light_dim=mix(0.45, 0.75, p), residue=0.85, aperture=mix(1.4, 0.2, p))
    img *= mix(0.68, 0.6, p)
    ex = {n: expr('peace') for n in POS_END}
    ex['lisa'] = expr('peace', mouth=0.15)
    kw = {'lisa': dict(tail_amp=0.05, tail_speed=1, dim=0.3, tear=0.4, tear_flow=0.7),
          'robito': dict(ang=0.16, tail_amp=0.05, tail_speed=1, dim=0.35, turn=0.25),
          'david': dict(ang=-0.16, tail_amp=0.05, tail_speed=1, dim=0.35, turn=-0.25)}
    if p < 0.7:
        draw_trio_world(img, cam, t, POS_END, ex, ENV_SAD, kw=kw)
    droplet_surface(img, info, t, shimmer=0.0, spec_amt=0.4)
    x, y, d = cam.project((0, 0, 1.0))
    glint(img, x - 1, y - 1, 1 + 2 * p, 0.55 * lin(p, 0.5, 1.0) * (1 - lin(t, 74.6, 75.8)))
    black = ease_io(lin(t, 74.4, 76.0))
    return img, bath_post(1.0, black=black, black_col=(0.04, 0.05, 0.07)), []


# ---------------------------------------------------------------------------
SHOTS = [
    (0.00, 2.55, s01_hook),
    (2.55, 3.30, lambda t: s01_cu(t, 'robito', 2.55, 3.30)),
    (3.30, 3.95, lambda t: s01_cu(t, 'david', 3.30, 3.95)),
    (3.95, 4.75, lambda t: s01_cu(t, 'lisa', 3.95, 4.75)),
    (4.75, 7.85, s01_reveal),
    (7.85, 14.60, s02_vas),
    (14.60, 17.00, s02_surge),
    (17.00, 18.95, s02_david_spin),
    (18.95, 20.95, s02_robito_course),
    (20.95, 24.25, s02_lisa_struggle),
    (24.25, 27.80, s03_glands),
    (27.80, 30.70, s03_mix_trio),
    (30.70, 33.20, s04_final_passage),
    (33.20, 35.45, s04_light),
    (35.45, 37.90, s04_made_it),
    (37.90, 39.95, s04_into_light),
    (39.95, 46.75, s05_droplet),
    (46.75, 50.30, s05_reveal),
    (50.30, 52.05, s06_robito),
    (52.05, 53.55, s06_david),
    (53.55, 57.30, s06_lisa),
    (57.30, 63.90, s07_drying),
    (63.90, 67.00, s08_lisa_together),
    (67.00, 71.60, s08_together),
    (71.60, 76.00, s08_pullback),
]


def render_frame(i):
    t = i / FPS
    fn = SHOTS[-1][2]
    for (a, b, f) in SHOTS:
        if a <= t < b:
            fn = f
            break
    img, pp, labels = fn(t)
    img = bloom(img, thr=pp['bloom_thr'], amount=pp['bloom_amt'])
    img = grade(img, sat=pp['sat'], tint=pp['tint'], contrast=pp['contrast'], bright=pp['bright'],
                lift=pp['lift'], vignette=pp['vignette'])
    if pp['white'] > 0:
        img = mix(img, np.array([1.0, 0.99, 0.95], np.float32), pp['white'])
    if pp['black'] > 0:
        img = mix(img, np.asarray(pp['black_col'], np.float32), pp['black'])
    return finalize(img), labels
