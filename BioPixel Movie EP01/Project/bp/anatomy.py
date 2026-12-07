"""Anatomical navigation system: neutral medical-style silhouettes and simplified
schematic route maps.  Non-sexualised, textbook-diagram style."""
import math
import numpy as np
from .core import text_width, Canvas, C, hexc, lerpc, clamp, W, H, BAYER, XX, YY, vgradient, radial, smooth

HUD_BG = C('#0c1a2a', '#10243a', '#14304a')
LINE = hexc('#63CFEB'); LINE_D = hexc('#2a6a8a'); HL = hexc('#FFD07B'); TXT = hexc('#E6F4FC')
FEM_LINE = hexc('#f0a8c0'); FEM_D = hexc('#8a4a6a')


def hud_bg(cv, t, tint='blue'):
    cols = HUD_BG if tint == 'blue' else C('#1e1028', '#2a1838', '#3a2248')
    cv.a[:] = radial(cols[::-1], 320, 180, 420)
    g = LINE_D if tint == 'blue' else FEM_D
    gd = lerpc(g, cols[0], .55)
    for x in range(0, W, 20):
        cv.a[:, x] = gd
    for y in range(0, H, 20):
        cv.a[y, :] = gd
    # scanning line
    sy = int((t * 60) % (H + 40)) - 20
    if 0 <= sy < H:
        cv.a[sy, :] = lerpc(g, (255, 255, 255), .2)


def body_silhouette(cv, x, y, h, sex='male', col=None, line=None, alpha=0.55):
    """Featureless front-view human outline (medical icon). (x,y)=feet centre, h=height px."""
    u = h / 100.0
    col = col or (hexc('#1e4a6a') if sex == 'male' else hexc('#5a2a4a'))
    line = line or (LINE if sex == 'male' else FEM_LINE)
    shw = 13 if sex == 'male' else 11.5
    hipw = 9.5 if sex == 'male' else 11
    parts = []
    # head + neck
    cv.ellipse(x, y - 91 * u, 7 * u + 1, 8.5 * u + 1, line)
    cv.ellipse(x, y - 91 * u, 7 * u, 8.5 * u, col, alpha=None)
    if sex == 'female':
        cv.ellipse(x, y - 86 * u, 9 * u, 10 * u, col, alpha=alpha)
    torso = [(x - shw * u, y - 79 * u), (x + shw * u, y - 79 * u), (x + (shw - 2.5) * u, y - 62 * u),
             (x + (hipw - 2.5 if sex == 'male' else hipw - 3.5) * u, y - 55 * u), (x + hipw * u, y - 47 * u),
             (x + hipw * u, y - 44 * u), (x - hipw * u, y - 44 * u), (x - hipw * u, y - 47 * u),
             (x - (hipw - 2.5 if sex == 'male' else hipw - 3.5) * u, y - 55 * u), (x - (shw - 2.5) * u, y - 62 * u)]
    cv.poly(torso, col, outline=line)
    cv.rect(x - 2.5 * u, y - 83 * u, x + 2.5 * u, y - 79 * u, col)
    for sd in (-1, 1):
        cv.capsule(x + sd * (shw - 1) * u, y - 77 * u, x + sd * (shw + 3) * u, y - 50 * u, 2.8 * u + 1, line)
        cv.capsule(x + sd * (shw - 1) * u, y - 77 * u, x + sd * (shw + 3) * u, y - 50 * u, 2.8 * u, col)
        cv.capsule(x + sd * (shw + 3) * u, y - 50 * u, x + sd * (shw + 4) * u, y - 33 * u, 2.4 * u + 1, line)
        cv.capsule(x + sd * (shw + 3) * u, y - 50 * u, x + sd * (shw + 4) * u, y - 33 * u, 2.4 * u, col)
        cv.capsule(x + sd * 4.5 * u, y - 45 * u, x + sd * 5 * u, y - 3 * u, 4 * u + 1, line)
        cv.capsule(x + sd * 4.5 * u, y - 45 * u, x + sd * 5 * u, y - 3 * u, 4 * u, col)
    # re-cover inner leg seam
    cv.rect(x - 1, y - 45 * u, x + 1, y - 42 * u, col)
    return u


def pelvis_point(x, y, h):
    u = h / 100.0
    return x, y - 47 * u


def label(cv, text, tx, ty, lx, ly, col=TXT, line=HL, show=1.0, scale=1):
    if show <= 0:
        return
    n = int(clamp(show) * 10)
    if n < 1:
        return
    # keep the whole label on screen
    tw_ = text_width(text, scale)
    if lx >= tx and lx + 3 + tw_ > W - 6:
        lx = W - 9 - tw_
    elif lx < tx and lx - 3 - tw_ < 6:
        lx = 9 + tw_
    ex = tx + (lx - tx) * clamp(show * 1.5); ey = ty + (ly - ty) * clamp(show * 1.5)
    cv.line(tx, ty, ex, ey, line)
    cv.disc(tx, ty, 2, line)
    if show > .5:
        s = text[:max(1, int(len(text) * clamp((show - .5) * 2.5)))]
        al = 'left' if lx >= tx else 'right'
        cv.text(s, lx + (3 if al == 'left' else -3), ly - 3, col, scale, align=al, shadow=hexc('#05080f'))


def highlight(cv, x, y, r, t, col=HL):
    k = 0.5 + 0.5 * math.sin(t * 6)
    cv.glow(x, y, r * 2.6, col, 0.6 + 0.3 * k)
    cv.ring(x, y, r + 2 + 2 * k, 1, col)


# ------------------------------------------------------------------ male route schematic (side view)
def male_nodes(cx, cy, s):
    P = lambda x, y: (cx + x * s, cy + y * s)
    return {
        'testis': P(-30, 50), 'epididymis': P(-12, 38), 'vas1': P(-6, 10), 'vas2': P(10, -36), 'vas3': P(38, -44),
        'vesicle': P(56, -30), 'prostate': P(42, -6), 'ejac': P(40, -14), 'urethra1': P(42, 6), 'urethra2': P(20, 40),
        'urethra3': P(-60, 30),
    }


MALE_ROUTE = ['testis', 'epididymis', 'vas1', 'vas2', 'vas3', 'ejac', 'urethra1', 'urethra2', 'urethra3']


def male_schematic(cv, cx, cy, s, t, hl=None, prog=None, labels=(), glands=0.0, line=LINE):
    N = male_nodes(cx, cy, s)
    pts = [N[k] for k in MALE_ROUTE]
    # tubes
    for a, b in zip(pts[:-1], pts[1:]):
        cv.capsule(*a, *b, 3.2 * s / 4 + 1.5, LINE_D)
    for a, b in zip(pts[:-1], pts[1:]):
        cv.capsule(*a, *b, 3.2 * s / 4, hexc('#1e4a6a'))
    # organs
    cv.shaded_ellipse(*N['testis'], 16 * s / 4 * 3.2 / 3.2 * 1.0 * 1.0 if False else 13 * s / 4 * 2, 10 * s / 4 * 2,
                      C('#173450', '#247B9B', '#63CFEB'), outline=line)
    ex, ey = N['epididymis']
    cv.ellipse(ex, ey, 6 * s / 2, 12 * s / 2, hexc('#2a6a8a'), ang=.6)
    cv.ellipse(*N['vesicle'], 9 * s / 2, 5 * s / 2, hexc('#3a7a8a') if glands < .5 else hexc('#7ad0c0'), ang=-.5)
    cv.ellipse(*N['prostate'], 8 * s / 2, 7 * s / 2, hexc('#3a7a8a') if glands < .5 else hexc('#7ad0c0'))
    cv.ellipse(*N['prostate'], 8 * s / 2, 7 * s / 2, hexc('#3a7a8a'), alpha=0)
    if glands > 0:
        for g in ('vesicle', 'prostate'):
            gx, gy = N[g]
            for k in range(3):
                ph = (t * 1.2 + k / 3) % 1
                cv.disc(gx + (N['ejac'][0] - gx) * ph, gy + (N['ejac'][1] - gy) * ph, 1.5, hexc('#CBF3EA'))
    if hl:
        x, y = N[hl] if hl in N else hl
        highlight(cv, x, y, 6 * s / 2, t)
    if prog is not None:
        # moving travel marker along route
        L = [0]
        for a, b in zip(pts[:-1], pts[1:]):
            L.append(L[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        d = clamp(prog) * L[-1]
        for i in range(len(pts) - 1):
            if L[i + 1] >= d:
                k = (d - L[i]) / max(1e-6, L[i + 1] - L[i])
                mx = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * k; my = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * k
                break
        # travelled path highlight
        for i in range(len(pts) - 1):
            if L[i] < d:
                k = clamp((d - L[i]) / max(1e-6, L[i + 1] - L[i]))
                b = (pts[i][0] + (pts[i + 1][0] - pts[i][0]) * k, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * k)
                cv.capsule(*pts[i], *b, 1.5, HL)
        cv.glow(mx, my, 12, (255, 255, 255), .8)
        cv.disc(mx, my, 3, (255, 255, 255))
    for name, txt, dx, dy, sh in labels:
        x, y = N[name]
        label(cv, txt, x, y, x + dx, y + dy, show=sh)
    return N


# ------------------------------------------------------------------ female schematic (front view, textbook style)
def female_nodes(cx, cy, s):
    P = lambda x, y: (cx + x * s, cy + y * s)
    return {
        'vagina0': P(0, 62), 'vagina1': P(0, 34), 'cervix': P(0, 24), 'uterus': P(0, -2), 'fundus': P(0, -22),
        'tubeL0': P(-18, -18), 'tubeL1': P(-40, -26), 'tubeL2': P(-58, -14), 'ovaryL': P(-50, 2),
        'tubeR0': P(18, -18), 'tubeR1': P(40, -26), 'tubeR2': P(58, -14), 'ovaryR': P(50, 2), 'ampullaR': P(44, -24),
        'endometrium': P(-8, -4),
    }


def female_schematic(cv, cx, cy, s, t, hl=None, prog=None, route='R', labels=(), egg=None, embryo=None, line=FEM_LINE):
    N = female_nodes(cx, cy, s)
    body = hexc('#7a3a5a'); inner = hexc('#4a1e38'); lining = hexc('#b0586a')
    # tubes
    for sd in ('L', 'R'):
        pts = [N['fundus'] if False else N['tube%s0' % sd], N['tube%s1' % sd], N['tube%s2' % sd]]
        cv.polyline(pts, line, max(2, int(3 * s / 2)) + 2)
        cv.polyline(pts, body, max(1, int(3 * s / 2)))
        fx, fy = N['tube%s2' % sd]
        for k in range(5):  # fimbriae
            a = math.pi / 2 + (k - 2) * .45
            cv.line(fx, fy, fx + 8 * s / 2 * math.cos(a) * (-1 if sd == 'L' else 1) * -1, fy + 8 * s / 2 * math.sin(a), line)
        ox, oy = N['ovary%s' % sd]
        cv.shaded_ellipse(ox, oy, 9 * s / 2, 6 * s / 2, C('#8a4a6a', '#c07890', '#f0b0c0'), outline=line)
    # uterus (inverted pear) + cervix + vagina canal
    ux, uy = N['uterus']
    pts = [(ux - 24 * s, uy - 22 * s), (ux + 24 * s, uy - 22 * s), (ux + 20 * s, uy + 4 * s), (ux + 8 * s, uy + 22 * s),
           (ux + 6 * s, uy + 30 * s), (ux - 6 * s, uy + 30 * s), (ux - 8 * s, uy + 22 * s), (ux - 20 * s, uy + 4 * s)]
    pts = [(x, y) for x, y in pts]
    cv.poly(pts, body, outline=line)
    ip = [(ux - 16 * s, uy - 16 * s), (ux + 16 * s, uy - 16 * s), (ux + 4 * s, uy + 16 * s), (ux - 4 * s, uy + 16 * s)]
    cv.poly(ip, lining)
    ip2 = [(ux - 12 * s, uy - 13 * s), (ux + 12 * s, uy - 13 * s), (ux + 2 * s, uy + 14 * s), (ux - 2 * s, uy + 14 * s)]
    cv.poly(ip2, inner)
    vx0, vy0 = N['vagina0']; vx1, vy1 = N['vagina1']
    cv.rect(vx0 - 9 * s, vy1, vx0 + 9 * s, vy0, body)
    cv.rect(vx0 - 9 * s, vy1, vx0 - 9 * s + 1, vy0, line); cv.rect(vx0 + 9 * s - 1, vy1, vx0 + 9 * s, vy0, line)
    cv.rect(vx0 - 4 * s, vy1 - 6 * s, vx0 + 4 * s, vy0, inner)
    if egg is not None:
        ex, ey = egg if isinstance(egg, tuple) else N['ampullaR']
        cv.glow(ex, ey, 12, hexc('#F5C66B'), .8)
        cv.disc(ex, ey, 3, hexc('#FFF1BE'))
    if embryo is not None:
        ex, ey = embryo
        cv.disc(ex, ey, 3, hexc('#FFD9C0'))
    route_pts = [N['vagina0'], N['vagina1'], N['cervix'], N['uterus'], N['fundus'], N['tube%s0' % route],
                 N['tube%s1' % route], N['ampullaR'] if route == 'R' else N['tubeL1']]
    if hl:
        x, y = N[hl] if isinstance(hl, str) else hl
        highlight(cv, x, y, 7 * s / 2, t, hexc('#FFD07B'))
    if prog is not None:
        L = [0]
        for a, b in zip(route_pts[:-1], route_pts[1:]):
            L.append(L[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        d = clamp(prog) * L[-1]
        mx, my = route_pts[0]
        for i in range(len(route_pts) - 1):
            if L[i] < d:
                k = clamp((d - L[i]) / max(1e-6, L[i + 1] - L[i]))
                b = (route_pts[i][0] + (route_pts[i + 1][0] - route_pts[i][0]) * k,
                     route_pts[i][1] + (route_pts[i + 1][1] - route_pts[i][1]) * k)
                cv.capsule(*route_pts[i], *b, 1.5, HL)
                mx, my = b
        cv.glow(mx, my, 12, (255, 255, 255), .8)
        cv.disc(mx, my, 3, (255, 255, 255))
    for name, txt, dx, dy, sh in labels:
        x, y = N[name]
        label(cv, txt, x, y, x + dx, y + dy, show=sh)
    return N


def caption_box(cv, text, x, y, show=1.0, col=TXT, bg=hexc('#05080f'), scale=1, align='center'):
    if show <= 0:
        return
    from .core import text_width
    tw = text_width(text, scale)
    x0 = x - tw / 2 - 5 if align == 'center' else x - 5
    w = (tw + 10) * smooth(clamp(show * 2))
    cv.rect(x0, y - 4, x0 + w, y + 7 * scale + 4, bg)
    cv.rect(x0, y - 4, x0 + w, y - 3, HL)
    if show > .45:
        cv.text(text, x, y, col, scale, align=align, shadow=None)
