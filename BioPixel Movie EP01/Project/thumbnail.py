"""Thumbnail + anatomical route-map reference images (1920x1080, nearest-neighbour x3)."""
import os
from PIL import Image
from bp.core import *
from bp import env, anatomy as an
from bp.chars import draw_sperm, draw_egg, draw_person
from chapters.common import hud_frame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def save(cv, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(cv.a).resize((1920, 1080), Image.NEAREST).save(path)
    print('wrote', path)


def thumb():
    cv = Canvas()
    env.egg_space(cv, 1.0)
    draw_egg(cv, 470, 200, 150, 1.0, face=.8, eyes_open=1.0)
    draw_sperm(cv, 210, 205, 6.0, 0.4, expr='determined', tail_mode='fast', glow=.4)
    cv.rect(0, 0, W, 64, (12, 8, 24), alpha=.7)
    cv.text('THE JOURNEY OF LIFE', W / 2, 16, (255, 241, 221), 4, align='center', shadow=(60, 30, 50))
    cv.rect(0, 290, W, 318, (12, 8, 24), alpha=.7)
    cv.text('BIOPIXEL ORIGINAL MOVIE  EP.01', W / 2, 297, (245, 198, 107), 2, align='center', shadow=(30, 15, 30))
    cv.text('BIO PIXEL', 10, 330, (255, 255, 255), 1); cv.text('BY BOXER', 10, 340, (200, 200, 210), 1)
    save(cv, os.path.join(ROOT, 'Final', 'BioPixel_Movie_EP01_thumbnail.png'))


def route_maps():
    cv = Canvas()
    an.hud_bg(cv, 0, 'blue')
    an.male_schematic(cv, 340, 170, 2.6, 0, prog=1.0, glands=1.0,
                      labels=[('testis', 'TESTIS: SPERM MADE (~2 MONTHS)', 60, 30, 1), ('epididymis', 'EPIDIDYMIS (MATURATION)', -150, -10, 1),
                              ('vas2', 'VAS DEFERENS', -120, -40, 1), ('vesicle', 'GLANDS: FLUID -> SEMEN', -10, -50, 1),
                              ('urethra2', 'URETHRA', 90, 10, 1)])
    hud_frame(cv)
    cv.text('ROUTE MAP 1: MALE REPRODUCTIVE TRACT (SIMPLIFIED)', 16, 14, (200, 240, 255), 1)
    save(cv, os.path.join(ROOT, 'Male_Anatomy', 'route_map_male.png'))

    cv = Canvas()
    an.hud_bg(cv, 0, 'pink')
    an.female_schematic(cv, 320, 175, 2.6, 0, prog=1.0, route='R',
                        labels=[('vagina1', 'VAGINA (ACIDIC)', -150, 10, 1), ('cervix', 'CERVIX (MUCUS)', -150, -20, 1),
                                ('uterus', 'UTERUS', 110, 60, 1), ('ampullaR', 'FALLOPIAN TUBE: FERTILIZATION', 40, -40, 1),
                                ('ovaryR', 'OVARY (RELEASES EGG)', 70, 40, 1), ('endometrium', 'ENDOMETRIUM: IMPLANTATION', -150, -60, 1)])
    hud_frame(cv, (240, 150, 190))
    cv.text('ROUTE MAP 2: FEMALE REPRODUCTIVE TRACT (SIMPLIFIED)', 16, 14, (255, 220, 235), 1)
    save(cv, os.path.join(ROOT, 'Female_Anatomy', 'route_map_female.png'))


def main():
    thumb()
    route_maps()


if __name__ == '__main__':
    main()
