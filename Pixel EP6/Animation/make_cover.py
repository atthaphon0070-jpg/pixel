import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import *
small, labels = frame(int(12.6 * FPS))
big = upscale(small)
ov = Overlay([])
L = text_layer(["CAN TINY SWIMMERS", "SURVIVE YOUR STOMACH?"], 70, 'Black', 6)
blit(big, L, OUT_W / 2, OUT_H * 0.78)
blit(big, ov.brand, 44, 64, 1.0, anchor='tl')
Image.fromarray(big).save(sys.argv[1])
