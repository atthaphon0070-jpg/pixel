import sys, time
import numpy as np
from PIL import Image
import scenes, compose
ts = [float(x) for x in sys.argv[2:]]
ims = []
for t in ts:
    t0 = time.time()
    pix, ov = scenes.render_frame(t)
    im = compose.compose(pix, ov, t)
    print(t, round(time.time() - t0, 2), 's', flush=True)
    ims.append(im.resize((360, 640), Image.LANCZOS))
cols = min(6, len(ims)); rows = (len(ims) + cols - 1) // cols
sheet = Image.new('RGB', (cols * 360, rows * 640))
for i, im in enumerate(ims):
    sheet.paste(im, ((i % cols) * 360, (i // cols) * 640))
sheet.save(sys.argv[1])
