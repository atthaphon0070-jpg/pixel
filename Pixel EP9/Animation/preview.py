"""Quick preview: python3 preview.py module:function t1 t2 ... -> scratch PNGs (contact sheet)."""
import sys, os, time, importlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Assets'))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from PIL import Image
from biopixel.core import pixelize
mod, fn = sys.argv[1].split(':'); out = sys.argv[2]
f = getattr(importlib.import_module(mod), fn)
ims = []
for t in map(float, sys.argv[3:]):
    t0 = time.time(); img = f(t); dt = time.time() - t0
    im = Image.fromarray((pixelize(img) * 255).astype(np.uint8)).resize((360, 640), Image.NEAREST)
    ims.append(im); print(f"t={t} {dt:.2f}s", flush=True)
sheet = Image.new('RGB', (360 * len(ims), 640))
for i, im in enumerate(ims): sheet.paste(im, (360 * i, 0))
sheet.save(out)
